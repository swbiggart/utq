# SPDX-License-Identifier: Apache-2.0
"""Single-owner path containment, HF Hub blob symlink validation, and atomic I/O primitives."""
from __future__ import annotations

import errno
import json
import os
import pathlib
import re
import shutil
import stat
import struct
import sys
import tempfile
from typing import Any, Callable, Iterable


def _check_no_symlink_loop(path: pathlib.Path) -> None:
    """Explicitly reject symlink loops via `os.stat` (`errno.ELOOP`) across Python 3.9..3.14+."""
    try:
        os.stat(path)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"symlink loop detected at {path}: {exc}") from exc


def parse_strict_int(raw: Any) -> int:
    """Parse an integer (or decimal string) while strictly rejecting booleans."""
    if isinstance(raw, bool):
        raise ValueError(f"boolean {raw!r} is not a valid integer")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        return int(raw.strip(), 10)
    raise ValueError(f"invalid integer {raw!r}")


MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024  # 128 MiB (matches CUDA & Metal native runtimes)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def read_safetensors_header(path: str | pathlib.Path) -> tuple[dict[str, Any], int, int]:
    """Read only the JSON header + data_start + file_size (O(header), zero payload read)."""
    p = pathlib.Path(path)
    fsize = p.stat().st_size
    if fsize < 16:
        raise ValueError(f"{p}: file too small ({fsize} bytes)")
    with open(p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > fsize:
            details = f"file_size={fsize}, max={MAX_SAFETENSORS_HEADER_BYTES}"
            raise ValueError(f"{p}: invalid header length {hdr_len} ({details})")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"), object_pairs_hook=unique_object)
    return hdr, 8 + hdr_len, fsize


def _is_macos_os_root_symlink(cur: pathlib.Path) -> bool:
    """Allow macOS top-level OS root symlinks (`/tmp`, `/var`, `/etc` -> `/private/*`)."""
    return (
        sys.platform == "darwin"
        and len(cur.parts) == 2
        and cur.parts[0] == "/"
        and os.path.islink(cur)
        and os.path.realpath(cur) == "/private" + str(cur)
    )


def _walk_check_no_symlinks(abs_path: pathlib.Path, ctx: str, *, allow_macos_os_root: bool = True) -> None:
    """Walk every component from filesystem root down to `abs_path`, rejecting any symlink."""
    parts = abs_path.parts
    if not parts:
        return
    cur = pathlib.Path(parts[0])
    for part in parts[1:]:
        cur = cur / part
        _check_no_symlink_loop(cur)
        if os.path.islink(cur) and not (allow_macos_os_root and _is_macos_os_root_symlink(cur)):
            raise ValueError(f"{ctx}: destination path traverses symlink: {cur}")


def _check_raw_dotdot_symlinks(raw_path: pathlib.Path, ctx: str) -> None:
    """Reject symlinks traversed before `..` segments that `os.path.abspath` collapses lexically."""
    if ".." not in raw_path.parts:
        return
    cur = pathlib.Path(raw_path.anchor) if raw_path.is_absolute() else pathlib.Path(os.getcwd())
    parts = raw_path.parts[1:] if raw_path.is_absolute() else raw_path.parts
    for part in parts:
        if part == "..":
            cur = cur.parent
        else:
            cur = cur / part
            _check_no_symlink_loop(cur)
            if os.path.islink(cur) and not _is_macos_os_root_symlink(cur):
                raise ValueError(f"{ctx}: destination path traverses symlink: {cur}")


def _resolve_relative_to_root(
    target: pathlib.Path,
    root: pathlib.Path | str,
    ctx: str,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Return `(root_real, rel_path)` after verifying `target` stays lexically under `root`."""
    root_abs = pathlib.Path(os.path.abspath(str(root)))
    _check_no_symlink_loop(root_abs)
    root_real = pathlib.Path(os.path.realpath(str(root_abs)))
    p_abs = pathlib.Path(os.path.abspath(str(target)))
    for base in (root_real, root_abs):
        try:
            return root_real, p_abs.relative_to(base)
        except ValueError:
            continue
    if len(p_abs.parts) >= 2 and _is_macos_os_root_symlink(pathlib.Path("/", p_abs.parts[1])):
        p_priv = pathlib.Path("/private", *p_abs.parts[1:])
        try:
            return root_real, p_priv.relative_to(root_real)
        except ValueError:
            pass
    raise ValueError(f"{ctx}: destination path {target} escapes output root {root}")


def atomic_write_binary_stream(
    dest: pathlib.Path,
    ctx: str,
    write_fn: Callable[[Any], Any],
    *,
    root: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Write via an open exclusive temp binary stream, verify `(st_dev, st_ino)` pre-publish, then `os.replace()`."""
    dst = assert_safe_output_file(pathlib.Path(dest), ctx, root=root)
    tmp_path: pathlib.Path | None = None
    fd_id: tuple[int, int] | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp", delete=False
        ) as tf:
            tmp_path = pathlib.Path(tf.name)
            st0 = os.fstat(tf.fileno())
            fd_id = (st0.st_dev, st0.st_ino)
            write_fn(tf)
            tf.flush()
            os.fsync(tf.fileno())
            fd_stat = os.fstat(tf.fileno())
            fd_id = (fd_stat.st_dev, fd_stat.st_ino)
            assert_safe_output_file(dst, ctx, root=root)
            lst = os.lstat(tmp_path)
            if not stat.S_ISREG(lst.st_mode) or (lst.st_dev, lst.st_ino) != fd_id:
                raise ValueError(f"{ctx}: temporary file changed before publish: {tmp_path}")
            if os.name == "nt":
                tf.close()
            os.replace(tmp_path, dst)
    except Exception:
        if tmp_path is not None and fd_id is not None:
            try:
                cur_st = os.lstat(tmp_path)
                if stat.S_ISREG(cur_st.st_mode) and (cur_st.st_dev, cur_st.st_ino) == fd_id:
                    tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return dst


def write_json_atomic(path: pathlib.Path, obj: Any) -> None:
    """Atomically write JSON to `path` via an exclusive same-directory temp file + `os.replace()`."""
    payload = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
    atomic_write_binary_stream(pathlib.Path(path), "write_json_atomic", lambda tf: tf.write(payload))


def assert_safe_output_dir(
    dst_dir: pathlib.Path,
    ctx: str,
    root: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Validate every directory component against symlinks before creating `dst_dir`."""
    dst = pathlib.Path(dst_dir)
    _check_no_symlink_loop(dst)
    dst_abs = pathlib.Path(os.path.abspath(str(dst)))
    if root is not None:
        root_real, rel = _resolve_relative_to_root(dst, root, ctx)
        _check_raw_dotdot_symlinks(dst, ctx)
        walk = root_real
        for part in rel.parts:
            walk = walk / part
            _check_no_symlink_loop(walk)
            if walk.is_symlink():
                raise ValueError(f"{ctx}: destination directory traverses symlink: {walk}")
        dst.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or not dst.is_dir():
            raise ValueError(f"{ctx}: destination path is not a regular directory: {dst}")
        try:
            dst.resolve().relative_to(root_real)
        except (ValueError, RuntimeError, OSError) as exc:
            raise ValueError(f"{ctx}: destination directory {dst} escapes output root {root}") from exc
        return dst

    _check_raw_dotdot_symlinks(dst, ctx)
    _walk_check_no_symlinks(dst_abs, ctx, allow_macos_os_root=True)
    dst.mkdir(parents=True, exist_ok=True)
    if (dst.is_symlink() and not _is_macos_os_root_symlink(dst_abs)) or not dst.is_dir():
        raise ValueError(f"{ctx}: destination path is not a regular directory: {dst}")
    return dst


def assert_safe_output_file(
    path: pathlib.Path,
    ctx: str,
    root: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Validate every ancestor and the leaf against symlinks before creating parent directories."""
    p = pathlib.Path(path)
    _check_no_symlink_loop(p)
    if p.is_symlink():
        raise ValueError(f"{ctx}: refusing to write through destination symlink: {p}")
    p_abs = pathlib.Path(os.path.abspath(str(p)))
    if root is not None:
        root_real, rel = _resolve_relative_to_root(p, root, ctx)
        if not rel.parts:
            raise ValueError(f"{ctx}: destination file path cannot equal output root {root}: {p}")
        _check_raw_dotdot_symlinks(p, ctx)
        walk = root_real
        for part in rel.parts:
            walk = walk / part
            _check_no_symlink_loop(walk)
            if walk.is_symlink():
                raise ValueError(f"{ctx}: destination path traverses symlink: {walk}")
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.parent.is_dir():
            raise ValueError(f"{ctx}: destination parent is not a directory: {p.parent}")
        try:
            p.parent.resolve().relative_to(root_real)
        except (ValueError, RuntimeError, OSError) as exc:
            raise ValueError(f"{ctx}: destination parent {p.parent} escapes output root {root}") from exc
        if p.is_symlink():
            raise ValueError(f"{ctx}: refusing to write through destination symlink: {p}")
        return p

    _check_raw_dotdot_symlinks(p, ctx)
    _walk_check_no_symlinks(p_abs.parent, ctx, allow_macos_os_root=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    if (p.parent.is_symlink() and not _is_macos_os_root_symlink(p_abs.parent)) or not p.parent.is_dir():
        raise ValueError(f"{ctx}: destination parent is not a regular directory: {p.parent}")
    _check_no_symlink_loop(p)
    if p.is_symlink():
        raise ValueError(f"{ctx}: refusing to write through destination symlink: {p}")
    return p


def copy_file_contained_atomic(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    rel_name: str,
    ctx: str,
    *,
    allowed_snapshot_subdirs: tuple[str, ...] = (),
    skip_if_same: bool = False,
) -> bool:
    """Copy `src_dir/rel_name` -> `dst_dir/rel_name` with strict source/dest symlink checks and atomic replace.

    Returns False without writing if the source path fails containment validation (e.g. a non-HF-snapshot
    symlink escaping `src_dir`). Raises `ValueError` if `dst_dir` or any destination path component is a
    symlink or escapes `dst_dir`.
    """
    assert_safe_output_dir(dst_dir, ctx)
    v_errs: list[str] = []
    safe_src = validate_safe_rel_path(
        src_dir,
        rel_name,
        ctx,
        v_errs,
        allowed_snapshot_subdirs=allowed_snapshot_subdirs,
    )
    if safe_src is None or not safe_src.is_file():
        return False

    posix_p = pathlib.PurePosixPath(rel_name)
    dst_dir_res = dst_dir.resolve()
    walk_p = dst_dir
    for part in posix_p.parts[:-1]:
        walk_p = walk_p / part
        if walk_p.is_symlink():
            raise ValueError(f"{ctx}: destination subdirectory must not be a symlink: {walk_p}")
    dst_p = dst_dir / pathlib.Path(*posix_p.parts)
    if dst_p.is_symlink():
        raise ValueError(f"{ctx}: refusing to write through destination symlink: {dst_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst_p.parent.resolve().relative_to(dst_dir_res)
    except (ValueError, RuntimeError, OSError) as exc:
        raise ValueError(f"{ctx}: destination path escapes output directory {dst_dir}: {rel_name!r}") from exc
    if dst_p.is_symlink():
        raise ValueError(f"{ctx}: refusing to write through destination symlink: {dst_p}")
    if skip_if_same and dst_p.exists() and safe_src.resolve() == dst_p.resolve():
        return True

    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst_p.parent,
            prefix=f".{dst_p.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = pathlib.Path(tf.name)
            with open(safe_src, "rb") as sf:
                shutil.copyfileobj(sf, tf, length=1 << 20)
        shutil.copystat(safe_src, tmp_path)
        if dst_p.is_symlink():
            raise ValueError(f"{ctx}: refusing to write through destination symlink: {dst_p}")
        os.replace(tmp_path, dst_p)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return True


def is_hf_hub_snapshot_blob(
    mdir_res: pathlib.Path,
    cand: pathlib.Path,
    *,
    mdir: pathlib.Path | None = None,
    allowed_snapshot_subdirs: tuple[str, ...] = (),
) -> bool:
    """Allow canonical Hugging Face Hub cache symlinks:
    - 1-hop (classic / git files): `<cache>/<repo>/snapshots/<rev>/[<subdir>/]<file> -> ../../blobs/<etag>`
    - 2-hop (`huggingface_hub >= 2.x` shared Xet blob store):
      `<cache>/<repo>/snapshots/<rev>/[<subdir>/]<file> -> ../../blobs/<etag> -> ../../blobs/<2-hex>/<64-hex>`
      where `<cache>/blobs/.huggingface-shared-blobs` is a regular marker file.

    Rejects symlinked interior subdirectories, external hop targets, and non-regular files so
    symlink-escape attacks stay fail-closed, while allowing the caller's unresolved `mdir` root
    itself to be a symlink pointing to a Hub snapshot.
    """
    if not cand.is_symlink():
        return False
    if mdir_res.parent.name == "snapshots":
        snapshot_dir = mdir_res
    elif mdir_res.name in allowed_snapshot_subdirs and mdir_res.parent.parent.name == "snapshots":
        snapshot_dir = mdir_res.parent
        if (snapshot_dir / mdir_res.name).is_symlink():
            return False
    else:
        return False

    try:
        if mdir is not None:
            _check_no_symlink_loop(mdir)
        _check_no_symlink_loop(cand)
        # Reject any symlinked interior directory strictly inside `mdir` (between `mdir` and `cand`),
        # without rejecting when the caller's unresolved `mdir` root itself is a symlink to the snapshot.
        cur_res = cand.parent.resolve()
        cur_res.relative_to(snapshot_dir)
        if mdir is not None:
            mdir_abs = pathlib.Path(os.path.abspath(str(mdir)))
            cand_abs = pathlib.Path(os.path.abspath(str(cand)))
            rel_parent = cand_abs.parent.relative_to(mdir_abs)
            walk_p = mdir_abs
            for part in rel_parent.parts:
                walk_p = walk_p / part
                if walk_p.is_symlink():
                    return False
        else:
            cur = cand.parent
            while True:
                if cur.resolve() == mdir_res:
                    break
                if cur.is_symlink():
                    return False
                if cur.resolve() == snapshot_dir:
                    break
                parent = cur.parent
                if parent == cur:
                    return False
                cur = parent

        repo_dir = snapshot_dir.parent.parent
        repo_blobs_raw = repo_dir / "blobs"
        if repo_blobs_raw.is_symlink() or not repo_blobs_raw.is_dir():
            return False
        repo_blobs_res = repo_blobs_raw.resolve()
        hop1_target = os.readlink(cand)
        hop1 = pathlib.Path(os.path.normpath(os.path.join(str(cur_res), hop1_target)))
        if hop1.parent.resolve() != repo_blobs_res:
            return False
        # 1-hop classic HF Hub blob: regular file directly under `<repo>/blobs/`
        if not hop1.is_symlink():
            return hop1.is_file() and cand.resolve() == hop1.resolve()
        # 2-hop `huggingface_hub >= 2.x` shared Xet blob store: `<cache>/blobs/<2-hex>/<64-hex>`
        shared_blobs_raw = repo_dir.parent / "blobs"
        marker = shared_blobs_raw / ".huggingface-shared-blobs"
        if (
            shared_blobs_raw.is_symlink()
            or not shared_blobs_raw.is_dir()
            or marker.is_symlink()
            or not marker.is_file()
        ):
            return False
        shared_blobs_res = shared_blobs_raw.resolve()
        hop2_target = os.readlink(hop1)
        hop2 = pathlib.Path(os.path.normpath(os.path.join(str(repo_blobs_res), hop2_target)))
        if hop2.is_symlink() or not hop2.is_file():
            return False
        prefix_dir = hop2.parent
        if prefix_dir.is_symlink() or prefix_dir.parent.resolve() != shared_blobs_res:
            return False
        if not re.fullmatch(r"[0-9a-f]{2}", prefix_dir.name):
            return False
        if not re.fullmatch(r"[0-9a-f]{64}", hop2.name) or not hop2.name.startswith(prefix_dir.name):
            return False
        return cand.resolve() == hop2.resolve()
    except (OSError, ValueError, RuntimeError):
        return False


def validate_safe_rel_path(
    mdir: pathlib.Path,
    rel_name: str,
    ctx: str,
    errors: list[str],
    *,
    allowed_snapshot_subdirs: tuple[str, ...] = (),
) -> pathlib.Path | None:
    """Reject absolute paths, path traversal (`..`), backslashes, NUL bytes, symlink loops, and escapes."""
    if not isinstance(rel_name, str) or not rel_name or "\x00" in rel_name or "\\" in rel_name:
        errors.append(f"{ctx}: unsafe shard path {rel_name!r}")
        return None
    posix_p = pathlib.PurePosixPath(rel_name)
    if posix_p.is_absolute() or rel_name.startswith("/") or ".." in posix_p.parts:
        errors.append(f"{ctx}: path traversal or absolute shard path rejected: {rel_name!r}")
        return None
    cand = mdir / pathlib.Path(*posix_p.parts)
    try:
        _check_no_symlink_loop(mdir)
        mdir_res = mdir.resolve()
    except (ValueError, RuntimeError, OSError) as exc:
        errors.append(f"{ctx}: unresolvable checkpoint directory {mdir}: {exc}")
        return None
    try:
        _check_no_symlink_loop(cand)
    except ValueError as exc:
        errors.append(f"{ctx}: symlink loop rejected for {rel_name!r}: {exc}")
        return None
    try:
        cand.resolve().relative_to(mdir_res)
    except (RuntimeError, OSError) as exc:
        errors.append(f"{ctx}: symlink loop or unresolvable shard path rejected: {rel_name!r} ({exc})")
        return None
    except ValueError:
        if not is_hf_hub_snapshot_blob(
            mdir_res, cand, mdir=mdir, allowed_snapshot_subdirs=allowed_snapshot_subdirs
        ):
            errors.append(f"{ctx}: shard path escapes checkpoint directory: {rel_name!r}")
            return None
    return cand


def require_safe_rel_path(
    mdir: pathlib.Path,
    rel_name: str,
    ctx: str,
    *,
    allowed_snapshot_subdirs: tuple[str, ...] = (),
) -> pathlib.Path:
    """Fail-closed wrapper around `validate_safe_rel_path` raising `ValueError` on violation."""
    errs: list[str] = []
    cand = validate_safe_rel_path(
        mdir, rel_name, ctx, errs, allowed_snapshot_subdirs=allowed_snapshot_subdirs
    )
    if errs or cand is None:
        raise ValueError("; ".join(errs) if errs else f"{ctx}: unsafe path {rel_name!r}")
    return cand


def assert_contained_file(
    mdir: pathlib.Path,
    rel_name: str,
    ctx: str,
    *,
    allowed_snapshot_subdirs: tuple[str, ...] = (),
) -> pathlib.Path | None:
    """Return contained path if `rel_name` exists (or is a symlink) inside `mdir`, else `None`.

    Raises `ValueError` if `rel_name` is unsafe, a dangling escape, or a non-HF-blob symlink escape.
    """
    cand = require_safe_rel_path(
        mdir, rel_name, ctx, allowed_snapshot_subdirs=allowed_snapshot_subdirs
    )
    if not cand.exists() and not cand.is_symlink():
        return None
    if not cand.is_file():
        return None
    return cand


def collect_provenance_py_files(
    pkg_dir: pathlib.Path,
    rel_entries: Iterable[str],
    *,
    optional_packages: Iterable[str] = ("_core",),
    exclude_rel_paths: Iterable[str] = (),
) -> list[pathlib.Path]:
    """Resolve module or package relative paths under `pkg_dir` into a sorted `.py` file list."""
    out, missing, seen = [], [], set()
    excluded = {str(e).strip().replace("\\", "/") for e in exclude_rel_paths if str(e).strip()}

    def _add(p: pathlib.Path) -> None:
        if "__pycache__" in p.parts or p in seen:
            return
        if excluded and p.relative_to(pkg_dir).as_posix() in excluded:
            return
        seen.add(p)
        out.append(p)

    for opt in optional_packages:
        opt_dir = pkg_dir / opt
        if opt_dir.is_dir() and (opt_dir / "__init__.py").is_file():
            for sub in sorted(opt_dir.rglob("*.py")):
                _add(sub)
    for entry in rel_entries:
        p = pkg_dir / entry
        if p.is_file():
            _add(p)
            continue
        pkg_cand = p.with_suffix("") if p.suffix == ".py" else p
        if pkg_cand.is_dir() and (pkg_cand / "__init__.py").is_file():
            for sub in sorted(pkg_cand.rglob("*.py")):
                _add(sub)
            continue
        missing.append(entry)
    if missing:
        raise FileNotFoundError(f"Missing UTQ source files for provenance hash: {missing}")
    return out


def assert_non_symlink_subdir(
    mdir: pathlib.Path,
    name: str,
    ctx: str,
    *,
    allow_env_hint: bool = True,
) -> pathlib.Path | None:
    """Validate an immediate subdirectory `mdir / name` is not a symlink and stays within `mdir`."""
    cand = mdir / name
    if cand.is_symlink():
        hint = (
            "(pass explicit base_dir or UTQ_BASE_MODEL_DIR for external base checkpoints)."
            if allow_env_hint
            else "(pass explicit base_dir for external base checkpoints)."
        )
        raise ValueError(f"Bundled overlay directory {cand} must not be a symlink {hint}")
    if not cand.is_dir():
        return None
    try:
        _check_no_symlink_loop(mdir)
        _check_no_symlink_loop(cand)
        mdir_res = mdir.resolve()
        cand_res = cand.resolve()
        cand_res.relative_to(mdir_res)
    except (ValueError, RuntimeError, OSError) as exc:
        raise ValueError(
            f"{ctx}: directory {cand} escapes or cannot be resolved under checkpoint root {mdir}: {exc}"
        ) from exc
    return cand


def is_regular_file_or_symlink(path: pathlib.Path) -> bool:
    """Return True if `path` exists as a regular file or symlink (including dangling symlinks)."""
    try:
        mode = path.lstat().st_mode
    except OSError:
        return False
    return stat.S_ISREG(mode) or stat.S_ISLNK(mode)


def same_dir_path(a: pathlib.Path, b: pathlib.Path) -> bool:
    """Return True if `a` and `b` refer to the same directory (handling symlinks and case-insensitive FS)."""
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


__all__ = [
    "MAX_SAFETENSORS_HEADER_BYTES", "assert_contained_file", "assert_non_symlink_subdir",
    "assert_safe_output_dir", "assert_safe_output_file", "atomic_write_binary_stream",
    "collect_provenance_py_files", "copy_file_contained_atomic", "is_hf_hub_snapshot_blob",
    "is_regular_file_or_symlink", "parse_strict_int", "read_safetensors_header",
    "require_safe_rel_path", "same_dir_path", "validate_safe_rel_path", "write_json_atomic",
]
