# SPDX-License-Identifier: Apache-2.0
"""Shared stdlib-only shard identity, rate-map parsing, Hessian fingerprinting, and atomic I/O."""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
from typing import Any, Iterable

from .geometry import BPW_STR_TO_RX2
from .paths import (
    assert_contained_file,
    assert_safe_output_dir,
    copy_file_contained_atomic,
    is_hf_hub_snapshot_blob,
    read_safetensors_header,
    require_safe_rel_path,
)
from .shard_prov import (
    AuxShardProvenance,
    LayerShardAccumulator,
    ShardProvenance,
    format_float_meta,
    format_seed_hex,
    link_or_copy_atomic,
    save_to_pool,
    try_resume_or_pool_shard,
    verify_pool_shard_integrity,
    write_text_atomic,
)
from .target_coverage import select_unindexed_safetensors

MODEL_METADATA_FILES: tuple[str, ...] = (
    "config.json",
    "configuration.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "tiktoken.model",
    "tekken.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
)


def extract_auto_map_module_files(
    src_dir: pathlib.Path,
    json_filenames: Iterable[str] | None = None,
) -> list[str]:
    """Return local top-level `*.py` files referenced by `auto_map` across metadata JSONs."""
    seed_modules: list[str] = []
    seen_seeds: set[str] = set()

    def _add_ref(val: Any) -> None:
        if isinstance(val, (list, tuple)):
            for item in val:
                _add_ref(item)
            return
        if not isinstance(val, str):
            return
        ref = val.strip()
        if not ref or "--" in ref:
            return
        mod = ref.split(".", 1)[0].strip()
        if mod and mod.isidentifier() and mod not in seen_seeds:
            seen_seeds.add(mod)
            seed_modules.append(mod)

    def _walk_auto_maps(node: Any) -> None:
        if isinstance(node, dict):
            amap = node.get("auto_map")
            if isinstance(amap, dict):
                for v in amap.values():
                    _add_ref(v)
            for k, v in node.items():
                if k != "auto_map":
                    _walk_auto_maps(v)
        elif isinstance(node, list):
            for item in node:
                _walk_auto_maps(item)

    scan_names = (
        [str(fn) for fn in json_filenames if str(fn).endswith(".json")]
        if json_filenames is not None
        else [fn for fn in MODEL_METADATA_FILES if fn.endswith(".json")]
    )
    for fname in scan_names:
        jp = src_dir / fname
        if not jp.is_file():
            continue
        try:
            _walk_auto_maps(json.loads(jp.read_text(encoding="utf-8")))
        except Exception:
            continue

    src_root = src_dir.resolve()
    allowed: set[str] = set()
    queue: list[str] = [f"{m}.py" for m in seed_modules]
    while queue:
        fname = queue.pop(0)
        if fname in allowed or fname.startswith("."):
            continue
        src_p = src_dir / fname
        if not src_p.is_file():
            continue
        try:
            if src_p.resolve().parent != src_root and not is_hf_hub_snapshot_blob(src_root, src_p, mdir=src_dir):
                continue
        except OSError:
            continue
        allowed.add(fname)
        try:
            tree = ast.parse(src_p.read_text(encoding="utf-8"), filename=fname)
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if node.module:
                    rel_mod = node.module.split(".", 1)[0]
                    if rel_mod.isidentifier():
                        cand = f"{rel_mod}.py"
                        if cand not in allowed and (src_dir / cand).is_file():
                            queue.append(cand)
                else:
                    for alias in node.names:
                        if alias.name.isidentifier():
                            cand = f"{alias.name}.py"
                            if cand not in allowed and (src_dir / cand).is_file():
                                queue.append(cand)
    return sorted(allowed)


def derive_layer_su_seed(seed: int, layer_idx: int, tag: str) -> int:
    """Derive deterministic per-layer `s_u` sign-vector seed."""
    key_h = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little")
    return (int(seed) ^ (int(layer_idx) * 0x9E3779B9) ^ key_h) & 0xFFFFFFFF


def derive_aux_su_seed(seed: int, prefix: str) -> int:
    """Derive deterministic auxiliary (`embed_tokens` / `lm_head`) `s_u` sign-vector seed."""
    key_h = int.from_bytes(hashlib.sha256(prefix.encode("utf-8")).digest()[:4], "little")
    return (int(seed) ^ 0xA5A55A5A ^ key_h) & 0xFFFFFFFF


def copy_model_metadata_files(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    context: str = "copy_model_metadata_files",
    filenames: Iterable[str] | None = None,
) -> list[str]:
    """Copy standard model/VLM metadata & `auto_map` modules with symlink containment and atomic replace."""
    assert_safe_output_dir(dst_dir, context)
    copied: list[str] = []
    seen: set[str] = set()
    for name in (MODEL_METADATA_FILES if filenames is None else filenames):
        if name in seen:
            continue
        if copy_file_contained_atomic(src_dir, dst_dir, name, context, skip_if_same=True):
            copied.append(name)
            seen.add(name)
    for py_name in extract_auto_map_module_files(src_dir, json_filenames=copied):
        if py_name in seen:
            continue
        if copy_file_contained_atomic(src_dir, dst_dir, py_name, context, skip_if_same=True):
            copied.append(py_name)
            seen.add(py_name)
    return copied


def file_sample_hash(path: pathlib.Path, h: Any) -> None:
    """Fast O(1) sampled content hash over size + head/mid/tail 64 KiB chunks."""
    sz = int(path.stat().st_size)
    h.update(f"{path.name}:{sz}\n".encode("utf-8"))
    chunk = 65536
    with open(path, "rb") as f:
        if sz <= chunk * 3:
            h.update(f.read())
        else:
            h.update(f.read(chunk))
            f.seek(sz // 2)
            h.update(f.read(chunk))
            f.seek(max(0, sz - chunk))
            h.update(f.read(chunk))


def sha256_file_cached(
    path: pathlib.Path,
    *,
    cache: dict[tuple[str, int, int], str] | None = None,
) -> str:
    """Compute exact streaming full-file SHA-256 (optionally cached per `(resolved, size, mtime_ns)`)."""
    st = path.stat()
    key = (str(path.resolve()), int(st.st_size), int(st.st_mtime_ns))
    if cache is not None and key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if cache is not None:
        cache[key] = digest
    return digest


def sha256_file_short(path: pathlib.Path, n_hex: int = 16) -> str:
    return sha256_file_cached(path)[:n_hex]


def _scan_checkpoint_shard_keys(model_dir: pathlib.Path) -> dict[str, list[str]]:
    """Map relative weight shard filenames in `model_dir` to their sorted tensor key lists."""
    idx_p = assert_contained_file(model_dir, "model.safetensors.index.json", "weight_content_fingerprint")
    shard_map: dict[str, list[str]] = {}
    if idx_p is not None:
        raw = json.loads(idx_p.read_text(encoding="utf-8"))
        wmap = raw.get("weight_map") if isinstance(raw, dict) else None
        if isinstance(wmap, dict) and wmap:
            for tname, sname in sorted(wmap.items()):
                shard_map.setdefault(str(sname), []).append(str(tname))
            return shard_map
    for sname in select_unindexed_safetensors(model_dir):
        safe_sp = require_safe_rel_path(model_dir, sname, "weight_content_fingerprint")
        if safe_sp.is_file():
            hdr, _, _ = read_safetensors_header(safe_sp)
            shard_map[safe_sp.name] = sorted(k for k in hdr if k != "__metadata__")
    if shard_map:
        return shard_map
    for bp in sorted(model_dir.glob("*.bin")):
        safe_bp = require_safe_rel_path(model_dir, bp.name, "weight_content_fingerprint")
        if safe_bp.is_file():
            shard_map[safe_bp.name] = []
    return shard_map


def layer_weight_content_fingerprint(
    model_dir: str | pathlib.Path,
    layer_idx: int,
    *,
    hash_cache: dict[tuple[str, int, int], str] | None = None,
    shard_map_cache: dict[str, list[str]] | None = None,
) -> str:
    """Compute exact streaming SHA-256 over the source weight shard(s) holding `layer_idx`."""
    mdir = pathlib.Path(model_dir)
    shard_map = shard_map_cache if shard_map_cache is not None else _scan_checkpoint_shard_keys(mdir)
    if not shard_map:
        return "empty"
    layer_rx = re.compile(rf"(?:^|\.)(?:layers|h|blocks|block)\.{int(layer_idx)}\.")
    matched = sorted(sn for sn, keys in shard_map.items() if any(layer_rx.search(k) for k in keys))
    selected = matched if matched else sorted(shard_map.keys())
    h = hashlib.sha256()
    for sname in selected:
        sp = require_safe_rel_path(mdir, sname, "weight_content_fingerprint")
        if not sp.is_file():
            raise FileNotFoundError(
                f"Base checkpoint shard {sname!r} missing while computing weight_content_fingerprint "
                f"for layer {layer_idx} in {mdir}"
            )
        digest = sha256_file_cached(sp, cache=hash_cache)
        h.update(f"{sname}:{sp.stat().st_size}:{digest}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def tensor_weight_content_fingerprint(
    model_dir: str | pathlib.Path,
    tensor_name: str,
    *,
    shard_map_cache: dict[str, list[str]] | None = None,
) -> str:
    """Compute exact streaming SHA-256 over the safetensors byte range of `tensor_name` (plus any scale companion)."""
    mdir = pathlib.Path(model_dir)
    shard_map = shard_map_cache if shard_map_cache is not None else _scan_checkpoint_shard_keys(mdir)
    if not shard_map:
        return "empty"
    key_to_shard: dict[str, str] = {}
    for sname, keys in shard_map.items():
        for k in keys:
            key_to_shard[k] = sname

    scale_cands = (
        f"{tensor_name}_scale_inv",
        tensor_name.replace(".weight", ".weight_scale_inv"),
        f"{tensor_name}.scale",
        tensor_name.replace(".weight", ".scale"),
        f"{tensor_name}_scale",
        tensor_name.replace(".weight", ".weight_scale"),
        tensor_name.replace(".weight_packed", ".weight_scale"),
    )
    target_keys: list[str] = []
    if tensor_name in key_to_shard:
        target_keys.append(tensor_name)
    for sc in scale_cands:
        if sc != tensor_name and sc in key_to_shard and sc not in target_keys:
            target_keys.append(sc)
    if not target_keys:
        return "missing"

    h = hashlib.sha256()
    hdr_cache: dict[str, tuple[dict[str, Any], int, int]] = {}
    for tkey in target_keys:
        sname = key_to_shard[tkey]
        sp = require_safe_rel_path(mdir, sname, "weight_content_fingerprint")
        if not sp.is_file():
            return "missing"
        if sname not in hdr_cache:
            hdr_cache[sname] = read_safetensors_header(sp)
        hdr, data_start, fsize = hdr_cache[sname]
        tinfo = hdr.get(tkey)
        if not isinstance(tinfo, dict):
            return "missing"
        offs = tinfo.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2:
            raise ValueError(f"{sp}: invalid data_offsets for {tkey!r}")
        start, end = int(offs[0]), int(offs[1])
        if start < 0 or end < start or data_start + end > fsize:
            raise ValueError(f"{sp}: out-of-bounds data_offsets {[start, end]} for {tkey!r}")
        rem = end - start
        h.update(f"{tkey}:{tinfo.get('dtype')}:{tinfo.get('shape')}:{rem}\n".encode("utf-8"))
        with open(sp, "rb") as f:
            f.seek(data_start + start)
            while rem > 0:
                buf = f.read(min(1 << 20, rem))
                if not buf:
                    raise EOFError(f"Unexpected EOF hashing {tkey!r} from {sp}")
                h.update(buf)
                rem -= len(buf)
    return h.hexdigest()[:16]


def hessian_source_fingerprint(
    hessian_dir: pathlib.Path | None,
    layer_idx: int,
    shrink_alpha: float,
    *,
    hash_cache: dict[tuple[str, int, int], str] | None = None,
) -> str:
    """Compute a deterministic full-file SHA-256 16-hex fingerprint of the exact Hessian file(s) for `layer_idx`."""
    if hessian_dir is None:
        return "none"
    h = hashlib.sha256()
    h.update(f"shrink={format_float_meta(shrink_alpha)}\n".encode("utf-8"))
    pt_names = (
        f"layer_{layer_idx:03d}.pt",
        f"layer_{layer_idx:02d}.pt",
        f"layer_{layer_idx}.pt",
        f"L{layer_idx:03d}_hessians.pt",
        f"L{layer_idx:02d}_hessians.pt",
        f"L{layer_idx}_hessians.pt",
    )
    for name in pt_names:
        cand = hessian_dir / name
        if cand.is_file():
            h.update(b"pt\n")
            digest = sha256_file_cached(cand, cache=hash_cache)
            h.update(f"{cand.name}:{cand.stat().st_size}:{digest}\n".encode("utf-8"))
            return h.hexdigest()[:16]

    hits_p = hessian_dir / f"L{layer_idx:02d}_hits_u64.bin"
    gu_p = hessian_dir / f"L{layer_idx:02d}_gu_f64.bin"
    dn_p = hessian_dir / f"L{layer_idx:02d}_dn_f64.bin"
    if hits_p.is_file() and (gu_p.is_file() or dn_p.is_file()):
        h.update(b"bin_f64\n")
        for bp in (hits_p, gu_p, dn_p):
            if bp.is_file():
                digest = sha256_file_cached(bp, cache=hash_cache)
                h.update(f"{bp.name}:{bp.stat().st_size}:{digest}\n".encode("utf-8"))
        return h.hexdigest()[:16]
    return "missing"


def parse_bpw_map(bpw_spec: str, layer_ids: list[int]) -> dict[int, int]:
    """Parse explicit bpw (`1.0..8.0` in `0.5` steps) or range map (`0-3:3.5,4-35:2.5,36-39:3.0`)."""

    def to_bpw_x2(tok: str) -> int:
        s = tok.strip()
        if s not in BPW_STR_TO_RX2:
            raise ValueError(
                f"Invalid bpw {tok!r}; expected an exact half-bit value in "
                "{1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0}"
            )
        return BPW_STR_TO_RX2[s]

    if not bpw_spec or not bpw_spec.strip():
        raise ValueError("bpw specification must not be empty")
    if ":" not in bpw_spec and "," not in bpw_spec:
        rx2 = to_bpw_x2(bpw_spec)
        return {lid: rx2 for lid in layer_ids}

    out: dict[int, int] = {}
    for seg in bpw_spec.split(","):
        seg = seg.strip()
        if not seg:
            raise ValueError(f"Invalid bpw map {bpw_spec!r}: empty segment")
        if ":" not in seg:
            raise ValueError(f"Invalid bpw map segment {seg!r}: expected RANGE:BPW")
        rng, rstr = seg.split(":", 1)
        rng = rng.strip()
        rx2 = to_bpw_x2(rstr)
        if "-" in rng:
            parts = rng.split("-")
            if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
                raise ValueError(f"Invalid layer range {rng!r} in bpw map {bpw_spec!r}")
            lo, hi = int(parts[0].strip()), int(parts[1].strip())
            if lo > hi:
                raise ValueError(f"Descending layer range {rng!r} in bpw map {bpw_spec!r} ({lo} > {hi})")
            for lid in range(lo, hi + 1):
                out[lid] = rx2
        else:
            if not rng.isdigit():
                raise ValueError(f"Invalid layer index {rng!r} in bpw map {bpw_spec!r}")
            out[int(rng)] = rx2
    missing = [lid for lid in layer_ids if lid not in out]
    if missing:
        raise ValueError(f"bpw map omitted layers: {missing[:10]}")
    return out


__all__ = [
    "AuxShardProvenance",
    "LayerShardAccumulator",
    "MODEL_METADATA_FILES",
    "ShardProvenance",
    "_scan_checkpoint_shard_keys",
    "copy_model_metadata_files",
    "derive_aux_su_seed",
    "derive_layer_su_seed",
    "extract_auto_map_module_files",
    "file_sample_hash",
    "format_float_meta",
    "format_seed_hex",
    "hessian_source_fingerprint",
    "layer_weight_content_fingerprint",
    "link_or_copy_atomic",
    "parse_bpw_map",
    "save_to_pool",
    "sha256_file_cached",
    "sha256_file_short",
    "tensor_weight_content_fingerprint",
    "try_resume_or_pool_shard",
    "verify_pool_shard_integrity",
    "write_text_atomic",
]
