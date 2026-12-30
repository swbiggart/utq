# SPDX-License-Identifier: Apache-2.0
"""Notice bundling, complete-checkpoint metadata copying, passthrough streaming, and MoE/visual helpers."""
from __future__ import annotations

import json
import pathlib
from typing import Any, Callable

from .._core.model_specs import (
    is_replaced_by_utq as _is_replaced_by_utq,
    is_visual_key,
)
from .._core.paths import (
    assert_contained_file,
    assert_safe_output_dir,
    copy_file_contained_atomic,
    read_safetensors_header,
    require_safe_rel_path,
    validate_safe_rel_path,
    write_json_atomic,
)
from .._core.shard import (
    copy_model_metadata_files,
    extract_auto_map_module_files as _extract_auto_map_module_files,  # noqa: F401
)
from .._core.target_coverage import select_unindexed_safetensors
from .constants import (
    UTQ_ALIGN,
    UTQ_COMPLETE_META_FILES,
    UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
    UTQ_MIN_READER_VERSION,
    UTQ_STREAM_CHUNK,
)
from .writer import TensorWriteSpec, write_aligned_safetensors_streaming


def bundle_upstream_notices(src_model_dir: str | pathlib.Path, out_dir: str | pathlib.Path) -> list[str]:
    """Copy upstream model LICENSE* / NOTICE* verbatim (fail closed if missing or unsafe)."""
    src = pathlib.Path(src_model_dir)
    dst = assert_safe_output_dir(pathlib.Path(out_dir), "bundle_upstream_notices")
    copied: list[str] = []
    for cand in sorted(src.iterdir()):
        if not cand.is_file():
            continue
        upper = cand.name.upper()
        if upper.startswith("LICENSE") or upper.startswith("NOTICE") or upper == "MODEL_LICENSE":
            if copy_file_contained_atomic(src, dst, cand.name, "bundle_upstream_notices", skip_if_same=True):
                copied.append(cand.name)
    if not any(c.upper().startswith("LICENSE") or c.upper() == "MODEL_LICENSE" for c in copied):
        raise FileNotFoundError(
            f"Refusing to publish UTQ artifact without verbatim upstream LICENSE from {src}"
        )
    return copied


def _make_file_range_streamer(src_path: pathlib.Path, abs_start: int, nbytes: int) -> Callable[[Any], int]:
    def _write(dst_f: Any) -> int:
        rem = nbytes
        written = 0
        with open(src_path, "rb") as sf:
            sf.seek(abs_start)
            while rem > 0:
                chunk = sf.read(min(UTQ_STREAM_CHUNK, rem))
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {src_path} at offset {abs_start + written}")
                dst_f.write(chunk)
                n = len(chunk)
                rem -= n
                written += n
        return written

    return _write


_is_visual_tensor_name = is_visual_key


def _stamp_complete_config_json(
    cfg_path: pathlib.Path,
    *,
    has_visual_weights: bool,
    ple_embedding_dtype: str | None = None,
    min_reader_version: int = UTQ_MIN_READER_VERSION,
    required_features: list[str] | None = None,
) -> dict[str, Any]:
    """Stamp UTQ `quantization_config` (and clean text-only CausalLM arch) into output `config.json` ONLY."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path} must decode to a JSON object")

    qcfg: dict[str, Any] = {
        "quant_method": "utq",
        "format": "utq.v1",
        "min_reader_version": int(min_reader_version),
        "packaging_mode": "complete",
    }
    if required_features:
        qcfg["required_features"] = list(required_features)
    cfg["quantization_config"] = qcfg

    if ple_embedding_dtype:
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"]["ple_embedding_dtype"] = str(ple_embedding_dtype)
        else:
            cfg["ple_embedding_dtype"] = str(ple_embedding_dtype)

    if not has_visual_weights and isinstance(cfg.get("text_config"), dict):
        archs = cfg.get("architectures")
        if isinstance(archs, list) and any(
            isinstance(a, str) and a.endswith("ForConditionalGeneration") for a in archs
        ):
            new_archs: list[Any] = []
            promoted = False
            for a in archs:
                if isinstance(a, str) and a.endswith("ForConditionalGeneration"):
                    new_archs.append(a[: -len("ForConditionalGeneration")] + "ForCausalLM")
                    promoted = True
                else:
                    new_archs.append(a)
            if promoted:
                cfg["architectures"] = new_archs
                cfg["language_model_only"] = True

    write_json_atomic(cfg_path, cfg)
    return cfg


def _copy_complete_metadata_files(src_dir: pathlib.Path, out_dir: pathlib.Path) -> list[str]:
    return copy_model_metadata_files(
        src_dir, out_dir, context="complete_from", filenames=UTQ_COMPLETE_META_FILES
    )


def _collect_passthrough_source_groups(
    base_dir: pathlib.Path,
    quantized_prefixes: set[str],
    exclude_prefixes: list[str] | None = None,
    exclude_key_fn: Callable[[str], bool] | None = None,
    transform_fn: Callable[[str, pathlib.Path, int, int, str, list[int]], list[TensorWriteSpec] | None] | None = None,
) -> list[tuple[bool, int, list[TensorWriteSpec]]]:
    """Scan `base_dir` headers and return per-source-shard `(is_pure, total_bytes, specs)` groups."""
    excl = tuple(exclude_prefixes or ())
    idx_p = assert_contained_file(base_dir, "model.safetensors.index.json", "complete_from")
    shard_to_keys: dict[str, list[str]] = {}
    if idx_p is not None:
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        for k, sname in sorted(wmap.items()):
            shard_to_keys.setdefault(str(sname), []).append(str(k))
    else:
        for sname in select_unindexed_safetensors(base_dir):
            safe_sp = require_safe_rel_path(base_dir, sname, "complete_from")
            hdr, _, _ = read_safetensors_header(safe_sp)
            shard_to_keys[safe_sp.name] = sorted(k for k in hdr if k != "__metadata__")

    groups: list[tuple[bool, int, list[TensorWriteSpec]]] = []
    for sname in sorted(shard_to_keys):
        v_errs: list[str] = []
        sp = validate_safe_rel_path(base_dir, sname, "complete_from", v_errs)
        if sp is None:
            raise ValueError("; ".join(v_errs))
        if not sp.is_file():
            raise FileNotFoundError(f"Base shard missing while assembling passthrough weights: {sp}")
        hdr, data_start, _ = read_safetensors_header(sp)
        total_in_shard = sum(1 for k in hdr if k != "__metadata__")
        kept_entries: list[tuple[int, TensorWriteSpec]] = []
        for tname in shard_to_keys[sname]:
            if any(tname.startswith(ep) for ep in excl):
                continue
            if exclude_key_fn is not None and exclude_key_fn(tname):
                continue
            if _is_replaced_by_utq(tname, quantized_prefixes):
                continue
            tinfo = hdr.get(tname)
            if tinfo is None:
                raise KeyError(f"Base tensor {tname!r} missing from {sp}")
            offs = tinfo["data_offsets"]
            start_off, end_off = int(offs[0]), int(offs[1])
            nbytes = end_off - start_off
            t_dtype = str(tinfo["dtype"])
            t_shape = [int(d) for d in tinfo["shape"]]
            transformed = (
                transform_fn(tname, sp, data_start + start_off, nbytes, t_dtype, t_shape)
                if transform_fn is not None
                else None
            )
            if transformed is not None:
                for tspec in transformed:
                    kept_entries.append((start_off, tspec))
            else:
                kept_entries.append(
                    (
                        start_off,
                        TensorWriteSpec(
                            name=tname,
                            dtype=t_dtype,
                            shape=t_shape,
                            source=_make_file_range_streamer(sp, data_start + start_off, nbytes),
                        ),
                    )
                )
        if not kept_entries:
            continue
        kept_entries.sort(key=lambda item: item[0])
        specs = [spec for _, spec in kept_entries]
        is_pure = len(specs) == total_in_shard
        groups.append((is_pure, sum(s.nbytes for s in specs), specs))
    return groups


def _stream_passthrough_shards(
    base_dir: pathlib.Path,
    out_dir: pathlib.Path,
    quantized_prefixes: set[str],
    exclude_prefixes: list[str] | None = None,
    base_manifest_sha: str | None = None,
    max_shard_bytes: int = UTQ_MAX_PASSTHROUGH_SHARD_BYTES,
    exclude_key_fn: Callable[[str], bool] | None = None,
    transform_fn: Callable[[str, pathlib.Path, int, int, str, list[int]], list[TensorWriteSpec] | None] | None = None,
) -> list[tuple[pathlib.Path, list[str]]]:
    """Stream unquantized tensors into 16 KB-aligned passthrough shard(s) bounded by `max_shard_bytes`."""
    if int(max_shard_bytes) <= 0:
        raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
    groups = _collect_passthrough_source_groups(
        base_dir,
        quantized_prefixes=quantized_prefixes,
        exclude_prefixes=exclude_prefixes,
        exclude_key_fn=exclude_key_fn,
        transform_fn=transform_fn,
    )
    if not groups:
        return []

    total_bytes = sum(gb for _, gb, _ in groups)
    bins: list[list[TensorWriteSpec]] = []
    if total_bytes <= max_shard_bytes:
        bins.append([spec for _, _, gspecs in groups for spec in gspecs])
    else:
        cur_bin: list[TensorWriteSpec] = []
        cur_bytes = 0
        for is_pure, gbytes, gspecs in groups:
            if is_pure and gbytes <= max_shard_bytes and gbytes >= max_shard_bytes // 2:
                if cur_bin:
                    bins.append(cur_bin)
                    cur_bin = []
                    cur_bytes = 0
                bins.append(list(gspecs))
                continue
            for spec in gspecs:
                nb = spec.nbytes
                if cur_bin and cur_bytes + nb > max_shard_bytes:
                    bins.append(cur_bin)
                    cur_bin = []
                    cur_bytes = 0
                cur_bin.append(spec)
                cur_bytes += nb
        if cur_bin:
            bins.append(cur_bin)

    meta: dict[str, str] = {
        "schema_version": "utq.v1",
        "min_reader_version": str(UTQ_MIN_READER_VERSION),
        "utq_role": "passthrough",
    }
    if base_manifest_sha:
        meta["base_manifest_sha256"] = base_manifest_sha

    n_bins = len(bins)
    emitted: list[tuple[pathlib.Path, list[str]]] = []
    emitted_names: set[str] = set()
    for idx, bspecs in enumerate(bins, start=1):
        fname = (
            "model-utq-passthrough.safetensors"
            if n_bins == 1
            else f"model-utq-passthrough-{idx:05d}-of-{n_bins:05d}.safetensors"
        )
        out_path = out_dir / fname
        write_aligned_safetensors_streaming(out_path, bspecs, metadata=meta, align=UTQ_ALIGN)
        emitted.append((out_path, sorted(s.name for s in bspecs)))
        emitted_names.add(fname)

    # Remove stale passthrough shards from prior finalize runs (e.g., single -> multi-shard switch)
    for old_sp in sorted(out_dir.glob("model-utq-passthrough*.safetensors")):
        if old_sp.name not in emitted_names:
            old_sp.unlink(missing_ok=True)
    return emitted


def _stream_passthrough_shard(
    base_dir: pathlib.Path,
    out_shard: pathlib.Path,
    quantized_prefixes: set[str],
    exclude_prefixes: list[str] | None = None,
    base_manifest_sha: str | None = None,
) -> list[str]:
    """Stream all unquantized tensors from `base_dir` into a single 16 KB-aligned passthrough shard."""
    groups = _collect_passthrough_source_groups(
        base_dir, quantized_prefixes=quantized_prefixes, exclude_prefixes=exclude_prefixes
    )
    specs = [spec for _, _, gspecs in groups for spec in gspecs]
    if not specs:
        return []
    meta: dict[str, str] = {
        "schema_version": "utq.v1",
        "min_reader_version": str(UTQ_MIN_READER_VERSION),
        "utq_role": "passthrough",
    }
    if base_manifest_sha:
        meta["base_manifest_sha256"] = base_manifest_sha
    write_aligned_safetensors_streaming(out_shard, specs, metadata=meta, align=UTQ_ALIGN)
    return sorted(s.name for s in specs)
