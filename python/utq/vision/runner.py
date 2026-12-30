# SPDX-License-Identifier: Apache-2.0
"""Write a single aligned shard for the visual encoder and verify source identity."""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

from .._core.geometry import pad_up
from .._core.paths import (
    assert_contained_file, assert_safe_output_dir, is_regular_file_or_symlink, read_safetensors_header,
)
from .._core.shard import derive_aux_su_seed
from .._core.target_coverage import check_target_stats
from ..pack import (
    UTQ_BIT_ORDER, UTQ_MUL_CONST, TensorWriteSpec, checkpoint_fingerprint, verify_lut_hashes,
    verify_utq_safetensors, write_aligned_safetensors_streaming,
)
from .plan import VISION_SHARD_NAME, discover_vision_linear_targets, validate_vision_plan, weights_digest


def prune_stale_vision_shard(out_dir) -> list[str]:
    root = Path(out_dir)
    shard = root / VISION_SHARD_NAME
    if not is_regular_file_or_symlink(shard):
        return []
    assert_safe_output_dir(root, "prune_stale_vision_shard")
    removed = []
    for path in [shard, *sorted(root.glob("model-utq-passthrough*.safetensors"))]:
        if is_regular_file_or_symlink(path):
            path.unlink()
            removed.append(path.name)
    return removed


def _encoder(backend, device_id):
    if backend == "metal":
        from ..encode.metal import UtqMetalEncoder, ensure_libutq_metal_enc

        dylib, shader = ensure_libutq_metal_enc()
        return UtqMetalEncoder(device_id=0, n_slots=0, dylib_path=dylib, shader_path=shader)
    import torch

    from ..encode.cuda import UtqCudaEncoder, ensure_libutq_enc

    torch.cuda.set_device(device_id)
    return UtqCudaEncoder(device_id=device_id, n_slots=0, so_path=ensure_libutq_enc(device_id=device_id))


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _verify(path, expected):
    verify_utq_safetensors(path, strict_utq=True, strict_align=True)
    header = read_safetensors_header(path)[0]
    meta = header["__metadata__"]
    if any(meta.get(k) != v for k, v in expected.items()) or "weight_content_fp" in meta:
        raise ValueError(f"{path}: inconsistent vision shard provenance")
    shapes = {k: tuple(v) for k, v in json.loads(meta["orig_shapes_json"]).items()}
    check_target_stats(meta, json.loads(meta["bpw_x2_map_json"]), json.loads(meta["codebook_map_json"]), shapes, header)


def verify_vision_source(out_dir, model_dir, *, required=False):
    """Check the exact selected source tensors again before packaging, including standalone finalize."""
    path = assert_contained_file(Path(out_dir), VISION_SHARD_NAME, "verify_vision_source")
    if path is None or model_dir is None:
        if required:
            raise ValueError("Missing vision shard or source checkpoint before finalization")
        return
    meta = read_safetensors_header(path)[0]["__metadata__"]
    shapes = json.loads(meta["orig_shapes_json"])
    targets = [t for t in discover_vision_linear_targets(model_dir) if t.prefix in shapes]
    if not targets or {t.prefix: list(t.shape) for t in targets} != shapes:
        raise ValueError("Vision shard does not match source tensor shapes")
    _verify(path, {"utq_role": "vision", "vision_weights_sha256": weights_digest(model_dir, targets, content=True)})


def quantize_vision_tower(
    *, model_dir, out_dir, vision_bpw, cb_id=None, device_id=0, damp=1e-3, block_ldl=8, warm_steps=64,
    seed=0x55545131, resume=True, backend="cuda", encoder=None, model_fingerprint=None, encoder_tag=None,
    exclude_prefixes=None, row_chunk=16384, _quantize_fn=None,
) -> dict:
    """Encode each eligible matrix independently with an identity Hessian and per-prefix signs."""
    if row_chunk <= 0 or row_chunk % 32:
        raise ValueError("row_chunk must be a positive multiple of 32")
    if backend not in ("cuda", "metal"):
        raise ValueError(f"Unsupported vision backend {backend!r}")
    root = Path(model_dir)
    plan = validate_vision_plan(root, vision_bpw, cb_id=cb_id, exclude_prefixes=exclude_prefixes)
    verify_lut_hashes()
    if encoder_tag is None:
        from ..encode.cuda import get_encoder_source_tag
        from ..encode.metal import get_metal_encoder_source_tag

        encoder_tag = get_metal_encoder_source_tag() if backend == "metal" else get_encoder_source_tag()
    digest = weights_digest(root, plan.targets, content=True)
    rx2, cb = plan.bpw_x2, plan.codebook_id
    shapes = {t.prefix: t.shape for t in plan.targets}
    records = [
        {"prefix": p, "kind": "dense", "orig_shape": [n, k], "padded_shape": [pad_up(n, 32), pad_up(k, 128)],
         "bpw_x2": rx2, "codebook_id": cb, "used_hessian": False, "hessian_mode": "identity"}
        for p, (n, k) in shapes.items()
    ]
    meta = {
        "schema_version": "utq.v1", "format": "utq.v1", "format_version": "1", "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER, "utq_role": "vision",
        "encoder_tag": encoder_tag, "model_fingerprint": model_fingerprint or checkpoint_fingerprint(root),
        "model_dir_name": root.name, "bpw_x2_map_json": _json(dict.fromkeys(shapes, rx2)),
        "codebook_map_json": _json(dict.fromkeys(shapes, cb)), "kind_map_json": _json(dict.fromkeys(shapes, "dense")),
        "orig_shapes_json": _json(shapes), "targets_json": _json(records), "hessian_mode": "identity",
        "vision_weights_sha256": digest, "vision_seed": str(seed), "vision_bpw_x2": str(rx2),
        "vision_codebook_id": str(cb), "vision_warm_steps": str(warm_steps), "vision_row_chunk": str(row_chunk),
        "vision_damp": str(damp), "vision_block_ldl": str(block_ldl),
    }
    if rx2 >= 13:
        meta["required_features_json"] = _json(["rate_high"])
    path = assert_safe_output_dir(Path(out_dir), "quantize_vision_tower") / VISION_SHARD_NAME
    summary = {"shard": path.name, "bpw_x2": rx2, "codebook_id": cb, "vision_weights_sha256": digest,
               "vision_tensor_count": len(records)}
    if resume and assert_contained_file(path.parent, path.name, "quantize_vision_tower"):
        try:
            _verify(path, meta)
        except (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError):
            pass
        else:
            return dict(summary, resumed=True)

    if _quantize_fn is None:
        import torch

        from ..adapters.base import SafetensorsIndex
        from ..embed_head.quantize import quantize_aux_matrix
        from ..encode.math_ops import make_rademacher_su

        index = SafetensorsIndex(root)
    specs = []
    context = nullcontext(encoder) if encoder is not None or _quantize_fn is not None else _encoder(backend, device_id)
    with context as enc:
        for target, record in zip(plan.targets, records):
            prefix = target.prefix
            n, k = record["padded_shape"]
            su_seed = derive_aux_su_seed(seed, prefix)
            if _quantize_fn is not None:
                result = _quantize_fn(dict(record, weight_key=target.key, su_seed=su_seed), enc)
            else:
                dev = torch.device(getattr(enc, "torch_device", None) or f"cuda:{enc.device_id}")
                result = quantize_aux_matrix(
                    enc, index.load_dequant_f32(target.key), None, make_rademacher_su(k, su_seed, device=dev),
                    rate_x2=rx2, cb_id=cb, damp=damp, block_ldl=block_ldl, warm_steps=warm_steps, row_chunk=row_chunk,
                )
            specs.extend([
                TensorWriteSpec(f"{prefix}.trellis", "U32", [n // 32, k // 8, 4 * rx2], result.trellis_i32),
                TensorWriteSpec(f"{prefix}.scales", "F32", [n], result.s_row_eff_f32),
                TensorWriteSpec(f"{prefix}.signs", "U32", [k // 32], result.su_i32),
            ])
    write_aligned_safetensors_streaming(path, specs, metadata=meta)
    _verify(path, meta)
    return dict(summary, resumed=False)
