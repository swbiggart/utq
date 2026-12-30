# SPDX-License-Identifier: Apache-2.0
"""Bounded-scratch materialization for vLLM embeddings."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from ..pack import verify_utq_safetensors


def _materialize_embedding_chunked(
    shard_path: pathlib.Path, prefix: str, tinfo: dict[str, Any], *, out_dtype: Any, chunk_tiles: int = 128,
    row_lo: int = 0, row_count: int | None = None, expected_out: int | None = None,
) -> Any:
    """Materialize a `utq.v1` `kind='embedding'` tensor into `[V, D]` on CPU using bounded tile scratch."""
    import torch
    from safetensors import safe_open

    from ..decode import dequantize_utq_tensor

    info = verify_utq_safetensors(shard_path, strict_utq=True, strict_align=False)
    meta = info["metadata"]
    cb_map = json.loads(meta.get("codebook_map_json", "{}"))
    su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
    orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
    eff_cb = int(tinfo["codebook_id"]) if "codebook_id" in tinfo else int(cb_map.get(prefix, meta["codebook_id"]))
    eff_orig = tinfo.get("orig_shape") or orig_shapes.get(prefix)
    cfg_alias = tinfo.get("signs_alias")

    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        tw = f.get_tensor(f"{prefix}.trellis")
        sr = f.get_tensor(f"{prefix}.scales")
        shard_alias = su_aliases.get(prefix)
        if cfg_alias is not None and shard_alias is not None and cfg_alias != shard_alias:
            raise ValueError(
                f"{prefix}: signs_alias={cfg_alias!r} disagrees with shard signs_alias_json={shard_alias!r}"
            )
        su_key = f"{prefix}.signs" if f"{prefix}.signs" in keys else (shard_alias or cfg_alias)
        if not su_key or su_key not in keys:
            raise KeyError(f"{prefix}: missing same-shard signs tensor {su_key!r} in {shard_path}")
        su = f.get_tensor(su_key)

    n_rt, n_cb = int(tw.shape[0]), int(tw.shape[1])
    orig_v = int(eff_orig[0]) if (isinstance(eff_orig, list) and len(eff_orig) == 2) else n_rt * 32
    orig_d = int(eff_orig[1]) if (isinstance(eff_orig, list) and len(eff_orig) == 2) else n_cb * 8
    count = orig_v - row_lo if row_count is None else row_count
    capacity = count if expected_out is None else expected_out
    stop = row_lo + count
    if row_lo < 0 or row_lo % 32 or not 1 <= count <= capacity or stop > min(orig_v, n_rt * 32):
        raise ValueError(f"Invalid UTQ embedding rows [{row_lo}, {stop}) for {orig_v} tokens")
    work_dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    out_cpu = torch.empty((capacity, orig_d), dtype=out_dtype, device="cpu")
    with torch.no_grad():
        if count < capacity:
            out_cpu[count:].zero_()
        tile_end = (stop + 31) // 32
        for rt0 in range(row_lo // 32, tile_end, chunk_tiles):
            rt1 = min(rt0 + chunk_tiles, tile_end)
            row_start = rt0 * 32
            row_end = min(rt1 * 32, stop)
            if row_end <= row_start:
                continue
            rows = dequantize_utq_tensor(
                tw[rt0:rt1],
                sr[row_start : rt1 * 32],
                su,
                cb_id=eff_cb,
                orig_shape=[row_end - row_start, orig_d],
                device=work_dev,
                out_dtype=out_dtype,
            )
            out_cpu[row_start - row_lo : row_end - row_lo].copy_(rows.cpu())
            del rows
    if work_dev.type == "cuda":
        torch.cuda.empty_cache()
    return out_cpu
