# SPDX-License-Identifier: Apache-2.0
"""utq.decode — Reference PyTorch/GPU Dequantizer for Frozen `utq.v1` Shards.

Decodes any `utq.v1` `.safetensors` shard directly from disk into unrotated FP32/BF16
weights (`W_orig = ((m_i8 * 2^-7) * s_row_eff) @ blkdiag(H128) * s_u`) matching
`include/utq_v1.h`, Metal 4, and CUDA `sm_120` bit-for-bit. Enables:
  - Always scoring quantized models strictly FROM WRITTEN SHARDS on disk (never trusting
    in-memory buffers),
  - Zero-effort PyTorch loading & evaluation outside custom inference runtimes.
"""
from __future__ import annotations

import array
import json
import pathlib
from typing import Any

from .encode.math_ops import apply_su_h128_lastdim, make_hadamard_128
from .pack import (
    CB_SPECS,
    UTQ_MUL_CONST,
    build_signed_i8_lut,
    verify_utq_safetensors,
)


def unpack_signs_u32(su_u32: Any, device: Any) -> Any:
    """Unpack 1-bit `U32` `[..., K//32]` Rademacher signs (bit==1 -> -1.0, bit==0 -> +1.0) -> FP32 `[..., K]`."""
    import torch

    u = su_u32.to(device=device, dtype=torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32, device=device, dtype=torch.int64)
    bits = (u.unsqueeze(-1) >> shifts) & 1
    su = torch.where(bits == 1, -1.0, 1.0).to(torch.float32)
    return su.reshape(*su_u32.shape[:-1], su_u32.shape[-1] * 32)


def dequantize_utq_tensor(
    trellis_u32: Any,
    s_row_eff: Any,
    su_u32: Any,
    cb_id: int,
    orig_shape: list[int] | None = None,
    device: str | Any = "cpu",
    out_dtype: Any = None,
    chunk_experts: int = 32,
) -> Any:
    """Dequantize a `utq.v1` trellis tensor (`[N/32, K/8, 4*r]` or `[E, N/32, K/8, 4*r]`) to original space.

    When decoding 4D MoE tensors with `E > chunk_experts`, processes `chunk_experts` experts at a time
    to keep peak GPU scratch bounded (`~1.5-3 GiB` even for `E=384`/`E=512` MoE layers).
    """
    import torch

    dev = torch.device(device)
    is_dense = trellis_u32.ndim == 3
    tw = trellis_u32.unsqueeze(0) if is_dense else trellis_u32
    sr = s_row_eff.unsqueeze(0) if is_dense else s_row_eff
    if tw.ndim != 4:
        raise ValueError(f"Expected 3D or 4D trellis tensor, got {tuple(trellis_u32.shape)}")

    E_all, n_rt, n_cb, nwords = tw.shape
    if nwords % 4 != 0 or not (8 <= nwords <= 64):
        raise ValueError(f"Invalid trellis nwords={nwords}")
    rate_x2 = nwords // 4
    if rate_x2 >= 13 and cb_id not in (1, 2):
        raise ValueError(f"Invalid (bpw_x2={rate_x2}, cb_id={cb_id}) pairing")
    if rate_x2 == 2 and cb_id != 0:
        raise ValueError(f"Invalid (bpw_x2={rate_x2}, cb_id={cb_id}) pairing (1.0 bpw requires cb_id=0)")
    k_even = rate_x2 >> 1
    k_odd = (rate_x2 + 1) >> 1
    N = n_rt * 32
    K = n_cb * 8

    # Chunk across experts when E is large to avoid multi-tens-of-GiB FP32 peak allocations
    if (not is_dense) and chunk_experts > 0 and E_all > chunk_experts:
        e_lim = int(orig_shape[0]) if orig_shape is not None else E_all
        n_lim = int(orig_shape[1]) if orig_shape is not None else N
        k_lim = int(orig_shape[2]) if orig_shape is not None else K
        final_dtype = out_dtype if out_dtype is not None else torch.float32
        out = torch.empty((e_lim, n_lim, k_lim), dtype=final_dtype, device=dev)
        su_per_expert = su_u32.ndim > 1
        for e0 in range(0, e_lim, chunk_experts):
            e1 = min(e0 + chunk_experts, e_lim)
            su_c = su_u32[e0:e1] if su_per_expert else su_u32
            c_osh = [e1 - e0, n_lim, k_lim]
            out[e0:e1] = dequantize_utq_tensor(
                tw[e0:e1],
                sr[e0:e1],
                su_c,
                cb_id=cb_id,
                orig_shape=c_osh,
                device=dev,
                out_dtype=final_dtype,
                chunk_experts=0,
            )
        return out

    E = E_all

    # Build circular ring `[E, n_rt, n_cb, nwords + 3]` in int64 (2 trailing guard zeros so widx+2 is always in-bounds, incl. bpw_x2=2,3,4!)
    tw_u = tw.to(device=dev, dtype=torch.int64) & 0xFFFFFFFF
    zeros = torch.zeros((E, n_rt, n_cb, 2), dtype=torch.int64, device=dev)
    tw_ring = torch.cat([tw_u[..., -1:], tw_u, zeros], dim=-1)

    lanes = torch.arange(32, device=dev, dtype=torch.int64)
    b0 = 16 + 4 * lanes * rate_x2 + k_even
    widx = b0 >> 5
    off = b0 & 31

    t0 = tw_ring[..., widx]      # [E, n_rt, n_cb, 32]
    t1 = tw_ring[..., widx + 1]
    t2 = tw_ring[..., widx + 2]

    # Exact 64-bit unsigned right-shift across (t0, t1, t2) without signed int64 sign-extension bugs!
    rsh_mask = (1 << (32 - off)) - 1  # works for off in 0..31 (at off=0, 32-off=32 -> 0xFFFFFFFF)
    lo32 = ((t0 >> off) & rsh_mask) | ((t1 << (32 - off)) & 0xFFFFFFFF)
    # Handle off==0 cleanly (32-0=32 would shift by 32):
    lo32 = torch.where(off == 0, t0, lo32)
    hi32 = ((t1 >> off) & rsh_mask) | ((t2 << (32 - off)) & 0xFFFFFFFF)
    hi32 = torch.where(off == 0, t1, hi32)

    # Extract 8 sequential 16-bit states per lane (matches utq_v1.h lane_states_ring bit-for-bit!)
    states_list = []
    for pair in range(4):
        for sh in (pair * rate_x2, pair * rate_x2 + k_odd):
            if sh + 16 > 64:
                pos = b0 + sh
                wi = pos >> 5
                window = tw_ring[..., wi] | (tw_ring[..., wi + 1] << 32)
                st = (window >> (pos & 31)) & 0xFFFF
            elif sh + 16 <= 32:
                st = (lo32 >> sh) & 0xFFFF
            elif sh >= 32:
                st = (hi32 >> (sh - 32)) & 0xFFFF
            else:
                st = (((lo32 >> sh) | (hi32 << (32 - sh))) & 0xFFFF)
            states_list.append(st)
    # states: [E, n_rt, n_cb, 32, 8] -> [E, N, K]
    states = torch.stack(states_list, dim=-1).permute(0, 1, 3, 2, 4).reshape(E, N, K)

    # Hash & LUT lookup: (state * 0x6B859E4D) >> shift (unsigned 32-bit wrap!)
    _, _, shift = CB_SPECS[cb_id]
    raw_lut, _ = build_signed_i8_lut(cb_id)
    lut_arr = array.array("b")
    lut_arr.frombytes(raw_lut)
    lut_f32 = torch.tensor(list(lut_arr), dtype=torch.float32, device=dev) * (1.0 / 128.0)

    idx = ((states * UTQ_MUL_CONST) & 0xFFFFFFFF) >> shift
    w_rot = lut_f32[idx] * sr.to(device=dev, dtype=torch.float32).unsqueeze(-1)

    # Inverse transform: W_orig = (W_rot @ blkdiag(H128)) * s_u
    H128 = make_hadamard_128(dev, dtype=torch.float32)
    su_f32 = unpack_signs_u32(su_u32, dev)
    ones = torch.ones_like(su_f32)
    if su_f32.ndim == 1:
        w_orig = apply_su_h128_lastdim(w_rot, ones, H128) * su_f32.view(1, 1, K)
    else:
        w_orig = apply_su_h128_lastdim(w_rot, torch.ones((K,), device=dev), H128) * su_f32.unsqueeze(1)

    if is_dense:
        w_orig = w_orig.squeeze(0)
        if orig_shape is not None:
            w_orig = w_orig[: orig_shape[0], : orig_shape[1]]
    elif orig_shape is not None:
        w_orig = w_orig[: orig_shape[0], : orig_shape[1], : orig_shape[2]]

    if out_dtype is not None:
        w_orig = w_orig.to(out_dtype)
    return w_orig.contiguous()


def decode_utq_embedding_rows(
    trellis_u32: Any,
    s_row_eff: Any,
    su_u32: Any,
    cb_id: int,
    token_ids: Any,
    orig_shape: list[int] | None = None,
    device: str | Any = "cpu",
    out_dtype: Any = None,
) -> Any:
    """Decode only the 32-row tile(s) required for `token_ids` from a `kind='embedding'` tensor.

    Returns `[..., orig_K]` matching `F.embedding(token_ids, dequantize_utq_tensor(...))` bit-for-bit
    while avoiding full-table materialization.
    """
    import torch

    if trellis_u32.ndim != 3:
        raise ValueError(f"Expected 3D embedding trellis [V/32, D/8, 4*r], got {tuple(trellis_u32.shape)}")
    dev = torch.device(device)
    ids = torch.as_tensor(token_ids, dtype=torch.long, device="cpu")
    orig_id_shape = tuple(ids.shape)
    flat_ids = ids.reshape(-1)
    n_rt, n_cb, _ = trellis_u32.shape
    v_lim = int(orig_shape[0]) if orig_shape is not None else int(n_rt * 32)
    d_lim = int(orig_shape[1]) if orig_shape is not None else int(n_cb * 8)
    if flat_ids.numel() == 0:
        dt = out_dtype if out_dtype is not None else torch.float32
        return torch.empty((*orig_id_shape, d_lim), dtype=dt, device=dev)
    if int(flat_ids.min().item()) < 0 or int(flat_ids.max().item()) >= v_lim:
        raise IndexError(f"token_ids out of range [0, {v_lim})")

    tile_ids = flat_ids // 32
    uniq_tiles, inv = torch.unique(tile_ids, sorted=True, return_inverse=True)
    sub_tw = trellis_u32[uniq_tiles]
    row_idx = (uniq_tiles.unsqueeze(1) * 32 + torch.arange(32, dtype=torch.long)).reshape(-1)
    sub_sr = s_row_eff[row_idx]
    sub_w = dequantize_utq_tensor(
        sub_tw,
        sub_sr,
        su_u32,
        cb_id=cb_id,
        orig_shape=[int(uniq_tiles.numel()) * 32, d_lim],
        device=dev,
        out_dtype=out_dtype,
    )
    local_rows = (inv * 32 + (flat_ids % 32)).to(device=dev)
    out = sub_w.index_select(0, local_rows).reshape(*orig_id_shape, d_lim)
    return out.contiguous()


def load_utq_shard_dequant(
    shard_path: str | pathlib.Path,
    device: str = "cpu",
    out_dtype: Any = None,
    chunk_experts: int = 32,
) -> dict[str, Any]:
    """Strictly verify and dequantize ALL `.trellis` projections in a `utq.v1` shard from disk."""
    from safetensors import safe_open

    p = pathlib.Path(shard_path)
    info = verify_utq_safetensors(p, strict_utq=True)
    meta = info["metadata"]
    default_cb = int(meta["codebook_id"]) if "codebook_id" in meta else None
    orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
    su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
    cb_map = json.loads(meta.get("codebook_map_json", "{}"))

    out: dict[str, Any] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def _resolve_su(pfx: str) -> Any:
            su_key = f"{pfx}.signs"
            if su_key not in keys:
                if pfx in su_aliases:
                    su_key = su_aliases[pfx]
                elif pfx.endswith(".up_proj") and f"{pfx.removesuffix('.up_proj')}.gate_proj.signs" in keys:
                    su_key = f"{pfx.removesuffix('.up_proj')}.gate_proj.signs"
                elif pfx.endswith(".w3") and f"{pfx.removesuffix('.w3')}.w1.signs" in keys:
                    su_key = f"{pfx.removesuffix('.w3')}.w1.signs"
                else:
                    raise KeyError(f"Missing .signs tensor or signs_alias for {pfx} in {p}")
            return f.get_tensor(su_key)

        prefixes = sorted(k.removesuffix(".trellis") for k in keys if k.endswith(".trellis"))
        for pfx in prefixes:
            tw = f.get_tensor(f"{pfx}.trellis")
            sr = f.get_tensor(f"{pfx}.scales")
            su = _resolve_su(pfx)
            cid = int(cb_map.get(pfx, default_cb))
            out[pfx] = dequantize_utq_tensor(
                tw,
                sr,
                su,
                cb_id=cid,
                orig_shape=orig_shapes.get(pfx),
                device=device,
                out_dtype=out_dtype,
                chunk_experts=chunk_experts,
            )

        flat_prefixes = sorted(k.removesuffix(".trellis_flat") for k in keys if k.endswith(".trellis_flat"))
        for pfx in flat_prefixes:
            import torch

            tf = f.get_tensor(f"{pfx}.trellis_flat")
            sr = f.get_tensor(f"{pfx}.scales")
            su = _resolve_su(pfx)
            rates = f.get_tensor(f"{pfx}.expert_bpw_x2").to(torch.int64).tolist()
            cbs = f.get_tensor(f"{pfx}.expert_codebook_id").to(torch.int64).tolist()
            e_dim, n_dim = int(sr.shape[0]), int(sr.shape[1])
            k_dim = int(su.shape[-1]) * 32
            n_rt, n_cb = n_dim // 32, k_dim // 8
            osh = orig_shapes.get(pfx)
            exp_orig = (int(osh[1]), int(osh[2])) if (osh and len(osh) == 3) else None
            off = 0
            parts: list[Any] = []
            for e in range(e_dim):
                nw = 4 * int(rates[e])
                ewords = n_rt * n_cb * nw
                tw_e = tf[off : off + ewords].reshape(n_rt, n_cb, nw)
                off += ewords
                su_e = su[e] if su.ndim == 2 else su
                parts.append(
                    dequantize_utq_tensor(
                        tw_e,
                        sr[e],
                        su_e,
                        cb_id=int(cbs[e]),
                        orig_shape=exp_orig,
                        device=device,
                        out_dtype=out_dtype,
                        chunk_experts=chunk_experts,
                    )
                )
            out[pfx] = torch.stack(parts, dim=0)
    return out
