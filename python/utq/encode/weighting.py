# SPDX-License-Identifier: Apache-2.0
"""utq.encode.weighting — Zero-Wire-Break Row-Importance Weighting & Antithetic MLP Permutation.

Provides opt-in helpers for `utq.v1` row-weighted Viterbi encoding:
  - `antithetic_interleave_order`: strictly block-local (within each 128-channel Hadamard block)
    antithetic pairing of highest- and lowest-importance rows, distributed evenly across 32-row
    trellis tiles so in-ring bit transfer approaches AM->GM water-filling without ever moving
    massive-activation `H_down` outliers across 128-column `down_proj` Hadamard blocks.
  - `compute_mlp_channel_importance` & `apply_antithetic_mlp_permutation`: exact MLP-internal
    block-local permutation of `gate_proj`/`up_proj` rows and `down_proj` columns + `H_down`
    (zero model output drift, zero wire format change, invariant per-block `H_down` energy).
  - `compute_unit_row_swt`: converts original-space row importance (`F_r` softmax Fisher or
    `H_down[j,j] * ||W_down[:,j]||^2`) into unit-space Viterbi sqrt-weights (`sqrt(a_r) * rms_r`),
    preserving chunk-size invariance for large vocabularies.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from ._determinism import deterministic_encode_context, fixed_order_mean, fixed_order_sum

UTQ_HADAMARD_BLOCK = 128
UTQ_TILE_ROWS = 32


def antithetic_interleave_order(
    scores: Sequence[float],
    *,
    block_size: int = UTQ_HADAMARD_BLOCK,
) -> list[int]:
    """Return a strictly block-local antithetic permutation within each `block_size` slice.

    `block_size` must be a positive divisor of `128` (`UTQ_HADAMARD_BLOCK`), guaranteeing that no
    channel ever crosses a 128-column `down_proj` Hadamard block boundary (preventing cross-block
    `H_down` outlier concentration into Block 0). Within each full multi-tile block (multiple of
    `32` rows), antithetic `(high, low)` pairs are dealt round-robin across 32-row trellis tiles.
    """
    bs = int(block_size)
    if bs <= 0 or (UTQ_HADAMARD_BLOCK % bs) != 0:
        raise ValueError(
            f"block_size={block_size!r} must be a positive divisor of {UTQ_HADAMARD_BLOCK} "
            "(cross-block permutation is forbidden to prevent H_down Block-0 outlier concentration)"
        )
    n = len(scores)
    if n <= 2:
        return list(range(n))

    out: list[int] = []
    for start in range(0, n, bs):
        end = min(start + bs, n)
        chunk = list(range(start, end))
        m = len(chunk)
        if m <= 2:
            out.extend(chunk)
            continue
        ranked = sorted(chunk, key=lambda idx: (-float(scores[idx]), idx))
        pairs: list[tuple[int, int]] = []
        lo = 0
        hi = m - 1
        while lo < hi:
            pairs.append((ranked[lo], ranked[hi]))
            lo += 1
            hi -= 1
        odd_mid = ranked[lo] if lo == hi else None

        if odd_mid is None and m >= 2 * UTQ_TILE_ROWS and (m % UTQ_TILE_ROWS) == 0:
            n_tiles = m // UTQ_TILE_ROWS
            for tile in range(n_tiles):
                for p_idx in range(tile, len(pairs), n_tiles):
                    a, b = pairs[p_idx]
                    out.append(a)
                    out.append(b)
        else:
            for a, b in pairs:
                out.append(a)
                out.append(b)
            if odd_mid is not None:
                out.append(odd_mid)
    return out


def compute_mlp_channel_importance(
    w_down: Any, h_down: Any | None = None, *, deterministic: bool = False
) -> Any:
    """Compute exact intermediate-channel importance `a_j = H_down[j,j] * ||W_down[:,j]||_2^2`."""
    import torch

    if w_down.ndim != 2:
        raise ValueError(f"Expected 2D w_down [H, I], got shape {tuple(w_down.shape)}")
    with deterministic_encode_context(deterministic):
        sq = w_down.detach().to(dtype=torch.float64) ** 2
        col_energy = fixed_order_sum(sq, dim=0) if deterministic else sq.sum(dim=0)
        if h_down is not None:
            if h_down.ndim != 2 or int(h_down.shape[0]) != int(w_down.shape[1]):
                raise ValueError(
                    f"h_down shape {tuple(h_down.shape)} incompatible with w_down shape {tuple(w_down.shape)}"
                )
            h_diag = h_down.detach().diagonal().to(device=col_energy.device, dtype=torch.float64).clamp_min(0.0)
            imp = col_energy * h_diag
        else:
            imp = col_energy
        return imp.clamp_min(0.0).to(dtype=torch.float32)


def apply_antithetic_mlp_permutation(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    h_down: Any | None = None,
    *,
    block_size: int = UTQ_HADAMARD_BLOCK,
    deterministic: bool = False,
) -> tuple[Any, Any, Any, Any | None, Any, list[int]]:
    """Permute MLP intermediate channels strictly block-locally (exact `down @ (act(gate@x) * (up@x))` invariant).

    Preserves exact per-128-column `H_down` block energy while pairing high/low importance rows within
    each block's 32-row trellis tiles. Returns `(w_gate_p, w_up_p, w_down_p, h_down_p, imp_p, perm_indices)`.
    """
    import torch

    if w_gate.ndim != 2 or w_up.ndim != 2 or w_down.ndim != 2:
        raise ValueError("Expected 2D gate/up/down weight tensors")
    inter = int(w_gate.shape[0])
    if int(w_up.shape[0]) != inter or int(w_down.shape[1]) != inter:
        raise ValueError(
            f"Mismatched MLP intermediate dim: gate={tuple(w_gate.shape)}, "
            f"up={tuple(w_up.shape)}, down={tuple(w_down.shape)}"
        )
    imp = compute_mlp_channel_importance(w_down, h_down, deterministic=deterministic)
    perm = antithetic_interleave_order(imp.cpu().tolist(), block_size=block_size)
    idx_g = torch.tensor(perm, dtype=torch.long, device=w_gate.device)
    idx_u = idx_g if w_up.device == w_gate.device else idx_g.to(w_up.device)
    idx_d = idx_g if w_down.device == w_gate.device else idx_g.to(w_down.device)

    w_gate_p = w_gate.index_select(0, idx_g).contiguous()
    w_up_p = w_up.index_select(0, idx_u).contiguous()
    w_down_p = w_down.index_select(1, idx_d).contiguous()
    h_down_p = None
    if h_down is not None:
        idx_h = idx_g if h_down.device == w_gate.device else idx_g.to(h_down.device)
        h_down_p = h_down.index_select(0, idx_h).index_select(1, idx_h).contiguous()
    imp_p = imp.index_select(0, idx_g.to(imp.device)).contiguous()
    return w_gate_p, w_up_p, w_down_p, h_down_p, imp_p, perm


def compute_unit_row_swt(
    row_importance: Any,
    row_rms: Any,
    *,
    pad_rows: int | None = None,
    floor_ratio: float = 1e-4,
    clamp_lo: float = 0.05,
    clamp_hi: float = 20.0,
    deterministic: bool = False,
) -> Any:
    """Convert original-space row importance `[N]` or `[E, N]` + `row_rms` into unit-space Viterbi `row_swt`.

    Computes `swt = sqrt((a_r + floor) * rms_r^2)` normalized per expert/row-group by its median and clamped to
    `[clamp_lo, clamp_hi]`. Any padded rows (`orig_N..pad_rows`) receive weight `0.0` so Viterbi
    donates tail-pad trellis capacity to real rows.
    """
    import torch

    if not (math.isfinite(floor_ratio) and floor_ratio >= 0.0):
        raise ValueError(f"floor_ratio must be finite and >= 0, got {floor_ratio!r}")
    if not (math.isfinite(clamp_lo) and math.isfinite(clamp_hi) and 0.0 < clamp_lo <= clamp_hi):
        raise ValueError(f"Invalid clamp bounds [{clamp_lo}, {clamp_hi}]")

    with deterministic_encode_context(deterministic):
        imp = row_importance.detach().to(dtype=torch.float64)
        rms = row_rms.detach().to(device=imp.device, dtype=torch.float64)
        if rms.ndim == imp.ndim + 1 and int(rms.shape[-1]) == 1:
            rms = rms.squeeze(-1)
        is_1d = imp.ndim == 1
        if is_1d:
            imp = imp.unsqueeze(0)
            if rms.ndim == 1:
                rms = rms.unsqueeze(0)
        if imp.ndim != 2 or rms.ndim != 2 or int(imp.shape[0]) != int(rms.shape[0]):
            raise ValueError(
                f"Incompatible shapes: row_importance={tuple(row_importance.shape)}, row_rms={tuple(row_rms.shape)}"
            )
        E, orig_N = int(imp.shape[0]), int(imp.shape[1])
        if int(rms.shape[1]) < orig_N:
            raise ValueError(f"row_rms has {int(rms.shape[1])} rows < row_importance {orig_N}")
        rms_valid = rms[:, :orig_N]

        if not bool(torch.isfinite(imp).all().item()):
            raise ValueError("row_importance contains NaN or Inf values")
        imp_pos = imp.clamp_min(0.0)
        mean_raw = fixed_order_mean(imp_pos, dim=-1, keepdim=True) if deterministic else imp_pos.mean(dim=-1, keepdim=True)
        mean_imp = mean_raw.clamp_min(1e-30)
        imp_eff = (imp_pos / mean_imp) + float(floor_ratio)
        raw_swt = torch.sqrt((imp_eff * (rms_valid * rms_valid)).clamp_min(1e-30))
        med_src = raw_swt.to(device="cpu") if deterministic else raw_swt
        med = med_src.median(dim=-1, keepdim=True).values.to(device=raw_swt.device).clamp_min(1e-12)
        swt_valid = (raw_swt / med).clamp(float(clamp_lo), float(clamp_hi)).to(dtype=torch.float32)

        out_N = orig_N if pad_rows is None else int(pad_rows)
        if out_N < orig_N:
            raise ValueError(f"pad_rows={out_N} < orig_N={orig_N}")
        if out_N == orig_N:
            out = swt_valid
        else:
            out = torch.zeros((E, out_N), dtype=torch.float32, device=swt_valid.device)
            out[:, :orig_N] = swt_valid
        return out.squeeze(0).contiguous() if is_1d else out.contiguous()


__all__ = [
    "UTQ_HADAMARD_BLOCK",
    "UTQ_TILE_ROWS",
    "antithetic_interleave_order",
    "apply_antithetic_mlp_permutation",
    "compute_mlp_channel_importance",
    "compute_unit_row_swt",
]
