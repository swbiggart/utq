# SPDX-License-Identifier: Apache-2.0
"""Expert rotations and chunked LDL factorization."""
from __future__ import annotations

from ._determinism import fixed_order_mean


def expert_factors(H, su_dev, H128, damp, block_ldl, *, deterministic=False):
    """Rotate and factor exactly one expert chunk, including the encoder's diagonal padding."""
    import torch
    from .math_ops import compute_ldlq_factor_fp64, rotate_hessian_su_h128

    ec, orig_K, _ = H.shape
    pad_K, dev = su_dev.numel(), su_dev.device
    h_chunk = H.to(device=dev, dtype=torch.float64)
    if pad_K != orig_K:
        hd = h_chunk.diagonal(dim1=-2, dim2=-1)
        dm = fixed_order_mean(hd, dim=-1) if deterministic else hd.mean(dim=-1)
        dmean = dm.clamp_min(1e-12).view(ec, 1, 1)
        h_full = torch.eye(pad_K, dtype=torch.float64, device=dev).unsqueeze(0) * dmean
        h_full[:, :orig_K, :orig_K] = h_chunk
        h_chunk = h_full
    h_rot_chunk = rotate_hessian_su_h128(h_chunk, su_dev, H128, deterministic=deterministic)
    del h_chunk
    return h_rot_chunk, compute_ldlq_factor_fp64(
        h_rot_chunk, damp=damp, block_size=block_ldl, deterministic=deterministic,
    )
