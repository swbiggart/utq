# SPDX-License-Identifier: Apache-2.0
"""Per-expert routing and row-exact shared projections for the Qwen4 verifier."""
from __future__ import annotations

from typing import Any

from .dual_rate import DualRate
from .exact_verify import _choose_exact_btok, _get_exact_kernels
from .kernels import _choose_c1_geometry
from .multi_rate import MultiRate, multi_rate_enabled
from .shared_expert import SharedExpertPlan


def routed_plan(switch: Any, top_k: int) -> Any:
    if len(switch.buckets) < 2:
        return None
    if switch._try_dual_rate:
        try:
            return DualRate(switch, top_k=top_k)
        except ValueError:
            if not multi_rate_enabled():
                raise
    return MultiRate(switch) if multi_rate_enabled() else None


def verifier_topk(mx: Any, logits: Any, k: int) -> tuple[Any, Any]:
    # The batch-invariant verifier reduces BF16 products in argpartition order.
    probs = mx.softmax(logits, axis=-1, precise=True)
    indices = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(probs, indices, axis=-1)
    return indices, scores / scores.sum(axis=-1, keepdims=True)


class ExactSharedExpertPlan(SharedExpertPlan):
    """Fuse gate/up and combine while preserving the verifier's intermediate BF16 rounding."""

    def run(self, x: Any, routed: Any, scores: Any, weights: tuple[Any, ...]) -> Any:
        from mlx_vlm.models.activations import swiglu
        from omlx.patches.qwen35_moe_router import fused_moe_combine

        mx = self.mx
        rows = x.shape[1]
        kernels = _get_exact_kernels(True)
        tile = _choose_exact_btok(rows)

        def project(src, n, k, cb, rate, lut, arrays, count):
            rt = n // 32
            splits, _ = _choose_c1_geometry(count * rt, k // 128, rate)
            dims = [rt, n, rt, n, rt, k, k, rows] if count == 2 else [rt, n, k, k, rows, 0]
            return kernels[f"dec_exact_{count}"](
                inputs=[src, *arrays, lut, mx.array(dims, dtype=mx.uint32)],
                template=[
                    ("CB_ID", cb), ("RATE_X2", rate), ("SK_TG", splits), ("B_TOK", tile),
                    ("ACC_HALF", 1), ("InT", x.dtype), ("OutT", x.dtype),
                ],
                grid=(count * n * splits, (rows + tile - 1) // tile, 1),
                threadgroup=(splits * 32, 1, 1),
                output_shapes=[(1, rows, n)] * count, output_dtypes=[x.dtype] * count,
            )

        g, u = project(x, self.i, self.h, self.gu_cb, self.gu_r, self._gu_lut, weights[:5], 2)
        shared, = project(swiglu(g, u), self.h, self.i, self.dn_cb, self.dn_r, self._dn_lut, weights[5:8], 1)

        def combine(r, s, sh, inp):
            gate = inp @ weights[-1].T
            result = fused_moe_combine(r, s, sh, gate)
            if result is None:
                return (r * s[..., None]).sum(axis=-2) + mx.sigmoid(gate) * sh
            return result

        if rows == 1:
            return combine(routed, scores, shared, x)
        return mx.concatenate([
            combine(*(a[:, i:i + 1] for a in (routed, scores, shared, x))) for i in range(rows)
        ], axis=1)
