#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for UTQ `.scales` vs base-model passthrough `.scales` coexistence."""
from __future__ import annotations

import pathlib
import sys
import types
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.model_specs import is_utq_packed_tensor, prefix_candidates  # noqa: E402
from utq.hf.quantizer import _make_quantizer_class  # noqa: E402
from utq.mlx.skeleton import _is_raw_base_key_superseded  # noqa: E402
from utq.vllm import UTQConfig  # noqa: E402
from utq.vllm.resolve import _UTQ_SKIP_SUFFIXES, _prefix_candidates  # noqa: E402


class TestScalesCoexistence(unittest.TestCase):
    """Ensure UTQ-owned `.scales` never drops or claims base-owned passthrough `.scales`."""

    def test_is_utq_packed_tensor_manifest_ownership(self) -> None:
        tensors = {
            "model.layers.0.mlp.experts.gate_proj": {"kind": "moe"},
            "model.layers.0.mlp.experts.up_proj": {
                "kind": "moe",
                "signs_alias": "model.layers.0.mlp.experts.gate_proj.signs",
            },
        }
        # UTQ-owned suffixes
        self.assertTrue(is_utq_packed_tensor("model.layers.0.mlp.experts.gate_proj.trellis", tensors))
        self.assertTrue(is_utq_packed_tensor("model.layers.0.mlp.experts.gate_proj.scales", tensors))
        self.assertTrue(is_utq_packed_tensor("model.layers.0.mlp.experts.gate_proj.signs", tensors))
        # VLM-prefixed variant via candidate_fn
        self.assertTrue(
            is_utq_packed_tensor(
                "model.language_model.layers.0.mlp.experts.gate_proj.scales",
                tensors,
                candidate_fn=_prefix_candidates,
            )
        )
        # Base-owned passthrough `.scales` (FP8/NVFP4/AWQ/MLX quantized attention) MUST NOT match!
        self.assertFalse(is_utq_packed_tensor("model.layers.0.self_attn.q_proj.scales", tensors))
        self.assertFalse(
            is_utq_packed_tensor(
                "model.language_model.layers.0.self_attn.q_proj.scales",
                tensors,
                candidate_fn=_prefix_candidates,
            )
        )
        # Without manifest, `.scales` is NEVER blindly claimed
        self.assertFalse(is_utq_packed_tensor("model.layers.0.self_attn.q_proj.scales", None))
        self.assertTrue(is_utq_packed_tensor("model.layers.0.self_attn.q_proj.trellis", None))

    def test_vllm_weights_transform_and_skip_suffixes_preserve_base_scales(self) -> None:
        self.assertNotIn(".scales", _UTQ_SKIP_SUFFIXES)
        self.assertIn(".trellis", _UTQ_SKIP_SUFFIXES)

        cfg = UTQConfig(
            model_dir="/nonexistent",
            packaging_mode="complete",
            tensors={"model.layers.0.mlp.experts.gate_proj": {"kind": "moe", "shard": "s.safetensors"}},
            passthrough_tensors=["model.layers.0.self_attn.q_proj.scales", "model.norm.weight"],
        )
        xform = cfg._make_weights_transform()
        stream = [
            ("model.layers.0.mlp.experts.gate_proj.trellis", "t"),
            ("model.layers.0.mlp.experts.gate_proj.scales", "utq_s"),
            ("model.layers.0.mlp.experts.gate_proj.signs", "utq_u"),
            ("model.layers.0.self_attn.q_proj.scales", "base_s"),
            ("model.norm.weight", "norm_w"),
        ]
        out = dict(xform(stream))
        self.assertNotIn("model.layers.0.mlp.experts.gate_proj.trellis", out)
        self.assertNotIn("model.layers.0.mlp.experts.gate_proj.scales", out)
        self.assertNotIn("model.layers.0.mlp.experts.gate_proj.signs", out)
        self.assertEqual(out["model.layers.0.self_attn.q_proj.scales"], "base_s")
        self.assertEqual(out["model.norm.weight"], "norm_w")

    def test_hf_quantizer_param_ownership_preserves_base_scales(self) -> None:
        class _DummyBase:
            def __init__(self, quantization_config=None, **kwargs):
                self.quantization_config = quantization_config

        q_cls = _make_quantizer_class(_DummyBase, False)
        q = q_cls(types.SimpleNamespace())
        q._utq_config = {
            "tensors": {
                "model.layers.0.mlp.experts.gate_proj": {"kind": "moe"},
            }
        }
        fake_p = types.SimpleNamespace(element_size=lambda: 2)
        self.assertTrue(q.param_needs_quantization(None, "model.layers.0.mlp.experts.gate_proj.scales"))
        self.assertEqual(q.param_element_size(None, "model.layers.0.mlp.experts.gate_proj.scales", fake_p), 0.5)
        self.assertFalse(q.param_needs_quantization(None, "model.layers.0.self_attn.q_proj.scales"))
        self.assertEqual(q.param_element_size(None, "model.layers.0.self_attn.q_proj.scales", fake_p), 2.0)
        # Prefix-variant lookup via prefix_candidates
        self.assertTrue(
            is_utq_packed_tensor(
                "layers.0.mlp.experts.gate_proj.scales", q._utq_config["tensors"], candidate_fn=prefix_candidates
            )
        )

    def test_mlx_skeleton_supersedes_only_utq_owned_scales(self) -> None:
        q_pfxs = {"model.layers.0.mlp.experts.gate_proj"}
        moe_parents = {"model.layers.0.mlp.experts"}
        owned = {"model.layers.0.mlp.experts", "model.layers.0.mlp.experts.gate_proj"}
        self.assertTrue(
            _is_raw_base_key_superseded("model.layers.0.mlp.experts.gate_proj.scales", q_pfxs, moe_parents, owned)
        )
        self.assertFalse(
            _is_raw_base_key_superseded("model.layers.0.self_attn.q_proj.scales", q_pfxs, moe_parents, owned)
        )

    def test_verify_shard_accepts_base_bf16_scales_and_rejects_utq_bf16_scales(self) -> None:
        import array
        import tempfile

        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            verify_utq_safetensors,
            write_aligned_safetensors_streaming,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Base-owned passthrough BF16 `.scales` MUST pass strict_utq=False
            pt_shard = root / "model-utq-passthrough.safetensors"
            bf16_bytes = array.array("H", [0x3F80] * 32).tobytes()
            write_aligned_safetensors_streaming(
                pt_shard,
                [
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.scales", "BF16", [32], bf16_bytes),
                    TensorWriteSpec("model.norm.weight", "BF16", [32], bf16_bytes),
                ],
                metadata={"utq_role": "passthrough"},
            )
            res = verify_utq_safetensors(pt_shard, strict_utq=False, strict_align=True)
            self.assertTrue(res["ok"])

            # 2. UTQ-owned `.scales` (paired with `.trellis`) MUST still require F32
            bad_utq = root / "model-utq-bad.safetensors"
            pfx = "model.layers.0.self_attn.q_proj"
            tw = array.array("I", [0] * (1 * 16 * 24)).tobytes()
            su = array.array("I", [0] * 4).tobytes()
            write_aligned_safetensors_streaming(
                bad_utq,
                [
                    TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 24], tw),
                    TensorWriteSpec(f"{pfx}.scales", "BF16", [32], bf16_bytes),
                    TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "bit_order": UTQ_BIT_ORDER,
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bpw_x2": "6",
                    "codebook_id": "0",
                },
            )
            for strict_flag in (False, True):
                with self.assertRaisesRegex(ValueError, "scales must be F32"):
                    verify_utq_safetensors(bad_utq, strict_utq=strict_flag)


if __name__ == "__main__":
    unittest.main()
