# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HF, HF-Quantizer, and vLLM `utq.v1` `per_expert_bpw` support."""
from __future__ import annotations

import json
import pathlib
import re
import struct
import sys
import tempfile
import unittest

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core.cuda_binders import verify_shard_metadata  # noqa: E402
from utq.hf.helpers import (  # noqa: E402
    _UTQ_PACKED_SUFFIXES,
    _ignore_loaded_utq_unexpected_keys,
    _validate_utq_config_fields,
)
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.vllm import UTQConfig  # noqa: E402
from utq.vllm.resolve import _UTQ_SKIP_SUFFIXES  # noqa: E402


def _spec(name: str, dtype: str, shape: list[int], raw: bytes) -> TensorWriteSpec:
    return TensorWriteSpec(name=name, dtype=dtype, shape=shape, source=raw)


def _write_v2_moe_shard(path: pathlib.Path) -> None:
    pfx = "model.layers.0.mlp.experts"
    # E=2, N=32 (1 rt), K=128 (16 cb); gate/up uniform r=3, down ragged r=[3, 4]
    tw_uni = b"\x00" * (2 * 1 * 16 * 12 * 4)
    tw_flat = b"\x00" * (1 * 16 * 4 * (3 + 4) * 4)
    sr = struct.pack("<64f", *([1.0] * 64))
    su = b"\x00" * (4 * 4)
    specs = [
        _spec(f"{pfx}.gate_proj.trellis", "U32", [2, 1, 16, 12], tw_uni),
        _spec(f"{pfx}.gate_proj.scales", "F32", [2, 32], sr),
        _spec(f"{pfx}.gate_proj.signs", "U32", [4], su),
        _spec(f"{pfx}.up_proj.trellis", "U32", [2, 1, 16, 12], tw_uni),
        _spec(f"{pfx}.up_proj.scales", "F32", [2, 32], sr),
        _spec(f"{pfx}.down_proj.trellis_flat", "U32", [16 * 4 * 7], tw_flat),
        _spec(f"{pfx}.down_proj.scales", "F32", [2, 32], sr),
        _spec(f"{pfx}.down_proj.signs", "U32", [4], su),
        _spec(f"{pfx}.down_proj.expert_bpw_x2", "U8", [2], bytes([3, 4])),
        _spec(f"{pfx}.down_proj.expert_codebook_id", "U8", [2], bytes([0, 0])),
    ]
    meta = {
        "format": "utq.v1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"]),
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "scale_factor": "128.0",
        "codebook_map_json": json.dumps({f"{pfx}.gate_proj": 0, f"{pfx}.up_proj": 0}),
        "bpw_x2_map_json": json.dumps({f"{pfx}.gate_proj": 3, f"{pfx}.up_proj": 3}),
        "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
    }
    write_aligned_safetensors_streaming(path, specs, metadata=meta)


class TestV2Plugins(unittest.TestCase):
    def test_hf_quantizer_accepts_per_expert_v1_and_rejects_v2(self) -> None:
        fmt, ver, pkg, feats = _validate_utq_config_fields(
            quant_method="utq",
            fmt="utq.v1",
            min_reader_version=1,
            packaging_mode="complete",
            required_features=["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"],
        )
        self.assertEqual((fmt, ver, pkg), ("utq.v1", 1, "complete"))
        self.assertIn("per_expert_bpw", feats or [])

        with self.assertRaises(ValueError):
            _validate_utq_config_fields(
                quant_method="utq", fmt="utq.v1", min_reader_version=2, packaging_mode="complete"
            )

    def test_hf_and_vllm_skip_per_expert_packed_suffixes(self) -> None:
        for suf in (".trellis", ".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id", ".scales", ".signs"):
            self.assertIn(suf, _UTQ_PACKED_SUFFIXES)
        for suf in (".trellis", ".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id"):
            self.assertIn(suf, _UTQ_SKIP_SUFFIXES)
        # `.scales` is intentionally NOT in `_UTQ_SKIP_SUFFIXES` so passthrough FP8/INT8 `.scales` coexist.
        self.assertNotIn(".scales", _UTQ_SKIP_SUFFIXES)

        class DummyModel:
            _keys_to_ignore_on_load_unexpected: set[str] = set()

        m = DummyModel()
        _ignore_loaded_utq_unexpected_keys(m, {"model.layers.0.mlp.experts.down_proj"})
        pats = [re.compile(p) for p in m._keys_to_ignore_on_load_unexpected]
        for suf in ("trellis_flat", "expert_bpw_x2", "expert_codebook_id", "scales", "signs"):
            key = f"model.layers.0.mlp.experts.down_proj.{suf}"
            self.assertTrue(any(p.search(key) for p in pats), f"Key not ignored: {key}")

    def test_vllm_config_accepts_per_expert_v1_and_skips_packed_weights(self) -> None:
        cfg = UTQConfig.from_config({
            "quant_method": "utq",
            "format": "utq.v1",
            "min_reader_version": 1,
            "required_features": ["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"],
            "packaging_mode": "complete",
            "tensors": {},
        })
        self.assertEqual(cfg.min_reader_version, 1)
        with self.assertRaises(ValueError):
            UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 2})

        tfn = cfg._make_weights_transform()
        kept = list(tfn([
            ("model.layers.0.mlp.experts.down_proj.trellis_flat", object()),
            ("model.layers.0.mlp.experts.down_proj.expert_bpw_x2", object()),
            ("model.layers.0.mlp.experts.down_proj.expert_codebook_id", object()),
            ("model.layers.0.input_layernorm.weight", "KEEP"),
        ]))
        self.assertEqual(kept, [("model.layers.0.input_layernorm.weight", "KEEP")])

    def test_verify_shard_metadata_accepts_v1_per_expert(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "model-utq-L000.safetensors"
            _write_v2_moe_shard(sp)
            pfx = "model.layers.0.mlp.experts"
            specs = [
                (f"{pfx}.gate_proj", {"bpw_x2": 3, "codebook_id": 0}),
                (f"{pfx}.up_proj", {"bpw_x2": 3, "codebook_id": 0, "signs_alias": f"{pfx}.gate_proj.signs"}),
                (f"{pfx}.down_proj", {"per_expert": True, "bpw_x2": None, "codebook_id": None}),
            ]
            meta = verify_shard_metadata(sp, specs, verify_shard_fn=verify_utq_safetensors, check_rates_cbs=True)
            self.assertEqual(meta["min_reader_version"], "1")

    def test_scales_coexistence_utq_owned_vs_base_passthrough(self) -> None:
        """UTQ-owned `.scales` are filtered while base-owned `.scales` pass through untouched."""
        from utq.vllm.resolve import is_utq_packed_key

        utq_pfx = "model.layers.0.mlp.experts.gate_proj"
        base_pfx = "model.layers.0.self_attn.q_proj"
        cfg = UTQConfig.from_config({
            "quant_method": "utq",
            "format": "utq.v1",
            "min_reader_version": 1,
            "packaging_mode": "complete",
            "tensors": {
                utq_pfx: {"kind": "moe", "bpw_x2": 5, "codebook_id": 0, "shard": "model-utq-L000.safetensors"},
            },
        })
        self.assertTrue(is_utq_packed_key(f"{utq_pfx}.scales", {utq_pfx}, cfg.tensors))
        self.assertFalse(is_utq_packed_key(f"{base_pfx}.scales", {utq_pfx}, cfg.tensors))

        tfn = cfg._make_weights_transform()
        kept = list(tfn([
            (f"{utq_pfx}.trellis", object()),
            (f"{utq_pfx}.scales", object()),
            (f"{utq_pfx}.signs", object()),
            (f"{base_pfx}.weight", "BASE_W"),
            (f"{base_pfx}.scales", "BASE_SCALES"),
        ]))
        self.assertEqual(kept, [(f"{base_pfx}.weight", "BASE_W"), (f"{base_pfx}.scales", "BASE_SCALES")])

        # Passthrough shard with non-F32 (BF16) base-model `.scales` MUST pass verify_utq_safetensors!
        with tempfile.TemporaryDirectory() as td:
            pt = pathlib.Path(td) / "model-utq-passthrough.safetensors"
            write_aligned_safetensors_streaming(
                pt,
                [_spec(f"{base_pfx}.scales", "BF16", [16], b"\x00\x3f" * 16)],
                metadata={"utq_role": "passthrough"},
            )
            res = verify_utq_safetensors(pt, strict_utq=False)
            self.assertTrue(res["ok"])


if __name__ == "__main__":
    unittest.main()
