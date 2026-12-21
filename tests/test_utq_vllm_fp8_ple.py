# SPDX-License-Identifier: Apache-2.0
"""Contract tests verifying `utq.vllm` preserves Official F8_E4M3 FP8 PLE without BF16 expansion."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FEATURE_PER_EXPERT,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)
from utq.vllm import UTQConfig  # noqa: E402
from utq.vllm.resolve import _canonical_weight_variants, is_utq_packed_key  # noqa: E402

_HAS_TORCH_ST = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("safetensors") is not None
)
_PLE_PFX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def _write_unaligned_st(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    off = 0
    blobs: list[bytes] = []
    for k, (dt, sh, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    raw_h = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw_h)))
        fh.write(raw_h)
        for b in blobs:
            fh.write(b)


def _build_complete_fp8_ple_ckpt(root: pathlib.Path, *, per_expert: bool) -> pathlib.Path:
    base_dir = root / "base_bf16"
    ple_dir = root / "ple_fp8"
    out_dir = root / "utq_complete"
    for d in (base_dir, ple_dir, out_dir):
        d.mkdir(parents=True)

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe",
            "num_hidden_layers": 1,
            "hidden_size": 128,
            "ple_layer_ids": [2],
            "split_ngram_parts": 4,
            "dtype": "bfloat16",
        },
        "vision_config": {"depth": 1},
    }
    (base_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (base_dir / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")

    base_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.language_model.norm.weight": ("BF16", [128], b"\x3f\x80" * 128),
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": ("I64", [3], b"\x01" * 24),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
    }
    for si in range(4):
        base_tensors[f"{_PLE_PFX}.shard_{si}.weight"] = ("BF16", [8, 16], bytes([si]) * (8 * 16 * 2))
    _write_unaligned_st(base_dir / "model-00001-of-00001.safetensors", base_tensors)
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": (base_dir / "model-00001-of-00001.safetensors").stat().st_size},
                "weight_map": {k: "model-00001-of-00001.safetensors" for k in base_tensors},
            }
        ),
        encoding="utf-8",
    )

    fp8_cfg = dict(cfg)
    fp8_cfg["quantization_config"] = {"quant_method": "fp8", "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]}
    (ple_dir / "config.json").write_text(json.dumps(fp8_cfg, indent=2) + "\n", encoding="utf-8")

    pure_t = {
        f"{_PLE_PFX}.weight_scale": ("BF16", [1], struct.pack("<H", 0x3BA8)),
        f"{_PLE_PFX}.shard_0.weight": ("F8_E4M3", [8, 16], bytes((i * 7 + 1) % 120 for i in range(128))),
        f"{_PLE_PFX}.shard_1.weight": ("F8_E4M3", [8, 16], bytes((i * 11 + 3) % 120 for i in range(128))),
    }
    tail_t = {
        f"{_PLE_PFX}.shard_2.weight": ("F8_E4M3", [8, 16], bytes((i * 13 + 5) % 120 for i in range(128))),
        f"{_PLE_PFX}.shard_3.weight": ("F8_E4M3", [8, 16], bytes((i * 17 + 9) % 120 for i in range(128))),
        "model.language_model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [16, 16], b"\x11" * 256),
    }
    _write_unaligned_st(ple_dir / "model-00001-of-00002.safetensors", pure_t)
    _write_unaligned_st(ple_dir / "model-00002-of-00002.safetensors", tail_t)
    wmap = {k: "model-00001-of-00002.safetensors" for k in pure_t}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in tail_t})
    (ple_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1024}, "weight_map": wmap}),
        encoding="utf-8",
    )

    pfx = "model.language_model.layers.0.mlp.experts.gate_proj"
    sr = struct.pack("<64f", *([0.25] * 64))
    su = struct.pack("<4I", 0xA5A55A5A, 0x3C3CC3C3, 0xF00FF00F, 0x0FF00FF0)
    if per_expert:
        tw_flat = b"\x00" * (16 * 4 * (4 + 6) * 4)
        specs = [
            TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [16 * 4 * 10], tw_flat),
            TensorWriteSpec(f"{pfx}.scales", "F32", [2, 32], sr),
            TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
            TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [2], bytes([4, 6])),
            TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [2], bytes([0, 0])),
        ]
        feats = ["lsb_ring", "packed_1bit_u32_signs", UTQ_FEATURE_PER_EXPERT]
        meta_extra: dict[str, str] = {}
    else:
        tw_uni = b"\x00" * (2 * 1 * 16 * 24 * 4)
        specs = [
            TensorWriteSpec(f"{pfx}.trellis", "U32", [2, 1, 16, 24], tw_uni),
            TensorWriteSpec(f"{pfx}.scales", "F32", [2, 32], sr),
            TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
        ]
        feats = ["lsb_ring", "packed_1bit_u32_signs"]
        meta_extra = {"bpw_x2": "6", "codebook_id": "0"}

    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": str(UTQ_FORMAT_VERSION),
        "min_reader_version": "1",
        "required_features_json": json.dumps(feats, separators=(",", ":")),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "tile_shape": "32x8",
        "tail_bite": "true",
        "hadamard_block": "128",
        "rot_out": "false",
        "signs_dtype": "packed_1bit_u32",
        "scale_factor": "128.0",
        "layer_idx": "0",
        **meta_extra,
    }
    write_aligned_safetensors_streaming(out_dir / "model-utq-L000.safetensors", specs, metadata=meta)
    finalize_utq_dir(out_dir, complete_from=base_dir, ple_dir=ple_dir)
    return out_dir


class TestVllmFp8PleSafety(unittest.TestCase):
    @unittest.skipUnless(_HAS_TORCH_ST, "torch + safetensors required")
    def test_vllm_preserves_fp8_ple_dtype_and_scale_without_bf16_expansion(self) -> None:
        import torch
        from safetensors import safe_open

        for per_expert in (False, True):
            with self.subTest(per_expert=per_expert), tempfile.TemporaryDirectory() as td:
                ckpt = _build_complete_fp8_ple_ckpt(pathlib.Path(td), per_expert=per_expert)
                mcfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
                ucfg = json.loads((ckpt / "utq_config.json").read_text(encoding="utf-8"))
                self.assertEqual(mcfg["text_config"]["ple_embedding_dtype"], "float8_e4m3fn")
                self.assertEqual(ucfg["ple_embedding_dtype"], "float8_e4m3fn")

                qcfg = UTQConfig.from_config({
                    **mcfg["quantization_config"],
                    "model_dir": str(ckpt),
                    "tensors": ucfg["tensors"],
                    "passthrough_tensors": ucfg["passthrough_tensors"],
                })
                # Confirm UTQ packed-key filter NEVER claims FP8 PLE shards or weight_scale
                for si in range(4):
                    self.assertFalse(is_utq_packed_key(f"{_PLE_PFX}.shard_{si}.weight", None, qcfg.tensors))
                self.assertFalse(is_utq_packed_key(f"{_PLE_PFX}.weight_scale", None, qcfg.tensors))
                self.assertIn(f"{_PLE_PFX}.weight_scale", _canonical_weight_variants(f"{_PLE_PFX}.weight_scale"))

                # Stream EVERY tensor from ALL checkpoint safetensors files through UTQConfig._make_weights_transform()
                raw_stream: list[tuple[str, Any]] = []
                for sp in sorted(ckpt.glob("*.safetensors")):
                    with safe_open(str(sp), framework="pt", device="cpu") as sf:
                        for k in sf.keys():
                            raw_stream.append((k, sf.get_tensor(k)))

                xform = qcfg._make_weights_transform()
                delivered = dict(xform(raw_stream))

                # All UTQ packed tensors (uniform or per_expert_bpw) MUST be filtered out
                for k in delivered:
                    self.assertFalse(k.endswith((".trellis", ".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id", ".signs")))
                self.assertNotIn("model.language_model.layers.0.mlp.experts.gate_proj.scales", delivered)

                # All 4 FP8 PLE shards MUST arrive untouched as torch.float8_e4m3fn (1 byte/elem, ZERO BF16 expansion!)
                for si in range(4):
                    key = f"{_PLE_PFX}.shard_{si}.weight"
                    self.assertIn(key, delivered)
                    t = delivered[key]
                    self.assertEqual(t.dtype, torch.float8_e4m3fn)
                    self.assertEqual(t.element_size(), 1)
                    self.assertEqual(tuple(t.shape), (8, 16))

                # Companion weight_scale MUST arrive intact as BF16
                sc_key = f"{_PLE_PFX}.weight_scale"
                self.assertIn(sc_key, delivered)
                self.assertEqual(delivered[sc_key].dtype, torch.bfloat16)
                self.assertEqual(tuple(delivered[sc_key].shape), (1,))

                # Completeness check passes when all passthrough tensors (including FP8 PLE + scale) are delivered
                qcfg._verify_passthrough_completeness()

                # Missing weight_scale MUST fail passthrough completeness check closed!
                qcfg_miss = UTQConfig.from_config({
                    **mcfg["quantization_config"],
                    "model_dir": str(ckpt),
                    "tensors": ucfg["tensors"],
                    "passthrough_tensors": ucfg["passthrough_tensors"],
                })
                with self.assertRaisesRegex(ValueError, "weight_scale|passthrough"):
                    list(qcfg_miss._make_weights_transform()(
                        [(k, v) for k, v in raw_stream if k != sc_key]
                    ))


if __name__ == "__main__":
    unittest.main()
