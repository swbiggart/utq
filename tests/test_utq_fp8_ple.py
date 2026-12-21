# SPDX-License-Identifier: Apache-2.0
"""Unit and contract tests for official F8_E4M3 FP8 PLE support across pack, CLI, MLX, and HF."""
from __future__ import annotations

import array
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import struct
import sys
import tempfile
import types
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq import cli  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    read_safetensors_header,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)

_HAS_MLX = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("numpy") is not None
_RUN_LIVE_METAL = os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")
_HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("safetensors") is not None
)

_PLE_PFX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def _write_unaligned_safetensors(
    path: pathlib.Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a standard Hugging Face unaligned zero-gap safetensors file."""
    hdr: dict[str, object] = {}
    if metadata is not None:
        hdr["__metadata__"] = dict(metadata)
    off = 0
    payloads: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        payloads.append(raw)
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw_hdr)))
        fh.write(raw_hdr)
        for p in payloads:
            fh.write(p)


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_minimal_utq_layer_shard(path: pathlib.Path, *, pfx: str = "model.language_model.layers.0.self_attn.q_proj") -> None:
    tw = array.array("I", [0x11223344] * (1 * 16 * 32)).tobytes()
    sr = array.array("f", [0.25] * 32).tobytes()
    su = array.array("I", [0xA5A5A5A5] * 4).tobytes()
    specs = [
        TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 32], tw),
        TensorWriteSpec(f"{pfx}.scales", "F32", [32], sr),
        TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
    ]
    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": str(UTQ_FORMAT_VERSION),
        "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "codebook_id": "2",
        "bpw_x2": "8",
        "layer_idx": "0",
        "scope": "dense",
        "block_ldl": "8",
        "warm_steps": "64",
        "used_hessian": "true",
    }
    write_aligned_safetensors_streaming(path, specs, metadata=meta)


def _build_synthetic_qwen4_ple_fixture(
    root: pathlib.Path,
    *,
    include_scale: bool = True,
    omit_tail_shard: bool = False,
    wrong_shape: bool = False,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Create synthetic BF16 base, official-style FP8 PLE source, and UTQ overlay dir."""
    base_dir = root / "q4_bf16"
    ple_dir = root / "q4_fp8"
    out_dir = root / "q4_utq"
    for d in (base_dir, ple_dir, out_dir):
        d.mkdir(parents=True)

    base_cfg = {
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
    (base_dir / "config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (base_dir / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")

    # Base BF16 checkpoint: 4 BF16 PLE shards + quantized proj + passthrough norm + visual
    base_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.language_model.layers.0.self_attn.q_proj.weight": ("BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
        "model.language_model.norm.weight": ("BF16", [128], b"\x3f\x80" * 128),
        "model.visual.blocks.0.attn.qkv.weight": ("BF16", [16, 16], b"\x00" * (16 * 16 * 2)),
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": ("I64", [3], b"\x01" * 24),
    }
    for si in range(4):
        base_tensors[f"{_PLE_PFX}.shard_{si}.weight"] = ("BF16", [8, 16], bytes([si]) * (8 * 16 * 2))
    _write_unaligned_safetensors(base_dir / "model-00001-of-00001.safetensors", base_tensors)
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": (base_dir / "model-00001-of-00001.safetensors").stat().st_size},
                "weight_map": {k: "model-00001-of-00001.safetensors" for k in base_tensors},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Official FP8 PLE source: mirrors Qwen/Qwen4-35B-A3B-FP8 (omits ple_embedding_dtype in config.json!)
    fp8_cfg = dict(base_cfg)
    fp8_cfg["quantization_config"] = {
        "quant_method": "fp8",
        "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
    }
    (ple_dir / "config.json").write_text(json.dumps(fp8_cfg, indent=2) + "\n", encoding="utf-8")

    # File 1: 100% pure FP8 PLE (unaligned, exact upstream bytes!)
    pure_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    if include_scale:
        # 0x3BA8 in little-endian BF16 (~0.005126953125, official Qwen4-FP8 scale)
        pure_tensors[f"{_PLE_PFX}.weight_scale"] = ("BF16", [1], struct.pack("<H", 0x3BA8))
    s0_rows = 6 if wrong_shape else 8
    pure_tensors[f"{_PLE_PFX}.shard_0.weight"] = (
        "F8_E4M3",
        [s0_rows, 16],
        bytes((i * 7 + 1) % 120 for i in range(s0_rows * 16)),
    )
    pure_tensors[f"{_PLE_PFX}.shard_1.weight"] = (
        "F8_E4M3",
        [8, 16],
        bytes((i * 11 + 3) % 120 for i in range(8 * 16)),
    )
    pure_name = "model-00001-of-00002.safetensors"
    _write_unaligned_safetensors(ple_dir / pure_name, pure_tensors)

    # File 2: mixed file with remaining PLE tail shards + unrelated non-PLE weight
    mixed_tensors: dict[str, tuple[str, list[int], bytes]] = {
        f"{_PLE_PFX}.shard_2.weight": ("F8_E4M3", [8, 16], bytes((i * 13 + 5) % 120 for i in range(8 * 16))),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("F8_E4M3", [16, 16], b"\x12" * 256),
    }
    if not omit_tail_shard:
        mixed_tensors[f"{_PLE_PFX}.shard_3.weight"] = (
            "F8_E4M3",
            [8, 16],
            bytes((i * 17 + 9) % 120 for i in range(8 * 16)),
        )
    mixed_name = "model-00002-of-00002.safetensors"
    _write_unaligned_safetensors(ple_dir / mixed_name, mixed_tensors)

    wmap_fp8 = {k: pure_name for k in pure_tensors}
    wmap_fp8.update({k: mixed_name for k in mixed_tensors})
    (ple_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": (ple_dir / pure_name).stat().st_size + (ple_dir / mixed_name).stat().st_size
                },
                "weight_map": wmap_fp8,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    _write_minimal_utq_layer_shard(out_dir / "model-utq-L000.safetensors")
    return base_dir, ple_dir, out_dir


class TestFp8PleFinalizeAndVerify(unittest.TestCase):
    def test_finalize_ple_dir_preserves_pure_files_verbatim_and_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir, ple_dir, out_dir = _build_synthetic_qwen4_ple_fixture(root)
            src_pure = ple_dir / "model-00001-of-00002.safetensors"
            src_pure_sha = _sha256_file(src_pure)

            summary = finalize_utq_dir(out_dir, complete_from=base_dir, ple_dir=ple_dir)
            self.assertEqual(summary["packaging_mode"], "complete")

            # 1. Pure FP8 PLE file preserved byte-for-byte with original filename
            dst_pure = out_dir / "model-00001-of-00002.safetensors"
            self.assertTrue(dst_pure.is_file())
            self.assertEqual(_sha256_file(dst_pure), src_pure_sha)
            _, pure_data_start, _ = read_safetensors_header(dst_pure)
            self.assertNotEqual(pure_data_start % 16384, 0)

            # 2. Mixed-file tail shards extracted cleanly into 16 KiB-aligned tail file (without non-PLE tensors)
            tail_p = out_dir / "model-utq-ple-fp8-tail.safetensors"
            self.assertTrue(tail_p.is_file())
            tail_hdr, tail_data_start, _ = read_safetensors_header(tail_p)
            self.assertEqual(tail_data_start % 16384, 0)
            tail_keys = sorted(k for k in tail_hdr if k != "__metadata__")
            self.assertEqual(tail_keys, [f"{_PLE_PFX}.shard_2.weight", f"{_PLE_PFX}.shard_3.weight"])
            self.assertEqual(tail_hdr[f"{_PLE_PFX}.shard_2.weight"]["dtype"], "F8_E4M3")
            self.assertEqual(tail_hdr[f"{_PLE_PFX}.shard_3.weight"]["dtype"], "F8_E4M3")

            # 3. Base BF16 PLE shards excluded from model-utq-passthrough.safetensors (other PLE buffers kept!)
            pt_p = out_dir / "model-utq-passthrough.safetensors"
            pt_hdr, _, _ = read_safetensors_header(pt_p)
            pt_keys = {k for k in pt_hdr if k != "__metadata__"}
            self.assertIn("model.language_model.norm.weight", pt_keys)
            self.assertIn("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", pt_keys)
            self.assertFalse(any("ngram_embedding" in k for k in pt_keys))

            # 4. config.json and utq_config.json provenance stamped cleanly
            out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["text_config"]["ple_embedding_dtype"], "float8_e4m3fn")
            self.assertEqual(out_cfg["quantization_config"]["quant_method"], "utq")

            utq_cfg = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(utq_cfg["ple_embedding_dtype"], "float8_e4m3fn")
            self.assertEqual(utq_cfg["verbatim_passthrough_shards"], ["model-00001-of-00002.safetensors"])
            self.assertRegex(utq_cfg["ple_source_manifest_sha256"], r"^[0-9a-f]{64}$")

            # 5. Strict verification (including --strict-align and --check-sha256) passes cleanly with 0 warnings
            ver = verify_utq_dir(out_dir, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["warnings"], [])

            # 6. Idempotent re-finalize without --base-dir preserves FP8 PLE state cleanly
            finalize_utq_dir(out_dir)
            ver2 = verify_utq_dir(out_dir, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver2["ok"])
            self.assertEqual(ver2["warnings"], [])

            # 7. Re-finalize back to BF16-only cleans up stale verbatim + tail PLE shards
            finalize_utq_dir(out_dir, complete_from=base_dir)
            self.assertFalse(dst_pure.exists())
            self.assertFalse(tail_p.exists())
            bf16_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("ple_embedding_dtype", bf16_cfg["text_config"])
            ver_bf16 = verify_utq_dir(out_dir, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver_bf16["ok"])

    def test_finalize_and_verify_fail_closed_on_missing_scale_shard_or_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # Missing weight_scale in --ple-dir fails closed
            b1, p1, o1 = _build_synthetic_qwen4_ple_fixture(root / "no_scale", include_scale=False)
            with self.assertRaisesRegex(ValueError, "weight_scale"):
                finalize_utq_dir(o1, complete_from=b1, ple_dir=p1)

            # Missing tail shard vs split_ngram_parts fails closed
            b2, p2, o2 = _build_synthetic_qwen4_ple_fixture(root / "missing_shard", omit_tail_shard=True)
            with self.assertRaisesRegex(ValueError, "split_ngram_parts"):
                finalize_utq_dir(o2, complete_from=b2, ple_dir=p2)

            # Shape mismatch vs base PLE fails closed
            b3, p3, o3 = _build_synthetic_qwen4_ple_fixture(root / "bad_shape", wrong_shape=True)
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                finalize_utq_dir(o3, complete_from=b3, ple_dir=p3)

            # Tampered config.json (missing ple_embedding_dtype) fails verify_utq_dir
            b4, p4, o4 = _build_synthetic_qwen4_ple_fixture(root / "tamper")
            finalize_utq_dir(o4, complete_from=b4, ple_dir=p4)
            cfg_p = o4 / "config.json"
            cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
            del cfg_obj["text_config"]["ple_embedding_dtype"]
            cfg_p.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ple_embedding_dtype"):
                verify_utq_dir(o4, strict_utq=True, strict_align=False)

            # Tampered verbatim_passthrough_shards listing non-PLE shard fails verify_utq_dir
            cfg_obj["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
            cfg_p.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
            ucfg_p = o4 / "utq_config.json"
            ucfg_obj = json.loads(ucfg_p.read_text(encoding="utf-8"))
            ucfg_obj["verbatim_passthrough_shards"].append("model-utq-passthrough.safetensors")
            ucfg_p.write_text(json.dumps(ucfg_obj, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only PLE N-gram tensors"):
                verify_utq_dir(o4, strict_utq=True, strict_align=True)

    def test_cli_finalize_ple_dir_and_overlay_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir, ple_dir, out_dir = _build_synthetic_qwen4_ple_fixture(root)

            # --ple-dir with --mode overlay rejected with exit 2
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc_bad = cli.main(
                    ["finalize", str(out_dir), "--base-dir", str(base_dir), "--ple-dir", str(ple_dir), "--mode", "overlay", "--json"]
                )
            self.assertEqual(rc_bad, 2)
            self.assertFalse(json.loads(out_buf.getvalue())["ok"])

            # --ple-dir in complete mode succeeds via CLI + utq verify --strict-align --check-sha256
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc_ok = cli.main(
                    ["finalize", str(out_dir), "--base-dir", str(base_dir), "--ple-dir", str(ple_dir), "--json"]
                )
            self.assertEqual(rc_ok, 0, err_buf.getvalue())
            res = json.loads(out_buf.getvalue())
            self.assertEqual(res["packaging_mode"], "complete")

            out_v, err_v = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_v), contextlib.redirect_stderr(err_v):
                rc_v = cli.main(["verify", str(out_dir), "--strict-align", "--check-sha256", "--json"])
            self.assertEqual(rc_v, 0, err_v.getvalue())
            vres = json.loads(out_v.getvalue())
            self.assertTrue(vres["ok"])
            self.assertEqual(vres["warnings"], [])


@unittest.skipUnless(
    _HAS_MLX and _RUN_LIVE_METAL,
    "Opt-in live Metal GPU test disabled (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon with MLX)",
)
class TestMlxOffloadedFp8Ple(unittest.TestCase):
    def test_offloaded_fp8_ngram_embedding_zero_ulp_parity_and_zero_params(self) -> None:
        import mlx.core as mx
        import numpy as np

        from utq.mlx import OffloadedFP8NGramEmbedding
        from utq.mlx.ple_fp8 import _read_scalar_scale_mx, prepare_mlx_fp8_ple_offload

        # Test all finite FP8 E4M3 codes (exclude 0x7F and 0xFF which are NaN) across BF16, F16, F32 scales
        finite_codes = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
        # Pad to 16 rows x 16 cols = 256 bytes using valid finite codes
        grid_u8 = np.resize(finite_codes, (16, 16)).astype(np.uint8)

        scale_cases = [
            ("BF16", struct.pack("<H", 0x3BA8)),
            ("F16", np.array([0.005127], dtype="<f2").tobytes()),
            ("F32", np.array([0.005126953125], dtype="<f4").tobytes()),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for dt_name, sc_bytes in scale_cases:
                sf_path = root / f"ple_{dt_name}.safetensors"
                _write_unaligned_safetensors(
                    sf_path,
                    {
                        f"{_PLE_PFX}.weight_scale": (dt_name, [1], sc_bytes),
                        f"{_PLE_PFX}.shard_0.weight": ("F8_E4M3", [16, 16], grid_u8.tobytes()),
                    },
                )
                hdr, poff, _ = read_safetensors_header(sf_path)
                scale_mx = _read_scalar_scale_mx(mx, sf_path, hdr[f"{_PLE_PFX}.weight_scale"], poff)
                emb = OffloadedFP8NGramEmbedding(sf_path, hdr[f"{_PLE_PFX}.shard_0.weight"], poff, scale_mx)

                # Zero registered parameters (0 GB eager eval)
                self.assertEqual(emb.parameters(), {})

                # Eager reference matching mlx_vlm/models/qwen4_exp/fp8.py:123-125
                eager_loaded = mx.load(str(sf_path))
                ref_table = mx.from_fp8(eager_loaded[f"{_PLE_PFX}.shard_0.weight"], dtype=mx.bfloat16) * eager_loaded[
                    f"{_PLE_PFX}.weight_scale"
                ].reshape(())

                for idx_arr in (
                    mx.array([0, 3, 15, 3, 7], dtype=mx.int32),
                    mx.array([[1, 2, 14], [15, 0, 8]], dtype=mx.int32),
                    mx.array([], dtype=mx.int32),
                ):
                    got = emb(idx_arr)
                    exp = ref_table[idx_arr]
                    mx.eval(got, exp)
                    self.assertEqual(got.dtype, exp.dtype)
                    self.assertEqual(tuple(got.shape), tuple(exp.shape))
                    if got.size > 0:
                        if got.dtype == mx.bfloat16:
                            self.assertEqual(int((got.view(mx.uint16) != exp.view(mx.uint16)).sum().item()), 0)
                        elif got.dtype == mx.float16:
                            self.assertEqual(int((got.view(mx.uint16) != exp.view(mx.uint16)).sum().item()), 0)
                        else:
                            self.assertEqual(int((got.view(mx.uint32) != exp.view(mx.uint32)).sum().item()), 0)

                with self.assertRaises(IndexError):
                    emb(mx.array([16], dtype=mx.int32))
                with self.assertRaises(IndexError):
                    emb(mx.array([-1], dtype=mx.int32))

            # End-to-end prepare_mlx_fp8_ple_offload binding on pure + mixed files
            _, ple_dir, _ = _build_synthetic_qwen4_ple_fixture(root / "bind")

            class _FakeShard:
                def __init__(self) -> None:
                    self.weight = mx.zeros((8, 16), dtype=mx.bfloat16)

            fake_ngram = types.SimpleNamespace(shards=[_FakeShard() for _ in range(4)])
            fake_layer0 = types.SimpleNamespace()
            fake_layer1 = types.SimpleNamespace(
                ple=types.SimpleNamespace(ple_embedding=types.SimpleNamespace(ngram_embedding=fake_ngram))
            )
            fake_model = types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[fake_layer0, fake_layer1]))

            p1 = ple_dir / "model-00001-of-00002.safetensors"
            p2 = ple_dir / "model-00002-of-00002.safetensors"
            skip_files, skip_keys = prepare_mlx_fp8_ple_offload(fake_model, [p1, p2])
            self.assertEqual(skip_files, {p1})
            self.assertIn(f"{_PLE_PFX}.weight_scale", skip_keys)
            for si in range(4):
                self.assertIsInstance(fake_ngram.shards[si], OffloadedFP8NGramEmbedding)
                self.assertIn(f"{_PLE_PFX}.shard_{si}.weight", skip_keys)
            # Lookup on bound tail shard matches eager dequant bit-for-bit
            tail_loaded = mx.load(str(p2))
            sc_loaded = mx.load(str(p1))[f"{_PLE_PFX}.weight_scale"].reshape(())
            ref_s3 = mx.from_fp8(tail_loaded[f"{_PLE_PFX}.shard_3.weight"], dtype=mx.bfloat16) * sc_loaded
            got_s3 = fake_ngram.shards[3](mx.array([0, 4, 7], dtype=mx.int32))
            mx.eval(ref_s3, got_s3)
            self.assertEqual(int((got_s3.view(mx.uint16) != ref_s3[mx.array([0, 4, 7])].view(mx.uint16)).sum().item()), 0)

            # Missing weight_scale fails closed in prepare_mlx_fp8_ple_offload
            _, ple_nosc, _ = _build_synthetic_qwen4_ple_fixture(root / "bind_nosc", include_scale=False)
            fake_ngram2 = types.SimpleNamespace(shards=[_FakeShard() for _ in range(4)])
            fake_model2 = types.SimpleNamespace(
                language_model=types.SimpleNamespace(
                    layers=[
                        types.SimpleNamespace(),
                        types.SimpleNamespace(
                            ple=types.SimpleNamespace(ple_embedding=types.SimpleNamespace(ngram_embedding=fake_ngram2))
                        ),
                    ]
                )
            )
            with self.assertRaisesRegex(ValueError, "weight_scale"):
                prepare_mlx_fp8_ple_offload(
                    fake_model2,
                    [
                        ple_nosc / "model-00001-of-00002.safetensors",
                        ple_nosc / "model-00002-of-00002.safetensors",
                    ],
                )


@unittest.skipUnless(_HAS_TORCH, "requires torch + safetensors")
class TestHfShardedFp8PlePassthrough(unittest.TestCase):
    def test_sharded_fp8_ple_applies_weight_scale_and_fails_closed_without_scale(self) -> None:
        import torch
        import torch.nn as nn

        from utq.hf.loader import _load_passthrough_weights

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _, ple_dir, _ = _build_synthetic_qwen4_ple_fixture(root / "hf_ok")
            p1 = ple_dir / "model-00001-of-00002.safetensors"
            p2 = ple_dir / "model-00002-of-00002.safetensors"

            class _TinyPleModel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.ngram_embedding = nn.Embedding(32, 16, dtype=torch.bfloat16)

            model = _TinyPleModel()
            sharded_groups = {
                _PLE_PFX: [
                    (0, f"{_PLE_PFX}.shard_0.weight", p1),
                    (1, f"{_PLE_PFX}.shard_1.weight", p1),
                    (2, f"{_PLE_PFX}.shard_2.weight", p2),
                    (3, f"{_PLE_PFX}.shard_3.weight", p2),
                ]
            }
            pt_map = {f"{_PLE_PFX}.weight_scale": p1}

            def _map(k: str) -> str:
                if k.startswith(_PLE_PFX):
                    return "ngram_embedding" + k[len(_PLE_PFX) :]
                return k

            _load_passthrough_weights(
                model,
                pt_map,
                sharded_groups,
                dev=torch.device("cpu"),
                out_dtype=torch.bfloat16,
                map_name=_map,
                is_text_only_model=True,
                has_overlay=False,
            )

            # Compare bit-for-bit against exact FP32 scale dequant reference
            from safetensors import safe_open

            with safe_open(str(p1), framework="pt", device="cpu") as f1, safe_open(
                str(p2), framework="pt", device="cpu"
            ) as f2:
                sc_f32 = f1.get_tensor(f"{_PLE_PFX}.weight_scale").float()
                parts = [
                    (f1.get_tensor(f"{_PLE_PFX}.shard_0.weight").float() * sc_f32).to(torch.bfloat16),
                    (f1.get_tensor(f"{_PLE_PFX}.shard_1.weight").float() * sc_f32).to(torch.bfloat16),
                    (f2.get_tensor(f"{_PLE_PFX}.shard_2.weight").float() * sc_f32).to(torch.bfloat16),
                    (f2.get_tensor(f"{_PLE_PFX}.shard_3.weight").float() * sc_f32).to(torch.bfloat16),
                ]
                expected = torch.cat(parts, dim=0)

            self.assertTrue(
                torch.equal(model.ngram_embedding.weight.view(torch.uint16), expected.view(torch.uint16))
            )

            # Missing companion weight_scale must fail closed (never silently load raw FP8 codes)
            model_nosc = _TinyPleModel()
            with self.assertRaisesRegex(ValueError, "missing its companion scale tensor"):
                _load_passthrough_weights(
                    model_nosc,
                    {},
                    sharded_groups,
                    dev=torch.device("cpu"),
                    out_dtype=torch.bfloat16,
                    map_name=_map,
                    is_text_only_model=True,
                    has_overlay=False,
                )


if __name__ == "__main__":
    unittest.main()
