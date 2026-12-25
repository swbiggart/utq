#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib unit tests for the OOM-safe hardware-budget planner (`utq.allocate.vram_budget`)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.geometry import GIB  # noqa: E402
from utq.allocate import (  # noqa: E402
    compute_vram_budget,
    kv_cache_bytes,
    plan_allocation,
    runtime_overhead_bytes,
)
from utq.cli import main as cli_main  # noqa: E402
from utq.cli.plan_render import render_plan  # noqa: E402
from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli_main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _write_synthetic_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    itemsize = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4}
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * itemsize[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hb = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        fh.write(b"\x00" * min(offset, 64))


def _make_dense_model_dir(root: pathlib.Path, config: dict[str, Any], *, n_layers: int = 4, dim: int = 256) -> pathlib.Path:
    mdir = root / "synth-model"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [1024, dim]),
        "lm_head.weight": ("BF16", [1024, dim]),
    }
    for i in range(n_layers):
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = ("BF16", [dim * 4, dim])
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = ("BF16", [dim * 4, dim])
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = ("BF16", [dim, dim * 4])
    _write_synthetic_safetensors(mdir / "model.safetensors", tensors)
    return mdir


def _make_utq_source_dir(root: pathlib.Path, name: str, *, rx2: int, n_layers: int = 2, e_dim: int = 4) -> pathlib.Path:
    sdir = root / name
    sdir.mkdir(parents=True, exist_ok=True)
    nw = 4 * rx2
    su_raw = struct.pack("<4I", 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)
    wfp = "c" * 64
    for lid in range(n_layers):
        pfx = f"model.layers.{lid}.mlp.experts"
        sr_raw = struct.pack(f"<{e_dim * 32}f", *[float(e + 1) for e in range(e_dim) for _ in range(32)])
        tw_raw = struct.pack(
            f"<{e_dim * 16 * nw}I",
            *([(e * 1000 + lid * 100 + i + rx2) & 0xFFFFFFFF for e in range(e_dim) for i in range(16 * nw)]),
        )
        specs = [
            TensorWriteSpec(f"{pfx}.gate_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_raw),
            TensorWriteSpec(f"{pfx}.gate_proj.scales", "F32", [e_dim, 32], sr_raw),
            TensorWriteSpec(f"{pfx}.gate_proj.signs", "U32", [4], su_raw),
            TensorWriteSpec(f"{pfx}.up_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_raw),
            TensorWriteSpec(f"{pfx}.up_proj.scales", "F32", [e_dim, 32], sr_raw),
            TensorWriteSpec(f"{pfx}.down_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_raw),
            TensorWriteSpec(f"{pfx}.down_proj.scales", "F32", [e_dim, 32], sr_raw),
            TensorWriteSpec(f"{pfx}.down_proj.signs", "U32", [4], su_raw),
        ]
        meta = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
            "mul_const": "0x6B859E4D",
            "bit_order": "lsb_ring",
            "scale_factor": "128.0",
            "bpw_x2": str(rx2),
            "codebook_id": "0" if rx2 <= 7 else "1",
            "base_weights_fingerprint": wfp,
            "model_fingerprint": "a" * 64,
            "weight_content_fp": f"{lid:02x}" + wfp[2:],
            "seed": "0x55545131",
            "layer_idx": str(lid),
            "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
        }
        write_aligned_safetensors_streaming(sdir / f"model-utq-L{lid:03d}.safetensors", specs, metadata=meta)
    (sdir / "utq_config.json").write_text(
        json.dumps(
            {
                "packaging_mode": "overlay",
                "base_model": "org/TestMoE",
                "base_revision": "0" * 40,
                "base_manifest_sha256": "d" * 64,
            }
        ),
        encoding="utf-8",
    )
    return sdir


class TestKvCacheAndRuntimeOverhead(unittest.TestCase):
    def test_gqa_exact_kv_bytes_fp8_bf16_auto(self) -> None:
        cfg = {
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "torch_dtype": "bfloat16",
        }
        kv_fp8, info_fp8 = kv_cache_bytes(cfg, max_model_len=8192, kv_cache_dtype="fp8")
        kv_bf16, info_bf16 = kv_cache_bytes(cfg, max_model_len=8192, kv_cache_dtype="bf16")
        kv_auto, _ = kv_cache_bytes(cfg, max_model_len=8192, kv_cache_dtype="auto")

        expected_fp8 = 32 * 8 * (128 + 128) * 1 * 8192
        self.assertEqual(kv_fp8, expected_fp8)
        self.assertEqual(kv_bf16, expected_fp8 * 2)
        self.assertEqual(kv_auto, kv_bf16)
        self.assertEqual(info_fp8["kv_layout"], "gqa")
        self.assertEqual(info_bf16["kv_elem_bytes"], 2)

    def test_mla_deepseek_kv_bytes(self) -> None:
        cfg = {
            "model_type": "deepseek_v3",
            "num_hidden_layers": 61,
            "hidden_size": 7168,
            "num_attention_heads": 128,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
        }
        kv_fp8, info_fp8 = kv_cache_bytes(cfg, max_model_len=32768, kv_cache_dtype="fp8")
        kv_bf16, _ = kv_cache_bytes(cfg, max_model_len=32768, kv_cache_dtype="bf16")
        # fp8 latent (512*1) + bf16 rope key (64*2) = 640 B/tok/layer
        self.assertEqual(kv_fp8, 61 * 32768 * (512 * 1 + 64 * 2))
        self.assertEqual(kv_bf16, 61 * 32768 * (512 * 2 + 64 * 2))
        self.assertEqual(info_fp8["kv_layout"], "mla")
        self.assertEqual(info_fp8["attention_layers"], 61)

    def test_hybrid_qwen4_linear_and_full_attention_plus_vlm_text_config(self) -> None:
        layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
        cfg = {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "layer_types": layer_types,
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
            },
        }
        kv_8k, info_8k = kv_cache_bytes(cfg, max_model_len=8192, kv_cache_dtype="fp8")
        kv_32k, info_32k = kv_cache_bytes(cfg, max_model_len=32768, kv_cache_dtype="fp8")
        self.assertEqual(info_8k["kv_layout"], "hybrid_recurrent")
        self.assertEqual(info_8k["full_attention_layers"], 10)
        self.assertEqual(info_8k["recurrent_layers"], 30)
        # Only 10 full-attention layers scale linearly with context length; 30 linear layers stay constant!
        self.assertEqual(info_8k["recurrent_state_bytes"], info_32k["recurrent_state_bytes"])
        delta_kv = kv_32k - kv_8k
        expected_delta = 10 * 2 * (256 + 256) * 1 * (32768 - 8192)
        self.assertEqual(delta_kv, expected_delta)

        # Also test full_attention_interval fallback without explicit layer_types
        cfg_iv = dict(cfg["text_config"])
        del cfg_iv["layer_types"]
        cfg_iv["full_attention_interval"] = 4
        kv_iv, info_iv = kv_cache_bytes(cfg_iv, max_model_len=8192, kv_cache_dtype="fp8")
        self.assertEqual(kv_iv, kv_8k)
        self.assertEqual(info_iv["full_attention_layers"], 10)
        self.assertEqual(info_iv["recurrent_layers"], 30)

    def test_sliding_window_attention_caps_sliding_layers(self) -> None:
        cfg = {
            "num_hidden_layers": 8,
            "hidden_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"] * 6 + ["full_attention"] * 2,
        }
        kv_b, info = kv_cache_bytes(cfg, max_model_len=16384, kv_cache_dtype="fp8")
        self.assertEqual(info["kv_layout"], "sliding_window")
        per_tok = 4 * (128 + 128) * 1
        self.assertEqual(kv_b, (6 * 2048 + 2 * 16384) * per_tok)

    def test_formula_tp_reserve_and_validation_fail_closed(self) -> None:
        cfg = {
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        }
        mb = compute_vram_budget(
            24.0,
            config=cfg,
            max_model_len=8192,
            tensor_parallel_size=2,
            kv_cache_dtype="fp8",
            gpu_memory_utilization=0.90,
            reserve_gib=1.5,
        )
        dev_b = int(round(24.0 * GIB))
        kv_b, _ = kv_cache_bytes(cfg, max_model_len=8192, kv_cache_dtype="fp8")
        rt_b = runtime_overhead_bytes(cfg, 2, max_model_len=8192, reserve_gib=1.5)
        self.assertEqual(rt_b, int(round(1.5 * GIB)) * 2)
        expected_safe = int(math.floor(2 * dev_b * 0.90)) - kv_b - rt_b
        self.assertEqual(mb["safe_weight_budget_bytes"], expected_safe)
        self.assertEqual(mb["tensor_parallel_size"], 2)
        self.assertEqual(mb["kv_cache_dtype"], "fp8")
        self.assertEqual(mb["gpu_memory_utilization"], 0.90)

        # Invalid parameters fail closed
        for bad_kw in (
            {"device_memory_gib": 0.0},
            {"device_memory_gib": -16.0},
            {"device_memory_gib": 24.0, "max_model_len": 0},
            {"device_memory_gib": 24.0, "tensor_parallel_size": 0},
            {"device_memory_gib": 24.0, "kv_cache_dtype": "int4"},
            {"device_memory_gib": 24.0, "gpu_memory_utilization": 0.05},
            {"device_memory_gib": 24.0, "gpu_memory_utilization": 1.0},
            {"device_memory_gib": 24.0, "reserve_gib": -0.5},
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_kw}"):
                compute_vram_budget(**bad_kw)

        # Exhausted memory (huge KV cache on tiny GPU) fails closed
        with self.assertRaisesRegex(ValueError, "Infeasible hardware budget"):
            compute_vram_budget(4.0, config=cfg, max_model_len=131072, kv_cache_dtype="bf16")


class TestVramBudgetCliIntegration(unittest.TestCase):
    def test_plan_cli_device_memory_gib_json_render_and_fail_closed(self) -> None:
        cfg = {
            "model_type": "llama",
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
        }
        with tempfile.TemporaryDirectory() as td:
            mdir = _make_dense_model_dir(pathlib.Path(td), cfg, n_layers=4, dim=256)
            rc, out, err = _run_cli([
                "plan", str(mdir),
                "--device-memory-gib", "1.0",
                "--max-model-len", "4096",
                "-tp", "2",
                "--kv-cache-dtype", "fp8",
                "--gpu-memory-utilization", "0.90",
                "--reserve-gib", "0.05",
                "--json",
            ])
            self.assertEqual(rc, 0, err)
            self.assertEqual(err, "")
            plan = json.loads(out)
            self.assertEqual(plan["schema_version"], "utq.plan.v1")
            self.assertEqual(plan["budget_mode"], "device_memory_gib")
            mb = plan["memory_budget"]
            for key in (
                "device_memory_bytes",
                "tensor_parallel_size",
                "max_model_len",
                "kv_cache_dtype",
                "gpu_memory_utilization",
                "kv_cache_bytes",
                "runtime_overhead_bytes",
                "safe_weight_budget_bytes",
                "fits_margin_bytes",
            ):
                self.assertIn(key, mb)
            self.assertEqual(mb["tensor_parallel_size"], 2)
            self.assertEqual(mb["max_model_len"], 4096)
            self.assertGreaterEqual(mb["fits_margin_bytes"], 0)

            # Human renderer shows Hardware summary line
            txt_plain = render_plan(plan, color=False, width=92)
            txt_rich = render_plan(plan, color=True, width=92)
            self.assertIn("Hardware:", txt_plain)
            self.assertIn("Hardware", txt_rich)

            # Mutual exclusivity with --target-gib -> exit 2
            rc_mut, _, _ = _run_cli([
                "plan", str(mdir), "--device-memory-gib", "24", "--target-gib", "16", "--json"
            ])
            self.assertEqual(rc_mut, 2)

            # Conflict with non-zero --kv-gib -> exit 2
            rc_kv, _, _ = _run_cli([
                "plan", str(mdir), "--device-memory-gib", "24", "--kv-gib", "2.0", "--json"
            ])
            self.assertEqual(rc_kv, 2)

            # Fail closed when safe_weight_budget cannot fit the model
            with self.assertRaisesRegex(ValueError, "Infeasible"):
                plan_allocation(
                    mdir,
                    device_memory_gib=0.001,
                    max_model_len=8192,
                    reserve_gib=0.0009,
                )

    def test_search_cli_device_memory_gib_attaches_memory_budget(self) -> None:
        fake_res = {
            "ok": True,
            "query": {"base_model": None, "author": None, "compat_id": None, "limit": 10},
            "total_repos": 0,
            "authors": [],
        }
        with mock.patch("utq.cli.cmd_index_ops.search_utq_models", return_value=fake_res):
            # Fail closed when --device-memory-gib is passed without resolvable model config geometry
            rc, out, err = _run_cli([
                "search",
                "--device-memory-gib", "24",
                "--max-model-len", "16384",
                "-tp", "1",
                "--kv-cache-dtype", "fp8",
                "--gpu-memory-utilization", "0.85",
                "--json",
            ])
        self.assertEqual(rc, 2)
        payload = json.loads(out)
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["code"], "ERR_INVALID_ARGS")

    def test_mix_cli_device_memory_gib_emits_memory_budget_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            s_low = _make_utq_source_dir(root, "src_2p0", rx2=4, n_layers=2, e_dim=4)
            s_hi = _make_utq_source_dir(root, "src_3p0", rx2=6, n_layers=2, e_dim=4)
            # Place config.json in a local source dir so mix discovers architecture config cleanly
            (s_low / "config.json").write_text(
                json.dumps(
                    {
                        "num_hidden_layers": 2,
                        "hidden_size": 256,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 64,
                        "vocab_size": 1024,
                    }
                ),
                encoding="utf-8",
            )
            bc_path = root / "base_components.json"
            bc_path.write_text(
                json.dumps({"dense": {"default": "bf16", "variants": {"bf16": {"resident_gib": 0.01}}}}),
                encoding="utf-8",
            )
            idx_path = root / "utq_index.json"
            rc_b, _, err_b = _run_cli([
                "index", "build",
                "--source", str(s_low),
                "--source", str(s_hi),
                "--base-model", "org/Synth-MoE",
                "--base-components", str(bc_path),
                "-o", str(idx_path),
            ])
            self.assertEqual(rc_b, 0, err_b)

            # Index without base_components MUST fail closed under --device-memory-gib
            idx_no_bc = root / "utq_index_nobc.json"
            rc_nb, _, _ = _run_cli([
                "index", "build",
                "--source", str(s_low),
                "--source", str(s_hi),
                "--base-model", "org/Synth-MoE",
                "-o", str(idx_no_bc),
            ])
            self.assertEqual(rc_nb, 0)
            rc_fail_bc, out_fail_bc, _ = _run_cli([
                "mix", "--index", str(idx_no_bc), "--device-memory-gib", "1.0",
                "--reserve-gib", "0.05", "-o", str(root / "o_nobc"), "--dry-run", "--json",
            ])
            self.assertEqual(rc_fail_bc, 2, out_fail_bc)

            # Feasible dry-run mix with --device-memory-gib emits memory_budget
            rc_m, out_m, err_m = _run_cli([
                "mix",
                "--index", str(idx_path),
                "--device-memory-gib", "1.0",
                "--max-model-len", "4096",
                "-tp", "1",
                "--kv-cache-dtype", "fp8",
                "--reserve-gib", "0.05",
                "-o", str(root / "out_mix"),
                "--dry-run",
                "--json",
            ])
            self.assertEqual(rc_m, 0, out_m + err_m)
            payload = json.loads(out_m)
            self.assertIn("memory_budget", payload)
            self.assertIn("memory_budget", payload["plan"])
            self.assertGreaterEqual(payload["memory_budget"]["fits_margin_bytes"], 0)

            # Mutually exclusive with --target-gib -> exit 2
            rc_bad, _, _ = _run_cli([
                "mix", "--index", str(idx_path),
                "--device-memory-gib", "24", "--target-gib", "16",
                "-o", str(root / "o2"), "--dry-run", "--json",
            ])
            self.assertEqual(rc_bad, 2)

            # Fail closed when hardware budget is too small to fit even minimum source tier
            rc_oom, out_oom, _ = _run_cli([
                "mix", "--index", str(idx_path),
                "--device-memory-gib", "0.0001",
                "--reserve-gib", "0.0",
                "-o", str(root / "o3"), "--dry-run", "--json",
            ])
            self.assertNotEqual(rc_oom, 0)
            self.assertIs(json.loads(out_oom)["ok"], False)


if __name__ == "__main__":
    unittest.main()
