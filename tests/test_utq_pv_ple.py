# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v0.2.1 preset defaults, gated post-quant PV-Tuning, and PLE repackaging."""
from __future__ import annotations

import argparse
import array
import hashlib
import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

HAS_NUMPY = importlib.util.find_spec("numpy") is not None

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._cli_util import CliUsageError  # noqa: E402
from utq.cli.cmd_tune import _maybe_run_post_quant_pv_tune, _validate_post_quant_pv_tune_args  # noqa: E402
from utq.cli.common import (  # noqa: E402
    PRESET_DEFAULTS,
    PRESET_EXTENDED_DEFAULTS,
    _resolve_preset,
    resolve_preset_defaults,
)
from utq.cli.convert_pv import evaluate_inline_pv_gate, run_gated_post_quant_pv_tune  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FEATURE_NF4_PLE_GS64,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)
from utq.pack.repackage_ple import check_pv_student_ple_independence, repackage_ple_checkpoint  # noqa: E402

_PLE_PFX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def _write_unaligned_safetensors(
    path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]], *, metadata: dict[str, str] | None = None,
) -> None:
    hdr: dict[str, object] = {"__metadata__": dict(metadata)} if metadata is not None else {}
    off, payloads = 0, []
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        payloads.append(raw)
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw_hdr)))
        fh.write(raw_hdr)
        for blob in payloads:
            fh.write(blob)


def _write_minimal_utq_layer_shard(
    path: pathlib.Path, *, pfx: str = "model.language_model.layers.0.self_attn.q_proj",
) -> None:
    specs = [
        TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 32], array.array("I", [0x11223344] * 512).tobytes()),
        TensorWriteSpec(f"{pfx}.scales", "F32", [32], array.array("f", [0.25] * 32).tobytes()),
        TensorWriteSpec(f"{pfx}.signs", "U32", [4], array.array("I", [0xA5A5A5A5] * 4).tobytes()),
    ]
    meta = {
        "schema_version": "utq.v1", "format": "utq.v1", "format_version": str(UTQ_FORMAT_VERSION),
        "min_reader_version": "1", "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER,
        "codebook_id": "2", "bpw_x2": "8", "layer_idx": "0", "scope": "dense",
        "block_ldl": "8", "warm_steps": "64", "used_hessian": "true",
    }
    write_aligned_safetensors_streaming(path, specs, metadata=meta)


def _build_ple_roundtrip_fixture(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Create synthetic BF16 base, FP8 PLE donor (width=64 for NF4 group-64), and UTQ overlay."""
    base_dir, fp8_dir, utq_dir = root / "base_bf16", root / "donor_fp8", root / "ckpt_utq"
    for d in (base_dir, fp8_dir, utq_dir):
        d.mkdir(parents=True)

    base_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe", "num_hidden_layers": 1, "hidden_size": 128,
            "ple_layer_ids": [2], "split_ngram_parts": 4, "dtype": "bfloat16",
        },
        "vision_config": {"depth": 1},
    }
    (base_dir / "config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (base_dir / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")

    ple_rows, ple_dim = 8, 64
    base_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.language_model.layers.0.self_attn.q_proj.weight": ("BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
        "model.language_model.norm.weight": ("BF16", [128], b"\x3f\x80" * 128),
        "model.visual.blocks.0.attn.qkv.weight": ("BF16", [16, 16], b"\x00" * (16 * 16 * 2)),
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": ("I64", [3], b"\x01" * 24),
    }
    for si in range(4):
        base_tensors[f"{_PLE_PFX}.shard_{si}.weight"] = (
            "BF16", [ple_rows, ple_dim], struct.pack("<H", 0x3F80 + si) * (ple_rows * ple_dim),
        )
    base_sf = base_dir / "model-00001-of-00001.safetensors"
    _write_unaligned_safetensors(base_sf, base_tensors)
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": base_sf.stat().st_size}, "weight_map": {k: base_sf.name for k in base_tensors}}, indent=2) + "\n",
        encoding="utf-8",
    )

    fp8_cfg = dict(base_cfg)
    fp8_cfg["quantization_config"] = {"quant_method": "fp8", "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]}
    (fp8_dir / "config.json").write_text(json.dumps(fp8_cfg, indent=2) + "\n", encoding="utf-8")
    (fp8_dir / "NOTICE").write_text("FP8 PLE donor notice\n", encoding="utf-8")

    pure_fp8 = {
        f"{_PLE_PFX}.weight_scale": ("BF16", [1], struct.pack("<H", 0x3BA8)),
        f"{_PLE_PFX}.shard_0.weight": ("F8_E4M3", [ple_rows, ple_dim], bytes((i * 7 + 1) % 120 for i in range(ple_rows * ple_dim))),
        f"{_PLE_PFX}.shard_1.weight": ("F8_E4M3", [ple_rows, ple_dim], bytes((i * 11 + 3) % 120 for i in range(ple_rows * ple_dim))),
    }
    mixed_fp8 = {
        f"{_PLE_PFX}.shard_2.weight": ("F8_E4M3", [ple_rows, ple_dim], bytes((i * 13 + 5) % 120 for i in range(ple_rows * ple_dim))),
        f"{_PLE_PFX}.shard_3.weight": ("F8_E4M3", [ple_rows, ple_dim], bytes((i * 17 + 9) % 120 for i in range(ple_rows * ple_dim))),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("F8_E4M3", [16, 16], b"\x12" * 256),
    }
    p1, p2 = fp8_dir / "model-00001-of-00002.safetensors", fp8_dir / "model-00002-of-00002.safetensors"
    _write_unaligned_safetensors(p1, pure_fp8)
    _write_unaligned_safetensors(p2, mixed_fp8)
    wmap_fp8 = {**{k: p1.name for k in pure_fp8}, **{k: p2.name for k in mixed_fp8}}
    (fp8_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": p1.stat().st_size + p2.stat().st_size}, "weight_map": wmap_fp8}, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_minimal_utq_layer_shard(utq_dir / "model-utq-L000.safetensors")
    return base_dir, fp8_dir, utq_dir


def _make_pv_args(
    pv_corpus: pathlib.Path,
    *,
    preset: str = "balanced",
    max_docs: int = 1568,
    pv_docs: int | None = None,
    pv_preset: str | None = None,
    pv_discrete_scope: str | None = None,
    pv_top_experts: int | None = None,
    keep_pre_pv: bool = False,
    pv_skip_gate: bool = False,
    check_sha256: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        pv_tune=True, pv_corpus=str(pv_corpus), pv_preset=pv_preset, pv_docs=pv_docs,
        pv_discrete_scope=pv_discrete_scope, pv_top_experts=pv_top_experts,
        keep_pre_pv=keep_pre_pv, pv_skip_gate=pv_skip_gate, preset=preset,
        max_docs=max_docs, tokens_per_doc=1024, seed=42, check_sha256=check_sha256,
        no_tui=True, json=False,
    )


class TestPresetDefaultsV021(unittest.TestCase):
    def test_preset_defaults_invariance_and_max_extension(self) -> None:
        self.assertEqual(PRESET_DEFAULTS["fast"], (1, 32))
        self.assertEqual(PRESET_DEFAULTS["balanced"], (8, 128))
        self.assertEqual(PRESET_DEFAULTS["quality"], (8, 128))
        self.assertEqual(PRESET_DEFAULTS["max"], (8, 128))
        self.assertEqual(_resolve_preset("max", None, None), (8, 128))
        self.assertEqual(_resolve_preset("balanced", 1, None), (1, 128))

        expected = {
            "fast": {"block_ldl": 1, "warm_steps": 32, "default_mode": "standard", "default_max_docs": 64, "default_pv_preset": "fast"},
            "balanced": {"block_ldl": 8, "warm_steps": 128, "default_mode": "standard", "default_max_docs": 64, "default_pv_preset": "balanced"},
            "quality": {"block_ldl": 8, "warm_steps": 128, "default_mode": "standard", "default_max_docs": 64, "default_pv_preset": "balanced"},
            "max": {"block_ldl": 8, "warm_steps": 128, "default_mode": "standard", "default_max_docs": 1568, "default_pv_preset": "thorough"},
        }
        self.assertEqual(PRESET_EXTENDED_DEFAULTS, expected)
        for name, exp_dict in expected.items():
            got = resolve_preset_defaults(name)
            self.assertEqual(got, exp_dict)
            got["default_max_docs"] = -1
            self.assertEqual(resolve_preset_defaults(name)["default_max_docs"], exp_dict["default_max_docs"])
        with self.assertRaises(CliUsageError):
            resolve_preset_defaults("ultra")


class TestGatedPostQuantPvTune(unittest.TestCase):
    def _make_pre_pv_dir(self, root: pathlib.Path, name: str = "out_ckpt") -> tuple[pathlib.Path, pathlib.Path]:
        out_dir = root / name
        out_dir.mkdir(parents=True)
        (out_dir / "marker.txt").write_text("pre_pv_baseline\n", encoding="utf-8")
        corpus = root / "pv_corpus.jsonl"
        corpus.write_text('{"text": "clean pv training document alpha beta gamma"}\n', encoding="utf-8")
        return out_dir, corpus

    def test_decoupled_pv_docs_scope_top_experts_and_max_preset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir, corpus = self._make_pre_pv_dir(root)
            seen: dict[str, object] = {}

            def _fake_runner(**kw: object) -> dict[str, object]:
                seen.update(kw)
                cand = pathlib.Path(str(kw["out_dir"]))
                cand.mkdir(parents=True, exist_ok=True)
                (cand / "marker.txt").write_text("pv_candidate\n", encoding="utf-8")
                return {
                    "out_dir": str(cand), "verified": True,
                    "stage2": {"initial_val_kl": 0.120, "best_val_kl": 0.095, "improved": True},
                }

            args_max = _make_pv_args(
                corpus, preset="max", max_docs=1568, pv_docs=None, pv_preset=None,
                pv_discrete_scope="top_experts", pv_top_experts=24,
            )
            res = run_gated_post_quant_pv_tune(
                args_max, model_dir=root / "base", out_dir=out_dir, device="cpu", gpus=None,
                deterministic=True, pv_runner_fn=_fake_runner, verify_fn=lambda p, **kw: {"ok": True, "dir": str(p)},
            )
            self.assertEqual(seen["cal_docs"], 256)
            cfg = seen["config"]
            self.assertEqual(cfg.stage1.discrete_scope, "top_experts")
            self.assertEqual(cfg.stage1.top_k_experts, 24)
            self.assertEqual((cfg.stage1.pv_cycles, cfg.stage2.steps), (3, 32))
            self.assertEqual(res["promoted"], "pv")
            self.assertTrue(res["gate_passed"])
            self.assertEqual(res["pv_corpus_sha256"], hashlib.sha256(corpus.read_bytes()).hexdigest())
            self.assertEqual((out_dir / "marker.txt").read_text(encoding="utf-8"), "pv_candidate\n")
            self.assertFalse((root / ".utq-pre-pv.out_ckpt").exists())
            self.assertFalse((root / ".utq-pv-cand.out_ckpt").exists())

            args_custom = _make_pv_args(corpus, preset="balanced", max_docs=64, pv_docs=96, pv_discrete_scope="all")
            res2 = run_gated_post_quant_pv_tune(
                args_custom, model_dir=root / "base", out_dir=out_dir, device="cpu", gpus=None,
                deterministic=False, pv_runner_fn=_fake_runner, verify_fn=lambda p, **kw: {"ok": True, "dir": str(p)},
            )
            self.assertEqual(seen["cal_docs"], 96)
            self.assertEqual(seen["config"].stage1.discrete_scope, "all")
            self.assertEqual(res2["pv_preset"], "balanced")

    def test_gate_regression_preserves_baseline_and_rejected_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir, corpus = self._make_pre_pv_dir(root)

            def _regressing_runner(**kw: object) -> dict[str, object]:
                cand = pathlib.Path(str(kw["out_dir"]))
                cand.mkdir(parents=True, exist_ok=True)
                (cand / "marker.txt").write_text("regressed_pv\n", encoding="utf-8")
                return {
                    "out_dir": str(cand), "verified": True,
                    "before_kl": 0.100, "after_kl": 0.095,
                    "before_micro_kl": 0.050, "after_micro_kl": 0.058,
                }

            res = run_gated_post_quant_pv_tune(
                _make_pv_args(corpus), model_dir=root / "base", out_dir=out_dir, device="cpu", gpus=None,
                deterministic=False, pv_runner_fn=_regressing_runner, verify_fn=lambda p, **kw: {"ok": True, "dir": str(p)},
            )
            self.assertEqual(res["promoted"], "pre_pv")
            self.assertFalse(res["gate_passed"])
            self.assertIn("micro_kl regressed", res["gate_reason"])
            self.assertEqual((out_dir / "marker.txt").read_text(encoding="utf-8"), "pre_pv_baseline\n")
            rej_dir = root / "out_ckpt.pv-rejected"
            self.assertTrue(rej_dir.is_dir())
            self.assertEqual(res["preserved_path"], str(rej_dir))
            self.assertEqual((rej_dir / "marker.txt").read_text(encoding="utf-8"), "regressed_pv\n")

    def test_keep_pre_pv_and_skip_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir, corpus = self._make_pre_pv_dir(root)

            def _runner_no_metrics(**kw: object) -> dict[str, object]:
                cand = pathlib.Path(str(kw["out_dir"]))
                cand.mkdir(parents=True, exist_ok=True)
                (cand / "marker.txt").write_text("forced_pv\n", encoding="utf-8")
                return {"out_dir": str(cand), "verified": True}

            res_fc = run_gated_post_quant_pv_tune(
                _make_pv_args(corpus, pv_skip_gate=False), model_dir=root / "base", out_dir=out_dir,
                device="cpu", gpus=None, deterministic=False,
                pv_runner_fn=_runner_no_metrics, verify_fn=lambda p, **kw: {"ok": True, "dir": str(p)},
            )
            self.assertEqual(res_fc["promoted"], "pre_pv")
            self.assertFalse(res_fc["gate_passed"])

            res_skip = run_gated_post_quant_pv_tune(
                _make_pv_args(corpus, keep_pre_pv=True, pv_skip_gate=True), model_dir=root / "base", out_dir=out_dir,
                device="cpu", gpus=None, deterministic=False,
                pv_runner_fn=_runner_no_metrics, verify_fn=lambda p, **kw: {"ok": True, "dir": str(p)},
            )
            self.assertEqual(res_skip["promoted"], "pv")
            self.assertTrue(res_skip["gate_skipped"])
            self.assertEqual((out_dir / "marker.txt").read_text(encoding="utf-8"), "forced_pv\n")
            kept_pre = root / "out_ckpt.pre-pv"
            self.assertEqual(res_skip["preserved_path"], str(kept_pre))
            self.assertEqual((kept_pre / "marker.txt").read_text(encoding="utf-8"), "pre_pv_baseline\n")

    def test_crash_recovery_restores_baseline_and_stale_stage_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir, corpus = self._make_pre_pv_dir(root)

            def _crashing_runner(**kw: object) -> dict[str, object]:
                self.assertEqual(pathlib.Path(str(kw["checkpoint"])), out_dir)
                self.assertEqual((out_dir / "marker.txt").read_text(encoding="utf-8"), "pre_pv_baseline\n")
                cand = pathlib.Path(str(kw["out_dir"]))
                cand.mkdir(parents=True, exist_ok=True)
                (cand / "partial.bin").write_bytes(b"partial")
                raise RuntimeError("simulated OOM mid-PV")

            with self.assertRaisesRegex(RuntimeError, "baseline intact at"):
                run_gated_post_quant_pv_tune(
                    _make_pv_args(corpus), model_dir=root / "base", out_dir=out_dir, device="cpu", gpus=None,
                    deterministic=False, pv_runner_fn=_crashing_runner, verify_fn=lambda p, **kw: {"ok": True, "dir": str(p)},
                )
            self.assertEqual((out_dir / "marker.txt").read_text(encoding="utf-8"), "pre_pv_baseline\n")
            with self.assertRaisesRegex(CliUsageError, "Refusing to clobber"):
                run_gated_post_quant_pv_tune(
                    _make_pv_args(corpus), model_dir=root / "base", out_dir=out_dir, device="cpu", gpus=None,
                    deterministic=False, pv_runner_fn=_crashing_runner, verify_fn=lambda p, **kw: {"ok": True, "dir": str(p)},
                )

    def test_cmd_tune_delegation_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir, corpus = self._make_pre_pv_dir(root)
            with self.assertRaises(CliUsageError):
                _validate_post_quant_pv_tune_args(_make_pv_args(corpus, pv_discrete_scope="invalid_scope"))
            with self.assertRaises(CliUsageError):
                _validate_post_quant_pv_tune_args(_make_pv_args(corpus, pv_docs=0))

            def _fake_pipeline(**kw: object) -> dict[str, object]:
                cand = pathlib.Path(str(kw["out_dir"]))
                cand.mkdir(parents=True, exist_ok=True)
                (cand / "marker.txt").write_text("delegated_pv\n", encoding="utf-8")
                return {"out_dir": str(cand), "verified": True, "gate": {"status": "pass", "reason": "ok"}}

            with (
                mock.patch("utq.cli.cmd_tune.run_pv_pipeline", side_effect=_fake_pipeline),
                mock.patch("utq.cli.convert_pv.verify_utq_dir", return_value={"ok": True}),
            ):
                res = _maybe_run_post_quant_pv_tune(
                    _make_pv_args(corpus), model_dir=str(root / "base"), ckpt_dir=out_dir,
                    device="cpu", gpus=None, deterministic=False,
                )
            assert res is not None
            self.assertEqual(res["promoted"], "pv")
            self.assertEqual((out_dir / "marker.txt").read_text(encoding="utf-8"), "delegated_pv\n")

            (out_dir / "pv_tuning_manifest.json").write_text(json.dumps({"corpus_sha256": "b" * 64}), encoding="utf-8")
            ok, reason, _ = evaluate_inline_pv_gate(
                {"before_kl": 0.12, "after_kl": 0.10}, pre_pv_dir=out_dir, cand_dir=out_dir, pv_corpus_sha256="a" * 64,
            )
            self.assertFalse(ok)
            self.assertIn("corpus_sha256", reason)


class TestRepackagePleRoundTrip(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_bf16_to_fp8_to_nf4_to_bf16_roundtrip_and_ple_independence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir, fp8_dir, ckpt_bf16 = _build_ple_roundtrip_fixture(root)

            finalize_utq_dir(ckpt_bf16, complete_from=base_dir, ple_dir=base_dir)
            (ckpt_bf16 / "utq_manifest.json").write_text(
                json.dumps({"schema_version": "utq.v1", "ple_embedding_dtype": "bfloat16"}, indent=2) + "\n",
                encoding="utf-8",
            )
            indep_no_pv = check_pv_student_ple_independence(ckpt_bf16)
            self.assertFalse(indep_no_pv["pv_tuned"])
            self.assertEqual(indep_no_pv["pv_student_ple_source"], "not_pv_tuned")

            (ckpt_bf16 / "pv_tuning_manifest.json").write_text(
                json.dumps({"schema_version": "utq.pv_tuning.v1", "mode": "run"}, indent=2) + "\n",
                encoding="utf-8",
            )
            indep_pv = check_pv_student_ple_independence(ckpt_bf16)
            self.assertTrue(indep_pv["pv_tuned"])
            self.assertTrue(indep_pv["ple_independent_of_pv"])
            self.assertEqual(indep_pv["pv_student_ple_source"], "base_model_bf16_memmap")
            orig_layer_ino = (ckpt_bf16 / "model-utq-L000.safetensors").stat().st_ino

            # 1. BF16 -> FP8
            out_fp8 = root / "ckpt_fp8"
            res_fp8 = repackage_ple_checkpoint(ckpt_bf16, out_fp8, ple_dir=fp8_dir, verify_hashes=True)
            self.assertEqual(res_fp8["ple_embedding_dtype"], "float8_e4m3fn")
            self.assertEqual((out_fp8 / "model-utq-L000.safetensors").stat().st_ino, orig_layer_ino)
            self.assertTrue((out_fp8 / "NOTICE").is_file())
            ver_fp8 = verify_utq_dir(out_fp8, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertEqual(ver_fp8["warnings"], [])
            fp8_uc = json.loads((out_fp8 / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(fp8_uc["repackaged_from"], ckpt_bf16.name)
            self.assertEqual(fp8_uc["ple_independence"]["pv_student_ple_source"], "base_model_bf16_memmap")
            self.assertEqual(json.loads((out_fp8 / "utq_manifest.json").read_text(encoding="utf-8"))["ple_embedding_dtype"], "float8_e4m3fn")

            # 2. FP8 -> NF4
            out_nf4 = root / "ckpt_nf4"
            res_nf4 = repackage_ple_checkpoint(out_fp8, out_nf4, ple_quant="nf4_gs64", verify_hashes=True)
            self.assertEqual(res_nf4["ple_embedding_dtype"], "nf4_gs64")
            self.assertEqual((out_nf4 / "model-utq-L000.safetensors").stat().st_ino, orig_layer_ino)
            ver_nf4 = verify_utq_dir(out_nf4, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertEqual(ver_nf4["warnings"], [])
            nf4_cfg = json.loads((out_nf4 / "config.json").read_text(encoding="utf-8"))
            nf4_uc = json.loads((out_nf4 / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(nf4_cfg["text_config"]["ple_embedding_dtype"], "nf4_gs64")
            self.assertIn(UTQ_FEATURE_NF4_PLE_GS64, nf4_cfg["quantization_config"]["required_features"])
            self.assertIn(UTQ_FEATURE_NF4_PLE_GS64, nf4_uc["required_features"])
            self.assertNotIn("verbatim_passthrough_shards", nf4_uc)

            # Re-quantizing NF4 -> NF4 without base_model_dir fails closed
            with self.assertRaisesRegex(ValueError, "already uses nf4_gs64"):
                repackage_ple_checkpoint(out_nf4, root / "ckpt_nf4_dup", ple_quant="nf4_gs64")

            # 3. NF4 -> BF16
            out_bf16 = root / "ckpt_bf16_back"
            res_bf16 = repackage_ple_checkpoint(out_nf4, out_bf16, base_model_dir=base_dir, verify_hashes=True)
            self.assertEqual(res_bf16["ple_embedding_dtype"], "bfloat16")
            self.assertEqual((out_bf16 / "model-utq-L000.safetensors").stat().st_ino, orig_layer_ino)
            ver_bf16 = verify_utq_dir(out_bf16, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertEqual(ver_bf16["warnings"], [])
            bf16_cfg = json.loads((out_bf16 / "config.json").read_text(encoding="utf-8"))
            bf16_uc = json.loads((out_bf16 / "utq_config.json").read_text(encoding="utf-8"))
            self.assertNotIn("ple_embedding_dtype", bf16_cfg["text_config"])
            self.assertNotIn(UTQ_FEATURE_NF4_PLE_GS64, bf16_uc["required_features"])
            self.assertNotIn(UTQ_FEATURE_NF4_PLE_GS64, bf16_cfg["quantization_config"].get("required_features", []))

    def test_repackage_ple_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir, fp8_dir, mixed_ckpt = _build_ple_roundtrip_fixture(root)

            finalize_utq_dir(mixed_ckpt, complete_from=base_dir)
            with self.assertRaisesRegex(ValueError, "mixes PLE N-gram tensors"):
                repackage_ple_checkpoint(mixed_ckpt, root / "out_fail_mixed", ple_dir=fp8_dir)
            self.assertFalse((root / "out_fail_mixed").exists())

            with self.assertRaisesRegex(ValueError, "Cannot combine"):
                repackage_ple_checkpoint(mixed_ckpt, root / "out_conflict", ple_quant="nf4_gs64", ple_dir=fp8_dir)
            with self.assertRaisesRegex(ValueError, "overlapping"):
                repackage_ple_checkpoint(mixed_ckpt, mixed_ckpt, ple_dir=fp8_dir)

            overlay_dir = root / "overlay_ckpt"
            overlay_dir.mkdir()
            _write_minimal_utq_layer_shard(overlay_dir / "model-utq-L000.safetensors")
            finalize_utq_dir(overlay_dir, model_dir=base_dir)
            (overlay_dir / "config.json").write_text((base_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "complete UTQ checkpoint"):
                repackage_ple_checkpoint(overlay_dir, root / "out_overlay", ple_dir=fp8_dir)


    def test_default_ple_dir_for_complete_auto_isolates(self) -> None:
        from utq.cli._convert_helpers import _default_ple_dir_for_complete

        with tempfile.TemporaryDirectory() as td2:
            m2 = pathlib.Path(td2) / "ple_base"
            m2.mkdir()
            (m2 / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "s0.safetensors"}}),
                encoding="utf-8",
            )
            self.assertEqual(_default_ple_dir_for_complete(m2, "complete", "none", None), m2)
            self.assertIsNone(_default_ple_dir_for_complete(m2, "overlay", "none", None))
            self.assertIsNone(_default_ple_dir_for_complete(m2, "complete", "nf4_gs64", None))

    def test_rejected_pv_plan_stamps_pv_tune_false(self) -> None:
        from types import SimpleNamespace
        from utq.cli.plan_replay import build_resolved_convert_plan

        with tempfile.TemporaryDirectory() as td3:
            out_d = pathlib.Path(td3) / "out"
            out_d.mkdir()
            plan = build_resolved_convert_plan(
                base_plan={"schema_version": "utq.plan.v1", "layers": {"0": {"bpw_x2": 6, "codebook_id": 0}}},
                args=SimpleNamespace(preset="max", pv_tune=True),
                ctx={"model_dir": out_d, "mode": "sequential", "scope": "all"},
                finalize_res={"total_bytes": 100},
                out_dir=out_d,
                pv_res={"promoted": "pre_pv", "gate_passed": False, "gate_reason": "regressed"},
            )
            self.assertFalse(plan["convert_params"]["pv_tune"])
            self.assertFalse(plan["provenance"]["pv_promoted"])
            self.assertFalse(plan["provenance"]["pv_gate_passed"])

    def test_verbatim_pt_format_allowed_on_passthrough_only(self) -> None:
        from utq.pack import verify_utq_safetensors

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir, fp8_dir, ckpt = _build_ple_roundtrip_fixture(root)
            for d, fname, k, dt, raw in (
                (base_dir, "model-00002-of-00002.safetensors", f"{_PLE_PFX}.shard_0.weight", "BF16", b"\x00\x3c" * (4 * 64)),
                (fp8_dir, "model-00001-of-00001.safetensors", f"{_PLE_PFX}.shard_0.weight", "F8_E4M3", b"\x38" * (4 * 64)),
            ):
                sp = d / fname
                tensors = {k: (dt, [4, 64], raw)}
                if dt == "F8_E4M3":
                    tensors[f"{_PLE_PFX}.weight_scale"] = ("F32", [1], struct.pack("<f", 1.0))
                _write_unaligned_safetensors(sp, tensors, metadata={"format": "pt"})

            pt_shard = base_dir / "model-00002-of-00002.safetensors"
            verify_utq_safetensors(pt_shard, strict_utq=False, strict_align=False)
            with self.assertRaisesRegex(ValueError, "unsupported format='pt'"):
                verify_utq_safetensors(pt_shard, strict_utq=True, strict_align=False)

            bad_shard = root / "bad_fmt.safetensors"
            _write_unaligned_safetensors(bad_shard, {"x": ("BF16", [2, 2], b"\x00" * 8)}, metadata={"format": "utq.v2"})
            with self.assertRaisesRegex(ValueError, "unsupported format='utq.v2'"):
                verify_utq_safetensors(bad_shard, strict_utq=False, strict_align=False)

            finalize_utq_dir(ckpt, complete_from=base_dir, ple_dir=base_dir)
            ver = verify_utq_dir(ckpt, strict_utq=True, strict_align=True)
            self.assertTrue(ver["ok"])
            out_fp8 = root / "out_fp8"
            repackage_ple_checkpoint(ckpt, out_fp8, ple_dir=fp8_dir, verify_hashes=True)
            ver_fp8 = verify_utq_dir(out_fp8, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver_fp8["ok"])

    def test_v021_pv_gate_and_repackage_hardening(self) -> None:
        from types import SimpleNamespace
        from utq.cli.cmd_repackage import run_repackage_ple_cli

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir, corpus = _make_pre_pv_helper(root)
            ok, reason, _ = evaluate_inline_pv_gate(
                {"stage1": {"layers": [{"val_loss_before": 1.0, "val_loss_after": float("nan")}]}},
                pre_pv_dir=out_dir, cand_dir=out_dir, pv_corpus_sha256="a" * 64,
            )
            self.assertFalse(ok)
            self.assertIn("non-finite", reason)

            sym = root / "sym_out"
            sym.symlink_to(out_dir)
            with self.assertRaisesRegex(CliUsageError, "symlink"):
                run_gated_post_quant_pv_tune(
                    _make_pv_args(corpus), model_dir=root / "base", out_dir=sym,
                    device="cpu", gpus=None, deterministic=False,
                    pv_runner_fn=lambda **kw: {"out_dir": str(kw["out_dir"]), "verified": True},
                    verify_fn=lambda p, **kw: {"ok": True},
                )
            from utq.cli.convert_pv import preflight_pv_staging_dirs
            sym_keep = root / f"{out_dir.name}.pre-pv"
            sym_keep.symlink_to(root / "target_dummy")
            with self.assertRaisesRegex(CliUsageError, "symlink"):
                preflight_pv_staging_dirs(out_dir, keep_pre_pv=False)
            sym_keep.unlink()

            base_dir, fp8_dir, ckpt = _build_ple_roundtrip_fixture(root)
            finalize_utq_dir(ckpt, complete_from=base_dir, ple_dir=base_dir)
            (ckpt / "utq_quant_summary.json").write_text('{"ok": true}\n', encoding="utf-8")
            (ckpt / "utq_plan.json").write_text(json.dumps({"convert_params": {"ple_quant": "nf4_gs64"}, "provenance": {}}), encoding="utf-8")
            out_rep = root / "rep_fp8"
            cli_args = SimpleNamespace(output=str(out_rep), ple_quant="none", ple_dir=str(fp8_dir), base_dir=None, check_sha256=True, json=True)
            rc = run_repackage_ple_cli(cli_args, ckpt)
            self.assertEqual(rc, 0)
            self.assertTrue((out_rep / "utq_quant_summary.json").is_file())
            rep_plan = json.loads((out_rep / "utq_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_plan["convert_params"]["ple_quant"], "none")
            self.assertEqual(rep_plan["provenance"]["repackaged_ple_dtype"], "float8_e4m3fn")


def _make_pre_pv_helper(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    out_dir = root / "out_ckpt_h"
    out_dir.mkdir()
    (out_dir / "marker.txt").write_text("pre_pv_baseline\n", encoding="utf-8")
    corpus = root / "pv_h.jsonl"
    corpus.write_text('{"text": "sample"}\n', encoding="utf-8")
    return out_dir, corpus


if __name__ == "__main__":
    unittest.main()
