# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for promoted `utq.eval`, `utq.cli`, `utq.card`, `_cli_util`, and calibrate CLI flags."""
from __future__ import annotations

import array
import contextlib
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _cli_util, card, cli, eval as utq_eval  # noqa: E402
from utq.eval import scoring as eval_scoring  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)

_HEAVY_DEPS = (
    "torch",
    "mlx",
    "mlx_lm",
    "transformers",
    "numpy",
    "vllm",
    "safetensors",
    "huggingface_hub",
    "accelerate",
)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


def _make_complete_checkpoint(root: pathlib.Path) -> pathlib.Path:
    base_dir = root / "base_ckpt"
    out_dir = root / "utq_ckpt"
    base_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text(
        json.dumps({"architectures": ["DemoForCausalLM"], "model_type": "demo", "num_hidden_layers": 1}),
        encoding="utf-8",
    )
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base_dir / "LICENSE").write_text((UTQ_ROOT / "LICENSE").read_text(encoding="utf-8"), encoding="utf-8")
    p_q = "model.layers.0.self_attn.q_proj"
    write_aligned_safetensors_streaming(
        base_dir / "model.safetensors",
        [
            TensorWriteSpec(f"{p_q}.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
            TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x00" * 256),
        ],
    )
    tw = array.array("I", [0x11223344] * (16 * 20)).tobytes()
    sr = array.array("f", [0.1] * 32).tobytes()
    su = array.array("I", [0xA5A5A5A5] * 4).tobytes()
    write_aligned_safetensors_streaming(
        out_dir / "model-utq-L000.safetensors",
        [
            TensorWriteSpec(f"{p_q}.trellis", "U32", [1, 16, 20], tw),
            TensorWriteSpec(f"{p_q}.scales", "F32", [32], sr),
            TensorWriteSpec(f"{p_q}.signs", "U32", [4], su),
        ],
        metadata={
            "format": "utq.v1",
            "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER,
            "layer_idx": "0",
            "codebook_map_json": json.dumps({p_q: 0}),
            "bpw_x2_map_json": json.dumps({p_q: 5}),
            "scope": "dense",
        },
    )
    finalize_utq_dir(out_dir, complete_from=base_dir)
    return out_dir


class _DummyBytes:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def tobytes(self) -> bytes:
        return self._payload


class _DummyTensor:
    ndim = 2
    device = "cpu"
    dtype = "float32"

    def __init__(self, payload: bytes = b"dummy") -> None:
        self._payload = payload

    def float(self) -> "_DummyTensor":
        return self

    def contiguous(self) -> "_DummyTensor":
        return self

    def numpy(self) -> _DummyBytes:
        return _DummyBytes(self._payload)

    def to(self, *_args: Any, **_kwargs: Any) -> "_DummyTensor":
        return self

    def __getitem__(self, _idx: Any) -> "_DummyTensor":
        return self


class _DummyVec:
    def __init__(self, vals: list[Any]) -> None:
        self._vals = list(vals)

    def tolist(self) -> list[Any]:
        return list(self._vals)


class TestPromotedPackageExports(unittest.TestCase):
    """Verify promoted `utq.eval`, `utq.cli`, `utq.card`, and trimmed `_cli_util` exports and layout."""

    def test_promoted_packages_and_exports_intact(self) -> None:
        for pkg_name, mod in (("eval", utq_eval), ("cli", cli), ("card", card)):
            self.assertFalse((UTQ_PY / "utq" / f"{pkg_name}.py").exists())
            self.assertTrue((UTQ_PY / "utq" / pkg_name / "__init__.py").is_file())
            self.assertTrue(hasattr(mod, "__path__"), f"utq.{pkg_name} must be a package")
            for sym in mod.__all__:
                self.assertTrue(hasattr(mod, sym), f"utq.{pkg_name} missing __all__ symbol {sym!r}")

        for sym in (
            "_VramMonitor",
            "_apply_chat_template_ids",
            "_collect_installed_versions",
            "_resolve_track_cache_dir",
            "subprocess",
        ):
            self.assertTrue(hasattr(utq_eval, sym), f"utq.eval missing compat attr {sym!r}")
        for sym in (
            "PRESET_DEFAULTS",
            "_parse_layer_spec",
            "_resolve_preset",
            "_parse_calibrate_targets",
            "argparse",
            "importlib",
        ):
            self.assertTrue(hasattr(cli, sym), f"utq.cli missing compat attr {sym!r}")
        for sym in ("_detect_license_spdx", "_classify_single_license_text", "_render_eval_results_lines"):
            self.assertTrue(hasattr(card, sym), f"utq.card missing compat attr {sym!r}")

    def test_python_m_utq_cli_entrypoint_parity(self) -> None:
        env = {"PYTHONPATH": str(UTQ_PY), "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "NO_COLOR": "1"}
        p_root = subprocess.run(
            [sys.executable, "-m", "utq", "codebooks", "--json"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        p_cli = subprocess.run(
            [sys.executable, "-m", "utq.cli", "codebooks", "--json"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(p_root.returncode, 0, p_root.stderr)
        self.assertEqual(p_cli.returncode, 0, p_cli.stderr)
        self.assertEqual(json.loads(p_root.stdout), json.loads(p_cli.stdout))

    def test_cli_util_trimmed_render_plan_delegation_and_env_handling(self) -> None:
        from utq.cli.plan_render import render_plan as direct_render_plan

        util_lines = len((UTQ_PY / "utq" / "_cli_util.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(util_lines, 600)

        sample_plan = {
            "model_dir_name": "Demo-8B",
            "granularity": "layer",
            "target_gib": 4.0,
            "target_bpw": None,
            "avg_quant_bpw": 3.0,
            "predicted_kl_reduction_vs_uniform_pct": 8.5,
            "recommendation": "mixed_recommended",
            "rate_spec": "0-1:3.5,2-3:2.5",
            "budget_breakdown_bytes": {
                "fixed_resident_bytes": 256 * 1024 * 1024,
                "quantized_bytes": 3 * (1024**3),
                "kv_reserve_bytes": 256 * 1024 * 1024,
                "offloaded_bytes": 0,
                "total_resident_bytes": int(3.5 * (1024**3)),
            },
            "layers": {
                "0": {"bpw_x2": 7, "cb_id": 0, "bytes": 768 * 1024 * 1024},
                "1": {"bpw_x2": 7, "cb_id": 0, "bytes": 768 * 1024 * 1024},
                "2": {"bpw_x2": 5, "cb_id": 0, "bytes": 768 * 1024 * 1024},
                "3": {"bpw_x2": 5, "cb_id": 0, "bytes": 768 * 1024 * 1024},
            },
        }
        self.assertEqual(
            _cli_util.render_plan(sample_plan, color=True, width=92),
            direct_render_plan(sample_plan, color=True, width=92),
        )
        self.assertEqual(
            _cli_util.render_plan(sample_plan, color=False, width=92),
            direct_render_plan(sample_plan, color=False, width=92),
        )

        # Empty NO_COLOR is treated as unset via _core.env.env_str
        class _FakeTTY:
            def isatty(self) -> bool:
                return True

        with mock.patch.dict(os.environ, {"NO_COLOR": "", "TERM": "xterm-256color"}, clear=False):
            self.assertTrue(_cli_util.use_color(_FakeTTY()))
        with mock.patch.dict(os.environ, {"NO_COLOR": "   ", "TERM": "xterm-256color"}, clear=False):
            self.assertTrue(_cli_util.use_color(_FakeTTY()))
        with mock.patch.dict(os.environ, {"NO_COLOR": "1", "TERM": "xterm-256color"}, clear=False):
            self.assertFalse(_cli_util.use_color(_FakeTTY()))
        with mock.patch.dict(os.environ, {"NO_COLOR": "", "TERM": "dumb"}, clear=False):
            self.assertFalse(_cli_util.use_color(_FakeTTY()))


class TestEvalPackageContracts(unittest.TestCase):
    """Verify visual-key delegation, teacher-cache containment + Hub snapshots, and JSON errors."""

    def test_verify_loaded_utq_modules_uses_canonical_visual_keys(self) -> None:
        class _Lin:
            pass

        class _MoE:
            pass

        class _Emb:
            pass

        class _Model:
            def __init__(self, mods: list[Any]) -> None:
                self._mods = mods

            def modules(self) -> list[Any]:
                return list(self._mods)

        cfg = {
            "tensors": {
                "model.layers.0.self_attn.q_proj": {"kind": "dense"},
                "vision.blocks.0.proj": {"kind": "dense"},
                "aligner.mlp.0": {"kind": "dense"},
                "model.visual.patch_embed": {"kind": "dense"},
            }
        }
        res = utq_eval.verify_loaded_utq_modules(
            _Model([_Lin()]),
            cfg,
            linear_cls=_Lin,
            moe_cls=_MoE,
            embed_cls=_Emb,
        )
        self.assertEqual(res["utq_linear_modules"], 1)
        self.assertEqual(res["manifest_tensors_by_kind"]["dense"], 1)

    def test_teacher_cache_path_traversal_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = pathlib.Path(td) / "cache"
            cdir.mkdir()
            (cdir / "teacher_cache_manifest.json").write_text(
                json.dumps({
                    "schema": utq_eval.SCHEMA_TEACHER_CACHE,
                    "track": "panel",
                    "panel_sha256": "a" * 64,
                    "lm_head": {"exported_file": "../escape.safetensors", "weight_fp32_sha256": "0" * 64},
                    "zero_swap_self_kl_floor": {"mean_kl": 0.0},
                    "docs": [],
                }),
                encoding="utf-8",
            )
            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: False),
                no_grad=contextlib.nullcontext,
            )
            fake_st_torch = types.SimpleNamespace(load_file=lambda *_a, **_k: {})
            fake_st = types.SimpleNamespace(torch=fake_st_torch)
            with mock.patch.dict(
                sys.modules, {"torch": fake_torch, "safetensors": fake_st, "safetensors.torch": fake_st_torch}
            ):
                with self.assertRaisesRegex(ValueError, "path traversal"):
                    utq_eval._score_student_against_cache(
                        forward_logits_fn=lambda _ids: None,
                        teacher_cache_dir=cdir,
                        device="cpu",
                        confident_threshold=0.90,
                        n_bootstrap=10,
                        seed=1,
                    )

    def test_teacher_cache_hub_snapshot_symlinks_accepted_and_escapes_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo_dir = root / "models--org--teacher-cache"
            blobs_dir = repo_dir / "blobs"
            snap_track_dir = repo_dir / "snapshots" / "rev0001" / "panel"
            snap_docs_dir = snap_track_dir / "docs"
            blobs_dir.mkdir(parents=True)
            snap_docs_dir.mkdir(parents=True)

            lm_payload = b"synthetic-lm-head-fp32-bytes"
            lm_sha = hashlib.sha256(lm_payload).hexdigest()
            blob_manifest = blobs_dir / "blob_manifest"
            blob_lm = blobs_dir / "blob_lm_head"
            blob_doc = blobs_dir / "blob_doc_0000"

            manifest_obj = {
                "schema": utq_eval.SCHEMA_TEACHER_CACHE,
                "track": "panel",
                "panel_sha256": "b" * 64,
                "lm_head": {"exported_file": "lm_head_fp32.safetensors", "weight_fp32_sha256": lm_sha},
                "zero_swap_self_kl_floor": {"mean_kl": 0.0},
                "docs": [
                    {
                        "doc_id": "d0",
                        "domain": "code",
                        "shard": "docs/doc_0000_d0.safetensors",
                        "input_ids": [1, 2, 3],
                        "scored_positions": [0, 1],
                    }
                ],
            }
            blob_manifest.write_text(json.dumps(manifest_obj), encoding="utf-8")
            blob_lm.write_bytes(lm_payload)
            blob_doc.write_bytes(b"synthetic-hidden-states")

            # Canonical 1-hop Hugging Face Hub snapshot symlinks inside <snapshot>/<track>/
            (snap_track_dir / "teacher_cache_manifest.json").symlink_to("../../../blobs/blob_manifest")
            (snap_track_dir / "lm_head_fp32.safetensors").symlink_to("../../../blobs/blob_lm_head")
            (snap_docs_dir / "doc_0000_d0.safetensors").symlink_to("../../../../blobs/blob_doc_0000")

            loaded_paths: list[str] = []

            def _fake_load_file(path_str: str, device: str = "cpu") -> dict[str, Any]:
                del device
                loaded_paths.append(path_str)
                if path_str.endswith("lm_head_fp32.safetensors"):
                    return {"lm_head.weight": _DummyTensor(lm_payload)}
                return {"hidden_states": _DummyTensor(b"hidden")}

            fake_torch = types.SimpleNamespace(
                long="long",
                float32="float32",
                cuda=types.SimpleNamespace(is_available=lambda: False),
                no_grad=contextlib.nullcontext,
                tensor=lambda vals, dtype=None: _DummyTensor(),
            )
            fake_st_torch = types.SimpleNamespace(load_file=_fake_load_file)
            fake_st = types.SimpleNamespace(torch=fake_st_torch)
            fake_kl = {
                "kl_tok": _DummyVec([0.01, 0.02]),
                "rev_kl_tok": _DummyVec([0.01, 0.02]),
                "teacher_nll_tok": _DummyVec([1.0, 1.0]),
                "student_nll_tok": _DummyVec([1.01, 1.02]),
                "top1_hit": _DummyVec([True, True]),
                "top5_hit": _DummyVec([True, True]),
                "confident_mask": _DummyVec([True, False]),
                "confident_flip_mask": _DummyVec([False, False]),
                "min_token_kl": 0.01,
                "neg_kl_token_count": 0,
                "min_token_rev_kl": 0.01,
                "neg_rev_kl_token_count": 0,
            }

            with (
                mock.patch.dict(
                    sys.modules,
                    {"torch": fake_torch, "safetensors": fake_st, "safetensors.torch": fake_st_torch},
                ),
                mock.patch.object(eval_scoring, "_reconstruct_teacher_logits", return_value=_DummyTensor()),
                mock.patch.object(eval_scoring, "kl_metrics_fp64_torch", return_value=fake_kl),
            ):
                res = utq_eval._score_student_against_cache(
                    forward_logits_fn=lambda _ids: _DummyTensor(),
                    teacher_cache_dir=snap_track_dir,
                    device="cpu",
                    confident_threshold=0.90,
                    n_bootstrap=10,
                    seed=1,
                )
            self.assertEqual(res["summary"]["n_docs"], 1)
            self.assertEqual(res["summary"]["scored_tokens"], 2)
            self.assertEqual(len(loaded_paths), 2)

            # 2-hop Hugging Face Hub >= 2.x shared Xet blob symlink (`blobs/<etag> -> ../../blobs/<2>/<64>`)
            shared_blobs = root / "blobs"
            xet_hex = "ab" + ("ef" * 31)
            (shared_blobs / "ab").mkdir(parents=True)
            (shared_blobs / ".huggingface-shared-blobs").write_text("1\n", encoding="utf-8")
            (shared_blobs / "ab" / xet_hex).write_bytes(b"synthetic-hidden-states-2hop")
            blob_doc_2hop = blobs_dir / "blob_doc_2hop"
            blob_doc_2hop.symlink_to(f"../../blobs/ab/{xet_hex}")
            (snap_docs_dir / "doc_0000_d0.safetensors").unlink()
            (snap_docs_dir / "doc_0000_d0.safetensors").symlink_to("../../../../blobs/blob_doc_2hop")

            with (
                mock.patch.dict(
                    sys.modules,
                    {"torch": fake_torch, "safetensors": fake_st, "safetensors.torch": fake_st_torch},
                ),
                mock.patch.object(eval_scoring, "_reconstruct_teacher_logits", return_value=_DummyTensor()),
                mock.patch.object(eval_scoring, "kl_metrics_fp64_torch", return_value=fake_kl),
            ):
                res_2hop = utq_eval._score_student_against_cache(
                    forward_logits_fn=lambda _ids: _DummyTensor(),
                    teacher_cache_dir=snap_track_dir,
                    device="cpu",
                    confident_threshold=0.90,
                    n_bootstrap=10,
                    seed=1,
                )
            self.assertEqual(res_2hop["summary"]["n_docs"], 1)

            # Harness pre-read containment rejects escaping teacher_cache_manifest.json symlink
            from utq.eval import harness as eval_harness

            bad_cache = root / "bad_manifest_cache"
            bad_cache.mkdir()
            outside_manifest = root / "outside_manifest.json"
            outside_manifest.write_text("{}", encoding="utf-8")
            (bad_cache / "teacher_cache_manifest.json").symlink_to(outside_manifest)
            with self.assertRaisesRegex(ValueError, "escapes checkpoint directory"):
                eval_harness._read_contained_teacher_manifest(bad_cache, "test_manifest")

            # Replacing a doc shard symlink with an escaping symlink outside Hub blobs MUST fail closed
            outside = root / "outside_secret.safetensors"
            outside.write_bytes(b"escaped")
            (snap_docs_dir / "doc_0000_d0.safetensors").unlink()
            (snap_docs_dir / "doc_0000_d0.safetensors").symlink_to(outside)

            with (
                mock.patch.dict(
                    sys.modules,
                    {"torch": fake_torch, "safetensors": fake_st, "safetensors.torch": fake_st_torch},
                ),
                mock.patch.object(eval_scoring, "_reconstruct_teacher_logits", return_value=_DummyTensor()),
                mock.patch.object(eval_scoring, "kl_metrics_fp64_torch", return_value=fake_kl),
            ):
                with self.assertRaisesRegex(ValueError, "escapes checkpoint directory"):
                    utq_eval._score_student_against_cache(
                        forward_logits_fn=lambda _ids: _DummyTensor(),
                        teacher_cache_dir=snap_track_dir,
                        device="cpu",
                        confident_threshold=0.90,
                        n_bootstrap=10,
                        seed=1,
                    )

    def test_eval_and_compare_json_error_contracts(self) -> None:
        for bad_argv in (
            ["eval", "./m", "--max-len", "0", "--json"],
            ["eval", "./m", "--wikitext-len", "0", "--json"],
            ["eval", "./m", "--max-docs", "0", "--json"],
            ["eval", "./m", "--bootstrap", "0", "--json"],
            ["eval", "./m", "--confident-threshold", "1.5", "--json"],
            ["eval", "./m", "--confident-threshold", "0.0", "--json"],
            ["compare", "a.json", "b.json", "--bootstrap", "0", "--json"],
            ["compare", "a.json", "b.json", "--min-docs", "0", "--json"],
            ["compare", "--json"],
        ):
            rc, out, err = _run_cli(bad_argv)
            self.assertEqual(rc, 2, f"Expected exit 2 for {bad_argv}, got rc={rc} out={out!r} err={err!r}")
            self.assertEqual(err, "", f"Expected empty stderr for --json error on {bad_argv}: {err!r}")
            self.assertNotIn("Traceback", out)
            payload = json.loads(out)
            self.assertFalse(payload["ok"])
            self.assertTrue(payload["error"])


class TestCalibrateScopeShrinkChunkFlags(unittest.TestCase):
    """Verify `--scope`, `--expert-shrinkage`, and `--chunk-experts` parsing, validation, and wiring on `utq calibrate`."""

    def test_calibrate_flags_defaults_and_alias(self) -> None:
        parser = cli.build_parser()
        ns_def = parser.parse_args(["calibrate", "./m", "--corpus", "c.jsonl", "--target", "2.5=./o"])
        self.assertEqual(ns_def.scope, "auto")
        self.assertEqual(ns_def.expert_shrinkage, 50.0)
        self.assertEqual(ns_def.chunk_experts, 32)

        ns_custom = parser.parse_args([
            "calibrate",
            "./m",
            "--corpus",
            "c.jsonl",
            "--target",
            "2.5=./o",
            "--scope",
            "experts",
            "--expert-shrinkage",
            "125.5",
            "--chunk-experts",
            "16",
        ])
        self.assertEqual(ns_custom.scope, "experts")
        self.assertEqual(ns_custom.expert_shrinkage, 125.5)
        self.assertEqual(ns_custom.chunk_experts, 16)

    def test_calibrate_flags_strict_validation_inside_json_error_boundary(self) -> None:
        base = ["calibrate", "./m", "--corpus", "c.jsonl", "--target", "2.5=./o"]
        bad_cases = (
            (["--scope", "invalid"], "invalid choice"),
            (["--expert-shrinkage", "-1.0"], "--expert-shrinkage"),
            (["--expert-shrinkage", "nan"], "--expert-shrinkage"),
            (["--expert-shrinkage", "inf"], "--expert-shrinkage"),
            (["--expert-shrinkage", "-inf"], "--expert-shrinkage"),
            (["--chunk-experts", "0"], "--chunk-experts"),
            (["--chunk-experts", "-4"], "--chunk-experts"),
        )
        for extra, expected_sub in bad_cases:
            rc_j, out_j, err_j = _run_cli([*base, *extra, "--json"])
            self.assertEqual(rc_j, 2, f"Expected exit 2 for {extra}, got rc={rc_j} out={out_j!r} err={err_j!r}")
            self.assertEqual(err_j, "")
            self.assertNotIn("Traceback", out_j)
            payload = json.loads(out_j)
            self.assertFalse(payload["ok"])
            self.assertIn(expected_sub, payload["error"])

            rc_t, out_t, err_t = _run_cli([*base, *extra])
            self.assertEqual(rc_t, 2, f"Expected exit 2 for {extra} (plain), got rc={rc_t}")
            self.assertEqual(out_t, "")
            self.assertNotIn("Traceback", err_t)
            self.assertIn(expected_sub, err_t)

        with self.assertRaises(_cli_util.CliUsageError):
            cli.main([*base, "--expert-shrinkage", "-1.0", "--debug"])

    def test_calibrate_flags_wire_into_calibrate_quant_config(self) -> None:
        from utq import calibrate as utq_cal

        captured: list[Any] = []

        def _fake_run(cfg: Any) -> dict[str, dict[str, Any]]:
            captured.append(cfg)
            return {"2.5": {"out_dir": str(cfg.out_dirs["2.5"]), "total_bytes": 4096}}

        with (
            mock.patch.object(cli.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(utq_cal, "run_calibration", side_effect=_fake_run),
        ):
            rc, out, err = _run_cli([
                "calibrate",
                "./model",
                "--corpus",
                "cal.jsonl",
                "--target",
                "2.5=./out2p5",
                "--scope",
                "experts",
                "--expert-shrinkage",
                "0.0",
                "--chunk-experts",
                "16",
                "--json",
            ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(err, "")
        self.assertEqual(len(captured), 1)
        cfg = captured[0]
        self.assertIsInstance(cfg, utq_cal.CalibrationConfig)
        self.assertEqual(cfg.scope, "experts")
        self.assertEqual(cfg.shrink_alpha, 0.0)
        self.assertEqual(cfg.chunk_experts, 16)
        res = json.loads(out)
        self.assertIn("2.5", res)


class TestCliErrorBoundaryAndImportSentinel(unittest.TestCase):
    """Stdlib import speed sentinel, Metal toolchain hint parity, and card containment."""

    def test_fresh_process_stdlib_import_sentinel_with_promoted_packages(self) -> None:
        probe = (
            "import sys, time\n"
            f"BLOCKED = set({list(_HEAVY_DEPS)!r})\n"
            "class _Blocker:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname.split('.', 1)[0] in BLOCKED:\n"
            "            raise ImportError(f'Blocked heavy dep: {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "t0 = time.perf_counter()\n"
            "import utq\n"
            "import utq._core\n"
            "import utq.pack\n"
            "import utq.allocate\n"
            "import utq.cli\n"
            "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
            "import utq.card\n"
            "import utq.eval\n"
            "p = utq.cli.build_parser()\n"
            "assert p is not None\n"
            "loaded = sorted(BLOCKED & set(sys.modules))\n"
            "assert not loaded, f'Heavy deps loaded: {loaded}'\n"
            "print(f'{dt_ms:.2f}')\n"
        )
        env = dict(os.environ, PYTHONPATH=str(UTQ_PY))
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        warmup = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(warmup.returncode, 0, f"Sentinel warm-up failed:\n{warmup.stderr}\n{warmup.stdout}")
        timings: list[float] = []
        for _ in range(3):
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Sentinel failed:\n{proc.stderr}\n{proc.stdout}")
            timings.append(float(proc.stdout.strip()))
        budget_ms = 200.0 if os.environ.get("CI") else 100.0
        self.assertLess(min(timings), budget_ms, f"Warm stdlib import exceeded {budget_ms:.0f} ms: {timings}")

    def test_quantize_metal_toolchain_error_hint_preserved(self) -> None:
        from utq import pipeline as utq_pipe

        with (
            mock.patch.object(cli.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(utq_pipe, "quantize_model", side_effect=FileNotFoundError("xcrun not found")),
        ):
            rc, out, err = _run_cli(["quantize", "./m", "-o", "./o", "-b", "2.5", "--device", "metal", "--json"])
        self.assertEqual(rc, 2)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertIn("xcode-select --install", payload["error"])

    def test_card_config_symlink_escape_rejected_and_complete_summary_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = _make_complete_checkpoint(root)
            rc_ok, out_ok, err_ok = _run_cli(["card", str(ckpt), "--repo-id", "org/Demo-UTQ", "--json"])
            self.assertEqual(rc_ok, 0, err_ok)
            self.assertEqual(err_ok, "")
            summary = json.loads(out_ok)
            self.assertEqual(summary["packaging_mode"], "complete")
            self.assertEqual(summary["detected_license"], "apache-2.0")

            outside = root / "outside_config.json"
            outside.write_text('{"model_type": "escaped"}\n', encoding="utf-8")
            (ckpt / "config.json").unlink()
            (ckpt / "config.json").symlink_to(outside)
            with self.assertRaises(ValueError):
                card.summarize_utq_dir(ckpt)


if __name__ == "__main__":
    unittest.main()
