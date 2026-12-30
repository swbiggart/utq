#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive offline CLI regression tests for `utq` (stdlib-only)."""
from __future__ import annotations

import argparse
import array
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq import __version__, cli  # noqa: E402
from utq._core.overlay import checkpoint_fingerprint  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)

PUBLIC_SUBCOMMANDS: tuple[str, ...] = (
    "plan",
    "quantize",
    "calibrate",
    "finalize",
    "inspect",
    "verify",
    "card",
    "publish",
    "reproduce",
    "eval",
    "compare",
    "mlx",
    "codebooks",
    "build-encoder",
)


def _run_utq_subproc(args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = {"PYTHONPATH": UTQ_PY, "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "NO_COLOR": "1"}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "utq", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _run_cli_inproc(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


def _write_synthetic_shard(
    path: pathlib.Path, *, layer_idx: int = 0, rates: tuple[int, ...] = (5,),
    moe: bool = False, align: int = 16384, model_fingerprint: str = "fp_demo_001",
) -> None:
    specs: list[TensorWriteSpec] = []
    rate_map: dict[str, int] = {}
    cb_map: dict[str, int] = {}
    N, K = 32, 128
    E = 2
    for idx, rx2 in enumerate(rates):
        nw = 4 * rx2
        cid = 0 if rx2 <= 7 else 2
        if moe:
            pfx = f"model.layers.{layer_idx}.mlp.experts.{'gate_proj' if idx == 0 else 'up_proj'}"
            tw = array.array("I", [0x11223344] * (E * (N // 32) * (K // 8) * nw)).tobytes()
            sr = array.array("f", [0.1] * (E * N)).tobytes()
            su = array.array("I", [0x55AA55AA] * (K // 32)).tobytes()
            specs.extend([
                TensorWriteSpec(f"{pfx}.trellis", "U32", [E, N // 32, K // 8, nw], tw),
                TensorWriteSpec(f"{pfx}.scales", "F32", [E, N], sr),
                TensorWriteSpec(f"{pfx}.signs", "U32", [K // 32], su),
            ])
        else:
            proj = ("q_proj", "k_proj", "v_proj")[idx]
            pfx = f"model.layers.{layer_idx}.self_attn.{proj}"
            tw = array.array("I", [0x11223344] * ((N // 32) * (K // 8) * nw)).tobytes()
            sr = array.array("f", [0.1] * N).tobytes()
            su = array.array("I", [0x55AA55AA] * (K // 32)).tobytes()
            specs.extend([
                TensorWriteSpec(f"{pfx}.trellis", "U32", [N // 32, K // 8, nw], tw),
                TensorWriteSpec(f"{pfx}.scales", "F32", [N], sr),
                TensorWriteSpec(f"{pfx}.signs", "U32", [K // 32], su),
            ])
        rate_map[pfx] = rx2
        cb_map[pfx] = cid
    meta: dict[str, str] = {
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "layer_idx": str(layer_idx),
        "model_dir_name": "demo_model",
        "model_fingerprint": model_fingerprint,
        "scope": "experts" if moe else "dense",
        "block_ldl": "8",
        "encoder_tag": "enc_demo",
        "bpw_x2_map_json": json.dumps(rate_map, separators=(",", ":")),
        "codebook_map_json": json.dumps(cb_map, separators=(",", ":")),
    }
    if len(set(rate_map.values())) == 1:
        meta["bpw_x2"] = str(next(iter(rate_map.values())))
    if len(set(cb_map.values())) == 1:
        meta["codebook_id"] = str(next(iter(cb_map.values())))
    write_aligned_safetensors_streaming(path, specs, metadata=meta, align=align)


def _make_base_checkpoint(base_dir: pathlib.Path, *, moe: bool = False) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
    (base_dir / "config.json").write_text(
        json.dumps({
            "architectures": ["DemoForCausalLM"],
            "model_type": "demo",
            "num_hidden_layers": 1,
            "hidden_size": 128,
        }),
        encoding="utf-8",
    )
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    specs = [
        TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x00" * 256),
    ]
    if moe:
        specs.append(
            TensorWriteSpec("model.layers.0.mlp.experts.gate_proj.weight", "BF16", [2, 32, 128], b"\x00" * (2 * 32 * 128 * 2))
        )
    else:
        specs.append(
            TensorWriteSpec("model.layers.0.self_attn.q_proj.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2))
        )
    write_aligned_safetensors_streaming(base_dir / "model.safetensors", specs)


def _make_plan_checkpoint(mdir: pathlib.Path, n_layers: int = 4) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    E, N, K = 4, 64, 128
    gu = b"\x00" * (E * 2 * N * K * 2)
    dn = b"\x00" * (E * K * N * 2)
    specs = []
    for li in range(n_layers):
        specs.append(TensorWriteSpec(f"model.layers.{li}.mlp.experts.gate_up_proj", "BF16", [E, 2 * N, K], gu))
        specs.append(TensorWriteSpec(f"model.layers.{li}.mlp.experts.down_proj", "BF16", [E, K, N], dn))
    write_aligned_safetensors_streaming(mdir / "model.safetensors", specs)


class TestUtqCliContract(unittest.TestCase):
    """Help pages, version, allow_abbrev=False, and undocumented-argument audit."""

    def test_root_help_groups_version_and_all_subcommands(self) -> None:
        p_ver = _run_utq_subproc(["-V"])
        self.assertEqual(p_ver.returncode, 0)
        self.assertEqual(p_ver.stdout.strip(), f"utq {__version__}")

        p_ver_long = _run_utq_subproc(["--version"])
        self.assertEqual(p_ver_long.returncode, 0)
        self.assertEqual(p_ver_long.stdout.strip(), f"utq {__version__}")

        p_help = _run_utq_subproc(["--help"])
        self.assertEqual(p_help.returncode, 0)
        for grp in ("Create:", "Inspect & Verify:", "Evaluate:", "Apple Silicon:", "Developer:"):
            self.assertIn(grp, p_help.stdout)
        for cmd in PUBLIC_SUBCOMMANDS:
            self.assertIn(cmd, p_help.stdout)
        # Hidden compat aliases must NOT clutter root --help!
        for hidden in ("calibrate-quant", "dump-lut-hashes", "build-enc"):
            self.assertIsNone(re.search(rf"(?<![\w-]){re.escape(hidden)}(?![\w-])", p_help.stdout))

    def test_every_subcommand_help_examples_documented_and_no_abbrev(self) -> None:
        parser = cli.build_parser()
        self.assertFalse(parser.allow_abbrev)
        sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        self.assertEqual(len(sub_actions), 1)
        choices = sub_actions[0].choices

        for cmd in PUBLIC_SUBCOMMANDS:
            sp = choices[cmd]
            self.assertFalse(sp.allow_abbrev, f"{cmd} must set allow_abbrev=False")
            # Zero undocumented visible arguments
            for act in sp._actions:
                if act.help is argparse.SUPPRESS:
                    continue
                self.assertTrue(
                    bool(act.help and act.help.strip()),
                    f"Undocumented argument {act.option_strings or act.dest!r} on 'utq {cmd}'",
                )
            proc = _run_utq_subproc([cmd, "--help"])
            self.assertEqual(proc.returncode, 0, f"utq {cmd} --help failed:\n{proc.stderr}")
            self.assertIn(f"usage: utq {cmd}", proc.stdout)
            self.assertIn("Examples:", proc.stdout)

    def test_allow_abbrev_false_rejects_prefix_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shard = pathlib.Path(td) / "model-utq-L000.safetensors"
            _write_synthetic_shard(shard)

            for bad_argv in (
                ["verify", str(shard), "--strict"],
                ["verify", str(shard), "--check"],
                ["inspect", str(shard), "--sha"],
            ):
                rc, _, err = _run_cli_inproc(bad_argv)
                self.assertEqual(rc, 2, f"Expected exit 2 for abbreviated flag {bad_argv}, got {rc}")
                self.assertIn("unrecognized arguments", err)


class TestUtqCliVerifyInspectFinalizeCard(unittest.TestCase):
    """Fail-closed verify --check-sha256, inspect defaults/mixed rates, finalize & card guards."""

    def test_verify_check_sha256_fails_closed_on_shard_and_manifestless_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            shard = root / "model-utq-L000.safetensors"
            _write_synthetic_shard(shard)

            # 1. Single shard + --check-sha256 -> exit 2 with actionable guidance
            rc, out, err = _run_cli_inproc(["verify", str(shard), "--check-sha256"])
            self.assertEqual(rc, 2)
            self.assertEqual(out, "")
            self.assertIn("--check-sha256 requires a checkpoint directory containing utq_config.json", err)
            self.assertIn("utq inspect FILE --sha256", err)
            self.assertNotIn("Traceback", err)

            # 2. Same with --json -> structured error on stdout, exit 2
            rc_j, out_j, err_j = _run_cli_inproc(["verify", str(shard), "--check-sha256", "--json"])
            self.assertEqual(rc_j, 2)
            self.assertEqual(err_j, "")
            payload = json.loads(out_j)
            self.assertFalse(payload["ok"])
            self.assertIn("--check-sha256 requires a checkpoint directory", payload["error"])

            # 3. Directory without utq_config.json + --check-sha256 -> exit 2
            rc_d, _, err_d = _run_cli_inproc(["verify", str(root), "--check-sha256"])
            self.assertEqual(rc_d, 2)
            self.assertIn("--check-sha256 requires a checkpoint directory containing utq_config.json", err_d)

            # 4. Single shard verify without --check-sha256 -> exit 0, sha256_checked=False in JSON
            rc_ok, out_ok, _ = _run_cli_inproc(["verify", str(shard), "--json"])
            self.assertEqual(rc_ok, 0)
            data_ok = json.loads(out_ok)
            self.assertTrue(data_ok["ok"])
            self.assertFalse(data_ok["sha256_checked"])

            rc_txt, out_txt, _ = _run_cli_inproc(["verify", str(shard)])
            self.assertEqual(rc_txt, 0)
            self.assertIn("Verified", out_txt)
            self.assertIn("1 shard", out_txt)

    def test_inspect_fast_default_sha256_json_mixed_rate_and_unaligned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mixed = root / "model-utq-mixed.safetensors"
            _write_synthetic_shard(mixed, rates=(5, 8))  # 2.5 bpw + 4.0 bpw -> no scalar rate_x2!
            unaligned = root / "model-utq-unaligned.safetensors"
            _write_synthetic_shard(unaligned, rates=(5,), align=1)

            # 1. Default inspect is clean human text, fast (no SHA-256), never emits 0.0b!
            rc, out, err = _run_cli_inproc(["inspect", str(mixed)])
            self.assertEqual(rc, 0, err)
            self.assertIn("File:", out)
            self.assertIn("mixed (2.5-4.0 bpw)", out)
            self.assertNotIn("0.0b", out)
            self.assertNotIn("SHA-256:", out)
            self.assertIn("16 KiB", out)

            # 2. --sha256 computes & prints digest
            rc_s, out_s, _ = _run_cli_inproc(["inspect", str(mixed), "--sha256"])
            self.assertEqual(rc_s, 0)
            self.assertIn("SHA-256:", out_s)

            # 3. --json emits JSON (sha256=None without --sha256, 64-hex with --sha256)
            rc_j0, out_j0, _ = _run_cli_inproc(["inspect", str(mixed), "--json"])
            self.assertEqual(rc_j0, 0)
            self.assertIsNone(json.loads(out_j0)["sha256"])

            rc_j1, out_j1, _ = _run_cli_inproc(["inspect", str(mixed), "--sha256", "--json"])
            self.assertEqual(rc_j1, 0)
            self.assertEqual(len(json.loads(out_j1)["sha256"]), 64)

            # 4. Unaligned shard notes unaligned without false FAIL
            rc_u, out_u, _ = _run_cli_inproc(["inspect", str(unaligned)])
            self.assertEqual(rc_u, 0)
            self.assertIn("unaligned", out_u)
            self.assertNotIn("FAIL", out_u)

            # 5. Dropped --no-sha256 flag fails with exit 2
            rc_old, _, _ = _run_cli_inproc(["inspect", str(mixed), "--no-sha256"])
            self.assertEqual(rc_old, 2)

    def test_finalize_guards_complete_refinalize_and_card_overlay_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base"
            _make_base_checkpoint(base_dir)
            out_dir = root / "quant_out"
            out_dir.mkdir()
            fp_base = checkpoint_fingerprint(base_dir)
            _write_synthetic_shard(out_dir / "model-utq-L000.safetensors", rates=(5,), model_fingerprint=fp_base)

            # 1. Fresh quantized-only dir without --base-dir MUST fail closed (exit 2)
            rc_fresh, _, err_fresh = _run_cli_inproc(["finalize", str(out_dir)])
            self.assertEqual(rc_fresh, 2)
            self.assertIn("--base-dir DIR is required", err_fresh)
            self.assertFalse((out_dir / "utq_config.json").exists())

            # 2. Descending --expected-layers fails closed (exit 2)
            rc_desc, _, err_desc = _run_cli_inproc([
                "finalize", str(out_dir), "--base-dir", str(base_dir), "--expected-layers", "9-3"
            ])
            self.assertEqual(rc_desc, 2)
            self.assertIn("descending", err_desc)

            # 3. Overlay finalize with --base-dir + --mode overlay succeeds, then `utq card` MUST fail closed on overlay!
            rc_ov, out_ov, err_ov = _run_cli_inproc([
                "finalize", str(out_dir), "--base-dir", str(base_dir), "--mode", "overlay"
            ])
            self.assertEqual(rc_ov, 0, err_ov)
            self.assertIn("(overlay)", out_ov)

            rc_card_ov, _, err_card_ov = _run_cli_inproc([
                "card", str(out_dir), "--repo-id", "org/Demo-Overlay"
            ])
            self.assertEqual(rc_card_ov, 1)
            self.assertIn("utq finalize", err_card_ov)
            self.assertIn("--base-dir BASE", err_card_ov)
            self.assertNotIn("Traceback", err_card_ov)

            # 4. Assemble complete checkpoint (default mode with --base-dir) -> verify --check-sha256 -> re-finalize without --base-dir succeeds!
            rc_comp, out_comp, err_comp = _run_cli_inproc([
                "finalize", str(out_dir), "--base-dir", str(base_dir)
            ])
            self.assertEqual(rc_comp, 0, err_comp)
            self.assertIn("(complete)", out_comp)

            rc_v0, out_v0, _ = _run_cli_inproc(["verify", str(out_dir), "--json"])
            self.assertEqual(rc_v0, 0)
            self.assertFalse(json.loads(out_v0)["sha256_checked"])

            rc_v1, out_v1, _ = _run_cli_inproc(["verify", str(out_dir), "--check-sha256", "--json"])
            self.assertEqual(rc_v1, 0)
            self.assertTrue(json.loads(out_v1)["sha256_checked"])

            rc_vt, out_vt, _ = _run_cli_inproc(["verify", str(out_dir), "--check-sha256"])
            self.assertEqual(rc_vt, 0)
            self.assertIn("SHA-256 verified", out_vt)

            # Valid re-finalization of existing complete checkpoint without --base-dir
            rc_refin, out_refin, err_refin = _run_cli_inproc(["finalize", str(out_dir)])
            self.assertEqual(rc_refin, 0, err_refin)
            self.assertIn("(complete)", out_refin)

            # 5. MoE complete checkpoint model card states utq.hf & native CUDA/Metal C ABI (no "not supported"!)
            moe_base = root / "moe_base"
            _make_base_checkpoint(moe_base, moe=True)
            moe_out = root / "moe_out"
            moe_out.mkdir()
            fp_moe = checkpoint_fingerprint(moe_base)
            _write_synthetic_shard(moe_out / "model-utq-L000.safetensors", moe=True, model_fingerprint=fp_moe)
            finalize_utq_dir(moe_out, complete_from=moe_base, require_license=True)

            rc_mcard, md_moe, err_mcard = _run_cli_inproc([
                "card", str(moe_out), "--repo-id", "org/Demo-MoE-UTQ", "--measured-vram-gib", "24.5"
            ])
            self.assertEqual(rc_mcard, 0, err_mcard)
            self.assertIn("utq.hf", md_moe)
            self.assertIn("Native CUDA / Metal C ABI", md_moe)
            self.assertNotIn("not supported", md_moe.lower())
            self.assertEqual(md_moe.count("24.500 GiB"), 1)


class TestUtqCliValidationErrorBoundaryAndAliases(unittest.TestCase):
    """Input validation, missing dep guidance, hidden compat aliases, and clean JSON error boundary."""

    def test_plan_budget_mutex_recommendation_and_saved_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "tiny_moe"
            _make_plan_checkpoint(mdir, n_layers=4)
            sens_p = root / "sens.json"
            sens_p.write_text(
                json.dumps({"source": "kl-loo", "layers": {"0": 0.001, "1": 0.001, "2": 0.001, "3": 0.5}}),
                encoding="utf-8",
            )
            plan_out = root / "plan.json"

            # Missing budget flag -> exit 2
            rc0, _, _ = _run_cli_inproc(["plan", str(mdir)])
            self.assertEqual(rc0, 2)

            # Conflicting budget flags -> exit 2
            rc_m, _, _ = _run_cli_inproc(["plan", str(mdir), "--target-gib", "1.0", "--target-bpw", "2.5"])
            self.assertEqual(rc_m, 2)

            # Conflicting positional MODEL and -m/--model-dir -> exit 2
            rc_c, _, err_c = _run_cli_inproc(["plan", str(mdir), "-m", str(mdir), "--target-bpw", "2.5"])
            self.assertEqual(rc_c, 2)
            self.assertIn("not both", err_c)

            # Mixed-precision plan: JSON has "mixed_recommended", plain text has "Mixed precision recommended." + "Saved:"
            rc_ok, out_txt, err_ok = _run_cli_inproc([
                "plan", str(mdir), "--target-bpw", "2.5", "--min-bpw", "2.0", "--max-bpw", "3.5",
                "--sensitivity", str(sens_p), "-o", str(plan_out),
            ])
            self.assertEqual(rc_ok, 0, err_ok)
            self.assertIn("Mixed precision recommended.", out_txt)
            self.assertIn(f"Saved:      {plan_out}", out_txt)
            saved = json.loads(plan_out.read_text(encoding="utf-8"))
            self.assertEqual(saved["recommendation"], "mixed_recommended")

            # With --json and -o: stdout MUST be 100% pure JSON (no "Saved:" line mixed in!)
            rc_j, out_j, _ = _run_cli_inproc([
                "plan", str(mdir), "--target-bpw", "2.5", "-o", str(plan_out), "--json",
            ])
            self.assertEqual(rc_j, 0)
            parsed = json.loads(out_j)
            self.assertEqual(parsed["recommendation"], "uniform_sufficient")

            # Multi-target clean table
            rc_mt, out_mt, _ = _run_cli_inproc([
                "plan", str(mdir), "--targets", "2.5,3.0", "--targets-mode", "bpw",
            ])
            self.assertEqual(rc_mt, 0)
            self.assertIn("Shard pool:", out_mt)
            self.assertIn("Uniform precision is sufficient.", out_mt)

    def test_quantize_and_calibrate_validation_and_missing_dep_guidance(self) -> None:
        # quantize: missing both -b and --plan -> exit 2
        rc0, _, _ = _run_cli_inproc(["quantize", "./m", "-o", "./out"])
        self.assertEqual(rc0, 2)
        # quantize: passing both -b and --plan -> exit 2
        rc1, _, _ = _run_cli_inproc(["quantize", "./m", "-o", "./out", "-b", "2.5", "--plan", "p.json"])
        self.assertEqual(rc1, 2)
        # quantize: dropped --preset exact & dead --adapter qwen4 -> exit 2
        rc_p, _, _ = _run_cli_inproc(["quantize", "./m", "-o", "./out", "-b", "2.5", "--preset", "exact"])
        self.assertEqual(rc_p, 2)
        rc_a, _, _ = _run_cli_inproc(["quantize", "./m", "-o", "./out", "-b", "2.5", "--adapter", "qwen4"])
        self.assertEqual(rc_a, 2)
        # quantize: descending --layers and conflicting positional/-m -> exit 2
        rc_l, _, err_l = _run_cli_inproc(["quantize", "./m", "-o", "./out", "-b", "2.5", "--layers", "9-3"])
        self.assertEqual(rc_l, 2)
        self.assertIn("descending", err_l)
        rc_cm, _, _ = _run_cli_inproc(["quantize", "./m", "-m", "./m", "-o", "./out", "-b", "2.5"])
        self.assertEqual(rc_cm, 2)

        # Missing torch on quantize -> exit 2 with utq[quant] guidance
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            rc_q, _, err_q = _run_cli_inproc(["quantize", "./m", "-o", "./out", "-b", "2.5"])
        self.assertEqual(rc_q, 2)
        self.assertIn('pip install "utq[quant]"', err_q)
        self.assertNotIn("Traceback", err_q)

        # calibrate: empty key, empty dest, duplicate key, duplicate resolved dir all rejected BEFORE loading model!
        for bad_target in (
            ["--target", "=./out1"],
            ["--target", "2.5="],
            ["--target", "2.5"],
            ["--target", "2.5=./a", "--target", "2.5=./b"],
            ["--target", "2.5=./dup", "--target", "3.0=./dup/../dup"],
            ["--target", "9-3:2.5=./a"],
        ):
            rc_cal, _, err_cal = _run_cli_inproc(["calibrate", "./m", "--corpus", "c.jsonl", *bad_target])
            self.assertEqual(rc_cal, 2, f"Expected exit 2 for {bad_target}, got {rc_cal} ({err_cal})")
            self.assertNotIn("Traceback", err_cal)

        # calibrate: valid --device cuda:0 + missing torch -> exit 2 with utq[hf] guidance
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            rc_chf, _, err_chf = _run_cli_inproc([
                "calibrate", "./m", "--corpus", "c.jsonl", "--target", "2.5=./out", "--device", "cuda:0"
            ])
        self.assertEqual(rc_chf, 2)
        self.assertIn('pip install "utq[hf]"', err_chf)

        # build-encoder: missing nvcc -> exit 2 with CUDA Toolkit / utq[quant] guidance
        with mock.patch("utq.encode.cuda.find_nvcc", side_effect=FileNotFoundError("Could not locate `nvcc`.")):
            with mock.patch("utq.encode.cuda.ensure_libutq_enc", side_effect=FileNotFoundError("Could not locate `nvcc`.")):
                rc_be, _, err_be = _run_cli_inproc(["build-encoder", "--device", "cuda:0", "--arch", "sm_89"])
        self.assertEqual(rc_be, 2)
        self.assertIn("nvcc", err_be)
        self.assertIn('pip install "utq[quant]"', err_be)

    def test_mlx_and_eval_validation_before_optional_imports(self) -> None:
        # eval: conflicting MODEL and --model rejected with exit 2 BEFORE checking torch
        rc_ec, _, err_ec = _run_cli_inproc(["eval", "./a", "--model", "./b", "--wikitext", "w.txt"])
        self.assertEqual(rc_ec, 2)
        self.assertIn("not both", err_ec)

        # mlx generate / mlx serve: invalid ports, negative max-tokens, negative temp, bad JSON fail BEFORE MLX import!
        for bad_mlx in (
            ["mlx", "generate", "./m", "-p", "hi", "-n", "-1"],
            ["mlx", "generate", "./m", "-p", "hi", "--temperature", "-0.2"],
            ["mlx", "generate", "./m", "-m", "./m", "-p", "hi"],
            ["mlx", "serve", "./m", "--port", "0"],
            ["mlx", "serve", "./m", "--port", "70000"],
            ["mlx", "serve", "./m", "-n", "-5"],
            ["mlx", "serve", "./m", "--temperature", "-1.0"],
            ["mlx", "serve", "./m", "--chat-template-args", "{not-json"],
            ["mlx", "serve", "./m", "--chat-template-args", "[1, 2]"],
        ):
            rc_m, _, err_m = _run_cli_inproc(bad_mlx)
            self.assertEqual(rc_m, 2, f"Expected exit 2 for {bad_mlx}, got {rc_m} ({err_m})")
            self.assertNotIn("Traceback", err_m)

        # Missing MLX gives utq[mlx] install guidance with exit 2
        with mock.patch("utq.mlx._require_mlx", side_effect=ImportError("No module named 'mlx'")):
            rc_nm, _, err_nm = _run_cli_inproc(["mlx", "generate", "./m", "-p", "hi"])
        self.assertEqual(rc_nm, 2)
        self.assertIn('pip install "utq[mlx]"', err_nm)

    def test_error_boundary_no_traceback_and_debug_reraises(self) -> None:
        rc, out, err = _run_cli_inproc(["inspect", "/nonexistent/path/shard.safetensors"])
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("utq inspect: error:", err)
        self.assertNotIn("Traceback", err)

        rc_j, out_j, err_j = _run_cli_inproc(["inspect", "/nonexistent/path/shard.safetensors", "--json"])
        self.assertEqual(rc_j, 1)
        self.assertEqual(err_j, "")
        err_obj = json.loads(out_j)
        self.assertFalse(err_obj["ok"])
        self.assertIn("does not exist", err_obj["error"])

        with self.assertRaises(FileNotFoundError):
            cli.main(["--debug", "inspect", "/nonexistent/path/shard.safetensors"])
        with self.assertRaises(FileNotFoundError):
            cli.main(["inspect", "/nonexistent/path/shard.safetensors", "--debug"])

    def test_removed_pre_release_aliases_rejected_and_remaining_flags_work(self) -> None:
        parser = cli.build_parser()

        # Removed pre-release subcommand aliases and legacy compat flags MUST be rejected (exit 2)
        for dead_argv in (
            ["dump-lut-hashes"],
            ["calibrate-quant", "./m", "--corpus", "c.jsonl", "--target", "2.5=./out"],
            ["build-enc", "--device", "cuda:0"],
            ["mlx-generate", "./m", "-p", "hi"],
            ["mlx-serve", "./m"],
            ["plan", "--model", "./m", "--target-bpw", "2.5"],
            ["plan", "./m", "--target-bpw", "2.5", "--out", "p.json"],
            ["plan", "./m", "--target-bpw", "2.5", "--cb-id", "0"],
            ["quantize", "./m", "--out-dir", "./o", "-b", "2.5"],
            ["quantize", "./m", "--output-dir", "./o", "-b", "2.5"],
            ["quantize", "./m", "-o", "./o", "-r", "2.5"],
            ["quantize", "./m", "-o", "./o", "-b", "2.5", "--cb-id", "0"],
            ["calibrate", "./m", "--corpus", "c.jsonl", "--rate-out", "2.5=./o"],
            ["calibrate", "./m", "--corpus", "c.jsonl", "--target", "2.5=./o", "--cb-id", "0"],
            ["finalize", "--out-dir", "./o"],
            ["finalize", "./o", "--complete-from", "./b"],
            ["finalize", "./o", "--license-from", "./b"],
            ["verify", "./o", "--non-strict"],
            ["card", "./d", "--repo-id", "org/m", "--out", "README.md"],
            ["eval", "./m", "--arm-name", "a"],
            ["eval", "./m", "--out-json", "a.json"],
            ["eval", "./m", "--out-md", "a.md"],
            ["eval", "./m", "--enable-thinking"],
            ["eval", "./m", "--no-enable-thinking"],
            ["compare", "--arm-a", "a.json", "--arm-b", "b.json"],
            ["compare", "a.json", "b.json", "--out-json", "c.json"],
            ["compare", "a.json", "b.json", "--out-md", "c.md"],
            ["mlx", "generate", "./m", "-p", "hi", "--system", "sys"],
            ["mlx", "generate", "./m", "-p", "hi", "--no-chat-template"],
            ["mlx", "generate", "./m", "-p", "hi", "--temp", "0.5"],
            ["mlx", "generate", "./m", "-p", "hi", "--no-enable-thinking"],
            ["mlx", "serve", "./m", "--cors-origin", "http://localhost:3000"],
            ["mlx", "serve", "./m", "--temp", "0.2"],
        ):
            rc_dead, _, _ = _run_cli_inproc(dead_argv)
            self.assertEqual(rc_dead, 2, f"Removed alias/flag {dead_argv!r} should exit 2, got {rc_dead}")

        rc_lut, out_lut, _ = _run_cli_inproc(["codebooks"])
        self.assertEqual(rc_lut, 0)
        self.assertIn("gauss128_i8", out_lut)

        ns_cal = parser.parse_args(["calibrate", "--model-dir", "./m", "--corpus", "c.jsonl", "--target", "2.5=./out", "--codebook-id", "0"])
        self.assertEqual((ns_cal.cmd, ns_cal.target, ns_cal.codebook_id), ("calibrate", ["2.5=./out"], 0))
        ns_ev = parser.parse_args(["eval", "--model", "./m", "--label", "a", "--output-json", "a.json", "--output-md", "a.md", "--thinking"])
        self.assertEqual((ns_ev.label, ns_ev.output_json, ns_ev.output_md, ns_ev.thinking), ("a", "a.json", "a.md", True))
        ns_cmp = parser.parse_args(["compare", "a.json", "b.json", "--output-json", "c.json", "--output-md", "c.md"])
        self.assertEqual((ns_cmp.report_a_pos, ns_cmp.report_b_pos), ("a.json", "b.json"))
        ns_mg = parser.parse_args(["mlx", "generate", "./m", "-p", "hi", "--system-prompt", "sys", "--ignore-chat-template", "--temperature", "0.5", "--no-thinking"])
        self.assertEqual((ns_mg.system_prompt, ns_mg.ignore_chat_template, ns_mg.temperature, ns_mg.thinking), ("sys", True, 0.5, False))
        ns_ms = parser.parse_args(["mlx", "serve", "./m", "--allowed-origins", "http://localhost:3000", "--temperature", "0.2"])
        self.assertEqual((ns_ms.allowed_origins, ns_ms.temperature), (["http://localhost:3000"], 0.2))

    def test_lut_hashes_json_stdout_clean(self) -> None:
        rc, out, err = _run_cli_inproc(["codebooks", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        obj = json.loads(out)
        self.assertTrue(obj["ok"])
        self.assertEqual(sorted(obj["codebooks"].keys()), ["0", "1", "2"])


if __name__ == "__main__":
    unittest.main()
