# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v0.2.1 plan v2 serialization/replay (`utq.cli.plan_replay`) and live hybrid ETA (`utq.cli.eta_live`)."""
from __future__ import annotations

import argparse
import hashlib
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

from utq.allocate.plan_io import extract_plan_assignments, load_utq_plan  # noqa: E402
from utq.cli import build_parser  # noqa: E402
from utq.cli.eta_live import (  # noqa: E402
    LiveEtaTracker,
    format_eta_event,
    format_eta_human,
    infer_layer_types_from_config,
)
from utq.cli.plan_replay import (  # noqa: E402
    PLAN_FORMAT_V2,
    PLAN_SCHEMA_VERSION,
    apply_plan_replay_defaults,
    build_resolved_convert_plan,
    compute_checkpoint_byte_breakdown,
    extract_explicit_argv_flags,
    sanitize_public_value,
    write_resolved_plan,
)


def _write_raw_safetensors(
    path: pathlib.Path,
    tensors: list[tuple[str, str, list[int], int]],
    metadata: dict[str, str] | None = None,
) -> int:
    """Write a minimal valid `.safetensors` file with exact tensor payload byte sizes (stdlib-only)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, dtype, shape, nbytes in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * offset)
    return 8 + len(hdr_bytes) + offset


def _parse_convert_args(argv: list[str]) -> argparse.Namespace:
    parser = build_parser()
    return parser.parse_args(["convert", *argv])


class TestCheckpointByteBreakdown(unittest.TestCase):
    """Exact decoder / non-PLE / PLE / total byte breakdown from safetensors headers."""

    def test_multi_shard_exact_separation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = pathlib.Path(td) / "demo-utq"
            s0 = ckpt / "model-utq-L000.safetensors"
            s1 = ckpt / "model-utq-passthrough.safetensors"
            s2 = ckpt / "model-utq-ple.safetensors"

            f0 = _write_raw_safetensors(
                s0,
                [
                    ("model.layers.0.self_attn.q_proj.trellis", "U8", [8, 8, 24], 1536),
                    ("model.layers.0.self_attn.q_proj.scales", "F16", [256], 512),
                    ("model.layers.0.self_attn.q_proj.signs", "U32", [4], 16),
                    ("model.layers.0.mlp.experts.gate_up_proj.trellis_flat", "U8", [4096], 4096),
                ],
            )
            f1 = _write_raw_safetensors(
                s1,
                [
                    ("model.layers.0.input_layernorm.weight", "BF16", [64], 128),
                    ("model.layers.0.self_attn.q_norm.weight", "BF16", [32], 64),
                    ("model.layers.0.mlp.gate.weight", "BF16", [8, 64], 1024),
                    ("model.embed_tokens.weight", "BF16", [128, 64], 16384),
                    ("lm_head.weight", "BF16", [128, 64], 16384),
                    ("model.norm.weight", "BF16", [64], 128),
                    ("model.visual.blocks.0.attn.weight", "BF16", [32, 32], 2048),
                    ("mtp.layers.0.self_attn.q_proj.weight", "BF16", [32, 32], 2048),
                ],
            )
            f2 = _write_raw_safetensors(
                s2,
                [
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", [256, 64], 16384),
                    ("model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale", "F32", [1], 4),
                ],
            )
            index = {
                "metadata": {"total_size": f0 + f1 + f2},
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.trellis": s0.name,
                    "model.layers.0.self_attn.q_proj.scales": s0.name,
                    "model.layers.0.self_attn.q_proj.signs": s0.name,
                    "model.layers.0.mlp.experts.gate_up_proj.trellis_flat": s0.name,
                    "model.layers.0.input_layernorm.weight": s1.name,
                    "model.layers.0.self_attn.q_norm.weight": s1.name,
                    "model.layers.0.mlp.gate.weight": s1.name,
                    "model.embed_tokens.weight": s1.name,
                    "lm_head.weight": s1.name,
                    "model.norm.weight": s1.name,
                    "model.visual.blocks.0.attn.weight": s1.name,
                    "mtp.layers.0.self_attn.q_proj.weight": s1.name,
                    "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": s2.name,
                    "model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale": s2.name,
                },
            }
            (ckpt / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

            bd = compute_checkpoint_byte_breakdown(ckpt)
            exp_decoder = 1536 + 512 + 16 + 4096
            exp_other_non_ple = 128 + 64 + 1024 + 16384 + 16384 + 128 + 2048 + 2048
            exp_non_ple = exp_decoder + exp_other_non_ple
            exp_ple = 16384 + 4
            exp_total = exp_non_ple + exp_ple

            self.assertTrue(bd["complete"])
            self.assertFalse(bd["partial"])
            self.assertEqual(bd["missing_shards"], [])
            self.assertEqual(bd["shard_count"], 3)
            self.assertEqual(bd["tensor_count"], 14)
            self.assertEqual(bd["decoder_bytes"], exp_decoder)
            self.assertEqual(bd["non_ple_bytes"], exp_non_ple)
            self.assertEqual(bd["ple_bytes"], exp_ple)
            self.assertEqual(bd["total_bytes"], exp_total)
            self.assertEqual(bd["file_total_bytes"], f0 + f1 + f2)
            self.assertEqual(bd["total_bytes"], bd["non_ple_bytes"] + bd["ple_bytes"])
            self.assertEqual(bd["total_gib"], round(exp_total / (1024 ** 3), 3))

    def test_missing_empty_partial_and_traversal_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Missing directory
            bd_missing = compute_checkpoint_byte_breakdown(root / "does_not_exist")
            self.assertFalse(bd_missing["complete"])
            self.assertTrue(bd_missing["partial"])
            self.assertEqual(bd_missing["total_bytes"], 0)
            self.assertEqual(bd_missing["reason"], "directory_not_found")

            # 2. Empty directory
            empty = root / "empty"
            empty.mkdir()
            bd_empty = compute_checkpoint_byte_breakdown(empty)
            self.assertFalse(bd_empty["complete"])
            self.assertTrue(bd_empty["partial"])
            self.assertEqual(bd_empty["reason"], "no_shards_found")

            # 3. Partial directory with missing shard and path traversal attempt
            part = root / "partial"
            _write_raw_safetensors(
                part / "model-00001.safetensors",
                [("model.layers.0.mlp.down_proj.weight", "BF16", [16, 16], 512)],
            )
            (part / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "model.layers.0.mlp.down_proj.weight": "model-00001.safetensors",
                        "model.layers.1.mlp.down_proj.weight": "model-00002.safetensors",
                        "model.layers.2.mlp.down_proj.weight": "../escape.safetensors",
                    }
                }),
                encoding="utf-8",
            )
            bd_part = compute_checkpoint_byte_breakdown(part)
            self.assertFalse(bd_part["complete"])
            self.assertTrue(bd_part["partial"])
            self.assertEqual(bd_part["decoder_bytes"], 512)
            self.assertEqual(bd_part["missing_shards"], ["../escape.safetensors", "model-00002.safetensors"])


class TestSanitizePublicValue(unittest.TestCase):
    """Privacy & secret scrubbing for public `utq_plan.json` manifests."""

    def test_scrubs_paths_ips_hosts_and_secrets_while_preserving_llm_keys(self) -> None:
        p_mac = "/" + "Users" + "/alice/models/Demo-27B"
        p_lin = "/" + "home" + "/bob/corpora/cal.jsonl"
        p_srv = "/" + "srv" + "/cache/shards"
        ip_192 = "http://192." + "168.1.50:8000/v1"
        ip_10 = "10." + "12.34.56"
        ip_172 = "172." + "20.1.9"
        host_local = "studio-box" + ".local"
        host_lan = "gpu0" + ".lan"
        hf_tok = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWx"
        sk_tok = "sk-" + "0123456789abcdef0123456789"

        dirty = {
            "model_path": pathlib.Path(p_mac),
            "corpus": p_lin,
            "embedded": f"loaded from {p_srv}/s0.safetensors on {host_lan}",
            "endpoint": ip_192,
            "alt_ips": [ip_10, ip_172, host_local],
            "inline_note": f"Bearer {hf_tok} {sk_tok}",
            "hf_token": "super-secret",
            "token": "drop-me",
            "api_key": "drop-me-too",
            "client_secret": "nope",
            "db_password": "nope",
            "tokens_per_doc": 1024,
            "embed_tokens": "kept",
            "tokenizer": "kept",
            "bad_float": float("nan"),
            "inf_float": float("inf"),
            "bpw_spec": "0-3:3.5,4-7:2.5",
        }
        clean = sanitize_public_value(dirty)

        self.assertEqual(clean["model_path"], "<local-path>/Demo-27B")
        self.assertEqual(clean["corpus"], "<local-path>/cal.jsonl")
        self.assertNotIn("alice", json.dumps(clean))
        self.assertNotIn("bob", json.dumps(clean))
        self.assertNotIn("/" + "srv/", json.dumps(clean))
        self.assertIn("<local-path>/s0.safetensors", clean["embedded"])
        self.assertIn("<private-host>", clean["embedded"])
        self.assertEqual(clean["endpoint"], "http://<private-ip>:8000/v1")
        self.assertEqual(clean["alt_ips"], ["<private-ip>", "<private-ip>", "<private-host>"])
        self.assertNotIn(hf_tok, clean["inline_note"])
        self.assertNotIn(sk_tok, clean["inline_note"])
        self.assertIn("<redacted-token>", clean["inline_note"])
        for dropped in ("hf_token", "token", "api_key", "client_secret", "db_password"):
            self.assertNotIn(dropped, clean)
        self.assertEqual(clean["tokens_per_doc"], 1024)
        self.assertEqual(clean["embed_tokens"], "kept")
        self.assertEqual(clean["tokenizer"], "kept")
        self.assertIsNone(clean["bad_float"])
        self.assertIsNone(clean["inf_float"])
        self.assertEqual(clean["bpw_spec"], "0-3:3.5,4-7:2.5")


class TestBuildAndWriteResolvedPlan(unittest.TestCase):
    """Plan v2 compatibility with `utq.allocate.plan_io.load_utq_plan()` for both budget and `--bpw` runs."""

    def test_target_gib_plan_roundtrip_and_load_utq_plan_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "out-16g"
            _write_raw_safetensors(
                out_dir / "model-utq-L000.safetensors",
                [("model.layers.0.self_attn.q_proj.trellis", "U8", [4, 4, 24], 384)],
            )
            (out_dir / "utq_config.json").write_text(
                json.dumps({
                    "base_revision": "abc123def",
                    "encoder_metadata": {"encoder_tag": "enc_deadbeef01"},
                    "layers": {"0": {"bpw_x2": 6, "codebook_id": 0}},
                }),
                encoding="utf-8",
            )
            base_plan = {
                "schema_version": "utq.plan.v1",
                "model_dir_name": "Demo-27B",
                "scope": "all",
                "target_gib": 16.0,
                "avg_quant_bpw": 3.25,
                "min_bpw": 2.0,
                "max_bpw": 5.0,
                "layers": {
                    "0": {"bpw_x2": 7, "bpw": 3.5, "codebook_id": 0, "bytes": 1000},
                    "1": {"bpw_x2": 6, "bpw": 3.0, "codebook_id": 0, "bytes": 900},
                },
            }
            args = _parse_convert_args([
                "./Demo-27B", "-o", str(out_dir), "--target-gib", "16",
                "--preset", "quality", "--scope", "all", "--ple-quant", "nf4_gs64",
                "--passthrough-quant", "int8_gs64", "--mtp-quant", "nf4_gs64",
                "--deterministic", "--max-docs", "128", "--tokens-per-doc", "512",
            ])
            pv_sha = hashlib.sha256(b"pv-corpus-bytes").hexdigest()
            resolved = build_resolved_convert_plan(
                base_plan=base_plan,
                args=args,
                ctx={"model_dir": pathlib.Path("/" + "Users" + "/alice/Demo-27B"), "scope": "all", "mode": "sequential"},
                finalize_res={"model_dir": "Demo-27B", "total_bytes": 384},
                out_dir=out_dir,
                pv_res={"corpus_sha256": pv_sha},
                utq_version="0.2.1",
            )
            plan_path = write_resolved_plan(out_dir, resolved)
            self.assertEqual(plan_path, out_dir / "utq_plan.json")
            self.assertTrue(plan_path.is_file())

            # Must pass unmodified `allocate/plan_io.py:load_utq_plan()`!
            loaded = load_utq_plan(plan_path)
            self.assertEqual(loaded["schema_version"], PLAN_SCHEMA_VERSION)
            self.assertEqual(loaded["plan_format"], PLAN_FORMAT_V2)
            layer_rx2, layer_cb, _proj = extract_plan_assignments(loaded)
            self.assertEqual(layer_rx2, {0: 7, 1: 6})
            self.assertEqual(layer_cb, {0: 0, 1: 0})
            self.assertEqual(loaded["byte_breakdown"]["decoder_bytes"], 384)
            self.assertEqual(loaded["convert_params"]["target_gib"], 16.0)
            self.assertEqual(loaded["convert_params"]["preset"], "quality")
            self.assertEqual(loaded["convert_params"]["block_ldl"], 8)
            self.assertEqual(loaded["convert_params"]["ple_quant"], "nf4_gs64")
            self.assertEqual(loaded["convert_params"]["passthrough_quant"], "int8_gs64")
            self.assertEqual(loaded["convert_params"]["mtp_quant"], "nf4_gs64")
            self.assertTrue(loaded["convert_params"]["pv_tune"])
            self.assertEqual(loaded["convert_params"]["pv_corpus_sha256"], pv_sha)
            self.assertEqual(loaded["provenance"]["encoder_tag"], "enc_deadbeef01")
            self.assertEqual(loaded["provenance"]["model_revision"], "abc123def")
            self.assertEqual(loaded["provenance"]["model_dir_name"], "Demo-27B")
            self.assertEqual(loaded["provenance"]["utq_version"], "0.2.1")
            self.assertNotIn("alice", plan_path.read_text(encoding="utf-8"))

    def test_bpw_run_synthesizes_valid_layers_from_finalize_and_from_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "out-bpw"
            out_dir.mkdir()
            args = _parse_convert_args(["./Tiny", "-o", str(out_dir), "-b", "0-1:3.5,2-3:2.5"])

            # Case 1: Synthesize from finalize_res layers
            fin = {
                "model_dir": "Tiny",
                "layers": {
                    "0": {"bpw_x2": 7, "codebook_id": 0, "file_bytes": 512},
                    "1": {"bpw_x2": 7, "codebook_id": 0, "file_bytes": 512},
                    "2": {"bpw_x2": 5, "codebook_id": 0, "file_bytes": 400},
                    "3": {"bpw_x2": 5, "codebook_id": 0, "file_bytes": 400},
                    "embed": {"bpw_x2": 8, "codebook_id": 2},
                },
            }
            p1 = build_resolved_convert_plan(
                base_plan=None, args=args, ctx={"bpw_spec": "0-1:3.5,2-3:2.5", "scope": "dense"},
                finalize_res=fin, out_dir=out_dir,
            )
            p1_path = write_resolved_plan(out_dir, p1)
            loaded1 = load_utq_plan(p1_path)
            rx2_1, _, _ = extract_plan_assignments(loaded1)
            self.assertEqual(rx2_1, {0: 7, 1: 7, 2: 5, 3: 5})
            self.assertEqual(loaded1["convert_params"]["bpw"], "0-1:3.5,2-3:2.5")
            self.assertIsNone(loaded1["convert_params"]["target_gib"])

            # Case 2: Synthesize purely from ctx["bpw_spec"] when finalize_res has no layers
            p2 = build_resolved_convert_plan(
                base_plan=None, args=args, ctx={"bpw_spec": "0-1:3.5,2-3:2.5", "scope": "dense"},
                finalize_res={}, out_dir=out_dir,
            )
            p2_path = write_resolved_plan(out_dir, p2)
            loaded2 = load_utq_plan(p2_path)
            rx2_2, _, _ = extract_plan_assignments(loaded2)
            self.assertEqual(rx2_2, {0: 7, 1: 7, 2: 5, 3: 5})


class TestPlanReplayDefaults(unittest.TestCase):
    """CLI flag extraction and replay precedence (`plan < explicit CLI override`)."""

    def test_extract_explicit_argv_flags(self) -> None:
        flags = extract_explicit_argv_flags([
            "convert", "./m", "-o", "./out", "-b3.5", "--preset=fast", "-tp", "2",
            "--max-docs", "32", "-1", "--", "--ignored-after-dashdash",
        ])
        self.assertEqual(flags, {"-o", "-b", "--preset", "-tp", "--max-docs"})
        self.assertNotIn("--ignored-after-dashdash", flags)
        self.assertNotIn("-1", flags)

    def test_replay_restores_plan_params_and_respects_cli_overrides(self) -> None:
        plan_obj = {
            "schema_version": PLAN_SCHEMA_VERSION,
            "plan_format": PLAN_FORMAT_V2,
            "layers": {"0": {"bpw_x2": 6, "bpw": 3.0, "codebook_id": 0}},
            "convert_params": {
                "scope": "all",
                "target_gib": 16.0,
                "min_bpw": 2.5,
                "max_bpw": 5.0,
                "kv_cache_dtype": "fp8",
                "preset": "quality",
                "mode": "sequential",
                "max_docs": 128,
                "tokens_per_doc": 512,
                "ldlq_block_size": 8,
                "viterbi_warmup_steps": 128,
                "ple_quant": "nf4_gs64",
                "passthrough_quant": "int8_gs64",
                "mtp_quant": "nf4_gs64",
                "pv_tune": True,
                "pv_docs": 256,
                "pv_preset": "thorough",
                "pv_discrete_scope": "top_experts",
                "pv_top_experts": 16,
                "deterministic": True,
                "seed": 1234,
                "exclude_proj": ["q_proj", "k_proj"],
            },
        }
        # 1. Pure replay with no overrides (only --plan)
        argv_plain = ["./m", "-o", "./out", "--plan", "plan.json"]
        args1 = _parse_convert_args(argv_plain)
        restored1 = apply_plan_replay_defaults(args1, plan_obj, raw_argv=["convert", *argv_plain])
        self.assertEqual(args1.target_gib, 16.0)
        self.assertEqual(args1.preset, "quality")
        self.assertEqual(args1.mode, "sequential")
        self.assertEqual(args1.max_docs, 128)
        self.assertEqual(args1.tokens_per_doc, 512)
        self.assertEqual(args1.ple_quant, "nf4_gs64")
        self.assertEqual(args1.passthrough_quant, "int8_gs64")
        self.assertEqual(args1.mtp_quant, "nf4_gs64")
        self.assertTrue(args1.pv_tune)
        self.assertEqual(args1.pv_docs, 256)
        self.assertEqual(args1.pv_preset, "thorough")
        self.assertEqual(args1.pv_discrete_scope, "top_experts")
        self.assertEqual(args1.pv_top_experts, 16)
        self.assertTrue(args1.deterministic)
        self.assertEqual(args1.seed, 1234)
        self.assertEqual(args1.exclude_proj, "q_proj,k_proj")
        self.assertIn("target_gib", restored1)
        self.assertIn("preset", restored1)
        self.assertIn("pv_tune", restored1)

        # 2. Explicit CLI overrides win (including --preset suppressing ldlq_block_size/viterbi_warmup_steps)
        argv_ov = ["./m", "-o", "./out", "--plan", "plan.json", "--preset", "fast", "--max-docs", "32", "--gpus", "0,1"]
        args2 = _parse_convert_args(argv_ov)
        restored2 = apply_plan_replay_defaults(args2, plan_obj, raw_argv=["convert", *argv_ov])
        self.assertEqual(args2.preset, "fast")
        self.assertEqual(args2.max_docs, 32)
        self.assertEqual(args2.gpus, "0,1")
        self.assertIsNone(args2.ldlq_block_size)
        self.assertIsNone(args2.viterbi_warmup_steps)
        self.assertEqual(args2.tokens_per_doc, 512)
        self.assertNotIn("preset", restored2)
        self.assertNotIn("max_docs", restored2)

        # 3. Mutually exclusive budget conflict: CLI --bpw clears replayed target_gib and skips planning-only flags
        args3 = argparse.Namespace(
            bpw="3.5", target_gib=16.0, target_bpw=None, device_memory_gib=None,
            min_bpw=None, max_bpw=None, kv_cache_dtype=None, preset="balanced",
            max_docs=64, pv_tune=False, deterministic=False,
        )
        restored3 = apply_plan_replay_defaults(
            args3, plan_obj, raw_argv=["convert", "./m", "-o", "./out", "--bpw", "3.5", "--no-pv-tune"]
        )
        self.assertEqual(args3.bpw, "3.5")
        self.assertIsNone(args3.target_gib)
        self.assertIsNone(args3.min_bpw)
        self.assertIsNone(args3.max_bpw)
        self.assertIsNone(args3.kv_cache_dtype)
        self.assertFalse(args3.pv_tune)
        self.assertEqual(args3.preset, "quality")
        self.assertNotIn("target_gib", restored3)
        self.assertNotIn("pv_tune", restored3)


class TestLiveEtaTracker(unittest.TestCase):
    """Hybrid-layer-aware rolling EMA ETA accuracy and stage timing telemetry."""

    def test_format_eta_human(self) -> None:
        self.assertEqual(format_eta_human(4980.0), "1h 23m")
        self.assertEqual(format_eta_human(845.0), "14m 05s")
        self.assertEqual(format_eta_human(42.0), "42s")
        self.assertEqual(format_eta_human(0.0), "0s")
        self.assertEqual(format_eta_human(-5.0), "0s")
        self.assertEqual(format_eta_human(float("nan")), "0s")

    def test_hybrid_layer_eta_beats_naive_layer0_and_global_mean(self) -> None:
        # 3:1 hybrid architecture: 24 fast linear_attention (2.0s) + 8 slow full_attention (12.0s)
        layer_types = {i: ("full_attention" if (i % 4 == 3) else "linear_attention") for i in range(32)}
        true_dur = {i: (12.0 if t == "full_attention" else 2.0) for i, t in layer_types.items()}
        tracker = LiveEtaTracker(layer_types=layer_types, stage="sequential")

        # Run layers 0..6 (right before the second full_attention layer at index 7)
        elapsed_so_far = 0.0
        last_ev: dict[str, Any] = {}
        for lid in range(7):
            dt_s = true_dur[lid]
            elapsed_so_far += dt_s
            last_ev = tracker.record_layer(lid, dt_s)

        true_remaining = sum(true_dur[i] for i in range(7, 32))
        naive_l0_eta = true_dur[0] * (32 - 7)
        naive_global_mean_eta = (elapsed_so_far / 7.0) * (32 - 7)

        tracker_err = abs(last_ev["eta_s"] - true_remaining)
        naive_l0_err = abs(naive_l0_eta - true_remaining)
        naive_global_err = abs(naive_global_mean_eta - true_remaining)

        self.assertEqual(last_ev["remaining_layers"], 25)
        self.assertAlmostEqual(last_ev["eta_s"], true_remaining, places=2)
        self.assertEqual(last_ev["eta_human"], "2m 00s")
        self.assertLess(tracker_err, 0.05)
        self.assertGreater(naive_l0_err, 50.0)
        self.assertGreater(naive_global_err, 30.0)
        self.assertAlmostEqual(last_ev["per_type_mean_s"]["linear_attention"], 2.0, places=3)
        self.assertAlmostEqual(last_ev["per_type_mean_s"]["full_attention"], 12.0, places=3)

        # Finish remaining layers -> eta_s reaches 0.0
        for lid in range(7, 32):
            last_ev = tracker.record_layer(lid, true_dur[lid])
        self.assertEqual(last_ev["remaining_layers"], 0)
        self.assertEqual(last_ev["eta_s"], 0.0)
        self.assertEqual(last_ev["eta_human"], "0s")

    def test_stage_timings_summary_jsonl_and_config_inference(self) -> None:
        cfg = {"text_config": {"layer_types": ["linear_attention", "linear_attention", "full_attention"]}}
        inferred = infer_layer_types_from_config(cfg)
        self.assertEqual(inferred, {0: "linear_attention", 1: "linear_attention", 2: "full_attention"})
        self.assertEqual(infer_layer_types_from_config({"num_hidden_layers": 2}), {0: "default", 1: "default"})

        tracker = LiveEtaTracker(layer_types=inferred, stage="pv")
        tracker.record_layer(0, 1.5)
        st_ev = tracker.record_stage("plan", 0.42)
        tracker.record_stage("quantize", 125.7)
        self.assertEqual(st_ev["event"], "stage_timing")
        self.assertEqual(st_ev["elapsed_s"], 0.42)

        summ = tracker.summary()
        self.assertEqual(summ["completed_layers"], 1)
        self.assertEqual(summ["remaining_layers"], 2)
        self.assertEqual(summ["stage_durations_s"], {"plan": 0.42, "quantize": 125.7})
        self.assertAlmostEqual(summ["total_stage_s"], 126.12, places=2)

        line = format_eta_event({**summ, "bad": float("nan")})
        self.assertNotIn("\n", line)
        parsed = json.loads(line)
        self.assertIsNone(parsed["bad"])
        self.assertEqual(parsed["stage"], "pv")


class TestBuilder3EncoderTagIsolation(unittest.TestCase):
    """Confirm new `utq.cli` modules do not alter `encoder_tag` provenance files."""

    def test_cli_modules_excluded_from_core_provenance(self) -> None:
        from utq._core.paths import collect_provenance_py_files

        pkg_dir = UTQ_ROOT / "python" / "utq"
        prov_files = collect_provenance_py_files(pkg_dir, ("allocate", "pack"))
        rel_set = {p.relative_to(pkg_dir).as_posix() for p in prov_files}
        self.assertNotIn("cli/plan_replay.py", rel_set)
        self.assertNotIn("cli/eta_live.py", rel_set)


if __name__ == "__main__":
    unittest.main()
