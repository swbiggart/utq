# SPDX-License-Identifier: Apache-2.0
"""CPU-only validation of candidate selection, checkpoint assembly and cache contracts."""
from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_utq_fp8_ple import _build_synthetic_qwen4_ple_fixture
from test_utq_index_publish_security import _mk_donor

from utq import cli
from utq._core.overlay import base_manifest_sha256
from utq._core.shard import layer_weight_content_fingerprint
from utq.cli import cmd_publish
from utq.index import TuneConfig, build_utq_index, compute_source_stats, tune_index
from utq.index import _tune_teacher as teacher
from utq.index._tune_pack import measure_payload, read_json, sanitize_mix_recipe, sync_features, verify_winner
from utq.index._tune_search import paired_macro_delta_and_se, search, summarize
from utq.pack import TensorWriteSpec, verify_utq_dir, write_aligned_safetensors_streaming


class SearchTests(unittest.TestCase):
    def test_stratified_pairing(self):
        domains = {"a": "code", "b": "code", "c": "math"}
        before = summarize(dict(a=3., b=2., c=1.), domains)
        after = summarize(dict(a=1., b=2., c=1.), domains)
        self.assertEqual(paired_macro_delta_and_se(after, before), (-.5, .5))
        with self.assertRaisesRegex(ValueError, "identical"):
            paired_macro_delta_and_se({**after, "doc_domains": dict(domains, a="math")}, before)

    def test_search_gate_and_tie_order(self):
        def evaluate(carrier, params, gpu):
            if carrier["idx"] == 0:
                return dict(ok=False, reason="over budget")
            a = b = .1
            if params["tie_mode"] == "gud":
                a, b = .01, .17  # Lower mean but high uncertainty.
            if params["traffic_power"] == 1:
                a -= .003
                b -= .003
            if params["max_k"] == 2:
                a -= 1e-7
                b -= 1e-7
            return dict(ok=True, vram_gib=1., **summarize(dict(a=a, b=b), dict(a="general", b="general")))

        best, rows = search([dict(idx=j) for j in range(3)], 17, evaluate, gpus=(0, 1),
                            min_delta_nats=1e-5, se_mult=1)
        self.assertEqual(best["carrier"]["idx"], 1)
        self.assertEqual(best["params"]["tie_mode"], "gu")
        self.assertEqual(best["params"]["traffic_power"], 1)
        self.assertEqual(best["params"]["max_k"], 3)
        self.assertTrue(best["accepted"])
        det = [row for row in rows if row["stage"] == "determinism"]
        self.assertEqual(len(det), 1)
        self.assertTrue(det[0]["duplicate"])
        self.assertFalse(det[0]["accepted"])
        self.assertFalse(any(row["duplicate"] for row in rows if row["stage"] != "determinism"))

    def test_single_gpu_skips_duplicate_evaluations(self):
        calls = []

        def evaluate(carrier, params, gpu):
            calls.append((gpu, params.copy()))
            return dict(ok=True, vram_gib=1., **summarize({"a": .1, "b": .1}, {"a": "text", "b": "text"}))

        best, rows = search([dict(idx=0)], 17, evaluate, gpus=(0,), min_delta_nats=1e-5, se_mult=1)
        self.assertEqual(best["stage"], "carriers")
        self.assertEqual(len(calls), len(rows))
        self.assertFalse(any(row["duplicate"] for row in rows))
        initial = rows[0]["params"]
        self.assertEqual(sum(1 for r in rows if r["params"] == initial), 1)

    def test_duplicate_disagreement_aborts_before_coordinates(self):
        stages_seen = []

        def score(carrier, params, gpu):
            stages_seen.append((gpu, params["tie_mode"], params["traffic_power"]))
            return dict(ok=True, vram_gib=1., **summarize({"a": float(gpu)}, {"a": "text"}))

        with self.assertRaisesRegex(RuntimeError, "determinism"):
            search([{}], 17, score, gpus=(0, 1), min_delta_nats=0, se_mult=0)
        self.assertEqual(len(stages_seen), 2)

    def test_documents_render_tools_fallback_gzip_and_reject_dups(self):
        class FakeTok:
            chat_template = "fake"

            def __init__(self, drop_tools=False):
                self.drop_tools = drop_tools
                self.seen_args = None

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
                calls = [c for m in messages for c in m.get("tool_calls") or ()]
                if calls:
                    self.seen_args = calls[0]["function"]["arguments"]
                if self.drop_tools:
                    return "user: hi"
                return json.dumps({"messages": messages, "tools": kwargs.get("tools")}, sort_keys=True)

            def encode(self, text, add_special_tokens=False):
                return [len(text) + i for i in range(4)]

        rows = [
            {"id": "plain", "domain": "code", "text": "hello world"},
            {
                "id": "tool",
                "domain": "agentic",
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
                "messages": [
                    {"role": "user", "content": "find x"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": '{"k": 1}'}}],
                    },
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            gz = Path(tmp) / "valid.jsonl.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            tok = FakeTok(drop_tools=False)
            fake_tr = unittest.mock.Mock(AutoTokenizer=unittest.mock.Mock(from_pretrained=lambda *a, **k: tok))
            with patch.dict(sys.modules, transformers=fake_tr):
                docs = teacher.documents(Path(tmp), gz, 16)
            self.assertEqual([d[0] for d in docs], ["plain", "tool"])
            self.assertEqual([d[1] for d in docs], ["code", "agentic"])
            self.assertEqual(tok.seen_args, {"k": 1})

            tok_drop = FakeTok(drop_tools=True)
            fake_tr_drop = unittest.mock.Mock(AutoTokenizer=unittest.mock.Mock(from_pretrained=lambda *a, **k: tok_drop))
            err = io.StringIO()
            with patch.dict(sys.modules, transformers=fake_tr_drop), contextlib.redirect_stderr(err):
                docs_fb = teacher.documents(Path(tmp), gz, 16)
            self.assertEqual([d[0] for d in docs_fb], ["plain", "tool"])
            self.assertIn("plain text", err.getvalue())

            dup = Path(tmp) / "dup.jsonl"
            dup.write_text('{"id":"x","text":"a"}\n{"id":"x","text":"b"}\n')
            with patch.dict(sys.modules, transformers=fake_tr), self.assertRaisesRegex(ValueError, "Duplicate"):
                teacher.documents(Path(tmp), dup, 16)

    def test_memory_policy(self):
        self.assertEqual(teacher.memory_plan(0, 4, 1), (1, False))
        self.assertEqual(teacher.memory_plan(147, 4, 1), (1, True))
        self.assertEqual(teacher.memory_plan(148, 4, 1), (2, False))
        self.assertEqual(teacher.memory_plan(200, 2, 1), (2, True))
        self.assertEqual(teacher.memory_plan(200, 2, 60 * teacher.GIB), (2, False))
        self.assertEqual(teacher.memory_plan(200, 4, 1, 40), (4, False))
        with patch.object(Path, "read_text", return_value="MemAvailable: 104857600 kB"):
            self.assertEqual(teacher.available_gib(), 100)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_full_vocabulary_kl_cpu(self):
        import torch

        # Cross a token chunk boundary and change only the least likely token.
        p = torch.tensor([[0., -1., -2., -4.]], dtype=torch.float16).repeat(131, 1)
        q = p.float()
        q[-1, -1] -= 2
        lp = p.double().log_softmax(dim=-1)
        lq = q.double().log_softmax(dim=-1)
        expected = (lp.exp() * (lp - lq)).sum(dim=-1).mean().item()
        self.assertAlmostEqual(teacher.full_vocab_kl(p, q), expected, places=7)
        self.assertGreater(expected, 0)
        with self.assertRaises(ValueError):
            teacher.full_vocab_kl(p, q[:, :-1])

    def test_lazy_records(self):
        with patch.dict(sys.modules, torch=unittest.mock.Mock()) as modules:
            records = teacher.read_records([Path("a"), Path("b")])
            modules["torch"].load.assert_not_called()
            next(records)
            modules["torch"].load.assert_called_once_with(Path("a"), map_location="cpu", weights_only=True)

    def test_teacher_signature_and_nll(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            for name in ("config.json", "model.safetensors.index.json", "valid.jsonl", "model.safetensors"):
                (base / name).write_text("{}")
            docs = [("doc", "text", [1, 2])]
            other = shutil.copytree(base, Path(tmp) / "other")

            def signature(folder, items=docs):
                return teacher.teacher_signature(folder, folder / "valid.jsonl", items, 10)

            sig = signature(base)
            self.assertEqual(signature(other), sig)
            self.assertNotEqual(signature(other, [("doc", "text", [2, 1])]), sig)
            for path in other.iterdir():
                path.write_text("changed")
                self.assertNotEqual(signature(other), sig)
                path.write_text("{}")
            marker = Path(tmp) / "cache" / sig
            marker.mkdir(parents=True)
            (marker / "ready.json").write_text(json.dumps(dict(signature=sig, docs=1, teacher_mean_nll=5)))
            with self.assertRaisesRegex(ValueError, "NLL"):
                teacher.prepare_teacher(base, base / "valid.jsonl", marker.parent, docs, 10, (0,))
        for nll in (.2, 4.):
            teacher.check_nll(nll)
        for nll in (.19, 4.01, float("nan")):
            with self.assertRaises(ValueError):
                teacher.check_nll(nll)


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        (self.base / "config.json").write_text('{"model_type":"demo","num_hidden_layers":1,"hidden_size":128}')
        (self.base / "tokenizer.json").write_text("{}")
        (self.base / "LICENSE").write_text("Apache License 2.0")
        write_aligned_safetensors_streaming(self.base / "model.safetensors", [
            TensorWriteSpec("model.layers.0.mlp.experts.gate_proj.weight", "F32", [16], bytes(64)),
            TensorWriteSpec("model.layers.0.linear_attn.out_proj.weight", "F32", [2, 64], bytes(512)),
            TensorWriteSpec("model.norm.weight", "F32", [32], bytes(128)),
            TensorWriteSpec("mtp.norm.weight", "F32", [32], bytes(128)),
        ])
        self.pin = base_manifest_sha256(self.base)
        self.wfp = layer_weight_content_fingerprint(self.base, 0)
        sources = []
        for bpw in (3, 4):
            src = self.root / f"src{bpw}"
            _mk_donor(src, rate_x2=bpw, base_msha=self.pin, model_fp=self.pin[:16], wfp=self.wfp)
            compute_source_stats(src)
            sources.append(src)
        self.index = self.root / "utq_index.json"
        build_utq_index(sources, out_path=self.index)
        self.corpus = self.root / "valid.jsonl"
        self.corpus.write_text('{"text":"sample"}\n')
        self.cfg = TuneConfig(self.base, self.corpus, 30000 / teacher.GIB, 1, index=self.index,
                              output=self.root / "result", template_dir=self.root / "templates",
                              report=self.root / "report.json", verify_winner=True)
        self.argv = ["index", "tune", "--index", str(self.index), "--base-dir", str(self.base),
                     "--xval", str(self.corpus), "--target-gib", str(self.cfg.target_gib),
                     "--hard-vram-cap-gib", "1", "--report", str(self.cfg.report), "-o", str(self.cfg.output),
                     "--template-dir", str(self.cfg.template_dir), "--verify-winner", "--json"]

    @contextlib.contextmanager
    def fake_teacher(self):
        def score(root, base, gpu, docs, records):
            verify_utq_dir(root, strict_utq=True, verify_hashes=True)
            return summarize({"a": .1, "b": .1}, {"a": "text", "b": "text"})

        with patch.object(teacher, "documents", return_value=[]), \
             patch.object(teacher, "prepare_teacher", return_value=([self.corpus], {})), \
             patch.object(teacher, "available_gib", return_value=120), \
             patch.object(teacher, "score_checkpoint", side_effect=score) as scorer:
            yield scorer

    def test_dry_run_cli_without_site_packages(self):
        (self.root / "carrier").mkdir()
        flags = ["--branches-dir", str(self.root), "--carriers", "carrier", "--include-bf16-dense",
                 "--include-bf16-embed-lm-head", "--min-bpw", "1.5", "--gpus", "0,1", "--dry-run"]
        before = sorted(self.root.rglob("*"))
        proc = subprocess.run([sys.executable, "-B", "-S", "-m", "utq", *self.argv, *flags],
                              cwd=Path(__file__).resolve().parents[1] / "python", text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(len(data["candidates"]), 3)
        self.assertIn("traffic", data["coordinates"])
        self.assertEqual(sorted(self.root.rglob("*")), before)

    def test_incomplete_stats_rejected_before_loading(self):
        doc = json.loads(self.index.read_text())
        doc.pop("index_sha256", None)
        del doc["source_stats"]
        self.index.write_text(json.dumps(doc))
        with patch.object(teacher, "documents") as load, self.assertRaisesRegex(ValueError, "statistics"):
            tune_index(self.cfg, scan=cmd_publish._scan)
        load.assert_not_called()
        self.assertFalse(self.cfg.template_dir.exists())

    def test_overlap_and_invalid_options(self):
        for kwargs in [dict(output=self.base / "winner"), dict(template_dir=self.root / "src3" / "tpl"),
                       dict(output=self.root), dict(teacher_cache=self.cfg.output / "cache"),
                       dict(report=self.index), dict(template_dir=self.cfg.output), dict(per_worker_gib=0),
                       dict(hard_vram_cap_gib=float("nan")), dict(workers=0), dict(gpus=(0, 0)),
                       dict(packaging_mode="overlay", ple_dir=self.base)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                tune_index(replace(self.cfg, dry_run=True, **kwargs))

    def test_complete_verified_and_reused(self):
        stream = io.StringIO()
        with self.fake_teacher(), patch.object(cmd_publish, "_scan", wraps=cmd_publish._scan) as scan, \
             contextlib.redirect_stdout(stream):
            code = cli.main(self.argv)
        self.assertEqual(code, 0, stream.getvalue())
        result = json.loads(stream.getvalue())
        self.assertEqual(result, json.loads(self.cfg.report.read_text()))
        self.assertTrue(result["canonical_winner"]["winner_verified"])
        self.assertEqual(result["winner"]["carrier"]["fixed_non_routed_bytes"], 640)
        self.assertTrue(any("header" in c.kwargs and c.kwargs["header"] for c in scan.call_args_list))
        out = self.cfg.output
        features = read_json(out, "config.json")["quantization_config"]["required_features"]
        self.assertIn("per_expert_bpw", features)
        self.assertNotIn("int8_gs64", features)
        clean = read_json(out, "utq_recipe.json")
        self.assertEqual(clean["base_manifest_sha256"], self.pin)
        self.assertNotEqual(read_json(out, "utq_config.json")["base_manifest_sha256"], self.pin)
        self.assertNotIn("local_dir", json.dumps(clean))
        self.assertEqual(sanitize_mix_recipe(out), clean)
        self.assertEqual(sanitize_mix_recipe(out), clean)
        with self.fake_teacher(), patch("utq.index._tune_pack.canonical_mix", side_effect=AssertionError):
            tune_index(replace(self.cfg, output=self.root / "again", verify_winner=False))
        self.assertEqual(len(list(self.cfg.template_dir.iterdir())), 1)

    def test_overlay_counts_unquantized_payload(self):
        with self.fake_teacher():
            result = tune_index(replace(self.cfg, packaging_mode="overlay"), scan=cmd_publish._scan)
        self.assertEqual(result["winner"]["carrier"]["fixed_non_routed_bytes"], 640)
        self.assertFalse((self.cfg.output / "config.json").exists())
        self.assertEqual(read_json(self.cfg.output, "utq_config.json")["base_manifest_sha256"], self.pin)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
    def test_int8_features(self):
        with self.fake_teacher():
            tune_index(replace(self.cfg, passthrough_quant="int8_gs64"), scan=cmd_publish._scan)
        features = read_json(self.cfg.output, "config.json")["quantization_config"]["required_features"]
        self.assertTrue({"int8_gs64", "per_expert_bpw"} <= set(features))
        self.assertEqual(measure_payload(self.cfg.output, self.base)[0], 128 + 128 + 4)

    def test_budget_rejected_without_scoring(self):
        with self.fake_teacher() as score, self.assertRaisesRegex(ValueError, "No feasible"):
            tune_index(replace(self.cfg, hard_vram_cap_gib=1 / teacher.GIB), scan=cmd_publish._scan)
        score.assert_not_called()
        self.assertFalse(self.cfg.output.exists())

    def test_hygiene_blocks_publication(self):
        with self.fake_teacher(), self.assertRaisesRegex(ValueError, "private"):
            tune_index(self.cfg, scan=unittest.mock.Mock(side_effect=ValueError("private")))
        self.assertFalse(self.cfg.output.exists())
        self.assertFalse(self.cfg.report.exists())

    def _write_dense(self, donor, base, name):
        donor.mkdir(exist_ok=True)
        write_aligned_safetensors_streaming(donor / "model-utq-L000.safetensors", [
            TensorWriteSpec(name + ".trellis", "U32", [1, 16, 16], bytes(1024)),
            TensorWriteSpec(name + ".scales", "F32", [32], bytes(128)),
            TensorWriteSpec(name + ".signs", "U32", [4], bytes(16)),
        ], dict(format="utq.v1", min_reader_version="1", mul_const="0x6B859E4D", bit_order="lsb_ring",
                scale_factor="128.0", bpw_x2="4", codebook_id="0", encoder_tag="enc_v1", scope="dense",
                layer_idx="0", model_fingerprint=base_manifest_sha256(base)[:16],
                weight_content_fp=layer_weight_content_fingerprint(base, 0), seed="0x55545131",
                required_features_json='["lsb_ring","packed_1bit_u32_signs"]'))

    def test_dense_and_exact_cap(self):
        donor = self.root / "dense"
        self._write_dense(donor, self.base, "model.layers.0.self_attn.q_proj")
        size = 1024 + 128 + 16 + 640 + 64
        cfg = replace(self.cfg, index=None, source=(donor,), hard_vram_cap_gib=size / teacher.GIB)
        with self.fake_teacher() as scorer, self.assertRaisesRegex(ValueError, "exceeds budget"):
            tune_index(replace(cfg, hard_vram_cap_gib=(size - 1) / teacher.GIB), scan=cmd_publish._scan)
        scorer.assert_not_called()
        with self.fake_teacher():
            report = tune_index(cfg, scan=cmd_publish._scan)
        self.assertEqual(report["winner"]["vram_gib"], cfg.hard_vram_cap_gib)

    def test_verified_hybrid_carrier_and_ple(self):
        base, ple, dense = _build_synthetic_qwen4_ple_fixture(self.root)
        self._write_dense(dense, base, "model.language_model.layers.0.self_attn.q_proj")
        pin = base_manifest_sha256(base)
        sources = []
        for bpw in (3, 4):
            src = self.root / f"hybrid{bpw}"
            _mk_donor(src, rate_x2=bpw, base_msha=pin, model_fp=pin[:16],
                      wfp=layer_weight_content_fingerprint(base, 0))
            compute_source_stats(src)
            sources.append(src)
        build_utq_index(sources, out_path=self.index)
        cfg = replace(self.cfg, base_dir=base, ple_dir=ple, dense_carrier=(dense,), target_gib=31000 / teacher.GIB)
        with self.fake_teacher():
            report = tune_index(cfg, scan=cmd_publish._scan)
        self.assertEqual(report["winner"]["carrier"]["fixed_non_routed_bytes"], 256 + 24 + 1024 + 128 + 16)
        self.assertEqual(read_json(cfg.output, "utq_recipe.json")["layers"]["0"]["mode"], "per_expert")
        self.assertTrue(read_json(cfg.output, "utq_config.json")["verbatim_passthrough_shards"])

    def test_ple_payload(self):
        from utq.pack import finalize_utq_dir

        base, ple, out = _build_synthetic_qwen4_ple_fixture(self.root)
        finalize_utq_dir(out, complete_from=base, ple_dir=ple)
        fixed, total = measure_payload(out, base)
        self.assertEqual(fixed, total)
        self.assertEqual(fixed, 256 + 24 + 2048 + 128 + 16)
        verify_winner(out, cmd_publish._scan)

    def test_cli_usage_errors_exit_2(self):
        base = ["index", "tune", "--index", str(self.index), "--base-dir", str(self.base),
                "--xval", str(self.corpus), "--target-gib", "1", "--hard-vram-cap-gib", "1"]
        cases = [
            [*base, "--output", str(self.root / "out1"), "--workers", "0"],
            [*base],
            ["index", "tune", "--index", str(self.index), "--base-dir", str(self.base),
             "--xval", str(self.corpus), "--target-gib", "-1", "--hard-vram-cap-gib", "1",
             "--output", str(self.root / "out2")],
        ]
        for argv in cases:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(argv), 2)

    def test_sync_features_matches_flat_tensors(self):
        out = self.root / "whole_layer_moe"
        out.mkdir()
        shard = "model-utq-L000.safetensors"
        write_aligned_safetensors_streaming(out / shard, [
            TensorWriteSpec("model.layers.0.mlp.experts.gate_proj.trellis", "U32", [1, 16, 16], bytes(1024)),
        ])
        manifest = {
            "packaging_mode": "complete",
            "required_features": ["lsb_ring", "per_expert_bpw"],
            "tensors": {"model.layers.0.mlp.experts.gate_proj": {"kind": "moe"}},
            "shard_sha256": {shard: "0" * 64},
            "passthrough_shards": [],
        }
        (out / "config.json").write_text(json.dumps({
            "quantization_config": {"required_features": ["lsb_ring", "per_expert_bpw"]},
        }))
        sync_features(out, manifest)
        self.assertNotIn("per_expert_bpw", read_json(out, "utq_config.json")["required_features"])
        self.assertNotIn("per_expert_bpw", read_json(out, "config.json")["quantization_config"]["required_features"])

        flat_out = self.root / "per_expert_moe"
        flat_out.mkdir()
        write_aligned_safetensors_streaming(flat_out / shard, [
            TensorWriteSpec("model.layers.0.mlp.experts.gate_proj.trellis_flat", "U32", [1, 16, 16], bytes(1024)),
        ])
        flat_manifest = {
            "packaging_mode": "complete",
            "required_features": ["lsb_ring"],
            "tensors": {"model.layers.0.mlp.experts.gate_proj": {"kind": "moe"}},
            "shard_sha256": {shard: "0" * 64},
            "passthrough_shards": [],
        }
        (flat_out / "config.json").write_text(json.dumps({
            "quantization_config": {"required_features": ["lsb_ring"]},
        }))
        sync_features(flat_out, flat_manifest)
        self.assertIn("per_expert_bpw", read_json(flat_out, "utq_config.json")["required_features"])
        self.assertIn("per_expert_bpw", read_json(flat_out, "config.json")["quantization_config"]["required_features"])
