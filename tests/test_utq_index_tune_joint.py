# SPDX-License-Identifier: Apache-2.0
"""Verify real template, solver and package bytes with a deterministic CPU scoring fixture."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_utq_fp8_ple import _build_synthetic_qwen4_ple_fixture
from test_utq_index_publish_security import _mk_donor, _mk_shard
import test_utq_index_tune as fixtures
from utq import cli
from utq._core.overlay import base_manifest_sha256
from utq._core.shard import layer_weight_content_fingerprint, tensor_weight_content_fingerprint
from utq.cli.cmd_publish import _scan
from utq.index import TuneConfig, build_utq_index, compute_source_stats, tune_index
from utq.index._tune_pack import CONFIG, measure_payload, measure_payload_breakdown, read_json
from utq.index._tune_search import summarize
from utq.pack import TensorWriteSpec, verify_utq_dir, write_aligned_safetensors_streaming

GIB = 1 << 30


class JointTuneTests(unittest.TestCase):
    fake_teacher = fixtures.AssemblyTests.fake_teacher

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = self.root / "valid.jsonl"
        self.corpus.write_text('{"text":"sample"}\n')
        self.base = self.root / "base"
        self.base.mkdir()
        (self.base / "config.json").write_text(json.dumps(dict(
            model_type="demo", num_hidden_layers=2, hidden_size=128, split_ngram_parts=2, tie_word_embeddings=False,
        )))
        (self.base / "tokenizer.json").write_text("{}")
        (self.base / "LICENSE").write_text("Apache License 2.0")
        self.dirs = self.root / "low", self.root / "high"
        prefixes = ["model.embed_tokens", "lm_head"]
        specs = [TensorWriteSpec(p + ".weight", "BF16", [64, 128], bytes(16384)) for p in prefixes]
        for i in range(2):
            for role in ("mlp.experts.gate_proj", "self_attn.q_proj"):
                specs.append(TensorWriteSpec(f"model.layers.{i}.{role}.weight", "BF16", [32, 128], bytes(8192)))
            ple = f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            specs.append(TensorWriteSpec(ple, "BF16", [8, 64], bytes(1024)))
        write_aligned_safetensors_streaming(self.base / "model.safetensors", specs)
        pin = base_manifest_sha256(self.base)
        sources = []
        for j, directory in enumerate(self.dirs):
            directory.mkdir()
            src = self.root / f"src{j}"
            _mk_donor(src, n_layers=2, rate_x2=3 + j, base_msha=pin, model_fp=pin[:16])
            for i in range(2):
                wfp = layer_weight_content_fingerprint(self.base, i)
                name = f"model-utq-L{i:03d}.safetensors"
                _mk_shard(src / name, layer_idx=i, rate_x2=3 + j, wfp=wfp, model_fp=pin[:16])
                self.write_projection(directory / name, f"model.layers.{i}.self_attn.q_proj", 4 + 2 * j, pin, wfp, i)
            compute_source_stats(src)
            sources.append(src)
            for role, prefix, r in zip(("embed", "lm_head"), prefixes, (4 + 2 * j, 6 - 2 * j)):
                fp = tensor_weight_content_fingerprint(self.base, prefix + ".weight")
                self.write_projection(directory / f"model-utq-{role}.safetensors", prefix, r, pin, fp)
        index = self.root / "index.json"
        build_utq_index(sources, out_path=index)
        self.cfg = TuneConfig(self.base, self.corpus, 1, 1, index=index, dense_carrier=self.dirs,
                              output=self.root / "winner", verify_winner=True)

    @staticmethod
    def write_projection(path, prefix, r, pin, wfp, layer=None):
        rows = 32 if layer is not None else 64
        meta = dict(format="utq.v1", min_reader_version="1", mul_const="0x6B859E4D", bit_order="lsb_ring",
                    scale_factor="128.0", bpw_x2=str(r), codebook_id="0" if r < 8 else "2",
                    encoder_tag="enc_v1", scope="dense",
                    model_fingerprint=pin[:16], weight_content_fp=wfp, seed="0x55545131",
                    required_features_json='["lsb_ring","packed_1bit_u32_signs"]')
        if r >= 13:
            meta["required_features_json"] = '["lsb_ring","packed_1bit_u32_signs","rate_high"]'
        if layer is not None:
            meta["layer_idx"] = str(layer)
        else:
            meta["kind_map_json"] = json.dumps({prefix: "embedding" if prefix.endswith("embed_tokens") else "dense"})
        write_aligned_safetensors_streaming(path, [
            TensorWriteSpec(prefix + ".trellis", "U32", [rows // 32, 16, 4 * r], bytes(rows * 8 * r)),
            TensorWriteSpec(prefix + ".scales", "F32", [rows], bytes(rows * 4)),
            TensorWriteSpec(prefix + ".signs", "U32", [4], bytes(16)),
        ], meta)

    def test_dry_run_lists_joint_variants_and_ple_mode(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = cli.main([
                "index", "tune", "--index", str(self.cfg.index), "--base-dir", str(self.base),
                "--xval", str(self.corpus), "--target-gib", "32", "--hard-vram-cap-gib", "32",
                "--dense-carrier", str(self.dirs[0]), "--dense-carrier", str(self.dirs[1]),
                "--include-decoupled-lm-head", "--ple-mode", "nf4_gs64", "--dry-run", "--json",
            ])
        self.assertEqual(code, 0)
        doc = json.loads(stdout.getvalue())
        self.assertEqual(doc["ple_mode"], "nf4_gs64")
        self.assertEqual(len(doc["candidates"]), 6)
        for row in doc["candidates"]:
            for key in ("gpu_gib", "vram_gib", "total_gib", "ple_gib"):
                self.assertIsNone(row[key])
        self.assertEqual(sum(bool(c.get("joint")) for c in doc["candidates"]), 2)
        self.assertFalse(self.cfg.output.exists())

    def test_dry_run_checks_ple_and_decoupled_head_headers(self):
        cfg = replace(self.cfg, dry_run=True)
        with self.assertRaisesRegex(ValueError, "F8_E4M3"):
            tune_index(replace(cfg, ple_mode="fp8"))
        donor = self.root / "empty"
        donor.mkdir()
        with self.assertRaisesRegex(ValueError, "PLE weights"):
            tune_index(replace(cfg, ple_mode="nf4_gs64", ple_dir=donor))
        # Use dense inputs so that changing the base does not invalidate an index pin.
        cfg = replace(cfg, index=None, dense_carrier=(), source=self.dirs[:1])
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            write_aligned_safetensors_streaming(
                self.base / "model.safetensors", [TensorWriteSpec(name, "F16", [64, 128], bytes(16384))],
            )
            with self.assertRaisesRegex(ValueError, "separate BF16 lm_head"):
                tune_index(replace(cfg, include_decoupled_lm_head=True))
            with self.assertRaisesRegex(ValueError, "PLE weights"):
                tune_index(replace(cfg, ple_mode="bf16"))

    def test_joint_splits_layers_and_selects_aux_independently(self):
        cap = 2 * (12288 + 1568) + 1168 + 1680 + 2 * 2320
        cfg = replace(self.cfg, min_bpw=2, hard_vram_cap_gib=cap / GIB)
        with self.fake_teacher() as scorer:
            def score(root, *args):
                verify_utq_dir(root, strict_utq=True, verify_hashes=True)
                tensors = read_json(root, CONFIG)["tensors"]
                mixed = len({tensors[f"model.layers.{i}.self_attn.q_proj"]["bpw_x2"] for i in range(2)}) == 2
                return summarize({"a": 0. if mixed else .1}, {"a": "text"})
            scorer.side_effect = score
            report = tune_index(cfg, scan=_scan)
        self.assertTrue(report["winner"]["carrier"]["joint"])
        self.assertEqual(len(set(report["winner"]["layer_dense_donor"].values())), 2)
        self.assertEqual(report["winner"]["embed_bpw_x2"], 4)
        self.assertEqual(report["winner"]["lm_head_bpw_x2"], 4)
        self.assertEqual(measure_payload(cfg.output, self.base)[1], cap)
        for row in (report["winner"], report["canonical_winner"]):
            self.assertEqual(row["total_gib"], row["gpu_gib"])
            self.assertEqual(row["ple_gib"], 0)

    def test_complete_high_precision_features_and_legacy_compatibility(self):
        head = self.dirs[1] / "model-utq-lm_head.safetensors"
        self.write_projection(head, "lm_head", 16, base_manifest_sha256(self.base),
                              tensor_weight_content_fingerprint(self.base, "lm_head.weight"))
        for i, directory in enumerate(self.dirs):
            cfg = replace(self.cfg, dense_carrier=(directory,), output=self.root / f"out{i}")
            with self.fake_teacher():
                tune_index(cfg, scan=_scan)
            for name in (CONFIG, "config.json"):
                path = cfg.output / name
                original = path.read_bytes()
                doc = read_json(cfg.output, name)
                features = doc.get("quantization_config", doc)["required_features"]
                self.assertEqual("rate_high" in features, bool(i))
                if i:
                    features.remove("rate_high")
                else:
                    features.append("rate_high")
                path.write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "rate_high"):
                    verify_utq_dir(cfg.output)
                path.write_bytes(original)

    def test_decoupled_head(self):
        cfg = replace(self.cfg, include_decoupled_lm_head=True, include_bf16_embed_lm_head=True)
        with self.fake_teacher() as scorer:
            def score(root, *args):
                verify_utq_dir(root, strict_utq=True, verify_hashes=True)
                tensors = read_json(root, CONFIG)["tensors"]
                split = "model.embed_tokens" in tensors and "lm_head" not in tensors
                return summarize({"a": 0. if split else .1}, {"a": "text"})
            scorer.side_effect = score
            result = tune_index(cfg, scan=_scan)
        self.assertTrue(result["winner"]["carrier"]["bf16_lm_head"])
        self.assertTrue((cfg.output / "model-utq-embed.safetensors").exists())
        self.assertIn("lm_head.weight", read_json(cfg.output, "model.safetensors.index.json")["weight_map"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NF4 requires NumPy")
    def test_nf4_ple_counts_packed_bytes_and_scales(self):
        cfg = replace(self.cfg, ple_mode="nf4_gs64", dense_carrier=self.dirs[:1])
        with self.fake_teacher():
            result = tune_index(cfg, scan=_scan)
        for name in (CONFIG, "config.json"):
            doc = read_json(cfg.output, name)
            self.assertIn("nf4_ple_gs64", doc.get("quantization_config", doc)["required_features"])
        gpu = measure_payload(cfg.output, self.base)[1]
        ple = 512 + 32
        for row in [*result["history"], result["winner"], result["canonical_winner"]]:
            self.assertEqual(row["vram_gib"], row["gpu_gib"])
            self.assertEqual(row["ple_gib"] * GIB, ple)
            self.assertEqual(row["total_gib"] * GIB, row["gpu_gib"] * GIB + ple)
        self.assertEqual(result["winner"]["gpu_gib"] * GIB, gpu)
        self.assertEqual(result["canonical_winner"]["gpu_gib"] * GIB, gpu)
        for target, cap in ((gpu + ple - 1, gpu), (gpu + ple, gpu - 1)):
            small = replace(cfg, output=self.root / "small", min_bpw=2,
                            target_gib=target / GIB, hard_vram_cap_gib=cap / GIB)
            with self.fake_teacher() as scorer, self.assertRaisesRegex(ValueError, "No feasible"):
                tune_index(small, scan=_scan)
            scorer.assert_not_called()
        with self.fake_teacher():
            cfg = replace(cfg, output=self.root / "bf16", ple_mode="bf16", min_bpw=2,
                          target_gib=(gpu + 2048) / GIB, hard_vram_cap_gib=gpu / GIB)
            result = tune_index(cfg, scan=_scan)
        self.assertEqual(result["canonical_winner"]["vram_gib"] * GIB, gpu)
        self.assertEqual(result["canonical_winner"]["total_gib"] * GIB, gpu + 2048)

    def test_independent_total_and_gpu_caps_in_one_search(self):
        # Simulate two staged outputs drifting from their templates, each exceeding just one cap.
        target, cap = 52048, 50000
        cfg = replace(self.cfg, ple_mode="bf16", target_gib=target / GIB, hard_vram_cap_gib=cap / GIB)
        overflows = iter([(target + 1, 2049), (target, 2047)])

        def measure(root, base, **kwargs):
            fixed, total, ple = measure_payload_breakdown(root, base, **kwargs)
            if "tensor_bytes" in kwargs:
                total, ple = next(overflows, (total, ple))
            return fixed, total, ple

        with self.fake_teacher(), patch("utq.index.tune.measure_payload_breakdown", side_effect=measure):
            report = tune_index(cfg, scan=_scan)
        first, second = report["history"][:2]
        self.assertFalse(first["ok"])
        self.assertIn("--target-gib", first["reason"])
        self.assertEqual(first["gpu_gib"] * GIB, cap)
        self.assertFalse(second["ok"])
        self.assertIn("--hard-vram-cap-gib", second["reason"])
        self.assertEqual(second["total_gib"] * GIB, target)
        for row in (report["winner"], report["canonical_winner"]):
            self.assertLessEqual(row["total_gib"] * GIB, target)
            self.assertLessEqual(row["gpu_gib"] * GIB, cap)
            self.assertEqual(row["ple_gib"] * GIB, 2048)

    def test_canonical_winner_rechecks_both_caps(self):
        cfg = replace(self.cfg, ple_mode="bf16", dense_carrier=self.dirs[:1],
                      target_gib=52048 / GIB, hard_vram_cap_gib=50000 / GIB)

        def measure(root, base, **kwargs):
            if root.name == "winner":
                return 0, total, ple
            return measure_payload_breakdown(root, base, **kwargs)

        for total, ple, flag in ((52049, 2049, "--target-gib"), (52048, 2047, "--hard-vram-cap-gib")):
            with self.fake_teacher(), patch("utq.index.tune.measure_payload_breakdown", side_effect=measure):
                with self.assertRaisesRegex(ValueError, f"Winner.*{flag}"):
                    tune_index(cfg, scan=_scan)
            self.assertFalse(cfg.output.exists())

    def test_fp8_ple_includes_shared_scale(self):
        from utq.pack import finalize_utq_dir

        base, ple, out = _build_synthetic_qwen4_ple_fixture(self.root)
        cfg = replace(self.cfg, index=None, dense_carrier=(), source=self.dirs[:1], base_dir=base,
                      ple_dir=ple, ple_mode="fp8", dry_run=True)
        self.assertTrue(tune_index(cfg)["ok"])
        finalize_utq_dir(out, complete_from=base, ple_dir=ple)
        placement = {}
        _, total, offloaded = measure_payload_breakdown(out, base, ple_mode="fp8", tensor_bytes=placement)
        self.assertEqual(offloaded, 514)
        self.assertEqual(total - offloaded, measure_payload(out, base)[1])
        self.assertFalse(any(".ngram_embedding." in key for key in placement))
        with self.assertRaisesRegex(ValueError, "BF16"):
            measure_payload(out, base, ple_mode="bf16")
