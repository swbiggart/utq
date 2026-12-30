# SPDX-License-Identifier: Apache-2.0
"""Offline model inspection, serving policy, conversion and teacher reconstruction tests."""
from __future__ import annotations

import contextlib
import io
import json
import math
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_fused_dense_convert import SHAPES
from test_target_coverage import headers, source
from utq import cli
from utq._cli_util import CliUsageError
from utq.allocate import plan_allocation
from utq.cli import cmd_bench, cmd_convert, cmd_serve, convert_preflight
from utq.cli.doctor_model import inspect_model_target
from utq.eval._identity import validate_eval_identity_compat
from utq.eval.scoring import _score_student_against_cache, build_evaluation_identity
from utq.eval.teacher_cache import (
    MAX_TEACHER_SELF_KL, _capture_teacher_track, _reconstruct_teacher_logits,
    extract_logit_postproc, validate_teacher_cache_manifest,
)

GIB = 1 << 30
CUDA = {"platform": "cuda", "vram_gib": 16, "host_ram_gib": 8, "warnings": []}
MACOS = {"platform": "macos", "ram_gib": 64, "chip": "Apple M4 Max", "warnings": []}


def command(*args, code=0):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main([str(a) for a in args])
    if rc != code:
        raise AssertionError(f"{args}: exit {rc}, expected {code}\n{out.getvalue()}\n{err.getvalue()}")
    if "--json" in args:
        return json.loads(out.getvalue())
    return out.getvalue() + err.getvalue()


class TeacherTransforms(unittest.TestCase):
    def test_config_shapes_priority_and_bounds(self):
        self.assertEqual(extract_logit_postproc({"text_config": {"logit_scale": 2}, "logit_scale": 3}),
                         {"scale": 2, "softcap": None})
        self.assertEqual(extract_logit_postproc(SimpleNamespace(text_config=SimpleNamespace(
            output_multiplier=0.25, logit_scale=2, logits_scaling=8, final_logit_softcapping=10))),
            {"scale": 0.25, "softcap": 10})
        self.assertEqual(extract_logit_postproc({"logits_scaling": 4}), {"scale": 0.25, "softcap": None})
        self.assertEqual(extract_logit_postproc({"final_logit_softcapping": 1}), {"scale": None, "softcap": 1})
        for raw in (None, {}, {"logit_scale": 1}, {"output_multiplier": math.inf}, {"logits_scaling": 0},
                    {"logits_scaling": -1}, {"final_logit_softcapping": -1}, {"logit_scale": "NaN"},
                    {"logits_scaling": 1}, {"final_logit_softcapping": math.inf}, {"logit_scale": -2.0},
                    {"output_multiplier": 0.0},
                    {"model_type": "cohere2_vision", "text_config": {"logit_scale": 0.0625}},
                    {"model_type": "minicpm3", "logits_scaling": 2.0}):
            self.assertIsNone(extract_logit_postproc(raw))
        self.assertEqual(extract_logit_postproc({"model_type": "hyperclovax", "logits_scaling": 2.0}),
                         {"scale": 2.0, "softcap": None})
        self.assertEqual(extract_logit_postproc({"model_type": "falcon_h1", "lm_head_multiplier": 0.5}),
                         {"scale": 0.5, "softcap": None})
        self.assertEqual(extract_logit_postproc({"model_type": "recurrent_gemma", "logits_soft_cap": 30.0}),
                         {"scale": None, "softcap": 30.0})

        with patch.dict(sys.modules, {"torch": Mock(), "safetensors.torch": Mock()}):
            for bad_pp in (["bad"], {"scale": -1.0}, {"scale": float("nan")}, {"softcap": 0.0}, {"scale": True}):
                with tempfile.TemporaryDirectory() as tmp:
                    cache = Path(tmp)
                    (cache / "teacher_cache_manifest.json").write_text(
                        json.dumps({"lm_head": {"logit_postproc": bad_pp, "exported_file": "lm.safetensors"}})
                    )
                    with self.assertRaisesRegex(ValueError, "logit_postproc"):
                        _score_student_against_cache(
                            forward_logits_fn=lambda ids: None,
                            teacher_cache_dir=cache,
                            device="cpu",
                            confident_threshold=0.9,
                            n_bootstrap=0,
                            seed=0,
                        )

    def test_self_kl_floor_rejected_on_cache_reuse(self):
        for bad_kl in (MAX_TEACHER_SELF_KL + 0.005, -5.0, float("nan"), float("inf")):
            manifest = {
                "schema": "utq.teacher_cache.v1", "track": "panel", "max_len": 4096,
                "enable_thinking": None, "max_docs": None, "fp32_lm_head": True,
                "zero_swap_self_kl_floor": {"mean_kl": bad_kl},
            }
            with self.assertRaisesRegex(ValueError, "zero_swap_self_kl_floor"):
                validate_teacher_cache_manifest(manifest, expected_track="panel")

    def test_gemma3_vision_omits_final_logit_softcapping(self):
        self.assertIsNone(extract_logit_postproc({
            "model_type": "gemma3",
            "text_config": {"final_logit_softcapping": 30.0},
        }))
        self.assertEqual(extract_logit_postproc({
            "model_type": "gemma3_text",
            "final_logit_softcapping": 30.0,
        }), {"scale": None, "softcap": 30.0})

    def test_fp32_chunked_bias_then_scale_then_cap(self):
        try:
            import torch
        except ImportError as exc:
            self.skipTest(str(exc))
        h = torch.arange(15, dtype=torch.float64).reshape(5, 3) - 5
        w = torch.tensor([[1, -2, 3], [2, 1, -1]], dtype=torch.bfloat16)
        b = torch.tensor([0.5, -0.25], dtype=torch.float64)
        z = h.float() @ w.float().T + b.float()
        for cfg, expected in (
            ({}, z), ({"logit_scale": 0.5}, z * 0.5), ({"logits_scaling": 4}, z * 0.25),
            ({"final_logit_softcapping": 4}, torch.tanh(z / 4) * 4),
            ({"output_multiplier": 2.5, "final_logit_softcapping": 3}, torch.tanh(z * 2.5 / 3) * 3),
        ):
            actual = _reconstruct_teacher_logits(h, w, b, device="cpu", chunk_tokens=2,
                                                 logit_postproc=extract_logit_postproc(cfg))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_capture_and_score_same_teacher(self):
        try:
            import torch
            import safetensors.torch  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))

        class Teacher(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = {"output_multiplier": 3, "final_logit_softcapping": 2}
                self.lm_head = torch.nn.Linear(4, 8)
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.arange(32).view(8, 4) / 8 - 2)
                    self.lm_head.bias.fill_(0.25)

            def forward(self, input_ids, use_cache=False):
                h = torch.nn.functional.one_hot(input_ids, 4).float()
                return SimpleNamespace(logits=torch.tanh(self.lm_head(h) * 3 / 2) * 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            panel = root / "panel.jsonl"
            panel.write_text("{}")
            model = Teacher()
            doc = dict(doc_id="test", domain="math", input_ids=[1, 2, 3, 0], scored_positions=[0, 1, 2], bos_count=0)
            settings = dict(device="cpu", confident_threshold=0.9, n_bootstrap=2, seed=7)
            manifest = _capture_teacher_track(teacher_model=model, seqs=[doc], track_name="panel",
                                              panel_path=panel, cache_dir=root, **settings)
            self.assertEqual(manifest["lm_head"]["logit_postproc"], {"scale": 3, "softcap": 2})
            self.assertAlmostEqual(manifest["zero_swap_self_kl_floor"]["mean_kl"], 0, places=12)
            track = _score_student_against_cache(forward_logits_fn=lambda ids: model(torch.tensor([ids])).logits,
                                                 teacher_cache_dir=root, **settings)
            self.assertAlmostEqual(track["summary"]["mean_kl"], 0, places=12)
            self.assertEqual(track["by_domain"]["math"]["top1_pct"], 100)

    def test_identity_legacy_hash_and_per_track_comparison(self):
        tracks = {k: {"panel_sha256": "a" * 64} for k in ("panel", "wikitext2")}

        def report(transform=None, explicit=False):
            head = {"weight_fp32_sha256": "f" * 64}
            changed = dict(head)
            if explicit or transform:
                changed["logit_postproc"] = transform
            identity = build_evaluation_identity(
                active_ple_dtype="none", teacher="source", teacher_revision=None, track_reports=tracks,
                cached_manifests={"panel": {"lm_head": changed}, "wikitext2": {"lm_head": head}},
                utq_config_sha256=None, cuda_runtime_sha256=None, engine_kind="cpu",
                fp32_lm_head=True, enable_thinking=None, add_bos=None,
            )
            return {"evaluation_identity": identity}

        old = report()
        self.assertNotIn("teacher_logit_postproc", old["evaluation_identity"])
        self.assertEqual(old, report(explicit=True))
        new = report({"scale": 2, "softcap": 3})
        self.assertEqual(new["evaluation_identity"]["teacher_logit_postproc"], {"panel": {"scale": 2, "softcap": 3}})
        validate_eval_identity_compat(new, new, ["panel"], tracks, tracks)
        validate_eval_identity_compat(new, old, ["wikitext2"], tracks, tracks)
        for other in (old, report({"scale": 3, "softcap": 3}), report({"scale": 2, "softcap": None})):
            with self.assertRaisesRegex(ValueError, "teacher_logit_postproc"):
                validate_eval_identity_compat(new, other, ["panel"], tracks, tracks)


class LocalCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model name"
        self.model.mkdir()
        self.out = self.root / "out"

    def save(self, name, value):
        (self.model / name).write_text(json.dumps(value))


class ModelAdvice(LocalCase):
    def serve(self, *flags, code=0):
        with patch.object(cmd_serve, "detect_hardware", return_value=CUDA):
            return command("serve", self.model, "--backend", "vllm", "--dry-run", "--json", *flags, code=code)

    def doctor(self):
        return command("doctor", self.model, "--vram-gib", "16", "--ram-gib", "8", "--json")

    def test_local_families_and_serving(self):
        self.save("utq_config.json", {})
        for family, cfg in (
            ("split_dense", {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
            ("fused_dense", {"model_type": "phi3"}),
            ("moe_3matrix", {"model_type": "mixtral", "num_local_experts": 8}),
            ("mla_moe", {"model_type": "deepseek_v3", "kv_lora_rank": 512, "n_routed_experts": 32}),
            ("hybrid_gdn_ple", {"model_type": "qwen4_moe", "vision_config": {},
                                "text_config": {"ple_layer_ids": [1], "mtp_num_hidden_layers": 1}}),
            ("generic", {"model_type": "unknown"}),
        ):
            with self.subTest(family=family):
                self.save("config.json", cfg)
                doc, launch = self.doctor(), self.serve()
                profile = doc["model_profile"]
                self.assertEqual(profile["family"], family)
                self.assertEqual(launch["model_profile"], profile)
                self.assertTrue(profile["is_utq"])
                rec = doc["recommendation"]
                self.assertNotIn("convert_command", rec)
                self.assertIn(str(self.model), shlex.split(rec["serve_command"]))
                self.assertEqual(set(rec["runtime_compatibility"]), {"vllm", "utq_hf", "mlx", "omlx", "tensorfold"})
                hybrid = family == "hybrid_gdn_ple"
                self.assertEqual("--language-model-only" in launch["command"], hybrid)
                self.assertEqual("--enforce-eager" in launch["command"], hybrid)
                self.assertEqual("UTQ_VLLM_PLE_MMAP" in launch["env_overrides"], hybrid)
                if hybrid:
                    self.assertIn("--speculative-config", self.serve("--mtp")["command"])
                    self.assertNotIn("--language-model-only", self.serve("--no-lm-only")["command"])
                else:
                    self.assertNotRegex(json.dumps(doc), "Qwen4|PLE|GDN")
                    self.assertIn("qwen4_mtp", self.serve("--mtp", code=2)["error"])
                    self.assertNotIn("--enforce-eager", self.serve("--ple-mmap", "on")["command"])

    def test_vision_ple_and_draft_are_independent(self):
        self.save("config.json", {"model_type": "llava", "vision_config": {}, "num_nextn_predict_layers": 1})
        self.assertIn("--language-model-only", self.serve()["command"])
        self.assertNotIn("--enforce-eager", self.serve()["command"])
        self.assertIn("--speculative-config", self.serve("--mtp", code=2)["error"])
        self.save("config.json", {"model_type": "qwen4_moe_text", "ple_layer_ids": [0]})
        self.assertIn("--enforce-eager", self.serve()["command"])
        self.assertNotIn("--language-model-only", self.serve()["command"])
        self.assertIn("qwen4_mtp", self.serve("--mtp", code=2)["error"])
        self.assertNotIn("--enforce-eager", self.serve("--ple-mmap", "off")["command"])

    def test_language_only_export_and_manifest_features(self):
        self.save("config.json", {"model_type": "qwen4", "language_model_only": True, "vision_config": {}})
        self.save("utq_config.json", {"ple_embedding_dtype": "nf4_gs64", "nf4_mtp_gs64_tensors": ["mtp.fc.weight"]})
        plan = self.serve("--mtp")
        self.assertFalse(plan["model_profile"]["has_vision"])
        self.assertNotIn("--language-model-only", plan["command"])
        self.assertIn("--enforce-eager", plan["command"])
        self.assertIn("--speculative-config", plan["command"])

    def test_expert_matrix_count_from_manifest(self):
        for count in (2, 3):
            keys = {f"layers.0.experts.w{i}": {} for i in range(1, count + 1)}
            self.save("utq_config.json", {"tensors": keys})
            self.assertEqual(self.doctor()["model_profile"]["is_2matrix_moe"], count == 2)

    def test_consolidated_two_matrix(self):
        self.save("params.json", {"hybrid_layer_pattern": "EM", "moe": {"num_experts": 8}, "gdp": {}})
        self.save("consolidated.safetensors.index.json",
                  {"weight_map": {"layers.0.experts.0.w1.weight": "consolidated.safetensors"},
                   "metadata": {"total_size": 2 * GIB}})
        doc = self.doctor()
        self.assertEqual(doc["model_profile"]["family"], "nemochonk_2matrix")
        self.assertEqual(doc["model_profile"]["total_gib"], 2)
        self.assertIsNone(doc["recommendation"]["serve_command"])
        self.assertIsNone(doc["recommendation"]["raw_command"])
        rendered = command("doctor", self.model)
        self.assertNotIn("utq.hf.load", rendered)
        compat = doc["recommendation"]["runtime_compatibility"]
        self.assertIn("--scope dense", compat["utq_hf"])
        self.assertIn("TensorFold", compat["tensorfold"])
        self.assertIn("Unsupported", compat["vllm"])
        self.assertIn("Unsupported", compat["mlx"])
        self.assertIn("Unsupported", compat["omlx"])
        for hw in (CUDA, MACOS):
            with patch.object(cmd_serve, "detect_hardware", return_value=hw):
                for backend in ("auto", "vllm", "mlx", "omlx"):
                    for target in (self.model, "org/NemoChonk-Nano-95B"):
                        err = command("serve", target, "--backend", backend, "--dry-run", "--json", code=2)
                        self.assertIn("TensorFold", err["error"])
                        self.assertIn("--scope dense", err["error"])

    def test_doctor_empty_unindexed_precedence_and_params_vision(self):
        self.assertIn("empty", command("doctor", "", "--json", code=2)["error"])
        self.save("config.json", {"model_type": "llama"})
        source(self.model / "model.safetensors", {"a.weight": ("BF16", [16, 16])})
        source(self.model / "consolidated.safetensors", {"a.weight": ("BF16", [16, 16])})
        doc = self.doctor()
        self.assertEqual(doc["model_profile"]["total_bytes"], 512)
        self.save("params.json", {"hybrid_layer_pattern": "EM", "moe": {"num_experts": 8}, "gdp": {},
                                  "vision_encoder": {"hidden_size": 64}})
        self.assertTrue(self.doctor()["model_profile"]["has_vision"])

    def test_mixed_headers_exact_sizes_and_fit(self):
        self.save("config.json", {"model_type": "llama", "torch_dtype": "bfloat16"})
        weights = {"model.layers.0.self_attn.q_proj.weight": ("BF16", [1024, 1024]),
                   "model.visual.encoder.weight": ("BF16", [512, 1024]),
                   "model.layers.0.ple_embedding.ngram_embedding.weight": ("BF16", [128, 1024]),
                   "model.layers.0.engram.embed.weight": ("BF16", [256, 1024]),
                   "mtp.proj.weight": ("BF16", [4, 8])}
        source(self.model / "mixed.safetensors", weights)
        self.save("model.safetensors.index.json", {"weight_map": dict.fromkeys(weights, "mixed.safetensors")})
        doc = self.doctor()
        profile = doc["model_profile"]
        self.assertEqual(profile["vision_bytes"], 1 << 20)
        self.assertEqual(profile["ple_bytes"], 1 << 18)
        self.assertEqual(profile["engram_bytes"], 1 << 19)
        self.assertTrue(profile["has_mtp"])
        self.assertEqual(profile["active_gpu_bytes"], (3 << 20) + 64)
        for rate in ("3.0", "4.0"):
            self.assertEqual(profile["estimated_utq_gib"][rate], profile["total_gib"] * float(rate) / 16)
        rec = doc["recommendation"]
        self.assertAlmostEqual(rec["est_kv_gib"], 16 - 1.3 - ((2 << 20) + 64) / GIB)
        self.assertEqual(shlex.split(rec["convert_command"])[2], str(self.model))
        self.assertIn("engram_host_ram", rec)
        mac = command("doctor", self.model, "--mac-ram-gib", "32", "--json")["recommendation"]
        self.assertAlmostEqual(mac["est_kv_gib"], 24 - profile["active_gpu_gib"])
        self.assertIn("utq mlx serve", mac["raw_command"])

    def test_hub_metadata_only_and_failure(self):
        self.save("config.json", {"model_type": "phi3"})
        self.save("model.safetensors.index.json", {"weight_map": {"a.weight": "one.safetensors"}})
        requested = []

        def fetch(repo_id, filename):
            requested.append(filename)
            path = self.model / filename
            if path.exists():
                return str(path)
            raise FileNotFoundError(filename)

        hub = Mock()
        hub.hf_hub_download.side_effect = fetch
        shard = SimpleNamespace(rfilename="one.safetensors", size=GIB)
        hub.HfApi.return_value.model_info.return_value.siblings = [shard]
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            profile = inspect_model_target("org/checkpoint")
            self.assertEqual(profile["total_gib"], 1)
            self.assertEqual(profile["family"], "fused_dense")
            self.assertCountEqual(requested, ["config.json", "model.safetensors.index.json", "utq_config.json",
                                              "params.json"])
            hub.hf_hub_download.side_effect = OSError("offline")
            with self.assertRaisesRegex(CliUsageError, "metadata"):
                inspect_model_target("org/missing")

    def test_no_model_legacy_and_generic_readiness(self):
        doc = command("doctor", "--vram-gib", "24", "--ram-gib", "16", "--json")
        self.assertEqual(len(doc["recommendation"]["slots"]), 6)
        self.assertEqual(len(doc["multi_family_examples"]), 4)
        runtimes = {"vllm", "transformers", "utq.hf", "mlx-lm", "mlx-vlm", "omlx"}
        self.assertTrue(runtimes <= doc["runtime_readiness"].keys())

    def test_stream_without_usage(self):
        event = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'
        with patch.object(cmd_bench, "_open_safe", return_value=io.BytesIO(event)), patch.object(
            cmd_bench.time, "perf_counter", side_effect=[0, 0.125, 1]
        ):
            result = cmd_bench._run_stream_once("http://localhost", "/v1/chat/completions", {}, api_key=None, timeout=5)
        self.assertEqual(result["preview"], "hello")
        self.assertEqual(result["ttft_ms"], 125)
        for field in ("prompt_tokens", "completion_tokens", "prompt_tok_s", "decode_tok_s"):
            self.assertIsNone(result[field])


class Conversion(LocalCase):
    def setUp(self):
        super().setUp()
        self.save("config.json", {"model_type": "phi3", "num_hidden_layers": 1})
        source(self.model / "model.safetensors", headers(SHAPES))
        self.panel = self.root / "panel.jsonl"
        self.panel.write_text('{"text":"test"}\n')
        self.args = ["convert", self.model, "-o", self.out, "-b", "4"]

    def test_resource_preview_and_disk_stop(self):
        with patch.object(convert_preflight, "_host_ram_gib", return_value=0.00001):
            info = command(*self.args, "--device", "metal", "--dry-run", "--json")["preflight"]
        self.assertAlmostEqual(info["source_gib"], (self.model / "model.safetensors").stat().st_size / GIB)
        self.assertEqual(info["est_output_gib"], info["source_gib"] / 4)
        self.assertGreater(info["temp_hessian_gib"], 0)
        self.assertIn("Host RAM", str(info["warnings"]))
        self.assertIn("Preflight", command(*self.args, "--dry-run"))
        self.assertFalse(self.out.exists())
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            self.assertTrue(command(*self.args, "--dry-run", "--json")["preflight"]["warnings"])
            self.assertIn("disk space", command(*self.args, "--json", code=2)["error"])
        self.assertFalse(self.out.exists())

    def test_nested_index_and_disk_margin(self):
        weights = self.model / "weights"
        weights.mkdir()
        shard = weights / "layer.safetensors"
        (self.model / "model.safetensors").rename(shard)
        (self.model / "unrelated.safetensors").write_bytes(b"ignored")
        self.save("model.safetensors.index.json",
                  {"weight_map": dict.fromkeys(headers(SHAPES), "weights/layer.safetensors")})
        size = shard.stat().st_size
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=size // 4)):
            info = command(*self.args, "--dry-run", "--json")["preflight"]
            self.assertEqual(info["source_gib"], size / GIB)
            self.assertIn("disk space", command(*self.args, "--json", code=2)["error"])

    def test_plan_size_and_exclusion_replay(self):
        excluded = ["self_attn.qkv_proj"]
        plan = plan_allocation(self.model, target_bpw=4, scope="dense", exclude_proj=excluded)
        plan.update(plan_format="utq.plan.v2", convert_params={"exclude_proj": excluded})
        path = self.root / "plan.json"
        path.write_text(json.dumps(plan))
        argv = [*self.args[:-2], "--plan", path, "--dry-run", "--json"]
        preview = command(*argv)
        self.assertIn("exclude_proj", preview["replayed_from_plan"])
        self.assertEqual(preview["preflight"]["est_output_gib"], plan["checkpoint_gib"])
        self.assertIn("override", command(*argv, "--exclude-proj", "mlp.gate_up_proj", code=2)["error"])
        self.assertTrue(command(*argv, "--exclude-proj", excluded[0])["ok"])
        v1_plan = plan_allocation(self.model, target_bpw=4, scope="dense", exclude_proj=excluded)
        v1_path = self.root / "plan_v1.json"
        v1_path.write_text(json.dumps(v1_plan))
        self.assertTrue(command(*self.args[:-2], "--plan", v1_path, "--exclude-proj", excluded[0],
                                "--dry-run", "--json")["ok"])

    def test_smart_preflight_resume_pool_overlay_layers_and_pv(self):
        self.out.mkdir()
        source(self.out / "model-utq-L000.safetensors", {"weights": ("BF16", [1024, 512])})
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            info = command(*self.args, "--dry-run", "--json")["preflight"]
            self.assertGreater(info["existing_output_gib"], 0)
            self.assertEqual(info["remaining_output_gib"], 0.0)
            self.assertIsNone(info["disk_error"])
            self.assertTrue(command(*self.args, "--packaging-mode", "overlay", "--dry-run", "--json")["ok"])
            self.assertTrue(command(*self.args, "--layers", "0", "--dry-run", "--json")["ok"])
            self.assertTrue(command(*self.args, "--ple-quant", "nf4_gs64", "--dry-run", "--json")["ok"])
        pool = self.root / "pool"
        pool.mkdir()
        (pool / "cached.safetensors").write_bytes(b"\0" * 1024 * 1024)
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            pinfo = command(*self.args, "--shard-pool", pool, "--dry-run", "--json")["preflight"]
            self.assertTrue(pinfo["hard_check_reliable"])
            self.assertEqual(pinfo["pool_reusable_gib"], 0.0)
            self.assertIsNone(pinfo["disk_error"])
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            pv_info = convert_preflight.compute_convert_preflight(
                {"model_dir": self.model, "bpw_spec": "4", "pkg_mode": "complete",
                 "resume": False, "pv_corpus": self.panel},
                self.out,
            )
            self.assertIn("PV-Tuning", str(pv_info["warnings"]))

    def test_preflight_advisory_flags_and_layers_passthrough(self):
        cases = (
            ["-b", "6", "--embed-bpw", "3", "--lm-head-bpw", "3"],
            ["-b", "4", "--exclude-prefix", "vision_tower"],
            ["-b", "4", "--dense-bpw", "3"],
        )
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            for flags in cases:
                with self.subTest(flags=flags):
                    info = command("convert", self.model, "-o", self.out, *flags, "--dry-run", "--json")["preflight"]
                    self.assertFalse(info["hard_check_reliable"])
                    self.assertIsNone(info["disk_error"])
                    self.assertIn("advisory only", str(info["warnings"]))
        # Complete conversion with --layers 0 on a 2-layer model counts unselected layer passthrough.
        self.save("config.json", {"model_type": "phi3", "num_hidden_layers": 2})
        two_info = command(*self.args, "--layers", "0", "--dry-run", "--json")["preflight"]
        self.assertGreater(two_info["est_output_gib"], two_info["source_gib"] * 0.5)
        self.assertFalse(two_info["hard_check_reliable"])

    def test_eval_flag_and_path_validation(self):
        for flags in (["--eval"], ["--eval-max-docs", "2"], ["--eval-panel", self.panel],
                      ["--eval", "--eval-teacher-cache", self.root / "missing"],
                      ["--eval", "--packaging-mode", "overlay", "--eval-panel", self.panel],
                      ["--eval", "--eval-wikitext", self.panel, "--eval-output-json", self.out / "report.json"],
                      ["--eval", "--eval-panel", self.panel, "--eval-output-json", self.root / "out.pre-pv" / "r.json",
                       "--pv-tune", "--pv-corpus", self.panel],
                      ["--eval", "--eval-panel", self.panel, "--eval-output-json",
                       self.root / "out.pv-rejected" / "r.json", "--pv-tune", "--pv-corpus", self.panel],
                      ["--eval", "--eval-panel", self.panel, "--eval-teacher-cache", self.out / "cache"],
                      ["--eval", "--eval-panel", self.panel, "--eval-max-docs", "0"]):
            with self.subTest(flags=flags):
                self.assertIn("--eval", command(*self.args, *flags, "--dry-run", "--json", code=2)["error"])
        cache = self.root / "cache"
        cache.mkdir()
        (cache / "teacher_cache_manifest.json").write_text("{}")
        bad = command(*self.args, "--eval", "--eval-teacher-cache", cache, "--dry-run", "--json", code=2)
        self.assertIn("teacher cache", bad["error"].lower())
        (cache / "teacher_cache_manifest.json").write_text("[]")
        bad_list = command(*self.args, "--eval", "--eval-panel", self.panel, "--eval-teacher-cache", cache,
                           "--dry-run", "--json", code=2)
        self.assertIn("JSON object", bad_list["error"])

        valid_manifest = {
            "schema": "utq.teacher_cache.v1", "track": "panel", "max_len": 4096,
            "enable_thinking": None, "max_docs": None, "fp32_lm_head": True,
            "teacher": str(self.model), "teacher_revision": None,
            "zero_swap_self_kl_floor": {"mean_kl": 0.0001},
        }
        (cache / "teacher_cache_manifest.json").write_text(json.dumps(valid_manifest))
        self.assertTrue(command(*self.args, "--eval", "--eval-teacher-cache", cache, "--dry-run", "--json")["eval"])
        self.assertFalse(self.out.exists())

        # Wrong max_len (128 != harness default 4096) must be rejected up front.
        bad_len = dict(valid_manifest, max_len=128)
        (cache / "teacher_cache_manifest.json").write_text(json.dumps(bad_len))
        err = command(*self.args, "--eval", "--eval-teacher-cache", cache, "--dry-run", "--json", code=2)
        self.assertIn("max_len", err["error"])

        # Wrong root track must be rejected when requesting panel.
        wrong_track = dict(valid_manifest, track="wikitext2", wikitext_n_ctx=512, add_bos=None)
        (cache / "teacher_cache_manifest.json").write_text(json.dumps(wrong_track))
        err = command(*self.args, "--eval", "--eval-panel", self.panel, "--eval-teacher-cache", cache,
                      "--dry-run", "--json", code=2)
        self.assertIn("track", err["error"].lower())

        # Valid requested panel subdir beside stale root manifest AND bad unrequested wikitext2 subdir must pass.
        from utq.eval.footprint import sha256_file
        pdir = cache / "panel"
        pdir.mkdir()
        p_ok = dict(valid_manifest, panel_sha256=sha256_file(self.panel))
        (pdir / "teacher_cache_manifest.json").write_text(json.dumps(p_ok))
        wdir = cache / "wikitext2"
        wdir.mkdir()
        (wdir / "teacher_cache_manifest.json").write_text(json.dumps({
            "schema": "utq.teacher_cache.v1", "track": "wikitext2", "wikitext_n_ctx": 512,
            "add_bos": None, "max_docs": 999, "fp32_lm_head": True, "teacher": "other",
            "teacher_revision": None,
        }))
        self.assertTrue(command(*self.args, "--eval", "--eval-panel", self.panel,
                                "--eval-teacher-cache", cache, "--dry-run", "--json")["eval"])

    def test_preflight_advisory_cases_and_no_resume_pool(self):
        # 1a. Same-mount PLE shard must stay advisory even with tiny free space.
        ple_dir = self.root / "ple_model"
        ple_dir.mkdir()
        (ple_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "num_hidden_layers": 1}))
        ple_w = dict(headers(SHAPES))
        ple_w["model.layers.0.ple_embedding.ngram_embedding.weight"] = ("BF16", [64, 64])
        source(ple_dir / "model.safetensors", ple_w)
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            info = convert_preflight.compute_convert_preflight(
                {"model_dir": ple_dir, "bpw_spec": "4", "pkg_mode": "complete", "resume": True},
                self.out,
            )
            self.assertFalse(info["hard_check_reliable"])
            self.assertIsNone(info["disk_error"])

        # 1b. External --ple-dir on the output mount must also stay advisory.
        ext_ple = self.root / "ext_ple"
        ext_ple.mkdir()
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            info = convert_preflight.compute_convert_preflight(
                {"model_dir": self.model, "bpw_spec": "4", "pkg_mode": "complete",
                 "resume": True, "ple_dir": ext_ple},
                self.out,
            )
            self.assertFalse(info["hard_check_reliable"])
            self.assertIsNone(info["disk_error"])

        # 2. Layer map 0-1:6,2-39:2 on 40-layer model uses weighted estimate (2.2 bpw) and stays advisory.
        lm_dir = self.root / "lm_model"
        lm_dir.mkdir()
        (lm_dir / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 40}))
        source(lm_dir / "model.safetensors", headers(SHAPES))
        lm_src = (lm_dir / "model.safetensors").stat().st_size / GIB
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            info = convert_preflight.compute_convert_preflight(
                {"model_dir": lm_dir, "bpw_spec": "0-1:6,2-39:2", "pkg_mode": "complete", "resume": True},
                self.out,
            )
            self.assertAlmostEqual(info["est_output_gib"], lm_src * 2.2 / 16.0, places=6)
            self.assertFalse(info["hard_check_reliable"])
            self.assertIsNone(info["disk_error"])

        # 3. FP32 source divides by 32 (not 16) and stays advisory.
        fp32_dir = self.root / "fp32_model"
        fp32_dir.mkdir()
        (fp32_dir / "config.json").write_text(json.dumps({"model_type": "phi3", "num_hidden_layers": 1}))
        fp32_w = {k: ("F32", sh) for k, (_, sh) in headers(SHAPES).items()}
        source(fp32_dir / "model.safetensors", fp32_w)
        fp32_src = (fp32_dir / "model.safetensors").stat().st_size / GIB
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            info = convert_preflight.compute_convert_preflight(
                {"model_dir": fp32_dir, "bpw_spec": "4", "pkg_mode": "complete", "resume": True},
                self.out,
            )
            self.assertAlmostEqual(info["est_output_gib"], fp32_src * 4.0 / 32.0, places=6)
            self.assertFalse(info["hard_check_reliable"])
            self.assertIsNone(info["disk_error"])

        # 4. --no-resume over existing output stays advisory and does NOT subtract shard pool bytes.
        self.out.mkdir(exist_ok=True)
        (self.out / "model-utq-L000.safetensors").write_bytes(b"\0" * 1024 * 1024)
        pool = self.root / "pool_nr"
        pool.mkdir()
        (pool / "cached.safetensors").write_bytes(b"\0" * 1024 * 1024)
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            info = convert_preflight.compute_convert_preflight(
                {"model_dir": self.model, "bpw_spec": "4", "pkg_mode": "complete",
                 "resume": False, "shard_pool": pool},
                self.out,
            )
            self.assertEqual(info["existing_output_gib"], 0.0)
            self.assertEqual(info["pool_reusable_gib"], 0.0)
            self.assertFalse(info["hard_check_reliable"])
            self.assertIsNone(info["disk_error"])

    def test_report_write_failure_preserves_eval_metrics(self):
        dest = self.root / "reports" / "eval.json"
        summary = {"mean_kl": 0.05, "top1_pct": 98.0, "confident_flips": 1}
        report = {"tracks": {"panel": {"summary": summary, "by_domain": {"math": summary}}}}
        args = SimpleNamespace(eval_output_json=str(dest), trust_remote_code=False)
        ctx = {
            "eval_options": {"panel_path": self.panel},
            "device_raw": "metal", "gpus": [], "model_dir": str(self.model),
        }
        with (
            patch("utq.eval.harness.evaluate_utq_checkpoint", return_value=report),
            patch.object(convert_preflight, "write_json_atomic", side_effect=OSError("disk full")),
        ):
            evaluation, eval_error = convert_preflight.run_evaluation_safe(args, ctx, str(self.out))
        self.assertIsNotNone(evaluation)
        self.assertEqual(evaluation["tracks"]["panel"]["summary"], summary)
        self.assertIsNone(evaluation["output_json"])
        self.assertIn("disk full", eval_error)

    def test_eval_failure_preserves_conversion_result(self):
        for file in self.model.glob("*.safetensors"):
            file.unlink()
        hess = self.root / "hess"
        hess.mkdir()
        with (
            patch.object(cmd_convert.importlib.util, "find_spec", return_value=object()),
            patch.dict(sys.modules, {"utq.pipeline": Mock()}),
            patch.object(cmd_convert, "finalize_utq_dir", return_value={"total_bytes": 8}),
            patch.object(cmd_convert, "verify_utq_dir", return_value={"ok": True}),
            patch("utq.eval.harness.evaluate_utq_checkpoint", side_effect=RuntimeError("boom")),
        ):
            res = command(*self.args, "--hessian-dir", hess, "--eval", "--eval-panel", self.panel, "--json", code=1)
        self.assertFalse(res["ok"])
        self.assertTrue(res["checkpoint_verified"])
        self.assertIn("boom", res["eval_error"])

    def test_eval_after_verified_promotion(self):
        # Mock the encoder and the evaluation boundary, keeping CLI routing and report writes real.
        for file in self.model.glob("*.safetensors"):
            file.unlink()
        hess = self.root / "hess"
        hess.mkdir()
        dest = self.root / "reports" / "eval.json"
        final = self.root / "promoted"
        final.mkdir()
        events = []
        summary = {"mean_kl": 0.125, "top1_pct": 97.5, "confident_flips": 2}
        report = {"tracks": {"panel": {"summary": summary, "by_domain": {"math": summary}, "doc_stats": [1]}}}

        def evaluate(**kwargs):
            events.append("evaluate")
            self.assertEqual(kwargs["model_spec"], str(final))
            self.assertEqual(kwargs["teacher_spec"], str(self.model))
            self.assertEqual(kwargs["panel_path"], self.panel)
            self.assertEqual(kwargs["max_docs"], 2)
            self.assertEqual(kwargs["device"], "cuda:1")
            return report

        def verify(path, **kwargs):
            events.append(path.name)
            return {"ok": True}

        with (
            patch.object(cmd_convert.importlib.util, "find_spec", return_value=object()),
            patch.dict(sys.modules, {"utq.pipeline": Mock()}),
            patch.object(cmd_convert, "finalize_utq_dir", return_value={"total_bytes": 8}),
            patch.object(cmd_convert, "verify_utq_dir", side_effect=verify),
            patch.object(cmd_convert, "_maybe_run_post_quant_pv_tune", return_value={"out_dir": str(final)}),
            patch("utq.eval.harness.evaluate_utq_checkpoint", side_effect=evaluate),
        ):
            result = command(*self.args, "--hessian-dir", hess, "--device", "cuda:1", "--pv-tune", "--pv-corpus",
                             self.panel, "--eval", "--eval-panel", self.panel, "--eval-max-docs", 2,
                             "--eval-output-json", dest, "--json")
        self.assertEqual(events, ["out", "promoted", "evaluate"])
        self.assertEqual(json.loads(dest.read_text()), report)
        compact = result["eval"]["tracks"]["panel"]
        self.assertEqual(compact["summary"], summary)
        self.assertEqual(compact["by_domain"], {"math": summary})
        self.assertNotIn("doc_stats", compact)
        self.assertIn("Top-1 97.50%", convert_preflight.render_evaluation(result["eval"]))
