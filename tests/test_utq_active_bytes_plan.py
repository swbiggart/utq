# SPDX-License-Identifier: Apache-2.0
"""Header-only decode accounting and opt-in planning profiles."""
from __future__ import annotations

import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

from test_utq_cli import _run_cli_inproc

from utq.allocate import GIB, plan_allocation
from utq.cli._active_bytes import active_bytes, active_summary
from utq.cli.plan_render import render_plan
from utq.cli.toml_config import load_plan_file
from utq.pack import UTQ_ALIGN

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROUTING = {"num_experts_per_tok": 2, "n_routed_experts": 8}


def _write_headers(path, headers):
    offset = 0
    meta = {}
    for name, (dt, shape, size) in headers.items():
        meta[name] = dict(dtype=dt, shape=shape, data_offsets=[offset, offset + size])
        offset += size
    raw = json.dumps(meta).encode()
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(f.tell() + offset)


def _hybrid(root, width=128):
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"text_config": ROUTING}))
    shapes = {
        "model.embed_tokens.weight": [256, 128], "lm_head.weight": [256, 128],
        "model.norm.weight": [128],
    }
    for lid in range(4):
        base = f"model.layers.{lid}."
        for leaf in ("q", "k", "v", "o"):
            shapes[f"{base}self_attn.{leaf}_proj.weight"] = [128, 128]
        if lid in (1, 2):
            shapes[base + "mlp.experts.gate_up_proj"] = [8, 2 * width, 128]
            shapes[base + "mlp.experts.down_proj"] = [8, 128, width]
            base += "mlp.shared_expert."
        else:
            base += "mlp."
        for leaf in ("gate", "up", "down"):
            shapes[f"{base}{leaf}_proj.weight"] = [128, 128]
    _write_headers(root / "model.safetensors", {k: ("BF16", v, 2 * math.prod(v)) for k, v in shapes.items()})


class ActiveBytes(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name)
        self.model = self.root / "model"
        _hybrid(self.model)

    def run_json(self, *args):
        rc, out, err = _run_cli_inproc([*map(str, args), "--json"])
        self.assertEqual((rc, err), (0, ""), out)
        return json.loads(out)

    def test_dense_shared_routed_and_lookup(self):
        headers = {
            "model.layers.0.self_attn.o_proj.trellis": ("U32", [1, 16, 16], 1024),
            "model.layers.0.input_layernorm.weight": ("BF16", [128], 256),
            "model.layers.0.linear_attn.conv1d.weight": ("BF16", [128, 1, 4], 1024),
            "model.layers.0.mlp.shared_experts.up_proj.weight": ("BF16", [32, 128], 8192),
            "model.layers.0.mlp.experts.gate_proj.trellis": ("U32", [8, 1, 16, 16], 8192),
            "model.embed_tokens.weight": ("BF16", [256, 128], 65536),
            "lm_head.weight": ("BF16", [256, 128], 65536),
        }
        expected = 1024 + 256 + 1024 + 8192 + 2048 + 256 + 65536
        for config in (
            ROUTING,
            {"text_config": {"num_experts_per_tok": 2, "num_local_experts": 8}},
            {"text_config": {}, **ROUTING},
            {"text_config": {"num_experts_per_tok": 2}, "num_experts": 8},
            {"text_config": {"num_local_experts": 8}, "num_experts_per_tok": 2},
        ):
            result = active_bytes(headers, config)
            self.assertEqual(result["active_bytes_per_token"], expected)
            self.assertEqual(result["active_gib_per_token"], expected / GIB)
            b = result["active_bytes_breakdown"]
            self.assertEqual(b["dense_quant_bytes"], 1024)
            self.assertEqual(b["dense_bf16_bytes"], 1280)
            self.assertEqual(b["routed_moe_active_bytes"], 2048)
            self.assertTrue(b["routed_active_estimated"])
            self.assertEqual(b["shared_expert_bytes"], 8192)
            self.assertEqual(b["embed_lm_head_bytes"], 65536 + 256)
            self.assertEqual(b["embed_lookup_bytes"], 256)
            self.assertEqual(b["bf16_active_share"], (expected - 3072) / expected)
            self.assertEqual(b["active_fraction_of_resident"], expected / sum(v[-1] for v in headers.values()))
        for cfg in (
            {"num_experts": 8},
            {"num_experts": 64, "top_k": 50},
            {"num_experts": 1, "num_experts_per_tok": 2},
            {},
        ):
            result = active_bytes(headers, cfg)
            self.assertEqual(result["active_bytes_per_token"], expected + 6144)
            b = result["active_bytes_breakdown"]
            self.assertFalse(b["routed_active_estimated"])
            self.assertIn("num_experts_per_tok", b["notes"][0])
        del headers["lm_head.weight"]
        tied = active_bytes(headers, dict(ROUTING, tie_word_embeddings=True))
        self.assertEqual(tied["active_bytes_per_token"], expected)

    def test_plan_and_inspect_offload_ple_tables_and_scales(self):
        prefix = "model.layers.0.self_attn.o_proj"
        table = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
        common = {
            table: ("F8_E4M3", [32768, 128], 4 * 1024**2),
            table + "_scale": ("F32", [32768], 32768 * 4),
            "model.embed_tokens.weight": ("BF16", [256, 128], 65536),
        }
        shard = self.model / "model.safetensors"
        _write_headers(shard, {**common, prefix + ".weight": ("BF16", [128, 128], 32768)})
        plan = self.run_json("plan", self.model, "--target-bpw", 3, "--scope", "dense")
        self.assertEqual(plan["budget_breakdown_bytes"]["offloaded_bytes"], 4 * 1024**2 + 32768 * 4)
        (self.model / "utq_config.json").write_text("{}")
        _write_headers(shard, {
            **common,
            prefix + ".trellis": ("U32", [4, 12, 32], 6144),
            prefix + ".scales": ("F32", [128], 512),
            prefix + ".signs": ("U32", [4], 16),
        })
        inspected = self.run_json("inspect", self.model)
        self.assertEqual(inspected["active_bytes_per_token"], plan["active_bytes_per_token"])
        self.assertEqual(inspected["active_bytes_breakdown"]["total_resident_bytes"], 65536 + 6144 + 512 + 16)
        for result in (plan, inspected):
            self.assertEqual(result["active_bytes_breakdown"]["lm_head_bytes"], 65536)
            self.assertEqual(result["active_bytes_per_token"], 65536 + 256 + 6144 + 512 + 16)

    def test_omitted_tie_word_embeddings_and_missing_head(self):
        headers = {"model.embed_tokens.weight": ("BF16", [256, 128], 65536)}
        tied = active_bytes(headers, {})
        self.assertEqual(tied["active_bytes_per_token"], 65536 + 256)
        self.assertEqual(tied["active_bytes_breakdown"]["bf16_active_share"], 1.0)
        untied = active_bytes(headers, {"tie_word_embeddings": False, "text_config": {}})
        self.assertEqual(untied["active_bytes_per_token"], 256)
        self.assertIn("No lm_head or embedding table", active_summary(active_bytes({}, {})))

    def test_missing_routing_counts_make_balanced_match_quality(self):
        (self.model / "config.json").write_text(json.dumps({"num_local_experts": 8, "top_k": 2}))
        args = ("plan", self.model, "--scope", "all", "--target-bpw", 3, "--plan-profile")
        quality = self.run_json(*args, "quality")
        balanced = self.run_json(*args, "balanced")
        self.assertEqual(balanced["layers"], quality["layers"])
        self.assertIn("balanced matches quality", active_summary(balanced))
        self.assertFalse(balanced["active_bytes_breakdown"]["routed_active_estimated"])

    def test_fractional_routing_rounds_total_to_whole_bytes(self):
        headers = {"model.layers.0.mlp.experts.metadata": ("U8", [43], 43)}
        result = active_bytes(headers, ROUTING)
        self.assertIs(type(result["active_bytes_per_token"]), int)
        self.assertEqual(result["active_bytes_per_token"], 11)
        self.assertEqual(result["active_gib_per_token"], 11 / GIB)
        self.assertIn("11 bytes", active_summary(result))

    def test_inspect_quantized_directory_and_int8_promotions(self):
        key = "model.layers.0.linear_attn.in_proj_z.weight"
        quant = self.root / "quant"
        quant.mkdir()
        manifest = {"format": "utq.v1", "int8_gs64_tensors": [key]}
        (quant / "config.json").write_text(json.dumps(ROUTING))
        _write_headers(quant / "model-utq-L000.safetensors", {
            "model.layers.0.mlp.experts.down_proj.trellis": ("U32", [8, 1, 16, 16], 8192),
            "model.layers.0.mlp.experts.down_proj.scales": ("F32", [8, 32], 1024),
            "model.layers.0.mlp.experts.down_proj.signs": ("U32", [4], 16),
        })
        _write_headers(quant / "model-utq-passthrough.safetensors", {
            key: ("I8", [32, 128], 4096), key + "_scale": ("F16", [32, 2], 128),
        })
        for explicit in ({}, {"bf16_promoted_tensors": []}, {"int8_promoted_tensors": [key]}):
            promote = bool(explicit.get("int8_promoted_tensors"))
            (quant / "utq_config.json").write_text(json.dumps({**manifest, **explicit}))
            data = self.run_json("inspect", quant)
            b = data["active_bytes_breakdown"]
            notes = " ".join(b["notes"])
            self.assertEqual("Packed INT8 bytes" in notes, not explicit)
            self.assertEqual("BF16 at load time" in notes, not explicit)
            aux = 8192 if promote else 4224
            self.assertEqual(data["active_bytes_per_token"], 2308 + aux)
            self.assertEqual(b["total_resident_bytes"], 9232 + aux)
            self.assertEqual(b["aux_int8_packed_bytes"], 4224)
            self.assertEqual(b["aux_int8_bytes"], 0 if promote else 4224)
            self.assertEqual(b["aux_int8_promoted_bf16_bytes"], 8192 if promote else 0)
            self.assertEqual(b["bf16_active_share"], (8192 if promote else 0) / (2308 + aux))
        rc, out, _ = _run_cli_inproc(["inspect", str(quant)])
        self.assertEqual(rc, 0)
        self.assertIn("Active/token", out)
        self.assertIn("Resident:", out)
        self.assertIn("modeled", out)

    def test_promotion_reserves_budget_before_profile_allocation(self):
        key = "model.layers.1.attn_hyper_connection.input_mix_weight_down.weight"
        (self.model / "model.safetensors").rename(self.model / "layers.safetensors")
        _write_headers(self.model / "passthrough.safetensors", {
            key: ("I8", [32, 128], 4096), key + "_scale": ("F16", [32, 2], 128),
        })
        manifest = {"int8_gs64_tensors": [key], "int8_promoted_tensors": [key]}
        (self.model / "utq_config.json").write_text(json.dumps(manifest))
        args = ("plan", self.model, "--target-gib", "0.0007", "--scope", "all")
        plain = self.run_json(*args)
        plan = self.run_json(*args, "--plan-profile", "balanced")
        bb = plan["budget_breakdown_bytes"]
        self.assertEqual(bb["fixed_resident_bytes"], plain["budget_breakdown_bytes"]["fixed_resident_bytes"] + 3968)
        self.assertEqual(bb["total_resident_bytes"], plan["active_bytes_breakdown"]["total_resident_bytes"])
        self.assertLessEqual(bb["total_resident_bytes"], bb["budget_limit_bytes"])

    def test_default_identical_to_unmodified_allocator(self):
        for scope in ("auto", "all", "dense", "experts"):
            plan = self.run_json("plan", self.model, "--scope", scope, "--target-bpw", 3)
            self.assertNotIn("experimental_profile", plan)
            for key in ("active_bytes_per_token", "active_gib_per_token", "active_bytes_breakdown"):
                plan.pop(key)
            self.assertEqual(plan, plan_allocation(self.model, target_bpw=3, scope=scope))

    def test_default_plan_ignores_unusable_manifest(self):
        args = ("plan", self.model, "--target-bpw", 3)
        baseline = self.run_json(*args)
        for raw in ("{", "[]", '{"int8_gs64_tensors": [null]}', '{"int8_gs64_tensors": ["stale.weight"]}'):
            with self.subTest(raw=raw):
                (self.model / "utq_config.json").write_text(raw)
                plan = self.run_json(*args)
                self.assertIn("utq_config.json", plan["active_bytes_breakdown"]["notes"].pop())
                self.assertEqual(plan, baseline)

    def test_uniform_profile_omits_kl_and_recommendation(self):
        for target in (("--target-bpw", 3), ("--targets", "2.5,3", "--targets-mode", "bpw")):
            args = ("plan", self.model, "--scope", "all", "--sensitivity", "uniform", *target)
            for profile in ("quality", "balanced", "speed"):
                result = self.run_json(*args, "--plan-profile", profile)
                for plan in result.get("plans", {"single": result}).values():
                    self.assertNotIn("predicted_kl_reduction_vs_uniform_pct", plan)
                    self.assertNotIn("recommendation", plan)
                for color in (False, True):
                    text = render_plan(result, color=color, width=96)
                    self.assertNotIn("KL", text)
                    self.assertNotIn("recommend", text.lower())
                    self.assertIn("Resident:", text)
                    self.assertIn("Active/token (modeled):", text)

    def test_exact_planned_bytes_exclude_padding_kv_and_offloaded_weights(self):
        plan = self.run_json(
            "plan", self.model, "--target-bpw", "3", "--scope", "all", "--min-bpw", "3", "--max-bpw", "3",
            "--embed-bpw", "4", "--lm-head-bpw", "4", "--kv-gib", "1", "--fixed-overhead-gib", "2",
            "--offload-pattern", "model.norm",
        )
        b = plan["active_bytes_breakdown"]
        # 128 x 128 at 3 bpw plus 128 four-byte scales. Each input sign vector costs 16 bytes.
        matrix = 6144 + 512
        self.assertEqual(b["shared_expert_bytes"], 2 * (3 * matrix + 2 * 16))
        self.assertEqual(b["routed_moe_active_bytes"], 2 * (3 * 8 * matrix + 2 * 16) // 4)
        self.assertEqual(b["embed_lookup_bytes"], 64 + 4 + 16)
        self.assertEqual(b["lm_head_bytes"], 256 * (64 + 4) + 16)
        self.assertEqual(b["dense_bf16_bytes"], 0)
        bb = plan["budget_breakdown_bytes"]
        self.assertEqual(b["total_resident_bytes"], bb["total_resident_bytes"])
        self.assertEqual(b["dense_quant_bytes"] + b["shared_expert_bytes"] + b["routed_moe_bytes"],
                         bb["quantized_bytes"] - 4 * UTQ_ALIGN)
        self.assertEqual(plan["active_bytes_per_token"], bb["total_resident_bytes"] - 3 * GIB - 6 * UTQ_ALIGN
                         - b["lm_head_bytes"] + b["embed_lookup_bytes"] - 3 * b["routed_moe_active_bytes"])

    def test_profile_budgets_pins_and_monotonicity(self):
        for flag, limit in (("--target-bpw", 3), ("--target-gib", 0.0007)):
            results = []
            for profile in ("quality", "balanced", "speed"):
                plan = self.run_json(
                    "plan", self.model, "--scope", "all", flag, limit, "--plan-profile", profile,
                    "--min-bpw", 2, "--max-bpw", 4, "--pin", "0:3,L2.self_attn.q_proj:3.5",
                )
                self.assertEqual(plan["experimental_profile"], profile)
                bb = plan["budget_breakdown_bytes"]
                self.assertLessEqual(bb["total_resident_bytes"], bb["budget_limit_bytes"])
                if flag == "--target-gib":
                    self.assertLessEqual(bb["total_resident_bytes"], limit * GIB)
                else:
                    self.assertLessEqual(plan["avg_quant_bpw"], limit)
                for lid, layer in plan["layers"].items():
                    for key, proj in layer["projections"].items():
                        self.assertTrue(2 <= proj["bpw"] <= 4)
                        pinned = lid == "0" or key == "model.layers.2.self_attn.q_proj"
                        self.assertEqual(proj["pinned"], pinned)
                        if pinned:
                            self.assertEqual(proj["bpw"], 3 if lid == "0" else 3.5)
                        elif profile == "speed":
                            self.assertEqual(proj["bpw"], 2)
                results.append(plan["active_bytes_per_token"])
                for color in (False, True):
                    text = render_plan(plan, color=color, width=96, verbose=True)
                    for label in ("[experimental]", "Resident:", "Active/token (modeled):"):
                        self.assertIn(label, text)
            self.assertGreater(results[0], results[1])
            self.assertGreater(results[1], results[2])

    def test_padded_projections_respect_logical_and_physical_ceilings(self):
        model = self.root / "padded"
        _hybrid(model, width=64)
        for profile in ("speed", "balanced", "quality"):
            plan = self.run_json("plan", model, "--scope", "all", "--plan-profile", profile,
                                 "--targets", "2.5,3", "--targets-mode", "bpw", "--pin", "0:3")
            for target in (2.5, 3):
                choice = plan["plans"][f"{target:g}bpw"]
                self.assertEqual(choice["target_bpw"], target)
                self.assertLessEqual(choice["avg_quant_bpw"], target)
                bb = choice["budget_breakdown_bytes"]
                self.assertLessEqual(bb["total_resident_bytes"], bb["budget_limit_bytes"])

    def test_multi_target_and_layer_mode(self):
        result = self.run_json("plan", self.model, "--targets", "2.5,3", "--targets-mode", "bpw",
                               "--plan-profile", "quality", "--mode", "sequential", "--granularity", "layer")
        for plan in result["plans"].values():
            self.assertEqual(plan["granularity"], "layer")
            self.assertEqual(plan["experimental_profile"], "quality")
            self.assertGreater(plan["active_bytes_per_token"], 0)
        self.assertEqual(render_plan(result, color=False).count("Active/token"), 2)

    def test_toml_job_json_and_toml_replay(self):
        job = self.root / "job.toml"
        job.write_text(
            f'[plan]\nmodel_dir = "{self.model}"\ntarget_bpw = 3\nplan_profile = "balanced"\nscope = "all"\n'
        )
        for ext in ("toml", "json"):
            path = self.root / f"allocation.{ext}"
            result = self.run_json("plan", "--config", job, "-o", path)
            loaded = load_plan_file(path)
            self.assertEqual(loaded["experimental_profile"], "balanced")
            self.assertEqual(loaded, result if ext == "json" else {k: v for k, v in result.items() if v is not None})
            if ext == "toml":
                from utq.cli import build_parser
                from utq.cli.toml_config import expand_toml_config_argv

                parser = build_parser()
                argv = expand_toml_config_argv(["convert", "--config", str(path), str(self.model), "-o", "out"], parser)
                self.assertEqual(parser.parse_args(argv).plan, str(path))

    def test_stdlib_only_no_payload_reads(self):
        (self.model / "utq_config.json").write_text("{}")
        script = """
import builtins, pathlib, sys
from utq.cli import main
original = builtins.open
reads = []
def guarded(path, *args, **kwargs):
    f = original(path, *args, **kwargs)
    if isinstance(path, (str, pathlib.Path)) and pathlib.Path(path).suffix == ".safetensors":
        read = f.read
        limit = 8 + int.from_bytes(read(8), "little")
        f.seek(0)
        def bounded(n=-1):
            assert 0 <= n <= limit - f.tell()
            reads.append(n)
            return read(n)
        f.read = bounded
    return f
builtins.open = pathlib.Path.open = guarded
assert main(sys.argv[1:]) == 0
assert reads and reads[0] == 8 and len(reads) >= 2
assert not {"torch", "numpy", "safetensors", "mlx", "vllm"}.intersection(sys.modules)
"""
        for args in (
            ["plan", str(self.model), "--target-bpw", "3", "--plan-profile", "balanced", "--scope", "all"],
            ["inspect", str(self.model)],
        ):
            proc = subprocess.run(
                [sys.executable, "-S", "-B", "-c", script, *args, "--json"],
                env=dict(os.environ, PYTHONPATH=str(ROOT / "python")), capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertGreater(data["active_bytes_per_token"], 0)
            if args[0] == "plan":
                self.assertEqual(data["experimental_profile"], "balanced")
