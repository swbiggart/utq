# SPDX-License-Identifier: Apache-2.0
"""Tests for all non-MoE calibration discovery, protected control paths, and KL headroom gate."""
from __future__ import annotations

import pathlib
import tempfile
import unittest
from types import SimpleNamespace

from utq.allocate import build_component_variants, evaluate_kl_gate
from utq.calibrate import (
    _discover_layer_moe_spec,
    _iter_layer_linear_groups,
    _iter_layer_non_moe_linear_groups,
    _validate_calibrate_layer_specs,
    is_protected_hybrid_module,
)


def _dummy_linear(out_f: int = 8, in_f: int = 8) -> SimpleNamespace:
    return SimpleNamespace(weight=SimpleNamespace(shape=(out_f, in_f)))


def _make_ds41_mla_moe_layer() -> SimpleNamespace:
    sa = SimpleNamespace(
        q_a_proj=_dummy_linear(),
        q_a_layernorm=SimpleNamespace(weight=SimpleNamespace(shape=(8,))),
        q_b_proj=_dummy_linear(),
        kv_a_proj_with_mqa=_dummy_linear(),
        kv_a_layernorm=SimpleNamespace(weight=SimpleNamespace(shape=(8,))),
        kv_b_proj=_dummy_linear(),
        o_proj=_dummy_linear(),
    )
    shared = SimpleNamespace(
        gate_proj=_dummy_linear(),
        up_proj=_dummy_linear(),
        down_proj=_dummy_linear(),
    )
    experts = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=SimpleNamespace(shape=(4, 16, 8))),
        down_proj=SimpleNamespace(weight=SimpleNamespace(shape=(4, 8, 8))),
    )
    mlp = SimpleNamespace(
        gate=_dummy_linear(4, 8),
        shared_experts=shared,
        experts=experts,
    )
    return SimpleNamespace(
        self_attn=sa,
        mlp=mlp,
        mhc_pre=_dummy_linear(4, 8),
        hc_mixer=_dummy_linear(4, 8),
        hyper_conn_ffn=_dummy_linear(4, 8),
        input_layernorm=SimpleNamespace(weight=SimpleNamespace(shape=(8,))),
    )


def _make_qwen4_deltanet_moe_layer() -> SimpleNamespace:
    la = SimpleNamespace(
        in_proj_qkv=_dummy_linear(),
        in_proj_z=_dummy_linear(),
        in_proj_a=_dummy_linear(),
        in_proj_b=_dummy_linear(),
        conv1d=_dummy_linear(),
        A_log=SimpleNamespace(shape=(8,)),
        dt_bias=SimpleNamespace(shape=(8,)),
        out_proj=_dummy_linear(),
        norm=SimpleNamespace(weight=SimpleNamespace(shape=(8,))),
    )
    shared = SimpleNamespace(
        gate_proj=_dummy_linear(),
        up_proj=_dummy_linear(),
        down_proj=_dummy_linear(),
    )
    experts = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=SimpleNamespace(shape=(4, 16, 8))),
        down_proj=SimpleNamespace(weight=SimpleNamespace(shape=(4, 8, 8))),
    )
    mlp = SimpleNamespace(
        gate=_dummy_linear(4, 8),
        shared_expert_gate=_dummy_linear(1, 8),
        shared_expert=shared,
        experts=experts,
    )
    return SimpleNamespace(
        linear_attn=la,
        mlp=mlp,
        post_attention_layernorm=SimpleNamespace(weight=SimpleNamespace(shape=(8,))),
    )


class TestProtectedHybridControlPaths(unittest.TestCase):
    def test_protected_paths_always_excluded(self) -> None:
        protected = [
            "model.layers.0.linear_attn.in_proj_a",
            "model.layers.0.linear_attn.in_proj_b",
            "model.layers.0.linear_attn.conv1d",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.mlp.shared_expert_gate",
            "model.layers.0.mlp.gate",
            "model.layers.0.mlp.router",
            "model.layers.0.mhc_pre",
            "model.layers.0.hc_mixer",
            "model.layers.0.hyper_conn_attn",
            "model.layers.0.self_attn.q_a_layernorm",
            "model.layers.0.input_layernorm",
        ]
        for path in protected:
            self.assertTrue(is_protected_hybrid_module(path), f"Expected protected: {path}")

        allowed = [
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.q_b_proj",
            "model.layers.0.self_attn.kv_a_proj_with_mqa",
            "model.layers.0.self_attn.kv_b_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.linear_attn.in_proj_qkv",
            "model.layers.0.linear_attn.in_proj_z",
            "model.layers.0.linear_attn.out_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.shared_experts.down_proj",
        ]
        for path in allowed:
            self.assertFalse(is_protected_hybrid_module(path), f"Unexpected protection: {path}")

    def test_ds41_mla_and_qwen4_deltanet_hybrid_discovery(self) -> None:
        l0 = _make_ds41_mla_moe_layer()
        l1 = _make_qwen4_deltanet_moe_layer()

        # Standard dense path MUST still fail closed on MoE layers
        with self.assertRaises(ValueError):
            _iter_layer_linear_groups(l0, "model.layers.0")

        g0 = _iter_layer_non_moe_linear_groups(l0, "model.layers.0", allow_moe_layer=True)
        p0 = [p for p, _, _, _ in g0]
        self.assertEqual(
            p0,
            [
                "model.layers.0.self_attn.q_a_proj",
                "model.layers.0.self_attn.kv_a_proj_with_mqa",
                "model.layers.0.self_attn.q_b_proj",
                "model.layers.0.self_attn.kv_b_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.shared_experts.gate_proj",
                "model.layers.0.mlp.shared_experts.up_proj",
                "model.layers.0.mlp.shared_experts.down_proj",
            ],
        )
        hkeys0 = {hk for _, hk, _, _ in g0}
        self.assertIn("self_attn.qkv", hkeys0)
        self.assertIn("self_attn.q_b_proj", hkeys0)
        self.assertIn("self_attn.kv_b_proj", hkeys0)
        self.assertIn("self_attn.o_proj", hkeys0)
        self.assertIn("mlp.shared_experts.gate_up", hkeys0)
        self.assertIn("mlp.shared_experts.down", hkeys0)

        g1 = _iter_layer_non_moe_linear_groups(l1, "model.layers.1", allow_moe_layer=True)
        p1 = [p for p, _, _, _ in g1]
        self.assertEqual(
            p1,
            [
                "model.layers.1.linear_attn.in_proj_qkv",
                "model.layers.1.linear_attn.in_proj_z",
                "model.layers.1.linear_attn.out_proj",
                "model.layers.1.mlp.shared_expert.gate_proj",
                "model.layers.1.mlp.shared_expert.up_proj",
                "model.layers.1.mlp.shared_expert.down_proj",
            ],
        )
        # Verify none of the protected modules slipped through
        for p in p0 + p1:
            self.assertFalse(is_protected_hybrid_module(p))

        layers = [l0, l1]
        moe_specs = {
            0: _discover_layer_moe_spec(l0, "model.layers.0"),
            1: _discover_layer_moe_spec(l1, "model.layers.1"),
        }
        assert moe_specs[0] is not None and moe_specs[1] is not None
        _validate_calibrate_layer_specs(
            layers,
            "model.layers",
            {0: moe_specs[0], 1: moe_specs[1]},
            effective_scope="all",
            layer_ids=[0, 1],
            model_name="hybrid-test",
        )
        with self.assertRaises(ValueError):
            _validate_calibrate_layer_specs(
                layers,
                "model.layers",
                {0: moe_specs[0], 1: moe_specs[1]},
                effective_scope="dense",
                layer_ids=[0, 1],
                model_name="hybrid-test",
            )


class TestStage1KlGateAndComponents(unittest.TestCase):
    def test_nemotron_stop_at_stage1(self) -> None:
        res = evaluate_kl_gate(
            uniform_kl=0.00583,
            candidate_kl=0.00510,
            uniform_top1=99.05,
            throughput_ratio=0.82,
        )
        self.assertEqual(res["decision"], "STOP")
        self.assertFalse(res["proceed"])
        self.assertEqual(res["reason"], "uniform_already_near_lossless")

    def test_qwen4_go_at_stage1(self) -> None:
        res = evaluate_kl_gate(
            uniform_kl=0.0206,
            candidate_kl=0.0164,
            uniform_top1=97.9,
            unlocks_fit_or_kv=True,
            throughput_ratio=1.01,
        )
        self.assertEqual(res["decision"], "GO")
        self.assertTrue(res["proceed"])

    def test_threshold_go_and_throughput_tax_stop(self) -> None:
        go_res = evaluate_kl_gate(uniform_kl=0.025, candidate_kl=0.020, throughput_ratio=0.95)
        self.assertEqual(go_res["decision"], "GO")
        self.assertEqual(go_res["reason"], "meets_kl_threshold")

        tax_res = evaluate_kl_gate(uniform_kl=0.025, candidate_kl=0.020, throughput_ratio=0.70)
        self.assertEqual(tax_res["decision"], "STOP")
        self.assertEqual(tax_res["reason"], "unjustified_throughput_tax")

        small_res = evaluate_kl_gate(uniform_kl=0.012, candidate_kl=0.011, throughput_ratio=0.99)
        self.assertEqual(small_res["decision"], "STOP")
        self.assertEqual(small_res["reason"], "insufficient_kl_headroom")

        dom_res = evaluate_kl_gate(
            uniform_kl=0.009, candidate_kl=0.0065, uniform_top1=98.8, max_domain_kl=0.018
        )
        self.assertEqual(dom_res["decision"], "GO")
        self.assertEqual(dom_res["reason"], "meets_domain_override_kl_threshold")

        # Domain override MUST still enforce >= 15% relative gain (never GO at 6% rel)
        dom_low_rel = evaluate_kl_gate(
            uniform_kl=0.050, candidate_kl=0.047, max_domain_kl=0.060
        )
        self.assertEqual(dom_low_rel["decision"], "STOP")
        self.assertEqual(dom_low_rel["reason"], "insufficient_kl_headroom")

    def test_build_component_variants_validation(self) -> None:
        from utq.pack import UTQ_INDEX_SCHEMA, validate_index_doc

        comps = build_component_variants(
            {
                "dense": {
                    "bf16": {"bytes": 10_450_000_000, "kl_delta": 0.0, "dtype": "bfloat16"},
                    "utq_4.5b": {"bytes": 4_100_000_000, "kl_delta": 0.0021, "dtype": "utq"},
                },
                "per_layer_embed": {
                    "bf16": {"bytes": 1_800_000_000, "kl_delta": 0.0},
                    "utq_4.0b": {"bytes": 520_000_000, "kl_delta": 0.0004},
                },
                "drafter": {
                    "bf16": {"bytes": 900_000_000, "kl_delta": 0.0},
                    "none": {"bytes": 0, "kl_delta": 0.0},
                },
            }
        )
        self.assertEqual(sorted(comps.keys()), ["dense", "drafter", "per_layer_embed"])
        self.assertEqual(comps["drafter"]["variants"]["none"]["bytes"], 0)
        self.assertEqual(comps["dense"]["default_variant"], "bf16")
        # Must pass validate_index_doc directly
        validate_index_doc(
            {
                "schema_version": UTQ_INDEX_SCHEMA,
                "base_model": "org/TestHybrid",
                "compat_fingerprint": "a" * 64,
                "base_components": comps,
                "sources": [
                    {
                        "source_kind": "hf",
                        "repo_id": "alice/TestHybrid-UTQ-1.5bpw",
                        "revision": "1" * 40,
                        "author": "alice",
                        "bpw_x2": 3,
                        "codebook_id": 0,
                        "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384}},
                    }
                ],
            }
        )
        with self.assertRaises(ValueError):
            build_component_variants({"unknown_part": {"bf16": {"bytes": 100}}})


class TestHybridSinglePassHookCapture(unittest.TestCase):
    def test_all_captures_both_moe_and_non_moe_in_one_pass(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        from utq.calibrate.hessians import (
            persist_wave_hessians_only,
            write_hessian_pack_metadata_and_manifest,
        )
        from utq.calibrate.hooks import capture_wave_hessians

        class _FakeStackedExperts(nn.Module):
            def __init__(self, e: int = 2, i: int = 4, h: int = 8) -> None:
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(e, 2 * i, h) * 0.05)
                self.down_proj = nn.Parameter(torch.randn(e, h, i) * 0.05)

            def forward(self, x: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
                return x

        class _FakeHybridLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.q_a_proj = nn.Linear(8, 4, bias=False)
                self.self_attn.kv_a_proj_with_mqa = nn.Linear(8, 4, bias=False)
                self.self_attn.q_b_proj = nn.Linear(4, 8, bias=False)
                self.self_attn.kv_b_proj = nn.Linear(4, 8, bias=False)
                self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate = nn.Linear(8, 2, bias=False)
                self.mlp.shared_experts = nn.Module()
                self.mlp.shared_experts.gate_proj = nn.Linear(8, 4, bias=False)
                self.mlp.shared_experts.up_proj = nn.Linear(8, 4, bias=False)
                self.mlp.shared_experts.down_proj = nn.Linear(4, 8, bias=False)
                self.mlp.experts = _FakeStackedExperts(2, 4, 8)
                self.mhc_pre = nn.Linear(8, 8, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                _ = self.mhc_pre(x)
                qa = self.self_attn.q_a_proj(x)
                kva = self.self_attn.kv_a_proj_with_mqa(x)
                _ = self.self_attn.q_b_proj(qa)
                _ = self.self_attn.kv_b_proj(kva)
                h = self.self_attn.o_proj(x)
                _ = self.mlp.gate(h)
                sg = self.mlp.shared_experts.gate_proj(h)
                su = self.mlp.shared_experts.up_proj(h)
                _ = self.mlp.shared_experts.down_proj(sg * su)
                top = torch.zeros((x.shape[0] * x.shape[1], 1), dtype=torch.int64)
                return self.mlp.experts(h, top)

        class _FakeModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(32, 8)
                self.layers = nn.ModuleList([_FakeHybridLayer()])

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                h = self.embed(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return h

        model = _FakeModel()
        mspec = _discover_layer_moe_spec(model.layers[0], "layers.0")
        assert mspec is not None
        cal_docs = [torch.randint(0, 32, (1, 6))]
        H_cpu, moe_H_gu, moe_H_dn, moe_hits, wave_linears = capture_wave_hessians(
            model=model,
            layers_mod=model.layers,
            layer_pfx="layers",
            wave=[0],
            use_moe_on_layer={0: True},
            moe_specs={0: mspec},
            moe_act_mode=0,
            moe_swiglu_limit=0.0,
            moe_linear_beta=0.0,
            cal_docs=cal_docs,
            device=torch.device("cpu"),
            capture_hybrid_dense=True,
        )
        self.assertIn(0, moe_H_gu)
        self.assertIn((0, "self_attn.qkv"), H_cpu)
        self.assertIn((0, "self_attn.q_b_proj"), H_cpu)
        self.assertIn((0, "self_attn.kv_b_proj"), H_cpu)
        self.assertIn((0, "self_attn.o_proj"), H_cpu)
        self.assertIn((0, "mlp.shared_experts.gate_up"), H_cpu)
        self.assertIn((0, "mlp.shared_experts.down"), H_cpu)
        # Protected control paths MUST NOT be hooked
        for _lid, hk in H_cpu:
            self.assertNotIn("mhc", hk)
            self.assertNotEqual(hk, "mlp.gate")

        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td)
            persist_wave_hessians_only(
                out,
                [0],
                use_moe_on_layer={0: True},
                moe_specs={0: mspec},
                H_cpu=H_cpu,
                moe_H_gu=moe_H_gu,
                moe_H_dn=moe_H_dn,
                moe_hits=moe_hits,
                wave_linears=wave_linears,
            )
            self.assertTrue((out / "layer_000.pt").is_file())
            saved_h = torch.load(out / "layer_000.pt", map_location="cpu", weights_only=True)
            self.assertIn("self_attn.qkv", saved_h)
            self.assertIn("mlp.shared_experts.gate_up", saved_h)
            self.assertIn("mlp.shared_experts.down", saved_h)
            pack = write_hessian_pack_metadata_and_manifest(
                out,
                model_dir_name="fake-hybrid",
                model_fingerprint="0" * 16,
                scope="all",
                layer_ids=[0],
                n_total_layers=1,
                cal_docs=1,
                cal_len=6,
                cal_file_name="cal.jsonl",
                cal_file_sha256="a" * 16,
                cal_shuffle_seed=42,
                trust_remote_code=False,
                stream_layers=False,
                gpus=None,
                lm_head_status={"captured": False, "reason": "not_found", "prefix": None},
            )
            self.assertIn("layer_000.pt", pack["manifest_files"])


if __name__ == "__main__":
    unittest.main()
