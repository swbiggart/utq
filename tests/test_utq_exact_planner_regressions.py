# SPDX-License-Identifier: Apache-2.0
"""Regression tests for exact byte-aware DP, FP8 PLE indexing/validation, router tracing, and HF sources."""
from __future__ import annotations

import argparse
import itertools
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

from utq.cli.cmd_index import CliUsageError, _cmd_mix  # noqa: E402
from utq.index import (  # noqa: E402
    build_utq_index,
    collect_router_stats_from_tensors,
    compute_source_stats,
    mix_from_recipe,
    plan_exact_per_expert_mix,
    verify_recipe_can_fuse_gu,
)
from utq.index._exact_dp import isotonic_nonincreasing_by_rate  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    decode_u32_b64,
    decode_u8_b64,
    encode_f16_b64,
    validate_recipe_doc,
    write_aligned_safetensors_streaming,
)
from utq.pack.ple_fp8 import _validate_ple_group_headers, bundle_ple_donor_notices  # noqa: E402

_ROLES = ("gate_proj", "up_proj", "down_proj")
_UNIT = 4096


def _mk_index(
    n_layers: int,
    n_experts: int,
    tiers: list[tuple[int, int]],
    h_fn: Any,
    *,
    source_kind: str = "local",
    gu_signs_shared: bool | None = True,
) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}
    for rx2, cb in tiers:
        sk = f"r{rx2}_cb{cb}"
        shards: dict[str, Any] = {}
        slayers: dict[str, Any] = {}
        for lid in range(n_layers):
            tbe = _UNIT * rx2
            s_ent: dict[str, Any] = {
                "filename": f"model-utq-L{lid:03d}.safetensors",
                "size_bytes": 16384 + 3 * n_experts * tbe,
                "num_experts": n_experts,
                "projection_roles": list(_ROLES),
            }
            if source_kind == "hf":
                s_ent["sha256"] = f"{rx2:02x}{cb:02x}" + "a" * 60
            if gu_signs_shared is not None:
                s_ent["gu_signs_shared"] = gu_signs_shared
            shards[str(lid)] = s_ent
            projs = {
                role: {
                    "num_experts": n_experts,
                    "bpw_x2": rx2,
                    "codebook_id": cb,
                    "trellis_bytes_per_expert": tbe,
                    "shape": [n_experts, 32, 128],
                    "h_err_f16_b64": encode_f16_b64([float(h_fn(lid, e, ri, rx2, cb)) for e in range(n_experts)]),
                }
                for ri, role in enumerate(_ROLES)
            }
            slayers[str(lid)] = {"projections": projs}
        src: dict[str, Any] = {
            "key": sk,
            "source_kind": source_kind,
            "bpw_x2": rx2,
            "codebook_id": cb,
            "metric_source": "hessian_weighted_error",
            "shards": shards,
        }
        if source_kind == "hf":
            src["repo_id"] = f"tester/model-{sk}"
            src["revision"] = "1" * 40
            src["author"] = "tester"
        else:
            src["local_dir"] = f"/nonexistent/{sk}"
        sources.append(src)
        source_stats[sk] = slayers
    return {
        "schema_version": "utq.index.v1",
        "base_model": "tester/SyntheticMoE",
        "compat_fingerprint": "b" * 64,
        "author": "tester",
        "stats_metric_source": "hessian_weighted_error",
        "sources": sources,
        "source_stats": source_stats,
    }


def _write_minimal_utq_moe_shard(
    path: pathlib.Path,
    *,
    layer_id: int,
    rx2: int,
    cb: int,
    seed: int = 42,
    share_gu_signs: bool = True,
) -> None:
    e_dim, n_rt, n_cb = 2, 1, 16
    nw = 4 * rx2
    specs: list[TensorWriteSpec] = []
    rate_map: dict[str, int] = {}
    cb_map: dict[str, int] = {}
    orig_shapes: dict[str, list[int]] = {}
    su_alias: dict[str, str] = {}
    base_pfx = f"model.layers.{layer_id}.mlp.experts"
    su_bytes = struct.pack("<8I", *([0xA5A5A5A5] * 8))
    for role in _ROLES:
        pfx = f"{base_pfx}.{role}"
        tw = b"\x11" * (e_dim * n_rt * n_cb * nw * 4)
        sc = struct.pack(f"<{e_dim * 32}f", *([1.0] * (e_dim * 32)))
        specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, nw], tw))
        specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, 32], sc))
        if role == "up_proj" and share_gu_signs:
            su_alias[pfx] = f"{base_pfx}.gate_proj.signs"
        else:
            specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", [e_dim, 4], su_bytes))
        rate_map[pfx] = rx2
        cb_map[pfx] = cb
        orig_shapes[pfx] = [e_dim, 32, 128]
    meta = {
        "schema_version": "utq.v1",
        "min_reader_version": "1",
        "layer_idx": str(layer_id),
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "codebook_id": str(cb),
        "bpw_x2": str(rx2),
        "codebook_map_json": json.dumps(cb_map),
        "bpw_x2_map_json": json.dumps(rate_map),
        "signs_alias_json": json.dumps(su_alias),
        "orig_shapes_json": json.dumps(orig_shapes),
        "model_fingerprint": "f" * 64,
        "weight_content_fp": "e" * 64,
        "seed": str(seed),
        "rot_out": "false",
        "tail_bite": "true",
        "signs_dtype": "packed_1bit_u32",
        "tile_shape": "32x8",
        "hadamard_block": "128",
        "scale_factor": "128.0",
    }
    write_aligned_safetensors_streaming(path, specs, metadata=meta)


class TestExactPlannerAndPackagingRegressions(unittest.TestCase):
    def test_exact_metadata_uniform_3bpw_fits_without_wasting_ragged_reserve(self) -> None:
        tiers = [(4, 0), (5, 0), (6, 0)]
        idx = _mk_index(1, 2, tiers, lambda lid, e, r, rx2, cb: (1.0 + 0.3 * e) * (2.0 ** (-0.5 * rx2)))
        # Exact uniform 3.0 bpw (rx2=6) byte cap: 16384 + 3 * 2 * 4096 * 6 = 163840
        exact_3bpw = 16384 + 3 * 2 * _UNIT * 6
        for tie_mode in ("gu", "gud"):
            for max_k in (2, 3):
                rec = plan_exact_per_expert_mix(
                    idx, target_bytes=exact_3bpw, tie_mode=tie_mode, max_k=max_k, include_ragged_u8_overhead=True
                )
                self.assertAlmostEqual(rec["avg_quant_bpw"], 3.0, places=4)
                self.assertEqual(rec["layers"]["0"]["mode"], "whole_layer")
                self.assertEqual(rec["layers"]["0"]["source"], "r6_cb0")
                self.assertEqual(rec["estimated_total_bytes"], exact_3bpw)

    def test_exact_dp_matches_brute_force_with_ragged_metadata_enabled(self) -> None:
        tiers = [(4, 0), (5, 0), (6, 0)]

        def h_fn(lid: int, e: int, r: int, rx2: int, cb: int) -> float:
            return (1.0 + 0.5 * e + 0.4 * lid) * (1.0 + 2.0 * r) * (2.0 ** (-0.45 * rx2))

        idx = _mk_index(2, 2, tiers, h_fn)
        rprof = collect_router_stats_from_tensors(
            {0: [([0, 1], [0.75, 0.25])], 1: [([0, 1], [0.3, 0.7])]}, {0: 2, 1: 2}, base_model="tester/SyntheticMoE"
        )
        min_b = 2 * (16384 + 3 * 2 * _UNIT * 4)
        # Tight budget with +12 bytes slack: allows at most 1 ragged layer (12 B) or 0 ragged layers!
        for extra_bytes in (0, 6 * _UNIT, 6 * _UNIT + 12, 12 * _UNIT):
            cap_b = min_b + extra_bytes
            for tie_mode in ("gu", "gud"):
                for max_k in (2, 3):
                    rec = plan_exact_per_expert_mix(
                        idx,
                        target_bytes=cap_b,
                        tie_mode=tie_mode,
                        max_k=max_k,
                        router_profile=rprof, rare_prior=0.0, protect_early_layers=0,
                        role_weights=dict.fromkeys(("gate_proj", "up_proj", "down_proj"), 1.0),
                        include_ragged_u8_overhead=True,
                    )
                    self.assertLessEqual(rec["estimated_total_bytes"], cap_b)
                    # Brute-force check over all exact assignments including exact ragged bytes
                    m_r = rec["role_marginals"]
                    best_bf = 1e300
                    p_by_l = [[0.75**2 / (0.75**2 + 0.25**2), 0.25**2 / (0.75**2 + 0.25**2)],
                              [0.3**2 / (0.3**2 + 0.7**2), 0.7**2 / (0.3**2 + 0.7**2)]]
                    tier_rx2 = [t[0] for t in tiers]
                    per_l_cands: list[list[tuple[int, float]]] = []
                    for lid in range(2):
                        cands: list[tuple[int, float]] = []
                        if tie_mode == "gud":
                            for assign in itertools.product(range(len(tiers)), repeat=2):
                                if len(set(assign)) > max_k:
                                    continue
                                r_b = 12 if len(set(assign)) > 1 else 0
                                tb = 16384 + sum(3 * _UNIT * tier_rx2[t] for t in assign) + r_b
                                loss = sum(
                                    p_by_l[lid][e] * sum(h_fn(lid, e, ri, tier_rx2[assign[e]], 0) * ((1.0 / 3.0) / m_r[ri]) for ri in range(3))
                                    for e in range(2)
                                )
                                cands.append((tb, loss))
                        else:
                            for g_asg in itertools.product(range(len(tiers)), repeat=2):
                                for d_asg in itertools.product(range(len(tiers)), repeat=2):
                                    if len(set(g_asg) | set(d_asg)) > max_k:
                                        continue
                                    r_b = (8 if len(set(g_asg)) > 1 else 0) + (4 if len(set(d_asg)) > 1 else 0)
                                    tb = 16384 + sum(2 * _UNIT * tier_rx2[t] for t in g_asg) + sum(_UNIT * tier_rx2[t] for t in d_asg) + r_b
                                    loss = sum(
                                        p_by_l[lid][e] * (
                                            h_fn(lid, e, 0, tier_rx2[g_asg[e]], 0) * ((1.0 / 3.0) / m_r[0])
                                            + h_fn(lid, e, 1, tier_rx2[g_asg[e]], 0) * ((1.0 / 3.0) / m_r[1])
                                            + h_fn(lid, e, 2, tier_rx2[d_asg[e]], 0) * ((1.0 / 3.0) / m_r[2])
                                        )
                                        for e in range(2)
                                    )
                                    cands.append((tb, loss))
                        per_l_cands.append(cands)
                    for b0, l0 in per_l_cands[0]:
                        for b1, l1 in per_l_cands[1]:
                            if b0 + b1 <= cap_b and l0 + l1 < best_bf:
                                best_bf = l0 + l1
                    # Evaluate recipe loss
                    dp_loss = 0.0
                    for lid in range(2):
                        ls = rec["layers"][str(lid)]
                        for ri, role in enumerate(_ROLES):
                            if ls["mode"] == "whole_layer":
                                rx2s = [int(rec["sources"][ls["source"]]["bpw_x2"])] * 2
                            elif isinstance(ls["projections"][role], str):
                                rx2s = [int(rec["sources"][ls["projections"][role]]["bpw_x2"])] * 2
                            else:
                                rx2s = decode_u8_b64(ls["projections"][role]["expert_bpw_x2_b64"], expected_len=2)
                            for e in range(2):
                                dp_loss += p_by_l[lid][e] * h_fn(lid, e, ri, rx2s[e], 0) * ((1.0 / 3.0) / m_r[ri])
                    self.assertAlmostEqual(dp_loss, best_bf, places=3)

    def test_pinned_hf_source_preserves_repo_id(self) -> None:
        tiers = [(4, 0), (6, 0)]
        idx = _mk_index(1, 2, tiers, lambda lid, e, r, rx2, cb: (1.0 + e) * (2.0 ** (-0.5 * rx2)), source_kind="hf")
        cap_b = 16384 + 3 * 2 * _UNIT * 5 + 64
        rec = plan_exact_per_expert_mix(idx, target_bytes=cap_b, tie_mode="gud", max_k=2, allow_local=False)
        for sk, src in rec["sources"].items():
            self.assertEqual(src["source_kind"], "hf")
            self.assertEqual(src["repo_id"], f"tester/model-{sk}")
        validate_recipe_doc(rec, allow_local=False)

    def test_can_fuse_gu_requires_shared_signs_including_whole_layer(self) -> None:
        tiers = [(4, 0), (6, 0)]
        idx_no_signs = _mk_index(
            1, 2, tiers, lambda lid, e, r, rx2, cb: (1.0 + e) * (2.0 ** (-0.5 * rx2)), gu_signs_shared=False
        )
        cap_unif = 16384 + 3 * 2 * _UNIT * 4
        rec_unif = plan_exact_per_expert_mix(idx_no_signs, target_bytes=cap_unif, tie_mode="gud", max_k=2)
        self.assertEqual(rec_unif["layers"]["0"]["mode"], "whole_layer")
        self.assertFalse(rec_unif["can_fuse_gu"])
        with self.assertRaisesRegex(ValueError, "shared gate/up signs"):
            verify_recipe_can_fuse_gu(rec_unif)

    def test_equal_bpw_codebooks_preserve_expert_preferences(self) -> None:
        # Equal-bpw (8, 1) vs (8, 2): expert 0 prefers cb=1, expert 1 prefers cb=2
        iso = isotonic_nonincreasing_by_rate([0.02, 0.08], [8, 8])
        self.assertEqual(iso, [0.02, 0.08])

        def h_fn(lid: int, e: int, r: int, rx2: int, cb: int) -> float:
            if e == 0:
                return 0.01 if cb == 1 else 0.08
            return 0.08 if cb == 1 else 0.01

        idx = _mk_index(1, 2, [(8, 1), (8, 2)], h_fn)
        cap_b = 16384 + 3 * 2 * _UNIT * 8 + 64
        rec = plan_exact_per_expert_mix(idx, target_bytes=cap_b, tie_mode="gud", max_k=2)
        cbs = decode_u8_b64(rec["layers"]["0"]["projections"]["gate_proj"]["expert_codebook_id_b64"], expected_len=2)
        self.assertEqual(cbs, [1, 2])

    def test_fp8_ple_local_indexing_stats_and_strict_ple_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src_dir = root / "q40_fp8_ple"
            src_dir.mkdir()
            _write_minimal_utq_moe_shard(src_dir / "model-utq-L000.safetensors", layer_id=0, rx2=8, cb=2, share_gu_signs=True)
            # Verbatim official FP8 PLE shard + FP8 PLE tail shard (non-'passthrough' filenames!)
            ple_pfx = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
            write_aligned_safetensors_streaming(
                src_dir / "model-00001-of-00031.safetensors",
                [TensorWriteSpec(f"{ple_pfx}.shard_0.weight", "F8_E4M3", [4, 8], b"\x00" * 32)],
                metadata={},
            )
            write_aligned_safetensors_streaming(
                src_dir / "model-utq-ple-fp8-tail.safetensors",
                [TensorWriteSpec(f"{ple_pfx}.weight_scale", "F32", [], struct.pack("<f", 1.0))],
                metadata={},
            )
            stats = compute_source_stats(src_dir)
            self.assertIn("0", stats["layers"])
            idx_path = root / "utq_index.json"
            idx_doc = build_utq_index([src_dir], out_path=idx_path, base_model="tester/SyntheticMoE")
            self.assertTrue(idx_doc["sources"][0]["shards"]["0"]["gu_signs_shared"])

            # Strict PLE validation rejects ambiguous layouts: sharded+unsharded, 1D table, competing scales
            errs_both: list[str] = []
            _validate_ple_group_headers(
                {
                    f"{ple_pfx}.shard_0.weight": {"dtype": "F8_E4M3", "shape": [4, 8]},
                    f"{ple_pfx}.weight": {"dtype": "F8_E4M3", "shape": [4, 8]},
                    f"{ple_pfx}.weight_scale": {"dtype": "F32", "shape": []},
                },
                expected_split_parts=1,
                declared_ple_dtype="float8_e4m3fn",
                errors=errs_both,
            )
            self.assertTrue(any("ambiguous PLE layout" in e for e in errs_both), errs_both)

            errs_1d: list[str] = []
            _validate_ple_group_headers(
                {
                    f"{ple_pfx}.shard_0.weight": {"dtype": "F8_E4M3", "shape": [32]},
                    f"{ple_pfx}.weight_scale": {"dtype": "F32", "shape": []},
                    f"{ple_pfx}.weight_scale_inv": {"dtype": "F32", "shape": []},
                },
                expected_split_parts=1,
                declared_ple_dtype="float8_e4m3fn",
                errors=errs_1d,
            )
            self.assertTrue(any("2D positive shape" in e for e in errs_1d), errs_1d)
            self.assertTrue(any("competing/unsupported scale" in e for e in errs_1d), errs_1d)

            # Distinct --ple-dir notices are preserved without clobbering base notices
            ple_dir = root / "ple_donor"
            out_dir = root / "out_dir"
            ple_dir.mkdir()
            out_dir.mkdir()
            (out_dir / "LICENSE").write_text("base apache license\n", encoding="utf-8")
            (ple_dir / "LICENSE").write_text("ple donor custom license\n", encoding="utf-8")
            (ple_dir / "NOTICE").write_text("ple donor notice\n", encoding="utf-8")
            added = bundle_ple_donor_notices(ple_dir, out_dir, existing_notices=["LICENSE"])
            self.assertEqual(sorted(added), ["NOTICE", "PLE_LICENSE"])
            self.assertEqual((out_dir / "LICENSE").read_text(encoding="utf-8"), "base apache license\n")

    def test_dense_carrier_to_hf_rejected_and_compat_enforced(self) -> None:
        args = argparse.Namespace(
            recipe="r.json",
            output=None,
            to_hf="owner/repo",
            public=False,
            no_resume=False,
            no_finalize=False,
            dense_carrier="/tmp/carrier",
            dry_run=True,
            base_dir=None,
            json=False,
        )
        with self.assertRaisesRegex(CliUsageError, "--dense-carrier"):
            _cmd_mix(args)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            s4 = root / "s4"
            s6 = root / "s6"
            bad_carrier = root / "bad_carrier"
            out_d = root / "mix_out"
            for d in (s4, s6, bad_carrier):
                d.mkdir()
            _write_minimal_utq_moe_shard(s4 / "model-utq-L000.safetensors", layer_id=0, rx2=4, cb=0, seed=42)
            _write_minimal_utq_moe_shard(s6 / "model-utq-L000.safetensors", layer_id=0, rx2=6, cb=0, seed=42)
            _write_minimal_utq_moe_shard(bad_carrier / "model-utq-L000.safetensors", layer_id=0, rx2=6, cb=0, seed=999)
            idx_doc = build_utq_index([s4, s6], out_path=root / "idx.json", base_model="tester/SyntheticMoE")
            rec = {
                "schema_version": "utq.recipe.v1",
                "base_model": "tester/SyntheticMoE",
                "compat_fingerprint": idx_doc["compat_fingerprint"],
                "author": "local",
                "granularity": "expert",
                "sources": {s["key"]: {k: v for k, v in s.items() if k in ("source_kind", "local_dir", "bpw_x2", "codebook_id", "shards")} for s in idx_doc["sources"]},
                "layers": {
                    "0": {
                        "mode": "per_expert",
                        "num_experts": 2,
                        "projections": {
                            r: {"expert_bpw_x2_b64": "BAY=", "expert_codebook_id_b64": "AAA="} for r in _ROLES
                        },
                    }
                },
            }
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                mix_from_recipe(rec, out_d, finalize=False, dense_carrier_dir=bad_carrier)

    def test_trace_3tuple_router_uses_actual_outputs_not_softmax_logits(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from utq.index.trace import trace_router_profile

        class _FakeGate(torch.nn.Module):
            def forward(self, x: Any) -> tuple[Any, Any, Any]:
                # Raw logits favor experts [0, 1], but actual router picks [0, 2]!
                logits = torch.tensor([[10.0, 9.0, -5.0]], dtype=torch.float32)
                weights = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
                indices = torch.tensor([[0, 2]], dtype=torch.long)
                return logits, weights, indices

        class _FakeModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = argparse.Namespace(num_experts_per_tok=2, num_experts=3)
                self.layers = torch.nn.ModuleList([torch.nn.Module()])
                self.layers[0].mlp = torch.nn.Module()
                self.layers[0].mlp.gate = _FakeGate()

            def forward(self, input_ids: Any, use_cache: bool = False) -> None:
                self.layers[0].mlp.gate(input_ids.float())

        class _FakeTok:
            chat_template = None
            bos_token = None

            def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
                return {"input_ids": torch.tensor([[1, 2]], dtype=torch.long)}

        import types
        import unittest.mock as mock

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeTok())  # type: ignore[attr-defined]
        fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeModel())  # type: ignore[attr-defined]
        with tempfile.TemporaryDirectory() as td:
            pfile = pathlib.Path(td) / "prompts.jsonl"
            pfile.write_text(json.dumps({"text": "hello"}) + "\n", encoding="utf-8")
            with mock.patch.dict(sys.modules, {"transformers": fake_tf}):
                prof = trace_router_profile(td, pfile, out_path=pathlib.Path(td) / "prof.json", device="cpu", max_docs=1)
        l0 = prof["layers"]["0"]
        self.assertAlmostEqual(l0["routing_weight_sq_sum_f64"][0], 0.36, places=5)
        self.assertEqual(l0["routing_weight_sq_sum_f64"][1], 0.0)
        self.assertAlmostEqual(l0["routing_weight_sq_sum_f64"][2], 0.16, places=5)
        self.assertEqual(decode_u32_b64(l0["expert_hits_u32_b64"], expected_len=3), [1, 0, 1])

    def test_differing_dense_rates_exact_budget_vs_materialized_bytes(self) -> None:
        """Exact DP charges actual selected shard or dense carrier plus base_components."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            s4_dir = root / "s4_dense4"
            s8_dir = root / "s8_dense6"
            for d in (s4_dir, s8_dir):
                d.mkdir()
            # Build 2-layer synthetic shards where tier r8 has +65536 B larger colocated dense tensor per layer!
            for lid in (0, 1):
                for dd, rx2, cb, dense_rx2 in ((s4_dir, 4, 0, 8), (s8_dir, 8, 2, 12)):
                    e_dim, n_rt, n_cb = 2, 1, 16
                    nw = 4 * rx2
                    specs: list[TensorWriteSpec] = []
                    rate_map: dict[str, int] = {}
                    cb_map: dict[str, int] = {}
                    orig_shapes: dict[str, list[int]] = {}
                    su_alias: dict[str, str] = {}
                    base_pfx = f"model.layers.{lid}.mlp.experts"
                    su_bytes = struct.pack("<8I", *([0xA5A5A5A5] * 8))
                    for role in _ROLES:
                        pfx = f"{base_pfx}.{role}"
                        specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, nw], b"\x11" * (e_dim * n_rt * n_cb * nw * 4)))
                        specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, 32], struct.pack(f"<{e_dim * 32}f", *([1.0] * (e_dim * 32)))))
                        if role == "up_proj":
                            su_alias[pfx] = f"{base_pfx}.gate_proj.signs"
                        else:
                            specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", [e_dim, 4], su_bytes))
                        rate_map[pfx] = rx2
                        cb_map[pfx] = cb
                        orig_shapes[pfx] = [e_dim, 32, 128]
                    # Colocated dense tensor whose size differs by +65536 B between r4 (dense_rx2=8, cb=2) and r8 (dense_rx2=12, cb=2)
                    dpfx = f"model.layers.{lid}.self_attn.q_proj"
                    dnw = 4 * dense_rx2
                    d_rt, d_cb = 2, 128  # 2 * 128 * (4*4) * 4 = 16384 * 4 = 65536 B difference between rx2=8 and 12
                    specs.append(TensorWriteSpec(f"{dpfx}.trellis", "U32", [d_rt, d_cb, dnw], b"\x22" * (d_rt * d_cb * dnw * 4)))
                    specs.append(TensorWriteSpec(f"{dpfx}.scales", "F32", [d_rt * 32], struct.pack(f"<{d_rt * 32}f", *([1.0] * (d_rt * 32)))))
                    specs.append(TensorWriteSpec(f"{dpfx}.signs", "U32", [d_cb // 4], struct.pack(f"<{d_cb // 4}I", *([0x5A5A5A5A] * (d_cb // 4)))))
                    rate_map[dpfx] = dense_rx2
                    cb_map[dpfx] = 2
                    orig_shapes[dpfx] = [d_rt * 32, d_cb * 8]
                    meta = {
                        "schema_version": "utq.v1", "min_reader_version": "1", "layer_idx": str(lid),
                        "mul_const": "0x6B859E4D", "bit_order": "lsb_ring",
                        "codebook_map_json": json.dumps(cb_map),
                        "bpw_x2_map_json": json.dumps(rate_map), "signs_alias_json": json.dumps(su_alias),
                        "orig_shapes_json": json.dumps(orig_shapes), "model_fingerprint": "f" * 64,
                        "weight_content_fp": "e" * 64, "seed": "42", "rot_out": "false", "tail_bite": "true",
                        "signs_dtype": "packed_1bit_u32", "tile_shape": "32x8", "hadamard_block": "128",
                        "scale_factor": "128.0",
                    }
                    write_aligned_safetensors_streaming(dd / f"model-utq-L{lid:03d}.safetensors", specs, metadata=meta)

            compute_source_stats(s4_dir)
            compute_source_stats(s8_dir)
            idx_doc = build_utq_index([s4_dir, s8_dir], out_path=root / "idx.json", base_model="tester/DiffDenseMoE")
            # Override stats so r8 is strictly lower error than r4
            for lid in ("0", "1"):
                for sk, err_val in (("r4_cb0", 0.5), ("r8_cb2", 0.1)):
                    for r in _ROLES:
                        idx_doc["source_stats"][sk][lid]["projections"][r]["h_err_f16_b64"] = encode_f16_b64([err_val, err_val * 0.5])
            idx_doc.pop("index_sha256", None)

            s8_sum = sum((s8_dir / f"model-utq-L{lid:03d}.safetensors").stat().st_size for lid in (0, 1))
            s4_sum = sum((s4_dir / f"model-utq-L{lid:03d}.safetensors").stat().st_size for lid in (0, 1))
            # Each layer differs by +16384 B dense + +6144 B MoE trellis = +22528 B/layer (+45056 B total)
            self.assertEqual(s8_sum - s4_sum, 2 * (16384 + 6144))

            # 1. Without base_components: labels routed_shards_only + emits warning; rejects require_complete_budget=True
            with self.assertRaisesRegex(ValueError, "base_components"):
                plan_exact_per_expert_mix(idx_doc, target_bytes=s8_sum, tie_mode="gud", max_k=2, require_complete_budget=True)
            rec_no_base = plan_exact_per_expert_mix(idx_doc, target_bytes=s8_sum - 1024, tie_mode="gud", max_k=2)
            self.assertEqual(rec_no_base["budget_scope"], "routed_shards_only")
            self.assertTrue(any("layer shard bytes only" in w for w in rec_no_base.get("warnings") or []))
            # Must NOT pick all-r8 because s8_sum exceeds cap by 1024 B (previously underestimated dense by 131072 B!)
            self.assertLessEqual(rec_no_base["estimated_total_bytes"], s8_sum - 1024)
            self.assertFalse(
                all(ls["mode"] == "whole_layer" and ls["source"] == "r8_cb2" for ls in rec_no_base["layers"].values())
            )

            # 2. With base_components (exact resident_bytes): charges selected whole shards + fixed base components!
            fixed_base = 100_000
            idx_with_base = json.loads(json.dumps(idx_doc))
            idx_with_base["base_components"] = {
                "lm_head_and_passthrough": {
                    "default_variant": "standard",
                    "variants": {"standard": {"resident_gib": fixed_base / (1 << 30), "resident_bytes": fixed_base}},
                }
            }
            # Exact cap for all-r8 + fixed_base -> succeeds and matches materialized whole-layer shard sum + fixed_base!
            rec_all8 = plan_exact_per_expert_mix(idx_with_base, target_bytes=s8_sum + fixed_base, tie_mode="gud", max_k=2, require_complete_budget=True)
            self.assertEqual(rec_all8["budget_scope"], "total_resident")
            self.assertEqual(rec_all8["estimated_total_bytes"], s8_sum + fixed_base)
            out_wl = root / "mat_wl"
            mix_from_recipe(rec_all8, out_wl, finalize=False)
            mat_wl_bytes = sum((out_wl / f"model-utq-L{lid:03d}.safetensors").stat().st_size for lid in (0, 1))
            self.assertEqual(mat_wl_bytes + fixed_base, rec_all8["estimated_total_bytes"])

            # Mixed budget with dense_carrier_dir=s4_dir -> materialized bytes + fixed_base <= target_bytes!
            mid_cap = s4_sum + fixed_base + (s8_sum - s4_sum) // 2
            rec_mid = plan_exact_per_expert_mix(
                idx_with_base, target_bytes=mid_cap, tie_mode="gud", max_k=2, dense_carrier_dir=s4_dir, require_complete_budget=True
            )
            self.assertLessEqual(rec_mid["estimated_total_bytes"], mid_cap)
            out_mid = root / "mat_mid"
            mix_from_recipe(rec_mid, out_mid, finalize=False, dense_carrier_dir=s4_dir)
            mat_mid_bytes = sum((out_mid / f"model-utq-L{lid:03d}.safetensors").stat().st_size for lid in (0, 1))
            self.assertLessEqual(mat_mid_bytes + fixed_base, mid_cap)

    def test_domain_fail_closed_and_distinct_blends(self) -> None:
        """Unknown or incomplete --domain profiles fail closed; valid blends diverge."""
        tiers = [(4, 0), (6, 0)]
        idx = _mk_index(2, 2, tiers, lambda lid, e, r, rx2, cb: 1.0 * (2.0 ** (-0.5 * rx2)))
        # Add two distinct domain profiles: 'code' favors expert 0; 'math' favors expert 1
        idx["domain_profiles"] = {
            "code": {
                "layers": {
                    "0": {"num_experts": 2, "routing_weight_sq_sum_f64": [0.95, 0.05]},
                    "1": {"num_experts": 2, "routing_weight_sq_sum_f64": [0.95, 0.05]},
                }
            },
            "math": {
                "layers": {
                    "0": {"num_experts": 2, "routing_weight_sq_sum_f64": [0.05, 0.95]},
                    "1": {"num_experts": 2, "routing_weight_sq_sum_f64": [0.05, 0.95]},
                }
            },
            "broken": {
                "layers": {
                    "0": {"num_experts": 2, "routing_weight_sq_sum_f64": [0.5, 0.5]},
                    # missing layer "1"
                }
            },
        }
        # Non-saturated mid budget: enough to upgrade exactly 2 of 4 experts (1 per layer)
        min_b = 2 * (16384 + 3 * 2 * _UNIT * 4)
        mid_b = min_b + 2 * 3 * _UNIT * 2 + 128

        # Missing single domain -> ValueError naming available profiles
        with self.assertRaisesRegex(ValueError, "toolz.*code.*math"):
            plan_exact_per_expert_mix(idx, target_bytes=mid_b, tie_mode="gud", max_k=2, domain="toolz")

        # Partially missing blend -> ValueError (never silently collapses to 'code' only!)
        with self.assertRaisesRegex(ValueError, "toolz"):
            plan_exact_per_expert_mix(idx, target_bytes=mid_b, tie_mode="gud", max_k=2, domain="0.7:code,0.3:toolz")

        # Incomplete layer coverage -> ValueError
        with self.assertRaisesRegex(ValueError, "incomplete"):
            plan_exact_per_expert_mix(idx, target_bytes=mid_b, tie_mode="gud", max_k=2, domain="broken")

        # Valid distinct blends on non-saturated budget -> distinct recipes favoring opposite experts!
        rec_code = plan_exact_per_expert_mix(idx, target_bytes=mid_b, tie_mode="gud", max_k=2, domain="code")
        rec_math = plan_exact_per_expert_mix(idx, target_bytes=mid_b, tie_mode="gud", max_k=2, domain="math")
        self.assertNotEqual(rec_code["recipe_sha256"], rec_math["recipe_sha256"])
        code_r0 = decode_u8_b64(rec_code["layers"]["0"]["projections"]["gate_proj"]["expert_bpw_x2_b64"], expected_len=2)
        math_r0 = decode_u8_b64(rec_math["layers"]["0"]["projections"]["gate_proj"]["expert_bpw_x2_b64"], expected_len=2)
        self.assertEqual(code_r0, [6, 4])
        self.assertEqual(math_r0, [4, 6])

    def test_index_stats_paired_utq_ref_and_hessian_dir(self) -> None:
        """--hessian-dir requires a compatible --ref-dir UTQ tier and scores cleanly."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src_low = root / "low"
            src_hi = root / "hi"
            h_dir = root / "hessians"
            for d in (src_low, src_hi, h_dir):
                d.mkdir()
            _write_minimal_utq_moe_shard(src_low / "model-utq-L000.safetensors", layer_id=0, rx2=4, cb=0)
            _write_minimal_utq_moe_shard(src_hi / "model-utq-L000.safetensors", layer_id=0, rx2=8, cb=2)
            with self.assertRaisesRegex(ValueError, "hessian_dir requires high_ref_dir"):
                compute_source_stats(src_low, hessian_dir=h_dir)
            try:
                import torch
            except ImportError:
                return
            eye = torch.eye(128, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
            torch.save({"gate_up": eye, "down": eye}, str(h_dir / "layer_000.pt"))
            st = compute_source_stats(src_low, high_ref_dir=src_hi, hessian_dir=h_dir, out_path=root / "stats.json")
            self.assertEqual(st["metric_source"], "hessian_weighted_error")
            self.assertIn("0", st["layers"])
            self.assertEqual(sorted(st["layers"]["0"]["projections"].keys()), sorted(_ROLES))


if __name__ == "__main__":
    unittest.main()
