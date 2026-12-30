# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unhashed exact K=2/K=3 fused-gate_up DP planner, trace.py fixes, and Option A carrier resume."""
from __future__ import annotations

import itertools
import json
import pathlib
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.enc_common import (  # noqa: E402
    collect_encoder_provenance_files,
    cuda_encoder_source_tag,
    metal_encoder_source_tag,
)
from utq.index import (  # noqa: E402
    collect_router_stats_from_tensors,
    isotonic_nonincreasing,
    mix_from_recipe,
    plan_exact_per_expert_mix,
    verify_recipe_can_fuse_gu,
)
from utq.index.trace import _load_prompts, _render_prompt_item  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    decode_f16_b64,
    decode_u32_b64,
    decode_u8_b64,
    encode_f16_b64,
    encode_u32_b64,
    encode_u8_b64,
    finalize_utq_dir,
    validate_recipe_doc,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)

_ROLES = ("gate_proj", "up_proj", "down_proj")
_UNIT_PER_RX2 = 4096  # exact trellis bytes per expert per +1 bpw_x2


def _make_synthetic_index(
    n_layers: int,
    n_experts: int,
    tiers: list[tuple[int, int]],
    h_err_fn: Any,
    *,
    hits_by_layer: dict[int, list[int]] | None = None,
    shard_ov_bytes: int = 16384,
    gu_signs_shared: bool | None = True,
) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}
    for rx2, cb in tiers:
        sk = f"r{rx2}_cb{cb}"
        shards: dict[str, Any] = {}
        stats_layers: dict[str, Any] = {}
        for lid in range(n_layers):
            tbe = _UNIT_PER_RX2 * rx2
            sz = shard_ov_bytes + 3 * n_experts * tbe
            s_ent: dict[str, Any] = {
                "filename": f"model-utq-L{lid:03d}.safetensors",
                "size_bytes": sz,
                "num_experts": n_experts,
                "projection_roles": list(_ROLES),
            }
            if gu_signs_shared is not None:
                s_ent["gu_signs_shared"] = gu_signs_shared
            shards[str(lid)] = s_ent
            projs: dict[str, Any] = {}
            for ri, role in enumerate(_ROLES):
                errs = [float(h_err_fn(lid, e, ri, rx2)) for e in range(n_experts)]
                p_entry: dict[str, Any] = {
                    "num_experts": n_experts,
                    "bpw_x2": rx2,
                    "codebook_id": cb,
                    "trellis_bytes_per_expert": tbe,
                    "shape": [n_experts, 32, 128],
                    "h_err_f16_b64": encode_f16_b64(errs),
                }
                if hits_by_layer is not None and lid in hits_by_layer:
                    p_entry["expert_hits_u32_b64"] = encode_u32_b64(hits_by_layer[lid])
                projs[role] = p_entry
            stats_layers[str(lid)] = {"projections": projs}
        sources.append({
            "key": sk,
            "source_kind": "local",
            "local_dir": f"/nonexistent/{sk}",
            "bpw_x2": rx2,
            "codebook_id": cb,
            "metric_source": "hessian_weighted_error",
            "shards": shards,
        })
        source_stats[sk] = stats_layers
    return {
        "schema_version": "utq.index.v1",
        "base_model": "org/SyntheticMoE",
        "compat_fingerprint": "a" * 64,
        "author": "tester",
        "stats_metric_source": "hessian_weighted_error",
        "sources": sources,
        "source_stats": source_stats,
    }


def _brute_force_exact_opt(
    index_doc: dict[str, Any],
    recipe: dict[str, Any],
    router_profile: dict[str, Any],
    *,
    tie_mode: str,
    max_k: int,
    target_bytes: int,
) -> float:
    """Exhaustive brute-force reference oracle for tiny instances."""
    sources = sorted(index_doc["sources"], key=lambda d: (int(d["bpw_x2"]), int(d["codebook_id"])))
    skeys = [s["key"] for s in sources]
    rx2s = [int(s["bpw_x2"]) for s in sources]
    n_t = len(sources)
    n_l = len(recipe["layers"])
    n_e = int(index_doc["source_stats"][skeys[0]]["0"]["projections"]["gate_proj"]["num_experts"])
    marginals = [float(m) for m in recipe["role_marginals"]]
    h_star: list[list[list[list[float]]]] = []
    p_all: list[list[float]] = []
    fixed_ov = 0
    for l_idx in range(n_l):
        lk = str(l_idx)
        raw_p = router_profile["layers"][lk]["routing_weight_sq_sum_f64"]
        sp = sum(raw_p)
        p_all.append([v / sp for v in raw_p])
        fixed_ov += int(sources[0]["shards"][lk]["size_bytes"]) - 3 * n_e * _UNIT_PER_RX2 * rx2s[0]
        l_h: list[list[list[float]]] = []
        for e in range(n_e):
            e_h: list[list[float]] = []
            for role in _ROLES:
                curve = [
                    float(decode_f16_b64(index_doc["source_stats"][sk][lk]["projections"][role]["h_err_f16_b64"], expected_len=n_e)[e])
                    for sk in skeys
                ]
                e_h.append(isotonic_nonincreasing(curve))
            l_h.append(e_h)
        h_star.append(l_h)

    subsets = [
        sub for k in range(1, min(max_k, n_t) + 1) for sub in itertools.combinations(range(n_t), k)
    ]
    # Enumerate all per-layer feasible (bytes, loss) pairs
    layer_opts: list[list[tuple[int, float]]] = []
    for l_idx in range(n_l):
        best_by_b: dict[int, float] = {}
        for sub in subsets:
            n_units = n_e if tie_mode == "gud" else 2 * n_e
            for assign in itertools.product(sub, repeat=n_units):
                if tie_mode == "gud":
                    g_ts = u_ts = d_ts = assign
                else:
                    g_ts = u_ts = assign[:n_e]
                    d_ts = assign[n_e:]
                b_tr = _UNIT_PER_RX2 * (
                    sum(rx2s[t] for t in g_ts) + sum(rx2s[t] for t in u_ts) + sum(rx2s[t] for t in d_ts)
                )
                loss = 0.0
                for e in range(n_e):
                    pe = p_all[l_idx][e]
                    loss += pe * (
                        h_star[l_idx][e][0][g_ts[e]] / (3.0 * marginals[0])
                        + h_star[l_idx][e][1][u_ts[e]] / (3.0 * marginals[1])
                        + h_star[l_idx][e][2][d_ts[e]] / (3.0 * marginals[2])
                    )
                if b_tr not in best_by_b or loss < best_by_b[b_tr]:
                    best_by_b[b_tr] = loss
        layer_opts.append(sorted(best_by_b.items()))

    cap_tr = target_bytes - fixed_ov
    best_loss = 1e300
    for combo in itertools.product(*layer_opts):
        if sum(b for b, _ in combo) <= cap_tr:
            tot_l = sum(ls for _, ls in combo)
            if tot_l < best_loss:
                best_loss = tot_l
    return best_loss


def _eval_recipe_loss(
    index_doc: dict[str, Any],
    recipe: dict[str, Any],
    router_profile: dict[str, Any],
) -> float:
    sources = sorted(index_doc["sources"], key=lambda d: (int(d["bpw_x2"]), int(d["codebook_id"])))
    skeys = [s["key"] for s in sources]
    pair_to_ti = {(int(s["bpw_x2"]), int(s["codebook_id"])): i for i, s in enumerate(sources)}
    sk_to_ti = {s["key"]: i for i, s in enumerate(sources)}
    marginals = [float(m) for m in recipe["role_marginals"]]
    n_e = int(index_doc["source_stats"][skeys[0]]["0"]["projections"]["gate_proj"]["num_experts"])
    tot = 0.0
    for lk, lspec in recipe["layers"].items():
        raw_p = router_profile["layers"][lk]["routing_weight_sq_sum_f64"]
        sp = sum(raw_p)
        p_l = [v / sp for v in raw_p]
        for ri, role in enumerate(_ROLES):
            if lspec["mode"] == "whole_layer":
                ts = [sk_to_ti[lspec["source"]]] * n_e
            else:
                ps = lspec["projections"][role]
                if isinstance(ps, str):
                    ts = [sk_to_ti[ps]] * n_e
                else:
                    rs = decode_u8_b64(ps["expert_bpw_x2_b64"], expected_len=n_e)
                    cs = decode_u8_b64(ps["expert_codebook_id_b64"], expected_len=n_e)
                    ts = [pair_to_ti[(r, c)] for r, c in zip(rs, cs)]
            for e in range(n_e):
                curve = isotonic_nonincreasing([
                    float(decode_f16_b64(index_doc["source_stats"][sk][lk]["projections"][role]["h_err_f16_b64"], expected_len=n_e)[e])
                    for sk in skeys
                ])
                tot += p_l[e] * curve[ts[e]] / (3.0 * marginals[ri])
    return tot


class TestExactPerExpertPlanner(unittest.TestCase):
    def test_price_curve_removes_multiple_dominated_tiers(self) -> None:
        from utq.index._exact_lagrangian import _curve

        curve = _curve([[12.0, 9.0, 7.0, 0.0]], (0, 1, 2, 3), [0, 1, 2, 3], 0)
        self.assertEqual(curve.events, [(0, 3)])
        self.assertEqual(curve.prices, [-4.0])

    def test_large_budget_solver_bounds_and_tier_count(self) -> None:
        tiers = [(3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 1)]
        idx = _make_synthetic_index(
            40, 256, tiers, lambda layer, e, role, rx2: (1 + e / 128 + layer / 100 + role / 2) * 2.0 ** -rx2
        )
        for shard in idx["sources"][3]["shards"].values():
            shard["size_bytes"] += 53
        fixed = 1 << 30
        target = fixed + 40 * (16384 + 3 * 256 * _UNIT_PER_RX2 * 5) + 30_000_000
        start = time.perf_counter()
        rec = plan_exact_per_expert_mix(idx, target_bytes=target, fixed_non_routed_bytes=fixed, max_k=2)
        self.assertLess(time.perf_counter() - start, 2.0)
        self.assertEqual(rec["planner"], "lagrangian")
        self.assertTrue(rec["can_fuse_gu"])
        self.assertTrue(verify_recipe_can_fuse_gu(rec))
        validate_recipe_doc(rec)
        self.assertIn("recipe_sha256", rec)
        used = fixed
        for layer in rec["layers"].values():
            active = set()
            projections = [layer["source"]] * 3 if "source" in layer else layer["projections"].values()
            for proj in projections:
                if isinstance(proj, str):
                    src = rec["sources"][proj]
                    rates = [src["bpw_x2"]] * 256
                    codes = [src["codebook_id"]] * 256
                else:
                    rates = decode_u8_b64(proj["expert_bpw_x2_b64"], expected_len=256)
                    codes = decode_u8_b64(proj["expert_codebook_id_b64"], expected_len=256)
                    used += 2 * 256
                active.update(zip(rates, codes))
                used += sum(rates) * _UNIT_PER_RX2
            self.assertLessEqual(len(active), 2)
            used += 16384 + (53 if (6, 0) in active else 0)
        self.assertEqual(used, rec["estimated_total_bytes"])
        self.assertLessEqual(used, target)
        self.assertLess(target - used, 3 * _UNIT_PER_RX2)

    def test_lagrangian_discrete_top_off_and_ragged_metadata(self) -> None:
        from utq.index._exact_lagrangian import solve_lagrangian

        # Identical marginal gains put all experts at the same price breakpoint.
        for mode, mults in (("gu", [2] * 4 + [1] * 4), ("gud", [3] * 4)):
            for k in (1, 2, 3):
                with self.subTest(mode=mode, k=k):
                    rows = [[4.0 * m, 2.0 * m, 1.0 * m] for m in mults]
                    subsets = list(itertools.combinations(range(3), k))
                    cap = 1200 + 7 + 600 + 24 + 7
                    result, extras = solve_lagrangian(
                        [rows] * 2, [mults] * 2, 100, [4, 5, 6], [[0, 7, 17]] * 2,
                        subsets, cap, mode, True,
                    )
                    used = sum(extras)
                    for ts, extra in zip(result, extras):
                        self.assertLessEqual(len(set(ts)), k)
                        self.assertEqual(extra, max([0, 7, 17][t] for t in ts))
                        used += sum(m * t * 100 for m, t in zip(mults, ts))
                        if mode == "gud":
                            used += 24 * (len(set(ts)) > 1)
                        else:
                            used += 16 * (len(set(ts[:4])) > 1) + 8 * (len(set(ts[4:])) > 1)
                    self.assertLessEqual(used, cap)
                    self.assertGreaterEqual(used, 1207 if k == 1 else 1800)

    def test_exact_dp_matches_brute_force_gu_and_gud_k2_k3(self) -> None:
        tiers = [(4, 0), (5, 0), (6, 0), (8, 1)]
        # Non-trivial asymmetric per-layer, per-expert, per-role error curves
        def h_fn(lid: int, e: int, ri: int, rx2: int) -> float:
            role_scale = (1.0, 1.3, 4.5)[ri]
            exp_scale = 1.0 + 0.6 * e + 0.35 * lid
            return role_scale * exp_scale * (2.0 ** (-0.42 * rx2))

        idx = _make_synthetic_index(2, 3, tiers, h_fn)
        rprof = collect_router_stats_from_tensors(
            {
                0: [([0, 1, 2], [0.7, 0.2, 0.1]), ([0, 2], [0.8, 0.2])],
                1: [([1, 2], [0.65, 0.35]), ([0, 1], [0.3, 0.7])],
            },
            {0: 3, 1: 3},
            base_model="org/SyntheticMoE",
            tokens_traced=4,
            docs_traced=2,
        )
        # Mid-range integer byte cap (~5.5 bpw average)
        min_b = 2 * (16384 + 3 * 3 * _UNIT_PER_RX2 * 4)
        cap_b = min_b + 17 * _UNIT_PER_RX2

        for tie_mode in ("gu", "gud"):
            for max_k in (2, 3):
                with self.subTest(tie_mode=tie_mode, max_k=max_k):
                    rec = plan_exact_per_expert_mix(
                        idx,
                        target_bytes=cap_b,
                        tie_mode=tie_mode,
                        max_k=max_k,
                        router_profile=rprof,
                        rare_prior=0.0, protect_early_layers=0,
                        role_weights=dict.fromkeys(("gate_proj", "up_proj", "down_proj"), 1.0),
                        include_ragged_u8_overhead=False,
                    )
                    self.assertTrue(rec["can_fuse_gu"])
                    self.assertTrue(verify_recipe_can_fuse_gu(rec))
                    self.assertLessEqual(rec["estimated_total_bytes"], cap_b)
                    if tie_mode == "gud":
                        self.assertLessEqual(rec["max_layer_buckets"], max_k)
                    else:
                        self.assertLessEqual(rec["max_layer_buckets"], max_k * max_k)
                    bf_loss = _brute_force_exact_opt(
                        idx, rec, rprof, tie_mode=tie_mode, max_k=max_k, target_bytes=cap_b
                    )
                    dp_loss = _eval_recipe_loss(idx, rec, rprof)
                    self.assertAlmostEqual(dp_loss, bf_loss, places=9)

    def test_role_marginal_normalization_eliminates_down_proj_hoarding(self) -> None:
        tiers = [(4, 0), (6, 0), (8, 1)]
        # Make down_proj raw h_err 20x larger with identical relative decay across roles.
        def h_fn(lid: int, e: int, ri: int, rx2: int) -> float:
            raw_scale = 20.0 if ri == 2 else 1.0
            exp_scale = 2.0 if e == 0 else 0.5
            return raw_scale * exp_scale * (2.0 ** (-0.5 * rx2))

        idx = _make_synthetic_index(1, 2, tiers, h_fn)
        rprof = collect_router_stats_from_tensors(
            {0: [([0, 1], [0.8, 0.2])]}, {0: 2}, base_model="org/SyntheticMoE", tokens_traced=1
        )
        min_b = 16384 + 3 * 2 * _UNIT_PER_RX2 * 4
        # Budget for upgrading exactly one expert across all 3 projections (3 * 2 = 6 steps) + U8 reserve
        cap_b = min_b + 6 * _UNIT_PER_RX2 + 128
        rec = plan_exact_per_expert_mix(idx, target_bytes=cap_b, tie_mode="gu", max_k=2, router_profile=rprof)
        lspec = rec["layers"]["0"]
        # Expert 0 should get upgraded on gate_proj, up_proj, AND down_proj equally (no down_proj hoarding on e=1!)
        for role in _ROLES:
            rs = decode_u8_b64(lspec["projections"][role]["expert_bpw_x2_b64"], expected_len=2)
            self.assertGreater(rs[0], rs[1], f"Expected hot expert 0 > cold expert 1 for {role}, got {rs}")
        # Verify gate == up == down on expert 0 (no hoarding!)
        rg = decode_u8_b64(lspec["projections"]["gate_proj"]["expert_bpw_x2_b64"], expected_len=2)
        rd = decode_u8_b64(lspec["projections"]["down_proj"]["expert_bpw_x2_b64"], expected_len=2)
        self.assertEqual(rg, rd)

    def test_infeasible_cap_and_uniform_roundtrip_and_imputation(self) -> None:
        tiers = [(4, 0), (6, 0)]
        # Expert 1 has zero h_err (invalid) & low hits -> must be imputed cleanly from valid median!
        def h_fn(lid: int, e: int, ri: int, rx2: int) -> float:
            if e == 1:
                return 0.0
            return (1.0 + 0.1 * e) * (2.0 ** (-0.5 * rx2))

        idx = _make_synthetic_index(2, 3, tiers, h_fn, hits_by_layer={0: [500, 10, 400], 1: [500, 5, 450]})
        min_b = 2 * (16384 + 3 * 3 * _UNIT_PER_RX2 * 4)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            plan_exact_per_expert_mix(idx, target_bytes=min_b - 1, tie_mode="gu", max_k=2)

        # Exact min uniform cap selects K=1 whole_layer with 0 ragged metadata bytes
        rec_min = plan_exact_per_expert_mix(idx, target_bytes=min_b, tie_mode="gu", max_k=2)
        self.assertEqual(rec_min["max_layer_buckets"], 1)
        self.assertEqual(rec_min["imputed_curves"], 6)
        for lk in ("0", "1"):
            self.assertEqual(rec_min["layers"][lk]["mode"], "whole_layer")
            self.assertEqual(rec_min["layers"][lk]["source"], "r4_cb0")

        # Non-monotonic curve smoothed by isotonic_nonincreasing
        iso = isotonic_nonincreasing([0.5, 0.2, 0.4, 0.1])
        self.assertEqual(iso, [0.5, 0.30000000000000004, 0.30000000000000004, 0.1])

        # verify_recipe_can_fuse_gu rejects mismatched gate vs up
        bad_rec = json.loads(json.dumps(rec_min))
        bad_rec["layers"]["0"] = {
            "mode": "per_projection",
            "projections": {"gate_proj": "r4_cb0", "up_proj": "r6_cb0", "down_proj": "r4_cb0"},
        }
        with self.assertRaisesRegex(ValueError, "can_fuse_gu"):
            verify_recipe_can_fuse_gu(bad_rec)

    def test_provenance_hygiene_exact_planner_outside_encoder_tag(self) -> None:
        pkg_dir = UTQ_ROOT / "python" / "utq"
        for backend in ("cuda", "metal"):
            prov_files = {p.resolve() for p in collect_encoder_provenance_files(pkg_dir, backend=backend)}
            for rel in ("index/exact_planner.py", "index/_exact_dp.py", "index/trace.py"):
                self.assertNotIn((pkg_dir / rel).resolve(), prov_files, f"{rel} must stay outside {backend} encoder_tag!")
        from utq._core.env import temporary_env

        with temporary_env({"UTQ_SCALE_REFIT": "1"}):
            cuda = cuda_encoder_source_tag(pkg_dir, UTQ_ROOT)
            metal = metal_encoder_source_tag(pkg_dir, UTQ_ROOT)
            self.assertEqual(cuda, "512dc5aeecf7")
            self.assertEqual(metal, "metal_8af6e58e81e5")
        with temporary_env({"UTQ_SCALE_REFIT": "0"}):
            self.assertNotEqual(cuda_encoder_source_tag(pkg_dir, UTQ_ROOT), cuda)
            self.assertNotEqual(metal_encoder_source_tag(pkg_dir, UTQ_ROOT), metal)
        from utq.pack.constants import canonical_equivalent_encoder_tag, encoder_tags_equivalent

        for old, current in (
            ("137edd42b440", cuda), ("metal_c4473a6e1f7e", metal),
            ("06690f57d415", cuda), ("185d710a87e2", cuda), ("c05597651ee3", cuda), ("757f9a13464d", cuda),
            ("metal_9c4152df5267", metal), ("metal_5f0a3ee9b97a", metal),
        ):
            self.assertTrue(encoder_tags_equivalent([old, current]))
            self.assertEqual(canonical_equivalent_encoder_tag([old, current]), current)
        for ctag in ("06690f57d415", cuda):
            for mtag in ("metal_9c4152df5267", metal):
                self.assertFalse(encoder_tags_equivalent([ctag, mtag]))
        for current in ("06690f57d415", "metal_9c4152df5267", cuda, metal):
            for previous in (
                "520f0f836785", "metal_ed8e13288bd9",
                "a0aa7f9dfa69", "metal_6b79057c1f5a",
                "237a5d4de1e0", "metal_ce31ca634f6a",
            ):
                self.assertFalse(encoder_tags_equivalent([current, previous]))
        self.assertEqual(canonical_equivalent_encoder_tag(["5c606fa222bd", "metal_6e11d629bb00"]), "5c606fa222bd")
        self.assertEqual(canonical_equivalent_encoder_tag(["e638ad2e2aa5", "metal_6e11d629bb00"]), "e638ad2e2aa5")
        self.assertEqual(canonical_equivalent_encoder_tag(["e006d5b231b6", "metal_6e11d629bb00"]), "e006d5b231b6")
        self.assertEqual(canonical_equivalent_encoder_tag(["316ed74d7ed4", "metal_6e11d629bb00"]), "316ed74d7ed4")
        self.assertEqual(canonical_equivalent_encoder_tag(["6e17efa7f874", "metal_6e11d629bb00"]), "6e17efa7f874")
        self.assertEqual(canonical_equivalent_encoder_tag(["4f9c0118c5cd", "metal_6e11d629bb00"]), "4f9c0118c5cd")
        self.assertEqual(canonical_equivalent_encoder_tag(["ccde124368bc", "metal_6e11d629bb00"]), "ccde124368bc")
        self.assertEqual(canonical_equivalent_encoder_tag(["692bc2f7981b", "metal_6e11d629bb00"]), "692bc2f7981b")

    def test_trace_moves_compute_modules_without_dispatching_ple(self) -> None:
        from utq.index.trace import trace_router_profile

        model, ple, compute = mock.Mock(), mock.Mock(), mock.Mock()
        model._no_placement_params = ["ngram_embedding.weight"]
        model.named_modules.return_value = [("", model), ("ngram_embedding", ple), ("compute", compute)]
        model.named_parameters.return_value = model.named_buffers.return_value = []
        model.named_children.return_value = [("ngram_embedding", ple), ("compute", compute)]
        compute.named_modules.return_value = [("", compute)]
        transformers = mock.Mock()
        load = transformers.AutoModelForCausalLM.from_pretrained
        load.return_value = model
        modules = {"transformers": transformers, "torch": mock.Mock(), "accelerate": None}
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, modules):
            prompts = pathlib.Path(td) / "prompts.txt"
            prompts.write_text("hello", encoding="utf-8")
            # This placement-only fixture deliberately has no router to trace.
            with self.assertRaisesRegex(RuntimeError, "No MoE router modules"):
                trace_router_profile(td, prompts, device="cuda:1", out_path=pathlib.Path(td) / "stats.json")
        self.assertNotIn("device_map", load.call_args.kwargs)
        model.to.assert_not_called()
        ple.to.assert_not_called()
        compute.to.assert_called_once_with("cuda:1")

    def test_trace_no_silent_64_truncation_tools_chat_and_fp64_g2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pfile = pathlib.Path(td) / "prompts.jsonl"
            lines = [json.dumps({"text": f"<|im_start|>user\nPrompt {i}<|im_end|>"}) for i in range(80)]
            pfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
            items_all = _load_prompts(pfile, max_docs=None)
            self.assertEqual(len(items_all), 80)
            items_cap = _load_prompts(pfile, max_docs=10)
            self.assertEqual(len(items_cap), 10)

            class _FakeTok:
                chat_template = "dummy"
                bos_token = "<|bos|>"

                def apply_chat_template(self, messages: Any, tools: Any = None, tokenize: bool = False, add_generation_prompt: bool = False) -> str:
                    assert tokenize is False and add_generation_prompt is False
                    return f"<TPL tools={len(tools or [])} msgs={len(messages)}>"

            tok = _FakeTok()
            txt_pre, add_st_pre = _render_prompt_item(tok, items_all[0])
            self.assertFalse(add_st_pre)
            self.assertTrue(txt_pre.startswith("<|im_start|>"))

            txt_chat, add_st_chat = _render_prompt_item(
                tok,
                {
                    "kind": "messages",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                },
            )
            self.assertFalse(add_st_chat)
            self.assertEqual(txt_chat, "<TPL tools=1 msgs=1>")

        # Verify distinct FP64 g^2 vs integer counts (never conflated!)
        doc = collect_router_stats_from_tensors(
            {0: [([0, 1], [0.9, 0.1]), ([0, 1], [0.9, 0.1])]},
            {0: 2},
            base_model="org/Test",
            tokens_traced=2,
            docs_traced=1,
        )
        self.assertEqual(doc["docs_traced"], 1)
        l0 = doc["layers"]["0"]
        self.assertEqual(decode_u32_b64(l0["expert_hits_u32_b64"], expected_len=2), [2, 2])
        self.assertAlmostEqual(l0["routing_weight_sq_sum_f64"][0], 2 * 0.81, places=12)
        self.assertAlmostEqual(l0["routing_weight_sq_sum_f64"][1], 2 * 0.01, places=12)
        share = decode_f16_b64(l0["routing_weight_sq_share_f16_b64"], expected_len=2)
        self.assertGreater(share[0], 0.95)
        self.assertLess(share[1], 0.05)

    def test_option_a_dense_carrier_and_resume_invalidation(self) -> None:
        e_dim, n_dim = 2, 32

        def _write_hybrid_src(dd: pathlib.Path, rx2: int, dense_val: int) -> None:
            dd.mkdir(parents=True, exist_ok=True)
            pfx = "model.layers.0.mlp.experts"
            dpfx = "model.layers.0.self_attn.q_proj"
            tw_e = struct.pack(f"<{e_dim * 16 * 4 * rx2}I", *([rx2] * (e_dim * 16 * 4 * rx2)))
            sr_e = struct.pack(f"<{e_dim * n_dim}f", *([0.25] * (e_dim * n_dim)))
            su = struct.pack("<4I", 0x11111111, 0x22222222, 0x33333333, 0x44444444)
            tw_d = struct.pack(f"<{16 * 4 * 8}I", *([dense_val] * (16 * 4 * 8)))
            sr_d = struct.pack(f"<{n_dim}f", *([0.5] * n_dim))
            specs = [
                TensorWriteSpec(f"{pfx}.gate_proj.trellis", "U32", [e_dim, 1, 16, 4 * rx2], tw_e),
                TensorWriteSpec(f"{pfx}.gate_proj.scales", "F32", [e_dim, n_dim], sr_e),
                TensorWriteSpec(f"{pfx}.gate_proj.signs", "U32", [4], su),
                TensorWriteSpec(f"{pfx}.up_proj.trellis", "U32", [e_dim, 1, 16, 4 * rx2], tw_e),
                TensorWriteSpec(f"{pfx}.up_proj.scales", "F32", [e_dim, n_dim], sr_e),
                TensorWriteSpec(f"{pfx}.down_proj.trellis", "U32", [e_dim, 1, 16, 4 * rx2], tw_e),
                TensorWriteSpec(f"{pfx}.down_proj.scales", "F32", [e_dim, n_dim], sr_e),
                TensorWriteSpec(f"{pfx}.down_proj.signs", "U32", [4], su),
                TensorWriteSpec(f"{dpfx}.trellis", "U32", [1, 16, 32], tw_d),
                TensorWriteSpec(f"{dpfx}.scales", "F32", [n_dim], sr_d),
                TensorWriteSpec(f"{dpfx}.signs", "U32", [4], su),
            ]
            meta = {
                "schema_version": "utq.v1",
                "format": "utq.v1",
                "min_reader_version": "1",
                "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
                "mul_const": "0x6B859E4D",
                "bit_order": "lsb_ring",
                "tile_shape": "32x8",
                "tail_bite": "true",
                "hadamard_block": "128",
                "rot_out": "false",
                "signs_dtype": "packed_1bit_u32",
                "scale_factor": "128.0",
                "layer_idx": "0",
                "model_dir_name": "HybridMoE",
                "model_fingerprint": "0123456789abcdef",
                "weight_content_fp": "fedcba9876543210",
                "seed": "0x55545101",
                "bpw_x2_map_json": json.dumps({f"{pfx}.gate_proj": rx2, f"{pfx}.up_proj": rx2, f"{pfx}.down_proj": rx2, dpfx: 8}),
                "codebook_map_json": json.dumps({f"{pfx}.gate_proj": 0, f"{pfx}.up_proj": 0, f"{pfx}.down_proj": 0, dpfx: 1}),
                "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
            }
            write_aligned_safetensors_streaming(dd / "model-utq-L000.safetensors", specs, metadata=meta)
            finalize_utq_dir(dd, base_revision="rev1", extra_config={"base_manifest_sha256": "c" * 64})

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            s4, s6, carrier, out_d = root / "s4", root / "s6", root / "carrier", root / "mixed"
            _write_hybrid_src(s4, 4, dense_val=11)
            _write_hybrid_src(s6, 6, dense_val=11)
            _write_hybrid_src(carrier, 6, dense_val=77)
            cfg4 = json.loads((s4 / "utq_config.json").read_text(encoding="utf-8"))
            compat = cfg4["compat_fingerprint"]
            recipe: dict[str, Any] = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/HybridMoE",
                "compat_fingerprint": compat,
                "base_manifest_sha256": "c" * 64,
                "base_revision": "rev1",
                "sources": {
                    "r4": {
                        "source_kind": "local",
                        "local_dir": str(s4),
                        "bpw_x2": 4,
                        "codebook_id": 0,
                        "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": (s4 / "model-utq-L000.safetensors").stat().st_size, "projection_roles": list(_ROLES)}},
                    },
                    "r6": {
                        "source_kind": "local",
                        "local_dir": str(s6),
                        "bpw_x2": 6,
                        "codebook_id": 0,
                        "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": (s6 / "model-utq-L000.safetensors").stat().st_size, "projection_roles": list(_ROLES)}},
                    },
                },
                "layers": {
                    "0": {
                        "mode": "per_expert",
                        "num_experts": 2,
                        "projections": {
                            "gate_proj": {"expert_bpw_x2_b64": encode_u8_b64([4, 6]), "expert_codebook_id_b64": encode_u8_b64([0, 0])},
                            "up_proj": {"expert_bpw_x2_b64": encode_u8_b64([4, 6]), "expert_codebook_id_b64": encode_u8_b64([0, 0])},
                            "down_proj": "r6",
                        },
                    }
                },
            }
            validate_recipe_doc(recipe, allow_local=True)
            res1 = mix_from_recipe(recipe, out_d, dense_carrier_dir=carrier, finalize=True)
            self.assertEqual(res1["mixed_layers"], 1)
            self.assertEqual(res1["skipped_verified"], 0)
            ver = verify_utq_dir(out_d, verify_hashes=True, strict_utq=True, strict_align=True)
            self.assertTrue(ver["ok"])

            # Resume with unchanged carrier -> skipped_verified == 1
            res2 = mix_from_recipe(recipe, out_d, dense_carrier_dir=carrier, finalize=True)
            self.assertEqual(res2["mixed_layers"], 0)
            self.assertEqual(res2["skipped_verified"], 1)

            # Mutate carrier dense shard -> MUST invalidate resume and re-mix!
            _write_hybrid_src(carrier, 6, dense_val=99)
            res3 = mix_from_recipe(recipe, out_d, dense_carrier_dir=carrier, finalize=True)
            self.assertEqual(res3["mixed_layers"], 1)
            self.assertEqual(res3["skipped_verified"], 0)


if __name__ == "__main__":
    unittest.main()
