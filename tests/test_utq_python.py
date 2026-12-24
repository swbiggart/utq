# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency unit tests for `utq` (pack, verify, finalize, allocate/plan, CLI, rate maps)."""
from __future__ import annotations

import array
import itertools
import json
import pathlib
import struct
import sys
import tempfile
import unittest

UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.allocate import (  # noqa: E402
    GIB,
    bpw_to_bpw_x2,
    extract_plan_assignments,
    load_utq_plan,
    plan_allocation_from_headers,
    plan_multi_target_from_headers,
    shard_pool_key,
)
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    bundle_upstream_notices,
    default_codebook_for_bpw_x2,
    finalize_utq_dir,
    inspect_utq_safetensors,
    verify_lut_hashes,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.pipeline import parse_bpw_map  # noqa: E402


def _make_synthetic_moe_headers(
    n_layers: int = 40,
    E: int = 256,
    H: int = 2048,
    inter_dim: int = 512,
    extra_fixed_bytes: int = 1_500_000_000,
    offload_bytes: int = 0,
) -> dict[str, tuple[str, list[int]]]:
    hdrs: dict[str, tuple[str, list[int]]] = {}
    if extra_fixed_bytes > 0:
        hdrs["model.language_model.embed_tokens.weight"] = ("BF16", [extra_fixed_bytes // 2])
    if offload_bytes > 0:
        hdrs["model.language_model.embed_tokens_per_layer.weight"] = ("BF16", [offload_bytes // 2])
    for li in range(n_layers):
        hdrs[f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"] = ("BF16", [E, 2 * inter_dim, H])
        hdrs[f"model.language_model.layers.{li}.mlp.experts.down_proj"] = ("BF16", [E, H, inter_dim])
        hdrs[f"model.language_model.layers.{li}.input_layernorm.weight"] = ("BF16", [H])
    return hdrs


class TestUtqPython(unittest.TestCase):
    def test_pinned_lut_hashes(self) -> None:
        hashes = verify_lut_hashes()
        self.assertEqual(set(hashes.keys()), {0, 1, 2})
        self.assertEqual(default_codebook_for_bpw_x2(3), 0)
        self.assertEqual(default_codebook_for_bpw_x2(5), 0)
        self.assertEqual(default_codebook_for_bpw_x2(8), 2)

    def test_streaming_write_verify_su_and_reject_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "model-utq-L000.safetensors"
            E, N, K, rx2 = 4, 64, 128, 5
            nw = 4 * rx2
            tw = array.array("I", [0x12345678] * (E * (N // 32) * (K // 8) * nw)).tobytes()
            sr = array.array("f", [0.1] * (E * N)).tobytes()
            su = array.array("I", [0xA5A5A5A5] * (K // 32)).tobytes()
            gp = "model.layers.0.mlp.experts.gate_proj"
            up = "model.layers.0.mlp.experts.up_proj"
            specs = [
                TensorWriteSpec(f"{gp}.trellis", "U32", [E, N // 32, K // 8, nw], tw),
                TensorWriteSpec(f"{gp}.scales", "F32", [E, N], sr),
                TensorWriteSpec(f"{gp}.signs", "U32", [K // 32], su),
                TensorWriteSpec(f"{up}.trellis", "U32", [E, N // 32, K // 8, nw], tw),
                TensorWriteSpec(f"{up}.scales", "F32", [E, N], sr),
            ]
            meta = {
                "format": "utq.v1",
                "format_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "layer_idx": "0",
                "bpw_x2": str(rx2),
                "codebook_id": "0",
                "signs_alias_json": json.dumps({up: f"{gp}.signs"}),
                "codebook_map_json": json.dumps({gp: 0, up: 0}),
                "targets_json": json.dumps([{"prefix": gp, "snr_db": 13.4}]),
            }
            ds = write_aligned_safetensors_streaming(p, specs, metadata=meta)
            self.assertEqual(ds % UTQ_ALIGN, 0)
            res = verify_utq_safetensors(p)
            self.assertTrue(res["ok"])
            self.assertEqual(res["n_trellis"], 2)
            insp = inspect_utq_safetensors(p)
            self.assertTrue(insp["aligned_16kb"])
            self.assertEqual(insp["n_tensors"], 5)

            # Missing s_u_alias_json when up_proj.s_u is absent MUST fail closed!
            p_no_su = pathlib.Path(td) / "no_su.safetensors"
            meta_no_alias = {k: v for k, v in meta.items() if k != "signs_alias_json"}
            write_aligned_safetensors_streaming(p_no_su, specs, metadata=meta_no_alias)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_no_su)

            # Wrong s_u shape MUST fail closed!
            p_bad_su = pathlib.Path(td) / "bad_su_shape.safetensors"
            bad_su = array.array("I", [0xA5A5A5A5] * (K // 32 + 1)).tobytes()
            bad_specs = [
                TensorWriteSpec(f"{gp}.trellis", "U32", [E, N // 32, K // 8, nw], tw),
                TensorWriteSpec(f"{gp}.scales", "F32", [E, N], sr),
                TensorWriteSpec(f"{gp}.signs", "U32", [K // 32 + 1], bad_su),
            ]
            write_aligned_safetensors_streaming(p_bad_su, bad_specs, metadata=meta_no_alias)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_bad_su)

            # Missing mul_const, bit_order, or codebook_id/codebook_map_json must fail closed!
            for drop_k in ("mul_const", "bit_order"):
                p_miss = pathlib.Path(td) / f"miss_{drop_k}.safetensors"
                miss_meta = {k: v for k, v in meta.items() if k != drop_k}
                write_aligned_safetensors_streaming(p_miss, specs, metadata=miss_meta)
                with self.assertRaises(ValueError):
                    verify_utq_safetensors(p_miss)
            p_miss_cb = pathlib.Path(td) / "miss_cb.safetensors"
            miss_cb_meta = {k: v for k, v in meta.items() if k not in ("codebook_id", "codebook_map_json")}
            write_aligned_safetensors_streaming(p_miss_cb, specs, metadata=miss_cb_meta)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_miss_cb)

            # Corrupt mul_const must fail closed!
            p_bad = pathlib.Path(td) / "bad_mul.safetensors"
            bad_meta = dict(meta, mul_const="0x61C88647")
            write_aligned_safetensors_streaming(p_bad, specs, metadata=bad_meta)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_bad)

            # Unaligned header: compliant reader accepts with warning (strict_align=False), fails under strict_align=True!
            p_unaligned_raw = pathlib.Path(td) / "unaligned_raw.safetensors"
            raw_hdr = json.dumps({"x": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
            p_unaligned_raw.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * 16)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_unaligned_raw, strict_utq=True)
            res_unaligned_non_strict = verify_utq_safetensors(p_unaligned_raw, strict_utq=False, strict_align=False)
            self.assertFalse(res_unaligned_non_strict["aligned_16kb"])
            self.assertTrue(len(res_unaligned_non_strict["warnings"]) > 0)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_unaligned_raw, strict_utq=False, strict_align=True)

            # Invalid (rate_x2, codebook_id) pairing MUST fail closed!
            p_bad_pair = pathlib.Path(td) / "bad_pair.safetensors"
            bad_pair_meta = dict(meta, codebook_id="2", codebook_map_json=json.dumps({gp: 2, up: 2}))
            write_aligned_safetensors_streaming(p_bad_pair, specs, metadata=bad_pair_meta)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_bad_pair)

            # bpw_x2_map_json contradicting trellis width MUST fail closed!
            p_bad_rm = pathlib.Path(td) / "bad_rm.safetensors"
            bad_rm_meta = dict(meta, bpw_x2_map_json=json.dumps({gp: 7, up: 5}))
            write_aligned_safetensors_streaming(p_bad_rm, specs, metadata=bad_rm_meta)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_bad_rm)

            # Verify finalize_utq_dir produces complete Spec §5 utq_config.json + fails closed on bad dirs!
            odir = pathlib.Path(td) / "final_dir"
            odir.mkdir()
            write_aligned_safetensors_streaming(odir / "model-utq-L000.safetensors", specs, metadata=meta)
            # require_license=True without LICENSE or model_dir MUST fail closed!
            with self.assertRaises(FileNotFoundError):
                finalize_utq_dir(odir, require_license=True)
            # Missing expected layer MUST fail closed!
            with self.assertRaises(ValueError):
                finalize_utq_dir(odir, expected_layers=[0, 1], require_license=False)
            # Inconsistent cross-shard metadata MUST fail closed!
            bad_meta_l1 = dict(meta, layer_idx="1", block_ldl="1")
            write_aligned_safetensors_streaming(odir / "model-utq-L001.safetensors", specs, metadata=bad_meta_l1)
            meta_l0 = dict(meta, block_ldl="8")
            write_aligned_safetensors_streaming(odir / "model-utq-L000.safetensors", specs, metadata=meta_l0)
            with self.assertRaises(ValueError):
                finalize_utq_dir(odir, require_license=False)
            (odir / "model-utq-L001.safetensors").unlink()
            # Plan mismatch MUST fail closed!
            mismatch_plan = {
                "schema_version": "utq.plan.v1",
                "layers": {"0": {"bpw_x2": 7, "cb_id": 0}},
            }
            with self.assertRaises(ValueError):
                finalize_utq_dir(odir, plan=mismatch_plan, require_license=False)

            summary = finalize_utq_dir(odir, expected_layers=[0], require_license=False)
            self.assertEqual(summary["n_shards"], 1)
            self.assertEqual(summary["n_tensors"], 2)
            self.assertIn("0", summary["layers"])
            self.assertEqual(summary["layers"]["0"]["targets"][0]["snr_db"], 13.4)
            ucfg = json.loads((odir / "utq_config.json").read_text(encoding="utf-8"))
            for req_key in (
                "schema_version", "format", "format_version", "bit_order", "mul_const",
                "tile_shape", "tail_bite", "hadamard_block", "rot_out", "signs_dtype",
                "scale_factor", "codebooks", "codebook_lut_sha256", "tensors", "layers",
            ):
                self.assertIn(req_key, ucfg)
            self.assertEqual(ucfg["tensors"][up]["signs_alias"], f"{gp}.signs")
            self.assertEqual(ucfg["tensors"][gp]["shape"], [E, N, K])

    def test_bundle_upstream_notices_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "src"
            dst = pathlib.Path(td) / "dst"
            src.mkdir()
            with self.assertRaises(FileNotFoundError):
                bundle_upstream_notices(src, dst)
            (src / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (src / "NOTICE").write_text("Notice\n", encoding="utf-8")
            copied = bundle_upstream_notices(src, dst)
            self.assertEqual(copied, ["LICENSE", "NOTICE"])
            self.assertTrue((dst / "LICENSE").is_file())

    def test_parse_rate_map(self) -> None:
        m0 = parse_bpw_map("1.5", [0, 1, 2])
        self.assertEqual(m0, {0: 3, 1: 3, 2: 3})
        m1 = parse_bpw_map("2.5", [0, 1, 2])
        self.assertEqual(m1, {0: 5, 1: 5, 2: 5})
        m2 = parse_bpw_map("0-1:3.5,2:1.5,3:2.5,4:4.0", [0, 1, 2, 3, 4])
        self.assertEqual(m2, {0: 7, 1: 7, 2: 3, 3: 5, 4: 8})
        with self.assertRaises(ValueError):
            parse_bpw_map("0-1:2.5", [0, 1, 2])
        self.assertEqual(parse_bpw_map("1.0", [0]), {0: 2})
        for bad in ("7", "2.25", "0.5", "1.25", "6.5", "abc"):
            with self.assertRaises(ValueError):
                parse_bpw_map(bad, [0])

    def test_allocator_budget_infeasibility_and_offload_separation(self) -> None:
        hdrs = _make_synthetic_moe_headers(
            n_layers=40, E=256, H=2048, inter_dim=512, extra_fixed_bytes=2 * GIB, offload_bytes=19 * GIB
        )
        # Without offload pattern, 19 GiB PLE is counted as fixed resident -> 16 GiB must fail closed!
        with self.assertRaises(ValueError):
            plan_allocation_from_headers(hdrs, "Qwen4-35B-A3B", target_gib=16.0, kv_gib=2.0)

        # With offload pattern, 19 GiB moves to offloaded_bytes -> 16 GiB fits strictly inside budget!
        sens = {"source": "kl-loo", "gamma": 0.53, "layers": {str(i): 0.002 + 0.0004 * (i % 13) for i in range(40)}}
        plan = plan_allocation_from_headers(
            hdrs,
            "Qwen4-35B-A3B",
            target_gib=16.0,
            kv_gib=2.0,
            min_bpw=2.0,
            max_bpw=3.5,
            sensitivity=sens,
            offload_patterns=[r"embed_tokens_per_layer"],
        )
        bb = plan["budget_breakdown_bytes"]
        self.assertEqual(bb["offloaded_bytes"], 19 * GIB)
        self.assertLessEqual(bb["total_resident_bytes"], 16 * GIB)
        self.assertGreaterEqual(bb["headroom_bytes"], 0)
        self.assertGreater(plan["predicted_kl_reduction_vs_uniform_pct"], 0.0)
        self.assertFalse(plan["requires_per_proj_runtime"])

        # Round-trip save/load plan
        with tempfile.TemporaryDirectory() as td:
            pp = pathlib.Path(td) / "plan.json"
            pp.write_text(json.dumps(plan), encoding="utf-8")
            loaded = load_utq_plan(pp)
            l_rx2, l_cb, p_ov = extract_plan_assignments(loaded)
            self.assertEqual(len(l_rx2), 40)
            self.assertEqual(p_ov, {})
            self.assertTrue(all(4 <= r <= 7 for r in l_rx2.values()))
            self.assertTrue(all(c == 0 for c in l_cb.values()))

    def test_allocator_exact_dp_parity_homogeneous_and_heterogeneous(self) -> None:
        # 1. Homogeneous 6-layer model: compare solver against exhaustive brute-force optimum!
        hdrs_hom = _make_synthetic_moe_headers(n_layers=6, E=16, H=256, inter_dim=128, extra_fixed_bytes=0)
        sens_hom = {"source": "test", "gamma": 0.53, "layers": {"0": 0.01, "1": 0.09, "2": 0.04, "3": 0.15, "4": 0.02, "5": 0.06}}
        plan_hom = plan_allocation_from_headers(
            hdrs_hom, "hom6", target_bpw=2.75, min_bpw=2.0, max_bpw=3.5, sensitivity=sens_hom
        )
        bb_h = plan_hom["budget_breakdown_bytes"]
        budget_h = bb_h["budget_limit_bytes"]
        # Brute force over all 4^6 = 4096 rate vectors in {4,5,6,7}^6
        best_loss = 1e30
        # Recompute per-layer step from plan
        per_l_base = plan_hom["layers"]["0"]["bytes"] - (plan_hom["layers"]["0"]["bpw_x2"] - 4) * (16 * (128 // 32) * (256 // 8) * 16 * 3)
        step_h = 16 * (128 // 32) * (256 // 8) * 16 * 3
        for comb in itertools.product((4, 5, 6, 7), repeat=6):
            tot_b = sum(per_l_base + (r - 4) * step_h for r in comb)
            if tot_b <= budget_h:
                loss = sum(sens_hom["layers"][str(i)] * (0.53 ** (comb[i] - 5)) for i in range(6))
                if loss < best_loss:
                    best_loss = loss
        got_loss = sum(
            sens_hom["layers"][str(i)] * (0.53 ** (plan_hom["layers"][str(i)]["bpw_x2"] - 5))
            for i in range(6)
        )
        self.assertAlmostEqual(got_loss, best_loss, places=10)

        # 2. Heterogeneous 5-layer model (2 small dense + 3 larger MoE layers) -> tests 2-opt boundary polish!
        hdrs_het: dict[str, tuple[str, list[int]]] = {}
        # Layers 0, 1: small dense (H=256, I=256) -> 3 projections of 256x256
        for li in (0, 1):
            hdrs_het[f"model.layers.{li}.mlp.gate_proj.weight"] = ("BF16", [256, 256])
            hdrs_het[f"model.layers.{li}.mlp.up_proj.weight"] = ("BF16", [256, 256])
            hdrs_het[f"model.layers.{li}.mlp.down_proj.weight"] = ("BF16", [256, 256])
        # Layers 2, 3, 4: larger MoE (E=4, H=256, I=256) -> 4x step size!
        for li in (2, 3, 4):
            hdrs_het[f"model.layers.{li}.mlp.experts.gate_up_proj"] = ("BF16", [4, 512, 256])
            hdrs_het[f"model.layers.{li}.mlp.experts.down_proj"] = ("BF16", [4, 256, 256])
        sens_het = {"source": "test", "gamma": 0.53, "layers": {"0": 0.011, "1": 0.012, "2": 0.045, "3": 0.095, "4": 0.030}}
        plan_het = plan_allocation_from_headers(
            hdrs_het, "het5", target_bpw=2.65, min_bpw=2.0, max_bpw=3.5, sensitivity=sens_het
        )
        budget_het = plan_het["budget_breakdown_bytes"]["budget_limit_bytes"]
        # Compare against exhaustive 4^5 = 1024 exact DP optimum!
        steps = [3 * (256 // 32) * (256 // 8) * 16] * 2 + [3 * 4 * (256 // 32) * (256 // 8) * 16] * 3
        bases = [
            plan_het["layers"][str(i)]["bytes"] - (plan_het["layers"][str(i)]["bpw_x2"] - 4) * steps[i]
            for i in range(5)
        ]
        best_het = 1e30
        for comb in itertools.product((4, 5, 6, 7), repeat=5):
            tot_b = sum(bases[i] + (comb[i] - 4) * steps[i] for i in range(5))
            if tot_b <= budget_het:
                loss = sum(sens_het["layers"][str(i)] * (0.53 ** (comb[i] - 5)) for i in range(5))
                if loss < best_het:
                    best_het = loss
        got_het = sum(
            sens_het["layers"][str(i)] * (0.53 ** (plan_het["layers"][str(i)]["bpw_x2"] - 5))
            for i in range(5)
        )
        # Close to exact integer knapsack optimum after multi-step polish
        self.assertLessEqual(got_het, best_het * 1.005)

        # 3. Multi-step demote edge case: 1 small unit + 1 large unit (4x step) where greedy promotes small 3x
        #    and blocks the large unit, while demoting small 3 steps unlocks the large unit!
        hdrs_2u: dict[str, tuple[str, list[int]]] = {
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [256, 256]),
            "model.layers.1.mlp.experts.gate_up_proj": ("BF16", [4, 512, 256]),
            "model.layers.1.mlp.experts.down_proj": ("BF16", [4, 256, 256]),
        }
        sens_2u = {"source": "test", "gamma": 0.53, "layers": {"0": 0.010, "1": 0.095}}
        plan_2u = plan_allocation_from_headers(
            hdrs_2u, "two_u", target_bpw=2.45, min_bpw=2.0, max_bpw=3.5, sensitivity=sens_2u
        )
        b_2u = plan_2u["budget_breakdown_bytes"]["budget_limit_bytes"]
        st0 = (256 // 32) * (256 // 8) * 16
        st1 = 3 * 4 * (256 // 32) * (256 // 8) * 16
        bs0 = plan_2u["layers"]["0"]["bytes"] - (plan_2u["layers"]["0"]["bpw_x2"] - 4) * st0
        bs1 = plan_2u["layers"]["1"]["bytes"] - (plan_2u["layers"]["1"]["bpw_x2"] - 4) * st1
        best_2u = min(
            0.010 * (0.53 ** (r0 - 5)) + 0.095 * (0.53 ** (r1 - 5))
            for r0 in range(4, 8)
            for r1 in range(4, 8)
            if (bs0 + (r0 - 4) * st0) + (bs1 + (r1 - 4) * st1) <= b_2u
        )
        got_2u = (
            0.010 * (0.53 ** (plan_2u["layers"]["0"]["bpw_x2"] - 5))
            + 0.095 * (0.53 ** (plan_2u["layers"]["1"]["bpw_x2"] - 5))
        )
        self.assertAlmostEqual(got_2u, best_2u, places=10)

    def test_allocator_fail_closed_edge_cases_and_resume_provenance(self) -> None:
        from utq.pipeline import _shard_matches_expected

        hdrs = _make_synthetic_moe_headers(n_layers=4, E=16, H=256, inter_dim=128, extra_fixed_bytes=0)

        # Partial sensitivity file MUST fail closed!
        with self.assertRaises(ValueError):
            plan_allocation_from_headers(
                hdrs, "m4", target_bpw=2.5, sensitivity={"source": "partial", "layers": {"0": 0.01, "1": 0.02}}
            )

        # NaN / Inf / negative sensitivities MUST fail closed!
        for bad_v in (float("nan"), float("inf"), -0.01):
            with self.assertRaises(ValueError):
                plan_allocation_from_headers(
                    hdrs, "m4", target_bpw=2.5,
                    sensitivity={"source": "bad", "layers": {"0": bad_v, "1": 0.01, "2": 0.01, "3": 0.01}},
                )

        # Unmatched --pin pattern MUST fail closed!
        with self.assertRaises(ValueError):
            plan_allocation_from_headers(
                hdrs, "m4", target_bpw=2.5, granularity="projection", pin_spec="*.nonexistent_proj:3.5"
            )

        # Empty scope (dense on pure MoE) MUST fail closed!
        with self.assertRaises(RuntimeError):
            plan_allocation_from_headers(hdrs, "m4", target_bpw=2.5, scope="dense")

        # Invalid --cb-id for allocated rate MUST fail closed!
        with self.assertRaises(ValueError):
            plan_allocation_from_headers(hdrs, "m4", target_bpw=2.5, min_bpw=2.0, max_bpw=3.5, cb_id_override=2)

        # --offload-pattern matching quantized tensor MUST fail closed!
        with self.assertRaises(ValueError):
            plan_allocation_from_headers(hdrs, "m4", target_bpw=2.5, offload_patterns=[r"gate_up_proj"])

        # Uniform sensitivity on heterogeneous Kimi-like model (dense L0 + MoE L1..3):
        #  - --scope experts skips dense L0 cleanly
        #  - uniform sensitivity weights by n_params and reports 0.0% gain vs uniform!
        hdrs_km: dict[str, tuple[str, list[int]]] = {
            "language_model.model.layers.0.mlp.gate_proj.weight": ("BF16", [256, 256]),
            "language_model.model.layers.0.mlp.up_proj.weight": ("BF16", [256, 256]),
            "language_model.model.layers.0.mlp.down_proj.weight": ("BF16", [256, 256]),
        }
        for li in (1, 2, 3):
            for e in range(4):
                for wn in ("w1", "w3", "w2"):
                    hdrs_km[f"language_model.model.layers.{li}.block_sparse_moe.experts.{e}.{wn}.weight_packed"] = ("U8", [256, 128])
                    hdrs_km[f"language_model.model.layers.{li}.block_sparse_moe.experts.{e}.{wn}.weight_scale"] = ("U8", [256, 8])
        p_km_moe = plan_allocation_from_headers(hdrs_km, "kimi", target_bpw=2.5, scope="experts")
        self.assertEqual(sorted(int(k) for k in p_km_moe["layers"]), [1, 2, 3])
        self.assertEqual(p_km_moe["predicted_kl_reduction_vs_uniform_pct"], 0.0)

        p_km_auto = plan_allocation_from_headers(hdrs_km, "kimi", target_bpw=2.5, scope="auto", min_bpw=2.0, max_bpw=6.0)
        self.assertEqual(p_km_auto["predicted_kl_reduction_vs_uniform_pct"], 0.0)
        # Param-proportional uniform keeps all layers at 2.5b (rx2=5), never 6.0b on L0 + 2.0b on L3!
        self.assertTrue(all(v["bpw_x2"] == 5 for v in p_km_auto["layers"].values()))

        # *.down_proj matches dense mlp.down_proj too!
        hdrs_dense = {
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [256, 256]),
            "model.layers.0.mlp.up_proj.weight": ("BF16", [256, 256]),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [256, 256]),
        }
        p_dp = plan_allocation_from_headers(
            hdrs_dense, "dense1", target_bpw=2.5, granularity="projection", pin_spec="*.down_proj:3.5"
        )
        self.assertEqual(p_dp["layers"]["0"]["projections"]["model.layers.0.mlp.down_proj"]["bpw_x2"], 7)

        # JSONL loader cancels zero-mean noise instead of averaging abs()!
        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "sens.jsonl"
            jp.write_text(
                "\n".join([
                    json.dumps({"layer": 0, "dkl": 0.01}),
                    json.dumps({"layer": 0, "dkl": -0.01}),  # zero-mean noise -> 0.0!
                    json.dumps({"layer": 1, "dkl": -0.005}),
                    json.dumps({"layer": 1, "dkl": -0.005}),
                    json.dumps({"layer": 2, "dkl": -0.002}),
                    json.dumps({"layer": 3, "dkl": -0.002}),
                ]) + "\n",
                encoding="utf-8",
            )
            p_js = plan_allocation_from_headers(hdrs, "m4", target_bpw=2.5, min_bpw=2.0, max_bpw=3.5, sensitivity=jp)
            self.assertGreater(p_js["layers"]["1"]["bpw_x2"], p_js["layers"]["0"]["bpw_x2"])

            # _shard_matches_expected MUST reject Hessian fingerprint, model fingerprint, scope, or encoder_tag drift!
            sp = pathlib.Path(td) / "L000.safetensors"
            E, N, K, rx2 = 2, 32, 128, 5
            nw = 4 * rx2
            gp = "model.layers.0.mlp.experts.gate_proj"
            specs = [
                TensorWriteSpec(f"{gp}.trellis", "U32", [E, N // 32, K // 8, nw], array.array("I", [0] * (E * (N // 32) * (K // 8) * nw)).tobytes()),
                TensorWriteSpec(f"{gp}.scales", "F32", [E, N], array.array("f", [0.1] * (E * N)).tobytes()),
                TensorWriteSpec(f"{gp}.signs", "U32", [K // 32], array.array("I", [0] * (K // 32)).tobytes()),
            ]
            meta_ok = {
                "format": "utq.v1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "bpw_x2": "5",
                "codebook_id": "0",
                "block_ldl": "8",
                "used_hessian": "true",
                "hessian_fingerprint": "hfp_per_expert_1",
                "model_dir_name": "Qwen4",
                "model_fingerprint": "mfp_aaa",
                "scope": "experts",
                "adapter": "hf_generic",
                "encoder_tag": "enc_111",
                "seed": "0x55545131",
                "damp": "0.001",
                "shrink_alpha": "200",
                "warm_steps": "64",
                "bpw_x2_map_json": json.dumps({gp: 5}),
                "codebook_map_json": json.dumps({gp: 0}),
            }
            write_aligned_safetensors_streaming(sp, specs, metadata=meta_ok)
            base_kw = dict(
                expected_rx2=5, expected_cid=0, expected_proj_rates=None, expected_proj_cbs=None,
                block_ldl=8, used_hessian=True, hessian_fingerprint="hfp_per_expert_1",
                seed=0x55545131, damp=1e-3, warm_steps=64, model_dir_name="Qwen4",
                model_fingerprint="mfp_aaa", scope="experts", adapter="hf_generic",
                encoder_tag="enc_111", shrink_alpha=200.0,
            )
            self.assertTrue(_shard_matches_expected(sp, **base_kw))
            for k_chg, v_chg in (
                ("hessian_fingerprint", "hfp_pooled_2"),
                ("model_fingerprint", "mfp_bbb"),
                ("scope", "dense"),
                ("encoder_tag", "enc_222"),
                ("shrink_alpha", 128.0),
            ):
                bad_kw = dict(base_kw)
                bad_kw[k_chg] = v_chg
                self.assertFalse(_shard_matches_expected(sp, **bad_kw), f"Should reject drift in {k_chg}")

    def test_allocator_pins_projection_granularity_and_multi_target_pool(self) -> None:
        hdrs = _make_synthetic_moe_headers(n_layers=8, E=32, H=512, inter_dim=256, extra_fixed_bytes=0)
        # Per-projection sensitivity where down_proj is 4x more sensitive than gate/up!
        proj_sens = {}
        for li in range(8):
            proj_sens[f"model.language_model.layers.{li}.mlp.experts.gate_proj"] = 0.01
            proj_sens[f"model.language_model.layers.{li}.mlp.experts.up_proj"] = 0.01
            proj_sens[f"model.language_model.layers.{li}.mlp.experts.down_proj"] = 0.08
        plan_p = plan_allocation_from_headers(
            hdrs,
            "moe8",
            target_bpw=2.5,
            min_bpw=2.0,
            max_bpw=3.5,
            granularity="projection",
            sensitivity={"source": "noise-loo-kl", "projections": proj_sens},
            pin_spec="0:3.5,*.up_proj:2.0",
        )
        self.assertTrue(plan_p["requires_per_proj_runtime"])
        # Pin check: L0 gate/down pinned to 3.5 (rx2=7), *.up_proj overrides L0 up_proj to 2.0 (rx2=4)
        l0p = plan_p["layers"]["0"]["projections"]
        self.assertEqual(l0p["model.language_model.layers.0.mlp.experts.gate_proj"]["bpw_x2"], 7)
        self.assertEqual(l0p["model.language_model.layers.0.mlp.experts.down_proj"]["bpw_x2"], 7)
        self.assertEqual(l0p["model.language_model.layers.0.mlp.experts.up_proj"]["bpw_x2"], 4)
        # Non-pinned layers should allocate higher rate to down_proj than gate_proj!
        l3p = plan_p["layers"]["3"]["projections"]
        self.assertGreater(
            l3p["model.language_model.layers.3.mlp.experts.down_proj"]["bpw_x2"],
            l3p["model.language_model.layers.3.mlp.experts.gate_proj"]["bpw_x2"],
        )

        # Multi-target strictly KL-optimal pool overlap check
        sens_l = {"source": "kl-loo", "layers": {str(i): 0.005 * (i + 1) for i in range(8)}}
        mt = plan_multi_target_from_headers(
            hdrs, "moe8", [2.25, 2.5, 2.75], mode="target_bpw", min_bpw=2.0, max_bpw=3.5, sensitivity=sens_l
        )
        self.assertEqual(mt["schema_version"], "utq.plan.multi.v1")
        ps = mt["shard_pool_summary"]
        self.assertEqual(ps["total_layer_shards_across_targets"], 24)
        self.assertLess(ps["unique_shards_to_encode"], 24)
        self.assertGreater(ps["reused_shards"], 0)

        # Deterministic pool key stability
        k1 = shard_pool_key(
            model_dir_name="m", layer_idx=5, proj_rates=None, proj_cbs=None,
            rate_x2=5, cb_id=0, block_ldl=8, damp=1e-3, shrink_alpha=200.0,
            warm_steps=64, seed=0x55545131, used_hessian=True,
        )
        k2 = shard_pool_key(
            model_dir_name="m", layer_idx=5, proj_rates=None, proj_cbs=None,
            rate_x2=6, cb_id=0, block_ldl=8, damp=1e-3, shrink_alpha=200.0,
            warm_steps=64, seed=0x55545131, used_hessian=True,
        )
        self.assertNotEqual(k1, k2)
        self.assertEqual(bpw_to_bpw_x2("3.5"), 7)

    def test_hf_adapter_layer_discovery_excludes_mtp(self) -> None:
        from utq.adapters.hf_generic import HfGenericAdapter

        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            idx = {
                "weight_map": {
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "s0.safetensors",
                    "model.language_model.layers.0.linear_attn.in_proj_z.weight": "s0.safetensors",
                    "model.language_model.layers.0.linear_attn.out_proj.weight": "s0.safetensors",
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": "s0.safetensors",
                    "model.language_model.layers.1.self_attn.q_proj.weight": "s0.safetensors",
                    "model.language_model.layers.1.mlp.experts.gate_up_proj": "s0.safetensors",
                    "mtp.layers.0.mlp.experts.gate_up_proj": "s0.safetensors",
                    "mtp.layers.99.mlp.experts.gate_up_proj": "s0.safetensors",
                }
            }
            (d / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
            ad = HfGenericAdapter(d, scope="auto")
            self.assertEqual(ad.layer_prefix, "model.language_model.layers")
            self.assertEqual(ad.layer_indices(), [0, 1])

            d2 = pathlib.Path(td) / "kimi"
            d2.mkdir()
            idx2 = {
                "weight_map": {
                    "language_model.model.layers.0.mlp.gate_proj.weight": "s0.safetensors",
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed": "s1.safetensors",
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale": "s1.safetensors",
                }
            }
            (d2 / "model.safetensors.index.json").write_text(json.dumps(idx2), encoding="utf-8")
            ad2 = HfGenericAdapter(d2, scope="auto")
            self.assertEqual(ad2.layer_prefix, "language_model.model.layers")
            self.assertEqual(ad2.layer_indices(), [0, 1])
            self.assertTrue(ad2._has_moe_layer(1))
            self.assertFalse(ad2._has_moe_layer(0))

            # Top-level num_hidden_layers clamp (e.g. GLM-5.3-Flash MTP layer stored at layers.45.*)
            d3 = pathlib.Path(td) / "glm_mtp"
            d3.mkdir()
            idx3 = {
                "weight_map": {
                    "model.layers.0.mlp.gate_proj.weight": "s0.safetensors",
                    "model.layers.44.mlp.experts.0.gate_proj.weight": "s1.safetensors",
                    "model.layers.45.mlp.experts.0.gate_proj.weight": "s2.safetensors",
                    "model.layers.46.mlp.experts.0.gate_proj.weight": "s2.safetensors",
                }
            }
            (d3 / "model.safetensors.index.json").write_text(json.dumps(idx3), encoding="utf-8")
            (d3 / "config.json").write_text(json.dumps({"num_hidden_layers": 45}), encoding="utf-8")
            self.assertEqual(HfGenericAdapter(d3, scope="auto").layer_indices(), [0, 44])
            self.assertEqual(HfGenericAdapter(d3, scope="experts").layer_indices(), [44])

            # Nested text_config.num_hidden_layers clamp (multimodal VLM backbone + trailing MTP layer)
            d4 = pathlib.Path(td) / "vlm_mtp"
            d4.mkdir()
            idx4 = {
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": "s0.safetensors",
                    "model.language_model.layers.1.mlp.experts.gate_up_proj": "s0.safetensors",
                    "model.language_model.layers.2.mlp.experts.gate_up_proj": "s1.safetensors",
                }
            }
            (d4 / "model.safetensors.index.json").write_text(json.dumps(idx4), encoding="utf-8")
            (d4 / "config.json").write_text(
                json.dumps({"text_config": {"num_hidden_layers": 2}, "vision_config": {"depth": 24}}),
                encoding="utf-8",
            )
            self.assertEqual(HfGenericAdapter(d4, scope="auto").layer_indices(), [0, 1])
            self.assertEqual(HfGenericAdapter(d4, scope="experts").layer_indices(), [0, 1])


if __name__ == "__main__":
    unittest.main()
