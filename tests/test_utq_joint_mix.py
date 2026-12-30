# SPDX-License-Identifier: Apache-2.0
"""Tests for 1.0/5.5 bpw planning, joint dense+embed+lm_head+MoE exact knapsack, and Horizon TUI."""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import pathlib
import re
import struct
import sys
import tempfile
import time
import unittest
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.env import temporary_env  # noqa: E402
from utq._core.paths import read_safetensors_header  # noqa: E402
from utq.cli import build_parser  # noqa: E402
from utq.cli.cmd_index import CliUsageError, _cmd_mix  # noqa: E402
from utq.index import (  # noqa: E402
    AuxDonorSpec,
    DenseDonorSpec,
    MixHorizonTUI,
    build_utq_index,
    collect_router_stats_from_tensors,
    compute_recipe_rate_histogram,
    compute_source_stats,
    format_rate_histogram,
    mix_from_recipe,
    parse_mix_bpw_x2,
    plan_exact_per_expert_mix,
    plan_joint_mix,
    valid_mix_bpw_codebook,
)
from utq.index._joint_donors import EMPIRICAL_CURVE_1_6  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    decode_u8_b64,
    encode_f16_b64,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)

_ROLES = ("gate_proj", "up_proj", "down_proj")
_UNIT = 4096
_ANSI_RX = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class _FakeTTY(io.StringIO):
    def __init__(self, *, tty: bool = True) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def _mk_index(
    n_layers: int,
    n_experts: int,
    tiers: list[tuple[int, int]],
    h_fn: Any,
    *,
    unit: int = _UNIT,
    shard_ov: int = 16384,
) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}
    for rx2, cb in tiers:
        sk = f"r{rx2}_cb{cb}"
        shards: dict[str, Any] = {}
        slayers: dict[str, Any] = {}
        for lid in range(n_layers):
            tbe = unit * rx2
            shards[str(lid)] = {
                "filename": f"model-utq-L{lid:03d}.safetensors",
                "size_bytes": shard_ov + 3 * n_experts * tbe,
                "num_experts": n_experts,
                "projection_roles": list(_ROLES),
                "gu_signs_shared": True,
            }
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
        sources.append({
            "key": sk,
            "source_kind": "local",
            "local_dir": f"/nonexistent/{sk}",
            "bpw_x2": rx2,
            "codebook_id": cb,
            "metric_source": "hessian_weighted_error",
            "shards": shards,
        })
        source_stats[sk] = slayers
    return {
        "schema_version": "utq.index.v1",
        "base_model": "org/JointSynthMoE",
        "compat_fingerprint": "c" * 64,
        "author": "tester",
        "stats_metric_source": "hessian_weighted_error",
        "sources": sources,
        "source_stats": source_stats,
    }


def _write_utq_layer_shard(
    path: pathlib.Path,
    *,
    layer_id: int,
    moe_rx2: int,
    moe_cb: int,
    dense_rx2: int | None = None,
    dense_cb: int | None = None,
    n_experts: int = 2,
    seed: int = 42,
    encoder_tag: str | None = None,
) -> None:
    n_rt, n_cb = 1, 16
    nw = 4 * moe_rx2
    specs: list[TensorWriteSpec] = []
    rate_map: dict[str, int] = {}
    cb_map: dict[str, int] = {}
    orig_shapes: dict[str, list[int]] = {}
    su_alias: dict[str, str] = {}
    base_pfx = f"model.layers.{layer_id}.mlp.experts"
    su_bytes = struct.pack(f"<{n_experts * 4}I", *([0xA5A5A5A5] * (n_experts * 4)))
    for role in _ROLES:
        pfx = f"{base_pfx}.{role}"
        tw = bytes([moe_rx2 & 0xFF]) * (n_experts * n_rt * n_cb * nw * 4)
        sc = struct.pack(f"<{n_experts * 32}f", *([1.0] * (n_experts * 32)))
        specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [n_experts, n_rt, n_cb, nw], tw))
        specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [n_experts, 32], sc))
        if role == "up_proj":
            su_alias[pfx] = f"{base_pfx}.gate_proj.signs"
        else:
            specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", [n_experts, 4], su_bytes))
        rate_map[pfx] = moe_rx2
        cb_map[pfx] = moe_cb
        orig_shapes[pfx] = [n_experts, 32, 128]

    scope = "experts"
    if dense_rx2 is not None and dense_cb is not None:
        scope = "all"
        dnw = 4 * dense_rx2
        dpfx = f"model.layers.{layer_id}.self_attn.q_proj"
        d_tw = bytes([dense_rx2 & 0xFF]) * (2 * n_cb * dnw * 4)
        d_sc = struct.pack("<64f", *([1.0] * 64))
        d_su = struct.pack("<4I", *([0x5A5A5A5A] * 4))
        specs.append(TensorWriteSpec(f"{dpfx}.trellis", "U32", [2, n_cb, dnw], d_tw))
        specs.append(TensorWriteSpec(f"{dpfx}.scales", "F32", [64], d_sc))
        specs.append(TensorWriteSpec(f"{dpfx}.signs", "U32", [4], d_su))
        rate_map[dpfx] = dense_rx2
        cb_map[dpfx] = dense_cb
        orig_shapes[dpfx] = [64, 128]

    meta: dict[str, str] = {
        "schema_version": "utq.v1",
        "min_reader_version": "1",
        "layer_idx": str(layer_id),
        "scope": scope,
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "codebook_map_json": json.dumps(cb_map, sort_keys=True),
        "bpw_x2_map_json": json.dumps(rate_map, sort_keys=True),
        "signs_alias_json": json.dumps(su_alias, sort_keys=True),
        "orig_shapes_json": json.dumps(orig_shapes, sort_keys=True),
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
    if encoder_tag:
        meta["encoder_tag"] = encoder_tag
    if max(rate_map.values()) >= 13:
        meta["required_features_json"] = json.dumps(["rate_high"])
    if len(set(cb_map.values())) == 1:
        meta["codebook_id"] = str(next(iter(cb_map.values())))
    if len(set(rate_map.values())) == 1:
        meta["bpw_x2"] = str(next(iter(rate_map.values())))
    write_aligned_safetensors_streaming(path, specs, metadata=meta)


def _write_aux_utq_shard(path: pathlib.Path, *, pfx: str, rx2: int, cb: int, n_rt: int = 2, n_cb: int = 16) -> None:
    nw = 4 * rx2
    specs = [
        TensorWriteSpec(f"{pfx}.trellis", "U32", [n_rt, n_cb, nw], bytes([rx2 & 0xFF]) * (n_rt * n_cb * nw * 4)),
        TensorWriteSpec(f"{pfx}.scales", "F32", [n_rt * 32], struct.pack(f"<{n_rt * 32}f", *([1.0] * (n_rt * 32)))),
        TensorWriteSpec(f"{pfx}.signs", "U32", [n_cb // 4], struct.pack(f"<{n_cb // 4}I", *([0x33333333] * (n_cb // 4)))),
    ]
    kind = "embedding" if pfx.endswith("embed_tokens") else "dense"
    meta = {
        "schema_version": "utq.v1",
        "min_reader_version": "1",
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "codebook_id": str(cb),
        "bpw_x2": str(rx2),
        "codebook_map_json": json.dumps({pfx: cb}),
        "bpw_x2_map_json": json.dumps({pfx: rx2}),
        "kind_map_json": json.dumps({pfx: kind}),
        "orig_shapes_json": json.dumps({pfx: [n_rt * 32, n_cb * 8]}),
        "model_fingerprint": "f" * 64,
        "seed": "42",
        "rot_out": "false",
        "tail_bite": "true",
        "signs_dtype": "packed_1bit_u32",
        "tile_shape": "32x8",
        "hadamard_block": "128",
        "scale_factor": "128.0",
    }
    write_aligned_safetensors_streaming(path, specs, metadata=meta)


class TestUtqJointMix(unittest.TestCase):
    def test_r2_cb0_and_r11_cb2_exact_dp_and_rate_compat(self) -> None:
        self.assertEqual(parse_mix_bpw_x2("1.0"), 2)
        self.assertEqual(parse_mix_bpw_x2(1.0), 2)
        self.assertEqual(parse_mix_bpw_x2("5.5"), 11)
        self.assertEqual(parse_mix_bpw_x2(5.5), 11)
        self.assertTrue(valid_mix_bpw_codebook(2, 0))
        self.assertFalse(valid_mix_bpw_codebook(2, 1))
        self.assertTrue(valid_mix_bpw_codebook(11, 2))
        self.assertTrue(valid_mix_bpw_codebook(11, 1))
        self.assertFalse(valid_mix_bpw_codebook(11, 0))
        with self.assertRaises(ValueError):
            parse_mix_bpw_x2("0.5")

        tiers = [(2, 0), (3, 0), (4, 0), (11, 1), (11, 2)]

        def h_fn(lid: int, e: int, ri: int, rx2: int, cb: int) -> float:
            base = EMPIRICAL_CURVE_1_6[rx2] * (1.0 + 0.4 * e + 0.2 * lid) * (1.0 + 0.5 * ri)
            if rx2 == 11:
                return base * (0.85 if ((e == 0 and cb == 2) or (e == 1 and cb == 1)) else 1.15)
            return base

        idx = _mk_index(2, 2, tiers, h_fn)
        # Tight budget between 1.0 and 1.5 bpw: must select r2_cb0 on some experts and stay <= cap
        min_b = 2 * (16384 + 3 * 2 * _UNIT * 2)
        cap_low = min_b + 6 * _UNIT + 64
        rec_low = plan_exact_per_expert_mix(idx, target_bytes=cap_low, tie_mode="gu", max_k=2)
        self.assertLessEqual(rec_low["estimated_total_bytes"], cap_low)
        self.assertLess(rec_low["avg_quant_bpw"], 1.5)
        self.assertGreaterEqual(rec_low["avg_quant_bpw"], 1.0)
        hist_low = dict((lbl, cnt) for lbl, cnt, _ in compute_recipe_rate_histogram(rec_low))
        self.assertIn("1.0b", hist_low)

        # High 5.5 bpw budget: must exploit per-expert cb1 vs cb2 preferences at rx2=11
        cap_hi = 2 * (16384 + 3 * 2 * _UNIT * 11) + 128
        rec_hi = plan_exact_per_expert_mix(idx, target_bytes=cap_hi, tie_mode="gu", max_k=2)
        self.assertLessEqual(rec_hi["estimated_total_bytes"], cap_hi)
        self.assertAlmostEqual(rec_hi["avg_quant_bpw"], 5.5, places=4)
        hist_hi = dict((lbl, cnt) for lbl, cnt, _ in compute_recipe_rate_histogram(rec_hi))
        self.assertIn("5.5b/cb1", hist_hi)
        self.assertIn("5.5b/cb2", hist_hi)

    def test_r2_cb0_and_r11_cb2_on_disk_stats_index_and_assembly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_r2_r11_") as td:
            root = pathlib.Path(td)
            d_r2, d_r3, d_r11 = root / "src_r2", root / "src_r3", root / "src_r11"
            for d in (d_r2, d_r3, d_r11):
                d.mkdir()
            _write_utq_layer_shard(d_r2 / "model-utq-L000.safetensors", layer_id=0, moe_rx2=2, moe_cb=0)
            _write_utq_layer_shard(d_r3 / "model-utq-L000.safetensors", layer_id=0, moe_rx2=3, moe_cb=0)
            _write_utq_layer_shard(d_r11 / "model-utq-L000.safetensors", layer_id=0, moe_rx2=11, moe_cb=2)

            for d in (d_r2, d_r3, d_r11):
                st = compute_source_stats(d, base_model="org/R2R11Test")
                self.assertEqual(st["schema_version"], "utq.stats.v1")

            idx_doc = build_utq_index([d_r2, d_r3, d_r11], out_path=root / "utq_index.json", base_model="org/R2R11Test")
            self.assertEqual([s["key"] for s in idx_doc["sources"]], ["r2_cb0", "r3_cb0", "r11_cb2"])

            # Mix ragged 1.0 + 1.5 bpw shard on disk and verify rate_1p0 feature emission
            s_r2_sz = int(idx_doc["sources"][0]["shards"]["0"]["size_bytes"])
            tbe_unit = int(idx_doc["source_stats"]["r2_cb0"]["0"]["projections"]["gate_proj"]["trellis_bytes_per_expert"]) // 2
            cap_r2_r3 = s_r2_sz + 3 * tbe_unit + 64
            rec_r2 = plan_exact_per_expert_mix(idx_doc, target_bytes=cap_r2_r3, tie_mode="gud", max_k=2)
            self.assertLessEqual(rec_r2["estimated_total_bytes"], cap_r2_r3)
            out_r2 = root / "out_r2_r3"
            res_r2 = mix_from_recipe(rec_r2, out_r2, finalize=True, base_manifest_sha256="1" * 64, no_tui=True, quiet=True)
            self.assertTrue(res_r2["ok"])
            verify_utq_dir(out_r2, strict_align=False, verify_hashes=True)
            sh_r2 = out_r2 / "model-utq-L000.safetensors"
            hdr_r2, dstart_r2, _ = read_safetensors_header(sh_r2)
            req_feats_r2 = json.loads(hdr_r2["__metadata__"]["required_features_json"])
            self.assertIn("rate_1p0", req_feats_r2)
            cfg_r2 = json.loads((out_r2 / "utq_config.json").read_text(encoding="utf-8"))
            self.assertIn("rate_1p0", cfg_r2["required_features"])
            eb_info = hdr_r2["model.layers.0.mlp.experts.gate_proj.expert_bpw_x2"]
            with sh_r2.open("rb") as fh:
                fh.seek(dstart_r2 + int(eb_info["data_offsets"][0]))
                rates_disk = list(fh.read(int(eb_info["data_offsets"][1]) - int(eb_info["data_offsets"][0])))
            self.assertEqual(sorted(rates_disk), [2, 3])

            # Mix uniform 5.5 bpw (r11_cb2) end-to-end with finalize=True + verify_utq_dir
            s_r11_sz = int(idx_doc["sources"][2]["shards"]["0"]["size_bytes"])
            rec_r11 = plan_exact_per_expert_mix(idx_doc, target_bytes=s_r11_sz, tie_mode="gu", max_k=2)
            self.assertEqual(rec_r11["layers"]["0"]["source"], "r11_cb2")
            out_r11 = root / "out_r11"
            res_r11 = mix_from_recipe(rec_r11, out_r11, finalize=True, base_manifest_sha256="1" * 64, no_tui=True, quiet=True)
            self.assertTrue(res_r11["ok"])
            verify_utq_dir(out_r11, strict_align=False, verify_hashes=True)

    def test_joint_knapsack_exact_byte_ceiling_matches_brute_force(self) -> None:
        tiers = [(2, 0), (4, 0), (6, 0)]

        def h_fn(lid: int, e: int, ri: int, rx2: int, cb: int) -> float:
            return EMPIRICAL_CURVE_1_6[rx2] * (1.0 + 0.5 * e + 0.3 * lid) * (1.0 + 0.4 * ri)

        idx = _mk_index(2, 2, tiers, h_fn)
        rprof = collect_router_stats_from_tensors(
            {0: [([0, 1], [0.75, 0.25])], 1: [([0, 1], [0.35, 0.65])]},
            {0: 2, 1: 2},
            base_model="org/JointSynthMoE",
        )
        d35 = DenseDonorSpec(key="dense_r7_cb0", bpw_x2=7, codebook_id=0, layer_bytes={"0": 16384, "1": 16384}, layer_losses={"0": 0.90, "1": 0.55})
        d50 = DenseDonorSpec(key="dense_r10_cb2", bpw_x2=10, codebook_id=2, layer_bytes={"0": 24576, "1": 24576}, layer_losses={"0": 0.15, "1": 0.10})
        e35 = AuxDonorSpec(key="embed_r7_cb0", bpw_x2=7, codebook_id=0, size_bytes=20000, loss=0.40)
        e50 = AuxDonorSpec(key="embed_r10_cb2", bpw_x2=10, codebook_id=2, size_bytes=31000, loss=0.10)
        lm40 = AuxDonorSpec(key="lm_head_r8_cb2", bpw_x2=8, codebook_id=2, size_bytes=22000, loss=0.65)
        lm50 = AuxDonorSpec(key="lm_head_r10_cb2", bpw_x2=10, codebook_id=2, size_bytes=30500, loss=0.12)

        min_total = 2 * (16384 + 3 * 2 * _UNIT * 2) + 20000 + 22000
        for extra in (0, 3 * _UNIT + 12, 11 * _UNIT + 777, 22 * _UNIT + 19500):
            cap = min_total + extra
            rec = plan_joint_mix(
                idx,
                target_bytes=cap,
                dense_donors=[d35, d50],
                embed_donors=[e35, e50],
                lm_head_donors=[lm40, lm50],
                router_profile=rprof,
                tie_mode="gud",
                max_k=2,
            )
            self.assertLessEqual(rec["estimated_total_bytes"], cap)
            self.assertEqual(rec["joint_plan"]["total_bytes"], rec["estimated_total_bytes"])
            self.assertEqual(rec["joint_plan"]["headroom_bytes"], cap - rec["estimated_total_bytes"])

            # Exhaustive brute-force reference across all (dense_0, dense_1, embed, lm_head, moe_experts)
            m_r = rec["role_marginals"]
            geo_m = (m_r[0] * m_r[1] * m_r[2]) ** (1.0 / 3.0)
            r_sc = [(1.0 / 3.0) * (geo_m / m_r[i]) for i in range(3)]
            p_l = [
                [0.75**2 / (0.75**2 + 0.25**2), 0.25**2 / (0.75**2 + 0.25**2)],
                [0.35**2 / (0.35**2 + 0.65**2), 0.65**2 / (0.35**2 + 0.65**2)],
            ]
            d_list = [d35, d50]
            tier_rx2 = [t[0] for t in tiers]
            per_l: list[list[tuple[int, float]]] = []
            for lid in range(2):
                opts_l: list[tuple[int, float]] = []
                for dd in d_list:
                    for asg in itertools.product(range(len(tiers)), repeat=2):
                        rb = 12 if len(set(asg)) > 1 else 0
                        tb = dd.layer_bytes[str(lid)] + sum(3 * _UNIT * tier_rx2[t] for t in asg) + rb
                        ml = sum(
                            p_l[lid][e] * sum(h_fn(lid, e, ri, tier_rx2[asg[e]], 0) * r_sc[ri] for ri in range(3))
                            for e in range(2)
                        )
                        assert dd.layer_losses is not None
                        opts_l.append((tb, ml + dd.layer_losses[str(lid)]))
                per_l.append(opts_l)
            bf_best = 1e300
            for eb in (e35, e50):
                for hb in (lm40, lm50):
                    for b0, l0 in per_l[0]:
                        for b1, l1 in per_l[1]:
                            if b0 + b1 + eb.size_bytes + hb.size_bytes <= cap:
                                assert eb.loss is not None and hb.loss is not None
                                tot_l = l0 + l1 + eb.loss + hb.loss
                                if tot_l < bf_best:
                                    bf_best = tot_l

            # Compute achieved loss of `rec`
            sk_to_rx2 = {s["key"]: int(s["bpw_x2"]) for s in idx["sources"]}
            dp_loss = 0.0
            jp = rec["joint_plan"]
            for lid in range(2):
                lk = str(lid)
                dd = d35 if jp["layer_dense_donor"][lk] == d35.key else d50
                assert dd.layer_losses is not None
                dp_loss += dd.layer_losses[lk]
                lspec = rec["layers"][lk]
                if lspec["mode"] == "whole_layer":
                    rs = [sk_to_rx2[lspec["source"]]] * 2
                else:
                    ps = lspec["projections"]["gate_proj"]
                    rs = [sk_to_rx2[ps]] * 2 if isinstance(ps, str) else decode_u8_b64(ps["expert_bpw_x2_b64"], expected_len=2)
                for e in range(2):
                    dp_loss += p_l[lid][e] * sum(h_fn(lid, e, ri, rs[e], 0) * r_sc[ri] for ri in range(3))
            dp_loss += (e35.loss if jp["embed"]["key"] == e35.key else e50.loss)  # type: ignore[operator]
            dp_loss += (lm40.loss if jp["lm_head"]["key"] == lm40.key else lm50.loss)  # type: ignore[operator]
            self.assertAlmostEqual(dp_loss, bf_best, places=6)

    def test_joint_dense_crossover_8gb_vs_12gb_empirical_physics(self) -> None:
        # 4 layers, 8 experts/layer, dense is ~8% of layer params (matching 35B-A3B empirical physics)
        n_layers, n_experts = 4, 8
        tiers = [(2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)]
        idx = _mk_index(n_layers, n_experts, tiers, lambda lid, e, ri, rx2, cb: EMPIRICAL_CURVE_1_6[rx2] * (1.0 + 0.05 * e))

        # Per-layer MoE +0.5 bpw step = 8 * 3 * 4096 = 98,304 B -> dense +0.5 bpw step ~ 8% = 8,192 B
        # Dense 3.5 (rx2=7) vs 5.0 (rx2=10): +3 steps = +24,576 B/layer
        d35 = DenseDonorSpec(key="dense_r7_cb0", bpw_x2=7, codebook_id=0, layer_bytes={str(i): 16384 + 7 * 8192 for i in range(n_layers)})
        d50 = DenseDonorSpec(key="dense_r10_cb2", bpw_x2=10, codebook_id=2, layer_bytes={str(i): 16384 + 10 * 8192 for i in range(n_layers)})
        # Embed and lm_head: +0.5 bpw step ~ 1.33 * one MoE layer step (~131,072 B)
        e35 = AuxDonorSpec(key="embed_r7_cb0", bpw_x2=7, codebook_id=0, size_bytes=7 * 131072)
        e50 = AuxDonorSpec(key="embed_r10_cb2", bpw_x2=10, codebook_id=2, size_bytes=10 * 131072)
        lm40 = AuxDonorSpec(key="lm_head_r8_cb2", bpw_x2=8, codebook_id=2, size_bytes=8 * 131072)
        lm50 = AuxDonorSpec(key="lm_head_r10_cb2", bpw_x2=10, codebook_id=2, size_bytes=10 * 131072)

        moe_step_layer = 3 * n_experts * _UNIT  # 98,304 B per +0.5 bpw per layer
        # 8 GB regime: avg ~1.75 bpw MoE (3.5 half-bits) + 3.5 dense + 3.5 embed + 4.0 lm_head
        cap_8gb = int(n_layers * (d35.layer_bytes["0"] + 3.5 * moe_step_layer) + e35.size_bytes + lm40.size_bytes)
        rec_8gb = plan_joint_mix(
            idx, target_bytes=cap_8gb, dense_donors=[d35, d50], embed_donors=[e35, e50], lm_head_donors=[lm40, lm50],
            tie_mode="gu", max_k=2,
        )
        self.assertLessEqual(rec_8gb["estimated_total_bytes"], cap_8gb)
        jp8 = rec_8gb["joint_plan"]
        self.assertTrue(all(v == "dense_r7_cb0" for v in jp8["layer_dense_donor"].values()), f"Expected 3.5 dense at 8GB, got {jp8['layer_dense_donor']}")
        self.assertEqual(jp8["embed"]["key"], "embed_r7_cb0")
        self.assertEqual(jp8["lm_head"]["key"], "lm_head_r8_cb2")

        # 12 GB regime: avg ~2.75 bpw MoE (5.5 half-bits) + 5.0 dense + 3.5 embed + 5.0 lm_head
        cap_12gb = int(n_layers * (d50.layer_bytes["0"] + 5.5 * moe_step_layer) + e35.size_bytes + lm50.size_bytes)
        rec_12gb = plan_joint_mix(
            idx, target_bytes=cap_12gb, dense_donors=[d35, d50], embed_donors=[e35, e50], lm_head_donors=[lm40, lm50],
            tie_mode="gu", max_k=2,
        )
        self.assertLessEqual(rec_12gb["estimated_total_bytes"], cap_12gb)
        jp12 = rec_12gb["joint_plan"]
        self.assertTrue(all(v == "dense_r10_cb2" for v in jp12["layer_dense_donor"].values()), f"Expected 5.0 dense at 12GB, got {jp12['layer_dense_donor']}")
        self.assertEqual(jp12["embed"]["key"], "embed_r7_cb0")
        self.assertEqual(jp12["lm_head"]["key"], "lm_head_r10_cb2")

    def test_joint_exact_combines_layers_once_across_aux_pairs(self) -> None:
        from unittest.mock import patch

        from utq.index import _joint_solver as solver

        idx = _mk_index(2, 3, [(4, 0), (5, 0), (6, 0)], lambda lid, e, i, r, c: (1 + e) / r)
        embed = [AuxDonorSpec("small", 7, 0, 4000, 1.0), AuxDonorSpec("large", 9, 2, 5001, 0.0)]
        with patch.object(solver, "combine_layers_exact_bytes", wraps=solver.combine_layers_exact_bytes) as combine:
            rec = plan_joint_mix(idx, target_bytes=400000, embed_donors=embed)
        combine.assert_called_once()
        self.assertEqual(rec["joint_plan"]["embed"]["key"], "large")
        self.assertEqual(rec["planner"], "joint_exact_dp")

    def test_qwen4_joint_plan_large_budget(self) -> None:
        n_layers, experts, unit = 40, 256, 65536
        tiers = [(r, 0 if r < 8 else 2) for r in range(2, 15)]
        idx = _mk_index(n_layers, experts, tiers, lambda lid, e, i, r, c: (1 + e / 256) * EMPIRICAL_CURVE_1_6[r],
                        unit=unit)
        idx["required_features"] = ["rate_high"]
        dense = [
            DenseDonorSpec(f"dense-{r / 2:.1f}", r, 2, {str(i): unit * (31 * r + r % 3) for i in range(n_layers)})
            for r in (9, 10, 11, 12, 14)
        ]
        embed = [AuxDonorSpec(f"embed-{r}", r, 2, r * 1024 * unit, loss) for r, loss in [(9, 10.0), (12, 0.0)]]
        cap = 16 << 30
        start = time.perf_counter()
        rec = plan_joint_mix(idx, target_bytes=cap, dense_donors=dense, embed_donors=embed)
        self.assertLess(time.perf_counter() - start, 30.0)
        self.assertEqual(rec["planner"], "joint_lagrangian")
        self.assertEqual(len(rec["layers"]), n_layers)
        jp = rec["joint_plan"]
        self.assertEqual(jp["embed"]["key"], "embed-12")
        self.assertEqual(len(jp["layer_dense_donor"]), n_layers)
        self.assertNotEqual(set(jp["layer_dense_donor"].values()), {"dense-4.5"})
        self.assertEqual(jp["total_bytes"], jp["moe_trellis_bytes"] + jp["ragged_overhead_bytes"]
                         + sum(jp["layer_dense_bytes"].values()) + jp["embed_bytes"])
        self.assertLessEqual(jp["total_bytes"], cap)
        self.assertLess(jp["headroom_bytes"], 3 * unit)

    def test_joint_lagrangian_respects_tier_subset_and_metadata(self) -> None:
        from utq.index._exact_lagrangian import solve_lagrangian_items

        rows = [[100.0 if t < favored else 0.0 for t in range(5)] for favored in [1, 2, 3, 4]]
        items = [[(0, 3.0), (40, 0.0)], [(0, 4.0), (10, 0.0)]]
        for k in (1, 2, 3):
            subsets = list(itertools.combinations(range(1, 5), k))
            cap = 550
            (ts,), picks = solve_lagrangian_items(
                [rows], [[1] * 4], 100, [2, 3, 4, 5, 6], None, subsets, cap, "gud", True, items,
            )
            self.assertLessEqual(len(set(ts)), k)
            self.assertGreaterEqual(min(ts), 1)
            used = sum((t - 1) * 100 for t in ts) + 24 * (len(set(ts)) > 1)
            used += sum(item[pick][0] for item, pick in zip(items, picks))
            self.assertLessEqual(used, cap)

    def test_joint_max_rates_cap_strictly_enforced(self) -> None:
        tiers = [(2, 0), (3, 0), (4, 0), (6, 0), (11, 2)]
        idx = _mk_index(3, 4, tiers, lambda lid, e, ri, rx2, cb: EMPIRICAL_CURVE_1_6[rx2] * (1.0 + 0.6 * lid + 0.3 * e))
        min_b = 3 * (16384 + 3 * 4 * _UNIT * 2)
        cap = min_b + 30 * _UNIT
        rec = plan_joint_mix(idx, target_bytes=cap, max_k=2, max_rates=2, tie_mode="gu")
        self.assertLessEqual(rec["estimated_total_bytes"], cap)
        self.assertEqual(rec["joint_plan"]["max_rates"], 2)
        self.assertLessEqual(len(rec["joint_plan"]["active_expert_tiers"]), 2)
        hist = compute_recipe_rate_histogram(rec)
        self.assertLessEqual(len(hist), 2)

    def test_joint_end_to_end_disk_donors_cli_and_zero_ansi_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_joint_cli_") as td:
            root = pathlib.Path(td)
            s_r3, s_r4, s_r6 = root / "moe_r3", root / "moe_r4", root / "moe_r6"
            d_35, d_50 = root / "dense_35", root / "dense_50"
            for d in (s_r3, s_r4, s_r6, d_35, d_50):
                d.mkdir()
            for lid in (0, 1):
                fn = f"model-utq-L{lid:03d}.safetensors"
                _write_utq_layer_shard(s_r3 / fn, layer_id=lid, moe_rx2=3, moe_cb=0)
                _write_utq_layer_shard(s_r4 / fn, layer_id=lid, moe_rx2=4, moe_cb=0)
                _write_utq_layer_shard(s_r6 / fn, layer_id=lid, moe_rx2=6, moe_cb=0)
                _write_utq_layer_shard(d_35 / fn, layer_id=lid, moe_rx2=3, moe_cb=0, dense_rx2=7, dense_cb=0)
                _write_utq_layer_shard(d_50 / fn, layer_id=lid, moe_rx2=6, moe_cb=0, dense_rx2=10, dense_cb=2)
            _write_aux_utq_shard(d_35 / "model-utq-embed.safetensors", pfx="model.embed_tokens", rx2=7, cb=0)
            _write_aux_utq_shard(d_50 / "model-utq-embed.safetensors", pfx="model.embed_tokens", rx2=10, cb=2)
            _write_aux_utq_shard(d_35 / "model-utq-lm_head.safetensors", pfx="lm_head", rx2=8, cb=2)
            _write_aux_utq_shard(d_50 / "model-utq-lm_head.safetensors", pfx="lm_head", rx2=10, cb=2)

            for d in (s_r3, s_r4, s_r6):
                compute_source_stats(d, base_model="org/JointDiskModel")
            idx_path = root / "utq_index.json"
            build_utq_index([s_r3, s_r4, s_r6], out_path=idx_path, base_model="org/JointDiskModel", base_manifest_sha256="2" * 64)

            # Generous cap fits 5.0 dense + embed + lm_head + 3.0 MoE; test CLI `--json` with ZERO ANSI leaks even on a TTY!
            cap_bytes = 2_000_000
            out_json = root / "out_json"
            parser = build_parser()
            args_json = parser.parse_args([
                "mix", "--index", str(idx_path),
                "--target-bytes", str(cap_bytes),
                "--joint-dense",
                "--dense-donor", str(d_35), "--dense-donor", str(d_50),
                "--embed-donor", str(d_35), "--embed-donor", str(d_50),
                "--lm-head-donor", str(d_35), "--lm-head-donor", str(d_50),
                "--max-rates", "2",
                "--json",
                "-o", str(out_json),
            ])
            fake_out = _FakeTTY(tty=True)
            fake_err = _FakeTTY(tty=True)
            with temporary_env({
                "UTQ_NO_TUI": "", "UTQ_QUIET": "", "NO_COLOR": "",
                "CI": "", "GITHUB_ACTIONS": "", "TERM": "xterm-256color",
            }):
                with contextlib.redirect_stdout(fake_out), contextlib.redirect_stderr(fake_err):
                    rc = _cmd_mix(args_json)
            self.assertEqual(rc, 0)
            self.assertNotIn("\x1b", fake_out.getvalue())
            self.assertNotIn("\x1b", fake_err.getvalue())
            payload = json.loads(fake_out.getvalue())
            self.assertTrue(payload["mix"]["ok"])
            self.assertLessEqual(payload["plan"]["estimated_total_bytes"], cap_bytes)
            self.assertTrue((out_json / "model-utq-embed.safetensors").is_file())
            self.assertTrue((out_json / "model-utq-lm_head.safetensors").is_file())
            actual_disk_bytes = sum(p.stat().st_size for p in out_json.glob("*.safetensors"))
            self.assertLessEqual(actual_disk_bytes, cap_bytes)
            verify_utq_dir(out_json, strict_align=True, verify_hashes=True)

            # Test `--no-tui` mode: zero ANSI escapes, includes rate histogram in stdout
            out_notui = root / "out_notui"
            args_notui = parser.parse_args([
                "mix", "--index", str(idx_path),
                "--target-bytes", str(cap_bytes),
                "--dense-donor", str(d_35), "--dense-donor", str(d_50),
                "--no-tui",
                "-o", str(out_notui),
            ])
            buf_out, buf_err = _FakeTTY(tty=True), _FakeTTY(tty=True)
            with temporary_env({
                "UTQ_NO_TUI": "", "UTQ_QUIET": "", "NO_COLOR": "",
                "CI": "", "GITHUB_ACTIONS": "", "TERM": "xterm-256color",
            }):
                with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                    rc2 = _cmd_mix(args_notui)
            self.assertEqual(rc2, 0)
            self.assertNotIn("\x1b", buf_out.getvalue())
            self.assertNotIn("\x1b", buf_err.getvalue())
            self.assertIn("Rates:", buf_out.getvalue())

            # Mutual exclusion checks
            args_bad = parser.parse_args([
                "mix", "--index", str(idx_path), "--target-bytes", str(cap_bytes),
                "--joint-dense", "--to-hf", "org/nope",
            ])
            with self.assertRaises(CliUsageError):
                _cmd_mix(args_bad)

            # Security/pinning guards on joint_plan recipes
            from utq.index._carrier import _copy_aux_shard_file
            from utq.index.publish import publish_recipe_to_hf
            from utq.pack import canonical_json_sha256

            rec_joint = json.loads((out_json / "utq_recipe.json").read_text(encoding="utf-8"))
            self.assertNotIn("local_dir", json.dumps(rec_joint))
            self.assertNotIn(str(d_50), json.dumps(rec_joint))
            rj = json.loads(json.dumps(rec_joint))
            rj.pop("provenance_only", None)
            rj.pop("recipe_sha256", None)
            src_map = {"r3_cb0": s_r3, "r4_cb0": s_r4, "r6_cb0": s_r6}
            [sd.update(source_kind="local", local_dir=str(src_map[dk])) for dk, sd in rj["sources"].items()]
            [dinfo.update(local_dir=str(d_50)) for dinfo in rj["joint_plan"]["dense_donors"].values()]
            [rj["joint_plan"][f].update(path=str(d_50 / f"model-utq-{f}.safetensors")) for f in ("embed", "lm_head") if isinstance(rj["joint_plan"].get(f), dict)]
            rj["recipe_sha256"] = canonical_json_sha256(rj)
            with self.assertRaisesRegex(ValueError, "does not yet support joint_plan"):
                publish_recipe_to_hf(rj, "org/nope", dry_run=True, base_manifest_sha256="3" * 64)
            with self.assertRaisesRegex(ValueError, "source_kind='local' is forbidden"):
                mix_from_recipe(rj, root / "out_allow_local_false", allow_local=False, finalize=False, no_tui=True, quiet=True)
            with self.assertRaisesRegex(ValueError, "local_checkpoint_dir cannot be combined with joint_plan"):
                mix_from_recipe(rj, root / "out_loc_ckpt", local_checkpoint_dir=out_json, finalize=True, base_manifest_sha256="3" * 64, no_tui=True, quiet=True)

            # Rewritten aux donor & invalid safetensors rejected atomically
            aux_src, tampered_dir = d_50 / "model-utq-embed.safetensors", root / "aux_tampered"
            tampered_dir.mkdir()
            with self.assertRaises(ValueError):
                _copy_aux_shard_file(
                    aux_src, "model-utq-embed.safetensors", tampered_dir, expected_filenames=set(),
                    expected_paths=[], expected_shas={}, expected_size_bytes=aux_src.stat().st_size,
                    expected_sha256="0" * 64,
                )
            bad_aux = root / "bad_embed.safetensors"
            bad_aux.write_bytes(b"not-a-safetensors-file")
            with self.assertRaises(ValueError):
                _copy_aux_shard_file(
                    bad_aux, "model-utq-embed.safetensors", tampered_dir,
                    expected_filenames=set(), expected_paths=[], expected_shas={},
                )
            self.assertFalse((tampered_dir / "model-utq-embed.safetensors").exists())
            rec_bad_dense = json.loads(json.dumps(rec_joint))
            for dinfo in rec_bad_dense["joint_plan"]["dense_donors"].values():
                if dinfo.get("layer_shas"):
                    dinfo["layer_shas"] = {k: "0" * 64 for k in dinfo["layer_shas"]}
            with self.assertRaises(ValueError):
                mix_from_recipe(rec_bad_dense, root / "out_bad_dense", finalize=False, no_tui=True, quiet=True)
            from utq.index._carrier import _resolve_joint_carrier_plan, _resolve_joint_carrier_shas
            rec_unpinned_aux = json.loads(json.dumps(rec_joint))
            for field in ("embed", "lm_head"):
                if isinstance(rec_unpinned_aux["joint_plan"].get(field), dict):
                    rec_unpinned_aux["joint_plan"][field]["path"] = str(d_50 / f"model-utq-{field}.safetensors")
                    rec_unpinned_aux["joint_plan"][field].pop("sha256", None)
                    break
            with self.assertRaisesRegex(ValueError, "missing required sha256/size_bytes pin"):
                _resolve_joint_carrier_plan(rec_unpinned_aux, allow_local=True)
            rec_unpinned_dense = json.loads(json.dumps(rec_joint))
            [dinfo.update(local_dir=str(d_50)) or dinfo.pop("layer_shas", None) for dinfo in rec_unpinned_dense["joint_plan"]["dense_donors"].values()]
            with self.assertRaisesRegex(ValueError, "missing required layer_shas pin"):
                _resolve_joint_carrier_shas(rec_unpinned_dense)

    def test_horizon_tui_live_ansi_and_no_tui_smoke(self) -> None:
        tiers = [(2, 0), (3, 0), (4, 0)]
        idx = _mk_index(4, 2, tiers, lambda lid, e, ri, rx2, cb: EMPIRICAL_CURVE_1_6[rx2] * (1.0 + 0.3 * e))
        d35 = DenseDonorSpec(key="dense_r7_cb0", bpw_x2=7, codebook_id=0, layer_bytes={str(i): 16384 for i in range(4)})
        e35 = AuxDonorSpec(key="embed_r7_cb0", bpw_x2=7, codebook_id=0, size_bytes=32768)
        lm40 = AuxDonorSpec(key="lm_head_r8_cb2", bpw_x2=8, codebook_id=2, size_bytes=32768)
        cap = 4 * (16384 + 3 * 2 * _UNIT * 3) + 65536
        rec = plan_joint_mix(idx, target_bytes=cap, dense_donors=[d35], embed_donors=[e35], lm_head_donors=[lm40])

        tty_buf = _FakeTTY(tty=True)
        with temporary_env({
            "UTQ_NO_TUI": "", "UTQ_QUIET": "", "NO_COLOR": "",
            "CI": "", "GITHUB_ACTIONS": "", "TERM": "xterm-256color",
        }):
            with MixHorizonTUI(
                title="JointSynthMoE",
                subtitle="joint mix",
                layer_keys=["0", "1", "2", "3"],
                include_solve=True,
                include_aux=True,
                include_finalize=True,
                stream=tty_buf,
                min_interval_s=0.0,
                width=96,
            ) as tui:
                self.assertTrue(tui.live)
                tui.start_solve(total_cands=4, detail="searching")
                tui.update_solve(2, 4, "emb=3.5 lm=4.0")
                tui.finish_solve(rec)
                tui.start_assemble(4)
                tui.layer_done("0", mode="per_expert", bytes_fetched=1024, elapsed_s=0.0, resumed=True)
                tui.layer_start("1", mode="per_expert")
                tui.layer_done("1", mode="per_expert", bytes_fetched=65536, elapsed_s=0.5)
                tui.layer_start("2", mode="per_expert")
                mid_frame = tui.render_frame(color=False, width=96)
                self.assertLessEqual(len(mid_frame.splitlines()), 18)
                self.assertIn("Solve budget", mid_frame)
                self.assertIn("Assemble shards", mid_frame)
                self.assertIn("▪", mid_frame)
                self.assertIn("█", mid_frame)
                self.assertIn("▒", mid_frame)
                self.assertIn("░", mid_frame)
                tui.layer_done("2", mode="per_expert", bytes_fetched=131072, elapsed_s=0.4)
                tui.layer_done("3", mode="per_expert", bytes_fetched=196608, elapsed_s=0.4)
                tui.finish_assemble("3 mixed, 1 resumed")
                tui.start_aux(2)
                tui.aux_done(2, "embed+lm_head")
                tui.finish_aux("2 shards")
                tui.start_finalize()
                hist = tui.finish_summary(rec, finalized=True)
                self.assertIn("Rates:", hist)
                self.assertIn("d=3.5b", hist)
                self.assertIn("emb=3.5b", hist)
                self.assertIn("lm=4.0b", hist)
        rendered = tty_buf.getvalue()
        self.assertIn("\x1b[", rendered)
        self.assertIn("Rates:", _ANSI_RX.sub("", rendered))

        # Verify `--no-tui` on a TTY emits zero ANSI escapes
        notui_buf = _FakeTTY(tty=True)
        with temporary_env({
            "UTQ_NO_TUI": "", "UTQ_QUIET": "", "NO_COLOR": "",
            "CI": "", "GITHUB_ACTIONS": "", "TERM": "xterm-256color",
        }):
            with MixHorizonTUI(
                title="JointSynthMoE",
                layer_keys=["0"],
                include_solve=True,
                stream=notui_buf,
                no_tui=True,
                width=96,
            ) as tui_plain:
                self.assertFalse(tui_plain.live)
                tui_plain.start_solve(1)
                tui_plain.finish_solve(rec)
                tui_plain.start_assemble(1)
                tui_plain.layer_done("0", mode="whole_layer", bytes_fetched=4096, elapsed_s=0.1)
                tui_plain.finish_summary(rec, finalized=False)
        self.assertNotIn("\x1b", notui_buf.getvalue())
        self.assertIn("Rates:", notui_buf.getvalue())
        self.assertIn("Rates:", format_rate_histogram(rec))

    def test_local_reuse_equivalent_encoder_tag_and_blank_tag_rejected(self) -> None:
        from unittest import mock

        from utq.index._local_reuse import verify_local_layer_declared_sources
        from utq.pack.finalize_checks import _enforce_shard_metadata_consistency

        hdr = {
            "__metadata__": {
                "layer_idx": "0",
                "encoder_tag": "180aba4c4653",
                "hessian_fingerprint": "hfp_exact",
            },
            "model.layers.0.mlp.experts.gate_proj.trellis": {"dtype": "U32", "shape": [1, 1, 1, 16]},
        }
        sources = {
            "r4_cb0": {
                "shards": {
                    "0": {"encoder_tag": "c71ae8e72619", "hessian_fingerprint": "hfp_exact"},
                }
            }
        }
        with (
            mock.patch("utq.index._local_reuse.shard_compat_fingerprint_from_header", return_value="cfp"),
            mock.patch("utq.index._local_reuse._verify_shard_tensor_layer_binding"),
        ):
            verify_local_layer_declared_sources(pathlib.Path("L000.safetensors"), hdr, "0", sources, "cfp")
        with (
            mock.patch("utq.index._local_reuse.shard_compat_fingerprint_from_header", return_value="cfp"),
            mock.patch("utq.index._local_reuse._verify_shard_tensor_layer_binding"),
            self.assertRaisesRegex(ValueError, "encoder_tag"),
        ):
            bad_src = {"r4_cb0": {"shards": {"0": {"encoder_tag": "deadbeef0000", "hessian_fingerprint": "hfp_exact"}}}}
            verify_local_layer_declared_sources(pathlib.Path("L000.safetensors"), hdr, "0", bad_src, "cfp")

        with self.assertRaisesRegex(ValueError, "Empty or whitespace encoder_tag"):
            _enforce_shard_metadata_consistency([
                ("model-utq-L000.safetensors", {"encoder_tag": ""}, 0),
                ("model-utq-L001.safetensors", {"encoder_tag": ""}, 1),
            ])


if __name__ == "__main__":
    unittest.main()
