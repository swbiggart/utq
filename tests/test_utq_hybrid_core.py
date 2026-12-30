# SPDX-License-Identifier: Apache-2.0
"""Unit tests for UTQ hybrid Dense+MoE core, calibration, pipeline, CLI, and card."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.discovery import discover_layer_targets, discover_targets  # noqa: E402
from utq._core.model_specs import DENSE_TARGET_SPECS  # noqa: E402
from utq._core.shard import (  # noqa: E402
    AuxShardProvenance,
    LayerShardAccumulator,
    ShardProvenance,
    layer_weight_content_fingerprint,
    save_to_pool,
    tensor_weight_content_fingerprint,
    try_resume_or_pool_shard,
)
from utq.allocate import plan_allocation, shard_pool_key  # noqa: E402
from utq.card.render import generate_model_card, render_model_card  # noqa: E402
from utq.cli import build_parser  # noqa: E402
from utq.cli.common import _parse_calibrate_targets  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    checkpoint_fingerprint,
    default_codebook_for_bpw_x2,
    finalize_utq_dir,
    inspect_utq_safetensors,
    verify_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
LP = "model.language_model.layers"


def _write_st(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr, off, chunks = {}, 0, []
    for k, (dt, sh, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        chunks.append(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)) + hb)
        for c in chunks:
            fh.write(c)


def _q4_hdrs(E: int = 4, H: int = 2048, Im: int = 512, Q: int = 8192, KV: int = 1024, V: int = 1024) -> dict[str, tuple[str, list[int]]]:
    h: dict[str, tuple[str, list[int]]] = {
        "model.language_model.embed_tokens.weight": ("BF16", [V, H]),
        "lm_head.weight": ("BF16", [V, H]),
        "model.language_model.norm.weight": ("BF16", [H]),
        "model.language_model.hyper_connection_mixer.weight": ("BF16", [H, H]),
        "model.visual.blocks.0.attn.qkv.weight": ("BF16", [H, H]),
        "mtp.layers.0.self_attn.q_proj.weight": ("BF16", [H, H]),
        f"{LP}.0.ple.table.weight": ("BF16", [256, H]),
    }
    for s, dt, sh in (
        ("in_proj_qkv.weight", "BF16", [H * 3, H]), ("in_proj_z.weight", "BF16", [H, H]),
        ("out_proj.weight", "BF16", [H, H]), ("in_proj_a.weight", "BF16", [32, H]),
        ("in_proj_b.weight", "BF16", [32, H]), ("conv1d.weight", "BF16", [H, 1, 4]),
        ("A_log", "F32", [32]), ("dt_bias", "F32", [32]),
    ):
        h[f"{LP}.0.linear_attn.{s}"] = (dt, sh)
    for s, sh in (("q_proj", [Q, H]), ("k_proj", [KV, H]), ("v_proj", [KV, H]), ("o_proj", [H, Q // 2]), ("index_qk_proj", [128, H])):
        h[f"{LP}.1.self_attn.{s}.weight"] = ("BF16", sh)
    for i in (0, 1):
        for s, sh in (
            ("input_layernorm.weight", [H]), ("attn_hyper_connection.weight", [16, H]), ("mlp_hyper_connection.weight", [16, H]),
            ("mlp.gate.weight", [E, H]), ("mlp.shared_expert_gate.weight", [1, H]),
            ("mlp.experts.gate_up_proj", [E, 2 * Im, H]), ("mlp.experts.down_proj", [E, H, Im]),
            ("mlp.shared_expert.gate_proj.weight", [Im, H]), ("mlp.shared_expert.up_proj.weight", [Im, H]),
            ("mlp.shared_expert.down_proj.weight", [H, Im]),
        ):
            h[f"{LP}.{i}.{s}"] = ("BF16", sh)
    return h


class _Buf(bytearray):
    def __init__(self, sh: list[int]) -> None:
        n = 1
        for d in sh:
            n *= d
        super().__init__(n * 4)
        self.shape = tuple(sh)


class _FakeQRes:
    def __init__(self, sh: list[int], rx2: int, cid: int) -> None:
        self.orig_shape = list(sh)
        lead, n, k = sh[:-2], sh[-2], sh[-1]
        pn, pk = ((n + 31) // 32) * 32, ((k + 127) // 128) * 128
        self.padded_shape = [*lead, pn, pk]
        self.trellis_i32, self.s_row_eff_f32, self.su_i32 = _Buf([*lead, pn // 32, pk // 8, 4 * rx2]), _Buf([*lead, pn]), _Buf([pk // 32])
        self.rate_x2, self.cb_id, self.snr_db, self.h_err_pct, self.tb_closed, self.tb_fallback = rx2, cid, 24.5, 0.01, 8, 0


def _tiny_q4(root: pathlib.Path) -> tuple[pathlib.Path, dict[str, Any]]:
    base = root / "Q4"
    base.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"], "tie_word_embeddings": False,
        "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 2, "hidden_size": 128, "num_experts": 2, "moe_intermediate_size": 128, "vocab_size": 128, "ple_layer_ids": [0]},
    }
    (base / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    ts = {}
    for k, (dt, sh) in _q4_hdrs(E=2, H=128, Im=128, Q=256, KV=128, V=128).items():
        n = 1
        for d in sh:
            n *= d
        ts[k] = (dt, sh, b"\x00" * (n * (4 if dt == "F32" else 2)))
    _write_st(base / "model.safetensors", ts)
    return base, cfg


class TestHybridCore(unittest.TestCase):
    def test_specs_and_qwen4_discovery(self) -> None:
        by_n = {s[0]: (s[1], s[2]) for s in DENSE_TARGET_SPECS}
        self.assertEqual(by_n["mlp.shared_expert.gate_proj"], ("mlp.shared_expert.gate_up", "sh_gu"))
        self.assertEqual(by_n["mlp.shared_expert.up_proj"], ("mlp.shared_expert.gate_up", "sh_gu"))
        self.assertEqual(by_n["mlp.shared_expert.down_proj"], ("mlp.shared_expert.down", "sh_dn"))

        hdrs = _q4_hdrs()
        cfg = {"text_config": {"num_hidden_layers": 2, "hidden_size": 2048, "num_experts": 4, "moe_intermediate_size": 512, "ple_layer_ids": [0]}}
        lp, lt, cons = discover_targets(hdrs, scope="all", config=cfg)
        self.assertEqual((lp, sorted(lt)), (LP, [0, 1]))
        l0, l1 = {t.short_name: t for t in lt[0]}, {t.short_name: t for t in lt[1]}
        sh_set = {"gate_proj", "up_proj", "down_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"}
        self.assertEqual(set(l0), sh_set | {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"})
        self.assertEqual(set(l1), sh_set | {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"})
        self.assertEqual((l0["gate_proj"].su_group, l0["down_proj"].su_group, l0["mlp.shared_expert.gate_proj"].su_group, l0["mlp.shared_expert.down_proj"].su_group), ("L0_gu", "L0_dn", "L0_sh_gu", "L0_sh_dn"))
        self.assertEqual((l1["self_attn.q_proj"].N, l1["self_attn.q_proj"].K, l1["self_attn.q_proj"].su_group), (8192, 2048, "L1_qkv"))
        for bad in ("hyper_connection", "in_proj_a", "in_proj_b", "conv1d", "A_log", "dt_bias", "index_qk_proj", ".mlp.gate.", "shared_expert_gate", ".ple.", ".visual.", "mtp.", "layernorm", ".norm.", "embed_tokens", "lm_head"):
            self.assertEqual([k for k in cons if bad in k], [], bad)
        for sc in ("auto", "experts"):
            self.assertEqual([t.kind for t in discover_targets(hdrs, scope=sc, config=cfg)[1][0]], ["moe"] * 3)
        mh = {
            "layers.0.self_attn.o_proj.weight": ("BF16", [256, 256]),
            "layers.0.mlp.gate_up_proj.weight": ("BF16", [512, 256]),
            "layers.1.self_attn.o_proj.weight": ("BF16", [256, 256]),
            "layers.1.mlp.experts.0.gate_proj.weight": ("BF16", [256, 256]),
            "layers.1.mlp.experts.0.up_proj.weight": ("BF16", [256, 256]), "layers.1.mlp.experts.0.down_proj.weight": ("BF16", [256, 256]),
            "layers.1.mlp.shared_expert.down_proj.weight": ("BF16", [256, 256]),
        }
        m0 = discover_layer_targets(0, "layers", set(mh), lambda k: mh[k], scope="all")
        m1 = discover_layer_targets(1, "layers", set(mh), lambda k: mh[k], scope="all")
        self.assertEqual((len(m0), all(t.kind == "dense" for t in m0), sum(t.kind == "moe" for t in m1), sum(t.kind == "dense" for t in m1)), (2, True, 3, 2))

    def test_pack_finalize_verify_resume_pool_card_and_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base, cfg = _tiny_q4(root)
            out, pool, out2 = root / "out", root / "pool", root / "out2"
            for d in (out, pool, out2):
                d.mkdir()
            mfp, etag = checkpoint_fingerprint(base), "hyb_v1"
            _, lt, _ = discover_targets(_q4_hdrs(E=2, H=128, Im=128, Q=256, KV=128, V=128), scope="all", config=cfg)
            self.assertEqual((default_codebook_for_bpw_x2(4), default_codebook_for_bpw_x2(8), default_codebook_for_bpw_x2(12)), (0, 2, 2))

            for lid in (0, 1):
                pr, pc, acc = {}, {}, LayerShardAccumulator()
                for t in lt[lid]:
                    r, c = (4, 0) if t.kind == "moe" else (8, 2)
                    pr[t.prefix], pc[t.prefix] = r, c
                    acc.add_target(t.prefix, _FakeQRes([t.E, t.N, t.K] if t.kind == "moe" else [t.N, t.K], r, c), rate_x2=r, cb_id=c, su_group=t.su_group, used_hessian=True, hessian_mode="hybrid_wave", tensor_spec_cls=TensorWriteSpec)
                bl = f"{LP}.{lid}"
                self.assertEqual(acc.su_aliases[f"{bl}.mlp.experts.up_proj"], f"{bl}.mlp.experts.gate_proj.signs")
                self.assertEqual(acc.su_aliases[f"{bl}.mlp.shared_expert.up_proj"], f"{bl}.mlp.shared_expert.gate_proj.signs")
                self.assertNotIn(f"{bl}.mlp.shared_expert.gate_proj", acc.su_aliases)

                prov = ShardProvenance(4, 0, pr, pc, 8, True, "w:a", 0x55545131, 1e-3, 64, base.name, mfp, "all", "hf_calibrate", etag, 200.0, hessian_mode="hybrid_wave", weight_content_fp=layer_weight_content_fingerprint(base, lid))
                meta = prov.build_metadata(layer_idx=lid, format_version=UTQ_FORMAT_VERSION, mul_const=UTQ_MUL_CONST, bit_order=UTQ_BIT_ORDER, hessian_mode="hybrid_wave", cb_map=acc.cb_map, rate_map_proj=acc.rate_map_proj, target_stats=acc.target_stats, orig_shapes=acc.orig_shapes, su_aliases=acc.su_aliases)
                self.assertTrue("bpw_x2" not in meta and "codebook_id" not in meta)
                sp = out / f"model-utq-L{lid:03d}.safetensors"
                write_aligned_safetensors_streaming(sp, acc.write_specs, metadata=meta)
                verify_utq_safetensors(sp, strict_utq=True, strict_align=True)
                self.assertTrue(prov.matches_shard(sp, verify_fn=verify_utq_safetensors))
                alt = dataclasses.replace(prov, expected_proj_rates={k: (10 if v == 8 else v) for k, v in pr.items()})
                self.assertFalse(alt.matches_shard(sp, verify_fn=verify_utq_safetensors))
                self.assertNotEqual(prov.pool_key(lid, pool_key_fn=shard_pool_key), alt.pool_key(lid, pool_key_fn=shard_pool_key))
                save_to_pool(sp, prov.pool_shard_path(pool, lid, pool_key_fn=shard_pool_key), inspect_fn=inspect_utq_safetensors)
                kw = {"prov": prov, "layer_idx": lid, "resume": True, "pool_dir": pool, "verify_fn": verify_utq_safetensors, "inspect_fn": inspect_utq_safetensors, "pool_key_fn": shard_pool_key}
                self.assertEqual((try_resume_or_pool_shard(sp, **kw), try_resume_or_pool_shard(out2 / sp.name, **kw)), ("resume", "pool"))

            lq = _FakeQRes([128, 128], 12, 2)
            lmeta = AuxShardProvenance("lm_head", "dense", (128, 128), 12, 2, True, "lh", 8, 1e-3, 64, 0x55545131, 16384, base.name, mfp, etag, tensor_weight_content_fingerprint(base, "lm_head.weight")).build_metadata(role="lm_head", hessian_mode="pooled+fisher", format_version=UTQ_FORMAT_VERSION, min_reader_version=UTQ_MIN_READER_VERSION, mul_const=UTQ_MUL_CONST, bit_order=UTQ_BIT_ORDER, target_stat={"prefix": "lm_head", "used_hessian": True})
            write_aligned_safetensors_streaming(out / "model-utq-lm_head.safetensors", [TensorWriteSpec("lm_head.trellis", "U32", list(lq.trellis_i32.shape), lq.trellis_i32), TensorWriteSpec("lm_head.scales", "F32", list(lq.s_row_eff_f32.shape), lq.s_row_eff_f32), TensorWriteSpec("lm_head.signs", "U32", list(lq.su_i32.shape), lq.su_i32)], metadata=lmeta)

            finalize_utq_dir(out, complete_from=base, require_license=True)
            ver = verify_utq_dir(out, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver["ok"] and ver["packaging_mode"] == "complete")
            ucfg = json.loads((out / "utq_config.json").read_text(encoding="utf-8"))
            tm, pt = ucfg["tensors"], set(ucfg["passthrough_tensors"])
            self.assertTrue(ucfg["layers"]["0"]["mixed_projection_bpw"] and ucfg["layers"]["1"]["mixed_projection_bpw"])
            self.assertEqual((tm[f"{LP}.0.mlp.experts.gate_proj"]["kind"], tm[f"{LP}.0.mlp.experts.gate_proj"]["bpw_x2"], tm[f"{LP}.0.mlp.experts.gate_proj"]["codebook_id"]), ("moe", 4, 0))
            self.assertEqual((tm[f"{LP}.0.mlp.shared_expert.gate_proj"]["kind"], tm[f"{LP}.0.mlp.shared_expert.gate_proj"]["bpw_x2"], tm[f"{LP}.0.mlp.shared_expert.gate_proj"]["codebook_id"]), ("dense", 8, 2))
            self.assertEqual((tm["lm_head"]["bpw_x2"], tm["lm_head"]["codebook_id"]), (12, 2))
            for k in ("model.language_model.embed_tokens.weight", f"{LP}.0.ple.table.weight", f"{LP}.0.attn_hyper_connection.weight", f"{LP}.0.linear_attn.in_proj_a.weight", f"{LP}.0.mlp.gate.weight", f"{LP}.0.mlp.shared_expert_gate.weight"):
                self.assertIn(k, pt)
            self.assertNotIn("lm_head.weight", pt)

            from utq.embed_head.plan import validate_embed_head_plan

            emb_plan = validate_embed_head_plan(model_dir=base, embed_rate=4.0)
            self.assertEqual(emb_plan.embed_prefix, "model.language_model.embed_tokens")
            self.assertEqual(emb_plan.embed_rate_x2, 8)

            md, summ = generate_model_card(out, repo_id="org/Q4", strict_align=True, check_sha256=True)
            self.assertIn("MoE intermediate widths divisible by 128 per rank", md)
            self.assertIn("32-row output or 128-column input boundaries", md)
            moe_md = render_model_card(dict(summ, kind_counts={"moe": 6}), repo_id="org/M")
            self.assertIn("MoE intermediate widths divisible by 128 per rank", moe_md)
            self.assertNotIn("32-row output", moe_md)
            plan = plan_allocation(base, target_bpw=3.0, scope="all")
            self.assertEqual((plan["scope"], sorted(int(k) for k in plan["layers"])), ("all", [0, 1]))

    def test_cli_parsers_and_target_modifiers(self) -> None:
        p = build_parser()
        self.assertEqual(p.parse_args(["plan", "./m", "--target-bpw", "3.0", "--scope", "all"]).scope, "all")
        q = p.parse_args(["quantize", "./m", "-o", "./o", "-b", "2.0", "--scope", "all", "--dense-bpw", "4.0", "--dense-hessian-dir", "./dh"])
        self.assertEqual((q.scope, q.dense_bpw, q.dense_hessian_dir), ("all", "4.0", "./dh"))
        c = p.parse_args(["calibrate", "./m", "--corpus", "c.jsonl", "--scope", "all", "--dense-bpw", "4.0", "--lm-head-bpw", "6.0", "--target", "./o1@2.0:dense=4.0:lm_head=6.0", "--target", "2.5:dense=5.0=./o2"])
        self.assertEqual((c.scope, c.dense_bpw, c.lm_head_bpw), ("all", "4.0", "6.0"))
        self.assertEqual(_parse_calibrate_targets(["./o1@2.0:dense=4.0", "./o2@2.5:dense=4.0:lm_head=6.0", "3.0:dense=4.5=./o3", "4.0=./o4"]), {"2.0:dense=4.0": pathlib.Path("./o1"), "2.5:dense=4.0:lm_head=6.0": pathlib.Path("./o2"), "3.0:dense=4.5": pathlib.Path("./o3"), "4.0": pathlib.Path("./o4")})

        from utq.calibrate.hybrid import resolve_target_extra_rates

        tr = resolve_target_extra_rates("2.0:dense=4.0:lm_head=6.0")
        self.assertEqual((tr.base_spec, tr.dense_rx2, tr.dense_cid, tr.lm_head_rx2, tr.lm_head_cid), ("2.0", 8, 2, 12, 2))
        tr2 = resolve_target_extra_rates("2.5", default_dense_rate=5.0, default_lm_head_rate=6.0)
        self.assertEqual((tr2.dense_rx2, tr2.dense_cid, tr2.lm_head_rx2, tr2.lm_head_cid), (10, 2, 12, 2))
        with self.assertRaises(ValueError):
            resolve_target_extra_rates("2.0:dense=4.0", cb_id=0)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestHybridCalibrateAndAdapter(unittest.TestCase):
    def test_calibrate_hooks_persist_quantize_and_adapter(self) -> None:
        import torch
        import torch.nn as nn
        from utq.adapters.hf_generic import HfGenericAdapter
        from utq.calibrate.data import CalibrationConfig
        from utq.calibrate.discovery import _discover_layer_moe_spec, _iter_layer_linear_groups
        from utq.calibrate.hessians import persist_wave_hessians_only
        from utq.calibrate.hooks import finalize_dense_wave_hessians, finalize_moe_wave_hessians, register_wave_hessian_hooks
        from utq.calibrate.hybrid import build_hybrid_expected_proj_maps, quantize_hybrid_wave_layer, resolve_target_extra_rates
        from utq.encode.math_ops import make_hadamard_128
        from utq.pipeline.config import _load_layer_hessians

        def lin(i: int, o: int) -> Any:
            return nn.Linear(i, o, bias=False)

        class _Exp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj, self.down_proj = nn.Parameter(torch.randn(2, 256, 128) * 0.02), nn.Parameter(torch.randn(2, 128, 128) * 0.02)

            def forward(self, hidden_states: Any, top_k_index: Any) -> Any:
                return hidden_states

        class _Mlp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate, self.experts, self.shared_expert_gate = lin(128, 2), _Exp(), lin(128, 1)
                se = self.shared_expert = nn.Module()
                se.gate_proj, se.up_proj, se.down_proj = lin(128, 128), lin(128, 128), lin(128, 128)

            def forward(self, x: Any) -> Any:
                se = self.shared_expert
                return self.experts(x, torch.topk(self.gate(x), k=1, dim=-1).indices) + se.down_proj(torch.nn.functional.silu(se.gate_proj(x)) * se.up_proj(x))

        class _L(nn.Module):
            def __init__(self, qsa: bool) -> None:
                super().__init__()
                self.qsa, self.mlp = qsa, _Mlp()
                self.attn_hyper_connection, self.mlp_hyper_connection = lin(128, 4), lin(128, 4)
                if qsa:
                    sa = self.self_attn = nn.Module()
                    sa.q_proj, sa.k_proj, sa.v_proj, sa.o_proj, sa.index_qk_proj = lin(128, 256), lin(128, 128), lin(128, 128), lin(128, 128), lin(128, 16)
                else:
                    la = self.linear_attn = nn.Module()
                    la.in_proj_qkv, la.in_proj_z, la.in_proj_a, la.in_proj_b, la.out_proj = lin(128, 128), lin(128, 128), lin(128, 4), lin(128, 4), lin(128, 128)

            def forward(self, x: Any) -> Any:
                if self.qsa:
                    sa = self.self_attn
                    _, _ = sa.q_proj(x), sa.index_qk_proj(x)
                    return self.mlp(sa.o_proj(sa.k_proj(x) + sa.v_proj(x)))
                la = self.linear_attn
                _, _ = la.in_proj_a(x), la.in_proj_b(x)
                return self.mlp(la.out_proj(la.in_proj_qkv(x) + la.in_proj_z(x)))

        layers = nn.ModuleList([_L(False), _L(True)])
        with self.assertRaises(ValueError):
            _iter_layer_linear_groups(layers[0], f"{LP}.0")
        l0_d = _iter_layer_linear_groups(layers[0], f"{LP}.0", allow_moe=True)
        self.assertEqual([p.rsplit(".", 1)[-1] for p, _, _, _ in l0_d], ["in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"])
        self.assertEqual(({p.rsplit(".", 1)[-1]: s for p, _, s, _ in l0_d}["gate_proj"], len(_iter_layer_linear_groups(layers[1], f"{LP}.1", allow_moe=True))), ("sh_gu", 7))

        ms = {i: _discover_layer_moe_spec(layers[i], f"{LP}.{i}") for i in (0, 1)}
        assert ms[0] is not None and ms[1] is not None
        hooks, Hg, Hc, mgu, mdn, mhits, wl = register_wave_hessian_hooks(layers_mod=layers, layer_pfx=LP, wave=[0, 1], use_moe_on_layer={0: True, 1: True}, use_dense_on_layer={0: True, 1: True}, moe_specs=ms, moe_act_mode=0, moe_swiglu_limit=0.0, moe_linear_beta=0.0)
        try:
            with torch.no_grad():
                _ = layers[1](layers[0](torch.randn(2, 16, 128)))
        finally:
            for hk in hooks:
                hk.remove()
        H_cpu = finalize_dense_wave_hessians(Hg, Hc)
        finalize_moe_wave_hessians(mgu, mdn, mhits)
        for k in ((0, "linear_attn.in_proj"), (0, "linear_attn.out_proj"), (0, "mlp.shared_expert.gate_up"), (0, "mlp.shared_expert.down"), (1, "self_attn.qkv"), (1, "self_attn.o_proj")):
            self.assertIn(k, H_cpu)
        self.assertGreater(float(mhits[0].sum().item()), 0.0)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            hdir, o2, o4 = root / "h", root / "o2", root / "o4"
            for d in (hdir, o2, o4):
                d.mkdir()
            persist_wave_hessians_only(hdir, [0], use_moe_on_layer={0: True}, moe_specs=ms, H_cpu={k: v.clone() for k, v in H_cpu.items()}, moe_H_gu={0: mgu[0].clone()}, moe_H_dn={0: mdn[0].clone()}, moe_hits={0: mhits[0].clone()}, wave_linears=wl)
            rel = _load_layer_hessians(hdir, 0, shrink_alpha=200.0)
            self.assertEqual((rel["gate_up"].ndim, rel["down"].ndim, rel["linear_attn.in_proj"].ndim, rel["mlp.shared_expert.gate_up"].ndim), (3, 3, 2, 2))

            cfg = CalibrationConfig(model_dir=root / "Q4", out_dirs={"2.0:dense=4.0": o2, "4.0:dense=5.0": o4}, scope="all")
            tr_map, brx = {k: resolve_target_extra_rates(k) for k in cfg.out_dirs}, {"2.0:dense=4.0": 4, "4.0:dense=5.0": 8}

            def _mk(rspec: str, lid: int, hmode: str) -> ShardProvenance:
                r, c = brx[rspec], default_codebook_for_bpw_x2(brx[rspec])
                pr, pc = build_hybrid_expected_proj_maps(lid=lid, effective_scope="all", use_moe=True, mspec=ms[lid], dense_specs=wl[lid], layer_rx2=r, layer_cid=c, target_rates=tr_map[rspec], proj_overrides={}, cb_id=None)
                return ShardProvenance(r, c, pr, pc, 8, True, "w:m", cfg.seed, cfg.damp, cfg.warm_steps, "Q4", "0" * 16, "all", "hf_calibrate", "m_enc", 200.0, hessian_mode=hmode)

            def _fq(**kw: Any) -> Any:
                return _FakeQRes(list(kw["W"].shape), int(kw["rate_x2"]), int(kw["cb_id"]))

            lres: dict[str, dict[int, dict[str, Any]]] = {k: {} for k in cfg.out_dirs}
            with mock.patch("utq.calibrate.hybrid.math_ops.quantize_weight_utq", side_effect=_fq), mock.patch("utq.calibrate.quant.math_ops.quantize_weight_utq", side_effect=_fq):
                quantize_hybrid_wave_layer(cfg=cfg, enc=types.SimpleNamespace(), lid=0, mspec=ms[0], l_specs=wl[0], h_gu_raw=mgu[0], h_dn_raw=mdn[0], hits_l=mhits[0], H_cpu=H_cpu, H128=make_hadamard_128(torch.device("cpu"), dtype=torch.float32), device=torch.device("cpu"), plan_objs={k: None for k in cfg.out_dirs}, proj_ov_maps={k: {} for k in cfg.out_dirs}, make_prov=_mk, layer_results=lres)
            for rspec, odir, em, ed in (("2.0:dense=4.0", o2, (4, 0), (8, 2)), ("4.0:dense=5.0", o4, (8, 2), (10, 2))):
                sp = odir / "model-utq-L000.safetensors"
                meta = verify_utq_safetensors(sp, strict_utq=True, strict_align=True)["metadata"]
                rm, cm = json.loads(meta["bpw_x2_map_json"]), json.loads(meta["codebook_map_json"])
                self.assertEqual((rm[f"{LP}.0.mlp.experts.gate_proj"], cm[f"{LP}.0.mlp.experts.gate_proj"]), em)
                self.assertEqual((rm[f"{LP}.0.mlp.shared_expert.gate_proj"], cm[f"{LP}.0.mlp.shared_expert.gate_proj"]), ed)
                self.assertEqual((rm[f"{LP}.0.linear_attn.in_proj_qkv"], cm[f"{LP}.0.linear_attn.in_proj_qkv"]), ed)
                self.assertTrue(_mk(rspec, 0, "hybrid_wave").matches_shard(sp, verify_fn=verify_utq_safetensors))

            base_dir, _ = _tiny_q4(root)
            ad = HfGenericAdapter(base_dir, scope="all")
            l0_t = list(ad.iter_quant_targets(0))
            self.assertEqual((ad.layer_indices(), sum(t.weight.ndim == 3 for t in l0_t), sum(t.weight.ndim == 2 for t in l0_t)), ([0, 1], 3, 6))
            ad_ex = HfGenericAdapter(base_dir, scope="all", exclude_proj=("linear_attn.out_proj",))
            l0_ex = list(ad_ex.iter_quant_targets(0))
            self.assertEqual(sum(t.weight.ndim == 2 for t in l0_ex), 5)
            self.assertNotIn(f"{LP}.0.linear_attn.out_proj", {t.prefix for t in l0_ex})

    def test_exclude_proj_validation_and_cli(self) -> None:
        from utq._core.discovery import discover_targets, normalize_exclude_proj
        from utq.cli import build_parser

        self.assertEqual(normalize_exclude_proj("linear_attn.out_proj, self_attn.o_proj"), ("linear_attn.out_proj", "self_attn.o_proj"))
        with self.assertRaises(ValueError):
            normalize_exclude_proj("nonexistent.proj")
        cfg = {"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 2, "num_experts": 2, "hidden_size": 128, "moe_intermediate_size": 128}}
        _, lt, cons = discover_targets(_q4_hdrs(E=2, H=128, Im=128, Q=256, KV=128, V=128), scope="all", config=cfg, exclude_proj=("linear_attn.out_proj",))
        self.assertNotIn(f"{LP}.0.linear_attn.out_proj", {t.prefix for t in lt[0]})
        self.assertNotIn(f"{LP}.0.linear_attn.out_proj.weight", cons)
        p = build_parser()
        self.assertEqual(p.parse_args(["quantize", "./m", "-o", "./o", "-b", "4.0", "--scope", "all", "--exclude-proj", "linear_attn.out_proj"]).exclude_proj, "linear_attn.out_proj")
        self.assertEqual(p.parse_args(["calibrate", "./m", "--corpus", "c.jsonl", "--scope", "all", "--exclude-proj", "linear_attn.out_proj"]).exclude_proj, "linear_attn.out_proj")


if __name__ == "__main__":
    unittest.main()
