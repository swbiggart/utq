# SPDX-License-Identifier: Apache-2.0
"""Regression tests for `utq.sequential` pre-GPU audit findings (shapes, aliases, swaps, math, provenance)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core.enc_common import (  # noqa: E402
    cuda_encoder_source_tag,
    metal_encoder_source_tag,
    validate_quantize_shapes,
)
from utq._core.paths import read_safetensors_header  # noqa: E402
from utq._core.shard_prov import ShardProvenance  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    default_codebook_for_bpw_x2,
    verify_utq_safetensors,
)
from utq.sequential import (  # noqa: E402
    HEAL_META_MODE,
    HEAL_META_SIG,
    HEAL_META_SOURCE_SHA256,
    HEAL_META_SOURCE_TAG,
    DenseDualGramAccumulator,
    MoeDualGramAccumulator,
    QepHyperparams,
    SequentialConfig,
    accumulate_gram_free_linear_scales,
    accumulate_gram_free_moe_scales,
    accumulate_gram_free_post_act_up_scales,
    assert_legacy_reuse_disabled,
    capture_moe_routing_pass,
    capture_stage_linear_inputs,
    compute_cross_gram_scale_beta,
    compute_gram_free_scale_beta,
    compute_post_act_up_beta,
    compute_qep_target,
    compute_routing_diagnostics,
    compute_weight_row_norm2,
    decode_shard_weights_for_heal,
    discover_sequential_layer_targets,
    encode_weight_qep,
    format_seq_hessian_fingerprint,
    normalize_and_shrink_gram_and_cross,
    replay_dual_stream_with_weights,
    resolve_layer_su_seed,
    resolve_layer_su_tag,
    resolve_preserved_su_f32,
    roundtrip_int8_gs64_tensor,
    run_dual_stream_layers,
    run_ordered_layer_subblocks,
    select_dual_moe_accum_device,
    solve_cholesky_per_expert_fp64,
    swap_layer_weights_inplace,
    transactional_weight_swap,
    write_healed_shard_atomic,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ST = importlib.util.find_spec("safetensors") is not None


class _ValidatingMockEncoder:
    """Mock encoder invoking production `validate_quantize_shapes` on every LDLQ call."""

    torch_device = "cpu"

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...] | None, bool]] = []

    def pack_su_device(self, su_dev: Any) -> Any:
        import torch

        bits = (su_dev.to(torch.float32) < 0).to(torch.int64).reshape(-1, 32)
        shifts = torch.arange(32, dtype=torch.int64, device=su_dev.device)
        return (bits << shifts).sum(dim=-1).to(torch.int32)

    def quantize_device_ldlq(
        self, w_unit: Any, d_L: Any, shared_H: bool, d_lut_pos: Any, cid: int, rate_x2: int, **kw: Any
    ):
        import torch

        l_sh = None if d_L is None else tuple(int(d) for d in d_L.shape)
        validate_quantize_shapes(tuple(int(d) for d in w_unit.shape), l_sh, bool(shared_H))
        self.calls.append((tuple(int(d) for d in w_unit.shape), l_sh, bool(shared_H)))
        ec, pad_n, pad_k = w_unit.shape
        wq = torch.where(w_unit >= 0, torch.full_like(w_unit, 0.75), torch.full_like(w_unit, -0.75))
        words = torch.zeros((ec, pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=torch.int32, device=w_unit.device)
        return wq, words, ec * pad_n, 0


def _make_hybrid_l003_shard(path: pathlib.Path, *, rate_x2: int = 4) -> dict[str, str]:
    """Create a realistic L003 shard with dense alias graphs + frozen MoE experts + targets_json."""
    cid = default_codebook_for_bpw_x2(rate_x2)
    b = "model.language_model.layers.3"
    pfxs = {
        "q": f"{b}.self_attn.q_proj", "k": f"{b}.self_attn.k_proj", "v": f"{b}.self_attn.v_proj",
        "o": f"{b}.self_attn.o_proj", "sh_g": f"{b}.mlp.shared_expert.gate_proj",
        "sh_u": f"{b}.mlp.shared_expert.up_proj", "sh_d": f"{b}.mlp.shared_expert.down_proj",
        "e_g": f"{b}.mlp.experts.gate_proj", "e_u": f"{b}.mlp.experts.up_proj", "e_d": f"{b}.mlp.experts.down_proj",
    }
    tensors: list[tuple[str, str, list[int], bytes]] = []
    orig_shapes: dict[str, list[int]] = {}
    cb_map: dict[str, int] = {}
    rate_map: dict[str, int] = {}
    kind_map: dict[str, str] = {}
    target_stats: list[dict[str, Any]] = []

    dense_specs = [
        (pfxs["q"], 64, 128, 48, True, 0x11111111), (pfxs["k"], 64, 128, 64, False, 0),
        (pfxs["v"], 64, 128, 64, False, 0), (pfxs["o"], 64, 128, 64, True, 0x22222222),
        (pfxs["sh_g"], 64, 128, 64, True, 0x33333333), (pfxs["sh_u"], 64, 128, 64, False, 0),
        (pfxs["sh_d"], 64, 128, 64, True, 0x44444444),
    ]
    for idx, (pfx, pad_n, pad_k, orig_n, own_su, su_word) in enumerate(dense_specs):
        n_rt, n_cb, nw = pad_n // 32, pad_k // 8, 4 * rate_x2
        tensors.append((f"{pfx}.trellis", "U32", [n_rt, n_cb, nw], bytes([idx + 1] * (n_rt * n_cb * nw * 4))))
        sc_vals = [0.25 + 0.01 * idx] * orig_n + [0.0] * (pad_n - orig_n)
        tensors.append((f"{pfx}.scales", "F32", [pad_n], struct.pack(f"<{pad_n}f", *sc_vals)))
        if own_su:
            tensors.append((f"{pfx}.signs", "U32", [pad_k // 32], struct.pack("<I", su_word) * (pad_k // 32)))
        if orig_n != pad_n:
            orig_shapes[pfx] = [orig_n, pad_k]
        cb_map[pfx], rate_map[pfx], kind_map[pfx] = cid, rate_x2, "dense"
        target_stats.append({
            "prefix": pfx, "orig_shape": [orig_n, pad_k], "padded_shape": [pad_n, pad_k], "bpw_x2": rate_x2,
            "codebook_id": cid, "snr_db": 22.5, "h_err_pct": 0.45, "tb_closed": 10, "tb_fallback": 0,
            "used_hessian": True, "hessian_mode": "per_expert",
        })

    for idx, pfx in enumerate((pfxs["e_g"], pfxs["e_u"], pfxs["e_d"])):
        e_dim, pad_n, pad_k = 2, 64, 128
        n_rt, n_cb, nw = pad_n // 32, pad_k // 8, 4 * rate_x2
        raw_tw = bytes([0x50 + idx] * (e_dim * n_rt * n_cb * nw * 4))
        tensors.append((f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, nw], raw_tw))
        tensors.append((f"{pfx}.scales", "F32", [e_dim, pad_n], struct.pack("<f", 0.3) * (e_dim * pad_n)))
        if idx != 1:
            tensors.append((f"{pfx}.signs", "U32", [pad_k // 32], struct.pack("<I", 0x55555555 + idx) * (pad_k // 32)))
        orig_shapes[pfx] = [e_dim, pad_n, pad_k]
        cb_map[pfx], rate_map[pfx], kind_map[pfx] = cid, rate_x2, "moe"
        target_stats.append({
            "prefix": pfx, "orig_shape": [e_dim, pad_n, pad_k], "padded_shape": [e_dim, pad_n, pad_k],
            "bpw_x2": rate_x2, "codebook_id": cid, "snr_db": 18.0, "h_err_pct": 1.25, "tb_closed": 10,
            "tb_fallback": 0, "used_hessian": True, "hessian_mode": "per_expert",
        })

    aliases = {
        pfxs["k"]: f"{pfxs['q']}.signs", pfxs["v"]: f"{pfxs['q']}.signs",
        pfxs["sh_u"]: f"{pfxs['sh_g']}.signs", pfxs["e_u"]: f"{pfxs['e_g']}.signs",
    }
    meta = {
        "schema_version": "utq.v1", "format": "utq.v1", "format_version": "1", "min_reader_version": "1",
        "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": "lsb_ring", "layer_idx": "3",
        "model_dir_name": "hybrid-test", "model_fingerprint": "mfp-hybrid", "weight_content_fp": "wfp-hybrid",
        "scope": "all", "adapter": "hf_generic", "seed": "0x55545131", "damp": "0.001", "block_ldl": "8",
        "warm_steps": "64", "used_hessian": "true", "used_hessian_all": "true", "hessian_mode": "per_expert",
        "hessian_fingerprint": "wave:base123", "encoder_tag": "180aba4c4653", "bpw_x2": str(rate_x2),
        "codebook_id": str(cid), "signs_alias_json": json.dumps(aliases, sort_keys=True, separators=(",", ":")),
        "orig_shapes_json": json.dumps(orig_shapes, sort_keys=True, separators=(",", ":")),
        "bpw_x2_map_json": json.dumps(rate_map, sort_keys=True, separators=(",", ":")),
        "codebook_map_json": json.dumps(cb_map, sort_keys=True, separators=(",", ":")),
        "kind_map_json": json.dumps(kind_map, sort_keys=True, separators=(",", ":")),
        "targets_json": json.dumps(target_stats, separators=(",", ":")),
    }
    hdr: dict[str, Any] = {"__metadata__": meta}
    off = 0
    for name, dt, sh, raw in tensors:
        hdr[name] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    rem = (8 + len(hb)) % UTQ_ALIGN
    if rem:
        hb += b" " * (UTQ_ALIGN - rem)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for _, _, _, raw in tensors:
            fh.write(raw)
    return pfxs


def _build_sequential_attn_to_mlp_model() -> Any:
    """Build a 2-layer model where MLP + MoE router consumes post-attention hidden states."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Experts(nn.Module):
        def __init__(self, n_exp: int, h_dim: int, i_dim: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * i_dim, h_dim) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(n_exp, h_dim, i_dim) * 0.1)

        def forward(self, hidden_states: Any, top_k_index: Any, top_k_weights: Any) -> Any:
            x = hidden_states.reshape(-1, hidden_states.shape[-1])
            out = torch.zeros_like(x)
            inter = self.gate_up_proj.shape[1] // 2
            for t in range(x.shape[0]):
                for k in range(top_k_index.shape[-1]):
                    e = int(top_k_index[t, k])
                    gu = F.linear(x[t : t + 1], self.gate_up_proj[e])
                    act = F.silu(gu[:, :inter]) * gu[:, inter:]
                    out[t : t + 1] = out[t : t + 1] + top_k_weights[t, k] * F.linear(act, self.down_proj[e])
            return out.reshape_as(hidden_states)

    class _SharedExpert(nn.Module):
        def __init__(self, h_dim: int, i_dim: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(h_dim, i_dim, bias=False)
            self.up_proj = nn.Linear(h_dim, i_dim, bias=False)
            self.down_proj = nn.Linear(i_dim, h_dim, bias=False)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Mlp(nn.Module):
        def __init__(self, n_exp: int, h_dim: int, i_dim: int) -> None:
            super().__init__()
            self.gate = nn.Linear(h_dim, n_exp, bias=False)
            self.experts = _Experts(n_exp, h_dim, i_dim)
            self.shared_expert = _SharedExpert(h_dim, i_dim)

        def forward(self, x: Any) -> Any:
            probs = torch.softmax(self.gate(x.reshape(-1, x.shape[-1])), dim=-1)
            wt, idx = torch.topk(probs, k=2, dim=-1)
            return self.experts(x, idx, wt) + self.shared_expert(x)

    class _Attn(nn.Module):
        def __init__(self, h_dim: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(h_dim, h_dim, bias=False)
            self.k_proj = nn.Linear(h_dim, h_dim, bias=False)
            self.v_proj = nn.Linear(h_dim, h_dim, bias=False)
            self.o_proj = nn.Linear(h_dim, h_dim, bias=False)

        def forward(self, x: Any) -> Any:
            return self.o_proj(self.q_proj(x) + 0.2 * self.k_proj(x) + 0.2 * self.v_proj(x))

    class _Layer(nn.Module):
        def __init__(self, h_dim: int, i_dim: int) -> None:
            super().__init__()
            self.self_attn = _Attn(h_dim)
            self.mlp = _Mlp(4, h_dim, i_dim)

        def forward(self, hidden_states: Any) -> Any:
            h_mid = hidden_states + self.self_attn(hidden_states)
            return h_mid + 0.2 * self.mlp(h_mid)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 32)
            self.layers = nn.ModuleList([_Layer(32, 16), _Layer(32, 16)])

        def get_input_embeddings(self) -> Any:
            return self.embed

        def forward(self, input_ids: Any, use_cache: bool = False) -> Any:
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    torch.manual_seed(101)
    return _Model()


class TestUtqSequentialAudit(unittest.TestCase):
    def test_encoder_provenance_and_golden_l003_sign_bytes(self) -> None:
        self.assertEqual(len(cuda_encoder_source_tag(UTQ_PY / "utq", UTQ_ROOT)), 12)
        metal_tag = metal_encoder_source_tag(UTQ_PY / "utq", UTQ_ROOT)
        self.assertTrue(metal_tag.startswith("metal_") and len(metal_tag) == 18)

        self.assertEqual(resolve_layer_su_tag(3, "self_attn.o_proj", mode="pipeline"), "L3_o")
        self.assertEqual(
            resolve_layer_su_tag(3, "model.language_model.layers.3.self_attn.q_proj", mode="pipeline"), "L3_qkv"
        )
        self.assertEqual(resolve_layer_su_tag(3, "self_attn.q_proj", mode="calibrate"), "L3_attn_in")
        self.assertEqual(resolve_layer_su_tag(3, "self_attn.o_proj", mode="calibrate"), "L3_attn_out")
        self.assertEqual(resolve_layer_su_tag(3, "mlp.experts.gate_proj", mode="pipeline"), "L3_gu")
        self.assertEqual(resolve_layer_su_tag(3, "mlp.experts.down_proj", mode="calibrate"), "L3_dn")
        self.assertEqual(resolve_layer_su_tag(3, "self_attn.o_proj", mode="preserve"), "")
        with self.assertRaises(ValueError):
            resolve_layer_su_seed(0x55545131, 3, "self_attn.o_proj", mode="preserve")

        if HAS_TORCH:
            import torch
            from utq.encode.math_ops import make_rademacher_su

            enc = _ValidatingMockEncoder()
            for proj, exp_hex in (
                ("self_attn.o_proj", "73bc9c4c87171d7e360aa9e2ba9b5e0f"),
                ("self_attn.q_proj", "64ce8fbdedbdb094801bd0cea2066f9b"),
                ("model.language_model.layers.3.self_attn.v_proj", "64ce8fbdedbdb094801bd0cea2066f9b"),
            ):
                seed_val = resolve_layer_su_seed(0x55545131, 3, proj, mode="pipeline")
                su = make_rademacher_su(128, seed_val, torch.device("cpu"))
                packed = enc.pack_su_device(su).tolist()
                raw = b"".join(struct.pack("<I", w & 0xFFFFFFFF) for w in packed)
                self.assertEqual(raw[:16].hex(), exp_hex)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_encode_weight_qep_shared_h_inference_and_3d_production_validation(self) -> None:
        import torch
        from utq.encode.math_ops import make_rademacher_su

        torch.manual_seed(3)
        enc = _ValidatingMockEncoder()
        su = make_rademacher_su(128, 77, torch.device("cpu"))
        x = torch.randn(24, 128, dtype=torch.float64)
        h_2d = (x.T @ x) / 24.0
        c_2d = (torch.randn(24, 128, dtype=torch.float64).T @ x) / 24.0
        h_3d = torch.stack([h_2d + 0.05 * (e + 1) * torch.eye(128, dtype=torch.float64) for e in range(3)])
        c_3d = torch.stack([c_2d * (0.5 + 0.2 * e) for e in range(3)])
        w_3d = torch.randn(3, 32, 128, dtype=torch.float32)
        w_2d = torch.randn(32, 128, dtype=torch.float32)

        q_moe, _ = encode_weight_qep(enc, w_3d, h_3d, c_3d, su, rate_x2=4, cb_id=0, chunk_experts=2)
        self.assertEqual(tuple(q_moe.trellis_i32.shape), (3, 1, 16, 16))
        self.assertEqual(enc.calls[-1][2], False)
        self.assertEqual(enc.calls[-1][1], (1, 128, 128))

        q_sh, _ = encode_weight_qep(enc, w_3d, h_2d, c_2d, su, rate_x2=4, cb_id=0)
        self.assertEqual(tuple(q_sh.trellis_i32.shape), (3, 1, 16, 16))
        self.assertEqual(enc.calls[-1][2], True)

        q_dn, _ = encode_weight_qep(enc, w_2d, h_2d, c_2d, su, rate_x2=4, cb_id=0)
        self.assertEqual(tuple(q_dn.trellis_i32.shape), (1, 16, 16))
        self.assertEqual(enc.calls[-1][2], True)

        for w_arg, h_arg, c_arg, sh_flag in (
            (w_3d, h_3d, c_3d, True),
            (w_2d, h_2d, c_2d, False),
            (w_2d, h_3d, c_3d, None),
        ):
            with self.assertRaises(ValueError):
                encode_weight_qep(enc, w_arg, h_arg, c_arg, su, rate_x2=4, cb_id=0, shared_H=sh_flag)

        hp_up = QepHyperparams(post_act_up_refit=True)
        with self.assertRaises(ValueError):
            encode_weight_qep(enc, w_3d, h_3d, c_3d, su, rate_x2=4, cb_id=0, hyperparams=hp_up)

    @unittest.skipUnless(HAS_TORCH and HAS_ST, "requires torch and safetensors")
    def test_dense_healing_alias_graph_security_and_provenance(self) -> None:
        import torch
        from utq.encode.math_ops import QuantizedTensorResult

        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            src = d / "L003.safetensors"
            pfxs = _make_hybrid_l003_shard(src, rate_x2=4)
            verify_utq_safetensors(src, strict_utq=True, strict_align=True)
            decoded = decode_shard_weights_for_heal(src)
            su_q, su_k = resolve_preserved_su_f32(decoded, pfxs["q"]), resolve_preserved_su_f32(decoded, pfxs["k"])
            self.assertTrue(torch.equal(su_q, su_k))

            def _mk_qres(orig_n: int, su_word: int) -> QuantizedTensorResult:
                sc = torch.zeros((64,), dtype=torch.float32)
                sc[:orig_n] = 0.4
                return QuantizedTensorResult(
                    trellis_i32=torch.full((2, 16, 16), 7, dtype=torch.int32), s_row_eff_f32=sc,
                    su_i32=torch.full((4,), su_word, dtype=torch.int32), orig_shape=[orig_n, 128],
                    padded_shape=[64, 128], rate_x2=4, cb_id=0, snr_db=25.0, h_err_pct=0.2, tb_closed=10, tb_fallback=0,
                )

            with self.assertRaises(ValueError):
                write_healed_shard_atomic(
                    src, d / "bad_partial.safetensors", scale_updates={},
                    dense_tensor_updates={pfxs["q"]: _mk_qres(48, 0x77777777)},
                    heal_meta={HEAL_META_MODE: "heal", HEAL_META_SIG: "sig-partial"},
                )

            coherent = d / "coherent.safetensors"
            v_coh = write_healed_shard_atomic(
                src, coherent,
                scale_updates={pfxs["e_g"]: decoded.scales[pfxs["e_g"]] * 1.1},
                dense_tensor_updates={
                    pfxs["q"]: _mk_qres(48, 0x77777777), pfxs["k"]: _mk_qres(64, 0x77777777),
                    pfxs["v"]: _mk_qres(64, 0x77777777), pfxs["sh_g"]: _mk_qres(64, 0x66666666),
                    pfxs["sh_u"]: _mk_qres(64, 0x66666666),
                },
                heal_meta={HEAL_META_MODE: "heal", HEAL_META_SIG: "sig-coherent-0123456789"},
            )
            self.assertTrue(v_coh["ok"] and v_coh["aligned_16kb"])
            hdr_coh, _, _ = read_safetensors_header(coherent)
            self.assertIn(f"{pfxs['q']}.signs", hdr_coh)
            self.assertNotIn(f"{pfxs['k']}.signs", hdr_coh)
            self.assertNotIn(f"{pfxs['v']}.signs", hdr_coh)
            self.assertNotIn(f"{pfxs['sh_u']}.signs", hdr_coh)
            al_coh = json.loads(hdr_coh["__metadata__"]["signs_alias_json"])
            self.assertEqual(al_coh[pfxs["k"]], f"{pfxs['q']}.signs")
            self.assertEqual(al_coh[pfxs["sh_u"]], f"{pfxs['sh_g']}.signs")

            meta_coh = v_coh["metadata"]
            self.assertEqual(len(meta_coh[HEAL_META_SOURCE_SHA256]), 64)
            self.assertEqual(meta_coh[HEAL_META_SOURCE_TAG], "180aba4c4653")
            self.assertEqual(meta_coh["hessian_fingerprint"], "wave:base123:heal=sig-coherent-012")
            tstats = {r["prefix"]: r for r in json.loads(meta_coh["targets_json"])}
            self.assertIsNone(tstats[pfxs["e_g"]]["snr_db"])
            self.assertIsNone(tstats[pfxs["q"]]["h_err_pct"])
            self.assertEqual(tstats[pfxs["o"]]["snr_db"], 22.5)

            legacy_prov = ShardProvenance(
                expected_rx2=4, expected_cid=0, expected_proj_rates=None, expected_proj_cbs=None,
                block_ldl=8, used_hessian=True, hessian_fingerprint="wave:base123", seed=0x55545131,
                damp=1e-3, warm_steps=64, model_dir_name="hybrid-test", model_fingerprint="mfp-hybrid",
                scope="all", adapter="hf_generic", encoder_tag="180aba4c4653", weight_content_fp="wfp-hybrid",
            )
            self.assertTrue(legacy_prov.matches_shard(src, verify_fn=verify_utq_safetensors))
            self.assertFalse(legacy_prov.matches_shard(coherent, verify_fn=verify_utq_safetensors))

            indep = d / "indep.safetensors"
            v_ind = write_healed_shard_atomic(
                src, indep, scale_updates={}, dense_tensor_updates={pfxs["k"]: _mk_qres(64, 0x12345678)},
                heal_meta={HEAL_META_MODE: "heal", HEAL_META_SIG: "sig-indep"},
            )
            self.assertTrue(v_ind["ok"])
            hdr_ind, _, _ = read_safetensors_header(indep)
            self.assertIn(f"{pfxs['k']}.signs", hdr_ind)
            al_ind = json.loads(hdr_ind["__metadata__"]["signs_alias_json"])
            self.assertNotIn(pfxs["k"], al_ind)
            self.assertEqual(al_ind[pfxs["v"]], f"{pfxs['q']}.signs")

            z4 = torch.zeros((2, 2, 16, 16), dtype=torch.int32)
            bad_specs = [
                TensorWriteSpec(f"{pfxs['e_g']}.trellis", "U32", [2, 2, 16, 16], z4),
                TensorWriteSpec(f"{pfxs['e_g']}.trellis_flat", "U32", [8], torch.zeros((8,), dtype=torch.int32)),
                TensorWriteSpec(f"{pfxs['e_g']}.signs", "U32", [4], torch.zeros((4,), dtype=torch.int32)),
                TensorWriteSpec(f"{pfxs['e_g']}.scales", "F32", [2, 64], torch.ones((2, 64), dtype=torch.float32)),
            ]
            for bs in bad_specs:
                with self.assertRaises(ValueError):
                    write_healed_shard_atomic(
                        src, d / "forged.safetensors", scale_updates={}, dense_tensor_updates={bs.name: bs},
                        heal_meta={HEAL_META_MODE: "heal", HEAL_META_SIG: "sig-x"},
                    )
            for bad_meta in ({HEAL_META_SIG: "sig-x", "rogue_key": "1"}, {HEAL_META_MODE: "heal"}):
                with self.assertRaises(ValueError):
                    write_healed_shard_atomic(src, d / "bm.safetensors", scale_updates={}, heal_meta=bad_meta)
            with self.assertRaises(ValueError):
                write_healed_shard_atomic(
                    src, d / "bad_dt.safetensors", scale_updates={pfxs["e_g"]: decoded.scales[pfxs["e_g"]].double()},
                    heal_meta={HEAL_META_SIG: "sig-x"},
                )
            bad_pad = decoded.scales[pfxs["q"]].clone()
            bad_pad[50] = 0.1
            with self.assertRaises(ValueError):
                write_healed_shard_atomic(
                    src, d / "bad_pad.safetensors", scale_updates={pfxs["q"]: bad_pad},
                    heal_meta={HEAL_META_SIG: "sig-x"},
                )

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_transactional_swap_exact_shape_and_rollback(self) -> None:
        import torch

        layer0 = _build_sequential_attn_to_mlp_model().layers[0]
        orig_q = layer0.self_attn.q_proj.weight.detach().clone()
        orig_k = layer0.self_attn.k_proj.weight.detach().clone()
        orig_gu = layer0.mlp.experts.gate_up_proj.detach().clone()

        with self.assertRaises(KeyError):
            swap_layer_weights_inplace(
                layer0, {"self_attn.q_proj": orig_q * 0.5, "self_attn.nonexistent": orig_k}, layer_pfx="layers.0"
            )
        self.assertTrue(torch.equal(layer0.self_attn.q_proj.weight, orig_q))

        with self.assertRaises(ValueError):
            swap_layer_weights_inplace(
                layer0, {"self_attn.q_proj": orig_q * 0.5, "self_attn.k_proj": torch.ones((1, 32), dtype=orig_k.dtype)}
            )
        self.assertTrue(torch.equal(layer0.self_attn.q_proj.weight, orig_q))
        self.assertTrue(torch.equal(layer0.self_attn.k_proj.weight, orig_k))

        with self.assertRaises(ValueError):
            swap_layer_weights_inplace(
                layer0, {"mlp.experts.gate_up_proj": orig_gu * 0.9, "mlp.experts.gate_proj": orig_gu[:, :16, :] * 0.8}
            )
        self.assertTrue(torch.equal(layer0.mlp.experts.gate_up_proj, orig_gu))

        with self.assertRaises(RuntimeError):
            with transactional_weight_swap(layer0, {"self_attn.q_proj": orig_q * 0.25}):
                self.assertFalse(torch.equal(layer0.self_attn.q_proj.weight, orig_q))
                raise RuntimeError("boom")
        self.assertTrue(torch.equal(layer0.self_attn.q_proj.weight, orig_q))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_student_replay_callbacks_ordered_subblocks_and_inplace_host_ram(self) -> None:
        import torch

        model = _build_sequential_attn_to_mlp_model()
        cal_docs = [torch.randint(0, 32, (1, 6), dtype=torch.long) for _ in range(2)]
        orig_q0 = model.layers[0].self_attn.q_proj.weight.detach().clone()
        pert_q0 = -2.5 * orig_q0
        checked = {"saw_student": False, "student_matches": False, "clean_matches": False}

        def _on_done(lid: int, ctx: Any, nc: list[Any], nq: list[Any]) -> None:
            if lid != 0:
                return
            checked["saw_student"] = bool(torch.equal(ctx.layer_mod.self_attn.q_proj.weight, pert_q0))
            re_student, re_clean = ctx.run_student_pass(), ctx.run_clean_pass()
            checked["student_matches"] = all(torch.allclose(a, b) for a, b in zip(re_student, nq)) and any(
                float((a - b).abs().max().item()) > 1e-3 for a, b in zip(re_student, nc)
            )
            checked["clean_matches"] = all(torch.allclose(a, b) for a, b in zip(re_clean, nc))

        replay_dual_stream_with_weights(
            model=model, layers_mod=model.layers, layer_pfx="layers", cal_docs=cal_docs,
            device=torch.device("cpu"), student_weights_by_layer={0: {"self_attn.q_proj": pert_q0}},
            apply_int8_aux_in_student=False, on_layer_done=_on_done,
        )
        self.assertTrue(all(checked.values()))
        self.assertTrue(torch.equal(model.layers[0].self_attn.q_proj.weight, orig_q0))

        stats = replay_dual_stream_with_weights(
            model=model, layers_mod=model.layers, layer_pfx="layers", cal_docs=cal_docs,
            device=torch.device("cpu"), student_weights_by_layer={0: {"self_attn.q_proj": pert_q0}},
            apply_int8_aux_in_student=False, on_layer_done=None,
        )
        self.assertEqual(stats[0]["stream_bytes_cpu"], stats[1]["stream_bytes_cpu"])
        with self.assertRaises(ValueError):
            replay_dual_stream_with_weights(
                model=model, layers_mod=model.layers, layer_pfx="layers", cal_docs=cal_docs,
                device=torch.device("cpu"), student_weights_by_layer={}, legacy_pool_dir="legacy_pool",
            )
        with self.assertRaises(ValueError):
            assert_legacy_reuse_disabled(SequentialConfig(mode="sequential", disable_legacy_reuse=False))

        obs: dict[str, Any] = {}

        def _on_layer_ordered(ctx: Any) -> dict[str, Any]:
            if ctx.layer_idx != 0:
                ctx.advance_streams_inplace()
                return {}
            tgts = discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx)

            def _attn_in(_c: Any, _q: Any) -> dict[str, Any]:
                return {"self_attn.q_proj": -3.0 * ctx.layer_mod.self_attn.q_proj.weight.detach()}

            def _attn_out(c_in: Any, q_in: Any) -> dict[str, Any]:
                obs["o_diff"] = float((c_in["self_attn.o_proj"][0] - q_in["self_attn.o_proj"][0]).abs().max().item())
                return {"self_attn.o_proj": -2.0 * ctx.layer_mod.self_attn.o_proj.weight.detach()}

            def _mlp_in(_c: Any, _q: Any, c_moe: list[Any], q_moe: list[Any]) -> dict[str, Any]:
                obs["moe_diff"] = float((c_moe[0].hidden_2d - q_moe[0].hidden_2d).abs().max().item())
                obs["route_changed"] = not bool(torch.equal(c_moe[0].top_k_idx, q_moe[0].top_k_idx))
                return {}

            return run_ordered_layer_subblocks(
                ctx, tgts, on_attn_in=_attn_in, on_attn_out=_attn_out, on_mlp_in=_mlp_in,
                apply_int8_aux_in_student=False,
            )

        run_dual_stream_layers(
            model=model, layers_mod=model.layers, layer_pfx="layers", cal_docs=cal_docs,
            device=torch.device("cpu"), on_layer=_on_layer_ordered, max_stream_lid=0,
        )
        self.assertGreater(obs["o_diff"], 1e-2)
        self.assertGreater(obs["moe_diff"], 1e-2)
        self.assertTrue(obs["route_changed"])
        self.assertTrue(torch.equal(model.layers[0].self_attn.q_proj.weight, orig_q0))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_gram_free_relative_floor_post_act_3d_no_grad_and_chunk_parity(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        h_ill = torch.tensor([[1.0, 0.0], [0.0, 1e-10]], dtype=torch.float64)
        c_zero = torch.zeros((2, 2), dtype=torch.float64)
        w_q = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        w_ref = 1.5 * w_q
        beta_cg, _, _, _ = compute_cross_gram_scale_beta(
            w_ref, w_q, h_ill, c_zero, scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0, out_dtype=torch.float64
        )
        self.assertEqual(float(beta_cg.item()), 1.0)

        x_tilde = torch.tensor([[1.0, 0.0], [0.0, 1e-5]], dtype=torch.float32)
        a_n, b_d, n_tok, x_en = accumulate_gram_free_linear_scales(
            [(x_tilde, x_tilde)], w_ref.float(), w_q.float(), return_energy=True
        )
        self.assertEqual(n_tok, 2)
        beta_gf, _, _, _ = compute_gram_free_scale_beta(
            a_n, b_d, weight_norm2=compute_weight_row_norm2(w_q.float()), mean_diag_h=x_en,
            scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0, out_dtype=torch.float64,
        )
        self.assertEqual(float(beta_gf.item()), 1.0)

        torch.manual_seed(55)
        e_dim, t_tok, h_dim, i_dim = 3, 24, 16, 12
        g_t = torch.randn(e_dim, t_tok, i_dim, dtype=torch.float64)
        u_q = torch.randn(e_dim, t_tok, i_dim, dtype=torch.float64)
        s_true = torch.tensor(
            [[0.8 + 0.05 * j + 0.1 * e for j in range(i_dim)] for e in range(e_dim)], dtype=torch.float64
        )
        beta_3d, _, _, _ = compute_post_act_up_beta(
            F.silu(g_t) * (u_q * s_true.unsqueeze(1)), F.silu(g_t) * u_q, moe_act_mode=0, out_dtype=torch.float64
        )
        self.assertEqual(tuple(beta_3d.shape), (e_dim, i_dim))
        self.assertLess(float((beta_3d - s_true).abs().max().item()), 1e-10)

        x_m = torch.randn(32, h_dim, dtype=torch.float32)
        idx_m = torch.tensor([[t % e_dim, (t + 1) % e_dim] for t in range(32)], dtype=torch.int64)
        wg, wu_q = torch.randn(e_dim, i_dim, h_dim) * 0.2, torch.randn(e_dim, i_dim, h_dim) * 0.2
        wu_c = wu_q * s_true.float().unsqueeze(-1)
        a_up, b_up, h_up = accumulate_gram_free_post_act_up_scales([(x_m, x_m, idx_m)], wg, wu_c, wg, wu_q)
        b_up_est, _, _, _ = compute_gram_free_scale_beta(
            a_up, b_up, scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0, out_dtype=torch.float64
        )
        self.assertTrue(bool((h_up > 0).all().item()))
        self.assertLess(float((b_up_est - s_true).abs().max().item()), 1e-4)

        p_w = nn.Parameter(torch.randn(8, 16), requires_grad=True)
        p_x = nn.Parameter(torch.randn(10, 16), requires_grad=True)
        d_acc = DenseDualGramAccumulator(16)
        d_acc.update(p_x, p_x * 0.9)
        a_g, _b_g, _ = accumulate_gram_free_linear_scales([(p_x, p_x * 0.9)], p_w, p_w * 0.8)
        w_qep, _, _ = compute_qep_target(p_w, d_acc.H_raw / 10.0, d_acc.C_raw / 10.0, alpha=0.5)
        rt_w = roundtrip_int8_gs64_tensor(nn.Parameter(torch.randn(8, 64), requires_grad=True))
        tgts_lin = discover_sequential_layer_targets(_build_sequential_attn_to_mlp_model().layers[0], "layers.0")
        cap_in = capture_stage_linear_inputs(
            tgts_lin.attn_in_linears,
            lambda: tgts_lin.attn_in_linears[0].module(nn.Parameter(torch.randn(2, 32), requires_grad=True)),
        )
        for t_chk in (d_acc.H_raw, a_g, w_qep, rt_w, cap_in["self_attn.qkv"][0]):
            self.assertIsNone(t_chk.grad_fn)
            self.assertFalse(t_chk.requires_grad)

        m_sim = MoeDualGramAccumulator(e_dim, h_dim, i_dim, allocate_down=True)
        m_stg = MoeDualGramAccumulator(e_dim, h_dim, i_dim, allocate_down=False)
        self.assertIsNone(m_stg.H_dn)
        m_sim.accumulate_gate_up_doc(x_m, x_m * 0.9, idx_m)
        m_stg.accumulate_gate_up_doc(x_m, x_m * 0.9, idx_m)
        h_c1, c_c1 = normalize_and_shrink_gram_and_cross(m_sim.H_gu, m_sim.C_gu, m_sim.hits, chunk_experts=0)
        h_c2, c_c2 = normalize_and_shrink_gram_and_cross(m_stg.H_gu, m_stg.C_gu, m_stg.hits, chunk_experts=2)
        self.assertLess(float((h_c1 - h_c2).abs().max().item()), 1e-12)
        self.assertLess(float((c_c1 - c_c2).abs().max().item()), 1e-12)
        m_stg.release_gate_up()
        self.assertIsNone(m_stg.H_gu)
        m_sim.accumulate_down_docs([(x_m, x_m * 0.9, idx_m)], wg, wu_c, wg, wu_q)
        m_stg.accumulate_down_docs([(x_m, x_m * 0.9, idx_m)], wg, wu_c, wg, wu_q)
        self.assertLess(float((m_sim.H_dn - m_stg.H_dn).abs().max().item()), 1e-12)

        w_q1, _, _ = compute_qep_target(wg, h_c1, c_c1, alpha=0.5, chunk_experts=0, out_dtype=torch.float64)
        w_q2, _, _ = compute_qep_target(wg, h_c1, c_c1, alpha=0.5, chunk_experts=1, out_dtype=torch.float64)
        self.assertLess(float((w_q1 - w_q2).abs().max().item()), 1e-12)
        _, _, h_m, en_m = accumulate_gram_free_moe_scales(
            [(x_m, x_m * 0.9, idx_m)], wu_c, wu_q, role="up", return_energy=True
        )
        self.assertEqual(tuple(en_m.shape), (e_dim,))
        self.assertTrue(bool((en_m > 0).all().item()) and torch.equal(h_m, m_sim.hits))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_router_validation_routing_rates_cholesky_retry_and_provenance_keys(self) -> None:
        import torch
        import torch.nn as nn
        from utq.calibrate.discovery import _MoeLayerSpec

        class _KwStacked(nn.Module):
            def forward(self, *, hidden_states: Any, selected_experts: Any, routing_weights: Any) -> Any:
                return hidden_states

        kw_mod = _KwStacked()
        pnames = ("gate_proj", "up_proj", "down_proj")
        ms_kw = _MoeLayerSpec("l.mlp.experts", kw_mod, kw_mod, "stacked", pnames, 4, 8, 4)
        x_in = torch.randn(1, 5, 8)
        idx_in = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]], dtype=torch.int64)
        docs_kw = capture_moe_routing_pass(
            ms_kw, lambda: kw_mod(hidden_states=x_in, selected_experts=idx_in, routing_weights=torch.full((5, 2), 0.5))
        )
        self.assertEqual(len(docs_kw), 1)
        self.assertTrue(torch.equal(docs_kw[0].top_k_idx, idx_in))

        class _Router3(nn.Module):
            def forward(self, x: Any) -> tuple[Any, Any, Any]:
                logits = torch.randn(x.shape[0], 4)
                wt, idx = torch.topk(torch.softmax(logits, dim=-1), k=2, dim=-1)
                return logits, wt, idx

        class _Parent(nn.Module):
            def __init__(self, gate: nn.Module) -> None:
                super().__init__()
                self.gate = gate

        p3 = _Parent(_Router3())
        ms3 = _MoeLayerSpec("l.mlp.experts", p3, nn.ModuleList(), "modulelist", pnames, 4, 8, 4)
        docs3 = capture_moe_routing_pass(ms3, lambda: p3.gate(torch.randn(6, 8)))
        self.assertEqual(tuple(docs3[0].top_k_idx.shape), (6, 2))

        class _RawRouter(nn.Module):
            def forward(self, x: Any) -> Any:
                return torch.randn(x.shape[0], 4)

        pr = _Parent(_RawRouter())
        msr = _MoeLayerSpec("l.mlp.experts", pr, nn.ModuleList(), "modulelist", pnames, 4, 8, 4)
        with self.assertRaises(ValueError):
            capture_moe_routing_pass(msr, lambda: pr.gate(torch.randn(4, 8)))
        self.assertEqual(
            tuple(capture_moe_routing_pass(msr, lambda: pr.gate(torch.randn(4, 8)), top_k=2)[0].top_k_idx.shape),
            (4, 2),
        )

        class _BadRouter(nn.Module):
            def forward(self, x: Any) -> tuple[Any, Any]:
                return torch.randn(x.shape[0], 2), torch.randn(x.shape[0], 2)

        pb = _Parent(_BadRouter())
        msb = _MoeLayerSpec("l.mlp.experts", pb, nn.ModuleList(), "modulelist", pnames, 4, 8, 4)
        with self.assertRaises(ValueError):
            capture_moe_routing_pass(msb, lambda: pb.gate(torch.randn(4, 8)))

        c_r = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]], dtype=torch.int64)
        s_r = torch.tensor([[0, 2], [2, 1], [0, 3], [1, 0]], dtype=torch.int64)
        rd = compute_routing_diagnostics(c_r, None, s_r, None, num_experts=4)
        self.assertAlmostEqual(rd["slot_disagreement_rate"], 0.5, places=6)
        self.assertAlmostEqual(rd["token_route_change_rate"], 1.0, places=6)

        h_good = torch.eye(8, dtype=torch.float64)
        h_bad = torch.eye(8, dtype=torch.float64)
        h_bad[0, 0] = -0.004
        h_pair = torch.stack([h_good, h_bad])
        _chol, eff_sc = solve_cholesky_per_expert_fp64(h_pair, lambda_rel=1e-3)
        self.assertEqual(float(eff_sc[0].item()), 1.0)
        self.assertGreater(float(eff_sc[1].item()), 1.0)

        w_pair = torch.randn(2, 6, 8, dtype=torch.float64)
        c_pair = torch.randn(2, 8, 8, dtype=torch.float64) * 0.1
        w_both, _, _, dstats = compute_qep_target(
            w_pair, h_pair, c_pair, alpha=1.0, lambda_rel=1e-3, out_dtype=torch.float64, return_damping_stats=True
        )
        w_solo, _, _ = compute_qep_target(
            w_pair[:1], h_pair[:1], c_pair[:1], alpha=1.0, lambda_rel=1e-3, out_dtype=torch.float64
        )
        self.assertEqual(float((w_both[0] - w_solo[0]).abs().max().item()), 0.0)
        self.assertGreater(dstats["max_damping_scale"], dstats["mean_damping_scale"])

        w_nan = w_pair.clone()
        w_nan[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_qep_target(w_nan, h_pair, c_pair, alpha=1.0)
        w_zh, _, _ = compute_qep_target(
            w_pair, h_pair, c_pair, alpha=1.0, hits=torch.tensor([10.0, 0.0]), out_dtype=torch.float64
        )
        self.assertTrue(bool(torch.isfinite(w_zh).all().item()) and torch.equal(w_zh[1], w_pair[1]))

        hp0 = QepHyperparams(sign_seed_mode="pipeline", post_act_up_refit=False)
        fps = {
            format_seq_hessian_fingerprint("cal:1", hyperparams=hp0, mode="sequential", apply_int8_aux_in_student=True),
            format_seq_hessian_fingerprint("cal:1", hyperparams=hp0, mode="heal", apply_int8_aux_in_student=True),
            format_seq_hessian_fingerprint("cal:1", hyperparams=hp0, mode="sequential", apply_int8_aux_in_student=False),
            format_seq_hessian_fingerprint("cal:1", hyperparams=QepHyperparams(sign_seed_mode="calibrate"), mode="sequential"),
            format_seq_hessian_fingerprint("cal:1", hyperparams=QepHyperparams(post_act_up_refit=True), mode="sequential"),
        }
        self.assertEqual(len(fps), 5)
        self.assertEqual(select_dual_moe_accum_device(nn.Linear(8, 8), ms3), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
