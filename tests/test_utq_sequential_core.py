# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.sequential` (QEP math, counterfactual MoE, dual-stream replay, atomic heal)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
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

from utq._core.enc_common import cuda_encoder_source_tag, metal_encoder_source_tag  # noqa: E402
from utq._core.paths import read_safetensors_header  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_MUL_CONST,
    default_codebook_for_bpw_x2,
    verify_utq_safetensors,
)
from utq.pack.per_expert import pack_per_expert_moe_shard  # noqa: E402
from utq.sequential import (  # noqa: E402
    HEAL_META_MODE,
    HEAL_META_SIG,
    HEAL_META_SOURCE_TAG,
    DenseDualGramAccumulator,
    LayerDiagnostics,
    MoeDualGramAccumulator,
    QepHyperparams,
    SequentialConfig,
    TrajectoryManifest,
    accumulate_gram_free_linear_scales,
    accumulate_gram_free_moe_scales,
    apply_scale_beta_to_result,
    capture_moe_routing_pass,
    capture_stage_linear_inputs,
    compute_cross_gram_scale_beta,
    compute_gram_free_scale_beta,
    compute_post_act_up_beta,
    compute_qep_target,
    compute_routing_diagnostics,
    decode_shard_weights_for_heal,
    discover_sequential_layer_targets,
    encode_weight_qep,
    format_seq_hessian_fingerprint,
    normalize_and_shrink_gram_and_cross,
    replay_dual_stream_with_weights,
    restore_layer_weights_inplace,
    roundtrip_int8_gs64_tensor,
    sequential_engine_source_hash,
    swap_layer_weights_inplace,
    write_healed_shard_atomic,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ST = importlib.util.find_spec("safetensors") is not None


class _MockEncoder:
    """Deterministic unit-scale mock Viterbi encoder for CPU unit tests."""

    torch_device = "cpu"

    def pack_su_device(self, su_dev: Any) -> Any:
        import torch

        bits = (su_dev.to(torch.float32) < 0).to(torch.int64).reshape(-1, 32)
        shifts = torch.arange(32, dtype=torch.int64, device=su_dev.device)
        return (bits << shifts).sum(dim=-1).to(torch.int32)

    def quantize_device_ldlq(
        self, w_unit: Any, d_L: Any, shared_H: bool, d_lut_pos: Any, cid: int, rate_x2: int, **kw: Any
    ):
        import torch

        ec, pad_n, pad_k = w_unit.shape
        wq = torch.where(w_unit >= 0, torch.full_like(w_unit, 0.75), torch.full_like(w_unit, -0.75))
        words = torch.zeros((ec, pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=torch.int32, device=w_unit.device)
        return wq, words, ec * pad_n, 0


def _make_uniform_moe_shard(
    path: pathlib.Path,
    *,
    rate_x2: int,
    cb_id: int | None = None,
    e_dim: int = 3,
    h_dim: int = 128,
    i_dim: int = 128,
    fill_byte: int = 1,
    encoder_tag: str = "180aba4c4653",
) -> None:
    cid = default_codebook_for_bpw_x2(rate_x2) if cb_id is None else cb_id
    g_pfx = "model.layers.0.mlp.experts.gate_proj"
    u_pfx = "model.layers.0.mlp.experts.up_proj"
    d_pfx = "model.layers.0.mlp.experts.down_proj"

    tensors: list[tuple[str, str, list[int], bytes]] = []
    orig_shapes: dict[str, list[int]] = {}
    cb_map: dict[str, int] = {}
    rate_map: dict[str, int] = {}
    kind_map: dict[str, str] = {}

    for idx, (pfx, n_dim, k_dim) in enumerate([(g_pfx, i_dim, h_dim), (u_pfx, i_dim, h_dim), (d_pfx, h_dim, i_dim)]):
        n_rt, n_cb, nw = n_dim // 32, k_dim // 8, 4 * rate_x2
        tw_bytes = bytes([(fill_byte + idx + e) & 0xFF for e in range(e_dim) for _ in range(n_rt * n_cb * nw * 4)])
        sr_bytes = struct.pack("<f", 0.25 + 0.05 * idx) * (e_dim * n_dim)
        tensors.append((f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, nw], tw_bytes))
        tensors.append((f"{pfx}.scales", "F32", [e_dim, n_dim], sr_bytes))
        if idx != 1:
            su_bytes = struct.pack("<I", 0x55555555 ^ idx) * (k_dim // 32)
            tensors.append((f"{pfx}.signs", "U32", [k_dim // 32], su_bytes))
        orig_shapes[pfx], cb_map[pfx], rate_map[pfx], kind_map[pfx] = [e_dim, n_dim, k_dim], cid, rate_x2, "moe"

    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": "lsb_ring",
        "layer_idx": "0",
        "model_dir_name": "tiny-moe",
        "model_fingerprint": "mfp-seq-001",
        "weight_content_fp": "wfp-seq-001",
        "seed": "0x55545101",
        "encoder_tag": encoder_tag,
        "scope": "experts",
        "signs_alias_json": json.dumps({u_pfx: f"{g_pfx}.signs"}),
        "orig_shapes_json": json.dumps(orig_shapes),
        "bpw_x2_map_json": json.dumps(rate_map),
        "codebook_map_json": json.dumps(cb_map),
        "kind_map_json": json.dumps(kind_map),
        "bpw_x2": str(rate_x2),
        "codebook_id": str(cid),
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


def _tensor_bytes_sha256(shard_path: pathlib.Path, tensor_name: str) -> str:
    hdr, data_start, _ = read_safetensors_header(shard_path)
    s, e = hdr[tensor_name]["data_offsets"]
    with shard_path.open("rb") as fh:
        fh.seek(data_start + int(s))
        data = fh.read(int(e) - int(s))
    return hashlib.sha256(data).hexdigest()


def _build_synthetic_2layer_hc_moe_model() -> Any:
    """Build a synthetic 2-layer multi-stream HC + GDN + Stacked-MoE + CPU-only PLE model."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _StackedExperts(nn.Module):
        def __init__(self, n_exp: int, h_dim: int, i_dim: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * i_dim, h_dim) * 0.08)
            self.down_proj = nn.Parameter(torch.randn(n_exp, h_dim, i_dim) * 0.08)

        def forward(self, hidden_states: Any, top_k_index: Any, top_k_weights: Any) -> Any:
            x = hidden_states.reshape(-1, hidden_states.shape[-1])
            out = torch.zeros_like(x)
            inter = self.gate_up_proj.shape[1] // 2
            for t in range(x.shape[0]):
                for k in range(top_k_index.shape[-1]):
                    e = int(top_k_index[t, k])
                    w_e = top_k_weights[t, k]
                    gu = F.linear(x[t : t + 1], self.gate_up_proj[e])
                    act = F.silu(gu[:, :inter]) * gu[:, inter:]
                    out[t : t + 1] = out[t : t + 1] + w_e * F.linear(act, self.down_proj[e])
            return out.reshape_as(hidden_states)

    class _Mlp(nn.Module):
        def __init__(self, n_exp: int, h_dim: int, i_dim: int) -> None:
            super().__init__()
            self.gate = nn.Linear(h_dim, n_exp, bias=False)
            self.experts = _StackedExperts(n_exp, h_dim, i_dim)

        def forward(self, x: Any) -> Any:
            logits = self.gate(x.reshape(-1, x.shape[-1]))
            probs = torch.softmax(logits, dim=-1)
            wt, idx = torch.topk(probs, k=2, dim=-1)
            return self.experts(x, idx, wt)

    class _SelfAttn(nn.Module):
        def __init__(self, h_dim: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(h_dim, h_dim, bias=False)
            self.k_proj = nn.Linear(h_dim, h_dim, bias=False)
            self.v_proj = nn.Linear(h_dim, h_dim, bias=False)
            self.o_proj = nn.Linear(h_dim, h_dim, bias=False)

        def forward(self, x: Any) -> Any:
            return self.o_proj(0.25 * (self.q_proj(x) + self.k_proj(x) + self.v_proj(x)))

    class _LinearAttn(nn.Module):
        def __init__(self, h_dim: int) -> None:
            super().__init__()
            self.in_proj_qkv = nn.Linear(h_dim, h_dim, bias=False)
            self.out_proj = nn.Linear(h_dim, h_dim, bias=False)

        def forward(self, x: Any) -> Any:
            return self.out_proj(self.in_proj_qkv(x))

    class _HcMixer(nn.Module):
        def __init__(self, h_dim: int) -> None:
            super().__init__()
            self.input_mix_weight_down = nn.Linear(h_dim, h_dim, bias=False)

        def forward(self, x: Any) -> Any:
            return 0.05 * self.input_mix_weight_down(x)

    class _Layer(nn.Module):
        def __init__(self, h_dim: int, i_dim: int, *, with_ple: bool) -> None:
            super().__init__()
            self.self_attn = _SelfAttn(h_dim)
            self.linear_attn = _LinearAttn(h_dim)
            self.hyper_connection_mixer = _HcMixer(h_dim)
            self.mlp = _Mlp(n_exp=4, h_dim=h_dim, i_dim=i_dim)
            if with_ple:
                self.ple_table = nn.Parameter(torch.randn(8, h_dim) * 0.02)

        def forward(self, hidden_states: Any, *, pos_bias: Any) -> Any:
            assert hidden_states.ndim == 4 and int(hidden_states.shape[1]) == 4
            s0 = hidden_states[:, 0] + pos_bias
            delta = self.self_attn(s0) + self.linear_attn(s0) + self.hyper_connection_mixer(s0) + self.mlp(s0)
            if hasattr(self, "ple_table"):
                delta = delta + self.ple_table[0].to(delta.device).view(1, 1, -1)
            out = hidden_states.clone()
            out[:, 0] = hidden_states[:, 0] + 0.2 * delta
            return out

    class _Backbone(nn.Module):
        def __init__(self, h_dim: int = 64, i_dim: int = 32) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, h_dim)
            self.layers = nn.ModuleList([_Layer(h_dim, i_dim, with_ple=False), _Layer(h_dim, i_dim, with_ple=True)])

        def forward(self, input_ids: Any, use_cache: bool = False) -> Any:
            x = self.embed(input_ids)
            h = x.unsqueeze(1).repeat(1, 4, 1, 1)
            pos_bias = torch.linspace(-0.05, 0.05, x.shape[1], device=x.device).view(1, -1, 1)
            for layer in self.layers:
                h = layer(h, pos_bias=pos_bias)
            return h

    class _Model(nn.Module):
        _no_placement_params = ("layers.1.ple_table",)

        def __init__(self) -> None:
            super().__init__()
            self.model = _Backbone()

        def get_input_embeddings(self) -> Any:
            return self.model.embed

        def forward(self, input_ids: Any, use_cache: bool = False) -> Any:
            return self.model(input_ids=input_ids, use_cache=use_cache)

    torch.manual_seed(42)
    return _Model()


class TestUtqSequential(unittest.TestCase):
    def test_encoder_provenance_tags_well_formed(self) -> None:
        cuda_tag = cuda_encoder_source_tag(UTQ_PY / "utq", UTQ_ROOT)
        metal_tag = metal_encoder_source_tag(UTQ_PY / "utq", UTQ_ROOT)
        self.assertEqual(len(cuda_tag), 12)
        self.assertTrue(metal_tag.startswith("metal_") and len(metal_tag) == 18)

    def test_provenance_fingerprint_and_band_anchor_sharing(self) -> None:
        hp1 = QepHyperparams(alpha=1.0, lambda_rel=1e-3, n0=200.0)
        hp2 = QepHyperparams(alpha=0.5, lambda_rel=1e-3, n0=200.0)
        cfg = SequentialConfig(mode="band_anchor", hyperparams=hp1, anchor_id="anchor-r6")
        self.assertEqual(cfg.mode, "band_anchor")
        self.assertTrue(cfg.disable_legacy_reuse)

        base = "wave:abc123:64x1024:shuf=42"
        anchor_shas = {"0": "aaa000", "1": "bbb111"}
        fp_tier_a = format_seq_hessian_fingerprint(
            base, hyperparams=hp1, anchor_id="anchor-r6", anchor_upstream_shas=anchor_shas
        )
        fp_tier_b = format_seq_hessian_fingerprint(
            base, hyperparams=hp1, anchor_id="anchor-r6", anchor_upstream_shas=dict(anchor_shas)
        )
        self.assertEqual(fp_tier_a, fp_tier_b)
        self.assertTrue(fp_tier_a.startswith(f"{base}:seq="))
        self.assertEqual(len(fp_tier_a.split(":seq=", 1)[1]), 16)

        fp_hp = format_seq_hessian_fingerprint(
            base, hyperparams=hp2, anchor_id="anchor-r6", anchor_upstream_shas=anchor_shas
        )
        fp_anc = format_seq_hessian_fingerprint(
            base, hyperparams=hp1, anchor_id="anchor-r8", anchor_upstream_shas=anchor_shas
        )
        fp_sha = format_seq_hessian_fingerprint(
            base, hyperparams=hp1, anchor_id="anchor-r6", anchor_upstream_shas={"0": "zzz999"}
        )
        self.assertNotEqual(fp_tier_a, fp_hp)
        self.assertNotEqual(fp_tier_a, fp_anc)
        self.assertNotEqual(fp_tier_a, fp_sha)

        eng_hash = sequential_engine_source_hash()
        self.assertEqual(len(eng_hash), 64)
        with tempfile.TemporaryDirectory() as td:
            mp = pathlib.Path(td) / "trajectory.json"
            diag = LayerDiagnostics(layer_idx=0, layer_type="moe", routing_flip_rate=0.05)
            man = TrajectoryManifest(
                mode="sequential",
                engine_source_hash=eng_hash,
                base_cal_hfp=base,
                hyperparams=hp1.to_dict(),
                anchor_id="anchor-r6",
                anchor_upstream_shas=anchor_shas,
                layer_diagnostics=[diag.to_dict()],
            )
            man.write_atomic(mp)
            loaded = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(loaded["engine_source_hash"], eng_hash)
            self.assertEqual(loaded["layer_diagnostics"][0]["layer_idx"], 0)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_qep_algebra_cross_gram_transpose_and_gram_free_identity(self) -> None:
        import torch

        torch.manual_seed(7)
        t_tok, k_dim, n_rows = 48, 20, 16
        x_tilde = torch.randn(t_tok, k_dim, dtype=torch.float64)
        a_skew = torch.randn(k_dim, k_dim, dtype=torch.float64) * 0.25
        a_skew = a_skew - a_skew.T + torch.randn(k_dim, k_dim, dtype=torch.float64) * 0.1
        noise_x = 0.15 * torch.randn(t_tok, k_dim, dtype=torch.float64)
        x_clean = x_tilde @ (torch.eye(k_dim, dtype=torch.float64) + a_skew) + noise_x
        d_mat = x_clean - x_tilde

        h_tilde = (x_tilde.T @ x_tilde) / float(t_tok)
        c_mat = (d_mat.T @ x_tilde) / float(t_tok)
        self.assertGreater(float((c_mat - c_mat.T).abs().max().item()), 0.1)

        w_ref = torch.randn(n_rows, k_dim, dtype=torch.float64)
        w_q = w_ref + 0.15 * torch.randn(n_rows, k_dim, dtype=torch.float64)

        lam_rel = 1e-3
        w_qep, step_rel, c_over_h = compute_qep_target(
            w_ref, h_tilde, c_mat, alpha=1.0, lambda_rel=lam_rel, out_dtype=torch.float64
        )
        lam = lam_rel * float(h_tilde.diagonal().mean().clamp_min(1e-12).item())
        expected_qep = w_ref + w_ref @ c_mat @ torch.linalg.inv(h_tilde + lam * torch.eye(k_dim, dtype=torch.float64))
        self.assertLess(float((w_qep - expected_qep).abs().max().item()), 1e-10)
        self.assertGreater(step_rel, 0.0)
        self.assertGreater(c_over_h, 0.0)

        err_before = float(((x_clean @ w_ref.T) - (x_tilde @ w_ref.T)).pow(2).sum().item())
        err_after = float(((x_clean @ w_ref.T) - (x_tilde @ w_qep.T)).pow(2).sum().item())
        self.assertLess(err_after, err_before)

        w_zero, step_zero, _ = compute_qep_target(w_ref, h_tilde, c_mat, alpha=0.0, out_dtype=torch.float64)
        self.assertEqual(step_zero, 0.0)
        self.assertEqual(float((w_zero - w_ref).abs().max().item()), 0.0)

        y_ref = x_clean @ w_ref.T
        y_q = x_tilde @ w_q.T
        brute_beta = (y_q * y_ref).sum(dim=0) / (y_q * y_q).sum(dim=0)
        beta_cg, _, _, _ = compute_cross_gram_scale_beta(
            w_ref, w_q, h_tilde, c_mat, hits=None, scale_shrink_n0=0.0,
            clip_min=0.1, clip_max=5.0, out_dtype=torch.float64,
        )
        self.assertLess(float((beta_cg - brute_beta).abs().max().item()), 1e-10)

        g_wrong = h_tilde + c_mat
        beta_wrong = ((w_q @ g_wrong) * w_ref).sum(dim=-1) / ((w_q @ h_tilde) * w_q).sum(dim=-1)
        self.assertGreater(float((beta_wrong - brute_beta).abs().max().item()), 1e-2)

        a_num = (y_q * y_ref).sum(dim=0)
        b_den = (y_q * y_q).sum(dim=0)
        beta_gf, _, _, _ = compute_gram_free_scale_beta(
            a_num, b_den, hits=None, scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0, out_dtype=torch.float64
        )
        self.assertLess(float((beta_gf - beta_cg).abs().max().item()), 1e-10)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_shrinkage_zero_hit_gate_post_act_up_and_encode_legacy_parity(self) -> None:
        import torch
        import torch.nn.functional as F
        from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq

        torch.manual_seed(11)
        e_dim, k_dim, n_rows = 3, 12, 8
        h_raw = torch.zeros(e_dim, k_dim, k_dim, dtype=torch.float64)
        c_raw = torch.zeros(e_dim, k_dim, k_dim, dtype=torch.float64)
        for e in range(2):
            a = torch.randn(20, k_dim, dtype=torch.float64)
            b = torch.randn(20, k_dim, dtype=torch.float64)
            h_raw[e], c_raw[e] = a.T @ a, b.T @ a
        hits = torch.tensor([20.0, 20.0, 0.0], dtype=torch.float64)

        h_gu, c_gu = normalize_and_shrink_gram_and_cross(h_raw, c_raw, hits, shrink_alpha=10.0, shrink_c_to_pool=True)
        self.assertGreater(float(c_gu[2].abs().max().item()), 1e-3)
        self.assertGreater(float((c_gu[0] - c_gu[0].T).abs().max().item()), 1e-3)

        _h_dn, c_dn = normalize_and_shrink_gram_and_cross(h_raw, c_raw, hits, shrink_alpha=10.0, shrink_c_to_pool=False)
        self.assertEqual(float(c_dn[2].abs().max().item()), 0.0)

        w_moe = torch.randn(e_dim, n_rows, k_dim, dtype=torch.float32)
        w_qep, _, _ = compute_qep_target(w_moe, h_gu, c_gu, alpha=1.0, lambda_rel=1e-3, hits=hits, n0=50.0)
        self.assertEqual(float((w_qep[2] - w_moe[2]).abs().max().item()), 0.0)
        self.assertGreater(float((w_qep[0] - w_moe[0]).abs().max().item()), 0.0)

        g_t = torch.randn(64, 16, dtype=torch.float64)
        u_q = torch.randn(64, 16, dtype=torch.float64)
        true_scale = torch.linspace(0.7, 1.5, 16, dtype=torch.float64)
        act_c = F.silu(g_t) * (u_q * true_scale)
        act_q = F.silu(g_t) * u_q
        beta_up, _, _, _ = compute_post_act_up_beta(act_c, act_q, moe_act_mode=0, out_dtype=torch.float64)
        self.assertLess(float((beta_up - true_scale).abs().max().item()), 1e-10)
        with self.assertRaises(ValueError):
            compute_post_act_up_beta(act_c, act_q, moe_act_mode=1)

        enc = _MockEncoder()
        w_dense = torch.randn(20, 128, dtype=torch.float32)
        x_d = torch.randn(32, 128, dtype=torch.float64)
        h_d = (x_d.T @ x_d) / 32.0
        su = make_rademacher_su(128, seed=19, device=torch.device("cpu"))
        q_leg, m_leg = encode_weight_qep(enc, w_dense, h_d, None, su, rate_x2=8, cb_id=2, legacy_parity=True)
        q_ref = quantize_weight_utq(enc, w_dense, h_d, su, rate_x2=8, cb_id=2, return_wq=True, scale_refit=True)
        self.assertTrue(torch.equal(q_leg.trellis_i32, q_ref.trellis_i32))
        self.assertTrue(torch.equal(q_leg.s_row_eff_f32, q_ref.s_row_eff_f32))
        self.assertEqual(m_leg["qep_step_rel_norm"], 0.0)

        c_d = (torch.randn(32, 128, dtype=torch.float64).T @ x_d) / 32.0
        q_seq, m_seq = encode_weight_qep(enc, w_dense, h_d, c_d, su, rate_x2=8, cb_id=2, legacy_parity=False)
        self.assertEqual(float(q_seq.s_row_eff_f32[20:].abs().max().item()), 0.0)
        self.assertTrue(math.isnan(q_seq.snr_db) and math.isnan(q_seq.h_err_pct))
        self.assertGreater(m_seq["qep_step_rel_norm"], 0.0)
        apply_scale_beta_to_result(q_seq, torch.full((20,), 1.1, dtype=torch.float32))
        self.assertEqual(float(q_seq.s_row_eff_f32[20:].abs().max().item()), 0.0)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_counterfactual_moe_routing_divergence_and_gram_free_parity(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(23)
        n_tok, n_exp, h_dim, i_dim = 16, 4, 12, 8
        x_clean = torch.randn(n_tok, h_dim, dtype=torch.float32)
        x_quant = x_clean + 0.25 * torch.randn(n_tok, h_dim, dtype=torch.float32)

        c_idx = torch.tensor([[t % n_exp, (t + 1) % n_exp] for t in range(n_tok)], dtype=torch.int64)
        s_rows = [
            [(t + 2) % n_exp, (t + 3) % n_exp] if (t % 2 == 0) else [t % n_exp, (t + 1) % n_exp]
            for t in range(n_tok)
        ]
        s_idx = torch.tensor(s_rows, dtype=torch.int64)
        c_wt = torch.tensor([[0.7, 0.3] for _ in range(n_tok)], dtype=torch.float32)
        s_wt = torch.tensor([[0.6, 0.4] for _ in range(n_tok)], dtype=torch.float32)

        diag = compute_routing_diagnostics(c_idx, c_wt, s_idx, s_wt, num_experts=n_exp)
        self.assertAlmostEqual(diag["top8_overlap_mean"], 0.5, places=6)
        self.assertAlmostEqual(diag["routing_flip_rate"], 0.5, places=6)
        self.assertGreater(diag["routing_weight_l1_drift"], 0.5)
        self.assertAlmostEqual(diag["missing_teacher_mass"], 0.5, places=6)

        acc = MoeDualGramAccumulator(n_exp, h_dim, i_dim)
        acc.accumulate_gate_up_doc(
            x_clean, x_quant, s_idx,
            clean_top_k_idx=c_idx, clean_top_k_weights=c_wt, student_top_k_weights=s_wt,
        )

        for e in range(n_exp):
            toks = [t for t in range(n_tok) if e in s_idx[t].tolist()]
            self.assertEqual(int(acc.hits[e].item()), len(toks))
            xc_e, xq_e = x_clean[toks].float(), x_quant[toks].float()
            self.assertLess(float((acc.H_gu[e] - (xq_e.T @ xq_e).to(torch.float64)).abs().max().item()), 1e-5)
            self.assertLess(float((acc.C_gu[e] - ((xc_e - xq_e).T @ xq_e).to(torch.float64)).abs().max().item()), 1e-5)

        wg_c, wu_c = torch.randn(n_exp, i_dim, h_dim) * 0.2, torch.randn(n_exp, i_dim, h_dim) * 0.2
        wg_q, wu_q = wg_c + 0.05 * torch.randn_like(wg_c), wu_c + 0.05 * torch.randn_like(wu_c)
        wd_c = torch.randn(n_exp, h_dim, i_dim) * 0.2
        wd_q = wd_c + 0.05 * torch.randn_like(wd_c)

        acc.accumulate_down_doc(x_clean, x_quant, s_idx, wg_c, wu_c, wg_q, wu_q)
        for e in range(n_exp):
            toks = [t for t in range(n_tok) if e in s_idx[t].tolist()]
            ac = F.silu(x_clean[toks] @ wg_c[e].T) * (x_clean[toks] @ wu_c[e].T)
            aq = F.silu(x_quant[toks] @ wg_q[e].T) * (x_quant[toks] @ wu_q[e].T)
            self.assertLess(float((acc.H_dn[e] - (aq.T @ aq).to(torch.float64)).abs().max().item()), 1e-5)
            self.assertLess(float((acc.C_dn[e] - ((ac - aq).T @ aq).to(torch.float64)).abs().max().item()), 1e-5)

        a_gf, b_gf, h_gf = accumulate_gram_free_moe_scales(
            [(x_clean, x_quant, s_idx)], wd_c, wd_q,
            role="down", W_gate_clean=wg_c, W_up_clean=wu_c, W_gate_quant=wg_q, W_up_quant=wu_q,
        )
        self.assertTrue(torch.equal(h_gf, acc.hits))
        beta_gf, _, _, _ = compute_gram_free_scale_beta(a_gf, b_gf, scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0)
        beta_cg, _, _, _ = compute_cross_gram_scale_beta(
            wd_c, wd_q, acc.H_dn, acc.C_dn, scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0
        )
        self.assertLess(float((beta_gf - beta_cg).abs().max().item()), 1e-5)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_dual_stream_replay_multistream_int8_aux_and_zero_drift_identity(self) -> None:
        import torch

        model = _build_synthetic_2layer_hc_moe_model()
        layers_mod = model.model.layers
        cal_docs = [torch.randint(0, 32, (1, 6), dtype=torch.long) for _ in range(2)]

        tgts = discover_sequential_layer_targets(layers_mod[0], "model.layers.0", sign_seed_mode="pipeline")
        rel_all = [t.rel_name for t in (*tgts.stage0_linears, *tgts.stage1_linears)]
        self.assertNotIn("linear_attn.out_proj", rel_all)
        self.assertFalse(any("hyper_connection" in r for r in rel_all))
        self.assertIn("self_attn.q_proj", [t.rel_name for t in tgts.stage0_linears])
        self.assertIn("self_attn.o_proj", [t.rel_name for t in tgts.stage1_linears])
        self.assertIsNotNone(tgts.moe_spec)

        orig_l0_q = layers_mod[0].self_attn.q_proj.weight.detach().clone()
        seen_shapes: list[tuple[int, ...]] = []
        dense_c_norms: list[float] = []

        def _check_zero(lid: int, ctx: Any, nc: list[Any], nq: list[Any]) -> None:
            for hc, hq in zip(nc, nq):
                seen_shapes.append(tuple(hc.shape))
                self.assertEqual(float((hc - hq).abs().max().item()), 0.0)
            t_l = discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx)
            c_in = capture_stage_linear_inputs(t_l.stage0_linears, lambda: ctx.run_clean_pass())
            q_in = capture_stage_linear_inputs(t_l.stage0_linears, lambda: ctx.run_student_pass())
            acc_d = DenseDualGramAccumulator(64)
            for xc, xq in zip(c_in["self_attn.qkv"], q_in["self_attn.qkv"]):
                acc_d.update(xc, xq)
            dense_c_norms.append(float(acc_d.C_raw.abs().max().item()))
            if t_l.moe_spec is not None:
                m_c = capture_moe_routing_pass(t_l.moe_spec, lambda: ctx.run_clean_pass())
                m_q = capture_moe_routing_pass(t_l.moe_spec, lambda: ctx.run_student_pass())
                self.assertEqual((len(m_c), len(m_q)), (len(cal_docs), len(cal_docs)))

        stats_id = replay_dual_stream_with_weights(
            model=model, layers_mod=layers_mod, layer_pfx="model.layers", cal_docs=cal_docs,
            device=torch.device("cpu"), student_weights_by_layer={}, apply_int8_aux_in_student=False,
            on_layer_done=_check_zero,
        )
        self.assertEqual(len(stats_id), 2)
        self.assertTrue(all(sh == (1, 4, 6, 64) for sh in seen_shapes))
        self.assertEqual(dense_c_norms, [0.0, 0.0])
        self.assertTrue(torch.equal(layers_mod[0].self_attn.q_proj.weight, orig_l0_q))

        orig_out_proj = layers_mod[0].linear_attn.out_proj.weight.detach().clone()
        orig_gu = layers_mod[0].mlp.experts.gate_up_proj.detach().clone()
        rt_out = roundtrip_int8_gs64_tensor(orig_out_proj)
        self.assertGreater(float((rt_out - orig_out_proj).abs().max().item()), 0.0)

        snaps = swap_layer_weights_inplace(
            layers_mod[0],
            {"model.layers.0.self_attn.q_proj": orig_l0_q * 0.9, "model.layers.0.mlp.experts.gate_proj": orig_gu[:, :32, :] * 0.95},
            layer_pfx="model.layers.0",
        )
        self.assertFalse(torch.equal(layers_mod[0].self_attn.q_proj.weight, orig_l0_q))
        self.assertFalse(torch.equal(layers_mod[0].mlp.experts.gate_up_proj, orig_gu))
        restore_layer_weights_inplace(layers_mod[0], snaps)
        self.assertTrue(torch.equal(layers_mod[0].self_attn.q_proj.weight, orig_l0_q))
        self.assertTrue(torch.equal(layers_mod[0].mlp.experts.gate_up_proj, orig_gu))

        x_pair = [(torch.randn(10, 64), torch.randn(10, 64)) for _ in range(2)]
        a_l, b_l, n_l = accumulate_gram_free_linear_scales(x_pair, orig_l0_q, orig_l0_q * 0.9)
        self.assertEqual(n_l, 20)
        acc_l = DenseDualGramAccumulator(64)
        for xc, xq in x_pair:
            acc_l.update(xc, xq)
        b_gf_l, _, _, _ = compute_gram_free_scale_beta(a_l, b_l, scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0)
        b_cg_l, _, _, _ = compute_cross_gram_scale_beta(
            orig_l0_q, orig_l0_q * 0.9, acc_l.H_raw, acc_l.C_raw, scale_shrink_n0=0.0, clip_min=0.1, clip_max=5.0
        )
        self.assertLess(float((b_gf_l - b_cg_l).abs().max().item()), 1e-5)

        stats_int8 = replay_dual_stream_with_weights(
            model=model, layers_mod=layers_mod, layer_pfx="model.layers", cal_docs=cal_docs,
            device=torch.device("cpu"), student_weights_by_layer={}, apply_int8_aux_in_student=True,
        )
        self.assertIn("linear_attn.out_proj.weight", stats_int8[0]["swapped_params"])
        self.assertIn("hyper_connection_mixer.input_mix_weight_down.weight", stats_int8[0]["swapped_params"])
        self.assertTrue(torch.equal(layers_mod[0].linear_attn.out_proj.weight, orig_out_proj))

    @unittest.skipUnless(HAS_TORCH and HAS_ST, "requires torch and safetensors")
    def test_write_healed_shard_atomic_uniform_and_ragged_flat_hardlink_safe(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            s3, s4, s8 = d / "src_r3.safetensors", d / "src_r4.safetensors", d / "src_r8.safetensors"
            _make_uniform_moe_shard(s3, rate_x2=3, e_dim=3, fill_byte=0x11, encoder_tag="180aba4c4653")
            _make_uniform_moe_shard(s4, rate_x2=4, e_dim=3, fill_byte=0x22, encoder_tag="180aba4c4653")
            _make_uniform_moe_shard(s8, rate_x2=8, cb_id=2, e_dim=3, fill_byte=0x33, encoder_tag="180aba4c4653")

            ragged = d / "ragged_L000.safetensors"
            pack_per_expert_moe_shard({3: s3, 4: s4, 8: s8}, {"gate": [3, 4, 8], "up": [3, 4, 8], "down": [4, 4, 4]}, ragged)

            g_pfx = "model.layers.0.mlp.experts.gate_proj"
            u_pfx = "model.layers.0.mlp.experts.up_proj"
            d_pfx = "model.layers.0.mlp.experts.down_proj"

            for label, src_shard, frozen_keys in (
                ("uniform", s4, [f"{g_pfx}.trellis", f"{u_pfx}.trellis", f"{d_pfx}.trellis", f"{g_pfx}.signs", f"{d_pfx}.signs"]),
                (
                    "ragged_flat", ragged,
                    [
                        f"{g_pfx}.trellis_flat", f"{u_pfx}.trellis_flat", f"{d_pfx}.trellis",
                        f"{g_pfx}.signs", f"{d_pfx}.signs", f"{g_pfx}.expert_bpw_x2",
                        f"{g_pfx}.expert_codebook_id", f"{u_pfx}.expert_bpw_x2", f"{u_pfx}.expert_codebook_id",
                    ],
                ),
            ):
                with self.subTest(label=label):
                    decoded_before = decode_shard_weights_for_heal(src_shard)
                    orig_shas = {k: _tensor_bytes_sha256(src_shard, k) for k in frozen_keys}

                    live_path = d / f"live_{label}.safetensors"
                    hardlink_guard = d / f"guard_{label}.safetensors"
                    live_path.write_bytes(src_shard.read_bytes())
                    os.link(live_path, hardlink_guard)
                    orig_ino = live_path.stat().st_ino
                    orig_guard_bytes = hardlink_guard.read_bytes()

                    new_gate_scales = decoded_before.scales[g_pfx] * 1.25
                    new_down_scales = decoded_before.scales[d_pfx] * 0.85

                    with self.assertRaises(ValueError):
                        write_healed_shard_atomic(
                            live_path, live_path, scale_updates={g_pfx: new_gate_scales},
                            heal_meta={"encoder_tag": "forged_tag"},
                        )

                    verified = write_healed_shard_atomic(
                        live_path, live_path,
                        scale_updates={g_pfx: new_gate_scales, f"{d_pfx}.scales": new_down_scales},
                        heal_meta={HEAL_META_MODE: "heal_scales_only", HEAL_META_SIG: f"sig-{label}"},
                    )
                    self.assertTrue(verified["ok"] and verified["aligned_16kb"])
                    self.assertNotEqual(live_path.stat().st_ino, orig_ino)
                    self.assertEqual(hardlink_guard.read_bytes(), orig_guard_bytes)

                    v_disk = verify_utq_safetensors(live_path, strict_utq=True, strict_align=True)
                    meta = v_disk["metadata"]
                    self.assertEqual(meta["encoder_tag"], "180aba4c4653")
                    self.assertEqual(meta[HEAL_META_MODE], "heal_scales_only")
                    self.assertEqual(meta[HEAL_META_SIG], f"sig-{label}")
                    self.assertEqual(meta[HEAL_META_SOURCE_TAG], "180aba4c4653")

                    for fk in frozen_keys:
                        self.assertEqual(_tensor_bytes_sha256(live_path, fk), orig_shas[fk], f"{fk} bytes changed!")

                    decoded_after = decode_shard_weights_for_heal(live_path)
                    self.assertTrue(torch.allclose(decoded_after.scales[g_pfx], new_gate_scales))
                    self.assertTrue(torch.allclose(decoded_after.weights[g_pfx], decoded_before.weights[g_pfx] * 1.25, atol=1e-5))
                    self.assertTrue(torch.allclose(decoded_after.weights[d_pfx], decoded_before.weights[d_pfx] * 0.85, atol=1e-5))
                    self.assertTrue(torch.equal(decoded_after.weights[u_pfx], decoded_before.weights[u_pfx]))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_solve_device_and_fused_subblock_passes(self) -> None:
        import torch
        from torch import nn
        from utq.sequential.dual_stream import run_dual_stream_layers, run_ordered_layer_subblocks

        torch.manual_seed(91)
        w, wq, xa = torch.randn(4, 8), torch.randn(4, 8), torch.randn(6, 8, dtype=torch.float64)
        h, c = xa.T @ xa / 6.0, 0.05 * (xa.T @ xa / 6.0)
        self.assertTrue(torch.equal(compute_qep_target(w, h, c, alpha=0.5)[0], compute_qep_target(w, h, c, alpha=0.5, solve_device="cpu")[0]))
        self.assertTrue(torch.equal(compute_cross_gram_scale_beta(w, wq, h, c)[0], compute_cross_gram_scale_beta(w, wq, h, c, solve_device="cpu")[0]))
        calls, cap, emb, wm = [0], {}, nn.Embedding(16, 8), nn.Module()

        class _Lay(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn, self.mlp = nn.Module(), nn.Module()
                self.self_attn.q_proj, self.mlp.gate = nn.Linear(8, 8, bias=False), nn.Linear(8, 2, bias=False)
                self.mlp.shared_expert = nn.Module()
                self.mlp.shared_expert.gate_proj, self.mlp.shared_expert.down_proj = nn.Linear(8, 4, bias=False), nn.Linear(4, 8, bias=False)
                self.mlp.experts = nn.ModuleList([nn.ModuleDict({k: nn.Linear(8 if k != "down_proj" else 4, 4 if k != "down_proj" else 8, bias=False) for k in ("gate_proj", "up_proj", "down_proj")}) for _ in range(2)])

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                calls[0] += 1
                x = hidden_states + self.self_attn.q_proj(hidden_states)
                return x + self.mlp.shared_expert.down_proj(torch.relu(self.mlp.shared_expert.gate_proj(x))) + 0.0 * self.mlp.gate(x).sum()

        wm.layers = nn.ModuleList([_Lay()])
        wm.forward = lambda input_ids, use_cache=False: wm.layers[0](emb(input_ids))

        def _on(ctx: Any) -> dict[str, Any]:
            r = run_ordered_layer_subblocks(
                ctx, discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx), top_k=1, apply_int8_aux_in_student=False,
                on_attn_in=lambda _c, _q: {"self_attn.q_proj": ctx.layer_mod.self_attn.q_proj.weight.detach() * 0.5},
                on_mlp_in=lambda ci, qi, cm, qm: (cap.update({"ci": ci, "qi": qi, "cm": cm, "qm": qm}) or {"mlp.shared_expert.gate_proj": ctx.layer_mod.mlp.shared_expert.gate_proj.weight.detach() * 0.5}),
                on_mlp_out=lambda co, qo, cm, qm: (cap.update({"co": co, "qo": qo}) or {}))
            cap["ce"], cap["qe"] = ctx.docs[0].clean_hidden_cpu.clone(), ctx.docs[0].quant_hidden_cpu.clone()
            return r

        run_dual_stream_layers(model=wm, layers_mod=wm.layers, layer_pfx="layers", cal_docs=[torch.tensor([[1, 2, 3]])], device=torch.device("cpu"), on_layer=_on, max_stream_lid=0)
        self.assertEqual((calls[0], cap["cm"][0].top_k_idx.shape[-1]), (6, 1))
        self.assertTrue(all(k in cap for k in ("ci", "qi", "co", "qo", "cm", "qm")) and not torch.equal(cap["ce"], cap["qe"]) and not torch.equal(cap["ci"]["mlp.shared_expert.gate_up"][0], cap["qi"]["mlp.shared_expert.gate_up"][0]))


if __name__ == "__main__":
    unittest.main()
