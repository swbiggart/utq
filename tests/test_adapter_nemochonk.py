# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.adapters.nemochonk` (auto-detection, MXFP4 dequant, Nano-95B & Flash-422B schemas)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from typing import Any

UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

try:
    import torch  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    HAS_TORCH_ST = True
except ImportError:
    torch = None
    save_file = None
    HAS_TORCH_ST = False


NANO_95B_PARAMS: dict[str, Any] = {
    "dim": 3072,
    "n_layers": 72,
    "head_dim": 256,
    "hidden_dim": 12288,
    "n_heads": 16,
    "n_kv_heads": 1,
    "norm_eps": 1e-5,
    "vocab_size": 262144,
    "max_position_embeddings": 1048576,
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "num_householder": 3,
        "decay": {"activation": "softplus", "lower_bound": None},
    },
    "residual": {
        "wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}
    },
    "dsa": {
        "topk": 2048,
        "n_heads": 4,
        "head_dim": 128,
        "norm_eps": 1e-6,
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    },
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "router_bias_space": "score",
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}

FLASH_422B_PARAMS: dict[str, Any] = {
    "dim": 5632,
    "n_layers": 92,
    "head_dim": 256,
    "hidden_dim": 22528,
    "n_heads": 32,
    "n_kv_heads": 1,
    "norm_eps": 1e-5,
    "vocab_size": 262144,
    "max_position_embeddings": 1048576,
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "hybrid_layer_pattern": (
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
    ),
    "gdp": {
        "n_qk_heads": 40,
        "n_v_heads": 40,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "num_householder": 3,
        "decay": {"activation": "softplus", "lower_bound": -20.0},
    },
    "residual": {
        "wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}
    },
    "dsa": {
        "topk": 2048,
        "n_heads": 8,
        "head_dim": 128,
        "norm_eps": 1e-6,
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    },
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 7168,
        "num_shared_experts": 1,
        "expert_latent_dim": 1536,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "router_bias_space": "logit",
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}


def _make_tiny_nemochonk_checkpoint(
    root: pathlib.Path,
    *,
    num_experts: int = 4,
    dim: int = 128,
    latent: int = 64,
    inter: int = 128,
    dense_inter: int = 256,
    mxfp4_dense_ffn: bool = False,
) -> dict[str, Any]:
    """Build a synthetic 2-shard NemoChonk checkpoint with pattern `M-M*EM` (6 sublayers)."""
    assert torch is not None and save_file is not None
    # Pattern:
    # sub 0: M (GDP) + sub 1: - (dense FFN)
    # sub 2: M (GDP, no FFN)
    # sub 3: * (DSA) + sub 4: E (shortcut MoE -> lives under layers.3.*)
    # sub 5: M (GDP, no FFN)
    params = {
        "dim": dim,
        "n_layers": 6,
        "head_dim": 64,
        "hidden_dim": dense_inter,
        "n_heads": 2,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 256,
        "max_position_embeddings": 1024,
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": "M-M*EM",
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"activation": "softplus", "lower_bound": None},
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        "moe": {
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "routed_scale": 2.0,
            "expert_hidden_dim": inter,
            "num_shared_experts": 1,
            "expert_latent_dim": latent,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "router_bias_space": "score",
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    (root / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(2026)
    shard1: dict[str, Any] = {}
    shard2: dict[str, Any] = {}
    raw_experts: dict[str, tuple[Any, Any]] = {}

    # GDP sublayers 0, 2, 5
    for sub in (0, 2, 5):
        tgt = shard1 if sub < 3 else shard2
        tgt[f"layers.{sub}.attention.wq.weight"] = torch.randn((64, dim), generator=g, dtype=torch.bfloat16)
        tgt[f"layers.{sub}.attention.wk.weight"] = torch.randn((192, dim), generator=g, dtype=torch.bfloat16)
        tgt[f"layers.{sub}.attention.wv.weight"] = torch.randn((192, dim), generator=g, dtype=torch.bfloat16)
        tgt[f"layers.{sub}.attention.wo_gate.weight"] = torch.randn((64, dim), generator=g, dtype=torch.bfloat16)
        tgt[f"layers.{sub}.attention.wo.weight"] = torch.randn((dim, 64), generator=g, dtype=torch.bfloat16)
        # Small non-quantized params
        tgt[f"layers.{sub}.attention.w_decay.weight"] = torch.randn((2, dim), generator=g, dtype=torch.bfloat16)
        tgt[f"layers.{sub}.attention.w_beta.weight"] = torch.randn((6, dim), generator=g, dtype=torch.bfloat16)

    # Dense FFN sublayer 1 (optionally MXFP4 to verify dense MXFP4 dequant path)
    if mxfp4_dense_ffn:
        w1_p = torch.randint(0, 256, (dense_inter, dim // 2), generator=g, dtype=torch.uint8)
        w1_s = torch.randint(120, 132, (dense_inter, dim // 32), generator=g, dtype=torch.uint8)
        w2_p = torch.randint(0, 256, (dim, dense_inter // 2), generator=g, dtype=torch.uint8)
        w2_s = torch.randint(120, 132, (dim, dense_inter // 32), generator=g, dtype=torch.uint8)
        shard1["layers.1.ffn.ffn.w1.weight"] = w1_p
        shard1["layers.1.ffn.ffn.w1.weight_scale"] = w1_s
        shard1["layers.1.ffn.ffn.w2.weight"] = w2_p
        shard1["layers.1.ffn.ffn.w2.weight_scale"] = w2_s
        raw_experts["dense_w1"] = (w1_p, w1_s)
    else:
        shard1["layers.1.ffn.ffn.w1.weight"] = torch.randn((dense_inter, dim), generator=g, dtype=torch.bfloat16)
        shard1["layers.1.ffn.ffn.w1.qscale_weight"] = torch.ones((dense_inter, dim // 32), dtype=torch.float32)
        shard1["layers.1.ffn.ffn.w2.weight"] = torch.randn((dim, dense_inter), generator=g, dtype=torch.bfloat16)
        shard1["layers.1.ffn.ffn.w2.qscale_weight"] = torch.ones((dim, dense_inter // 32), dtype=torch.float32)

    # DSA + shortcut MoE sublayer 3
    shard2["layers.3.attention.wq.weight"] = torch.randn((128, dim), generator=g, dtype=torch.bfloat16)
    shard2["layers.3.attention.wq.qscale_weight"] = torch.ones((128, dim // 32), dtype=torch.float32)
    shard2["layers.3.attention.wk.weight"] = torch.randn((64, dim), generator=g, dtype=torch.bfloat16)
    shard2["layers.3.attention.wv.weight"] = torch.randn((64, dim), generator=g, dtype=torch.bfloat16)
    shard2["layers.3.attention.wo.weight"] = torch.randn((dim, 128), generator=g, dtype=torch.bfloat16)
    shard2["layers.3.shared_experts.w1.weight"] = torch.randn((inter, dim), generator=g, dtype=torch.bfloat16)
    shard2["layers.3.shared_experts.w2.weight"] = torch.randn((dim, inter), generator=g, dtype=torch.bfloat16)
    shard2["layers.3.gate.weight"] = torch.randn((num_experts, dim), generator=g, dtype=torch.bfloat16)

    for e in range(num_experts):
        w1p = torch.randint(0, 256, (inter, latent // 2), generator=g, dtype=torch.uint8)
        w1s = torch.randint(120, 134, (inter, latent // 32), generator=g, dtype=torch.uint8)
        w2p = torch.randint(0, 256, (latent, inter // 2), generator=g, dtype=torch.uint8)
        w2s = torch.randint(120, 134, (latent, inter // 32), generator=g, dtype=torch.uint8)
        shard2[f"layers.3.experts.{e}.w1.weight"] = w1p
        shard2[f"layers.3.experts.{e}.w1.weight_scale"] = w1s
        shard2[f"layers.3.experts.{e}.w2.weight"] = w2p
        shard2[f"layers.3.experts.{e}.w2.weight_scale"] = w2s
        raw_experts[f"w1.{e}"] = (w1p, w1s)
        raw_experts[f"w2.{e}"] = (w2p, w2s)

    # Decoy MTP and vision layers that MUST NOT be discovered as backbone layers
    shard2["mtp_layers.0.experts.0.w1.weight"] = torch.randint(0, 256, (inter, latent // 2), generator=g, dtype=torch.uint8)
    shard2["mtp_layers.0.experts.0.w1.weight_scale"] = torch.randint(120, 134, (inter, latent // 32), generator=g, dtype=torch.uint8)
    shard2["vision_encoder.transformer.layers.0.attention.wq.weight"] = torch.randn((64, 64), generator=g, dtype=torch.bfloat16)

    sh1_name = "consolidated-00001-of-00002.safetensors"
    sh2_name = "consolidated-00002-of-00002.safetensors"
    save_file(shard1, str(root / sh1_name))
    save_file(shard2, str(root / sh2_name))

    weight_map = {k: sh1_name for k in shard1}
    weight_map.update({k: sh2_name for k in shard2})
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return raw_experts


class TestNemoChonkSchemaParsing(unittest.TestCase):
    def test_parse_nano_95b_schema(self) -> None:
        from utq.adapters.nemochonk import parse_nemochonk_params

        cfg = parse_nemochonk_params(NANO_95B_PARAMS)
        self.assertEqual(cfg.dim, 3072)
        self.assertEqual(cfg.n_layers, 72)
        self.assertEqual(len(cfg.blocks), 40)
        self.assertEqual(cfg.num_gdp, 32)
        self.assertEqual(cfg.num_dsa, 8)
        self.assertEqual(cfg.num_moe, 28)
        self.assertEqual(cfg.num_dense_ffn, 4)
        self.assertEqual(cfg.num_experts, 512)
        self.assertEqual(cfg.num_experts_per_tok, 10)
        self.assertEqual(cfg.expert_hidden_dim, 4096)
        self.assertEqual(cfg.expert_latent_dim, 768)
        self.assertFalse(cfg.router_bias_on_logits)
        self.assertEqual(cfg.blocks[0].ffn, "dense")
        self.assertEqual(cfg.blocks[0].ffn_sub, 1)
        self.assertEqual(cfg.blocks[2].ffn, "none")
        self.assertEqual(cfg.blocks[3].mixer, "dsa")
        self.assertEqual(cfg.blocks[3].ffn, "moe")
        self.assertEqual(cfg.blocks[3].ffn_sub, 5)
        self.assertEqual(len(cfg.moe_sublayers()), 28)
        self.assertEqual(cfg.dense_ffn_sublayers(), [1, 3, 69, 71])

    def test_parse_flash_422b_schema(self) -> None:
        from utq.adapters.nemochonk import parse_nemochonk_params

        cfg = parse_nemochonk_params(FLASH_422B_PARAMS)
        self.assertEqual(cfg.dim, 5632)
        self.assertEqual(cfg.n_layers, 92)
        self.assertEqual(len(cfg.blocks), 52)
        self.assertEqual(cfg.num_gdp, 40)
        self.assertEqual(cfg.num_dsa, 12)
        self.assertEqual(cfg.num_moe, 36)
        self.assertEqual(cfg.num_dense_ffn, 4)
        self.assertEqual(cfg.vocab_size, 262144)
        self.assertEqual(cfg.num_experts, 512)
        self.assertEqual(cfg.num_experts_per_tok, 10)
        self.assertEqual(cfg.expert_hidden_dim, 7168)
        self.assertEqual(cfg.expert_latent_dim, 1536)
        self.assertEqual(cfg.expert_hidden_dim % 128, 0)
        self.assertEqual(cfg.expert_latent_dim % 128, 0)
        self.assertEqual(cfg.gdp_decay_lower_bound, -20.0)
        self.assertTrue(cfg.router_bias_on_logits)
        self.assertAlmostEqual(cfg.ix_weight_scale, 0.03125, places=6)
        self.assertEqual(len(cfg.moe_sublayers()), 36)
        self.assertEqual(len(cfg.dense_ffn_sublayers()), 4)

    def test_invalid_pattern_rejected(self) -> None:
        from utq.adapters.nemochonk import parse_nemochonk_params

        bad = dict(NANO_95B_PARAMS, hybrid_layer_pattern="M-M")
        with self.assertRaises(ValueError):
            parse_nemochonk_params(bad)
        bad_sym = dict(NANO_95B_PARAMS, n_layers=3, hybrid_layer_pattern="M?M")
        with self.assertRaises(ValueError):
            parse_nemochonk_params(bad_sym)


@unittest.skipUnless(HAS_TORCH_ST, "PyTorch + safetensors not installed")
class TestNemoChonkAdapter(unittest.TestCase):
    def test_auto_detection_and_hf_isolation(self) -> None:
        from utq.adapters import HfGenericAdapter, NemoChonkAdapter, get_adapter, is_nemochonk_model_dir

        with tempfile.TemporaryDirectory() as td:
            nc_dir = pathlib.Path(td) / "nc"
            nc_dir.mkdir()
            _make_tiny_nemochonk_checkpoint(nc_dir)
            self.assertTrue(is_nemochonk_model_dir(nc_dir))

            ad_auto = get_adapter("auto", nc_dir, scope="experts")
            self.assertIsInstance(ad_auto, NemoChonkAdapter)
            ad_explicit = get_adapter("nemochonk", nc_dir, scope="experts")
            self.assertIsInstance(ad_explicit, NemoChonkAdapter)

            # Standard HF checkpoint must still route to HfGenericAdapter
            hf_dir = pathlib.Path(td) / "hf"
            hf_dir.mkdir()
            (hf_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 1}), encoding="utf-8")
            assert torch is not None and save_file is not None
            save_file(
                {"model.layers.0.self_attn.q_proj.weight": torch.randn((32, 32), dtype=torch.bfloat16)},
                str(hf_dir / "model.safetensors"),
            )
            self.assertFalse(is_nemochonk_model_dir(hf_dir))
            ad_hf = get_adapter("auto", hf_dir, scope="dense")
            self.assertIsInstance(ad_hf, HfGenericAdapter)

    def test_layer_discovery_mxfp4_dequant_and_utq_prefixes(self) -> None:
        from utq._core.model_specs import is_replaced_by_utq
        from utq.adapters import get_adapter
        from utq.adapters.base import StreamingExpertWeight, dequantize_mxfp4_e2m1_e8m0

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            raw_experts = _make_tiny_nemochonk_checkpoint(root, num_experts=4, dim=128, latent=64, inter=128)

            ad_exp = get_adapter("auto", root, scope="experts")
            self.assertEqual(ad_exp.layer_indices(), [3])

            targets_l3 = list(ad_exp.iter_quant_targets(3))
            self.assertEqual([t.prefix for t in targets_l3], ["layers.3.experts.w1", "layers.3.experts.w2"])
            t_w1, t_w2 = targets_l3
            self.assertEqual(t_w1.hessian_key, "w1")
            self.assertEqual(t_w2.hessian_key, "w2")
            self.assertEqual(t_w1.sign_group, "L3_w1")
            self.assertEqual(t_w2.sign_group, "L3_w2")
            self.assertFalse(t_w1.shared_hessian)
            self.assertFalse(t_w2.shared_hessian)
            self.assertIsInstance(t_w1.weight, StreamingExpertWeight)
            self.assertIsInstance(t_w2.weight, StreamingExpertWeight)
            self.assertEqual(t_w1.weight.shape, (4, 128, 64))
            self.assertEqual(t_w2.weight.shape, (4, 64, 128))

            # Exact 0.0-error MXFP4 dequant comparison against dequantize_mxfp4_e2m1_e8m0
            w1_full = t_w1.weight.load_chunk(0, 4)
            w2_chunk = t_w2.weight.load_chunk(1, 3)
            for e in range(4):
                ref1 = dequantize_mxfp4_e2m1_e8m0(*raw_experts[f"w1.{e}"])
                self.assertEqual(float((w1_full[e] - ref1).abs().max().item()), 0.0)
            for idx_c, e in enumerate((1, 2)):
                ref2 = dequantize_mxfp4_e2m1_e8m0(*raw_experts[f"w2.{e}"])
                self.assertEqual(float((w2_chunk[idx_c] - ref2).abs().max().item()), 0.0)

            # Verify utq.v1 replacement contract (both weight and weight_scale superseded cleanly)
            q_prefixes = {t.prefix for t in targets_l3}
            for e in range(4):
                self.assertTrue(is_replaced_by_utq(f"layers.3.experts.{e}.w1.weight", q_prefixes))
                self.assertTrue(is_replaced_by_utq(f"layers.3.experts.{e}.w1.weight_scale", q_prefixes))
                self.assertTrue(is_replaced_by_utq(f"layers.3.experts.{e}.w2.weight", q_prefixes))
                self.assertTrue(is_replaced_by_utq(f"layers.3.experts.{e}.w2.weight_scale", q_prefixes))
            self.assertFalse(is_replaced_by_utq("mtp_layers.0.experts.0.w1.weight", q_prefixes))

    def test_scopes_dense_sign_groups_and_mxfp4_dense_dequant(self) -> None:
        from utq.adapters import get_adapter
        from utq.adapters.base import dequantize_mxfp4_e2m1_e8m0

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            raw = _make_tiny_nemochonk_checkpoint(root, num_experts=4, mxfp4_dense_ffn=True)

            # scope="all" discovers all 5 populated backbone sublayers (0, 1, 2, 3, 5) — never sublayer 4, MTP, or vision
            ad_all = get_adapter("nemochonk", root, scope="all")
            self.assertEqual(ad_all.layer_indices(), [0, 1, 2, 3, 5])

            # GDP layer 0 shares L0_gdp_in across wq/wk/wv/wo_gate and L0_gdp_out for wo
            l0_tgts = list(ad_all.iter_quant_targets(0))
            self.assertEqual(
                [t.prefix for t in l0_tgts],
                [
                    "layers.0.attention.wq",
                    "layers.0.attention.wk",
                    "layers.0.attention.wv",
                    "layers.0.attention.wo_gate",
                    "layers.0.attention.wo",
                ],
            )
            self.assertEqual({t.sign_group for t in l0_tgts[:4]}, {"L0_gdp_in"})
            self.assertEqual(l0_tgts[4].sign_group, "L0_gdp_out")
            self.assertTrue(all(t.shared_hessian for t in l0_tgts))

            # Dense FFN layer 1 MXFP4 dequant exact match
            l1_tgts = list(ad_all.iter_quant_targets(1))
            self.assertEqual([t.prefix for t in l1_tgts], ["layers.1.ffn.ffn.w1", "layers.1.ffn.ffn.w2"])
            ref_dense_w1 = dequantize_mxfp4_e2m1_e8m0(*raw["dense_w1"])
            self.assertEqual(float((l1_tgts[0].weight - ref_dense_w1).abs().max().item()), 0.0)

            # DSA + MoE layer 3 under scope="all" yields w1/w2 experts + DSA + shared_experts
            l3_all = list(ad_all.iter_quant_targets(3))
            self.assertEqual(
                [t.prefix for t in l3_all],
                [
                    "layers.3.experts.w1",
                    "layers.3.experts.w2",
                    "layers.3.attention.wq",
                    "layers.3.attention.wk",
                    "layers.3.attention.wv",
                    "layers.3.attention.wo",
                    "layers.3.shared_experts.w1",
                    "layers.3.shared_experts.w2",
                ],
            )
            self.assertEqual({t.sign_group for t in l3_all[2:5]}, {"L3_dsa_in"})
            self.assertEqual(l3_all[5].sign_group, "L3_dsa_out")

            # exclude_proj filtering
            ad_excl = get_adapter("nemochonk", root, scope="dense", exclude_proj=["attention.wo", "shared_experts.w2"])
            l3_dense = [t.prefix for t in ad_excl.iter_quant_targets(3)]
            self.assertNotIn("layers.3.attention.wo", l3_dense)
            self.assertNotIn("layers.3.shared_experts.w2", l3_dense)
            self.assertIn("layers.3.shared_experts.w1", l3_dense)

    def test_fail_closed_on_missing_scale_or_expert(self) -> None:
        from utq.adapters import NemoChonkAdapter

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _make_tiny_nemochonk_checkpoint(root, num_experts=4)
            # Remove one expert scale from index
            idx_p = root / "consolidated.safetensors.index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            del idx_obj["weight_map"]["layers.3.experts.2.w1.weight_scale"]
            idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")

            ad = NemoChonkAdapter(root, scope="experts")
            with self.assertRaises(KeyError):
                list(ad.iter_quant_targets(3))


if __name__ == "__main__":
    unittest.main()
