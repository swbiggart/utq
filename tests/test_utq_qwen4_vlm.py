# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Qwen4-35B-A3B, Gated DeltaNet, composite VLMs, and DeepSeek-V4.1 hardening."""
from __future__ import annotations

import array
import json
import pathlib
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

_UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if _UTQ_PY not in sys.path:
    sys.path.insert(0, _UTQ_PY)

from utq._core.discovery import discover_targets, validate_stacked_moe_geometry  # noqa: E402
from utq._core.model_specs import config_has_ple_layers, is_mtp_key, patch_qwen4_moe_config_dict  # noqa: E402
from utq._core.shard import copy_model_metadata_files, layer_weight_content_fingerprint  # noqa: E402
from utq.adapters.hf_generic import HfGenericAdapter  # noqa: E402
from utq.allocate.discovery import analyze_checkpoint_geometry  # noqa: E402
from utq.allocate.planner import plan_allocation_from_headers  # noqa: E402
from utq.embed_head.plan import validate_embed_head_plan  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)
from utq.vllm.resolve import (  # noqa: E402
    _canonical_weight_variants,
    _claim_utq_prefixes,
    _validate_moe_tp_alignment,
    _verify_passthrough_completeness_impl,
    resolve_utq_linear_specs,
    resolve_utq_moe_triplet,
)


def _make_qwen4_40l_headers() -> tuple[dict[str, tuple[str, list[int], int]], dict[str, object]]:
    """Build exact 40-layer Qwen4-35B-A3B header fixture (DeltaNet + QSA + 256E + 128 PLE + visual + MTP)."""
    hdrs: dict[str, tuple[str, list[int], int]] = {}
    hdrs["model.language_model.embed_tokens.weight"] = ("BF16", [248320, 2048], 248320 * 2048 * 2)
    hdrs["lm_head.weight"] = ("BF16", [248320, 2048], 248320 * 2048 * 2)
    hdrs["model.language_model.hyper_connection_mixer.hc_norm.weight"] = ("BF16", [2048], 2048 * 2)
    for lid in range(40):
        lp = f"model.language_model.layers.{lid}"
        hdrs[f"{lp}.mlp.experts.gate_up_proj"] = ("BF16", [256, 1024, 2048], 256 * 1024 * 2048 * 2)
        hdrs[f"{lp}.mlp.experts.down_proj"] = ("BF16", [256, 2048, 512], 256 * 2048 * 512 * 2)
        hdrs[f"{lp}.mlp.gate.weight"] = ("BF16", [256, 2048], 256 * 2048 * 2)
        hdrs[f"{lp}.mlp.shared_expert.gate_proj.weight"] = ("BF16", [512, 2048], 512 * 2048 * 2)
        hdrs[f"{lp}.mlp.shared_expert.up_proj.weight"] = ("BF16", [512, 2048], 512 * 2048 * 2)
        hdrs[f"{lp}.mlp.shared_expert.down_proj.weight"] = ("BF16", [2048, 512], 2048 * 512 * 2)
        hdrs[f"{lp}.mlp.shared_expert_gate.weight"] = ("BF16", [1, 2048], 2048 * 2)
        hdrs[f"{lp}.attn_hyper_connection.hc_norm.weight"] = ("BF16", [2048], 2048 * 2)
        hdrs[f"{lp}.mlp_hyper_connection.hc_norm.weight"] = ("BF16", [2048], 2048 * 2)
        if lid % 4 == 3:
            hdrs[f"{lp}.self_attn.q_proj.weight"] = ("BF16", [4096, 2048], 4096 * 2048 * 2)
            hdrs[f"{lp}.self_attn.k_proj.weight"] = ("BF16", [512, 2048], 512 * 2048 * 2)
            hdrs[f"{lp}.self_attn.v_proj.weight"] = ("BF16", [512, 2048], 512 * 2048 * 2)
            hdrs[f"{lp}.self_attn.o_proj.weight"] = ("BF16", [2048, 4096], 2048 * 4096 * 2)
            hdrs[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = ("BF16", [128, 2048], 128 * 2048 * 2)
        else:
            hdrs[f"{lp}.linear_attn.in_proj_qkv.weight"] = ("BF16", [8192, 2048], 8192 * 2048 * 2)
            hdrs[f"{lp}.linear_attn.in_proj_z.weight"] = ("BF16", [4096, 2048], 4096 * 2048 * 2)
            hdrs[f"{lp}.linear_attn.in_proj_a.weight"] = ("BF16", [32, 2048], 32 * 2048 * 2)
            hdrs[f"{lp}.linear_attn.in_proj_b.weight"] = ("BF16", [32, 2048], 32 * 2048 * 2)
            hdrs[f"{lp}.linear_attn.out_proj.weight"] = ("BF16", [2048, 4096], 2048 * 4096 * 2)
            hdrs[f"{lp}.linear_attn.A_log"] = ("BF16", [32], 32 * 2)
            hdrs[f"{lp}.linear_attn.dt_bias"] = ("BF16", [32], 32 * 2)
    # 128 PLE shards + 3 I64 hash buffers at 0-based layer 1 (ple_layer_ids=[2])
    ple_p = "model.language_model.layers.1.ple"
    for s_i in range(128):
        hdrs[f"{ple_p}.ple_embedding.ngram_embedding.shard_{s_i}.weight"] = ("BF16", [1250028, 128], 1250028 * 128 * 2)
    hdrs[f"{ple_p}.ple_embedding.layer_multipliers"] = ("I64", [3], 24)
    hdrs[f"{ple_p}.ple_embedding.ngram_heads_offsets"] = ("I64", [16], 128)
    hdrs[f"{ple_p}.ple_embedding.ngram_heads_vocab_sizes"] = ("I64", [16], 128)
    hdrs[f"{ple_p}.key_proj.weight"] = ("BF16", [2048, 2048], 2048 * 2048 * 2)
    hdrs[f"{ple_p}.value_proj.weight"] = ("BF16", [2048, 2048], 2048 * 2048 * 2)
    # Visual encoder + MTP draft head
    hdrs["model.visual.blocks.0.attn.qkv.weight"] = ("BF16", [3456, 1152], 3456 * 1152 * 2)
    hdrs["mtp.layers.0.mlp.experts.gate_up_proj"] = ("BF16", [256, 1024, 2048], 256 * 1024 * 2048 * 2)
    hdrs["mtp.layers.0.mlp.experts.down_proj"] = ("BF16", [256, 2048, 512], 256 * 2048 * 512 * 2)
    cfg: dict[str, object] = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "num_experts": 256,
            "hidden_size": 2048,
            "moe_intermediate_size": 512,
            "ple_layer_ids": [2],
            "tie_word_embeddings": False,
        },
        "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27},
    }
    return hdrs, cfg


def _write_dummy_utq_moe_layer_shard(
    out_path: pathlib.Path,
    layer_idx: int,
    *,
    layer_prefix: str = "model.language_model.layers",
    n_exp: int = 2,
    inter_dim: int = 128,
    hid_dim: int = 128,
    rate_x2: int = 6,
    scope: str = "experts",
) -> None:
    base = f"{layer_prefix}.{layer_idx}.mlp.experts"
    nwords = rate_x2 * 4
    n_gu_u32 = n_exp * (inter_dim // 32) * (hid_dim // 8) * nwords
    n_dn_u32 = n_exp * (hid_dim // 32) * (inter_dim // 8) * nwords
    specs = [
        TensorWriteSpec(f"{base}.gate_proj.trellis", "U32", [n_exp, inter_dim // 32, hid_dim // 8, nwords], b"\x00" * (n_gu_u32 * 4)),
        TensorWriteSpec(f"{base}.gate_proj.scales", "F32", [n_exp, inter_dim], array.array("f", [1.0] * (n_exp * inter_dim)).tobytes()),
        TensorWriteSpec(f"{base}.gate_proj.signs", "U32", [hid_dim // 32], b"\x00" * ((hid_dim // 32) * 4)),
        TensorWriteSpec(f"{base}.up_proj.trellis", "U32", [n_exp, inter_dim // 32, hid_dim // 8, nwords], b"\x00" * (n_gu_u32 * 4)),
        TensorWriteSpec(f"{base}.up_proj.scales", "F32", [n_exp, inter_dim], array.array("f", [1.0] * (n_exp * inter_dim)).tobytes()),
        TensorWriteSpec(f"{base}.down_proj.trellis", "U32", [n_exp, hid_dim // 32, inter_dim // 8, nwords], b"\x00" * (n_dn_u32 * 4)),
        TensorWriteSpec(f"{base}.down_proj.scales", "F32", [n_exp, hid_dim], array.array("f", [1.0] * (n_exp * hid_dim)).tobytes()),
        TensorWriteSpec(f"{base}.down_proj.signs", "U32", [inter_dim // 32], b"\x00" * ((inter_dim // 32) * 4)),
    ]
    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": str(UTQ_FORMAT_VERSION),
        "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "codebook_id": "0",
        "bpw_x2": str(rate_x2),
        "layer_idx": str(layer_idx),
        "scope": scope,
        "signs_alias_json": json.dumps({f"{base}.up_proj": f"{base}.gate_proj.signs"}),
        "kind_map_json": json.dumps(
            {f"{base}.gate_proj": "moe", f"{base}.up_proj": "moe", f"{base}.down_proj": "moe"}
        ),
    }
    write_aligned_safetensors_streaming(out_path, specs, metadata=meta)


class TestQwen4DiscoveryAndAccounting(unittest.TestCase):
    def test_convert_int8_passthrough_resident_budget(self) -> None:
        from utq.cli._convert_helpers import plan_convert_allocation

        headers, config = _make_qwen4_40l_headers()
        for lid in range(40):
            for block in ("attn", "mlp"):
                prefix = f"model.language_model.layers.{lid}.{block}_hyper_connection"
                headers[f"{prefix}.block_inject_weight.weight"] = ("BF16", [2048, 2048], 2 * 2048**2)
        headers["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = (
            "BF16", [1024, 8192], 2 * 1024 * 8192
        )
        headers["mtp.layers.0.linear_attn.out_proj.weight"] = ("BF16", [2048, 4096], 2 * 2048 * 4096)
        with tempfile.TemporaryDirectory() as td:
            model = pathlib.Path(td)
            (model / "config.json").write_text(json.dumps(config), encoding="utf-8")

            def plan(quant: str, **kwargs: object) -> dict:
                return plan_convert_allocation(model, target_bpw=3.0, passthrough_quant=quant, **kwargs)

            with mock.patch("utq.allocate.planner.read_checkpoint_tensor_headers", return_value=headers):
                baseline = plan("none", scope="experts")
                self.assertEqual(baseline, plan_allocation_from_headers(
                    headers, model.name, target_bpw=3.0, scope="experts", config=config
                ))
                packed = plan("int8_gs64", scope="experts")
                before = baseline["budget_breakdown_bytes"]
                after = packed["budget_breakdown_bytes"]
                saved = before["fixed_resident_bytes"] - after["fixed_resident_bytes"]
                elements = 30 * 2048 * 4096 + 80 * 2048**2 + 1024 * 8192
                self.assertEqual(saved, elements - 2 * (elements // 64))
                self.assertAlmostEqual(saved / 2**30, 0.54, places=2)
                self.assertEqual(before["offloaded_bytes"], after["offloaded_bytes"])
                # A projection consumed by the trellis encoder receives no passthrough credit.
                for scope, patterns in (("all", None), ("experts", [r"linear_attn\.out_proj"])):
                    opts = dict(scope=scope, offload_patterns=patterns)
                    a = plan("none", **opts)["budget_breakdown_bytes"]
                    b = plan("int8_gs64", **opts)["budget_breakdown_bytes"]
                    self.assertEqual(a["offloaded_bytes"], b["offloaded_bytes"])
                    self.assertEqual(a["fixed_resident_bytes"] - b["fixed_resident_bytes"],
                                     saved - 30 * 2048 * 4096 * 31 // 32)

    def test_qwen4_40l_header_accounting_auto_ple_offload_and_embed_refusal(self) -> None:
        hdrs, cfg = _make_qwen4_40l_headers()
        lp, by_layer, consumed = discover_targets(hdrs, scope="experts", config=cfg)
        self.assertEqual(lp, "model.language_model.layers")
        self.assertEqual(len(by_layer), 40)
        self.assertEqual(sum(len(v) for v in by_layer.values()), 120)
        self.assertEqual(len(consumed), 80)
        self.assertNotIn("mtp.layers.0.mlp.experts.gate_up_proj", consumed)

        # PLE N-gram shards auto-offload so a 24 GiB target fits cleanly!
        plan = plan_allocation_from_headers(hdrs, "Qwen4-35B-A3B", target_gib=32.0, kv_gib=2.0, config=cfg)
        bb = plan["budget_breakdown_bytes"]
        self.assertGreater(bb["offloaded_bytes"], 35 * (1024**3))
        self.assertLessEqual(bb["total_resident_bytes"], 32 * (1024**3))

        # Allowing --embed-bpw when PLE layers exist (planner + head_embed; loaders auto-materialize BF16)
        self.assertTrue(config_has_ple_layers(cfg))
        plan_emb = plan_allocation_from_headers(hdrs, "Qwen4-35B-A3B", target_bpw=3.0, embed_bpw=4.0, config=cfg)
        self.assertGreater(plan_emb["aux_quant_adjustments"]["embed"]["saved_bytes"], 0)
        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td)
            (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            write_aligned_safetensors_streaming(
                mdir / "model.safetensors",
                [TensorWriteSpec("model.language_model.embed_tokens.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2))],
            )
            emb_plan = validate_embed_head_plan(model_dir=mdir, embed_rate="4.0")
            self.assertEqual(emb_plan.embed_prefix, "model.language_model.embed_tokens")
            self.assertEqual(emb_plan.embed_rate_x2, 8)

    def test_ple_embed_auto_materialize_helpers_and_chunked_utq_embedding(self) -> None:
        from types import SimpleNamespace
        from utq.hf.loader import _hf_config_has_ple_layers
        from utq.vllm.config import _vllm_config_has_ple_layers
        from utq.vllm.resolve import _should_use_native_utq_embedding

        ple_obj = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[2]))
        ple_dict_obj = SimpleNamespace(to_dict=lambda: {"text_config": {"ple_layer_ids": [2]}})
        non_ple_obj = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=4))
        self.assertTrue(_hf_config_has_ple_layers(ple_obj, None))
        self.assertTrue(_hf_config_has_ple_layers(ple_dict_obj, None))
        self.assertFalse(_hf_config_has_ple_layers(non_ple_obj, None))
        self.assertTrue(_vllm_config_has_ple_layers(ple_obj, None))
        self.assertFalse(_vllm_config_has_ple_layers(non_ple_obj, None))
        with tempfile.TemporaryDirectory() as td:
            cdir = pathlib.Path(td)
            (cdir / "config.json").write_text(json.dumps({"text_config": {"ple_layer_ids": [2]}}), encoding="utf-8")
            self.assertTrue(_hf_config_has_ple_layers(None, cdir))
            self.assertTrue(_vllm_config_has_ple_layers(None, cdir))

        untied_info = {"kind": "embedding", "tied_weights": False}
        self.assertFalse(
            _should_use_native_utq_embedding(
                SimpleNamespace(_has_ple_layers=True, _cfg_tie_word_embeddings=False, _has_hf_config=True, tensors={}),
                untied_info,
            )
        )
        self.assertTrue(
            _should_use_native_utq_embedding(
                SimpleNamespace(_has_ple_layers=False, _cfg_tie_word_embeddings=False, _has_hf_config=True, tensors={}),
                untied_info,
            )
        )

        try:
            import torch
        except ImportError:
            return
        from utq.decode import dequantize_utq_tensor
        from utq.hf.embedding import UTQEmbedding

        torch.manual_seed(0)
        n_rt, n_cb, rate_x2 = 3, 16, 6  # [96, 128] padded -> [70, 128] orig
        tw = torch.randint(0, 2**31 - 1, (n_rt, n_cb, 4 * rate_x2), dtype=torch.int32)
        sr = torch.rand((n_rt * 32,), dtype=torch.float32) * 0.1 + 0.01
        su = torch.randint(0, 2**31 - 1, (n_cb // 4,), dtype=torch.int32)
        ref = dequantize_utq_tensor(tw, sr, su, cb_id=0, orig_shape=[70, 128], device="cpu", out_dtype=torch.bfloat16)
        emb = UTQEmbedding(tw, sr, su, cb_id=0, orig_shape=[70, 128], device="cpu", dtype=torch.bfloat16, materialize=True, chunk_tiles=1)
        self.assertTrue(emb.materialized)
        self.assertTrue(torch.equal(emb.weight, ref))

    def test_stacked_moe_geometry_validator_rejects_mismatched_shapes_and_config(self) -> None:
        self.assertEqual(validate_stacked_moe_geometry([4, 256, 128], [4, 128, 128]), (4, 128, 128))
        # Transposed down_proj [E, I, H] where H != I must fail closed!
        bad_hdrs = {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": ("BF16", [4, 256, 512], 4 * 256 * 512 * 2),
            "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", [4, 128, 512], 4 * 128 * 512 * 2),
        }
        with self.assertRaisesRegex(ValueError, "geometry mismatch"):
            discover_targets(bad_hdrs, scope="experts")
        with self.assertRaisesRegex(ValueError, "geometry mismatch"):
            analyze_checkpoint_geometry(bad_hdrs, "bad_qwen4", scope="experts")

        # Mismatched text_config num_experts must fail closed!
        good_hdrs = {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": ("BF16", [4, 256, 512], 4 * 256 * 512 * 2),
            "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", [4, 512, 128], 4 * 512 * 128 * 2),
        }
        wrong_cfg = {"text_config": {"num_experts": 8, "hidden_size": 512, "moe_intermediate_size": 128}}
        with self.assertRaisesRegex(ValueError, "num_experts"):
            discover_targets(good_hdrs, scope="experts", config=wrong_cfg)

        # HfGenericAdapter also rejects malformed stacked geometry on disk!
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            write_aligned_safetensors_streaming(
                d / "model.safetensors",
                [
                    TensorWriteSpec(k, dt, sh, b"\x00" * nb)
                    for k, (dt, sh, nb) in bad_hdrs.items()
                ],
            )
            ad = HfGenericAdapter(d, scope="experts")
            with self.assertRaisesRegex(ValueError, "geometry mismatch"):
                list(ad.iter_quant_targets(0))

    def test_missing_shard_fingerprint_fails_closed_and_overlay_copies_vlm_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "src"
            dst = pathlib.Path(td) / "dst"
            src.mkdir()
            dst.mkdir()
            (src / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.language_model.layers.0.mlp.experts.gate_up_proj": "missing.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                layer_weight_content_fingerprint(src, 0)

            (src / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            (src / "processor_config.json").write_text(
                json.dumps({"auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}}),
                encoding="utf-8",
            )
            (src / "tiktoken.model").write_text("dummy\n", encoding="utf-8")
            (src / "processing_qwen4.py").write_text("from .encoding_qwen4 import X\n", encoding="utf-8")
            (src / "encoding_qwen4.py").write_text("X = 1\n", encoding="utf-8")
            copied = copy_model_metadata_files(src, dst)
            for req in ("config.json", "processor_config.json", "tiktoken.model", "processing_qwen4.py", "encoding_qwen4.py"):
                self.assertIn(req, copied)
                self.assertTrue((dst / req).is_file())

    def test_patch_qwen4_moe_config_dict_patches_text_and_vision(self) -> None:
        raw = {
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 40},
            "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27},
        }
        patched = patch_qwen4_moe_config_dict(raw)
        self.assertEqual(patched["model_type"], "qwen4_exp")
        self.assertEqual(patched["text_config"]["model_type"], "qwen4_exp_text")
        self.assertEqual(patched["vision_config"]["model_type"], "qwen4_exp_vision")
        self.assertEqual(raw["model_type"], "qwen4_moe")


class TestQwen4FinalizeAndMultiShardPassthrough(unittest.TestCase):
    def test_multi_shard_passthrough_split_strict_align_and_missing_moe_tail_layer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td) / "base"
            out = pathlib.Path(td) / "out"
            base.mkdir()
            out.mkdir()
            (base / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4MoeForConditionalGeneration"],
                        "model_type": "qwen4_moe",
                        "text_config": {"num_hidden_layers": 2, "num_experts": 2, "hidden_size": 128, "moe_intermediate_size": 128},
                    }
                ),
                encoding="utf-8",
            )
            # Pure PLE shard 1 (4096 B) + mixed shard 2 with MoE experts, I64 buffers, visual weight
            s1 = base / "model-00001-of-00002.safetensors"
            s2 = base / "model-00002-of-00002.safetensors"
            ple_bytes = struct.pack("<2048H", *range(2048))
            i64_bytes = struct.pack("<3q", 101, 202, 303)
            write_aligned_safetensors_streaming(
                s1,
                [TensorWriteSpec("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", [16, 128], ple_bytes)],
            )
            s2_specs = [
                TensorWriteSpec("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "I64", [3], i64_bytes),
                TensorWriteSpec("model.visual.blocks.0.attn.qkv.weight", "BF16", [32, 32], b"\x00" * (32 * 32 * 2)),
                TensorWriteSpec("model.language_model.embed_tokens.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
            ]
            for lid in (0, 1):
                s2_specs.append(
                    TensorWriteSpec(f"model.language_model.layers.{lid}.mlp.experts.gate_up_proj", "BF16", [2, 256, 128], b"\x00" * (2 * 256 * 128 * 2))
                )
                s2_specs.append(
                    TensorWriteSpec(f"model.language_model.layers.{lid}.mlp.experts.down_proj", "BF16", [2, 128, 128], b"\x00" * (2 * 128 * 128 * 2))
                )
            write_aligned_safetensors_streaming(s2, s2_specs)
            wmap = {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": s1.name,
                **{sp.name: s2.name for sp in s2_specs},
            }
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

            # Missing tail layer 1 under scope='experts' MUST fail closed!
            _write_dummy_utq_moe_layer_shard(out / "model-utq-L000.safetensors", 0)
            with self.assertRaisesRegex(ValueError, "missing 1 layer"):
                finalize_utq_dir(out, complete_from=base)

            # Adding layer 1 succeeds and splits passthrough into >=2 aligned shards under max_passthrough_shard_bytes=5000!
            _write_dummy_utq_moe_layer_shard(out / "model-utq-L001.safetensors", 1)
            summ = finalize_utq_dir(out, complete_from=base, max_passthrough_shard_bytes=5000)
            self.assertGreaterEqual(summ["n_passthrough_shards"], 2)
            ver = verify_utq_dir(out, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["warnings"], [])
            out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["architectures"], ["Qwen4MoeForConditionalGeneration"])


class TestVllmQwen4AndDeepSeekV41Hardening(unittest.TestCase):
    def test_vllm_mtp_isolation_duplicate_claim_guard_and_tp_alignment(self) -> None:
        self.assertTrue(is_mtp_key("mtp.layers.0.mlp.experts"))
        self.assertTrue(is_mtp_key("language_model.model.mtp.layers.0.mlp"))
        self.assertFalse(is_mtp_key("model.language_model.layers.0.mlp.experts"))

        tensors = {
            "model.language_model.layers.0.mlp.experts.gate_proj": {"kind": "moe", "shard": "s0.safetensors", "shape": [256, 512, 2048]},
            "model.language_model.layers.0.mlp.experts.up_proj": {"kind": "moe", "shard": "s0.safetensors", "shape": [256, 512, 2048]},
            "model.language_model.layers.0.mlp.experts.down_proj": {"kind": "moe", "shard": "s0.safetensors", "shape": [256, 2048, 512]},
        }
        # Backbone resolves via vLLM's language_model.model.layers.0.mlp.experts
        self.assertIsNotNone(resolve_utq_moe_triplet("language_model.model.layers.0.mlp.experts", tensors))
        # MTP prefix NEVER matches backbone layer 0!
        self.assertIsNone(resolve_utq_moe_triplet("mtp.layers.0.mlp.experts", tensors))

        # Duplicate claim guard rejects a remapped draft head trying to claim backbone layer 0
        state = types.SimpleNamespace(claimed_utq_prefixes=set())
        _claim_utq_prefixes(state, "language_model.model.layers.0.mlp.experts", list(tensors.keys()))
        with self.assertRaisesRegex(ValueError, "duplicate module claim"):
            _claim_utq_prefixes(state, "model.layers.0.mlp.experts", list(tensors.keys()))

        # TP=1, 2, 4 pass for I=512; TP=8 (I_local=64 < 128) fails closed!
        for tp in (1, 2, 4):
            _validate_moe_tp_alignment(tensors, tp)
        with self.assertRaisesRegex(ValueError, "TP=8"):
            _validate_moe_tp_alignment(tensors, 8)

    def test_vllm_bidirectional_vlm_and_deepseek_v41_completeness(self) -> None:
        # 1. Qwen4 post-hf_to_vllm_mapper keys (language_model.model.*, visual.*, language_model.lm_head.*)
        qcfg = types.SimpleNamespace(
            packaging_mode="complete",
            tensors={},
            tie_word_embeddings=False,
            packed_modules_mapping=None,
            passthrough_tensors=[
                "model.language_model.layers.1.ple.key_proj.weight",
                "model.language_model.layers.1.ple.value_proj.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
                "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
                "model.visual.blocks.0.attn.qkv.weight",
                "lm_head.weight",
                "mtp.layers.0.mlp.gate.weight",
            ],
        )
        post_mapper_stream = [
            "language_model.model.layers.1.ple.key_proj.weight",
            "language_model.model.layers.1.ple.value_proj.weight",
            "language_model.model.layers.0.linear_attn.in_proj_qkv.weight",
            "language_model.model.layers.0.linear_attn.in_proj_z.weight",
            "language_model.model.layers.0.linear_attn.in_proj_a.weight",
            "language_model.model.layers.0.linear_attn.in_proj_b.weight",
            "language_model.model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "visual.blocks.0.attn.qkv.weight",
            "language_model.lm_head.weight",
        ]
        seen: set[str] = set()
        for k in post_mapper_stream:
            seen.update(_canonical_weight_variants(k))
        state = types.SimpleNamespace(
            seen_passthrough_keys=seen,
            materialized_embeddings=set(),
            native_embeddings=set(),
            unquantized_linear_prefixes={
                "language_model.model.layers.1.ple.kv_proj",
                "language_model.model.layers.0.linear_attn.in_proj_qkvz",
                "language_model.model.layers.0.linear_attn.in_proj_ba",
                "language_model.model.layers.3.self_attn.indexer.index_qk_proj",
                "visual.blocks.0.attn.qkv",
                "language_model.lm_head",
            },
        )
        _verify_passthrough_completeness_impl(qcfg, state)

        # Missing visual weight must fail closed when visual modules exist!
        seen_no_vis = {k for k in seen if "visual" not in k}
        state_no_vis = types.SimpleNamespace(**{**state.__dict__, "seen_passthrough_keys": seen_no_vis})
        with self.assertRaisesRegex(ValueError, "visual"):
            _verify_passthrough_completeness_impl(qcfg, state_no_vis)

        # 2. DeepSeek-V4.1 VL mapper bidirectional keys
        ds_seen: set[str] = set()
        for k in (
            "language_model.model.embed_tokens.weight",
            "language_model.lm_head.weight",
            "language_model.model.layers.0.ffn.gate.e_score_correction_bias",
            "language_model.model.layers.0.ffn.shared_experts.down_proj.weight",
        ):
            ds_seen.update(_canonical_weight_variants(k))
        ds_cfg = types.SimpleNamespace(
            packaging_mode="overlay",
            tensors={},
            tie_word_embeddings=False,
            packed_modules_mapping=None,
            passthrough_tensors=[
                "embed.weight",
                "head.weight",
                "layers.0.ffn.gate.bias",
                "layers.0.ffn.shared_experts.w2.weight",
            ],
        )
        ds_state = types.SimpleNamespace(
            seen_passthrough_keys=ds_seen,
            materialized_embeddings=set(),
            native_embeddings=set(),
            unquantized_linear_prefixes={"language_model.lm_head"},
        )
        _verify_passthrough_completeness_impl(ds_cfg, ds_state)

        # Resolve linear specs ignores MTP keys cleanly
        self.assertIsNone(
            resolve_utq_linear_specs(
                "mtp.layers.0.self_attn.q_proj",
                {"model.language_model.layers.0.self_attn.q_proj": {"kind": "dense"}},
            )
        )


class TestQwen4CalibrationAndHfHardening(unittest.TestCase):
    def test_stream_cpu_only_ple_pinning_and_hyper_connection_mixer_parity(self) -> None:
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("torch unavailable")

        from utq.calibrate.discovery import _discover_layer_moe_spec
        from utq.calibrate.hooks import register_wave_hessian_hooks
        from utq.calibrate.stream import _extract_cpu_only_suffixes, _move_module_respecting_cpu_only, stream_calibrate_layers

        class _TinyStackedExperts(nn.Module):
            def __init__(self, n_exp: int = 4, hid_dim: int = 16, inter_dim: int = 8) -> None:
                super().__init__()
                self.num_experts = n_exp
                self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * inter_dim, hid_dim) * 0.1)
                self.down_proj = nn.Parameter(torch.randn(n_exp, hid_dim, inter_dim) * 0.1)

            def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                out = torch.zeros_like(hidden_states)
                for e in range(self.num_experts):
                    tok_i, k_pos = torch.where(top_k_index == e)
                    if tok_i.numel() == 0:
                        continue
                    gu = F.linear(hidden_states[tok_i], self.gate_up_proj[e])
                    g, u = gu.chunk(2, dim=-1)
                    act = F.silu(g) * u
                    y = F.linear(act, self.down_proj[e]) * top_k_weights[tok_i, k_pos, None]
                    out.index_add_(0, tok_i, y)
                return out

        class _TinyPLE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ple_embedding = nn.Module()
                self.ple_embedding.ngram_embedding = nn.Embedding(32, 16)

        class _TinyLayer(nn.Module):
            def __init__(self, with_ple: bool = False) -> None:
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.gate = nn.Linear(16, 4, bias=False)
                self.mlp.experts = _TinyStackedExperts(n_exp=4, hid_dim=16, inter_dim=8)
                if with_ple:
                    self.ple = _TinyPLE()

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                x2d = hidden_states.reshape(-1, 16)
                logits = self.mlp.gate(x2d)
                w, idx = torch.topk(F.softmax(logits, dim=-1), k=2, dim=-1)
                return hidden_states + self.mlp.experts(x2d, idx, w).reshape_as(hidden_states)

        class _TinyQwen4(nn.Module):
            _no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]

            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                self.model.language_model.embed_tokens = nn.Embedding(32, 16)
                self.model.language_model.layers = nn.ModuleList([_TinyLayer(with_ple=False), _TinyLayer(with_ple=True)])
                self.model.language_model.hyper_connection_mixer = nn.LayerNorm(16)
                self.lm_head = nn.Linear(16, 32, bias=False)

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                h = self.model.language_model.embed_tokens(input_ids)
                for layer in self.model.language_model.layers:
                    h = layer(h)
                h = self.model.language_model.hyper_connection_mixer(h)
                return self.lm_head(h)

        torch.manual_seed(0)
        mdl = _TinyQwen4().eval()
        layers = mdl.model.language_model.layers
        spec0 = _discover_layer_moe_spec(layers[0], "model.language_model.layers.0")
        spec1 = _discover_layer_moe_spec(layers[1], "model.language_model.layers.1")
        assert spec0 is not None and spec1 is not None
        self.assertEqual((spec0.num_experts, spec0.hidden_dim, spec0.intermediate_dim), (4, 16, 8))

        # Verify CPU-only suffix skips moving ple.ple_embedding.ngram_embedding
        cpu_sufs = _extract_cpu_only_suffixes(mdl)
        self.assertEqual(cpu_sufs, ("ple.ple_embedding.ngram_embedding",))
        moved_mods: list[str] = []
        orig_to = nn.Module.to

        def _spy_to(self_m: nn.Module, *args: object, **kwargs: object) -> nn.Module:
            moved_mods.append(type(self_m).__name__)
            return orig_to(self_m, *args, **kwargs)

        with mock.patch.object(nn.Module, "to", _spy_to):
            _move_module_respecting_cpu_only(layers[1], "meta", cpu_sufs)
        self.assertEqual(layers[1].ple.ple_embedding.ngram_embedding.weight.device.type, "cpu")

        # Reconstruct fresh CPU model for streaming vs eager Hessian parity + hyper_connection_mixer lm_head capture
        mdl2 = _TinyQwen4().eval()
        layers2 = mdl2.model.language_model.layers
        specs = {
            0: _discover_layer_moe_spec(layers2[0], "model.language_model.layers.0"),
            1: _discover_layer_moe_spec(layers2[1], "model.language_model.layers.1"),
        }
        docs = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[5, 6, 7, 8]])]
        # Eager reference
        hooks, _, _, e_gu, e_dn, e_hits, _ = register_wave_hessian_hooks(
            layers_mod=layers2,
            layer_pfx="model.language_model.layers",
            wave=[0, 1],
            use_moe_on_layer={0: True, 1: True},
            moe_specs=specs,
            moe_act_mode=0,
            moe_swiglu_limit=0.0,
            moe_linear_beta=0.0,
        )
        with torch.no_grad():
            for d in docs:
                mdl2(input_ids=d, use_cache=False)
        for hk in hooks:
            hk.remove()

        # Streamed capture
        from utq.calibrate.hessians import LmHeadHessianAccumulator

        s_gu_all: dict[int, torch.Tensor] = {}
        s_dn_all: dict[int, torch.Tensor] = {}
        s_hits_all: dict[int, torch.Tensor] = {}
        lm_acc = LmHeadHessianAccumulator("lm_head")

        def _on_wave(wave: list[int], _hc: object, mgu: dict[int, torch.Tensor], mdn: dict[int, torch.Tensor], mh: dict[int, torch.Tensor], _wl: object) -> None:
            for lid in wave:
                s_gu_all[lid] = mgu[lid].clone()
                s_dn_all[lid] = mdn[lid].clone()
                s_hits_all[lid] = mh[lid].clone()

        stream_calibrate_layers(
            model=mdl2,
            layers_mod=layers2,
            layer_pfx="model.language_model.layers",
            capture_layer_ids=[0, 1],
            layers_per_wave=1,
            use_moe_on_layer={0: True, 1: True},
            moe_specs=specs,
            moe_act_mode=0,
            moe_swiglu_limit=0.0,
            moe_linear_beta=0.0,
            cal_docs=docs,
            device=torch.device("cpu"),
            lm_head_acc=lm_acc,
            lm_head_mod=mdl2.lm_head,
            on_wave_captured=_on_wave,
        )
        for lid in (0, 1):
            self.assertTrue(torch.allclose(s_hits_all[lid], e_hits[lid]))
            self.assertTrue(torch.allclose(s_gu_all[lid], e_gu[lid], atol=1e-6))
            self.assertTrue(torch.allclose(s_dn_all[lid], e_dn[lid], atol=1e-6))
        h_lm, n_tok, _ = lm_acc.finalize()
        self.assertEqual(n_tok, 8)
        self.assertEqual(tuple(h_lm.shape), (16, 16))

        # Stacked hook ABI fail-closed checks: float routing tensor & row mismatch (OOB sentinel IDs ignored safely)
        bad_hooks, _, _, _, _, bad_hits, _ = register_wave_hessian_hooks(
            layers_mod=layers2,
            layer_pfx="model.language_model.layers",
            wave=[0],
            use_moe_on_layer={0: True},
            moe_specs=specs,
            moe_act_mode=0,
            moe_swiglu_limit=0.0,
            moe_linear_beta=0.0,
        )
        try:
            with self.assertRaisesRegex(ValueError, "integer routing"):
                layers2[0].mlp.experts(torch.randn(4, 16), torch.randn(4, 2), torch.ones(4, 2))
            with self.assertRaisesRegex(ValueError, "row mismatch"):
                layers2[0].mlp.experts(torch.randn(4, 16), torch.zeros(3, 2, dtype=torch.long), torch.ones(3, 2))
            layers2[0].mlp.experts(torch.randn(4, 16), torch.full((4, 2), 9, dtype=torch.long), torch.ones(4, 2))
            self.assertEqual(float(bad_hits[0].sum().item()), 0.0)
        finally:
            for hk in bad_hooks:
                hk.remove()

    def test_hf_loader_rejects_gapped_sharded_ple_weights(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")

        from utq.hf.loader import _load_passthrough_weights

        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "s.safetensors"
            write_aligned_safetensors_streaming(
                sp,
                [
                    TensorWriteSpec("ple.ngram.shard_0.weight", "BF16", [4, 8], b"\x00" * (4 * 8 * 2)),
                    TensorWriteSpec("ple.ngram.shard_2.weight", "BF16", [4, 8], b"\x00" * (4 * 8 * 2)),
                ],
            )
            with self.assertRaisesRegex(ValueError, "non-contiguous"):
                _load_passthrough_weights(
                    torch.nn.Module(),
                    {},
                    {"ple.ngram": [(0, "ple.ngram.shard_0.weight", sp), (2, "ple.ngram.shard_2.weight", sp)]},
                    dev=torch.device("cpu"),
                    out_dtype=torch.bfloat16,
                    map_name=lambda k: k,
                    is_text_only_model=False,
                    has_overlay=False,
                )


if __name__ == "__main__":
    unittest.main()
