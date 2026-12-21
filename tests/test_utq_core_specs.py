# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq._core` model specs, discovery, geometry, hub, and shared contracts."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core import discovery as core_disc  # noqa: E402
from utq._core import geometry as core_geom  # noqa: E402
from utq._core import hub as core_hub  # noqa: E402
from utq._core import model_specs as core_specs  # noqa: E402
from utq.adapters.hf_generic import HfGenericAdapter  # noqa: E402
from utq.allocate import analyze_checkpoint_geometry  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    detect_moe_activation,
    write_aligned_safetensors_streaming,
)


class TestCoreModelSpecs(unittest.TestCase):
    def test_canonical_moe_activation_and_legacy_conflict_guard(self) -> None:
        # 1. Canonical MoE activation fixtures resolve cleanly to utq_v1.h ActMode values.
        self.assertEqual(detect_moe_activation(hf_config={"swiglu_limit": 7.0}), (1, 7.0, 0.0))
        self.assertEqual(detect_moe_activation(hf_config={"model_type": "gpt_oss"}), (2, 7.0, 0.0))
        self.assertEqual(detect_moe_activation(hf_config={"situ_beta": 1.5, "situ_linear_beta": 0.25}), (3, 1.5, 0.25))
        self.assertEqual(
            detect_moe_activation(utq_cfg={"act_mode": 3, "swiglu_limit": 1.5}),
            (3, 1.5, 0.0),
        )
        # 2. Read-only compat for non-conflicting legacy `moe_act_mode` / `moe_swiglu_limit` / `moe_linear_beta`
        self.assertEqual(
            detect_moe_activation(utq_cfg={"moe_act_mode": 3, "moe_swiglu_limit": 1.5, "moe_linear_beta": 0.2}),
            (3, 1.5, 0.2),
        )
        self.assertEqual(
            detect_moe_activation(utq_cfg={"act_mode": 1, "moe_act_mode": "swiglu_clamped", "swiglu_limit": 7.0}),
            (1, 7.0, 0.0),
        )
        # 3. Fail closed on conflict between canonical `act_mode` and legacy `moe_act_mode` (or limit/beta)
        with self.assertRaises(ValueError):
            detect_moe_activation(utq_cfg={"act_mode": 1, "moe_act_mode": 2})
        with self.assertRaises(ValueError):
            detect_moe_activation(utq_cfg={"act_mode": 1, "swiglu_limit": 7.0, "moe_swiglu_limit": 5.0})
        with self.assertRaises(ValueError):
            detect_moe_activation(utq_cfg={"act_mode": 3, "linear_beta": 0.1, "moe_linear_beta": 0.5})
        # 4. Reject boolean or out-of-range act_mode
        with self.assertRaises(ValueError):
            detect_moe_activation(utq_cfg={"act_mode": True})
        with self.assertRaises(ValueError):
            detect_moe_activation(utq_cfg={"act_mode": 9})
        # 5. Clamped SwiGLU (swiglu_limit > 0 without gpt_oss) -> mode 1
        self.assertEqual(
            detect_moe_activation(hf_config={"model_type": "deepseek_v4", "swiglu_limit": 7.0}),
            (1, 7.0, 0.0),
        )

    def test_canonical_visual_keys_and_unified_tied_embeddings(self) -> None:
        # Canonical 9-pattern visual key detection includes `vision.` and `aligner.` by default
        for vis in (
            "visual.blocks.0.attn.qkv.weight",
            "model.visual.patch_embed.weight",
            "backbone.visual.proj.weight",
            "vision.encoder.layers.0.weight",
            "aligner.mlp.0.weight",
            "vision_tower.blocks.0.weight",
            "model.vision_tower.proj.weight",
            "vision_model.embeddings.weight",
            "model.vision_model.layers.0.weight",
        ):
            self.assertTrue(core_specs.is_visual_key(vis), f"Expected visual key: {vis}")
        for txt in (
            "model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.mlp.experts.down_proj",
            "lm_head.weight",
        ):
            self.assertFalse(core_specs.is_visual_key(txt), f"Unexpected visual key: {txt}")

        # Unified tied-embedding rule (top-level, nested text_config, omitted default, explicit false, head present)
        with tempfile.TemporaryDirectory() as td:
            d_omit = pathlib.Path(td) / "omit"
            d_omit.mkdir()
            (d_omit / "config.json").write_text(json.dumps({"model_type": "demo"}), encoding="utf-8")
            tie, has_cfg = core_specs.read_config_tie_word_embeddings(d_omit)
            self.assertIsNone(tie)
            self.assertTrue(has_cfg)
            self.assertTrue(
                core_specs.resolve_tied_word_embeddings(
                    config_tie=tie, has_config=has_cfg, has_separate_lm_head=False
                )
            )
            self.assertFalse(
                core_specs.resolve_tied_word_embeddings(
                    config_tie=tie, has_config=has_cfg, has_separate_lm_head=True
                )
            )

            d_nested_false = pathlib.Path(td) / "nested_false"
            d_nested_false.mkdir()
            (d_nested_false / "config.json").write_text(
                json.dumps({"text_config": {"tie_word_embeddings": False}}), encoding="utf-8"
            )
            tie_f, has_f = core_specs.read_config_tie_word_embeddings(d_nested_false)
            self.assertFalse(tie_f)
            self.assertTrue(has_f)
            self.assertFalse(
                core_specs.resolve_tied_word_embeddings(
                    config_tie=tie_f, has_config=has_f, has_separate_lm_head=False
                )
            )

            # Malformed earlier config.json falls through to the next candidate config file
            d_bad = pathlib.Path(td) / "bad_json"
            d_bad.mkdir()
            (d_bad / "config.json").write_text("{not valid json", encoding="utf-8")
            self.assertEqual(core_specs.read_config_tie_word_embeddings((d_bad, d_nested_false)), (False, True))
            self.assertEqual(core_specs.read_config_tie_word_embeddings(d_bad), (None, True))

    def test_vllm_packed_modules_mapping_defaults_and_triplets(self) -> None:
        # Custom packed_modules_mapping overrides DEFAULT_FUSED_SUFFIX_MAP and skips `_`-prefixed leaves
        tensors = {
            "model.layers.0.self_attn.q_proj": {"kind": "dense"},
            "model.layers.0.self_attn.k_proj": {"kind": "dense"},
            "model.layers.0.self_attn.v_proj": {"kind": "dense"},
            "model.layers.0.mlp.gate_proj": {"kind": "dense"},
            "model.layers.0.mlp.up_proj": {"kind": "dense"},
            "lm_head": {"kind": "dense"},
        }
        # Default vLLM fused mapping resolves qkv_proj -> [q_proj, k_proj, v_proj]
        resolved = core_specs.resolve_linear_specs("layers.0.self_attn.qkv_proj", tensors)
        assert resolved is not None
        self.assertEqual([p for p, _ in resolved], [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
        ])
        # Caller mapping overrides default order and skips `_dummy`
        overridden = core_specs.resolve_linear_specs(
            "layers.0.mlp.gate_up_proj",
            tensors,
            packed_modules_mapping={"gate_up_proj": ("up_proj", "_skip", "gate_proj")},
        )
        assert overridden is not None
        self.assertEqual(
            [p for p, _ in overridden],
            ["model.layers.0.mlp.up_proj", "model.layers.0.mlp.gate_proj"],
        )
        # `head` alias resolves to `lm_head`
        head_res = core_specs.resolve_linear_specs("head", tensors)
        assert head_res is not None
        self.assertEqual(head_res[0][0], "lm_head")

        # Partial fused quantization fails closed
        partial = {"model.layers.0.mlp.gate_proj": {"kind": "dense"}}
        with self.assertRaises(ValueError):
            core_specs.resolve_linear_specs("layers.0.mlp.gate_up_proj", partial)

        # MoE triplet grouping validates complete triplets and rejects incomplete/duplicate ones
        moe_good = {
            "model.layers.3.mlp.experts.gate_proj": {"kind": "moe"},
            "model.layers.3.mlp.experts.up_proj": {"kind": "moe"},
            "model.layers.3.mlp.experts.down_proj": {"kind": "moe"},
        }
        trips = core_specs.group_moe_triplets(moe_good)
        self.assertEqual(len(trips), 1)
        self.assertEqual((trips[0].layer, trips[0].gate, trips[0].up, trips[0].down), (
            3,
            "model.layers.3.mlp.experts.gate_proj",
            "model.layers.3.mlp.experts.up_proj",
            "model.layers.3.mlp.experts.down_proj",
        ))
        with self.assertRaises(ValueError):
            core_specs.group_moe_triplets({
                "model.layers.3.mlp.experts.gate_proj": {"kind": "moe"},
                "model.layers.3.mlp.experts.down_proj": {"kind": "moe"},
            })


class TestCoreDiscoveryAndGeometry(unittest.TestCase):
    def test_su_group_tags_frozen(self) -> None:
        headers = {
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "model.layers.0.self_attn.k_proj.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "model.layers.0.self_attn.v_proj.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [128, 128], 128 * 128 * 2),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [256, 128], 256 * 128 * 2),
            "model.layers.0.mlp.up_proj.weight": ("BF16", [256, 128], 256 * 128 * 2),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [128, 256], 128 * 256 * 2),
        }
        _, by_layer, _ = core_disc.discover_targets(headers, scope="auto")
        su_by_short = {t.short_name: t.su_group for t in by_layer[0]}
        self.assertEqual(su_by_short["self_attn.q_proj"], "L0_qkv")
        self.assertEqual(su_by_short["self_attn.k_proj"], "L0_qkv")
        self.assertEqual(su_by_short["self_attn.v_proj"], "L0_qkv")
        self.assertEqual(su_by_short["self_attn.o_proj"], "L0_o")
        self.assertEqual(su_by_short["mlp.gate_proj"], "L0_gu")
        self.assertEqual(su_by_short["mlp.up_proj"], "L0_gu")
        self.assertEqual(su_by_short["mlp.down_proj"], "L0_dn")

    def test_fail_closed_on_odd_stacked_dims_and_gapped_incomplete_experts(self) -> None:
        # 1. Odd stacked gate_up_proj dim [2, 513, 128] MUST fail closed!
        odd_headers = {
            "model.layers.0.mlp.experts.gate_up_proj": ("BF16", [2, 513, 128], 2 * 513 * 128 * 2),
            "model.layers.0.mlp.experts.down_proj": ("BF16", [2, 128, 256], 2 * 128 * 256 * 2),
        }
        with self.assertRaises(ValueError):
            core_disc.discover_targets(odd_headers, scope="auto")
        with self.assertRaises(ValueError):
            analyze_checkpoint_geometry(odd_headers, "odd_stacked_demo", scope="auto")

        # 2. Gapped expert IDs `{0, 2}` MUST fail closed!
        gapped_headers = {
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.mlp.experts.0.up_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.mlp.experts.0.down_proj.weight": ("BF16", [128, 64], 128 * 64 * 2),
            "model.layers.0.mlp.experts.2.gate_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.mlp.experts.2.up_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.mlp.experts.2.down_proj.weight": ("BF16", [128, 64], 128 * 64 * 2),
        }
        with self.assertRaises(ValueError):
            core_disc.discover_targets(gapped_headers, scope="auto")
        with self.assertRaises(ValueError):
            analyze_checkpoint_geometry(gapped_headers, "gapped_demo", scope="auto")

        # 3. Contiguous IDs `{0, 1}` with expert 1 missing `up_proj` MUST fail closed in BOTH planner & adapter!
        incomplete_headers = {
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.mlp.experts.0.up_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.mlp.experts.0.down_proj.weight": ("BF16", [128, 64], 128 * 64 * 2),
            "model.layers.0.mlp.experts.1.gate_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.mlp.experts.1.down_proj.weight": ("BF16", [128, 64], 128 * 64 * 2),
        }
        with self.assertRaises(ValueError):
            core_disc.discover_targets(incomplete_headers, scope="auto")
        with self.assertRaises(ValueError):
            analyze_checkpoint_geometry(incomplete_headers, "incomplete_demo", scope="auto")

        # Also verify HfGenericAdapter rejects incomplete triplets identically on disk!
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            specs = [
                TensorWriteSpec(k, dt, sh, b"\x00" * nb)
                for k, (dt, sh, nb) in incomplete_headers.items()
            ]
            write_aligned_safetensors_streaming(d / "model.safetensors", specs)
            ad = HfGenericAdapter(d, scope="experts")
            with self.assertRaises(ValueError):
                list(ad.iter_quant_targets(0))

    def test_geometry_and_local_hub_resolver(self) -> None:
        self.assertEqual(core_geom.bpw_to_bpw_x2("3.5"), 7)
        self.assertEqual(core_geom.dense_orig_dims([4, 16, 32], [100, 128]), (100, 128))
        self.assertEqual(core_geom.moe_orig_dims([8, 4, 16, 32]), (8, 128, 128))
        self.assertEqual(core_geom.tp_slices(128, 256, tp_size=2, tp_rank=1, axis="col"), (64, 64))
        self.assertEqual(core_geom.tp_slices(128, 256, tp_size=2, tp_rank=1, axis="row"), (128, 128))
        with self.assertRaises(ValueError):
            core_geom.tp_slices(128, 192, tp_size=2, tp_rank=0, axis="row")  # 96 not multiple of 128

        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self.assertTrue(core_hub.is_local_checkpoint_dir(d))
            self.assertEqual(core_hub.resolve_repo_or_dir(d), d)


if __name__ == "__main__":
    unittest.main()
