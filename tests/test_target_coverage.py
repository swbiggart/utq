# SPDX-License-Identifier: Apache-2.0
"""Source layout oracles independent of the target tables and capture enumerators."""
from __future__ import annotations

import json
import pathlib
import struct
import tempfile
import unittest
from types import SimpleNamespace

from utq.allocate.discovery import analyze_checkpoint_geometry, read_checkpoint_tensor_headers
from utq.calibrate.discovery import _iter_layer_non_moe_linear_groups

ROOT = "model.layers.0."
OUTPUTS = {"self_attn.o_proj": (1024, 1024), "mlp.down_proj": (1024, 4096)}
SPLIT = {
    **OUTPUTS, "self_attn.q_proj": (1024, 1024), "self_attn.k_proj": (1024, 1024),
    "self_attn.v_proj": (1024, 1024), "mlp.gate_proj": (4096, 1024), "mlp.up_proj": (4096, 1024),
}
FUSED = {**OUTPUTS, "self_attn.qkv_proj": (3072, 1024), "mlp.gate_up_proj": (8192, 1024)}
MLA = {
    "self_attn.q_a_proj": (256, 1024), "self_attn.q_b_proj": (1024, 256),
    "self_attn.kv_a_proj_with_mqa": (192, 1024), "self_attn.kv_b_proj": (512, 128),
    "self_attn.o_proj": (1024, 1024),
}
MIB = 1 << 20


def headers(rows, lid=0):
    return {f"model.layers.{lid}.{name}.weight": ("BF16", list(shape)) for name, shape in rows.items()}


def source(path, records):
    """Sparse test shard with real byte offsets."""
    offset, entries = 0, {}
    for key, (dtype, shape) in records.items():
        import math
        end = offset + math.prod(shape) * 2
        entries[key] = dict(shape=shape, dtype=dtype, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(entries).encode()
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(f.tell() + offset)


class Layouts(unittest.TestCase):
    def check(self, records, expected, size, **kwargs):
        geom = analyze_checkpoint_geometry(records, "fixture", **kwargs)
        actual = [p.prefix for group in geom.layer_projections.values() for p in group]
        self.assertCountEqual(actual, expected)
        self.assertEqual(geom.quantized_source_bytes, size)
        return geom

    def test_split_and_bias(self):
        records = headers(SPLIT)
        records[ROOT + "self_attn.o_proj.bias"] = ("BF16", [1024])
        expected = [ROOT + name for name in SPLIT]
        self.assertEqual(self.check(records, expected, 32 * MIB).fixed_resident_bytes, 2048)
        self.check(records, expected[1:], 30 * MIB, exclude_proj=["self_attn.o_proj"])

    def test_fused_and_mixed(self):
        for scope in ("auto", "dense", "all"):
            self.check(headers(FUSED), [ROOT + n for n in FUSED], 32 * MIB, scope=scope)
        mixed = {**headers(SPLIT), **headers({**FUSED, "self_attn.qkv_proj": (2048, 1024)}, 1)}
        expected = [ROOT + n for n in SPLIT] + ["model.layers.1." + n for n in FUSED]
        self.assertEqual(self.check(mixed, expected, 62 * MIB).fixed_resident_bytes, 0)
        self.check(headers(FUSED), [ROOT + n for n in OUTPUTS], 10 * MIB,
                   exclude_proj=["self_attn.qkv_proj", "mlp.gate_up_proj"])
        for name in ("self_attn.k_proj", "mlp.gate_proj"):
            with self.assertRaisesRegex(ValueError, "whole fused"):
                analyze_checkpoint_geometry(headers(FUSED), "fixture", exclude_proj=[name])

    def test_incomplete_enumerator(self):
        from unittest.mock import patch
        from utq._core.model_specs import DENSE_TARGET_SPECS

        partial = [row for row in DENSE_TARGET_SPECS if row[0] in OUTPUTS]
        with patch("utq._core.discovery.DENSE_TARGET_SPECS", partial):
            with self.assertRaisesRegex(ValueError, "gate_up_proj.*qkv_proj"):
                analyze_checkpoint_geometry(headers(FUSED), "fixture")

    def test_mla_baseline(self):
        sa = SimpleNamespace(**{name.split(".")[1]: object() for name in MLA})
        live = _iter_layer_non_moe_linear_groups(SimpleNamespace(self_attn=sa), ROOT[:-1])
        self.assertCountEqual([row[0] for row in live], [ROOT + n for n in MLA])
        from utq._core.discovery import discover_targets
        from utq.calibrate.discovery import _iter_layer_linear_groups

        rows = discover_targets(headers(MLA))[1][0]
        regular = _iter_layer_linear_groups(SimpleNamespace(self_attn=sa), ROOT[:-1])
        self.assertEqual([r[:3] for r in live], [r[:3] for r in regular])
        self.assertEqual([(r.prefix, r.hessian_key) for r in rows], [r[:2] for r in live])
        self.check(headers(MLA), [ROOT + n for n in MLA], 3670016)

    def test_qwen_controls(self):
        targets = {"linear_attn.in_proj_qkv": (384, 128), "linear_attn.in_proj_z": (128, 128),
                   "linear_attn.out_proj": (128, 128)}
        preserved = {"linear_attn.in_proj_a": (4, 128), "linear_attn.in_proj_b": (4, 128),
                     "mlp.shared_expert_gate": (1, 128), "mlp.gate": (4, 128), "input_layernorm": (1, 128)}
        self.check(headers({**targets, **preserved}), [ROOT + n for n in targets], 5 * 128 * 128 * 2)

    def test_experts(self):
        leaves = {"gate_proj": (256, 128), "up_proj": (256, 128), "down_proj": (128, 256)}
        shared = {"mlp.shared_expert." + k: v for k, v in leaves.items()}
        per = headers({f"mlp.experts.{i}.{k}": v for i in range(2) for k, v in leaves.items()})
        stacked = {ROOT + "mlp.experts.gate_up_proj": ("BF16", [2, 512, 128]),
                   ROOT + "mlp.experts.down_proj": ("BF16", [2, 128, 256])}
        experts = [ROOT + "mlp.experts." + k for k in leaves]
        for layout in (per, stacked):
            records = {**layout, **headers(shared)}
            for scope in ("auto", "experts"):
                self.check(records, experts, 393216, scope=scope)
            self.check(records, experts + [ROOT + n for n in shared], 589824, scope="all")

    def test_duplicate_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for name in ("a", "b"):
                source(root / f"{name}.safetensors", headers(OUTPUTS))
            from utq.adapters import SafetensorsIndex
            for reader in (read_checkpoint_tensor_headers, SafetensorsIndex):
                with self.assertRaisesRegex(ValueError, "Duplicate tensor"):
                    reader(root)
            source(root / "b.safetensors", headers(SPLIT, 1))
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {k: "b.safetensors" for k in headers(OUTPUTS)}
            }))
            for reader in (read_checkpoint_tensor_headers, SafetensorsIndex):
                with self.assertRaisesRegex(ValueError, "ownership"):
                    reader(root)

    def test_two_matrix_adapter(self):
        from test_adapter_nemochonk import HAS_TORCH_ST, _make_tiny_nemochonk_checkpoint
        from utq.adapters import get_adapter
        if not HAS_TORCH_ST:
            self.skipTest("requires torch and safetensors")
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _make_tiny_nemochonk_checkpoint(root, num_experts=4, dim=128, latent=64, inter=128)
            targets = list(get_adapter("auto", root, scope="experts").iter_quant_targets(3))
            self.assertEqual([(t.prefix, t.weight.shape) for t in targets],
                             [("layers.3.experts.w1", (4, 128, 64)), ("layers.3.experts.w2", (4, 64, 128))])

    def test_unknown_exclusions_and_selection(self):
        from utq._core.discovery import discover_targets
        records = {**headers(SPLIT), **headers({"mlp.unknown": (32, 128)}, 1)}
        with self.assertRaisesRegex(ValueError, "mlp.unknown"):
            discover_targets(records)
        self.assertEqual(list(discover_targets(records, layers=[0])[1]), [0])
        with self.assertRaisesRegex(ValueError, "Missing decoder layers"):
            discover_targets(headers(SPLIT), config={"num_hidden_layers": 2})
        for layers in ([2], [0, 0], []):
            with self.assertRaisesRegex(ValueError, "selected layers"):
                discover_targets(records, layers=layers)
        records["layers.0.mlp.down_proj.weight"] = ("BF16", [128, 256])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            discover_targets(records)
        moe = {ROOT + "mlp.experts.gate_up_proj": ("BF16", [2, 512, 128]),
               ROOT + "mlp.experts.down_proj": ("BF16", [2, 128, 256])}
        self.assertEqual(len(discover_targets({**moe, **headers({"other": (1, 2)})}, scope="experts")[1][0]), 3)

    def test_conflicts_and_orphans(self):
        for key, shape, error in [
            ("self_attn.qkv_proj.weight", [3072, 1024], "conflicting"),
            ("mlp.gate_up_proj.weight", [8192, 1024], "conflicting"),
            ("mlp.unknown.weight_scale_inv", [32, 32], "orphaned"),
            ("mlp.down_proj.weight", [128, 16], "companion"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                dtype = "BF16" if error == "conflicting" else "U8"
                analyze_checkpoint_geometry({**headers(SPLIT), ROOT + key: (dtype, shape)}, "bad")

    def test_direct_entry_points(self):
        from utq.calibrate.coverage import calibration_targets
        from utq.calibrate.data import CalibrationConfig
        from utq.pipeline.config import QuantizeConfig, _prepare_plan_and_scope

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            source(root / "model.safetensors", headers({**OUTPUTS, "mlp.other": (32, 128)}))
            with self.assertRaisesRegex(ValueError, "mlp.other"):
                calibration_targets(CalibrationConfig(model_dir=root, cal_path=None, out_dirs={}))
            with self.assertRaisesRegex(ValueError, "mlp.other"):
                _prepare_plan_and_scope(QuantizeConfig(root, root / "out", allow_no_hessian=True))
            self.assertFalse((root / "out").exists())

    def test_missing_forward_even_with_shared_group(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        from utq.calibrate.hooks import finalize_dense_wave_hessians, register_wave_hessian_hooks

        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        for name in ("q_proj", "k_proj"):
            layer.self_attn.add_module(name, torch.nn.Linear(16, 16))
        hooks, grams, counts, *_ = register_wave_hessian_hooks(
            layers_mod=[layer], layer_pfx="model.layers", wave=[0], use_moe_on_layer={0: False},
            moe_specs={}, moe_act_mode=0, moe_swiglu_limit=0, moe_linear_beta=0,
        )
        try:
            layer.self_attn.q_proj(torch.ones(2, 16))
            with self.assertRaisesRegex(ValueError, "k_proj"):
                finalize_dense_wave_hessians(grams, counts)
        finally:
            for hook in hooks:
                hook.remove()

    def test_unknown_banks_and_preserved_tables(self):
        from utq._core.discovery import discover_targets

        for key in ("mlp.moe_experts.gate_up_proj", "block_sparse_moe.w1", "feed_forward.experts.gate_up_proj"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key) as raised:
                discover_targets({**headers(SPLIT), ROOT + key: ("BF16", [4, 512, 128])})
            self.assertNotIn("plan", str(raised.exception))
        from utq._core.target_coverage import require_exact
        with self.assertRaisesRegex(ValueError, "Regenerate the plan"):
            require_exact(["a"], [], "plan layer 0")
        records = headers(SPLIT)
        for key in ("ple.table", "vision_tower.table", "mtp.bank", "mlp.router", "input_layernorm"):
            records[ROOT + key] = ("BF16", [4, 512, 128])
        self.assertEqual(len(discover_targets(records)[1][0]), len(SPLIT))

    def test_split_siblings_and_mla_conflicts(self):
        from utq._core.discovery import discover_targets

        for key in ("self_attn.k_proj", "mlp.up_proj"):
            records = headers(SPLIT)
            del records[ROOT + key + ".weight"]
            with self.assertRaisesRegex(ValueError, key):
                discover_targets(records)
            self.assertEqual(len(discover_targets(records, exclude_proj=[key])[1][0]), len(SPLIT) - 1)
        with self.assertRaisesRegex(ValueError, "conflicting.*q_proj.*q_a_proj"):
            discover_targets(headers({**MLA, "self_attn.q_proj": (1024, 1024)}))

    def test_excluded_dense_layer_preserved(self):
        from utq._core.discovery import discover_targets

        records = {**headers(SPLIT), "model.layers.1.mlp.experts.gate_up_proj": ("BF16", [2, 512, 128]),
                   "model.layers.1.mlp.experts.down_proj": ("BF16", [2, 128, 256])}
        _, rows, consumed = discover_targets(records, scope="auto", exclude_proj=list(SPLIT))
        self.assertEqual(list(rows), [1])
        self.assertFalse(consumed.intersection(headers(SPLIT)))
        with self.assertRaisesRegex(RuntimeError, "No selected projections"):
            discover_targets(headers({"input_layernorm": (128,)}), exclude_proj=list(SPLIT))

    def test_single_file_precedence_and_duplicate_header(self):
        from utq._core.target_coverage import read_source_index

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for name in ("model", "model.fp16", "consolidated"):
                source(root / (name + ".safetensors"), headers(SPLIT))
            for consolidated, name in ((False, "model"), (True, "consolidated")):
                owners, _ = read_source_index(root, consolidated=consolidated)
                self.assertEqual(set(owners.values()), {name + ".safetensors"})
            (root / "model.safetensors").unlink()
            self.assertEqual(set(read_source_index(root)[0].values()), {"consolidated.safetensors"})
            entry = b'"dup":{"shape":[1],"dtype":"F16","data_offsets":[0,2]}'
            raw = b"{" + entry + b"," + entry + b"}"
            (root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(2))
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key dup"):
                read_source_index(root)

    def test_ungated_mlp_and_gemma_preserved_controls(self):
        from utq._core.discovery import discover_targets

        ungated = {k: v for k, v in SPLIT.items() if k != "mlp.gate_proj"}
        two_layer = {f"model.layers.{i}.{k}.weight": ("BF16", list(sh))
                     for i in (0, 1) for k, sh in ungated.items()}
        _, rows, _ = discover_targets(two_layer)
        self.assertEqual({i: len(ts) for i, ts in rows.items()}, {0: len(ungated), 1: len(ungated)})

        mixed = dict(two_layer)
        mixed["model.layers.0.mlp.gate_proj.weight"] = ("BF16", [2048, 1024])
        with self.assertRaisesRegex(ValueError, "mlp.gate_proj"):
            discover_targets(mixed, layers=[1])

        missing_up = {f"model.layers.{i}.{k}.weight": ("BF16", list(sh))
                      for i in (0, 1) for k, sh in SPLIT.items() if k != "mlp.up_proj"}
        with self.assertRaisesRegex(ValueError, "mlp.up_proj"):
            discover_targets(missing_up)

        ungated_orphan_down = {k: v for k, v in two_layer.items() if k != "model.layers.1.mlp.up_proj.weight"}
        with self.assertRaisesRegex(ValueError, "mlp.up_proj"):
            discover_targets(ungated_orphan_down)
        _, ok_rows, _ = discover_targets(ungated_orphan_down, exclude_proj=("mlp.up_proj",))
        self.assertNotIn("model.layers.1.mlp.up_proj", {t.prefix for t in ok_rows[1]})

        gated_two_layer = {f"model.layers.{i}.{k}.weight": ("BF16", list(sh))
                           for i in (0, 1) for k, sh in SPLIT.items()}
        gated_orphan_down = {
            k: v for k, v in gated_two_layer.items()
            if k not in ("model.layers.1.mlp.gate_proj.weight", "model.layers.1.mlp.up_proj.weight")
        }
        with self.assertRaisesRegex(ValueError, "mlp.gate_proj"):
            discover_targets(gated_orphan_down)
        with self.assertRaisesRegex(ValueError, "mlp.gate_proj"):
            discover_targets(gated_orphan_down, exclude_proj=("mlp.gate_up_proj",))
        _, ok_gated, _ = discover_targets(gated_orphan_down, exclude_proj=("mlp.gate_proj", "mlp.up_proj"))
        self.assertIn("model.layers.1.mlp.down_proj", {t.prefix for t in ok_gated[1]})

        gemma_extra = {
            **headers(SPLIT),
            ROOT + "per_layer_input_gate.weight": ("BF16", [128, 64]),
            ROOT + "per_layer_projection.weight": ("BF16", [64, 128]),
            ROOT + "altup.correct_output_scale": ("BF16", [4]),
            ROOT + "laurel.linear_left.weight": ("BF16", [64, 128]),
            ROOT + "laurel.linear_right.weight": ("BF16", [128, 64]),
        }
        self.assertEqual(len(discover_targets(gemma_extra)[1][0]), len(SPLIT))

    def test_glm53_kda_mla_and_muse_glimmer_gated_attn(self):
        from utq._core.discovery import discover_targets
        from utq.sequential.config import resolve_sign_group_tag

        kda_ctrl = {
            "self_attn.b_proj": (64, 128), "self_attn.f_a_proj": (32, 128), "self_attn.f_b_proj": (128, 32),
            "self_attn.g_a_proj": (32, 128), "self_attn.g_b_proj": (128, 32),
            "self_attn.q_conv1d": (128, 1, 4), "self_attn.k_conv1d": (128, 1, 4), "self_attn.v_conv1d": (128, 1, 4),
        }
        glm_hdrs = {
            **headers({**SPLIT, **kda_ctrl}, lid=0),
            **headers({**MLA, "self_attn.indexer.wk": (64, 128), "self_attn.indexer.wq_b": (128, 64)}, lid=1),
            "model.layers.1.mlp.experts.gate_up_proj": ("BF16", [2, 256, 128]),
            "model.layers.1.mlp.experts.down_proj": ("BF16", [2, 128, 128]),
        }
        glm_hdrs = {k.replace("model.layers.", "model.language_model.layers."): v for k, v in glm_hdrs.items()}
        for scope, exp_l0 in (("auto", 7), ("dense", 7), ("all", 7)):
            _, rows, _ = discover_targets(glm_hdrs, scope=scope)
            self.assertEqual(len(rows[0]), exp_l0)
            self.assertIn(1, rows)
        _, exp_rows, _ = discover_targets(glm_hdrs, scope="experts")
        self.assertEqual(list(exp_rows), [1])

        muse_hdrs = headers({**SPLIT, "self_attn.gate_proj": (1024, 1024)})
        for scope in ("auto", "dense", "all"):
            _, rows, _ = discover_targets(muse_hdrs, scope=scope)
            by_short = {t.short_name: t for t in rows[0]}
            self.assertIn("self_attn.gate_proj", by_short)
            self.assertEqual(by_short["self_attn.gate_proj"].hessian_key, "self_attn.qkv")
            self.assertEqual(by_short["self_attn.gate_proj"].su_group, "L0_qkv")
        self.assertEqual(resolve_sign_group_tag("self_attn.gate_proj", "pipeline"), "qkv")
        self.assertEqual(resolve_sign_group_tag("self_attn.gate_proj", "calibrate"), "attn_in")

        try:
            import torch
        except ImportError:
            return
        from utq.calibrate.discovery import _iter_layer_linear_groups, is_protected_hybrid_module

        for leaf in ("b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj",
                     "q_conv1d", "k_conv1d", "v_conv1d", "indexer"):
            self.assertTrue(is_protected_hybrid_module(f"self_attn.{leaf}"))
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "b_proj", "f_a_proj", "f_b_proj",
                     "g_a_proj", "g_b_proj", "q_conv1d", "k_conv1d", "v_conv1d"):
            layer.self_attn.add_module(name, torch.nn.Linear(16, 16, bias=False))
        layer.self_attn.indexer = torch.nn.Module()
        layer.self_attn.indexer.add_module("wk", torch.nn.Linear(16, 16, bias=False))
        layer.mlp = torch.nn.Module()
        for name in ("gate_proj", "up_proj", "down_proj"):
            layer.mlp.add_module(name, torch.nn.Linear(16, 16, bias=False))
        groups = _iter_layer_linear_groups(layer, "model.language_model.layers.0")
        self.assertEqual(len(groups), 7)
        layer.self_attn.add_module("gate_proj", torch.nn.Linear(16, 16, bias=False))
        groups = _iter_layer_linear_groups(layer, "model.language_model.layers.0")
        self.assertEqual(len(groups), 8)
