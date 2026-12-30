# SPDX-License-Identifier: Apache-2.0
"""Selection evidence survives separate quantize and finalize invocations."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from test_adapter_nemochonk import HAS_TORCH_ST, _make_tiny_nemochonk_checkpoint
from test_target_coverage import ROOT
from test_utq_convert import _run_cli
from test_utq_hybrid_core import _FakeQRes
from utq.calibrate.data import CalibrationConfig
from utq.pack import inspect_utq_safetensors
from utq.pack.finalize_checks import _validate_completeness_and_plan
from utq.pipeline import runner
from utq.sequential.aux_embed import finalize_sequential_targets


@unittest.skipUnless(HAS_TORCH_ST, "requires torch and safetensors")
class FinalizeSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "model"
        self.base.mkdir()
        (self.base / "LICENSE").write_text("Apache-2.0\n")
        (self.base / "tokenizer.json").write_text("{}")
        self.out = self.root / "out"

    def dense(self, layers=1):
        import torch
        from safetensors.torch import save_file

        (self.base / "config.json").write_text(json.dumps({"num_hidden_layers": layers, "model_type": "llama"}))
        names = ["linear_attn.in_proj_qkv", "linear_attn.out_proj", "self_attn.o_proj"]
        save_file({f"model.layers.{i}.{n}.weight": torch.ones(128, 128)
                   for i in range(layers) for n in names}, self.base / "model.safetensors")

    def quantize(self, *flags):
        def encode(**kwargs):
            return _FakeQRes(list(kwargs["tgt"].weight.shape), kwargs["t_rx2"], kwargs["t_cid"]), None

        with patch.object(runner, "_resolve_quantize_backend", return_value=("metal", [0])), patch.object(
            runner, "ensure_libutq_metal_enc", return_value=(None, None)
        ), patch.object(runner, "UtqMetalEncoder") as encoder, patch.object(runner, "encode_pipeline_target", encode):
            encoder.return_value.__enter__.return_value.torch_device = "cpu"
            return _run_cli(["quantize", str(self.base), "-o", str(self.out), "-b", "4", "--no-finalize",
                             "--json", *flags])

    def finish(self, mode):
        rc, stdout, err = _run_cli(["finalize", str(self.out), "--base-dir", str(self.base), "--mode", mode, "--json"])
        self.assertEqual(rc, 0, err or stdout)
        return json.loads((self.out / "model.safetensors.index.json").read_text())["weight_map"]

    def test_exclude_standalone(self):
        self.dense()
        for mode in ("complete", "overlay"):
            self.out = self.root / mode
            rc, stdout, err = self.quantize("--exclude-proj", "self_attn.o_proj", "--allow-rtn-fallback")
            self.assertEqual(rc, 0, err or stdout)
            idx = self.finish(mode)
            self.assertIn(ROOT + "linear_attn.out_proj.trellis", idx)
            self.assertNotIn(ROOT + "self_attn.o_proj.trellis", idx)
            if mode == "complete":
                self.assertIn(ROOT + "self_attn.o_proj.weight", idx)

    def test_sequential_selection(self):
        import torch

        self.dense()
        cache = self.root / "cache"
        cache.mkdir()
        torch.save({"linear_attn.in_proj": torch.eye(128), "self_attn.o_proj": torch.eye(128)}, cache / "layer_000.pt")
        for excluded in ((), ("self_attn.o_proj",)):
            self.out = self.root / ("seq" + str(len(excluded)))
            flags = ["--exclude-proj", excluded[0]] if excluded else []
            rc, stdout, err = self.quantize("--mode", "sequential", "--hessian-dir", str(cache), *flags)
            self.assertEqual(rc, 0, err or stdout)
            meta = inspect_utq_safetensors(self.out / "model-utq-L000.safetensors")["metadata"]
            self.assertEqual(json.loads(meta["exclude_proj"]), sorted([*excluded, "linear_attn.out_proj"]))
            self.assertEqual(meta["quant_mode"], "sequential")
            if not excluded:
                self.assertIn(ROOT + "linear_attn.out_proj.weight", self.finish("complete"))
                continue
            cfg = CalibrationConfig(model_dir=self.base, out_dirs={"4": self.out}, exclude_proj=excluded)
            from utq.pack import finalize_utq_dir

            with patch("utq.sequential.aux_embed.finalize_utq_dir", wraps=finalize_utq_dir) as finalize:
                finalize_sequential_targets(cfg=cfg, apply_int8_aux_in_student=True, deterministic=False, eff_seed=7,
                                            layer_ids=[0], layer_results_by_target={"4": {0: {}}},
                                            copied_meta_map={"4": []}, plan_by_target={}, aux_by_target={},
                                            t_start=time.time())
            self.assertEqual(finalize.call_args.kwargs["expected_prefixes"], {0: [ROOT + "linear_attn.in_proj_qkv"]})

    def test_legacy_and_missing_projection(self):
        self.dense()
        meta = {"scope": "dense"}
        opts = dict(odir=self.out, base_src_dir=self.base, plan=None, expected_layers=None, allow_partial=False,
                    found_layer_ids={0}, inferred_meta=meta,
                    layer_manifest={"0": {"projection_bpw_x2": {ROOT + "linear_attn.in_proj_qkv": 8}}})
        _validate_completeness_and_plan(**opts)
        meta.update(exclude_proj="[]", quant_mode="sequential")
        with self.assertRaisesRegex(ValueError, "self_attn.o_proj"):
            _validate_completeness_and_plan(**opts)
        meta["exclude_proj"] = '["self_attn.o_proj"]'
        _validate_completeness_and_plan(**opts)
        self.dense(layers=2)
        with self.assertRaisesRegex(ValueError, r"finalized layers.*missing=\[1\]"):
            _validate_completeness_and_plan(**opts)

    def test_plan_and_shard_selection(self):
        from utq.pack.finalize_checks import _source_prefixes

        self.dense()
        plan = {"scope": "dense", "convert_params": {"exclude_proj": "self_attn.o_proj", "mode": "sequential"}}
        expected = {0: [ROOT + "linear_attn.in_proj_qkv"]}
        self.assertEqual(_source_prefixes(self.base, plan, {}, None, None), expected)
        meta = {"exclude_proj": '["linear_attn.out_proj","self_attn.o_proj"]', "quant_mode": "sequential"}
        self.assertEqual(_source_prefixes(self.base, plan, meta, None, None), expected)
        for field, wrong in (("exclude_proj", "[]"), ("quant_mode", "standard")):
            with self.assertRaisesRegex(ValueError, field):
                _source_prefixes(self.base, plan, {**meta, field: wrong}, None, None)

    def test_fully_excluded_layer_is_passthrough(self):
        import torch
        from safetensors.torch import save_file

        (self.base / "config.json").write_text('{"num_hidden_layers":2}')
        rows = {ROOT + "self_attn.o_proj.weight": torch.ones(128, 128),
                "model.layers.1.mlp.experts.gate_up_proj": torch.ones(2, 256, 128),
                "model.layers.1.mlp.experts.down_proj": torch.ones(2, 128, 128)}
        save_file(rows, self.base / "model.safetensors")
        rc, stdout, err = self.quantize("--scope", "auto", "--exclude-proj", "self_attn.o_proj",
                                        "--allow-rtn-fallback")
        self.assertEqual(rc, 0, err or stdout)
        self.assertFalse((self.out / "model-utq-L000.safetensors").exists())
        idx = self.finish("complete")
        self.assertIn(ROOT + "self_attn.o_proj.weight", idx)
        self.assertIn("model.layers.1.mlp.experts.gate_proj.trellis", idx)

    def test_nemochonk_single_file_and_unknown_projection(self):
        import torch
        from safetensors.torch import load_file, save_file

        _make_tiny_nemochonk_checkpoint(self.base)
        tensors = {}
        for path in self.base.glob("consolidated-*.safetensors"):
            tensors.update(load_file(path))
            path.unlink()
        (self.base / "consolidated.safetensors.index.json").unlink()
        single = self.base / "consolidated.safetensors"
        save_file(tensors, single)
        for mode in ("overlay", "complete"):
            self.out = self.root / mode
            if mode == "complete":
                (self.base / "config.json").write_text('{"model_type":"nemochonk"}')
            rc, stdout, err = self.quantize("--scope", "experts", "--allow-rtn-fallback")
            self.assertEqual(rc, 0, err or stdout)
            self.assertIn("layers.3.experts.w1.trellis", self.finish(mode))
        tensors["layers.0.attention.wzz.weight"] = torch.ones(64, 128)
        save_file(tensors, single)
        for scope in ("auto", "all", "dense"):
            self.out = self.root / scope
            rc, stdout, err = self.quantize("--scope", scope, "--allow-rtn-fallback")
            self.assertNotEqual(rc, 0)
            self.assertIn("layers.0.attention.wzz.weight", err or stdout)
            self.assertFalse(self.out.exists())

    def test_mix_allows_heterogeneous_selection_metadata(self):
        from utq.pack.finalize_checks import _enforce_shard_metadata_consistency, _validate_completeness_and_plan

        rec_mixed = [
            ("model-utq-L000.safetensors", {"scope": "auto", "exclude_proj": '["self_attn.o_proj"]',
                                            "quant_mode": "sequential"}, 0),
            ("model-utq-L001.safetensors", {"scope": "auto"}, 1),
        ]
        inferred = _enforce_shard_metadata_consistency(rec_mixed, is_mix=True)
        self.assertNotIn("exclude_proj", inferred)
        self.assertNotIn("quant_mode", inferred)
        with self.assertRaisesRegex(ValueError, "exclude_proj"):
            _enforce_shard_metadata_consistency(rec_mixed, is_mix=False)

        rec_hetero = [
            ("model-utq-L000.safetensors", {"scope": "auto", "quant_mode": "standard", "exclude_proj": "[]"}, 0),
            ("model-utq-L001.safetensors", {"scope": "auto", "quant_mode": "sequential",
                                            "exclude_proj": '["linear_attn.out_proj"]'}, 1),
        ]
        _enforce_shard_metadata_consistency(rec_hetero, is_mix=True)

        self.dense(layers=2)
        self.out.mkdir(exist_ok=True)
        (self.out / "utq_recipe.json").write_text("{}")
        _validate_completeness_and_plan(
            odir=self.out, base_src_dir=self.base, plan=None, expected_layers=[0, 1], allow_partial=False,
            found_layer_ids={0, 1}, inferred_meta={"scope": "auto", "quant_mode": "sequential",
                                                   "exclude_proj": '["self_attn.o_proj"]'},
            layer_manifest={"0": {"projection_bpw_x2": {}}, "1": {"projection_bpw_x2": {}}}, is_mix=True,
        )

    def test_legacy_missing_layer_rejected(self):
        import torch
        from safetensors.torch import save_file

        self.dense(layers=4)
        for scope in ("auto", "all", "dense"):
            for found in ({0, 2, 3}, {0, 1, 2}):
                opts = dict(odir=self.out, base_src_dir=self.base, plan=None, expected_layers=None,
                            allow_partial=False, found_layer_ids=found, inferred_meta={"scope": scope},
                            layer_manifest={str(i): {"projection_bpw_x2": {}} for i in found})
                with self.subTest(scope=scope, found=found), self.assertRaisesRegex(ValueError, "missing"):
                    _validate_completeness_and_plan(**opts)
        save_file({f"model.layers.{i}.mlp.experts.gate_up_proj": torch.ones(2, 256, 128) for i in range(4)},
                  self.base / "model.safetensors")
        for found in ({0, 1, 3}, {0, 1, 2}):
            with self.subTest(scope="moe_auto", found=found), self.assertRaisesRegex(ValueError, "missing"):
                _validate_completeness_and_plan(
                    odir=self.out, base_src_dir=self.base, plan=None, expected_layers=None,
                    allow_partial=False, found_layer_ids=found, inferred_meta={"scope": "auto"},
                    layer_manifest={str(i): {"projection_bpw_x2": {}} for i in found},
                )
        _validate_completeness_and_plan(
            odir=self.out, base_src_dir=self.base, plan=None, expected_layers=None,
            allow_partial=True, found_layer_ids={0, 1, 2}, inferred_meta={"scope": "auto"},
            layer_manifest={str(i): {"projection_bpw_x2": {}} for i in (0, 1, 2)},
        )

    def test_complete_finalize_prefers_canonical_single_file(self):
        import shutil
        from utq._core.overlay import base_manifest_sha256, list_overlay_base_shards
        from utq._core.shard import _scan_checkpoint_shard_keys

        self.dense(layers=1)
        shutil.copyfile(self.base / "model.safetensors", self.base / "model.fp16.safetensors")
        shutil.copyfile(self.base / "model.safetensors", self.base / "consolidated.safetensors")
        self.assertEqual(list(_scan_checkpoint_shard_keys(self.base)), ["model.safetensors"])
        self.assertEqual([p.name for p in list_overlay_base_shards(self.base)[0]], ["model.safetensors"])
        rc, stdout, err = self.quantize("--exclude-proj", "self_attn.o_proj", "--allow-rtn-fallback")
        self.assertEqual(rc, 0, err or stdout)
        idx = self.finish("complete")
        self.assertIn(ROOT + "linear_attn.in_proj_qkv.trellis", idx)
        self.assertIn(ROOT + "self_attn.o_proj.weight", idx)
        # Adding an extra unpinned shard afterwards must invalidate base_manifest_sha256 (SPEC §5.1).
        import torch
        from safetensors.torch import save_file

        before = base_manifest_sha256(self.base)
        save_file({"model.norm.weight": torch.full((128,), 666.0)}, self.base / "zz_extra.safetensors")
        self.assertNotEqual(base_manifest_sha256(self.base), before)

    def test_ungated_mlp_quantize_cli(self):
        import torch
        from safetensors.torch import save_file

        (self.base / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "model_type": "nemotron"}))
        names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.up_proj", "mlp.down_proj"]
        rows = {f"model.layers.{i}.{n}.weight": torch.ones(128, 128) for i in (0, 1) for n in names}
        save_file(rows, self.base / "model.safetensors")
        for scope in ("auto", "dense"):
            self.out = self.root / f"ungated_{scope}"
            rc, stdout, err = self.quantize("--scope", scope, "--allow-rtn-fallback")
            self.assertEqual(rc, 0, err or stdout)
        rows["model.layers.0.mlp.gate_proj.weight"] = torch.ones(128, 128)
        save_file(rows, self.base / "model.safetensors")
        self.out = self.root / "ungated_mixed"
        rc, stdout, err = self.quantize("--scope", "auto", "--layers", "1", "--allow-rtn-fallback")
        self.assertNotEqual(rc, 0)
        self.assertIn("mlp.gate_proj", err or stdout)

    def test_mix_recipe_validation_and_per_group_coverage(self):
        import torch
        from safetensors.torch import save_file
        from utq.pack.finalize_checks import _is_valid_mix_finalize, _validate_completeness_and_plan

        self.dense(layers=1)
        self.out.mkdir(exist_ok=True)
        (self.out / "utq_recipe.json").write_text("{}")
        self.assertFalse(_is_valid_mix_finalize(self.out, None))
        target = self.out / "real.json"
        target.write_text("{}")
        (self.out / "utq_recipe.json").unlink()
        (self.out / "utq_recipe.json").symlink_to(target)
        self.assertFalse(_is_valid_mix_finalize(self.out, None))
        self.assertTrue(_is_valid_mix_finalize(self.out, {"recipe_sha256": "a" * 64}))

        # Per-group projection validation catches a missing projection even on a mix.
        rec = [("model-utq-L000.safetensors", {"scope": "dense", "exclude_proj": "[]", "quant_mode": "standard"}, 0)]
        with self.assertRaisesRegex(ValueError, "self_attn.o_proj"):
            _validate_completeness_and_plan(
                odir=self.out, base_src_dir=self.base, plan=None, expected_layers=None, allow_partial=False,
                found_layer_ids={0}, inferred_meta={"scope": "dense"},
                layer_manifest={"0": {"projection_bpw_x2": {ROOT + "linear_attn.in_proj_qkv": 8}}},
                is_mix=True, shard_records=rec,
            )

        # Mix whose exclude_proj omits an entire dense layer passes standalone finalize without --expected-layers.
        (self.base / "config.json").write_text('{"num_hidden_layers":2}')
        save_file({
            ROOT + "self_attn.o_proj.weight": torch.ones(128, 128),
            "model.layers.1.mlp.experts.gate_up_proj": torch.ones(2, 256, 128),
            "model.layers.1.mlp.experts.down_proj": torch.ones(2, 128, 128),
        }, self.base / "model.safetensors")
        excl_rec = [("model-utq-L001.safetensors",
                     {"scope": "auto", "exclude_proj": '["self_attn.o_proj"]', "quant_mode": "standard"}, 1)]
        _validate_completeness_and_plan(
            odir=self.out, base_src_dir=self.base, plan=None, expected_layers=None, allow_partial=False,
            found_layer_ids={1}, inferred_meta={"scope": "auto"},
            layer_manifest={"1": {"projection_bpw_x2": {
                "model.layers.1.mlp.experts.gate_proj": 8,
                "model.layers.1.mlp.experts.up_proj": 8,
                "model.layers.1.mlp.experts.down_proj": 8,
            }}},
            is_mix=True, shard_records=excl_rec,
        )

    def test_plan_mode_sequential_and_exclude_proj(self):
        from utq._core.target_coverage import selected_targets
        from utq.allocate.discovery import validate_plan_targets

        self.dense(layers=1)
        std_plan = self.root / "std.json"
        seq_plan = self.root / "seq.json"
        excl_plan = self.root / "excl.json"
        for out_p, extra in (
            (std_plan, ()),
            (seq_plan, ("--mode", "sequential")),
            (excl_plan, ("--exclude-proj", "linear_attn.out_proj")),
        ):
            rc, stdout, err = _run_cli(
                ["plan", str(self.base), "--target-bpw", "4.0", "--scope", "dense", "-o", str(out_p), *extra]
            )
            self.assertEqual(rc, 0, err or stdout)

        seq_targets = selected_targets(self.base, "dense", None, (), mode="sequential")
        with self.assertRaisesRegex(ValueError, "--mode/--exclude-proj"):
            validate_plan_targets(json.loads(std_plan.read_text()), seq_targets)
        validate_plan_targets(json.loads(seq_plan.read_text()), seq_targets)
        validate_plan_targets(json.loads(excl_plan.read_text()), seq_targets)

        rc, stdout, err = _run_cli(
            ["plan", "--index", str(std_plan), "--target-bpw", "4.0", "--mode", "sequential"]
        )
        self.assertEqual(rc, 2, err or stdout)
        self.assertIn("--mode", err or stdout)
