# SPDX-License-Identifier: Apache-2.0
"""Verify replay before model loading, physical pool contents and publication boundaries."""
from __future__ import annotations

import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from test_fused_dense_convert import SHAPES
from test_target_coverage import ROOT, headers, source
from utq._cli_util import CliUsageError
from utq._core.shard_prov import ShardProvenance, save_to_pool
from utq._core.target_coverage import selected_targets
from utq.allocate import load_utq_plan, plan_allocation
from utq.cli import build_parser
from utq.cli.cmd_convert import _cmd_convert, _validate_and_plan
from utq.cli.plan_replay import apply_plan_replay_defaults, build_resolved_convert_plan, write_resolved_plan
from utq.pack import finalize_utq_dir, inspect_utq_safetensors
from utq.pack.finalize_checks import _enforce_shard_metadata_consistency
from utq.pipeline.config import QuantizeConfig, _prepare_plan_and_scope

PREFIXES = [ROOT + n for n in SHAPES]


class SourceCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        self.out = self.root / "out"
        self.cache = self.root / "cache"
        self.cache.mkdir()
        source(self.model / "model.safetensors", headers(SHAPES))
        (self.model / "config.json").write_text('{"num_hidden_layers":1,"model_type":"phi3"}')
        (self.model / "tokenizer.json").write_text("{}")
        (self.model / "LICENSE").write_text("Apache License 2.0")
        self.path = self.root / "plan.json"
        self.parser = build_parser()

    def args(self, *extra):
        argv = ["convert", str(self.model), "-o", str(self.out), "--plan", str(self.path), *extra]
        args = self.parser.parse_args(argv)
        args._raw_argv = argv
        return args


class Replay(SourceCase):
    def test_all_routes_before_loading(self):
        plan = plan_allocation(self.model, target_bpw=4, scope="dense", granularity="projection")
        uniform = plan_allocation(self.model, target_bpw=4, scope="dense", granularity="layer")
        routes = {"inline": ["--device", "cuda"], "two_step": ["--save-hessians-dir", str(self.cache)],
                  "pre_captured": ["--hessian-dir", str(self.cache)]}
        with patch("utq.calibrate.runner._load_hf_model") as loader, patch(
            "utq.calibrate.runner.capture_wave_hessians"
        ) as capture, patch("utq.pipeline.quantize_model") as quant:
            for fmt in (None, "utq.plan.v2"):
                for route, flags in routes.items():
                    for original in (plan, uniform):
                        valid = copy.deepcopy(original)
                        if fmt:
                            valid.update(plan_format=fmt, convert_params={"mode": "standard"})
                        self.path.write_text(json.dumps(valid))
                        self.assertEqual(_validate_and_plan(self.args(*flags, "--dry-run"))["route"], route)
                        bad = valid["layers"]["0"]
                        if "projections" in bad:
                            del bad["projections"][PREFIXES[0]], bad["projections"][PREFIXES[2]]
                            bad["projections"]["extra"] = {"bpw_x2": 8}
                            error = "gate_up_proj.*qkv_proj.*extra"
                        else:
                            bad["bytes"] -= 128
                            error = "allocation cannot be verified"
                        self.path.write_text(json.dumps(valid))
                        for dry in ([], ["--dry-run"]):
                            with self.subTest(fmt=fmt, route=route, dry=dry):
                                with self.assertRaisesRegex(CliUsageError, error):
                                    _cmd_convert(self.args(*flags, *dry))
            loader.assert_not_called()
            capture.assert_not_called()
            quant.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_synthesized_subset(self):
        rec = {"bpw_x2": 8, "codebook_id": 2, "projection_bpw_x2": dict.fromkeys(PREFIXES[1::2], 8)}
        plan = build_resolved_convert_plan(base_plan=None, args=self.args(), ctx={"model_dir": self.model},
                                           finalize_res={"layers": {"0": rec}}, out_dir=self.root)
        self.path = write_resolved_plan(self.root, plan)
        with self.assertRaisesRegex(CliUsageError, "gate_up_proj.*qkv_proj"):
            _validate_and_plan(self.args("--dry-run"))

    def test_missing_headers(self):
        self.path.write_text(json.dumps(plan_allocation(self.model, target_bpw=4, scope="dense")))
        (self.model / "model.safetensors").unlink()
        with self.assertRaisesRegex(CliUsageError, "source weight headers"):
            _validate_and_plan(self.args("--dry-run"))

    def test_unverifiable_and_contradictory_allocations(self):
        plan = plan_allocation(self.model, target_bpw=4, scope="dense", granularity="layer")
        with self.assertRaisesRegex(CliUsageError, "precision mismatch"):
            plan["convert_params"] = {"dense_bpw": "5"}
            self.path.write_text(json.dumps(plan))
            _validate_and_plan(self.args("--dry-run"))
        del plan["convert_params"], plan["layers"]["0"]["bytes"]
        self.path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(CliUsageError, "Regenerate"):
            _validate_and_plan(self.args("--dry-run"))
        with self.assertRaisesRegex(ValueError, "Regenerate"):
            _prepare_plan_and_scope(QuantizeConfig(self.model, self.out, plan_path=self.path))

    def test_roundtrip_overrides_and_fused_conflict(self):
        base = plan_allocation(self.model, target_bpw=4, scope="dense")
        for fisher, opposite in (("--capture-lm-head-fisher", "--no-lm-head-fisher"),
                                 ("--no-lm-head-fisher", "--capture-lm-head-fisher")):
            args = self.args("--antithetic-mlp", "--shuffle-seed", "73", fisher, "--deterministic",
                             "--seed", "9", "--hessian-damping", "0.02", "--expert-shrinkage", "127",
                             "--max-docs", "23", "--tokens-per-doc", "321", "--viterbi-warmup-steps", "55",
                             "--ldlq-block-size", "1", "--preset", "quality", "--mode", "standard")
            plan = build_resolved_convert_plan(base_plan=base, args=args, ctx={"model_dir": self.model},
                                               finalize_res=None, out_dir=self.root)
            self.path = write_resolved_plan(self.root, plan)
            saved = load_utq_plan(self.path)
            restored = self.args()
            apply_plan_replay_defaults(restored, saved, restored._raw_argv, skip_budget_fields=True)
            for key in ("shuffle_seed", "antithetic_mlp", "capture_lm_head_fisher", "no_lm_head_fisher",
                        "deterministic", "seed", "hessian_damping", "expert_shrinkage", "max_docs",
                        "tokens_per_doc", "viterbi_warmup_steps", "ldlq_block_size", "preset", "mode"):
                self.assertEqual(getattr(restored, key), getattr(args, key), key)
            override = self.args("--shuffle-seed=11", opposite)
            apply_plan_replay_defaults(override, saved, override._raw_argv, skip_budget_fields=True)
            self.assertEqual(override.shuffle_seed, 11)
            self.assertEqual(override.capture_lm_head_fisher, opposite == "--capture-lm-head-fisher")
            self.assertEqual(override.no_lm_head_fisher, opposite == "--no-lm-head-fisher")
            with self.assertRaisesRegex(CliUsageError, "antithetic"):
                _validate_and_plan(self.args("--dry-run", "--save-hessians-dir", str(self.cache)))
        old = self.args()
        apply_plan_replay_defaults(old, {"convert_params": {"scope": "dense"}}, [])
        self.assertEqual(old.shuffle_seed, 42)
        self.assertFalse(old.antithetic_mlp or old.capture_lm_head_fisher or old.no_lm_head_fisher)

    def test_bad_cached_capture(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        cfg = QuantizeConfig(self.model, self.out, hessian_dir=self.cache)
        captures = {t.hessian_key: torch.eye(t.K) for t in selected_targets(self.model, "dense")[0]}
        for bad in (None, torch.eye(127)):
            if bad is None:
                del captures["self_attn.qkv"]
            else:
                captures["self_attn.qkv"] = bad
            torch.save(captures, self.cache / "layer_000.pt")
            with self.assertRaisesRegex(ValueError, "self_attn.qkv"):
                _prepare_plan_and_scope(cfg)


class Reuse(SourceCase):
    def test_estimate_stops_at_first_verified_tag_per_layer(self):
        from utq.cli.convert_pool import reusable_bytes
        from utq.pack.constants import UTQ_EQUIVALENT_ENCODER_TAG_GROUPS, compatible_pool_tags

        args = self.parser.parse_args([
            "convert", str(self.model), "-o", str(self.out), "-b", "4", "--scope", "dense", "--device", "metal",
            "--shard-pool", str(self.cache), "--allow-rtn-fallback", "--dry-run",
        ])
        ctx = _validate_and_plan(args)
        current = UTQ_EQUIVALENT_ENCODER_TAG_GROUPS[2][-1]
        paths = []
        for tag in (current, *compatible_pool_tags(current)):
            path = self.cache / f"L000_{tag}.safetensors"
            path.write_bytes(tag.encode())
            path.with_suffix(".safetensors.sha256").touch()
            paths.append(path)
        with (
            patch("utq.encode.metal.get_metal_encoder_source_tag", return_value=current),
            patch("utq.allocate.shard_pool_key", side_effect=lambda **kw: kw["encoder_tag"]),
            patch("utq.pipeline._verify_pool_shard_integrity", side_effect=lambda p: p != paths[0]) as integrity,
            patch.object(ShardProvenance, "matches_shard", side_effect=lambda p, **kw: p != paths[1]) as matches,
        ):
            self.assertEqual(reusable_bytes(ctx, args), paths[2].stat().st_size)
            self.assertEqual([c.args[0] for c in integrity.call_args_list], paths[:3])
            self.assertEqual([c.args[0] for c in matches.call_args_list], paths[1:3])

    def test_pipeline_pool_and_finalize(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("requires torch and safetensors")
        from test_utq_hybrid_core import _FakeQRes
        from utq.pipeline import runner

        rows = {ROOT + n + ".weight": torch.randn(*shape) for n, shape in SHAPES.items()}
        rows[PREFIXES[0] + ".bias"] = torch.randn(256)
        save_file(rows, self.model / "model.safetensors")
        calls = []

        def encode(**kw):
            tgt = kw["tgt"]
            calls.append(tgt.prefix)
            torch.testing.assert_close(tgt.weight, rows[tgt.prefix + ".weight"], rtol=0, atol=0)
            return _FakeQRes(list(tgt.weight.shape), kw["t_rx2"], kw["t_cid"]), None

        def run(dest, excluded=()):
            cfg = QuantizeConfig(self.model, self.root / dest, bpw_spec="4", scope="dense", exclude_proj=excluded,
                                 shard_pool_dir=self.cache, allow_no_hessian=True, require_license=False,
                                 finalize=False, no_tui=True)
            with patch.object(runner, "_resolve_quantize_backend", return_value=("metal", [0])), patch.object(
                runner, "ensure_libutq_metal_enc", return_value=(None, None)
            ), patch.object(runner, "UtqMetalEncoder") as encoder, patch.object(
                runner, "encode_pipeline_target", encode
            ):
                encoder.return_value.__enter__.return_value.torch_device = "cpu"
                return runner.quantize_model_builtin(cfg)

        self.assertEqual(run("excluded", ("self_attn.qkv_proj",))["encoded_layers"], 1)
        subset, = self.cache.glob("*.safetensors")
        self.assertCountEqual(calls, PREFIXES[1:])
        calls.clear()
        self.assertEqual(run("full")["encoded_layers"], 1)
        self.assertCountEqual(calls, PREFIXES)
        full, = set(self.cache.glob("*.safetensors")) - {subset}
        calls.clear()
        from utq.cli.convert_pool import reusable_bytes

        def estimate(bpw):
            args = self.parser.parse_args([
                "convert", str(self.model), "-o", str(self.out), "-b", bpw, "--scope", "dense", "--device", "metal",
                "--shard-pool", str(self.cache), "--allow-rtn-fallback", "--dry-run",
                "--ldlq-block-size", "8", "--viterbi-warmup-steps", "128",
            ])
            return reusable_bytes(_validate_and_plan(args), args)

        self.assertEqual(estimate("4"), full.stat().st_size)
        self.assertEqual(estimate("3"), 0)
        self.assertEqual(run("repeat")["reused_pool_layers"], [0])
        self.assertFalse(calls)
        save_to_pool(subset, full, inspect_fn=inspect_utq_safetensors)
        self.assertEqual(estimate("4"), 0)
        self.assertEqual(run("replaced")["encoded_layers"], 1)
        self.assertCountEqual(calls, PREFIXES)
        finalize_utq_dir(self.root / "excluded", model_dir=self.model)
        excluded_meta = inspect_utq_safetensors(subset)["metadata"]
        self.assertEqual(json.loads(excluded_meta["exclude_proj"]), ["self_attn.qkv_proj"])
        self.assertEqual(excluded_meta["quant_mode"], "standard")
        finalize_utq_dir(self.root / "full", complete_from=self.model)
        idx = json.loads((self.root / "full/model.safetensors.index.json").read_text())["weight_map"]
        self.assertIn(PREFIXES[0] + ".bias", idx)
        self.assertEqual({k.removesuffix(".trellis") for k in idx if k.endswith(".trellis")}, set(PREFIXES))

    def test_finalize_extra_and_unassigned(self):
        from utq.pack.finalize_checks import _validate_completeness_and_plan

        emitted = {p: {"shard": "a"} for p in PREFIXES}
        options = dict(odir=self.out, base_src_dir=None, plan=None, expected_layers=[0], allow_partial=False,
                       found_layer_ids={0}, inferred_meta={}, layer_manifest={}, expected_prefixes={0: PREFIXES},
                       emitted=emitted, shard_layers={"a": 0, "b": None})
        _validate_completeness_and_plan(**options)
        for shard in ("a", "b"):
            emitted[ROOT + "extra"] = {"shard": shard}
            with self.assertRaisesRegex(ValueError, "extra"):
                _validate_completeness_and_plan(**options)

    def test_metadata_evidence(self):
        from test_utq_hybrid_core import _FakeQRes
        from utq._core.shard_prov import LayerShardAccumulator
        from utq.pack import TensorWriteSpec

        shapes = {ROOT + n: sh for n, sh in SHAPES.items()}
        rates, books = dict.fromkeys(shapes, 8), dict.fromkeys(shapes, 2)
        prov = ShardProvenance(8, 2, rates, books, 8, True, "h", 5, 0.001, 64, "m", "fp", "dense", "hf", "new",
                               expected_shapes=shapes)
        acc = LayerShardAccumulator()
        for name, shape in shapes.items():
            acc.add_target(name, _FakeQRes(list(shape), 8, 2), rate_x2=8, cb_id=2, su_group=name,
                           used_hessian=True, hessian_mode="dense", tensor_spec_cls=TensorWriteSpec)
        meta = prov.build_metadata(layer_idx=0, format_version=1, mul_const=0, bit_order="little",
                                   hessian_mode="dense", cb_map=books, rate_map_proj=rates,
                                   target_stats=acc.target_stats, orig_shapes={}, su_aliases={})
        self.assertTrue(prov.matches_metadata(meta))
        for field in ("bpw_x2_map_json", "codebook_map_json", "targets_json"):
            self.assertFalse(prov.matches_metadata({k: v for k, v in meta.items() if k != field}))
        stats = acc.target_stats
        for invalid in (stats[1:], stats + [stats[0]], [dict(stats[0], orig_shape=[2, 2]), *stats[1:]],
                        [dict(stats[0], bpw_x2=7), *stats[1:]], [dict(stats[0], codebook_id=1), *stats[1:]]):
            self.assertFalse(prov.matches_metadata(dict(meta, targets_json=json.dumps(invalid))))

    def test_uniform_hybrid_and_override_coverage(self):
        from utq.calibrate.hybrid import build_hybrid_expected_proj_maps, resolve_target_extra_rates

        kw = dict(lid=0, effective_scope="dense", use_moe=False, mspec=None, layer_rx2=8, layer_cid=2,
                  dense_specs=[(p, "", "", None) for p in PREFIXES], cb_id=None,
                  target_rates=resolve_target_extra_rates("4", default_dense_rate=None,
                                                          default_lm_head_rate=None, cb_id=None))
        pr, pc = build_hybrid_expected_proj_maps(**kw, proj_overrides={})
        self.assertEqual((pr, pc), (dict.fromkeys(PREFIXES, 8), dict.fromkeys(PREFIXES, 2)))
        with self.assertRaisesRegex(ValueError, "missing"):
            build_hybrid_expected_proj_maps(**kw, proj_overrides={(0, PREFIXES[0]): (8, 2)})

    def test_new_tag_boundaries(self):
        from utq._core.enc_common import cuda_encoder_source_tag, metal_encoder_source_tag
        from utq.index._helpers import _check_all_layer_metadata_consistency
        from utq.index._local_reuse import verify_participating_sources_provenance

        root = pathlib.Path(__file__).resolve().parents[1]
        pkg = root / "python" / "utq"
        new = cuda_encoder_source_tag(pkg, root)
        for other in (new, metal_encoder_source_tag(pkg, root), "237a5d4de1e0", "metal_ce31ca634f6a"):
            pair = [("a", {"encoder_tag": new}), ("b", {"encoder_tag": other})]
            for fn, params in [
                (_enforce_shard_metadata_consistency, ([(n, m, i) for i, (n, m) in enumerate(pair)],)),
                (_check_all_layer_metadata_consistency, (pair,)),
                (verify_participating_sources_provenance, ("0", ["a", "b"], dict(pair))),
            ]:
                with self.subTest(fn=fn, other=other):
                    if other == new:
                        fn(*params)
                    else:
                        with self.assertRaisesRegex(ValueError, "encoder_tag"):
                            fn(*params)
