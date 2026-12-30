# SPDX-License-Identifier: Apache-2.0
"""Offline checks for stacked expert capture, table placement and shard reuse."""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from utq._core.env import temporary_env
from utq._core.shard import ShardProvenance, try_resume_or_pool_shard
from utq.allocate import shard_pool_key
from utq.calibrate import hooks
from utq.calibrate._placement import _checkpoint_bytes, _exclude_tables, admit_tables, table_device_map
from utq.calibrate.data import _discover_cpu_only_module_paths, _load_hf_model
from utq.calibrate.discovery import _MoeLayerSpec
from utq.pack.constants import UTQ_EQUIVALENT_ENCODER_TAG_GROUPS, compatible_pool_tags

TORCH = importlib.util.find_spec("torch") is not None
ACCELERATE = importlib.util.find_spec("accelerate") is not None
MODE = "UTQ_CALIBRATE_NO_PLACE_ON_GPU"
DOCS = "UTQ_MOE_HESSIAN_FLUSH_DOCS"
MIB = "UTQ_MOE_HESSIAN_FLUSH_MIB"
GIB = 1 << 30


@unittest.skipUnless(TORCH, "requires torch")
class StackedTests(unittest.TestCase):
    def setUp(self):
        import torch

        rng = torch.Generator().manual_seed(71)

        class Experts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                w = torch.randn(5, 12, 8, generator=rng).bfloat16()
                self.gate_up_proj = torch.nn.Parameter(w)

            def forward(self, hidden_states=None, top_k_index=None, **kwargs):
                return hidden_states

        self.experts = Experts()
        self.spec = _MoeLayerSpec("experts", None, self.experts, "stacked", ("gate", "up", "down"), 5, 8, 6)
        self.args = dict(
            layers_mod=[self.experts], layer_pfx="layers", wave=[0], use_moe_on_layer={0: True},
            moe_specs={0: self.spec}, moe_act_mode=0, moe_swiglu_limit=3.0, moe_linear_beta=2.0,
        )
        self.inputs = []
        for i in range(37):
            rows = 1 + (i * 7) % 13
            x = torch.randn(rows, 8, generator=rng).bfloat16()
            ids = torch.randint(0, 4, (rows, 3), generator=rng, dtype=torch.int32)
            ids[::3, 1] = -1
            ids[1::2, 2] = 5 + i
            self.inputs.append((x, ids))

    def register(self, **kw):
        result = hooks.register_wave_hessian_hooks(**self.args, **kw)
        self.assertEqual(len(result), 7)
        for handle in result[0]:
            self.addCleanup(handle.remove)
        return result

    def collect(self, docs):
        callbacks = []
        handles, _, _, gu, dn, hits, _ = self.register(moe_flush_docs=docs, moe_flush_callbacks=callbacks)
        try:
            for x, ids in self.inputs:
                self.experts(x, ids)
            self.assertEqual(len(callbacks), 1)
            callbacks[0]()
            callbacks[0]()
        finally:
            for handle in handles:
                handle.remove()
        return gu[0], dn[0], hits[0]

    def test_modes_lengths_masking_empty_expert_and_repeatability(self):
        import torch

        all_ids = torch.cat([ids for _, ids in self.inputs])
        counts = torch.stack([(all_ids == e).sum() for e in range(5)])
        for mode in range(4):
            self.args["moe_act_mode"] = mode
            expected = self.collect(1)
            self.assertTrue(torch.equal(expected[2], counts))
            for docs in (4, 16, 32):
                with self.subTest(mode=mode, docs=docs):
                    actual = self.collect(docs)
                    repeat = self.collect(docs)
                    self.assertTrue(torch.equal(actual[2], counts))
                    for baseline, result, again in zip(expected, actual, repeat):
                        self.assertEqual(result.device.type, "cpu")
                        self.assertEqual(result.dtype, torch.float64)
                        self.assertTrue(torch.equal(result, again))
                        self.assertEqual(result[4].abs().sum().item(), 0)
                        self.assertLess(float((baseline - result).norm() / baseline.norm()), 1e-5)

    def test_full_batch_with_8192_rows_per_expert(self):
        import torch

        rng = torch.Generator().manual_seed(83)
        ids = torch.arange(5).repeat(256, 1)
        self.inputs = [(torch.randn(256, 8, generator=rng).bfloat16(), ids) for _ in range(32)]
        gu, dn, hits = self.collect(1)
        batched_gu, batched_dn, batched_hits = self.collect(32)
        self.assertEqual(hits.tolist(), [8192] * 5)
        self.assertTrue(torch.equal(hits, batched_hits))
        for expected, actual in ((gu, batched_gu), (dn, batched_dn)):
            relative = (actual - expected).norm(dim=(1, 2)) / expected.norm(dim=(1, 2))
            self.assertLess(relative.max().item(), 1e-5)

    def test_buffer_rejects_mutation_and_resets(self):
        import torch

        x, ids = self.inputs[1]
        callbacks = []
        _, _, _, gu, dn, hits, _ = self.register(
            moe_flush_docs=32, moe_flush_max_bytes=3 * (x.nbytes + ids.nbytes), moe_flush_callbacks=callbacks,
        )
        flush, = callbacks
        for index in (0, 1):
            with self.subTest(index=index):
                pair = (x.clone(), ids.clone())
                self.experts(x, ids)
                self.experts(*pair)
                pair[index].zero_()
                with self.assertRaisesRegex(RuntimeError, "in-place input mutation.*UTQ_MOE_HESSIAN_FLUSH_DOCS=1"):
                    flush()
                flush()
                for values in (gu, dn, hits):
                    self.assertEqual(torch.count_nonzero(values[0]).item(), 0)
        self.experts(x, ids)
        self.experts(x, ids)
        self.assertEqual(hits[0].sum().item(), 0)
        self.experts(x, ids)
        self.assertEqual(hits[0].sum().item(), 3 * ((ids >= 0) & (ids < 5)).sum().item())

    def test_inference_tensors_without_version_counters_accumulate_immediately(self):
        import torch

        _, _, _, _, _, hits, _ = self.register(moe_flush_docs=32)
        with torch.inference_mode():
            self.experts(*(t.clone() for t in self.inputs[1]))
        self.assertGreater(hits[0].sum().item(), 0)

    def test_direct_default_is_immediate(self):
        import torch

        _, _, _, gu, dn, hits, _ = self.register()
        x = self.inputs[1][0]
        ids = torch.zeros(len(x), 2, dtype=torch.long)
        ids[:, 1] = -1
        self.experts(hidden_states=x, selected_experts=ids)
        self.assertTrue(torch.equal(gu[0][0], (x.float().T @ x.float()).double()))
        self.assertEqual(hits[0].tolist(), [len(x), 0, 0, 0, 0])
        self.assertGreater(dn[0][0].sum().abs().item(), 0)

    def test_eager_validation_and_all_invalid(self):
        import torch

        callbacks = []
        _, _, _, gu, _, hits, _ = self.register(moe_flush_docs=2, moe_flush_callbacks=callbacks)
        x, ids = self.inputs[1]
        self.experts(x, ids)
        for args, error, message in (
            ((), RuntimeError, "required"), ((x,), RuntimeError, "required"),
            ((x, ids.float()), ValueError, "integer routing"), ((x, ids.bool()), ValueError, "integer routing"),
            ((x, ids[:-1]), ValueError, "row mismatch"),
        ):
            with self.assertRaisesRegex(error, message):
                self.experts(*args)
        self.assertEqual(hits[0].sum().item(), 0)
        callbacks[0]()
        before = gu[0].clone()
        self.experts(x, torch.full_like(ids, -1))
        self.experts(x, torch.full_like(ids, 5))
        self.experts(x, topk_ids=ids)
        self.assertTrue(torch.equal(before, gu[0]))
        callbacks[0]()
        self.assertTrue(torch.equal(2 * before, gu[0]))

    def test_byte_limit_includes_compact_inputs_and_resets_after_error(self):
        import torch

        x, ids = self.inputs[0]
        callbacks = []
        cap = 2 * (x.nbytes + ids.nbytes)
        _, _, _, _, _, hits, _ = self.register(
            moe_flush_docs=32, moe_flush_max_bytes=cap, moe_flush_callbacks=callbacks,
        )
        self.experts(x, ids)
        self.assertEqual(hits[0].sum().item(), 0)
        with patch.object(torch, "argsort", side_effect=RuntimeError("sort failed")):
            with self.assertRaisesRegex(RuntimeError, "sort failed"):
                self.experts(x, ids)
        callbacks[0]()
        self.experts(x, ids)
        self.assertEqual(hits[0].sum().item(), 0)
        self.experts(x, ids)
        self.assertEqual(hits[0].sum().item(), 4)
        self.experts(*self.inputs[1])
        self.assertGreater(hits[0].sum().item(), 4)

    def test_capture_flushes_partial_batch_after_early_stop(self):
        import torch

        calls = []
        experts = self.experts
        inputs = self.inputs

        class Decoder(torch.nn.Module):
            def forward(self, input_ids, use_cache):
                calls.append(input_ids.item())
                experts(*inputs[input_ids.item()])
                raise AssertionError("continued past requested layer")

        expected = self.collect(1)
        docs = [torch.tensor(i) for i in range(len(inputs))]
        for stage in (False, True):
            calls.clear()
            with temporary_env({DOCS: "16", MIB: "1"}), patch.object(torch, "argsort", wraps=torch.argsort) as sort:
                _, gu, dn, hits, _ = hooks.capture_wave_hessians(
                    model=Decoder(), device=torch.device("cpu"), cal_docs=docs, early_stop_after_layer=0,
                    stage_moe_to_cpu=stage, **self.args,
                )
            self.assertEqual(sort.call_count, 3)
            self.assertEqual(calls, list(range(len(inputs))))
            for a, b in zip(expected, (gu[0], dn[0], hits[0])):
                self.assertLess(float((a - b).norm() / a.norm()), 1e-5)
            self.assertFalse(self.experts._forward_hooks)

    def test_shared_budget_and_disable_switches(self):
        import torch

        for mib, docs, n, expected in (
            ("", "", 2, (32, 64 << 20)), ("16", "4", 2, (4, 2 << 20)), ("0", "4", 2, (1, 0)),
            ("16", "1", 2, (1, 0)), ("16", "4", 1, (1, 0)),
        ):
            args = dict(self.args, wave=list(range(8)), use_moe_on_layer=dict.fromkeys(range(8), True))
            with temporary_env({DOCS: docs, MIB: mib}), patch.object(
                hooks, "register_wave_hessian_hooks", return_value=([], {}, {}, {}, {}, {}, {})
            ) as register:
                hooks.capture_wave_hessians(
                    model=Mock(spec=[]), device=torch.device("cpu"), cal_docs=[torch.tensor(0)] * n, **args,
                )
            kw = register.call_args.kwargs
            self.assertEqual((kw["moe_flush_docs"], kw["moe_flush_max_bytes"]), expected)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = "block.lookup"
        self.weight = self.path + ".weight"
        self.paths = [self.path]
        header = {
            self.weight: {"dtype": "BF16", "data_offsets": [0, 64], "shape": [8, 4]},
            "block.linear.weight": {"dtype": "BF16", "data_offsets": [64, 96], "shape": [4, 4]},
        }
        raw = json.dumps(header).encode()
        (self.root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(96))

    def test_headers_and_thresholds(self):
        self.assertEqual(_discover_cpu_only_module_paths(self.root, ["lookup.weight"]), self.paths)
        self.assertEqual(_checkpoint_bytes(self.root, self.paths), (64, 96, 96))
        cuda = Mock()
        cuda.is_available.return_value = True
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)):
            for mode, gpus, reserve, margin in (
                ("auto", [3], 0, 24), ("auto", [1, 3], 4096, 52), ("1", [1, 3], 4096, 8),
            ):
                for extra in (-1, 0, 1):
                    free = dict.fromkeys(gpus, 2 * GIB)
                    free[3] += margin * GIB + 96 + extra - sum(free.values())
                    cuda.mem_get_info.side_effect = lambda gid: (free[gid], 80 * GIB)
                    self.assertEqual(admit_tables(self.root, self.paths, mode, gpus, reserve), extra > 0)
            cuda.mem_get_info.reset_mock()
            self.assertFalse(admit_tables(self.root, self.paths, "0", [3], 0))
            self.assertFalse(admit_tables(self.root, ["missing"], "auto", [3], 0))
            cuda.mem_get_info.assert_not_called()
            cuda.mem_get_info.side_effect = RuntimeError("unknown")
            self.assertFalse(admit_tables(self.root, self.paths, "1", [3], 0))

    def test_invalid_mode_before_loading_and_non_cuda_targets(self):
        cls = SimpleNamespace(_no_placement_params=["lookup.weight"], from_pretrained=Mock())
        config = SimpleNamespace(from_pretrained=lambda *a, **kw: None)
        tf = SimpleNamespace(AutoTokenizer=Mock(), AutoConfig=config, AutoModelForCausalLM=cls)
        with (
            patch.dict(sys.modules, transformers=tf, torch=SimpleNamespace(bfloat16="bf16")),
            patch("importlib.util.find_spec", return_value=object()),
            patch("utq.calibrate._placement.admit_tables") as admission,
        ):
            with temporary_env({MODE: "yes"}), self.assertRaisesRegex(ValueError, MODE):
                _load_hf_model(self.root, 0)
            tf.AutoTokenizer.from_pretrained.assert_not_called()
            with temporary_env({MODE: "1"}):
                for target, stream, expected in (
                    ("mps", False, {"": "mps", self.path: "cpu"}), ("cpu", False, {"": "cpu"}),
                    ("cuda:0", True, {"": "cpu"}),
                ):
                    _load_hf_model(self.root, 0, device=target, stream_layers=stream)
                    self.assertEqual(cls.from_pretrained.call_args.kwargs["device_map"], expected)
            admission.assert_not_called()

    def test_multi_gpu_native_dispatch_for_cpu_tables_and_failed_admission(self):
        cls = SimpleNamespace(_no_placement_params=["lookup.weight"], from_pretrained=Mock())
        tf = SimpleNamespace(AutoTokenizer=Mock(), AutoConfig=Mock(), AutoModelForCausalLM=cls)
        tf.AutoConfig.from_pretrained.return_value = None
        limits = {0: "1GiB", 1: "2GiB"}
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.mem_get_info.return_value = (64 * GIB, 80 * GIB)
        with (
            patch.dict(sys.modules, transformers=tf, torch=SimpleNamespace(bfloat16="bf16", cuda=cuda)),
            patch("importlib.util.find_spec", return_value=object()),
            patch("utq.calibrate.data._build_multi_gpu_max_memory", return_value=limits),
            patch("utq.calibrate._placement.table_device_map") as plan,
        ):
            for reserve, native in (("0", "auto"), ("2048", "balanced")):
                for mode, placement in (("0", None), ("auto", None), ("auto", {"block": 1})):
                    plan.reset_mock()
                    plan.return_value = placement
                    with temporary_env({MODE: mode, "UTQ_CALIBRATE_HESSIAN_RESERVE_MIB": reserve}):
                        _load_hf_model(self.root, 0, gpus=[0, 1])
                    kw = cls.from_pretrained.call_args.kwargs
                    self.assertEqual(kw["device_map"], placement or native)
                    self.assertEqual(kw["max_memory"], limits)
                    if mode == "0":
                        plan.assert_not_called()
                    else:
                        plan.assert_called_once_with(cls, None, self.paths, [0, 1], limits, True)

    @unittest.skipUnless(TORCH, "requires torch")
    def test_exclusion_expands_only_whole_path_components(self):
        import torch

        net = torch.nn.Module()
        net.layers = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(11))
        net.layers[10].ple = torch.nn.Module()
        net.layers[10].ple.ple_embedding = torch.nn.Embedding(2, 1)
        paths = ["layers.10.ple.ple_embedding"]
        expected = {f"layers.{i}": 0 for i in range(10)}
        expected.update({"layers.10.weight": 0, "layers.10.bias": 0})
        self.assertEqual(_exclude_tables(net, {"": 0}, paths), expected)

    @unittest.skipUnless(TORCH and ACCELERATE and importlib.util.find_spec("transformers"), "requires dispatch")
    def test_real_skeleton_and_dispatch(self):
        import torch
        from accelerate import dispatch_model
        from accelerate.hooks import AlignDevicesHook
        from transformers import AutoTokenizer

        class Tiny(torch.nn.Module):
            _no_placement_params = ["lookup.weight"]

            def __init__(self, cfg):
                super().__init__()
                self.block = torch.nn.Module()
                self.block.lookup = torch.nn.Embedding(8, 4)
                self.block.linear = torch.nn.Linear(4, 4, bias=False)

            def forward(self, ids):
                return self.block.linear(self.block.lookup(ids))

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(16 * GIB, 32 * GIB)),
            patch.object(AutoTokenizer, "from_pretrained"),
            patch("utq.calibrate.data._load_hf_config_with_fallback", return_value=(None, False)),
            patch("utq.calibrate.data._resolve_hf_model_class", return_value=Tiny),
            patch.object(Tiny, "from_pretrained", create=True) as load,
        ):
            for mode, expected in (("", {"block.linear": 2}), ("0", {"block.linear": 2}), ("1", {"": 2})):
                with temporary_env({MODE: mode}):
                    _load_hf_model(self.root, 2)
                self.assertEqual(load.call_args.kwargs["device_map"], expected)
                load.return_value.to.assert_not_called()
        for admitted in (True, False):
            devices = table_device_map(Tiny, None, self.paths, [0, 1], {0: "1GiB", 1: "1GiB"}, admitted)
            self.assertTrue(set(devices.values()).issubset({0, 1}))
            self.assertEqual(any(self.weight.startswith(k) for k in devices), admitted)
            if admitted:
                net = Tiny(None)
                ids = torch.tensor([1, 3])
                reference = net(ids)
                dispatch_model(net, device_map=dict.fromkeys(devices, "cpu"), force_hooks=True)
                hook = net.block.lookup._hf_hook
                self.assertIsInstance(hook, AlignDevicesHook)
                self.assertFalse(hook.offload)
                self.assertTrue(torch.equal(net(ids), reference))
                self.assertTrue(torch.equal(net(ids), reference))


@unittest.skipUnless(TORCH, "requires torch")
class SplitTests(unittest.TestCase):
    def setUp(self):
        import torch

        class Tiny(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.embed = torch.nn.Embedding(8, 4)
                self.block = torch.nn.Module()
                self.block.lookup = torch.nn.Embedding(8, 4)
                self.block.linear = torch.nn.Linear(4, 4)

            def get_input_embeddings(self):
                return self.embed

        self.cls = Tiny
        self.native = Mock()
        self.fallback = Mock()
        self.fallback.init_empty_weights.return_value = nullcontext()
        modules = {"accelerate": self.fallback, "accelerate.utils": self.fallback,
                   "transformers.integrations.accelerate": self.native}
        ctx = patch.dict(sys.modules, modules)
        ctx.start()
        self.addCleanup(ctx.stop)

    def plan(self, admitted=False, path="block.lookup"):
        return table_device_map(self.cls, None, [path], [0, 1], {0: "1GiB", 1: "1GiB"}, admitted)

    def test_missing_parent(self):
        with self.assertRaisesRegex(ValueError, "No lookup module at 'absent.lookup' in empty weights"):
            self.plan(path="absent.lookup")

    def test_cpu_lookup_requires_embedding_device(self):
        for placement in ({"embed": 1, "block": 0}, {"": 0, "embed": 1, "block": 1}, {"block": 0}):
            self.native.infer_auto_device_map.return_value = placement
            with self.assertRaisesRegex(ValueError, "input embedding device"):
                self.plan()
        self.native.infer_auto_device_map.return_value = {"embed": 1, "block": 1}
        self.assertEqual(self.plan(), {"embed": 1, "block.linear": 1})
        del self.cls.get_input_embeddings
        with self.assertRaisesRegex(ValueError, "input embedding device"):
            self.plan()
        self.native.infer_auto_device_map.return_value = {"": 0}
        self.assertEqual(self.plan(), {"embed": 0, "block.linear": 0})

    def test_native_resident_plan_and_unplaceable_tables(self):
        import torch

        for placement in ({"embed": 0}, {"block": "cpu"}, {"block": 2}):
            self.native.infer_auto_device_map.return_value = placement
            self.assertIsNone(self.plan(admitted=True))
        split = {"embed": 0, "block": 1}
        self.native.infer_auto_device_map.return_value = split
        self.assertEqual(self.plan(admitted=True), split)
        args, kw = self.native.infer_auto_device_map.call_args
        self.assertEqual(args[0].block.lookup.weight.dtype, torch.bfloat16)
        self.assertIsNone(kw["no_placement_params"])
        self.assertIs(kw["max_memory"], self.native.get_balanced_memory.return_value)
        self.fallback.infer_auto_device_map.assert_not_called()

    def test_accelerate_fallback(self):
        import torch

        self.fallback.infer_auto_device_map.return_value = {"": 0}
        with patch.dict(sys.modules, {"transformers.integrations.accelerate": None}):
            self.assertEqual(self.plan(admitted=True), {"": 0})
        for fn in (self.fallback.get_balanced_memory, self.fallback.infer_auto_device_map):
            self.assertEqual(fn.call_args.kwargs["dtype"], torch.bfloat16)
            self.assertNotIn("no_placement_params", fn.call_args.kwargs)


class PoolTests(unittest.TestCase):
    def test_same_backend_pool_fallback_preserves_all_other_checks(self):
        legacy, cuda, metal = UTQ_EQUIVALENT_ENCODER_TAG_GROUPS
        self.assertEqual(compatible_pool_tags(legacy[-1]), ())
        self.assertEqual(compatible_pool_tags("unknown"), ())
        for group in (cuda, metal):
            self.assertEqual(set(compatible_pool_tags(group[-1])), set(group[:-1]))
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                out = root / "layer.safetensors"
                prov = ShardProvenance(
                    expected_rx2=5, expected_cid=0, expected_proj_rates=None, expected_proj_cbs=None,
                    block_ldl=8, used_hessian=True, hessian_fingerprint="abc", seed=10, damp=0.001,
                    warm_steps=64, model_dir_name="tiny", model_fingerprint="base", scope="dense",
                    adapter="hf_generic", encoder_tag=group[-1],
                )
                old = replace(prov, encoder_tag=group[-2])
                meta = old.build_metadata(
                    layer_idx=0, format_version=1, mul_const=0, bit_order="little", hessian_mode="fp",
                    cb_map={"a": 0}, rate_map_proj={"a": 5}, target_stats=[{"used_hessian": True}],
                    orig_shapes={}, su_aliases={},
                )
                path = old.pool_shard_path(root, 0, pool_key_fn=shard_pool_key)
                path.write_bytes(b"payload")
                sidecar = path.with_suffix(".safetensors.sha256")
                options = dict(
                    prov=prov, layer_idx=0, pool_dir=root, pool_key_fn=shard_pool_key,
                    inspect_fn=Mock(return_value={"sha256": "digest"}), verify_fn=Mock(return_value={"metadata": meta}),
                    pool_tags=compatible_pool_tags(prov.encoder_tag),
                )
                sidecar.write_text("wrong")
                self.assertIsNone(try_resume_or_pool_shard(out, resume=True, **options))
                sidecar.write_text("digest")
                self.assertIsNone(try_resume_or_pool_shard(out, resume=False, **options))
                for key, value in (("encoder_tag", legacy[0]), ("hessian_fingerprint", "other")):
                    with patch.dict(meta, {key: value}):
                        self.assertIsNone(try_resume_or_pool_shard(out, resume=True, **options))
                self.assertFalse(out.exists())
                self.assertEqual(try_resume_or_pool_shard(out, resume=True, **options), "pool")
                self.assertEqual(out.read_bytes(), b"payload")
                self.assertFalse(prov.matches_metadata(meta))


if __name__ == "__main__":
    unittest.main()
