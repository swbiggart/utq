# SPDX-License-Identifier: Apache-2.0
"""Offline checks for grouped candidate scoring and CUDA placement."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import unittest
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from utq import cli, hf
from utq.hf import _multi_gpu as multi
from utq.hf import loader
from utq.index import TuneConfig, TuneUsageError, tune
from utq.index import _tune_teacher as teacher
from utq.index._tune_inputs import preflight
from utq.index._tune_pack import measure_payload
from utq.index._tune_search import search


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        base = root / "base"
        base.mkdir()
        (base / "config.json").write_text("{}")
        corpus = root / "valid.jsonl"
        corpus.write_text("{}")
        source = root / "source"
        source.mkdir()
        (source / "model-utq-L000.safetensors").touch()
        self.cfg = TuneConfig(base, corpus, 10, 10, source=(source,), output=root / "winner",
                              gpus=(3, 0, 5, 1, 2, 4), gpus_per_worker=2)

    def test_cli(self):
        args = ["index", "tune", "--source", str(self.cfg.source[0]), "--base-dir", str(self.cfg.base_dir),
                "--xval", str(self.cfg.xval), "--target-gib", "10", "--hard-vram-cap-gib", "10", "--dry-run"]
        self.assertEqual(cli.build_parser().parse_args(args).gpus_per_worker, 1)
        with patch("utq.index.tune_index", return_value={}) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main([*args, "--gpus", "3,0,5,1", "--gpus-per-worker", "2"]), 0)
        self.assertEqual(run.call_args.args[0].gpu_groups, ((3, 0), (5, 1)))

    def test_partition(self):
        for size in (-1, 0, 4, 7, 1.5, True):
            with self.subTest(size=size), self.assertRaisesRegex(TuneUsageError, "gpus-per-worker"):
                preflight(replace(self.cfg, gpus_per_worker=size))
        for size, groups in ((1, ((3,), (0,), (5,), (1,), (2,), (4,))),
                             (2, ((3, 0), (5, 1), (2, 4))), (6, (self.cfg.gpus,))):
            cfg = replace(self.cfg, gpus_per_worker=size)
            preflight(cfg)
            self.assertEqual(cfg.gpu_groups, groups)

    def test_admission_caps_groups_and_keeps_teacher_devices(self):
        for workers, ram, requested, admitted in ((None, 202, 3, 3), (20, 148, 3, 2), (1, 148, 1, 1)):
            cfg = replace(self.cfg, workers=workers)
            with self.subTest(workers=workers), contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(multi, "plan_placements"))
                for name in ("base_manifest_sha256", "dense_recipe", "template"):
                    stack.enter_context(patch.object(tune, name))
                stack.enter_context(patch.object(tune, "measure_payload_breakdown", return_value=(1, 2, 0)))
                stack.enter_context(patch.object(teacher, "documents", return_value=[]))
                prepare = stack.enter_context(patch.object(teacher, "prepare_teacher", return_value=([cfg.xval], {})))
                stack.enter_context(patch.object(teacher, "available_gib", return_value=ram))
                stack.enter_context(patch.object(teacher, "read_records", return_value=[]))
                plan = stack.enter_context(patch.object(teacher, "memory_plan", wraps=teacher.memory_plan))
                run = stack.enter_context(patch.object(tune, "search", side_effect=StopIteration))
                with self.assertRaises(StopIteration):
                    tune._run(cfg, *preflight(cfg), cfg.output.parent, None)
                self.assertEqual(prepare.call_args.args[-1], cfg.gpus)
                plan.assert_called_once_with(ram, requested, 2, 54.0)
                self.assertEqual(run.call_args.kwargs["gpus"], cfg.gpu_groups[:admitted])

    def test_determinism_uses_different_group_and_records_devices(self):
        def evaluate(carrier, params, gpu):
            self.assertIsInstance(gpu, tuple)
            return dict(ok=True, macro_kl=carrier["kl"], vram_gib=1)

        groups = ((3, 0), (5, 1))
        best, rows = search([{"kl": 2}, {"kl": 1}], 0, evaluate, gpus=groups, se_mult=1, min_delta_nats=0)
        self.assertEqual(best["scored_gpu"], 5)
        self.assertEqual(best["scored_gpus"], [5, 1])
        self.assertEqual([r["scored_gpus"] for r in rows], [[3, 0], [5, 1], [3, 0]])
        self.assertTrue(rows[-1]["duplicate"])
        self.assertEqual(rows[-1]["stage"], "determinism")
        self.assertEqual(rows[-1]["scored_gpu"], 3)
        _, rows = search([{"kl": 1}], 0, evaluate, gpus=groups[:1], se_mult=1, min_delta_nats=0)
        self.assertEqual(len(rows), 1)

    def test_disagreement_and_legacy_callbacks(self):
        def evaluate(carrier, params, gpu):
            return dict(ok=True, macro_kl=gpu[0], vram_gib=1)

        with self.assertRaisesRegex(RuntimeError, "determinism"):
            search([{}], 3, evaluate, gpus=((2, 3), (0, 1)), se_mult=1, min_delta_nats=0)
        for ids in ((2, 3), ((2,), (3,))):
            score = Mock(return_value=dict(ok=True, macro_kl=.1, vram_gib=1))
            _, rows = search([{}], 0, score, gpus=ids, se_mult=1, min_delta_nats=0)
            self.assertEqual([c.args[-1] for c in score.call_args_list], [2, 3])
            self.assertEqual([r["scored_gpu"] for r in rows], [2, 3])
            self.assertFalse(any("scored_gpus" in r for r in rows))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_rejects_unsupported_decoder_before_teacher(self):
        import torch

        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
        model.embed_tokens = torch.nn.Identity()
        with patch.object(multi, "_load_hf_config") as config, \
                patch.object(multi, "_build_empty_skeleton", return_value=model) as build, \
                patch.object(teacher, "prepare_teacher") as prepare:
            with self.assertRaisesRegex(ValueError, "lm_head"):
                tune.tune_index(self.cfg)
            config.assert_called_once_with(self.cfg.base_dir)
            build.assert_called_once_with(config.return_value, prefer_causal_lm=False, local_files_only=True)
            prepare.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                         "requires PyTorch and safetensors")
    def test_early_gpu_overflow_skips_candidate(self):
        import torch
        from safetensors.torch import save_file

        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Identity()
        model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
        model.lm_head = torch.nn.Identity()
        tpl = self.cfg.source[0]
        packed = {"model.layers.0.proj.trellis": torch.zeros(60, dtype=torch.uint8),
                  "model.layers.1.proj.trellis": torch.zeros(20, dtype=torch.uint8)}
        fixed = {"model.embed_tokens.weight": torch.zeros(20, dtype=torch.bfloat16),
                 "lm_head.weight": torch.zeros(10, dtype=torch.bfloat16)}
        entries = {key.removesuffix(".trellis"): {"kind": "dense"} for key in packed}
        save_file({**fixed, "model.layers.0.proj.weight": torch.zeros(256)}, self.cfg.base_dir / "model.safetensors")

        def check(carriers, n_layers, evaluate, *, gpus, **kwargs):
            # 140 bytes fit across two 95-byte devices, but the first requires 100.
            result = evaluate(carriers[0], {}, gpus[0])
            self.assertFalse(result["ok"])
            self.assertIn("infeasible on cuda:3", result["reason"])
            self.assertIn("100 weight bytes exceed 95", result["reason"])
            self.assertEqual(result["vram_gib"] * teacher.GIB, 140)
            raise StopIteration

        for mode in ("complete", "overlay"):
            with self.subTest(mode=mode), contextlib.ExitStack() as stack:
                cfg = replace(self.cfg, packaging_mode=mode, gpus=(3, 0))
                shard = "model-utq-L000.safetensors"
                save_file({**packed, **fixed} if mode == "complete" else packed, tpl / shard)
                manifest = dict(packaging_mode=mode, tensors=entries, shard_sha256={shard: "digest"})
                (tpl / tune.CONFIG).write_text(json.dumps(manifest))
                stack.enter_context(patch.object(multi, "_load_hf_config"))
                stack.enter_context(patch.object(multi, "_build_empty_skeleton", return_value=model))
                stack.enter_context(patch.object(tune, "base_manifest_sha256"))
                stack.enter_context(patch.object(tune, "dense_recipe"))
                stack.enter_context(patch.object(tune, "template", return_value=tpl))
                stack.enter_context(patch.object(teacher, "documents", return_value=[]))
                stack.enter_context(patch.object(teacher, "prepare_teacher", return_value=([cfg.xval], {})))
                stack.enter_context(patch.object(teacher, "available_gib", return_value=0))
                info = stack.enter_context(patch.object(torch.cuda, "mem_get_info", return_value=(100, 100)))
                score = stack.enter_context(patch.object(teacher, "score_checkpoint"))
                stack.enter_context(patch.object(tune, "search", side_effect=check))
                with self.assertRaises(StopIteration):
                    tune.tune_index(cfg)
                info.assert_called_once_with(3)
                score.assert_not_called()

    def test_optional_mtp_paths_and_counts(self):
        self.assertTrue(multi.is_optional_mtp_key("mtp.norm.weight"))
        self.assertTrue(multi.is_optional_mtp_key("model.mtp.norm.weight"))
        text = dict(num_hidden_layers=45, num_nextn_predict_layers=2)
        for cfg in (text, SimpleNamespace(**text), dict(text_config=text, num_hidden_layers=1),
                    SimpleNamespace(text_config=SimpleNamespace(**text))):
            for prefix in ("", "model.", "language_model.", "model.language_model.", "language_model.model."):
                for i in (44, 45, 46, 47):
                    key = f"{prefix}layers.{i}.proj.weight"
                    self.assertEqual(multi.is_optional_mtp_key(key, cfg), i in (45, 46), key)
            for key in ("visual.blocks.45.weight", "model.visual.layers.45.weight", "layers.45x.weight"):
                self.assertFalse(multi.is_optional_mtp_key(key, cfg))
        for value in (None, True, False, "1", 1.0, 0, -1):
            for field in text:
                cfg = dict(num_hidden_layers=1, num_nextn_predict_layers=1)
                cfg[field] = value
                self.assertFalse(multi.is_optional_mtp_key("layers.1.weight", cfg))

    def test_teacher_signature(self):
        base = self.cfg.base_dir
        for path in ("model.safetensors.index.json", "model.safetensors"):
            (base / path).write_text("{}")
        digest = teacher.teacher_signature(base, self.cfg.xval, [("doc", "text", [1, 2])], 10)
        self.assertEqual(digest, "14495c98c56aab9416e5b6490ed6d37d85323e759a026f837624c3093dfc7a1c")


class FakeCuda:
    def __init__(self):
        self.current = 7
        self.emptied = []

    def current_device(self):
        return self.current

    def set_device(self, device):
        self.current = device if isinstance(device, int) else device.index

    @contextlib.contextmanager
    def device(self, gpu):
        previous = self.current
        self.set_device(gpu)
        try:
            yield
        finally:
            self.set_device(previous)

    def empty_cache(self):
        self.emptied.append(self.current)


class ScoringTests(unittest.TestCase):
    def test_concurrent_cached_loads(self):
        # Hold the first load until the other worker tries to enter it.
        lock = teacher._LOAD_LOCK
        contended = threading.Event()
        evaluating = threading.Barrier(2, timeout=5)
        initialized = []

        class ContendedLock:
            def __enter__(self):
                if not lock.acquire(blocking=False):
                    contended.set()
                    lock.acquire()

            def __exit__(self, *args):
                lock.release()

        def load(*args, **kwargs):
            self.assertTrue(lock.locked())
            if not initialized:
                self.assertTrue(contended.wait(5), "second worker did not contend during first load")
                initialized.append(kwargs["device"])
            # Blocking here also detects accidentally serializing inference.
            return SimpleNamespace(eval=evaluating.wait)

        cuda = SimpleNamespace(device=contextlib.nullcontext, empty_cache=lambda: None)
        torch = SimpleNamespace(cuda=cuda, inference_mode=contextlib.nullcontext, bfloat16="bf16")
        with patch.dict(sys.modules, torch=torch), patch.object(hf, "load", side_effect=load) as loader, \
                patch.object(teacher, "_LOAD_LOCK", ContendedLock()), patch.object(teacher.gc, "collect"), \
                patch("utq.index._tune_search.summarize", return_value={}), ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(teacher.score_checkpoint, Path("cached"), None, g, [], []) for g in (0, 1)]
            for future in futures:
                future.result(timeout=10)
        self.assertEqual(loader.call_count, 2)
        self.assertEqual(len(initialized), 1)
        self.assertFalse(lock.locked())

    def score(self, gpu, failure=None):
        cuda = FakeCuda()
        torch = SimpleNamespace(cuda=cuda, inference_mode=contextlib.nullcontext, bfloat16="bf16", tensor=Mock())
        refs, released = [], []
        devices = (gpu,) if isinstance(gpu, int) else gpu
        logits = SimpleNamespace(device=f"cuda:{devices[-1]}")

        class Candidate:
            def __init__(self):
                if len(devices) > 1:
                    self._utq_cuda_runtimes = {
                        3: SimpleNamespace(close=lambda: released.append(cuda.current)),
                        1: SimpleNamespace(release=lambda: released.append(cuda.current)),
                    }

            def eval(self):
                pass

            def get_input_embeddings(self):
                return SimpleNamespace(weight=SimpleNamespace(device="embedding"))

            def __call__(self, inputs, use_cache):
                if failure == "forward":
                    raise ValueError("forward")
                return SimpleNamespace(logits=SimpleLogits())

        class SimpleLogits:
            def __getitem__(self, key):
                return logits

        def load(*args, **kwargs):
            if failure == "load":
                raise ValueError("load")
            obj = Candidate()
            refs.append(weakref.ref(obj))
            return obj

        with patch.dict(sys.modules, torch=torch), patch.object(hf, "load", side_effect=load) as load_fn, \
                patch.object(teacher, "full_vocab_kl", return_value=.25) as kl, \
                patch.object(teacher.gc, "collect", wraps=teacher.gc.collect) as collect:
            args = (Path("root"), Path("base"), gpu, [("a", "text", [2, 3])], ["cached"])
            if failure:
                with self.assertRaisesRegex(ValueError, failure):
                    teacher.score_checkpoint(*args)
            else:
                self.assertEqual(teacher.score_checkpoint(*args)["macro_kl"], .25)
                kl.assert_called_once_with("cached", logits)
            collect.assert_called()
            self.assertEqual(cuda.current, 7)
            self.assertEqual(cuda.emptied, list(devices))
            self.assertTrue(all(ref() is None for ref in refs))
            multi_gpu = len(devices) > 1
            self.assertCountEqual(released, devices if multi_gpu and failure != "load" else [])
            device = f"cuda:{devices[0]}"
            load_fn.assert_called_once_with(Path("root"), base_dir=Path("base"), device=device, dtype="bf16",
                                            return_tokenizer=False, **({"gpus": devices} if multi_gpu else {}))
            if failure != "load":
                torch.tensor.assert_called_once_with([[2, 3]], device="embedding" if multi_gpu else device)

    def test_cleanup(self):
        for failure in (None, "load", "forward"):
            with self.subTest(failure=failure):
                self.score((3, 1), failure)

    def test_single_device(self):
        self.score(3)
        self.score((3,))

    def test_missing_torch_precedes_gpu_validation(self):
        with patch.dict(sys.modules, torch=None), patch.object(multi, "validate_gpus") as validate:
            with self.assertRaisesRegex(ImportError, r'pip install "utq\[hf\]"'):
                hf.load("unused", gpus=[0])
            validate.assert_not_called()

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers", "safetensors")),
                         "requires Hugging Face dependencies")
    def test_conflicting_device(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            hf.load("unused", device="cuda:1", gpus=[0])

    @patch.dict(sys.modules, torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
                transformers=SimpleNamespace(AutoTokenizer=None), safetensors=SimpleNamespace(safe_open=None))
    def test_invalid_ids_and_materialization(self):
        for ids in ([], [-1], [True], ["0"], [2.5], [0, 0], [1, -1]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                hf.load("unused", gpus=ids)
        with self.assertRaisesRegex(ValueError, "materialize=False"):
            hf.load("unused", gpus=[0, 1], materialize=True)
        with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
            hf.load("unused", gpus=(0, 1))
        self.assertEqual(multi.validate_gpus([3], False), (3,))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class PlacementTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.cuda = FakeCuda()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for method in ("device", "current_device", "set_device"):
            stack.enter_context(patch.object(torch.cuda, method, getattr(self.cuda, method)))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        self.cap = stack.enter_context(patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)))

    def skeleton(self, prefix="model", count=5):
        nn = self.torch.nn
        model = nn.Module()
        decoder = model
        for part in prefix.split(".") if prefix else ():
            decoder.add_module(part, nn.Module())
            decoder = getattr(decoder, part)
        decoder.layers = nn.ModuleList(nn.Identity() for _ in range(count))
        decoder.embed_tokens = nn.Identity()
        decoder.norm = nn.Identity()
        decoder.rotary_emb = nn.Identity()
        model.lm_head = nn.Identity()
        model._no_placement_params = ["lookup.weight"]
        return model, decoder

    def test_contiguous_device_map(self):
        for prefix in ("model", "model.language_model", "language_model.model", ""):
            model, _ = self.skeleton(prefix)
            path = prefix + "." if prefix else ""
            placement = multi.Placement(model, (3, 0, 5), tied=False)

            def device(name):
                return str(placement.device_for(path + name))

            self.assertEqual([device(f"layers.{i}.mlp.weight") for i in range(5)],
                             ["cuda:3", "cuda:3", "cuda:0", "cuda:0", "cuda:5"])
            self.assertEqual(device("layers.4.lookup.weight"), "cpu")
            self.assertEqual(device("embed_tokens.weight"), "cuda:3")
            self.assertEqual(device("rotary_emb.inv_freq"), "cuda:3")
            self.assertEqual(device("norm.weight"), "cuda:5")
            self.assertEqual(str(placement.device_for("lm_head.weight")), "cuda:5")
            tied = multi.Placement(model, (3, 0), tied=True)
            self.assertEqual(str(tied.device_for("lm_head.weight")), "cuda:3")
            with self.assertRaisesRegex(ValueError, "Invalid decoder"):
                device("layers.5.weight")

    def test_fit_uses_group_order_wrappers_and_tied_head(self):
        model, _ = self.skeleton("model.language_model", count=2)
        placement = multi.Placement(model, (5, 1), tied=False)
        sizes = {"model.embed_tokens.trellis": 20, "language_model.model.layers.1.proj.scales": 15,
                 "model.hc_head.weight": 10, "model.hyper_connection_mixer.norm.weight": 5,
                 "model.norm.weight": 5, "lm_head.weight": 25, "model.layers.0.lookup.weight": 1000}
        tied = {"model.embed_tokens": dict(kind="embedding", tied_weights=True)}
        with patch.object(multi, "cuda_capacity", side_effect={5: 45, 1: 35}.__getitem__):
            self.assertIsNone(placement.infeasible_reason(sizes, tied))
            self.assertIn("cuda:1: 60 weight bytes", placement.infeasible_reason(sizes, {}))
        with patch.object(self.torch.cuda, "mem_get_info", return_value=(49, 100)):
            self.assertIn("cuda:5: 45 weight bytes exceed 44", placement.infeasible_reason(sizes, tied))

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires safetensors")
    def test_optional_mtp_payload_and_device_fit(self):
        from safetensors.torch import save_file

        model, _ = self.skeleton("model.language_model", count=45)
        placement = multi.Placement(model, (0, 1), tied=False)
        for mode in ("complete", "overlay"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                base = root / "base"
                base.mkdir()
                src = base if mode == "overlay" else root
                shard = "model.safetensors"
                hashes = {shard: "digest"} if mode == "complete" else {}
                manifest = dict(packaging_mode=mode, tensors={}, shard_sha256=hashes)
                for index, count in ((45, 1), (46, 1), (45, 0)):
                    text = dict(num_hidden_layers=45, num_nextn_predict_layers=count)
                    (src / "config.json").write_text(json.dumps(dict(text_config=text)))
                    key = f"model.language_model.layers.{index}.proj.weight"
                    save_file({"model.layers.0.proj.weight": self.torch.zeros(24),
                               "model.layers.44.proj.weight": self.torch.zeros(8),
                               "mtp.norm.weight": self.torch.zeros(64), key: self.torch.zeros(64)}, src / shard)
                    sizes = {}
                    payload = measure_payload(root, base, manifest=manifest, tensor_bytes=sizes)
                    self.assertEqual(payload, measure_payload(root, base, manifest=manifest))
                    with patch.object(multi, "cuda_capacity", return_value=96):
                        if index == 45 and count == 1:
                            self.assertEqual(payload, (128, 128))
                            self.assertEqual(sizes, {
                                "model.layers.0.proj.weight": 96, "model.layers.44.proj.weight": 32,
                            })
                            self.assertIsNone(placement.infeasible_reason(sizes, {}))
                        else:
                            with self.assertRaisesRegex(ValueError, "Invalid decoder layer path"):
                                placement.infeasible_reason(sizes, {})

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires safetensors")
    def test_optional_mtp_passthrough(self):
        from safetensors.torch import save_file

        torch = self.torch
        model, _ = self.skeleton("model.language_model", count=45)
        placement = multi.Placement(model, (0, 1), tied=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.safetensors"
            for index, count in ((45, 1), (46, 1), (45, 0)):
                text = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=count)
                cfg = SimpleNamespace(text_config=text)
                stem = f"model.language_model.layers.{index}.proj"
                key = stem + ".weight"
                part = stem + ".shard_0.weight"
                scale = stem + ".weight_scale_inv"
                save_file({key: torch.ones(1), part: torch.ones(1), scale: torch.ones(1)}, path)
                for devices in (None, placement):
                    for sharded in (False, True):
                        with self.subTest(index=index, count=count, multi=bool(devices), sharded=sharded):
                            keys = {} if sharded else {key: path, scale: path}
                            groups = {stem: [(0, part, path)]} if sharded else {}
                            expected = contextlib.nullcontext()
                            if index >= 45 + count:
                                error = ValueError if devices and not sharded else KeyError
                                expected = self.assertRaisesRegex(error, f"layers[.]{index}[.]")
                            with expected:
                                loader._load_passthrough_weights(
                                    model, keys, groups, dev=torch.device("cpu"), out_dtype=torch.float32,
                                    map_name=str, is_text_only_model=False, has_overlay=False,
                                    placement=devices, hf_cfg=cfg,
                                )

    def test_moe_uses_resolved_module_device(self):
        model, _ = self.skeleton("model.language_model")
        placement = multi.Placement(model, (3, 0), tied=False)
        placement.runtimes = {3: "first", 0: "last"}
        raw = "model.layers.0.ffn.experts"
        resolved = "model.language_model.layers.0.mlp.experts"
        with patch.object(placement, "device_for", return_value=placement.last) as device_for, \
                patch.object(multi, "swap_hf_moe_modules") as swap:
            placement.swap_moe(model, Path("dir"), "first", {raw: {}}, {raw: 0},
                               resolve_target_fn=lambda m, name: (resolved, m))
        device_for.assert_called_once_with(resolved)
        self.assertEqual(swap.call_args.args[2], "last")
        self.assertEqual(swap.call_args.args[4], {raw: 0})

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_boundary_preserves_mapping_types(self):
        from transformers.modeling_outputs import BaseModelOutput

        torch = self.torch
        block = torch.nn.Identity()
        multi._attach_boundary(block, torch.device("meta"))
        value = BaseModelOutput(last_hidden_state=torch.ones(2), hidden_states=(torch.ones(1),))
        original = OrderedDict([("states", value), ("flag", True)])
        moved = block(original)
        self.assertIsInstance(moved, OrderedDict)
        self.assertEqual(list(moved), list(original))
        self.assertIsInstance(moved["states"], BaseModelOutput)
        self.assertIs(moved["states"].last_hidden_state, moved["states"]["last_hidden_state"])
        self.assertTrue(moved["states"].last_hidden_state.is_meta)
        self.assertTrue(moved["states"].hidden_states[0].is_meta)
        self.assertFalse(original["states"].last_hidden_state.is_meta)

    def check_split_forward(self, family, post):
        if not importlib.util.find_spec("transformers"):
            self.skipTest("requires Transformers")
        import transformers

        torch = self.torch
        arch = family + ("ForConditionalGeneration" if family == "Glm5Next" else "ForCausalLM")
        if not hasattr(transformers, arch):
            self.skipTest(f"{arch} unavailable in this Transformers version")
        common = dict(
            vocab_size=128, pad_token_id=0, bos_token_id=1, eos_token_id=2, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=2, max_position_embeddings=128, num_experts_per_tok=1, moe_intermediate_size=32,
            tie_word_embeddings=False,
        )
        if family == "Qwen4Moe":
            cfg = transformers.Qwen4MoeTextConfig(
                **common, num_key_value_heads=1, num_experts=2, hc_lowrank=16, head_dim=32,
                linear_num_key_heads=2, linear_num_value_heads=2, linear_value_head_dim=32, linear_key_head_dim=32,
                shared_expert_intermediate_size=32, layer_types=["linear_attention"] * 2,
            )
        elif family == "DeepseekV4":
            cfg = transformers.DeepseekV4Config(
                **common, n_routed_experts=2, num_key_value_heads=1, q_lora_rank=32, o_lora_rank=32,
                head_dim=32, o_groups=1, layer_types=["sliding_attention"] * 2, mlp_layer_types=["moe"] * 2,
            )
        else:
            cfg = transformers.Glm5NextConfig(
                text_config=dict(
                    **common, intermediate_size=128, n_routed_experts=2, num_key_value_heads=2,
                    mlp_layer_types=["dense"] * 2, layer_types=["linear_attention"] * 2, indexer_types=["none"] * 2,
                    linear_head_dim=32, linear_num_heads=2, q_lora_rank=32, kv_lora_rank=32,
                    v_head_dim=32, qk_nope_head_dim=32,
                ),
                vision_config=dict(depth=1, hidden_size=64, num_heads=4, intermediate_size=128,
                                   out_hidden_size=64, projection_intermediate_size=128),
            )
        cfg._attn_implementation = "eager"
        cfg._experts_implementation = "batched_mm"
        with patch.object(torch.cuda, "is_available", return_value=False), torch.no_grad():
            model = getattr(transformers, arch)(cfg).eval()
            decoder = getattr(model.model, "language_model", model.model)
            self.assertEqual(hasattr(decoder, "norm"), family != "Qwen4Moe")
            placement = multi.Placement(model, (3, 1), tied=False)
            self.assertEqual(placement.device_for(placement.parent + post), placement.last)
            placement.first, placement.last = torch.device("cpu"), torch.device("meta")
            placement.layer_devices = (placement.first, placement.last)
            decoder.layers[1].to("meta")
            getattr(decoder, post).to("meta")
            if hasattr(decoder, "norm"):
                decoder.norm.to("meta")
            model.lm_head.to("meta")
            placement.finish(model)
            seen = []

            def observe(module, args):
                seen.append(args[0].device.type)

            for module in (*decoder.layers, getattr(decoder, post), model.lm_head):
                module.register_forward_pre_hook(observe)
            for child in decoder.children():
                self.assertTrue(child._forward_pre_hooks)
            logits = model(torch.tensor([[3, 4, 5]]), use_cache=False).logits
            self.assertEqual(seen, ["cpu", "meta", "meta", "meta"])
            self.assertTrue(logits.is_meta)
            self.assertEqual(tuple(logits.shape), (1, 3, 128))
            self.assertEqual(self.cuda.current, 7)

    def test_qwen4_moe_split_forward(self):
        self.check_split_forward("Qwen4Moe", "hyper_connection_mixer")

    def test_deepseek_v4_split_forward(self):
        self.check_split_forward("DeepseekV4", "hc_head")

    def test_glm5_next_split_forward(self):
        self.check_split_forward("Glm5Next", "hc_head")

    def test_passthrough_tie_and_no_spill(self):
        model, decoder = self.skeleton()
        decoder.embed_tokens.weight = self.torch.nn.Parameter(self.torch.empty((2, 3), device="meta"))
        model.lm_head.weight = decoder.embed_tokens.weight
        placement = multi.Placement(model, (1, 3), tied=False)
        decoder.embed_tokens.weight = self.torch.nn.Parameter(self.torch.empty((2, 3), device="meta"))
        placement.finish(model)
        self.assertIs(model.lm_head.weight, decoder.embed_tokens.weight)
        self.assertTrue(placement.tied)
        decoder.layers[3].weight = self.torch.nn.Parameter(self.torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "layers.3.weight on cuda:3, found cpu"):
            placement.finish(model)
        with self.assertRaisesRegex(ValueError, "at least one decoder"):
            multi.Placement(self.skeleton(count=1)[0], (1, 3), tied=False)
        with self.assertRaisesRegex(RuntimeError, "decoder layers"):
            multi.Placement(self.torch.nn.Module(), (1, 3), tied=False)

    def test_wrapped_tied_head_reuses_embedding_handle(self):
        model, decoder = self.skeleton("language_model.model")
        model.language_model.lm_head = model.lm_head
        del model.lm_head
        runtime = SimpleNamespace(has_roofline_dense_api=False)
        embed = decoder.embed_tokens
        embed._runtime, embed._proj_handle = runtime, 12
        embed.embedding_dim, embed.num_embeddings = 32, 64
        embed.padded_d, embed.padded_v = 128, 128
        embed.rate_x2, embed.codebook_id = 8, 2

        class Head(self.torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.args = kwargs

            def forward(inner):
                return self.cuda.current

        placement = multi.Placement(model, (3, 1), tied=True)
        self.assertTrue(placement.bind_tied(
            model, Path("root"), (placement.embed, {"shard": "embedding"}), cuda_rt=runtime,
            get_submodule=loader._get_submodule, set_submodule=loader._set_submodule, map_name=lambda name: name,
            embed_cls=type(embed), linear_cls=Head,
        ))
        placement.finish(model)
        head = model.language_model.lm_head
        self.assertIs(head.args["runtime"], runtime)
        self.assertEqual(head.args["proj_handle"], 12)
        self.assertEqual(head(), 3)
        self.assertEqual(self.cuda.current, 7)

    def test_boundary_moves_nested_inputs_and_restores_device(self):
        torch = self.torch
        cuda = self.cuda

        class Block(torch.nn.Module):
            def forward(self, hidden, *, positions, mask, fail):
                if fail:
                    raise ValueError("forward")
                return cuda.current, hidden, positions, mask

        block = Block()
        multi._attach_boundary(block, torch.device("cuda:3"))
        tensors = [Mock(spec=torch.Tensor) for _ in range(4)]
        hidden, cos, sin, mask = tensors
        kwargs = dict(positions=(cos, sin), mask=[{"mask": mask, "flag": None}])
        result = block(hidden, **kwargs, fail=False)
        self.assertEqual(result, (3, hidden.to.return_value, (cos.to.return_value, sin.to.return_value),
                                  [{"mask": mask.to.return_value, "flag": None}]))
        self.assertIs(kwargs["mask"][0]["mask"], mask)
        for tensor in tensors:
            tensor.to.assert_called_once_with(device=torch.device("cuda:3"))
        self.assertEqual(cuda.current, 7)
        with self.assertRaisesRegex(ValueError, "forward"):
            block(hidden, **kwargs, fail=True)
        self.assertEqual(cuda.current, 7)
        hidden.to.side_effect = RuntimeError("copy")
        with self.assertRaisesRegex(RuntimeError, "copy"):
            block(hidden, **kwargs, fail=False)
        self.assertEqual(cuda.current, 7)

    def test_moe_groups_and_runtime_failures(self):
        model, _ = self.skeleton()
        placement = multi.Placement(model, (3, 0), tied=False)
        first = Mock()
        with patch.object(multi, "UtqCudaRuntime", side_effect=[first, RuntimeError("init")]):
            with self.assertRaisesRegex(RuntimeError, "init"):
                placement.open_runtimes(None, True)
        first.close.assert_called_once_with()
        self.assertEqual(self.cuda.current, 7)
        placement.runtimes = {3: "first", 0: "last"}
        indices = {f"model.layers.{i}.mlp.experts": i for i in (0, 2, 4)}
        groups = {key: {} for key in indices}
        with patch.object(multi, "swap_hf_moe_modules") as swap:
            placement.swap_moe(model, Path("dir"), "first", groups, indices, prefill_threshold=12)
        self.assertEqual(swap.call_count, 2)
        for c, runtime, layers in zip(swap.call_args_list, ("first", "last"), ([0, 2], [4])):
            self.assertEqual(c.args[2], runtime)
            self.assertEqual(list(c.args[4].values()), layers)
            self.assertEqual(c.args[3].keys(), c.args[4].keys())
            self.assertEqual(c.kwargs["prefill_threshold"], 12)
        self.assertEqual(self.cuda.current, 7)
        with patch.object(self.torch.cuda, "device_count", return_value=1):
            with self.assertRaisesRegex(ValueError, "Invalid CUDA device"):
                multi.validate_gpus([1], False)
        self.cap.side_effect = [(9, 0), (7, 5)]
        with self.assertRaisesRegex(RuntimeError, "cuda:0"):
            multi.validate_gpus([3, 0], False)

    @unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("transformers"),
                         "requires Hugging Face dependencies")
    def test_load_routes_shards_and_hooks_replacements(self):
        from utq.hf.embedding import UTQEmbedding
        from utq.hf.linear import UTQLinear

        torch = self.torch
        model, decoder = self.skeleton()
        decoder.layers[3].proj = torch.nn.Identity()
        devices = []

        class Record(torch.nn.Module):
            def forward(inner, x):
                devices.append(self.cuda.current)
                return x

        decoder.layers[3].forward = Record().forward
        decoder.norm = Record()
        cfg = {"tensors": {
            name: dict(kind=kind, shard="weights", codebook_id=2, bpw_x2=8)
            for name, kind in (("model.embed_tokens", "embedding"), ("model.layers.3.proj", "dense"),
                               ("lm_head", "dense"))
        }}
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            (root / "utq_config.json").write_text(json.dumps(cfg))
            (root / "model.safetensors.index.json").write_text("{}")
            (root / "weights").touch()
            stack.enter_context(patch.object(loader, "verify_utq_dir", return_value={"packaging_mode": "complete"}))
            stack.enter_context(patch.object(loader, "_load_hf_config", return_value=SimpleNamespace()))
            stack.enter_context(patch.object(loader, "_build_empty_skeleton", return_value=model))
            runtimes = {g: SimpleNamespace(device_id=g, has_embed_lookup_api=True) for g in (3, 1)}
            create = stack.enter_context(patch.object(multi, "UtqCudaRuntime", side_effect=list(runtimes.values())))
            dense = stack.enter_context(patch.object(UTQLinear, "from_cuda_shard", side_effect=[Record(), Record()]))
            embed = stack.enter_context(patch.object(UTQEmbedding, "from_cuda_shard", return_value=Record()))
            result = hf.load(root, gpus=[3, 1], return_tokenizer=False, runtime_lib="runtime", auto_build_cuda=False)
        self.assertIs(result, model)
        self.assertEqual(self.cap.call_args_list, [call(3), call(1)])
        expected = [call(device_id=g, so_path="runtime", auto_build=False) for g in (3, 1)]
        self.assertEqual(create.call_args_list, expected)
        self.assertEqual(model._utq_cuda_runtimes, runtimes)
        self.assertIs(model._utq_cuda_runtime, runtimes[3])
        self.assertIs(embed.call_args.args[0], runtimes[3])
        self.assertEqual([c.args[0] for c in dense.call_args_list], [runtimes[1], runtimes[1]])
        for module in (decoder.embed_tokens, decoder.layers[3], decoder.norm, model.lm_head):
            module(None)
        self.assertEqual(devices, [3, 1, 1, 1])
        self.assertEqual(self.cuda.current, 7)
