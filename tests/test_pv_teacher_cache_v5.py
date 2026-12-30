# SPDX-License-Identifier: Apache-2.0
"""Teacher identity, preflight and programmatic PV route guards."""
import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from utq.pv_tuning import runner
from utq.pv_tuning._teacher_cache import _teacher_logits_cache_key
from utq.pv_tuning.config import PVTuningConfig, Stage2Config

try:
    import numpy  # noqa: F401
    import torch
except ImportError:
    torch = None


def _model(path, version="1"):
    def serialize(use_diff):
        return json.dumps({
            "_name_or_path": str(path), "text_config": {"name_or_path": str(path)},
            "transformers_version": version, "vocab_size": 8,
        })
    config = SimpleNamespace(_name_or_path=str(path), vocab_size=8, to_json_string=serialize)
    return SimpleNamespace(config=config, name_or_path=str(path))


def _key(path, version="1", batches=None):
    return _teacher_logits_cache_key(path, "corpus", 2, 3, 42, 2, 1, teacher_model=_model(path, version),
                                     batches=batches)


class TeacherCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.base = self.root / "base"
        self.ckpt = self.root / "checkpoint"
        self.ckpt.mkdir()
        self.other = self.root / "mirror"
        for folder in (self.base, self.other):
            folder.mkdir()
            (folder / "model.safetensors").write_bytes(b"abc")
            (folder / "config.json").write_text('{"vocab_size": 8}')
            (folder / "tokenizer.json").write_text("{}")
        self.kw = dict(checkpoint=self.ckpt, base_model=self.base, corpus=self.root / "docs",
                       out_dir=self.root / "out", cal_docs=2, cal_len=3,
                       config=PVTuningConfig(stage2=Stage2Config(top_k_logits=2)))

    def test_content_identity(self):
        original = _key(self.base)
        self.assertIsNotNone(original)
        self.assertEqual(original, _key(self.other))
        self.assertNotEqual(original, _key(self.other, version="2"))
        for name, contents in (
            ("model.safetensors", b"abd"),
            ("tokenizer.json", b"{ }"),
            ("config.json", b"{}"),
            ("adapter_config.json", b'{"r": 8}'),
        ):
            with self.subTest(name=name):
                had_file = (self.base / name).exists()
                (self.other / name).write_bytes(contents)
                self.assertNotEqual(original, _key(self.other))
                if had_file:
                    (self.other / name).write_bytes((self.base / name).read_bytes())
                else:
                    (self.other / name).unlink()

        (self.base / "modeling_x.py").write_text("SCALE = 1\n", encoding="utf-8")
        (self.other / "modeling_x.py").write_text("SCALE = 1\n", encoding="utf-8")
        with_py = _key(self.base)
        self.assertIsNotNone(with_py)
        self.assertNotEqual(original, with_py)
        self.assertEqual(with_py, _key(self.other))
        (self.other / "modeling_x.py").write_text("SCALE = 2\n", encoding="utf-8")
        self.assertNotEqual(with_py, _key(self.other))
        (self.other / "modeling_x.py").write_text("SCALE = 1\n", encoding="utf-8")

        pkg_base = self.base / "pkg"
        pkg_other = self.other / "pkg"
        pkg_base.mkdir()
        pkg_other.mkdir()
        (pkg_base / "helper.py").write_text("X = 1\n", encoding="utf-8")
        with_nested = _key(self.base)
        self.assertNotEqual(with_py, with_nested)
        (pkg_other / "helper.py").write_text("X = 2\n", encoding="utf-8")
        self.assertNotEqual(with_nested, _key(self.other))
        (pkg_other / "helper.py").write_text("X = 1\n", encoding="utf-8")
        self.assertEqual(with_nested, _key(self.other))

        outside = self.root / "outside.py"
        outside.write_text("Z = 1\n", encoding="utf-8")
        (self.other / "escape.py").symlink_to(outside)
        self.assertIsNone(_key(self.other))

    def test_indexed_weights_across_mounts(self):
        for root in (self.base, self.other):
            (root / "shards").mkdir()
            (root / "model.safetensors").rename(root / "shards/model.safetensors")
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"layer.weight": "shards/model.safetensors"},
            }))
        key = _key(self.base)
        self.assertIsNotNone(key)
        self.assertEqual(key, _key(self.other))
        self.assertNotEqual(key, _key(self.other, version="2"))
        (self.other / "shards/model.safetensors").write_bytes(b"abx")
        self.assertNotEqual(key, _key(self.other))

    def test_local_metadata_without_weights_cannot_use_revision_as_identity(self):
        (self.base / "model.safetensors").unlink()
        model = _model(self.base)
        model._commit_hash = "pinned"
        self.assertIsNone(_teacher_logits_cache_key(self.base, "corpus", 2, 3, 42, 2, 1, teacher_model=model))

    def test_remote_requires_revision(self):
        self.assertIsNone(_key("example/teacher"))
        model = _model("example/teacher")

        def key(revision):
            model._commit_hash = revision
            return _teacher_logits_cache_key("example/teacher", "corpus", 2, 3, 42, 2, 1, teacher_model=model)

        self.assertIsNotNone(key("one"))
        self.assertNotEqual(key("one"), key("two"))

    @unittest.skipIf(torch is None, "requires numpy and torch")
    def test_unpinned_remote_existing_cache_error_guides_user(self):
        batches = [torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])]
        rt = runner.LoadedPVRuntime(_model("example/teacher"), [object()], "model.layers", batches, "corpus")
        cache = self.root / "remote_teacher.pt"
        cache.write_bytes(b"placeholder")
        kw = dict(self.kw, base_model="example/teacher")
        with patch.object(runner, "run_stage1_block_pv", side_effect=AssertionError("entered Stage 1")) as spy:
            for overwrite in (False, True):
                with self.subTest(overwrite=overwrite):
                    with self.assertRaisesRegex(runner.PVGuardError, "remove --teacher-logits-cache"):
                        runner.run_pv_pipeline(
                            mode="run", teacher_logits_cache=cache, overwrite=overwrite,
                            runtime_loader=lambda *a, **kw: rt, quiet=True, no_tui=True, **kw,
                        )
                    spy.assert_not_called()

    def test_programmatic_guards(self):
        loader = Mock()
        for projection in ("self_attn.qkv_proj", "mlp.gate_up_proj"):
            tensors = {f"model.layers.0.{projection}": {}}
            (self.ckpt / "utq_config.json").write_text(json.dumps({"tensors": tensors}))
            with self.assertRaisesRegex(ValueError, "PV-Tuning does not support"):
                runner.build_pv_plan(subcommand="run", **self.kw)
            with self.assertRaisesRegex(ValueError, "PV-Tuning does not support"):
                runner.run_pv_pipeline(mode="run", runtime_loader=loader, **self.kw)
            loader.assert_not_called()

    @unittest.skipIf(torch is None, "requires numpy and torch")
    def test_preflight_before_first_layer(self):
        batches = [torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])]
        rt = runner.LoadedPVRuntime(_model(self.base), [object()], "model.layers", batches, "corpus")
        cache = self.root / "teacher.pt"
        key = _key(self.other, batches=batches)
        vals = torch.zeros((1, 3, 2), dtype=torch.float16)
        ids = torch.zeros_like(vals, dtype=torch.int32)
        item = (vals, ids, 8, 2)

        def run():
            runner.run_pv_pipeline(mode="run", teacher_logits_cache=cache, runtime_loader=lambda *a, **kw: rt,
                                   quiet=True, no_tui=True, **self.kw)

        with patch.object(runner, "run_stage1_block_pv", side_effect=AssertionError("entered Stage 1")) as spy:
            for case, digest, items in (
                ("key", "old", [item, item]),
                ("order", _key(self.other, batches=batches[::-1]), [item, item]),
                ("count", key, [item]),
                ("shape", key, [item, (vals[:, :2], ids[:, :2], 8, 2)]),
                ("values", key, [(vals.float(), ids, 8, 2), item]),
                ("indices", key, [item, (vals, ids.long(), 8, 2)]),
                ("vocab", key, [(vals, ids, 9, 2), item]),
                ("top_k", key, [item, (vals[..., :1], ids[..., :1], 8, 1)]),
            ):
                with self.subTest(case=case):
                    torch.save({"cache_key": digest, "items": items}, cache)
                    with self.assertRaisesRegex(runner.PVGuardError, "cache mismatch"):
                        run()
                    spy.assert_not_called()
            torch.save({"cache_key": key, "items": [item, item]}, cache)
            with patch.object(runner, "_MAX_TEACHER_LOGITS_CACHE_BYTES", 71):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    run()
                spy.assert_not_called()
            with self.assertRaisesRegex(AssertionError, "entered Stage 1"):
                run()
            spy.assert_called_once()

    @unittest.skipIf(torch is None, "requires numpy and torch")
    def test_corrupt_cache_fails_cleanly_and_overwrite_recovers(self):
        batches = [torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])]
        rt = runner.LoadedPVRuntime(_model(self.base), [object()], "model.layers", batches, "corpus")
        cache = self.root / "corrupt.pt"
        key = _key(self.other, batches=batches)
        vals = torch.zeros((1, 3, 2), dtype=torch.float16)
        ids = torch.zeros_like(vals, dtype=torch.int32)
        valid = self.root / "valid.pt"
        torch.save({"cache_key": key, "items": [(vals, ids, 8, 2), (vals, ids, 8, 2)]}, valid)
        truncated = valid.read_bytes()[: max(1, valid.stat().st_size // 2)]

        def run(overwrite):
            runner.run_pv_pipeline(
                mode="run", teacher_logits_cache=cache, overwrite=overwrite,
                runtime_loader=lambda *a, **kw: rt, quiet=True, no_tui=True, **self.kw,
            )

        for case, payload in (
            ("garbage", b"not a torch file"),
            ("empty", b""),
            ("truncated", truncated),
        ):
            with self.subTest(case=case):
                cache.write_bytes(payload)
                with patch.object(runner, "run_stage1_block_pv", side_effect=AssertionError("entered Stage 1")) as spy:
                    with self.assertRaisesRegex(runner.PVGuardError, "cache mismatch"):
                        run(overwrite=False)
                    spy.assert_not_called()
                    with self.assertRaisesRegex(AssertionError, "entered Stage 1"):
                        run(overwrite=True)
                    spy.assert_called_once()

        cache.write_bytes(b"placeholder")
        for exc in (KeyError("corrupt"), AttributeError("bad")):
            with self.subTest(exc=type(exc).__name__):
                with (
                    patch.object(torch, "load", side_effect=exc),
                    patch.object(runner, "run_stage1_block_pv", side_effect=AssertionError("entered Stage 1")) as spy,
                ):
                    with self.assertRaisesRegex(runner.PVGuardError, "cache mismatch"):
                        run(overwrite=False)
                    spy.assert_not_called()
                    with self.assertRaisesRegex(AssertionError, "entered Stage 1"):
                        run(overwrite=True)
                    spy.assert_called_once()
