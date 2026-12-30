# SPDX-License-Identifier: Apache-2.0
"""Offline calibration placement, decoder discovery and release guard tests."""
import argparse
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from utq._cli_util import CliUsageError
from utq._core.env import temporary_env
from utq.adapters.hf_generic import HfGenericAdapter
from utq.calibrate.data import _build_multi_gpu_max_memory, _load_hf_model
from utq.cli.convert_pv import preflight_pv_staging_dirs
from utq.cli.parsers_tune import add_pv_tune_flags
from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESERVE = "UTQ_CALIBRATE_HESSIAN_RESERVE_MIB"


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.free = {0: 24, 1: 80, 2: 32}
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 3
        self.cuda.mem_get_info.side_effect = lambda gid: (self.free[gid] << 30, 96 << 30)
        fake_torch = SimpleNamespace(cuda=self.cuda, bfloat16=object())
        self.load = Mock()
        tf = SimpleNamespace(AutoTokenizer=Mock(), AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **kw: None),
                             AutoModelForCausalLM=SimpleNamespace(from_pretrained=self.load))
        modules = patch.dict(sys.modules, torch=fake_torch, transformers=tf)
        modules.start()
        self.addCleanup(modules.stop)
        accelerate = patch("utq.calibrate.data.importlib.util.find_spec", return_value=object())
        accelerate.start()
        self.addCleanup(accelerate.stop)

    def load_kwargs(self, ids, reserve, stream=False):
        with temporary_env({RESERVE: reserve}):
            _load_hf_model(ROOT, ids[0], gpus=ids, stream_layers=stream)
        return self.load.call_args.kwargs

    def test_balanced_requests_only_selected_devices(self):
        kwargs = self.load_kwargs([2, 0], "4096")
        self.assertEqual(kwargs["device_map"], "balanced")
        self.assertEqual(kwargs["max_memory"], {0: "14336MiB", 2: "22528MiB"})
        kwargs = self.load_kwargs([1, 2], "4096")
        self.assertEqual(kwargs["max_memory"], {1: "67993MiB", 2: "22528MiB"})
        for reserve in ("", "0"):
            kwargs = self.load_kwargs([0, 2], reserve)
            self.assertEqual(kwargs["device_map"], "auto")
            self.assertEqual(kwargs["max_memory"], {0: "21626MiB", 2: "28835MiB"})

    def test_equal_reserve_on_two_and_four_gpus(self):
        self.cuda.device_count.return_value = 4
        self.free = dict.fromkeys(range(4), 80)
        for ids in ([3, 1], [2, 1, 0, 3]):
            with self.subTest(ids=ids):
                kwargs = self.load_kwargs(ids, "4096")
                self.assertEqual(kwargs["device_map"], "balanced")
                self.assertEqual(kwargs["max_memory"], dict.fromkeys(ids, "67993MiB"))

    def test_secondary_gpu_reserve_floor(self):
        self.free[2] = 11
        kwargs = self.load_kwargs([1, 2], "4096")
        self.assertEqual(kwargs["max_memory"][2], "1024MiB")
        with self.assertRaisesRegex(RuntimeError, "GPU 2.*UTQ_CALIBRATE_HESSIAN_RESERVE_MIB"):
            self.load_kwargs([1, 2], "4097")

    def test_single_gpu_and_stream_ignore_reserve(self):
        single = self.load_kwargs([2], "invalid")
        self.assertEqual(single["device_map"], {"": 2})
        streamed = self.load_kwargs([2], "invalid", stream=True)
        self.assertEqual(streamed["device_map"], {"": "cpu"})
        self.assertTrue(streamed["low_cpu_mem_usage"])
        for kwargs in (single, streamed):
            self.assertNotIn("max_memory", kwargs)
        self.cuda.mem_get_info.assert_not_called()

    def test_invalid_or_unavailable_reserve_fails_before_loading_weights(self):
        with self.assertRaisesRegex(ValueError, RESERVE):
            self.load_kwargs([0, 1], "-1")
        with self.assertRaisesRegex(RuntimeError, "GPU 0.*UTQ_CALIBRATE_HESSIAN_RESERVE_MIB"):
            self.load_kwargs([0, 1], "18432")
        self.free[2] = 1
        with self.assertRaises(RuntimeError) as ctx:
            self.load_kwargs([0, 2], "1024")
        self.assertIn("GPU 2", str(ctx.exception))
        self.assertIn(RESERVE, str(ctx.exception))
        with self.assertRaisesRegex(ValueError, "out of range"):
            _build_multi_gpu_max_memory([0, 3], hessian_reserve_mib=512)
        self.load.assert_not_called()

    def test_unset_reserve_preserves_1024_mib_auto_floor(self):
        self.cuda.mem_get_info.side_effect = lambda gid: (
            (int(0.5 * (1 << 30)) if gid == 1 else (self.free[gid] << 30)),
            96 << 30,
        )
        for reserve in ("", "0"):
            with self.subTest(reserve=reserve):
                kwargs = self.load_kwargs([0, 1], reserve)
                self.assertEqual(kwargs["device_map"], "auto")
                self.assertEqual(kwargs["max_memory"], {0: "21626MiB", 1: "1024MiB"})
        self.assertEqual(_build_multi_gpu_max_memory([0, 1]), {0: "21626MiB", 1: "1024MiB"})


class ReleaseGuards(unittest.TestCase):
    def test_documented_release_tags(self):
        from utq.pack.constants import UTQ_EQUIVALENT_ENCODER_TAG_GROUPS

        _, cuda, metal = UTQ_EQUIVALENT_ENCODER_TAG_GROUPS
        for name in ("reproducibility.md", "verification.md"):
            doc = (ROOT / "docs" / name).read_text(encoding="utf-8")
            release = [line for line in doc.splitlines() if "0.3.0" in line and cuda[-1] in line]
            self.assertEqual(len(release), 1, name)
            self.assertIn(metal[-1], release[0])
            self.assertNotIn("7e12be8e8d20", doc)

    def test_pre_pv_help_and_strict_destination(self):
        parser = argparse.ArgumentParser()
        add_pv_tune_flags(parser)
        help_text = " ".join(parser.format_help().split())
        self.assertIn("destination to be unused before encoding", help_text)
        self.assertIn("baseline is preserved by default", help_text)
        self.assertFalse(parser.parse_args([]).keep_pre_pv)
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "out"
            baseline = out.with_suffix(".pre-pv")
            baseline.mkdir()
            marker = baseline / "original"
            marker.write_text("saved")
            preflight_pv_staging_dirs(out)
            with self.assertRaisesRegex(CliUsageError, "non-empty"):
                preflight_pv_staging_dirs(out, keep_pre_pv=True)
            self.assertEqual(marker.read_text(), "saved")

    def test_default_and_strict_reject_pre_pv_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "out"
            target = out.with_name("target")
            out.with_suffix(".pre-pv").symlink_to(target, target_is_directory=True)
            for exists in (False, True):
                if exists:
                    target.mkdir()
                for strict in (False, True):
                    with self.assertRaisesRegex(CliUsageError, "symlink"):
                        preflight_pv_staging_dirs(out, keep_pre_pv=strict)
                self.assertEqual(target.exists(), exists)

    def test_extra_layer_gate_does_not_change_ungated_decoder(self):
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            (base / "config.json").write_text('{"num_hidden_layers":1}')
            names = ["model.layers.0.mlp.up_proj", "model.layers.0.mlp.down_proj", "model.layers.1.mlp.gate_proj"]
            specs = [TensorWriteSpec(name + ".weight", "F32", [4, 4], bytes(64)) for name in names]
            write_aligned_safetensors_streaming(base / "model.safetensors", specs)
            adapter = HfGenericAdapter(base, scope="dense")
            self.assertEqual(adapter.layer_indices(), [0])
            with patch.object(adapter.index, "load_dequant_f32", return_value=SimpleNamespace(ndim=2)):
                self.assertEqual({t.prefix for t in adapter.iter_quant_targets(0)}, set(names[:2]))
                adapter.config["num_hidden_layers"] = 2
                with self.assertRaisesRegex(ValueError, "incomplete split"):
                    list(adapter.iter_quant_targets(0))

    def test_macos_wheel_tag_isolation_in_build_script(self):
        script = (ROOT / "scripts" / "build_wheels.sh").read_text(encoding="utf-8")
        src_pos = script.index('src_mtag="$(')
        compile_pos = script.index("Compiling Metal 3.2 + Metal 4.0 runtime")
        self.assertLess(src_pos, compile_pos, "src_mtag must be computed before bundling _libs binaries")
        self.assertIn("target_grp = next((g for g in groups if src_mtag in g), None)", script)
        self.assertIn("new_grp = [src_mtag] if mtag == src_mtag else [src_mtag, mtag]", script)
        self.assertIn("leaked into legacy groups[0]", script)
        self.assertIn("assert encoder_tags_equivalent([enc_tag, src_mtag])", script)
        self.assertIn('assert not encoder_tags_equivalent([enc_tag, "237a5d4de1e0"])', script)
        self.assertIn('assert not encoder_tags_equivalent([enc_tag, "5c606fa222bd"])', script)
