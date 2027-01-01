# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for signed group-64 PLE storage, repackaging, and row selection."""
from __future__ import annotations

from contextlib import nullcontext, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_utq_pv_ple import _PLE_PFX, _build_ple_roundtrip_fixture, _write_unaligned_safetensors

from utq._core.paths import read_safetensors_header
from utq.index.aux_repack import dequantize_int8_gs64_np, stage_int8_ple_shards
from utq.pack import finalize_utq_dir, verify_utq_dir
from utq.pack.repackage_ple import repackage_ple_checkpoint

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _read_pair(path, key):
    import numpy as np

    hdr, start, _ = read_safetensors_header(path)
    assert start % 16384 == 0
    assert json.loads(hdr["__metadata__"]["required_features_json"]) == ["int8_ple_gs64"]

    def read(name, wire, dtype):
        info = hdr[name]
        assert info["dtype"] == wire
        a, b = info["data_offsets"]
        with path.open("rb") as fh:
            fh.seek(start + a)
            return np.frombuffer(fh.read(b - a), dtype).reshape(info["shape"])

    return read(key, "I8", "i1"), read(key + "_scale", "F16", "<f2")


@unittest.skipUnless(HAS_NUMPY, "requires numpy")
class TestInt8PLE(unittest.TestCase):
    def test_sharded_bf16_and_fp8_repackage(self):
        from utq.index._tune_pack import measure_payload_breakdown

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, donor, ckpt = _build_ple_roundtrip_fixture(root)
            finalize_utq_dir(ckpt, complete_from=base, ple_dir=base)
            fp8 = root / "fp8"
            repackage_ple_checkpoint(ckpt, fp8, ple_dir=donor)
            for src in (ckpt, fp8):
                dst = root / (src.name + "_int8")
                repackage_ple_checkpoint(src, dst, ple_quant="int8_gs64", max_shard_bytes=530, verify_hashes=True)
                result = verify_utq_dir(dst, strict_align=True, verify_hashes=True)
                self.assertEqual(result["min_reader_version"], 1)
                cfg = json.loads((dst / "utq_config.json").read_text())
                model = json.loads((dst / "config.json").read_text())
                for doc in (cfg, model["quantization_config"]):
                    self.assertIn("int8_ple_gs64", doc["required_features"])
                    self.assertNotIn("int8_gs64", doc["required_features"])
                    self.assertNotIn("nf4_ple_gs64", doc["required_features"])
                self.assertEqual(cfg["ple_embedding_dtype"], "int8_gs64")
                self.assertEqual(model["text_config"]["ple_embedding_dtype"], "int8_gs64")
                self.assertFalse(cfg.get("int8_gs64_tensors"))
                files = sorted(dst.glob("model-utq-ple-int8*.safetensors"))
                self.assertEqual(len(files), 4)
                for i, path in enumerate(files):
                    q, s = _read_pair(path, f"{_PLE_PFX}.shard_{i}.weight")
                    self.assertEqual(q.shape, (8, 64))
                    self.assertEqual(s.shape, (8, 1))
                    if src == ckpt:
                        self.assertTrue((abs(dequantize_int8_gs64_np(q, s) - (1 + i / 128)) <= s / 2).all())
                if src == ckpt:
                    direct = root / "direct"
                    direct.mkdir()
                    layer = "model-utq-L000.safetensors"
                    (direct / layer).write_bytes((src / layer).read_bytes())
                    finalize_utq_dir(direct, complete_from=base, aux_ple_stage_fn=stage_int8_ple_shards)
                    self.assertTrue(verify_utq_dir(direct, verify_hashes=True)["ok"])
                self.assertEqual(measure_payload_breakdown(dst, base, ple_mode="int8_gs64")[2], 4 * 8 * 66)
                finalize_utq_dir(dst)
                self.assertTrue(verify_utq_dir(dst, verify_hashes=True)["ok"])
                nf4 = root / (src.name + "_nf4")
                repackage_ple_checkpoint(dst, nf4, ple_quant="nf4_gs64", base_model_dir=base)
                nf4_cfg = json.loads((nf4 / "utq_config.json").read_text())
                self.assertNotIn("int8_ple_gs64", nf4_cfg["required_features"])
                self.assertIn("nf4_ple_gs64", nf4_cfg["required_features"])

                for bad in ({"required_features": []}, {"ple_embedding_dtype": None},
                            {"required_features": ["int8_ple_gs64", "nf4_ple_gs64"]}):
                    (dst / "utq_config.json").write_text(json.dumps({**cfg, **bad}))
                    with self.assertRaisesRegex(ValueError, "int8_ple_gs64|ple_embedding_dtype"):
                        verify_utq_dir(dst)

    def test_unsharded_cli_and_half_step_error(self):
        import numpy as np
        from utq.cli.cmd_repackage import run_repackage_ple_cli

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _, ckpt = _build_ple_roundtrip_fixture(root)
            key = _PLE_PFX + ".weight"
            w = np.random.default_rng(8).normal(size=(11, 128)).astype("<f4")
            w[1, :64] = 0
            src = next(base.glob("*.safetensors"))
            _write_unaligned_safetensors(src, {
                key: ("F32", list(w.shape), w.tobytes()),
                "model.language_model.norm.weight": ("BF16", [128], bytes(256)),
            })
            (base / "model.safetensors.index.json").unlink()
            finalize_utq_dir(ckpt, complete_from=base, ple_dir=base)
            (ckpt / "utq_plan.json").write_text(json.dumps({"convert_params": {}, "provenance": {}}))
            dst = root / "out"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run_repackage_ple_cli(SimpleNamespace(output=dst, ple_quant="int8_gs64"), ckpt), 0)
            self.assertTrue(verify_utq_dir(dst, verify_hashes=True)["ok"])
            plan = json.loads((dst / "utq_plan.json").read_text())
            self.assertEqual(plan["convert_params"]["ple_quant"], "int8_gs64")
            self.assertEqual(plan["provenance"]["repackaged_ple_dtype"], "int8_gs64")
            q, s = _read_pair(next(dst.glob("model-utq-ple-int8*.safetensors")), key)
            self.assertEqual(q.shape, w.shape)
            self.assertEqual(s.shape, (11, 2))
            err = abs(dequantize_int8_gs64_np(q, s) - w)
            self.assertTrue((err <= np.repeat(s.astype("f4"), 64, axis=1) / 2).all())

    def test_streamed_unsharded_and_mlx_binding(self):
        import numpy as np
        import utq.mlx as mlx
        from utq.index import aux_repack
        from utq.mlx import aux_quant, ple_int8

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "packed"
            dest.mkdir()
            key = "model.layers.0.ple.ple_embedding.ngram_embedding.weight"
            rows = 65537
            _write_unaligned_safetensors(root / "model.safetensors", {
                key: ("BF16", [rows, 64], b"\x80\xbf" * rows * 64),
            })
            with patch.object(aux_repack, "quantize_int8_gs64_np", wraps=aux_repack.quantize_int8_gs64_np) as quant:
                staged = stage_int8_ple_shards(src_dir=root, out_dir=dest, quantized_prefixes=set())
            self.assertGreater(quant.call_count, 1)
            path, keys, _ = staged["emitted_records"][0]
            q, s = _read_pair(path, key)
            self.assertTrue((q == -127).all())
            mx = SimpleNamespace(
                int8=np.int8, float16=np.float16, float32=np.float32, array=np.array, eval=lambda *args: None,
                device_info=lambda: {}, get_active_memory=lambda: 0, clear_cache=lambda: None,
            )
            with patch.object(mlx, "_require_mlx", return_value=(mx, SimpleNamespace(Module=object))), \
                    patch.object(ple_int8, "_OFFLOADED_INT8_CLS", None), \
                    patch.object(ple_int8, "_RESIDENT_INT8_CLS", None), \
                    patch("utq.mlx.ple_nf4._macos_swap_used_bytes", return_value=0):
                for mode in ("0", "1"):
                    ng = SimpleNamespace(shards=[SimpleNamespace(weight=q[:-1]), SimpleNamespace(weight=q[-1:])])
                    ple = SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=ng))
                    model = SimpleNamespace(layers=[SimpleNamespace(ple=ple)])
                    with patch.dict("os.environ", {"UTQ_MLX_RESIDENT_PLE": mode}):
                        skip, handled, stats = ple_int8.prepare_mlx_int8_ple(model, [path], out_dtype=np.float32)
                    self.assertEqual((skip, handled), ({path}, set(keys)))
                    self.assertEqual(stats["table_bytes"], rows * 66)
                    self.assertEqual(stats["resident"], mode == "1")
                    self.assertEqual(ng.shards[-1].dims, 64)
                    if mode == "0":
                        self.assertIsInstance(ng.shards[-1], mlx.OffloadedInt8NGramEmbedding)
                        with patch.object(aux_quant, "dequantize_int8_gs64_mlx",
                                          side_effect=lambda w, sc, dt: dequantize_int8_gs64_np(w, sc)):
                            np.testing.assert_array_equal(ng.shards[-1]([0]), dequantize_int8_gs64_np(q[-1:], s[-1:]))
                        with self.assertRaises(IndexError):
                            ng.shards[-1]([-1])
                    else:
                        self.assertIsInstance(ng.shards[-1], mlx.ResidentInt8NGramEmbedding)
                        np.testing.assert_array_equal(ng.shards[-1]._packed, q[-1:])
                        with self.assertRaises(ValueError):
                            mlx.ResidentInt8NGramEmbedding(q.view("u1"), s)


@unittest.skipUnless(importlib.util.find_spec("torch") and HAS_NUMPY, "requires PyTorch and numpy")
class TestInt8PLEVllm(unittest.TestCase):
    def test_pinned_and_mmap_row_gather(self):
        import torch
        from utq.vllm.aux_quant import configure_aux
        from utq.vllm.qwen4_aux import _make_ple_method

        config = SimpleNamespace()
        configure_aux(config, {"required_features": ["int8_ple_gs64"]})
        self.assertEqual(config.ple_embedding_dtype, "int8_gs64")
        self.assertFalse(config.int8_gs64_tensors)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            configure_aux(config, {"required_features": ["int8_ple_gs64", "nf4_ple_gs64"]})
        weight = torch.arange(5 * 128).reshape(5, 128).to(torch.int8)
        scales = torch.arange(1, 11, dtype=torch.float16).view(5, 2) / 64
        ref = weight.float() * scales.float().repeat_interleave(64, dim=-1)
        ids = torch.tensor([[4, 1], [3, 1]], dtype=torch.int32)
        for mmap in (True, False):
            layer = torch.nn.Module()
            layer.params_dtype = torch.bfloat16
            layer.shard_indices = SimpleNamespace(org_vocab_start_index=8, org_vocab_end_index=13)
            layer.allocate_embedding_weight = lambda r, d, dt: torch.empty((r, d), dtype=dt)
            params = SimpleNamespace(ModelWeightParameter=lambda data, **kw: torch.nn.Parameter(data, False))
            method = _make_ple_method(object, "int8_gs64")()
            with patch.dict(sys.modules, {"vllm.model_executor.parameter": params}), \
                    patch("utq.vllm.qwen4_aux.ple_mmap_enabled", return_value=mmap):
                method.create_weights(layer, 128, [5], 128, 5, torch.bfloat16, weight_loader=None)
            self.assertEqual(layer.weight.dtype, torch.int8)
            self.assertEqual(layer.weight.shape, weight.shape)
            layer.weight.copy_(weight)
            layer.weight_scale.copy_(scales)
            self.assertTrue(torch.equal(method.embedding(layer, ids), ref[ids.long()].bfloat16()))
            output = torch.empty(4, 128, dtype=torch.float16)
            if not mmap:
                # Exercise the CUDA view branch without allocating or querying a GPU.
                class AcceleratorView(torch.Tensor):
                    is_cuda = True

                method._uva_weight = weight.clone().as_subclass(AcceleratorView)
                method._uva_scales = scales.clone().as_subclass(AcceleratorView)
                layer.weight.zero_()
                layer.weight_scale.zero_()
            # Graph-safe lookup cannot synchronize IDs with the host.
            guard = nullcontext() if mmap else patch.object(torch.Tensor, "item", side_effect=AssertionError)
            with guard:
                method.lookup_from_pinned(layer, torch.tensor([7, 10, 8, 13]), output)
            self.assertTrue(torch.equal(output[1:3], ref[[2, 0]].half()))
            self.assertFalse(output[[0, 3]].any())


class TestInt8PLEMmapPolicy(unittest.TestCase):
    def test_int8_auto_mmap_thresholds_and_overrides(self):
        from utq._ple_policy import resolve_vllm_ple_mmap
        from utq.vllm import qwen4_aux

        with patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": "auto"}):
            self.assertEqual(
                resolve_vllm_ple_mmap("auto", total_gib=32.0, avail_gib=22.0, ple_dtype="int8_gs64"),
                (True, "auto_low_avail_ram"),
            )
            self.assertEqual(
                resolve_vllm_ple_mmap("auto", total_gib=32.0, avail_gib=22.0, ple_dtype="nf4_gs64"),
                (False, "auto_pinned"),
            )
            self.assertEqual(
                resolve_vllm_ple_mmap("auto", total_gib=30.0, avail_gib=26.0, ple_dtype="int8_gs64"),
                (True, "auto_low_total_ram"),
            )
            self.assertEqual(
                resolve_vllm_ple_mmap("auto", total_gib=64.0, avail_gib=48.0, ple_dtype="int8_gs64"),
                (False, "auto_pinned"),
            )
            with patch.object(qwen4_aux, "_linux_host_ram_gib", return_value=(32.0, 22.0)):
                self.assertTrue(qwen4_aux.ple_mmap_enabled("int8_gs64"))
                self.assertFalse(qwen4_aux.ple_mmap_enabled("nf4_gs64"))
            with patch.object(qwen4_aux, "_linux_host_ram_gib", return_value=(64.0, 48.0)):
                self.assertFalse(qwen4_aux.ple_mmap_enabled("int8_gs64"))
        with patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": "0"}), patch.object(
            qwen4_aux, "_linux_host_ram_gib", return_value=(16.0, 8.0)
        ):
            self.assertFalse(qwen4_aux.ple_mmap_enabled("int8_gs64"))
        with patch.dict("os.environ", {"UTQ_VLLM_PLE_MMAP": "1"}), patch.object(
            qwen4_aux, "_linux_host_ram_gib", return_value=(128.0, 96.0)
        ):
            self.assertTrue(qwen4_aux.ple_mmap_enabled("int8_gs64"))

    def test_serve_plan_uses_int8_ple_threshold(self):
        import argparse
        from utq.cli import cmd_serve

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(json.dumps({
                "model_type": "qwen4_exp",
                "num_hidden_layers": 1,
                "text_config": {"ple_embedding_dtype": "int8_gs64"},
            }), encoding="utf-8")
            (root / "utq_config.json").write_text(json.dumps({
                "format": "utq.v1",
                "min_reader_version": 1,
                "packaging_mode": "complete",
                "ple_embedding_dtype": "int8_gs64",
                "required_features": ["int8_ple_gs64"],
                "tensors": {},
            }), encoding="utf-8")
            args = argparse.Namespace(
                model=str(root), backend="vllm", host="127.0.0.1", port=8000,
                max_model_len=None, kv_cache_dtype="fp8", gpu_memory_utilization=None,
                mtp=False, lm_only=None, api_key=None, ple_mmap="auto",
                engram_dir=None, extra_arg=[], json=True, dry_run=True,
            )
            hw = {"platform": "cuda", "vram_gib": 32.0, "host_ram_gib": 32.0, "host_ram_avail_gib": 22.0}
            with patch.object(cmd_serve, "detect_hardware", return_value=hw):
                plan, _ = cmd_serve._build_serve_plan(args)
            self.assertEqual(plan["env_overrides"]["UTQ_VLLM_PLE_MMAP"], "1")
            self.assertIn("--enforce-eager", plan["command"])
            self.assertTrue(any("mmap quantized PLE" in w for w in plan["warnings"]))

    def test_doctor_recommends_mmap_for_int8_ple_below_32g(self):
        from utq.cli import doctor_model

        hw = {"platform": "cuda", "gpu_name": "GPU", "vram_gib": 32.0,
              "host_ram_gib": 28.0, "host_ram_avail_gib": 20.0}
        base_profile = {
            "model": "/tmp/model-utq", "model_type": "qwen4_exp", "family": "qwen4",
            "local": True, "source": "/tmp/model-utq", "has_ple": True, "ple_gib": 19.67,
            "has_engram": False, "engram_gib": 0.0, "total_gib": 36.0, "active_gpu_gib": 16.0,
            "is_utq": True, "is_qwen4": True, "vision_gib": 0.0,
            "is_2matrix_moe": False, "is_dense_only": False, "has_vision": False,
        }
        rec_i8 = doctor_model.recommend_model(hw, {**base_profile, "ple_embedding_dtype": "int8_gs64"}, False, 2.0)
        self.assertTrue(rec_i8["use_ple_mmap"])
        self.assertIn("--ple-mmap on", rec_i8["serve_command"])
        self.assertIn("UTQ_VLLM_PLE_MMAP=1", rec_i8["raw_command"])
        self.assertIn("--enforce-eager", rec_i8["raw_command"])
        rec_nf4 = doctor_model.recommend_model(hw, {**base_profile, "ple_embedding_dtype": "nf4_gs64"}, False, 2.0)
        self.assertFalse(rec_nf4["use_ple_mmap"])
        self.assertIn("--ple-mmap off", rec_nf4["serve_command"])
        self.assertIn("UTQ_VLLM_PLE_MMAP=0", rec_nf4["raw_command"])

    def test_repackage_ple_handles_null_required_features(self):
        from utq.pack.repackage_ple import _ple_features

        self.assertEqual(_ple_features({"required_features": None}, "int8_gs64"), ["int8_ple_gs64"])
        self.assertEqual(_ple_features({"required_features": None}, None), [])

    def test_int8_ple_qualname_and_missing_uva_fails_at_load(self):
        import types
        from utq.vllm import qwen4_aux

        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        class _Base:
            pass

        cls = qwen4_aux._make_ple_method(_Base, ple_embedding_dtype="int8_gs64")
        self.assertEqual(cls.__name__, "UTQInt8PLEMethod")
        self.assertEqual(cls.__qualname__, "UTQInt8PLEMethod")

        class _FakePinned:
            device = types.SimpleNamespace(type="cpu")

            def is_pinned(self):
                return True

        class _FakeLayer:
            params_dtype = torch.bfloat16

            def allocate_embedding_weight(self, rows, cols, dtype):
                del rows, cols, dtype
                return _FakePinned()

            def register_embedding_weight(self, name, param, data):
                del param
                setattr(self, name, data)

        fake_param_mod = types.SimpleNamespace(ModelWeightParameter=lambda **kw: kw)
        fake_platforms = types.SimpleNamespace(current_platform=types.SimpleNamespace())
        inst = cls()
        with patch.dict(
            "sys.modules",
            {"vllm.platforms": fake_platforms, "vllm.model_executor.parameter": fake_param_mod},
        ), patch.object(qwen4_aux, "ple_mmap_enabled", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "get_accelerator_view_from_cpu_tensor"):
                inst.create_weights(_FakeLayer(), 64, [8], 64, 8, torch.bfloat16, weight_loader=None)

    def test_int8_ple_offloaded_resident_numpy_parity(self):
        from utq.vllm import qwen4_aux

        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        w = torch.tensor(
            [[(i * 19 + j * 7) % 255 - 127 for j in range(128)] for i in range(6)], dtype=torch.int8
        )
        scales = torch.tensor([[0.015 * (i + 1), 0.025 * (i + 2)] for i in range(6)], dtype=torch.float16)
        ids = torch.tensor([0, 2, 5, 7, 1], dtype=torch.int64)
        np_ref = (w.numpy().astype("float32").reshape(6, 2, 64) * scales.numpy().astype("float32")[:, :, None])
        np_ref = np_ref.reshape(6, 128)
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            res = qwen4_aux._gather_ple(w, scales, ids, dt, start=1)
            mmap_out = torch.empty((ids.numel(), 128), dtype=dt)
            qwen4_aux._lookup_from_mmap(w, scales, ids, mmap_out, start=1, rows=6)
            self.assertTrue(torch.equal(res, mmap_out), f"resident != mmap for {dt}")
            ref_t = torch.from_numpy(np_ref).to(dt)
            exp = torch.zeros((ids.numel(), 128), dtype=dt)
            for pos, tid in enumerate(ids.tolist()):
                if 0 <= tid - 1 < 6:
                    exp[pos] = ref_t[tid - 1]
            self.assertTrue(torch.equal(res, exp), f"resident != numpy for {dt}")
