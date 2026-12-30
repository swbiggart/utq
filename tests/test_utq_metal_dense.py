# SPDX-License-Identifier: Apache-2.0
"""Opt-in C ABI tests against the local Metal device and CPU reference."""
from __future__ import annotations

import ctypes as ct
import os
import platform
import subprocess
import tempfile
import unittest
from pathlib import Path

from utq.decode import dequantize_utq_tensor
from utq.pack import valid_bpw_codebook
from utq.pack.writer import TensorWriteSpec, write_aligned_safetensors_streaming

METAL = Path(__file__).resolve().parents[1] / "kernels/metal"
LIVE = platform.system() == "Darwin" and platform.machine() == "arm64" and os.getenv("UTQ_RUN_METAL_GPU_TESTS") == "1"


def _sequential_fma(x, weights):
    """Match the shader's increasing column order and single FP32 rounding per step."""
    import torch

    fmaf = ct.CDLL(None).fmaf
    fmaf.argtypes = [ct.c_float] * 3
    fmaf.restype = ct.c_float
    rows = weights.tolist()
    out = []
    for token in x.tolist():
        projected = []
        for row in rows:
            acc = 0.0
            for value, weight in zip(token, row):
                acc = fmaf(value, weight, acc)
            projected.append(acc)
        out.append(projected)
    return torch.tensor(out, dtype=torch.float32)


@unittest.skipUnless(LIVE, "set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon")
class DenseMetalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        lib = cls.root / "runtime.dylib"
        warnings = ["-Wall", "-Wextra", "-Werror"]
        subprocess.run(["clang++", "-std=c++17", "-O2", "-dynamiclib", "-fobjc-arc", *warnings,
                        "-mmacosx-version-min=15.0", "-framework", "Foundation", "-framework", "Metal",
                        str(METAL / "utq_metal_runtime.mm"), "-o", str(lib)], check=True)
        rt = cls.rt = ct.CDLL(str(lib))
        ptr, u32, string = ct.c_void_p, ct.c_uint32, ct.c_char_p
        rt.utq_metal_init.argtypes = [string, string, ct.c_size_t]
        rt.utq_metal_init.restype = ptr
        rt.utq_metal_destroy.argtypes = [ptr]
        rt.utq_metal_destroy.restype = None
        rt.utq_metal_device_name.argtypes = [ptr]
        rt.utq_metal_device_name.restype = string
        rt.utq_metal_load_dense_proj.argtypes = [ptr, string, string, u32, u32, string, ct.c_size_t]
        rt.utq_metal_dense_dims.argtypes = [ptr, ct.c_int, *([ct.POINTER(u32)] * 4)]
        rt.utq_metal_dense_forward_f32.argtypes = [ptr, ct.c_int, ptr, u32, u32, ptr, ct.POINTER(ct.c_double)]
        rt.utq_metal_set_limit_bytes.argtypes = [ptr, ct.c_uint64]
        rt.utq_metal_set_limit_bytes.restype = None
        rt.utq_metal_wired_bytes.argtypes = [ptr]
        rt.utq_metal_wired_bytes.restype = ct.c_uint64
        cls.contexts = {}
        for version, target in [("3.2", "15.0"), ("4.0", "26.0")]:
            if int(platform.mac_ver()[0].split(".")[0]) < int(target.split(".")[0]):
                continue
            air = cls.root / "dense.air"
            mtl = cls.root / f"dense-{version}.metallib"
            subprocess.run(["xcrun", "-sdk", "macosx", "metal", f"-std=metal{version}", "-O3", *warnings,
                            f"-mmacosx-version-min={target}", "-c", str(METAL / "utq_kernels.metal"),
                            "-o", str(air)], check=True)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(mtl)], check=True)
            err = ct.create_string_buffer(1024)
            ctx = rt.utq_metal_init(bytes(mtl), err, len(err))
            if not ctx:
                if b"MTLCreateSystemDefaultDevice returned nil" in err.value:
                    raise unittest.SkipTest(err.value.decode())
                raise RuntimeError(err.value)
            cls.addClassCleanup(rt.utq_metal_destroy, ctx)
            cls.contexts[version] = ctx
            print(f"Metal {version} on {rt.utq_metal_device_name(ctx).decode()}", flush=True)
        if not cls.contexts:
            raise RuntimeError("macOS 15 or later required")

    def shard(self, precision=6, codebook=0, **overrides):
        import torch

        rng = torch.Generator().manual_seed(470 + precision + codebook)
        words = torch.randint(2**32, (2, 32, 4 * precision), generator=rng).to(torch.uint32)
        signs = torch.randint(2**32, (8,), generator=rng).to(torch.uint32)
        scales = torch.rand(64, generator=rng) + 0.1
        meta = dict(schema_version="utq.v1", bit_order="lsb_ring", mul_const="0x6B859E4D",
                    codebook_id=str(codebook), bpw_x2=str(precision), hadamard_block="128",
                    orig_shapes_json='{"proj":[61,245]}', signs_alias_json='{"proj":"shared.signs"}')
        if precision >= 13:
            meta["required_features_json"] = '["rate_high"]'
        path = self.root / "dense.safetensors"
        write_aligned_safetensors_streaming(path, [
            TensorWriteSpec("proj.trellis", "U32", list(words.shape), words),
            TensorWriteSpec("proj.scales", "F32", [64], scales),
            TensorWriteSpec("shared.signs", "U32", [8], signs),
        ], {k: v for k, v in {**meta, **overrides}.items() if v is not None})
        return path, words, scales, signs

    def load(self, ctx, path, bpw=0, cb=0xffffffff, prefix=b"proj"):
        err = ct.create_string_buffer(256)
        handle = self.rt.utq_metal_load_dense_proj(ctx, bytes(path), prefix, bpw, cb, err, len(err))
        if handle < 0:
            self.assertTrue(err.value)
        return handle, err.value

    def test_all_pairs_and_batches(self):
        import torch

        pairs = [(r, c) for r in range(2, 17) for c in range(3) if valid_bpw_codebook(r, c)]
        self.assertEqual(len(pairs), 24)
        rng = torch.Generator().manual_seed(217)
        x = torch.randn((9, 256), generator=rng)
        for r, c in pairs:
            path, words, scales, signs = self.shard(r, c)
            ref = dequantize_utq_tensor(words, scales, signs, c)
            # Compare every weight via the identity and every batch size against
            # the same matrix product, including the first row in isolation.
            expected = _sequential_fma(x, ref)
            for version, ctx in self.contexts.items():
                with self.subTest(version=version, bpw_x2=r, codebook=c):
                    handle, err = self.load(ctx, path)
                    self.assertGreaterEqual(handle, 0, err)
                    dims = [ct.c_uint32() for _ in range(4)]
                    self.assertEqual(self.rt.utq_metal_dense_dims(ctx, handle, *dims), 0)
                    self.assertEqual([v.value for v in dims], [64, 256, 61, 245])
                    for inputs, target in [(torch.eye(256), ref.T), (x[:1], expected[:1]), (x[:3], expected[:3]),
                                           (x, expected)]:
                        y = torch.empty_like(target.contiguous())
                        us = ct.c_double(-1)
                        rc = self.rt.utq_metal_dense_forward_f32(ctx, handle, inputs.data_ptr(), len(inputs),
                                                                0, y.data_ptr(), ct.byref(us))
                        self.assertEqual(rc, 0)
                        self.assertGreaterEqual(us.value, 0)
                        torch.testing.assert_close(y, target, atol=0, rtol=0)

    def test_ragged_high_precision_matches_rectangular_experts(self):
        import torch

        ptr, u, s = ct.c_void_p, ct.c_uint32, ct.c_char_p
        load = self.rt.utq_metal_load_moe_shard
        load.argtypes = [ptr, u, s, u, u, s, ct.c_size_t]
        run = self.rt.utq_metal_moe_forward_f32
        run.argtypes = [ptr, u, ptr, ptr, ptr, u, u, u, u, ct.c_float, ptr, ptr]
        rng = torch.Generator().manual_seed(347)
        rates = [12, 13, 14, 15, 16]
        books = [2, 1, 2, 1, 2]
        words = [torch.randint(2**32, (4, 16, 4 * r), generator=rng).to(torch.uint32) for r in rates]
        x = torch.randn((5, 128), generator=rng)
        weights = torch.ones(5)
        err = ct.create_string_buffer(512)

        for layer in range(6):
            ragged = layer == 0
            n = 5 if ragged else 1
            meta = dict(schema_version="utq.v1", bit_order="lsb_ring", mul_const="0x6B859E4D", hadamard_block="128")
            if ragged:
                meta["required_features_json"] = '["rate_high","per_expert_bpw"]'
            else:
                meta.update(codebook_id=str(books[layer - 1]), bpw_x2=str(rates[layer - 1]))
                if layer > 1:
                    meta["required_features_json"] = '["rate_high"]'
            specs = []
            for role in ("gate", "up", "down"):
                prefix = f"model.layers.{layer}.mlp.experts.{role}_proj."
                specs.extend([
                    TensorWriteSpec(prefix + "scales", "F32", [n, 128], torch.full((n, 128), .1)),
                    TensorWriteSpec(prefix + "signs", "U32", [4], bytes([170] * 16)),
                ])
                if ragged:
                    data = torch.cat([w.flatten() for w in words])
                    specs.extend([
                        TensorWriteSpec(prefix + "trellis_flat", "U32", [data.numel()], data),
                        TensorWriteSpec(prefix + "expert_bpw_x2", "U8", [n], bytes(rates)),
                        TensorWriteSpec(prefix + "expert_codebook_id", "U8", [n], bytes(books)),
                    ])
                else:
                    data = words[layer - 1].unsqueeze(0)
                    specs.append(TensorWriteSpec(prefix + "trellis", "U32", list(data.shape), data))
            path = self.root / f"layer{layer}.safetensors"
            write_aligned_safetensors_streaming(path, specs, meta)
            for ctx in self.contexts.values():
                self.assertGreaterEqual(load(ctx, layer, bytes(path), 0, 0xffffffff, err, len(err)), 0, err.value)

        for ctx in self.contexts.values():
            for mode in (0, 1):
                actual = torch.zeros_like(x)
                expected = torch.zeros_like(x)
                ids = torch.arange(5, dtype=torch.int32)
                zero = torch.zeros_like(ids)
                for layer in range(6):
                    out = actual if not layer else expected[layer - 1:]
                    inp = x if not layer else x[layer - 1:]
                    rc = run(ctx, layer, inp.data_ptr(), (zero if layer else ids).data_ptr(), weights.data_ptr(),
                             1 if layer else 5, 1, mode, 0, 0., out.data_ptr(), None)
                    self.assertEqual(rc, 0)
                self.assertTrue(torch.all(expected.abs().sum(dim=1) > 0))
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_workspace_reuse_and_short_final_tile(self):
        import torch

        # The first 1024 rows fill the 32 MiB workspace. Repeat a known tile,
        # then vary its scales in the tail to catch stale offsets or strides.
        k = 8192
        rng = torch.Generator().manual_seed(811)
        tile = torch.randint(2**32, (1, k // 8, 8), generator=rng).to(torch.uint32)
        signs = torch.randint(2**32, (k // 32,), generator=rng).to(torch.uint32)
        scales = torch.ones(1056)
        scales[1024:] = 2
        path = self.root / "wide.safetensors"
        write_aligned_safetensors_streaming(path, [
            TensorWriteSpec("proj.trellis", "U32", [33, k // 8, 8], tile.repeat(33, 1, 1)),
            TensorWriteSpec("proj.scales", "F32", [1056], scales),
            TensorWriteSpec("proj.signs", "U32", [k // 32], signs),
        ], dict(bit_order="lsb_ring", mul_const="0x6B859E4D", codebook_map_json='{"proj":0}'))
        x = torch.randn((3, k), generator=rng)
        ref = dequantize_utq_tensor(tile, scales[:32], signs, 0)
        expected = _sequential_fma(x, ref).repeat(1, 33)
        expected[:, 1024:] *= 2
        for ctx in self.contexts.values():
            handle, err = self.load(ctx, path)
            self.assertGreaterEqual(handle, 0, err)
            y = torch.empty_like(expected)
            rc = self.rt.utq_metal_dense_forward_f32(ctx, handle, x.data_ptr(), len(x), 0, y.data_ptr(), None)
            self.assertEqual(rc, 0)
            torch.testing.assert_close(y, expected, atol=0, rtol=0)

    def test_explicit_codebook_without_metadata(self):
        for ctx in self.contexts.values():
            path = self.shard(8, 2, codebook_id=None)[0]
            handle, err = self.load(ctx, path)
            self.assertLess(handle, 0)
            self.assertIn(b"explicit codebook_id", err)
            handle, err = self.load(ctx, path, cb=2)
            self.assertGreaterEqual(handle, 0, err)
            self.assertLess(self.load(ctx, path, cb=0)[0], 0)
            for overrides in ({"codebook_id": "1"}, {"codebook_id": None, "codebook_map_json": '{"proj":1}'}):
                handle, err = self.load(ctx, self.shard(8, 2, **overrides)[0], cb=2)
                self.assertLess(handle, 0)
                self.assertIn(b"conflicts", err)

    def test_invalid_shard_and_arguments(self):
        ctx = self.contexts["3.2"]
        before = self.rt.utq_metal_wired_bytes(ctx)
        for overrides in (dict(schema_version="unsupported"), dict(hadamard_block="64"), dict(codebook_id="2"),
                          dict(bpw_x2="8"),
                          dict(orig_shapes_json='{"proj":[65,256]}'), dict(signs_alias_json="{}"),
                          dict(codebook_map_json='{"proj":1}'), dict(min_reader_version="2")):
            with self.subTest(overrides=overrides):
                self.assertLess(self.load(ctx, self.shard(**overrides)[0])[0], 0)
        path = self.shard()[0]
        for args in [(5, 0), (6, 1), (6, 3), (6, 0, b"missing"), (6, 0, None)]:
            self.assertLess(self.load(ctx, path, *args)[0], 0)
        self.rt.utq_metal_set_limit_bytes(ctx, before + 1)
        try:
            self.assertEqual(self.load(ctx, path)[0], -6)
        finally:
            self.rt.utq_metal_set_limit_bytes(ctx, 0)
        self.assertEqual(self.rt.utq_metal_wired_bytes(ctx), before)
        handle, err = self.load(ctx, path, 6, 0)
        self.assertGreaterEqual(handle, 0, err)
        p = (ct.c_float * 256)()
        for args in [(-1, p, 1, 0, p), (handle, None, 1, 0, p), (handle, p, 0, 0, p),
                     (handle, p, 1, 1, p), (handle, p, 1, 0, None), (handle, p, 0xffffffff, 0, p)]:
            self.assertEqual(self.rt.utq_metal_dense_forward_f32(ctx, *args, None), -1)
