# SPDX-License-Identifier: Apache-2.0
"""Apple Silicon MLX runtime tests for the additive `utq.v1` aux passthrough features.

Covers `kernels/mlx/aux_quant.metal` (MSL 3.2 + Metal 4 `-Werror` compile), `UTQMLXInt8Linear`
(`int8_gs64`, exact `M = 1 == M = 8 == M = 16` row invariance), NF4 PLE storage
(`OffloadedNF4NGramEmbedding` == `ResidentNF4NGramEmbedding` == numpy reference), `nf4_mtp_gs64`
2D / 3D dequantization, loader binding helpers, and dense Metal 4 NAX prefill parity.
Live GPU tests are opt-in via `UTQ_RUN_METAL_GPU_TESTS=1`, matching the other MLX suites.
"""
from __future__ import annotations

import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
UTQ_TESTS = UTQ_ROOT / "tests"
for _p in (UTQ_PY, UTQ_TESTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from test_utq_native_parity import PINNED_MLX_SHADER_SHA256  # noqa: E402
from utq import _native_mlx  # noqa: E402
from utq_mlx_fixtures import HAS_MLX  # noqa: E402

_AUX_SECTIONS = (
    "_UTQ_MLX_AUX_HEADER",
    "_UTQ_MLX_AUX_I8_GEMV_SRC",
    "_UTQ_MLX_AUX_I8_DEQUANT_SRC",
    "_UTQ_MLX_AUX_I8_GATHER_SRC",
    "_UTQ_MLX_AUX_NF4_DEQUANT_SRC",
    "_UTQ_MLX_AUX_NF4_GATHER_SRC",
)
_TG_ATTRS = (
    "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
    "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
    "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]"
)
_GRID_ATTR = "uint3 thread_position_in_grid [[thread_position_in_grid]]"


def _has_xcrun_metal() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        probe = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True, text=True)
    except OSError:
        return False
    return probe.returncode == 0


def _aux_compile_unit() -> str:
    """Wrap every `aux_quant.metal` section in the exact signatures `mx.fast.metal_kernel` generates."""
    s = _native_mlx.load_mlx_shader
    gemv_args = (
        "const device InT* x [[buffer(0)]], const device int8_t* w [[buffer(1)]], "
        "const device half* scales [[buffer(2)]], const device uint* params [[buffer(3)]], "
        "device OutT* y [[buffer(4)]]"
    )
    lines = [
        "#include <metal_stdlib>",
        "using namespace metal;",
        "typedef bfloat bfloat16_t;",
        s("_UTQ_MLX_AUX_HEADER"),
        "template <typename InT, typename OutT, int NR, int NSG, int MB> [[kernel]] void k_gemv("
        f"{gemv_args}, {_TG_ATTRS}) {{{s('_UTQ_MLX_AUX_I8_GEMV_SRC')}}}",
        "template <typename OutT> [[kernel]] void k_dqi8(const device int8_t* w [[buffer(0)]], "
        "const device half* scales [[buffer(1)]], const device uint* params [[buffer(2)]], "
        f"device OutT* out [[buffer(3)]], {_GRID_ATTR}) {{{s('_UTQ_MLX_AUX_I8_DEQUANT_SRC')}}}",
        "template <typename OutT> [[kernel]] void k_gi8(const device int8_t* w [[buffer(0)]], "
        "const device half* scales [[buffer(1)]], const device int32_t* idx [[buffer(2)]], "
        "const device uint* params [[buffer(3)]], "
        f"device OutT* out [[buffer(4)]], {_GRID_ATTR}) {{{s('_UTQ_MLX_AUX_I8_GATHER_SRC')}}}",
        "template <typename OutT> [[kernel]] void k_dqnf4(const device uint8_t* packed [[buffer(0)]], "
        "const device half* scales [[buffer(1)]], const device float* lut [[buffer(2)]], "
        "const device uint* params [[buffer(3)]], "
        f"device OutT* out [[buffer(4)]], {_GRID_ATTR}) {{{s('_UTQ_MLX_AUX_NF4_DEQUANT_SRC')}}}",
        "template <typename OutT> [[kernel]] void k_gnf4(const device uint8_t* packed [[buffer(0)]], "
        "const device half* scales [[buffer(1)]], const device int32_t* idx [[buffer(2)]], "
        "const device float* lut [[buffer(3)]], const device uint* params [[buffer(4)]], "
        f"device OutT* out [[buffer(5)]], {_GRID_ATTR}) {{{s('_UTQ_MLX_AUX_NF4_GATHER_SRC')}}}",
    ]
    for in_t, nr in (("bfloat16_t", 4), ("half", 2), ("float", 1)):
        lines.append(
            f'template [[host_name("gemv_{in_t}_{nr}")]] kernel void k_gemv<{in_t}, {in_t}, {nr}, 4, 8>('
            f"const device {in_t}*, const device int8_t*, const device half*, const device uint*, "
            f"device {in_t}*, uint3, uint, uint);"
        )
    for out_t in ("bfloat16_t", "half", "float"):
        lines += [
            f'template [[host_name("gi8_{out_t}")]] kernel void k_gi8<{out_t}>(const device int8_t*, '
            f"const device half*, const device int32_t*, const device uint*, device {out_t}*, uint3);",
            f'template [[host_name("dqi8_{out_t}")]] kernel void k_dqi8<{out_t}>(const device int8_t*, '
            f"const device half*, const device uint*, device {out_t}*, uint3);",
            f'template [[host_name("dqnf4_{out_t}")]] kernel void k_dqnf4<{out_t}>(const device uint8_t*, '
            f"const device half*, const device float*, const device uint*, device {out_t}*, uint3);",
            f'template [[host_name("gnf4_{out_t}")]] kernel void k_gnf4<{out_t}>(const device uint8_t*, '
            "const device half*, const device int32_t*, const device float*, const device uint*, "
            f"device {out_t}*, uint3);",
        ]
    return "\n".join(lines) + "\n"


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, Any] = {}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(data)]}
        payload += data
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(payload))


class TestUtqMlxAuxQuantStatic(unittest.TestCase):
    """Stdlib-only checks: shader registration, LOC budget, and resident PLE policy."""

    def test_aux_sections_registered_unpinned_and_within_budget(self) -> None:
        for name in _AUX_SECTIONS:
            self.assertIn(name, _native_mlx.MLX_SHADER_NAMES)
            self.assertTrue(_native_mlx.load_mlx_shader(name).strip(), name)
            self.assertNotIn(name, PINNED_MLX_SHADER_SHA256, f"{name} must not alter a pinned shader")
        metal = UTQ_ROOT / "kernels" / "mlx" / "aux_quant.metal"
        self.assertLessEqual(len(metal.read_text(encoding="utf-8").splitlines()), 600)
        for rel in ("aux_quant.py", "aux_bind.py", "ple_nf4.py", "ple_int8.py", "omlx.py", "loader.py", "ple_fp8.py"):
            src = (UTQ_PY / "utq" / "mlx" / rel).read_text(encoding="utf-8")
            self.assertLessEqual(len(src.splitlines()), 600, rel)
            self.assertTrue(src.startswith("# SPDX-License-Identifier: Apache-2.0"), rel)

    def test_lazy_public_exports(self) -> None:
        from utq import mlx as mlx_plugin

        for name in (
            "UTQMLXInt8Linear", "OffloadedNF4NGramEmbedding", "ResidentNF4NGramEmbedding",
            "OffloadedInt8NGramEmbedding", "ResidentInt8NGramEmbedding",
        ):
            self.assertIn(name, mlx_plugin.__all__)

    def test_resident_ple_mode_parsing(self) -> None:
        from utq.mlx.ple_nf4 import resident_ple_mode

        cases = {None: "auto", "auto": "auto", "AUTO": "auto", "1": "1", "true": "1", "0": "0", "off": "0"}
        for raw, want in cases.items():
            env = {k: v for k, v in os.environ.items() if k != "UTQ_MLX_RESIDENT_PLE"}
            if raw is not None:
                env["UTQ_MLX_RESIDENT_PLE"] = raw
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(resident_ple_mode(), want, raw)
        with mock.patch.dict(os.environ, {"UTQ_MLX_RESIDENT_PLE": "maybe"}):
            with self.assertRaises(ValueError):
                resident_ple_mode()

    def test_want_resident_ple_policy(self) -> None:
        from utq.mlx.ple_nf4 import RESIDENT_PLE_AUTO_MIN_BYTES, want_resident_ple

        gib = 1024**3
        big = {"memory_size": 64 * gib, "max_recommended_working_set_size": 52 * gib}
        small = {"memory_size": 32 * gib, "max_recommended_working_set_size": 28 * gib}
        self.assertEqual(RESIDENT_PLE_AUTO_MIN_BYTES, 48 * gib)
        self.assertTrue(want_resident_ple("1", 10 * gib, small, 0))
        self.assertFalse(want_resident_ple("0", 1 * gib, big, 0))
        self.assertTrue(want_resident_ple("auto", 10 * gib, big, 20 * gib))
        self.assertFalse(want_resident_ple("auto", 10 * gib, big, 40 * gib))  # would exceed working set
        self.assertFalse(want_resident_ple("auto", 1 * gib, small, 0))  # below the 48 GiB floor


@unittest.skipUnless(_has_xcrun_metal(), "Requires macOS xcrun metal toolchain")
class TestUtqMlxAuxQuantCompile(unittest.TestCase):
    """`aux_quant.metal` must compile warning-free for MSL 3.2 (macOS 15) and Metal 4 (macOS 26)."""

    def _compile(self, std: str, min_os: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "aux_quant_unit.metal"
            src.write_text(_aux_compile_unit(), encoding="utf-8")
            cmd = [
                "xcrun", "-sdk", "macosx", "metal", f"-std={std}", f"-mmacosx-version-min={min_os}",
                "-O3", "-Wall", "-Wextra", "-Werror", "-c", str(src), "-o", str(pathlib.Path(td) / "out.air"),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 and "invalid value" in res.stderr and std == "metal4.0":
            self.skipTest(f"toolchain lacks {std}: {res.stderr.strip()[:200]}")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("warning", res.stderr.lower(), res.stderr)

    def test_msl32_macos15_werror(self) -> None:
        self._compile("metal3.2", "15.0")

    def test_metal4_macos26_werror(self) -> None:
        self._compile("metal4.0", "26.0")


@unittest.skipUnless(HAS_MLX, "Opt-in live Metal GPU test (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon)")
class TestUtqMlxInt8Live(unittest.TestCase):
    """`int8_gs64` dequant + fused GEMV / GEMM parity against the numpy reference."""

    @classmethod
    def setUpClass(cls) -> None:
        import numpy as np

        cls.np = np
        cls.rng = np.random.default_rng(20261221)

    def _quant(self, n: int, k: int) -> tuple[Any, Any, Any]:
        from utq.index.aux_repack import dequantize_int8_gs64_np, quantize_int8_gs64_np

        np = self.np
        w = self.rng.normal(0.0, 0.05, size=(n, k)).astype(np.float32)
        w[0, :64] = 0.0  # all-zero group -> zero scale
        qb, sb, qs, ss = quantize_int8_gs64_np(w)
        q = np.frombuffer(qb, dtype=np.int8).reshape(qs)
        s = np.frombuffer(sb, dtype="<f2").reshape(ss)
        return q, s, dequantize_int8_gs64_np(q, s)

    def test_resident_int8_ple_gather(self) -> None:
        import mlx.core as mx

        from utq.mlx import ResidentInt8NGramEmbedding

        np = self.np
        q, s, ref = self._quant(19, 192)
        ids = np.array([[18, 7, 0], [3, 7, 11]], dtype=np.int32)
        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            table = ResidentInt8NGramEmbedding(mx.array(q), mx.array(s), out_dtype=dtype)
            expected = mx.array(ref[ids]).astype(dtype).astype(mx.float32)
            np.testing.assert_array_equal(np.array(table(mx.array(ids)).astype(mx.float32)), np.array(expected))
            with self.assertRaises(IndexError):
                table(mx.array([19]))

    def test_dequant_bit_exact_vs_numpy(self) -> None:
        import mlx.core as mx

        from utq.mlx.aux_quant import dequantize_int8_gs64_mlx

        np = self.np
        for n, k in ((64, 128), (33, 192), (5, 4096)):
            q, s, ref = self._quant(n, k)
            got = dequantize_int8_gs64_mlx(mx.array(q), mx.array(s), mx.float32)
            np.testing.assert_array_equal(np.array(got), ref, err_msg=f"{n}x{k}")
            got_bf16 = dequantize_int8_gs64_mlx(mx.array(q), mx.array(s), mx.bfloat16).astype(mx.float32)
            want_bf16 = mx.array(ref).astype(mx.bfloat16).astype(mx.float32)
            np.testing.assert_array_equal(np.array(got_bf16), np.array(want_bf16))
        q3 = np.stack([self._quant(16, 128)[0]] * 3)
        s3 = np.stack([self._quant(16, 128)[1]] * 3)
        from utq.index.aux_repack import dequantize_int8_gs64_np

        got3 = dequantize_int8_gs64_mlx(mx.array(q3), mx.array(s3), mx.float32)
        np.testing.assert_array_equal(np.array(got3), dequantize_int8_gs64_np(q3, s3))

    def test_gemv_row_invariance_and_parity(self) -> None:
        import mlx.core as mx

        from utq.mlx import UTQMLXInt8Linear
        from utq.mlx.aux_quant import INT8_GEMV_MAX_ROWS

        np = self.np
        self.assertEqual(INT8_GEMV_MAX_ROWS, 16)
        for n, k in ((2048, 4096), (256, 512), (33, 192), (4, 128)):
            q, s, ref = self._quant(n, k)
            lin = UTQMLXInt8Linear(mx.array(q), mx.array(s))
            x_np = self.rng.normal(0.0, 1.0, size=(16, k)).astype(np.float32)
            x_np[3] = 0.0
            y_ref = x_np.astype(np.float64) @ ref.astype(np.float64).T
            for dt, tol in ((mx.float32, 2e-5), (mx.float16, 3e-3), (mx.bfloat16, 2e-2)):
                x = mx.array(x_np).astype(dt)
                rows = [lin(x[i:i + 1]) for i in range(16)]
                blocks = {m: lin(x[:m]) for m in (5, 8, 16)}
                mx.eval(rows, blocks)
                for m, blk in blocks.items():
                    self.assertEqual(blk.dtype, dt)
                    for i in range(m):
                        np.testing.assert_array_equal(
                            np.array(blk[i].astype(mx.float32)), np.array(rows[i][0].astype(mx.float32)),
                            err_msg=f"{n}x{k} {dt} M={m} row {i} not bit-identical to M=1",
                        )
                got = np.array(blocks[16].astype(mx.float32)).astype(np.float64)
                rel = np.linalg.norm(got - y_ref) / max(np.linalg.norm(y_ref), 1e-30)
                self.assertLess(rel, tol, f"{n}x{k} {dt} rel={rel:.3e}")
                self.assertFalse(np.any(got[3]), "zero activation row must map to zero output")

    def test_gemm_prefill_bias_and_rank3(self) -> None:
        import mlx.core as mx

        from utq.mlx import UTQMLXInt8Linear

        np = self.np
        n, k = 384, 1024
        q, s, ref = self._quant(n, k)
        bias_np = self.rng.normal(0.0, 0.1, size=(n,)).astype(np.float32)
        lin = UTQMLXInt8Linear(mx.array(q), mx.array(s), bias=mx.array(bias_np))
        for m in (1, 12, 17, 300):
            x_np = self.rng.normal(0.0, 1.0, size=(1, m, k)).astype(np.float32)
            y = lin(mx.array(x_np))
            self.assertEqual(tuple(y.shape), (1, m, n))
            y_ref = x_np[0].astype(np.float64) @ ref.astype(np.float64).T + bias_np
            got = np.array(y[0]).astype(np.float64)
            rel = np.linalg.norm(got - y_ref) / np.linalg.norm(y_ref)
            # M <= 16 runs the exact-FP32 GEMV; larger M uses the MLX GEMM (reduced-precision FP32 on M5+).
            self.assertLess(rel, 1e-4 if m <= 16 else 3e-3, f"M={m} rel={rel:.3e}")
        empty = lin(mx.zeros((0, k), dtype=mx.bfloat16))
        self.assertEqual(tuple(empty.shape), (0, n))

    def test_bind_int8_linears_and_omlx_guards(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        from utq.mlx import UTQMLXInt8Linear
        from utq.mlx import omlx as omlx_mod
        from utq.mlx.aux_bind import bind_int8_gs64_linears

        np = self.np

        class _Residual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.hc_count = 4
                self.input_mix_weight_down = nn.Linear(256, 64, bias=False)
                self.input_mix_weight_up = nn.Linear(64, 256, bias=False)
                self.input_mix_weight_up.weight = self.input_mix_weight_up.weight.astype(mx.bfloat16)

        class _Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn_hyper_connection = _Residual()

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = [_Layer()]

        model = _Model()
        self.assertFalse(omlx_mod._is_dense_bf16_residual(model.layers[0].attn_hyper_connection, nn, mx))
        q, s, ref = self._quant(64, 256)
        key = "layers.0.attn_hyper_connection.input_mix_weight_down.weight"
        raw = {key: mx.array(q), key + "_scale": mx.array(s), "unrelated.weight": mx.zeros((2, 2))}
        bound = bind_int8_gs64_linears(model, raw, {"int8_gs64_tensors": [key]})
        self.assertEqual(bound, {key, key + "_scale"})
        self.assertEqual(sorted(raw), ["unrelated.weight"])
        res = model.layers[0].attn_hyper_connection
        self.assertIs(type(res.input_mix_weight_down), UTQMLXInt8Linear)
        self.assertTrue(omlx_mod._is_int8_linear(res.input_mix_weight_down, (64, 256)))
        self.assertFalse(omlx_mod._is_int8_linear(res.input_mix_weight_down, (256, 64)))
        self.assertTrue(omlx_mod._is_dense_bf16_residual(res, nn, mx))
        x_np = self.rng.normal(0.0, 1.0, size=(1, 3, 256)).astype(np.float32)
        y = res.input_mix_weight_down(mx.array(x_np))
        np.testing.assert_allclose(np.array(y)[0], x_np[0] @ ref.T, rtol=1e-4, atol=1e-4)

        with self.assertRaises(ValueError):  # shape mismatch fails closed
            bad = {key: mx.array(q[:32]), key + "_scale": mx.array(s[:32])}
            bind_int8_gs64_linears(_Model(), bad, {"int8_gs64_tensors": [key]})
        with self.assertRaises(KeyError):  # missing companion scale fails closed
            bind_int8_gs64_linears(_Model(), {key: mx.array(q)}, {"int8_gs64_tensors": [key]})


@unittest.skipUnless(HAS_MLX, "Opt-in live Metal GPU test (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon)")
class TestUtqMlxNF4Live(unittest.TestCase):
    """NF4 PLE (`Offloaded == Resident == numpy`) and `nf4_mtp_gs64` 2D / 3D parity."""

    @classmethod
    def setUpClass(cls) -> None:
        import numpy as np

        cls.np = np
        cls.rng = np.random.default_rng(20261222)

    def _quant(self, shape: tuple[int, ...]) -> tuple[Any, Any, Any]:
        from utq.index.aux_repack import dequantize_nf4_gs64_np, quantize_nf4_gs64_np

        np = self.np
        w = self.rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        pb, sb, ps, ss = quantize_nf4_gs64_np(w)
        p = np.frombuffer(pb, dtype=np.uint8).reshape(ps)
        s = np.frombuffer(sb, dtype="<f2").reshape(ss)
        return p, s, dequantize_nf4_gs64_np(p, s)

    def test_mtp_dequant_2d_3d_bit_exact(self) -> None:
        import mlx.core as mx

        from utq.mlx.aux_quant import dequantize_nf4_gs64_mlx

        np = self.np
        for shape in ((96, 256), (3, 40, 128), (2, 8, 64)):
            p, s, ref = self._quant(shape)
            got = dequantize_nf4_gs64_mlx(mx.array(p), mx.array(s), mx.float32)
            self.assertEqual(tuple(got.shape), shape)
            np.testing.assert_array_equal(np.array(got), ref, err_msg=str(shape))
            got_bf16 = dequantize_nf4_gs64_mlx(mx.array(p), mx.array(s), mx.bfloat16)
            self.assertEqual(got_bf16.dtype, mx.bfloat16)
            want = mx.array(ref).astype(mx.bfloat16)
            np.testing.assert_array_equal(np.array(got_bf16.astype(mx.float32)), np.array(want.astype(mx.float32)))

    def test_bind_nf4_mtp_restores_or_drops(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        from utq.mlx.aux_bind import bind_nf4_mtp_tensors
        from utq.pack import aux_scale_key_for_weight

        np = self.np
        p2, s2, ref2 = self._quant((32, 128))
        p3, s3, ref3 = self._quant((4, 16, 64))
        keys = ["mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.self_attn.q_proj.weight"]
        cfg = {"nf4_mtp_gs64_tensors": keys}

        def _raw() -> dict[str, Any]:
            return {
                keys[0]: mx.array(p3), aux_scale_key_for_weight(keys[0]): mx.array(s3),
                keys[1]: mx.array(p2), aux_scale_key_for_weight(keys[1]): mx.array(s2),
            }

        class _NoMtp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(8, 8)

        class _WithMtp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mtp = nn.Linear(8, 8)

        raw = _raw()
        self.assertEqual(bind_nf4_mtp_tensors(_NoMtp(), raw, cfg, mx.float32), 0)
        self.assertEqual(raw, {})
        raw = _raw()
        self.assertEqual(bind_nf4_mtp_tensors(_WithMtp(), raw, cfg, mx.float32), 2)
        self.assertEqual(sorted(raw), sorted(keys))
        np.testing.assert_array_equal(np.array(raw[keys[0]]), ref3)
        np.testing.assert_array_equal(np.array(raw[keys[1]]), ref2)

    def _ple_file(self, td: pathlib.Path, rows: int, dims: int, shards: int) -> tuple[pathlib.Path, list[Any]]:
        tensors: dict[str, tuple[str, list[int], bytes]] = {}
        refs = []
        pfx = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
        for i in range(shards):
            p, s, ref = self._quant((rows, dims))
            tensors[f"{pfx}.shard_{i}.weight"] = ("U8", list(p.shape), p.tobytes())
            tensors[f"{pfx}.shard_{i}.weight_scale"] = ("F16", list(s.shape), s.tobytes())
            refs.append((p, s, ref))
        path = td / "model-ple.safetensors"
        _write_safetensors(path, tensors)
        return path, refs

    def test_offloaded_equals_resident_equals_numpy(self) -> None:
        import mlx.core as mx

        from utq.mlx import OffloadedNF4NGramEmbedding, ResidentNF4NGramEmbedding
        from utq.pack import read_safetensors_header

        np = self.np
        with tempfile.TemporaryDirectory() as tdn:
            path, refs = self._ple_file(pathlib.Path(tdn), rows=97, dims=128, shards=2)
            hdr, off, _ = read_safetensors_header(path)
            pfx = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1"
            w_t, s_t = hdr[f"{pfx}.weight"], hdr[f"{pfx}.weight_scale"]
            ref = refs[1][2]
            idx = np.array([[0, 96, 5], [17, 17, 50]], dtype=np.int32)
            for dt in (mx.float32, mx.bfloat16):
                off_mod = OffloadedNF4NGramEmbedding(path, w_t, off, path, s_t, off, out_dtype=dt)
                self.assertEqual((off_mod.num_embeddings, off_mod.dims), (97, 128))
                self.assertEqual(off_mod.parameters(), {})
                packed, scales = off_mod.read_rows(0, 97)
                res_mod = ResidentNF4NGramEmbedding(mx.array(packed), mx.array(scales.view("<f2")), out_dtype=dt)
                y_off, y_res = off_mod(idx), res_mod(mx.array(idx))
                self.assertEqual(tuple(y_off.shape), (2, 3, 128))
                self.assertEqual((y_off.dtype, y_res.dtype), (dt, dt))
                want = mx.array(ref[idx]).astype(dt).astype(mx.float32)
                np.testing.assert_array_equal(np.array(y_off.astype(mx.float32)), np.array(want))
                np.testing.assert_array_equal(np.array(y_res.astype(mx.float32)), np.array(want))
            sliced = OffloadedNF4NGramEmbedding(path, w_t, off, path, s_t, off, row_offset=10, num_rows=20,
                                                out_dtype=mx.float32)
            np.testing.assert_array_equal(np.array(sliced(np.array([0, 19]))), ref[[10, 29]])
            with self.assertRaises(IndexError):
                sliced(np.array([20]))

    def test_prepare_mlx_nf4_ple_binds_skeleton(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        from utq.mlx import OffloadedNF4NGramEmbedding, ResidentNF4NGramEmbedding
        from utq.mlx.ple_nf4 import prepare_mlx_nf4_ple

        np = self.np

        class _Ngram(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.shards = [nn.Embedding(64, 128) for _ in range(2)]

        class _PleEmb(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ngram_embedding = _Ngram()

        class _Ple(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ple_embedding = _PleEmb()

        class _Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ple = _Ple()

        class _Lm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = [_Layer()]

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = _Lm()

        with tempfile.TemporaryDirectory() as tdn:
            path, refs = self._ple_file(pathlib.Path(tdn), rows=64, dims=128, shards=2)
            for mode, cls in (("0", OffloadedNF4NGramEmbedding), ("1", ResidentNF4NGramEmbedding)):
                model = _Model()
                with mock.patch.dict(os.environ, {"UTQ_MLX_RESIDENT_PLE": mode}):
                    skip_files, handled, stats = prepare_mlx_nf4_ple(model, [path], out_dtype=mx.float32)
                self.assertEqual(skip_files, {path})
                self.assertEqual(len(handled), 4)
                self.assertEqual((stats["nf4_ple_layers"], stats["resident"]), (1, mode == "1"))
                shards = model.language_model.layers[0].ple.ple_embedding.ngram_embedding.shards
                for sidx, shard in enumerate(shards):
                    self.assertIs(type(shard), cls)
                    got = shard(mx.array([3, 63], dtype=mx.int32))
                    np.testing.assert_array_equal(np.array(got), refs[sidx][2][[3, 63]])
                    # Both resident and mmap must reject 64-bit wraparound (2**32) and floats identically
                    with self.assertRaises(IndexError):
                        shard(mx.array([1 << 32], dtype=mx.int64))
                    with self.assertRaises(IndexError):
                        shard(mx.array([-1], dtype=mx.int32))
                    with self.assertRaises(TypeError):
                        shard(mx.array([1.5], dtype=mx.float32))
            bad = _Model()
            bad.language_model.layers[0].ple.ple_embedding.ngram_embedding.shards.append(nn.Embedding(64, 128))
            with self.assertRaises(ValueError):  # incomplete shard set fails closed
                prepare_mlx_nf4_ple(bad, [path])

    def test_resident_ple_zero_swap_and_budget_guards(self) -> None:
        from utq.mlx.ple_nf4 import want_resident_ple

        info_64g = {"memory_size": 64 * 1024**3, "max_recommended_working_set_size": 48 * 1024**3}
        # Remaining checkpoint budget pushes auto back to mmap; forced mode raises MemoryError
        self.assertFalse(
            want_resident_ple(
                "auto", 10 * 1024**3, info_64g, 1 * 1024**3, extra_required_bytes=32 * 1024**3, swap_used_bytes=0
            )
        )
        with self.assertRaises(MemoryError):
            want_resident_ple(
                "1", 10 * 1024**3, info_64g, 1 * 1024**3, extra_required_bytes=32 * 1024**3, swap_used_bytes=0
            )
        # Non-zero macOS swap disables auto residency and refuses forced residency
        self.assertFalse(
            want_resident_ple(
                "auto", 10 * 1024**3, info_64g, 0, extra_required_bytes=0, swap_used_bytes=64 * 1024**2
            )
        )
        with self.assertRaises(MemoryError):
            want_resident_ple(
                "1", 10 * 1024**3, info_64g, 0, extra_required_bytes=0, swap_used_bytes=64 * 1024**2
            )
        # Failed or malformed macOS swap probe must fail closed (auto->False, forced->MemoryError)
        with mock.patch("utq.mlx.ple_nf4._macos_swap_used_bytes", return_value=None):
            self.assertFalse(want_resident_ple("auto", 10 * 1024**3, info_64g, 0, extra_required_bytes=0))
            with self.assertRaises(MemoryError):
                want_resident_ple("1", 10 * 1024**3, info_64g, 0, extra_required_bytes=0)
        from utq.mlx.ple_nf4 import _macos_swap_used_bytes

        for bad_out in ("total = 0.00M  used = 0garbage  free = 0.00M", "used = 0.50X"):
            with mock.patch("utq.mlx.ple_nf4.sys.platform", "darwin"), mock.patch(
                "utq.mlx.ple_nf4.subprocess.run", return_value=mock.Mock(returncode=0, stdout=bad_out)
            ):
                self.assertIsNone(_macos_swap_used_bytes())

    def test_int8_linear_rejects_stale_geometry_and_non_f16_scales(self) -> None:
        import mlx.core as mx
        import numpy as np

        from utq.mlx import UTQMLXInt8Linear

        w = mx.zeros((16, 128), dtype=mx.int8)
        s_f16 = mx.ones((16, 2), dtype=mx.float16)
        with self.assertRaises(ValueError):
            UTQMLXInt8Linear(w, s_f16.astype(mx.float32))
        lin = UTQMLXInt8Linear(w, s_f16)
        # Mutating weight to a smaller shape must be re-validated instead of dispatching stale geometry
        lin.weight = mx.zeros((8, 128), dtype=mx.int8)
        with self.assertRaises(ValueError):
            lin(mx.zeros((1, 128), dtype=mx.bfloat16))
        # Exact rows across M=1..16
        lin2 = UTQMLXInt8Linear(
            mx.array(np.random.default_rng(5).integers(-127, 128, size=(32, 128), dtype=np.int8)),
            mx.array(np.full((32, 2), 0.02, dtype=np.float16)),
        )
        x16 = mx.array(np.random.default_rng(6).normal(0.0, 1.0, size=(16, 128)).astype(np.float32)).astype(mx.bfloat16)
        y1 = np.array(lin2(x16[:1]).astype(mx.float32))[0]
        for m in (2, 5, 8, 16):
            ym = np.array(lin2(x16[:m]).astype(mx.float32))[0]
            np.testing.assert_array_equal(ym, y1)


@unittest.skipUnless(HAS_MLX, "Opt-in live Metal GPU test (set UTQ_RUN_METAL_GPU_TESTS=1 on Apple Silicon)")
class TestUtqMlxDenseNaxPrefillLive(unittest.TestCase):
    """Dense `UTQMLXLinear` prefill (Metal 4 NAX on M5+, MSL 3.2 elsewhere) matches the dequant oracle."""

    def test_dense_prefill_regimes_match_dequant_reference(self) -> None:
        import mlx.core as mx
        import numpy as np

        from utq.mlx import UTQMLXLinear, dequantize_utq_mlx

        mx.random.seed(20261223)
        out_n, in_k = 256, 512
        tw = mx.random.randint(0, 2**31 - 1, shape=(out_n // 32, in_k // 8, 32), dtype=mx.uint32)
        sr = (0.05 + 0.05 * mx.random.uniform(shape=(out_n,))).astype(mx.float32)
        su = mx.random.randint(0, 2**31 - 1, shape=(in_k // 32,), dtype=mx.uint32)
        lin = UTQMLXLinear(tw, sr, su, codebook_id=2, orig_shape=(out_n, in_k))
        w_ref = np.array(dequantize_utq_mlx(tw, sr, su, codebook_id=2, orig_shape=(out_n, in_k),
                                            out_dtype=mx.float32)).astype(np.float64)
        rng = np.random.default_rng(7)
        # One M per dense prefill regime: small-M (<= 32), mid (< 256) and large (>= 256) tiles.
        for m in (24, 96, 320):
            x_np = rng.normal(0.0, 1.0, size=(1, m, in_k)).astype(np.float32)
            x_bf16 = mx.array(x_np).astype(mx.bfloat16)
            y = lin(x_bf16)
            y_row0 = lin(x_bf16[:, :1])
            mx.eval(y, y_row0)
            self.assertEqual(tuple(y.shape), (1, m, out_n))
            x_ref = np.array(x_bf16.astype(mx.float32)).astype(np.float64)[0]
            y_ref = x_ref @ w_ref.T
            got = np.array(y.astype(mx.float32)).astype(np.float64)[0]
            rel = np.linalg.norm(got - y_ref) / np.linalg.norm(y_ref)
            self.assertLess(rel, 8e-3, f"M={m} rel={rel:.3e}")
            rel0 = np.linalg.norm(np.array(y_row0.astype(mx.float32))[0, 0] - y_ref[0]) / np.linalg.norm(y_ref[0])
            self.assertLess(rel0, 8e-3, f"M={m} decode row rel={rel0:.3e}")


if __name__ == "__main__":
    unittest.main()
