#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests for the native Apple Silicon Metal 3.2+ UTQ trellis encoder.

Offline contract tests (source discovery, provenance hashing, LUT/mode validation, backend
resolution, CLI `--device` and toolchain error mapping) run on every host with Python stdlib only.
Live Apple Silicon Metal GPU tests are strictly opt-in (`UTQ_RUN_METAL_GPU_TESTS=1`) so default
lint / unittest discovery never touches a GPU or writes `~/.cache/utq`; when enabled, they verify
bit-exact FMA Viterbi parity (0 word diffs, 0 Wq diffs) across all 15 valid `(cb_id, rate_x2)`
pairs, odd/even warmup steps, Block-8 LDLQ, and Dense + MoE end-to-end `utq quantize` +
`utq verify --strict-align --check-sha256` + `utq.decode` / `utq_decode_ref` roundtrip.
"""
from __future__ import annotations

import contextlib
import ctypes
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
UTQ_REF = str(UTQ_ROOT / "reference")
for _p in (UTQ_PY, UTQ_REF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utq import cli  # noqa: E402
from utq.encode.metal import (  # noqa: E402
    MetalToolchainError,
    _find_clangxx,
    _locate_metal_encoder_sources,
    _validate_cb_rate_lut,
    get_metal_encoder_source_tag,
    is_metal_encoder_available,
)
from utq.pack import (  # noqa: E402
    CB_SPECS,
    UTQ_MUL_CONST,
)

try:
    import numpy as np  # type: ignore[import-not-found]
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch  # type: ignore[import-not-found]
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import safetensors.torch  # type: ignore[import-not-found]  # noqa: F401
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

RUN_LIVE_METAL = os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")
CAN_RUN_LIVE_METAL = RUN_LIVE_METAL and is_metal_encoder_available() and HAS_NUMPY

ALL_15_VALID_MODES: tuple[tuple[int, int], ...] = (
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (1, 8),
    (1, 9),
    (1, 10),
    (1, 11),
    (1, 12),
    (2, 8),
    (2, 9),
    (2, 10),
    (2, 11),
    (2, 12),
)


def _run_cli_inproc(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


_CPP_FMA_VITERBI_REF_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static constexpr uint32_t UTQ_MUL_CONST = 0x6B859E4Du;
static constexpr uint32_t TRELLIS_S = 65536u;

static void run_sweep(
    const float* cb_table,
    const float* target_256,
    uint32_t k_even,
    uint32_t k_odd,
    int start_step,
    int num_steps,
    const std::vector<float>& in_cost,
    std::vector<float>& out_cost,
    std::vector<uint8_t>* bp_out
) {
    std::vector<float> cur = in_cost;
    std::vector<float> nxt(TRELLIS_S);
    for (int st = 0; st < num_steps; ++st) {
        const int i = start_step + st;
        const uint32_t k = ((i & 1) == 0) ? k_even : k_odd;
        const uint32_t B = 1u << k;
        const uint32_t M = TRELLIS_S >> k;
        const float wi = target_256[i];
        uint8_t* bp_row = bp_out ? (bp_out->data() + static_cast<size_t>(i) * TRELLIS_S) : nullptr;
        for (uint32_t lo = 0u; lo < M; ++lo) {
            const uint32_t base = lo << k;
            float best = cur[base];
            uint8_t bd = 0u;
            for (uint32_t d = 1u; d < B; ++d) {
                const float v = cur[base + d];
                if (v < best) {
                    best = v;
                    bd = static_cast<uint8_t>(d);
                }
            }
            if (bp_row) bp_row[lo] = bd;
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t ns = (b << (16u - k)) | lo;
                const float diff = cb_table[ns] - wi;
                nxt[ns] = std::fmaf(diff, diff, best);
            }
        }
        cur.swap(nxt);
    }
    out_cost.swap(cur);
}

static uint32_t run_backtrack(
    uint32_t end_state,
    uint32_t k_even,
    uint32_t k_odd,
    const std::vector<uint8_t>& bp,
    uint8_t br[256]
) {
    uint32_t s = end_state;
    for (int i = 255; i >= 0; --i) {
        const uint32_t k = ((i & 1) == 0) ? k_even : k_odd;
        const uint32_t b = s >> (16u - k);
        const uint32_t lo = s & ((1u << (16u - k)) - 1u);
        const uint32_t drop = bp[static_cast<size_t>(i) * TRELLIS_S + lo];
        br[i] = static_cast<uint8_t>(b);
        s = (lo << k) | drop;
    }
    return s;
}

} // namespace

extern "C" int utq_ref_viterbi_tiles(
    const float* w_tiles,
    int n_tiles,
    const float* lut_pos,
    int cb_id,
    int rate_x2,
    int warm_steps,
    float* wq_out,
    uint32_t* words_out,
    int* out_closed,
    int* out_fallback
) {
    if (!w_tiles || !lut_pos || !wq_out || !words_out || n_tiles <= 0) return -1;
    uint32_t shift = 0u;
    uint32_t half = 0u;
    if (cb_id == 0) { shift = 25u; half = 64u; }
    else if (cb_id == 1) { shift = 23u; half = 256u; }
    else if (cb_id == 2) { shift = 22u; half = 512u; }
    else return -2;

    if (rate_x2 < 3 || rate_x2 > 12) return -2;
    const uint32_t k_even = static_cast<uint32_t>(rate_x2 >> 1);
    const uint32_t k_odd  = static_cast<uint32_t>((rate_x2 + 1) >> 1);
    const uint32_t nwords = 4u * static_cast<uint32_t>(rate_x2);

    std::vector<float> cb_table(TRELLIS_S);
    for (uint32_t s = 0u; s < TRELLIS_S; ++s) {
        const uint32_t h = (s * UTQ_MUL_CONST) >> shift;
        const float mag = lut_pos[h & (half - 1u)];
        cb_table[s] = ((h & half) != 0u) ? -mag : mag;
    }

    std::vector<float> c0(TRELLIS_S), c1(TRELLIS_S), c2(TRELLIS_S);
    std::vector<uint8_t> bp(256u * TRELLIS_S);
    int tot_closed = 0;
    int tot_fallback = 0;

    for (int t = 0; t < n_tiles; ++t) {
        const float* wt = w_tiles + static_cast<size_t>(t) * 256u;
        std::fill(c0.begin(), c0.end(), 0.0f);
        run_sweep(cb_table.data(), wt, k_even, k_odd, 256 - warm_steps, warm_steps, c0, c1, nullptr);
        float min_c = c1[0];
        for (uint32_t s = 1u; s < TRELLIS_S; ++s) {
            if (c1[s] < min_c) min_c = c1[s];
        }
        for (uint32_t s = 0u; s < TRELLIS_S; ++s) {
            c1[s] -= min_c;
        }
        run_sweep(cb_table.data(), wt, k_even, k_odd, 0, 256, c1, c2, &bp);

        uint32_t bs = 0u;
        float bc = c2[0];
        for (uint32_t s = 1u; s < TRELLIS_S; ++s) {
            if (c2[s] < bc) {
                bc = c2[s];
                bs = s;
            }
        }

        uint8_t br[256];
        const uint32_t s_start = run_backtrack(bs, k_even, k_odd, bp, br);
        bool closed = true;
        if (s_start != bs) {
            uint8_t br2[256];
            const uint32_t s_try = run_backtrack(s_start, k_even, k_odd, bp, br2);
            if (s_try == s_start) {
                std::memcpy(br, br2, sizeof(br));
            } else {
                closed = false;
                std::fill(c0.begin(), c0.end(), 1e30f);
                c0[s_start] = 0.0f;
                run_sweep(cb_table.data(), wt, k_even, k_odd, 0, 256, c0, c2, &bp);
                run_backtrack(s_start, k_even, k_odd, bp, br);
            }
        }
        if (closed) ++tot_closed;
        else ++tot_fallback;

        uint32_t* tw = words_out + static_cast<size_t>(t) * nwords;
        std::memset(tw, 0, nwords * sizeof(uint32_t));
        uint32_t bit_pos = 0u;
        for (int i = 0; i < 256; ++i) {
            const uint32_t k = ((i & 1) == 0) ? k_even : k_odd;
            const uint32_t val = static_cast<uint32_t>(br[i]) & ((1u << k) - 1u);
            const uint32_t w = bit_pos >> 5;
            const uint32_t o = bit_pos & 31u;
            tw[w] |= (val << o);
            if (o + k > 32u) {
                tw[w + 1u] |= (val >> (32u - o));
            }
            bit_pos += k;
        }

        float* wq = wq_out + static_cast<size_t>(t) * 256u;
        uint32_t s_cur = s_start;
        for (int i = 0; i < 256; ++i) {
            const uint32_t k = ((i & 1) == 0) ? k_even : k_odd;
            s_cur = (s_cur >> k) | (static_cast<uint32_t>(br[i]) << (16u - k));
            wq[i] = cb_table[s_cur];
        }
    }

    if (out_closed) *out_closed = tot_closed;
    if (out_fallback) *out_fallback = tot_fallback;
    return 0;
}
"""


def _compile_cpp_fma_viterbi_ref(work_dir: pathlib.Path) -> ctypes.CDLL:
    """Compile the standalone C++17 `std::fmaf` exact Viterbi reference into `work_dir`."""
    src_path = work_dir / "utq_ref_viterbi.cpp"
    lib_path = work_dir / "libutq_ref_viterbi.dylib"
    src_path.write_text(_CPP_FMA_VITERBI_REF_SRC, encoding="utf-8")
    clangxx = _find_clangxx()
    cmd = [
        clangxx,
        "-std=c++17",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-dynamiclib",
        str(src_path),
        "-o",
        str(lib_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed compiling C++ FMA Viterbi reference:\n{proc.stderr}")
    lib = ctypes.CDLL(str(lib_path))
    lib.utq_ref_viterbi_tiles.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.utq_ref_viterbi_tiles.restype = ctypes.c_int
    return lib


def _run_cpp_fma_viterbi_matrix(
    ref_lib: ctypes.CDLL,
    W_3d: "np.ndarray",
    lut_pos: "np.ndarray",
    cb_id: int,
    rate_x2: int,
    warm_steps: int,
) -> tuple["np.ndarray", "np.ndarray", int, int]:
    """Run exact `std::fmaf` C++ Viterbi reference over all tiles of `W_3d [E, N, K]`."""
    E, N, K = int(W_3d.shape[0]), int(W_3d.shape[1]), int(W_3d.shape[2])
    n_rt, n_cb = N // 32, K // 8
    n_tiles = E * n_rt * n_cb
    # Arrange into [E, n_rt, n_cb, 32, 8] -> [n_tiles, 256]
    tiles = np.ascontiguousarray(
        W_3d.reshape(E, n_rt, 32, n_cb, 8).transpose(0, 1, 3, 2, 4).reshape(n_tiles, 256),
        dtype=np.float32,
    )
    lut_c = np.ascontiguousarray(lut_pos, dtype=np.float32)
    nwords = 4 * rate_x2
    wq_flat = np.empty((n_tiles, 256), dtype=np.float32)
    words_flat = np.empty((n_tiles, nwords), dtype=np.uint32)
    c_cl = ctypes.c_int(0)
    c_fb = ctypes.c_int(0)
    rc = ref_lib.utq_ref_viterbi_tiles(
        ctypes.c_void_p(tiles.ctypes.data),
        n_tiles,
        ctypes.c_void_p(lut_c.ctypes.data),
        int(cb_id),
        int(rate_x2),
        int(warm_steps),
        ctypes.c_void_p(wq_flat.ctypes.data),
        ctypes.c_void_p(words_flat.ctypes.data),
        ctypes.byref(c_cl),
        ctypes.byref(c_fb),
    )
    if rc != 0:
        raise RuntimeError(f"utq_ref_viterbi_tiles failed with rc={rc}")
    wq_out = wq_flat.reshape(E, n_rt, n_cb, 32, 8).transpose(0, 1, 3, 2, 4).reshape(E, N, K)
    words_out = words_flat.reshape(E, n_rt, n_cb, nwords)
    return wq_out, words_out, int(c_cl.value), int(c_fb.value)


class TestUtqMetalEncoderOffline(unittest.TestCase):
    """Stdlib-only tests for Metal encoder discovery, provenance, validation, backend selection, and CLI."""

    def test_metal_encoder_sources_and_provenance_tag(self) -> None:
        msrc, mmsrc, inc_dir = _locate_metal_encoder_sources()
        self.assertEqual(msrc.name, "utq_trellis_enc.metal")
        self.assertEqual(mmsrc.name, "utq_metal_enc.mm")
        self.assertTrue((inc_dir / "utq_v1.h").is_file())
        self.assertIn(f"0x{UTQ_MUL_CONST:08X}u", _CPP_FMA_VITERBI_REF_SRC)
        self.assertIn(f"0x{UTQ_MUL_CONST:08X}u", msrc.read_text(encoding="utf-8"))

        with mock.patch.dict(os.environ, {"UTQ_METAL_ENC_LIB": "", "UTQ_METAL_ENC_METALLIB": ""}, clear=False):
            tag1 = get_metal_encoder_source_tag()
            tag2 = get_metal_encoder_source_tag()
        self.assertTrue(tag1.startswith("metal_"))
        self.assertEqual(len(tag1), len("metal_") + 12)
        self.assertEqual(tag1, tag2)

    def test_provenance_tag_hashes_shader_and_lib_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mtlb_a = root / "shader_a.metallib"
            mtlb_b = root / "shader_b.metallib"
            dylib_a = root / "lib_a.dylib"
            dylib_b = root / "lib_b.dylib"
            mtlb_a.write_bytes(b"MTLB_SHADER_V1")
            mtlb_b.write_bytes(b"MTLB_SHADER_V2")
            dylib_a.write_bytes(b"DYLIB_V1")
            dylib_b.write_bytes(b"DYLIB_V2")

            with mock.patch.dict(os.environ, {"UTQ_METAL_ENC_LIB": "", "UTQ_METAL_ENC_METALLIB": ""}, clear=False):
                tag_src = get_metal_encoder_source_tag()

            # Changing UTQ_METAL_ENC_METALLIB alone MUST change the provenance tag
            with mock.patch.dict(os.environ, {"UTQ_METAL_ENC_LIB": "", "UTQ_METAL_ENC_METALLIB": str(mtlb_a)}, clear=False):
                tag_ma = get_metal_encoder_source_tag()
            with mock.patch.dict(os.environ, {"UTQ_METAL_ENC_LIB": "", "UTQ_METAL_ENC_METALLIB": str(mtlb_b)}, clear=False):
                tag_mb = get_metal_encoder_source_tag()
            self.assertTrue(tag_ma.startswith("mext_"))
            self.assertTrue(tag_mb.startswith("mext_"))
            self.assertNotEqual(tag_ma, tag_src)
            self.assertNotEqual(tag_ma, tag_mb)

            # Even when UTQ_METAL_ENC_LIB is active, changing UTQ_METAL_ENC_METALLIB MUST change the tag
            with mock.patch.dict(
                os.environ,
                {"UTQ_METAL_ENC_LIB": str(dylib_a), "UTQ_METAL_ENC_METALLIB": str(mtlb_a)},
                clear=False,
            ):
                tag_la_ma = get_metal_encoder_source_tag()
            with mock.patch.dict(
                os.environ,
                {"UTQ_METAL_ENC_LIB": str(dylib_a), "UTQ_METAL_ENC_METALLIB": str(mtlb_b)},
                clear=False,
            ):
                tag_la_mb = get_metal_encoder_source_tag()
            with mock.patch.dict(
                os.environ,
                {"UTQ_METAL_ENC_LIB": str(dylib_b), "UTQ_METAL_ENC_METALLIB": str(mtlb_a)},
                clear=False,
            ):
                tag_lb_ma = get_metal_encoder_source_tag()
            self.assertNotEqual(tag_la_ma, tag_la_mb)
            self.assertNotEqual(tag_la_ma, tag_lb_ma)

            # Nonexistent override paths fail closed
            with mock.patch.dict(
                os.environ,
                {"UTQ_METAL_ENC_LIB": "", "UTQ_METAL_ENC_METALLIB": str(root / "missing.metallib")},
                clear=False,
            ):
                with self.assertRaises(FileNotFoundError):
                    get_metal_encoder_source_tag()

    def test_lut_length_and_mode_validation_before_c_call(self) -> None:
        for cb_id, rate_x2 in ALL_15_VALID_MODES:
            _, half, _ = CB_SPECS[cb_id]
            _validate_cb_rate_lut(cb_id, rate_x2, (half,))
            # Too short, too long, and 2D LUT shapes must fail closed with ValueError
            for bad_shape in ((half - 1,), (half + 1,), (1, half), ()):
                with self.assertRaises(ValueError):
                    _validate_cb_rate_lut(cb_id, rate_x2, bad_shape)

        for bad_cb, bad_rx2 in ((1, 5), (2, 7), (0, 8), (0, 12), (0, 2), (2, 13), (3, 5), (-1, 5)):
            with self.assertRaises(ValueError):
                _validate_cb_rate_lut(bad_cb, bad_rx2, (512,))

    def test_pipeline_backend_auto_and_explicit_resolution(self) -> None:
        from utq.pipeline import _resolve_quantize_backend

        fake_cuda_off = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0))
        fake_cuda_on = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2))

        with mock.patch("utq.pipeline.is_apple_silicon_macos", return_value=True):
            self.assertEqual(_resolve_quantize_backend(None, None, fake_cuda_off), ("metal", [0]))
            self.assertEqual(_resolve_quantize_backend("auto", None, fake_cuda_off), ("metal", [0]))
            self.assertEqual(_resolve_quantize_backend("metal", None, fake_cuda_off), ("metal", [0]))
            self.assertEqual(_resolve_quantize_backend("mps", None, fake_cuda_off), ("metal", [0]))
            self.assertEqual(_resolve_quantize_backend("auto", None, fake_cuda_on), ("cuda", [0, 1]))
            self.assertEqual(_resolve_quantize_backend("cuda:1", None, fake_cuda_on), ("cuda", [1]))
            with self.assertRaises(ValueError):
                _resolve_quantize_backend("metal", [0], fake_cuda_off)
            with self.assertRaises(ValueError):
                _resolve_quantize_backend("cpu", None, fake_cuda_off)

        with mock.patch("utq.pipeline.is_apple_silicon_macos", return_value=False):
            with self.assertRaises(RuntimeError):
                _resolve_quantize_backend("auto", None, fake_cuda_off)
            with self.assertRaises(RuntimeError):
                _resolve_quantize_backend("metal", None, fake_cuda_off)

    def test_cli_quantize_device_flag_and_metal_toolchain_errors(self) -> None:
        rc_bad, _, err_bad = _run_cli_inproc(
            ["quantize", "./m", "-o", "./out", "-b", "2.5", "--device", "tpu"]
        )
        self.assertEqual(rc_bad, 2)
        self.assertIn("invalid --device", err_bad)

        rc_conf, _, err_conf = _run_cli_inproc(
            ["quantize", "./m", "-o", "./out", "-b", "2.5", "--device", "metal", "--gpus", "0"]
        )
        self.assertEqual(rc_conf, 2)
        self.assertIn("cannot be combined", err_conf)

        rc_mps_conf, _, err_mps_conf = _run_cli_inproc(
            ["quantize", "./m", "-o", "./out", "-b", "2.5", "--device", "mps", "--gpus", "0"]
        )
        self.assertEqual(rc_mps_conf, 2)
        self.assertIn("cannot be combined", err_mps_conf)

        # Missing Apple CLT / clang++ and Metal compiler errors must map to exit code 2 with install hint
        import utq.pipeline as pipeline_mod

        with (
            mock.patch.object(cli.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(
                pipeline_mod,
                "quantize_model",
                side_effect=FileNotFoundError("Could not locate `clang++` to compile the Apple Silicon Metal encoder."),
            ),
        ):
            rc_missing, _, err_missing = _run_cli_inproc(
                ["quantize", "./m", "-o", "./out", "-b", "2.5", "--device", "metal", "--allow-rtn-fallback"]
            )
            self.assertEqual(rc_missing, 2)
            self.assertIn("xcode-select --install", err_missing)

        with (
            mock.patch.object(cli.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(
                pipeline_mod,
                "quantize_model",
                side_effect=MetalToolchainError("xcrun metal failed compiling utq_trellis_enc.metal"),
            ),
        ):
            rc_compile, _, err_compile = _run_cli_inproc(
                ["quantize", "./m", "-o", "./out", "-b", "2.5", "--device", "metal", "--allow-rtn-fallback"]
            )
            self.assertEqual(rc_compile, 2)
            self.assertIn("xcode-select --install", err_compile)
            self.assertIn("MetalToolchain", err_compile)


if __name__ == "__main__":
    unittest.main()
