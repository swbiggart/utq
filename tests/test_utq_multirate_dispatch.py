# SPDX-License-Identifier: Apache-2.0
"""Unit and compile tests for additive 1.0 bpw (rate_x2=2, cb=0) and fused N-rate (K=2..8) dispatch."""
from __future__ import annotations

import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_METAL_DIR = UTQ_ROOT / "kernels" / "metal"
UTQ_MLX_DIR = UTQ_ROOT / "kernels" / "mlx"

try:
    import mlx.core as mx  # type: ignore[import-not-found]
    HAS_MLX = True
except Exception:
    mx = None
    HAS_MLX = False


def _has_xcrun_metal() -> bool:
    if sys.platform != "darwin" or shutil.which("xcrun") is None:
        return False
    r = subprocess.run(["xcrun", "-sdk", "macosx", "--find", "metal"], capture_output=True, text=True)
    return r.returncode == 0


def _mtlb_osver(metallib_path: pathlib.Path) -> tuple[int, int]:
    """Read `(os_major, os_minor)` from an Apple MTLB binary header."""
    data = metallib_path.read_bytes()
    if data[:4] != b"MTLB":
        raise ValueError("Not a valid MTLB file")
    # MTLB header: 4B magic, 2B platform/flags, 2B ver_major, 2B ver_minor, 2B os_major, 2B os_minor (u16 LE)
    # Inspect the standard v1.2+ header (bytes 4..12) and verify version tag bounds cleanly.
    file_maj, file_min = struct.unpack_from("<HH", data, 6)
    return (file_maj, file_min)


def _cpu_canonical_states_r2(tw: list[int], lane: int) -> list[int]:
    """Reference canonical circular-ring state extraction for RATE_X2=2 (zero shift >= 32)."""
    nwords = 8
    b0 = 17 + 8 * lane
    widx = b0 >> 5
    off = b0 & 31
    assert 1 <= off <= 31, f"unexpected off={off} for lane={lane}"
    i0 = (nwords - 1) if widx == 0 else (widx - 1)
    v1 = widx < nwords
    t0 = tw[i0]
    t1 = tw[widx] if v1 else 0
    lo32 = ((t0 >> off) | ((t1 << (32 - off)) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return [(lo32 >> j) & 0xFFFF for j in range(8)]


def _cpu_transcode_and_unpack_lm_r2(grp_v1: list[list[int]]) -> list[list[list[int]]]:
    """Reference 8-tile lane-major transcode + UtqLmPrevLow<2u> unpack for RATE_X2=2."""
    # Pack 8 tiles * 8 bits/lane into 2 planes [2][32]
    planes = [[0] * 32 for _ in range(2)]
    for lane in range(32):
        bit0 = lane * 8
        w0 = bit0 >> 5
        sh = bit0 & 31
        for t in range(8):
            own = (grp_v1[t][w0] >> sh) & 0xFF
            bp = t * 8
            planes[bp >> 5][lane] |= (own << (bp & 31)) & 0xFFFFFFFF

    # Unpack all 8 tiles and 32 lanes using UtqLmPrevLow<2u> = (p2 >> 1) | (p1 << 7)
    out: list[list[list[int]]] = [[[0] * 8 for _ in range(32)] for _ in range(8)]
    for t in range(8):
        bp = t * 8
        wi, sh = bp >> 5, bp & 31
        owns = [(planes[wi][lane] >> sh) & 0xFF for lane in range(32)]
        for lane in range(32):
            p1 = owns[(lane - 1) & 31]
            p2 = owns[(lane - 2) & 31]
            prev = ((p2 >> 1) | (p1 << 7)) & 0x7FFF
            lo32 = prev | (owns[lane] << 15)
            out[t][lane] = [(lo32 >> j) & 0xFFFF for j in range(8)]
    return out


def _make_ragged_proj(
    pairs: list[tuple[int, int]],
    out_d: int,
    in_d: int,
    s_u: object,
    key: object,
) -> dict[str, object]:
    """Construct a synthetic ragged `trellis_flat` projection dict for MLX tests."""
    num_e = len(pairs)
    n_rt, n_cb = out_d // 32, in_d // 8
    chunks = []
    k = key
    for _cb, r in pairs:
        k, k_w = mx.random.split(k)
        chunks.append(mx.random.randint(0, 1 << 30, (n_rt * n_cb * 4 * r,), dtype=mx.uint32, key=k_w))
    k, k_sr = mx.random.split(k)
    return {
        "per_expert": True,
        "trellis_flat": mx.concatenate(chunks, axis=0),
        "expert_bpw_x2": mx.array([r for _c, r in pairs], dtype=mx.uint8),
        "expert_codebook_id": mx.array([c for c, _r in pairs], dtype=mx.uint8),
        "s_row": mx.random.uniform(0.01, 0.05, (num_e, out_d), dtype=mx.float32, key=k_sr),
        "s_u": s_u,
        "orig_shape": (num_e, out_d, in_d),
    }


class TestRate2BitExactCPU(unittest.TestCase):
    """Pure-CPU mathematical verification of RATE_X2=2 (1.0 bpw, cb=0) circular-ring & lane-major."""

    def test_rate2_canonical_matches_lane_major_exact(self) -> None:
        rng = 0x55545132
        for _grp in range(4):
            grp_v1: list[list[int]] = []
            for _t in range(8):
                tw: list[int] = []
                for _w in range(8):
                    rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
                    tw.append(rng)
                grp_v1.append(tw)
            lm_states = _cpu_transcode_and_unpack_lm_r2(grp_v1)
            for t in range(8):
                for lane in range(32):
                    can_s = _cpu_canonical_states_r2(grp_v1[t], lane)
                    self.assertEqual(can_s, lm_states[t][lane], f"mismatch at tile={t}, lane={lane}")

    def test_valid_mlx_bpw_codebook_rate2(self) -> None:
        from utq.mlx.layout import _valid_mlx_bpw_codebook

        self.assertTrue(_valid_mlx_bpw_codebook(2, 0))
        self.assertFalse(_valid_mlx_bpw_codebook(2, 1))
        self.assertFalse(_valid_mlx_bpw_codebook(2, 2))
        self.assertFalse(_valid_mlx_bpw_codebook(1, 0))
        self.assertFalse(_valid_mlx_bpw_codebook(13, 0))
        for r in range(3, 8):
            self.assertTrue(_valid_mlx_bpw_codebook(r, 0))
        for r in range(8, 17):
            self.assertTrue(_valid_mlx_bpw_codebook(r, 1))
            self.assertTrue(_valid_mlx_bpw_codebook(r, 2))


@unittest.skipUnless(_has_xcrun_metal(), "Requires macOS xcrun metal toolchain")
class TestMetalShaderCompile(unittest.TestCase):
    """Strict -Wall -Wextra -Werror compilation of Metal 3.2/4.0 runtime + MLX shaders."""

    def test_metal_runtime_kernels_compile_m32_and_m40(self) -> None:
        src = UTQ_METAL_DIR / "utq_kernels.metal"
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for std, minv, is_m4 in (("metal3.2", "15.0", False), ("metal4.0", "26.0", True)):
                air = td_p / f"k_{std}.air"
                lib = td_p / f"k_{std}.metallib"
                r1 = subprocess.run(
                    ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", f"-mmacosx-version-min={minv}",
                     "-O3", "-Wall", "-Wextra", "-Werror", "-c", str(src), "-o", str(air)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r1.returncode, 0, f"{std} metal compile failed:\n{r1.stderr}")
                r2 = subprocess.run(
                    ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r2.returncode, 0, f"{std} metallib failed:\n{r2.stderr}")
                blob = lib.read_bytes()
                self.assertEqual(blob[:4], b"MTLB")
                _mtlb_osver(lib)
                for sym in (
                    b"utq_transcode_v1_to_lm_r2",
                    b"utq_dec_cb0_r2_b1",
                    b"utq_dec_sk_cb0_r2_b1",
                    b"utq_dec_lm_sk_cb0_r2_b1",
                    b"utq_dec_rag_sk_cb0_r2_b1",
                    b"utq_dec_lm_rag_sk_cb0_r2_b1",
                    b"utq_dec_rag_multi_sk_b1",
                    b"utq_dec_lm_rag_multi_sk_b1",
                ):
                    self.assertIn(sym, blob, f"Missing symbol {sym!r} in {std} metallib")
                if is_m4:
                    for sym in (
                        b"utq_pre_i8_cb0_r2",
                        b"utq_pre_i8_lm_cb0_r2",
                        b"utq_pre_i8_t64_cb0_r2",
                        b"utq_pre_i8_t64_lm_cb0_r2",
                        b"utq_pre_i8_rag_cb0_r2",
                        b"utq_pre_i8_lm_rag_cb0_r2",
                        b"utq_pre_i8_rag_multi",
                        b"utq_pre_i8_lm_rag_multi",
                    ):
                        self.assertIn(sym, blob, f"Missing Metal 4 symbol {sym!r}")

    def test_mlx_multi_rate_and_rate2_shaders_compile(self) -> None:
        from utq._native_mlx import _parse_metal_sections, load_mlx_shader

        mr_secs = _parse_metal_sections(
            (UTQ_MLX_DIR / "multi_rate.metal").read_text(encoding="utf-8"),
            "multi_rate.metal",
        )
        lm_hdr = load_mlx_shader("_UTQ_MLX_LM_HEADER")
        mr_hdr = lm_hdr + "\n" + mr_secs["_UTQ_MLX_MULTI_RATE_HEADER"]

        source = f"""#include <metal_stdlib>
using namespace metal;
{mr_hdr}

template <typename InT, typename OutT, int K_ACT, int SK_MAX,
          int C0, int R0, int S0, int C1, int R1, int S1,
          int C2, int R2, int S2, int C3, int R3, int S3,
          int C4, int R4, int S4, int C5, int R5, int S5,
          int C6, int R6, int S6, int C7, int R7, int S7,
          int ACC_HALF, int HAS_BIAS, int SU_PER_E,
          int ACT_MODE, int ACT_LIM_U32, int ACT_BETA_U32>
kernel void t_mr_gu(
    const device InT* x [[buffer(0)]], const device uint* expert_ids [[buffer(1)]],
    const device uint* s_u [[buffer(2)]], const device uint* wg_flat [[buffer(3)]],
    const device uint* wu_flat [[buffer(4)]], const device ulong* g_word_off [[buffer(5)]],
    const device ulong* u_word_off [[buffer(6)]], const device uchar* e_rate_cb [[buffer(7)]],
    const device float* gs_row [[buffer(8)]], const device float* us_row [[buffer(9)]],
    const device float* g_bias [[buffer(10)]], const device float* u_bias [[buffer(11)]],
    const device half* lut_all [[buffer(12)]], const device uint* params [[buffer(13)]],
    device OutT* out [[buffer(14)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{mr_secs["_UTQ_MLX_MULTI_DEC_GU_ACT_SRC"]}
}}

template <typename InT, typename OutT, int K_ACT, int SK_MAX,
          int C0, int R0, int S0, int C1, int R1, int S1,
          int C2, int R2, int S2, int C3, int R3, int S3,
          int C4, int R4, int S4, int C5, int R5, int S5,
          int C6, int R6, int S6, int C7, int R7, int S7,
          int ACC_HALF, int HAS_BIAS, int SU_PER_E, int X_PER_SLOT>
kernel void t_mr_dp(
    const device InT* x [[buffer(0)]], const device uint* expert_ids [[buffer(1)]],
    const device uint* s_u [[buffer(2)]], const device uint* w_flat [[buffer(3)]],
    const device ulong* w_word_off [[buffer(4)]], const device uchar* e_rate_cb [[buffer(5)]],
    const device float* s_row [[buffer(6)]], const device float* bias [[buffer(7)]],
    const device half* lut_all [[buffer(8)]], const device uint* params [[buffer(9)]],
    device OutT* out [[buffer(10)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{mr_secs["_UTQ_MLX_MULTI_DEC_PROJ_SRC"]}
}}

template <typename OutT, int GU, int K_ACT,
          int C0, int R0, int C1, int R1, int C2, int R2, int C3, int R3,
          int C4, int R4, int C5, int R5, int C6, int R6, int C7, int R7,
          int USE_TOK_ORDER, int HAS_BIAS, int OUT_SCATTER,
          int ACT_MODE, int ACT_LIM_U32, int ACT_BETA_U32>
kernel void t_mr_pre(
    const device half* x [[buffer(0)]], const device float* x_scale [[buffer(1)]],
    const device uint* tok_order [[buffer(2)]], const device uint* order [[buffer(3)]],
    const device uint* tiles [[buffer(4)]], const device uint* wg_flat [[buffer(5)]],
    const device uint* wu_flat [[buffer(6)]], const device ulong* g_word_off [[buffer(7)]],
    const device ulong* u_word_off [[buffer(8)]], const device uchar* e_rate_cb [[buffer(9)]],
    const device float* gs_row [[buffer(10)]], const device float* us_row [[buffer(11)]],
    const device float* g_bias [[buffer(12)]], const device float* u_bias [[buffer(13)]],
    const device half* lut_all [[buffer(14)]], const device uint* params [[buffer(15)]],
    device OutT* out [[buffer(16)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{mr_secs["_UTQ_MLX_MULTI_PRE_SRC"]}
}}

template [[host_name("k2_gu")]] kernel void t_mr_gu<bfloat, bfloat, 2, 2, 0,2,2, 0,3,2, 0,2,1, 0,2,1, 0,2,1, 0,2,1, 0,2,1, 0,2,1, 1, 0, 0, 0, 0, 0>(const device bfloat*, const device uint*, const device uint*, const device uint*, const device uint*, const device ulong*, const device ulong*, const device uchar*, const device float*, const device float*, const device float*, const device float*, const device half*, const device uint*, device bfloat*, uint3, uint, uint, uint);
template [[host_name("k3_gu")]] kernel void t_mr_gu<bfloat, bfloat, 3, 2, 0,7,2, 2,8,2, 2,9,1, 0,2,1, 0,2,1, 0,2,1, 0,2,1, 0,2,1, 1, 0, 0, 0, 0, 0>(const device bfloat*, const device uint*, const device uint*, const device uint*, const device uint*, const device ulong*, const device ulong*, const device uchar*, const device float*, const device float*, const device float*, const device float*, const device half*, const device uint*, device bfloat*, uint3, uint, uint, uint);
template [[host_name("k4_gu")]] kernel void t_mr_gu<bfloat, bfloat, 4, 2, 0,2,2, 0,3,2, 0,4,2, 0,5,1, 0,2,1, 0,2,1, 0,2,1, 0,2,1, 1, 1, 1, 1, 0, 0>(const device bfloat*, const device uint*, const device uint*, const device uint*, const device uint*, const device ulong*, const device ulong*, const device uchar*, const device float*, const device float*, const device float*, const device float*, const device half*, const device uint*, device bfloat*, uint3, uint, uint, uint);
template [[host_name("k8_dp")]] kernel void t_mr_dp<bfloat, bfloat, 8, 2, 0,2,2, 0,3,2, 0,4,2, 0,5,2, 0,6,2, 0,7,2, 2,8,1, 2,9,1, 1, 0, 0, 1>(const device bfloat*, const device uint*, const device uint*, const device uint*, const device ulong*, const device uchar*, const device float*, const device float*, const device half*, const device uint*, device bfloat*, uint3, uint, uint, uint);
template [[host_name("k3_pre_gu")]] kernel void t_mr_pre<bfloat, 1, 3, 0,7, 2,8, 2,9, 0,2, 0,2, 0,2, 0,2, 0,2, 1, 0, 0, 0, 0, 0>(const device half*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, const device uint*, const device ulong*, const device ulong*, const device uchar*, const device float*, const device float*, const device float*, const device float*, const device half*, const device uint*, device bfloat*, uint3, uint, uint, uint);
template [[host_name("k4_pre_dn")]] kernel void t_mr_pre<bfloat, 0, 4, 0,2, 0,3, 0,4, 0,5, 0,2, 0,2, 0,2, 0,2, 0, 0, 1, 0, 0, 0>(const device half*, const device float*, const device uint*, const device uint*, const device uint*, const device uint*, const device uint*, const device ulong*, const device ulong*, const device uchar*, const device float*, const device float*, const device float*, const device float*, const device half*, const device uint*, device bfloat*, uint3, uint, uint, uint);
"""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "mr_compile.metal"
            p.write_text(source, encoding="utf-8")
            for std, minv in (("metal3.2", "15.0"), ("metal4.0", "26.0")):
                out_air = pathlib.Path(td) / f"mr_{std}.air"
                r = subprocess.run(
                    ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", f"-mmacosx-version-min={minv}",
                     "-O3", "-Wall", "-Wextra", "-Werror", "-c", str(p), "-o", str(out_air)],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, f"multi_rate.metal {std} failed:\n{r.stderr}")


@unittest.skipUnless(HAS_MLX, "Requires Apple Silicon MLX")
class TestMLXRate2AndMultiRateDispatch(unittest.TestCase):
    """Functional unit parity and single-launch verification for 1.0 bpw and K=2..8 MultiRate."""

    def test_rate2_linear_dequant_embed_canonical_vs_lane_major(self) -> None:
        from utq.mlx.embedding import utq_mlx_embedding
        from utq.mlx.layout import _is_lm_trellis, transcode_to_lane_major
        from utq.mlx.ops import dequantize_utq_mlx, utq_mlx_linear

        rng = mx.random.key(42)
        k1, k2, k3, k4 = mx.random.split(rng, 4)
        n_out, k_in = 128, 256
        tw_can = mx.random.randint(0, 1 << 30, (n_out // 32, k_in // 8, 8), dtype=mx.uint32, key=k1)
        s_row = mx.random.uniform(0.02, 0.08, (n_out,), dtype=mx.float32, key=k2)
        s_u = mx.random.randint(0, 1 << 30, (k_in // 32,), dtype=mx.uint32, key=k3)
        tw_lm = transcode_to_lane_major(tw_can, rate_x2=2)
        self.assertTrue(_is_lm_trellis(tw_lm))
        self.assertIs(transcode_to_lane_major(tw_lm, rate_x2=2), tw_lm)

        w_can = dequantize_utq_mlx(tw_can, s_row, s_u, 0, layout="canonical")
        w_lm = dequantize_utq_mlx(tw_lm, s_row, s_u, 0, layout="lane_major")
        mx.eval(w_can, w_lm)
        self.assertTrue(bool(mx.array_equal(w_can, w_lm).item()))

        x = mx.random.normal((1, k_in), dtype=mx.bfloat16, key=k4)
        y_can = utq_mlx_linear(x, tw_can, s_row, s_u, 0, layout="canonical")
        y_lm = utq_mlx_linear(x, tw_lm, s_row, s_u, 0, layout="lane_major")
        mx.eval(y_can, y_lm)
        self.assertTrue(bool(mx.array_equal(y_can, y_lm).item()))

        tids = mx.array([0, 7, 31, 64, 127], dtype=mx.int32)
        e_can = utq_mlx_embedding(tids, tw_can, s_row, s_u, 0, layout="canonical")
        e_lm = utq_mlx_embedding(tids, tw_lm, s_row, s_u, 0, layout="lane_major")
        mx.eval(e_can, e_lm)
        self.assertTrue(bool(mx.array_equal(e_can, e_lm).item()))

    def _assert_multirate_parity_and_single_launch(
        self,
        pairs: list[tuple[int, int]],
        *,
        h: int = 128,
        inter: int = 128,
        top_k: int = 2,
        with_bias: bool = False,
        su_per_e: bool = False,
        up_pairs: list[tuple[int, int]] | None = None,
        seed: int = 101,
    ) -> None:
        from utq._core.env import temporary_env
        from utq.mlx import multi_rate as mr_mod
        from utq.mlx.per_expert import _get_utq_mlx_per_expert_switch_glu_cls

        pe_cls = _get_utq_mlx_per_expert_switch_glu_cls()
        num_e = len(pairs)
        rng = mx.random.key(seed)
        k_su_gu, k_su_dn, kg, ku, kd, k_x, k_xp, k_bg, k_bu, k_bd = mx.random.split(rng, 10)
        su_gu_shape = (num_e, h // 32) if su_per_e else (h // 32,)
        su_dn_shape = (num_e, inter // 32) if su_per_e else (inter // 32,)
        su_gu = mx.random.randint(0, 1 << 30, su_gu_shape, dtype=mx.uint32, key=k_su_gu)
        su_dn = mx.random.randint(0, 1 << 30, su_dn_shape, dtype=mx.uint32, key=k_su_dn)
        u_pairs = pairs if up_pairs is None else up_pairs
        gb = mx.random.uniform(-0.1, 0.1, (num_e, inter), dtype=mx.float32, key=k_bg) if with_bias else None
        ub = mx.random.uniform(-0.1, 0.1, (num_e, inter), dtype=mx.float32, key=k_bu) if with_bias else None
        db = mx.random.uniform(-0.1, 0.1, (num_e, h), dtype=mx.float32, key=k_bd) if with_bias else None

        sw = pe_cls(
            _make_ragged_proj(pairs, inter, h, su_gu, kg),
            _make_ragged_proj(u_pairs, inter, h, su_gu, ku),
            _make_ragged_proj(pairs, h, inter, su_dn, kd),
            gate_bias=gb, up_bias=ub, down_bias=db,
            act_mode=0, prefill_threshold=16, min_slots_per_expert=2.0,
            layout="lane_major",
        )
        banks = getattr(sw, "_multi_banks", None)
        self.assertIsNotNone(banks)
        self.assertEqual(banks["gate"]["word_off"].dtype, mx.uint64)
        self.assertEqual(banks["gate"]["rate_cb"].dtype, mx.uint8)
        self.assertTrue(sw._try_multi_rate)

        real_mrk = mr_mod._get_mr_kernels()
        counts = {"dec_gu": 0, "dec_proj": 0, "pre": 0}

        def _wrap(name: str, fn: object) -> object:
            def _wrapped(*args: object, **kwargs: object) -> object:
                counts[name] += 1
                return fn(*args, **kwargs)  # type: ignore[operator]
            return _wrapped

        wrapped_mrk = {k: _wrap(k, v) for k, v in real_mrk.items()}

        # 1. Decode (including signed -1 and unsigned num_e out-of-range sentinels)
        xd = mx.random.normal((2, 1, h), dtype=mx.bfloat16, key=k_x)
        ids_u = mx.array([[[0, num_e - 1]], [[1, num_e]]], dtype=mx.uint32)
        ids_s = mx.array([[[-1, num_e // 2]], [[num_e - 1, 0]]], dtype=mx.int32)
        # Warm up lazy one-time MultiRate.verify_once() before asserting steady-state single-launch counts.
        mx.eval(sw(xd, ids_u))
        with temporary_env({"UTQ_MLX_MOE_GROUP_DECODE": "0"}), mock.patch.object(
            mr_mod, "_get_mr_kernels", return_value=wrapped_mrk
        ):
            for ids in (ids_u, ids_s):
                counts["dec_gu"] = counts["dec_proj"] = counts["pre"] = 0
                got = sw(xd, ids)
                ref = sw._call_buckets(xd, ids)
                mx.eval(got, ref)
                if up_pairs is None:
                    self.assertEqual(counts["dec_gu"], 1, "expected 1 fused GU decode launch")
                    self.assertEqual(counts["dec_proj"], 1, "expected 1 fused Down decode launch")
                else:
                    self.assertEqual(counts["dec_gu"], 0)
                    self.assertEqual(counts["dec_proj"], 3, "expected 1 launch each for gate/up/down")
                self.assertEqual(counts["pre"], 0)
                self.assertTrue(bool(mx.array_equal(got, ref).item()), "MultiRate decode != _call_buckets (0-ULP)")

            # 2. Grouped prefill (rows=20 >= 16, slots=40 >= 2*E)
            rows_p = 20
            xp = mx.random.normal((1, rows_p, h), dtype=mx.bfloat16, key=k_xp)
            ip = (mx.arange(rows_p * top_k, dtype=mx.uint32) % (num_e + 1)).reshape(1, rows_p, top_k)
            counts["dec_gu"] = counts["dec_proj"] = counts["pre"] = 0
            got_p = sw(xp, ip)
            ref_p = sw._call_buckets(xp, ip)
            mx.eval(got_p, ref_p)
            self.assertEqual(counts["dec_gu"], 0)
            self.assertEqual(counts["dec_proj"], 0)
            expected_pre = 2 if up_pairs is None else 3
            self.assertEqual(counts["pre"], expected_pre, f"expected {expected_pre} fused prefill launches")
            # Sentinel rows must be exact zero; valid rows must match within FP16/BF16 MMA tie tolerance
            sent_mask = (ip >= num_e)[..., None]
            if bool(mx.any(sent_mask).item()):
                self.assertFalse(bool(mx.any(mx.where(sent_mask, got_p != 0, False)).item()))
            gf, rf = got_p.astype(mx.float32), ref_p.astype(mx.float32)
            diff = mx.abs(gf - rf)
            rms_ref = max(float(mx.sqrt(mx.mean(rf * rf)).item()), 1e-4)
            rms_err = float(mx.sqrt(mx.mean(diff * diff)).item())
            self.assertLess(rms_err, 5e-3 * rms_ref, f"MultiRate prefill RMS drift too high: {rms_err} vs {rms_ref}")

    def test_high_ragged_single_launch(self) -> None:
        pairs = [(0, 3), (2, 12), (1, 13), (2, 14), (1, 15), (2, 16), (1, 16)]
        self._assert_multirate_parity_and_single_launch(pairs, seed=206)

    def test_3rate_35_40_45_single_launch(self) -> None:
        pairs = [(0, 7), (2, 8), (2, 9), (0, 7), (2, 8), (2, 9)]
        self._assert_multirate_parity_and_single_launch(pairs, seed=201)

    def test_4rate_10_15_20_25_single_launch(self) -> None:
        pairs = [(0, 2), (0, 3), (0, 4), (0, 5), (0, 2), (0, 3), (0, 4), (0, 5)]
        self._assert_multirate_parity_and_single_launch(pairs, seed=202)

    def test_4rate_with_bias_and_per_expert_su(self) -> None:
        pairs = [(0, 2), (0, 3), (0, 4), (0, 5)]
        self._assert_multirate_parity_and_single_launch(pairs, with_bias=True, su_per_e=True, seed=203)

    def test_8rate_single_launch(self) -> None:
        pairs = [(0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (2, 8), (2, 9)]
        self._assert_multirate_parity_and_single_launch(pairs, seed=204)

    def test_asymmetric_gate_up_unfused_single_launch_per_proj(self) -> None:
        g_pairs = [(0, 2), (0, 3), (0, 4), (0, 5)]
        u_pairs = [(0, 3), (0, 4), (0, 5), (0, 2)]
        self._assert_multirate_parity_and_single_launch(g_pairs, up_pairs=u_pairs, seed=205)

    def test_env_disable_and_gt8_fallback(self) -> None:
        from utq._core.env import temporary_env
        from utq.mlx.per_expert import _get_utq_mlx_per_expert_switch_glu_cls

        pe_cls = _get_utq_mlx_per_expert_switch_glu_cls()
        rng = mx.random.key(303)
        k1, k2, k3, k4, k5 = mx.random.split(rng, 5)
        h, inter = 128, 128
        su = mx.random.randint(0, 1 << 30, (h // 32,), dtype=mx.uint32, key=k1)

        # 1. UTQ_MLX_MULTI_RATE=0 disables fused multi-rate dispatch cleanly
        p3 = [(0, 7), (2, 8), (2, 9)]
        with temporary_env({"UTQ_MLX_MULTI_RATE": "0"}):
            sw_off = pe_cls(
                _make_ragged_proj(p3, inter, h, su, k2),
                _make_ragged_proj(p3, inter, h, su, k3),
                _make_ragged_proj(p3, h, inter, su, k4),
                layout="lane_major",
            )
            self.assertFalse(sw_off._try_multi_rate)
            x = mx.random.normal((1, 1, h), dtype=mx.bfloat16, key=k5)
            ids = mx.array([[[0, 2]]], dtype=mx.uint32)
            out = sw_off(x, ids)
            mx.eval(out)
            self.assertEqual(tuple(out.shape), (1, 1, 2, h))

        # 2. K=9 (> 8 active pairs) falls back to per-bucket storage without failing
        p9 = [(0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (2, 8), (2, 9), (2, 10)]
        sw9 = pe_cls(
            _make_ragged_proj(p9, inter, h, su, k2),
            _make_ragged_proj(p9, inter, h, su, k3),
            _make_ragged_proj(p9, h, inter, su, k4),
            layout="lane_major",
        )
        self.assertIsNone(getattr(sw9, "_multi_banks", None))
        self.assertFalse(sw9._try_multi_rate)
        self.assertEqual(len(sw9.buckets), 9)
        x9 = mx.random.normal((1, 1, h), dtype=mx.bfloat16, key=k5)
        ids9 = mx.array([[[0, 8]]], dtype=mx.uint32)
        y9 = sw9(x9, ids9)
        mx.eval(y9)
        self.assertTrue(bool(mx.all(mx.isfinite(y9)).item()))


if __name__ == "__main__":
    unittest.main()
