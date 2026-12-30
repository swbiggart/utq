# SPDX-License-Identifier: Apache-2.0
"""UTQ MLX core tests."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any

from utq_mlx_fixtures import (
    HAS_MLX,
    UTQ_ROOT,
    VEC_ROOT,
    _assert_close_list,
    _rel_rms,
)


class TestUtqMlxCliAndImport(unittest.TestCase):
    """Always-run stdlib-only tests verifying zero-dependency import & CLI registration."""

    def test_lazy_import_and_cli_registration(self) -> None:
        from utq import mlx as mlx_plugin

        self.assertIn("UTQMLXLinear", mlx_plugin.__all__)
        self.assertIn("UTQMLXEmbedding", mlx_plugin.__all__)
        self.assertIn("UTQMLXSwitchGLU", mlx_plugin.__all__)
        self.assertIn("utq_mlx_embedding", mlx_plugin.__all__)
        self.assertIn("utq_mlx_switch_glu", mlx_plugin.__all__)

        parser = argparse.ArgumentParser(prog="utq")
        sub = parser.add_subparsers(dest="cmd", required=True)
        mlx_plugin.register_cli(sub)

        ns_gen = parser.parse_args(["mlx", "generate", "--model", "org/model", "--prompt", "hi", "--max-tokens", "32"])
        self.assertEqual((ns_gen.cmd, ns_gen.mlx_cmd), ("mlx", "generate"))
        self.assertEqual(ns_gen.model, "org/model")
        self.assertEqual(ns_gen.max_tokens, 32)
        self.assertFalse(ns_gen.materialize_embedding)
        self.assertTrue(callable(ns_gen.func))

        ns_gen_mat = parser.parse_args(
            ["mlx", "generate", "--model", "org/model", "--prompt", "hi", "--materialize-embedding"]
        )
        self.assertTrue(ns_gen_mat.materialize_embedding)

        ns_srv = parser.parse_args(["mlx", "serve", "--model", "org/model", "--port", "8081"])
        self.assertEqual((ns_srv.cmd, ns_srv.mlx_cmd), ("mlx", "serve"))
        self.assertEqual(ns_srv.host, "127.0.0.1")
        self.assertEqual(ns_srv.port, 8081)
        self.assertFalse(ns_srv.materialize_embedding)
        self.assertIsNone(ns_srv.allowed_origins)

        ns_srv_mat = parser.parse_args(["mlx", "serve", "--model", "org/model", "--materialize-embedding"])
        self.assertTrue(ns_srv_mat.materialize_embedding)
        self.assertEqual(
            mlx_plugin._resolve_cors_origins(ns_srv.allowed_origins),
            ["http://localhost", "http://127.0.0.1"],
        )
        self.assertNotIn("*", mlx_plugin._resolve_cors_origins(ns_srv.allowed_origins))
        self.assertTrue(callable(ns_srv.func))

        ns_srv_origins = parser.parse_args([
            "mlx", "serve",
            "--model",
            "org/model",
            "--allowed-origins",
            "https://app.example.com",
            "--allowed-origins",
            "http://localhost:3000,http://127.0.0.1:3000",
        ])
        self.assertEqual(
            mlx_plugin._resolve_cors_origins(ns_srv_origins.allowed_origins),
            ["https://app.example.com", "http://localhost:3000", "http://127.0.0.1:3000"],
        )

        # Removed legacy alias --cors-origin is rejected
        import contextlib
        import io
        with self.assertRaises(SystemExit) as cm_cors:
            with contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(
                    ["mlx", "serve", "--model", "org/model", "--cors-origin", "https://legacy.example.com"]
                )
        self.assertEqual(cm_cors.exception.code, 2)

        # Unified `utq` CLI parser wires card + mlx generate + mlx serve with zero third-party imports
        from utq import cli

        full_parser = cli.build_parser()
        ns_pos = full_parser.parse_args(["mlx", "generate", "org/Demo-UTQ", "--prompt", "hi", "--max-tokens", "16"])
        self.assertEqual((ns_pos.cmd, ns_pos.mlx_cmd), ("mlx", "generate"))
        self.assertEqual(mlx_plugin._resolve_cli_model(ns_pos, "mlx generate"), "org/Demo-UTQ")

        ns_srv_pos = full_parser.parse_args(["mlx", "serve", "org/Demo-UTQ", "--port", "8090"])
        self.assertEqual((ns_srv_pos.cmd, ns_srv_pos.mlx_cmd), ("mlx", "serve"))
        self.assertEqual(mlx_plugin._resolve_cli_model(ns_srv_pos, "mlx serve"), "org/Demo-UTQ")

        ns_card = full_parser.parse_args(["card", "/tmp/demo", "--repo-id", "org/Demo-UTQ"])
        self.assertEqual(ns_card.cmd, "card")
        self.assertEqual(ns_card.repo_id, "org/Demo-UTQ")
        self.assertTrue(callable(ns_card.func))

        # Verify in a clean subprocess that importing utq.cli / utq.mlx pulls no optional ML deps
        probe = (
            "import sys; "
            "from utq import cli, mlx; "
            "cli.build_parser(); "
            "bad = [m for m in ('mlx', 'mlx_lm', 'vllm', 'torch') if m in sys.modules]; "
            "assert not bad, f'unexpected eager imports: {bad}'"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(UTQ_ROOT / "python")
        res = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_embedded_metal_kernels_compile_msl32_zero_warnings(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("macOS Metal compiler required")
        probe = subprocess.run(
            ["xcrun", "-sdk", "macosx", "--find", "metal"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            self.skipTest("Xcode Metal toolchain unavailable")

        from utq import mlx as mp

        src = "\n".join([
            "#include <metal_stdlib>",
            "using namespace metal;",
            "typedef bfloat bfloat16_t;",
            mp._UTQ_MLX_METAL_HEADER,
            "template <typename InT, typename RotT> [[kernel]] void k_prep("
            "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
            "const device uint* params [[buffer(2)]], device RotT* x_rot [[buffer(3)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_PREP_SRC}}}",
            "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
            "[[kernel]] void k_c1("
            "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
            "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
            "const device half* lut_f16 [[buffer(4)]], const device uint* params [[buffer(5)]], "
            "device OutT* y0 [[buffer(6)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_DEC_C1_1_SRC}}}",
            "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
            "[[kernel]] void k_c1_2("
            "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
            "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
            "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
            "const device half* lut_f16 [[buffer(6)]], const device uint* params [[buffer(7)]], "
            "device OutT* y0 [[buffer(8)]], device OutT* y1 [[buffer(9)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_DEC_C1_2_SRC}}}",
            "template <int CB_ID, int RATE_X2, int SK_TG, int NR, int ACC_HALF, typename InT, typename OutT> "
            "[[kernel]] void k_c1_3("
            "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
            "const device uint* w0 [[buffer(2)]], const device float* sr0 [[buffer(3)]], "
            "const device uint* w1 [[buffer(4)]], const device float* sr1 [[buffer(5)]], "
            "const device uint* w2 [[buffer(6)]], const device float* sr2 [[buffer(7)]], "
            "const device half* lut_f16 [[buffer(8)]], const device uint* params [[buffer(9)]], "
            "device OutT* y0 [[buffer(10)]], device OutT* y1 [[buffer(11)]], device OutT* y2 [[buffer(12)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_DEC_C1_3_SRC}}}",
            "template <int CB_ID, int RATE_X2, int B_TOK, int SK_TG, typename OutT> [[kernel]] void k_decb("
            "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device float* x_rot [[buffer(2)]], const device half* lut_f16 [[buffer(3)]], "
            "const device uint* params [[buffer(4)]], device OutT* y [[buffer(5)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_DEC_BATCH_SRC}}}",
            "template <typename OutT> [[kernel]] void k_red("
            "const device float* partial [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device uint* params [[buffer(2)]], device OutT* y [[buffer(3)]], "
            f"uint3 thread_position_in_grid [[thread_position_in_grid]]) {{{mp._UTQ_MLX_RED_SRC}}}",
            "template <int CB_ID, int RATE_X2, int SCALE_SROW, typename OutT> [[kernel]] void k_deqq("
            "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device half* lut_f16 [[buffer(2)]], const device uint* params [[buffer(3)]], "
            "device OutT* out [[buffer(4)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_DEQUANT_Q_SRC}}}",
            "template <int CB_ID, int RATE_X2, typename OutT> [[kernel]] void k_emb("
            "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device uint* s_u [[buffer(2)]], const device int* token_ids [[buffer(3)]], "
            "const device half* lut_f16 [[buffer(4)]], const device uint* params [[buffer(5)]], "
            "device OutT* out [[buffer(6)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_EMBED_SRC}}}",
            "template <int CB_ID, int RATE_X2, typename OutT> [[kernel]] void k_deq("
            "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device uint* s_u [[buffer(2)]], const device half* lut_f16 [[buffer(3)]], "
            "const device uint* params [[buffer(4)]], device OutT* out [[buffer(5)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_DEQUANT_SRC}}}",
            'template [[host_name("p0")]] kernel void k_prep<bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, "
            "const device uint*, device bfloat16_t*, uint3, uint, uint);",
            'template [[host_name("c0")]] kernel void k_c1<0, 7, 8, 1, 1, bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
            "const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("c0_sk16")]] kernel void k_c1<0, 7, 16, 1, 1, bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
            "const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("c0_exact")]] kernel void k_c1<0, 7, 8, 1, 0, bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
            "const device half*, const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("c1")]] kernel void k_c1<2, 9, 8, 1, 1, float, float>'
            "(const device float*, const device uint*, const device uint*, const device float*, "
            "const device half*, const device uint*, device float*, uint3, uint, uint, uint);",
            'template [[host_name("c2")]] kernel void k_c1_2<2, 9, 4, 1, 1, bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, const device uint*, const device float*, "
            "const device uint*, const device float*, const device half*, const device uint*, "
            "device bfloat16_t*, device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("c3")]] kernel void k_c1_3<2, 9, 4, 1, 0, half, half>'
            "(const device half*, const device uint*, const device uint*, const device float*, "
            "const device uint*, const device float*, const device uint*, const device float*, "
            "const device half*, const device uint*, device half*, device half*, "
            "device half*, uint3, uint, uint, uint);",
            'template [[host_name("b0")]] kernel void k_decb<1, 8, 4, 4, bfloat16_t>'
            "(const device uint*, const device float*, const device float*, const device half*, "
            "const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("r0")]] kernel void k_red<bfloat16_t>'
            "(const device float*, const device float*, const device uint*, device bfloat16_t*, uint3);",
            'template [[host_name("q0")]] kernel void k_deqq<2, 9, 1, bfloat16_t>'
            "(const device uint*, const device float*, const device half*, "
            "const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("q1")]] kernel void k_deqq<0, 7, 0, half>'
            "(const device uint*, const device float*, const device half*, "
            "const device uint*, device half*, uint3, uint, uint, uint);",
            'template [[host_name("e0")]] kernel void k_emb<2, 8, bfloat16_t>'
            "(const device uint*, const device float*, const device uint*, const device int*, "
            "const device half*, const device uint*, device bfloat16_t*, uint3, uint);",
            'template [[host_name("d0")]] kernel void k_deq<0, 3, float>'
            "(const device uint*, const device float*, const device uint*, const device half*, "
            "const device uint*, device float*, uint3, uint, uint, uint);",
            "template <int CB_ID, int RATE_X2, int SK_TG, int ACC_HALF, int HAS_BIAS, typename InT, typename OutT> "
            "[[kernel]] void k_mgu("
            "const device InT* x [[buffer(0)]], const device uint* expert_ids [[buffer(1)]], "
            "const device uint* s_u [[buffer(2)]], const device uint* wg [[buffer(3)]], "
            "const device float* srg [[buffer(4)]], const device uint* wu [[buffer(5)]], "
            "const device float* sru [[buffer(6)]], const device float* bg [[buffer(7)]], "
            "const device float* bu [[buffer(8)]], const device half* lut_f16 [[buffer(9)]], "
            "const device uint* params [[buffer(10)]], device OutT* out [[buffer(11)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_MOE_DEC_GU_ACT_SRC}}}",
            "template <int CB_ID, int RATE_X2, int SK_TG, int ACC_HALF, int X_PER_SLOT, int HAS_BIAS, "
            "typename InT, typename OutT> [[kernel]] void k_mdp("
            "const device InT* x [[buffer(0)]], const device uint* expert_ids [[buffer(1)]], "
            "const device uint* s_u [[buffer(2)]], const device uint* w [[buffer(3)]], "
            "const device float* sr [[buffer(4)]], const device float* bias [[buffer(5)]], "
            "const device half* lut_f16 [[buffer(6)]], const device uint* params [[buffer(7)]], "
            "device OutT* out [[buffer(8)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_MOE_DEC_PROJ_SRC}}}",
            "template <typename InT, typename OutT> [[kernel]] void k_mact("
            "const device InT* gate [[buffer(0)]], const device InT* up [[buffer(1)]], "
            "const device uint* params [[buffer(2)]], device OutT* out [[buffer(3)]], "
            f"uint3 thread_position_in_grid [[thread_position_in_grid]]) {{{mp._UTQ_MLX_MOE_ACT_SRC}}}",
            "[[kernel]] void k_mtiles("
            "const device uint* sorted_idx [[buffer(0)]], const device uint* params [[buffer(1)]], "
            "device uint* tiles [[buffer(2)]], device uint* tile_cnt [[buffer(3)]], "
            f"uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {{{mp._UTQ_MLX_MOE_BUILD_TILES_SRC}}}",
            "template <int USE_TOK_MAP, typename InT> [[kernel]] void k_mprep("
            "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
            "const device uint* tok_order [[buffer(2)]], const device uint* sorted_idx [[buffer(3)]], "
            "const device uint* params [[buffer(4)]], device half* x_rot_f16 [[buffer(5)]], "
            "device float* x_scale [[buffer(6)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_MOE_PREP_NORM_SRC}}}",
            "template <int CB_ID, int RATE_X2, int USE_TOK_ORDER, int HAS_BIAS, typename OutT> "
            "[[kernel]] void k_mpgu("
            "const device uint* wg [[buffer(0)]], const device float* srg [[buffer(1)]], "
            "const device float* bg [[buffer(2)]], const device uint* wu [[buffer(3)]], "
            "const device float* sru [[buffer(4)]], const device float* bu [[buffer(5)]], "
            "const device half* x_rot_f16 [[buffer(6)]], const device float* x_scale [[buffer(7)]], "
            "const device uint* tok_order [[buffer(8)]], const device uint* tiles [[buffer(9)]], "
            "const device half* lut_f16 [[buffer(10)]], const device uint* params [[buffer(11)]], "
            "device OutT* out [[buffer(12)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_MOE_PRE_GU_ACT_SRC}}}",
            "template <int CB_ID, int RATE_X2, int USE_TOK_ORDER, int HAS_BIAS, typename OutT> "
            "[[kernel]] void k_mpp("
            "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device float* bias [[buffer(2)]], const device half* x_rot_f16 [[buffer(3)]], "
            "const device float* x_scale [[buffer(4)]], const device uint* tok_order [[buffer(5)]], "
            "const device uint* tiles [[buffer(6)]], const device half* lut_f16 [[buffer(7)]], "
            "const device uint* params [[buffer(8)]], device OutT* y [[buffer(9)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_MOE_PRE_PROJ_SRC}}}",
            'template [[host_name("mgu0")]] kernel void k_mgu<0, 7, 8, 1, 0, bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, const device uint*, const device uint*, "
            "const device float*, const device uint*, const device float*, const device float*, "
            "const device float*, const device half*, const device uint*, "
            "device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("mgu1")]] kernel void k_mgu<2, 9, 4, 0, 1, float, float>'
            "(const device float*, const device uint*, const device uint*, const device uint*, "
            "const device float*, const device uint*, const device float*, const device float*, "
            "const device float*, const device half*, const device uint*, device float*, uint3, uint, uint, uint);",
            'template [[host_name("mdp0")]] kernel void k_mdp<2, 12, 4, 1, 1, 1, bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, const device uint*, const device uint*, "
            "const device float*, const device float*, const device half*, const device uint*, "
            "device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("mdp1")]] kernel void k_mdp<0, 3, 1, 0, 0, 0, half, float>'
            "(const device half*, const device uint*, const device uint*, const device uint*, "
            "const device float*, const device float*, const device half*, const device uint*, "
            "device float*, uint3, uint, uint, uint);",
            'template [[host_name("mact0")]] kernel void k_mact<bfloat16_t, bfloat16_t>'
            "(const device bfloat16_t*, const device bfloat16_t*, const device uint*, device bfloat16_t*, uint3);",
            'template [[host_name("mprep0")]] kernel void k_mprep<1, bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, const device uint*, const device uint*, "
            "const device uint*, device half*, device float*, uint3, uint, uint, uint);",
            'template [[host_name("mpgu0")]] kernel void k_mpgu<0, 7, 1, 1, bfloat16_t>'
            "(const device uint*, const device float*, const device float*, const device uint*, "
            "const device float*, const device float*, const device half*, const device float*, "
            "const device uint*, const device uint*, const device half*, const device uint*, "
            "device bfloat16_t*, uint3, uint, uint, uint);",
            'template [[host_name("mpgu1")]] kernel void k_mpgu<2, 9, 0, 0, half>'
            "(const device uint*, const device float*, const device float*, const device uint*, "
            "const device float*, const device float*, const device half*, const device float*, "
            "const device uint*, const device uint*, const device half*, const device uint*, "
            "device half*, uint3, uint, uint, uint);",
            'template [[host_name("mpp0")]] kernel void k_mpp<1, 12, 0, 1, bfloat16_t>'
            "(const device uint*, const device float*, const device float*, const device half*, "
            "const device float*, const device uint*, const device uint*, const device half*, "
            "const device uint*, device bfloat16_t*, uint3, uint, uint, uint);",
        ])
        with tempfile.TemporaryDirectory() as td:
            metal_path = pathlib.Path(td) / "utq_mlx_check.metal"
            metal_path.write_text(src, encoding="utf-8")
            for std_flag, min_os in (("metal3.2", "15.0"), ("metal4.0", "26.0")):
                air_path = pathlib.Path(td) / f"utq_mlx_check_{std_flag}.air"
                res = subprocess.run(
                    [
                        "xcrun",
                        "-sdk",
                        "macosx",
                        "metal",
                        f"-std={std_flag}",
                        f"-mmacosx-version-min={min_os}",
                        "-O3",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-c",
                        str(metal_path),
                        "-o",
                        str(air_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, msg=f"{std_flag}: {res.stderr or res.stdout}")

    def test_embedded_metal_nax_kernels_compile_msl40_zero_warnings(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("macOS Metal compiler required")
        probe = subprocess.run(
            ["xcrun", "-sdk", "macosx", "--find", "metal"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            self.skipTest("Xcode Metal toolchain unavailable")

        from utq import mlx as mp

        src = "\n".join([
            "#include <metal_stdlib>",
            "using namespace metal;",
            "typedef bfloat bfloat16_t;",
            mp._UTQ_MLX_NAX_HEADER,
            "template <typename InT> [[kernel]] void k_pi8("
            "const device InT* x [[buffer(0)]], const device uint* s_u [[buffer(1)]], "
            "const device uint* params [[buffer(2)]], device int8_t* q_x [[buffer(3)]], "
            "device float* s_x [[buffer(4)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_NAX_PREP_I8_SRC}}}",
            "template <int CB_ID, int RATE_X2, int BM, int KS_TG, typename OutT> [[kernel]] void k_w8("
            "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device bfloat* x_rot [[buffer(2)]], const device int8_t* lut_i8 [[buffer(3)]], "
            "const device uint* params [[buffer(4)]], device OutT* y [[buffer(5)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_NAX_W8A16_SK_SRC}}}",
            "template <int CB_ID, int RATE_X2, int BM, int NSG, int SWZ, typename OutT> [[kernel]] void k_fi8("
            "const device uint* words [[buffer(0)]], const device float* s_row [[buffer(1)]], "
            "const device int8_t* q_x [[buffer(2)]], const device float* s_x [[buffer(3)]], "
            "const device int8_t* lut_i8 [[buffer(4)]], const device uint* params [[buffer(5)]], "
            "device OutT* y [[buffer(6)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_NAX_FUSED_I8_SRC}}}",
            "template <int CB_ID, int RATE_X2> [[kernel]] void k_dqi8("
            "const device uint* words [[buffer(0)]], const device int8_t* lut_i8 [[buffer(1)]], "
            "const device uint* params [[buffer(2)]], device int8_t* out [[buffer(3)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_NAX_DEQUANT_I8_SRC}}}",
            "template <int BM, int BN, int NSG, int SWZ, int ORDER2D, typename OutT> [[kernel]] void k_gm("
            "const device int8_t* q_x [[buffer(0)]], const device float* s_x [[buffer(1)]], "
            "const device int8_t* w_i8 [[buffer(2)]], const device float* s_row [[buffer(3)]], "
            "const device uint* params [[buffer(4)]], device OutT* y [[buffer(5)]], "
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], "
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
            f"uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{{mp._UTQ_MLX_NAX_B128_GEMM_SRC}}}",
            "[[kernel]] void k_probe("
            "const device bfloat* a_bf16 [[buffer(0)]], const device int8_t* a_i8 [[buffer(1)]], "
            "const device int8_t* b_i8 [[buffer(2)]], device float* out_f [[buffer(3)]], "
            f"device int32_t* out_i [[buffer(4)]]) {{{mp._UTQ_MLX_NAX_PROBE_SRC}}}",
            'template [[host_name("pi8_bf")]] kernel void k_pi8<bfloat16_t>'
            "(const device bfloat16_t*, const device uint*, "
            "const device uint*, device int8_t*, device float*, uint3, uint, uint);",
            'template [[host_name("pi8_h")]] kernel void k_pi8<half>'
            "(const device half*, const device uint*, const device uint*, "
            "device int8_t*, device float*, uint3, uint, uint);",
            'template [[host_name("w8_8")]] kernel void k_w8<0, 7, 8, 4, bfloat16_t>'
            "(const device uint*, const device float*, const device bfloat*, const device int8_t*, "
            "const device uint*, device bfloat16_t*, uint3, uint, uint);",
            'template [[host_name("w8_16")]] kernel void k_w8<2, 9, 16, 4, half>'
            "(const device uint*, const device float*, const device bfloat*, const device int8_t*, "
            "const device uint*, device half*, uint3, uint, uint);",
            'template [[host_name("fi8_0")]] kernel void k_fi8<0, 7, 64, 8, 3, bfloat16_t>'
            "(const device uint*, const device float*, const device int8_t*, const device float*, "
            "const device int8_t*, const device uint*, device bfloat16_t*, uint3, uint, uint);",
            'template [[host_name("fi8_2")]] kernel void k_fi8<2, 12, 64, 8, 3, half>'
            "(const device uint*, const device float*, const device int8_t*, const device float*, "
            "const device int8_t*, const device uint*, device half*, uint3, uint, uint);",
            'template [[host_name("dqi8_0")]] kernel void k_dqi8<0, 7>'
            "(const device uint*, const device int8_t*, const device uint*, device int8_t*, uint3, uint, uint, uint);",
            'template [[host_name("dqi8_2")]] kernel void k_dqi8<2, 12>'
            "(const device uint*, const device int8_t*, const device uint*, device int8_t*, uint3, uint, uint, uint);",
            'template [[host_name("gm_128")]] kernel void k_gm<128, 128, 8, 3, 1, bfloat16_t>'
            "(const device int8_t*, const device float*, const device int8_t*, const device float*, "
            "const device uint*, device bfloat16_t*, uint3, uint, uint);",
            'template [[host_name("gm_64")]] kernel void k_gm<64, 64, 8, 3, 1, half>'
            "(const device int8_t*, const device float*, const device int8_t*, const device float*, "
            "const device uint*, device half*, uint3, uint, uint);",
        ])
        with tempfile.TemporaryDirectory() as td:
            metal_path = pathlib.Path(td) / "utq_mlx_nax_check.metal"
            air_path = pathlib.Path(td) / "utq_mlx_nax_check.air"
            metal_path.write_text(src, encoding="utf-8")
            res = subprocess.run(
                [
                    "xcrun",
                    "-sdk",
                    "macosx",
                    "metal",
                    "-std=metal4.0",
                    "-mmacosx-version-min=26.0",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    str(metal_path),
                    "-o",
                    str(air_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 and "invalid value 'metal4.0'" in (res.stderr or ""):
                self.skipTest("Xcode Metal 4.0 SDK unavailable on host")
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)


@unittest.skipUnless(HAS_MLX, "Requires Apple Silicon MLX with Metal GPU")
class TestUtqMlxConformance(unittest.TestCase):
    """Verify all positive L1/L2 conformance vectors inside `mx.fast.metal_kernel`."""

    def test_all_positive_conformance_vectors(self) -> None:
        import mlx.core as mx
        from utq.mlx import UTQMLXEmbedding, UTQMLXLinear, dequantize_utq_mlx, utq_mlx_linear

        manifest = json.loads((VEC_ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["positive_count"], 21)
        checked_vectors = 0

        for entry in manifest["positive"]:
            vec_json = VEC_ROOT / entry["json"]
            vec = json.loads(vec_json.read_text(encoding="utf-8"))
            shard_path = vec_json.parent / vec["shard"]

            from utq.pack import read_safetensors_header

            hdr, _, _ = read_safetensors_header(shard_path)
            meta = hdr.get("__metadata__", {}) or {}
            su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
            shard_mx = mx.load(str(shard_path))

            for t in vec["tensors"]:
                pfx = t["prefix"]
                cid = int(t["codebook_id"])
                orig_shape = t.get("orig_shape")
                rtol = float(t.get("rtol", 1e-4))
                atol = float(t.get("atol", 1e-5))

                tw = shard_mx[f"{pfx}.trellis"]
                sr = shard_mx[f"{pfx}.scales"]
                su_key = f"{pfx}.signs" if f"{pfx}.signs" in shard_mx else su_aliases[pfx]
                su = shard_mx[su_key]
                x_f32 = mx.array(t["l2_x_f32"], dtype=mx.float32)
                x_bf16 = x_f32.astype(mx.bfloat16)

                if t["kind"] == "moe":
                    w_deq = dequantize_utq_mlx(tw, sr, su, codebook_id=cid, orig_shape=orig_shape, out_dtype=mx.float32)
                    mx.eval(w_deq)
                    per_e_su = su.ndim == 2
                    for e, y_exp in enumerate(t["l2_y_ref_f64_by_expert"]):
                        su_e = su[e] if per_e_su else su
                        sub_orig = (int(orig_shape[1]), int(orig_shape[2])) if orig_shape else None
                        y_sk1 = utq_mlx_linear(x_f32, tw[e], sr[e], su_e, cid, orig_shape=sub_orig, split_k=1)
                        y_sk4 = utq_mlx_linear(x_f32, tw[e], sr[e], su_e, cid, orig_shape=sub_orig, split_k=4)
                        y_deq = w_deq[e] @ x_f32
                        mx.eval(y_sk1, y_sk4, y_deq)
                        tag = f"{vec['id']}:{pfx}[e={e}]"
                        _assert_close_list(y_sk1.tolist(), y_exp, rtol, atol, f"{tag}(sk1)")
                        _assert_close_list(y_sk4.tolist(), y_exp, rtol, atol, f"{tag}(sk4)")
                        _assert_close_list(y_deq.tolist(), y_exp, rtol, atol, f"{tag}(deq)")
                else:
                    tag = f"{vec['id']}:{pfx}"
                    w_deq = dequantize_utq_mlx(tw, sr, su, codebook_id=cid, orig_shape=orig_shape, out_dtype=mx.float32)
                    mx.eval(w_deq)

                    if "l2_y_ref_f64" in t:
                        y_exp = t["l2_y_ref_f64"]
                        lin = UTQMLXLinear(tw, sr, su, codebook_id=cid, orig_shape=orig_shape)
                        y_mod = lin(x_f32)
                        y_sk1 = utq_mlx_linear(x_f32, tw, sr, su, cid, orig_shape=orig_shape, split_k=1)
                        y_sk4 = utq_mlx_linear(x_f32, tw, sr, su, cid, orig_shape=orig_shape, split_k=4)
                        y_deq = w_deq @ x_f32
                        y_bf16 = lin(x_bf16).astype(mx.float32)

                        # Also verify batched decode (M=2) and roofline prefill (M=16) against exact oracle
                        x_m2 = mx.broadcast_to(x_f32[None, :], (2, int(x_f32.shape[0])))
                        x_m16 = mx.broadcast_to(x_f32[None, :], (16, int(x_f32.shape[0])))
                        x_m16_bf16 = x_m16.astype(mx.bfloat16)
                        y_m2 = lin(x_m2)
                        y_m16 = lin(x_m16)
                        y_m16_bf16 = lin(x_m16_bf16).astype(mx.float32)
                        mx.eval(y_mod, y_sk1, y_sk4, y_deq, y_bf16, y_m2, y_m16, y_m16_bf16)

                        _assert_close_list(y_mod.tolist(), y_exp, rtol, atol, f"{tag}(mod)")
                        _assert_close_list(y_sk1.tolist(), y_exp, rtol, atol, f"{tag}(sk1)")
                        _assert_close_list(y_sk4.tolist(), y_exp, rtol, atol, f"{tag}(sk4)")
                        _assert_close_list(y_deq.tolist(), y_exp, rtol, atol, f"{tag}(deq)")
                        _assert_close_list(y_m2[1].tolist(), y_exp, rtol, atol, f"{tag}(m2)")
                        _assert_close_list(y_m16[15].tolist(), y_exp, rtol, atol, f"{tag}(m16)")
                        self.assertLess(_rel_rms(y_bf16.tolist(), y_exp), 1.0e-2, f"{tag}(bf16)")
                        self.assertLess(_rel_rms(y_m16_bf16[0].tolist(), y_exp), 8.0e-3, f"{tag}(m16_bf16)")

                    if t["kind"] == "embedding" and "l2_embed_ref_f64" in t:
                        ids = mx.array(t["l2_token_ids"], dtype=mx.int32)
                        rows = w_deq[ids]
                        emb_mod = UTQMLXEmbedding(
                            tw, sr, su, codebook_id=cid, orig_shape=orig_shape, out_dtype=mx.float32
                        )
                        emb_rows = emb_mod(ids)
                        mx.eval(rows, emb_rows)
                        for ri, (gr, mr, er) in enumerate(
                            zip(rows.tolist(), emb_rows.tolist(), t["l2_embed_ref_f64"])
                        ):
                            _assert_close_list(gr, er, rtol, atol, f"{tag}(embed_deq)[{ri}]")
                            _assert_close_list(mr, er, rtol, atol, f"{tag}(embed_native)[{ri}]")

            checked_vectors += 1

        self.assertEqual(checked_vectors, manifest["positive_count"])


@unittest.skipUnless(HAS_MLX, "Requires Apple Silicon MLX with Metal GPU")
class TestUtqMlxLinearSynthetic(unittest.TestCase):
    """Synthetic `UTQMLXLinear` tests: padded orig_shape, s_u_alias, bias, M=0/1/5/70, determinism."""

    def _make_random_utq(
        self, pad_n: int, pad_k: int, rate_x2: int, cb_id: int, seed: int
    ) -> tuple[Any, Any, Any]:
        import mlx.core as mx
        import numpy as np

        rng = np.random.default_rng(seed)
        tw = mx.array(rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=np.uint32))
        sr = mx.array((0.05 + 0.1 * rng.random(pad_n)).astype(np.float32))
        su = mx.array(rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32))
        mx.eval(tw, sr, su)
        return tw, sr, su

    def test_padded_shape_bias_and_chunked_decode(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear, dequantize_utq_mlx

        pad_n, pad_k = 96, 256
        orig_n, orig_k = 77, 195
        tw, sr, su = self._make_random_utq(pad_n, pad_k, rate_x2=9, cb_id=2, seed=1234)
        rng = np.random.default_rng(5678)
        bias = mx.array(rng.standard_normal(orig_n).astype(np.float32) * 0.25)

        lin = UTQMLXLinear(tw, sr, su, codebook_id=2, orig_shape=(orig_n, orig_k), bias=bias, chunk_m=16)
        w_ref = dequantize_utq_mlx(tw, sr, su, codebook_id=2, orig_shape=(orig_n, orig_k), out_dtype=mx.float32)
        mx.eval(w_ref, bias)
        w_np = np.array(w_ref, dtype=np.float64)
        b_np = np.array(bias, dtype=np.float64)

        for shape in [(orig_k,), (1, orig_k), (4, orig_k), (5, orig_k), (2, 3, orig_k), (70, orig_k)]:
            x_np = (rng.standard_normal(shape) * 0.3).astype(np.float32)
            x = mx.array(x_np)
            y = lin(x)
            mx.eval(y)
            y_ref = x_np.astype(np.float64) @ w_np.T + b_np
            self.assertEqual(tuple(y.shape), (*shape[:-1], orig_n))
            self.assertEqual(y.dtype, mx.float32)
            max_err = float(np.max(np.abs(np.array(y, dtype=np.float64) - y_ref)))
            self.assertLess(max_err, 5e-6, f"shape={shape} max_err={max_err}")

        # Empty batch M=0
        x0 = mx.zeros((0, orig_k), dtype=mx.bfloat16)
        y0 = lin(x0)
        mx.eval(y0)
        self.assertEqual(tuple(y0.shape), (0, orig_n))
        self.assertEqual(y0.dtype, mx.bfloat16)

    def test_su_alias_shared_and_repeat_determinism(self) -> None:
        import mlx.core as mx
        import numpy as np
        from utq.mlx import UTQMLXLinear, dequantize_utq_mlx

        tw1, sr1, su_shared = self._make_random_utq(64, 256, rate_x2=5, cb_id=0, seed=11)
        tw2, sr2, _ = self._make_random_utq(64, 256, rate_x2=7, cb_id=0, seed=22)

        lin1 = UTQMLXLinear(tw1, sr1, su_shared, codebook_id=0)
        lin2 = UTQMLXLinear(tw2, sr2, su_shared, codebook_id=0)

        rng = np.random.default_rng(99)
        x_bf16 = mx.array((rng.standard_normal((1, 256)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        y1_a = lin1(x_bf16)
        y1_b = lin1(x_bf16)
        y2 = lin2(x_bf16)
        w2 = dequantize_utq_mlx(tw2, sr2, su_shared, codebook_id=0, out_dtype=mx.float32)
        y2_ref = x_bf16.astype(mx.float32) @ w2.T
        mx.eval(y1_a, y1_b, y2, y2_ref)

        # Bit-exact 0-ULP repeat determinism
        self.assertTrue(bool(mx.array_equal(y1_a, y1_b).item()))
        self.assertEqual(y2.dtype, mx.bfloat16)
        self.assertLess(_rel_rms(y2.astype(mx.float32).tolist()[0], y2_ref.tolist()[0]), 1.5e-2)

    def test_invalid_configs_fail_closed(self) -> None:
        import mlx.core as mx
        from utq.mlx import UTQMLXEmbedding, UTQMLXLinear

        tw, sr, su = self._make_random_utq(32, 128, rate_x2=5, cb_id=0, seed=7)
        with self.assertRaises(ValueError):
            UTQMLXLinear(tw, sr, su, codebook_id=2)  # invalid (r=5, cb=2)
        with self.assertRaises(ValueError):
            UTQMLXLinear(tw, sr, su, codebook_id=0, orig_shape=(33, 128))  # exceeds padded
        lin = UTQMLXLinear(tw, sr, su, codebook_id=0)
        with self.assertRaises(ValueError):
            lin(mx.zeros((1, 120), dtype=mx.float32))  # mismatched last dim
        with self.assertRaises(ValueError):
            UTQMLXEmbedding(tw, sr, su, codebook_id=2)  # invalid (r=5, cb=2)
        with self.assertRaises(ValueError):
            UTQMLXEmbedding(tw, sr, su, codebook_id=0, orig_shape=(33, 128))


if __name__ == "__main__":
    unittest.main()
