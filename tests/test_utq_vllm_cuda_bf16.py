# SPDX-License-Identifier: Apache-2.0
"""Host checks for CUDA BF16 dispatch, strip sizing and routed expert arithmetic."""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from utq.vllm.workspace import VllmCudaRuntime, _workspace_mib

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKSPACE = "UTQ_CUDA_DEQUANT_WORKSPACE_MIB"


class TestWorkspace(unittest.TestCase):
    def test_device_l2_and_explicit_override(self):
        query = mock.Mock()
        cuda = SimpleNamespace(get_device_properties=query)
        with mock.patch.dict(os.environ, {WORKSPACE: ""}):
            for props, expected in (
                (dict(L2_cache_size=24 << 20), 8),
                (dict(l2_cache_size=128 << 20), 64),
                (dict(major=12, minor=1), 8),
                (dict(), 64),
            ):
                query.return_value = SimpleNamespace(**props)
                self.assertEqual(_workspace_mib(cuda, 2), expected)
                query.assert_called_with(2)
            query.side_effect = RuntimeError("unavailable")
            self.assertEqual(_workspace_mib(cuda, 2), 64)
            query.reset_mock()
            for raw, expected in (("8", 8), (" 48 ", 48), ("4", 8), ("512", 256)):
                os.environ[WORKSPACE] = raw
                self.assertEqual(_workspace_mib(cuda, 2), expected)
            query.assert_not_called()

    def test_core_workspace_accepts_eight_mib(self):
        from utq._core.cuda_ops import UtqCudaRuntime

        rt = UtqCudaRuntime.__new__(UtqCudaRuntime)
        rt.device_id = 0
        rt._dequant_ws_lock = threading.RLock()
        rt._dequant_ws_bf16 = None
        torch = mock.Mock()
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.dict(os.environ, {WORKSPACE: "8"}):
            rt.ensure_dequant_workspace()
        torch.empty.assert_called_once_with((8 << 19,), dtype=torch.bfloat16, device=torch.device.return_value)

    def test_dense_prefill_balances_strips_per_projection(self):
        from utq._core.cuda_ops import run_dense_roofline_bf16

        torch = mock.MagicMock()
        x = SimpleNamespace(shape=(64, 6656), dtype=torch.bfloat16, device=0, is_contiguous=lambda: True,
                            data_ptr=lambda: 8)
        rt = mock.MagicMock()
        rt.get_dequant_workspace.return_value.numel.return_value = 64 << 19
        with mock.patch.dict(sys.modules, torch=torch):
            run_dense_roofline_bf16(rt, 0, x, [1, 2], [0, 35840], [35840, 10048], [0, 0], 6656, 45888, 64)
        strips = [call.args[1:4] for call in rt.dequant_dense_bf16.call_args_list]
        # The second projection needs 32-row alignment to fit two strips in the same workspace.
        self.assertEqual(strips, [(1, i * 4480, 4480) for i in range(8)] + [(2, 0, 5024), (2, 5024, 5024)])

    def test_runtime_reuses_workspace_and_honors_minimum(self):
        rt = VllmCudaRuntime.__new__(VllmCudaRuntime)
        rt._dequant_ws_lock = threading.RLock()
        rt._dequant_ws_bf16 = None
        rt.device_id = 1
        cuda = SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(L2_cache_size=24 << 20))
        torch = SimpleNamespace(cuda=cuda, device=lambda kind, idx: (kind, idx), bfloat16="bf16")
        torch.empty = mock.Mock(side_effect=lambda shape, **kw: SimpleNamespace(numel=lambda: shape[0]))
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.dict(os.environ, {WORKSPACE: ""}):
            ws = rt.ensure_dequant_workspace(32 * 6656)
            torch.empty.assert_called_once_with((8 << 19,), dtype="bf16", device=("cuda", 1))
            self.assertIs(rt.get_dequant_workspace(32 * 5120), ws)
            self.assertEqual(rt.get_dequant_workspace(32 * 200000).numel(), 32 * 200000)
            self.assertEqual(torch.empty.call_count, 2)


def _bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def _limited_swiglu(gate, up, limit):
    """Independent scalar reference with BF16 input and product rounding."""
    gate, up = _bf16(gate), _bf16(up)
    if limit > 0:
        gate = min(gate, limit)
        up = max(-limit, min(limit, up))
    return _bf16((gate / (1.0 + math.exp(-gate))) * up)


class TestCudaBf16Host(unittest.TestCase):
    def test_clamp_and_cuda_call_sites(self):
        header = (ROOT / "include/utq_v1.h").read_text()
        self.assertRegex(header, r"ACT_SWIGLU_CLAMPED\s*=\s*1u")
        body = header.split("UTQ_HD float utq_swiglu_act(", 1)[1].split("\n}", 1)[0]
        clamp = body.split("if (act_mode == ACT_SWIGLU_CLAMPED && limit > 0.0f)", 1)[1]
        self.assertIn("gv = fminf(gv, limit);", clamp)
        self.assertIn("uv = fminf(fmaxf(uv, -limit), limit);", clamp)
        self.assertIn("bf16_round_f32((gv / (1.0f + expf(-gv))) * uv)", clamp)
        kernels = (ROOT / "kernels/cuda/kernels_utq.cuh").read_text()
        for name in (
            "utq_swiglu_kernel", "utq_moe_decode_gu_swiglu_cta", "utq_swiglu_bf16_prep_kernel",
            "utq_moe_splitk_swiglu_reduce_kernel",
        ):
            kernel = kernels.split(name + "(", 1)[1].split("\n}", 1)[0]
            self.assertRegex(kernel, r"utq_swiglu_act\([^;]*act_mode,")

    @unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
    def test_host_activation_and_dispatch(self):
        # Compile the actual CUDA host policies and the shared host/device activation.
        runtime = (ROOT / "kernels/cuda/utq_cuda_runtime.cu").read_text()

        def function(signature):
            start = runtime.index(signature)
            return runtime[start:runtime.index("\n}", start) + 2]

        policies = "\n".join(function(s) for s in (
            "static std::string env_lower_trimmed(",
            "static size_t dense_strip_budget(",
            "static uint32_t dense_strip_rows(",
            "static uint32_t choose_dense_decode_sk(",
            "static bool fuse_dense_m1_prep(",
            "static bool moe_group_decode_enabled(",
        ))
        program = """
#include "utq_v1.h"
#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
static constexpr uint32_t DENSE_ROOFLINE_MAX_SK = 12u;
""" + policies + r"""
int main() {
    unsetenv("UTQ_CUDA_MOE_GROUP_DECODE");
    assert(moe_group_decode_enabled());
    setenv("UTQ_CUDA_MOE_GROUP_DECODE", "0", 1);
    assert(!moe_group_decode_enabled());
    setenv("UTQ_CUDA_MOE_GROUP_DECODE", "1", 1);
    assert(moe_group_decode_enabled());
    setenv("UTQ_CUDA_MOE_GROUP_DECODE", "", 1);
    assert(moe_group_decode_enabled());
    const size_t small = dense_strip_budget(24 << 20), large = dense_strip_budget(128 << 20);
    assert(small == (8u << 19) && large == (64u << 19));
    assert(fuse_dense_m1_prep(1, 6656, 1376));
    assert(!fuse_dense_m1_prep(2, 6656, 1376));
    assert(!fuse_dense_m1_prep(1, 8320, 256));
    assert(!fuse_dense_m1_prep(1, 6656, 4096));
    assert(choose_dense_decode_sk(188, 0, 1376, 6656, 1, large) == 1);
    assert(choose_dense_decode_sk(188, 0, 688, 6656, 1, large) == 2);
    assert(choose_dense_decode_sk(188, 0, 688, 6656, 2, large) == 2);
    assert(choose_dense_decode_sk(188, 4, 1376, 6656, 1, large) == 4);
    assert(choose_dense_decode_sk(188, 0, 688, 6656, 1, 1) == 1);
    for (size_t elems : {small, large}) {
        for (unsigned k : {5120u, 6656u, 22016u}) {
            for (unsigned n : {77u, 17920u, 35840u, 44032u, 131071u}) {
                unsigned cap = (elems / k) & ~31u;
                unsigned rows = dense_strip_rows(elems, k, n);
                assert(rows > 0 && rows % 32 == 0 && rows <= cap);
                assert((n - 1) / rows == (n - 1) / cap);
            }
        }
    }
    assert(dense_strip_rows(large, 5120, 35840) == 6016);
    float g, u, limit;
    while (std::cin >> g >> u >> limit)
        std::cout << utq::f32_to_bf16_rne(utq::utq_swiglu_act(g, u, 1u, limit)) << '\n';
}
"""
        edges = (-15, -10.0625, -10.03125, -10, -9.9375, -1, 0, 1, 9.9375, 10, 10.03125, 10.0625, 15)
        cases = list(itertools.product(edges, edges, (10, 0)))
        with tempfile.TemporaryDirectory() as temp:
            exe = pathlib.Path(temp) / "host_check"
            subprocess.run(
                ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "include"),
                 "-x", "c++", "-", "-o", str(exe)], input=program, text=True, check=True,
            )
            result = subprocess.run(
                [str(exe)], input="".join(f"{g} {u} {limit}\n" for g, u, limit in cases),
                text=True, capture_output=True, check=True, env={**os.environ, WORKSPACE: ""},
            )
        actual = [int(word) for word in result.stdout.split()]
        self.assertEqual(len(actual), len(cases))
        for case, bits in zip(cases, actual):
            expected = struct.unpack("<I", struct.pack("<f", _limited_swiglu(*case)))[0] >> 16
            self.assertEqual(bits, expected, case)


class TestVllmMoeBf16(unittest.TestCase):
    def test_moe_prefill_crossover(self):
        from utq._core.cuda_fp8 import VLLM_DENSE_FP8_DEFAULT, VLLM_MOE_FP8_DEFAULT
        from utq.vllm import UTQConfig, _utq_moe_forward_bf16_cuda

        hf_threshold = None
        if importlib.util.find_spec("torch") is not None:
            from utq.hf.moe import _default_hf_moe_prefill_threshold as hf_threshold

        self.assertFalse(VLLM_DENSE_FP8_DEFAULT)
        self.assertFalse(VLLM_MOE_FP8_DEFAULT)
        env = {"UTQ_PREFILL_THRESHOLD": "48", "UTQ_MOE_PREFILL_THRESHOLD": "", "UTQ_MOE_PREFILL_MODE": "bf16"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(UTQConfig().moe_prefill_threshold, 48)
            if hf_threshold is not None:
                self.assertEqual(hf_threshold(), 48)
            os.environ["UTQ_PREFILL_THRESHOLD"] = ""
            self.assertEqual(UTQConfig().moe_prefill_threshold, 33)
            if hf_threshold is not None:
                self.assertEqual(hf_threshold(), 33)

        torch = mock.MagicMock(bfloat16="bf16", int32="int32", float32="fp32")
        torch.cuda.current_stream.return_value.cuda_stream = 123
        rt = mock.Mock(has_moe_bf16_io_api=True)

        def tensor(m, width, dtype):
            return SimpleNamespace(shape=(m, width), dtype=dtype, is_cuda=False, device=0,
                                   is_contiguous=lambda: True, data_ptr=lambda: 16)

        sweep = (1, 4, 8, 16, 32, 64)
        for threshold in (*sweep, 65):
            env["UTQ_MOE_PREFILL_THRESHOLD"] = str(threshold)
            with mock.patch.dict(os.environ, env):
                config = UTQConfig()
            self.assertEqual(config.prefill_threshold, 48)
            self.assertEqual(config.moe_prefill_threshold, threshold)
            with mock.patch.dict(sys.modules, torch=torch), mock.patch("utq.vllm._get_cuda_runtime", return_value=rt):
                for m in sweep:
                    _utq_moe_forward_bf16_cuda(
                        tensor(m, 128, "bf16"), tensor(m, 4, "int32"), tensor(m, 4, "fp32"),
                        0, 0, 8, 128, 128, 0, 0.0, 0.0, config.moe_prefill_threshold, config.moe_prefill_mode,
                    )
                    self.assertEqual(rt.moe_forward_dev_bf16_io.call_args.args[5:8],
                                     (m, 4, 2 if m >= threshold else 0), (m, threshold))

    def test_glm_moe_config_tp(self):
        from utq.vllm import UTQConfig

        tensors = {
            f"model.layers.10.mlp.experts.{leaf}_proj": {
                "kind": "moe", "shard": "layer.safetensors", "shape": [288, *shape],
            } for leaf, shape in (("gate", (2048, 4096)), ("up", (2048, 4096)), ("down", (4096, 2048)))
        }
        data = dict(packaging_mode="complete", min_reader_version=1, tensors=tensors, act_mode=1, swiglu_limit=10)
        with tempfile.TemporaryDirectory() as temp, mock.patch("utq.vllm.config.verify_utq_dir", return_value=data):
            path = pathlib.Path(temp) / "utq_config.json"
            path.write_text(json.dumps(data))
            for rank in (0, 1):
                with mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(rank, 2)):
                    cfg = UTQConfig()
                    cfg.maybe_update_config(temp)
                    self.assertEqual(cfg.tensors, tensors)
                    self.assertEqual((cfg.moe_act_mode, cfg.moe_swiglu_limit), (1, 10))
            with mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(0, 3)):
                with self.assertRaisesRegex(ValueError, r"intermediate_size=2048.*384.*TP=3"):
                    UTQConfig().maybe_update_config(temp)
            tensors["lm_head"] = {"kind": "dense"}
            path.write_text(json.dumps(data))
            with mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(1, 2)):
                cfg = UTQConfig()
                cfg.maybe_update_config(temp)
                self.assertEqual(cfg.tensors, tensors)
            with mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(1, 3)):
                with self.assertRaisesRegex(ValueError, r"intermediate_size=2048.*384.*TP=3"):
                    UTQConfig().maybe_update_config(temp)

    def test_flat_bf16_routing_passes_inputs_directly(self):
        from utq.vllm.moe_method import _make_vllm_moe_method_class

        method_cls = _make_vllm_moe_method_class(object, has_vllm_moe_base=False)
        method = method_cls(None, "experts", (("model.layers.10.mlp.experts.gate_proj", {}),) * 3)
        # An unconfigured method must never enable overlap or initialize a runtime.
        with mock.patch("utq.vllm._get_cuda_runtime") as get_runtime:
            self.assertFalse(method.mk_can_overlap_shared_experts)
            get_runtime.assert_not_called()
        op = mock.Mock()
        layer = SimpleNamespace(
            _utq_moe_loaded=True, _utq_moe_op=op, _utq_act_mode=1, _utq_swiglu_limit=10.0, _utq_linear_beta=0.0,
            _utq_expected_hidden=4096, _utq_padded_hidden=4096, _utq_device_id=0, _utq_layer_idx=10,
            _utq_num_experts=288, _utq_prefill_threshold=8, _utq_prefill_mode=2,
        )
        x = SimpleNamespace(ndim=2, shape=(1, 4096))
        ids = SimpleNamespace(ndim=2, dtype="int32")
        weights = SimpleNamespace(ndim=2, dtype="float32")
        self.assertIs(method.apply(layer, x, topk_weights=weights, topk_ids=ids), op.return_value)
        op.assert_called_once_with(x, ids, weights, 0, 10, 288, 4096, 4096, 1, 10.0, 0.0, 8, 2)
