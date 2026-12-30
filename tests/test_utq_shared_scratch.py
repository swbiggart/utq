# SPDX-License-Identifier: Apache-2.0
"""Exercise vLLM scratch ownership on the host and, when available, CUDA."""
from __future__ import annotations

import ctypes
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from utq.vllm import _utq_dense_fused_forward_bf16_cuda
from utq.vllm.methods import _make_vllm_method_classes
from utq.vllm.moe_method import _make_vllm_moe_method_class
from utq.vllm.workspace import VllmCudaRuntime, is_shared_expert

CUDA = pathlib.Path(__file__).resolve().parents[1] / "kernels/cuda"
PREFIX = "model.layers.2.mlp.experts"


def runtime(probe=1, loader=True, query=True):
    def dims(ctx, handle, *ptrs):
        for ptr in ptrs:
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32))[0] = 128
        return 0

    lib = SimpleNamespace(
        utq_cuda_init=mock.Mock(return_value=1), utq_cuda_destroy=mock.Mock(),
        utq_cuda_moe_forward_dev_bf16_io=mock.Mock(), utq_cuda_dense_same_su=mock.Mock(return_value=1),
        utq_cuda_prep_dense_bf16=mock.Mock(return_value=0), utq_cuda_dequant_dense_bf16=mock.Mock(return_value=0),
        utq_cuda_dense_multi_decode_dev_bf16=mock.Mock(return_value=0), utq_cuda_dense_dims=dims,
        utq_cuda_load_dense_proj=mock.Mock(return_value=0),
        utq_cuda_dense_linear_dev=mock.Mock(return_value=0), utq_cuda_load_dense_bundle_slices=mock.Mock(),
    )
    if query:
        lib.utq_cuda_event_query_relaxed = mock.Mock(return_value=1)
    if probe is not None:
        lib.utq_cuda_has_disjoint_shared_scratch = mock.Mock(return_value=probe)
    if loader:
        lib.utq_cuda_load_dense_proj_lane = mock.Mock(side_effect=[1, 2, 3])
    with mock.patch("utq._core.cuda_ops.locate_cuda_runtime_compat"), mock.patch(
        "utq._core.cuda_ops._load_runtime_cdll", return_value=lib,
    ):
        return VllmCudaRuntime(device_id=2)


class TestSharedScratch(unittest.TestCase):
    def setUp(self):
        self.torch = mock.MagicMock()
        self.cuda = self.torch.cuda
        self.cuda.is_initialized.return_value = True
        self.cuda.is_current_stream_capturing.return_value = False
        self.cuda.current_device.return_value = 2
        self.cuda.current_stream.return_value.cuda_stream = 10
        self.cuda.get_device_properties.return_value = SimpleNamespace(L2_cache_size=24 << 20)
        self.cuda.Event.side_effect = mock.Mock
        self.torch.empty.side_effect = self.empty
        patch = mock.patch.dict(sys.modules, torch=self.torch)
        patch.start()
        self.addCleanup(patch.stop)
        self.state = SimpleNamespace(loaded_moe_layers_by_key={}, loaded_handles_by_key={})
        self.specs = tuple(
            (f"{PREFIX}.{leaf}_proj", {"kind": "moe", "shard": "layer.safetensors"})
            for leaf in ("gate", "up", "down")
        )
        self.cfg = SimpleNamespace(
            tensors=dict(self.specs), model_dir=".", _state=lambda: self.state, _record_utq_layer_loaded=mock.Mock(),
        )
        cls = _make_vllm_moe_method_class(object, has_vllm_moe_base=False)
        self.method = cls(self.cfg, PREFIX, self.specs)

    def empty(self, shape, **kwargs):
        tensor = mock.MagicMock()
        tensor.numel.return_value = shape[0]
        tensor.data_ptr.return_value = id(tensor)
        return tensor

    def test_capability_requires_all_three_exports_and_success(self):
        cases = ((None, True, True), (1, False, True), (1, True, False), (0, True, True), (-1, True, True),
                 (1, True, True))
        for probe, loader, query in cases:
            with self.subTest(probe=probe, loader=loader, query=query):
                rt = runtime(probe, loader, query)
                expected = probe == 1 and loader and query
                self.assertIs(rt._disjoint, expected)
                self.assertIs(rt.has_disjoint_shared_scratch, expected)
                self.assertFalse(rt._lanes)
                self.torch.empty.assert_not_called()
                rt.close()
                self.assertFalse(rt.has_disjoint_shared_scratch)

    def test_stream_policy_is_separate_from_scratch_support(self):
        rt = runtime()
        for value in ("0", "1", "invalid"):
            with mock.patch.dict(os.environ, VLLM_DISABLE_SHARED_EXPERTS_STREAM=value):
                self.assertTrue(rt.has_disjoint_shared_scratch)
                self.assertFalse(hasattr(rt, "supports_multi_stream_shared_overlap"))

    def test_worker_startup_and_failed_reload(self):
        rt = runtime()
        rt.load_moe_shard = mock.Mock(return_value=(4, 128, 256))
        layer = SimpleNamespace(
            _utq_tp_rank=0, _utq_tp_world=1, _utq_prefill_mode=2,
            _utq_num_experts=4, _utq_expected_hidden=128, _utq_expected_inter_per_part=256,
        )
        with mock.patch("utq.vllm._get_cuda_runtime", return_value=rt) as get, mock.patch(
            "utq.vllm.moe_method.verify_shard_metadata"
        ), mock.patch("utq.vllm.ensure_utq_custom_op"), mock.patch("utq.vllm.ensure_utq_moe_custom_op"):
            self.cuda.is_initialized.return_value = False
            self.assertFalse(self.method.mk_can_overlap_shared_experts)
            self.cuda.is_initialized.return_value = True
            self.cuda.is_current_stream_capturing.return_value = True
            self.assertFalse(self.method.mk_can_overlap_shared_experts)
            get.assert_not_called()
            self.cuda.is_current_stream_capturing.return_value = False
            self.assertFalse(self.method.mk_can_overlap_shared_experts)
            get.assert_not_called()
            self.method.process_weights_after_loading(layer)
            get.assert_called_once_with(2)
            get.reset_mock()
            self.assertTrue(layer._utq_moe_loaded)
            self.assertFalse(self.method.mk_can_overlap_shared_experts)
            get.assert_not_called()
            layer._utq_expected_hidden = 64
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                self.method.process_weights_after_loading(layer)
            self.assertFalse(layer._utq_moe_loaded)
            self.assertFalse(self.method.mk_can_overlap_shared_experts)

    def test_lane_lifetime_and_uninitialized_attribute_lookup(self):
        rt = runtime()
        handle, _ = rt.load_shared_proj("file", "gate", 5, 0, fp8=False)
        lane = rt.dense_lane([handle])
        self.assertIs(rt.dense_lane([handle]), lane)
        self.assertIs(lane.ensure_dequant_workspace(), rt._shared_ws_bf16)
        blank = object.__new__(type(lane))
        with self.assertRaises(AttributeError):
            getattr(blank, "__setstate__")
        rt.close()
        self.assertIsNone(rt._shared_ws_bf16)
        self.assertFalse(rt._lanes)
        self.assertFalse(rt._shared_handles)
        rt.close()
        rt._lib.utq_cuda_destroy.assert_called_once()

    def test_projection_components(self):
        for parent in ("mlp.shared_expert", "mlp.shared_experts", "ffn.shared_experts"):
            for leaf in ("gate_proj", "gate_up", "gate_up_proj", "down_proj", "w2"):
                self.assertTrue(is_shared_expert(f"model.layers.2.{parent}.{leaf}"))
        for name in ("mlp.shared_expert_gate", "mlp.experts.gate_up_proj", "ffn.not_shared_experts.w2"):
            self.assertFalse(is_shared_expert(name))

    def load(self, rt, prefix, *names):
        cls, _ = _make_vllm_method_classes(object, object)
        specs = [
            (name, dict(shard="layer.safetensors", shape=[128, 128], bpw_x2=5, codebook_id=0)) for name in names
        ]
        method = cls(self.cfg, prefix, specs)
        self.cfg.prefill_threshold = 64
        self.cfg.legacy_prefill_threshold = 4
        layer = SimpleNamespace(register_buffer=mock.Mock(), tp_size=1, tp_rank=0)
        with mock.patch.object(self.torch, "empty"):
            method.create_weights(layer, 128, [128] * len(specs), 128, len(specs) * 128, self.torch.bfloat16)
        with mock.patch("utq.vllm._get_cuda_runtime", return_value=rt), mock.patch(
            "utq.vllm.methods.verify_shard_metadata"
        ), mock.patch("utq.vllm.ensure_utq_custom_op"), mock.patch("utq.vllm.ensure_utq_fused_custom_op"):
            method.process_weights_after_loading(layer)
        return layer._utq_handle_ids

    def test_load_and_fused_prefill_use_the_same_lane(self):
        rt = runtime()
        main = self.load(rt, "mlp.down_proj", "mlp.down_proj")
        self.assertEqual(main, [0])
        self.assertEqual(set(rt._lanes), {"main"})
        self.assertEqual(self.torch.empty.call_count, 1)
        rt._lib.utq_cuda_load_dense_proj_lane.assert_not_called()
        names = ("ffn.shared_experts.w1", "ffn.shared_experts.w3")
        shared = self.load(rt, "mlp.gate_up_proj", *names)
        self.assertEqual(shared, [1, 2])
        self.assertEqual(self.load(rt, "mlp.gate_up_proj", *names), shared)
        self.assertEqual(self.torch.empty.call_count, 2)
        calls = rt._lib.utq_cuda_load_dense_proj_lane.call_args_list
        self.assertEqual([c.args[5:7] for c in calls], [(1, 0), (1, 0)])
        main_ws = rt.get_dequant_workspace()
        shared_ws = rt.get_dequant_workspace(lane="shared")
        self.assertNotEqual(main_ws.data_ptr(), shared_ws.data_ptr())
        with self.assertRaisesRegex(ValueError, "Cannot fuse"):
            rt.dense_lane(main + shared)

        x = SimpleNamespace(is_cuda=False, shape=(64, 128), dtype=self.torch.bfloat16, device=2,
                            is_contiguous=lambda: True, data_ptr=lambda: 16)
        with mock.patch("utq.vllm._get_cuda_runtime", return_value=rt):
            for handles, stream, ws in ((main, 10, main_ws), (shared, 11, shared_ws)):
                self.cuda.current_stream.return_value.cuda_stream = stream
                n = len(handles)
                _utq_dense_fused_forward_bf16_cuda(
                    x, 2, handles, [0, 128][:n], [128] * n, [128] * n, [0] * n, 128, n * 128, 64, 4,
                )
                calls = rt._lib.utq_cuda_dequant_dense_bf16.call_args_list[-n:]
                self.assertEqual([(c.args[1], c.args[-1]) for c in calls], [(stream, ws.data_ptr())] * n)
        self.assertEqual(self.torch.mm.call_count, 3)
        self.assertIsNot(rt.dense_lane(main).pending, rt.dense_lane(shared).pending)

    def test_legacy_shared_projection_uses_serial_main(self):
        rt = runtime(None)
        self.assertEqual(self.load(rt, "mlp.shared_expert.down_proj", "alias"), [0])
        rt._lib.utq_cuda_load_dense_proj_lane.assert_not_called()
        self.assertEqual(self.torch.empty.call_count, 1)

    def test_shared_fp8_prepares_linear_scratch(self):
        rt = runtime()
        self.cfg.dense_prefill_mode = 4
        handles = self.load(rt, "mlp.shared_expert.gate_up", "gate", "up")
        self.assertTrue(rt.has_dense_fp8_ready(handles))
        self.assertEqual(rt._lib.utq_cuda_load_dense_proj_lane.call_args.args[5:7], (1, 1))
        self.assertEqual(set(rt._lanes), {"shared"})
        self.assertEqual(self.torch.empty.call_count, 1)

    def test_capture_reuses_only_preallocated_workspaces(self):
        rt = runtime()
        main = rt.ensure_dequant_workspace()
        self.cuda.is_current_stream_capturing.return_value = True
        self.assertIs(rt.get_dequant_workspace(), main)
        with self.assertRaises(RuntimeError):
            rt.ensure_dequant_workspace(lane="shared")
        with self.assertRaises(RuntimeError):
            rt.get_dequant_workspace(main.numel() + 1)
        with self.assertRaises(ValueError):
            rt.ensure_dequant_workspace(lane="typo")
        with self.assertRaises(RuntimeError):
            rt.load_shared_proj("file", "gate", 5, 0, fp8=False)
        self.assertEqual(self.torch.empty.call_count, 1)
        rt._lib.utq_cuda_load_dense_proj_lane.assert_not_called()

    def test_strip_eager_wait_capture_ownership_and_poison(self):
        rt = runtime()
        lane = rt.dense_lane([0])
        ws = lane.ensure_dequant_workspace()
        with lane.dequant_ws_lock:
            pass
        stream = self.cuda.current_stream.return_value
        lane.pending.record.assert_called_once_with(stream)
        stream.cuda_stream = 12
        with lane.dequant_ws_lock:
            stream.wait_event.assert_called_once_with(lane.pending)
        event = lane.pending
        event.cuda_event = 0x123456789
        query = rt._lib.utq_cuda_event_query_relaxed
        self.assertEqual(query.argtypes, [ctypes.c_void_p])
        self.assertIs(query.restype, ctypes.c_int)
        self.cuda.is_current_stream_capturing.return_value = True
        for status, error in ((0, "still in use"), (-1, "event query failed")):
            query.return_value = status
            with self.assertRaisesRegex(RuntimeError, error), lane.dequant_ws_lock:
                pass
            self.assertTrue(lane.pending_recorded)
            self.assertFalse(lane.graph_captured)
        query.return_value = 1
        for stream_id in (12, 13):
            stream.cuda_stream = stream_id
            with lane.dequant_ws_lock:
                self.assertIs(lane.get_dequant_workspace(), ws)
                self.assertFalse(lane.pending_recorded)
        self.assertEqual(query.call_args_list, [mock.call(event.cuda_event)] * 3)
        event.query.assert_not_called()
        self.assertEqual(event.record.call_count, 2)
        self.cuda.is_current_stream_capturing.return_value = False
        with lane.dequant_ws_lock:
            stream.wait_event.assert_called_once_with(event)
        self.assertIs(lane.pending, event)
        self.assertTrue(lane.pending_recorded)
        self.assertEqual(event.record.call_count, 3)
        self.cuda.is_current_stream_capturing.return_value = True
        with lane.dequant_ws_lock:
            self.assertFalse(lane.pending_recorded)
        self.assertEqual(query.call_count, 4)
        self.cuda.is_current_stream_capturing.return_value = False
        with self.assertRaises(RuntimeError):
            lane.ensure_dequant_workspace(ws.numel() + 1)
        self.assertTrue(lane.graph_captured)
        for stream_id in (12, 13):
            stream.cuda_stream = stream_id
            with lane.dequant_ws_lock:
                self.assertIs(lane.get_dequant_workspace(), ws)
        self.assertEqual(stream.wait_event.call_count, 2)
        self.assertEqual(event.record.call_count, 5)
        lane.pending.record.side_effect = RuntimeError("record failed")
        with self.assertRaisesRegex(RuntimeError, "record failed"), lane.dequant_ws_lock:
            pass
        with self.assertRaisesRegex(RuntimeError, "fence failed"), lane.dequant_ws_lock:
            pass

    def test_failed_strip_capture_allows_growth_and_retry(self):
        rt = runtime()
        lane = rt.dense_lane([0])
        ws = lane.ensure_dequant_workspace()
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "Cannot grow"), lane.dequant_ws_lock:
            lane.ensure_dequant_workspace(ws.numel() + 1)
        self.assertFalse(lane.graph_captured)
        self.cuda.is_current_stream_capturing.return_value = False
        self.cuda.current_stream.return_value.cuda_stream = 11
        with lane.dequant_ws_lock:
            grown = lane.ensure_dequant_workspace(ws.numel() + 1)
        self.cuda.is_current_stream_capturing.return_value = True
        with lane.dequant_ws_lock:
            self.assertIs(lane.get_dequant_workspace(), grown)
        self.assertTrue(lane.graph_captured)

    def test_legacy_runtime_refuses_capture_with_pending_eager_work(self):
        lane = runtime(query=False).dense_lane([0])
        with lane.dequant_ws_lock:
            pass
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "utq_cuda_event_query_relaxed"), lane.dequant_ws_lock:
            pass
        lane.pending.query.assert_not_called()
        self.assertTrue(lane.pending_recorded)
        self.assertFalse(lane.graph_captured)


class TestNativeOwnership(unittest.TestCase):
    def test_native_entry_points_share_only_the_selected_pool(self):
        src = (CUDA / "utq_cuda_runtime.cu").read_text()
        header = (CUDA / "utq_cuda_runtime.h").read_text()
        for name in ("utq_cuda_load_dense_proj_lane", "utq_cuda_has_disjoint_shared_scratch",
                     "utq_cuda_event_query_relaxed"):
            self.assertIn(f"UTQ_API int {name}(", header)
            self.assertIn(f'extern "C" int {name}(', src)
        for signature in ("static int run_dense_dev_impl(", 'extern "C" int utq_cuda_dense_linear_dev(',
                          'extern "C" int utq_cuda_dense_multi_decode_dev_bf16_ex('):
            body = src.split(signature, 1)[1].split("\n}", 1)[0]
            self.assertIn("ctx->dense_lane(", body)
            self.assertIn("ScratchScope ds_scope{ds.fence, st, capturing}", body)
            self.assertNotIn("= ctx->dense;", body)
        self.assertIn("if (pr.shared_dense != shared) return -1;", src)
        moe = src.split("static int run_moe_dev_impl(", 1)[1].split("\n}", 1)[0]
        self.assertNotIn("ctx->dense", moe)
        for name in ("d", "p"):
            self.assertIn(f"ScratchScope scope{{{name}.fence, st, capturing}}", moe)
        self.assertEqual(moe.count("return scope.finish();"), 2)
        self.assertIn("!capturing && want_cublas && ensure_cublas_moe_ready", moe)
        self.assertIn("if (capturing || ctx->dec.fence.graph_captured) return -1;", src)
        self.assertIn("if (capturing || ctx->pre.fence.graph_captured) return -1;", src)

    @unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
    def test_host_fences_and_pointer_lifetime(self):
        src = (CUDA / "utq_cuda_runtime.cu").read_text()

        def section(start, stop):
            pos = src.index(start)
            return src[pos:src.index(stop, pos)]

        program = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <unordered_map>
using cudaStream_t = int*;
using cudaEvent_t = int*;
using cudaStreamCaptureMode = int;
using cudaError_t = int;
using __nv_bfloat16 = uint16_t;
struct UtqExpertTile {};
enum { cudaSuccess, cudaEventDisableTiming, cudaStreamCaptureModeRelaxed, cudaErrorNotReady };
int mode, exchanges, fail_exchange, queries;
int events[8], created, allocated, freed, recorded, waits, query_error, record_error, wait_error;
int cudaEventCreateWithFlags(int** e, int) { *e = &events[created++]; return 0; }
int cudaEventRecord(int*, int*) { ++recorded; return record_error; }
int cudaStreamWaitEvent(int*, int*, unsigned) { ++waits; return wait_error; }
int cudaEventQuery(int* e) {
    assert(e && mode == cudaStreamCaptureModeRelaxed);
    ++queries;
    return query_error;
}
int cudaThreadExchangeStreamCaptureMode(int* next) {
    if (++exchanges == fail_exchange) return 1;
    std::swap(*next, mode);
    return cudaSuccess;
}
int last_error, clears;
int cudaGetLastError() { ++clears; int rc = last_error; last_error = 0; return rc; }
int cudaMalloc(void** ptr, size_t) { *ptr = reinterpret_cast<void*>(uintptr_t(++allocated * 256)); return 0; }
int cudaFree(void*) { ++freed; return 0; }
int cudaMemset(void*, int, size_t) { return 0; }
""" + section("static constexpr uint32_t MOE_DECODE_SK", "static void set_err") + section(
            "struct ScratchFence {", "struct HostIoScratch"
        ) + section("static bool realloc_buf(", "// Returns 0 on success, -1 if growth") + section(
            "static uint32_t dense_dec_chunk_for_n(", "static bool ensure_host_io_scratch"
        ) + """
struct Context {
    DenseScratch dense, shared_dense;
""" + section("    DenseScratch& dense_lane(", "// Returns 0 (not capturing)") + r"""
int main() {
    int s0, s1;
    assert(utq_cuda_event_query_relaxed(nullptr) == -1 && exchanges == 0);
    mode = 1;
    for (int error : {int(cudaSuccess), int(cudaErrorNotReady), 99}) {
        query_error = error;
        const int expected = error == cudaSuccess ? 1 : (error == cudaErrorNotReady ? 0 : -1);
        assert(utq_cuda_event_query_relaxed(&s0) == expected && mode == 1);
    }
    query_error = cudaSuccess;
    fail_exchange = exchanges + 1;
    assert(utq_cuda_event_query_relaxed(&s0) == -1 && queries == 3 && mode == 1);
    fail_exchange = exchanges + 2;
    assert(utq_cuda_event_query_relaxed(&s0) == -1 && queries == 4);
    assert(clears == 4); // Not ready, failed query, and both exchange failures.
    mode = 0;
    Context ctx;
    auto& main = ctx.dense_lane(false);
    auto& shared = ctx.dense_lane(true);
    assert(main.fence.init() && ensure_dense_scratch(main, 128, 256, false) == 0);
    assert(created == 1 && !shared.fence.ev_sync && !shared.d_xrot);
    assert(shared.fence.init() && ensure_dense_scratch(shared, 128, 256, false) == 0);
    assert(main.d_part != shared.d_part && main.d_xrot != shared.d_xrot);
    assert(main.fence.ev_sync != shared.fence.ev_sync);
    { ScratchScope call{main.fence, &s0, false}; assert(call.enter() == 0); }
    assert(recorded == 1 && main.fence.ev_recorded);
    { ScratchScope call{shared.fence, &s1, false}; assert(call.enter() == 0 && waits == 0); }
    { ScratchScope call{main.fence, &s1, false}; assert(call.enter() == 0 && waits == 1); }
    query_error = cudaErrorNotReady;
    { ScratchScope call{main.fence, &s0, true}; assert(call.enter() == -1 && !main.fence.graph_captured); }
    query_error = 99;
    { ScratchScope call{main.fence, &s0, true}; assert(call.enter() == -4 && main.fence.ev_recorded); }
    query_error = 0;
    { ScratchScope call{main.fence, &s0, true}; assert(call.enter() == 0); }
    assert(!main.fence.graph_captured); // Early return without finish().
    { ScratchScope call{main.fence, &s0, true}; assert(call.enter() == 0 && call.finish(-3) == -3); }
    assert(!main.fence.graph_captured);
    last_error = 99;
    { ScratchScope call{main.fence, &s0, true}; assert(call.enter() == 0 && call.finish() == -4); }
    assert(!main.fence.graph_captured && !main.fence.fence_poisoned);
    { ScratchScope call{main.fence, &s1, false}; assert(call.enter() == 0 && call.finish() == 0); }
    { ScratchScope call{main.fence, &s0, true}; assert(call.enter() == 0 && call.finish() == 0); }
    { ScratchScope call{shared.fence, &s1, true}; assert(call.enter() == 0 && call.finish() == 0); }
    assert(main.fence.graph_captured && shared.fence.graph_captured && recorded == 4);
    const int before = allocated;
    assert(ensure_dense_scratch(shared, 128, 256, false, true) == 0);
    assert(ensure_dense_scratch(shared, 256, 256, false, true) == -1);
    assert(ensure_dense_scratch(main, 128, 256, true, false) == -1);
    assert(allocated == before && freed == 0);
    { ScratchScope call{main.fence, &s1, true}; assert(call.enter() == 0 && call.finish() == 0); }
    { ScratchScope call{shared.fence, &s0, true}; assert(call.enter() == 0 && call.finish() == 0); }
    { ScratchScope call{shared.fence, &s1, false}; assert(call.enter() == 0 && call.finish() == 0); }
    { ScratchScope call{shared.fence, &s0, false}; assert(call.enter() == 0 && call.finish() == 0); }
    assert(waits == 2 && recorded == 6);
    assert(ensure_dense_scratch(shared, 128, 256, true) == -1 && allocated == before);
    DecScratch dec;
    PreScratch pre;
    for (auto* pool : {&dec.fence, &pre.fence}) {
        assert(pool->init());
        { ScratchScope call{*pool, &s0, false}; assert(call.enter() == 0); }
        wait_error = 1;
        { ScratchScope call{*pool, &s1, false}; assert(call.enter() == -4); }
        wait_error = 0;
        { ScratchScope call{*pool, &s0, true}; assert(call.enter() == 0 && call.finish() == 0); }
        assert(pool->graph_captured);
        { ScratchScope call{*pool, &s1, true}; assert(call.enter() == 0 && call.finish() == 0); }
        { ScratchScope call{*pool, &s0, false}; assert(call.enter() == 0 && call.finish() == 0); }
        int prior_waits = waits;
        { ScratchScope call{*pool, &s1, false}; assert(call.enter() == 0 && call.finish() == 0); }
        assert(waits == prior_waits + 1);
        record_error = 1;
        { ScratchScope call{*pool, &s0, false}; assert(call.enter() == 0 && call.finish() == -4); }
        record_error = 0;
        { ScratchScope call{*pool, &s0, false}; assert(call.enter() == -4 && pool->fence_poisoned); }
    }
    assert(!main.fence.fence_poisoned && !shared.fence.fence_poisoned);
}
"""
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "scratch"
            subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                           text=True, input=program, check=True)
            subprocess.run([str(exe)], check=True)


class TestCudaOverlap(unittest.TestCase):
    def test_two_stream_eager_and_replay(self):
        self._isolated("_run_overlap")

    def test_shared_gate_up_threshold_fp8_and_mixed_lanes(self):
        self._isolated("_run_threshold")

    def test_failed_capture_growth_and_retry(self):
        self._isolated("_run_retry")

    def _isolated(self, case):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA device required")

        # Aborted capture can leave PyTorch's CUDA RNG unusable for the rest of the process.
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(pathlib.Path(__file__).resolve().parent), *sys.path]))
        env.update(UTQ_DENSE_PREFILL_MODE="bf16", UTQ_CUDA_DENSE_FP8="1", UTQ_CUDA_DEQUANT_WORKSPACE_MIB="8")
        subprocess.run(
            [sys.executable, "-m", "unittest", f"test_utq_shared_scratch.TestCudaOverlap.{case}"],
            env=env, check=True,
        )

    def _run_overlap(self):
        import torch
        from test_utq_cuda_ops import _write_minimal_complete_utq_dir

        import utq.vllm as plugin

        device = torch.cuda.current_device()
        rt = VllmCudaRuntime(device)
        self.addCleanup(rt.close)
        self.assertTrue(rt.has_disjoint_shared_scratch)
        fused = plugin.ensure_utq_fused_custom_op()
        moe = plugin.ensure_utq_moe_custom_op()
        primary, side = torch.cuda.Stream(), torch.cuda.Stream()
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(plugin._CUDA_RUNTIMES, {device: rt}):
            root = _write_minimal_complete_utq_dir(pathlib.Path(td))
            rt.load_moe_shard(0, root / "model-utq-L000-moe.safetensors")
            main, _ = rt.load_dense_proj(root / "model-utq-L000-dense.safetensors", "model.layers.0.self_attn.o_proj")
            rt.dense_lane([main]).ensure_dequant_workspace(32 * 256)
            for quantized in (False, True):
                if quantized:
                    # Different weights make corruption of the strip observable.
                    path = root / "model-utq-embed.safetensors"
                    shared, _ = rt.load_shared_proj(path, "lm_head", 8, 2, fp8=False)
                    rt.dense_lane([shared]).ensure_dequant_workspace(32 * 256)
                    self.assertNotEqual(rt.get_dequant_workspace().data_ptr(),
                                        rt.get_dequant_workspace(lane="shared").data_ptr())
                else:
                    self.assertEqual(set(rt._lanes), {"main"})
                for rows in (1, 64):
                    x = torch.randn((rows, 256), dtype=torch.bfloat16, device=device)
                    weights = torch.randn((256, 64), dtype=x.dtype, device=device)
                    ids = torch.tensor([[0, 1]], device=device, dtype=torch.int32).repeat(rows, 1)
                    scores = torch.full((rows, 2), 0.5, device=device)

                    def run(overlap):
                        side.wait_stream(primary)
                        with torch.cuda.stream(side):
                            branch = (fused(x, device, [shared], [0], [64], [64], [0], 256, 64, 48, 4)
                                      if quantized else torch.mm(x, weights))
                        if not overlap:
                            primary.wait_stream(side)
                        routed = moe(x, ids, scores, device, 0, 2, 256, 256, 0, 0.0, 0.0, 8, 2)
                        dense = fused(x, device, [main], [0], [128], [128], [0], 256, 128, 48, 4)
                        primary.wait_stream(side)
                        return branch, routed, dense

                    primary.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(primary):
                        serial, eager = run(False), run(True)
                        primary.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=primary):
                            captured = run(True)
                        for _ in range(3):
                            graph.replay()
                            primary.synchronize()
                            for expected, actual, replayed in zip(serial, eager, captured):
                                self.assertTrue(torch.equal(expected, actual))
                                self.assertTrue(torch.equal(expected, replayed))
                    with torch.cuda.stream(side):
                        other = moe(x, ids, scores, device, 0, 2, 256, 256, 0, 0.0, 0.0, 8, 2)
                        self.assertTrue(torch.equal(serial[1], other))

    @staticmethod
    def _gate_up_shard(root):
        import array
        import json
        import random

        from utq.pack import UTQ_BIT_ORDER, UTQ_MUL_CONST, TensorWriteSpec, write_aligned_safetensors_streaming

        path = root / "shared.safetensors"
        names = ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]
        rng = random.Random(17)
        specs = []
        for name in names:
            specs.extend([
                TensorWriteSpec(f"{name}.trellis", "U32", [4, 32, 32], rng.randbytes(4 * 32 * 32 * 4)),
                TensorWriteSpec(f"{name}.scales", "F32", [128], array.array("f", [0.1] * 128).tobytes()),
                TensorWriteSpec(f"{name}.signs", "U32", [8], bytes([0x11]) * 32),
            ])
        write_aligned_safetensors_streaming(path, specs, metadata={
            "format": "utq.v1", "min_reader_version": "1", "bit_order": UTQ_BIT_ORDER,
            "mul_const": f"0x{UTQ_MUL_CONST:08X}", "codebook_id": "2", "bpw_x2": "8",
            "orig_shapes_json": json.dumps({name: [128, 256] for name in names}),
        })
        return path, names

    def _run_threshold(self):
        import torch

        import utq.vllm as plugin

        device = torch.cuda.current_device()
        rt = VllmCudaRuntime(device)
        self.addCleanup(rt.close)
        fused = plugin.ensure_utq_fused_custom_op()
        s0, s1 = torch.cuda.Stream(), torch.cuda.Stream()
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(plugin._CUDA_RUNTIMES, {device: rt}):
            path, names = self._gate_up_shard(pathlib.Path(td))
            main, _ = rt.load_dense_proj(path, names[0], 8, 2)
            handles = [rt.load_shared_proj(path, name, 8, 2, fp8=True)[0] for name in names]
            self.assertTrue(rt.has_dense_fp8_ready(handles))
            self.assertTrue(rt.dense_same_su(*handles))
            lane = rt.dense_lane(handles)
            ws = lane.ensure_dequant_workspace()
            x = torch.randn((512, 256), device=device, dtype=torch.bfloat16)
            y = torch.empty_like(x)
            with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                rt.dense_multi_decode_dev_bf16(
                    torch.cuda.current_stream().cuda_stream, [main, handles[1]], [0, 128], [128, 128],
                    x.data_ptr(), 256, 1, 256, y.data_ptr(),
                )

            def gate_up(inputs):
                # Run both the native fused path and the Python BF16 strip path on this lane.
                return tuple(fused(inputs, device, handles, [0, 128], [128, 128], [128, 128], [0, 0],
                                   256, 256, threshold, 4) for threshold in (1024, 48))

            # Distinct inputs make overwrites of the native activation scratch observable.
            batches = {256: torch.randn_like(x[:256]), 512: x}
            expected_by_rows = {}
            graphs = []
            for rows, stream in ((256, s1), (512, s0)):
                inputs = batches[rows]
                expected = gate_up(inputs)
                singles = [fused(inputs, device, [h], [0], [128], [128], [0], 256, 128, 48, 4) for h in handles]
                self.assertTrue(torch.equal(expected[1], torch.cat(singles, dim=1)))
                self.assertLess(float((expected[0].float() - expected[1]).norm() / expected[1].float().norm()), 0.02)
                with torch.cuda.stream(stream):
                    gate_up(inputs)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = gate_up(inputs)
                expected_by_rows[rows] = expected
                graphs.append((graph, captured, expected))

            self.assertTrue(lane.graph_captured)
            self.assertIs(lane.get_dequant_workspace(), ws)
            with self.assertRaisesRegex(RuntimeError, "Cannot grow"):
                lane.ensure_dequant_workspace(ws.numel() + 1)
            # Alternate without host synchronization. Each lane must order its own eager work.
            outputs = []
            for rows, stream in ((512, s0), (256, s1), (512, s0), (256, s1)):
                with torch.cuda.stream(stream):
                    outputs.append((gate_up(batches[rows]), expected_by_rows[rows]))
            torch.cuda.synchronize()
            for pair, expected in outputs:
                for got, ref in zip(pair, expected):
                    self.assertTrue(torch.equal(got, ref))

            # Mode 4 requires the linear staging buffers prepared by the lane loader.
            for idx, handle in enumerate(handles):
                rt.dense_linear_dev(torch.cuda.current_stream().cuda_stream, handle, x.data_ptr(), 256,
                                    y.data_ptr(), 256, idx * 128, 0, 512, 256, 128, 4)
            ref = expected_by_rows[512][1].float()
            self.assertLess(float((y.float() - ref).norm() / ref.norm()), 0.1)
            # UTQ_CUDA_DENSE_PREFILL_INT8 needs a lazy allocation, forbidden on this captured lane.
            out = torch.empty((512, 128), device=device, dtype=torch.float32)
            with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                rt.dense_forward_dev_bf16(torch.cuda.current_stream().cuda_stream, handles[0], x.data_ptr(),
                                          512, 2, out.data_ptr())
            for graph, captured, expected in graphs:
                graph.replay()
                torch.cuda.synchronize()
                for got, ref in zip(captured, expected):
                    self.assertTrue(torch.equal(got, ref))

    def _run_retry(self):
        import torch

        device = torch.cuda.current_device()
        rt = VllmCudaRuntime(device)
        self.addCleanup(rt.close)
        with tempfile.TemporaryDirectory() as td:
            path, names = self._gate_up_shard(pathlib.Path(td))
            handle, _ = rt.load_shared_proj(path, names[0], 8, 2, fp8=False)
        lane = rt.dense_lane([handle])
        ws = lane.ensure_dequant_workspace()
        x = torch.randn((64, 256), device=device, dtype=torch.bfloat16)
        out = torch.empty((64, 128), device=device, dtype=torch.float32)
        s0, s1 = torch.cuda.Stream(), torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=s1):
            out.zero_()
            # Strided F32 output needs d_y_tmp. Without prepare_linear the call fails after enter().
            with self.assertRaisesRegex(RuntimeError, "rc=-2"):
                rt.dense_linear_dev(s1.cuda_stream, handle, x.data_ptr(), 256, out.data_ptr(),
                                    256, 0, 1, 1, 256, 128, 0)
            with self.assertRaisesRegex(RuntimeError, "Cannot grow"), lane.dequant_ws_lock:
                lane.ensure_dequant_workspace(ws.numel() + 1)

        # Both pools must still be growable. A successful retry can capture the newly allocated buffers.
        self.assertFalse(lane.graph_captured)
        grown = lane.ensure_dequant_workspace(ws.numel() + 1)
        with torch.cuda.stream(s0), lane.dequant_ws_lock:
            rt.dense_forward_dev_bf16(s0.cuda_stream, handle, x.data_ptr(), 64, 2, out.data_ptr())
            expected = out.clone()
        s0.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s0), lane.dequant_ws_lock:
            self.assertIs(lane.get_dequant_workspace(), grown)
            rt.dense_forward_dev_bf16(s0.cuda_stream, handle, x.data_ptr(), 64, 2, out.data_ptr())
        self.assertTrue(lane.graph_captured)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, expected))
