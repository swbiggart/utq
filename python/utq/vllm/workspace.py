# SPDX-License-Identifier: Apache-2.0
"""Per-device BF16 strip workspace for vLLM serving."""
from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from typing import Any

from .._core.cuda_fp8 import UtqDenseSliceSpec, is_cuda_stream_capturing, resolve_dense_prefill_mode
from .._core.cuda_ops import UtqCudaRuntime, make_cuda_op_impls
from .._core.env import env_int


def is_shared_expert(prefix: str) -> bool:
    """Match module components, including fused projections, excluding shared_expert_gate."""
    # shared_expert_gate can use the main lane only because vLLM leaves that lane
    # untouched on the main stream between the shared-expert fork and join.
    return any(part in ("shared_expert", "shared_experts") for part in prefix.split("."))


def _bind_disjoint_scratch(lib: Any) -> bool:
    probe = getattr(lib, "utq_cuda_has_disjoint_shared_scratch", None)
    load = getattr(lib, "utq_cuda_load_dense_proj_lane", None)
    if probe is None or load is None or getattr(lib, "utq_cuda_event_query_relaxed", None) is None:
        return False
    probe.argtypes, probe.restype = [], ctypes.c_int
    if probe() != 1:
        return False
    cp, u32 = ctypes.c_char_p, ctypes.c_uint32
    load.argtypes = [ctypes.c_void_p, cp, cp, u32, u32, u32, u32, cp, ctypes.c_size_t]
    load.restype = ctypes.c_int
    return True


def load_dense_proj_slice_lane_call(
    rt: VllmCudaRuntime, shard_path: Any, proj_prefix: str, rate_x2: int, cb_id: int,
    row_lo: int, row_len: int, col_lo: int, col_len: int, shared: bool, fp8: bool,
) -> tuple[int, tuple[int, int, int, int]]:
    """Load one projection, preserving the scratch lane on older runtimes."""
    bounds = (row_lo, row_len, col_lo, col_len)
    if any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in bounds):
        raise ValueError(f"Invalid UTQ slice bounds {bounds}")
    lib = rt._lib
    path, name = os.fsencode(shard_path), proj_prefix.encode()
    err = ctypes.create_string_buffer(512)
    load = getattr(lib, "utq_cuda_load_dense_proj_slice_lane", None)
    if load is not None:
        handle = load(rt._ctx, path, name, rate_x2, cb_id, *bounds, int(shared), int(fp8), err, len(err))
    elif shared:
        if any(bounds):
            raise RuntimeError("Shared slices require utq_cuda_load_dense_proj_slice_lane. Rebuild the CUDA runtime.")
        handle = lib.utq_cuda_load_dense_proj_lane(rt._ctx, path, name, rate_x2, cb_id, 1, int(fp8), err, len(err))
    else:
        bundle = getattr(lib, "utq_cuda_load_dense_bundle_slices", None)
        if bundle is None:
            raise RuntimeError("Rebuild the UTQ CUDA runtime with utq_cuda_load_dense_bundle_slices")
        spec = UtqDenseSliceSpec(name, *bounds)
        out_h = (ctypes.c_int * 1)(-1)
        rc = bundle(rt._ctx, path, ctypes.byref(spec), 1, out_h, err, len(err))
        handle = out_h[0]
        if rc != 1 or handle < 0:
            message = err.value.decode(errors="replace")
            raise RuntimeError(f"Failed loading {proj_prefix} slice ({rc}, {handle}): {message}")
    if handle < 0:
        raise RuntimeError(f"Failed loading {proj_prefix} ({handle}): {err.value.decode(errors='replace')}")
    n, k, on, ok = (ctypes.c_uint32() for _ in range(4))
    rc = lib.utq_cuda_dense_dims(rt._ctx, handle, ctypes.byref(n), ctypes.byref(k), ctypes.byref(on), ctypes.byref(ok))
    rt._chk(rc, "utq_cuda_dense_dims")
    if shared:
        rt._shared_handles.add(handle)
    if fp8:
        rt._fp8_dense_handles.add(handle)
    return handle, (n.value, k.value, on.value, ok.value)


def _workspace_mib(cuda: Any, device_id: int) -> int:
    """Target half of L2 in power-of-two MiB steps, bounded to 8–64 MiB by default."""
    override = env_int("UTQ_CUDA_DEQUANT_WORKSPACE_MIB", min_value=8, max_value=256, strict=False)
    if override is not None:
        return override
    try:
        props = cuda.get_device_properties(device_id)
        l2 = int(getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0) or 0)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 64
    if l2 <= 0:
        # Older torch builds expose compute capability without the L2 byte count.
        return 8 if (getattr(props, "major", None), getattr(props, "minor", None)) == (12, 1) else 64
    return next((size for size in (64, 32, 16) if (size << 21) <= l2), 8)


class _DenseLane:
    """Adapt the core fused plan and strip loop to one immutable scratch lane."""

    def __init__(self, runtime: VllmCudaRuntime, lane: str) -> None:
        self.runtime = runtime
        self.lane = lane
        self.graph_captured = False
        self.pending: Any = None
        self.pending_recorded = False
        self.poisoned = False
        self.forward = make_cuda_op_impls(
            lambda _: self, dense_prefill_mode_fn=lambda: resolve_dense_prefill_mode(vllm_serving=True),
        )["dense_fused_forward_bf16"]

    def __getattr__(self, name: str) -> Any:
        if "runtime" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.runtime, name)

    def ensure_dequant_workspace(self, min_elems: int = 0) -> Any:
        return self.runtime.ensure_dequant_workspace(min_elems, lane=self.lane)

    def get_dequant_workspace(self, min_elems: int = 0) -> Any:
        return self.runtime.get_dequant_workspace(min_elems, lane=self.lane)

    @property
    @contextmanager
    def dequant_ws_lock(self):
        """Fence the entire strip loop, including asynchronous torch.mm reads."""
        import torch

        with self.runtime.dequant_ws_lock:
            stream = torch.cuda.current_stream(self.device_id)
            if self.poisoned:
                raise RuntimeError("UTQ strip workspace fence failed")
            if is_cuda_stream_capturing(torch):
                if self.pending_recorded:
                    # Event.query() is prohibited under global capture. Keep the event alive for eager reuse.
                    query = self.runtime._event_query_relaxed
                    if query is None:
                        raise RuntimeError("Rebuild the UTQ CUDA runtime with utq_cuda_event_query_relaxed for capture")
                    ready = query(self.pending.cuda_event)
                    if ready == 0:
                        raise RuntimeError("UTQ strip workspace still in use at capture")
                    if ready != 1:
                        raise RuntimeError("UTQ strip workspace event query failed at capture")
                    self.pending_recorded = False
                yield
                # Freeze the address only after the entire strip loop succeeds.
                self.graph_captured = True
                return
            if self.pending is None:
                self.pending = torch.cuda.Event()
            elif self.pending_recorded:
                stream.wait_event(self.pending)
            try:
                yield
            finally:
                self.poisoned = True
                self.pending.record(stream)
                self.pending_recorded = True
                self.poisoned = False


class VllmCudaRuntime(UtqCudaRuntime):
    """Keep one context per device and allocate shared scratch only for quantized shared experts."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._shared_handles: set[int] = set()
        self._lanes: dict[str, _DenseLane] = {}
        self._shared_ws_bf16: Any = None
        self._disjoint = self.has_roofline_dense_api and self.has_moe_bf16_io_api and _bind_disjoint_scratch(self._lib)
        load_slice = getattr(self._lib, "utq_cuda_load_dense_proj_slice_lane", None)
        if load_slice is not None:
            cp = ctypes.c_char_p
            load_slice.argtypes = [ctypes.c_void_p, cp, cp] + [ctypes.c_uint32] * 8 + [cp, ctypes.c_size_t]
            load_slice.restype = ctypes.c_int
        self._event_query_relaxed = getattr(self._lib, "utq_cuda_event_query_relaxed", None)
        if self._event_query_relaxed is not None:
            self._event_query_relaxed.argtypes = [ctypes.c_void_p]
            self._event_query_relaxed.restype = ctypes.c_int

    @property
    def has_disjoint_shared_scratch(self) -> bool:
        return bool(self._ctx and self._disjoint)

    def close(self) -> None:
        if not hasattr(self, "_lanes"):  # Partial initialization.
            return super().close()
        with self._dequant_ws_lock:
            self._shared_ws_bf16 = None
            self._lanes.clear()
            self._shared_handles.clear()
            super().close()

    def load_shared_proj(
        self, path: Any, prefix: str, bpw_x2: int, codebook_id: int, *, fp8: bool,
    ) -> tuple[int, tuple[int, int, int, int]]:
        return self.load_dense_proj_slice(path, prefix, rate_x2=bpw_x2, cb_id=codebook_id, shared=True, fp8=fp8)

    def load_dense_proj_slice(
        self, shard_path: Any, proj_prefix: str, *, rate_x2: int = 0, cb_id: int = 0xFFFFFFFF,
        row_lo: int = 0, row_len: int = 0, col_lo: int = 0, col_len: int = 0,
        shared: bool = False, fp8: bool = False,
    ) -> tuple[int, tuple[int, int, int, int]]:
        import torch

        with self._dequant_ws_lock:
            if shared and not self.has_disjoint_shared_scratch:
                raise RuntimeError("Shared UTQ projections require disjoint scratch lanes")
            if is_cuda_stream_capturing(torch):
                raise RuntimeError("UTQ projections must be loaded before capture")
            return load_dense_proj_slice_lane_call(
                self, shard_path, proj_prefix, rate_x2, cb_id, row_lo, row_len, col_lo, col_len, shared, fp8,
            )

    def dense_lane(self, handles: list[int]) -> _DenseLane:
        with self._dequant_ws_lock:
            shared = handles[0] in self._shared_handles
            if any((h in self._shared_handles) != shared for h in handles[1:]):
                raise ValueError("Cannot fuse main and shared UTQ projections")
            lane = "shared" if shared else "main"
            if lane not in self._lanes:
                self._lanes[lane] = _DenseLane(self, lane)
            return self._lanes[lane]

    def ensure_dequant_workspace(self, min_elems: int = 0, *, lane: str = "main") -> Any:
        import torch

        if lane not in ("main", "shared"):
            raise ValueError(f"Unknown UTQ scratch lane {lane!r}")
        attr = "_shared_ws_bf16" if lane == "shared" else "_dequant_ws_bf16"
        with self.dequant_ws_lock:
            ws = getattr(self, attr, None)
            if ws is None or ws.numel() < min_elems:
                view = getattr(self, "_lanes", {}).get(lane)
                if is_cuda_stream_capturing(torch) or (view is not None and view.graph_captured):
                    raise RuntimeError("Cannot grow UTQ strip workspace during or after capture")
                if view is not None and view.pending_recorded:
                    view.pending.synchronize()
                elems = max(_workspace_mib(torch.cuda, self.device_id) << 19, int(min_elems))
                ws = torch.empty((elems,), dtype=torch.bfloat16, device=torch.device("cuda", self.device_id))
                setattr(self, attr, ws)
            return ws

    def get_dequant_workspace(self, min_elems: int = 0, *, lane: str = "main") -> Any:
        return self.ensure_dequant_workspace(min_elems, lane=lane)
