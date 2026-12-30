# SPDX-License-Identifier: Apache-2.0
"""Single-owner CUDA runtime handle and `torch.library` op registration for UTQ plugins.

Top-level imports stay strictly stdlib + `utq._core.*` + `utq._native`; `torch` is imported
lazily inside functions so `import utq._core` stays zero-dependency.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import pathlib
import threading
from typing import Any, Callable, Mapping

from .._native import locate_cuda_runtime
from .cuda_binders import (
    _pad_bf16_2d, assert_cuda_device_match, bind_tied_lm_head, build_fused_dense_plan,
    code_to_dtype, default_moe_prefill_mode, default_moe_prefill_threshold, default_prefill_threshold,
    dtype_to_code, materialize_embedding_requested, resolve_cuda_device_id, swap_hf_moe_modules,
    verify_shard_metadata,
)
from .cuda_dequant import utq_dequant_trellis_to_bf16
from .cuda_fp8 import (
    dense_linear_dev_call, dispatch_dense_fused_prefill, effective_moe_prefill_mode,
    is_cuda_stream_capturing, load_dense_proj_fp8_via_slices, warm_decode_scratch_call,
)
from .env import env_int


def locate_cuda_runtime_compat(
    device_id: int = 0,
    arch: str | None = None,
    runtime_lib: str | pathlib.Path | None = None,
    auto_build: bool = True,
) -> pathlib.Path:
    """Locate or auto-build `libutq_cuda_runtime.so` via `utq._native.locate_cuda_runtime`."""
    return locate_cuda_runtime(auto_build=auto_build, device_id=device_id, arch=arch, runtime_lib=runtime_lib)


ensure_libutq_cuda_runtime = locate_cuda_runtime_compat


def _load_runtime_cdll(so_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    vp, ci, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    u64, sz, cp, f32 = ctypes.c_uint64, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_float
    u32p, cip = ctypes.POINTER(u32), ctypes.POINTER(ci)
    specs = (
        (True, "utq_cuda_init", [ci, cp, sz], vp),
        (True, "utq_cuda_destroy", [vp], None),
        (True, "utq_cuda_vram_bytes", [vp], u64),
        (True, "utq_cuda_load_dense_proj", [vp, cp, cp, u32, u32, cp, sz], ci),
        (True, "utq_cuda_dense_dims", [vp, ci, u32p, u32p, u32p, u32p], ci),
        (True, "utq_cuda_dense_forward_dev_bf16", [vp, vp, ci, vp, u32, u32, vp], ci),
        (True, "utq_cuda_dense_forward_dev_f32", [vp, vp, ci, vp, u32, u32, vp], ci),
        (True, "utq_cuda_load_moe_shard", [vp, u32, cp, u32, u32, cp, sz], ci),
        (True, "utq_cuda_layer_dims", [vp, u32, u32p, u32p, u32p], ci),
        (True, "utq_cuda_moe_forward_dev_bf16", [vp, vp, u32, vp, vp, vp, u32, u32, u32, u32, f32, f32, vp], ci),
        (False, "utq_cuda_dense_same_su", [vp, ci, ci], ci),
        (False, "utq_cuda_prep_dense_bf16", [vp, vp, ci, vp, u32, u32, vp], ci),
        (False, "utq_cuda_dequant_dense_bf16", [vp, vp, ci, u32, u32, u32, vp], ci),
        (False, "utq_cuda_dequant_trellis_to_bf16", [vp, vp, vp, vp, vp, u32, u32, u32, u32, u32, u32, vp], ci),
        (False, "utq_cuda_dense_multi_decode_dev_bf16", [vp, vp, cip, u32p, u32p, u32, vp, u32, u32, u32, vp], ci),
        (False, "utq_cuda_embed_lookup_bf16", [vp, vp, ci, vp, u32, u32, u32, u32, vp], ci),
        (False, "utq_cuda_load_moe_shard_tp", [vp, u32, cp, u32, u32, u32, u32, cp, sz], ci),
        (False, "utq_cuda_moe_forward_dev_bf16_io", [vp, vp, u32, vp, vp, vp, u32, u32, u32, u32, f32, f32, u32, vp], ci),
        (False, "utq_cuda_warm_decode_scratch", [vp, u32, u32, u32, u32], ci),
        (False, "utq_cuda_load_dense_bundle_slices", [vp, cp, vp, u32, cip, cp, sz], ci),
        (False, "utq_cuda_dense_linear_dev", [vp, vp, ci, vp, u32, vp, u32, u32, u32, u32, u32, u32, u32], ci),
    )
    for required, name, argtypes, restype in specs:
        if required or hasattr(lib, name):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
    return lib


class UtqCudaRuntime:
    """Thin `ctypes` handle over `libutq_cuda_runtime.so` for zero-copy PyTorch CUDA execution.

    Owns a single-device native runtime context, manages the bounded BF16 strip-dequantization
    workspace (`UTQ_CUDA_DEQUANT_WORKSPACE_MIB`, default `64 MiB`, clamped `[8, 256]`) under a re-entrant
    lock, and assumes single-stream host-enqueue semantics per runtime instance.
    """

    def __init__(self, device_id: int = 0, so_path: str | pathlib.Path | None = None, auto_build: bool = True) -> None:
        self.device_id = int(device_id)
        self.so_path = locate_cuda_runtime_compat(
            device_id=self.device_id, runtime_lib=so_path, auto_build=auto_build
        )
        self._lib = _load_runtime_cdll(self.so_path)
        err = ctypes.create_string_buffer(512)
        self._ctx = self._lib.utq_cuda_init(self.device_id, err, ctypes.sizeof(err))
        if not self._ctx:
            msg = err.value.decode("utf-8", "replace")
            raise RuntimeError(f"utq_cuda_init(device={self.device_id}) failed: {msg}")
        roofline_syms = ("utq_cuda_dense_same_su", "utq_cuda_prep_dense_bf16", "utq_cuda_dequant_dense_bf16", "utq_cuda_dense_multi_decode_dev_bf16")
        self._has_roofline_dense = all(hasattr(self._lib, s) for s in roofline_syms)
        self._has_embed_lookup = hasattr(self._lib, "utq_cuda_embed_lookup_bf16")
        self._has_moe_tp = hasattr(self._lib, "utq_cuda_load_moe_shard_tp")
        self._has_moe_bf16_io = hasattr(self._lib, "utq_cuda_moe_forward_dev_bf16_io")
        self._has_dense_linear_fp8 = all(hasattr(self._lib, s) for s in ("utq_cuda_load_dense_bundle_slices", "utq_cuda_dense_linear_dev"))
        self._has_warm_decode_scratch = hasattr(self._lib, "utq_cuda_warm_decode_scratch")
        self._fp8_dense_handles: set[int] = set()
        self._dense_fp8_blocked_streams: set[int] = set()
        self._fp8_moe_warmed = False
        self._dequant_ws_lock = threading.RLock()
        self._dequant_ws_bf16: Any = None
        self._c_int_arr_types: dict[int, Any] = {n: ctypes.c_int * n for n in (1, 2, 3, 4)}
        self._c_u32_arr_types: dict[int, Any] = {n: ctypes.c_uint32 * n for n in (1, 2, 3, 4)}

    def close(self) -> None:
        """Release the cached dequant workspace and destroy the native CUDA runtime context."""
        ws_lock = getattr(self, "_dequant_ws_lock", None)
        with ws_lock if ws_lock is not None else contextlib.nullcontext():
            self._dequant_ws_bf16 = None
        if getattr(self, "_ctx", None):
            self._lib.utq_cuda_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()

    @property
    def has_roofline_dense_api(self) -> bool: return bool(getattr(self, "_has_roofline_dense", False))
    @property
    def has_dense_linear_fp8_api(self) -> bool: return bool(getattr(self, "_has_dense_linear_fp8", False))
    @property
    def has_warm_decode_scratch_api(self) -> bool: return bool(getattr(self, "_has_warm_decode_scratch", False))
    @property
    def has_embed_lookup_api(self) -> bool: return bool(getattr(self, "_has_embed_lookup", False))
    @property
    def has_moe_tp_api(self) -> bool: return bool(getattr(self, "_has_moe_tp", False))
    @property
    def has_moe_bf16_io_api(self) -> bool: return bool(getattr(self, "_has_moe_bf16_io", False))
    @property
    def dequant_ws_lock(self) -> threading.RLock: return self._dequant_ws_lock
    @property
    def vram_bytes(self) -> int: return int(self._lib.utq_cuda_vram_bytes(self._ctx)) if self._ctx else 0
    def has_dense_fp8_ready(self, handles: Any) -> bool:
        return self.has_dense_linear_fp8_api and all(int(h) in self._fp8_dense_handles for h in handles)
    def load_dense_proj_fp8(self, shard_path: str | pathlib.Path, proj_prefix: str) -> tuple[int, tuple[int, int, int, int]]:
        return load_dense_proj_fp8_via_slices(self, shard_path, proj_prefix)
    def dense_linear_dev(self, stream_ptr: int, proj_handle: int, d_x_bf16: int, x_ld: int, d_y: int, y_ld: int, y_col: int, y_is_f32: int, m: int, orig_k: int, orig_n: int, prefill_mode: int) -> None:
        dense_linear_dev_call(self, stream_ptr, proj_handle, d_x_bf16, x_ld, d_y, y_ld, y_col, y_is_f32, m, orig_k, orig_n, prefill_mode)
    def warm_decode_scratch(self, max_tokens: int, topk: int, pad_h: int, pad_i: int) -> None:
        warm_decode_scratch_call(self, max_tokens, topk, pad_h, pad_i)

    def ensure_dequant_workspace(self, min_elems: int = 0) -> Any:
        import torch

        with self._dequant_ws_lock:
            if self._dequant_ws_bf16 is not None and int(self._dequant_ws_bf16.numel()) >= int(min_elems):
                return self._dequant_ws_bf16
            ws_mib = env_int(
                "UTQ_CUDA_DEQUANT_WORKSPACE_MIB", default=64, min_value=8, max_value=256, strict=False
            ) or 64
            elems = max(int(ws_mib) * 524288, int(min_elems))
            self._dequant_ws_bf16 = torch.empty(
                (elems,), dtype=torch.bfloat16, device=torch.device("cuda", self.device_id)
            )
            return self._dequant_ws_bf16

    def get_dequant_workspace(self, min_elems: int = 0) -> Any:
        with self._dequant_ws_lock:
            ws = self._dequant_ws_bf16
            if ws is not None and int(ws.numel()) >= int(min_elems):
                return ws
            return self.ensure_dequant_workspace(min_elems=min_elems)

    @staticmethod
    def _chk(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{op} failed rc={rc}")

    def load_dense_proj(self, shard_path: str | pathlib.Path, proj_prefix: str, rate_x2: int = 0, cb_id: int = 0xFFFFFFFF) -> tuple[int, tuple[int, int, int, int]]:
        err = ctypes.create_string_buffer(512)
        h = int(self._lib.utq_cuda_load_dense_proj(
            self._ctx, os.fsencode(str(shard_path)), proj_prefix.encode("utf-8"),
            int(rate_x2), int(cb_id), err, ctypes.sizeof(err),
        ))
        if h < 0:
            msg = err.value.decode("utf-8", "replace")
            raise RuntimeError(f"utq_cuda_load_dense_proj({shard_path}, {proj_prefix!r}) failed rc={h}: {msg}")
        n, k, on, ok = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = int(self._lib.utq_cuda_dense_dims(
            self._ctx, h, ctypes.byref(n), ctypes.byref(k), ctypes.byref(on), ctypes.byref(ok)
        ))
        self._chk(rc, f"utq_cuda_dense_dims(handle={h})")
        return h, (int(n.value), int(k.value), int(on.value), int(ok.value))

    def dense_forward_dev_bf16(self, stream_ptr: int, proj_handle: int, d_x_bf16: int, n_tokens: int, is_prefill: int, d_y_f32: int) -> None:
        rc = int(self._lib.utq_cuda_dense_forward_dev_bf16(
            self._ctx, stream_ptr, int(proj_handle), d_x_bf16, int(n_tokens), int(is_prefill), d_y_f32
        ))
        self._chk(rc, f"utq_cuda_dense_forward_dev_bf16(handle={proj_handle})")

    def dense_forward_dev_f32(self, stream_ptr: int, proj_handle: int, d_x_f32: int, n_tokens: int, is_prefill: int, d_y_f32: int) -> None:
        rc = int(self._lib.utq_cuda_dense_forward_dev_f32(
            self._ctx, stream_ptr, int(proj_handle), d_x_f32, int(n_tokens), int(is_prefill), d_y_f32
        ))
        self._chk(rc, f"utq_cuda_dense_forward_dev_f32(handle={proj_handle})")

    def dense_same_su(self, handle_a: int, handle_b: int) -> bool:
        if not self._has_roofline_dense:
            return False
        rc = int(self._lib.utq_cuda_dense_same_su(self._ctx, int(handle_a), int(handle_b)))
        if rc < 0:
            raise RuntimeError(f"utq_cuda_dense_same_su({handle_a}, {handle_b}) failed rc={rc}")
        return rc == 1

    def prep_dense_bf16(self, stream_ptr: int, proj_handle: int, d_x_bf16: int, orig_k: int, n_tokens: int, d_x_rot_bf16: int) -> None:
        rc = int(self._lib.utq_cuda_prep_dense_bf16(
            self._ctx, stream_ptr, int(proj_handle), d_x_bf16, int(orig_k), int(n_tokens), d_x_rot_bf16
        ))
        self._chk(rc, f"utq_cuda_prep_dense_bf16(handle={proj_handle})")

    def dequant_dense_bf16(self, stream_ptr: int, proj_handle: int, row_start: int, row_count: int, apply_srow: int, d_w_bf16: int) -> None:
        rc = int(self._lib.utq_cuda_dequant_dense_bf16(
            self._ctx, stream_ptr, int(proj_handle), int(row_start), int(row_count), int(apply_srow), d_w_bf16
        ))
        self._chk(rc, f"utq_cuda_dequant_dense_bf16(handle={proj_handle})")

    def dense_multi_decode_dev_bf16(
        self, stream_ptr: int, proj_handles: Any, col_offsets: Any, orig_ns: Any,
        d_x_bf16: int, orig_k: int, n_tokens: int, out_stride: int, d_y_bf16: int,
    ) -> None:
        n = len(proj_handles)
        if n == 0:
            return
        i_ty = self._c_int_arr_types.get(n) or (ctypes.c_int * n)
        u_ty = self._c_u32_arr_types.get(n) or (ctypes.c_uint32 * n)
        rc = int(self._lib.utq_cuda_dense_multi_decode_dev_bf16(
            self._ctx, stream_ptr, i_ty(*[int(v) for v in proj_handles]),
            u_ty(*[int(v) for v in col_offsets]), u_ty(*[int(v) for v in orig_ns]),
            n, d_x_bf16, int(orig_k), int(n_tokens), int(out_stride), d_y_bf16,
        ))
        self._chk(rc, f"utq_cuda_dense_multi_decode_dev_bf16(handles={list(proj_handles)})")

    def embed_lookup_bf16(
        self, stream_ptr: int, proj_handle: int, d_ids: int, id_is_i64: int,
        n_tokens: int, orig_v: int, orig_k: int, d_out_bf16: int,
    ) -> None:
        rc = int(self._lib.utq_cuda_embed_lookup_bf16(
            self._ctx, stream_ptr, int(proj_handle), d_ids, 1 if id_is_i64 else 0,
            int(n_tokens), int(orig_v), int(orig_k), d_out_bf16,
        ))
        self._chk(rc, f"utq_cuda_embed_lookup_bf16(handle={proj_handle})")

    def _query_moe_layer_dims(self, layer_idx: int) -> tuple[int, int, int]:
        e_out, h_out, i_out = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = int(self._lib.utq_cuda_layer_dims(
            self._ctx, int(layer_idx), ctypes.byref(e_out), ctypes.byref(h_out), ctypes.byref(i_out)
        ))
        self._chk(rc, f"utq_cuda_layer_dims(layer={layer_idx})")
        return int(e_out.value), int(h_out.value), int(i_out.value)

    def load_moe_shard(
        self, layer_idx: int, shard_path: str | pathlib.Path, rate_x2: int = 0, cb_id: int = 0xFFFFFFFF
    ) -> tuple[int, int, int]:
        err = ctypes.create_string_buffer(512)
        rc = int(self._lib.utq_cuda_load_moe_shard(self._ctx, int(layer_idx), os.fsencode(str(shard_path)), int(rate_x2), int(cb_id), err, ctypes.sizeof(err)))
        if rc != 0:
            msg = err.value.decode("utf-8", "replace")
            raise RuntimeError(f"utq_cuda_load_moe_shard(layer={layer_idx}, shard={shard_path}) failed rc={rc}: {msg}")
        return self._query_moe_layer_dims(layer_idx)

    def load_moe_shard_tp(
        self, layer_idx: int, shard_path: str | pathlib.Path, *,
        tp_rank: int = 0, tp_world: int = 1, rate_x2: int = 0, cb_id: int = 0xFFFFFFFF,
    ) -> tuple[int, int, int]:
        rank, world = int(tp_rank), int(tp_world)
        if world <= 0 or rank < 0 or rank >= world:
            raise ValueError(f"Invalid MoE TP rank/world: tp_rank={rank}, tp_world={world}")
        if world == 1 and rank == 0:
            return self.load_moe_shard(layer_idx, shard_path, rate_x2=rate_x2, cb_id=cb_id)
        if not self.has_moe_tp_api:
            raise RuntimeError("libutq_cuda_runtime.so does not export utq_cuda_load_moe_shard_tp; rebuild to enable TP > 1 MoE slicing.")
        err = ctypes.create_string_buffer(512)
        rc = int(self._lib.utq_cuda_load_moe_shard_tp(
            self._ctx, int(layer_idx), os.fsencode(str(shard_path)),
            rank, world, int(rate_x2), int(cb_id), err, ctypes.sizeof(err),
        ))
        if rc != 0:
            msg = err.value.decode("utf-8", "replace")
            raise RuntimeError(f"utq_cuda_load_moe_shard_tp(layer={layer_idx}, shard={shard_path}, tp={rank}/{world}) failed rc={rc}: {msg}")
        return self._query_moe_layer_dims(layer_idx)

    def moe_forward_dev_bf16(
        self, stream_ptr: int, layer_idx: int, d_x_bf16: int, d_expert_ids: int, d_weights: int,
        n_tokens: int, topk: int, is_prefill: int, act_mode: int,
        swiglu_limit: float, linear_beta: float, d_y_f32: int,
    ) -> None:
        rc = int(self._lib.utq_cuda_moe_forward_dev_bf16(
            self._ctx, stream_ptr, int(layer_idx), d_x_bf16, d_expert_ids, d_weights,
            int(n_tokens), int(topk), int(is_prefill), int(act_mode), float(swiglu_limit), float(linear_beta), d_y_f32,
        ))
        self._chk(rc, f"utq_cuda_moe_forward_dev_bf16(layer={layer_idx})")

    def moe_forward_dev_bf16_io(
        self, stream_ptr: int, layer_idx: int, d_x_bf16: int, d_expert_ids: int, d_weights: int,
        n_tokens: int, topk: int, is_prefill: int, act_mode: int,
        swiglu_limit: float, linear_beta: float, orig_hidden: int, d_y_bf16: int,
    ) -> None:
        rc = int(self._lib.utq_cuda_moe_forward_dev_bf16_io(
            self._ctx, stream_ptr, int(layer_idx), d_x_bf16, d_expert_ids, d_weights,
            int(n_tokens), int(topk), int(is_prefill), int(act_mode),
            float(swiglu_limit), float(linear_beta), int(orig_hidden), d_y_bf16,
        ))
        self._chk(rc, f"utq_cuda_moe_forward_dev_bf16_io(layer={layer_idx})")


def _dense_strip_rows(elems: int, k: int, n: int) -> int:
    """Mirror CUDA dense_strip_rows, balancing GEMMs without adding launches."""
    cap = (elems // k) & ~31
    if cap == 0 or n <= cap:
        return cap
    strips = (n + cap - 1) // cap
    rows = (n + strips - 1) // strips
    aligned = (rows + 127) & ~127
    return aligned if aligned <= cap else (rows + 31) & ~31


def run_dense_roofline_bf16(
    rt: Any, stream_ptr: int, x_2d: Any, proj_handles: Any, col_offsets: Any,
    orig_outs: Any, su_group_ids: Any, padded_in: int, expected_out: int, prefill_threshold: int,
) -> Any:
    """Execute BF16 roofline fused Split-K decode (`M < thr`) or strip-tiled dequant + `torch.mm` prefill."""
    import torch

    m, orig_k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous() and (int(x_2d.data_ptr()) & 7) == 0:
        x_bf16 = x_2d
    else:
        x_bf16 = x_2d.to(dtype=torch.bfloat16).contiguous()
        if (int(x_bf16.data_ptr()) & 7) != 0:
            x_bf16 = x_bf16.clone()
    y_bf16 = torch.empty((m, expected_out), dtype=torch.bfloat16, device=x_2d.device)
    total_written = int(col_offsets[-1]) + int(orig_outs[-1])
    if total_written < expected_out:
        y_bf16[:, total_written:].zero_()
    if m < prefill_threshold:
        rt.dense_multi_decode_dev_bf16(
            stream_ptr, proj_handles, col_offsets, orig_outs,
            int(x_bf16.data_ptr()), orig_k, m, expected_out, int(y_bf16.data_ptr()),
        )
    else:
        x_rot = torch.empty((m, padded_in), dtype=torch.bfloat16, device=x_2d.device)
        ws_lock = getattr(rt, "dequant_ws_lock", None)
        with ws_lock if ws_lock is not None else contextlib.nullcontext():
            ws = rt.get_dequant_workspace(min_elems=32 * padded_in)
            ws_elems = int(ws.numel())
            last_su_gid = -1
            for h, col_off, orig_n, su_gid in zip(proj_handles, col_offsets, orig_outs, su_group_ids):
                hi, c_base, n_tot, gid = int(h), int(col_off), int(orig_n), int(su_gid)
                if gid != last_su_gid:
                    rt.prep_dense_bf16(stream_ptr, hi, int(x_bf16.data_ptr()), orig_k, m, int(x_rot.data_ptr()))
                    last_su_gid = gid
                strip_rows = _dense_strip_rows(ws_elems, padded_in, n_tot)
                for row0 in range(0, n_tot, strip_rows):
                    cur_rows = min(strip_rows, n_tot - row0)
                    rt.dequant_dense_bf16(stream_ptr, hi, row0, cur_rows, 1, int(ws.data_ptr()))
                    w_strip = ws[: cur_rows * padded_in].view(cur_rows, padded_in)
                    c0, c1 = c_base + row0, c_base + row0 + cur_rows
                    if (c0 & 7) == 0 and (expected_out & 7) == 0 and (cur_rows & 7) == 0:
                        torch.mm(x_rot, w_strip.t(), out=y_bf16[:, c0:c1])
                    else:
                        y_bf16[:, c0:c1].copy_(torch.mm(x_rot, w_strip.t()))
    return y_bf16 if x_2d.dtype == torch.bfloat16 else y_bf16.to(dtype=x_2d.dtype)


def make_cuda_op_impls(
    get_runtime: Callable[[int], Any], *, force_moe_decode_under_capture: bool = False,
    op_label: str = "UTQ", clamp_prefill_mode: bool = True, strict_hidden_check: bool = False,
    dense_prefill_mode_fn: Callable[[], int] | None = None,
) -> dict[str, Callable[..., Any]]:
    """Build isolated per-plugin CUDA op + FakeTensor closures looking up `get_runtime` dynamically."""

    def dense_forward_cuda(
        x_2d: Any, device_id: int, proj_handle: int, padded_in: int,
        padded_out: int, orig_out: int, prefill_threshold: int,
    ) -> Any:
        import torch

        assert_cuda_device_match(x_2d, device_id, op_label=op_label)
        m = int(x_2d.shape[0])
        if m == 0:
            return torch.empty((0, orig_out), dtype=x_2d.dtype, device=x_2d.device)
        x_bf16 = _pad_bf16_2d(x_2d, padded_in)
        y_f32 = torch.empty((m, padded_out), dtype=torch.float32, device=x_2d.device)
        stream_ptr = int(torch.cuda.current_stream(x_2d.device).cuda_stream)
        is_prefill = 1 if m >= prefill_threshold else 0
        get_runtime(device_id).dense_forward_dev_bf16(
            stream_ptr, proj_handle, int(x_bf16.data_ptr()), m, is_prefill, int(y_f32.data_ptr())
        )
        y_out = y_f32[:, :orig_out] if orig_out < padded_out else y_f32
        return y_out if y_out.dtype == x_2d.dtype else y_out.to(dtype=x_2d.dtype)

    def dense_forward_fake(x_2d: Any, _d: int, _h: int, _pi: int, _po: int, orig_out: int, _pt: int) -> Any:
        import torch

        return torch.empty((x_2d.shape[0], orig_out), dtype=x_2d.dtype, device=x_2d.device)

    def dense_fused_cuda(
        x_2d: Any, device_id: int, proj_handles: list[int], col_offsets: list[int], padded_outs: list[int],
        orig_outs: list[int], su_group_ids: list[int], padded_in: int, expected_out: int,
        prefill_threshold: int, legacy_prefill_threshold: int,
    ) -> Any:
        import torch

        assert_cuda_device_match(x_2d, device_id, op_label=op_label)
        if int(x_2d.shape[0]) == 0:
            return torch.empty((0, expected_out), dtype=x_2d.dtype, device=x_2d.device)
        rt = get_runtime(device_id)
        if not rt.has_roofline_dense_api:
            parts = [
                dense_forward_cuda(x_2d, device_id, int(h), padded_in, int(pn), int(on), legacy_prefill_threshold)
                for h, pn, on in zip(proj_handles, padded_outs, orig_outs)
            ]
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            if int(out.shape[-1]) < expected_out:
                import torch.nn.functional as F

                out = F.pad(out, (0, expected_out - int(out.shape[-1])))
            return out
        st_ptr = int(torch.cuda.current_stream(x_2d.device).cuda_stream)
        y_fp8 = dispatch_dense_fused_prefill(rt, st_ptr, x_2d, proj_handles, col_offsets, orig_outs, padded_in, expected_out, prefill_threshold, dense_prefill_mode_fn=dense_prefill_mode_fn)
        return y_fp8 if y_fp8 is not None else run_dense_roofline_bf16(rt, st_ptr, x_2d, proj_handles, col_offsets, orig_outs, su_group_ids, padded_in, expected_out, prefill_threshold)

    def dense_fused_fake(
        x_2d: Any, _d: int, _h: list[int], _co: list[int], _po: list[int], _oo: list[int],
        _sg: list[int], _pi: int, expected_out: int, _pt: int, _lpt: int,
    ) -> Any:
        import torch

        return torch.empty((x_2d.shape[0], expected_out), dtype=x_2d.dtype, device=x_2d.device)

    def embed_lookup_cuda(
        input_ids: Any, device_id: int, proj_handle: int, orig_v: int, orig_d: int, out_dtype_code: int
    ) -> Any:
        import torch

        assert_cuda_device_match(input_ids, device_id, op_label=op_label)
        out_dt = code_to_dtype(int(out_dtype_code))
        orig_shape, flat = tuple(input_ids.shape), input_ids.reshape(-1)
        n = int(flat.numel())
        if n == 0:
            return torch.empty((*orig_shape, orig_d), dtype=out_dt, device=input_ids.device)
        if flat.dtype not in (torch.int32, torch.int64):
            flat = flat.to(dtype=torch.int64)
        flat = flat if flat.is_contiguous() else flat.contiguous()
        out_bf16 = torch.empty((n, orig_d), dtype=torch.bfloat16, device=input_ids.device)
        get_runtime(device_id).embed_lookup_bf16(
            int(torch.cuda.current_stream(input_ids.device).cuda_stream), int(proj_handle),
            int(flat.data_ptr()), 1 if flat.dtype == torch.int64 else 0,
            n, int(orig_v), int(orig_d), int(out_bf16.data_ptr()),
        )
        out = out_bf16 if out_dt == torch.bfloat16 else out_bf16.to(dtype=out_dt)
        return out.reshape(*orig_shape, orig_d)

    def embed_lookup_fake(input_ids: Any, _d: int, _h: int, _ov: int, orig_d: int, out_dtype_code: int) -> Any:
        import torch

        out_dt = code_to_dtype(int(out_dtype_code))
        return torch.empty((*input_ids.shape, orig_d), dtype=out_dt, device=input_ids.device)

    def moe_forward_cuda(
        x_2d: Any, topk_ids: Any, topk_weights: Any, device_id: int, layer_idx: int, num_experts: int,
        padded_hidden: int, orig_hidden: int, act_mode: int, swiglu_limit: float, linear_beta: float,
        prefill_threshold: int, prefill_mode: int,
    ) -> Any:
        import torch

        for t in (x_2d, topk_ids, topk_weights):
            assert_cuda_device_match(t, device_id, op_label=op_label)
        m = int(x_2d.shape[0])
        if m == 0:
            return torch.empty((0, orig_hidden), dtype=x_2d.dtype, device=x_2d.device)
        if strict_hidden_check:
            if int(x_2d.shape[1]) != orig_hidden:
                raise ValueError(f"{op_label} MoE expected hidden_dim={orig_hidden}, got {int(x_2d.shape[1])}")
            if int(num_experts) <= 0:
                raise ValueError(f"{op_label} MoE requires num_experts >= 1, got {num_experts}")
            idx2d, wt2d = topk_ids.reshape(m, -1), topk_weights.reshape(m, -1)
        else:
            idx2d, wt2d = topk_ids, topk_weights
        eids_raw = (
            idx2d
            if (idx2d.dtype == torch.int32 and idx2d.is_contiguous())
            else idx2d.to(dtype=torch.int32).contiguous()
        )
        wts_raw = (
            wt2d
            if (wt2d.dtype == torch.float32 and wt2d.is_contiguous())
            else wt2d.to(dtype=torch.float32).contiguous()
        )
        topk = int(eids_raw.shape[1])
        if int(eids_raw.shape[0]) != m or tuple(eids_raw.shape) != tuple(wts_raw.shape) or topk <= 0:
            raise ValueError(
                f"{op_label} MoE routing shape mismatch: tokens={m}, "
                f"topk_ids={tuple(eids_raw.shape)}, topk_weights={tuple(wts_raw.shape)}"
            )
        x_bf16 = _pad_bf16_2d(x_2d, padded_hidden)
        raw_cap = is_cuda_stream_capturing(torch) if (force_moe_decode_under_capture or int(prefill_mode) == 4) else False
        rt = get_runtime(device_id)
        eff_pre_mode = effective_moe_prefill_mode(prefill_mode, clamp_prefill_mode=clamp_prefill_mode, rt=rt, is_capturing=raw_cap)
        is_prefill = 0 if ((force_moe_decode_under_capture and raw_cap) or m < int(prefill_threshold)) else eff_pre_mode
        st_ptr = int(torch.cuda.current_stream(x_2d.device).cuda_stream)
        if getattr(rt, "has_moe_bf16_io_api", False) and x_2d.dtype == torch.bfloat16:
            y_bf16 = torch.empty((m, orig_hidden), dtype=torch.bfloat16, device=x_2d.device)
            rt.moe_forward_dev_bf16_io(
                st_ptr, int(layer_idx), int(x_bf16.data_ptr()), int(eids_raw.data_ptr()), int(wts_raw.data_ptr()),
                m, topk, is_prefill, int(act_mode), float(swiglu_limit), float(linear_beta),
                int(orig_hidden), int(y_bf16.data_ptr()),
            )
            return y_bf16
        valid = (eids_raw >= 0) & (eids_raw < int(num_experts))
        eids_u32 = torch.where(valid, eids_raw, torch.zeros_like(eids_raw))
        wts_f32 = torch.where(valid, wts_raw, torch.zeros_like(wts_raw))
        y_f32 = torch.empty((m, padded_hidden), dtype=torch.float32, device=x_2d.device)
        rt.moe_forward_dev_bf16(
            st_ptr, int(layer_idx), int(x_bf16.data_ptr()), int(eids_u32.data_ptr()), int(wts_f32.data_ptr()),
            m, topk, is_prefill, int(act_mode), float(swiglu_limit), float(linear_beta), int(y_f32.data_ptr()),
        )
        y_out = y_f32[:, :orig_hidden] if orig_hidden < padded_hidden else y_f32
        return y_out if y_out.dtype == x_2d.dtype else y_out.to(dtype=x_2d.dtype)

    def moe_forward_fake(
        x_2d: Any, _i: Any, _w: Any, _d: int, _l: int, _ne: int, _ph: int,
        orig_hidden: int, _am: int, _sl: float, _lb: float, _pt: int, _pm: int,
    ) -> Any:
        import torch

        return torch.empty((x_2d.shape[0], orig_hidden), dtype=x_2d.dtype, device=x_2d.device)

    return {
        "dense_forward_bf16": dense_forward_cuda, "dense_forward_bf16_fake": dense_forward_fake,
        "dense_fused_forward_bf16": dense_fused_cuda, "dense_fused_forward_bf16_fake": dense_fused_fake,
        "embed_lookup_bf16": embed_lookup_cuda, "embed_lookup_bf16_fake": embed_lookup_fake,
        "moe_forward_bf16": moe_forward_cuda, "moe_forward_bf16_fake": moe_forward_fake,
    }


_OP_SCHEMAS: tuple[tuple[str, str], ...] = (
    ("dense_forward_bf16", "dense_forward_bf16(Tensor x_2d, int device_id, int proj_handle, "
     "int padded_in, int padded_out, int orig_out, int prefill_threshold) -> Tensor"),
    ("dense_fused_forward_bf16", "dense_fused_forward_bf16(Tensor x_2d, int device_id, int[] proj_handles, "
     "int[] col_offsets, int[] padded_outs, int[] orig_outs, int[] su_group_ids, "
     "int padded_in, int expected_out, int prefill_threshold, int legacy_prefill_threshold) -> Tensor"),
    ("embed_lookup_bf16", "embed_lookup_bf16(Tensor input_ids, int device_id, int proj_handle, "
     "int orig_v, int orig_d, int out_dtype_code) -> Tensor"),
    ("moe_forward_bf16", "moe_forward_bf16(Tensor x_2d, Tensor topk_ids, Tensor topk_weights, int device_id, "
     "int layer_idx, int num_experts, int padded_hidden, int orig_hidden, int act_mode, "
     "float swiglu_limit, float linear_beta, int prefill_threshold, int prefill_mode) -> Tensor"),
)


def register_extra_torch_ops(lib: Any, namespace: str, specs: tuple[tuple[str, str, Callable[..., Any], Callable[..., Any]], ...]) -> Any:
    """Register additive ops on an existing `torch.library.Library` (single-owner op registration)."""
    import torch

    reg_fake = getattr(torch.library, "register_fake", None)
    for op_name, schema, cuda_fn, fake_fn in specs:
        lib.define(schema)
        lib.impl(op_name, cuda_fn, "CUDA")
        if callable(reg_fake):
            reg_fake(f"{namespace}::{op_name}", fake_fn, lib=lib)
        else:
            lib._register_fake(op_name, fake_fn)
    return lib


def register_utq_torch_ops(namespace: str, impls: Mapping[str, Callable[..., Any]]) -> Any:
    """Single owner of `torch.library.Library` & fake-tensor registration for any UTQ op namespace."""
    import torch

    lib = torch.library.Library(namespace, "DEF")
    specs = tuple((n, s, impls[n], impls[f"{n}_fake"]) for n, s in _OP_SCHEMAS)
    return register_extra_torch_ops(lib, namespace, specs)


__all__ = [
    "UtqCudaRuntime", "assert_cuda_device_match", "bind_tied_lm_head", "build_fused_dense_plan",
    "code_to_dtype", "default_moe_prefill_mode", "default_moe_prefill_threshold", "default_prefill_threshold",
    "dtype_to_code", "ensure_libutq_cuda_runtime", "locate_cuda_runtime_compat", "make_cuda_op_impls",
    "materialize_embedding_requested", "register_extra_torch_ops", "register_utq_torch_ops",
    "resolve_cuda_device_id", "run_dense_roofline_bf16", "swap_hf_moe_modules",
    "utq_dequant_trellis_to_bf16", "verify_shard_metadata",
]
