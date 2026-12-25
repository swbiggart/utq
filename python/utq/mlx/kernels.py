# SPDX-License-Identifier: Apache-2.0
"""MLX Metal kernel registration, LUT caches, GPU capability probes, and launch geometry heuristics."""
from __future__ import annotations

import ctypes
import functools
import inspect
import os
import platform
import re
import sys
import threading
from typing import Any

from .._cli_util import set_external_env_default
from .._core.env import env_str
from .._native_mlx import load_mlx_shader
from ..pack import CB_SPECS, build_signed_i8_lut
from ._state import _env_flag, _pkg

_KERNELS: dict[str, Any] = {}
_NAX_KERNELS: dict[str, Any] = {}
_LUT_F16_CACHE: dict[int, Any] = {}
_LUT_I8_CACHE: dict[int, Any] = {}
_LUT_F16_PACKED: Any = None
_DUMMY_F32_BUF: Any = None
_ULTRA_STRIDE_LOCK = threading.Lock()
_ULTRA_MAX_OPS_PER_BUFFER = "500"
_ULTRA_MAX_MB_PER_BUFFER = "512"
_ULTRA_DECODE_EVAL_STRIDE = 3
_ULTRA_DECODE_MAX_TOKENS = 16
_ULTRA_QWEN4_MODEL_REQUIRED_NAMES = frozenset(
    {"embed_tokens", "tile", "layers", "fa_idx", "ssm_idx", "_layer", "async_eval"}
)


def _get_kernels() -> dict[str, Any]:
    """Lazily compile/cache all MSL 3.2+ `mx.fast.metal_kernel` handles."""
    if not _KERNELS:
        mx, _ = _pkg()._require_mlx()
        hdr = load_mlx_shader("_UTQ_MLX_METAL_HEADER")
        _KERNELS["prep"] = mx.fast.metal_kernel(
            name="utq_mlx_prep_su_fwht",
            input_names=["x", "s_u", "params"],
            output_names=["x_rot"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_PREP_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["dec_c1_1"] = mx.fast.metal_kernel(
            name="utq_mlx_dec_c1_1",
            input_names=["x", "s_u", "w0", "sr0", "lut_f16", "params"],
            output_names=["y0"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_DEC_C1_1_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["dec_c1_2"] = mx.fast.metal_kernel(
            name="utq_mlx_dec_c1_2",
            input_names=["x", "s_u", "w0", "sr0", "w1", "sr1", "lut_f16", "params"],
            output_names=["y0", "y1"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_DEC_C1_2_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["dec_c1_3"] = mx.fast.metal_kernel(
            name="utq_mlx_dec_c1_3",
            input_names=["x", "s_u", "w0", "sr0", "w1", "sr1", "w2", "sr2", "lut_f16", "params"],
            output_names=["y0", "y1", "y2"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_DEC_C1_3_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["dec_batch"] = mx.fast.metal_kernel(
            name="utq_mlx_dec_batch",
            input_names=["words", "s_row", "x_rot", "lut_f16", "params"],
            output_names=["y"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_DEC_BATCH_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["red"] = mx.fast.metal_kernel(
            name="utq_mlx_sk_reduce",
            input_names=["partial", "s_row", "params"],
            output_names=["y"],
            source=load_mlx_shader("_UTQ_MLX_RED_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["dequant_q"] = mx.fast.metal_kernel(
            name="utq_mlx_dequant_q_tile",
            input_names=["words", "s_row", "lut_f16", "params"],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_DEQUANT_Q_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["embed"] = mx.fast.metal_kernel(
            name="utq_mlx_embed_lookup",
            input_names=["words", "s_row", "s_u", "token_ids", "lut_f16", "params"],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_EMBED_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["dequant"] = mx.fast.metal_kernel(
            name="utq_mlx_dequant",
            input_names=["words", "s_row", "s_u", "lut_f16", "params"],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_DEQUANT_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["moe_dec_gu_act"] = mx.fast.metal_kernel(
            name="utq_mlx_moe_dec_gu_act",
            input_names=["x", "expert_ids", "s_u", "wg", "srg", "wu", "sru", "bg", "bu", "lut_f16", "params"],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_MOE_DEC_GU_ACT_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["moe_dec_proj"] = mx.fast.metal_kernel(
            name="utq_mlx_moe_dec_proj",
            input_names=["x", "expert_ids", "s_u", "w", "sr", "bias", "lut_f16", "params"],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_MOE_DEC_PROJ_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["moe_act"] = mx.fast.metal_kernel(
            name="utq_mlx_moe_act",
            input_names=["gate", "up", "params"],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_MOE_ACT_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["moe_build_tiles"] = mx.fast.metal_kernel(
            name="utq_mlx_moe_build_tiles",
            input_names=["sorted_idx", "params"],
            output_names=["tiles", "tile_cnt"],
            source=load_mlx_shader("_UTQ_MLX_MOE_BUILD_TILES_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["moe_prep_norm"] = mx.fast.metal_kernel(
            name="utq_mlx_moe_prep_norm",
            input_names=["x", "s_u", "tok_order", "sorted_idx", "params"],
            output_names=["x_rot_f16", "x_scale"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_MOE_PREP_NORM_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["moe_pre_gu_act"] = mx.fast.metal_kernel(
            name="utq_mlx_moe_pre_gu_act",
            input_names=[
                "wg", "srg", "bg", "wu", "sru", "bu",
                "x_rot_f16", "x_scale", "tok_order", "tiles", "lut_f16", "params",
            ],
            output_names=["out"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_MOE_PRE_GU_ACT_SRC"),
            ensure_row_contiguous=True,
        )
        _KERNELS["moe_pre_proj"] = mx.fast.metal_kernel(
            name="utq_mlx_moe_pre_proj",
            input_names=["words", "s_row", "bias", "x_rot_f16", "x_scale", "tok_order", "tiles", "lut_f16", "params"],
            output_names=["y"],
            header=hdr,
            source=load_mlx_shader("_UTQ_MLX_MOE_PRE_PROJ_SRC"),
            ensure_row_contiguous=True,
        )
    return _KERNELS


def _get_nax_kernels() -> dict[str, Any]:
    """Lazily compile/cache Apple Silicon M5+ Metal 4 NAX `mx.fast.metal_kernel` handles."""
    if not _NAX_KERNELS:
        mx, _ = _pkg()._require_mlx()
        nax_hdr = load_mlx_shader("_UTQ_MLX_NAX_HEADER")
        _NAX_KERNELS["prep_i8"] = mx.fast.metal_kernel(
            name="utq_mlx_nax_prep_i8",
            input_names=["x", "s_u", "params"],
            output_names=["q_x", "s_x"],
            header=nax_hdr,
            source=load_mlx_shader("_UTQ_MLX_NAX_PREP_I8_SRC"),
            ensure_row_contiguous=True,
        )
        _NAX_KERNELS["w8a16_sk"] = mx.fast.metal_kernel(
            name="utq_mlx_nax_w8a16_sk",
            input_names=["words", "s_row", "x_rot", "lut_i8", "params"],
            output_names=["y"],
            header=nax_hdr,
            source=load_mlx_shader("_UTQ_MLX_NAX_W8A16_SK_SRC"),
            ensure_row_contiguous=True,
        )
        _NAX_KERNELS["fused_i8"] = mx.fast.metal_kernel(
            name="utq_mlx_nax_fused_i8",
            input_names=["words", "s_row", "q_x", "s_x", "lut_i8", "params"],
            output_names=["y"],
            header=nax_hdr,
            source=load_mlx_shader("_UTQ_MLX_NAX_FUSED_I8_SRC"),
            ensure_row_contiguous=True,
        )
        _NAX_KERNELS["dequant_i8"] = mx.fast.metal_kernel(
            name="utq_mlx_nax_dequant_i8",
            input_names=["words", "lut_i8", "params"],
            output_names=["out"],
            header=nax_hdr,
            source=load_mlx_shader("_UTQ_MLX_NAX_DEQUANT_I8_SRC"),
            ensure_row_contiguous=True,
        )
        _NAX_KERNELS["nax_b128"] = mx.fast.metal_kernel(
            name="utq_mlx_nax_b128_gemm",
            input_names=["q_x", "s_x", "w_i8", "s_row", "params"],
            output_names=["y"],
            header=nax_hdr,
            source=load_mlx_shader("_UTQ_MLX_NAX_B128_GEMM_SRC"),
            ensure_row_contiguous=True,
        )
    return _NAX_KERNELS


def _get_dummy_f32() -> Any:
    """Return a cached 1-element float32 placeholder buffer for disabled optional bias inputs."""
    global _DUMMY_F32_BUF
    if _DUMMY_F32_BUF is None:
        mx, _ = _pkg()._require_mlx()
        arr = mx.zeros((1,), dtype=mx.float32)
        mx.eval(arr)
        _DUMMY_F32_BUF = arr
    return _DUMMY_F32_BUF


def _get_lut_f16(cb_id: int) -> Any:
    """Return cached canonical `utq.v1` signed FP16 LUT (`m_i8 * 2^-7`, bit-exact in binary16)."""
    cid = int(cb_id)
    if cid not in CB_SPECS:
        raise ValueError(f"Unsupported codebook_id={cb_id} (expected 0, 1, or 2)")
    if cid not in _LUT_F16_CACHE:
        mx, _ = _pkg()._require_mlx()
        import numpy as np

        raw_lut, _ = build_signed_i8_lut(cid)
        lut_i8 = np.frombuffer(raw_lut, dtype=np.int8)
        lut_f16_np = (lut_i8.astype(np.float32) * (1.0 / 128.0)).astype(np.float16)
        arr = mx.array(lut_f16_np)
        mx.eval(arr)
        _LUT_F16_CACHE[cid] = arr
    return _LUT_F16_CACHE[cid]


def _get_lut_f16_packed() -> Any:
    """Return cached 1664-entry packed FP16 LUT (`cb0[0:128] | cb1[128:640] | cb2[640:1664]`)."""
    global _LUT_F16_PACKED
    if _LUT_F16_PACKED is None:
        mx, _ = _pkg()._require_mlx()
        arr = mx.concatenate([_get_lut_f16(0), _get_lut_f16(1), _get_lut_f16(2)], axis=0)
        mx.eval(arr)
        _LUT_F16_PACKED = arr
    return _LUT_F16_PACKED


def _get_lut_i8(cb_id: int) -> Any:
    """Return cached canonical `utq.v1` signed `int8` LUT (`m_i8 in [-127, 127]`) for Metal 4 NAX."""
    cid = int(cb_id)
    if cid not in CB_SPECS:
        raise ValueError(f"Unsupported codebook_id={cb_id} (expected 0, 1, or 2)")
    if cid not in _LUT_I8_CACHE:
        mx, _ = _pkg()._require_mlx()
        import numpy as np

        raw_lut, _ = build_signed_i8_lut(cid)
        arr = mx.array(np.frombuffer(raw_lut, dtype=np.int8))
        mx.eval(arr)
        _LUT_I8_CACHE[cid] = arr
    return _LUT_I8_CACHE[cid]


def _is_ultra_apple_gpu(mx: Any) -> bool:
    """Detect wide dual-die Apple Silicon Ultra GPUs (60-80+ cores) once per process."""
    pkg = _pkg()
    if pkg._IS_ULTRA_GPU is None:
        try:
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            name = str(info.get("device_name", "")).lower()
            arch = str(info.get("architecture", "")).lower()
            pkg._IS_ULTRA_GPU = ("ultra" in name) or arch.endswith("d")
        except Exception:
            pkg._IS_ULTRA_GPU = False
    return bool(pkg._IS_ULTRA_GPU)


def _is_m5_plus_apple_gpu(mx: Any) -> bool:
    """Detect Apple Silicon M5+ (`applegpu_g17+`) GPUs once per process."""
    pkg = _pkg()
    if pkg._IS_M5_PLUS_GPU is None:
        ok = False
        try:
            if sys.platform == "darwin":
                info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
                arch = str(info.get("architecture", "")).lower()
                m = re.search(r"applegpu_g(\d+)", arch)
                if m is not None and int(m.group(1)) >= 17:
                    ok = True
        except Exception:
            ok = False
        pkg._IS_M5_PLUS_GPU = ok
    return bool(pkg._IS_M5_PLUS_GPU)


def _probe_nax_metal4(mx: Any) -> bool:
    """One-time runtime probe verifying MLX compiles & executes Metal 4 NAX `matmul2d` accurately."""
    try:
        if sys.platform != "darwin":
            return False
        darwin_maj = int(os.uname().release.split(".", 1)[0])
        if darwin_maj < 25 or not _is_m5_plus_apple_gpu(mx):
            return False
        probe_k = mx.fast.metal_kernel(
            name="utq_mlx_nax_probe",
            input_names=["a_bf16", "a_i8", "b_i8"],
            output_names=["out_f", "out_i"],
            header=load_mlx_shader("_UTQ_MLX_NAX_PROBE_HEADER"),
            source=load_mlx_shader("_UTQ_MLX_NAX_PROBE_SRC"),
            ensure_row_contiguous=True,
        )
        a_bf16 = mx.ones((16, 32), dtype=mx.bfloat16)
        a_i8 = mx.ones((16, 32), dtype=mx.int8)
        b_i8 = mx.full((16, 32), 2, dtype=mx.int8)
        out_f, out_i = probe_k(
            inputs=[a_bf16, a_i8, b_i8],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(16, 16), (16, 16)],
            output_dtypes=[mx.float32, mx.int32],
        )
        mx.eval(out_f, out_i)
        if not bool(mx.all(mx.isfinite(out_f)).item()):
            return False
        if float(mx.max(mx.abs(out_f - 64.0)).item()) > 1e-3:
            return False
        if not bool(mx.all(out_i == 64).item()):
            return False
        return True
    except Exception:
        return False


def _has_nax_metal4(mx: Any) -> bool:
    """Detect & runtime-verify Apple Silicon Metal 4 NAX support once per process (with safe fallback)."""
    if _env_flag("UTQ_MLX_DISABLE_NAX"):
        return False
    pkg = _pkg()
    if pkg._HAS_NAX_METAL4 is None:
        pkg._HAS_NAX_METAL4 = bool(pkg._probe_nax_metal4(mx))
    return bool(pkg._HAS_NAX_METAL4)


def _clamp_pow2_sk(target: int, max_units: int) -> int:
    sk = 1
    for cand in (16, 8, 4, 2, 1):
        if cand <= target and cand <= max_units:
            sk = cand
            break
    return sk


def _choose_c1_geometry(n_rt_total: int, n_blk128: int, rate_x2: int = 7) -> tuple[int, int]:
    """Select `(sk_tg, nr)` for fused C=1 decode across M1-M5 (10-80+ GPU cores)."""
    mx, _ = _pkg()._require_mlx()
    nr = 1
    r = int(rate_x2)
    if _is_ultra_apple_gpu(mx):
        if n_rt_total <= 512 and r <= 7:
            target_sk = 16
        elif n_rt_total <= 2048:
            target_sk = 8
        else:
            target_sk = 4
    else:
        target_sk = 8 if r <= 7 else 4
    sk_tg = _clamp_pow2_sk(target_sk, n_blk128)
    return sk_tg, nr


def _try_eval_stream_tile(mx: Any, arr: Any, *, async_mode: bool = True) -> None:
    """Eagerly release transient prefill weight tiles when outside MLX function transforms."""
    try:
        if async_mode and hasattr(mx, "async_eval"):
            mx.async_eval(arr)
        else:
            mx.eval(arr)
    except ValueError as exc:
        msg = str(exc).lower()
        if "transformation" not in msg and "compile" not in msg:
            raise


def _choose_batch_sk_tg(n_rt: int, n_cb4: int, n_mblocks: int) -> int:
    """Select threadgroup-local Split-K factor (`1|2|4|8`) for small-M batched decode."""
    work = n_rt * n_mblocks
    if work >= 2048:
        target = 1
    elif work >= 512:
        target = 2
    elif work >= 200:
        target = 4
    else:
        target = 8
    return _clamp_pow2_sk(target, n_cb4)


def _choose_moe_dec_sk_tg(
    mx: Any,
    n_rt: int,
    slots: int,
    n_blk128: int,
    rate_x2: int,
    *,
    fused_gu: bool,
    exact_fp32: bool,
) -> int:
    """Select threadgroup-local Split-K (`1|2|4|8`) for fused MoE decode GEMV."""
    tg_count = n_rt * (8 if slots <= 64 else slots)
    r = int(rate_x2)
    max_sk = 4 if (exact_fp32 or r >= 9) else 8
    if _is_ultra_apple_gpu(mx):
        if fused_gu:
            target = 8 if tg_count <= 1024 else (4 if tg_count <= 4096 else 2)
        else:
            target = 8 if tg_count <= 256 else (4 if tg_count <= 1024 else (2 if tg_count <= 4096 else 1))
    else:
        if fused_gu:
            target = 4 if tg_count <= 512 else (2 if tg_count <= 2048 else 1)
        else:
            target = 4 if tg_count <= 256 else (2 if tg_count <= 1024 else 1)
    sk = _clamp_pow2_sk(min(target, max_sk), n_blk128)
    # Avoid idle simdgroups on small non-power-of-two K (e.g. I=768 -> n_blk128=6: SK=2 gives 3+3 vs SK=4 2+2+2+0)
    if sk > 1 and n_blk128 <= 8 and (n_blk128 % sk) != 0 and (n_blk128 % (sk // 2)) == 0:
        sk //= 2
    return sk


def _detect_ultra_apple_cpu() -> bool:
    """Detect dual-die Apple Silicon Ultra via `sysctlbyname` without initializing Metal/MLX."""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return False
    try:
        libc = ctypes.CDLL(None)
        buf = ctypes.create_string_buffer(256)
        size = ctypes.c_size_t(len(buf))
        rc = libc.sysctlbyname(b"machdep.cpu.brand_string", buf, ctypes.byref(size), None, 0)
        if rc != 0:
            return False
        brand = buf.value.decode("utf-8", errors="ignore").strip().lower()
        return bool(re.search(r"\bapple\b.*\bultra\b", brand))
    except Exception:
        return False


def _ultra_mlx_cmd_batch_defaults(*, allow_in_omlx: bool = False) -> dict[str, str]:
    """Return unset dual-die Ultra Metal buffer env defaults when eligible."""
    if _env_flag("UTQ_MLX_DISABLE_ULTRA_CMD_BATCH") or not _detect_ultra_apple_cpu():
        return {}
    if not allow_in_omlx and "omlx" in sys.modules:
        return {}
    return {
        k: v
        for k, v in (
            ("MLX_MAX_OPS_PER_BUFFER", _ULTRA_MAX_OPS_PER_BUFFER),
            ("MLX_MAX_MB_PER_BUFFER", _ULTRA_MAX_MB_PER_BUFFER),
        )
        if env_str(k) is None
    }


def _configure_ultra_mlx_cmd_batch(*, allow_in_omlx: bool = False) -> bool:
    """Apply dual-die Ultra Metal command-buffer batching defaults before MLX initializes Metal.

    Must run before `import mlx.core` / first Metal config lookup (MLX caches `MLX_MAX_*_PER_BUFFER`
    on first read, so toggling `UTQ_MLX_DISABLE_ULTRA_CMD_BATCH` after Metal init only affects the
    decode eval stride). Respects any explicit user `MLX_MAX_*_PER_BUFFER` settings.
    Inside an `omlx` process, leaves process-wide buffer env untouched unless invoked from the
    version-gated `utq omlx serve` entry point (`allow_in_omlx=True`).
    """
    if _env_flag("UTQ_MLX_DISABLE_ULTRA_CMD_BATCH") or not _detect_ultra_apple_cpu():
        return False
    if not allow_in_omlx and "omlx" in sys.modules:
        return False
    set_external_env_default("MLX_MAX_OPS_PER_BUFFER", _ULTRA_MAX_OPS_PER_BUFFER)
    set_external_env_default("MLX_MAX_MB_PER_BUFFER", _ULTRA_MAX_MB_PER_BUFFER)
    return True


def _mark_utq_ultra_stride_target(model: Any) -> None:
    """Tag the loaded UTQ Qwen4 inner text model so stride coalescing never affects unrelated models."""
    if model is None:
        return
    lm = getattr(model, "language_model", None)
    inner = getattr(lm, "model", None)
    for cand in (inner, lm, model):
        if cand is not None and hasattr(cand, "layers"):
            try:
                setattr(cand, "_utq_ultra_decode_stride", True)
            except Exception:
                pass


def _is_compatible_qwen4_model_fn(cls: Any, orig_model: Any) -> bool:
    """Fail-closed check that `Qwen4ExpBatchInvariantForward._model` matches upstream `mlx-vlm`."""
    if not (callable(orig_model) and callable(getattr(cls, "_layer", None))):
        return False
    expected = ("self", "model", "inputs", "cache", "inputs_embeds", "position_ids")
    try:
        params = list(inspect.signature(orig_model).parameters.values())
    except (TypeError, ValueError):
        return False
    if tuple(p.name for p in params) != expected:
        return False
    if any(
        p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD or p.default is not inspect.Parameter.empty
        for p in params
    ):
        return False
    code = getattr(orig_model, "__code__", None)
    if code is None or not _ULTRA_QWEN4_MODEL_REQUIRED_NAMES.issubset(set(code.co_names)):
        return False
    return True


def _install_ultra_qwen4_decode_stride(mx: Any, model: Any = None) -> bool:
    """Idempotently coalesce per-layer decode `mx.async_eval` on dual-die Ultra for UTQ `qwen4_exp`.

    Prefill (`total_tokens > 16`), empty inputs (`total_tokens == 0`), and non-UTQ models delegate
    straight through unmodified upstream `_model`. On dual-die Ultra, decode/verify (`1 <= B*S <= 16`)
    coalesces `mx.async_eval(hidden)` to every 3 layers to avoid 40 cross-die Metal commits/token
    (trades a modest ~5-7% prefill variance on some tiers from larger command buffers for +26-32% decode).
    """
    if _env_flag("UTQ_MLX_DISABLE_ULTRA_CMD_BATCH") or not _is_ultra_apple_gpu(mx):
        return False
    _mark_utq_ultra_stride_target(model)
    with _ULTRA_STRIDE_LOCK:
        try:
            from mlx_vlm.models.qwen4_exp import language as q4_lang
        except Exception:
            return False
        cls = getattr(q4_lang, "Qwen4ExpBatchInvariantForward", None)
        if cls is None:
            return False
        if getattr(cls, "_utq_ultra_stride_hooked", False):
            return True
        orig_model = getattr(cls, "_model", None)
        fa_fn = getattr(q4_lang, "_create_qwen3_5_attention_mask", None)
        ssm_fn = getattr(q4_lang, "_create_qwen3_5_ssm_mask", None)
        if not (callable(fa_fn) and callable(ssm_fn) and _is_compatible_qwen4_model_fn(cls, orig_model)):
            return False

        @functools.wraps(orig_model)
        def _utq_ultra_model(
            self: Any,
            model: Any,
            inputs: Any,
            cache: Any,
            inputs_embeds: Any,
            position_ids: Any,
        ) -> Any:
            if _env_flag("UTQ_MLX_DISABLE_ULTRA_CMD_BATCH") or not getattr(
                model, "_utq_ultra_decode_stride", False
            ):
                return orig_model(self, model, inputs, cache, inputs_embeds, position_ids)
            seq_src = inputs_embeds if inputs_embeds is not None else inputs
            seq_shape = getattr(seq_src, "shape", ())
            if len(seq_shape) < 2:
                return orig_model(self, model, inputs, cache, inputs_embeds, position_ids)
            batch, seq_len = int(seq_shape[0]), int(seq_shape[1])
            total_tokens = batch * seq_len
            if batch < 1 or seq_len < 1 or total_tokens > _ULTRA_DECODE_MAX_TOKENS:
                return orig_model(self, model, inputs, cache, inputs_embeds, position_ids)
            hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
            hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
            if cache is None:
                cache = [None] * len(model.layers)
            fa_mask = fa_fn(hidden, cache[model.fa_idx])
            ssm_mask = ssm_fn(hidden, cache[model.ssm_idx])
            for idx, (layer, layer_cache) in enumerate(zip(model.layers, cache), 1):
                layer_mask = ssm_mask if layer.is_linear else fa_mask
                hidden = self._layer(layer, hidden, inputs, layer_mask, layer_cache, position_ids)
                if (idx % _ULTRA_DECODE_EVAL_STRIDE) == 0:
                    mx.async_eval(hidden)
            return hidden

        cls._utq_ultra_stride_orig = orig_model
        cls._model = _utq_ultra_model
        cls._utq_ultra_stride_hooked = True
        return True
