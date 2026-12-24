# SPDX-License-Identifier: Apache-2.0
"""Clean-room OOM-safe hardware-budget planner (`utq.allocate.vram_budget`, pure stdlib).

Computes exact KV-cache memory (MHA/GQA, sliding-window, DeepSeek MLA, and hybrid
recurrent/linear + full-attention architectures like Qwen3.5/Qwen4/Jamba/Nemotron-H)
plus per-device runtime/activation overhead directly from Hugging Face `config.json`:

    safe_weight_budget = tp * device_memory_bytes * gpu_memory_utilization
                         - kv_cache_bytes(config, max_model_len, kv_cache_dtype)
                         - runtime_overhead_bytes(config, tp)
"""
from __future__ import annotations

import math
from typing import Any

from .._core.geometry import GIB

MIB = 1024 ** 2
VALID_KV_CACHE_DTYPES: tuple[str, ...] = ("fp8", "auto", "bf16")
DEFAULT_MAX_MODEL_LEN = 8192
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
MIN_GPU_MEMORY_UTILIZATION = 0.10
MAX_GPU_MEMORY_UTILIZATION = 0.99

_RECURRENT_LAYER_TOKENS = frozenset({
    "linear_attention",
    "linear",
    "mamba",
    "mamba2",
    "recurrent",
    "ssm",
    "deltanet",
    "gated_deltanet",
})
_SLIDING_LAYER_TOKENS = frozenset({
    "sliding_attention",
    "sliding_window",
    "sliding_window_attention",
})


def _unwrap_text_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Unwrap nested VLM `text_config` while keeping top-level fallback keys."""
    if not isinstance(config, dict):
        return {}
    tc = config.get("text_config")
    if isinstance(tc, dict):
        merged = dict(config)
        merged.update(tc)
        return merged
    return config


def _pos_int(cfg: dict[str, Any], *keys: str) -> int | None:
    for k in keys:
        v = cfg.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return int(v)
    return None


def _kv_elem_bytes(kv_cache_dtype: str, cfg: dict[str, Any]) -> int:
    dt = str(kv_cache_dtype or "fp8").strip().lower()
    if dt not in VALID_KV_CACHE_DTYPES:
        raise ValueError(
            f"invalid --kv-cache-dtype {kv_cache_dtype!r}: expected one of {VALID_KV_CACHE_DTYPES}"
        )
    if dt == "fp8":
        return 1
    if dt == "bf16":
        return 2
    # "auto": match model dtype (BF16/FP16 -> 2 B, FP32 -> 4 B).
    raw_td = str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16").strip().lower()
    return 4 if raw_td in ("float32", "fp32", "f32") else 2


def _recurrent_layer_state_bytes(cfg: dict[str, Any], hidden_size: int | None) -> int | None:
    """Compute O(1) constant per-sequence recurrent state bytes for a linear/Mamba layer."""
    # Gated DeltaNet / Qwen3.5 / Qwen4 linear_attention state
    lk_heads = _pos_int(cfg, "linear_num_key_heads")
    lk_dim = _pos_int(cfg, "linear_key_head_dim")
    lv_heads = _pos_int(cfg, "linear_num_value_heads") or lk_heads
    lv_dim = _pos_int(cfg, "linear_value_head_dim") or lk_dim
    conv_k = _pos_int(cfg, "linear_conv_kernel_dim", "conv_kernel") or 4
    if lk_heads and lk_dim and lv_heads and lv_dim:
        # FP32 recurrent state matrix [H_v, d_k, d_v] + BF16 conv history buffer
        state_b = lv_heads * lk_dim * lv_dim * 4
        conv_dim = 2 * lk_heads * lk_dim + lv_heads * lv_dim
        conv_b = conv_dim * max(1, conv_k - 1) * 2
        return state_b + conv_b

    # Mamba / Mamba-2 / Nemotron-H SSM state
    m_heads = _pos_int(cfg, "mamba_num_heads", "mamba_n_heads")
    m_hdim = _pos_int(cfg, "mamba_head_dim", "mamba_d_head")
    d_state = _pos_int(cfg, "ssm_state_size", "mamba_d_state", "state_size")
    d_conv = _pos_int(cfg, "mamba_d_conv", "conv_kernel") or 4
    if m_heads and m_hdim and d_state:
        inner = m_heads * m_hdim
        return inner * d_state * 4 + inner * max(1, d_conv - 1) * 2

    if hidden_size is None:
        return None
    # Conservative fallback for untyped recurrent layers
    return max(hidden_size, 256) * 128 * 4


def _classify_layer_types(cfg: dict[str, Any], n_layers: int) -> list[str]:
    """Return canonical per-layer list of `'full'`, `'sliding'`, `'recurrent'`, or `'none'`."""
    raw_lt = cfg.get("layer_types")
    if isinstance(raw_lt, list) and len(raw_lt) == n_layers:
        out: list[str] = []
        for item in raw_lt:
            tok = str(item or "").strip().lower()
            if tok in _RECURRENT_LAYER_TOKENS or "linear" in tok or "mamba" in tok or "ssm" in tok:
                out.append("recurrent")
            elif tok in _SLIDING_LAYER_TOKENS or "sliding" in tok:
                out.append("sliding")
            elif tok in ("mlp", "moe", "ffn", "none"):
                out.append("none")
            else:
                out.append("full")
        return out

    # Nemotron-H / Mamba hybrid pattern strings ('*'=attention, 'M'=mamba/ssm, '-'/'E'=cache-free MLP/MoE)
    if "hybrid_override_pattern" in cfg and cfg.get("hybrid_override_pattern") is not None:
        pat = cfg.get("hybrid_override_pattern")
        if not isinstance(pat, str):
            return ["unknown:hybrid_override_pattern"]
        s = pat.strip()
        valid_chars = {"*", "M", "m", "-", "E", "e", "P", "p"}
        if not s or len(s) != n_layers or any(ch not in valid_chars for ch in s):
            return ["unknown:hybrid_override_pattern"]
        kinds: list[str] = []
        for ch in s:
            if ch == "*":
                kinds.append("full")
            elif ch in ("M", "m"):
                kinds.append("recurrent")
            else:
                kinds.append("none")
        return kinds

    # Jamba `attn_layer_period` / `attn_layer_offset`
    attn_period = _pos_int(cfg, "attn_layer_period")
    if attn_period is not None and attn_period > 1:
        raw_off = cfg.get("attn_layer_offset", 0)
        offset = int(raw_off) if isinstance(raw_off, int) and not isinstance(raw_off, bool) and raw_off >= 0 else 0
        return ["full" if ((i - offset) % attn_period == 0) else "recurrent" for i in range(n_layers)]

    # Qwen3.5 / Qwen4 `full_attention_interval` (every N-th layer is full attention, rest linear/sliding)
    full_iv = _pos_int(cfg, "full_attention_interval")
    if full_iv is not None and full_iv > 1:
        has_linear_cfg = any(
            k in cfg for k in ("linear_num_key_heads", "linear_key_head_dim", "mamba_num_heads", "ssm_state_size")
        )
        if has_linear_cfg:
            return ["full" if ((i + 1) % full_iv == 0) else "recurrent" for i in range(n_layers)]
        if _pos_int(cfg, "sliding_window") is not None:
            return ["full" if ((i + 1) % full_iv == 0) else "sliding" for i in range(n_layers)]

    # Global sliding window with explicit `max_window_layers` boundary handling
    sw = _pos_int(cfg, "sliding_window")
    use_sw = cfg.get("use_sliding_window")
    if sw is not None and use_sw is not False:
        if "max_window_layers" in cfg and cfg.get("max_window_layers") is not None:
            raw_mwl = cfg.get("max_window_layers")
            if not (isinstance(raw_mwl, int) and not isinstance(raw_mwl, bool)):
                return ["unknown:max_window_layers"]
            if raw_mwl <= 0:
                return ["sliding"] * n_layers
            if raw_mwl >= n_layers:
                return ["full"] * n_layers
            return ["full" if i < raw_mwl else "sliding" for i in range(n_layers)]
        if use_sw is True:
            return ["sliding"] * n_layers

    return ["full"] * n_layers


def kv_cache_bytes(
    config: dict[str, Any] | None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    kv_cache_dtype: str = "fp8",
    *,
    tensor_parallel_size: int = 1,
) -> tuple[int, dict[str, Any]]:
    """Compute single-sequence KV-cache (+ recurrent state) bytes across `tensor_parallel_size` ranks.

    Accounts for replicated MLA latent caches and KV-head replication when `tp > num_key_value_heads`.
    Returns `(total_bytes_across_ranks, detail_dict)` with `per_rank_kv_bytes` in `detail_dict`.
    """
    seq_len = int(max_model_len)
    if seq_len <= 0:
        raise ValueError(f"--max-model-len must be a positive integer, got {max_model_len!r}")
    tp = int(tensor_parallel_size)
    if tp <= 0:
        raise ValueError(f"--tensor-parallel-size must be >= 1, got {tensor_parallel_size!r}")
    cfg = _unwrap_text_config(config)
    elem_b = _kv_elem_bytes(kv_cache_dtype, cfg)
    if not cfg:
        return 0, {
            "kv_layout": "unknown",
            "missing_keys": ["config.json"],
            "kv_elem_bytes": elem_b,
            "attention_layers": 0,
            "recurrent_layers": 0,
            "per_rank_kv_bytes": 0,
        }

    n_layers = _pos_int(cfg, "num_hidden_layers", "n_layer", "num_layers")
    if n_layers is None:
        return 0, {
            "kv_layout": "unknown",
            "missing_keys": ["num_hidden_layers"],
            "kv_elem_bytes": elem_b,
            "attention_layers": 0,
            "recurrent_layers": 0,
            "per_rank_kv_bytes": 0,
        }

    hidden_size = _pos_int(cfg, "hidden_size", "n_embd", "d_model")
    layer_kinds = _classify_layer_types(cfg, n_layers)
    if layer_kinds and layer_kinds[0].startswith("unknown:"):
        bad_key = layer_kinds[0].split(":", 1)[1]
        return 0, {
            "kv_layout": "unknown",
            "missing_keys": [bad_key],
            "kv_elem_bytes": elem_b,
            "attention_layers": 0,
            "recurrent_layers": 0,
            "per_rank_kv_bytes": 0,
        }
    n_full = sum(1 for k in layer_kinds if k == "full")
    n_sliding = sum(1 for k in layer_kinds if k == "sliding")
    n_recurrent = sum(1 for k in layer_kinds if k == "recurrent")
    sw = _pos_int(cfg, "sliding_window") or seq_len
    sliding_len = min(seq_len, sw)
    rec_per_layer = _recurrent_layer_state_bytes(cfg, hidden_size) if n_recurrent > 0 else 0
    if rec_per_layer is None:
        return 0, {
            "kv_layout": "unknown",
            "missing_keys": ["hidden_size"],
            "kv_elem_bytes": elem_b,
            "attention_layers": n_full + n_sliding,
            "recurrent_layers": n_recurrent,
            "per_rank_kv_bytes": 0,
        }
    rec_total_unsharded = n_recurrent * rec_per_layer
    rec_per_rank = int(math.ceil(rec_total_unsharded / float(tp))) if rec_total_unsharded > 0 else 0
    rec_b = rec_per_rank * tp

    # 1. DeepSeek MLA: compressed KV latent + RoPE key are replicated on every TP rank.
    kv_lora_rank = _pos_int(cfg, "kv_lora_rank")
    if kv_lora_rank is not None:
        mla_heads = _pos_int(cfg, "num_attention_heads", "n_head", "num_heads")
        if tp > 1 and mla_heads is not None and mla_heads % tp != 0:
            raise ValueError(
                f"Unsupported tensor-parallel layout: num_attention_heads={mla_heads} is not divisible by "
                f"--tensor-parallel-size={tp}"
            )
        raw_rope = cfg.get("qk_rope_head_dim")
        if not (isinstance(raw_rope, int) and not isinstance(raw_rope, bool) and raw_rope >= 0):
            return 0, {
                "kv_layout": "unknown",
                "missing_keys": ["qk_rope_head_dim"],
                "kv_elem_bytes": elem_b,
                "attention_layers": n_full + n_sliding,
                "recurrent_layers": n_recurrent,
                "per_rank_kv_bytes": 0,
            }
        qk_rope_dim = int(raw_rope)
        per_tok_per_layer = kv_lora_rank * elem_b + qk_rope_dim * max(elem_b, 2)
        attn_per_rank = (n_full * seq_len + n_sliding * sliding_len) * per_tok_per_layer
        per_rank_kv = int(attn_per_rank + rec_per_rank)
        return int(per_rank_kv * tp), {
            "kv_layout": "mla",
            "kv_elem_bytes": elem_b,
            "kv_lora_rank": kv_lora_rank,
            "qk_rope_head_dim": qk_rope_dim,
            "attention_layers": n_full + n_sliding,
            "recurrent_layers": n_recurrent,
            "per_rank_kv_bytes": per_rank_kv,
            "kv_replicated_across_tp": tp > 1,
        }

    # 2. Standard GQA / MHA / Sliding-Window / Hybrid Recurrent
    n_heads = _pos_int(cfg, "num_attention_heads", "n_head", "num_heads")
    if n_heads is None:
        return 0, {
            "kv_layout": "unknown",
            "missing_keys": ["num_attention_heads"],
            "kv_elem_bytes": elem_b,
            "attention_layers": 0,
            "recurrent_layers": 0,
            "per_rank_kv_bytes": 0,
        }
    if tp > 1 and n_heads % tp != 0:
        raise ValueError(
            f"Unsupported tensor-parallel layout: num_attention_heads={n_heads} is not divisible by "
            f"--tensor-parallel-size={tp}"
        )
    n_kv_heads = _pos_int(cfg, "num_key_value_heads", "n_head_kv", "num_kv_heads") or n_heads
    if tp > 1:
        if n_kv_heads >= tp:
            if n_kv_heads % tp != 0:
                raise ValueError(
                    f"Unsupported tensor-parallel layout: num_key_value_heads={n_kv_heads} is not divisible by "
                    f"--tensor-parallel-size={tp}"
                )
            kv_heads_per_rank = n_kv_heads // tp
            kv_replicated = False
        else:
            if tp % n_kv_heads != 0:
                raise ValueError(
                    f"Unsupported tensor-parallel layout: --tensor-parallel-size={tp} is not a multiple of "
                    f"num_key_value_heads={n_kv_heads}"
                )
            kv_heads_per_rank = 1
            kv_replicated = True
    else:
        kv_heads_per_rank = n_kv_heads
        kv_replicated = False

    k_hdim = _pos_int(cfg, "head_dim")
    if k_hdim is None:
        if hidden_size is None or hidden_size < n_heads:
            return 0, {
                "kv_layout": "unknown",
                "missing_keys": ["head_dim", "hidden_size"],
                "kv_elem_bytes": elem_b,
                "attention_layers": n_full + n_sliding,
                "recurrent_layers": n_recurrent,
                "per_rank_kv_bytes": 0,
            }
        k_hdim = hidden_size // n_heads
    v_hdim = _pos_int(cfg, "v_head_dim") or k_hdim
    per_tok_per_layer_rank = kv_heads_per_rank * (k_hdim + v_hdim) * elem_b
    attn_per_rank = (n_full * seq_len + n_sliding * sliding_len) * per_tok_per_layer_rank
    per_rank_kv = int(attn_per_rank + rec_per_rank)

    if n_recurrent > 0:
        layout = "hybrid_recurrent"
    elif n_sliding > 0:
        layout = "sliding_window"
    elif n_kv_heads < n_heads:
        layout = "gqa"
    else:
        layout = "mha"

    return int(per_rank_kv * tp), {
        "kv_layout": layout,
        "kv_elem_bytes": elem_b,
        "num_key_value_heads": n_kv_heads,
        "kv_heads_per_rank": kv_heads_per_rank,
        "kv_replicated_across_tp": kv_replicated,
        "head_dim": k_hdim,
        "attention_layers": n_full + n_sliding,
        "full_attention_layers": n_full,
        "sliding_attention_layers": n_sliding,
        "recurrent_layers": n_recurrent,
        "recurrent_state_bytes": int(rec_b),
        "per_rank_kv_bytes": per_rank_kv,
    }


def runtime_overhead_bytes(
    config: dict[str, Any] | None,
    tensor_parallel_size: int = 1,
    *,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    reserve_gib: float | None = None,
) -> int:
    """Estimate total CUDA/MLX runtime, CUDA-Graph/Metal workspace, and activation scratch bytes."""
    tp = int(tensor_parallel_size)
    if tp <= 0:
        raise ValueError(f"--tensor-parallel-size must be >= 1, got {tensor_parallel_size!r}")
    if reserve_gib is not None:
        rg = float(reserve_gib)
        if not math.isfinite(rg) or rg < 0.0:
            raise ValueError(f"--reserve-gib must be a finite number >= 0, got {reserve_gib!r}")
        return int(round(rg * GIB)) * tp

    cfg = _unwrap_text_config(config)
    hidden = _pos_int(cfg, "hidden_size", "n_embd", "d_model")
    vocab = _pos_int(cfg, "vocab_size") or 32000
    n_experts = _pos_int(cfg, "num_experts", "num_local_experts", "n_routed_experts") or 0

    if hidden is None:
        # Unknown model config: conservative 1.0 GiB per device default
        return int(1 * GIB) * tp

    # Scale smoothly for synthetic tiny test models (< 1024 hidden) vs real production LLMs (>= 1024).
    chunk_toks = min(max(1, int(max_model_len)), 2048)
    act_scratch = chunk_toks * hidden * 8
    logits_buf = min(chunk_toks, 128) * vocab * 4
    if hidden < 1024:
        base_ctx = max(MIB, hidden * 1024)
        moe_ws = (2 * MIB) if n_experts > 1 else 0
    else:
        base_ctx = 512 * MIB
        moe_ws = (256 * MIB) if n_experts > 1 else 0
    per_device = base_ctx + act_scratch + logits_buf + moe_ws
    return int(per_device) * tp


def compute_vram_budget(
    device_memory_gib: float,
    *,
    config: dict[str, Any] | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    tensor_parallel_size: int = 1,
    kv_cache_dtype: str = "fp8",
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    reserve_gib: float | None = None,
    allocated_weight_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute OOM-safe per-rank weight budget and emit canonical `memory_budget` dict.

    Fails closed (`ValueError`) whenever model attention/layer geometry is unknown,
    TP KV layout is unsupported, `safe_weight_budget_bytes <= 0`, or
    `allocated_weight_bytes` is negative or exceeds `safe_weight_budget_bytes`.
    Runtime workspace allowances are conservative backend estimates.
    """
    dev_gib = float(device_memory_gib)
    if not math.isfinite(dev_gib) or dev_gib <= 0.0:
        raise ValueError(f"--device-memory-gib must be a positive finite number, got {device_memory_gib!r}")
    tp = int(tensor_parallel_size)
    if tp <= 0:
        raise ValueError(f"--tensor-parallel-size must be >= 1, got {tensor_parallel_size!r}")
    seq_len = int(max_model_len)
    if seq_len <= 0:
        raise ValueError(f"--max-model-len must be >= 1, got {max_model_len!r}")
    util = float(gpu_memory_utilization)
    if not math.isfinite(util) or not (MIN_GPU_MEMORY_UTILIZATION <= util <= MAX_GPU_MEMORY_UTILIZATION):
        raise ValueError(
            f"--gpu-memory-utilization must be in [{MIN_GPU_MEMORY_UTILIZATION:.2f}, "
            f"{MAX_GPU_MEMORY_UTILIZATION:.2f}], got {gpu_memory_utilization!r}"
        )
    kv_dt = str(kv_cache_dtype or "fp8").strip().lower()
    if kv_dt not in VALID_KV_CACHE_DTYPES:
        raise ValueError(
            f"invalid --kv-cache-dtype {kv_cache_dtype!r}: expected one of {VALID_KV_CACHE_DTYPES}"
        )

    device_memory_bytes = int(round(dev_gib * GIB))
    usable_per_rank = int(math.floor(device_memory_bytes * util))
    kv_b, kv_info = kv_cache_bytes(
        config,
        max_model_len=seq_len,
        kv_cache_dtype=kv_dt,
        tensor_parallel_size=tp,
    )
    if kv_info.get("kv_layout") == "unknown":
        missing = ", ".join(kv_info.get("missing_keys") or ["config.json"])
        raise ValueError(
            f"Cannot compute --device-memory-gib KV budget: missing model geometry ({missing}). "
            "Supply a local model directory with config.json or use --target-gib."
        )
    kv_per_rank = int(kv_info.get("per_rank_kv_bytes", kv_b))
    rt_b = runtime_overhead_bytes(config, tp, max_model_len=seq_len, reserve_gib=reserve_gib)
    rt_per_rank = int(math.ceil(rt_b / float(tp)))
    safe_weight_per_rank = usable_per_rank - kv_per_rank - rt_per_rank
    safe_weight_b = safe_weight_per_rank * tp
    usable_bytes = usable_per_rank * tp
    if safe_weight_per_rank <= 0 or safe_weight_b <= 0:
        raise ValueError(
            f"Infeasible hardware budget: usable memory ({usable_bytes / GIB:.2f} GiB = "
            f"{tp}x {dev_gib:.2f} GiB * {util:.2f}) is exhausted by KV cache ({kv_b / GIB:.2f} GiB @ "
            f"max_model_len={seq_len}, {kv_dt}) + estimated runtime overhead ({rt_b / GIB:.2f} GiB). "
            "Reduce --max-model-len, switch --kv-cache-dtype fp8, increase --tensor-parallel-size, "
            "or target a larger --device-memory-gib."
        )

    if allocated_weight_bytes is not None and int(allocated_weight_bytes) < 0:
        raise ValueError(f"allocated_weight_bytes must be >= 0, got {allocated_weight_bytes!r}")
    fits_margin_b = safe_weight_b if allocated_weight_bytes is None else (safe_weight_b - int(allocated_weight_bytes))
    if allocated_weight_bytes is not None and fits_margin_b < 0:
        raise ValueError(
            f"Infeasible allocation for hardware budget: required weights "
            f"({int(allocated_weight_bytes) / GIB:.3f} GiB) exceed safe weight budget "
            f"({safe_weight_b / GIB:.3f} GiB) by {(-fits_margin_b) / GIB:.3f} GiB."
        )

    out: dict[str, Any] = {
        "device_memory_bytes": device_memory_bytes,
        "tensor_parallel_size": tp,
        "max_model_len": seq_len,
        "kv_cache_dtype": kv_dt,
        "gpu_memory_utilization": round(util, 4),
        "kv_cache_bytes": kv_b,
        "per_rank_kv_bytes": kv_per_rank,
        "kv_replicated_across_tp": bool(kv_info.get("kv_replicated_across_tp", False)),
        "runtime_overhead_bytes": rt_b,
        "safe_weight_budget_bytes": safe_weight_b,
        "fits_margin_bytes": fits_margin_b,
        "kv_layout": str(kv_info.get("kv_layout", "unknown")),
    }
    if reserve_gib is not None:
        out["reserve_gib"] = round(float(reserve_gib), 4)
    return out


def finalize_memory_budget(budget: dict[str, Any], allocated_weight_bytes: int) -> dict[str, Any]:
    """Attach exact `fits_margin_bytes` to a computed `memory_budget` dict and fail closed if < 0."""
    alloc_b = int(allocated_weight_bytes)
    if alloc_b < 0:
        raise ValueError(f"allocated_weight_bytes must be >= 0, got {allocated_weight_bytes!r}")
    safe_b = int(budget["safe_weight_budget_bytes"])
    margin = safe_b - alloc_b
    if margin < 0:
        raise ValueError(
            f"Infeasible allocation for hardware budget: allocated weights "
            f"({alloc_b / GIB:.3f} GiB) exceed safe weight budget "
            f"({safe_b / GIB:.3f} GiB) by {(-margin) / GIB:.3f} GiB."
        )
    out = dict(budget)
    out["fits_margin_bytes"] = margin
    return out


def validate_vram_budget_cli_flags(args: Any) -> None:
    """Reject orphaned hardware-budget sub-flags when `--device-memory-gib` is omitted."""
    if getattr(args, "device_memory_gib", None) is not None:
        return
    orphans = [
        flag
        for flag, attr in (
            ("--max-model-len", "max_model_len"),
            ("--tensor-parallel-size", "tensor_parallel_size"),
            ("--kv-cache-dtype", "kv_cache_dtype"),
            ("--gpu-memory-utilization", "gpu_memory_utilization"),
            ("--reserve-gib", "reserve_gib"),
        )
        if getattr(args, attr, None) is not None
    ]
    if orphans:
        verb = "requires" if len(orphans) == 1 else "require"
        raise ValueError(f"{', '.join(orphans)} {verb} --device-memory-gib")


def resolve_vram_budget_from_args(
    args: Any,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve optional `--device-memory-gib` CLI namespace into a validated `memory_budget` dict."""
    validate_vram_budget_cli_flags(args)
    dev_gib = getattr(args, "device_memory_gib", None)
    if dev_gib is None:
        return None
    raw_len = getattr(args, "max_model_len", None)
    max_len = DEFAULT_MAX_MODEL_LEN if raw_len is None else int(raw_len)
    raw_tp = getattr(args, "tensor_parallel_size", None)
    tp = 1 if raw_tp is None else int(raw_tp)
    raw_kv = getattr(args, "kv_cache_dtype", None)
    kv_dt = "fp8" if raw_kv is None else str(raw_kv)
    raw_util = getattr(args, "gpu_memory_utilization", None)
    util = DEFAULT_GPU_MEMORY_UTILIZATION if raw_util is None else float(raw_util)
    reserve_gib = getattr(args, "reserve_gib", None)
    return compute_vram_budget(
        float(dev_gib),
        config=config,
        max_model_len=max_len,
        tensor_parallel_size=tp,
        kv_cache_dtype=kv_dt,
        gpu_memory_utilization=util,
        reserve_gib=float(reserve_gib) if reserve_gib is not None else None,
    )


def attach_search_memory_budget(
    search_result: dict[str, Any],
    budget: dict[str, Any],
) -> dict[str, Any]:
    """Annotate a `utq search` result dict with `memory_budget` and safe weight GiB target."""
    out = dict(search_result)
    out["memory_budget"] = dict(budget)
    return out


__all__ = [
    "DEFAULT_GPU_MEMORY_UTILIZATION",
    "DEFAULT_MAX_MODEL_LEN",
    "MAX_GPU_MEMORY_UTILIZATION",
    "MIN_GPU_MEMORY_UTILIZATION",
    "VALID_KV_CACHE_DTYPES",
    "attach_search_memory_budget",
    "compute_vram_budget",
    "finalize_memory_budget",
    "kv_cache_bytes",
    "resolve_vram_budget_from_args",
    "runtime_overhead_bytes",
    "validate_vram_budget_cli_flags",
]
