# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA shard metadata verification, fused dense plans, and HF/plugin module binders.

Top-level imports stay strictly stdlib + `utq._core.*`; `torch.nn` is imported lazily inside
`swap_hf_moe_modules` so importing `utq._core` stays zero-dependency.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Callable

from .cuda_fp8 import resolve_dense_prefill_mode, resolve_moe_prefill_mode
from .env import env_bool, env_int
from .paths import require_safe_rel_path


def default_prefill_threshold() -> int:
    return int(env_int("UTQ_PREFILL_THRESHOLD", default=64, min_value=1, strict=False) or 64)


def default_moe_prefill_threshold() -> int:
    for env_name in ("UTQ_MOE_PREFILL_THRESHOLD", "UTQ_PREFILL_THRESHOLD"):
        val = env_int(env_name, default=None, min_value=1, strict=False)
        if val is not None:
            return int(val)
    return 8


def default_moe_prefill_mode() -> int:
    """Resolve `UTQ_MOE_PREFILL_MODE` (`bf16` default -> 2, `int8` -> 1, `fp8` -> 4, `auto`)."""
    return resolve_moe_prefill_mode(vllm_serving=False)


def default_dense_prefill_mode() -> int:
    """Resolve `UTQ_DENSE_PREFILL_MODE` (`bf16` default -> 1, `fp8` -> 4, `auto`)."""
    return resolve_dense_prefill_mode(vllm_serving=False)


def materialize_embedding_requested() -> bool:
    return env_bool("UTQ_VLLM_MATERIALIZE_EMBEDDING", default=False, strict=False)


def assert_cuda_device_match(tensor: Any, device_id: int, *, op_label: str = "UTQ") -> None:
    import torch

    if tensor.is_cuda:
        actual = int(tensor.device.index if tensor.device.index is not None else torch.cuda.current_device())
        if actual != int(device_id):
            raise RuntimeError(f"{op_label} CUDA op expected tensor on cuda:{device_id}, got {tensor.device}")


def require_cuda_compute_capability(
    torch_mod: Any,
    device_id: int,
    *,
    min_major: int = 8,
    context: str = "UTQ CUDA",
) -> tuple[int, int] | None:
    """Fail closed with a clear RuntimeError if CUDA device compute capability is below `min_major.0`."""
    cuda_mod = getattr(torch_mod, "cuda", None)
    get_cap = getattr(cuda_mod, "get_device_capability", None)
    if not callable(get_cap):
        return None
    cap = get_cap(int(device_id))
    major, minor = int(cap[0]), int(cap[1])
    if major < int(min_major):
        raise RuntimeError(
            f"{context} requires NVIDIA CUDA compute capability >= {min_major}.0 (Ampere+); "
            f"cuda:{int(device_id)} reported sm_{major}{minor}."
        )
    return (major, minor)


def dtype_to_code(dtype: Any) -> int:
    import torch

    for idx, dt in enumerate((torch.bfloat16, torch.float16, torch.float32)):
        if dtype == dt:
            return idx
    raise ValueError(f"Unsupported UTQ embedding output dtype: {dtype}")


def code_to_dtype(code: int) -> Any:
    import torch

    dts = (torch.bfloat16, torch.float16, torch.float32)
    if 0 <= int(code) < len(dts):
        return dts[int(code)]
    raise ValueError(f"Unsupported UTQ embedding output dtype code: {code}")


def resolve_cuda_device_id(anchor: Any) -> int:
    import torch

    if anchor is not None and anchor.device.type == "cuda":
        return int(anchor.device.index if anchor.device.index is not None else torch.cuda.current_device())
    return int(torch.cuda.current_device())


def _pad_bf16_2d(x_2d: Any, padded_dim: int) -> Any:
    import torch

    m, in_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    if in_dim < padded_dim:
        out = torch.zeros((m, padded_dim), dtype=torch.bfloat16, device=x_2d.device)
        out[:, :in_dim] = x_2d.to(dtype=torch.bfloat16)
        return out
    if x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous():
        if (int(x_2d.data_ptr()) & 7) == 0:
            return x_2d
        return x_2d.clone()
    out = x_2d.to(dtype=torch.bfloat16).contiguous()
    if (int(out.data_ptr()) & 7) != 0:
        out = out.clone()
    return out


def verify_shard_metadata(
    shard_path: pathlib.Path,
    specs: list[tuple[str, dict[str, Any]]],
    *,
    verify_shard_fn: Callable[..., dict[str, Any]],
    check_rates_cbs: bool = False,
    cache: dict[pathlib.Path, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify shard header metadata agrees with `utq_config.json` aliases, rates, and codebooks."""
    if not shard_path.is_file():
        raise FileNotFoundError(f"UTQ shard missing: {shard_path}")
    if cache is not None and shard_path in cache:
        meta = cache[shard_path]
    else:
        meta = verify_shard_fn(shard_path, strict_utq=True, strict_align=False)["metadata"]
        if cache is not None:
            cache[shard_path] = meta

    aliases = json.loads(meta.get("signs_alias_json", "{}"))
    rates = json.loads(meta.get("bpw_x2_map_json", "{}")) if (check_rates_cbs and "bpw_x2_map_json" in meta) else {}
    cbs = json.loads(meta.get("codebook_map_json", "{}")) if (check_rates_cbs and "codebook_map_json" in meta) else {}
    for ckpt_pfx, tinfo in specs:
        cfg_al = tinfo.get("signs_alias")
        sh_al = aliases.get(ckpt_pfx)
        if cfg_al is not None and sh_al != cfg_al:
            raise ValueError(
                f"UTQ {ckpt_pfx!r}: utq_config signs_alias={cfg_al!r} disagrees with shard signs_alias_json={sh_al!r}"
            )
        if check_rates_cbs and ckpt_pfx in rates and tinfo.get("bpw_x2") is not None:
            if int(rates[ckpt_pfx]) != int(tinfo["bpw_x2"]):
                raise ValueError(
                    f"UTQ {ckpt_pfx!r}: utq_config bpw_x2={tinfo['bpw_x2']} "
                    f"disagrees with shard bpw_x2_map_json={rates[ckpt_pfx]}"
                )
        if check_rates_cbs and ckpt_pfx in cbs and tinfo.get("codebook_id") is not None:
            if int(cbs[ckpt_pfx]) != int(tinfo["codebook_id"]):
                raise ValueError(
                    f"UTQ {ckpt_pfx!r}: utq_config codebook_id={tinfo['codebook_id']} "
                    f"disagrees with shard codebook_map_json={cbs[ckpt_pfx]}"
                )
    return meta


def build_fused_dense_plan(
    rt: Any,
    handles: list[tuple[int, int, int, int]],
    *,
    label: str,
) -> tuple[list[int], list[int], list[int], list[int], list[int], int]:
    """Assemble fused dense handle/offset/s_u-group vectors and pre-allocate dequant workspace."""
    handle_ids: list[int] = []
    col_offsets: list[int] = []
    padded_outs: list[int] = []
    orig_outs: list[int] = []
    su_group_ids: list[int] = []
    su_reps: list[int] = []
    pad_in_0 = handles[0][1]
    cur_col = 0
    for h_id, pad_k_i, pad_n_i, orig_n_i in handles:
        if pad_k_i != pad_in_0:
            raise ValueError(f"UTQ fused projection {label!r} has mismatched padded_in {pad_k_i} != {pad_in_0}")
        handle_ids.append(h_id)
        col_offsets.append(cur_col)
        padded_outs.append(pad_n_i)
        orig_outs.append(orig_n_i)
        cur_col += orig_n_i
        gid = -1
        if rt.has_roofline_dense_api:
            for i, rep in enumerate(su_reps):
                if rt.dense_same_su(rep, h_id):
                    gid = i
                    break
        if gid < 0:
            gid = len(su_reps)
            su_reps.append(h_id)
        su_group_ids.append(gid)
    if rt.has_roofline_dense_api:
        rt.ensure_dequant_workspace(min_elems=32 * pad_in_0)
    return handle_ids, col_offsets, padded_outs, orig_outs, su_group_ids, pad_in_0


def _validate_moe_target(experts_pfx: str, target_mod: Any, moe_mod: Any, is_ml: bool) -> None:
    if is_ml:
        if len(target_mod) != moe_mod.num_experts:
            raise ValueError(
                f"UTQ MoE {experts_pfx!r} num_experts={moe_mod.num_experts} != model ModuleList len {len(target_mod)}"
            )
        return
    checks = (
        ("num_experts", getattr(target_mod, "num_experts", None), moe_mod.num_experts),
        (
            "hidden_dim",
            getattr(target_mod, "hidden_dim", None) or getattr(target_mod, "hidden_size", None),
            moe_mod.hidden_dim,
        ),
        (
            "intermediate_dim",
            getattr(target_mod, "intermediate_dim", None) or getattr(target_mod, "moe_intermediate_size", None),
            moe_mod.intermediate_dim,
        ),
    )
    for name, actual, expected in checks:
        if actual is not None and int(actual) != expected:
            raise ValueError(f"UTQ MoE {experts_pfx!r} {name}={expected} != model {int(actual)}")


def swap_hf_moe_modules(
    model: Any,
    mdir: pathlib.Path,
    cuda_rt: Any,
    moe_groups: dict[str, dict[str, tuple[str, dict[str, Any]]]],
    moe_layer_indices: dict[str, int],
    *,
    map_name: Callable[[str], str],
    get_submodule: Callable[[Any, str], Any | None],
    set_submodule: Callable[[Any, str, Any], None],
    moe_cls: type,
    resolve_activation_fn: Callable[[str, dict[str, Any]], tuple[int, float, float]],
    resolve_target_fn: Callable[[Any, str], tuple[str, Any] | None] | None = None,
    patch_modulelist_fn: Callable[[Any, Any, Any], None] | None = None,
    hf_cfg: Any = None,
    should_skip_fn: Callable[[str, str], bool] | None = None,
    prefill_threshold: int | None = None,
    prefill_mode: int | None = None,
    on_replaced: Callable[[str, str, dict[str, tuple[str, dict[str, Any]]]], None] | None = None,
    contain_shards: bool = True,
) -> None:
    """Shared `utq.hf` MoE swapper supporting stacked and `ModuleList` blocks."""
    import torch.nn as nn

    mod_list_cls = getattr(nn, "ModuleList", ())
    for experts_pfx in sorted(moe_groups):
        grp = moe_groups[experts_pfx]
        mapped_default = map_name(experts_pfx)
        if should_skip_fn is not None and should_skip_fn(mapped_default, experts_pfx):
            continue
        if resolve_target_fn is not None:
            resolved = resolve_target_fn(model, experts_pfx)
        else:
            direct = get_submodule(model, mapped_default)
            resolved = (mapped_default, direct) if direct is not None else None
        if resolved is None:
            raise KeyError(
                f"UTQ MoE experts module {experts_pfx!r} (mapped to {mapped_default!r}) not found in model skeleton"
            )
        mod_path, target_mod = resolved
        if should_skip_fn is not None and mod_path != mapped_default and should_skip_fn(mod_path, experts_pfx):
            continue
        _, gate_info = grp["gate_proj" if "gate_proj" in grp else "w1"]
        shard_rel = str(gate_info["shard"])
        shard_p = require_safe_rel_path(mdir, shard_rel, "utq moe shard") if contain_shards else (mdir / shard_rel)
        orig_sh = gate_info.get("orig_shape")
        if isinstance(orig_sh, list) and len(orig_sh) == 3:
            orig_h, orig_i = int(orig_sh[2]), int(orig_sh[1])
        else:
            orig_h, orig_i = None, None
        act_mode, swiglu_limit, linear_beta = resolve_activation_fn(experts_pfx, gate_info)
        moe_kw: dict[str, Any] = {
            "bpw_x2": 0,
            "codebook_id": 0xFFFFFFFF,
            "orig_hidden": orig_h,
            "orig_intermediate": orig_i,
            "act_mode": act_mode,
            "swiglu_limit": swiglu_limit,
            "linear_beta": linear_beta,
        }
        if prefill_threshold is not None:
            moe_kw["prefill_threshold"] = int(prefill_threshold)
        if prefill_mode is not None:
            moe_kw["prefill_mode"] = int(prefill_mode)
        moe_mod = moe_cls.from_cuda_shard(
            cuda_rt,
            layer_idx=moe_layer_indices[experts_pfx],
            shard_path=shard_p,
            **moe_kw,
        )
        is_ml = bool(mod_list_cls) and isinstance(target_mod, mod_list_cls)
        _validate_moe_target(experts_pfx, target_mod, moe_mod, is_ml)
        set_submodule(model, mod_path, moe_mod)
        if is_ml and patch_modulelist_fn is not None and "." in mod_path:
            parent_mod = get_submodule(model, mod_path.rsplit(".", 1)[0])
            if parent_mod is not None:
                patch_modulelist_fn(parent_mod, moe_mod, hf_cfg)
        if on_replaced is not None:
            on_replaced(experts_pfx, mod_path, grp)


def bind_tied_lm_head(
    model: Any,
    mdir: pathlib.Path,
    tied_embed_entry: tuple[str, dict[str, Any]],
    *,
    cuda_rt: Any,
    map_name: Callable[[str], str],
    get_submodule: Callable[[Any, str], Any | None],
    set_submodule: Callable[[Any, str, Any], None],
    linear_cls: type,
    embed_cls: type,
    prefill_threshold: int | None = None,
    device: Any = None,
    out_dtype: Any = None,
    contain_shards: bool = True,
) -> bool:
    """Bind `lm_head` to a tied UTQ embedding handle (reusing CUDA handle zero-copy when loaded)."""
    lm_mod = get_submodule(model, "lm_head")
    if lm_mod is None or isinstance(lm_mod, linear_cls):
        return False
    epfx, einfo = tied_embed_entry
    shard_rel = str(einfo["shard"])
    eshard = require_safe_rel_path(mdir, shard_rel, "utq tied lm_head shard") if contain_shards else (mdir / shard_rel)
    emb = get_submodule(model, map_name(epfx))
    if cuda_rt is not None:
        if isinstance(emb, embed_cls) and emb._runtime is cuda_rt and emb._proj_handle >= 0:
            if cuda_rt.has_roofline_dense_api:
                cuda_rt.ensure_dequant_workspace(min_elems=32 * emb.padded_d)
            head_mod = linear_cls(
                in_features=emb.embedding_dim,
                out_features=emb.num_embeddings,
                padded_in=emb.padded_d,
                padded_out=emb.padded_v,
                rate_x2=emb.rate_x2,
                codebook_id=emb.codebook_id,
                runtime=cuda_rt,
                proj_handle=emb._proj_handle,
                prefill_threshold=prefill_threshold,
            )
        else:
            head_mod = linear_cls.from_cuda_shard(
                cuda_rt,
                eshard,
                epfx,
                rate_x2=int(einfo["bpw_x2"]),
                cb_id=int(einfo["codebook_id"]),
                orig_shape=einfo.get("orig_shape"),
                prefill_threshold=prefill_threshold,
            )
    elif isinstance(emb, embed_cls) and emb.weight is not None:
        head_mod = linear_cls(
            in_features=emb.embedding_dim,
            out_features=emb.num_embeddings,
            rate_x2=int(einfo["bpw_x2"]),
            codebook_id=int(einfo["codebook_id"]),
            weight=emb.weight,
        )
    else:
        head_mod = linear_cls.from_shard(
            eshard,
            epfx,
            cb_id=int(einfo["codebook_id"]),
            orig_shape=einfo.get("orig_shape"),
            su_alias=einfo.get("signs_alias"),
            device=device,
            dtype=out_dtype,
        )
    set_submodule(model, "lm_head", head_mod)
    return True


__all__ = [
    "_pad_bf16_2d",
    "assert_cuda_device_match",
    "bind_tied_lm_head",
    "build_fused_dense_plan",
    "code_to_dtype",
    "default_dense_prefill_mode",
    "default_moe_prefill_mode",
    "default_moe_prefill_threshold",
    "default_prefill_threshold",
    "dtype_to_code",
    "materialize_embedding_requested",
    "require_cuda_compute_capability",
    "resolve_cuda_device_id",
    "swap_hf_moe_modules",
    "verify_shard_metadata",
]
