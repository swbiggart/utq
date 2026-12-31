# SPDX-License-Identifier: Apache-2.0
"""Check the live oMLX call surfaces used by the optional adapters."""
from __future__ import annotations

import functools
import inspect
import re
from typing import Any


class ContractError(ValueError):
    def __init__(self, message: str, *, core: bool = False):
        super().__init__(message)
        self.core = core


def supported_version(version: str) -> bool:
    """Accept stable releases, post releases and local builds from 0.8.7 onward."""
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?(?:\+[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*)?", str(version))
    return bool(match and tuple(map(int, match.groups())) >= (0, 8, 7))


def check_call(fn: Any, count: int, *keywords: str) -> None:
    """Require a synchronous callable accepting the actual positional and keyword arguments."""
    try:
        if isinstance(fn, functools._lru_cache_wrapper):
            fn = fn.__wrapped__
        if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
            raise TypeError("expected a synchronous callable")
        inspect.signature(fn, follow_wrapped=False).bind(*([None] * count), **dict.fromkeys(keywords))
    except (TypeError, ValueError) as exc:
        raise ContractError(f"incompatible {getattr(fn, '__qualname__', fn)}: {exc}") from exc


def loader_matches(fn: Any) -> bool:
    try:
        if hasattr(fn, "__signature__") or hasattr(fn, "__wrapped__"):
            return False
        check_call(fn, 1, "is_vlm")
        params = inspect.signature(fn).parameters
        return (next(iter(params)) == "model_name" and "is_vlm" in params
                and params["model_name"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                and params["is_vlm"].default is inspect.Parameter.empty
                and params["is_vlm"].kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
    except (ContractError, StopIteration):
        return False


def check_runtime(lang: Any, router: Any) -> Any:
    """Validate the paired decoder/residual API and return its live verifier."""
    try:
        if hasattr(lang, "_VERIFIER"):
            verifier = lang._VERIFIER
            check_call(lang.Qwen4ExpDecoderLayer.__call__, 6, "target_verify", "write")
            check_call(lang.Qwen4ExpGatedResidual.__call__, 4)
        else:
            verifier = lang._QWEN4_BATCH_INVARIANT_FORWARD
            check_call(lang.Qwen4ExpDecoderLayer.__call__, 6)
            check_call(lang.Qwen4ExpGatedResidual.__call__, 2)
        check_call(lang.Qwen3_5MoeSparseMoeBlock.__call__, 2)
        if hasattr(lang, "Qwen4ExpSparseMoeBlock"):
            check_call(lang.Qwen4ExpSparseMoeBlock.__call__, 2)
        check_call(lang.LanguageModel.__call__, 2, "inputs_embeds", "mask", "cache", "skip_logits")
        verify = type(verifier)._feed_forward
        check_call(verify, 3)
        if hasattr(verify, "__wrapped__"):
            if not getattr(verify, "_omlx_sg8_swiglu", False):
                raise ContractError("unknown speculative verifier wrapper")
            check_call(verify.__wrapped__, 3)
        check_call(verifier._linear, 2)
        check_call(router.router_gemv, 1)
        check_call(router.softmax_topk_rows, 2)
        check_call(router.fused_moe_combine, 4)
        return verifier
    except AttributeError as exc:
        raise ContractError(str(exc)) from exc


def check_ds41(mods: dict[str, Any], *, fused: bool) -> None:
    """Probe mandatory hooks separately so optional decode drift only disables fusion."""
    try:
        check_call(mods["config"].ModelConfig.from_dict, 1)
        check_call(mods["model"].Model, 1)
        check_call(mods["language"].MoE.__call__, 4, "routing")
        check_call(mods["head"].project_logits, 2)
        check_call(mods["decode_fused"].supported, 2)
        check_call(mods["loading"].set_module, 3)
        check_call(mods["processing"].Processor, 2)
        conv, storage = mods["convert"], mods["storage"]
        check_call(conv.mapped, 1)
        check_call(conv.source_quantization_spec, 2)
        check_call(conv.repack_weight, 5, "bias", "bias_dtype", "spec")
        check_call(storage.TensorFile, 1)
        check_call(storage.decode_array, 2)
        check_call(storage.DiskEngramEmbedding, 4, "bias_key", "bits", "group_size")
        check_call(storage.EngramPrefetch, 0)
        check_call(mods["quantization"].quantize_activation, 1)
        if not callable(mods["quantization"].QuantizedProjection):
            raise ContractError("missing QuantizedProjection")
    except (AttributeError, KeyError, ContractError) as exc:
        raise ContractError(f"incompatible DeepSeek-V4.1 loader: {exc}", core=True) from exc
    if not fused:
        return
    try:
        decode, moe, nax = mods["decode_fused"], mods["decode_moe"], mods["decode_nax"]
        for name, count in (
            ("_woa_mxfp8", 1), ("_fused_projection", 1), ("decode_block", 7), ("decode_attention", 8),
            ("_qa_kv_nb", 5), ("_q_nb", 8), ("_out_nb", 6), ("_ffn_nb", 4), ("draft_block_nb", 5),
            ("rope_activation", 3), ("_cos_sin", 3), ("_cos_sin_nb", 3), ("attn_mid", 6), ("attn_mid_nb", 6),
            ("attention_core", 11), ("hc_post", 5), ("hc_post_nb", 5), ("woa_nb", 4),
        ):
            check_call(getattr(decode, name), count)
        for fn in (decode.mix, decode.mix_nb):
            check_call(fn, 5)
            check_call(fn, 5, "sub", "post", "comb")
        check_call(decode.gemv_fp8_nb, 2, "mma")
        check_call(decode.window_attention_bq, 8, "win_offs", "window")
        check_call(decode.DL.kernel, 1)
        check_call(mods["quantization"].pack_activation, 1)
        check_call(moe.weight_format, 1)
        check_call(moe.route, 3)
        check_call(moe._gate, 3, "xq_dtype")
        check_call(moe._const, 1)
        check_call(moe._route_kernel, 0)
        check_call(moe.use_mma, 1)
        check_call(nax.nax_enabled, 0)
        check_call(nax.format_supported, 3)
        check_call(nax.woa_nax, 4, "quantize")
        check_call(nax.shared_up_nax, 4)
        check_call(nax.shared_down_nax, 4)
        if not hasattr(moe, "MXFP4") or not isinstance(nax.MAX_ROWS, int):
            raise ContractError("missing shared-expert format or row limit")
    except (AttributeError, KeyError, ContractError) as exc:
        raise ContractError(f"incompatible DeepSeek-V4.1 fused decode: {exc}") from exc
