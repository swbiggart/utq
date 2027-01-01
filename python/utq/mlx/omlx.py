# SPDX-License-Identifier: Apache-2.0
"""Process-local oMLX custom loader with optional contract-checked acceleration."""
from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar
import functools
import inspect
import logging
import os
from pathlib import Path
import sys
import weakref
from typing import Any

from .._core.env import env_bool, env_str, temporary_env
from . import aux_bind as _aux_bind, aux_quant as _aux
from . import ple_int8 as _ple_int8
from ._state import _STANDALONE_FAST_PATHS
from .omlx_contracts import ContractError, check_call, check_runtime as _check_runtime
from .omlx_contracts import loader_matches as _matches, supported_version

_is_int8_linear = _aux_bind.is_int8_linear
_is_dense_bf16_residual = _aux_bind.is_dense_bf16_residual

_LOG = logging.getLogger("omlx.utq")


def _resident_table(lang: Any, layers: Any, mx: Any, nn: Any) -> Any:
    """Prepare opt-in device lookup. The FP8 payload is kept in its original representation."""
    from . import OffloadedFP8NGramEmbedding

    if env_str("UTQ_OMLX_RESIDENT_PLE") != "1":
        return None
    embedding = layers[1].ple.ple_embedding.ngram_embedding
    if type(embedding) is not lang.ShardedEmbedding:
        raise ValueError("resident PLE needs oMLX SSD offload disabled and unfused FP8 shards")
    shards = embedding.shards
    resident_types = (_aux._RESIDENT_NF4_CLS, _ple_int8._RESIDENT_INT8_CLS)
    grouped_types = (*resident_types, _aux._OFFLOADED_NF4_CLS, _ple_int8._OFFLOADED_INT8_CLS)
    if type(getattr(embedding, "fused", None)) in resident_types or all(type(s) in grouped_types for s in shards):
        return None  # UTQ_MLX_RESIDENT_PLE selects residency at load time.
    if getattr(embedding, "fused", None) is not None:
        raise ValueError("resident PLE needs oMLX SSD offload disabled and unfused FP8 shards")
    check_call(lang.ShardedEmbedding.__call__, 2, "column_ranges")
    if len(shards) != 128 or any(type(shard) is not OffloadedFP8NGramEmbedding for shard in shards):
        raise ValueError("expected 128 FP8 PLE shards")
    size = sum(shard._rows.nbytes for shard in shards)
    budget = mx.device_info()["max_recommended_working_set_size"]
    if 2 * size + mx.get_active_memory() + 8 * 1024**3 > budget:
        raise ValueError("insufficient working set for resident PLE and temporary copy")
    scale = shards[0]._scale
    if any(shard._scale.item() != scale.item() for shard in shards):
        raise ValueError("expected shared FP8 scale")

    class ResidentFP8(nn.Module):
        def __init__(self):
            super().__init__()
            self.rows = mx.concatenate([mx.array(shard._rows) for shard in shards])
            self.scale = scale
            mx.eval(self.rows)
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            mx.clear_cache()

        def __call__(self, indices):
            return mx.from_fp8(mx.take(self.rows, indices, axis=0), dtype=mx.bfloat16) * self.scale

    table = ResidentFP8()
    sample = mx.array(embedding.shard_offsets[:-1], dtype=mx.int64)
    if not mx.array_equal(embedding(sample), table(sample) * embedding.weight_scale).item():
        raise ValueError("resident PLE lookup mismatch")
    return embedding, table


def _gdn_plans(lang: Any, layers: Any, mx: Any, linear_type: type) -> list[Any]:
    """Seed oMLX's checked per-layer caches with UTQ input projections and dense gates."""
    import omlx

    # The private tuples have no named fields or layout capability to inspect.
    if getattr(omlx, "__version__", None) not in ("0.8.7", "0.8.8"):
        return []
    from omlx.patches import qwen35_gdn_prework as gdn, row_exact_gemv

    from .exact_verify import utq_exact_verify_linears

    check_call(gdn._qwen4_gdn_geometry_ok, 1)
    check_call(gdn._canonical_dense_projection, 4)
    check_call(row_exact_gemv.linear, 2)

    plans = []
    for layer in layers:
        if not layer.is_linear:
            continue
        m = layer.linear_attn
        if not gdn._qwen4_gdn_geometry_ok(m):
            raise ValueError("unexpected GDN geometry")
        dtype = m.conv1d.weight.dtype
        projections = (m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a)
        out = m.out_proj
        if (any(type(p) is not linear_type or p.in_features != m.hidden_size or p.out_features != n
                for p, n in zip(projections[:2], (m.conv_dim, m.value_dim)))
                or not all(gdn._canonical_dense_projection(p, m.num_v_heads, dtype, m.hidden_size)
                           for p in projections[2:])
                or not (gdn._canonical_dense_projection(out, m.hidden_size, dtype, m.value_dim)
                        or _aux_bind.is_int8_linear(out, (m.hidden_size, m.value_dim)))):
            raise ValueError("unexpected GDN projections")
        common = (
            m.conv1d.weight, mx.array(m.head_k_dim**-0.5, dtype=dtype),
            m.A_log, m.dt_bias, m.norm.weight, mx.array(m.norm.eps, dtype=mx.float32),
        )
        geometry = (m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim)
        decode = (projections, None, *common, out, *geometry, None, None, None)
        gate_weight = mx.concatenate([p.weight for p in projections[2:]], axis=0)
        mx.eval(gate_weight)

        def gates(x, w=gate_weight):
            # Small dense gates use the one-row matvec even inside a verify window.
            return mx.concatenate([x[:, i:i+1] @ w.T for i in range(x.shape[1])], axis=1)

        def out_rows(x, proj=out):
            y = proj(x) if _aux_bind.is_int8_linear(proj) else row_exact_gemv.linear(proj.weight, x)
            return y if y is not None else mx.concatenate([proj(x[:, i:i+1]) for i in range(x.shape[1])], axis=1)

        def in_rows(x, pair=projections[:2], gate=gates):
            qkv, z = utq_exact_verify_linears(mx, list(pair), x)
            return qkv, z, gate(x)

        def in_batch(x, projs=projections):
            return projs[0](x), projs[1](x), mx.concatenate([p(x) for p in projs[2:]], axis=-1)

        verify = (mx.compile(in_rows), out_rows, *common, *geometry, in_batch, out)
        plans.append((m, decode, verify))
    if plans:
        m0, _dec0, ver0 = plans[0]
        dt0 = m0.conv1d.weight.dtype
        x0 = (mx.arange(2 * m0.hidden_size) % 31 - 15).astype(dt0).reshape(1, 2, m0.hidden_size)
        v0 = (mx.arange(2 * m0.value_dim) % 31 - 15).astype(dt0).reshape(1, 2, m0.value_dim)
        qkv_v, z_v, ga_v = ver0[0](x0)
        qkv_d = mx.concatenate([m0.in_proj_qkv(x0[:, i:i + 1]) for i in (0, 1)], axis=1)
        z_d = mx.concatenate([m0.in_proj_z(x0[:, i:i + 1]) for i in (0, 1)], axis=1)
        ga_d = mx.concatenate(
            [mx.concatenate([m0.in_proj_b(x0[:, i:i + 1]), m0.in_proj_a(x0[:, i:i + 1])], axis=-1) for i in (0, 1)],
            axis=1,
        )
        out_v = ver0[1](v0)
        out_d = mx.concatenate([m0.out_proj(v0[:, i:i + 1]) for i in (0, 1)], axis=1)
        if not all(mx.array_equal(a, b).item() for a, b in ((qkv_v, qkv_d), (z_v, z_d), (ga_v, ga_d), (out_v, out_d))):
            _LOG.warning("UTQ GDN verify probe disagreed with decode projections; skipping GDN plans.")
            return []
    return plans


class _VerifyMoE:
    """Only the checked, instance-local replacement implements this marker."""


def _hook_verifier(verifier: Any) -> Any:
    # The verifier reads switch_mlp directly, bypassing the block's __call__.
    # Keep the class and all other models on their existing implementations.
    if getattr(verifier._feed_forward, "_utq_verify", None) is _VerifyMoE:
        return
    if "_feed_forward" in vars(verifier):
        raise ContractError("unexpected instance verifier")

    def dispatch(feed_forward, x):
        if isinstance(feed_forward, _VerifyMoE):
            switch = (
                feed_forward["switch_mlp"]
                if isinstance(feed_forward, dict)
                else getattr(feed_forward, "switch_mlp", None)
            )
            if getattr(switch, "plan", None) is not None:
                result = feed_forward._small(x)
                if result is not None:
                    return result
        return type(verifier)._feed_forward(verifier, feed_forward, x)

    def restore():
        if vars(verifier).get("_feed_forward") is dispatch:
            del verifier._feed_forward

    dispatch._utq_verify = _VerifyMoE
    verifier._feed_forward = dispatch
    return restore


def _install(model: Any) -> Any:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp import language as lang
    from omlx.patches import live_rows, qwen35_moe_router as router

    from omlx.patches.module_cache import cached_per_module

    from . import UTQMLXLinear, UTQMLXPerExpertSwitchGLU, UTQMLXSwitchGLU
    from .dual_rate import DualRate
    from .exact_verify import _prefill_aware_model
    from .multi_rate import MultiRate
    from .omlx_route import ExactSharedExpertPlan, routed_plan, verifier_topk
    from .shared_expert import SharedExpertPlan, _probe_matches

    verifier = _check_runtime(lang, router)
    legacy_residual = hasattr(lang, "_VERIFIER")
    lm = model.language_model
    if type(lm) is not lang.LanguageModel:
        raise ValueError("unexpected Qwen4 language model")
    check_call(live_rows.paused, 0)
    check_call(cached_per_module, 3, "depth")
    exact_rows = ContextVar("omlx_exact_rows", default=True)

    layers = lm.model.layers
    if len(layers) != 40 or type(lm.lm_head) is not UTQMLXLinear:
        raise ValueError("expected Qwen4 MoE with UTQ output head")
    linears = [m for _, m in lm.named_modules() if type(m) is UTQMLXLinear]
    if len(linears) != 221:
        raise ValueError("unexpected Qwen4 UTQ projection inventory")
    block_types = (lang.Qwen3_5MoeSparseMoeBlock, getattr(lang, "Qwen4ExpSparseMoeBlock", None))
    block_type = type(layers[0].mlp)
    if block_type not in block_types:
        raise ValueError("unexpected Qwen4 sparse block")
    composed = block_type.__call__
    shared_type = SharedExpertPlan if legacy_residual else ExactSharedExpertPlan

    class Routed(nn.Module):
        # No projection handles: oMLX's affine gather path cannot consume UTQ shards.
        def __init__(self, switch, top_k):
            super().__init__()
            self.original = switch
            self.plan = routed_plan(switch, top_k) if type(switch) is UTQMLXPerExpertSwitchGLU else None

        def __call__(self, x, indices):
            plan = self.plan
            if plan is not None and plan.matches(self.original):
                return plan.run(self.original, x, indices, exact_rows=exact_rows.get() and x.shape[1] <= 8)
            return self.original(x, indices)

    class UTQTrellisMoE(block_type, _VerifyMoE):
        # Preserve the verifier's switch_mlp contract for all fallback paths.
        def __init__(self, block):
            nn.Module.__init__(self)
            self.top_k = 8
            self.num_experts = 256
            self.norm_topk_prob = True
            self.gate = block.gate
            self.shared_expert = block.shared_expert
            self.shared_expert_gate = block.shared_expert_gate
            self.switch_mlp = Routed(block.switch_mlp, block.top_k)
            self._shared_plan = (
                shared_type.try_create(block, UTQMLXLinear, nn.Linear)
                if self.switch_mlp.plan is not None and env_bool("UTQ_MLX_SHARED_FUSED", True)
                else None
            )
            self._router_weight_id = id(self.gate.weight)
            self._router = router.router_gemv(self.gate.weight)
            if self._router is None:
                raise ValueError("unsupported router geometry")

        def _build_route(self, *, use_shared: bool):
            ref = weakref.ref(self)

            def trace(x, *shared_w):
                # The draft length is a lazy per-request array. Never capture it in a cached graph.
                with live_rows.paused():
                    return ref()._route(x, shared_w if use_shared else None)

            return mx.compile(trace)

        def __call__(self, x):
            if x.shape == (1, 1, 2048):
                result = self._small(x)
                if result is not None:
                    return result
            return composed(self, x)

        def _small(self, x):
            if (x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 2048
                    or not 1 <= x.shape[1] <= 8 or x.dtype != mx.bfloat16 or not exact_rows.get()):
                return None
            switch = self["switch_mlp"]
            if id(self["gate"]["weight"]) != self._router_weight_id:
                return None
            if switch.plan is None:
                return self._route(x, None) if x.shape[1] == 1 else None
            if not switch.plan.matches(switch.original):
                return None
            splan = self._shared_plan
            if splan is not None and splan.matches(self):
                run = cached_per_module(self, "_utq_route_sh", lambda m: m._build_route(use_shared=True), depth=2)
                return run(x, *splan.live_weights(self))
            run = cached_per_module(self, "_utq_route", lambda m: m._build_route(use_shared=False), depth=2)
            return run(x)

        def _route(self, x, shared_w):
            if legacy_residual:
                routing = router.softmax_topk_rows(self._router(x), 8)
                if routing is None:
                    return composed(self, x)
                indices, scores = routing
            else:
                indices, scores = verifier_topk(mx, self._router(x), self.top_k)
            routed = self["switch_mlp"](x, indices)
            if (shared_w is not None and self._shared_plan is not None
                    and scores.dtype == routed.dtype == mx.bfloat16):
                return self._shared_plan.run(x, routed, scores, shared_w)
            shared = self["shared_expert"](x)
            gate = (self["shared_expert_gate"](x) if x.shape[1] == 1
                    else verifier._linear(self["shared_expert_gate"], x))
            result = router.fused_moe_combine(routed, scores, shared, gate)
            if result is not None:
                return result
            return (routed * scores[..., None]).sum(axis=-2) + mx.sigmoid(gate) * shared

    class UTQResidual(lang.Qwen4ExpGatedResidual):
        """Trace the checked hyper-connection after its first eager kernel validation."""

        def __call__(self, hyper_input, target_verify=False, write=None):
            extra = (target_verify, write) if legacy_residual else ()
            if (hyper_input.ndim != 3 or hyper_input.shape[0] != 1 or hyper_input.dtype != mx.bfloat16
                    or not 1 <= hyper_input.shape[1] <= (8 if target_verify else 1)
                    or not exact_rows.get()):
                return super().__call__(hyper_input, *extra)
            slot = "_utq_hc_verify" if target_verify else "_utq_hc_decode"
            cache = cached_per_module(self, slot, lambda _: {})
            pending = write is not None
            run = cache.get(pending)
            if run is None:
                result = super().__call__(hyper_input, *extra)
                ref = weakref.ref(self)

                def step(x, *args):
                    with live_rows.paused():
                        extra = (target_verify, args or None) if legacy_residual else ()
                        return lang.Qwen4ExpGatedResidual.__call__(ref(), x, *extra)

                cache[pending] = mx.compile(step)
                return result
            return run(hyper_input, *(write or ()))

    residuals = [module for layer in layers
                 for module in (layer.attn_hyper_connection, layer.mlp_hyper_connection)]
    if any(type(module) is not lang.Qwen4ExpGatedResidual for module in residuals):
        raise ValueError("unexpected Qwen4 residual module")
    residuals = [
        module for module in residuals
        if _aux_bind.is_dense_bf16_residual(module, nn, mx)
        and not (legacy_residual and _aux_bind.is_int8_linear(getattr(module, "input_mix_weight_down", None)))
    ]
    replacements = []
    for layer in layers:
        block = layer.mlp
        if (type(layer) is not lang.Qwen4ExpDecoderLayer or type(block) is not block_type
                or type(block.switch_mlp) not in (UTQMLXPerExpertSwitchGLU, UTQMLXSwitchGLU)
                or block.top_k != 8 or block.num_experts != 256 or not block.norm_topk_prob
                or type(block.gate) is not nn.Linear or "bias" in block.gate
                or block.gate.weight.shape != (256, 2048) or block.gate.weight.dtype != mx.bfloat16):
            raise ValueError("unexpected Qwen4 router or expert layout")
        replacements.append((layer, block, UTQTrellisMoE(block).eval()))

    # Validate each routed and shared template before publishing.
    tested_shared = set()
    dual_layers = multi_layers = 0
    shared_layers = 0
    for _, original, replacement in replacements:
        plan = replacement.switch_mlp.plan
        if plan is not None:
            if not plan.matches(original.switch_mlp):
                raise ValueError("stale routed MoE plan")
            plan.verify_once(original.switch_mlp)
            dual_layers += isinstance(plan, DualRate)
            multi_layers += isinstance(plan, MultiRate)
        splan = replacement._shared_plan
        if splan is not None:
            skey = splan.template
            if skey not in tested_shared:
                tested_shared.add(skey)
                splan.verify(original)
            else:
                splan.verify_shared(original)
            shared_layers += 1
    # A compatible Python signature alone cannot establish route ordering,
    # score normalization or the scalar gate convention.
    _, original, candidate = replacements[0]
    probe = ((mx.arange(2048) % 31 - 15) * 0.0625).astype(mx.bfloat16).reshape(1, 1, 2048)
    ref = original(probe)
    got = candidate._small(probe)
    if got is None or not _probe_matches(mx, got, ref):
        raise ValueError("oMLX routed MoE probe disagrees with the original block")
    plans = _gdn_plans(lang, layers, mx, UTQMLXLinear)
    resident = _resident_table(lang, layers, mx, nn)

    # Nothing touches the original model until every layer passes validation.
    hc_swaps: list[tuple[Any, str, Any]] = []
    try:
        # Only the legacy fused residual consumes affine weights. Preserve native int8 rounding otherwise.
        if legacy_residual:
            hc_swaps = _aux_bind.promote_omlx_int8_hc(lm.model, mx, nn)
        for module in residuals:
            module.__class__ = UTQResidual
        for layer, _, replacement in replacements:
            layer["mlp"] = replacement
        for linear in linears:
            linear._exact_rows = exact_rows
        lm.__class__ = _prefill_aware_model(lang.LanguageModel, exact_rows)
        if resident is not None:
            embedding, table = resident
            embedding.fused = table
            _LOG.info("UTQ resident FP8 PLE active")

        for module, decode, verify in plans:
            cached_per_module(module, "_omlx_qwen4_decode_plan", lambda _, plan=decode: plan)
            cached_per_module(module, "_omlx_qwen4_verify_plan", lambda _, plan=verify: plan)
        restore = _hook_verifier(verifier) if dual_layers or multi_layers else None
    except Exception:
        for mod, attr, old in reversed(hc_swaps):
            mod[attr] = old
        for module, _, _ in plans:
            vars(module).pop("_omlx_qwen4_decode_plan", None)
            vars(module).pop("_omlx_qwen4_verify_plan", None)
        for module in residuals:
            module.__class__ = lang.Qwen4ExpGatedResidual
        lm.__class__ = lang.LanguageModel
        if resident is not None:
            resident[0].pop("fused", None)
        for layer, block, _ in replacements:
            layer["mlp"] = block
        for linear in linears:
            linear._exact_rows = False
        raise
    i8_st, n4_st = getattr(model, "_utq_int8_ple_stats", None), getattr(model, "_utq_nf4_ple_stats", None)
    ple_mode = (
        "resident_fp8" if (resident is not None or getattr(model, "_utq_fp8_ple_resident", False))
        else ("resident_int8" if i8_st.get("resident") else "mmap_int8") if isinstance(i8_st, dict) and i8_st
        else ("resident_nf4" if n4_st.get("resident") else "mmap_nf4") if isinstance(n4_st, dict) and n4_st
        else "default"
    )
    has_res = ple_mode.startswith("resident_")
    _set_install_stats(
        fused_enabled=True, layers=len(layers), dual_layers=dual_layers, multi_layers=multi_layers,
        gdn_plans=len(plans), exact_linears=len(linears), resident_ple=has_res,
        shared_fused=shared_layers == len(layers), hc_promoted=len(hc_swaps), ple_mode=ple_mode, skip_reason=None,
    )
    _LOG.info(
        "UTQ Qwen4 oMLX fusion active on %d layers (%d dual, %d multi, %d GDN, %d exact, "
        "resident_ple=%s, shared_fused=%s, hc_promoted=%d, ple_mode=%s)",
        len(layers), dual_layers, multi_layers, len(plans), len(linears),
        has_res, shared_layers == len(layers), len(hc_swaps), ple_mode,
    )
    return restore


_LAST_INSTALL_STATS: dict[str, Any] = {}


def _set_install_stats(**kwargs: Any) -> None:
    _LAST_INSTALL_STATS.clear()
    _LAST_INSTALL_STATS.update(kwargs)


def get_omlx_install_stats() -> dict[str, Any]:
    """Return a copy of the most recent UTQ oMLX fusion install telemetry."""
    return dict(_LAST_INSTALL_STATS)


def _is_trusted_dir(name: str | Path) -> bool:
    entries = (env_str("UTQ_OMLX_TRUST_DIR") or "").split(os.pathsep)
    target = Path(name).resolve()
    return any(Path(entry.strip()).expanduser().resolve() == target for entry in entries if entry.strip())


def _is_help_request(arguments: list[str]) -> bool:
    options = arguments[:arguments.index("--")] if "--" in arguments else arguments
    return any(arg in ("-h", "--help") for arg in options)


def _adapter(version: str, original: Any, hooks: ExitStack | None = None) -> Any:
    requested = env_bool("UTQ_OMLX_FUSED", True)
    disabled: dict[str, str] = {}

    def disable(family: str, reason: Any) -> None:
        if family not in disabled:
            disabled[family] = str(reason)
            _LOG.warning("UTQ oMLX fusion disabled for %s (%s).", family, reason)
        _set_install_stats(fused_enabled=False, skip_reason=disabled[family])

    compatible = _matches(original)
    enabled = requested and supported_version(version) and compatible
    signature = inspect.signature(original) if compatible else None
    if not enabled:
        _set_install_stats(fused_enabled=False, skip_reason="incompatible loader" if requested else "UTQ_OMLX_FUSED=0")

    @functools.wraps(original)
    def dispatch(*args: Any, **kwargs: Any) -> Any:
        if signature is not None:
            try:
                supplied = signature.bind(*args, **kwargs).arguments
            except TypeError:
                return original(*args, **kwargs)
            for key in supplied.keys() - {"model_name", "is_vlm"}:
                default = signature.parameters[key].default
                value = supplied[key]
                if value is default:
                    continue
                try:
                    if type(value) is type(default) and (value == default) is True:
                        continue
                except (TypeError, ValueError, RuntimeError):
                    pass
                return original(*args, **kwargs)
            name, is_vlm = supplied["model_name"], supplied["is_vlm"]
        elif len(args) <= 1 and "is_vlm" in kwargs:
            name, is_vlm = args[0] if args else kwargs.get("model_name"), kwargs["is_vlm"]
        else:
            return original(*args, **kwargs)
        if not isinstance(name, (str, Path)) or not (Path(name) / "utq_config.json").is_file():
            return original(*args, **kwargs)
        if is_vlm:
            from . import omlx_ds41
            if omlx_ds41.is_ds41_checkpoint(name):
                fused = enabled and "DeepSeek-V4.1" not in disabled
                if requested and not fused:
                    disable("DeepSeek-V4.1", f"unverified oMLX {version} loader")
                try:
                    return omlx_ds41.load_omlx_deepseek_v41(name, version=version, fused=fused, hooks=hooks)
                except ContractError as exc:
                    disable("DeepSeek-V4.1", exc)
                    if fused and not exc.core:
                        try:
                            return omlx_ds41.load_omlx_deepseek_v41(name, version=version, fused=False, hooks=hooks)
                        except ContractError as exc2:
                            disable("DeepSeek-V4.1", exc2)
        from . import load
        token = _STANDALONE_FAST_PATHS.set(not (is_vlm and enabled and "Qwen4" not in disabled))
        try:
            loaded = load(name, backend="mlx_vlm" if is_vlm else "mlx_lm", trust_remote_code=_is_trusted_dir(name))
        finally:
            _STANDALONE_FAST_PATHS.reset(token)
        config = getattr(loaded[0], "config", None)
        kind = config.get("model_type") if isinstance(config, dict) else getattr(config, "model_type", None)
        qwen4 = is_vlm and (kind or getattr(loaded[0], "model_type", None)) in ("qwen4_moe", "qwen4_exp")
        if qwen4 and requested and (not enabled or "Qwen4" in disabled):
            disable("Qwen4", f"unverified oMLX {version} loader")
        elif qwen4 and enabled:
            try:
                restore = _install(loaded[0])
                if restore is not None and hooks is not None:
                    hooks.callback(restore)
                return loaded
            except ContractError as exc:
                disable("Qwen4", exc)
            except Exception as exc:
                _set_install_stats(fused_enabled=False, skip_reason=str(exc))
                _LOG.warning("UTQ oMLX fusion skipped for %s (%s). Using stock utq.mlx.", Path(name).name, exc)
        else:
            _set_install_stats(fused_enabled=False, skip_reason="non-VLM model" if not is_vlm else "stock loader")
        if qwen4:
            from .exact_verify import _preserve_qwen4_prefill
            _preserve_qwen4_prefill(loaded[0])
        return loaded

    dispatch._utq_fused_enabled = enabled
    return dispatch


def serve(args: Any) -> int:
    """Invoke the installed CLI without editing its files or registering startup hooks."""
    from .ds41_engram_resolve import extract_omlx_engram_dir_arg
    saved, raw_args = sys.argv, list(args.arguments)
    if _is_help_request(raw_args):
        from omlx import cli
        try:
            sys.argv = ["omlx", "serve", *raw_args]
            return int(cli.main() or 0)
        finally:
            sys.argv = saved
    engram_dir, omlx_args = extract_omlx_engram_dir_arg(raw_args)
    import omlx
    try:
        from omlx.utils import model_loading
    except ImportError:
        model_loading = None
    with ExitStack() as hooks:
        if engram_dir is not None:
            hooks.enter_context(temporary_env({"UTQ_ENGRAM_DIR": str(Path(engram_dir).expanduser())}))
        original = getattr(model_loading, "maybe_load_custom_quantization", None)
        if callable(original):
            adapter = _adapter(getattr(omlx, "__version__", ""), original, hooks)
            model_loading.maybe_load_custom_quantization = adapter
            hooks.callback(setattr, model_loading, "maybe_load_custom_quantization", original)
            if getattr(adapter, "_utq_fused_enabled", False):
                from .kernels import _ultra_mlx_cmd_batch_defaults
                if (defaults := _ultra_mlx_cmd_batch_defaults(allow_in_omlx=True)):
                    hooks.enter_context(temporary_env(defaults))
        else:
            _LOG.warning("Missing oMLX custom loader. Leaving oMLX unchanged.")
        from omlx import cli
        sys.argv = ["omlx", "serve", *omlx_args]
        hooks.callback(setattr, sys, "argv", saved)
        return int(cli.main() or 0)
