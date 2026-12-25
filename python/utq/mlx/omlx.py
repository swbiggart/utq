# SPDX-License-Identifier: Apache-2.0
"""Explicit, process-local adapter for the oMLX 0.8.7/0.8.8 custom loader."""
from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar
import functools
import hashlib
import inspect
import logging
import os
from pathlib import Path
import sys
import weakref
from typing import Any

from .._core.env import env_bool, env_str, temporary_env
from . import aux_bind as _aux_bind, aux_quant as _aux
from ._state import _STANDALONE_FAST_PATHS

_is_int8_linear = _aux_bind.is_int8_linear
_is_dense_bf16_residual = _aux_bind.is_dense_bf16_residual

_LOG = logging.getLogger("omlx.utq")
_SUPPORTED_VERSIONS = frozenset({"0.8.7", "0.8.8"})
_LOADER = "d0642aecde58c2e510fac3aed7ebe8972539661eb0716a051d7bdbebe3e8c6b2"


class _PinError(ValueError):
    """Raised when oMLX version, loader, or runtime hooks drift from the pinned surface."""


def _signature(fn: Any) -> str:
    sig = inspect.signature(fn, follow_wrapped=False)
    params = [p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()]
    return str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty))


def _check(fn: Any, signature: str, digest: str) -> None:
    """Pin source as well as live parameters. Reject decorated or rebound lookalikes."""
    if (_signature(fn) != signature or hasattr(fn, "__signature__") or hasattr(fn, "__wrapped__")
            or hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != digest):
        raise _PinError(f"unexpected {fn.__qualname__} signature or source")


def _check_runtime(lang: Any, router: Any) -> None:
    try:
        _check(lang.Qwen4ExpDecoderLayer.__call__,
               "(self, hidden_states, input_ids, mask, cache, position_ids, "
               "gdn_sink=None, target_verify=False, write=None, defer_write=False, attention_sink=None)",
               "f6443d46e875e5bff3977761e89976e85d63c0f63e2f43b7e7ee4ac35a3fe627")
        _check(lang.Qwen3_5MoeSparseMoeBlock.__call__, "(self, x)",
               "c082a65d7596f947024b93c23e38aa4f4419da641bc8c4977538e112c93e229f")
        verify = type(lang._VERIFIER)._feed_forward
        if hasattr(verify, "__wrapped__"):
            # DFlash and Lightning install one sg8 wrapper before loading the model.
            # getsource(function) unwraps it, so fingerprint the live code object too.
            wrapper = hashlib.sha256(inspect.getsource(verify.__code__).encode()).hexdigest()
            if (not getattr(verify, "_omlx_sg8_swiglu", False)
                    or hasattr(verify, "__signature__") or _signature(verify) != "(self, feed_forward, x)"
                    or wrapper != "04727deb4f2290c5b7b94f77ad9ea0182e1f00ab54c3514b7e0286861ec5c5e3"):
                raise _PinError("unexpected speculative verifier wrapper")
            verify = verify.__wrapped__
        _check(verify, "(self, feed_forward, x)",
               "c19fcc5153be4cbf8c45cd7ab44a7c8ecb1ca6d6df89ccfd1809e102a34ffa2a")
        _check(router.router_gemv, "(weight)", "4cfb816dea64419c35d02cf1284deb4c29fa192d0588b3f1a0be4d0d9757df06")
        _check(router.softmax_topk_rows, "(logits, top_k, max_rows=8)",
               "92c756676b957f867c5c932a98c54ebe233a18d6c88724ebcaab2c762003d413")
        _check(router.softmax_topk_row, "(logits, top_k)",
               "41c3c107f778923f67592300c4cdc6922f53bb4f9bcaff4f241987c959ff2f56")
        _check(router.fused_moe_combine, "(routed, scores, shared, gate)",
               "20574b931c703eaa675f961204586af9c9d27aa24d9447adc10b649c106f61ba")
    except AttributeError as exc:
        raise _PinError(str(exc)) from exc


def _resident_table(lang: Any, layers: Any, mx: Any, nn: Any) -> Any:
    """Prepare opt-in device lookup. The FP8 payload is kept in its original representation."""
    from . import OffloadedFP8NGramEmbedding

    if env_str("UTQ_OMLX_RESIDENT_PLE") != "1":
        return None
    embedding = layers[1].ple.ple_embedding.ngram_embedding
    if type(embedding) is not lang.ShardedEmbedding:
        raise ValueError("resident PLE needs oMLX SSD offload disabled and unfused FP8 shards")
    shards = embedding.shards
    if (type(getattr(embedding, "fused", None)) is _aux._RESIDENT_NF4_CLS
            or all(type(s) in (_aux._OFFLOADED_NF4_CLS, _aux._RESIDENT_NF4_CLS) for s in shards)):
        return None  # nf4_ple_gs64 residency is chosen at load time (UTQ_MLX_RESIDENT_PLE).
    if getattr(embedding, "fused", None) is not None:
        raise ValueError("resident PLE needs oMLX SSD offload disabled and unfused FP8 shards")
    _check(lang.ShardedEmbedding.__call__, "(self, indices, column_ranges=None)",
           "881209b3a08d5f5e3d3d0f0d4b8763c29cc8a136d4ac4fce2ef8027575de6a8a")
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
    from omlx.patches import live_rows, module_cache, qwen35_gdn_prework as gdn, row_exact_gemv

    from .exact_verify import utq_exact_verify_linears

    for mod, digest in (
        (lang, "7e5e613a0309573a51bd62d8cc27a1aad926a30c1b024afc1d2665fd99ebbc91"),
        (lang.hc_fused, "a1e069bd774174ae3f08601c040fee40941586043539ea6af80ea7c295ca8381"),
        (live_rows, "29a0cfbea164400b2b0c2362c467e4da53e9d5d83413a9b497d1739ae8bc13ae"),
        (row_exact_gemv, "625f772fea3fffef5d1a95c27479a3e03dc9f50fdba1eb121df301a547ed342d"),
        (module_cache, "0116332ad2aac18aa508146ebbb849541b6f539241ddaf06d4603feefb65c7f1"),
        (gdn, "b179e784c9ca4a8386d48011c876ab0b9850b6f1f3576485cbab89c183f3c5e6"),
    ):
        if hashlib.sha256(inspect.getsource(mod).encode()).hexdigest() != digest:
            raise _PinError("unexpected oMLX Qwen4 runtime source")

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
    """Only the pinned, instance-local replacement implements this marker."""


def _hook_verifier(verifier: Any) -> Any:
    # The verifier reads switch_mlp directly, bypassing the block's __call__.
    # Keep the class and all other models on their existing implementations.
    if getattr(verifier._feed_forward, "_utq_verify", None) is _VerifyMoE:
        return
    if "_feed_forward" in vars(verifier):
        raise _PinError("unexpected instance verifier")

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
    from .shared_expert import SharedExpertPlan

    _check_runtime(lang, router)
    lm = model.language_model
    if type(lm) is not lang.LanguageModel:
        raise ValueError("unexpected Qwen4 language model")
    _check(lang.LanguageModel.__call__, "(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs)",
           "d1ff4ff16ce7535deec24fceb6558ecbbfa4a8e35284bc64489f0180628eb1e0")
    exact_rows = ContextVar("omlx_exact_rows", default=True)

    layers = lm.model.layers
    if len(layers) != 40 or type(lm.lm_head) is not UTQMLXLinear:
        raise ValueError("expected Qwen4 MoE with UTQ output head")
    linears = [m for _, m in lm.named_modules() if type(m) is UTQMLXLinear]
    if len(linears) != 221:
        raise ValueError("unexpected Qwen4 UTQ projection inventory")
    block_type = lang.Qwen3_5MoeSparseMoeBlock
    composed = block_type.__call__

    class Routed(nn.Module):
        # No projection handles: oMLX's affine gather path cannot consume UTQ shards.
        def __init__(self, switch):
            super().__init__()
            self.original = switch
            self.plan = (DualRate(switch) if type(switch) is UTQMLXPerExpertSwitchGLU
                         and env_bool("UTQ_MLX_DUAL_RATE", True) else None)

        def __call__(self, x, indices):
            plan = self.plan
            if plan is not None and plan.matches(self.original):
                return plan.run(self.original, x, indices)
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
            self.switch_mlp = Routed(block.switch_mlp)
            self._shared_plan = (
                SharedExpertPlan.try_create(block, UTQMLXLinear, nn.Linear)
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
            routing = router.softmax_topk_rows(self._router(x), 8)
            if routing is None:
                return composed(self, x)
            indices, scores = routing
            routed = self["switch_mlp"](x, indices)
            if shared_w is not None and self._shared_plan is not None:
                return self._shared_plan.run(x, routed, scores, shared_w)
            shared = self["shared_expert"](x)
            gate = (self["shared_expert_gate"](x) if x.shape[1] == 1
                    else lang._VERIFIER._linear(self["shared_expert_gate"], x))
            result = router.fused_moe_combine(routed, scores, shared, gate)
            if result is not None:
                return result
            return (routed * scores[..., None]).sum(axis=-2) + mx.sigmoid(gate) * shared

    class UTQResidual(lang.Qwen4ExpGatedResidual):
        """Trace the pinned hyper-connection after its first eager kernel validation."""

        def __call__(self, hyper_input, target_verify=False, write=None):
            if (hyper_input.ndim != 3 or hyper_input.shape[0] != 1 or hyper_input.dtype != mx.bfloat16
                    or not 1 <= hyper_input.shape[1] <= (8 if target_verify else 1)
                    or not exact_rows.get()):
                return super().__call__(hyper_input, target_verify, write)
            slot = "_utq_hc_verify" if target_verify else "_utq_hc_decode"
            cache = cached_per_module(self, slot, lambda _: {})
            pending = write is not None
            run = cache.get(pending)
            if run is None:
                result = super().__call__(hyper_input, target_verify, write)
                ref = weakref.ref(self)

                def step(x, *args):
                    with live_rows.paused():
                        return lang.Qwen4ExpGatedResidual.__call__(ref(), x, target_verify, args or None)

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
        and not _aux_bind.is_int8_linear(getattr(module, "input_mix_weight_down", None))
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

    # Force lazy Metal compilation and validate every dual-rate & shared-expert template before publishing.
    tested = set()
    tested_shared = set()
    dual_layers = 0
    shared_layers = 0
    for _, original, replacement in replacements:
        plan = replacement.switch_mlp.plan
        if plan is not None:
            dual_layers += 1
            key = tuple(plan.template)
            if key not in tested:
                tested.add(key)
                plan.verify(original.switch_mlp)
        splan = replacement._shared_plan
        if splan is not None:
            skey = splan.template
            if skey not in tested_shared:
                tested_shared.add(skey)
                splan.verify(original)
            shared_layers += 1
    plans = _gdn_plans(lang, layers, mx, UTQMLXLinear)
    resident = _resident_table(lang, layers, mx, nn)

    # Nothing touches the original model until every layer passes validation.
    hc_swaps: list[tuple[Any, str, Any]] = []
    try:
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
        restore = _hook_verifier(lang._VERIFIER) if dual_layers else None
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
    has_res = resident is not None or bool((getattr(model, "_utq_nf4_ple_stats", None) or {}).get("resident"))
    _set_install_stats(
        fused_enabled=True, layers=len(layers), dual_layers=dual_layers, gdn_plans=len(plans),
        exact_linears=len(linears), resident_ple=has_res, shared_fused=shared_layers == len(layers), skip_reason=None,
    )
    _LOG.info(
        "UTQ Qwen4 oMLX fusion active on %d layers (%d dual-rate, %d GDN plans, %d exact linears, resident_ple=%s)",
        len(layers), dual_layers, len(plans), len(linears), has_res,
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
    raw = env_str("UTQ_OMLX_TRUST_DIR")
    if not raw:
        return False
    target = Path(name).resolve()
    for entry in raw.split(os.pathsep):
        cleaned = entry.strip()
        if cleaned and Path(cleaned).expanduser().resolve() == target:
            return True
    return False


def _is_help_request(arguments: list[str]) -> bool:
    for arg in arguments:
        if arg == "--":
            return False
        if arg in ("-h", "--help"):
            return True
    return False


def _adapter(version: str, original: Any, hooks: ExitStack | None = None) -> Any:
    enabled = env_bool("UTQ_OMLX_FUSED", True)
    warned = False

    def disable(reason: Any) -> None:
        nonlocal enabled, warned
        enabled = False
        _set_install_stats(fused_enabled=False, skip_reason=str(reason))
        if not warned:
            _LOG.warning("UTQ oMLX fusion disabled (%s). Using stock utq.mlx.", reason)
            warned = True

    if enabled:
        try:
            if version not in _SUPPORTED_VERSIONS:
                raise _PinError(f"expected oMLX 0.8.7/0.8.8, got {version}")
            _check(original, "(model_name, *, is_vlm)", _LOADER)
        except Exception as exc:
            disable(exc)
    else:
        _set_install_stats(fused_enabled=False, skip_reason="disabled via UTQ_OMLX_FUSED=0")

    @functools.wraps(original)
    def dispatch(*args: Any, **kwargs: Any) -> Any:
        name = args[0] if args else kwargs.get("model_name")
        if (not isinstance(name, (str, Path)) or len(args) > 1 or "is_vlm" not in kwargs
                or not (Path(name) / "utq_config.json").is_file()):
            return original(*args, **kwargs)
        is_vlm = kwargs["is_vlm"]
        if is_vlm:
            from . import omlx_ds41
            if omlx_ds41.is_ds41_checkpoint(name):
                try:
                    return omlx_ds41.load_omlx_deepseek_v41(name, version=version, fused=enabled, hooks=hooks)
                except _PinError as exc:
                    disable(exc)
                    if not getattr(exc, "core", False):
                        try:
                            return omlx_ds41.load_omlx_deepseek_v41(name, version=version, fused=False, hooks=hooks)
                        except _PinError as exc2:
                            disable(exc2)
        from . import load
        token = _STANDALONE_FAST_PATHS.set(False)
        try:
            loaded = load(name, backend="mlx_vlm" if is_vlm else "mlx_lm", trust_remote_code=_is_trusted_dir(name))
        finally:
            _STANDALONE_FAST_PATHS.reset(token)
        if is_vlm and enabled:
            try:
                restore = _install(loaded[0])
                if restore is not None and hooks is not None:
                    hooks.callback(restore)
            except _PinError as exc:
                disable(exc)
            except Exception as exc:
                _set_install_stats(fused_enabled=False, skip_reason=str(exc))
                _LOG.warning("UTQ oMLX fusion skipped for %s (%s). Using stock utq.mlx.", Path(name).name, exc)
        else:
            _set_install_stats(fused_enabled=False, skip_reason="non-VLM model" if not is_vlm else "fusion disabled")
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
    from omlx.utils import model_loading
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
