# SPDX-License-Identifier: Apache-2.0
"""Instance-local batching for MLX decode loops with explicit per-step async evaluations."""
from __future__ import annotations

import ast
from contextvars import ContextVar
import functools
import inspect
import textwrap
import types
from typing import Any

from ._state import _env_flag


class _BatchEval:
    """Proxy only the selected forward's mx binding. Nested calls keep their own pending arrays."""

    def __init__(self, mx: Any, stride: int):
        self.mx = mx
        self.stride = stride
        self.pending: ContextVar[list[Any]] = ContextVar("utq_pending_eval")

    def __getattr__(self, name: str) -> Any:
        return getattr(self.mx, name)

    def async_eval(self, value: Any) -> None:
        batch = self.pending.get()
        batch.append(value)
        if len(batch) == self.stride:
            self.mx.async_eval(*batch)
            batch.clear()


def _loop_kind(fn: Any) -> str | None:
    """Recognize one unconditional layer hint or short attention outputs joined by concatenate."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, SyntaxError, TypeError):
        return None
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "async_eval"]
    if len(calls) != 1 or not isinstance(calls[0].value, ast.Name) or calls[0].value.id != "mx":
        return None
    for loop in (node for node in ast.walk(tree) if isinstance(node, ast.For)):
        for stmt in loop.body:
            guarded = isinstance(stmt, ast.If)
            if guarded and len(stmt.body) == 1:
                stmt = stmt.body[0]
            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                continue
            call = stmt.value
            if (call.func is not calls[0] or len(call.args) != 1 or call.keywords
                    or not isinstance(call.args[0], ast.Name)):
                continue
            if not guarded and any(isinstance(n, ast.Attribute) and n.attr == "layers" for n in ast.walk(loop.iter)):
                return "layers"
            if {"append", "concatenate", "range"} <= set(fn.__code__.co_names):
                return "attention"
    return None


def _batched_forward(fn: Any, mx: Any, stride: int, max_tokens: int) -> Any:
    if (not inspect.isfunction(fn) or fn.__globals__.get("mx") is not mx or hasattr(fn, "__wrapped__")
            or fn.__code__.co_argcount < 2 or "async_eval" not in fn.__code__.co_names):
        return None
    kind = _loop_kind(fn)
    if kind is None:
        return None
    proxy = _BatchEval(mx, stride)

    class ForwardGlobals(dict):
        def __missing__(self, key: str) -> Any:
            return fn.__globals__[key]

    bindings = ForwardGlobals(mx=proxy, __builtins__=fn.__globals__.get("__builtins__", __builtins__))
    local = types.FunctionType(fn.__code__, bindings, fn.__name__, fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    first = fn.__code__.co_varnames[1]

    @functools.wraps(fn)
    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        source = args[0] if args else kwargs.get(first)
        if source is None:
            source = kwargs.get("inputs_embeds")
        shape = getattr(source, "shape", ())
        # Attention may receive a transposed query [batch, heads, sequence, channels].
        seq_axis = 2 if kind == "attention" and len(shape) == 4 and first == "q" else 1
        if (fn.__globals__.get("mx") is not mx or len(shape) < 2 or not 1 <= shape[0] * shape[seq_axis] <= max_tokens
                or getattr(self, "training", False) or getattr(self, "sharding_group", None) is not None
                or _env_flag("UTQ_MLX_DISABLE_ULTRA_CMD_BATCH")):
            return fn(self, *args, **kwargs)
        token = proxy.pending.set([])
        try:
            # The caller evaluates the returned graph, including any partial final group.
            return local(self, *args, **kwargs)
        finally:
            proxy.pending.reset(token)

    return forward


def install_decode_stride(mx: Any, model: Any, stride: int, max_tokens: int) -> bool:
    """Specialize eligible text-model and attention methods without changing upstream classes."""
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if not isinstance(layers, (list, tuple)) or not layers:
        return False
    targets = [inner, *(getattr(layer, attr, None) for layer in layers for attr in ("self_attn", "attn"))]
    variants: dict[type, type | None] = {}
    installed = False
    for target in targets:
        if target is None:
            continue
        base = type(target)
        if getattr(base, "_utq_stride", False):
            installed = True
            continue
        if base not in variants:
            methods = {}
            for name in ("__call__", "_attend"):
                wrapped = _batched_forward(getattr(base, name, None), mx, stride, max_tokens)
                if wrapped is not None:
                    methods[name] = wrapped
            variants[base] = type(base.__name__, (base,), {
                **methods, "__slots__": (), "__module__": base.__module__, "_utq_stride": True,
            }) if methods else None
        if variants[base] is not None:
            try:
                object.__setattr__(target, "__class__", variants[base])
                installed = True
            except (TypeError, AttributeError):
                continue
    return installed
