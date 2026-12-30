# SPDX-License-Identifier: Apache-2.0
"""Render calibration records without committing the corpus to a particular chat format."""
from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any


def _plain(messages: list[dict], tools: list | None) -> str:
    if tools or any(m.get("tool_calls") or m.get("role") == "tool" for m in messages):
        record = {"messages": messages}
        if tools is not None:
            record["tools"] = tools
        return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)


def _normalize_messages(messages: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for msg in messages:
        calls = msg.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            normalized.append(msg)
            continue
        new_calls: list[Any] = []
        changed = False
        for call in calls:
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                fn = call["function"]
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                    except (ValueError, TypeError):
                        parsed = None
                    if isinstance(parsed, dict):
                        call = {**call, "function": {**fn, "arguments": parsed}}
                        changed = True
            new_calls.append(call)
        normalized.append({**msg, "tool_calls": new_calls} if changed else msg)
    return normalized


def _merge_leading_system_blocks(rendered: str) -> str:
    # Only merge two leading adjacent ChatML system blocks when a template prepends
    # a separate system preamble ahead of explicit instructions; ignore marker text later.
    marker = "<|im_start|>system"
    if not rendered.startswith(marker):
        return rendered
    first, sep, following = rendered[len(marker):].partition("<|im_end|>")
    if not sep:
        return rendered
    trimmed = following.lstrip()
    if not trimmed.startswith(marker):
        return rendered
    second = trimmed[len(marker):].lstrip("\n")
    return marker + first.rstrip("\n") + "\n" + second


def _check_tools(rendered: str, messages: list[dict], tools: list) -> None:
    # Some templates accept arbitrary keyword arguments but emit only message content.
    functions = [*tools, *(call for m in messages for call in m.get("tool_calls") or ())]
    names = Counter()
    for fn in functions:
        if isinstance(fn, dict):
            spec = fn.get("function") or fn
            if isinstance(spec, dict) and isinstance(spec.get("name"), str):
                names[spec["name"]] += 1
    if any(rendered.count(name) < count for name, count in names.items()):
        raise ValueError("chat template omitted tool definitions or calls")


def render_chat_messages(
    messages: list[Any],
    tokenizer: Any,
    warned: list[bool] | None = None,
    *,
    tools: list | None = None,
    strict: bool = False,
) -> str:
    valid = [m for m in messages if isinstance(m, dict) and ("content" in m or "role" in m)]
    if not valid:
        return ""
    norm = _normalize_messages(valid)
    apply = getattr(tokenizer, "apply_chat_template", None)
    reason = "tokenizer has no chat_template"
    if callable(apply) and getattr(tokenizer, "chat_template", None):
        try:
            kwargs = {} if tools is None else {"tools": tools}
            rendered = apply(norm, tokenize=False, add_generation_prompt=False, **kwargs)
            if not isinstance(rendered, str) or not rendered.strip():
                raise ValueError("empty template output")
            rendered = _merge_leading_system_blocks(rendered)
            if tools or any(m.get("tool_calls") for m in norm):
                _check_tools(rendered, norm, tools or [])
            return rendered
        except Exception as exc:
            detail = str(exc).strip().replace("\n", " ")[:120]
            reason = f"tokenizer.apply_chat_template failed ({type(exc).__name__}" + (f": {detail})" if detail else ")")
    if strict:
        raise ValueError(f"chat_template='on' failed: {reason}")
    if warned is None or not warned[0]:
        if warned is not None:
            warned[0] = True
        print(f"utq: warning: {reason}, using plain text for calibration chat", file=sys.stderr, flush=True)
    return _plain(valid, tools)
