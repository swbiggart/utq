# SPDX-License-Identifier: Apache-2.0
"""Tokenization helpers (`apply_chat_template`, strict `enable_thinking`, `BOS <= 1`, stdlib-only)."""
from __future__ import annotations

import inspect
import json
import pathlib
import warnings
from typing import Any


def _unwrap_token_ids(obj: Any) -> list[int]:
    """Unwrap list[int] from transformers v4/v5 `apply_chat_template` or `BatchEncoding`."""
    if isinstance(obj, list):
        if obj and isinstance(obj[0], list):
            return [int(x) for x in obj[0]]
        return [int(x) for x in obj]
    if hasattr(obj, "input_ids"):
        return _unwrap_token_ids(obj.input_ids)
    if isinstance(obj, dict) and "input_ids" in obj:
        return _unwrap_token_ids(obj["input_ids"])
    return [int(x) for x in obj]


def _resolve_bos_id(tokenizer: Any) -> int | None:
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        return int(bos)
    for cand in ("<|begin_of_text|>", "<s>", "<bos>"):
        tid = tokenizer.convert_tokens_to_ids(cand) if hasattr(tokenizer, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
            return tid
    return None


def _apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool | None = None,
) -> list[int]:
    """Apply `tokenizer.apply_chat_template` with strict fail-closed `enable_thinking` checking."""
    kw: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    if enable_thinking is not None:
        try:
            sig = inspect.signature(tokenizer.apply_chat_template)
            accepts_kw = "enable_thinking" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if not accepts_kw:
                raise ValueError(
                    "Tokenizer apply_chat_template() does not accept enable_thinking; "
                    "omit --thinking/--no-thinking."
                )
            kw["enable_thinking"] = bool(enable_thinking)
        except ValueError:
            raise
        except Exception:
            kw["enable_thinking"] = bool(enable_thinking)
    try:
        raw = tokenizer.apply_chat_template(messages, **kw)
    except TypeError as exc:
        if enable_thinking is not None:
            raise ValueError(
                f"Tokenizer apply_chat_template() rejected explicit enable_thinking={bool(enable_thinking)!r}: {exc}. "
                "Omit --thinking/--no-thinking for tokenizers without thinking controls."
            ) from exc
        raise
    return _unwrap_token_ids(raw)


def tokenize_wikitext_sequences(
    wikitext_path: pathlib.Path,
    tokenizer: Any,
    *,
    n_ctx: int = 512,
    max_docs: int | None = None,
    add_bos: bool | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Tokenize raw WikiText-2 text into strided chunks with strict `bos_count <= 1` invariant."""
    raw = wikitext_path.read_text(encoding="utf-8")
    ids = [int(t) for t in tokenizer.encode(raw, add_special_tokens=False)]
    bos_id = _resolve_bos_id(tokenizer)
    eff_add_bos = bool(getattr(tokenizer, "add_bos_token", False)) if add_bos is None else bool(add_bos)

    ctx = int(n_ctx)
    if ctx < 4:
        raise ValueError(f"wikitext n_ctx must be >= 4, got {ctx}")
    first = ctx // 2
    n_chunks = len(ids) // ctx
    if max_docs is not None:
        n_chunks = min(n_chunks, int(max_docs))

    seqs: list[dict[str, Any]] = []
    for ci in range(n_chunks):
        chunk = list(ids[ci * ctx : (ci + 1) * ctx])
        if eff_add_bos and bos_id is not None and (not chunk or chunk[0] != bos_id):
            chunk = [bos_id] + chunk[1:]
        bos_cnt = sum(1 for t in chunk if bos_id is not None and t == bos_id)
        if bos_cnt > 1:
            raise ValueError(f"BOS invariant violated on wikitext2 chunk {ci}: bos_count={bos_cnt} (> 1)")
        scored_positions = list(range(first, ctx - 1))
        seqs.append({
            "doc_id": f"wikitext2-chunk-{ci:04d}",
            "domain": "wikitext2",
            "input_ids": chunk,
            "scored_positions": scored_positions,
            "bos_count": bos_cnt,
        })
    if stats_out is not None:
        stats_out["effective_add_bos"] = eff_add_bos
        stats_out["n_chunks"] = len(seqs)
        stats_out["n_ctx"] = ctx
    return seqs


def tokenize_panel_sequences(
    panel_path: pathlib.Path,
    tokenizer: Any,
    *,
    max_len: int = 4096,
    max_docs: int | None = None,
    enable_thinking: bool | None = None,
    allow_fallback_chat_template: bool = False,
    stats_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Tokenize a JSONL multi-domain conversation panel via `apply_chat_template` & `bos <= 1`.

    Requires an explicit tokenizer `chat_template` unless `allow_fallback_chat_template=True`.
    Tracks `dropped_empty_assistant_docs` in `stats_out` (and warns) when any doc has 0 scored tokens.
    """
    rows = [json.loads(ln) for ln in panel_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_docs is not None:
        rows = rows[: int(max_docs)]

    bos_id = _resolve_bos_id(tokenizer)
    has_template = bool(getattr(tokenizer, "chat_template", None)) and hasattr(tokenizer, "apply_chat_template")
    if not has_template:
        if not allow_fallback_chat_template:
            raise ValueError(
                "Tokenizer has no `chat_template`; refusing to silently synthesize ChatML formatting. "
                "Provide a tokenizer with a chat template or pass --allow-fallback-chat-template explicitly."
            )
        warnings.warn(
            "Tokenizer has no `chat_template`; using explicit ChatML fallback "
            "(--allow-fallback-chat-template).",
            UserWarning,
            stacklevel=2,
        )
    nl_ids = [int(t) for t in tokenizer.encode("\n", add_special_tokens=False)]

    seqs: list[dict[str, Any]] = []
    dropped_doc_ids: list[str] = []
    for r_idx, row in enumerate(rows):
        doc_id = str(row.get("doc_id") or f"doc-{r_idx:04d}")
        domain = str(row.get("domain") or "default")
        messages = list(row["messages"])

        if has_template:
            full_ids = _apply_chat_template_ids(
                tokenizer, messages, add_generation_prompt=False, enable_thinking=enable_thinking
            )
            is_asst = [False] * len(full_ids)
            for k, msg in enumerate(messages):
                if msg.get("role") != "assistant":
                    continue
                pfx_before = _apply_chat_template_ids(
                    tokenizer, messages[:k], add_generation_prompt=True, enable_thinking=enable_thinking
                )
                pfx_after = _apply_chat_template_ids(
                    tokenizer, messages[: k + 1], add_generation_prompt=False, enable_thinking=enable_thinking
                )
                start = len(pfx_before)
                end = len(pfx_after)
                if (
                    start < end <= len(full_ids)
                    and full_ids[:start] == pfx_before
                    and full_ids[:end] == pfx_after
                ):
                    # Mask trailing post-turn newline (e.g. after <|im_end|>) for exact assistant scoring.
                    if nl_ids and (end - start) > len(nl_ids) and full_ids[end - len(nl_ids) : end] == nl_ids:
                        end -= len(nl_ids)
                    for pos in range(start, end):
                        is_asst[pos] = True
                else:
                    # Fallback when template mutates earlier turns (e.g. stripping earlier reasoning):
                    # locate the newly added assistant slice inside the suffix of full_ids.
                    span = pfx_after[start:]
                    if nl_ids and len(span) > len(nl_ids) and span[-len(nl_ids) :] == nl_ids:
                        span = span[: -len(nl_ids)]
                    if span:
                        for pos in range(len(full_ids) - len(span), -1, -1):
                            if full_ids[pos : pos + len(span)] == span:
                                for j in range(pos, pos + len(span)):
                                    is_asst[j] = True
                                break
            all_ids = full_ids[:max_len]
            is_asst = is_asst[:max_len]
        else:
            all_ids = []
            is_asst = []
            for msg in messages:
                role = str(msg["role"])
                content = str(msg["content"])
                h_ids = [int(t) for t in tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False)]
                b_ids = [int(t) for t in tokenizer.encode(f"{content}<|im_end|>", add_special_tokens=False)]
                all_ids.extend(h_ids)
                is_asst.extend([False] * len(h_ids))
                all_ids.extend(b_ids)
                is_asst.extend([role == "assistant"] * len(b_ids))
                all_ids.extend(nl_ids)
                is_asst.extend([False] * len(nl_ids))
                if len(all_ids) >= max_len:
                    break
            all_ids = all_ids[:max_len]
            is_asst = is_asst[:max_len]

        bos_cnt = sum(1 for t in all_ids if bos_id is not None and t == bos_id)
        if bos_cnt > 1:
            raise ValueError(f"BOS invariant violated on {doc_id}: bos_count={bos_cnt} (> 1)")
        scored_positions = [pos for pos in range(len(all_ids) - 1) if is_asst[pos + 1]]
        if not scored_positions:
            dropped_doc_ids.append(doc_id)
            continue
        seqs.append({
            "doc_id": doc_id,
            "domain": domain,
            "input_ids": all_ids,
            "scored_positions": scored_positions,
            "bos_count": bos_cnt,
        })

    if dropped_doc_ids:
        warnings.warn(
            f"Dropped {len(dropped_doc_ids)} panel document(s) with 0 scored assistant tokens "
            f"(first 5: {dropped_doc_ids[:5]}).",
            UserWarning,
            stacklevel=2,
        )
    if stats_out is not None:
        stats_out["input_docs"] = len(rows)
        stats_out["kept_docs"] = len(seqs)
        stats_out["dropped_empty_assistant_docs"] = len(dropped_doc_ids)
        stats_out["dropped_doc_ids"] = dropped_doc_ids
        stats_out["used_fallback_chat_template"] = not has_template
    return seqs


__all__ = [
    "_apply_chat_template_ids",
    "_resolve_bos_id",
    "_unwrap_token_ids",
    "tokenize_panel_sequences",
    "tokenize_wikitext_sequences",
]
