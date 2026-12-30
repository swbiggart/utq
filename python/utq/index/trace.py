# SPDX-License-Identifier: Apache-2.0
"""1-pass MoE router traffic & squared-weight tracer (`utq.router_profile.v1`)."""
from __future__ import annotations

import inspect
import json
import math
import pathlib
import re
from typing import Any, Sequence

from .._core.paths import write_json_atomic
from ..pack import (
    UTQ_ROUTER_PROFILE_SCHEMA,
    encode_f16_b64,
    encode_u32_b64,
    validate_router_profile_doc,
)

_ROUTER_MOD_RX = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:mlp|ffn|block_sparse_moe)\.(?:gate|router)$"
)


def collect_router_stats_from_tensors(
    layer_events: dict[int, list[tuple[Sequence[int], Sequence[float]]]],
    num_experts_by_layer: dict[int, int],
    *,
    base_model: str,
    profile_name: str = "custom",
    tokens_traced: int = 0,
    docs_traced: int | None = None,
) -> dict[str, Any]:
    """Aggregate per-layer `(expert_ids, post_renorm_weights)` into `utq.router_profile.v1`.

    Records exact FP64 post-renorm `g^2` sums (`routing_weight_sq_sum_f64`), normalized FP16
    `g^2` share (`routing_weight_sq_share_f16_b64`), and integer hit counts
    (`expert_hits_u32_b64`) cleanly and separately without conflating them.
    """
    layers_out: dict[str, dict[str, Any]] = {}
    for lidx in sorted(num_experts_by_layer):
        e_dim = int(num_experts_by_layer[lidx])
        if e_dim <= 0:
            raise ValueError(f"Layer {lidx}: num_experts must be positive, got {e_dim}")
        g2_sum = [0.0] * e_dim
        hits = [0] * e_dim
        for eids, wts in layer_events.get(lidx, ()):
            if len(eids) != len(wts):
                raise ValueError(f"Layer {lidx}: expert_ids len {len(eids)} != weights len {len(wts)}")
            for e, w in zip(eids, wts):
                ei = int(e)
                wf = float(w)
                if not math.isfinite(wf) or wf < 0.0:
                    raise ValueError(f"Layer {lidx}: invalid routing weight {wf!r} for expert {ei}")
                if 0 <= ei < e_dim:
                    g2_sum[ei] += wf * wf
                    hits[ei] += 1
        tot_g2 = sum(g2_sum)
        g2_share = [v / tot_g2 for v in g2_sum] if tot_g2 > 0.0 else [0.0] * e_dim
        layers_out[str(lidx)] = {
            "num_experts": e_dim,
            "routing_weight_sq_share_f16_b64": encode_f16_b64(g2_share),
            "routing_weight_sq_sum_f64": g2_sum,
            "expert_hits_u32_b64": encode_u32_b64(hits),
        }

    doc: dict[str, Any] = {
        "schema_version": UTQ_ROUTER_PROFILE_SCHEMA,
        "base_model": str(base_model),
        "profile_name": str(profile_name),
        "tokens_traced": int(tokens_traced),
        "layers": layers_out,
    }
    if docs_traced is not None:
        doc["docs_traced"] = int(docs_traced)
    validate_router_profile_doc(doc)
    return doc


def _load_prompts(prompts_path: pathlib.Path, max_docs: int | None = None) -> list[dict[str, Any]]:
    """Load prompt records (pre-rendered text or structured `messages` + optional `tools`) without silent truncation."""
    if max_docs is not None and int(max_docs) <= 0:
        raise ValueError(f"max_docs must be positive or None, got {max_docs!r}")
    items: list[dict[str, Any]] = []
    raw = prompts_path.read_text(encoding="utf-8")
    if prompts_path.suffix.lower() in (".jsonl", ".ndjson"):
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                items.append({"kind": "text", "text": obj, "add_special_tokens": None})
            elif isinstance(obj, dict):
                add_st = obj.get("add_special_tokens")
                if "messages" in obj and isinstance(obj["messages"], list):
                    items.append({
                        "kind": "messages",
                        "messages": obj["messages"],
                        "tools": obj.get("tools"),
                        "enable_thinking": obj.get("enable_thinking"),
                    })
                elif "text" in obj:
                    items.append({"kind": "text", "text": str(obj["text"]), "add_special_tokens": add_st})
                elif "prompt" in obj:
                    items.append({"kind": "text", "text": str(obj["prompt"]), "add_special_tokens": add_st})
            if max_docs is not None and len(items) >= int(max_docs):
                break
    else:
        for chunk in raw.split("\n\n"):
            chunk = chunk.strip()
            if chunk:
                items.append({"kind": "text", "text": chunk, "add_special_tokens": None})
            if max_docs is not None and len(items) >= int(max_docs):
                break
    if not items:
        raise ValueError(f"No prompts loaded from {prompts_path}")
    return items


def _render_prompt_item(tok: Any, item: dict[str, Any]) -> tuple[str, bool]:
    """Render one prompt record into `(text, add_special_tokens)` honoring chat templates + `tools=`."""
    if item["kind"] == "messages":
        messages = item["messages"]
        tools = item.get("tools")
        enable_thinking = item.get("enable_thinking")
        apply_fn = getattr(tok, "apply_chat_template", None)
        has_tpl = bool(getattr(tok, "chat_template", None))
        if callable(apply_fn) and has_tpl:
            kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
            try:
                sig_params = inspect.signature(apply_fn).parameters
            except (TypeError, ValueError):
                sig_params = {}
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            if tools is not None and ("tools" in sig_params or has_var_kw):
                kw["tools"] = tools
            if enable_thinking is not None and ("enable_thinking" in sig_params or has_var_kw):
                kw["enable_thinking"] = bool(enable_thinking)
            rendered = apply_fn(messages, **kw)
            return str(rendered), False
        # Plain fallback when tokenizer has no chat_template
        parts: list[str] = []
        if tools is not None:
            parts.append(f"tools: {json.dumps(tools, sort_keys=True, separators=(',', ':'))}")
        for m in messages:
            if isinstance(m, dict):
                parts.append(f"{m.get('role', 'user')}: {m.get('content', '')}")
        return "\n".join(parts), True

    text = str(item["text"])
    add_st = item.get("add_special_tokens")
    if isinstance(add_st, bool):
        return text, add_st
    bos = getattr(tok, "bos_token", None)
    if (isinstance(bos, str) and bos and text.startswith(bos)) or text.startswith("<|im_start|>"):
        return text, False
    return text, True


def trace_router_profile(
    model_dir: str | pathlib.Path,
    prompts_path: str | pathlib.Path,
    *,
    out_path: str | pathlib.Path,
    profile_name: str = "custom",
    max_docs: int | None = None,
    max_tokens: int = 1024,
    top_k: int | None = None,
    device: str = "auto",
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Run a single no-grad forward pass over `prompts_path` and emit `utq.router_profile.v1`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..calibrate.stream import _extract_cpu_only_suffixes, _move_module_respecting_cpu_only

    mdir = pathlib.Path(model_dir).expanduser()
    pfile = pathlib.Path(prompts_path).expanduser()
    items = _load_prompts(pfile, max_docs=max_docs)

    tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=trust_remote_code)
    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    model = AutoModelForCausalLM.from_pretrained(
        str(mdir),
        torch_dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
        trust_remote_code=trust_remote_code,
    )
    if dev != "cpu":
        _move_module_respecting_cpu_only(model, dev, _extract_cpu_only_suffixes(model))
    model.eval()

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None)
    cfg_topk = (
        top_k
        or getattr(cfg, "num_experts_per_tok", None)
        or getattr(text_cfg, "num_experts_per_tok", None)
        or getattr(cfg, "top_k", None)
        or getattr(text_cfg, "top_k", None)
        or 8
    )
    cfg_num_experts = (
        getattr(cfg, "n_routed_experts", None)
        or getattr(text_cfg, "n_routed_experts", None)
        or getattr(cfg, "num_local_experts", None)
        or getattr(text_cfg, "num_local_experts", None)
        or getattr(cfg, "num_experts", None)
        or getattr(text_cfg, "num_experts", None)
    )

    layer_g2: dict[int, Any] = {}
    layer_hits: dict[int, Any] = {}
    num_experts_by_layer: dict[int, int] = {}
    hooks: list[Any] = []

    def _make_hook(lidx: int) -> Any:
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            top_i: Any | None = None
            top_w: Any | None = None
            e_dim = int(cfg_num_experts) if cfg_num_experts else 0

            if isinstance(out, tuple):
                if len(out) == 3 and all(isinstance(x, torch.Tensor) for x in out):
                    a, b, c = out[0].detach(), out[1].detach(), out[2].detach()
                    if (not c.is_floating_point()) and b.is_floating_point() and b.shape == c.shape:
                        top_i, top_w = c, b.to(dtype=torch.float64)
                    elif (not b.is_floating_point()) and c.is_floating_point() and b.shape == c.shape:
                        top_i, top_w = b, c.to(dtype=torch.float64)
                    elif (not a.is_floating_point()) and b.is_floating_point() and a.shape == b.shape:
                        top_i, top_w = a, b.to(dtype=torch.float64)
                    else:
                        raise RuntimeError(
                            f"Layer {lidx}: unsupported 3-tuple router output dtypes/shapes "
                            f"{[(str(t.dtype), tuple(t.shape)) for t in (a, b, c)]}"
                        )
                elif len(out) == 2 and all(isinstance(x, torch.Tensor) for x in out):
                    a, b = out[0].detach(), out[1].detach()
                    if (not a.is_floating_point()) and b.is_floating_point() and a.shape == b.shape:
                        top_i, top_w = a, b.to(dtype=torch.float64)
                    elif a.is_floating_point() and (not b.is_floating_point()) and a.shape == b.shape:
                        top_w, top_i = a.to(dtype=torch.float64), b
                    else:
                        raise RuntimeError(
                            f"Layer {lidx}: unsupported 2-tuple router output dtypes/shapes "
                            f"{[(str(t.dtype), tuple(t.shape)) for t in (a, b)]}"
                        )
                else:
                    raise RuntimeError(f"Layer {lidx}: unsupported router tuple output of length {len(out)}")

            if top_i is not None and top_w is not None:
                if e_dim <= 0:
                    w_param = getattr(_mod, "weight", None)
                    e_dim = int(w_param.shape[0]) if (w_param is not None and hasattr(w_param, "shape")) else (
                        int(top_i.max().item()) + 1 if top_i.numel() > 0 else 0
                    )
                if e_dim <= 0:
                    return
                idx_cpu = top_i.reshape(-1).to(device="cpu", dtype=torch.long)
                w_cpu = top_w.reshape(-1).to(device="cpu", dtype=torch.float64)
                if not bool(torch.isfinite(w_cpu).all()) or bool((w_cpu < 0.0).any()):
                    raise ValueError(f"Layer {lidx}: non-finite or negative router weights encountered")
                mask = (idx_cpu >= 0) & (idx_cpu < e_dim)
                idx_cpu = idx_cpu[mask]
                w2_cpu = w_cpu[mask] * w_cpu[mask]
            else:
                logits = out
                if not isinstance(logits, torch.Tensor) or logits.ndim < 2 or not logits.is_floating_point():
                    raise RuntimeError(f"Layer {lidx}: unsupported router output type {type(logits).__name__}")
                scoring = (
                    getattr(_mod, "scoring_func", None)
                    or getattr(cfg, "scoring_func", None)
                    or getattr(text_cfg, "scoring_func", None)
                )
                if scoring is not None and str(scoring).lower() != "softmax":
                    raise RuntimeError(
                        f"Layer {lidx}: raw-logit router with unsupported scoring_func={scoring!r}; "
                        "hook must receive post-routing (weights, indices)"
                    )
                if (
                    getattr(_mod, "e_score_correction_bias", None) is not None
                    or getattr(_mod, "n_group", None) not in (None, 0, 1)
                    or getattr(cfg, "n_group", None) not in (None, 0, 1)
                    or getattr(text_cfg, "n_group", None) not in (None, 0, 1)
                ):
                    raise RuntimeError(
                        f"Layer {lidx}: raw-logit router uses bias/group routing that cannot be reconstructed "
                        "from softmax(logits) alone"
                    )
                flat = logits.detach().to(dtype=torch.float64).reshape(-1, int(logits.shape[-1]))
                e_dim = int(flat.shape[-1])
                k_eff = min(int(cfg_topk), e_dim)
                probs = torch.softmax(flat, dim=-1)
                top_w_raw, top_i_raw = torch.topk(probs, k=k_eff, dim=-1)
                norm_topk = getattr(_mod, "norm_topk_prob", None)
                if norm_topk is None:
                    norm_topk = getattr(cfg, "norm_topk_prob", getattr(text_cfg, "norm_topk_prob", True))
                top_w_eff = (
                    top_w_raw / top_w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    if bool(norm_topk)
                    else top_w_raw
                )
                rscale = float(
                    getattr(_mod, "routed_scaling_factor", None)
                    or getattr(cfg, "routed_scaling_factor", None)
                    or getattr(text_cfg, "routed_scaling_factor", None)
                    or 1.0
                )
                if rscale != 1.0:
                    top_w_eff = top_w_eff * rscale
                idx_cpu = top_i_raw.reshape(-1).to(device="cpu", dtype=torch.long)
                w2_cpu = (top_w_eff * top_w_eff).reshape(-1).to(device="cpu", dtype=torch.float64)

            if lidx not in layer_g2:
                num_experts_by_layer[lidx] = e_dim
                layer_g2[lidx] = torch.zeros(e_dim, dtype=torch.float64)
                layer_hits[lidx] = torch.zeros(e_dim, dtype=torch.int64)
            if idx_cpu.numel() > 0:
                layer_g2[lidx].index_add_(0, idx_cpu, w2_cpu)
                layer_hits[lidx].index_add_(0, idx_cpu, torch.ones_like(idx_cpu, dtype=torch.int64))

        return _hook

    for name, mod in model.named_modules():
        m = _ROUTER_MOD_RX.search(name)
        if m is not None:
            hooks.append(mod.register_forward_hook(_make_hook(int(m.group(1)))))
    if not hooks:
        raise RuntimeError(f"No MoE router modules matched in {mdir}")

    tokens_traced = 0
    docs_traced = 0
    try:
        with torch.no_grad():
            for item in items:
                text, add_st = _render_prompt_item(tok, item)
                enc = tok(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_tokens,
                    add_special_tokens=add_st,
                )
                ids = enc["input_ids"].to(dev)
                if int(ids.numel()) == 0:
                    continue
                tokens_traced += int(ids.numel())
                docs_traced += 1
                model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    layers_out: dict[str, dict[str, Any]] = {}
    for lidx in sorted(num_experts_by_layer):
        e_dim = num_experts_by_layer[lidx]
        g2_raw = layer_g2[lidx]
        s = float(g2_raw.sum().item())
        g2_share = (g2_raw / s) if s > 0.0 else g2_raw
        layers_out[str(lidx)] = {
            "num_experts": e_dim,
            "routing_weight_sq_share_f16_b64": encode_f16_b64(g2_share.tolist()),
            "routing_weight_sq_sum_f64": g2_raw.tolist(),
            "expert_hits_u32_b64": encode_u32_b64(layer_hits[lidx].tolist()),
        }

    doc: dict[str, Any] = {
        "schema_version": UTQ_ROUTER_PROFILE_SCHEMA,
        "base_model": str(mdir.name),
        "profile_name": str(profile_name),
        "docs_traced": docs_traced,
        "tokens_traced": tokens_traced,
        "layers": layers_out,
    }
    validate_router_profile_doc(doc)
    write_json_atomic(pathlib.Path(out_path), doc)
    return doc
