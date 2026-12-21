# SPDX-License-Identifier: Apache-2.0
"""Exact unclamped IEEE-754 FP64 KL, agreement, and NLL/PPL oracles (Python / NumPy / Torch).

All three independent numerical oracles are preserved verbatim for cross-verification.
Optional ML imports (`numpy`, `torch`) remain strictly lazy inside their respective functions.
"""
from __future__ import annotations

import math
from typing import Any

from .constants import DEFAULT_CONFIDENT_THRESHOLD


def log_softmax_fp64_py(row: list[float]) -> list[float]:
    """Exact shifted IEEE-754 float64 log-softmax over a 1D logit vector (fails closed on NaN/Inf)."""
    if not row:
        raise ValueError("Logit row must be non-empty.")
    vals = [float(x) for x in row]
    for x in vals:
        if not math.isfinite(x):
            raise ValueError(f"Non-finite logit value encountered ({x!r}); failing closed instead of emitting NaN.")
    m = max(vals)
    lse = m + math.log(math.fsum(math.exp(x - m) for x in vals))
    return [x - lse for x in vals]


def kl_metrics_fp64_py(
    teacher_logits: list[list[float]],
    student_logits: list[list[float]],
    target_ids: list[int] | None = None,
    *,
    teacher_is_logprobs: bool = False,
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
) -> dict[str, Any]:
    """Exact unclamped FP64 Forward KL, Reverse KL, Top-1/Top-5, confident-flip & NLL.

    Zero external dependencies (pure Python 3.9+ stdlib). NEVER clamps negative KL.
    Fails closed with ValueError if any teacher or student logit/logprob is NaN or +/-Inf.
    """
    if len(teacher_logits) != len(student_logits):
        raise ValueError(
            f"Sequence length mismatch: teacher={len(teacher_logits)} vs student={len(student_logits)}"
        )
    if target_ids is not None and len(target_ids) != len(student_logits):
        raise ValueError(f"target_ids length {len(target_ids)} != sequence length {len(student_logits)}")

    kl_tok: list[float] = []
    rev_kl_tok: list[float] = []
    top1_hit: list[bool] = []
    top5_hit: list[bool] = []
    confident_mask: list[bool] = []
    confident_flip_mask: list[bool] = []
    t_nll_tok: list[float] = []
    s_nll_tok: list[float] = []

    for idx, (t_row, s_row) in enumerate(zip(teacher_logits, student_logits)):
        if len(t_row) != len(s_row):
            raise ValueError(f"Vocab dimension mismatch at pos {idx}: teacher={len(t_row)} vs student={len(s_row)}")
        vocab = len(s_row)
        if teacher_is_logprobs:
            t_lp = [float(x) for x in t_row]
            for x in t_lp:
                if not math.isfinite(x):
                    raise ValueError(
                        f"Non-finite teacher log-probability ({x!r}) at pos {idx}; failing closed."
                    )
        else:
            t_lp = log_softmax_fp64_py(t_row)
        s_lp = log_softmax_fp64_py(s_row)
        t_p = [math.exp(x) for x in t_lp]
        s_p = [math.exp(x) for x in s_lp]

        # STRICTLY UNCLAMPED IEEE-754 float64 Forward & Reverse KL (ZERO clamp(min=0)!)
        kl_f = math.fsum(p * (tp - sp) for p, tp, sp in zip(t_p, t_lp, s_lp))
        kl_r = math.fsum(q * (sp - tp) for q, sp, tp in zip(s_p, s_lp, t_lp))
        if not (math.isfinite(kl_f) and math.isfinite(kl_r)):
            raise ValueError(
                f"Non-finite KL divergence at pos {idx} (forward={kl_f!r}, reverse={kl_r!r}); failing closed."
            )
        kl_tok.append(kl_f)
        rev_kl_tok.append(kl_r)

        t_arg = max(range(vocab), key=t_lp.__getitem__)
        s_arg = max(range(vocab), key=s_lp.__getitem__)
        is_t1 = t_arg == s_arg
        top1_hit.append(is_t1)

        k5 = min(5, vocab)
        s_top5 = sorted(range(vocab), key=s_lp.__getitem__, reverse=True)[:k5]
        top5_hit.append(t_arg in s_top5)

        is_conf = t_p[t_arg] >= float(confident_threshold)
        confident_mask.append(is_conf)
        confident_flip_mask.append(is_conf and (not is_t1))

        if target_ids is not None:
            tgt = int(target_ids[idx])
            t_nll_tok.append(-t_lp[tgt])
            s_nll_tok.append(-s_lp[tgt])

    n_tok = len(kl_tok)
    conf_tot = sum(1 for x in confident_mask if x)
    conf_flips = sum(1 for x in confident_flip_mask if x)
    conf_rate = (conf_flips / conf_tot) if conf_tot > 0 else 0.0

    out: dict[str, Any] = {
        "n_tokens": n_tok,
        "kl_tok": kl_tok,
        "rev_kl_tok": rev_kl_tok,
        "mean_kl": (math.fsum(kl_tok) / n_tok) if n_tok else 0.0,
        "mean_rev_kl": (math.fsum(rev_kl_tok) / n_tok) if n_tok else 0.0,
        "top1_hit": top1_hit,
        "top5_hit": top5_hit,
        "top1_pct": (100.0 * sum(1 for x in top1_hit if x) / n_tok) if n_tok else 0.0,
        "top5_pct": (100.0 * sum(1 for x in top5_hit if x) / n_tok) if n_tok else 0.0,
        "confident_threshold": float(confident_threshold),
        "confident_mask": confident_mask,
        "confident_flip_mask": confident_flip_mask,
        "confident_tokens": conf_tot,
        "confident_flips": conf_flips,
        "confident_flip_rate": conf_rate,
        "confident_flip_pct": 100.0 * conf_rate,
        "min_token_kl": min(kl_tok) if kl_tok else 0.0,
        "neg_kl_token_count": sum(1 for x in kl_tok if x < 0.0),
        "min_token_rev_kl": min(rev_kl_tok) if rev_kl_tok else 0.0,
        "neg_rev_kl_token_count": sum(1 for x in rev_kl_tok if x < 0.0),
    }
    if target_ids is not None:
        t_ppl = math.exp(min(math.fsum(t_nll_tok) / max(n_tok, 1), 30.0)) if n_tok else 0.0
        s_ppl = math.exp(min(math.fsum(s_nll_tok) / max(n_tok, 1), 30.0)) if n_tok else 0.0
        out["teacher_nll_tok"] = t_nll_tok
        out["student_nll_tok"] = s_nll_tok
        out["teacher_ppl"] = t_ppl
        out["student_ppl"] = s_ppl
        out["delta_ppl"] = s_ppl - t_ppl
        out["delta_ppl_pct"] = (100.0 * (s_ppl - t_ppl) / max(t_ppl, 1e-12)) if n_tok else 0.0
    return out


def kl_metrics_fp64_numpy(
    teacher_logits: Any,
    student_logits: Any,
    target_ids: Any | None = None,
    *,
    teacher_is_logprobs: bool = False,
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
) -> dict[str, Any]:
    """Exact unclamped FP64 Forward/Reverse KL, Top-1/Top-5, confident-flip & NLL on 2D NumPy arrays."""
    import numpy as np

    s_f64 = np.asarray(student_logits, dtype=np.float64)
    if s_f64.ndim != 2:
        raise ValueError(f"Expected 2D [T, V] student_logits, got shape {s_f64.shape}")
    if not np.all(np.isfinite(s_f64)):
        raise ValueError("Non-finite student_logits encountered (NaN/Inf); failing closed.")

    s_max = np.max(s_f64, axis=-1, keepdims=True)
    s_lp = s_f64 - (s_max + np.log(np.sum(np.exp(s_f64 - s_max), axis=-1, keepdims=True)))

    if teacher_is_logprobs:
        t_lp = np.asarray(teacher_logits, dtype=np.float64)
        if t_lp.shape != s_lp.shape:
            raise ValueError(f"Shape mismatch: teacher {t_lp.shape} vs student {s_lp.shape}")
        if not np.all(np.isfinite(t_lp)):
            raise ValueError("Non-finite teacher log-probabilities encountered (NaN/Inf); failing closed.")
    else:
        t_f64 = np.asarray(teacher_logits, dtype=np.float64)
        if t_f64.shape != s_lp.shape:
            raise ValueError(f"Shape mismatch: teacher {t_f64.shape} vs student {s_lp.shape}")
        if not np.all(np.isfinite(t_f64)):
            raise ValueError("Non-finite teacher_logits encountered (NaN/Inf); failing closed.")
        t_max = np.max(t_f64, axis=-1, keepdims=True)
        t_lp = t_f64 - (t_max + np.log(np.sum(np.exp(t_f64 - t_max), axis=-1, keepdims=True)))

    t_p = np.exp(t_lp)
    s_p = np.exp(s_lp)
    # STRICTLY UNCLAMPED FP64 Forward & Reverse KL
    kl_tok = np.sum(t_p * (t_lp - s_lp), axis=-1, dtype=np.float64)
    rev_kl_tok = np.sum(s_p * (s_lp - t_lp), axis=-1, dtype=np.float64)
    if not (np.all(np.isfinite(kl_tok)) and np.all(np.isfinite(rev_kl_tok))):
        raise ValueError("Non-finite KL divergence computed; failing closed.")

    t_top1 = np.argmax(t_lp, axis=-1)
    s_top1 = np.argmax(s_lp, axis=-1)
    top1_hit = s_top1 == t_top1

    k5 = min(5, s_lp.shape[-1])
    s_top5 = np.argpartition(s_lp, -k5, axis=-1)[:, -k5:]
    top5_hit = np.any(s_top5 == t_top1[:, None], axis=-1)

    t_max_p = np.max(t_p, axis=-1)
    conf_mask = t_max_p >= float(confident_threshold)
    conf_flip_mask = conf_mask & (~top1_hit)

    n_tok = int(kl_tok.size)
    conf_tot = int(np.sum(conf_mask))
    conf_flips = int(np.sum(conf_flip_mask))
    conf_rate = (conf_flips / conf_tot) if conf_tot > 0 else 0.0

    out: dict[str, Any] = {
        "n_tokens": n_tok,
        "kl_tok": kl_tok,
        "rev_kl_tok": rev_kl_tok,
        "mean_kl": float(np.mean(kl_tok)) if n_tok else 0.0,
        "mean_rev_kl": float(np.mean(rev_kl_tok)) if n_tok else 0.0,
        "top1_hit": top1_hit,
        "top5_hit": top5_hit,
        "top1_pct": float(100.0 * np.mean(top1_hit)) if n_tok else 0.0,
        "top5_pct": float(100.0 * np.mean(top5_hit)) if n_tok else 0.0,
        "confident_threshold": float(confident_threshold),
        "confident_mask": conf_mask,
        "confident_flip_mask": conf_flip_mask,
        "confident_tokens": conf_tot,
        "confident_flips": conf_flips,
        "confident_flip_rate": conf_rate,
        "confident_flip_pct": 100.0 * conf_rate,
        "min_token_kl": float(np.min(kl_tok)) if n_tok else 0.0,
        "neg_kl_token_count": int(np.sum(kl_tok < 0.0)),
        "min_token_rev_kl": float(np.min(rev_kl_tok)) if n_tok else 0.0,
        "neg_rev_kl_token_count": int(np.sum(rev_kl_tok < 0.0)),
    }
    if target_ids is not None:
        tgt = np.asarray(target_ids, dtype=np.int64)
        rows = np.arange(n_tok, dtype=np.int64)
        t_nll = -t_lp[rows, tgt]
        s_nll = -s_lp[rows, tgt]
        t_ppl = math.exp(min(float(np.mean(t_nll)), 30.0)) if n_tok else 0.0
        s_ppl = math.exp(min(float(np.mean(s_nll)), 30.0)) if n_tok else 0.0
        out["teacher_nll_tok"] = t_nll
        out["student_nll_tok"] = s_nll
        out["teacher_ppl"] = t_ppl
        out["student_ppl"] = s_ppl
        out["delta_ppl"] = s_ppl - t_ppl
        out["delta_ppl_pct"] = (100.0 * (s_ppl - t_ppl) / max(t_ppl, 1e-12)) if n_tok else 0.0
    return out


def kl_metrics_fp64_torch(
    teacher_logits: Any,
    student_logits: Any,
    target_ids: Any | None = None,
    *,
    teacher_is_logprobs: bool = False,
    confident_threshold: float = DEFAULT_CONFIDENT_THRESHOLD,
    chunk_tokens: int = 256,
    compute_device: str | None = None,
) -> dict[str, Any]:
    """Chunked exact unclamped FP64 Forward/Reverse KL & agreement on PyTorch tensors [T, V]."""
    import torch
    import torch.nn.functional as F

    n_tok = int(student_logits.shape[0])
    vocab = int(student_logits.shape[1])
    dev = torch.device(compute_device) if compute_device is not None else student_logits.device
    k5 = min(5, vocab)

    kl_parts: list[Any] = []
    rev_kl_parts: list[Any] = []
    t_nll_parts: list[Any] = []
    s_nll_parts: list[Any] = []
    t1_parts: list[Any] = []
    t5_parts: list[Any] = []
    conf_parts: list[Any] = []
    conf_flip_parts: list[Any] = []

    for a in range(0, n_tok, chunk_tokens):
        b = min(a + chunk_tokens, n_tok)
        s_f64 = student_logits[a:b].to(device=dev, dtype=torch.float64)
        if not bool(torch.isfinite(s_f64).all().item()):
            raise ValueError(
                f"Non-finite student_logits encountered (NaN/Inf) in token slice [{a}:{b}]; failing closed."
            )
        s_lp = F.log_softmax(s_f64, dim=-1)
        if teacher_is_logprobs:
            t_lp = teacher_logits[a:b].to(device=dev, dtype=torch.float64)
            if not bool(torch.isfinite(t_lp).all().item()):
                raise ValueError(
                    f"Non-finite teacher log-probabilities encountered (NaN/Inf) in token slice [{a}:{b}]; "
                    "failing closed."
                )
        else:
            t_f64 = teacher_logits[a:b].to(device=dev, dtype=torch.float64)
            if not bool(torch.isfinite(t_f64).all().item()):
                raise ValueError(
                    f"Non-finite teacher_logits encountered (NaN/Inf) in token slice [{a}:{b}]; failing closed."
                )
            t_lp = F.log_softmax(t_f64, dim=-1)
        t_p = torch.exp(t_lp)
        s_p = torch.exp(s_lp)

        # ZERO CLAMP: exact FP64 Forward & Reverse KL
        kl_c = torch.sum(t_p * (t_lp - s_lp), dim=-1, dtype=torch.float64)
        rev_kl_c = torch.sum(s_p * (s_lp - t_lp), dim=-1, dtype=torch.float64)
        if not (bool(torch.isfinite(kl_c).all().item()) and bool(torch.isfinite(rev_kl_c).all().item())):
            raise ValueError(f"Non-finite KL divergence computed in token slice [{a}:{b}]; failing closed.")
        kl_parts.append(kl_c.cpu())
        rev_kl_parts.append(rev_kl_c.cpu())

        t_max_p, t_arg = torch.max(t_p, dim=-1)
        s_arg = torch.argmax(s_lp, dim=-1)
        t1_c = s_arg == t_arg
        t1_parts.append(t1_c.cpu())

        s_top5 = torch.topk(s_lp, k=k5, dim=-1).indices
        t5_parts.append((s_top5 == t_arg.unsqueeze(-1)).any(dim=-1).cpu())

        conf_c = t_max_p >= float(confident_threshold)
        conf_flip_c = conf_c & (~t1_c)
        conf_parts.append(conf_c.cpu())
        conf_flip_parts.append(conf_flip_c.cpu())

        if target_ids is not None:
            tgt = target_ids[a:b].to(device=dev, dtype=torch.long).unsqueeze(-1)
            t_nll_parts.append((-t_lp.gather(1, tgt).squeeze(1)).cpu())
            s_nll_parts.append((-s_lp.gather(1, tgt).squeeze(1)).cpu())

        del s_f64, s_lp, t_lp, t_p, s_p, kl_c, rev_kl_c

    kl_all = torch.cat(kl_parts, dim=0) if kl_parts else torch.empty(0, dtype=torch.float64)
    rev_kl_all = torch.cat(rev_kl_parts, dim=0) if rev_kl_parts else torch.empty(0, dtype=torch.float64)
    t1_all = torch.cat(t1_parts, dim=0) if t1_parts else torch.empty(0, dtype=torch.bool)
    t5_all = torch.cat(t5_parts, dim=0) if t5_parts else torch.empty(0, dtype=torch.bool)
    conf_all = torch.cat(conf_parts, dim=0) if conf_parts else torch.empty(0, dtype=torch.bool)
    conf_flip_all = torch.cat(conf_flip_parts, dim=0) if conf_flip_parts else torch.empty(0, dtype=torch.bool)

    conf_tot = int(conf_all.sum().item())
    conf_flips = int(conf_flip_all.sum().item())
    conf_rate = (conf_flips / conf_tot) if conf_tot > 0 else 0.0

    out: dict[str, Any] = {
        "n_tokens": n_tok,
        "kl_tok": kl_all,
        "rev_kl_tok": rev_kl_all,
        "mean_kl": float(kl_all.mean().item()) if n_tok else 0.0,
        "mean_rev_kl": float(rev_kl_all.mean().item()) if n_tok else 0.0,
        "top1_hit": t1_all,
        "top5_hit": t5_all,
        "top1_pct": float(100.0 * t1_all.float().mean().item()) if n_tok else 0.0,
        "top5_pct": float(100.0 * t5_all.float().mean().item()) if n_tok else 0.0,
        "confident_threshold": float(confident_threshold),
        "confident_mask": conf_all,
        "confident_flip_mask": conf_flip_all,
        "confident_tokens": conf_tot,
        "confident_flips": conf_flips,
        "confident_flip_rate": conf_rate,
        "confident_flip_pct": 100.0 * conf_rate,
        "min_token_kl": float(kl_all.min().item()) if n_tok else 0.0,
        "neg_kl_token_count": int((kl_all < 0.0).sum().item()),
        "min_token_rev_kl": float(rev_kl_all.min().item()) if n_tok else 0.0,
        "neg_rev_kl_token_count": int((rev_kl_all < 0.0).sum().item()),
    }
    if target_ids is not None:
        t_nll_all = torch.cat(t_nll_parts, dim=0) if t_nll_parts else torch.empty(0, dtype=torch.float64)
        s_nll_all = torch.cat(s_nll_parts, dim=0) if s_nll_parts else torch.empty(0, dtype=torch.float64)
        t_ppl = math.exp(min(float(t_nll_all.mean().item()), 30.0)) if n_tok else 0.0
        s_ppl = math.exp(min(float(s_nll_all.mean().item()), 30.0)) if n_tok else 0.0
        out["teacher_nll_tok"] = t_nll_all
        out["student_nll_tok"] = s_nll_all
        out["teacher_ppl"] = t_ppl
        out["student_ppl"] = s_ppl
        out["delta_ppl"] = s_ppl - t_ppl
        out["delta_ppl_pct"] = (100.0 * (s_ppl - t_ppl) / max(t_ppl, 1e-12)) if n_tok else 0.0
    return out


__all__ = [
    "kl_metrics_fp64_numpy",
    "kl_metrics_fp64_py",
    "kl_metrics_fp64_torch",
    "log_softmax_fp64_py",
]
