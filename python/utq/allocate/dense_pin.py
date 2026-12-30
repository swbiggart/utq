# SPDX-License-Identifier: Apache-2.0
"""Auxiliary embed/lm_head byte adjustments and `--dense-bpw` projection pinning for `utq.allocate`."""
from __future__ import annotations

from typing import Any

from .._core.geometry import srow_bytes, su_bytes, trellis_bytes
from ..pack import UTQ_ALIGN, UTQ_EMBED_LEAF_NAMES
from .discovery import _logical_nk, _scale_companions, _unpack_hdr_entry
from .types import _tensor_nbytes, bpw_to_bpw_x2

_AUX_EMBED_CANDIDATES: tuple[str, ...] = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "transformer.wte.weight",
    "gpt_neox.embed_in.weight",
    "model.tok_embeddings.weight",
    "tok_embeddings.weight",
    "embed_tokens.weight",
    "embed.weight",
)
_AUX_LM_HEAD_CANDIDATES: tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.lm_head.weight",
    "output.weight",
    "embed_out.weight",
    "head.weight",
)
_AUX_SKIP_TOKENS: tuple[str, ...] = ("visual.", ".visual.", "vision_", "mtp.", ".mtp.", "audio.", "speech.")


def _find_aux_header_key(headers: dict[str, tuple[Any, ...]], role: str) -> str | None:
    cands = _AUX_EMBED_CANDIDATES if role == "embed" else _AUX_LM_HEAD_CANDIDATES
    for k in cands:
        if k in headers:
            return k
    if role == "embed":
        hits = [
            k
            for k in sorted(headers)
            if k.endswith(".weight")
            and not any(tok in k for tok in _AUX_SKIP_TOKENS)
            and k[: -len(".weight")].rsplit(".", 1)[-1] in UTQ_EMBED_LEAF_NAMES
        ]
        if len(hits) == 1:
            return hits[0]
    return None


def _compute_aux_quant_adjustment(
    headers: dict[str, tuple[Any, ...]],
    offloaded_names: list[str],
    *,
    embed_bpw: float | str | None,
    lm_head_bpw: float | str | None,
) -> tuple[int, dict[str, Any]]:
    """Compute exact `utq.v1` resident byte delta when `embed_tokens` and/or `lm_head` are quantized."""
    off_set = set(offloaded_names)
    delta_bytes = 0
    details: dict[str, Any] = {}
    for role, raw_bpw, flag in (
        ("embed", embed_bpw, "--embed-bpw"),
        ("lm_head", lm_head_bpw, "--lm-head-bpw"),
    ):
        if raw_bpw is None:
            continue
        rx2 = bpw_to_bpw_x2(raw_bpw)
        key = _find_aux_header_key(headers, role)
        if key is None:
            raise ValueError(
                f"Cannot apply {flag}: no separate {role}.weight tensor found in checkpoint headers"
            )
        if key in off_set:
            raise ValueError(f"Cannot combine {flag} with --offload-pattern matching {key!r}")
        dt, sh, explicit_nb = _unpack_hdr_entry(headers[key])
        if len(sh) != 2 or sh[0] <= 0 or sh[1] <= 0:
            raise ValueError(f"Expected 2D [V, D] tensor for {key!r}, got shape {sh}")
        comps = _scale_companions(key, headers)
        n_rows, k_cols = _logical_nk(dt, sh, has_scale=bool(comps))
        orig_nb = _tensor_nbytes(dt, sh, explicit_nb)
        for ck in comps:
            if ck not in off_set:
                cdt, csh, cnb = _unpack_hdr_entry(headers[ck])
                orig_nb += _tensor_nbytes(cdt, csh, cnb)
        utq_nb = trellis_bytes(1, n_rows, k_cols, rx2) + srow_bytes(1, n_rows) + su_bytes(k_cols) + UTQ_ALIGN
        delta_bytes += utq_nb - orig_nb
        details[role] = {
            "key": key,
            "shape": [int(n_rows), int(k_cols)],
            "bpw_x2": rx2,
            "bpw": round(0.5 * rx2, 1),
            "orig_bytes": orig_nb,
            "utq_bytes": utq_nb,
            "saved_bytes": orig_nb - utq_nb,
        }
    return delta_bytes, details


def resolve_dense_bpw_pin(
    *,
    scope: str,
    granularity: str,
    dense_bpw: float | str | None,
    layer_ids: list[int],
    layer_projections: dict[int, list[Any]],
) -> tuple[str, int | None, dict[str, Any] | None]:
    """Validate `--dense-bpw` and return `(effective_granularity, dense_rx2, dense_aux_summary)`."""
    if dense_bpw is None:
        return granularity, None, None
    if scope == "experts":
        raise ValueError("--dense-bpw cannot be combined with --scope experts; use --scope all or --scope dense")
    dense_rx2 = bpw_to_bpw_x2(dense_bpw)
    dense_projs = [p for lid in layer_ids for p in layer_projections[lid] if getattr(p, "kind", "") == "dense"]
    if not dense_projs:
        raise ValueError(
            "--dense-bpw requires quantizable dense projections in the selected scope; "
            "pass --scope all or --scope dense on MoE models"
        )
    eff_gran = "projection"
    dense_bytes = sum(p.trellis_bytes(dense_rx2) + p.srow_bytes() for p in dense_projs)
    summary = {
        "bpw_x2": dense_rx2,
        "bpw": round(0.5 * dense_rx2, 1),
        "n_projections": len(dense_projs),
        "trellis_and_srow_bytes": dense_bytes,
    }
    return eff_gran, dense_rx2, summary


__all__ = [
    "_compute_aux_quant_adjustment",
    "_find_aux_header_key",
    "resolve_dense_bpw_pin",
]
