# SPDX-License-Identifier: Apache-2.0
"""Zero-copy flat ragged lane-major storage builders for fused N-rate (`K=2..8`) MoE dispatch."""
from __future__ import annotations

from typing import Any

from .dual_rate import build_dual_bank_storage
from .layout import _mark_lm_trellis, transcode_to_lane_major

MAX_MULTI_RATE_BUCKETS = 8


def _pack_flat_proj(
    mx: Any,
    norm: dict[str, Any],
    ordered_sigs: list[tuple[Any, list[int]]],
    sig_slot: int,
    slice_fn: Any,
) -> tuple[dict[str, Any], list[tuple[Any, Any, Any, Any | None]]]:
    """Transcode experts into one flat 1D lane-major buffer + zero-copy per-bucket views."""
    num_e = int(norm["E"])
    n_rt, n_cb = int(norm["n_rt"]), int(norm["n_cb"])
    chunks: list[Any] = []
    span_specs: list[tuple[int, int, int, int]] = []
    bucket_meta: list[tuple[Any, Any, Any | None]] = []
    word_offs = [0] * num_e
    cursor = 0

    for sig, experts in ordered_sigs:
        _cb, r = sig[sig_slot]
        tw_b, sr_b, su_b, b_b = slice_fn(mx, norm, experts, r)
        tw_lm = transcode_to_lane_major(tw_b, rate_x2=r)
        eb = len(experts)
        nw = 4 * r
        exp_words = n_rt * n_cb * nw
        start = cursor
        for local_i, global_e in enumerate(experts):
            word_offs[global_e] = start + local_i * exp_words
        end = start + eb * exp_words
        chunks.append(tw_lm.reshape(-1))
        span_specs.append((start, end, eb, nw))
        bucket_meta.append((sr_b, su_b, b_b))
        cursor = end

    w_flat = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
    s_row_g = norm["s_row"] if norm["s_row"].dtype == mx.float32 else norm["s_row"].astype(mx.float32)
    s_u_g = norm["s_u"] if norm["s_u"].dtype == mx.uint32 else norm["s_u"].astype(mx.uint32)
    word_off_arr = mx.array(word_offs, dtype=mx.uint64)
    rcb_vals = [((int(norm["cbs"][e]) << 4) | int(norm["rates"][e])) for e in range(num_e)]
    rate_cb_arr = mx.array(rcb_vals, dtype=mx.uint8)
    mx.eval(w_flat, s_row_g, s_u_g, word_off_arr, rate_cb_arr)

    views: list[tuple[Any, Any, Any, Any | None]] = []
    for (start, end, eb, nw), (sr_b, su_b, b_b) in zip(span_specs, bucket_meta):
        tw_view = _mark_lm_trellis(w_flat[start:end].reshape(eb, n_rt, n_cb, nw))
        views.append((tw_view, sr_b, su_b, b_b))

    pairs = tuple(sorted({(int(norm["cbs"][e]), int(norm["rates"][e])) for e in range(num_e)}))
    proj_bank = {
        "w_flat": w_flat,
        "word_off": word_off_arr,
        "rate_cb": rate_cb_arr,
        "s_row": s_row_g,
        "s_u": s_u_g,
        "su_per_e": int(bool(norm["su_per_e"])),
        "pairs": pairs,
        "pad_n": int(norm["pad_n"]),
        "pad_k": int(norm["pad_k"]),
        "orig_n": int(norm["orig_n"]),
        "orig_k": int(norm["orig_k"]),
        "rcb_tuple": tuple(rcb_vals),
    }
    return proj_bank, views


def build_multi_rate_storage(
    mx: Any,
    gn: dict[str, Any],
    un: dict[str, Any],
    dn: dict[str, Any],
    *,
    slice_fn: Any,
    shared_gu_su: bool,
    eff_layout: str,
) -> tuple[dict[str, Any], list[tuple[Any, list[int], tuple[Any, ...], tuple[Any, Any, Any]]]] | None:
    """Build zero-copy flat ragged lane-major storage for K=2..8 active `(cb, rate)` buckets."""
    if eff_layout != "lane_major":
        return None
    num_e = int(gn["E"])
    sig_to_experts: dict[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], list[int]] = {}
    g_pairs: set[tuple[int, int]] = set()
    u_pairs: set[tuple[int, int]] = set()
    d_pairs: set[tuple[int, int]] = set()
    for e in range(num_e):
        gs = (int(gn["cbs"][e]), int(gn["rates"][e]))
        us = (int(un["cbs"][e]), int(un["rates"][e]))
        ds = (int(dn["cbs"][e]), int(dn["rates"][e]))
        g_pairs.add(gs)
        u_pairs.add(us)
        d_pairs.add(ds)
        sig_to_experts.setdefault((gs, us, ds), []).append(e)

    if len(sig_to_experts) < 2:
        return None
    if (
        len(g_pairs) > MAX_MULTI_RATE_BUCKETS
        or len(u_pairs) > MAX_MULTI_RATE_BUCKETS
        or len(d_pairs) > MAX_MULTI_RATE_BUCKETS
    ):
        return None

    ordered_sigs = [(sig, sig_to_experts[sig]) for sig in sorted(sig_to_experts)]
    g_bank, g_views = _pack_flat_proj(mx, gn, ordered_sigs, 0, slice_fn)
    u_bank, u_views = _pack_flat_proj(mx, un, ordered_sigs, 1, slice_fn)
    d_bank, d_views = _pack_flat_proj(mx, dn, ordered_sigs, 2, slice_fn)
    if shared_gu_su:
        u_bank["s_u"] = g_bank["s_u"]

    bucket_items: list[tuple[Any, list[int], tuple[Any, ...], tuple[Any, Any, Any]]] = []
    for (sig, experts), (gtw, gsr, gsu, gb), (utw, usr, usu, ub), (dtw, dsr, dsu, db) in zip(
        ordered_sigs, g_views, u_views, d_views
    ):
        if shared_gu_su:
            usu = gsu
        bucket_items.append((sig, list(experts), (gtw, gsr, gsu, utw, usr, usu, dtw, dsr, dsu), (gb, ub, db)))

    multi_banks = {
        "E": num_e,
        "gate": g_bank,
        "up": u_bank,
        "down": d_bank,
        "shared_gu_su": bool(shared_gu_su),
        "gu_same_rcb": g_bank["rcb_tuple"] == u_bank["rcb_tuple"],
    }
    return multi_banks, bucket_items


def build_bucket_items_fallback(
    mx: Any,
    gn: dict[str, Any],
    un: dict[str, Any],
    dn: dict[str, Any],
    *,
    slice_fn: Any,
    shared_gu_su: bool,
    eff_layout: str,
) -> list[tuple[Any, list[int], tuple[Any, ...], tuple[Any, Any, Any]]]:
    """Standard per-bucket slicing fallback when neither DualRate nor MultiRate storage applies."""
    num_e = int(gn["E"])
    sig_to_experts: dict[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], list[int]] = {}
    for e in range(num_e):
        sig = (
            (int(gn["cbs"][e]), int(gn["rates"][e])),
            (int(un["cbs"][e]), int(un["rates"][e])),
            (int(dn["cbs"][e]), int(dn["rates"][e])),
        )
        sig_to_experts.setdefault(sig, []).append(e)
    bucket_items: list[tuple[Any, list[int], tuple[Any, ...], tuple[Any, Any, Any]]] = []
    for sig in sorted(sig_to_experts):
        experts = sig_to_experts[sig]
        (_gc, gr), (_uc, ur), (_dc, dr) = sig
        gtw, gsr, gsu, gb = slice_fn(mx, gn, experts, gr)
        utw, usr, usu, ub = slice_fn(mx, un, experts, ur)
        if shared_gu_su and not gn["su_per_e"]:
            usu = gsu
        dtw, dsr, dsu, db = slice_fn(mx, dn, experts, dr)
        if eff_layout == "lane_major":
            gtw = transcode_to_lane_major(gtw)
            utw = transcode_to_lane_major(utw)
            dtw = transcode_to_lane_major(dtw)
        bucket_items.append((sig, list(experts), (gtw, gsr, gsu, utw, usr, usu, dtw, dsr, dsu), (gb, ub, db)))
    return bucket_items


def build_per_expert_storage(
    mx: Any,
    gn: dict[str, Any],
    un: dict[str, Any],
    dn: dict[str, Any],
    *,
    slice_fn: Any,
    shared_gu_su: bool,
    eff_layout: str,
    strict_bounds: bool,
    has_bias: bool,
    act_mode: int | None,
    activation: Any | None,
    allow_dual_bank: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[tuple[Any, list[int], tuple[Any, ...], tuple[Any, Any, Any]]]]:
    """Select DualRate banks, flat MultiRate banks, or per-bucket fallback storage."""
    if allow_dual_bank:
        dual_built = build_dual_bank_storage(
            mx, gn, un, dn,
            slice_fn=slice_fn,
            shared_gu_su=shared_gu_su,
            eff_layout=eff_layout,
            strict_bounds=strict_bounds,
            has_bias=has_bias,
            act_mode=act_mode,
            activation=activation,
        )
        if dual_built is not None:
            dual_banks, triplet_specs = dual_built
            items = [(sig, experts, tensors, (None, None, None)) for sig, experts, tensors in triplet_specs]
            return dual_banks, None, items
    mr_built = build_multi_rate_storage(
        mx, gn, un, dn,
        slice_fn=slice_fn,
        shared_gu_su=shared_gu_su,
        eff_layout=eff_layout,
    )
    if mr_built is not None:
        multi_banks, items = mr_built
        return None, multi_banks, items
    items = build_bucket_items_fallback(
        mx, gn, un, dn,
        slice_fn=slice_fn,
        shared_gu_su=shared_gu_su,
        eff_layout=eff_layout,
    )
    return None, None, items


def banks_from_dual_banks(mx: Any, switch: Any) -> dict[str, Any] | None:
    """Adapt `_dual_banks` into flat ragged multi-rate banks for non-DualRate geometries."""
    db = getattr(switch, "_dual_banks", None)
    if db is None:
        return None
    for bkey, idxs in (("gu_banks", (0, 2)), ("dn_banks", (0,))):
        b0, b1 = db[bkey][0], db[bkey][1]
        if any(b0[i] is not b1[i] for i in idxs):
            return None
    num_e = int(switch.num_experts)
    h, inter = int(switch.input_dims), int(switch.hidden_dims)

    def _pack_two(
        b0: Any,
        sr0: Any,
        b1: Any,
        sr1: Any,
        pair: tuple[tuple[int, int], tuple[int, int]],
        routes: list[int],
        s_u: Any,
        pad_n: int,
        pad_k: int,
    ) -> dict[str, Any]:
        same_bank = b0 is b1
        n0 = int(b0.size)
        w0_exp = n0 // int(b0.shape[0])
        if same_bank:
            w_flat = b0.reshape(-1)
            w1_exp = w0_exp
            pairs: tuple[tuple[int, int], ...] = (pair[0],)
        else:
            w_flat = mx.concatenate([b0.reshape(-1), b1.reshape(-1)], axis=0)
            w1_exp = int(b1.size) // int(b1.shape[0])
            pairs = (pair[0], pair[1])
        offs = [0] * num_e
        rcbs = [0] * num_e
        sr_rows: list[Any] = [None] * num_e
        for e in range(num_e):
            packed = int(routes[e])
            bank_i, loc = packed >> 16, packed & 0xFFFF
            cb_i, r_i = pair[0] if (same_bank or bank_i == 0) else pair[1]
            rcbs[e] = (cb_i << 4) | r_i
            if same_bank or bank_i == 0:
                offs[e] = loc * w0_exp
                sr_rows[e] = sr0[loc : loc + 1]
            else:
                offs[e] = n0 + loc * w1_exp
                sr_rows[e] = sr1[loc : loc + 1]
        s_row_g = mx.concatenate(sr_rows, axis=0)
        word_off = mx.array(offs, dtype=mx.uint64)
        rate_cb = mx.array(rcbs, dtype=mx.uint8)
        mx.eval(w_flat, s_row_g, word_off, rate_cb)
        return {
            "w_flat": w_flat, "word_off": word_off, "rate_cb": rate_cb,
            "s_row": s_row_g, "s_u": s_u, "su_per_e": 0, "pairs": pairs,
            "pad_n": pad_n, "pad_k": pad_k, "orig_n": pad_n, "orig_k": pad_k,
            "rcb_tuple": tuple(rcbs),
        }

    g0, gs0, u0, us0 = db["gu_banks"][0]
    g1, gs1, u1, us1 = db["gu_banks"][1]
    d0, ds0 = db["dn_banks"][0]
    d1, ds1 = db["dn_banks"][1]
    g_bank = _pack_two(g0, gs0, g1, gs1, db["gu_pair"], db["routes_gu"], db["gu_su"], inter, h)
    u_bank = _pack_two(u0, us0, u1, us1, db["gu_pair"], db["routes_gu"], db["gu_su"], inter, h)
    d_bank = _pack_two(d0, ds0, d1, ds1, db["dn_pair"], db["routes_dn"], db["dn_su"], h, inter)
    return {
        "E": num_e, "gate": g_bank, "up": u_bank, "down": d_bank,
        "shared_gu_su": True, "gu_same_rcb": True,
    }
