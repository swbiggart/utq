# SPDX-License-Identifier: Apache-2.0
"""Pack compatible expert triplets into two lane-major banks per stage."""
from __future__ import annotations

from typing import Any

from .layout import _mark_lm_trellis, _valid_mlx_bpw_codebook, transcode_to_lane_major

# Supported K=2 (cb_id, bpw_x2) bank pairs.
_PAIRS = (
    ((0, 2), (0, 3)),
    ((0, 2), (0, 4)),
    ((0, 2), (0, 5)),
    ((0, 3), (0, 4)),
    ((0, 3), (0, 5)),
    ((0, 3), (0, 6)),
    ((0, 4), (0, 5)),
    ((0, 4), (0, 6)),
    ((0, 5), (0, 6)),
    ((0, 6), (0, 7)),
    ((0, 7), (2, 8)),
    ((2, 8), (2, 9)),
    ((2, 9), (2, 10)),
)


def _valid_bank_pair(pair: tuple[tuple[int, int], tuple[int, int]]) -> bool:
    if not all(_valid_mlx_bpw_codebook(bpw_x2, codebook) for codebook, bpw_x2 in pair):
        return False
    return pair in _PAIRS or pair[0] == pair[1]


def build_dual_bank_storage(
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
) -> tuple[dict[str, Any], list[tuple[Any, list[int], Any]]] | None:
    """Build zero-copy 2-bank GU and 2-bank DN lane-major storage + contiguous triplet slices.

    Returns `(dual_banks, triplet_specs)` when experts have `<= 2` distinct GU `(cb, rate)` pairs
    and `<= 2` distinct DN `(cb, rate)` pairs (with `gate == up` per expert and `len(triplets) >= 2`).
    Every triplet bucket is a zero-copy axis-0 slice of its GU and DN bank (1.00x GPU memory).
    """
    num_e = int(gn["E"])
    h, inter, h_out = int(gn["orig_k"]), int(gn["orig_n"]), int(dn["orig_n"])
    if (
        eff_layout != "lane_major"
        or strict_bounds
        or has_bias
        or activation is not None
        or act_mode not in (0, 1)
        or h != h_out
        or gn["pad_k"] != h
        or gn["pad_n"] != inter
        or dn["pad_k"] != inter
        or dn["pad_n"] != h
        or gn["su_per_e"]
        or un["su_per_e"]
        or dn["su_per_e"]
        or not shared_gu_su
        or num_e > 512
        or (h % 128) != 0
        or (inter % 128) != 0
    ):
        return None

    gu_set: set[tuple[int, int]] = set()
    dn_set: set[tuple[int, int]] = set()
    cells: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = {}
    for e in range(num_e):
        gs = (int(gn["cbs"][e]), int(gn["rates"][e]))
        us = (int(un["cbs"][e]), int(un["rates"][e]))
        ds = (int(dn["cbs"][e]), int(dn["rates"][e]))
        if gs != us:
            return None
        gu_set.add(gs)
        dn_set.add(ds)
        cells.setdefault((gs, ds), []).append(e)

    if len(cells) < 2 or len(gu_set) > 2 or len(dn_set) > 2:
        return None
    gu_pairs = sorted(gu_set)
    dn_pairs = sorted(dn_set)
    gu_pair_2 = (gu_pairs[0], gu_pairs[1] if len(gu_pairs) == 2 else gu_pairs[0])
    dn_pair_2 = (dn_pairs[0], dn_pairs[1] if len(dn_pairs) == 2 else dn_pairs[0])
    if not (_valid_bank_pair(gu_pair_2) and _valid_bank_pair(dn_pair_2)):
        return None

    gu_banks: list[tuple[Any, Any, Any, Any]] = []
    gu_slices: dict[tuple[int, int], tuple[int, int]] = {}
    routes_gu = [-1] * num_e
    gu_su = None
    for gi, gp in enumerate(gu_pairs):
        order: list[int] = []
        for di, dp in enumerate(dn_pairs):
            exps = cells.get((gp, dp), [])
            lo = len(order)
            order.extend(exps)
            gu_slices[(gi, di)] = (lo, len(order))
        gtw, gsr, gsu, _ = slice_fn(mx, gn, order, gp[1])
        utw, usr, _usu, _ = slice_fn(mx, un, order, gp[1])
        gtw = transcode_to_lane_major(gtw, rate_x2=gp[1])
        utw = transcode_to_lane_major(utw, rate_x2=gp[1])
        gsr = gsr if gsr.dtype == mx.float32 else gsr.astype(mx.float32)
        usr = usr if usr.dtype == mx.float32 else usr.astype(mx.float32)
        if gu_su is None:
            gu_su = gsu if gsu.dtype == mx.uint32 else gsu.astype(mx.uint32)
        mx.eval(gtw, gsr, utw, usr, gu_su)
        gu_banks.append((gtw, gsr, utw, usr))
        for local_i, global_e in enumerate(order):
            routes_gu[global_e] = (gi << 16) | local_i

    dn_banks: list[tuple[Any, Any]] = []
    dn_slices: dict[tuple[int, int], tuple[int, int]] = {}
    routes_dn = [-1] * num_e
    dn_su = None
    for di, dp in enumerate(dn_pairs):
        order = []
        for gi, gp in enumerate(gu_pairs):
            exps = cells.get((gp, dp), [])
            lo = len(order)
            order.extend(exps)
            dn_slices[(gi, di)] = (lo, len(order))
        dtw, dsr, dsu, _ = slice_fn(mx, dn, order, dp[1])
        dtw = transcode_to_lane_major(dtw, rate_x2=dp[1])
        dsr = dsr if dsr.dtype == mx.float32 else dsr.astype(mx.float32)
        if dn_su is None:
            dn_su = dsu if dsu.dtype == mx.uint32 else dsu.astype(mx.uint32)
        mx.eval(dtw, dsr, dn_su)
        dn_banks.append((dtw, dsr))
        for local_i, global_e in enumerate(order):
            routes_dn[global_e] = (di << 16) | local_i

    if -1 in routes_gu or -1 in routes_dn:
        raise ValueError("incomplete dual-bank expert partition")

    if len(gu_banks) == 1:
        gu_banks.append(gu_banks[0])
    if len(dn_banks) == 1:
        dn_banks.append(dn_banks[0])

    triplet_specs = []
    for gi, gp in enumerate(gu_pairs):
        gtw_b, gsr_b, utw_b, usr_b = gu_banks[gi]
        for di, dp in enumerate(dn_pairs):
            exps = cells.get((gp, dp), [])
            if not exps:
                continue
            glo, ghi = gu_slices[(gi, di)]
            dlo, dhi = dn_slices[(gi, di)]
            dtw_b, dsr_b = dn_banks[di]
            gtw_s = gtw_b if (glo == 0 and ghi == int(gtw_b.shape[0])) else _mark_lm_trellis(gtw_b[glo:ghi])
            utw_s = utw_b if (glo == 0 and ghi == int(utw_b.shape[0])) else _mark_lm_trellis(utw_b[glo:ghi])
            gsr_s = gsr_b if (glo == 0 and ghi == int(gsr_b.shape[0])) else gsr_b[glo:ghi]
            usr_s = usr_b if (glo == 0 and ghi == int(usr_b.shape[0])) else usr_b[glo:ghi]
            dtw_s = dtw_b if (dlo == 0 and dhi == int(dtw_b.shape[0])) else _mark_lm_trellis(dtw_b[dlo:dhi])
            dsr_s = dsr_b if (dlo == 0 and dhi == int(dsr_b.shape[0])) else dsr_b[dlo:dhi]
            sig = (gp, gp, dp)
            triplet_specs.append((sig, list(exps), (gtw_s, gsr_s, gu_su, utw_s, usr_s, gu_su, dtw_s, dsr_s, dn_su)))

    dual_banks = {
        "gu_banks": gu_banks,
        "dn_banks": dn_banks,
        "gu_pair": gu_pair_2,
        "dn_pair": dn_pair_2,
        "routes_gu": routes_gu,
        "routes_dn": routes_dn,
        "gu_su": gu_su,
        "dn_su": dn_su,
    }
    return dual_banks, triplet_specs
