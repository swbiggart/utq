# SPDX-License-Identifier: Apache-2.0
"""Option B terminal renderer (ANSI-16 memory bar + layer sparkline) for `utq plan` (stdlib-only)."""
from __future__ import annotations

import re
from typing import Any

from .._cli_util import GIB, sgr, terminal_width, use_color
from .._core.encode_tui import _build_layer_ruler
from ._active_bytes import active_summary

_RICH_MIN_WIDTH = 80
_SPARK_CHUNK = 64
_ACTIVE_LABEL = "Active/token (modeled):"

# Restrained height-graded bpw visual grammar using standard 16 ANSI colors.
_RATE_STYLE: dict[int, tuple[str, str]] = {
    2: ("dim", "▁"),           # 1.0 bpw
    3: ("dim", "▁"),           # 1.5 bpw
    4: ("dim", "▂"),           # 2.0 bpw
    5: ("cyan", "▂"),          # 2.5 bpw
    6: ("dim", "▃"),           # 3.0 bpw
    7: ("green", "▆"),         # 3.5 bpw
    8: ("magenta", "█"),       # 4.0 bpw
    9: ("magenta_bold", "█"),  # 4.5 bpw
    10: ("yellow", "▆"),       # 5.0 bpw
    11: ("yellow", "█"),       # 5.5 bpw
    12: ("yellow_bold", "█"),  # 6.0 bpw
    **{r: ("yellow_bold", "█") for r in range(13, 17)},
}


def _wrap_rate_spec(spec: str, max_content_width: int, cont_indent: str) -> list[str]:
    """Wrap a comma-separated rate_spec cleanly on commas without mid-token breaks."""
    tokens = str(spec).split(",")
    lines: list[str] = []
    cur = ""
    limit = max(24, max_content_width)
    for i, tok in enumerate(tokens):
        piece = tok if i == len(tokens) - 1 else tok + ","
        if cur and len(cur) + len(piece) > limit:
            lines.append(cur)
            cur = piece
        else:
            cur += piece
    if cur:
        lines.append(cur)
    if not lines:
        return [""]
    return [lines[0]] + [cont_indent + ln for ln in lines[1:]]


def _extract_layer_entries(plan: dict[str, Any]) -> list[tuple[int, int, bool, tuple[int, int]]]:
    """Return sorted `[(layer_id, bpw_x2, is_mixed_proj, (min_rx2, max_rx2)), ...]`."""
    raw_layers = plan.get("layers") or {}
    out: list[tuple[int, int, bool, tuple[int, int]]] = []
    for k, v in sorted(raw_layers.items(), key=lambda kv: int(kv[0])):
        lid = int(k)
        rx2 = int(v["bpw_x2"])
        projs = v.get("projections")
        is_mixed = bool(v.get("mixed_projections", False))
        lo, hi = rx2, rx2
        if isinstance(projs, dict) and projs:
            prates = {int(p["bpw_x2"]) for p in projs.values() if isinstance(p, dict) and "bpw_x2" in p}
            if prates:
                lo, hi = min(prates), max(prates)
                if len(prates) > 1:
                    is_mixed = True
        out.append((lid, rx2, is_mixed, (lo, hi)))
    return out


def _render_memory_bar(
    fixed_g: float, quant_g: float, kv_g: float, target_g: float, bar_w: int
) -> str:
    tot = fixed_g + quant_g + kv_g
    denom = max(tot, target_g, 1e-6)
    n_fix = max(1, int(round(bar_w * fixed_g / denom))) if fixed_g > 0 else 0
    n_kv = max(1, int(round(bar_w * kv_g / denom))) if kv_g > 0 else 0
    n_q = int(round(bar_w * quant_g / denom)) if quant_g > 0 else 0
    while n_fix + n_q + n_kv > bar_w:
        if n_q > 1:
            n_q -= 1
        elif n_fix > 1:
            n_fix -= 1
        elif n_kv > 1:
            n_kv -= 1
        else:
            break
    n_free = max(0, bar_w - n_fix - n_q - n_kv)
    return (
        sgr("█" * n_fix, "yellow", enabled=True)
        + sgr("█" * n_q, "green", enabled=True)
        + sgr("█" * n_kv, "cyan", enabled=True)
        + sgr("░" * n_free, "dim", enabled=True)
    )


def _format_rec_plain(rec: str, pred_gain_pct: float) -> str:
    if rec == "mixed_recommended":
        return f"Mixed precision recommended. (predicted KL reduction: {pred_gain_pct:.1f}% vs uniform)"
    if pred_gain_pct > 0.0:
        return f"Uniform precision is sufficient. (predicted KL reduction: {pred_gain_pct:.1f}% vs uniform)"
    return "Uniform precision is sufficient."


def _render_plan_single_plain(
    plan: dict[str, Any], *, saved_path: str | None, verbose: bool, width: int
) -> str:
    bb = plan["budget_breakdown_bytes"]
    fixed_g = bb["fixed_resident_bytes"] / GIB
    quant_g = bb["quantized_bytes"] / GIB
    kv_g = bb["kv_reserve_bytes"] / GIB
    off_g = bb["offloaded_bytes"] / GIB
    res_g = bb["total_resident_bytes"] / GIB
    avg_bpw = float(plan["avg_quant_bpw"])
    entries = _extract_layer_entries(plan)
    n_layers = len(entries)
    if plan.get("target_gib") is not None:
        target_str = f"{float(plan['target_gib']):.2f} GiB resident"
    else:
        target_str = f"{float(plan['target_bpw']):.2f} bpw average"

    parts = [f"quantized {quant_g:.2f} GiB", f"fixed {fixed_g:.2f} GiB"]
    if kv_g > 0:
        parts.append(f"KV {kv_g:.2f} GiB")
    if off_g > 0:
        parts.append(f"offloaded {off_g:.2f} GiB")

    uniform_counts: dict[int, int] = {}
    mixed_count = 0
    for _, rx2, is_mixed, _ in entries:
        if is_mixed:
            mixed_count += 1
        else:
            uniform_counts[rx2] = uniform_counts.get(rx2, 0) + 1
    dist_parts = [f"{uniform_counts[r]}x {r / 2:.1f}b" for r in sorted(uniform_counts)]
    if mixed_count:
        dist_parts.append(f"{mixed_count}x mixed")
    dist_note = f" ({', '.join(dist_parts)})" if dist_parts else ""

    lines = [
        f"Model:      {plan['model_dir_name']}",
        f"Target:     {target_str}",
        f"Resident:   {res_g:.2f} GiB ({', '.join(parts)})",
        *([f"{_ACTIVE_LABEL} {active_summary(plan)}"] if "active_bytes_per_token" in plan else []),
        f"Weighted avg bpw: {avg_bpw:.2f} bpw ({n_layers} layers{dist_note})",
    ]
    if isinstance(plan.get("memory_budget"), dict):
        mb = plan["memory_budget"]
        lines.append(
            f"Hardware:   TP={mb['tensor_parallel_size']} x {mb['device_memory_bytes'] / GIB:.1f} GiB "
            f"(util={mb['gpu_memory_utilization']:.2f}, max_len={mb['max_model_len']}, "
            f"kv={mb['kv_cache_dtype']}, safe_w={mb['safe_weight_budget_bytes'] / GIB:.2f} GiB, "
            f"margin={mb['fits_margin_bytes'] / GIB:.2f} GiB)"
        )
    spec_lines = _wrap_rate_spec(str(plan["rate_spec"]), max(32, min(width, 96) - 12), " " * 12)
    lines.append(f"Rates:      {spec_lines[0]}")
    lines.extend(spec_lines[1:])
    if "recommendation" in plan:
        advice = _format_rec_plain(plan["recommendation"], float(plan["predicted_kl_reduction_vs_uniform_pct"]))
        lines.append(f"Advice:     {advice}")

    if verbose:
        for lid, rx2, is_mixed, (lo, hi) in entries:
            linfo = plan["layers"][str(lid)]
            codebook = linfo.get("codebook_id", linfo.get("cb_id"))
            rate_lbl = f"mixed {lo / 2:.1f}-{hi / 2:.1f} bpw" if is_mixed else f"{rx2 / 2:.1f} bpw"
            lines.append(f"  L{lid:03d}: {rate_lbl} (cb={codebook}, {linfo['bytes'] / GIB:.3f} GiB)")
    if saved_path:
        lines.append(f"Saved:      {saved_path}")
    return "\n".join(lines)


def _rich_advice(plan: dict[str, Any], eff_w: int) -> str:
    if "recommendation" not in plan:
        return ""
    kl_cut = float(plan["predicted_kl_reduction_vs_uniform_pct"])
    rec = str(plan["recommendation"])
    if eff_w < 92:
        rec_str = (
            sgr("● mixed", "green_bold", enabled=True)
            if rec == "mixed_recommended"
            else sgr("○ uniform", "dim", enabled=True)
        )
    else:
        rec_str = (
            sgr("● Mixed precision recommended.", "green_bold", enabled=True)
            if rec == "mixed_recommended"
            else sgr("○ Uniform precision is sufficient.", "dim", enabled=True)
        )
    kl_str = (
        sgr(f"-{kl_cut:.1f}% vs uniform", "magenta_bold", enabled=True)
        if kl_cut > 0.0
        else sgr("0.0% vs uniform", "dim", enabled=True)
    )
    return sgr("   KL ", "dim", enabled=True) + kl_str + "   " + rec_str


def _render_plan_single_rich(
    plan: dict[str, Any], *, saved_path: str | None, verbose: bool, width: int
) -> str:
    eff_w = min(max(width, _RICH_MIN_WIDTH), 96)
    bb = plan["budget_breakdown_bytes"]
    fixed_g = bb["fixed_resident_bytes"] / GIB
    quant_g = bb["quantized_bytes"] / GIB
    kv_g = bb["kv_reserve_bytes"] / GIB
    off_g = bb["offloaded_bytes"] / GIB
    res_g = bb["total_resident_bytes"] / GIB
    target_gib = plan.get("target_gib")
    target_g = float(target_gib) if target_gib is not None else res_g
    avg_bpw = float(plan["avg_quant_bpw"])
    entries = _extract_layer_entries(plan)
    n_layers = len(entries)

    indent = " " * 19
    content_w = eff_w - len(indent)

    def _kv(label: str, val: str) -> str:
        return "  " + sgr(f"{label:<{len(indent) - 2}}", "dim", enabled=True) + val

    def _visible(text: str) -> int:
        return len(re.sub(r"\x1b\[[0-9;]*m", "", text))

    def _wrap_items(items: list[str], sep: str = "   ") -> list[str]:
        rows: list[str] = []
        for item in items:
            if rows and _visible(rows[-1] + sep + item) <= content_w:
                rows[-1] += sep + item
            else:
                rows.append(item)
        return rows

    title_l = str(plan["model_dir_name"])
    title_r = f"{plan['granularity']} plan · {n_layers} layers"
    title_w = eff_w - len(title_r) - 2
    if len(title_l) > title_w:
        title_l = title_l[:title_w - 1] + "…"
    pad = eff_w - len(title_l) - len(title_r)

    if target_gib is not None:
        mem_tail = sgr(f"{res_g:.2f}", "bold", enabled=True) + sgr(f" / {target_g:.2f} GiB", "dim", enabled=True)
    else:
        mem_tail = sgr(f"{res_g:.2f} GiB", "bold", enabled=True)

    bar_w = min(54, content_w - 2 - _visible(mem_tail))
    bar = _render_memory_bar(fixed_g, quant_g, kv_g, target_g, bar_w)
    legend_mem_parts = [
        sgr("■", "yellow", enabled=True) + f" fixed {fixed_g:.2f}G",
        sgr("■", "green", enabled=True) + f" quant {quant_g:.2f}G",
        sgr("■", "cyan", enabled=True) + f" kv {kv_g:.2f}G",
    ]
    if off_g > 0.0:
        legend_mem_parts.append(sgr(f"offloaded {off_g:.2f}G", "dim", enabled=True))

    lines: list[str] = [
        sgr(title_l, "bold", enabled=True) + (" " * pad) + sgr(title_r, "dim", enabled=True),
        "",
        _kv(
            "Weighted avg bpw",
            sgr(f"{avg_bpw:.3f} bpw", "bold", enabled=True) + _rich_advice(plan, eff_w),
        ),
        _kv("Resident:", f"{bar}  {mem_tail}"),
        *(indent + row for row in _wrap_items(legend_mem_parts)),
        *([_kv(_ACTIVE_LABEL + " ", active_summary(plan))] if "active_bytes_per_token" in plan else []),
    ]
    if isinstance(plan.get("memory_budget"), dict):
        mb = plan["memory_budget"]
        hardware = _wrap_items([
            f"TP={mb['tensor_parallel_size']} x {mb['device_memory_bytes'] / GIB:.1f} GiB",
            sgr(f"max_len={mb['max_model_len']} kv={mb['kv_cache_dtype']}", "dim", enabled=True),
            sgr(f"margin={mb['fits_margin_bytes'] / GIB:.2f} GiB", "dim", enabled=True),
        ], sep="  ")
        lines.append(_kv("Hardware", hardware[0]))
        lines.extend(indent + row for row in hardware[1:])

    # Print layer sparkline ONLY when rates vary or any layer has mixed projections!
    uniform_counts: dict[int, int] = {}
    mixed_count = 0
    for _, rx2, is_mixed, _ in entries:
        if is_mixed:
            mixed_count += 1
        else:
            uniform_counts[rx2] = uniform_counts.get(rx2, 0) + 1
    rates_vary = (len(uniform_counts) > 1) or (mixed_count > 0)

    if entries and rates_vary:
        lines.append("")
        chunk_sz = min(_SPARK_CHUNK, content_w)
        for start in range(0, n_layers, chunk_sz):
            chunk = entries[start : start + chunk_sz]
            cells: list[str] = []
            for _, rx2, is_mixed, _ in chunk:
                if is_mixed:
                    cells.append(sgr("◈", "magenta_bold", enabled=True))
                else:
                    st, ch = _RATE_STYLE.get(rx2, ("dim", "▃"))
                    cells.append(sgr(ch, st, enabled=True))
            strip = "".join(cells)
            if start == 0:
                lines.append(_kv(f"Layers ({n_layers})", strip))
            else:
                lines.append(indent + strip)
            ruler = _build_layer_ruler([lid for lid, _, _, _ in chunk])
            if ruler:
                lines.append(indent + sgr(ruler, "dim", enabled=True))

        legend_items = []
        for rx2 in sorted(uniform_counts):
            st, ch = _RATE_STYLE.get(rx2, ("dim", "▃"))
            legend_items.append(
                sgr(ch, st, enabled=True) + f" {rx2 / 2:.1f}b"
                + sgr(f" ({uniform_counts[rx2]})", "dim", enabled=True)
            )
        if mixed_count:
            legend_items.append(
                sgr("◈", "magenta_bold", enabled=True) + " mixed" + sgr(f" ({mixed_count})", "dim", enabled=True)
            )
        lines.extend(indent + row for row in _wrap_items(legend_items))

    lines.append("")
    spec_lines = _wrap_rate_spec(str(plan["rate_spec"]), content_w, indent)
    lines.append(_kv("Rate spec", sgr(spec_lines[0], "dim", enabled=True)))
    for sl in spec_lines[1:]:
        lines.append(sgr(sl, "dim", enabled=True))

    if verbose:
        lines.append("")
        for lid, rx2, is_mixed, (lo, hi) in entries:
            linfo = plan["layers"][str(lid)]
            codebook = linfo.get("codebook_id", linfo.get("cb_id"))
            rate_lbl = f"mixed {lo / 2:.1f}-{hi / 2:.1f} bpw" if is_mixed else f"{rx2 / 2:.1f} bpw"
            lines.append(
                "  "
                + sgr(f"L{lid:03d}", "dim", enabled=True)
                + f"  {rate_lbl} (cb={codebook}, {linfo['bytes'] / GIB:.3f} GiB)"
            )
    if saved_path:
        path = str(saved_path)
        lines.append(_kv("Saved", path[:content_w]))
        lines.extend(indent + path[i:i + content_w] for i in range(content_w, len(path), content_w))
    return "\n".join(lines)


def _multi_heading(plan: dict[str, Any], *, color: bool) -> str:
    header = f"{'Target':<9} {'Avg bpw':>8}  {'Resident:':>9}  {'Quant':>7}  {'Fixed':>6}"
    if any("recommendation" in p for p in plan["plans"].values()):
        header += f"  {'KL cut':>7}  " + (" " if color else "") + "Recommendation"
    return header


def _multi_advice(plan: dict[str, Any], *, color: bool) -> str:
    if "recommendation" not in plan:
        return ""
    gain = float(plan["predicted_kl_reduction_vs_uniform_pct"])
    mixed = plan["recommendation"] == "mixed_recommended"
    if color:
        label = sgr("● mixed", "green", enabled=True) if mixed else sgr("○ uniform", "dim", enabled=True)
        delta = sgr(f"{min(0.0, -gain):>6.1f}%", "magenta" if gain > 0 else "dim", enabled=True)
        return f"  {delta}   {label}"
    label = "Mixed precision recommended." if mixed else "Uniform precision is sufficient."
    delta = f"-{gain:.1f}%" if gain > 0 else "0.0%"
    return f"  {delta:>7}  {label}"


def _render_plan_multi_plain(plan: dict[str, Any], *, saved_path: str | None) -> str:
    ps = plan["shard_pool_summary"]
    uniq = int(ps["unique_shards_to_encode"])
    tot = int(ps["total_layer_shards_across_targets"])
    reused = int(ps["reused_shards"])
    sav = float(ps["encode_savings_pct"])

    lines = [
        f"Model:      {plan['model_dir_name']} (multi-target: {', '.join(plan['targets'])})",
        f"Shard pool: {uniq} / {tot} unique layer shards ({reused} reused, {sav:.1f}% encode savings)",
        "",
        _multi_heading(plan, color=False),
    ]
    for tkey, p in plan["plans"].items():
        bb = p["budget_breakdown_bytes"]
        res_g = bb["total_resident_bytes"] / GIB
        q_g = bb["quantized_bytes"] / GIB
        f_g = bb["fixed_resident_bytes"] / GIB
        lines.append(
            f"{tkey:<9} {p['avg_quant_bpw']:>8.3f}  {res_g:>7.2f} G  {q_g:>5.2f} G  "
            f"{f_g:>4.2f} G" + _multi_advice(p, color=False)
        )
        if "active_bytes_per_token" in p:
            lines.append(f"  {_ACTIVE_LABEL} {active_summary(p)}")
    if saved_path:
        lines.append(f"Saved:      {saved_path}")
    return "\n".join(lines)


def _render_plan_multi_rich(plan: dict[str, Any], *, saved_path: str | None, width: int) -> str:
    eff_w = min(max(width, _RICH_MIN_WIDTH), 96)
    ps = plan["shard_pool_summary"]
    uniq = int(ps["unique_shards_to_encode"])
    tot = int(ps["total_layer_shards_across_targets"])
    reused = int(ps["reused_shards"])
    sav = float(ps["encode_savings_pct"])

    def _kv(label: str, val: str) -> str:
        return "  " + sgr(f"{label:<17}", "dim", enabled=True) + val

    title_l = str(plan["model_dir_name"])
    title_r = f"multi-target plan · {len(plan['plans'])} budgets"
    pad = max(2, eff_w - len(title_l) - len(title_r))

    pool_w = 12 if eff_w < 92 else 18
    n_u = int(round(pool_w * uniq / max(tot, 1)))
    n_r = max(1, pool_w - n_u) if reused > 0 else 0
    if n_u + n_r > pool_w:
        n_u = max(0, pool_w - n_r)
    pool_bar = sgr("█" * n_u, "cyan", enabled=True) + sgr("█" * n_r, "green", enabled=True)
    pool_tail = (
        sgr(f" (-{sav:.1f}%, {reused} reused)", "green", enabled=True)
        if eff_w < 92
        else sgr(f"  (-{sav:.1f}% encode work, {reused} reused)", "green", enabled=True)
    )

    pool_label = f"{uniq}/{tot} unique" if eff_w < 92 else f"{uniq}/{tot} unique shards"
    lines = [
        sgr(title_l, "bold", enabled=True) + (" " * pad) + sgr(title_r, "dim", enabled=True),
        "",
        _kv(
            "Shard pool",
            pool_bar
            + "  "
            + sgr(pool_label, "bold", enabled=True)
            + pool_tail,
        ),
        "",
        "  " + sgr(_multi_heading(plan, color=True), "dim", enabled=True),
        "  " + sgr("─" * min(78, eff_w - 4), "dim", enabled=True),
    ]
    for tkey, p in plan["plans"].items():
        bb = p["budget_breakdown_bytes"]
        res_g = bb["total_resident_bytes"] / GIB
        q_g = bb["quantized_bytes"] / GIB
        f_g = bb["fixed_resident_bytes"] / GIB
        lines.append(
            "  "
            + sgr(f"{tkey:<9}", "bold", enabled=True)
            + f" {p['avg_quant_bpw']:>8.3f}"
            + f"  {res_g:>7.2f} G"
            + sgr(f"  {q_g:>5.2f} G", "green", enabled=True)
            + sgr(f"  {f_g:>4.2f} G", "yellow", enabled=True)
            + _multi_advice(p, color=True)
        )
        if "active_bytes_per_token" in p:
            lines.append(_kv(_ACTIVE_LABEL + " ", active_summary(p)))
    if saved_path:
        lines.append("")
        lines.append(_kv("Saved", saved_path))
    return "\n".join(lines)


def render_plan(
    plan: dict[str, Any],
    *,
    saved_path: str | None = None,
    verbose: bool = False,
    color: bool | None = None,
    width: int | None = None,
    stream: Any = None,
) -> str:
    """Render single-target or multi-target `utq plan` output (Option B on rich TTY, clean plain text otherwise)."""
    eff_width = terminal_width(stream=stream) if width is None else int(width)
    want_color = use_color(stream) if color is None else bool(color)
    rich = want_color and eff_width >= _RICH_MIN_WIDTH
    is_multi = "plans" in plan and isinstance(plan.get("plans"), dict)
    profile = plan.get("experimental_profile")
    prefix = f"Plan profile: {profile} [experimental]\n" if profile else ""
    if is_multi:
        if rich:
            return prefix + _render_plan_multi_rich(plan, saved_path=saved_path, width=eff_width)
        return prefix + _render_plan_multi_plain(plan, saved_path=saved_path)
    if rich:
        return prefix + _render_plan_single_rich(plan, saved_path=saved_path, verbose=verbose, width=eff_width)
    return prefix + _render_plan_single_plain(plan, saved_path=saved_path, verbose=verbose, width=eff_width)


__all__ = [
    "_RATE_STYLE",
    "_RICH_MIN_WIDTH",
    "_SPARK_CHUNK",
    "_build_layer_ruler",
    "_extract_layer_entries",
    "_format_rec_plain",
    "_render_memory_bar",
    "_render_plan_multi_plain",
    "_render_plan_multi_rich",
    "_render_plan_single_plain",
    "_render_plan_single_rich",
    "_wrap_rate_spec",
    "render_plan",
]
