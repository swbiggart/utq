# SPDX-License-Identifier: Apache-2.0
"""Markdown and plain-text report renderers for `utq eval` and `utq compare` (stdlib-only)."""
from __future__ import annotations

from typing import Any

from ..vision.detect import vision_notice
from .constants import DEFAULT_CONFIDENT_THRESHOLD, SCHEMA_REPORT, _METRIC_SPECS
from .ppl import _extract_tracks, _report_vision


def _fmt_opt_float(val: Any, fmt: str = "{:.5f}", suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return fmt.format(float(val)) + suffix


def _fmt_pval(val: Any) -> str:
    if val is None:
        return "n/a"
    f = float(val)
    if f == 0.0:
        return "<1e-300"
    if f < 1e-4:
        return f"{f:.2e}"
    return f"{f:.5f}"


def _comparison_notice(comparison: dict, *, markdown: bool = False) -> list[str]:
    vision = comparison.get("vision_quantization") or {}
    lines = []
    if vision.get("mismatch"):
        warning = "Vision quantization differs. The footprints are not directly comparable."
        lines.append(f"> **{warning}**" if markdown else warning)
    for key in ("arm_a", "arm_b"):
        if key == "arm_b" and not vision.get("mismatch"):
            break
        for line in vision_notice(vision.get(key, {}), markdown=markdown):
            if line and vision.get("mismatch"):
                label = comparison[key + "_name"]
                line = f"> {label}: {line[2:]}" if markdown else f"{label}: {line}"
            lines.append(line)
    return lines


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render a `compare_reports()` result as clean GitHub-Flavored Markdown."""
    a_name = str(comparison["arm_a_name"])
    b_name = str(comparison["arm_b_name"])
    lines: list[str] = [
        f"# UTQ Paired Evaluation Comparison: `{a_name}` vs `{b_name}`",
        "",
        f"- **Primary Metric:** `{comparison['metric']}` · **Bootstrap:** `{comparison['n_bootstrap']}` replicates "
        f"(seed `{comparison['seed']}`)",
        "",
    ]
    lines.extend(_comparison_notice(comparison, markdown=True))
    for tname, tres in comparison["tracks"].items():
        p = tres["paired"]
        arm_a = tres["arm_a"]
        arm_b = tres["arm_b"]
        scale = float(_METRIC_SPECS[tres["metric"]]["scale"])
        unit = "%" if scale == 100.0 else ""

        lines.extend([
            f"## Track: `{tname}` (`{p['n_paired_docs']}` paired docs, `{p['scored_tokens']:,}` tokens)",
            "",
            (
                f"| Arm | Disk (GiB) | Peak VRAM (GiB) | {tres['metric_label']} (Mean) "
                "| 95% CI | Median Doc | Top-1 | Conf-Flip | ΔPPL |"
            ),
            "|---|---:|---:|---:|---|---:|---:|---:|---:|",
            (
                f"| `{a_name}` | {_fmt_opt_float(arm_a.get('disk_total_gib'), '{:.3f}')} "
                f"| {_fmt_opt_float(arm_a.get('peak_vram_gib'), '{:.3f}')} "
                f"| {arm_a['mean'] * scale:.5f}{unit} "
                f"| [{arm_a['ci95'][0] * scale:.5f}, {arm_a['ci95'][1] * scale:.5f}]{unit} "
                f"| {arm_a['median_doc'] * scale:.5f}{unit} "
                f"| {_fmt_opt_float(arm_a.get('top1_pct'), '{:.2f}', '%')} "
                f"| {_fmt_opt_float(arm_a.get('confident_flip_pct'), '{:.3f}', '%')} "
                f"| {_fmt_opt_float(arm_a.get('delta_ppl'), '{:+.4f}')} |"
            ),
            (
                f"| `{b_name}` | {_fmt_opt_float(arm_b.get('disk_total_gib'), '{:.3f}')} "
                f"| {_fmt_opt_float(arm_b.get('peak_vram_gib'), '{:.3f}')} "
                f"| {arm_b['mean'] * scale:.5f}{unit} "
                f"| [{arm_b['ci95'][0] * scale:.5f}, {arm_b['ci95'][1] * scale:.5f}]{unit} "
                f"| {arm_b['median_doc'] * scale:.5f}{unit} "
                f"| {_fmt_opt_float(arm_b.get('top1_pct'), '{:.2f}', '%')} "
                f"| {_fmt_opt_float(arm_b.get('confident_flip_pct'), '{:.3f}', '%')} "
                f"| {_fmt_opt_float(arm_b.get('delta_ppl'), '{:+.4f}')} |"
            ),
            "",
            "### Paired Bootstrap Result (`arm_a - arm_b`)",
            "",
            "| Statistic | Value |",
            "|---|---|",
            f"| Mean Difference (`A - B`) | `{p['delta_a_minus_b'] * scale:+.6f}{unit}` |",
            f"| Median Doc Difference (`A - B`) | `{p['median_doc_delta_a_minus_b'] * scale:+.6f}{unit}` |",
            f"| Paired 95% Bootstrap CI | `[{p['ci95'][0] * scale:+.6f}, {p['ci95'][1] * scale:+.6f}]{unit}` |",
            f"| Paired SE / z-score | `{p['paired_se'] * scale:.6f}` / `{_fmt_opt_float(p['z_score'], '{:+.2f}')}` |",
            (
                "| Two-Sided p-value (bootstrap / normal) "
                f"| `{_fmt_pval(p['p_value_bootstrap'])}` / `{_fmt_pval(p['p_value_normal'])}` |"
            ),
            (
                f"| Per-Doc Win Rate (`{a_name}`) | `{p['arm_a_doc_wins']}/{p['n_paired_docs']}` "
                f"(`{p['arm_a_doc_win_pct']:.2f}%`, sign-test `p = {_fmt_pval(p['sign_test_p_value'])}`) |"
            ),
            f"| Verdict | **`{p['status']}`** (winner: `{p['winner']}`) |",
            "",
        ])

        by_dom = tres.get("by_domain") or {}
        if by_dom:
            lines.extend([
                "### Per-Domain Paired Breakdown",
                "",
                f"| Domain | Docs | `{a_name}` | `{b_name}` | Delta (`A - B`) | 95% CI | `{a_name}` Wins | Status |",
                "|---|---:|---:|---:|---:|---|---:|---|",
            ])
            for dom, dp in sorted(by_dom.items()):
                lines.append(
                    f"| `{dom}` | {dp['n_paired_docs']} "
                    f"| {dp['arm_a_mean'] * scale:.5f}{unit} "
                    f"| {dp['arm_b_mean'] * scale:.5f}{unit} "
                    f"| {dp['delta_a_minus_b'] * scale:+.5f}{unit} "
                    f"| [{dp['ci95'][0] * scale:+.5f}, {dp['ci95'][1] * scale:+.5f}] "
                    f"| {dp['arm_a_doc_wins']}/{dp['n_paired_docs']} ({dp['arm_a_doc_win_pct']:.1f}%) "
                    f"| `{dp['status']}` |"
                )
            lines.append("")

    return "\n".join(lines)


def render_eval_markdown(report: dict[str, Any]) -> str:
    """Render a `utq eval` JSON report as concise GitHub-Flavored Markdown."""
    arm = str(report.get("arm_name") or "utq")
    fp = report.get("footprint") or {}
    lines: list[str] = [
        f"# UTQ Evaluation Report: `{arm}`",
        "",
        (
            f"- **Schema:** `{report.get('schema', SCHEMA_REPORT)}` · "
            f"**KL Precision:** `{report.get('kl_precision', 'fp64_unclamped')}` (unclamped)"
        ),
        f"- **Artifact Footprint:** `{_fmt_opt_float(fp.get('disk_total_gib'), '{:.3f}')} GiB` disk · "
        f"`{_fmt_opt_float(fp.get('device_vram_post_load_gib'), '{:.3f}')} GiB` post-load VRAM · "
        f"`{_fmt_opt_float(fp.get('peak_vram_gib'), '{:.3f}')} GiB` peak VRAM",
        "",
    ]
    lines.extend(vision_notice(_report_vision(report, check_identity=False), markdown=True))
    tracks = _extract_tracks(report)
    for tname, tdata in tracks.items():
        s = tdata["summary"]
        lines.extend([
            f"## Track: `{tname}` (`{s['n_docs']}` docs, `{s['scored_tokens']:,}` tokens)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Forward KL (Mean, 95% CI) | `{s['mean_kl']:.6f}` `[{s['kl_ci95'][0]:.6f}, {s['kl_ci95'][1]:.6f}]` |",
            f"| Forward KL (Median Doc) | `{s['median_doc_kl']:.6f}` |",
            f"| Reverse KL (Mean) | `{s['mean_rev_kl']:.6f}` |",
            f"| Top-1 / Top-5 Agreement | `{s['top1_pct']:.3f}%` / `{s['top5_pct']:.3f}%` |",
            (
                f"| Confident-Flip Rate (`p_T >= {s.get('confident_threshold', DEFAULT_CONFIDENT_THRESHOLD):.2f}`) "
                f"| `{s['confident_flip_pct']:.4f}%` (`{s['confident_flips']}/{s['confident_tokens']}`) |"
            ),
            (
                f"| Teacher PPL -> Student PPL (ΔPPL) | `{s['teacher_ppl']:.4f}` -> `{s['student_ppl']:.4f}` "
                f"(`{s['delta_ppl']:+.4f}`, `{s['delta_ppl_pct']:+.2f}%`) |"
            ),
            f"| Min Token KL / Negative KL Tokens | `{s['min_token_kl']:.3e}` / `{s['neg_kl_token_count']}` |",
            "",
        ])
        by_dom = tdata.get("by_domain") or {}
        if len(by_dom) > 1:
            lines.extend([
                "### Domain Breakdown",
                "",
                "| Domain | Docs | Tokens | Forward KL | Reverse KL | Top-1 | Conf-Flip | ΔPPL |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for dom, ds in sorted(by_dom.items()):
                lines.append(
                    f"| `{dom}` | {ds['n_docs']} | {ds['tokens']:,} "
                    f"| {_fmt_opt_float(ds.get('mean_kl'), '{:.6f}')} "
                    f"| {_fmt_opt_float(ds.get('mean_rev_kl'), '{:.6f}')} "
                    f"| {_fmt_opt_float(ds.get('top1_pct'), '{:.2f}', '%')} "
                    f"| {_fmt_opt_float(ds.get('confident_flip_pct'), '{:.3f}', '%')} "
                    f"| {_fmt_opt_float(ds.get('delta_ppl'), '{:+.4f}')} |"
                )
            lines.append("")
    return "\n".join(lines)


def render_eval_summary(report: dict[str, Any], *, saved_paths: list[str] | None = None) -> str:
    """Render a concise plain-text per-track summary for `utq eval`."""
    arm = str(report.get("arm_name") or "utq")
    fp = report.get("footprint") or {}
    lines: list[str] = [f"Model:      {arm}"]
    lines.extend(vision_notice(_report_vision(report, check_identity=False)))
    fp_parts: list[str] = []
    if fp.get("disk_total_gib") is not None:
        fp_parts.append(f"{float(fp['disk_total_gib']):.2f} GiB disk")
    if fp.get("device_vram_post_load_gib") is not None:
        fp_parts.append(f"{float(fp['device_vram_post_load_gib']):.2f} GiB post-load VRAM")
    if fp.get("peak_vram_gib") is not None:
        fp_parts.append(f"{float(fp['peak_vram_gib']):.2f} GiB peak VRAM")
    if fp_parts:
        lines.append(f"Footprint:  {', '.join(fp_parts)}")

    tracks = _extract_tracks(report)
    for tname, tdata in tracks.items():
        s = tdata["summary"]
        lines.append(f"Track:      {tname} ({int(s['n_docs'])} docs, {int(s['scored_tokens']):,} tokens)")
        lines.append(
            f"  Forward KL:     {float(s['mean_kl']):.6f} "
            f"(95% CI [{float(s['kl_ci95'][0]):.6f}, {float(s['kl_ci95'][1]):.6f}], "
            f"median {float(s['median_doc_kl']):.6f})"
        )
        lines.append(
            f"  Top-1 / Top-5:  {float(s['top1_pct']):.2f}% / {float(s['top5_pct']):.2f}%"
        )
        lines.append(
            f"  Confident flip: {float(s['confident_flip_pct']):.3f}% "
            f"({int(s['confident_flips'])}/{int(s['confident_tokens'])})"
        )
        lines.append(
            f"  Delta PPL:      {float(s['delta_ppl']):+.4f} "
            f"({float(s['teacher_ppl']):.4f} -> {float(s['student_ppl']):.4f})"
        )
    for sp in saved_paths or []:
        lines.append(f"Saved:      {sp}")
    return "\n".join(lines) + "\n"


def render_comparison_summary(comparison: dict[str, Any], *, saved_paths: list[str] | None = None) -> str:
    """Render a concise plain-text summary for `utq compare`."""
    a_name = str(comparison["arm_a_name"])
    b_name = str(comparison["arm_b_name"])
    lines: list[str] = [f"Compare:    {a_name} vs {b_name}"]
    lines.extend(_comparison_notice(comparison))
    for tname, tres in comparison["tracks"].items():
        p = tres["paired"]
        arm_a = tres["arm_a"]
        arm_b = tres["arm_b"]
        scale = float(_METRIC_SPECS[tres["metric"]]["scale"])
        unit = "%" if scale == 100.0 else ""
        winner = str(p["winner"])
        if winner == "arm_a":
            winner_disp = a_name
        elif winner == "arm_b":
            winner_disp = b_name
        else:
            winner_disp = winner.lower()
        lines.append(
            f"Track:      {tname} ({int(p['n_paired_docs'])} paired docs, {int(p['scored_tokens']):,} tokens)"
        )
        lines.append(f"Metric:     {tres['metric_label']}")
        lines.append(
            f"  {a_name}: {arm_a['mean'] * scale:.5f}{unit} "
            f"(95% CI [{arm_a['ci95'][0] * scale:.5f}, {arm_a['ci95'][1] * scale:.5f}]{unit})"
        )
        lines.append(
            f"  {b_name}: {arm_b['mean'] * scale:.5f}{unit} "
            f"(95% CI [{arm_b['ci95'][0] * scale:.5f}, {arm_b['ci95'][1] * scale:.5f}]{unit})"
        )
        lines.append(
            f"  Difference: {p['delta_a_minus_b'] * scale:+.6f}{unit} (A - B, "
            f"95% CI [{p['ci95'][0] * scale:+.6f}, {p['ci95'][1] * scale:+.6f}]{unit}, "
            f"p={_fmt_pval(p['p_value_bootstrap'])})"
        )
        lines.append(
            f"  Doc wins:   {int(p['arm_a_doc_wins'])}/{int(p['n_paired_docs'])} "
            f"({float(p['arm_a_doc_win_pct']):.1f}%) for {a_name}"
        )
        lines.append(f"  Verdict:    {p['status']} (winner: {winner_disp})")
    for sp in saved_paths or []:
        lines.append(f"Saved:      {sp}")
    return "\n".join(lines) + "\n"


__all__ = [
    "_fmt_opt_float",
    "_fmt_pval",
    "render_comparison_markdown",
    "render_comparison_summary",
    "render_eval_markdown",
    "render_eval_summary",
]
