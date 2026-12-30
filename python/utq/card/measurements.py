# SPDX-License-Identifier: Apache-2.0
"""Report checkpoint-specific measurements and the conditions that limit their use."""
from __future__ import annotations

import math
import re
from typing import Any

from .summary import _fmt_gib


def _render_eval_results_lines(
    eval_report: dict[str, Any],
    *,
    expected_utq_config_sha256: str | None = None,
) -> list[str]:
    """Validate and render a `utq.eval_report.v1` JSON report as a Markdown results table."""
    schema = eval_report.get("schema_version") or eval_report.get("schema")
    if schema != "utq.eval_report.v1":
        raise ValueError(f"Expected eval report schema 'utq.eval_report.v1', got {schema!r}")

    if expected_utq_config_sha256:
        meta = eval_report.get("metadata")
        report_sha = str(meta.get("utq_config_sha256") or "").strip().lower() if isinstance(meta, dict) else ""
        if not report_sha:
            raise ValueError(
                "Eval report is missing metadata.utq_config_sha256 and cannot be verified against this checkpoint."
            )
        if report_sha != expected_utq_config_sha256.strip().lower():
            raise ValueError(
                f"Eval report metadata.utq_config_sha256={report_sha!r} does not match checkpoint "
                f"utq_config.json SHA-256={expected_utq_config_sha256!r}."
            )

    tracks: dict[str, dict[str, Any]] = {}
    if isinstance(eval_report.get("tracks"), dict) and eval_report["tracks"]:
        tracks = {str(k): v for k, v in eval_report["tracks"].items() if isinstance(v, dict)}
    elif isinstance(eval_report.get("summary"), dict):
        tname = str(eval_report.get("track") or "default")
        tracks = {tname: eval_report}
    if not tracks:
        raise ValueError("Eval report JSON contains no tracks or summary metrics.")

    arm = str(eval_report.get("arm_name") or "utq")
    engine_kind = str(eval_report.get("engine_kind") or "utq")
    kl_prec = str(eval_report.get("kl_precision") or "fp64_unclamped")
    lines: list[str] = [
        "",
        "## Evaluation results",
        "",
        (
            f"- **Schema:** `utq.eval_report.v1` · **Label:** `{arm}` · "
            f"**Engine:** `{engine_kind}` · **Precision:** `{kl_prec}`"
        ),
        "",
        (
            "| Track | Docs | Scored Tokens | Mean Forward KL (95% CI) | "
            "Median Doc KL | Top-1 | Conf-Flip | ΔPPL | Neg KL |"
        ),
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for tname, tdata in tracks.items():
        s = tdata.get("summary") or {}
        ci = s.get("kl_ci95")
        ci_str = f"[{float(ci[0]):.5f}, {float(ci[1]):.5f}]" if isinstance(ci, list) and len(ci) == 2 else "n/a"
        mean_kl = f"{float(s['mean_kl']):.5f} {ci_str}" if s.get("mean_kl") is not None else "n/a"
        med_kl = f"{float(s['median_doc_kl']):.5f}" if s.get("median_doc_kl") is not None else "n/a"
        top1 = f"{float(s['top1_pct']):.2f}%" if s.get("top1_pct") is not None else "n/a"
        cflip = f"{float(s['confident_flip_pct']):.3f}%" if s.get("confident_flip_pct") is not None else "n/a"
        dppl = f"{float(s['delta_ppl']):+.4f}" if s.get("delta_ppl") is not None else "n/a"
        neg_kl = str(s.get("neg_kl_token_count", "n/a"))
        n_docs = int(s.get("n_docs", 0))
        n_tok = int(s.get("scored_tokens", 0))
        lines.append(
            f"| `{tname}` | {n_docs} | {n_tok:,} | {mean_kl} | {med_kl} | {top1} | {cflip} | {dppl} | {neg_kl} |"
        )
    fp = eval_report.get("footprint") or {}
    if fp.get("device_vram_post_load_gib") is not None or fp.get("peak_vram_gib") is not None:
        vparts: list[str] = []
        if fp.get("device_vram_post_load_gib") is not None:
            vparts.append(f"post-load VRAM `{float(fp['device_vram_post_load_gib']):.3f} GiB`")
        if fp.get("peak_vram_gib") is not None:
            vparts.append(f"eval peak VRAM `{float(fp['peak_vram_gib']):.3f} GiB`")
        lines.append("")
        lines.append(f"- **Measured evaluation memory:** {', '.join(vparts)}")
    return lines


def tier_lines(summary, repo, gpu, tok_s, kv_context, report):
    gpu = (gpu or "").strip()
    if (tok_s is not None or kv_context is not None) and not gpu:
        raise ValueError("--tok-s and --kv-context require --gpu")
    if gpu and not re.fullmatch(r"[\w .()+/-]{1,100}", gpu):
        raise ValueError("--gpu must be a single hardware name")
    if tok_s is not None and (not math.isfinite(tok_s) or tok_s <= 0):
        raise ValueError("--tok-s must be positive and finite")
    if kv_context is not None and kv_context <= 0:
        raise ValueError("--kv-context must be positive")
    speed = f"{tok_s:g} tok/s" if tok_s is not None else "not measured"
    context = f"{kv_context:,} tokens" if kv_context else "not measured"
    tracks = (report or {}).get("tracks") or {(report or {}).get("track", "default"): report or {}}
    kl = []
    if isinstance(tracks, dict):
        for track, data in tracks.items():
            if isinstance(data, dict) and (value := (data.get("summary") or {}).get("mean_kl")) is not None:
                if not math.isfinite(float(value)):
                    raise ValueError("Mean KL must be finite")
                kl.append(f"`{track}` {float(value):.5f}")
    lines = [
        "", "## Tier", "",
        "| Checkpoint | Average bpw | Weights | GPU | Usable KV context | Decode | Forward KL (nats) |",
        "|---|---:|---:|---|---:|---:|---:|",
        f"| `{repo}` | {summary['avg_quant_bpw']:.2f} | {_fmt_gib(summary['total_bytes'])} | "
        f"{gpu or 'unspecified'} | {context} | {speed} | {' · '.join(kl) or 'not measured'} |",
        "", "## Limitations", "",
        "- Quantization can change token probabilities. Check quality on representative prompts.",
    ]
    if not kl:
        lines.append("- No checkpoint-specific forward KL measurement is available.")
    if gpu:
        lines.append("- Context capacity and decode speed depend on the GPU, cache format and concurrency.")
    if summary.get("ple_bytes"):
        lines.append("- Offloading the PLE table requires additional host memory or disk bandwidth.")
    if summary.get("required_features"):
        lines.append("- The reader must implement every required feature listed in the checkpoint summary.")
    if summary.get("has_conversion_recipe"):
        lines.extend(["", "## Reproduce", "", "Verify the distributed files against `utq_recipe.json`.",
                      "A fresh encode can differ across GPUs and toolkits.", "",
                      "```bash", f"utq reproduce {repo}", "```"])
    return lines
