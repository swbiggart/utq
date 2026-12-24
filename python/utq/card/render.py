# SPDX-License-Identifier: Apache-2.0
"""Markdown rendering and atomic generation of Hugging Face model cards (stdlib-only)."""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import stat
import urllib.parse
from typing import Any

from .._core.compat import is_valid_hex64
from .._core.shard_prov import write_text_atomic
from .capabilities import (
    MIN_TRANSFORMERS_QUANTIZER_VERSION,
    RUNTIME_CAPABILITIES,
    VERIFIED_VLLM_VERSION,
)
from .summary import (
    DEFAULT_OTHER_LICENSE_NAME,
    DEFAULT_SPEC_REPO_URL,
    DEFAULT_X_HANDLE,
    _fmt_bpw,
    _fmt_bytes,
    _fmt_gib,
    summarize_utq_dir,
)

_COLLECTION_URL_RX = re.compile(r"^https://huggingface\.co/collections/[^\s\[\]()<>]+$")
_COLL_SEG_RX = re.compile(r"^[A-Za-z0-9._-]+$")
_X_HANDLE_RX = re.compile(r"^[A-Za-z0-9_]{1,15}$")
_MAX_FAMILY_TABLE_BYTES = 65536


def _validate_collection_url(collection_url: str | None) -> str:
    clean_coll = (collection_url or "").strip()
    if not clean_coll:
        return ""
    u = urllib.parse.urlsplit(clean_coll)
    segs = [s for s in u.path.split("/") if s]
    bad = (not _COLLECTION_URL_RX.match(clean_coll) or u.scheme != "https" or u.netloc != "huggingface.co"
           or bool(u.query or u.fragment) or "?" in clean_coll or "#" in clean_coll or len(segs) != 3
           or segs[0] != "collections" or any(s in (".", "..") or not _COLL_SEG_RX.match(s) for s in segs[1:]))
    if bad:
        raise ValueError(
            "--collection-url must be a valid https://huggingface.co/collections/<owner>/<slug> URL "
            f"with no traversal, query, or Markdown delimiters, got {collection_url!r}"
        )
    return clean_coll


def _validate_x_handle(x_handle: str | None) -> str:
    raw = (x_handle or "").strip()
    clean_x = raw[1:] if raw.startswith("@") else raw
    if clean_x and not _X_HANDLE_RX.match(clean_x):
        raise ValueError(f"--x-handle must be 1-15 alphanumeric/underscore characters, got {x_handle!r}")
    return clean_x


def _shields_escape(segment: str) -> str:
    return segment.replace("-", "--").replace("_", "__")


def _read_bounded_family_table(path: str | pathlib.Path) -> str:
    p = pathlib.Path(path).expanduser()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(p), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"--family-table must be a regular file: {p}")
        if st.st_size > _MAX_FAMILY_TABLE_BYTES:
            raise ValueError(
                f"--family-table exceeds {_MAX_FAMILY_TABLE_BYTES} byte limit ({st.st_size} B): {p}"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(_MAX_FAMILY_TABLE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_FAMILY_TABLE_BYTES:
        raise ValueError(f"--family-table exceeds {_MAX_FAMILY_TABLE_BYTES} byte limit: {p}")
    return raw.decode("utf-8")


def _yaml_quote(value: str) -> str:
    """Emit a safe single-line YAML scalar (stdlib-only)."""
    clean = value.replace("\r", " ").replace("\n", " ").strip()
    if (
        clean
        and all(ch.isalnum() or ch in "._/-" for ch in clean)
        and clean[0] != "-"
        and (clean[0] != "." or (clean.startswith("./") and len(clean) > 2))
    ):
        return clean
    escaped = clean.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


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


def render_model_card(
    summary: dict[str, Any],
    *,
    repo_id: str,
    license_id: str | None = "auto",
    license_name: str | None = None,
    license_link: str | None = None,
    base_model: str | None = None,
    title: str | None = None,
    spec_repo_url: str = DEFAULT_SPEC_REPO_URL,
    x_handle: str | None = DEFAULT_X_HANDLE,
    collection_url: str | None = None,
    family_table_markdown: str | None = None,
    eval_report: dict[str, Any] | None = None,
    measured_vram_gib: float | None = None,
) -> str:
    """Render a factual, engine-neutral Hugging Face `README.md` from a verified UTQ summary."""
    clean_repo = repo_id.strip()
    if not clean_repo:
        raise ValueError("repo_id must be a non-empty Hugging Face repository identifier (e.g. 'org/Model-UTQ')")

    if not license_id or license_id.strip().lower() == "auto":
        resolved_license = str(summary.get("detected_license") or "other")
    else:
        resolved_license = license_id.strip()

    heading = (title or clean_repo).strip()
    repo_base = spec_repo_url.rstrip("/")
    spec_url = f"{repo_base}/blob/main/SPEC.md"
    integrating_url = f"{repo_base}/blob/main/INTEGRATING.md"
    clean_x = _validate_x_handle(x_handle)
    clean_coll = _validate_collection_url(collection_url)
    gh_img = "https://img.shields.io/badge/UTQ-utq.v1-0F766E?logo=github&logoColor=white"
    badges: list[str] = [f"[![UTQ (utq.v1) on GitHub]({gh_img})]({repo_base})"]
    if clean_coll:
        hf_img = "https://img.shields.io/badge/Hugging_Face-UTQ_Collection-FFD21E?logo=huggingface&logoColor=black"
        badges.append(f"[![UTQ Hugging Face Collection]({hf_img})]({clean_coll})")
    if clean_x:
        esc_x = _shields_escape(clean_x)
        x_img = f"https://img.shields.io/badge/Follow-%40{esc_x}-111827?logo=x&logoColor=white"
        badges.append(f"[![Follow @{clean_x} on X]({x_img})](https://x.com/{clean_x})")
    header_links = " ".join(badges)

    pkg_mode = str(summary["packaging_mode"])
    total_bytes = int(summary["total_bytes"])
    utq_bytes = int(summary["utq_shard_bytes"])
    pt_bytes = int(summary["passthrough_shard_bytes"])
    ple_bytes = int(summary.get("ple_bytes") or 0)
    non_ple_bytes = int(summary.get("non_ple_weight_bytes") or max(0, total_bytes - ple_bytes))
    aux_bytes = int(summary["aux_files_bytes"])
    all_bytes = int(summary["all_files_bytes"])

    min_rx2 = int(summary["min_rate_x2"])
    max_rx2 = int(summary["max_rate_x2"])
    avg_bpw = float(summary["avg_quant_bpw"])
    if min_rx2 == max_rx2 and min_rx2 > 0:
        rate_desc = f"{_fmt_bpw(min_rx2)} bpw (uniform)"
    elif min_rx2 > 0:
        rate_desc = f"{_fmt_bpw(min_rx2)}–{_fmt_bpw(max_rx2)} bpw (weighted avg {avg_bpw:.2f} bpw)"
    else:
        rate_desc = "n/a"

    cb_parts = [f"`{c['name']}` ({c['n_tensors']})" for c in summary.get("codebooks") or []]
    cb_desc = ", ".join(cb_parts) if cb_parts else "n/a"

    kind_counts: dict[str, int] = summary.get("kind_counts") or {}
    kind_parts = [f"{k}: {v}" for k, v in kind_counts.items()]
    kind_desc = ", ".join(kind_parts) if kind_parts else "0"
    has_moe = kind_counts.get("moe", 0) > 0
    has_non_moe = any(cnt > 0 for k, cnt in kind_counts.items() if k != "moe")

    lines: list[str] = [
        "---",
        f"license: {_yaml_quote(resolved_license)}",
    ]
    if resolved_license == "other":
        resolved_lic_name = (license_name or DEFAULT_OTHER_LICENSE_NAME).strip()
        lines.append(f"license_name: {_yaml_quote(resolved_lic_name)}")
        primary_lic = summary.get("primary_license_file")
        resolved_lic_link = (
            license_link.strip()
            if (license_link and license_link.strip())
            else (f"./{primary_lic}" if primary_lic else None)
        )
        if resolved_lic_link:
            lines.append(f"license_link: {_yaml_quote(resolved_lic_link)}")

    lines.append("pipeline_tag: text-generation")
    if base_model and base_model.strip():
        lines.append(f"base_model: {_yaml_quote(base_model.strip())}")
        lines.append("base_model_relation: quantized")
    tag_lines: list[str] = [
        "tags:",
        "  - utq",
        "  - utq-v1",
        "  - quantization",
        "  - trellis-quantization",
        "  - utq_source",
    ]
    if min_rx2 == max_rx2 and min_rx2 > 0:
        tag_lines.append(f"  - utq_bpw:{_fmt_bpw(min_rx2)}")
    elif avg_bpw > 0:
        tag_lines.append(f"  - utq_bpw:{avg_bpw:.2f}")
    compat_fp = summary.get("compat_fingerprint")
    if is_valid_hex64(compat_fp):
        tag_lines.append(f"  - utq_compat_id:{str(compat_fp).strip().lower()}")

    eff_bpw = float(summary.get("effective_weight_bpw") or 0.0)
    est_res_gib = summary.get("estimated_resident_gib")

    ple_banner = (
        f" · **Weight split (stored):** **{_fmt_gib(non_ple_bytes)} non-PLE weights** + "
        f"**{_fmt_gib(ple_bytes)} PLE table** = **{_fmt_gib(total_bytes)} Total**"
        if ple_bytes > 0
        else ""
    )
    lines.extend(tag_lines)
    lines.extend([
        "---",
        "",
        f"# {heading}",
        "",
        header_links,
        "",
        f"This repository contains a verified **`utq.v1`** (Unified Trellis Quantization) checkpoint "
        f"(`packaging_mode: {pkg_mode}`, **{rate_desc}**, **{_fmt_gib(total_bytes)}** weights{ple_banner}). "
        "The same `.safetensors` shards execute directly across NVIDIA CUDA and Apple Silicon Metal/MLX "
        "without re-encoding.",
        "",
        "## Checkpoint Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Format | `{summary['schema_version']}` (`min_reader_version = {summary['min_reader_version']}`) |",
        f"| Packaging Mode | `{pkg_mode}` |",
        f"| Weight Files (`weights_gib`) | **{_fmt_gib(total_bytes)}** ({_fmt_bytes(total_bytes)}) |",
        (
            f"| Quantized UTQ Shards (`utq_shards_gib`) | {summary['n_utq_shards']} shard(s), "
            f"{_fmt_gib(utq_bytes)} ({_fmt_bytes(utq_bytes)}) |"
        ),
        (
            f"| Passthrough Shards (`passthrough_gib`) | {summary['n_passthrough_shards']} shard(s), "
            f"{_fmt_gib(pt_bytes)} ({_fmt_bytes(pt_bytes)}), {summary['n_passthrough_tensors']} tensor(s) |"
        ),
        *(
            [
                f"| Non-PLE Weights (stored) | **{_fmt_gib(non_ple_bytes)}** ({_fmt_bytes(non_ple_bytes)}) |",
                f"| Offloaded PLE Table (stored) | **{_fmt_gib(ple_bytes)}** ({_fmt_bytes(ple_bytes)}) |",
            ]
            if ple_bytes > 0
            else []
        ),
        (
            f"| Checkpoint Directory (`checkpoint_gib`) | **{_fmt_gib(all_bytes)}** "
            f"(weights + {_fmt_gib(aux_bytes)} metadata/tokenizer) |"
        ),
        f"| Quantized Tensors | {summary['n_quantized_tensors']} ({kind_desc}) |",
        f"| Nominal Quantized Precision (`avg_quant_bpw`) | {rate_desc} |",
        (
            f"| Effective Weight Precision (`effective_weight_bpw`) | {eff_bpw:.2f} bpw |"
            if eff_bpw > 0
            else "| Effective Weight Precision (`effective_weight_bpw`) | n/a |"
        ),
        f"| Codebooks | {cb_desc} |",
        f"| 16 KB Shard Alignment | {summary['aligned_shards']} / {summary['n_shards']} shard(s) |",
    ])
    if est_res_gib is not None:
        lines.append(f"| Estimated Resident (`estimated_resident_gib`) | {float(est_res_gib):.3f} GiB |")
    if measured_vram_gib is not None:
        lines.append(f"| Measured Peak GPU VRAM (`measured_vram_gib`) | **{float(measured_vram_gib):.3f} GiB** |")
    else:
        lines.append("| Measured Peak GPU VRAM (`measured_vram_gib`) | not measured |")
    if summary.get("architectures"):
        arch_str = ", ".join(f"`{a}`" for a in summary["architectures"])
        lines.append(f"| Architecture | {arch_str} |")
    elif summary.get("model_type"):
        lines.append(f"| Model Type | `{summary['model_type']}` |")
    if summary.get("required_features"):
        feat_str = ", ".join(f"`{f}`" for f in summary["required_features"])
        lines.append(f"| Required Features | {feat_str} |")
    if summary.get("base_revision"):
        lines.append(f"| Base Revision | `{summary['base_revision']}` |")
    if summary.get("base_manifest_sha256"):
        bsha = str(summary["base_manifest_sha256"])
        lines.append(f"| Base Manifest SHA-256 | `{bsha[:16]}...` (`{bsha}`) |")
    if summary.get("copied_notices"):
        notice_str = ", ".join(f"`{n}`" for n in summary["copied_notices"])
        lines.append(f"| Bundled Upstream Notices | {notice_str} |")

    enc_meta = summary.get("encoder_metadata") or {}
    if enc_meta:
        enc_parts = [f"`{k}={enc_meta[k]}`" for k in sorted(enc_meta)]
        lines.append(f"| Quantizer Provenance | {', '.join(enc_parts)} |")

    if len(summary.get("rates") or []) > 1:
        lines.extend([
            "",
            "### Precision Breakdown",
            "",
            "| Bits per Weight (bpw) | `bpw_x2` | Quantized Tensors |",
            "|---:|---:|---:|",
        ])
        for r in summary["rates"]:
            lines.append(f"| {r['bpw']:.1f} | `{r['bpw_x2']}` | {r['n_tensors']} |")

    if eval_report is not None:
        lines.extend(
            _render_eval_results_lines(
                eval_report,
                expected_utq_config_sha256=summary.get("utq_config_sha256"),
            )
        )
    else:
        lines.extend([
            "",
            "## Evaluation results",
            "",
            "No evaluation report supplied.",
        ])

    w_str = _fmt_gib(total_bytes)
    utq_str = _fmt_gib(utq_bytes)
    pt_str = _fmt_gib(pt_bytes)
    weight_col = f"{w_str} ({utq_str} + {pt_str})"

    lines.extend([
        "",
        "## Runtime Support & Quickstart",
        "",
        "| Runtime | Target Hardware | Packaging | All-In Weights (`utq` + `passthrough`) | Capabilities |",
        "|---|---|---|---:|---|",
    ])
    for cap in RUNTIME_CAPABILITIES:
        lines.append(
            f"| {cap.runtime} | {cap.hardware} | {cap.packaging} | {weight_col} | {cap.status} |"
        )

    lines.extend([
        "",
        f"### 1. vLLM (NVIDIA CUDA, verified on vLLM {VERIFIED_VLLM_VERSION})",
        "",
        "```bash",
        "pip install vllm utq",
        f"vllm serve {clean_repo} --quantization utq",
        "```",
    ])
    if has_moe and not has_non_moe:
        lines.extend([
            "",
            "> Note: Aligned MoE-only checkpoints support `TP>=1` in vLLM (`complete` or verified `overlay`); "
            "hybrid, dense, and embedding checkpoints run at `TP=1`.",
        ])
    elif has_moe and has_non_moe:
        lines.extend([
            "",
            "> Note: This hybrid checkpoint quantizes both MoE and dense/auxiliary projections and runs at `TP=1` in vLLM "
            "(`TP>1` is supported for MoE-only UTQ checkpoints).",
        ])

    lines.extend([
        "",
        "### 2. mlx-lm (Apple Silicon, dense & MoE)",
        "",
        "```bash",
        'pip install "mlx-lm>=0.32.2" utq',
        f'utq mlx generate {clean_repo} --prompt "The capital of France is" --max-tokens 64',
        "```",
        "",
        "### 3. PyTorch / Hugging Face (`utq.hf.load()` or `AutoHfQuantizer`)",
        "",
        "```bash",
        'pip install "utq[hf]"',
        "```",
        "",
        "```python",
        "import utq.hf",
        "",
        f'model, tokenizer = utq.hf.load("{clean_repo}", device="cuda")',
        'inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")',
        "output = model.generate(**inputs, max_new_tokens=64)",
        "print(tokenizer.decode(output[0], skip_special_tokens=True))",
        "```",
        "",
        f"With `transformers >= {MIN_TRANSFORMERS_QUANTIZER_VERSION}`, complete checkpoints also load via "
        "standard `AutoModelForCausalLM.from_pretrained()` after calling `utq.hf.register()`:",
        "",
        "```python",
        "import utq.hf",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "",
        "utq.hf.register()",
        f'tok = AutoTokenizer.from_pretrained("{clean_repo}")',
        f'model = AutoModelForCausalLM.from_pretrained("{clean_repo}", device_map="cuda:0")',
        "```",
    ])

    lines.extend([
        "",
        "### 4. Local Verification",
        "",
        "```bash",
        "pip install utq",
        "utq verify ./local-checkpoint-dir --check-sha256",
        "```",
    ])

    if family_table_markdown and family_table_markdown.strip():
        lines.extend([
            "",
            "## All UTQ Sizes for This Model",
            "",
            family_table_markdown.strip(),
        ])

    lines.extend([
        "",
        "## Specification, Integration & Credits",
        "",
        f"- **Binary Contract (`utq.v1` Frozen Spec):** [`SPEC.md`]({spec_url})",
        (
            "- **Engine Maintainer Guide (PyTorch, vLLM, MLX, Native C ABI):** "
            f"[`INTEGRATING.md`]({integrating_url})"
        ),
        "- **Automation & Coding Agents:** Run `utq --agent-guide` for preflight checks, cost tiers, and CLI recipes.",
        (
            "- **Format Provenance & Credits:** UTQ builds on trellis and incoherence quantization work from "
            "**QTIP** (Tseng et al., NeurIPS 2024), **QuIP#** (Tseng et al., ICML 2024), "
            "**EXL3** (`turboderp-org/exllamav3`), **TFQ5 / TensorFold** (`ashhart/TensorFold`), "
            "Apple Silicon Metal 4 NAX kernel patterns from **TurboNAX** (`davidtai/turbonax`), "
            "and clean-room hardware-budgeting / workflow insights from **FITQ 2.0** (`Morrowmake/fitq`) and "
            "**CuteAFD** (`tpurtell/cuteafd`)."
        ),
        "- **Upstream Model License:** Quantized weights are derivative works of the upstream base model; "
        "see the bundled upstream `LICENSE*` / `NOTICE*` files in this repository.",
        *(
            [
                "",
                f"Quantized with **[UTQ (`utq.v1`)]({repo_base})** — follow **[@{clean_x}](https://x.com/{clean_x})**"
                " on X for new quantization releases, benchmarks, and updates."
                + (f" Browse all published checkpoints in the [UTQ Collection]({clean_coll})." if clean_coll else ""),
            ]
            if clean_x
            else []
        ),
        "",
    ])
    return "\n".join(lines)


def generate_model_card(
    model_dir: str | pathlib.Path,
    *,
    repo_id: str,
    out_path: str | pathlib.Path | None = None,
    license_id: str | None = "auto",
    license_name: str | None = None,
    license_link: str | None = None,
    base_model: str | None = None,
    title: str | None = None,
    spec_repo_url: str = DEFAULT_SPEC_REPO_URL,
    x_handle: str | None = DEFAULT_X_HANDLE,
    collection_url: str | None = None,
    family_table_path: str | pathlib.Path | None = None,
    eval_report_path: str | pathlib.Path | None = None,
    measured_vram_gib: float | None = None,
    strict_align: bool = False,
    check_sha256: bool = False,
    allow_empty_passthrough: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Verify `model_dir`, render an engine-neutral HF `README.md`, and optionally write it atomically."""
    if measured_vram_gib is not None and (not math.isfinite(float(measured_vram_gib)) or float(measured_vram_gib) <= 0):
        raise ValueError(f"--measured-vram-gib must be a positive finite number, got {measured_vram_gib!r}")
    _validate_collection_url(collection_url)
    _validate_x_handle(x_handle)
    family_table_md: str | None = None
    if family_table_path is not None:
        family_table_md = _read_bounded_family_table(family_table_path)
    summary = summarize_utq_dir(
        model_dir,
        strict_align=strict_align,
        check_sha256=check_sha256,
        allow_empty_passthrough=allow_empty_passthrough,
    )
    if summary["packaging_mode"] != "complete":
        raise ValueError(
            f"Cannot generate a model card for {model_dir} (packaging_mode={summary['packaging_mode']!r}). "
            f"Run 'utq finalize {model_dir} --base-dir BASE' first to assemble a self-contained checkpoint."
        )
    eval_report: dict[str, Any] | None = None
    if eval_report_path is not None:
        ep = pathlib.Path(eval_report_path)
        eval_report = json.loads(ep.read_text(encoding="utf-8"))
        if not isinstance(eval_report, dict):
            raise ValueError(f"{ep} must decode to a JSON object")

    markdown = render_model_card(
        summary,
        repo_id=repo_id,
        license_id=license_id,
        license_name=license_name,
        license_link=license_link,
        base_model=base_model,
        title=title,
        spec_repo_url=spec_repo_url,
        x_handle=x_handle,
        collection_url=collection_url,
        family_table_markdown=family_table_md,
        eval_report=eval_report,
        measured_vram_gib=measured_vram_gib,
    )
    if out_path is not None:
        write_text_atomic(pathlib.Path(out_path), markdown)
    return markdown, summary


__all__ = [
    "_render_eval_results_lines",
    "_yaml_quote",
    "generate_model_card",
    "render_model_card",
]
