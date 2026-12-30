# SPDX-License-Identifier: Apache-2.0
"""Gated post-quantization Hybrid PV-Tuning runner with atomic staging and baseline preservation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import time
from collections.abc import Callable, Mapping
from typing import Any

from .._cli_util import CliUsageError
from .._core.paths import _check_raw_dotdot_symlinks, _walk_check_no_symlinks, assert_contained_file
from ..pack import verify_utq_dir

DEFAULT_POST_QUANT_PV_DOCS = 256
DEFAULT_POST_QUANT_DISCRETE_SCOPE = "dense_shared"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_optional_positive_int(raw: Any, flag: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise CliUsageError(f"{flag} must be a positive integer, got {raw!r}")
    return int(raw)


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _assert_no_symlink(path: pathlib.Path, label: str) -> None:
    try:
        _check_raw_dotdot_symlinks(path, label)
        _walk_check_no_symlinks(pathlib.Path(os.path.abspath(str(path))), label, allow_macos_os_root=True)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc


def _prepare_clean_sibling_dir(path: pathlib.Path, label: str, *, cleanup: bool = True) -> None:
    _assert_no_symlink(path, f"utq convert({label})")
    if not path.exists():
        return
    if path.is_dir() and not any(path.iterdir()):
        if cleanup:
            path.rmdir()
        return
    raise CliUsageError(
        f"Refusing to clobber existing non-empty {label} path: {path} "
        "(inspect before retrying; if --output is missing, this directory may hold the only pre-PV baseline)"
    )


def _move_to_sibling_suffix(src_dir: pathlib.Path, out_dir: pathlib.Path, suffix: str) -> pathlib.Path:
    dst = out_dir.with_name(f"{out_dir.name}{suffix}")
    if os.path.lexists(dst):
        _assert_no_symlink(dst, f"utq convert({suffix})")
        if dst.is_dir() and not any(dst.iterdir()):
            dst.rmdir()
        else:
            dst = out_dir.with_name(f"{out_dir.name}{suffix}.{os.getpid()}.{time.time_ns()}")
    os.rename(src_dir, dst)
    return dst


def _normalize_custom_gate_result(raw: Any) -> tuple[bool, str, dict[str, Any] | None]:
    if isinstance(raw, bool):
        return raw, ("custom gate passed" if raw else "custom gate rejected"), None
    if hasattr(raw, "passed") and hasattr(raw, "to_dict"):
        passed = bool(raw.passed)
        reasons = [str(r) for r in (getattr(raw, "reasons", ()) or ())]
        return passed, ("3-way gate passed" if passed else ("; ".join(reasons) or "3-way gate rejected")), raw.to_dict()
    if isinstance(raw, Mapping):
        if "passed" in raw:
            passed = bool(raw["passed"])
        elif "status" in raw:
            passed = str(raw["status"]).strip().lower() in ("pass", "passed", "promote", "ok")
        else:
            return False, "custom gate dict missing 'passed' or 'status'", dict(raw)
        reason = str(raw.get("reason") or raw.get("gate_reason") or ("gate passed" if passed else "gate rejected"))
        return passed, reason, dict(raw)
    return False, f"unsupported gate result type {type(raw).__name__}", None


def _load_candidate_pv_manifest(cand_dir: pathlib.Path) -> dict[str, Any] | None:
    for fname in ("pv_tuning_manifest.json", "pv_manifest.json"):
        mp = assert_contained_file(cand_dir, fname, "convert_pv")
        if mp is None:
            continue
        try:
            parsed = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def _check_scalar_pair(
    before: Any, after: Any, *, label: str, checks: list[str]
) -> tuple[bool, bool, str | None, dict[str, Any] | None]:
    """Validate `(before, after)` metric pair; returns `(ok, strictly_improved, err, details)`."""
    if not (_is_finite_number(before) and _is_finite_number(after)):
        return False, False, f"non-finite {label}: {before!r} -> {after!r}", None
    bf, af = float(before), float(after)
    if af > bf:
        return False, False, f"{label} regressed: {bf:.6f} -> {af:.6f}", {f"before_{label}": bf, f"after_{label}": af}
    checks.append(f"{label}={bf:.6f}->{af:.6f}")
    return True, af < bf, None, None


def evaluate_inline_pv_gate(
    pv_res: Mapping[str, Any] | None,
    *,
    pre_pv_dir: pathlib.Path,
    cand_dir: pathlib.Path,
    pv_corpus_sha256: str,
    gate_fn: Callable[..., Any] | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Fail-closed promotion check over PV runner outputs or an injected gate callable."""
    if gate_fn is not None:
        return _normalize_custom_gate_result(
            gate_fn(pv_res=pv_res, pre_pv_dir=pre_pv_dir, cand_dir=cand_dir, pv_corpus_sha256=pv_corpus_sha256)
        )

    res = dict(pv_res) if isinstance(pv_res, Mapping) else {}
    if all(k in res for k in ("corpus_manifest", "baseline_evals", "candidate_evals")):
        from ..pv_tuning.config import PVGateConfig
        from ..pv_tuning.gate import evaluate_pv_gate

        cand_man = assert_contained_file(cand_dir, "pv_tuning_manifest.json", "convert_pv")
        rep = evaluate_pv_gate(
            corpus_manifest=res["corpus_manifest"],
            baseline_evals=res["baseline_evals"],
            candidate_evals=res["candidate_evals"],
            config=PVGateConfig(expected_corpus_sha256=pv_corpus_sha256, require_candidate_manifest=cand_man is not None),
            candidate_manifest=cand_man,
        )
        return _normalize_custom_gate_result(rep)

    cand_manifest = _load_candidate_pv_manifest(cand_dir)
    if cand_manifest is not None:
        m_sha = str(cand_manifest.get("corpus_sha256") or "").strip().lower()
        if m_sha and m_sha != pv_corpus_sha256:
            return (
                False,
                f"candidate manifest corpus_sha256={m_sha!r} disagrees with --pv-corpus {pv_corpus_sha256!r}",
                {"corpus_sha256_match": False},
            )

    gate_obj = res.get("gate")
    if isinstance(gate_obj, Mapping):
        g_passed, g_reason, g_dict = _normalize_custom_gate_result(gate_obj)
        if not g_passed:
            return False, g_reason, g_dict

    checks: list[str] = []
    saw_improvement = False

    for b_key, a_key, lbl in (("before_kl", "after_kl", "kl"), ("before_micro_kl", "after_micro_kl", "micro_kl")):
        if b_key in res or a_key in res:
            ok, imp, err, det = _check_scalar_pair(res.get(b_key), res.get(a_key), label=lbl, checks=checks)
            if not ok:
                return False, err or f"{lbl} gate failed", det
            saw_improvement = saw_improvement or imp

    s2 = res.get("stage2") if isinstance(res.get("stage2"), Mapping) else (
        cand_manifest.get("stage2") if isinstance(cand_manifest, Mapping) else None
    )
    if isinstance(s2, Mapping) and ("initial_val_kl" in s2 or "best_val_kl" in s2):
        ok, imp, err, det = _check_scalar_pair(s2.get("initial_val_kl"), s2.get("best_val_kl"), label="stage2_val_kl", checks=checks)
        if not ok:
            return False, err or "stage2 val_kl regressed", det
        saw_improvement = saw_improvement or imp or (s2.get("improved") is True)

    s1 = res.get("stage1") if isinstance(res.get("stage1"), Mapping) else (
        cand_manifest.get("stage1") if isinstance(cand_manifest, Mapping) else None
    )
    if isinstance(s1, Mapping) and isinstance(s1.get("layers"), list) and s1["layers"]:
        b_vals: list[float] = []
        a_vals: list[float] = []
        for x in s1["layers"]:
            if not isinstance(x, Mapping):
                continue
            if "val_loss_before" in x or "val_loss_after" in x:
                vb, va = x.get("val_loss_before"), x.get("val_loss_after")
                if not (_is_finite_number(vb) and _is_finite_number(va)):
                    return False, f"non-finite block_val_loss: {vb!r} -> {va!r}", None
                b_vals.append(float(vb))
                a_vals.append(float(va))
        if len(b_vals) == len(s1["layers"]) and len(a_vals) == len(s1["layers"]):
            ok, imp, err, det = _check_scalar_pair(sum(b_vals), sum(a_vals), label="block_val_loss", checks=checks)
            if not ok:
                return False, err or "block val_loss regressed", det
            saw_improvement = saw_improvement or imp

    if not checks:
        if isinstance(gate_obj, Mapping):
            return _normalize_custom_gate_result(gate_obj)
        return (
            False,
            "missing before/after PV validation metrics; refusing unverified promotion (pass --pv-skip-gate to force)",
            None,
        )
    if not saw_improvement:
        return False, f"PV-Tuning produced no strict validation improvement ({', '.join(checks)})", {"checks": checks}
    return True, f"passed ({', '.join(checks)})", {"checks": checks}


def preflight_pv_staging_dirs(out_dir: pathlib.Path, *, keep_pre_pv: bool = False, cleanup: bool = True) -> None:
    """Fail fast before encoding if `-o` is a symlink or leftover PV staging directories exist."""
    out_p = pathlib.Path(out_dir).expanduser()
    _assert_no_symlink(out_p, "utq convert(--output)")
    _prepare_clean_sibling_dir(out_p.parent / f".utq-pre-pv.{out_p.name}", "pre-PV staging", cleanup=cleanup)
    _prepare_clean_sibling_dir(out_p.parent / f".utq-pv-cand.{out_p.name}", "PV candidate staging", cleanup=cleanup)
    pre_pv_keep = out_p.with_name(f"{out_p.name}.pre-pv")
    if keep_pre_pv:
        _prepare_clean_sibling_dir(pre_pv_keep, "--keep-pre-pv destination", cleanup=cleanup)
    elif os.path.lexists(pre_pv_keep):
        _assert_no_symlink(pre_pv_keep, "utq convert(.pre-pv)")


def run_gated_post_quant_pv_tune(
    args: argparse.Namespace,
    *,
    model_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    device: str | None,
    gpus: list[int] | None,
    deterministic: bool,
    progress_jsonl: pathlib.Path | None = None,
    pv_runner_fn: Callable[..., dict[str, Any]] | None = None,
    gate_fn: Callable[..., Any] | None = None,
    verify_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run gated post-quantization PV-Tuning with atomic staging and winner promotion into `out_dir`."""
    from ..pv_tuning.config import PVTuningConfig, Stage1Config, Stage2Config, VALID_DISCRETE_SCOPES, resolve_pv_preset
    from .cmd_tune import _resolve_pv_device, run_pv_pipeline

    out_p = pathlib.Path(out_dir).expanduser()
    if not out_p.is_dir():
        raise CliUsageError(f"Pre-PV checkpoint directory not found: {out_p}")

    raw_corpus = getattr(args, "pv_corpus", None)
    if not raw_corpus or not str(raw_corpus).strip():
        raise CliUsageError("--pv-tune requires explicit --pv-corpus FILE (built with `utq tune build-corpus`)")
    corpus_p = pathlib.Path(str(raw_corpus).strip()).expanduser()
    if not corpus_p.is_file():
        raise CliUsageError(f"--pv-corpus file not found: {corpus_p}")
    pv_corpus_sha256 = _sha256_file(corpus_p)

    raw_pv_docs = getattr(args, "pv_docs", None)
    pv_docs = DEFAULT_POST_QUANT_PV_DOCS if raw_pv_docs is None else _parse_optional_positive_int(raw_pv_docs, "--pv-docs")
    assert pv_docs is not None

    raw_scope = getattr(args, "pv_discrete_scope", None)
    pv_discrete_scope = DEFAULT_POST_QUANT_DISCRETE_SCOPE if raw_scope is None else str(raw_scope).strip().lower()
    if pv_discrete_scope not in VALID_DISCRETE_SCOPES:
        raise CliUsageError(
            f"unsupported --pv-discrete-scope {raw_scope!r}: expected one of {', '.join(sorted(VALID_DISCRETE_SCOPES))}"
        )
    pv_top_experts = _parse_optional_positive_int(getattr(args, "pv_top_experts", None), "--pv-top-experts")

    raw_pv_preset = getattr(args, "pv_preset", None)
    if raw_pv_preset is None:
        eff_pv_preset = "thorough" if str(getattr(args, "preset", None) or "balanced").strip().lower() == "max" else "balanced"
    else:
        eff_pv_preset = str(raw_pv_preset).strip().lower()
    try:
        pv_cycles, s2_steps = resolve_pv_preset(eff_pv_preset)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc

    keep_pre_pv = bool(getattr(args, "keep_pre_pv", False))
    pv_skip_gate = bool(getattr(args, "pv_skip_gate", False))
    check_sha256 = bool(getattr(args, "check_sha256", False))
    seed = int(getattr(args, "seed", 42))
    cal_len = int(getattr(args, "tokens_per_doc", 1024))

    pre_pv_stage = out_p.parent / f".utq-pre-pv.{out_p.name}"
    cand_stage = out_p.parent / f".utq-pv-cand.{out_p.name}"
    keep_dst = out_p.with_name(f"{out_p.name}.pre-pv")
    preflight_pv_staging_dirs(out_p, keep_pre_pv=keep_pre_pv)

    s1_kwargs: dict[str, Any] = {
        "pv_cycles": pv_cycles, "discrete_scope": pv_discrete_scope, "deterministic": deterministic, "seed": seed,
    }
    if pv_top_experts is not None:
        s1_kwargs["top_k_experts"] = pv_top_experts
    pv_cfg = PVTuningConfig(
        stage1=Stage1Config(**s1_kwargs),
        stage2=Stage2Config(steps=s2_steps, deterministic=deterministic, seed=seed),
        device=_resolve_pv_device(device, gpus), deterministic=deterministic, seed=seed,
    )
    runner = pv_runner_fn if pv_runner_fn is not None else run_pv_pipeline
    verifier = verify_fn if verify_fn is not None else verify_utq_dir

    promoted_done = False
    try:
        pv_res = runner(
            mode="run", checkpoint=out_p, base_model=str(model_dir), corpus=str(corpus_p),
            out_dir=cand_stage, config=pv_cfg, cal_docs=pv_docs, cal_len=cal_len, overwrite=False,
            no_tui=bool(getattr(args, "no_tui", False)) or bool(getattr(args, "json", False)),
            quiet=bool(getattr(args, "json", False)), progress_jsonl=progress_jsonl,
        )
        cand_ver = verifier(cand_stage, strict_utq=True, strict_align=True, verify_hashes=check_sha256)
        if not isinstance(cand_ver, Mapping) or not cand_ver.get("ok"):
            raise RuntimeError(f"PV candidate verification failed for {cand_stage}: {cand_ver}")

        if pv_skip_gate:
            gate_passed, gate_reason, gate_report = True, "skipped (--pv-skip-gate)", None
        else:
            gate_passed, gate_reason, gate_report = evaluate_inline_pv_gate(
                pv_res, pre_pv_dir=out_p, cand_dir=cand_stage,
                pv_corpus_sha256=pv_corpus_sha256, gate_fn=gate_fn,
            )

        preserved_path: str | None = None
        if gate_passed:
            os.rename(out_p, pre_pv_stage)
            try:
                os.rename(cand_stage, out_p)
            except BaseException:
                if pre_pv_stage.exists() and not out_p.exists():
                    os.rename(pre_pv_stage, out_p)
                raise
            promoted_done = True
            if keep_pre_pv:
                os.rename(pre_pv_stage, keep_dst)
                preserved_path = str(keep_dst)
            else:
                preserved_path = str(_move_to_sibling_suffix(pre_pv_stage, out_p, ".pre-pv"))
            promoted = "pv"
        else:
            preserved_path = str(_move_to_sibling_suffix(cand_stage, out_p, ".pv-rejected"))
            promoted = "pre_pv"
    except BaseException as exc:
        if promoted_done:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise RuntimeError(
                f"Post-quant PV-Tuning failed after promotion: {exc} "
                f"(PV candidate promoted at {out_p}; pre-PV baseline remains at {pre_pv_stage})"
            ) from exc
        restored = out_p.exists()
        if pre_pv_stage.exists() and not out_p.exists():
            try:
                os.rename(pre_pv_stage, out_p)
                restored = True
            except OSError:
                restored = False
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        rec = [f"baseline intact at {out_p}" if restored else f"baseline remains staged at {pre_pv_stage}"]
        if cand_stage.exists():
            rec.append(f"partial candidate at {cand_stage}")
        raise RuntimeError(f"Post-quant PV-Tuning failed: {exc} ({'; '.join(rec)})") from exc

    result: dict[str, Any] = {
        "ok": True, "out_dir": str(out_p), "promoted": promoted, "gate_passed": gate_passed,
        "gate_skipped": pv_skip_gate, "gate_reason": gate_reason, "pv_corpus_sha256": pv_corpus_sha256,
        "pv_docs": pv_docs, "pv_preset": eff_pv_preset, "pv_discrete_scope": pv_discrete_scope,
        "pv_top_experts": pv_top_experts, "preserved_path": preserved_path,
        "verify": dict(cand_ver), "pv_result": pv_res,
    }
    if gate_report is not None:
        result["gate_report"] = gate_report
    return result


__all__ = [
    "DEFAULT_POST_QUANT_DISCRETE_SCOPE",
    "DEFAULT_POST_QUANT_PV_DOCS",
    "evaluate_inline_pv_gate",
    "preflight_pv_staging_dirs",
    "run_gated_post_quant_pv_tune",
]
