# SPDX-License-Identifier: Apache-2.0
"""Deterministic execution context and `EncodeProgressTUI` / callback reporting for `utq.sequential`."""
from __future__ import annotations

import contextlib
import math
import os
import pathlib
import random
from typing import Any, Callable, Iterator, Mapping, Sequence

from utq._core.encode_tui import EncodeProgressTUI, StageSpec

_PHASE_KEYS: tuple[str, ...] = ("capture", "accum", "viterbi", "write")


@contextlib.contextmanager
def deterministic_execution(enabled: bool, *, seed: int = 0x55545131) -> Iterator[None]:
    """Enforce deterministic Torch/cuDNN algorithms and fixed RNG seeds while active.

    When `enabled` is False, this is a zero-overhead no-op leaving global Torch/RNG state untouched.
    """
    if not enabled:
        yield
        return

    prev_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        with _strict_torch(seed):
            yield
    finally:
        if prev_workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_workspace


@contextlib.contextmanager
def _strict_torch(seed: int) -> Iterator[None]:
    import torch

    seed_u32 = int(seed) & 0xFFFFFFFF
    prev_det = bool(torch.are_deterministic_algorithms_enabled())
    prev_warn = (
        bool(torch.is_deterministic_algorithms_warn_only_enabled())
        if callable(getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None))
        else False
    )
    cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
    prev_cudnn_det = getattr(cudnn, "deterministic", None) if cudnn is not None else None
    prev_cudnn_bench = getattr(cudnn, "benchmark", None) if cudnn is not None else None

    py_state = random.getstate()
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    np_mod: Any = None
    np_state: Any = None
    try:
        import numpy as np

        np_mod = np
        np_state = np.random.get_state()
    except ImportError:
        pass

    torch.use_deterministic_algorithms(True, warn_only=False)
    if cudnn is not None:
        cudnn.deterministic = True
        cudnn.benchmark = False
    random.seed(seed_u32)
    torch.manual_seed(seed_u32)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_u32)
    if np_mod is not None:
        np_mod.random.seed(seed_u32)

    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        if cudnn is not None:
            if prev_cudnn_det is not None:
                cudnn.deterministic = prev_cudnn_det
            if prev_cudnn_bench is not None:
                cudnn.benchmark = prev_cudnn_bench
        random.setstate(py_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_states)
        if np_mod is not None and np_state is not None:
            np_mod.random.set_state(np_state)


def format_scale_refit_summary(metrics: Mapping[str, Any] | None) -> str:
    """Format a compact scale-refit acceptance summary for `EncodeProgressTUI.layer_done(detail=...)`."""
    if not metrics:
        return ""
    parts: list[str] = []
    rej = metrics.get("scale_beta_reject_rate")
    if rej is not None and math.isfinite(float(rej)):
        acc_pct = 100.0 * max(0.0, min(1.0, 1.0 - float(rej)))
        parts.append(f"refit {acc_pct:.1f}% acc")
    clip = metrics.get("scale_beta_clip_rate")
    if clip is not None and math.isfinite(float(clip)):
        parts.append(f"clip {100.0 * max(0.0, min(1.0, float(clip))):.1f}%")
    b_min = metrics.get("scale_beta_min")
    b_max = metrics.get("scale_beta_max")
    if (
        b_min is not None
        and b_max is not None
        and math.isfinite(float(b_min))
        and math.isfinite(float(b_max))
    ):
        parts.append(f"b=[{float(b_min):.2f},{float(b_max):.2f}]")
    return " ".join(parts)


def create_sequential_tui(
    *,
    title: str,
    layer_ids: Sequence[int],
    subtitle: str = "",
    backend: str = "",
    no_tui: bool = False,
    json_mode: bool = False,
    quiet: bool = False,
    stream: Any = None,
    progress_jsonl: pathlib.Path | str | None = None,
    extra_stages: Sequence[StageSpec] = (),
) -> EncodeProgressTUI:
    """Build an `EncodeProgressTUI` configured for sequential layer quantization respecting `--no-tui`/`--json`."""
    stages = [
        StageSpec("capture", "Capture stream", total=0, unit="docs"),
        StageSpec("sequential", "Sequential QEP", total=len(layer_ids), unit="layers"),
        *extra_stages,
    ]
    return EncodeProgressTUI(
        title=title,
        subtitle=subtitle,
        backend=backend,
        stages=stages,
        layer_ids=layer_ids,
        stream=stream,
        no_tui=bool(no_tui or json_mode),
        quiet=bool(quiet),
        progress_jsonl=progress_jsonl,
    )


def _extract_valid_timings(raw: Mapping[str, Any] | None) -> dict[str, float]:
    if not raw:
        return {}
    out: dict[str, float] = {}
    for k in _PHASE_KEYS:
        val = raw.get(k)
        if val is None:
            val = raw.get(f"{k}_s")
        if val is not None and math.isfinite(float(val)) and float(val) >= 0.0:
            out[k] = float(val)
    return out


class SequentialProgressReporter:
    """Thin adapter forwarding sequential layer events to `EncodeProgressTUI` and/or `progress_cb`."""

    def __init__(
        self,
        *,
        tui: EncodeProgressTUI | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        stage_key: str | None = None,
        worker: str = "",
    ) -> None:
        self.tui = tui
        self.progress_cb = progress_cb
        self.stage_key = stage_key
        self.worker = str(worker or "")

    def _emit_cb(self, event: dict[str, Any]) -> None:
        if self.progress_cb is not None:
            self.progress_cb(event)

    def capture_done(self, *, elapsed_s: float, num_docs: int) -> None:
        dt = max(0.0, float(elapsed_s))
        if self.tui is not None:
            self.tui.finish_stage("capture", ok=True, done=int(num_docs), detail=f"{int(num_docs)} docs ({dt:.1f}s)")
        self._emit_cb({"event": "capture_done", "elapsed_s": dt, "num_docs": int(num_docs)})

    def layer_start(self, layer_idx: int, *, detail: str = "") -> None:
        lid = int(layer_idx)
        if self.tui is not None:
            self.tui.layer_start(lid, worker=self.worker, stage_key=self.stage_key, detail=detail)
        self._emit_cb({"event": "layer_start", "layer_idx": lid, "worker": self.worker, "detail": detail})

    def layer_done(
        self,
        layer_idx: int,
        *,
        elapsed_s: float,
        result: Any = None,
        capture_s: float | None = None,
    ) -> None:
        lid = int(layer_idx)
        dt = max(0.0, float(elapsed_s))
        res_map = result if isinstance(result, Mapping) else {}
        timings = _extract_valid_timings(res_map.get("timings") or res_map.get("phase_timings") or res_map)
        if capture_s is not None and "capture" not in timings and math.isfinite(float(capture_s)):
            timings["capture"] = max(0.0, float(capture_s))

        refit_metrics = res_map.get("scale_refit") if isinstance(res_map.get("scale_refit"), Mapping) else res_map
        detail = str(res_map.get("detail") or "") or format_scale_refit_summary(refit_metrics)
        snr_db = res_map.get("snr_db")
        h_err_pct = res_map.get("h_err_pct")
        fb_pct = res_map.get("fb_pct")
        state = str(res_map.get("state") or "done")

        if self.tui is not None:
            self.tui.layer_done(
                lid,
                worker=self.worker,
                elapsed_s=dt,
                snr_db=float(snr_db) if snr_db is not None and math.isfinite(float(snr_db)) else None,
                h_err_pct=float(h_err_pct) if h_err_pct is not None and math.isfinite(float(h_err_pct)) else None,
                fb_pct=float(fb_pct) if fb_pct is not None and math.isfinite(float(fb_pct)) else None,
                detail=detail,
                timings=timings or None,
                stage_key=self.stage_key,
                state=state,
            )
        ev: dict[str, Any] = {
            "event": "layer_done",
            "layer_idx": lid,
            "worker": self.worker,
            "elapsed_s": dt,
            "state": state,
            "detail": detail,
            "timings": timings,
        }
        if snr_db is not None:
            ev["snr_db"] = float(snr_db)
        if h_err_pct is not None:
            ev["h_err_pct"] = float(h_err_pct)
        if fb_pct is not None:
            ev["fb_pct"] = float(fb_pct)
        self._emit_cb(ev)

    def layer_failed(self, layer_idx: int, exc: BaseException) -> None:
        lid = int(layer_idx)
        if self.tui is not None:
            self.tui.mark_layers([lid], "failed", stage_key=self.stage_key)
        self._emit_cb({"event": "layer_failed", "layer_idx": lid, "error": f"{type(exc).__name__}: {exc}"})


def _refit_metrics(metrics_list: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not metrics_list:
        return {}
    n = float(len(metrics_list))
    return {
        "scale_beta_clip_rate": sum(float(m.get("scale_beta_clip_rate", 0.0)) for m in metrics_list) / n,
        "scale_beta_reject_rate": sum(float(m.get("scale_beta_reject_rate", 0.0)) for m in metrics_list) / n,
        "scale_beta_min": min(float(m.get("scale_beta_min", 1.0)) for m in metrics_list),
        "scale_beta_max": max(float(m.get("scale_beta_max", 1.0)) for m in metrics_list),
    }


def summarize_refit_metrics(metrics_list: Sequence[Mapping[str, Any]]) -> str:
    """Show the same per-layer refit statistics in the TUI and trajectory manifest."""
    return format_scale_refit_summary(_refit_metrics(metrics_list))


def build_layer_diagnostics(
    *,
    layer_idx: int,
    is_moe: bool,
    refit_list: Sequence[Mapping[str, Any]],
    m_acc: Any | None,
    elapsed_s: float,
    stream_bytes_cpu: int,
    peak_rss_gib: float,
) -> Any:
    """Populate `LayerDiagnostics` from per-projection QEP/refit metrics and MoE accumulator stats."""
    from .config import LayerDiagnostics

    n = float(len(refit_list))
    if refit_list:
        step_mean = sum(float(m.get("qep_step_rel_norm", 0.0)) for m in refit_list) / n
        step_max = max(float(m.get("qep_step_rel_max", m.get("qep_step_rel_norm", 0.0))) for m in refit_list)
        c_over_h = max(float(m.get("c_over_h_norm", 0.0)) for m in refit_list)
    else:
        step_mean, step_max, c_over_h = 0.0, 0.0, 0.0
    kw: dict[str, Any] = {
        "layer_idx": int(layer_idx),
        "layer_type": "moe" if is_moe else "dense",
        "c_over_h_norm": c_over_h,
        "qep_step_rel_norm": step_mean,
        "qep_step_rel_max": step_max,
        **_refit_metrics(refit_list),
        "elapsed_s": float(elapsed_s),
        "stream_bytes_cpu": int(stream_bytes_cpu),
        "peak_rss_gib": float(peak_rss_gib),
    }
    if m_acc is not None:
        hits = getattr(m_acc, "hits", None)
        if hits is not None and int(hits.numel()) > 0:
            kw["min_expert_hits"] = float(hits.min().item())
            kw["mean_expert_hits"] = float(hits.mean().item())
            kw["zero_hit_experts"] = int((hits <= 0.0).sum().item())
        kw["accum_device"] = str(getattr(m_acc, "accum_device", "cpu"))
        rsum_fn = getattr(m_acc, "routing_summary", None)
        if callable(rsum_fn):
            kw.update(rsum_fn())
    return LayerDiagnostics(**kw)


def maybe_warn_low_expert_hits(hits: Any, k_dim: int, tui: Any, *, already_warned: bool) -> bool:
    """Emit a one-time warning when median expert hits fall below `4 * K`."""
    if already_warned or hits is None or int(hits.numel()) == 0:
        return already_warned
    med = float(hits.median().item())
    if med < 4.0 * float(k_dim):
        msg = (
            f"utq: warning: sequential median expert hits ({med:.0f}) < 4*K ({4 * int(k_dim)}); "
            "QEP updates will be heavily damped by the K-scaled hit gate — consider --mode standard + --pv-tune."
        )
        if tui is not None and callable(getattr(tui, "log", None)):
            tui.log(msg)
        return True
    return False


__all__ = [
    "SequentialProgressReporter",
    "build_layer_diagnostics",
    "create_sequential_tui",
    "deterministic_execution",
    "format_scale_refit_summary",
    "maybe_warn_low_expert_hits",
]
