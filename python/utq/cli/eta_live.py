# SPDX-License-Identifier: Apache-2.0
"""Hybrid-layer-aware rolling ETA estimator for sequential quantization and PV stages (stdlib-only)."""
from __future__ import annotations

import json
import math
import pathlib
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from typing import Any

from .._core.term import open_safe_progress_handle


def format_eta_human(seconds: float) -> str:
    """Format a non-negative duration in seconds as `1h 23m`, `14m 05s`, or `42s`."""
    if not math.isfinite(seconds) or seconds <= 0.0:
        return "0s"
    sec = int(round(seconds))
    if sec >= 3600:
        hours, rem = divmod(sec, 3600)
        mins = rem // 60
        return f"{hours}h {mins:02d}m"
    if sec >= 60:
        mins, secs = divmod(sec, 60)
        return f"{mins}m {secs:02d}s"
    return f"{sec}s"


def _sanitize_event_val(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Mapping):
        return {str(k): _sanitize_event_val(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_event_val(v) for v in val]
    return val


def format_eta_event(event: Mapping[str, Any]) -> str:
    """Serialize an ETA or stage timing event dict to a compact RFC 8259 JSONL line."""
    return json.dumps(_sanitize_event_val(event), sort_keys=True, separators=(",", ":"), allow_nan=False)


def infer_layer_types_from_config(config: Mapping[str, Any] | None) -> dict[int, str]:
    """Infer `{layer_idx: layer_type}` from a model `config.json` (`layer_types` or `num_hidden_layers`)."""
    if not isinstance(config, Mapping):
        return {}
    tcfg = config.get("text_config")
    src = tcfg if isinstance(tcfg, Mapping) else config
    raw_types = src.get("layer_types")
    if isinstance(raw_types, list) and raw_types:
        return {idx: (str(val).strip() or "default") for idx, val in enumerate(raw_types)}
    n_layers = src.get("num_hidden_layers")
    if isinstance(n_layers, int) and not isinstance(n_layers, bool) and n_layers > 0:
        return {idx: "default" for idx in range(n_layers)}
    return {}


class LiveEtaTracker:
    """Per-layer-type rolling EMA estimator preventing biased Layer-0 ETA predictions on hybrid models."""

    def __init__(
        self,
        layer_types: Mapping[int, str] | None = None,
        *,
        total_layers: int | None = None,
        selected_layers: Iterable[int] | None = None,
        ema_alpha: float = 0.35,
        stage: str = "quantize",
    ) -> None:
        alpha = float(ema_alpha)
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {ema_alpha!r}")
        self._started_at = time.monotonic()
        self._alpha = alpha
        self._stage = str(stage or "quantize")
        self._layer_types: dict[int, str] = {}
        if layer_types is not None:
            for k, v in layer_types.items():
                self._layer_types[int(k)] = str(v).strip() or "default"
        if selected_layers is not None:
            self._layer_types = {lid: self._layer_types.get(lid, "default") for lid in selected_layers}
            self._declared_total = len(self._layer_types)
        elif total_layers is not None:
            n_tot = max(0, int(total_layers))
            for idx in range(n_tot):
                self._layer_types.setdefault(idx, "default")
            self._declared_total = max(n_tot, len(self._layer_types))
        else:
            self._declared_total = len(self._layer_types)

        self._completed_layers: set[int] = set()
        self._elapsed_total_s: float = 0.0
        self._global_ema: float | None = None
        self._type_ema: dict[str, float] = {}
        self._type_sum: dict[str, float] = {}
        self._type_count: dict[str, int] = {}
        self._stage_durations: dict[str, float] = {}

    def _compute_remaining_and_eta(self) -> tuple[int, int, float]:
        total_known = max(self._declared_total, len(self._layer_types), len(self._completed_layers))
        pending_ids = [lid for lid in self._layer_types if lid not in self._completed_layers]
        extra_pending = max(0, total_known - len(self._layer_types) - len(self._completed_layers - set(self._layer_types)))
        remaining = len(pending_ids) + extra_pending
        if remaining <= 0:
            return total_known, 0, 0.0
        fallback = self._global_ema if self._global_ema is not None else 0.0
        eta_s = 0.0
        for lid in pending_ids:
            ltype = self._layer_types[lid]
            eta_s += self._type_ema.get(ltype, fallback)
        if extra_pending > 0:
            eta_s += extra_pending * self._type_ema.get("default", fallback)
        return total_known, remaining, max(0.0, eta_s)

    def _per_type_mean_map(self) -> dict[str, float]:
        return {
            ltype: round(self._type_sum[ltype] / self._type_count[ltype], 3)
            for ltype in sorted(self._type_count)
            if self._type_count[ltype] > 0
        }

    @contextmanager
    def progress_callback(self, path: pathlib.Path | None) -> Iterator[Callable[[dict[str, Any]], None]]:
        """Keep one checked append handle for the sequential run and flush each event."""
        with open_safe_progress_handle(path) if path is not None else nullcontext() as sink:
            def callback(event: dict[str, Any]) -> None:
                update = self.record_progress(event)
                if update is not None and sink is not None:
                    sink.write(format_eta_event(update) + "\n")
                    sink.flush()

            yield callback

    def record_progress(self, event: Mapping[str, Any]) -> dict[str, Any] | None:
        """Ignore stream pass-throughs and layers outside the conversion selection."""
        if event.get("event") != "layer_done" or event.get("state", "done") != "done":
            return None
        if event.get("elapsed_s") is None or event.get("layer_idx") is None:
            return None
        lid = int(event["layer_idx"])
        if self._declared_total and lid not in self._layer_types:
            return None
        return self.record_layer(lid, float(event["elapsed_s"]), layer_type=event.get("layer_type"))

    def record_layer(
        self,
        layer_idx: int,
        elapsed_s: float,
        *,
        layer_type: str | None = None,
    ) -> dict[str, Any]:
        """Record a completed layer duration, update per-type EMA, and return updated ETA telemetry."""
        dt_val = float(elapsed_s)
        if not math.isfinite(dt_val):
            raise ValueError(f"elapsed_s must be finite, got {elapsed_s!r}")
        dt_s = max(0.0, dt_val)
        lid = int(layer_idx)
        if layer_type is not None:
            ltype = str(layer_type).strip() or "default"
            self._layer_types[lid] = ltype
        else:
            ltype = self._layer_types.setdefault(lid, "default")

        self._completed_layers.add(lid)
        self._elapsed_total_s += dt_s

        if self._global_ema is None:
            self._global_ema = dt_s
        else:
            self._global_ema = self._alpha * dt_s + (1.0 - self._alpha) * self._global_ema

        if ltype not in self._type_ema:
            self._type_ema[ltype] = dt_s
        else:
            self._type_ema[ltype] = self._alpha * dt_s + (1.0 - self._alpha) * self._type_ema[ltype]

        self._type_sum[ltype] = self._type_sum.get(ltype, 0.0) + dt_s
        self._type_count[ltype] = self._type_count.get(ltype, 0) + 1

        total_known, remaining, eta_s = self._compute_remaining_and_eta()
        return {
            "event": "eta_update",
            "stage": self._stage,
            "wall_s": round(time.monotonic() - self._started_at, 3),
            "layer_id": lid,
            "layer_idx": lid,
            "layer_type": ltype,
            "layer_elapsed_s": round(dt_s, 3),
            "completed_layers": len(self._completed_layers),
            "total_layers": total_known,
            "remaining_layers": remaining,
            "eta_s": round(eta_s, 3),
            "eta_human": format_eta_human(eta_s),
            "elapsed_s": round(self._elapsed_total_s, 3),
            "per_type_mean_s": self._per_type_mean_map(),
            "per_type_ema_s": {k: round(v, 3) for k, v in sorted(self._type_ema.items())},
        }

    def record_stage(self, stage: str, elapsed_s: float) -> dict[str, Any]:
        """Record measured duration for a pipeline stage (e.g. `plan`, `calibrate`, `quantize`, `pv`)."""
        sname = str(stage).strip()
        if not sname:
            raise ValueError("stage name must not be empty")
        dt_val = float(elapsed_s)
        if not math.isfinite(dt_val):
            raise ValueError(f"elapsed_s must be finite, got {elapsed_s!r}")
        dt_s = round(max(0.0, dt_val), 3)
        self._stage_durations[sname] = dt_s
        return {
            "event": "stage_timing",
            "stage": sname,
            "elapsed_s": dt_s,
            "elapsed_human": format_eta_human(dt_s),
        }

    def summary(self) -> dict[str, Any]:
        """Return JSON-serializable summary of per-type layer timings, remaining ETA, and stage durations."""
        total_known, remaining, eta_s = self._compute_remaining_and_eta()
        return {
            "stage": self._stage,
            "completed_layers": len(self._completed_layers),
            "total_layers": total_known,
            "remaining_layers": remaining,
            "elapsed_s": round(self._elapsed_total_s, 3),
            "eta_s": round(eta_s, 3),
            "eta_human": format_eta_human(eta_s),
            "per_type_mean_s": self._per_type_mean_map(),
            "per_type_ema_s": {k: round(v, 3) for k, v in sorted(self._type_ema.items())},
            "per_type_counts": {k: self._type_count[k] for k in sorted(self._type_count)},
            "stage_durations_s": dict(self._stage_durations),
            "total_stage_s": round(sum(self._stage_durations.values()), 3),
        }


__all__ = [
    "LiveEtaTracker",
    "format_eta_event",
    "format_eta_human",
    "infer_layer_types_from_config",
]
