# SPDX-License-Identifier: Apache-2.0
"""Thread-safe stdlib-only ANSI-16 Live Horizon Encoder TUI for UTQ quantization & calibration."""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import pathlib
import sys
import threading
import time
from typing import Any, Iterable, Mapping, Sequence

from .term import (
    _HIDE_CURSOR, _RESET, _SGR_CODES, _SHOW_CURSOR, is_quiet, open_safe_progress_handle,
    register_hidden_cursor, sanitize_json_value, sgr, supports_live_tui, supports_unicode,
    terminal_width, unregister_hidden_cursor, use_color,
)

PROGRESS_JSONL_SCHEMA = "utq.progress.v1"

_MIN_LIVE_WIDTH, _MAX_FRAME_WIDTH, _MAX_FRAME_LINES = 80, 96, 18
_LAYER_CHUNK, _BAR_WIDTH = 64, 16
_STATUS_STYLE: dict[str, tuple[str, str]] = {
    "done": ("DONE", "green_bold"), "running": ("RUNNING", "yellow_bold"),
    "queued": ("QUEUED", "dim"), "failed": ("FAILED", "red_bold"), "skip": ("SKIP", "cyan"),
}
_LAYER_GLYPH: dict[str, tuple[str, str]] = {
    "done": ("█", "green"), "resumed": ("▪", "cyan"), "pooled": ("▪", "cyan"),
    "active": ("▒", "yellow_bold"), "pending": ("░", "dim"), "failed": ("✕", "red_bold"),
}
_LAYER_GLYPH_ASCII: dict[str, tuple[str, str]] = {
    "done": ("#", "green"), "resumed": ("=", "cyan"), "pooled": ("=", "cyan"),
    "active": ("*", "yellow_bold"), "pending": (".", "dim"), "failed": ("x", "red_bold"),
}
_PHASE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("capture", ("capture", "capture_s")), ("accum", ("accum", "accum_s")),
    ("viterbi", ("viterbi", "quant_viterbi_s", "encode_s")), ("write", ("write", "write_s")),
    ("pv_s1", ("pv_s1", "stage1_s")), ("pv_s2", ("pv_s2", "stage2_s")),
    ("mix", ("mix", "mix_s")), ("corpus", ("corpus", "corpus_s")),
)
_TERM_STATES = frozenset({"done", "resumed", "pooled"})


def _build_layer_ruler(layer_ids: list[int]) -> str:
    """Build a compact column-aligned ruler (`0, 16, 32, 48, last`) for up to 64 layers."""
    n = len(layer_ids)
    if n == 0:
        return ""
    buf, placed_until = [" "] * n, -1

    def _place(pos: int, label: str) -> None:
        nonlocal placed_until
        if pos < 0 or pos + len(label) > n or pos <= placed_until:
            return
        buf[pos : pos + len(label)] = list(label)
        placed_until = pos + len(label)

    for offset in range(0, n, 16):
        _place(offset, str(layer_ids[offset]))
    if n > 1 and (last_pos := n - len(last_lbl := str(layer_ids[-1]))) > placed_until:
        _place(last_pos, last_lbl)
    return "".join(buf).rstrip()


@dataclasses.dataclass
class StageSpec:
    """Mutable stage descriptor rendered in the Horizon TUI stage table."""
    key: str
    label: str
    total: int = 0
    unit: str = "layers"
    status: str = "queued"
    done: int = 0
    detail: str = ""
    started_at: float | None = None
    finished_at: float | None = None


def _clip(text: str, max_len: int, *, ascii_only: bool = False) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if ascii_only:
        return text[:max_len] if max_len <= 3 else text[: max_len - 3] + "..."
    return "…" if max_len == 1 else text[: max_len - 1] + "…"


def _fmt_clock(seconds: float) -> str:
    h, rem = divmod(max(0, int(round(seconds))), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _fmt_short_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}" if sec < 3600 else f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def _extract_phase_timings(timings: Mapping[str, float] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for canon, keys in _PHASE_ALIASES if timings else ():
        for k in keys:
            if (val := timings.get(k)) is not None and math.isfinite(float(val)) and float(val) >= 0.0:  # type: ignore[union-attr]
                out[canon] = float(val)
                break
    return out


class EncodeProgressTUI:
    """Thread-safe ANSI-16 Live Horizon progress renderer with clean plain-text fallback."""

    def __init__(
        self, title: str, subtitle: str = "", backend: str = "", stages: Sequence[StageSpec] = (),
        layer_ids: Sequence[int] = (), stream: Any = None, no_tui: bool = False, quiet: bool = False,
        progress_jsonl: pathlib.Path | str | None = None, min_interval_s: float = 0.10, width: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._title, self._subtitle, self._backend = str(title), str(subtitle or ""), str(backend or "")
        self._stream = sys.stderr if stream is None else stream
        self._progress_jsonl = pathlib.Path(progress_jsonl) if progress_jsonl else None
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._explicit_width = int(width) if width is not None else None
        self._started_at, self._closed, self._ok = time.monotonic(), False, True
        self.quiet = bool(quiet) or is_quiet()
        self._unicode = supports_unicode(self._stream)
        eff_w = self._explicit_width if self._explicit_width is not None else terminal_width()
        self.live = (
            supports_live_tui(self._stream, no_tui=bool(no_tui), quiet=self.quiet)
            and eff_w >= _MIN_LIVE_WIDTH
        )
        self._stages: dict[str, StageSpec] = {st.key: dataclasses.replace(st) for st in stages}
        self._stage_order: list[str] = [st.key for st in stages]
        self._layer_ids: list[int] = [int(lid) for lid in layer_ids]
        self._layer_state: dict[int, str] = {lid: "pending" for lid in self._layer_ids}
        self._layer_start_ts: dict[int, float] = {}
        self._active_workers: dict[str, int] = {}
        self._metric_sums = {"snr": 0.0, "herr": 0.0, "fb": 0.0, "dt": 0.0}
        self._metric_counts = {"snr": 0, "herr": 0, "fb": 0, "dt": 0}
        self._phase_sums: dict[str, float] = {}
        self._phase_counts: dict[str, int] = {}
        self._recent: collections.deque[str] = collections.deque(maxlen=2)
        self._rendered_lines, self._cursor_hidden, self._last_draw_ts = 0, False, 0.0
        self._last_stage_jsonl_ts: dict[str, float] = {}
        self._progress_fh: Any | None = (
            open_safe_progress_handle(self._progress_jsonl) if self._progress_jsonl is not None else None
        )
        if self._progress_fh is not None:
            self._append_jsonl_locked({
                "event": "run_start",
                "schema_version": PROGRESS_JSONL_SCHEMA,
                "title": self._title,
                "subtitle": self._subtitle,
                "backend": self._backend,
                "stages": [
                    {"key": self._stages[k].key, "label": self._stages[k].label, "total": self._stages[k].total}
                    for k in self._stage_order
                ],
                "n_layers": len(self._layer_ids),
            })

    def __enter__(self) -> EncodeProgressTUI:
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> bool:
        self.close(ok=(exc_type is None))
        return False

    def _effective_width(self, width: int | None = None) -> int:
        raw = width if width is not None else (
            self._explicit_width if self._explicit_width is not None else terminal_width()
        )
        return min(max(1, int(raw)), _MAX_FRAME_WIDTH)

    def _append_jsonl_locked(self, payload: dict[str, Any]) -> None:
        if self._progress_fh is None:
            return
        row = sanitize_json_value({**payload, "wall_s": round(time.monotonic() - self._started_at, 3)})
        self._progress_fh.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self._progress_fh.flush()

    def _ensure_stage_locked(self, key: str) -> StageSpec:
        if key not in self._stages:
            self._stages[key] = StageSpec(key=key, label=key)
            self._stage_order.append(key)
        return self._stages[key]

    def _infer_layer_stage_locked(self, stage_key: str | None) -> StageSpec | None:
        if stage_key is not None and stage_key in self._stages:
            return self._stages[stage_key]
        for pred in (lambda s: s.status == "running" and s.total > 0, lambda s: s.unit == "layers" and s.total > 0):
            for k in self._stage_order:
                if pred(self._stages[k]):
                    return self._stages[k]
        return None

    def _write_locked(self, text: str) -> None:
        self._stream.write(text)
        if callable(flush := getattr(self._stream, "flush", None)):
            flush()

    def _redraw_locked(self, *, force: bool = False) -> None:
        if not self.live or self._closed:
            return
        now = time.monotonic()
        if not force and self._rendered_lines > 0 and (now - self._last_draw_ts) < self._min_interval_s:
            return
        frame = self._render_frame_locked(color=True, width=None)
        prefix = ""
        if not self._cursor_hidden:
            prefix, self._cursor_hidden = _HIDE_CURSOR, True
            register_hidden_cursor(self._stream)
        if self._rendered_lines > 0:
            prefix += f"\x1b[{self._rendered_lines}A\r\x1b[J"
        self._write_locked(prefix + frame + "\n")
        self._rendered_lines, self._last_draw_ts = frame.count("\n") + 1, now

    def _emit_plain_locked(self, line: str | None) -> None:
        if not self.quiet and not self.live and line:
            self._write_locked(line.rstrip("\n") + "\n")

    def start_stage(self, key: str, *, total: int | None = None, detail: str | None = None, plain_line: str | None = None) -> None:
        with self._lock:
            st = self._ensure_stage_locked(key)
            st.status, st.started_at = "running", st.started_at or time.monotonic()
            st.total = max(0, int(total)) if total is not None else st.total
            st.detail = str(detail) if detail is not None else st.detail
            self._append_jsonl_locked({"event": "stage_start", "stage": key, "total": st.total, "detail": st.detail})
            self._emit_plain_locked(plain_line)
            self._redraw_locked(force=True)

    def update_stage(
        self, key: str, *, done: int | None = None, total: int | None = None,
        detail: str | None = None, status: str | None = None, plain_line: str | None = None,
    ) -> None:
        with self._lock:
            st = self._ensure_stage_locked(key)
            prev = st.status
            st.done = max(0, int(done)) if done is not None else st.done
            st.total = max(0, int(total)) if total is not None else st.total
            st.detail = str(detail) if detail is not None else st.detail
            st.status = str(status) if status is not None else st.status
            now = time.monotonic()
            status_changed = st.status != prev
            last_ts = self._last_stage_jsonl_ts.get(key)
            should_emit = (
                status_changed
                or (st.total > 0 and st.done >= st.total)
                or last_ts is None
                or (now - last_ts) >= self._min_interval_s
            )
            if self._progress_jsonl is not None and should_emit:
                self._last_stage_jsonl_ts[key] = now
                self._append_jsonl_locked({
                    "event": "stage_progress",
                    "stage": key,
                    "status": st.status,
                    "done": st.done,
                    "total": st.total,
                    "detail": st.detail,
                })
            self._emit_plain_locked(plain_line)
            self._redraw_locked(force=status_changed)

    def finish_stage(
        self, key: str, *, ok: bool = True, skipped: bool = False,
        detail: str | None = None, done: int | None = None, plain_line: str | None = None,
    ) -> None:
        with self._lock:
            st, now = self._ensure_stage_locked(key), time.monotonic()
            st.started_at, st.finished_at = st.started_at or now, now
            st.status = "skip" if skipped else ("done" if ok else "failed")
            if done is not None:
                st.done = max(0, int(done))
            elif ok and not skipped and st.total > 0 and st.done < st.total:
                st.done = st.total
            st.detail = str(detail) if detail is not None else st.detail
            self._append_jsonl_locked({
                "event": "stage_done", "stage": key, "status": st.status, "done": st.done,
                "total": st.total, "detail": st.detail, "elapsed_s": round(max(0.0, now - st.started_at), 3),
            })
            self._emit_plain_locked(plain_line)
            self._redraw_locked(force=True)

    def mark_layers(self, layer_ids: Iterable[int], state: str, *, stage_key: str | None = None) -> None:
        st_name = state if state in _LAYER_GLYPH else "pending"
        with self._lock:
            newly = 0
            for raw_id in layer_ids:
                lid = int(raw_id)
                if lid not in self._layer_state:
                    self._layer_ids.append(lid)
                prev, self._layer_state[lid] = self._layer_state.get(lid, "pending"), st_name
                newly += int(st_name in _TERM_STATES and prev not in _TERM_STATES)
            if newly > 0 and (stg := self._infer_layer_stage_locked(stage_key)) is not None:
                stg.done = min(stg.total, stg.done + newly) if stg.total > 0 else stg.done + newly
            self._redraw_locked(force=True)

    def layer_start(self, layer_id: int, *, worker: str = "", stage_key: str | None = None, detail: str = "") -> None:
        lid = int(layer_id)
        with self._lock:
            if lid not in self._layer_state:
                self._layer_ids.append(lid)
            self._layer_state[lid], self._layer_start_ts[lid] = "active", time.monotonic()
            self._active_workers[str(worker).strip() or f"L{lid:03d}"] = lid
            if detail and stage_key is not None and stage_key in self._stages:
                self._stages[stage_key].detail = str(detail)
            self._redraw_locked(force=False)

    def layer_done(
        self, layer_id: int, *, worker: str = "", elapsed_s: float | None = None,
        snr_db: float | None = None, h_err_pct: float | None = None, fb_pct: float | None = None,
        detail: str = "", plain_line: str | None = None, timings: Mapping[str, float] | None = None,
        stage_key: str | None = None, state: str = "done",
    ) -> None:
        lid, st_name = int(layer_id), (state if state in _LAYER_GLYPH else "done")
        with self._lock:
            if lid not in self._layer_state:
                self._layer_ids.append(lid)
            prev, self._layer_state[lid] = self._layer_state.get(lid, "pending"), st_name
            t0 = self._layer_start_ts.pop(lid, None)
            dt = float(elapsed_s) if elapsed_s is not None else (max(0.0, time.monotonic() - t0) if t0 is not None else 0.0)
            w_lbl = str(worker).strip()
            if w_lbl and self._active_workers.get(w_lbl) == lid:
                self._active_workers.pop(w_lbl, None)
            else:
                for wk in [k for k, v in self._active_workers.items() if v == lid]:
                    self._active_workers.pop(wk, None)
            if st_name == "done":
                for mk, mv in (("snr", snr_db), ("herr", h_err_pct), ("fb", fb_pct), ("dt", dt if dt > 0 else None)):
                    if mv is not None and math.isfinite(float(mv)):
                        self._metric_sums[mk] += float(mv)
                        self._metric_counts[mk] += 1
                for pk, pv in _extract_phase_timings(timings).items():
                    self._phase_sums[pk] = self._phase_sums.get(pk, 0.0) + pv
                    self._phase_counts[pk] = self._phase_counts.get(pk, 0) + 1
            parts = [f"L{lid:03d}"] + ([w_lbl] if w_lbl else [])
            parts += ([f"SNR {float(snr_db):.2f}dB"] if snr_db is not None else [])
            parts += ([f"H_err {float(h_err_pct):.3f}%"] if h_err_pct is not None else [])
            parts += ([f"fb {float(fb_pct):.2f}%"] if fb_pct is not None else [])
            parts += ([str(detail)] if detail else []) + ([f"{dt:.1f}s"] if dt > 0.0 else [])
            self._recent.appendleft("  ".join(parts))
            if (stg := self._infer_layer_stage_locked(stage_key)) is not None and prev not in _TERM_STATES and st_name in _TERM_STATES:
                stg.done = min(stg.total, stg.done + 1) if stg.total > 0 else stg.done + 1
            ev: dict[str, Any] = {"event": "layer_done", "layer_id": lid, "state": st_name, "elapsed_s": round(dt, 3)}
            for ek, val, nd in (
                ("worker", w_lbl or None, None), ("snr_db", snr_db, 4), ("h_err_pct", h_err_pct, 5),
                ("fb_pct", fb_pct, 4), ("detail", detail or None, None),
            ):
                if val is not None:
                    ev[ek] = round(float(val), nd) if nd is not None else str(val)
            if timings:
                ev["timings"] = {str(k): round(float(v), 4) for k, v in timings.items()}
            self._append_jsonl_locked(ev)
            self._emit_plain_locked(plain_line if plain_line is not None else "utq: " + " | ".join(parts))
            all_term = bool(self._layer_ids) and all(
                self._layer_state.get(i) in (_TERM_STATES | {"failed"}) for i in self._layer_ids
            )
            self._redraw_locked(force=all_term)

    def log(self, message: str) -> None:
        with self._lock:
            if self.quiet:
                return
            msg = str(message).rstrip("\n")
            if self.live and not self._closed:
                if self._rendered_lines > 0:
                    self._write_locked(f"\x1b[{self._rendered_lines}A\r\x1b[J")
                    self._rendered_lines = 0
                self._write_locked(msg + "\n")
                self._redraw_locked(force=True)
            else:
                self._write_locked(msg + "\n")

    def close(self, ok: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._ok, now = bool(ok), time.monotonic()
            if not ok:
                for k in self._stage_order:
                    if self._stages[k].status == "running":
                        self._stages[k].status, self._stages[k].finished_at = "failed", now
                for lid, sv in list(self._layer_state.items()):
                    if sv == "active":
                        self._layer_state[lid] = "failed"
                self._active_workers.clear()
            if self.live:
                try:
                    self._redraw_locked(force=True)
                finally:
                    if self._cursor_hidden:
                        self._write_locked(_SHOW_CURSOR)
                        self._cursor_hidden = False
                        unregister_hidden_cursor(self._stream)
            if self._progress_fh is not None:
                failed_stages = [k for k in self._stage_order if self._stages[k].status == "failed"]
                try:
                    self._append_jsonl_locked({
                        "event": "run_done",
                        "ok": bool(self._ok and not failed_stages),
                        "failed_stages": failed_stages,
                    })
                finally:
                    try:
                        self._progress_fh.close()
                    finally:
                        self._progress_fh = None
            self._closed = True

    def _estimate_overall_eta_locked(self) -> float | None:
        if self._layer_ids:
            rem = sum(1 for lid in self._layer_ids if self._layer_state.get(lid) in ("pending", "active"))
            if rem <= 0:
                return 0.0
            if self._metric_counts["dt"] > 0:
                return (self._metric_sums["dt"] / self._metric_counts["dt"]) * rem / max(1, len(self._active_workers))
        for k in self._stage_order:
            st = self._stages[k]
            if st.status == "running" and st.total > 0 and st.done > 0 and st.started_at is not None:
                return max(0.0, time.monotonic() - st.started_at) * max(0, st.total - st.done) / st.done
        return None

    def _render_stage_row_locked(self, st: StageSpec, eff_w: int, col: bool) -> str:
        asc = not self._unicode
        dash = "-" if asc else "—"
        fill_ch, empty_ch = ("#", ".") if asc else ("█", "░")
        badge_txt, badge_sty = _STATUS_STYLE.get(st.status, (st.status.upper()[:7], "dim"))
        lbl, prog_w = _clip(st.label, 16, ascii_only=asc), max(16, eff_w - 46)
        if st.started_at is None:
            t_col = dash
        else:
            el_s = max(0.0, (st.finished_at if st.finished_at is not None else time.monotonic()) - st.started_at)
            if st.status == "running" and st.total > 0 and 0 < st.done < st.total:
                eta_s = self._estimate_overall_eta_locked() if (st.unit == "layers" and self._metric_counts["dt"] > 0) else None
                t_col = f"{_fmt_clock(el_s)} ETA {_fmt_short_eta(el_s * (st.total - st.done) / st.done if eta_s is None else eta_s)}"
            else:
                t_col = _fmt_clock(el_s)
        if st.total > 0:
            filled = int(round(_BAR_WIDTH * min(1.0, max(0.0, st.done / float(st.total)))))
            bar_sty = "green" if st.status == "done" else ("red" if st.status == "failed" else "cyan")
            bar_s = (
                sgr(fill_ch * filled, bar_sty, enabled=col)
                + sgr(empty_ch * (_BAR_WIDTH - filled), "dim", enabled=col)
            )
            avail, cnt = max(0, prog_w - _BAR_WIDTH - 1), f"{st.done}/{st.total}"
            cnt = f"{cnt} {st.detail}" if (st.detail and len(cnt) + 2 < avail) else (
                f"{cnt} {st.unit}" if (st.unit and len(cnt) + 1 + len(st.unit) <= avail) else cnt
            )
            cnt_c = _clip(cnt, avail, ascii_only=asc)
            prog_s = f"{bar_s} {cnt_c}" + (" " * max(0, avail - len(cnt_c)))
        else:
            prog_s = sgr(
                f"{_clip(st.detail or ('done' if st.status == 'done' else dash), prog_w, ascii_only=asc):<{prog_w}}",
                "dim" if st.status == "queued" else "",
                enabled=col,
            )
        t_sty = "dim" if st.status in ("queued", "skip") else ""
        t_txt = _clip(t_col, 15, ascii_only=asc)
        return (
            f"  {sgr(f'{lbl:<16}', 'bold' if st.status == 'running' else '', enabled=col)}"
            f"  {sgr(f'{badge_txt:<7}', badge_sty, enabled=col)}  {prog_s}  {sgr(f'{t_txt:>15}', t_sty, enabled=col)}"
        )

    def _layer_counts_locked(self) -> tuple[int, dict[str, int], int, float | None, str]:
        dash = "-" if not self._unicode else "—"
        n_l, cnt = len(self._layer_ids), {"done": 0, "reuse": 0, "active": 0, "failed": 0}
        for lid in self._layer_ids:
            sv = self._layer_state.get(lid, "pending")
            if sv in ("resumed", "pooled"):
                cnt["reuse"] += 1
            elif sv in cnt:
                cnt[sv] += 1
        pend, eta = n_l - sum(cnt.values()), self._estimate_overall_eta_locked()
        rem = pend + cnt["active"]
        tail = ("ETA " + _fmt_short_eta(eta) if eta is not None else f"ETA {dash}") if rem > 0 else "DONE"
        return n_l, cnt, pend, eta, tail

    def _render_compact_line_locked(self, eff_w: int, clock: str, *, color: bool) -> str:
        asc = not self._unicode
        sep = " | " if asc else " · "
        clean_title = " ".join(self._title.splitlines()).strip() or "utq"
        all_done = bool(self._stage_order) and all(self._stages[k].status in ("done", "skip") for k in self._stage_order)
        if self._layer_ids:
            n_l, cnt, pend, _eta, tail = self._layer_counts_locked()
            done_l, pct = cnt["done"] + cnt["reuse"], 100.0 * (cnt["done"] + cnt["reuse"]) / float(n_l)
            stat = f"{done_l}/{n_l} ({pct:.1f}%) {'FAILED' if not self._ok else tail}"
            sty = "red_bold" if (not self._ok or cnt["failed"]) else ("green_bold" if pend + cnt["active"] == 0 else "cyan_bold")
        elif self._stage_order:
            st = next((self._stages[k] for k in self._stage_order if self._stages[k].status == "running"), self._stages[self._stage_order[-1]])
            badge = _STATUS_STYLE.get(st.status, (st.status.upper()[:7], "dim"))[0]
            prog = f" {st.done}/{st.total}" if st.total > 0 else ""
            stat = f"{' '.join(st.label.splitlines()).strip()} {badge}{prog}"
            sty = "red_bold" if not self._ok else ("green_bold" if all_done else "cyan_bold")
        else:
            stat = "FAILED" if not self._ok else ("DONE" if all_done else "RUNNING")
            sty = "red_bold" if not self._ok else ("green_bold" if all_done else "cyan_bold")
        body = f"{stat}{sep}{clock}" if len(stat) + len(clock) + len(sep) <= eff_w else stat
        if len(body) + len(sep) + 1 <= eff_w:
            line = f"{_clip(clean_title, eff_w - len(body) - len(sep), ascii_only=asc)}{sep}{body}"
        else:
            line = _clip(body, eff_w, ascii_only=asc)
        line = _clip(line.replace("\r", " ").replace("\n", " "), eff_w, ascii_only=asc)
        return sgr(line, sty, enabled=color)

    def _render_frame_locked(self, *, color: bool, width: int | None) -> str:
        asc = not self._unicode
        sep = " | " if asc else " · "
        glyph_map = _LAYER_GLYPH_ASCII if asc else _LAYER_GLYPH
        g_done, g_reuse, g_act, g_fail, g_pend = (
            glyph_map["done"][0], glyph_map["resumed"][0], glyph_map["active"][0],
            glyph_map["failed"][0], glyph_map["pending"][0],
        )
        eff_w, clock = self._effective_width(width), _fmt_clock(max(0.0, time.monotonic() - self._started_at))
        if eff_w < _MIN_LIVE_WIDTH:
            return self._render_compact_line_locked(eff_w, clock, color=color)
        be = _clip(self._backend, max(8, eff_w // 3), ascii_only=asc) if self._backend else ""
        right = f"{be}{sep}{clock}" if be else clock
        max_l = max(12, eff_w - len(right) - 2)
        title = _clip(self._title, max_l, ascii_only=asc)
        sub = (sep + _clip(self._subtitle, max_l - len(title) - len(sep), ascii_only=asc)) if (
            self._subtitle and len(title) + len(sep) + 1 < max_l
        ) else ""
        all_done = bool(self._stage_order) and all(self._stages[k].status in ("done", "skip") for k in self._stage_order)
        r_sty = "red_bold" if not self._ok else ("green_bold" if all_done else "cyan_bold")
        lines = [
            sgr(title, "bold", enabled=color) + sgr(sub, "dim", enabled=color)
            + (" " * max(2, eff_w - len(title) - len(sub) - len(right))) + sgr(right, r_sty, enabled=color)
        ]
        if self._stage_order:
            prog_w = max(16, eff_w - 46)
            lines.extend(["", sgr(f"  {'Stage':<16}  {'Status':<7}  {'Progress':<{prog_w}}  {'Elapsed / ETA':>15}", "dim", enabled=color)])
            lines.extend(self._render_stage_row_locked(self._stages[k], eff_w, color) for k in self._stage_order[:5])
        if self._layer_ids:
            n_l, cnt, pend, _eta, tail = self._layer_counts_locked()
            hero = f"{100.0 * (cnt['done'] + cnt['reuse']) / float(n_l):5.1f}%  {tail}"
            sp = (
                [f"{g_done} {cnt['done']}"]
                + ([f"{g_reuse} {cnt['reuse']}"] if cnt["reuse"] else [])
                + ([f"{g_act} {cnt['active']}"] if cnt["active"] else [])
                + ([f"{g_fail} {cnt['failed']}"] if cnt["failed"] else [])
                + [f"{g_pend} {pend}"]
            )
            lhz = _clip(f"  Layers ({n_l})  " + "  ".join(sp), max(16, eff_w - len(hero) - 2), ascii_only=asc)
            h_sty = "red_bold" if cnt["failed"] else ("green_bold" if pend + cnt["active"] == 0 else "cyan_bold")
            lines.extend(["", sgr(lhz, "dim", enabled=color) + (" " * max(2, eff_w - len(lhz) - len(hero))) + sgr(hero, h_sty, enabled=color)])
            show_rulers = (len(lines) + ((n_l + _LAYER_CHUNK - 1) // _LAYER_CHUNK) * 2 + 4) <= _MAX_FRAME_LINES
            for s0 in range(0, n_l, _LAYER_CHUNK):
                if len(lines) >= _MAX_FRAME_LINES - 3:
                    break
                chunk = self._layer_ids[s0 : s0 + _LAYER_CHUNK]
                row = "".join(
                    sgr(*glyph_map.get(self._layer_state.get(lid, "pending"), (g_pend, "dim")), enabled=color)
                    for lid in chunk
                )
                lines.append("  " + row)
                if show_rulers and (ruler := _build_layer_ruler(chunk)):
                    lines.append("  " + sgr(ruler, "dim", enabled=color))
        m_fmts = (("snr", "SNR {:.2f} dB"), ("herr", "H_err {:.3f}%"), ("fb", "fb {:.2f}%"), ("dt", "{:.1f} s/layer"))
        tele = [
            fmt.format(self._metric_sums[mk] / self._metric_counts[mk])
            for mk, fmt in m_fmts if self._metric_counts[mk] > 0
        ]
        phases = [
            f"{pk} {self._phase_sums[pk] / self._phase_counts[pk]:.1f}s"
            for pk, _ in _PHASE_ALIASES if self._phase_counts.get(pk, 0) > 0
        ]
        active = ", ".join(f"{w}:L{lid:03d}" for w, lid in sorted(self._active_workers.items()))
        if (tele or phases or active or self._recent) and len(lines) < _MAX_FRAME_LINES:
            lines.append("")
        mrows = (("Telemetry", sep.join(tele), ""), ("Phases", " / ".join(phases), ""), ("Active", active, "yellow"))
        for lbl, val, sty in mrows:
            if val and len(lines) < _MAX_FRAME_LINES:
                v_c = _clip(val, eff_w - 14, ascii_only=asc)
                lines.append("  " + sgr(f"{lbl:<12}", "dim", enabled=color) + sgr(v_c, sty, enabled=color))
        for idx, rec in enumerate(list(self._recent)[:2]):
            if len(lines) < _MAX_FRAME_LINES:
                r_lbl = "Recent" if idx == 0 else ""
                lines.append("  " + sgr(f"{r_lbl:<12}", "dim", enabled=color) + _clip(rec, eff_w - 14, ascii_only=asc))
        return "\n".join(lines[:_MAX_FRAME_LINES])

    def render_frame(self, *, color: bool | None = None, width: int | None = None) -> str:
        """Render the current Horizon frame (<= 18 lines, <= 96 cols) without mutating stream state."""
        with self._lock:
            return self._render_frame_locked(color=(self.live if color is None else bool(color)), width=width)


__all__ = [
    "EncodeProgressTUI", "PROGRESS_JSONL_SCHEMA", "StageSpec", "_RESET", "_SGR_CODES",
    "_build_layer_ruler", "sgr", "terminal_width", "use_color",
]
