# SPDX-License-Identifier: Apache-2.0
"""Stderr progress, rate histogram formatting, and Live Horizon TUI wrapper for `utq mix` (stdlib-only)."""
from __future__ import annotations

import collections
import sys
import time
from typing import Any, Sequence, TextIO

from .._core.encode_tui import EncodeProgressTUI, StageSpec
from .._core.env import env_bool
from ..pack import decode_u8_b64

_GIB = float(1 << 30)
_MIB = float(1 << 20)


def _fmt_eta(seconds: float) -> str:
    if seconds < 0.0 or seconds > 86400.0 * 7:
        return "--:--"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"


def _fmt_bytes_short(nbytes: int) -> str:
    if nbytes >= (1 << 30):
        return f"{nbytes / _GIB:.2f} GiB"
    if nbytes >= (1 << 20):
        return f"{nbytes / _MIB:.1f} MiB"
    if nbytes >= 1024:
        return f"{nbytes / 1024.0:.1f} KiB"
    return f"{nbytes} B"


class MixProgress:
    """Emit compact per-layer progress and ETA lines to stderr without polluting JSON stdout."""

    def __init__(self, total_layers: int, *, enabled: bool = True, stream: TextIO | None = None) -> None:
        self.total_layers = max(1, int(total_layers))
        self.enabled = bool(enabled) and not env_bool("UTQ_QUIET", default=False)
        self.stream = sys.stderr if stream is None else stream
        self._start = time.monotonic()
        self._done = 0
        self._mixed = 0
        self._resumed = 0

    def update(self, lkey: str, mode: str, *, bytes_fetched: int, resumed: bool = False) -> None:
        self._done += 1
        if resumed:
            self._resumed += 1
        else:
            self._mixed += 1
        if not self.enabled:
            return
        elapsed = max(time.monotonic() - self._start, 1e-6)
        gib = bytes_fetched / _GIB
        mib_s = (bytes_fetched / _MIB) / elapsed
        rem = self.total_layers - self._done
        eta_s = (elapsed / self._mixed) * rem if self._mixed > 0 and rem > 0 else 0.0
        tag = "resumed" if resumed else mode
        line = (
            f"[utq mix] layer {self._done}/{self.total_layers} (L{lkey}, {tag}) · "
            f"{gib:.2f} GiB fetched · {mib_s:.1f} MiB/s · ETA {_fmt_eta(eta_s)}"
        )
        if self._resumed:
            line += f" (resumed {self._resumed})"
        print(line, file=self.stream, flush=True)


def compute_recipe_rate_histogram(recipe: dict[str, Any]) -> list[tuple[str, int, float]]:
    """Return sorted `(rate_label, unit_count, pct)` histogram across all routed expert projections."""
    sources = recipe.get("sources") or {}
    layers = recipe.get("layers") or {}
    counts: collections.Counter[tuple[int, int]] = collections.Counter()

    def _source_pair(sk: str) -> tuple[int, int] | None:
        sv = sources.get(sk)
        if isinstance(sv, dict) and "bpw_x2" in sv and "codebook_id" in sv:
            return (int(sv["bpw_x2"]), int(sv["codebook_id"]))
        return None

    def _layer_n_experts(lspec: dict[str, Any], lkey: str, sk_hint: str | None) -> int:
        if isinstance(lspec.get("num_experts"), int) and lspec["num_experts"] > 0:
            return int(lspec["num_experts"])
        if sk_hint and sk_hint in sources:
            sinfo = (sources[sk_hint].get("shards") or {}).get(lkey)
            if isinstance(sinfo, dict) and isinstance(sinfo.get("num_experts"), int) and sinfo["num_experts"] > 0:
                return int(sinfo["num_experts"])
        return 1

    for lkey, lspec in layers.items():
        if not isinstance(lspec, dict):
            continue
        mode = str(lspec.get("mode", ""))
        if mode == "whole_layer":
            sk = str(lspec.get("source") or "")
            pair = _source_pair(sk)
            if pair is not None:
                n_e = _layer_n_experts(lspec, str(lkey), sk)
                n_p = len(((sources.get(sk) or {}).get("shards") or {}).get(str(lkey), {}).get("projection_roles") or ("g", "u", "d"))
                counts[pair] += n_e * max(1, n_p)
            continue
        pmap = lspec.get("projections") or {}
        for pspec in pmap.values():
            if isinstance(pspec, str):
                pair = _source_pair(pspec)
                if pair is not None:
                    counts[pair] += _layer_n_experts(lspec, str(lkey), pspec)
            elif isinstance(pspec, dict) and "expert_bpw_x2_b64" in pspec and "expert_codebook_id_b64" in pspec:
                rates = decode_u8_b64(pspec["expert_bpw_x2_b64"])
                cbs = decode_u8_b64(pspec["expert_codebook_id_b64"])
                for r, c in zip(rates, cbs):
                    counts[(int(r), int(c))] += 1

    total = sum(counts.values())
    if total <= 0:
        return []
    rx2_cbs: dict[int, set[int]] = collections.defaultdict(set)
    for rx2, cb in counts:
        rx2_cbs[rx2].add(cb)
    out: list[tuple[str, int, float]] = []
    for (rx2, cb), cnt in sorted(counts.items()):
        lbl = f"{0.5 * rx2:.1f}b/cb{cb}" if len(rx2_cbs[rx2]) > 1 else f"{0.5 * rx2:.1f}b"
        out.append((lbl, cnt, 100.0 * cnt / float(total)))
    return out


def format_joint_profile_summary(recipe: dict[str, Any]) -> str:
    """Format compact budget, headroom, and selected dense/embed/lm_head profile string."""
    jp = recipe.get("joint_plan") if isinstance(recipe.get("joint_plan"), dict) else None
    parts: list[str] = []
    if jp is not None:
        donors = jp.get("dense_donors") or {}
        ld_map = jp.get("layer_dense_donor") or {}
        if jp.get("has_explicit_dense") and ld_map:
            d_rates = sorted({int(donors[dk]["bpw_x2"]) for dk in ld_map.values() if dk in donors})
            if len(d_rates) == 1:
                parts.append(f"d={0.5 * d_rates[0]:.1f}b")
            elif len(d_rates) > 1:
                parts.append(f"d={0.5 * d_rates[0]:.1f}-{0.5 * d_rates[-1]:.1f}b")
        if isinstance(jp.get("embed"), dict):
            parts.append(f"emb={0.5 * int(jp['embed']['bpw_x2']):.1f}b")
        if isinstance(jp.get("lm_head"), dict):
            parts.append(f"lm={0.5 * int(jp['lm_head']['bpw_x2']):.1f}b")
    used_b = recipe.get("estimated_total_bytes")
    tgt_b = recipe.get("target_bytes")
    if isinstance(used_b, int) and isinstance(tgt_b, int) and tgt_b > 0:
        head_b = max(0, tgt_b - used_b)
        parts.append(f"{_fmt_bytes_short(used_b)}/{_fmt_bytes_short(tgt_b)} (+{_fmt_bytes_short(head_b)})")
    elif recipe.get("weights_gib") is not None:
        parts.append(f"{float(recipe['weights_gib']):.2f} GiB")
    return " · ".join(parts)


def format_rate_histogram(recipe: dict[str, Any]) -> str:
    """Format final rate histogram + optional joint profile summary for TUI footer/stderr."""
    hist = compute_recipe_rate_histogram(recipe)
    rate_str = " · ".join(f"{lbl} {pct:.1f}%" for lbl, _, pct in hist) if hist else "none"
    prof = format_joint_profile_summary(recipe)
    return f"Rates: {rate_str} | {prof}" if prof else f"Rates: {rate_str}"


class MixHorizonTUI:
    """Live Horizon ANSI TUI wrapper for `utq mix` built on `EncodeProgressTUI` public API."""

    def __init__(
        self,
        title: str,
        *,
        subtitle: str = "",
        backend: str = "utq mix",
        layer_keys: Sequence[str] = (),
        include_solve: bool = False,
        include_aux: bool = False,
        include_finalize: bool = True,
        stream: Any = None,
        no_tui: bool = False,
        quiet: bool = False,
        progress_jsonl: Any = None,
        min_interval_s: float = 0.10,
        width: int | None = None,
    ) -> None:
        self._lkey_to_id: dict[str, int] = {}
        lids: list[int] = []
        for idx, lk in enumerate(layer_keys):
            lid = int(lk) if str(lk).isdigit() else idx
            self._lkey_to_id[str(lk)] = lid
            lids.append(lid)
        stages: list[StageSpec] = []
        if include_solve:
            stages.append(StageSpec("solve", "Solve budget", total=0, unit="cands"))
        stages.append(StageSpec("assemble", "Assemble shards", total=len(lids), unit="layers"))
        if include_aux:
            stages.append(StageSpec("aux", "Embed / LM head", total=0, unit="shards"))
        if include_finalize:
            stages.append(StageSpec("finalize", "Finalize", total=0, unit=""))
        self._has_solve = include_solve
        self._has_aux = include_aux
        self._has_finalize = include_finalize
        self._start = time.monotonic()
        self._done_layers = 0
        self._mixed_layers = 0
        self._resumed_layers = 0
        self._total_layers = max(1, len(lids))
        self._tui = EncodeProgressTUI(
            title=title,
            subtitle=subtitle,
            backend=backend,
            stages=stages,
            layer_ids=lids,
            stream=stream,
            no_tui=no_tui,
            quiet=quiet,
            progress_jsonl=progress_jsonl,
            min_interval_s=min_interval_s,
            width=width,
        )

    @property
    def live(self) -> bool:
        return bool(self._tui.live)

    @property
    def quiet(self) -> bool:
        return bool(self._tui.quiet)

    def __enter__(self) -> MixHorizonTUI:
        self._tui.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return self._tui.__exit__(exc_type, exc_val, exc_tb)

    def close(self, ok: bool = True) -> None:
        self._tui.close(ok=ok)

    def _lid(self, lkey: str) -> int:
        s = str(lkey)
        if s not in self._lkey_to_id:
            self._lkey_to_id[s] = int(s) if s.isdigit() else len(self._lkey_to_id)
        return self._lkey_to_id[s]

    def start_solve(self, total_cands: int = 0, detail: str = "") -> None:
        if not self._has_solve:
            return
        self._tui.start_stage("solve", total=total_cands, detail=detail)

    def update_solve(self, done: int, total: int, detail: str = "") -> None:
        if not self._has_solve:
            return
        self._tui.update_stage("solve", done=done, total=total, detail=detail)

    def finish_solve(self, recipe: dict[str, Any]) -> None:
        if not self._has_solve:
            return
        summary = format_joint_profile_summary(recipe)
        cands = int((recipe.get("joint_plan") or {}).get("candidates_evaluated", 1))
        self._tui.finish_stage(
            "solve", ok=True, done=cands, detail=summary,
            plain_line=f"[utq mix] solved: {summary}" if summary else None,
        )

    def start_assemble(self, total_layers: int) -> None:
        self._total_layers = max(1, int(total_layers))
        self._start = time.monotonic()
        self._tui.start_stage("assemble", total=int(total_layers))

    def layer_start(self, lkey: str, *, mode: str) -> None:
        self._tui.layer_start(self._lid(lkey), worker=mode[:10], stage_key="assemble")

    def layer_done(
        self,
        lkey: str,
        *,
        mode: str,
        bytes_fetched: int,
        elapsed_s: float = 0.0,
        resumed: bool = False,
    ) -> None:
        self._done_layers += 1
        if resumed:
            self._resumed_layers += 1
        else:
            self._mixed_layers += 1
        elapsed = max(time.monotonic() - self._start, 1e-6)
        gib = bytes_fetched / _GIB
        mib_s = (bytes_fetched / _MIB) / elapsed
        rem = self._total_layers - self._done_layers
        eta_s = (elapsed / self._mixed_layers) * rem if self._mixed_layers > 0 and rem > 0 else 0.0
        tag = "resumed" if resumed else mode
        plain = (
            f"[utq mix] layer {self._done_layers}/{self._total_layers} (L{lkey}, {tag}) · "
            f"{gib:.2f} GiB fetched · {mib_s:.1f} MiB/s · ETA {_fmt_eta(eta_s)}"
        )
        if self._resumed_layers:
            plain += f" (resumed {self._resumed_layers})"
        self._tui.layer_done(
            self._lid(lkey),
            worker=tag[:10],
            elapsed_s=elapsed_s if not resumed else 0.0,
            detail=f"{gib:.2f} GiB" if bytes_fetched > 0 else tag,
            plain_line=plain,
            stage_key="assemble",
            state="resumed" if resumed else "done",
        )

    def finish_assemble(self, detail: str = "") -> None:
        self._tui.finish_stage("assemble", ok=True, detail=detail)

    def start_aux(self, total: int) -> None:
        if self._has_aux or total > 0:
            self._has_aux = True
            self._tui.start_stage("aux", total=total)

    def aux_done(self, done: int, detail: str = "") -> None:
        if self._has_aux:
            self._tui.update_stage("aux", done=done, detail=detail)

    def finish_aux(self, detail: str = "") -> None:
        if self._has_aux:
            self._tui.finish_stage("aux", ok=True, detail=detail)

    def start_finalize(self) -> None:
        if self._has_finalize:
            self._tui.start_stage("finalize")

    def finish_summary(self, recipe: dict[str, Any], *, finalized: bool = False) -> str:
        """Record final rate histogram in stage summary + TUI footer log and return formatted string."""
        hist_line = format_rate_histogram(recipe)
        if self._has_finalize:
            self._tui.finish_stage("finalize", ok=True, skipped=not finalized, detail=hist_line)
        self._tui.log(f"[utq mix] {hist_line}")
        return hist_line

    def render_frame(self, *, color: bool | None = None, width: int | None = None) -> str:
        """Render the current Horizon frame (<= 18 lines, <= 96 cols)."""
        return self._tui.render_frame(color=color, width=width)


__all__ = [
    "MixHorizonTUI",
    "MixProgress",
    "_fmt_eta",
    "compute_recipe_rate_histogram",
    "format_joint_profile_summary",
    "format_rate_histogram",
]
