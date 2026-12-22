# SPDX-License-Identifier: Apache-2.0
"""Lightweight stderr progress & ETA reporter for `utq mix` (stdlib-only)."""
from __future__ import annotations

import sys
import time
from typing import TextIO

from .._core.env import env_bool


def _fmt_eta(seconds: float) -> str:
    if seconds < 0.0 or seconds > 86400.0 * 7:
        return "--:--"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"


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
        gib = bytes_fetched / float(1 << 30)
        mib_s = (bytes_fetched / float(1 << 20)) / elapsed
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
