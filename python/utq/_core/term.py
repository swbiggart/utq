# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib ANSI-16 terminal capability, color, Unicode, and cursor-restore primitives."""
from __future__ import annotations

import atexit
import contextlib
import errno
import math
import os
import pathlib
import shutil
import stat
import sys
import threading
import weakref
from typing import Any, Callable, Iterator

from .env import env_bool, env_ci_active, env_force_color, env_str

_RESET = "\x1b[0m"
_HIDE_CURSOR = "\x1b[?25l"
_SHOW_CURSOR = "\x1b[?25h"

_SGR_CODES: dict[str, str] = {
    "bold": "1",
    "dim": "2",
    "red": "31",
    "red_bold": "1;31",
    "green": "32",
    "green_bold": "1;32",
    "yellow": "33",
    "yellow_bold": "1;33",
    "magenta": "35",
    "magenta_bold": "1;35",
    "cyan": "36",
    "cyan_bold": "1;36",
}

VALID_COLOR_MODES: tuple[str, ...] = ("auto", "always", "never")

_PREFS_LOCK = threading.Lock()
_CLI_COLOR_MODE: str = "auto"
_CLI_QUIET: bool = False

_CURSOR_LOCK = threading.Lock()
_HIDDEN_CURSOR_STREAMS: weakref.WeakSet[Any] = weakref.WeakSet()
_ATEXIT_REGISTERED: bool = False


def set_cli_display_prefs(*, color_mode: str = "auto", quiet: bool = False) -> None:
    """Set process-wide CLI display preferences (`color_mode` in auto/always/never, `quiet`)."""
    global _CLI_COLOR_MODE, _CLI_QUIET
    mode = str(color_mode or "auto").strip().lower()
    if mode not in VALID_COLOR_MODES:
        raise ValueError(f"Invalid --color mode {color_mode!r}: expected one of {VALID_COLOR_MODES}")
    with _PREFS_LOCK:
        _CLI_COLOR_MODE = mode
        _CLI_QUIET = bool(quiet)


def reset_cli_display_prefs() -> None:
    """Reset process-wide CLI display preferences back to defaults."""
    set_cli_display_prefs(color_mode="auto", quiet=False)


def get_color_mode() -> str:
    """Return active CLI `--color` preference (`auto`, `always`, or `never`)."""
    with _PREFS_LOCK:
        return _CLI_COLOR_MODE


def is_quiet() -> bool:
    """Return True if `-q/--quiet` or `UTQ_QUIET=1` is active."""
    with _PREFS_LOCK:
        cli_q = _CLI_QUIET
    return cli_q or env_bool("UTQ_QUIET", default=False)


@contextlib.contextmanager
def cli_display_prefs(*, color_mode: str = "auto", quiet: bool = False) -> Iterator[None]:
    """Context manager scoping CLI display preferences with guaranteed restoration."""
    with _PREFS_LOCK:
        prev_color, prev_quiet = _CLI_COLOR_MODE, _CLI_QUIET
    set_cli_display_prefs(color_mode=color_mode, quiet=quiet)
    try:
        yield
    finally:
        set_cli_display_prefs(color_mode=prev_color, quiet=prev_quiet)


def _is_tty(stream: Any) -> bool:
    try:
        return bool(hasattr(stream, "isatty") and stream.isatty())
    except Exception:
        return False


def use_color(stream: Any = None, *, color_mode: str | None = None) -> bool:
    """Return True when ANSI-16 color output should be emitted to `stream`.

    Precedence:
      1. `--color=never` -> False
      2. `--color=always` -> True (static output only; live TUI still requires a TTY)
      3. `NO_COLOR` present (non-empty) -> False
      4. `TERM=dumb` -> False
      5. `FORCE_COLOR` / `CLICOLOR_FORCE` (non-empty, != "0") -> True
      6. Interactive TTY (`stream.isatty()`)
    """
    mode = get_color_mode() if color_mode is None else str(color_mode).strip().lower()
    if mode == "never":
        return False
    if mode == "always":
        return True
    if env_str("NO_COLOR") is not None:
        return False
    if (env_str("TERM", "") or "").lower() == "dumb":
        return False
    if env_force_color():
        return True
    st = sys.stdout if stream is None else stream
    return _is_tty(st)


def supports_live_tui(
    stream: Any = None,
    *,
    color_mode: str | None = None,
    no_tui: bool = False,
    quiet: bool = False,
) -> bool:
    """Return True iff `stream` supports live cursor-rewriting Horizon TUI frames.

    Preserves `live => color`: both `NO_COLOR` and `--color=never` disable live mode,
    while `--color=always` colors static/plain output only and never forces cursor redraws
    onto non-TTYs or CI logs.
    """
    if quiet or is_quiet() or no_tui or env_bool("UTQ_NO_TUI", default=False):
        return False
    if env_ci_active():
        return False
    st = sys.stderr if stream is None else stream
    if not _is_tty(st):
        return False
    eff_mode = get_color_mode() if color_mode is None else str(color_mode).strip().lower()
    if eff_mode == "never":
        return False
    # `--color=always` must not bypass NO_COLOR/TERM=dumb for live cursor redraws.
    live_color_mode = "auto" if eff_mode == "always" else eff_mode
    return use_color(st, color_mode=live_color_mode)


def supports_unicode(stream: Any = None) -> bool:
    """Return True when `stream` encoding supports UTF-8 box/block glyphs."""
    st = sys.stderr if stream is None else stream
    enc = getattr(st, "encoding", None)
    if not enc:
        return True
    low = str(enc).strip().lower().replace("_", "-")
    if "utf" in low:
        return True
    try:
        "█░▒▪✕·—…".encode(str(enc))
        return True
    except (LookupError, UnicodeEncodeError):
        return False


def terminal_width(fallback: int = 96, *, stream: Any = None) -> int:
    """Prefer the output descriptor over COLUMNS and the process stdout."""
    if stream is not None:
        try:
            columns = os.get_terminal_size(stream.fileno()).columns
            if columns > 0:
                return columns
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    return int(shutil.get_terminal_size((fallback, 24)).columns)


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


class _LiveDisplay:
    """Intercept stderr lines and refresh an idle display until its owner closes it."""

    def __init__(self, stream: Any, log: Callable[[str], None], refresh: Callable[[], None]) -> None:
        self.stream = stream
        self._original = sys.stderr
        self._log = log
        self._refresh = refresh
        self._lines: dict[threading.Thread, str] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ticker = threading.Thread(target=self._tick, name="utq-progress", daemon=True)

    def start(self) -> None:
        self._ticker.start()
        try:
            sys.stderr = self
            self._refresh_parent()
        except BaseException:
            sys.stderr = self._original
            self._stop.set()
            self._ticker.join()
            raise

    def _refresh_parent(self) -> None:
        if isinstance(self._original, _LiveDisplay) and self._original.stream is self.stream:
            self._original._refresh()

    def _tick(self) -> None:
        while not self._stop.wait(1.0):
            if sys.stderr is self:
                self._refresh()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)

    def write(self, text: str) -> int:
        # print() can issue several writes per line, interleaved across workers.
        with self._lock:
            if self._stop.is_set():
                return self._original.write(text)
            thread = threading.current_thread()
            *lines, tail = (self._lines.pop(thread, "") + text).split("\n")
            if tail:
                self._lines[thread] = tail
            for line in lines:
                if line.strip():
                    self._log(line.rstrip("\r"))
        return len(text)

    def flush(self) -> None:
        with self._lock:
            tail = self._lines.pop(threading.current_thread(), "")
            if tail.strip():
                self._log(tail)

    @contextlib.contextmanager
    def finishing(self) -> Iterator[None]:
        """Join before taking the renderer lock, then restore stderr after the final frame."""
        try:
            self._stop.set()
            self._ticker.join()
            with self._lock:
                for tail in self._lines.values():
                    if tail.strip():
                        self._log(tail)
                self._lines.clear()
            yield
        finally:
            sys.stderr = self._original
            self._refresh_parent()


def sgr(text: str, style: str, *, enabled: bool) -> str:
    """Wrap `text` in a standard 16-color ANSI SGR code when `enabled` is True."""
    code = _SGR_CODES.get(style) if (enabled and style) else None
    return f"\x1b[{code}m{text}{_RESET}" if code else text


def register_hidden_cursor(stream: Any) -> None:
    """Track a stream whose terminal cursor is currently hidden for `atexit`/SIGTERM restore."""
    global _ATEXIT_REGISTERED
    with _CURSOR_LOCK:
        try:
            _HIDDEN_CURSOR_STREAMS.add(stream)
        except TypeError:
            return
        if not _ATEXIT_REGISTERED:
            atexit.register(restore_all_cursors)
            _ATEXIT_REGISTERED = True


def unregister_hidden_cursor(stream: Any) -> None:
    """Remove `stream` from the hidden-cursor registry after restoring cursor visibility."""
    with _CURSOR_LOCK:
        try:
            _HIDDEN_CURSOR_STREAMS.discard(stream)
        except TypeError:
            pass


def restore_all_cursors() -> None:
    """Best-effort restore of terminal cursor visibility on all tracked hidden-cursor streams."""
    with _CURSOR_LOCK:
        streams = list(_HIDDEN_CURSOR_STREAMS)
        _HIDDEN_CURSOR_STREAMS.clear()
    for st in streams:
        try:
            st.write(_SHOW_CURSOR)
            flush = getattr(st, "flush", None)
            if callable(flush):
                flush()
        except Exception:
            pass


def sanitize_json_value(val: Any) -> Any:
    """Replace non-finite floats recursively with `None` for strict RFC 8259 JSON serialization."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {str(k): sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_json_value(v) for v in val]
    return val


def open_safe_progress_handle(path: pathlib.Path) -> Any:
    """Open a regular-file append handle once, refusing symlinks and special files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(str(path), flags, 0o644)
    except OSError as exc:
        if exc.errno == errno.ENXIO:
            raise ValueError(f"--progress-jsonl must be a regular file (FIFO refused): {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"--progress-jsonl must be a regular file, got mode {oct(st.st_mode)}: {path}")
        if st.st_nlink > 1:
            raise ValueError(f"--progress-jsonl refuses multiply linked file (st_nlink={st.st_nlink}): {path}")
        return os.fdopen(fd, "a", encoding="utf-8")
    except Exception:
        os.close(fd)
        raise


__all__ = [
    "VALID_COLOR_MODES",
    "_HIDE_CURSOR",
    "_RESET",
    "_SGR_CODES",
    "_SHOW_CURSOR",
    "cli_display_prefs",
    "get_color_mode",
    "is_quiet",
    "open_safe_progress_handle",
    "register_hidden_cursor",
    "reset_cli_display_prefs",
    "restore_all_cursors",
    "sanitize_json_value",
    "set_cli_display_prefs",
    "sgr",
    "supports_live_tui",
    "supports_unicode",
    "terminal_width",
    "unregister_hidden_cursor",
    "use_color",
]
