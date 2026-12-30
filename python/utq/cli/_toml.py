# SPDX-License-Identifier: Apache-2.0
"""TOML for CLI options and plans, including a dependency-free Python 3.9/3.10 reader."""
from __future__ import annotations

import datetime
import json
import math
import pathlib
import re
import sys
from collections.abc import Mapping
from typing import Any, NoReturn

from .._core.paths import atomic_write_binary_stream

_BARE = re.compile(r"[A-Za-z0-9_-]+")
_DEC = r"(?:0|[1-9](?:_?[0-9])*)"
_DIGITS = r"[0-9](?:_?[0-9])*"
_NUMBER = re.compile(
    rf"0x[\da-fA-F](?:_?[\da-fA-F])*|0o[0-7](?:_?[0-7])*|0b[01](?:_?[01])*|"
    rf"[+-]?(?:inf|nan|{_DEC}(?:\.{_DIGITS})?(?:[Ee][+-]?{_DIGITS})?)", re.ASCII,
)
_TIME = r"\d\d:\d\d:\d\d(?:\.\d+)?"
_DATE_TIME = re.compile(
    rf"\d{{4}}-\d\d-\d\d(?:[Tt ]{_TIME}(?:[Zz]|[+-]\d\d:[0-5]\d)?)?|{_TIME}", re.ASCII,
)
_ESCAPES = dict(zip('btnfr"\\', '\b\t\n\f\r"\\'))


class _Reader:
    def __init__(self, text: str):
        self.text = text.replace("\r\n", "\n")
        self.i = 0
        # Track individual tables, since each array element has its own namespace.
        self.declared: set[int] = set()
        self.dotted: set[int] = set()
        self.inline: set[int] = set()
        self.arrays: set[int] = set()

    def error(self, message: str) -> NoReturn:
        raise ValueError(f"{message} at line {self.text.count(chr(10), 0, self.i) + 1}")

    def peek(self) -> str:
        return self.text[self.i:self.i + 1]

    def take(self, token: str) -> bool:
        if not self.text.startswith(token, self.i):
            return False
        self.i += len(token)
        return True

    def require(self, token: str) -> None:
        if not self.take(token):
            self.error(f"expected {token!r}")

    def spaces(self, lines: bool = False) -> None:
        while True:
            while self.peek() in (" ", "\t"):
                self.i += 1
            if not lines:
                return
            if self.take("#"):
                while self.peek() and self.peek() != "\n":
                    self.check_char()
                    self.i += 1
            if not self.take("\n"):
                return

    def check_char(self) -> None:
        c = self.peek()
        if (c < " " and c != "\t") or c == "\x7f" or "\ud800" <= c <= "\udfff":
            self.error("invalid control character or surrogate")

    def string(self, *, key: bool = False) -> str:
        quote = self.peek()
        self.i += 1
        multi = not key and self.take(quote * 2)
        if multi:
            self.take("\n")
        result = []
        while self.peek():
            if self.take(quote * (3 if multi else 1)):
                if multi:
                    for _ in range(2):
                        if self.take(quote):
                            result.append(quote)
                return "".join(result)
            if quote == '"' and self.take("\\"):
                if multi and self.peek() in (" ", "\t", "\n"):
                    self.spaces()
                    self.require("\n")
                    while self.peek() in (" ", "\t", "\n"):
                        self.i += 1
                    continue
                escape = self.peek()
                if escape in _ESCAPES:
                    result.append(_ESCAPES[escape])
                    self.i += 1
                elif escape in ("u", "U"):
                    width = 4 if escape == "u" else 8
                    digits = self.text[self.i + 1:self.i + 1 + width]
                    if len(digits) != width or not re.fullmatch("[0-9a-fA-F]+", digits):
                        self.error("invalid Unicode escape")
                    value = int(digits, 16)
                    if value > 0x10FFFF or 0xD800 <= value <= 0xDFFF:
                        self.error("invalid Unicode scalar")
                    result.append(chr(value))
                    self.i += width + 1
                else:
                    self.error("invalid escape")
            else:
                if not multi or self.peek() != "\n":
                    self.check_char()
                result.append(self.peek())
                self.i += 1
        self.error("unterminated string")

    def key(self) -> list[str]:
        parts = []
        while True:
            self.spaces()
            if self.peek() in ("'", '"'):
                parts.append(self.string(key=True))
            elif match := _BARE.match(self.text, self.i):
                parts.append(match.group())
                self.i = match.end()
            else:
                self.error("expected a key")
            self.spaces()
            if not self.take("."):
                return parts

    def table(self, parent: dict, keys: list[str], *, dotted: bool) -> dict:
        for key in keys:
            child = parent.setdefault(key, {})
            if not dotted and id(child) in self.arrays:
                child = child[-1]
            if not isinstance(child, dict) or id(child) in self.inline:
                self.error(f"cannot extend {key!r}")
            if dotted:
                if id(child) in self.declared:
                    self.error(f"table {key!r} already declared")
                self.dotted.add(id(child))
            parent = child
        return parent

    def header(self, root: dict) -> dict:
        array = self.take("[")
        parts = self.key()
        self.require("]]" if array else "]")
        parent = self.table(root, parts[:-1], dotted=False)
        name = parts[-1]
        if array:
            if name not in parent:
                parent[name] = []
                self.arrays.add(id(parent[name]))
            if id(parent[name]) not in self.arrays:
                self.error("duplicate array of tables")
            child: dict = {}
            parent[name].append(child)
        else:
            child = parent.setdefault(name, {})
            if (not isinstance(child, dict) or id(child) in self.inline or
                    id(child) in self.declared or id(child) in self.dotted):
                self.error(f"duplicate table {name!r}")
        self.declared.add(id(child))
        return child

    def assign(self, table: dict) -> None:
        parts = self.key()
        self.require("=")
        self.spaces()
        parent = self.table(table, parts[:-1], dotted=True)
        if parts[-1] in parent:
            self.error(f"duplicate key {parts[-1]!r}")
        parent[parts[-1]] = self.value()

    def value(self) -> Any:
        if self.peek() in ("'", '"'):
            return self.string()
        if self.take("["):
            items = []
            self.spaces(lines=True)
            while not self.take("]"):
                items.append(self.value())
                self.spaces(lines=True)
                if self.take("]"):
                    break
                self.require(",")
                self.spaces(lines=True)
            return items
        if self.take("{"):
            table: dict = {}
            self.inline.add(id(table))
            self.spaces()
            if not self.take("}"):
                while True:
                    self.assign(table)
                    self.spaces()
                    if self.take("}"):
                        break
                    self.require(",")
            return table
        if self.take("true"):
            return True
        if self.take("false"):
            return False
        try:
            if match := _DATE_TIME.match(self.text, self.i):
                self.i = match.end()
                s = match.group().upper().replace("Z", "+00:00")
                if len(s) == 10 and s[4] == "-":
                    return datetime.date.fromisoformat(s)
                # Older fromisoformat accepts only 3 or 6 fractional digits.
                s = re.sub(r"\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), s)
                return datetime.time.fromisoformat(s) if s[2] == ":" else datetime.datetime.fromisoformat(s)
            if match := _NUMBER.match(self.text, self.i):
                self.i = match.end()
                s = match.group()
                if s.startswith(("0x", "0o", "0b")) or re.fullmatch(r"[+-]?[0-9_]+", s):
                    return int(s, 0)
                return float(s)
        except ValueError as exc:
            self.error(str(exc))
        self.error("invalid value")

    def read(self) -> dict:
        root: dict = {}
        current = root
        self.spaces(lines=True)
        while self.peek():
            if self.take("["):
                current = self.header(root)
            else:
                self.assign(current)
            self.spaces()
            if self.peek() not in ("", "#", "\n"):
                self.error("expected end of line")
            self.spaces(lines=True)
        return root


def _parse_toml_stdlib(text: str) -> dict[str, Any]:
    return _Reader(text).read()


def loads_toml(text: str) -> dict[str, Any]:
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib.loads(text)
    try:
        import tomli
    except ImportError:
        return _parse_toml_stdlib(text)
    return tomli.loads(text)


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def _key(name: str) -> str:
    return name if _BARE.fullmatch(name) else _quote(name)


def _literal(value: Any) -> str:
    if isinstance(value, str):
        return _quote(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite TOML number")
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_literal, value)) + "]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{_key(k)} = {_literal(v)}" for k, v in sorted(value.items()) if v is not None) + "}"
    raise ValueError(f"unsupported TOML value: {value!r}")


def dumps_toml(data: Mapping[str, Any]) -> str:
    """Write scalars before child tables, preserving dots within each key segment."""
    lines: list[str] = []

    def emit(table: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
        if prefix:
            if lines:
                lines.append("")
            lines.append("[" + ".".join(prefix) + "]")
        for key, value in sorted(table.items()):
            if value is not None and not isinstance(value, Mapping):
                lines.append(f"{_key(key)} = {_literal(value)}")
        for key, value in sorted(table.items()):
            if isinstance(value, Mapping):
                emit(value, (*prefix, _key(key)))

    emit(data, ())
    return "\n".join(lines) + "\n"


def write_toml_atomic(path: pathlib.Path, data: Mapping[str, Any]) -> None:
    payload = dumps_toml(data).encode("utf-8")
    atomic_write_binary_stream(path, "write_toml_atomic", lambda stream: stream.write(payload))
