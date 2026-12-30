# SPDX-License-Identifier: Apache-2.0
"""Strict SPDX license classification for `utq.card` (stdlib-only)."""
from __future__ import annotations

import hashlib
import pathlib
import re

from .._core.paths import validate_safe_rel_path


def _safe_contained_file(mdir: pathlib.Path, rel_name: str, ctx: str) -> pathlib.Path | None:
    """Return contained path (allowing HF Hub snapshot blobs) iff regular file inside `mdir`, else `None`."""
    errs: list[str] = []
    safe = validate_safe_rel_path(mdir, rel_name, ctx, errs)
    if errs or safe is None or not safe.is_file():
        return None
    return safe


def _find_license_files(mdir: pathlib.Path) -> list[pathlib.Path]:
    """Return all contained top-level `*LICENSE*` files in deterministic sorted order."""
    if not mdir.is_dir():
        return []
    found: list[pathlib.Path] = []
    for cand in sorted(mdir.iterdir()):
        if "LICENSE" not in cand.name.upper():
            continue
        safe = _safe_contained_file(mdir, cand.name, "card.license")
        if safe is not None:
            found.append(safe)
    return found


_ASCII = str.maketrans("“”‘’‐‑–—", '""' + "''----")
_BORDER = re.compile(r"[-=*#_~]+")
_APACHE_HEADER = re.compile(
    r"apache license version 2\.0, january 2004 https?://www\.apache\.org/licenses/ "
)
_ATTRIBUTION_BLOCK_RX = re.compile(
    r"\b(?:"
    r"non-?commercial|commercial|military|evil|"
    r"restrict\w*|prohibit\w*|forbid\w*|disallow\w*|ban(?:ned|ning)?|"
    r"licens\w*|redistribut\w*|sublicens\w*|modif\w*|deriv\w*|"
    r"may|must|shall|should|cannot|can't|won't|don't|do\s+not|never|not|no|nor|neither|without|"
    r"only|solely|exclusively|limited\s+to|clause|terms|conditions|subject\s+to|"
    r"whose|which|unless|except\w*|provided|purposes?|uses?|used|using|"
    r"sale|resale|sell|sold|profit|fee|royalt\w*|compete|competing"
    r")\b"
)
# SHA-256 of the normalized project LICENSE, after the header.
# The terms include the heading and end marker. The appendix excludes its variable copyright line.
_APACHE_TERMS = "bd01d1cbace1131cd60e3341a451ccd492ef00582e93b8a2b5a4caa1c919fe7a"
_APACHE_APPENDIX = "802e033211b82eda54ab13e6ecb7d448b77cb406844bf405c1123fa98c6a4732"
_MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""
_BSD = """Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of {holder} nor the names of its contributors may be used
to endorse or promote products derived from this software without specific
prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE."""


def _normalized(text: str) -> str:
    return " ".join(text.translate(_ASCII).lower().split())


def _copyright(line: str) -> bool:
    # A single attribution line may vary. Do not swallow an extra sentence or license condition.
    return bool(re.fullmatch(r"copyright (?:\(c\) |© )?[\w\[<][\w ,&'@.+<>\[\]()/\-]{0,255}", line)
                and not _ATTRIBUTION_BLOCK_RX.search(line)
                and not re.search(r" - (?!\d{4}\b|present\b)", line)
                and not re.search(r"\. \w", line.removesuffix(" all rights reserved.")))


def _apache(lines: list[str]) -> bool:
    text = " ".join(lines)
    header = _APACHE_HEADER.match(text)
    if not header:
        return False
    terms, end, appendix = text[header.end():].partition("end of terms and conditions")
    if hashlib.sha256((terms + end).encode()).hexdigest() != _APACHE_TERMS:
        return False
    if not appendix:
        return True
    for line in lines:
        if _copyright(line) and f"third-party archives. {line} licensed under " in appendix:
            appendix = appendix.replace(" " + line + " ", " ", 1)
            break
    appendix = appendix.strip().replace("https://www.apache.org/", "http://www.apache.org/")
    return hashlib.sha256(appendix.encode()).hexdigest() == _APACHE_APPENDIX


def _classify_single_license_text(raw_text: str) -> str:
    """Accept complete canonical grants only. Every non-border line must be accounted for."""
    lines = [line for raw in raw_text.splitlines() if (line := _normalized(raw)) and not _BORDER.fullmatch(line)]
    if not lines:
        return "other"
    if _apache(lines[1:] if _copyright(lines[0]) else lines):
        return "apache-2.0"
    mit_title = lines[0] in {"mit license", "the mit license", "the mit license (mit)"}
    bsd_title = lines[0] in {"bsd 3-clause license", 'bsd 3-clause "new" or "revised" license'}
    start = pos = int(mit_title or bsd_title)
    while pos < len(lines) and _copyright(lines[pos]):
        pos += 1
    if pos == start:
        return "other"
    body = " ".join(lines[pos:])
    if not bsd_title and not any("all rights reserved" in ln for ln in lines[start:pos]) and body == _normalized(_MIT):
        return "mit"
    if not mit_title:
        body = body.removeprefix("all rights reserved. ")
        before, after = _normalized(_BSD).split("{holder}")
        if body.startswith(before) and body.endswith(after):
            holder = body[len(before):-len(after)]
            if re.fullmatch(r"[\w&', -]{1,160}", holder) and not _ATTRIBUTION_BLOCK_RX.search(holder):
                return "bsd-3-clause"
    return "other"


def _detect_license_spdx(mdir: pathlib.Path) -> str:
    """Strict SPDX detection across ALL `*LICENSE*` files; requires every file to match and agree."""
    lic_files = _find_license_files(mdir)
    if not lic_files:
        return "other"
    detected: set[str] = set()
    for cand in lic_files:
        try:
            text = cand.read_text(encoding="utf-8")
        except Exception:
            return "other"
        spdx = _classify_single_license_text(text)
        if spdx == "other":
            return "other"
        detected.add(spdx)
    if len(detected) == 1:
        return next(iter(detected))
    return "other"


__all__ = [
    "_classify_single_license_text",
    "_detect_license_spdx",
    "_find_license_files",
]
