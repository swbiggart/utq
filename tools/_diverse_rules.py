# SPDX-License-Identifier: Apache-2.0
"""Selection rules used only when rebuilding diverse_v1."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from _diverse_web import SPAM_TERMS as EXTRA_SPAM, host_of
from utq.calibrate.diverse import SPDX, canon

COPYLEFT_MARKERS = (
    "gnu general public",
    "gnu lesser general",
    "gnu affero",
    "gnu library general",
    "mozilla public license",
    "eclipse public license",
    "common development and distribution",
    "european union public",
    "gpl-",
    "lgpl",
    "agpl",
    "creative commons attribution-sharealike",
    "cc-by-sa",
    "cc by-sa",
    "all rights reserved",
)
SPECIAL_SUBSTRINGS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|tool",
    "<bos>",
    "<eos>",
    "<start_of_turn>",
    "<end_of_turn>",
)
SWE_BENCH_REPOS = frozenset(
    {
        "astropy/astropy",
        "django/django",
        "matplotlib/matplotlib",
        "mwaskom/seaborn",
        "pallets/flask",
        "psf/requests",
        "pydata/xarray",
        "pylint-dev/pylint",
        "pytest-dev/pytest",
        "scikit-learn/scikit-learn",
        "sphinx-doc/sphinx",
        "sympy/sympy",
    }
)
SPAM_TERMS = (
    "casino",
    "viagra",
    "cialis",
    "porn",
    "xxx",
    "escort",
    "poker",
    "betting",
    "jackpot",
    "slots",
    "sex ",
    "sexo",
    "sexe",
    "казино",
    "порно",
    "ставки",
    "カジノ",
    "アダルト",
    "激安",
    "通販",
    "博彩",
    "赌",
    "色情",
    "카지노",
    "바카라",
    "토토",
    "성인",
    "كازينو",
    "payday loan",
    "replica",
    "outlet",
)


def _script_counts(text: str) -> dict[str, int]:
    c = {"latin": 0, "cyr": 0, "arab": 0, "han": 0, "kana": 0, "hangul": 0, "digit": 0, "ascii": 0}
    for ch in text:
        o = ord(ch)
        if o < 0x80:
            c["ascii"] += 1
            if 0x30 <= o <= 0x39:
                c["digit"] += 1
            elif 0x41 <= o <= 0x5A or 0x61 <= o <= 0x7A:
                c["latin"] += 1
        elif 0xC0 <= o <= 0x24F and o not in (0xD7, 0xF7):
            c["latin"] += 1
        elif 0x400 <= o <= 0x4FF:
            c["cyr"] += 1
        elif 0x600 <= o <= 0x6FF or 0x750 <= o <= 0x77F:
            c["arab"] += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            c["han"] += 1
        elif 0x3040 <= o <= 0x30FF:
            c["kana"] += 1
        elif 0xAC00 <= o <= 0xD7A3:
            c["hangul"] += 1
    return c


def _ascii_lower(text: str) -> str:
    return text.translate(_LOWER)


_LOWER = {i: i + 32 for i in range(0x41, 0x5B)}


def has_special(text: str) -> bool:
    return any(s in text for s in SPECIAL_SUBSTRINGS) or "\ufffd" in text


def clip(text: str, max_chars: int, *, code: bool = False) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    floor = (max_chars * 3) // 5
    seps = ("\n",) if code else ("\n\n", "\n", ". ", "\u3002", "! ", "? ", " ")
    for sep in seps:
        idx = cut.rfind(sep)
        if idx >= floor:
            return cut[: idx + (0 if sep in ("\n\n", "\n", " ") else len(sep))].rstrip(" \t\n")
    return cut.rstrip(" \t\n")


def window(text: str, frac: Fraction, max_chars: int) -> str:
    if frac == 0:
        return clip(text, max_chars)
    start = (len(text) * frac.numerator) // frac.denominator
    nxt = text.find("\n\n", start)
    if nxt < 0 or nxt - start > 20000:
        nxt = text.find("\n", start)
    start = start if nxt < 0 else nxt
    return clip(text[start:].lstrip(" \t\n"), max_chars)


def long_line_share(text: str, min_len: int) -> float:
    tot = max(1, len(text))
    return sum(len(ln) for ln in text.split("\n") if len(ln) >= min_len) / tot


def prose_en_ok(text: str) -> bool:
    c = _script_counts(text)
    n = max(1, len(text))
    if c["ascii"] / n < 0.97 or c["digit"] / n > 0.12:
        return False
    return not has_special(text)


def f_prose_en(src: dict[str, Any], text: str, idx: int) -> dict[str, Any] | None:
    t = canon(text)
    if len(t) < src["min_chars"]:
        return None
    t = clip(t, src["max_chars"])
    if not prose_en_ok(t) or long_line_share(t, 120) < (0.5 if src["domain"] == "edu" else 0.0):
        return None
    return {"text": t, "license": src["license"], "ref": f"row:{idx}"}


def code_ok(t: str) -> bool:
    lines = t.split("\n")
    if len(lines) < 20 or max(len(ln) for ln in lines) > 400:
        return False
    if sum(len(ln) for ln in lines) / len(lines) > 100:
        return False
    c = _script_counts(t)
    n = max(1, len(t))
    if c["ascii"] / n < 0.97 or (c["latin"] + c["digit"]) / n < 0.25 or c["digit"] / n > 0.25:
        return False
    head = _ascii_lower(t[:3000])
    if any(m in head for m in COPYLEFT_MARKERS):
        return False
    if any(
        m in head for m in ("generated by", "auto-generated", "autogenerated", "do not edit", "automatically generated")
    ):
        return False
    return not has_special(t)


ML_RULES = {
    "es": ("latin", 0.90, 160),
    "fr": ("latin", 0.90, 160),
    "de": ("latin", 0.90, 160),
    "ru": ("cyr", 0.85, 160),
    "ar": ("arab", 0.85, 120),
    "ja": ("cjk_ja", 0.80, 50),
    "zh": ("han", 0.85, 50),
    "ko": ("hangul", 0.70, 50),
}
STOPWORDS = {
    "es": (" de ", " la ", " que ", " el ", " en ", " los ", " del ", " las ", " por ", " con "),
    "fr": (" de ", " la ", " les ", " des ", " et ", " le ", " que ", " une ", " dans ", " pour "),
    "de": (" der ", " die ", " und ", " das ", " den ", " nicht ", " mit ", " ist ", " auf ", " eine "),
}
SENT_END = {
    "es": (". ", ".\n"),
    "fr": (". ", ".\n"),
    "de": (". ", ".\n"),
    "ru": (". ", ".\n"),
    "ar": (". ", ".\n", "\u061f"),
    "ja": ("\u3002",),
    "zh": ("\u3002",),
    "ko": (". ", ".\n", "\ub2e4."),
}


def f_web_ml(src: dict[str, Any], row: dict[str, Any], idx: int, seen_host: set[str]) -> dict[str, Any] | None:
    lang = src["lang"]
    url = str(row.get("url") or "")
    host = host_of(url)
    if not host or host in seen_host:
        return None
    t = canon(str(row.get("text") or ""))
    if len(t) < src["min_chars"] or has_special(t):
        return None
    t = clip(t, src["max_chars"])
    script, min_frac, min_line = ML_RULES[lang]
    c = _script_counts(t)
    letters = c["latin"] + c["cyr"] + c["arab"] + c["han"] + c["kana"] + c["hangul"]
    if letters < len(t) * 0.55:
        return None
    if script == "cjk_ja":
        if (c["han"] + c["kana"]) / letters < min_frac or c["kana"] / letters < 0.25:
            return None
    elif script == "han":
        if c["han"] / letters < min_frac or c["kana"] / letters > 0.02:
            return None
    elif c[script] / letters < min_frac:
        return None
    if c["digit"] / len(t) > 0.06:
        return None
    if long_line_share(t, min_line) < 0.75:
        return None
    ends = sum(t.count(e) for e in SENT_END[lang])
    per_k = ends * 1000 / len(t)
    lo, hi = (6.0, 60.0) if lang in ("ja", "zh") else (3.0, 30.0)
    if not (lo <= per_k <= hi):
        return None
    low = _ascii_lower(t)
    if lang in STOPWORDS and sum(low.count(w) for w in STOPWORDS[lang]) * 1000 / len(t) < 12.0:
        return None
    blob = low + " " + _ascii_lower(url)
    if any(term in blob for term in SPAM_TERMS + EXTRA_SPAM):
        return None
    seen_host.add(host)
    return {"text": t, "license": src["license"], "ref": f"row:{idx}", "url": url}


def narrative_ok(t: str) -> bool:
    c = _script_counts(t)
    n = max(1, len(t))
    if c["ascii"] / n < 0.97 or c["digit"] / n > 0.006:
        return False
    quotes = t.count('"') + t.count("\u201c") + t.count("\u201d")
    if quotes < 16:
        return False
    lines = [ln for ln in t.split("\n") if ln]
    if not lines or sum(len(ln) for ln in lines) / len(lines) < 45:
        return False
    low = _ascii_lower(t)
    if any(
        m in low
        for m in (
            "project gutenberg",
            "gutenberg-tm",
            "transcriber",
            "illustration",
            "table of contents",
            "footnote",
            "[pg ",
            "copyright",
        )
    ):
        return False
    upper = sum(1 for ch in t if "A" <= ch <= "Z")
    return upper / n < 0.06 and not has_special(t)


def rule_share(t: str) -> float:
    """Share of characters on lines made only of rule/leader punctuation (tables, forms, tables of contents)."""
    return sum(len(ln) for ln in t.split("\n") if ln and not ln.strip(" \t-_=.*|+")) / max(1, len(t))


def gov_ok(t: str) -> bool:
    c = _script_counts(t)
    n = max(1, len(t))
    if c["ascii"] / n < 0.97 or c["digit"] / n > 0.12 or (c["latin"] / n) < 0.55:
        return False
    if rule_share(t) > 0.08 or t.count(". . .") + t.count("....") > 12:
        return False
    return not has_special(t)


_LICENSE_KEYWORDS = (
    "license",
    "licensed",
    "copyright",
    "spdx",
    "permission is hereby granted",
    "redistribution and use",
    "apache",
    "without warranty",
)
_HASH_LANGS = frozenset({"python", "shell", "yaml"})
_SLASH_LANGS = frozenset({"c", "c++", "go", "java", "javascript", "typescript", "rust"})


def _strip_leading_license_block(text: str, lang: str) -> tuple[str, bool]:
    lines = text.splitlines(keepends=True)
    i = 0
    block_mode: str | None = None
    saw_comment = False
    comment_text: list[str] = []
    allow_hash = lang in _HASH_LANGS
    allow_slash = lang in _SLASH_LANGS or lang == "sql"
    allow_sql = lang == "sql"
    allow_py_doc = lang == "python"
    allow_pkg_prefix = lang == "java"
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if block_mode is None and not s:
            i += 1
            continue
        if block_mode is None and allow_pkg_prefix and not saw_comment and s.startswith("package ") and s.endswith(";"):
            allow_pkg_prefix = False
            i += 1
            continue
        rest = s
        consumed_this_line = False
        while rest:
            if block_mode is not None:
                saw_comment = True
                consumed_this_line = True
                end_tok = "*/" if block_mode == "c" else ("-->" if block_mode == "html" else block_mode)
                if end_tok in rest:
                    seg, rest = rest.split(end_tok, 1)
                    comment_text.append(seg)
                    block_mode = None
                    rest = rest.strip()
                    continue
                comment_text.append(rest)
                rest = ""
                break
            if allow_slash and rest.startswith("/*"):
                saw_comment = True
                consumed_this_line = True
                inner = rest[2:]
                if "*/" in inner:
                    seg, rest = inner.split("*/", 1)
                    comment_text.append(seg)
                    rest = rest.strip()
                    continue
                comment_text.append(inner)
                block_mode = "c"
                rest = ""
                break
            if rest.startswith("<!--"):
                saw_comment = True
                consumed_this_line = True
                inner = rest[4:]
                if "-->" in inner:
                    seg, rest = inner.split("-->", 1)
                    comment_text.append(seg)
                    rest = rest.strip()
                    continue
                comment_text.append(inner)
                block_mode = "html"
                rest = ""
                break
            if allow_py_doc and (rest.startswith('"""') or rest.startswith("'''")):
                delim = rest[:3]
                saw_comment = True
                consumed_this_line = True
                inner = rest[3:]
                if delim in inner:
                    seg, rest = inner.split(delim, 1)
                    comment_text.append(seg)
                    rest = rest.strip()
                    continue
                comment_text.append(inner)
                block_mode = delim
                rest = ""
                break
            if (
                (allow_hash and rest.startswith("#"))
                or (allow_slash and rest.startswith("//"))
                or (allow_sql and rest.startswith("--"))
            ):
                saw_comment = True
                consumed_this_line = True
                comment_text.append(rest)
                rest = ""
                break
            if consumed_this_line:
                return text, False
            break
        else:
            i += 1
            continue
        if rest:
            break
        i += 1
    if not saw_comment or block_mode is not None or i == 0 or i >= len(lines):
        return text, False
    prefix = "".join(lines[:i])
    low = _ascii_lower("\n".join(comment_text))
    if not any(kw in low for kw in _LICENSE_KEYWORDS):
        return text, False
    return text[len(prefix) :], True


def f_code(src: dict, row: dict, idx: int, seen_repo: set[str]):
    lic = str(row.get("license") or "")
    if lic not in SPDX:
        return None
    repos = [r for r in str(row.get("repos") or "").split(",") if r]
    if not repos or any(r in SWE_BENCH_REPOS for r in repos):
        return None
    repo = min(repos)
    if repo in seen_repo:
        return None
    full = canon(str(row.get("new_contents") or ""))
    head_full = _ascii_lower(full[:3000])
    if any(m in head_full for m in COPYLEFT_MARKERS):
        return None
    t, _ = _strip_leading_license_block(full, str(src.get("lang") or ""))
    if len(t) < src["min_chars"]:
        return None
    t = clip(t, src["max_chars"], code=True)
    if not code_ok(t):
        return None
    seen_repo.add(repo)
    return {
        "text": t,
        "license": SPDX[lic],
        "ref": f"commit:{row.get('commit')}:{row.get('new_file')}",
        "repo": repo,
    }


def prose_en_ok_science(text: str) -> bool:
    return not has_special(text) and _script_counts(text)["ascii"] / len(text) >= 0.93
