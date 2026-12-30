# SPDX-License-Identifier: Apache-2.0
"""Web source eligibility for the diverse_v1 selector."""
from __future__ import annotations

import re

DENY_HOST_SUBSTR = ("wiki",)
DENY_HOST_SUFFIX = (
    "fandom.com",
    "stackexchange.com",
    "stackoverflow.com",
    "superuser.com",
    "serverfault.com",
    "askubuntu.com",
    "mathoverflow.net",
    "stackapps.com",
    "socratic.org",
    "khanacademy.org",
    "libretexts.org",
    "ck12.org",
    "ted.com",
    "planetmath.org",
    "encyclopediaofmath.org",
    "oeis.org",
    "github.com",
    "github.io",
    "gitlab.com",
    "archive.org",
    "arxiv.org",
    "citizendium.org",
    "everybodywiki.com",
    "baike.baidu.com",
    "openstreetmap.org",
    "gnu.org",
    "fsf.org",
    "wsj.com",
    "news.joins.com",
    "hankookilbo.com",
    "fictionpress.com",
)
DENY_TEXT = (
    "creative commons",
    "cc by",
    "cc-by",
    "gnu free documentation",
    "gfdl",
    "sharealike",
    "share alike",
    "share-alike",
    "wikipedia",
    "wikip\u00e9dia",
    "\u0438\u043a\u0438\u043f\u0435\u0434\u0438",
    "\u30a6\u30a3\u30ad\u30da\u30c7\u30a3\u30a2",
    "\u7ef4\u57fa\u767e\u79d1",
    "\u7dad\u57fa\u767e\u79d1",
    "\uc704\ud0a4\ubc31\uacfc",
    "\u0648\u064a\u0643\u064a\u0628\u064a\u062f\u064a\u0627",
    "all rights reserved",
    "\u00a9",
)
GENERIC_TLDS = frozenset(
    {
        "com",
        "net",
        "org",
        "info",
        "biz",
        "int",
        "edu",
        "gov",
        "mil",
        "tv",
        "blog",
        "news",
        "online",
        "site",
        "top",
        "xyz",
        "pro",
        "work",
        "club",
        "app",
        "dev",
        "io",
        "me",
        "co",
        "cc",
        "ws",
        "eu",
        "asia",
        "tokyo",
        "moe",
    }
)
HOME_CCTLDS = {
    "es": {
        "es",
        "mx",
        "ar",
        "co",
        "cl",
        "pe",
        "ve",
        "ec",
        "uy",
        "py",
        "bo",
        "cr",
        "pa",
        "do",
        "gt",
        "hn",
        "sv",
        "ni",
        "cu",
        "pr",
        "us",
        "cat",
    },
    "fr": {
        "fr",
        "ca",
        "be",
        "ch",
        "lu",
        "mc",
        "ma",
        "dz",
        "tn",
        "sn",
        "ci",
        "cm",
        "re",
        "mg",
        "ml",
        "bf",
        "ne",
        "tg",
        "bj",
        "ga",
        "cd",
        "cg",
        "ht",
        "nc",
        "pf",
    },
    "de": {"de", "at", "ch", "li", "lu", "be"},
    "ru": {"ru", "su", "by", "kz", "ua", "kg", "uz", "md", "lv", "ee", "lt", "am", "az", "ge", "tj", "tm", "xn--p1ai"},
    "ar": {
        "sa",
        "eg",
        "ae",
        "jo",
        "ma",
        "dz",
        "tn",
        "iq",
        "sy",
        "lb",
        "kw",
        "qa",
        "bh",
        "om",
        "ye",
        "ly",
        "sd",
        "ps",
        "mr",
    },
    "ja": {"jp"},
    "zh": {"cn", "tw", "hk", "mo", "sg", "my"},
    "ko": {"kr"},
}
SPAM_TERMS = (
    "\u6fb3\u95e8",
    "\u5a31\u4e50\u573a",
    "\u6ce8\u518c\u9001",
    "\u8d4c\u573a",
    "\u5f69\u7968",
    "\u6295\u6ce8",
    "\u767e\u5bb6\u4e50",
    "\u8001\u864e\u673a",
    "\u65f6\u65f6\u5f69",
    "\u516d\u5408\u5f69",
    "\u68cb\u724c",
    "\u8461\u4eac",
    "\u592a\u9633\u57ce",
    "\u91d1\u6c99",
    "\u5a01\u5c3c\u65af\u4eba",
    "\u98a8\u4fd7",
    "\u51fa\u4f1a\u3044\u7cfb",
    "\u30a8\u30ed",
    "\u7121\u4fee\u6b63",
    "\uba39\ud280",
    "\uc2ac\ub86f",
    "\ucd9c\uc7a5\uc0f5",
    "\uc548\ub9c8",
    "apuestas",
    "paris sportifs",
    "sportwetten",
    "erotik",
    "\u00e9rotique",
    "er\u00f3tic",
    "\u0438\u043d\u0442\u0438\u043c",
    "\u044d\u0440\u043e\u0442\u0438\u043a",
    "\u043f\u0440\u043e\u0441\u0442\u0438\u0442\u0443\u0442",
    "\u0431\u0443\u043a\u043c\u0435\u043a\u0435\u0440",
    "\u0633\u0643\u0633",
    "\u0645\u0631\u0627\u0647\u0646\u0627\u062a",
    "\u0642\u0645\u0627\u0631",
)
_RANDOM_LABEL = re.compile(r"^(?=[a-z0-9]{4,8}$)(?=.*[0-9])(?=.*[a-z])", re.ASCII)


def host_of(url: str) -> str:
    m = re.match(r"^[a-zA-Z]+://([^/:?#]+)", url or "")
    return m.group(1).lower() if m else ""


def web_guard(url: str, text: str, lang: str | None = None) -> bool:
    if _EMAIL_RX.search(text) or _PHONE_RX.search(text):
        return False
    host = host_of(url)
    labels = host.split(".")
    if (
        not host
        or any(x in host for x in DENY_HOST_SUBSTR)
        or any(host == x or host.endswith("." + x) for x in DENY_HOST_SUFFIX)
    ):
        return False
    if len(labels) >= 3 and _RANDOM_LABEL.match(labels[0]):  # throwaway spam subdomains such as `t3veh.example.com`
        return False
    if lang is not None and labels[-1] not in GENERIC_TLDS and labels[-1] not in HOME_CCTLDS[lang]:
        return False
    if "/wiki/" in url.lower():
        return False
    low = text.translate({i: i+32 for i in range(65,91)})
    if any(m in low for m in DENY_TEXT):
        return False
    return True


_EMAIL_RX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.ASCII)
_PHONE_RX = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)", re.ASCII
)
