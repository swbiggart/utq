# SPDX-License-Identifier: Apache-2.0
"""Reselect diverse_v1 from immutable source descriptors and local public evaluation files.

Run from a source checkout. Supply the PG-19 training file listing (train/<id>.txt
per line). Reselect text spans and audit the frozen chat rows, including call arguments.
The chat ordinals are fixed so rebuilding needs no model or tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pathlib
import re
import sys
import unicodedata
from fractions import Fraction
from typing import Any, Iterator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import _diverse_web as web  # noqa: E402
import _diverse_rules as rules  # noqa: E402
from utq.calibrate import diverse as d  # noqa: E402
from utq.pv_tuning._corpus_io import load_texts_from_path  # noqa: E402
from utq.pv_tuning.corpus import EvalOverlapIndex  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def grams(text: str, size: int) -> Iterator[int]:
    words = re.findall(r"\w+", text.lower())
    for i in range(len(words) - size + 1):
        yield hash(tuple(words[i : i + size]))


class Scrub:
    def __init__(self, specs: list[str]):
        self.sets = []
        self.indices = [EvalOverlapIndex(strip_tool_boilerplate=strip) for strip in (False, True)]
        self.exact = set()
        self.g13 = set()
        self.g12 = set()
        self.anchors = set()
        for spec in specs:
            name, _, path = spec.partition("=")
            p = pathlib.Path(path).expanduser()
            if not name or not p.is_file() or p.is_symlink():
                raise ValueError("Expected NAME=PATH with a regular non-symlink evaluation file")
            raw = p.read_bytes()
            # The WikiText test split is one continuous reference, including line boundaries.
            docs = [raw.decode("utf-8")] if p.suffix == ".txt" else load_texts_from_path(p, strict_records=True)
            for text in docs:
                for index in self.indices:
                    index.add_eval_document(text, split_name=name)
            entries = list(self._load(path, raw.decode("utf-8"))) if p.suffix == ".jsonl" else [(t, []) for t in docs]
            for text, turns in entries:
                n = normalize(text)
                self.exact.add(n)
                self.exact.update(normalize(t) for t in turns if len(normalize(t)) >= 200)
                self.g13.update(grams(text, 13))
                self.g12.update(grams(n, 12))
                self.anchors.update(n[i : i + 64] for i in range(0, len(n) - 63, 8))
            self.sets.append({"name": name, "sha256": sha(raw), "docs": len(entries)})

    @staticmethod
    def _load(path: str, data: str) -> Iterator[tuple[str, list[str]]]:
        if not path.endswith(".jsonl"):
            yield data, []
            return
        for line in data.split("\n"):
            if line.strip():
                obj = json.loads(line)
                msgs = obj.get("messages")
                if isinstance(msgs, list) and msgs:
                    turns = [str(m.get("content") or "") for m in msgs if isinstance(m, dict)]
                    yield " ".join(turns), turns
                else:
                    yield str(obj.get("text") or obj.get("prompt") or obj.get("content") or ""), []

    def hit(self, text: str, turns: list[str]) -> bool:
        n = normalize(text)
        return (
            n in self.exact
            or any(normalize(t) in self.exact for t in turns if len(normalize(t)) >= 200)
            or not self.g13.isdisjoint(grams(text, 13))
            or not self.g12.isdisjoint(grams(n, 12))
            or any(n[i : i + 64] in self.anchors for i in range(len(n) - 63))
            or any(index.check_overlap(text)[0] is not None for index in self.indices)
        )


def selection_config(src: dict) -> dict:
    kind, subset = src["kind"], src["subset"]
    if src["domain"] == "chat":
        return src
    limits = {
        "code": 1500,
        "book": 6000,
        "gov": 4000,
        "arxiv": 6000,
        "pep": 4000,
        "web_ml": 3000,
        "prose_en": 4000 if subset == "fineweb_edu" else 3000,
    }
    lang = subset.split("_", 1)[-1] if kind in ("code", "web_ml") else None
    windows = {
        "book": (Fraction(3, 10), Fraction(13, 20)),
        "arxiv": (Fraction(1, 10),),
        "gov": tuple(Fraction(i, 5) for i in range(1, 5)),
    }
    collection = {"uscode": "USCODE", "cfr": "CFR", "federal_register": "FR"}.get(subset)
    return dict(
        src,
        lang=lang,
        collection=collection,
        windows=(0,) if collection == "FR" else windows.get(kind, (0,)),
        min_chars=1500 if lang in ("ja", "zh", "ko") else 2500 if lang == "ar" else limits[kind],
        max_chars=4800 if lang in ("ja", "zh", "ko") else 9600,
    )


def candidates(src: dict, train: set[int]) -> Iterator[tuple[int, Any, str]]:
    kind = src["kind"]
    seen: set[str] = set()
    records = d.records(src, d.source_url(src))
    if src["format"] == "parquet_text":
        urls = d.records(dict(src, column="url"), d.source_url(src))
        for i, (text, url) in enumerate(itertools.islice(itertools.zip_longest(records, urls), 20000)):
            if text is None or url is None:
                raise RuntimeError("Parquet column misalignment")
            if not web.web_guard(url, d.canon(text)[: src["max_chars"] + 200], src["lang"]):
                continue
            if kind == "web_ml":
                row = rules.f_web_ml(src, dict(text=text, url=url), i, seen)
            else:
                row = rules.f_prose_en(src, text, i)
                host = web.host_of(url)
                if not row or host in seen:
                    continue
                seen.add(host)
            if row:
                yield i, text, row["text"]
        return
    for i, raw in enumerate(records):
        if not raw:
            continue
        obj = json.loads(raw) if isinstance(raw, bytes) else raw
        if kind == "code":
            row = rules.f_code(src, obj, i, seen)
            if row:
                yield i, obj, row["text"]
        else:
            md = obj.get("metadata") or {}
            if md.get("license") not in (d.ARXIV if kind == "arxiv" else ("Public Domain",)):
                continue
            if kind == "gov" and obj.get("collection") != src["collection"]:
                continue
            full = d.canon(str(obj.get("text") or ""))
            if kind == "book":
                ident = str(obj.get("id"))
                if (
                    md.get("language") != "en"
                    or not re.fullmatch("[0-9]+", ident)
                    or int(ident) not in train
                    or len(full) < 60000
                ):
                    continue
            windows = src["windows"]
            for frac in windows if kind == "book" or len(full) >= 200000 else windows[:1]:
                text = rules.window(full, frac, src["max_chars"])
                if len(text) < src["min_chars"]:
                    continue
                if kind == "book" and not rules.narrative_ok(text):
                    continue
                if kind == "gov" and not rules.gov_ok(text):
                    continue
                if kind in ("pep", "arxiv") and not rules.prose_en_ok_science(text):
                    continue
                yield i, obj, text


def chat_payload(row: dict) -> tuple[str, list[str]]:
    parts, turns = [], []
    for msg in row["messages"]:
        if msg["content"]:
            parts.append(msg["content"])
            turns.append(msg["content"])
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            parts.append(fn["name"] + " " + json.dumps(fn["arguments"], sort_keys=True, ensure_ascii=False))
    return "\n".join(parts), turns


def build(scrub: Scrub, train: set[int], output: pathlib.Path) -> None:
    pins = d.load_pins()
    expected = {"fineweb_edu": "sample/10BT/002_00000.parquet", "gutenberg_pd": "project_gutenberg-dolma-0003.json.gz"}
    seen = set()
    subsets = []
    for src in pins["sources"]:
        if src["subset"] in expected and src["source_file"] != expected[src["subset"]]:
            raise ValueError("Unexpected source shard")
        if src["domain"] == "chat":
            rows = d.replay_subset(src)
            for raw in rows:
                text, turns = chat_payload(json.loads(raw))
                key = sha(normalize(text).encode())
                if key in seen or scrub.hit(text, turns):
                    raise RuntimeError(f"{src['subset']}: duplicate or evaluation overlap in pinned chat")
                seen.add(key)
            subsets.append(rows)
            continue
        src["picks"] = []
        rows = []
        for idx, rec, text in candidates(selection_config(src), train):
            full = rec if isinstance(rec, str) else rec["new_contents" if src["kind"] == "code" else "text"]
            start = d.canon(full).index(text)
            pick = [idx, start, start + len(text)]
            row = d.build_row(src, rec, pick, len(rows))
            key = sha(normalize(text).encode())
            if key in seen or scrub.hit(text, []):
                continue
            seen.add(key)
            rows.append(d.serialize(row).encode())
            src["picks"].append(pick)
            if len(rows) == src["docs"]:
                break
        if len(rows) != src["docs"]:
            raise RuntimeError(f"{src['subset']}: insufficient eligible rows in pinned prefix")
        if src["format"] == "parquet_text":
            src["rows"] = src["picks"][-1][0] + 1
        src["sha256"] = sha(b"".join(rows))
        subsets.append(rows)
    data = d.interleave(subsets)
    pins.update(sha256_jsonl=sha(data), bytes_jsonl=len(data))
    pins["eval_audit"].update(eval_sets=scrub.sets, hits=0, audit_scope="messages_and_call_arguments")
    output.mkdir(parents=True, exist_ok=True)
    (output / "diverse_v1.jsonl").write_bytes(data)
    (output / "diverse_v1_pins.json").write_text(d.serialize(pins), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-scrub", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--pg19-train-files", type=pathlib.Path, required=True)
    parser.add_argument("-o", "--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    ids = set(map(int, re.findall(r"^train/(\d+)\.txt$", args.pg19_train_files.read_text(), re.M)))
    if len(ids) != 28602:
        parser.error("Expected the complete PG-19 training listing")
    build(Scrub(args.eval_scrub), ids, args.output)


if __name__ == "__main__":
    main()
