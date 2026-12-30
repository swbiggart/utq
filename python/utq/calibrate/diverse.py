# SPDX-License-Identifier: Apache-2.0
"""Replay the frozen diverse_v1 selections without running selection heuristics."""

from __future__ import annotations

import gzip
import hashlib
import io
import itertools
import json
import pathlib
import re
import urllib.request
import zlib
from fractions import Fraction
from importlib import resources
from typing import Any, Iterator

from .. import __version__
from .._core.env import env_cache_dir
from .._core.paths import atomic_write_binary_stream, write_json_atomic
from . import _parquet as pq
from .presets import MIX_EXCLUDED_EVAL_FAMILIES

HF = "https://huggingface.co/datasets"
UA = {"User-Agent": f"utq-calibrate/{__version__}"}
_DROP = dict.fromkeys([i for i in range(32) if i not in (9, 10)] + [127, 0xFEFF, *range(0xD800, 0xE000)])
SPDX = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "isc": "ISC",
    "cc0-1.0": "CC0-1.0",
}
ARXIV = {
    "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
    "Creative Commons Zero - Public Domain - https://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
}


_RUN = re.compile(r"([-=_*#~+.])\1{16,}", re.ASCII)  # rule lines and dot leaders: keep at most 16 repeats


def canon(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_DROP)
    text = _RUN.sub(lambda m: m.group(1) * 16, text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(" \t\n")


def load_pins() -> dict[str, Any]:
    return json.loads(resources.files(__package__).joinpath("diverse_v1_pins.json").read_bytes())


def source_url(src: dict[str, Any]) -> str:
    return f"{HF}/{src['dataset_id']}/resolve/{src['revision']}/{src['source_file']}"


def range_prefix(url: str, nbytes: int, expect_total: int) -> bytes:
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        expected = f"bytes 0-{nbytes - 1}/{expect_total}"
        if resp.status != 206 or resp.headers.get("Content-Range", "").strip() != expected:
            raise RuntimeError(f"Expected HTTP 206 with Content-Range {expected} for {url}")
        data = resp.read(nbytes + 1)
    if len(data) != nbytes:
        raise RuntimeError(f"Unexpected prefix length for {url}")
    return data


def _json_array(raw: bytes) -> Iterator[dict]:
    """Decode a large array incrementally to bound Unicode and object allocations."""
    decoder = json.JSONDecoder()
    stream = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
    buf = stream.read(1 << 20).lstrip()
    if not buf.startswith("["):
        raise ValueError("Expected JSON array")
    pos = 1
    while True:
        while pos < len(buf) and buf[pos] in " \r\n\t,":
            pos += 1
        if pos < len(buf) and buf[pos] == "]":
            return
        try:
            row, pos = decoder.raw_decode(buf, pos)
        except json.JSONDecodeError:
            more = stream.read(1 << 20)
            if not more or len(buf) - pos > 1 << 22:
                raise
            buf, pos = buf[pos:] + more, 0
        else:
            yield row


def records(src: dict[str, Any], url: str) -> Iterator[Any]:
    fmt = src["format"]
    if fmt == "parquet_text":
        if pq._probe_parquet_size(url) != src["source_size"]:
            raise RuntimeError(f"Parquet source size mismatch for {url}")
        yield from pq._iter_parquet_text_column(url, column=src["column"], file_size=src["source_size"])
        return
    raw = range_prefix(url, src["fetch_bytes"], src["source_size"])
    if fmt == "parquet_tools":
        # The columns are flat JSON strings. Fetch this small shard once rather
        # than requesting four separate chunks for every row group.
        columns = ("query", "tools", "answers", "origin")
        streams = [pq._iter_parquet_text_column(raw, col, file_size=len(raw), reject_nulls=True) for col in columns]
        for values in itertools.zip_longest(*streams):
            if None in values:
                raise ValueError("APIGen column length mismatch")
            yield dict(zip(columns, values))
    elif fmt == "jsonl_gz" and len(raw) == src["source_size"]:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            yield from stream
    elif fmt == "jsonl_gz":
        out, rest = bytearray(), raw
        while rest:  # concatenated gzip members are legal
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out.extend(d.decompress(rest))
            rest = d.unused_data if d.eof else b""
        yield from bytes(out).split(b"\n")
    elif fmt == "jsonl":
        yield from raw.split(b"\n")
    elif fmt == "json_array":
        yield from _json_array(raw)
    else:
        raise ValueError(f"Unknown source format {fmt}")


def oasst_messages(tree: dict[str, Any]) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    node: Any = tree.get("prompt") or {}
    if tree.get("tree_state") != "ready_for_export" or node.get("deleted") or node.get("lang") != "en":
        raise ValueError("Expected an eligible English OASST2 tree")
    while isinstance(node, dict):
        txt = canon(str(node.get("text") or ""))
        role = {"prompter": "user", "assistant": "assistant"}.get(str(node.get("role") or ""), "")
        if not txt or not role:
            break
        msgs.append({"role": role, "content": txt})
        reps = [
            r
            for r in (node.get("replies") or [])
            if isinstance(r, dict)
            and not r.get("deleted")
            and str(r.get("lang") or "") == "en"
            and str(r.get("text") or "").strip(" \t\n")
        ]
        if not reps:
            break
        reps.sort(
            key=lambda r: (
                0 if isinstance(r.get("rank"), int) else 1,
                r["rank"] if isinstance(r.get("rank"), int) else 0,
                str(r.get("message_id") or ""),
            )
        )
        node = reps[0]
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 4 or [m["role"] for m in msgs] != ["user", "assistant"] * (len(msgs) // 2):
        raise ValueError("Expected alternating multi-turn OASST2 messages")
    _check_chat(msgs, [])
    return msgs


_TURN = re.compile(r"(?:^|\n)(USER|ASSISTANT|FUNCTION RESPONSE): ", re.ASCII)
_CALL = re.compile(r"<functioncall>\s*(\{.*\})", re.DOTALL)
_ARGS = re.compile(r'^\{"name":\s*("(?:[^"\\]|\\.)*"),\s*"arguments":\s*\'(.*)\'\}$', re.DOTALL)


def _function(spec: dict) -> dict:
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not spec["name"].strip():
        raise ValueError("Missing function name")
    return {"type": "function", "function": spec}


def _tool_call(call: dict) -> dict:
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
        raise ValueError("Expected a function call with object arguments")
    return _function({"name": call.get("name"), "arguments": call["arguments"]})


def _glaive_tools(system: str) -> list[dict]:
    tools = []
    decoder = json.JSONDecoder()
    pos = 0
    while (start := system.find("{", pos)) != -1:
        try:
            obj, pos = decoder.raw_decode(system, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
            tools.append(_function(obj))
    if not tools:
        raise ValueError("Missing Glaive tool definitions")
    return tools


def glaive_messages(obj: dict) -> tuple[list[dict], list[dict]]:
    """Extract definitions from the source preamble, leaving system framing to the tokenizer."""
    tools = _glaive_tools(canon(obj["system"]))
    parts = _TURN.split(obj["chat"].replace("<|endoftext|>", ""))
    msgs = []
    for tag, raw in zip(parts[1::2], parts[2::2]):
        body = canon(raw)
        if not body:
            raise ValueError("Empty Glaive turn")
        if tag == "USER":
            msgs.append({"role": "user", "content": body})
        elif tag == "FUNCTION RESPONSE":
            msgs.append({"role": "tool", "content": json.dumps(json.loads(body), ensure_ascii=False)})
        elif match := _CALL.fullmatch(body):
            payload = match[1]
            # Some source arguments are single-quoted JSON strings.
            if args := _ARGS.fullmatch(payload):
                call = {"name": json.loads(args[1]), "arguments": json.loads(args[2])}
            else:
                call = json.loads(payload)
                if not isinstance(call, dict):
                    raise ValueError("Invalid Glaive call")
                if isinstance(call.setdefault("arguments", {}), str):
                    call["arguments"] = json.loads(call["arguments"])
            msgs.append({"role": "assistant", "content": "", "tool_calls": [_tool_call(call)]})
        else:
            msgs.append({"role": "assistant", "content": body})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if (parts[0].strip() or len(msgs) < 5 or msgs[0]["role"] != "user"
            or sum("tool_calls" in m for m in msgs) < 2):
        raise ValueError("Expected a multi-call Glaive conversation")
    _check_chat(msgs, tools)
    return msgs, tools


def _check_chat(msgs: list, tools: list) -> None:
    payload = json.dumps([msgs, tools], ensure_ascii=False)
    if any(s in payload for s in ("<functioncall>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "\ufffd")):
        raise ValueError("Unexpected control token in chat record")


def apigen_messages(obj: dict) -> tuple[list[dict], list[dict]]:
    query = canon(obj["query"])
    definitions, answers = (json.loads(obj[key]) for key in ("tools", "answers"))
    if not query or not all(isinstance(items, list) and items for items in (definitions, answers)):
        raise ValueError("Invalid APIGen record")
    tools = [_function(t) for t in definitions]
    msgs = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": "", "tool_calls": [_tool_call(a) for a in answers]},
    ]
    _check_chat(msgs, tools)
    return msgs, tools


def build_row(src: dict[str, Any], rec: Any, pick: list[int], j: int) -> dict[str, Any]:
    kind = src["kind"]
    row: dict[str, Any] = {
        "id": f"diverse_v1/{src['subset']}/{j:04d}",
        "domain": src["domain"],
        "subset": src["subset"],
    }
    source: dict[str, Any] = {"dataset_id": src["dataset_id"], "revision": src["revision"], "file": src["source_file"]}
    if src["format"] == "parquet_text":
        row["text"] = canon(str(rec))[pick[1] : pick[2]]
        row["license"] = src["license"]
        source.update(ref=f"row:{pick[0]}", span=pick[1:3])
    else:
        obj = rec if isinstance(rec, dict) else json.loads(rec.decode("utf-8"))
        if kind == "oasst2":
            row["messages"] = oasst_messages(obj)
            row["license"] = src["license"]
            source["ref"] = f"tree:{obj['message_tree_id']}"
        elif kind == "glaive":
            row["messages"], row["tools"] = glaive_messages(obj)
            row["license"] = src["license"]
            source["ref"] = f"index:{pick[0]}"
        elif kind == "apigen":
            row["messages"], row["tools"] = apigen_messages(obj)
            row["license"] = src["license"]
            source.update(ref=f"row:{pick[0]}", origin=obj["origin"])
        elif kind == "code":
            row["text"] = canon(str(obj["new_contents"]))[pick[1] : pick[2]]
            row["license"] = SPDX[str(obj["license"])]  # KeyError if a pin ever points at a non-permissive row
            source.update(
                ref=f"commit:{obj.get('commit')}:{obj.get('new_file')}",
                span=pick[1:3],
                repo=min(r for r in str(obj["repos"]).split(",") if r),
            )
        else:
            md = obj.get("metadata") or {}
            row["text"] = canon(str(obj["text"]))[pick[1] : pick[2]]
            row["license"] = (
                ARXIV[str(md["license"])] if kind == "arxiv" else {"Public Domain": "Public-Domain"}[str(md["license"])]
            )
            source.update(ref=f"id:{obj.get('id')}", span=pick[1:3])
            if md.get("url"):
                source["url"] = str(md["url"])
            if kind == "arxiv" and md.get("authors"):
                source["authors"] = str(md["authors"])[:300]
    row["source"] = source
    return row


def serialize(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def interleave(subsets: list[list[bytes]]) -> bytes:
    # Midpoints keep prefixes proportional. Source order breaks ties.
    tagged = [
        (Fraction(2 * j + 1, 2 * len(rows)), i, row) for i, rows in enumerate(subsets) for j, row in enumerate(rows)
    ]
    return b"".join(row for _, _, row in sorted(tagged))


def _verify(data: bytes, pins: dict[str, Any], path: pathlib.Path | None = None) -> None:
    if (
        len(data) != pins["bytes_jsonl"]
        or data.count(b"\n") != pins["docs"]
        or hashlib.sha256(data).hexdigest() != pins["sha256_jsonl"]
    ):
        target = f" ({path})" if path is not None else ""
        raise RuntimeError(f"diverse_v1 corpus digest or length mismatch{target}")


def replay_subset(src: dict[str, Any]) -> list[bytes]:
    want: dict[int, list[tuple[int, list[int]]]] = {}
    for j, pick in enumerate(src["picks"]):
        want.setdefault(pick[0], []).append((j, pick))
    rows = [b""] * src["docs"]
    for ordinal, rec in enumerate(records(src, source_url(src))):
        for j, pick in want.pop(ordinal, ()):
            rows[j] = serialize(build_row(src, rec, pick, j)).encode("utf-8")
        if not want:
            break
    if want or not all(rows) or hashlib.sha256(b"".join(rows)).hexdigest() != src["sha256"]:
        raise RuntimeError(f"{src['subset']}: missing rows or subset digest mismatch")
    return rows


def replay(pins: dict[str, Any]) -> bytes:
    subsets = [replay_subset(src) for src in pins["sources"]]
    data = interleave(subsets)
    _verify(data, pins)
    return data


def _lookup_mirror(pins: dict[str, Any]) -> bytes | None:
    """Return uncompressed bytes only when an immutable mirror is configured."""
    return None


def materialize_diverse_preset(
    *,
    max_docs: int = 2048,
    cache_dir: pathlib.Path | None = None,
) -> tuple[list[pathlib.Path], pathlib.Path]:
    pins = load_pins()
    if not 1 <= max_docs <= pins["docs"]:
        raise ValueError(f"--dataset diverse requires --max-docs between 1 and {pins['docs']}")
    root = pathlib.Path(cache_dir) if cache_dir is not None else env_cache_dir() / "calibration" / "diverse_v1"
    root = root / pins["sha256_jsonl"][:16]
    root.mkdir(parents=True, exist_ok=True)
    path = root / "diverse_v1.jsonl"
    if path.is_file():
        data = path.read_bytes()
        _verify(data, pins, path=path)
    else:
        data = _lookup_mirror(pins)
        if data is None:
            data = replay(pins)
        _verify(data, pins)
        atomic_write_binary_stream(path, "diverse", lambda fh: fh.write(data))
    if max_docs < pins["docs"]:
        path = root / f"diverse_v1_first{max_docs}.jsonl"
        data = b"".join(data.splitlines(keepends=True)[:max_docs])
        if not path.is_file() or path.read_bytes() != data:
            atomic_write_binary_stream(path, "diverse", lambda fh: fh.write(data))
    manifest = path.with_suffix(".manifest.json")
    entry = {"file": path.name, "docs": max_docs, "sha256": hashlib.sha256(data).hexdigest()}
    write_json_atomic(
        manifest,
        {
            **pins,
            "schema": "utq.calibration_corpus.v1",
            "zero_eval_overlap": None,
            "excluded_eval_families": list(MIX_EXCLUDED_EVAL_FAMILIES),
            "corpora": [entry],
        },
    )
    return [path], manifest
