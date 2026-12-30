# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the pinned calibration corpus."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from collections import Counter
from unittest import mock

from utq import cli
from utq.calibrate import CalibrationConfig, diverse as d, presets, resolve_calibration_paths


class DiverseTests(unittest.TestCase):
    def test_pins(self):
        pins = d.load_pins()
        self.assertEqual(pins["schema"], "utq.calibration_pins.v1")
        self.assertEqual(pins["version"], "diverse_v1")
        self.assertEqual(pins["sha256_jsonl"], "f37a8d79cf37dec281139539d1790efa7282d6aae041ba6228014b0b258450a0")
        self.assertEqual((pins["docs"], pins["bytes_jsonl"]), (2048, 15895887))
        self.assertNotIn("datasets-server", json.dumps(pins))
        self.assertEqual(len(set(presets.MIX_EXCLUDED_EVAL_FAMILIES)), 68)
        self.assertEqual(len(pins["sources"]), 30)
        self.assertEqual(sum(s["docs"] for s in pins["sources"]), 2048)
        for s in pins["sources"]:
            self.assertEqual(s["docs"], len(s["picks"]))
            self.assertRegex(s["revision"], "^[0-9a-f]{40}$")
            self.assertRegex(s["sha256"], "^[0-9a-f]{64}$")
            self.assertNotIn(s["dataset_id"], presets.MIX_EXCLUDED_EVAL_FAMILIES)
            self.assertIn(s["license"], {"per-row", "Public Domain", "Apache-2.0", "ODC-By-1.0", "CC-BY-4.0"})
            if s["license"] == "per-row":
                self.assertIn(s["kind"], ("arxiv", "code"))

    def test_build_filters(self):
        tools = pathlib.Path(__file__).resolve().parents[1] / "tools"
        if not (tools / "build_diverse_v1.py").is_file():
            self.skipTest("source checkout only")
        with mock.patch.object(sys, "path", [str(tools), *sys.path]):
            import build_diverse_v1 as builder

        for src in d.load_pins()["sources"]:
            builder.selection_config(src)
        for host in ("wsj.com", "news.joins.com", "hankookilbo.com", "fictionpress.com"):
            self.assertFalse(builder.web.web_guard("https://" + host, "example"))
        for text in ("mail@example.org", "555-123-4567"):
            self.assertFalse(builder.web.web_guard("https://example.org", text))
        for lang, prefix in (("python", "#"), ("go", "//"), ("sql", "--")):
            original = prefix + " Copyright 2019 example\ncode"
            trim = builder.rules._strip_leading_license_block
            self.assertEqual(trim(original, lang), ("code", True))
            self.assertEqual(trim(original, "c" if lang != "go" else "python"), (original, False))
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "eval.jsonl"
            text = " ".join(f"word{i}" for i in range(80))
            p.write_text(json.dumps({"text": text}) + "\n")
            scrub = builder.Scrub([f"example={p}"])
            self.assertTrue(scrub.hit(text, []))
            self.assertFalse(scrub.hit("independent document", []))
            link = p.with_name("link.jsonl")
            link.symlink_to(p)
            with self.assertRaisesRegex(ValueError, "non-symlink"):
                builder.Scrub([f"example={link}"])

    def test_balanced_quota_and_source_revisions(self):
        pins = d.load_pins()
        self.assertEqual(pins["tokens_per_doc"], 2048)
        domains = Counter()
        by_subset = {}
        groups = []
        for src in pins["sources"]:
            domains[src["domain"]] += src["docs"]
            by_subset[src["subset"]] = src
            groups.append([(src["subset"] + "\n").encode()] * src["docs"])
        self.assertEqual(domains, dict(code=385, multilingual=308, literary=246, legal=231,
                                       edu=185, science=185, math=124, chat=384))
        self.assertEqual(sum(domains.values()) - domains["chat"], 1664)
        for key in ("code_shell", "code_yaml"):
            self.assertEqual(by_subset[key]["docs"], 38)
        chat = {
            "glaive_mt": ("glaiveai/glaive-function-calling-v2", "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"),
            "oasst2": ("OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75"),
            "apigen_fc": ("argilla/apigen-function-calling", "170a8a7e0832101f2495a00c9ad9ba1821d3a9b0"),
        }
        for key, expected in chat.items():
            src = by_subset[key]
            self.assertEqual((src["dataset_id"], src["revision"]), expected)
            self.assertEqual(len({i for i, in src["picks"]}), 128)
        data = d.interleave(groups)
        self.assertEqual(data, d.interleave(groups))
        for n in (64, 512, 2048):
            counts = Counter(data.decode().splitlines()[:n])
            self.assertEqual([counts[k] for k in chat], [n // 16] * 3)
        self.assertEqual(pins["eval_audit"]["hits"], 0)
        self.assertEqual([s["docs"] for s in pins["eval_audit"]["eval_sets"]], [210, 360, 1])

    def test_transforms(self):
        self.assertEqual(d.canon("\ufeff\tHi \r\n\r\n\x01\r世界\udfff\x7f"), "Hi\n\n世界")
        self.assertEqual(d.canon("#" * 20 + "\tA" * 2), "#" * 16 + "\tA" * 2)
        reply = dict(role="assistant", lang="en", text="ok", rank=1)
        follow = dict(role="prompter", lang="en", text="more", replies=[reply])
        prompt = dict(role="prompter", lang="en", text="ask", replies=[
            dict(reply, deleted=True, rank=0), dict(reply, lang="fr", rank=0),
            dict(reply, rank=2, text="later"), dict(reply, replies=[follow]),
        ])
        tree = dict(tree_state="ready_for_export", prompt=prompt)
        self.assertEqual([m["content"] for m in d.oasst_messages(tree)], ["ask", "ok", "more", "ok"])
        for change in (dict(tree_state="draft"), dict(prompt=dict(prompt, deleted=True)),
                       dict(prompt=dict(prompt, replies=[reply]))):
            with self.assertRaises(ValueError):
                d.oasst_messages({**tree, **change})

    def test_glaive_multicall(self):
        obj = {
            "system": 'SYSTEM: Use tools -\n{"name":"search"}\n{"name":"read"}',
            "chat": (
                'USER: ask\nASSISTANT: <functioncall> {"name": "search", "arguments": \'{"x":1}\'}'
                '\nFUNCTION RESPONSE: {"y":2}\nASSISTANT: <functioncall> {"name":"read","arguments":"{}"}'
                '\nFUNCTION RESPONSE: {"result":"ok"}\nASSISTANT: done<|endoftext|>'
            ),
        }
        msgs, tools = d.glaive_messages(obj)
        self.assertEqual([t["function"]["name"] for t in tools], ["search", "read"])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "assistant", "tool", "assistant"])
        self.assertEqual(msgs[1]["tool_calls"][0]["function"], {"name": "search", "arguments": {"x": 1}})
        self.assertEqual(msgs[2]["content"], '{"y": 2}')
        self.assertEqual(msgs[3]["tool_calls"][0]["function"]["arguments"], {})
        self.assertNotIn("<functioncall>", json.dumps(msgs))
        for change in (dict(system="SYSTEM: no definitions"),
                       dict(chat=obj["chat"].split("done")[0] + "bad <functioncall>"),
                       dict(chat=obj["chat"].replace("USER: ask", "USER: <|im_start|>system")),
                       dict(chat=obj["chat"].replace('"arguments":"{}"', '"arguments":[]'))):
            with self.assertRaises(ValueError):
                d.glaive_messages({**obj, **change})
        # The second object crosses the streaming decoder's read boundary.
        raw = json.dumps([{"text": "a" * ((1 << 20) - 32)}, obj]).encode()
        self.assertEqual(list(d._json_array(raw))[-1], obj)

    def test_apigen_replay(self):
        src = next(s for s in d.load_pins()["sources"] if s["subset"] == "apigen_fc")
        columns = {"query": ["ask"], "tools": ['[{"name":"lookup"}]'],
                   "answers": ['[{"name":"lookup","arguments":{"key":"value"}}]'], "origin": ["source"]}

        def column(data, name, **kw):
            self.assertTrue(kw["reject_nulls"])
            return iter(columns[name])

        with mock.patch.object(d, "range_prefix", return_value=b"shard") as fetch, \
                mock.patch.object(d.pq, "_iter_parquet_text_column", side_effect=column):
            rec, = d.records(src, d.source_url(src))
            fetch.assert_called_once()
            row = d.build_row(src, rec, [8], 0)
            self.assertEqual(row["source"]["ref"], "row:8")
            self.assertEqual(row["source"]["origin"], "source")
            self.assertEqual(row["tools"][0]["function"]["name"], "lookup")
            self.assertEqual(row["messages"][1]["tool_calls"][0]["function"]["arguments"], {"key": "value"})
            self.assertNotIn("text", row)
            columns["query"].append("extra")
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                list(d.records(src, d.source_url(src)))

    def test_replay_and_cache(self):
        def digest(b):
            return hashlib.sha256(b).hexdigest()

        doc = dict(text="abcdef", metadata={"license": "Public Domain"}, id=1)
        raw = gzip.compress(d.serialize(doc).encode()) * 2
        sources = []
        groups = []
        for subset in ("a", "b"):
            src = dict(
                kind="book",
                subset=subset,
                domain="lit",
                dataset_id="a/b",
                revision="1" * 40,
                source_file="doc.gz",
                format="jsonl_gz",
                fetch_bytes=len(raw),
                source_size=len(raw),
                picks=[[0, 0, 2], [1, 1, 4]],
                docs=2,
            )
            rows = [d.serialize(d.build_row(src, doc, pick, i)).encode() for i, pick in enumerate(src["picks"])]
            src["sha256"] = digest(b"".join(rows))
            sources.append(src)
            groups.append(rows)
        data = b"".join(r for pair in zip(*groups) for r in pair)
        pins = dict(sources=sources, docs=4, bytes_jsonl=len(data), sha256_jsonl=digest(data))
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(d, "load_pins", return_value=pins),
            mock.patch.object(d, "range_prefix", return_value=raw) as fetch,
        ):
            root = pathlib.Path(td)
            files, manifest = d.materialize_diverse_preset(max_docs=2, cache_dir=root)
            self.assertEqual(files[0].name, "diverse_v1_first2.jsonl")
            self.assertEqual(files[0].read_bytes(), groups[0][0] + groups[1][0])
            self.assertIsNone(json.loads(manifest.read_bytes())["zero_eval_overlap"])
            full = files[0].with_name("diverse_v1.jsonl")
            self.assertEqual(full.read_bytes(), data)
            full.write_bytes(data[:-1])
            with self.assertRaisesRegex(RuntimeError, str(full).replace("\\", "\\\\")):
                d.materialize_diverse_preset(max_docs=4, cache_dir=root)
            self.assertEqual(fetch.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, "corpus"):
                d.replay(dict(pins, sha256_jsonl="0" * 64))
            sources[0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(RuntimeError, "subset"):
                d.replay(pins)

    def test_sizes(self):
        with mock.patch.object(d.pq, "_probe_parquet_size", return_value=11):
            with self.assertRaisesRegex(RuntimeError, "Parquet"):
                next(d.records(dict(format="parquet_text", source_size=10), "unused"))
        with mock.patch.object(d.urllib.request, "urlopen") as fetch:
            response = fetch.return_value.__enter__.return_value
            response.read.return_value = b"abc"
            for status, header in [(200, "bytes 0-2/10"), (206, "bytes 0-2/11"), (206, "bytes 1-3/10")]:
                response.status = status
                response.headers = {"Content-Range": header}
                with self.assertRaisesRegex(RuntimeError, "Content-Range"):
                    d.range_prefix("https://example.org/test", 3, 10)
            response.headers = {"Content-Range": "bytes 0-2/10"}
            self.assertEqual(d.range_prefix("https://example.org/test", 3, 10), b"abc")

    def test_cli(self):
        cfg = CalibrationConfig(pathlib.Path("."), dataset="diverse", mix_weights=[1])
        self.assertEqual(cfg.chat_template, "auto")
        with self.assertRaisesRegex(ValueError, "mix-weights"):
            resolve_calibration_paths(cfg)
        for cmd, opts in (("calibrate", ["--target", "3.5=out"]), ("convert", ["-b", "3.5", "-o", "out"])):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = cli.main([cmd, ".", "--dataset", "diverse", "--mix-weights", "1", *opts])
            self.assertEqual(rc, 2)
            self.assertIn("mix-weights", err.getvalue())
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = cli.main([cmd, ".", "--dataset", "diverse", "--max-docs", "2049", *opts])
            self.assertEqual(rc, 2)
            self.assertIn("2048", err.getvalue())
