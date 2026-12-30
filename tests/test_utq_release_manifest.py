# SPDX-License-Identifier: Apache-2.0
"""Offline release manifest, integrity and command rendering tests."""
from __future__ import annotations

import copy
import hashlib
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import utq
from test_utq_packaging import _build_synthetic_complete_dir
from utq.cli import build_parser
from utq.release import CAPABILITIES, generate_manifest, load_manifest, render_commands, validate_manifest

TAGS = ["cuda_tp", "mlx_standalone", "split_moe_remote", "contiguous_layer_partition", "metal_standalone"]


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = _build_synthetic_complete_dir(self.root)
        self.manifest = generate_manifest(self.model, "example/Demo-UTQ", TAGS)

    def test_round_trip_and_schema(self):
        schema = json.loads((Path(utq.get_spec_dir()) / "utq.release.v1.schema.json").read_text())
        self.assertEqual(schema["properties"]["schema_version"]["const"], "utq.release.v1")
        self.assertEqual(set(schema["required"]), set(self.manifest))
        self.assertEqual(set(schema["properties"]["capabilities"]["items"]["enum"]), set(TAGS))
        self.assertEqual(CAPABILITIES, set(TAGS))
        path = self.root / "release.json"
        path.write_text(json.dumps(self.manifest))
        self.assertEqual(load_manifest(path), self.manifest)
        self.assertEqual(self.manifest, generate_manifest(self.model, "example/Demo-UTQ", TAGS[::-1]))
        path.write_text('{"model_id":"ignored",' + json.dumps(self.manifest)[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            load_manifest(path)

    def test_invalid_filename_precedes_verification_and_hashing(self):
        config = self.model / "utq_config.json"
        cfg = json.loads(config.read_text())
        for name in ("bad name.safetensors", "utq_config.json", "../bad.safetensors"):
            bad = dict(cfg, shard_sha256={**cfg["shard_sha256"], name: "0" * 64})
            config.write_text(json.dumps(bad))
            with self.subTest(name=name), patch("utq.release.verify_utq_dir") as verify, \
                    patch("utq.release.sha256_file_cached") as digest:
                with self.assertRaisesRegex(ValueError, "Invalid release filename"):
                    generate_manifest(self.model, "example/Demo-UTQ", TAGS)
                verify.assert_not_called()
                digest.assert_not_called()

    def test_strict_integer_and_nesting(self):
        path = self.root / "release.json"
        item = self.manifest["files"]["utq_config.json"]
        item["bytes"] = float(item["bytes"])
        path.write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "Invalid byte count"):
            load_manifest(path)
        for target in (path, self.model / "utq_config.json"):
            target.write_text("[" * 10000 + "]" * 10000)
            with self.assertRaisesRegex(ValueError, "nesting too deep"):
                if target == path:
                    load_manifest(path)
                else:
                    generate_manifest(self.model, "example/Demo-UTQ", TAGS)

    def test_integrity_and_footprint(self):
        shard_names = {p.name for p in self.model.glob("*.safetensors")}
        files = self.manifest["files"]
        self.assertEqual(set(files), shard_names | {"utq_config.json", "model.safetensors.index.json"})
        for name, info in files.items():
            data = (self.model / name).read_bytes()
            self.assertEqual(info, dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.assertEqual(self.manifest["footprint"], {
            "total_bytes": sum(v["bytes"] for v in files.values()),
            "weight_files_bytes": sum(files[name]["bytes"] for name in shard_names),
        })
        path = self.model / sorted(shard_names)[0]
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            generate_manifest(self.model, "example/Demo-UTQ", TAGS)

    def test_closed_objects(self):
        for keys in [(), ("footprint",), ("files", "utq_config.json")]:
            obj = self.manifest
            for key in keys:
                obj = obj[key]
            for field in [*obj, "command"]:
                m = copy.deepcopy(self.manifest)
                part = m
                for key in keys:
                    part = part[key]
                if field == "command":
                    part[field] = "run"
                else:
                    del part[field]
                with self.subTest(keys=keys, field=field), self.assertRaises(ValueError):
                    validate_manifest(m)

    def test_invalid_fields(self):
        for key, values in {
            "schema_version": [None, "utq.v1", "utq.release.v2", 1],
            "model_id": [None, "", "/tmp", "../demo", "--help", "-bad/demo", "a/b/c", "a/b\n", "a/b;echo", "a/$(id)"],
            "packaging_mode": [None, "unknown", False],
            "capabilities": ["cuda_tp", [], None, [0], [{}], ["unknown"], [*TAGS, "unknown"], TAGS * 2],
            "files": [None, [], {}, {"utq_config.json": {}}],
            "footprint": [None, [], {}, 3],
        }.items():
            for val in values:
                with self.subTest(key=key, value=val), self.assertRaises(ValueError):
                    render_commands({**self.manifest, key: val})
        for bad in (None, [], "text", 0):
            with self.assertRaises(ValueError):
                validate_manifest(bad)

    def test_invalid_digests_sizes_and_paths(self):
        for key, values in {
            "sha256": [None, "0" * 63, "0" * 65, "A" * 64, "g" * 64, 1, []],
            "bytes": [None, 0, -1, 1.5, True, "12"],
        }.items():
            for val in values:
                m = copy.deepcopy(self.manifest)
                m["files"]["utq_config.json"][key] = val
                with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                    validate_manifest(m)
        for key, total in self.manifest["footprint"].items():
            for val in (total + 1, float(total), None, False):
                m = copy.deepcopy(self.manifest)
                m["footprint"][key] = val
                with self.assertRaises(ValueError):
                    validate_manifest(m)
        for name in ("../x.safetensors", "a/../b.safetensors", "/x.safetensors", "x.txt", "x.safetensors\n", 5):
            m = copy.deepcopy(self.manifest)
            m["files"][name] = m["files"].pop("model-utq-L000.safetensors")
            with self.assertRaises(ValueError):
                validate_manifest(m)

    def test_render_per_capability(self):
        cuda = ["utq serve example/Demo-UTQ --backend vllm --extra-arg=--tensor-parallel-size=4",
                "vllm serve example/Demo-UTQ --quantization utq --tensor-parallel-size=4"]
        mlx = ["utq mlx serve example/Demo-UTQ"]
        commands = render_commands(self.manifest, tensor_parallel_size=4)
        self.assertEqual(commands, cuda + mlx)
        parser = build_parser()
        for command in commands:
            if command.startswith("utq "):
                parser.parse_args(shlex.split(command)[1:])
        for tag in TAGS:
            m = generate_manifest(self.model, "example/Demo-UTQ", [tag])
            self.assertEqual(render_commands(m, tensor_parallel_size=4),
                             {"cuda_tp": cuda, "mlx_standalone": mlx}.get(tag, []))
        self.assertEqual(render_commands(dict(self.manifest, packaging_mode="overlay")), [])
        for tp in (0, -1, True, 2.0, "1; echo"):
            with self.assertRaises(ValueError):
                render_commands(self.manifest, tensor_parallel_size=tp)
