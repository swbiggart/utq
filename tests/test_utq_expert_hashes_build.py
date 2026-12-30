# SPDX-License-Identifier: Apache-2.0
"""Offline index construction, pinned local reuse and output isolation."""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

from _local_ckpt_fixture import ROLES, build_synthetic_ecosystem, sha256_file
from utq._core.paths import write_json_atomic
from utq.cli import main
from utq.index import build_utq_index, load_expert_hash_sidecar
from utq.index._expert_hashes import build_expert_hash_sidecar
from utq.pack import canonical_json_sha256, verify_utq_dir


class TestExpertHashBuild(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        pairs = {role: [(4, 0), (8, 2), (4, 0), (8, 2)] for role in ROLES}
        self.eco = build_synthetic_ecosystem(
            self.root, tiers=[(4, 0), (8, 2)], local_pairs={0: pairs, 1: pairs},
        )
        self.sources = list(self.eco["src_dirs"].values())
        self.index = self.root / "built.json"
        self.sidecar = self.root / "hashes.bin"
        self.checkpoint = self.eco["local_dir"]
        self.recipe = self.root / "recipe.json"
        self.mixed = self.root / "mixed"

    def _cli(self, *args, error=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main([*map(str, args), "--json"])
        if error:
            self.assertNotEqual(rc, 0)
            self.assertIn(error, out.getvalue())
        else:
            self.assertEqual(rc, 0, out.getvalue() + err.getvalue())
        return json.loads(out.getvalue())

    def _build(self):
        fixture = self.eco["index_doc"]
        for key, directory in self.eco["src_dirs"].items():
            write_json_atomic(directory / "utq_config.json", {
                "packaging_mode": "overlay", "base_manifest_sha256": self.eco["ov_base_sha"],
                "base_model": fixture["base_model"], "base_revision": fixture["base_revision"],
            })
            write_json_atomic(directory / "utq_stats.json", {
                "schema_version": "utq.stats.v1", "compat_fingerprint": self.eco["compat_fp"],
                "metric_source": fixture["stats_metric_source"], "layers": fixture["source_stats"][key],
            })
        return self._cli(
            "index", "build", "--source", self.sources[1], "--source", self.sources[0],
            "-o", self.index, "--expert-hashes-out", self.sidecar,
        )

    def _plan(self, **kwargs):
        size = sum(path.stat().st_size for path in self.checkpoint.glob("model-utq-L*.safetensors"))
        return self._cli(
            "index", "plan", "--index", self.index, "--target-bytes", size + 256, "--tie-mode", "gud",
            "--max-k", 2, "--local-checkpoint", self.checkpoint, "--minimize-diff",
            "--expert-hashes", self.sidecar, "-o", self.recipe, **kwargs,
        )

    def _mix(self, **kwargs):
        return self._cli(
            "mix", "--recipe", self.recipe, "--local-checkpoint", self.checkpoint,
            "--expert-hashes", self.sidecar, "-o", self.mixed, **kwargs,
        )

    def test_build_plan_mix(self):
        doc = self._build()
        self.assertEqual(doc, json.loads(self.index.read_text()))
        self.assertEqual(doc.pop("index_sha256"), canonical_json_sha256(doc))
        digest = sha256_file(self.sidecar)
        self.assertEqual(doc["expert_hashes_sha256"], digest)
        self.assertEqual(load_expert_hash_sidecar(self.sidecar), load_expert_hash_sidecar(self.eco["sidecar_path"]))
        recipe = self._plan()
        self.assertEqual(recipe["expert_hashes_sha256"], digest)
        self.assertTrue(recipe["minimize_diff"])
        result = self._mix()
        self.assertGreater(result["reused_experts"], 0)
        self.assertEqual(result["unproven_experts"], 0)
        verify_utq_dir(self.mixed, strict_align=True, verify_hashes=True)

    def test_tampered_sidecar_rejected_by_plan_and_mix(self):
        self._build()
        self._plan()
        data = bytearray(self.sidecar.read_bytes())
        data[-1] ^= 1
        self.sidecar.write_bytes(data)
        self._plan(error="SHA-256 mismatch")
        self._mix(error="SHA-256 mismatch")
        self.assertFalse(self.mixed.exists())

    def test_output_overlap(self):
        source = self.sources[0]
        shard = next(source.glob("*.safetensors"))
        before = sha256_file(shard)
        alias = self.root / "alias.bin"
        os.link(shard, alias)
        paths = [source, source / "nested" / "hashes.bin", shard, alias, self.index, self.index / "child"]
        if sys.platform in ("darwin", "win32"):
            paths.extend([self.root / "BUILT.JSON", self.root / source.name.upper() / "out.bin"])
        for dest in paths:
            with self.subTest(dest=dest), self.assertRaisesRegex(ValueError, "overlap|alias"):
                build_utq_index(self.sources, out_path=self.index, expert_hashes_out=dest)
        self.assertFalse((source / "nested").exists())
        self.assertFalse(self.index.exists())
        self.assertEqual(sha256_file(shard), before)

    def test_symlink_and_hardlinked_outputs(self):
        self.index.write_bytes(b"existing index")
        os.link(self.index, self.sidecar)
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_utq_index(self.sources, out_path=self.index, expert_hashes_out=self.sidecar)
        self.sidecar.unlink()
        target = self.root / "target"
        self.sidecar.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            build_utq_index(self.sources, out_path=self.index, expert_hashes_out=self.sidecar)
        self.assertFalse(target.exists())
        self.assertEqual(self.index.read_bytes(), b"existing index")

    def test_local_sources_only(self):
        with patch("utq.index.builder._inspect_hf_source") as inspect:
            self._cli("index", "build", "--source", "org/checkpoint", "-o", self.index,
                      "--expert-hashes-out", self.sidecar, error="local sources")
            inspect.assert_not_called()
        with self.assertRaisesRegex(ValueError, "local sources"):
            build_expert_hash_sidecar([{"source_kind": "hf"}], self.sidecar)
        self.assertFalse(self.sidecar.exists())
        self.assertFalse(self.index.exists())

    def test_required_shard_digest_and_opt_in(self):
        doc = build_utq_index(self.sources, out_path=self.index)
        self.assertNotIn("expert_hashes_sha256", doc)
        shard = doc["sources"][-1]["shards"]["0"]
        for value in (None, "a" * 63, "g" * 64):
            shard["sha256"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "sha256"):
                build_expert_hash_sidecar(doc["sources"], self.sidecar)
        self.assertFalse(self.sidecar.exists())
