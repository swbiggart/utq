# SPDX-License-Identifier: Apache-2.0
"""Regression tests for `joint_plan` sanitization, `mix` output hygiene, and `utq publish` recipe checks."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from utq._cli_util import CliUsageError
from utq.cli.cmd_publish import _publication_files, check_recipe
from utq.index._joint_schema import assert_recipe_executable_for_mix, validate_joint_plan_entry
from utq.index._sanitize import _assert_no_local_paths, _sanitize_recipe_for_hf
from utq.index.mix import mix_from_recipe
from utq.pack import UTQ_RECIPE_SCHEMA, canonical_json_sha256, validate_recipe_doc


def _sample_joint_recipe() -> dict:
    compat, sha_l0, sha_emb, sha_lm = "a" * 64, "b" * 64, "c" * 64, "d" * 64
    fake_root = "/var/cache/utq-test/branches"
    rec = {
        "schema_version": UTQ_RECIPE_SCHEMA,
        "base_model": "org/Test-Model",
        "base_manifest_sha256": "e" * 64,
        "compat_fingerprint": compat,
        "author": "local",
        "granularity": "per_expert",
        "sources": {
            "r8_cb2": {
                "source_kind": "local",
                "author": "local",
                "local_dir": f"{fake_root}/utq-4.0bpw",
                "bpw_x2": 8,
                "codebook_id": 2,
                "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 1234, "sha256": sha_l0}},
            },
        },
        "layers": {"0": {"mode": "whole_layer", "source": "r8_cb2"}},
        "joint_plan": {
            "dense_donors": {
                "dense_r10_cb2": {
                    "bpw_x2": 10,
                    "codebook_id": 2,
                    "local_dir": f"{fake_root}/dense-5.0",
                    "layer_shas": {"0": sha_l0},
                    "layer_bpw_x2": {"0": 10},
                },
            },
            "layer_dense_donor": {"0": "dense_r10_cb2"},
            "layer_dense_bytes": {"0": 4096},
            "has_explicit_dense": True,
            "embed": {
                "key": "embed_r10_cb2",
                "bpw_x2": 10,
                "codebook_id": 2,
                "size_bytes": 2048,
                "loss": None,
                "path": f"{fake_root}/dense-5.0/internal_donor_slug_embed.safetensors",
                "sha256": sha_emb,
            },
            "lm_head": {
                "key": "lm_head_r12_cb2",
                "bpw_x2": 12,
                "codebook_id": 2,
                "size_bytes": 4096,
                "loss": 0.001,
                "path": f"{fake_root}/dense-6.0/internal_donor_slug_lm_head.safetensors",
                "sha256": sha_lm,
            },
            "max_rates": None,
            "active_expert_tiers": ["r8_cb2"],
            "dense_bytes_total": 4096,
            "embed_bytes": 2048,
            "lm_head_bytes": 4096,
            "moe_trellis_bytes": 1234,
            "ragged_overhead_bytes": 0,
            "total_bytes": 11474,
            "target_bytes": 12000,
            "headroom_bytes": 526,
            "candidates_evaluated": 3,
        },
    }
    rec["recipe_sha256"] = canonical_json_sha256(rec)
    return rec


class TestUtqRecipeSanitize(unittest.TestCase):
    def test_sanitize_preserves_joint_plan_and_strips_local_paths(self) -> None:
        raw = _sample_joint_recipe()
        clean_a = _sanitize_recipe_for_hf(raw, base_manifest_sha=raw["base_manifest_sha256"])
        clean_b = _sanitize_recipe_for_hf(raw, base_manifest_sha=raw["base_manifest_sha256"])
        self.assertEqual(clean_a, clean_b)
        self.assertEqual(clean_a["recipe_sha256"], clean_b["recipe_sha256"])
        self.assertTrue(clean_a["provenance_only"])
        self.assertEqual(clean_a["sources"]["r8_cb2"]["source_kind"], "local_redacted")
        jp = clean_a["joint_plan"]
        self.assertNotIn("local_dir", jp["dense_donors"]["dense_r10_cb2"])
        self.assertEqual(jp["dense_donors"]["dense_r10_cb2"]["layer_shas"]["0"], "b" * 64)
        self.assertEqual(jp["dense_donors"]["dense_r10_cb2"]["layer_bpw_x2"]["0"], 10)
        self.assertNotIn("path", jp["embed"])
        self.assertEqual(jp["embed"]["filename"], "model-utq-embed.safetensors")
        self.assertNotIn("internal_donor_slug", json.dumps(clean_a))
        self.assertEqual(jp["lm_head"]["filename"], "model-utq-lm_head.safetensors")
        self.assertNotIn("/var/cache/utq-test", json.dumps(clean_a))
        validate_recipe_doc(clean_a, allow_local=False, allow_redacted=True)
        validate_joint_plan_entry(jp, allow_local=False)

    def test_idempotence_none_path_and_missing_key_errors(self) -> None:
        hf = _sample_joint_recipe()
        hf.pop("recipe_sha256")
        hf["sources"]["r8_cb2"] = {
            "source_kind": "hf",
            "author": "org",
            "repo_id": "org/src",
            "revision": "1" * 40,
            "bpw_x2": 8,
            "codebook_id": 2,
            "shards": hf["sources"]["r8_cb2"]["shards"],
        }
        hf["recipe_sha256"] = canonical_json_sha256(hf)
        c1 = _sanitize_recipe_for_hf(hf, base_manifest_sha=hf["base_manifest_sha256"])
        c2 = _sanitize_recipe_for_hf(c1, base_manifest_sha=hf["base_manifest_sha256"])
        self.assertTrue(c1.get("provenance_only"))
        self.assertEqual(c1, c2)
        self.assertEqual(c1["recipe_sha256"], c2["recipe_sha256"])

        none_rec = json.loads(json.dumps(hf))
        none_rec.pop("recipe_sha256")
        none_rec["joint_plan"]["dense_donors"]["dense_r10_cb2"]["local_dir"] = None
        none_rec["joint_plan"]["embed"]["path"] = None
        none_rec["joint_plan"]["lm_head"]["path"] = None
        c_none = _sanitize_recipe_for_hf(none_rec, base_manifest_sha=none_rec["base_manifest_sha256"])
        self.assertNotIn("provenance_only", c_none)

        bad_key = _sample_joint_recipe()
        bad_key["joint_plan"]["embed"].pop("key")
        with self.assertRaises(ValueError):
            _sanitize_recipe_for_hf(bad_key, base_manifest_sha=bad_key["base_manifest_sha256"])
        bad_bpw = _sample_joint_recipe()
        bad_bpw["joint_plan"]["dense_donors"]["dense_r10_cb2"].pop("bpw_x2")
        with self.assertRaises(ValueError):
            _sanitize_recipe_for_hf(bad_bpw, base_manifest_sha=bad_bpw["base_manifest_sha256"])

    def test_validate_joint_plan_allowlist_and_executability(self) -> None:
        raw = _sample_joint_recipe()
        with self.assertRaisesRegex(ValueError, "local_dir"):
            validate_joint_plan_entry(raw["joint_plan"], allow_local=False)

        no_dense_local = json.loads(json.dumps(raw["joint_plan"]))
        no_dense_local["dense_donors"]["dense_r10_cb2"].pop("local_dir")
        with self.assertRaisesRegex(ValueError, "joint_plan.embed"):
            validate_joint_plan_entry(no_dense_local, allow_local=False)

        clean_jp = _sanitize_recipe_for_hf(raw, base_manifest_sha=raw["base_manifest_sha256"])["joint_plan"]
        list_dir = json.loads(json.dumps(clean_jp))
        list_dir["dense_donors"]["dense_r10_cb2"]["local_dir"] = ["x"]
        with self.assertRaisesRegex(ValueError, "local_dir"):
            validate_joint_plan_entry(list_dir, allow_local=False)

        for key, target in (("donor_dir", "dense"), ("local_path", "embed"), ("notes", "jp")):
            extra = json.loads(json.dumps(clean_jp))
            if target == "dense":
                extra["dense_donors"]["dense_r10_cb2"][key] = "x"
            elif target == "embed":
                extra["embed"][key] = "x"
            else:
                extra[key] = "x"
            with self.assertRaisesRegex(ValueError, "disallowed key"):
                validate_joint_plan_entry(extra, allow_local=False)

        clean = _sanitize_recipe_for_hf(raw, base_manifest_sha=raw["base_manifest_sha256"])
        with self.assertRaisesRegex(ValueError, "provenance_only|local_redacted"):
            mix_from_recipe(clean, pathlib.Path("/tmp/unused-utq-out"), dry_run=True)

        hf_stripped = _sample_joint_recipe()
        hf_stripped.pop("recipe_sha256")
        hf_stripped["sources"]["r8_cb2"] = {
            "source_kind": "hf",
            "author": "org",
            "repo_id": "org/src",
            "revision": "1" * 40,
            "bpw_x2": 8,
            "codebook_id": 2,
            "shards": hf_stripped["sources"]["r8_cb2"]["shards"],
        }
        hf_stripped["joint_plan"]["dense_donors"]["dense_r10_cb2"].pop("local_dir")
        hf_stripped["recipe_sha256"] = canonical_json_sha256(hf_stripped)
        with self.assertRaisesRegex(ValueError, "without a local_dir"):
            assert_recipe_executable_for_mix(hf_stripped)

    def test_broad_local_path_regex_and_base_model_redaction(self) -> None:
        for bad in (
            "/private/var/folders/ab/cd/x",
            "/workspace/run/model",
            "/data/models/qwen",
            "/Volumes/NVMe/models",
            "C:/" + "U" + "sers/alice/model",
            r"\\server\share\weights",
            "~/models/qwen",
        ):
            with self.assertRaisesRegex(ValueError, "local path"):
                _assert_no_local_paths({"field": bad})
        _assert_no_local_paths({"url": "https://api.github.com/" + "u" + "sers/octocat/repos"})
        rec = _sample_joint_recipe()
        rec.pop("recipe_sha256")
        rec["base_model"] = "/opt/lab-models/JointDiskModel"
        rec["recipe_sha256"] = canonical_json_sha256(rec)
        clean = _sanitize_recipe_for_hf(rec, base_manifest_sha=rec["base_manifest_sha256"])
        self.assertEqual(clean["base_model"], "local-redacted")
        self.assertNotIn("/opt/", json.dumps(clean))

    def test_publish_skips_mix_state_and_binds_recipe_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            clean = _sample_joint_recipe()
            clean = _sanitize_recipe_for_hf(clean, base_manifest_sha=clean["base_manifest_sha256"])
            (root / "README.md").write_text("# Model Card\n", encoding="utf-8")
            (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (root / "utq_plan.json").write_text("{}", encoding="utf-8")
            (root / "model.safetensors.index.json").write_text('{"weight_map":{}}', encoding="utf-8")
            (root / "utq_mix_state.json").write_text('{"old":{}}', encoding="utf-8")
            (root / "utq_recipe.json").write_text(json.dumps(clean), encoding="utf-8")
            (root / "utq_config.json").write_text(
                json.dumps({"packaging_mode": "complete", "shard_sha256": {}, "recipe_sha256": clean["recipe_sha256"]}),
                encoding="utf-8",
            )
            with patch("utq.cli.cmd_publish.verify_utq_dir", return_value={"ok": True}):
                cfg = check_recipe(root)
                self.assertEqual(cfg["packaging_mode"], "complete")
                files, _ = _publication_files(root)
                self.assertIn("utq_recipe.json", files)
                self.assertNotIn("utq_mix_state.json", files)
                self.assertTrue((root / "utq_mix_state.json").is_file())

                # Mismatched utq_config.json recipe_sha256 fails closed.
                (root / "utq_config.json").write_text(
                    json.dumps({"packaging_mode": "complete", "shard_sha256": {}, "recipe_sha256": "0" * 64}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "recipe_sha256 mismatch"):
                    check_recipe(root)

                # Missing recipe_sha256 fails closed.
                no_sha = dict(clean)
                no_sha.pop("recipe_sha256")
                (root / "utq_recipe.json").write_text(json.dumps(no_sha), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "recipe_sha256 is required"):
                    check_recipe(root)

                # Leaky recipe fails closed.
                leaky = _sample_joint_recipe()
                (root / "utq_recipe.json").write_text(json.dumps(leaky), encoding="utf-8")
                (root / "utq_config.json").write_text(
                    json.dumps({"packaging_mode": "complete", "shard_sha256": {}}),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    check_recipe(root)
                with self.assertRaises(CliUsageError):
                    _publication_files(root)


if __name__ == "__main__":
    unittest.main()
