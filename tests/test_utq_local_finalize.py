# SPDX-License-Identifier: Apache-2.0
"""Offline tests for `--local-checkpoint` hardlink/EXDEV staging, PLE/notices, privacy, safety, and resume."""
from __future__ import annotations

import errno
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
UTQ_TESTS = str(UTQ_ROOT / "tests")
for _p in (UTQ_PY, UTQ_TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _local_ckpt_fixture import ROLES, build_synthetic_ecosystem, sha256_file  # noqa: E402
from utq._core.paths import write_json_atomic  # noqa: E402
from utq.index import mix_from_recipe  # noqa: E402
from utq.index._local_finalize import link_or_copy_file_atomic  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_FEATURE_NF4_PLE_GS64,
    UTQ_FEATURE_PER_EXPERT,
    encode_u8_b64,
    verify_utq_dir,
)


def _expand_recipe(eco: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "utq.recipe.v1",
        "base_model": "org/SyntheticMoE",
        "base_manifest_sha256": eco["ov_base_sha"],
        "compat_fingerprint": eco["compat_fp"],
        "expert_hashes_sha256": eco["sidecar_sha"],
        "author": "tester",
        "granularity": "expert",
        "sources": {s["key"]: s for s in eco["index_doc"]["sources"]},  # type: ignore[index]
        "layers": {
            "0": {
                "mode": "per_expert",
                "num_experts": 4,
                "projections": {
                    r: {
                        "expert_bpw_x2_b64": encode_u8_b64([8, 6, 4, 4]),
                        "expert_codebook_id_b64": encode_u8_b64([2, 0, 0, 0]),
                    }
                    for r in ROLES
                },
            },
            "1": {"mode": "whole_layer", "source": "r6_cb0"},
        },
    }


class TestLocalCheckpointFinalize(unittest.TestCase):
    def test_nf4_ple_hardlinked_notices_preserved_and_recipe_sanitized(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_fin_nf4_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=True, with_nf4_ple=True)
            # Add distinct PLE_LICENSE and THIRD_PARTY_NOTICES.txt + stray non-metadata file!
            (eco["local_dir"] / "PLE_LICENSE").write_text("PLE donor license text\n", encoding="utf-8")
            (eco["local_dir"] / "THIRD_PARTY_NOTICES.txt").write_text("Third-party notice\n", encoding="utf-8")
            (eco["local_dir"] / "stray_untracked.bin").write_bytes(b"X" * 1024)
            out_dir = root / "out_nf4"
            res = mix_from_recipe(
                _expand_recipe(eco), out_dir,
                local_checkpoint_dir=eco["local_dir"],
                expert_hashes_path=eco["sidecar_path"],
            )
            self.assertEqual(res["packaging_mode"], "complete")
            self.assertGreaterEqual(res["hardlinked_files"], 2)
            self.assertEqual(res["copied_files"], 0)
            self.assertIn(UTQ_FEATURE_NF4_PLE_GS64, res["required_features"])
            self.assertIn(UTQ_FEATURE_PER_EXPERT, res["required_features"])

            # Shared shards hardlinked; config.json & notices copied independently; stray file not copied!
            self.assertTrue(
                os.path.samefile(
                    eco["local_dir"] / "model-utq-passthrough-00001.safetensors",
                    out_dir / "model-utq-passthrough-00001.safetensors",
                )
            )
            self.assertFalse(os.path.samefile(eco["local_dir"] / "config.json", out_dir / "config.json"))
            self.assertTrue((out_dir / "LICENSE").is_file())
            self.assertTrue((out_dir / "PLE_LICENSE").is_file())
            self.assertTrue((out_dir / "THIRD_PARTY_NOTICES.txt").is_file())
            self.assertFalse((out_dir / "stray_untracked.bin").exists())
            out_cfg = json.loads((out_dir / "utq_config.json").read_text())
            self.assertIn("PLE_LICENSE", out_cfg["copied_notices"])
            self.assertIn("THIRD_PARTY_NOTICES.txt", out_cfg["copied_notices"])

            # Packaged utq_recipe.json must strip local_dir paths, preserve overlay base_manifest_sha256
            # (NOT complete digest!), and preserve expert_hashes_sha256!
            pkg_recipe = json.loads((out_dir / "utq_recipe.json").read_text())
            self.assertEqual(pkg_recipe["base_manifest_sha256"], eco["ov_base_sha"])
            self.assertEqual(pkg_recipe["expert_hashes_sha256"], eco["sidecar_sha"])
            for s in pkg_recipe["sources"].values():
                self.assertNotIn("local_dir", s)

            # Dense-carrier aux copy into out_dir must NOT overwrite hardlinked original aux shard.
            from utq.index._carrier import _copy_dense_carrier_aux_shards

            orig_aux = eco["local_dir"] / "model-utq-lm_head.safetensors"
            orig_aux_sha = sha256_file(orig_aux)
            other_carrier = root / "other_carrier"
            other_carrier.mkdir()
            orig_raw = orig_aux.read_bytes()
            hdr_len = int.from_bytes(orig_raw[:8], "little")
            alt_hdr = orig_raw[8 : 8 + hdr_len] + b"        "
            (other_carrier / "model-utq-lm_head.safetensors").write_bytes(
                len(alt_hdr).to_bytes(8, "little") + alt_hdr + orig_raw[8 + hdr_len :]
            )
            _copy_dense_carrier_aux_shards(
                other_carrier, out_dir,
                expected_filenames=set(), expected_paths=[], expected_shas={},
            )
            self.assertEqual(sha256_file(orig_aux), orig_aux_sha)
            self.assertFalse(os.path.samefile(orig_aux, out_dir / "model-utq-lm_head.safetensors"))
            # Restore original aux shard before verify_utq_dir
            os.unlink(out_dir / "model-utq-lm_head.safetensors")
            os.link(orig_aux, out_dir / "model-utq-lm_head.safetensors")
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

    def test_verbatim_fp8_ple_donor_preserved_without_bf16_base(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_fin_fp8_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=False, with_verbatim_fp8_ple=True)
            out_dir = root / "out_fp8"
            res = mix_from_recipe(_expand_recipe(eco), out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertEqual(res["packaging_mode"], "complete")
            self.assertTrue(
                os.path.samefile(
                    eco["local_dir"] / "ple-donor-00001.safetensors",
                    out_dir / "ple-donor-00001.safetensors",
                )
            )
            cfg = json.loads((out_dir / "utq_config.json").read_text())
            self.assertEqual(cfg.get("ple_embedding_dtype"), "float8_e4m3fn")
            self.assertEqual(cfg.get("verbatim_passthrough_shards"), ["ple-donor-00001.safetensors"])
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

    def test_exdev_triggers_atomic_copy_fallback_and_replace_error_never_truncates_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_fin_exdev_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=False)
            out_dir = root / "out_exdev"
            with mock.patch("utq.index._local_finalize.os.link", side_effect=OSError(errno.EXDEV, "cross-device")):
                res = mix_from_recipe(_expand_recipe(eco), out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertEqual(res["hardlinked_files"], 0)
            self.assertGreaterEqual(res["copied_files"], 2)
            self.assertFalse(
                os.path.samefile(
                    eco["local_dir"] / "model-utq-passthrough-00001.safetensors",
                    out_dir / "model-utq-passthrough-00001.safetensors",
                )
            )
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

            # When os.link succeeds and os.replace fails with EACCES, never truncate the original shard.
            src_shard = eco["local_dir"] / "model-utq-passthrough-00001.safetensors"
            orig_sha = sha256_file(src_shard)
            fail_dir = root / "fail_replace"
            fail_dir.mkdir()
            with mock.patch(
                "utq.index._local_finalize.os.replace", side_effect=PermissionError(errno.EACCES, "denied")
            ):
                with self.assertRaises(PermissionError):
                    link_or_copy_file_atomic(src_shard, fail_dir / src_shard.name, out_root=fail_dir)
            self.assertEqual(sha256_file(src_shard), orig_sha)
            self.assertEqual(list(fail_dir.iterdir()), [])

    def test_refuses_equal_nested_and_stray_shard_dirs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_fin_safe_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root)
            rec = _expand_recipe(eco)

            with self.assertRaisesRegex(ValueError, "must not equal"):
                mix_from_recipe(rec, eco["local_dir"], local_checkpoint_dir=eco["local_dir"], dry_run=True)
            with self.assertRaisesRegex(ValueError, "must not be nested"):
                mix_from_recipe(rec, eco["local_dir"] / "child", local_checkpoint_dir=eco["local_dir"], dry_run=True)
            with self.assertRaisesRegex(ValueError, "must not be nested"):
                mix_from_recipe(rec, root, local_checkpoint_dir=eco["local_dir"], dry_run=True)

            stray_dir = root / "stray_out"
            stray_dir.mkdir()
            (stray_dir / "unexpected-extra.safetensors").write_bytes(b"not-part-of-recipe")
            with self.assertRaisesRegex(ValueError, "unexpected shard"):
                mix_from_recipe(rec, stray_dir, local_checkpoint_dir=eco["local_dir"])

    def test_resume_skips_verified_layers_and_rebuilds_if_local_mutates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_fin_res_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=False)
            rec = _expand_recipe(eco)
            out_dir = root / "out_res"

            res1 = mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertEqual(res1["mixed_layers"], 2)
            self.assertEqual(res1["skipped_verified"], 0)

            res2 = mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertEqual(res2["mixed_layers"], 0)
            self.assertEqual(res2["skipped_verified"], 2)
            self.assertEqual(res2["bytes_fetched"], 0)

            # Missing __dense_carrier__ or missing provenance_verified flag must invalidate resume.
            st_p = out_dir / "utq_mix_state.json"
            st_doc = json.loads(st_p.read_text())
            for rmap in st_doc.values():
                rmap["0"]["local_source_shas"].pop("__dense_carrier__", None)
                rmap["1"].pop("provenance_verified", None)
            write_json_atomic(st_p, st_doc)
            res2b = mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertEqual(res2b["mixed_layers"], 2)
            self.assertEqual(res2b["skipped_verified"], 0)

            # Mutate local L0 shard to a different valid tier (src_r6_cb0) and re-stamp utq_config.json ->
            # resume MUST invalidate L0 and rebuild it!
            l0_dst = eco["local_dir"] / "model-utq-L000.safetensors"
            l0_dst.write_bytes((eco["src_dirs"]["r6_cb0"] / "model-utq-L000.safetensors").read_bytes())
            l0_sha = sha256_file(l0_dst)
            lcfg = json.loads((eco["local_dir"] / "utq_config.json").read_text())
            lcfg["shard_sha256"][l0_dst.name] = l0_sha
            lcfg["layers"]["0"]["sha256"] = l0_sha
            lcfg["layers"]["0"]["bpw_x2"] = 6
            for pfx, tentry in lcfg["tensors"].items():
                if tentry.get("shard") == l0_dst.name:
                    tentry["bpw_x2"] = 6
            write_json_atomic(eco["local_dir"] / "utq_config.json", lcfg)

            res3 = mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertEqual(res3["mixed_layers"], 1)
            self.assertEqual(res3["skipped_verified"], 1)
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)


if __name__ == "__main__":
    unittest.main()
