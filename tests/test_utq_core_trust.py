# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq._core` trust boundary: env parsing (`"" == unset`) and path/overlay containment."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

import utq  # noqa: E402
from utq._core import env as core_env  # noqa: E402
from utq._core import overlay as core_overlay  # noqa: E402
from utq._core import paths as core_paths  # noqa: E402
from utq.adapters.base import SafetensorsIndex  # noqa: E402
from utq.pack import TensorWriteSpec, verify_utq_dir, write_aligned_safetensors_streaming  # noqa: E402


class TestCoreEnvParsing(unittest.TestCase):
    def test_empty_and_whitespace_treated_as_unset(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "UTQ_TEST_STR": "",
                "UTQ_TEST_WS": "   \t\n ",
                "UTQ_TEST_BOOL": "",
                "UTQ_TEST_INT": "  ",
                "UTQ_TEST_PATH": "",
                "UTQ_CACHE_DIR": "",
                "UTQ_SRC_DIR": "   ",
                "UTQ_BASE_MODEL_DIR": "",
                "UTQ_ALLOW_UNVERIFIED_BASE": "",
            },
            clear=False,
        ):
            self.assertIsNone(core_env.env_str("UTQ_TEST_STR"))
            self.assertEqual(core_env.env_str("UTQ_TEST_STR", "fallback"), "fallback")
            self.assertIsNone(core_env.env_str("UTQ_TEST_WS"))
            self.assertFalse(core_env.env_bool("UTQ_TEST_BOOL", default=False))
            self.assertTrue(core_env.env_bool("UTQ_TEST_BOOL", default=True))
            self.assertEqual(core_env.env_int("UTQ_TEST_INT", default=42), 42)
            self.assertIsNone(core_env.env_path("UTQ_TEST_PATH"))
            self.assertEqual(core_env.env_cache_dir(), pathlib.Path.home() / ".cache" / "utq")
            self.assertIsNone(core_env.env_src_dir())
            self.assertIsNone(core_env.env_base_model_dir())
            self.assertFalse(core_env.env_allow_unverified_base())

    def test_typed_env_parsing_and_bounds(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "UTQ_TEST_STR": "  hello  ",
                "UTQ_TEST_B_TRUE": "YES",
                "UTQ_TEST_B_FALSE": "off",
                "UTQ_TEST_B_BAD": "maybe",
                "UTQ_TEST_INT": " 16 ",
                "UTQ_TEST_INT_BAD": "abc",
                "UTQ_TEST_PATH": "~/utq_tmp_path",
            },
            clear=False,
        ):
            self.assertEqual(core_env.env_str("UTQ_TEST_STR"), "hello")
            self.assertTrue(core_env.env_bool("UTQ_TEST_B_TRUE"))
            self.assertFalse(core_env.env_bool("UTQ_TEST_B_FALSE", default=True))
            self.assertFalse(core_env.env_bool("UTQ_TEST_B_BAD", strict=False))
            with self.assertRaises(ValueError):
                core_env.env_bool("UTQ_TEST_B_BAD", strict=True)
            self.assertEqual(core_env.env_int("UTQ_TEST_INT", min_value=1, max_value=32), 16)
            with self.assertRaises(ValueError):
                core_env.env_int("UTQ_TEST_INT", min_value=32, strict=True)
            with self.assertRaises(ValueError):
                core_env.env_int("UTQ_TEST_INT_BAD", strict=True)
            self.assertEqual(core_env.env_int("UTQ_TEST_INT_BAD", default=7, strict=False), 7)
            self.assertEqual(core_env.env_path("UTQ_TEST_PATH"), pathlib.Path.home() / "utq_tmp_path")

    def test_top_level_utq_helpers_treat_empty_env_as_unset(self) -> None:
        with mock.patch.dict(os.environ, {"UTQ_SRC_DIR": "   ", "UTQ_CACHE_DIR": ""}, clear=False):
            inc = pathlib.Path(utq.get_include())
            spec = pathlib.Path(utq.get_spec_dir())
            self.assertTrue((inc / "utq_v1.h").is_file())
            self.assertTrue((spec / "luts.bin").is_file())
        with tempfile.TemporaryDirectory() as td:
            cache = pathlib.Path(td) / "cache"
            cache.mkdir()
            with mock.patch.dict(os.environ, {"UTQ_CACHE_DIR": str(cache)}, clear=False):
                self.assertEqual(core_env.env_cache_dir(), cache)

    def test_allow_unverified_base_uses_exact_010_truthy_set(self) -> None:
        for truthy in ("1", "true", "TRUE", "yes", "Yes", "  true  "):
            with mock.patch.dict(os.environ, {"UTQ_ALLOW_UNVERIFIED_BASE": truthy}, clear=False):
                self.assertTrue(core_env.env_allow_unverified_base(), f"Expected True for {truthy!r}")
        for falsy in ("", "   ", "0", "false", "no", "on", "ON", "y", "enable"):
            with mock.patch.dict(os.environ, {"UTQ_ALLOW_UNVERIFIED_BASE": falsy}, clear=False):
                self.assertFalse(core_env.env_allow_unverified_base(), f"Expected False for {falsy!r}")


class TestCorePathContainmentAndOverlay(unittest.TestCase):
    def _write_tiny_shard(self, path: pathlib.Path, tname: str = "model.norm.weight") -> None:
        write_aligned_safetensors_streaming(
            path,
            [TensorWriteSpec(tname, "BF16", [16], b"\x00" * 32)],
        )

    def test_pre_read_containment_rejects_traversal_and_escaping_configs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            outside = root / "outside"
            outside.mkdir()
            secret_cfg = outside / "secret_config.json"
            secret_cfg.write_text('{"model_type": "evil"}\n', encoding="utf-8")
            secret_shard = outside / "secret.safetensors"
            self._write_tiny_shard(secret_shard)

            # 1. Escaping config.json symlink fails closed in base_manifest_sha256 & list_overlay_base_shards
            base_bad_cfg = root / "base_bad_cfg"
            base_bad_cfg.mkdir()
            self._write_tiny_shard(base_bad_cfg / "model.safetensors")
            os.symlink(str(secret_cfg), base_bad_cfg / "config.json")
            with self.assertRaises(ValueError):
                core_overlay.base_manifest_sha256(base_bad_cfg)
            with self.assertRaises(ValueError):
                core_overlay.list_overlay_base_shards(base_bad_cfg)
            with self.assertRaises(ValueError):
                SafetensorsIndex(base_bad_cfg)

            # 2. Escaping hf_quant_config.json symlink fails closed on ALL overlay policies (HF, vLLM, MLX)
            base_bad_qcfg = root / "base_bad_qcfg"
            base_bad_qcfg.mkdir()
            self._write_tiny_shard(base_bad_qcfg / "model.safetensors")
            (base_bad_qcfg / "config.json").write_text('{"model_type": "demo"}\n', encoding="utf-8")
            os.symlink(str(secret_cfg), base_bad_qcfg / "hf_quant_config.json")
            with self.assertRaises(ValueError):
                core_overlay.base_manifest_sha256(base_bad_qcfg)
            with self.assertRaises(ValueError):
                core_overlay.list_overlay_base_shards(base_bad_qcfg)

            # 3. Index path traversal (`../outside/secret.safetensors`) fails closed pre-read in
            #    base_manifest_sha256, list_overlay_base_shards, AND SafetensorsIndex!
            base_trav = root / "base_trav"
            base_trav.mkdir()
            (base_trav / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.norm.weight": "../outside/secret.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                core_overlay.base_manifest_sha256(base_trav)
            with self.assertRaises(ValueError):
                core_overlay.list_overlay_base_shards(base_trav)
            with self.assertRaises(ValueError):
                SafetensorsIndex(base_trav)

            # 4. Escaping utq_config.json symlink fails closed pre-read in verify_utq_dir
            utq_bad = root / "utq_bad"
            utq_bad.mkdir()
            os.symlink(str(secret_cfg), utq_bad / "utq_config.json")
            with self.assertRaises(ValueError):
                verify_utq_dir(utq_bad)

            # 5. Backslash, NUL byte, and absolute paths rejected by require_safe_rel_path
            for bad in ("/etc/passwd", "sub\\file.safetensors", "bad\x00.safetensors", "../a.safetensors"):
                with self.assertRaises(ValueError):
                    core_paths.require_safe_rel_path(base_trav, bad, "test")

    def test_symlink_loop_fails_closed_with_clean_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "loop_ckpt"
            mdir.mkdir()
            # Self-referential and mutual symlink loops (Python 3.9 Path.resolve raises RuntimeError!)
            os.symlink("self_loop.safetensors", mdir / "self_loop.safetensors")
            os.symlink("loop_b.safetensors", mdir / "loop_a.safetensors")
            os.symlink("loop_a.safetensors", mdir / "loop_b.safetensors")
            os.symlink("loop_dir_b", mdir / "loop_dir_a")
            os.symlink("loop_dir_a", mdir / "loop_dir_b")

            for bad_rel in ("self_loop.safetensors", "loop_a.safetensors", "loop_dir_a/x.safetensors"):
                errs: list[str] = []
                res = core_paths.validate_safe_rel_path(mdir, bad_rel, "loop_test", errs)
                self.assertIsNone(res)
                self.assertTrue(errs, f"Expected clean error message for symlink loop {bad_rel!r}")
                with self.assertRaises(ValueError):
                    core_paths.require_safe_rel_path(mdir, bad_rel, "loop_test")

            # Symlink-looped root directory itself fails closed with ValueError
            os.symlink(str(root / "root_loop_b"), root / "root_loop_a")
            os.symlink(str(root / "root_loop_a"), root / "root_loop_b")
            with self.assertRaises(ValueError):
                core_paths.require_safe_rel_path(root / "root_loop_a", "config.json", "loop_root")

            # Python 3.13+ non-strict Path.resolve() stops raising RuntimeError on symlink loops;
            # verify explicit os.stat(errno.ELOOP) detection still fails closed even if resolve() returns self.
            with mock.patch.object(pathlib.Path, "resolve", lambda self, strict=False: self):
                for bad_rel in ("self_loop.safetensors", "loop_a.safetensors", "loop_dir_a/x.safetensors"):
                    errs_py313: list[str] = []
                    self.assertIsNone(
                        core_paths.validate_safe_rel_path(mdir, bad_rel, "eloop_py313", errs_py313)
                    )
                    self.assertTrue(
                        any("symlink loop" in msg for msg in errs_py313),
                        f"Expected explicit ELOOP rejection for {bad_rel!r}, got {errs_py313}",
                    )
                with self.assertRaises(ValueError):
                    core_paths.require_safe_rel_path(root / "root_loop_a", "config.json", "eloop_root_py313")

    def test_overlay_policies_preserve_engine_opt_in_surfaces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ov_dir = root / "ov_model"
            ov_dir.mkdir()
            ext_base = root / "ext_base"
            ext_base.mkdir()
            (ext_base / "config.json").write_text('{"model_type": "demo"}\n', encoding="utf-8")
            self._write_tiny_shard(ext_base / "model.safetensors")
            good_sha = core_overlay.base_manifest_sha256(ext_base)
            bad_cfg = {"base_manifest_sha256": "0" * 64}
            good_cfg = {"base_manifest_sha256": good_sha}

            # MLX policy: ignores UTQ_BASE_MODEL_DIR and UTQ_ALLOW_UNVERIFIED_BASE (keyword-only guard)
            with mock.patch.dict(
                os.environ,
                {"UTQ_BASE_MODEL_DIR": str(ext_base), "UTQ_ALLOW_UNVERIFIED_BASE": "1"},
                clear=False,
            ):
                with self.assertRaises(ValueError):
                    core_overlay.open_overlay_base(ov_dir, good_cfg, policy=core_overlay.POLICY_MLX)
                with self.assertRaises(ValueError):
                    core_overlay.open_overlay_base(
                        ov_dir, bad_cfg, explicit_base_dir=ext_base, policy=core_overlay.POLICY_MLX
                    )
                res_mlx = core_overlay.open_overlay_base(
                    ov_dir,
                    bad_cfg,
                    explicit_base_dir=ext_base,
                    allow_unverified_base=True,
                    policy=core_overlay.POLICY_MLX,
                )
                self.assertEqual(res_mlx.base_dir, ext_base)
                self.assertEqual(res_mlx.manifest_sha256, good_sha)

                # HF policy: honors UTQ_BASE_MODEL_DIR, ignores UTQ_ALLOW_UNVERIFIED_BASE
                res_hf = core_overlay.open_overlay_base(ov_dir, good_cfg, policy=core_overlay.POLICY_HF)
                self.assertEqual(res_hf.base_dir, ext_base)
                with self.assertRaises(ValueError):
                    core_overlay.open_overlay_base(ov_dir, bad_cfg, policy=core_overlay.POLICY_HF)

                # vLLM policy: honors both UTQ_BASE_MODEL_DIR and UTQ_ALLOW_UNVERIFIED_BASE
                res_vllm = core_overlay.open_overlay_base(ov_dir, bad_cfg, policy=core_overlay.POLICY_VLLM)
                self.assertEqual(res_vllm.base_dir, ext_base)
                self.assertEqual(res_vllm.manifest_sha256, good_sha)

            # Untrusted config key rejection
            with self.assertRaises(ValueError):
                core_overlay.reject_untrusted_config_keys(
                    {"runtime_lib": "/tmp/evil.so"}, ctx="test", forbidden=("runtime_lib", "base_dir")
                )

    def test_hf_hub_snapshot_1hop_and_2hop_with_bundled_non_experts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            hub = root / "hub"
            shared_blobs = hub / "blobs"
            shared_blobs.mkdir(parents=True)
            (shared_blobs / ".huggingface-shared-blobs").write_text("1\n", encoding="utf-8")

            repo = hub / "models--org--demo-overlay"
            repo_blobs = repo / "blobs"
            snap = repo / "snapshots" / ("a" * 40)
            bne = snap / "base_weights"
            repo_blobs.mkdir(parents=True)
            bne.mkdir(parents=True)

            # 1-hop classic blob for config.json
            (repo_blobs / "cfgblob").write_text('{"model_type": "demo"}\n', encoding="utf-8")
            os.symlink(os.path.join("..", "..", "..", "blobs", "cfgblob"), bne / "config.json")

            # 2-hop shared Xet blob for safetensors shard
            xet_hash = "ab" + ("cd" * 31)
            pref = shared_blobs / "ab"
            pref.mkdir()
            self._write_tiny_shard(pref / xet_hash)
            os.symlink(os.path.join("..", "..", "blobs", "ab", xet_hash), repo_blobs / "xetshard")
            os.symlink(os.path.join("..", "..", "..", "blobs", "xetshard"), bne / "model.safetensors")

            # Also test calling via a symlinked root dir -> snapshots/<rev>
            alias = root / "alias_model"
            os.symlink(str(snap), alias)
            resolved_base = core_overlay.resolve_overlay_base_dir(alias)
            self.assertEqual(resolved_base.resolve(), bne.resolve())
            sha = core_overlay.base_manifest_sha256(resolved_base)
            self.assertEqual(len(sha), 64)
            ob = core_overlay.open_overlay_base(
                alias, {"base_weights_manifest_sha256": sha}, policy=core_overlay.POLICY_HF
            )
            self.assertTrue(ob.is_bundled_non_experts)
            self.assertIn("model.norm.weight", ob.tensor_keys)

            # 0.1.0 compat aliases on `utq.pack` (used by un-migrated callers like mlx_plugin.py) MUST
            # allow canonical 1-hop `<snapshot>/base_weights/config.json` Hub symlinks and still
            # reject non-Hub escaping symlinks inside `base_weights/`.
            from utq.pack import _is_hf_hub_snapshot_blob, _validate_safe_rel_path

            errs_ok: list[str] = []
            compat_cfg = _validate_safe_rel_path(bne, "config.json", "mlx_compat", errs_ok)
            self.assertEqual(errs_ok, [])
            self.assertEqual(compat_cfg, bne / "config.json")
            self.assertTrue(_is_hf_hub_snapshot_blob(bne.resolve(), bne / "config.json", mdir=bne))

            outside_secret = root / "outside_secret.json"
            outside_secret.write_text('{"evil": true}\n', encoding="utf-8")
            os.symlink(str(outside_secret), bne / "evil.json")
            errs_bad: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(bne, "evil.json", "mlx_compat", errs_bad))
            self.assertTrue(errs_bad)
            self.assertFalse(_is_hf_hub_snapshot_blob(bne.resolve(), bne / "evil.json", mdir=bne))

    def test_mlx_policy_pruned_index_ignores_non_expert_index_and_omits_env_hints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ov_dir = root / "ov_pruned"
            bne = ov_dir / "base_weights"
            bne.mkdir(parents=True)
            (bne / "config.json").write_text('{"model_type": "demo"}\n', encoding="utf-8")
            self._write_tiny_shard(bne / "model-00001-of-00002.safetensors", tname="model.norm.weight")
            # Pruned `base_weights/`: index still lists pruned expert shard 00002 (absent on disk).
            (bne / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "model.norm.weight": "model-00001-of-00002.safetensors",
                        "model.layers.0.mlp.experts.0.gate_proj.weight": "model-00002-of-00002.safetensors",
                    }
                }) + "\n",
                encoding="utf-8",
            )
            # Sidecar unhashed `non_expert_index.json` pointing to a rogue shard NOT in model.safetensors.index.json
            self._write_tiny_shard(bne / "rogue.safetensors", tname="model.rogue.weight")
            (bne / "non_expert_index.json").write_text(
                json.dumps({"weight_map": {"model.rogue.weight": "rogue.safetensors"}}) + "\n",
                encoding="utf-8",
            )
            good_sha = core_overlay.base_manifest_sha256(bne)
            good_cfg = {"base_weights_manifest_sha256": good_sha}

            # 1. POLICY_MLX loads pruned index cleanly and ignores `non_expert_index.json`!
            ob_mlx = core_overlay.open_overlay_base(ov_dir, good_cfg, policy=core_overlay.POLICY_MLX)
            self.assertEqual([p.name for p in ob_mlx.shards], ["model-00001-of-00002.safetensors"])
            self.assertIn("model.norm.weight", ob_mlx.tensor_keys)
            self.assertNotIn("model.rogue.weight", ob_mlx.tensor_keys)

            # 2. Strict HF / vLLM policies still fail closed on missing pruned shards when model index is used!
            (bne / "non_expert_index.json").unlink()
            for strict_pol in (core_overlay.POLICY_HF, core_overlay.POLICY_VLLM):
                with self.assertRaises(FileNotFoundError):
                    core_overlay.open_overlay_base(ov_dir, good_cfg, policy=strict_pol)

            # 3. MLX policy errors never emit misleading UTQ_ALLOW_UNVERIFIED_BASE or UTQ_BASE_MODEL_DIR hints!
            with self.assertRaises(ValueError) as cm_pin:
                core_overlay.open_overlay_base(
                    ov_dir, {"base_weights_manifest_sha256": "0" * 64}, policy=core_overlay.POLICY_MLX
                )
            self.assertNotIn("UTQ_ALLOW_UNVERIFIED_BASE", str(cm_pin.exception))

            empty_ov = root / "ov_empty"
            empty_ov.mkdir()
            with self.assertRaises(ValueError) as cm_miss:
                core_overlay.open_overlay_base(empty_ov, good_cfg, policy=core_overlay.POLICY_MLX)
            self.assertNotIn("UTQ_BASE_MODEL_DIR", str(cm_miss.exception))

            sym_ov = root / "ov_sym"
            sym_ov.mkdir()
            os.symlink(str(bne), sym_ov / "base_weights")
            with self.assertRaises(ValueError) as cm_sym:
                core_overlay.open_overlay_base(sym_ov, good_cfg, policy=core_overlay.POLICY_MLX)
            self.assertNotIn("UTQ_BASE_MODEL_DIR", str(cm_sym.exception))

            # 4. Path traversal inside pruned index STILL fails closed under POLICY_MLX!
            (bne / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "model.norm.weight": "model-00001-of-00002.safetensors",
                        "evil.weight": "../escape.safetensors",
                    }
                }) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                core_overlay.list_overlay_base_shards(
                    bne, allow_pruned_index_shards=True, use_non_expert_index=False
                )

    def test_exclusive_temp_and_destination_symlink_guards_all_writers(self) -> None:
        import errno

        from utq._core import shard_prov

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            sentinel = root / "sentinel.txt"
            sentinel_orig = b"ORIGINAL_SENTINEL_CONTENT_DO_NOT_MODIFY\n"
            sentinel.write_bytes(sentinel_orig)

            out = root / "out"
            out.mkdir()
            src_bin = root / "src_shard.bin"
            src_bin.write_bytes(b"VALID_SHARD_BYTES_123456")

            # 1. Pre-existing destination symlink rejected across all 3 writers, leaving sentinel untouched
            dst_st = out / "model-utq-L000.safetensors"
            dst_ln = out / "pool-L000.safetensors"
            dst_tx = out / "pool-L000.safetensors.sha256"
            for dst in (dst_st, dst_ln, dst_tx):
                os.symlink(sentinel, dst)

            with self.assertRaises(ValueError):
                write_aligned_safetensors_streaming(
                    dst_st, [TensorWriteSpec("w", "BF16", [16], b"\x11" * 32)]
                )
            with self.assertRaises(ValueError):
                shard_prov.link_or_copy_atomic(src_bin, dst_ln)
            with self.assertRaises(ValueError):
                shard_prov.write_text_atomic(dst_tx, "tampered\n")
            self.assertEqual(sentinel.read_bytes(), sentinel_orig)

            # Symlinked parent directory also rejected across all 3 writers
            link_dir = root / "link_dir"
            os.symlink(out, link_dir)
            with self.assertRaises(ValueError):
                write_aligned_safetensors_streaming(
                    link_dir / "a.safetensors", [TensorWriteSpec("w", "BF16", [16], b"\x11" * 32)]
                )
            with self.assertRaises(ValueError):
                shard_prov.link_or_copy_atomic(src_bin, link_dir / "b.safetensors")
            with self.assertRaises(ValueError):
                shard_prov.write_text_atomic(link_dir / "c.sha256", "abc\n")
            self.assertEqual(sentinel.read_bytes(), sentinel_orig)

            # 2. Pre-existing predictable `.tmp.<pid>` symlink is never followed; sentinel untouched
            pid = os.getpid()
            for dst in (dst_st, dst_ln, dst_tx):
                dst.unlink()
                pred_tmp = dst.with_suffix(dst.suffix + f".tmp.{pid}")
                os.symlink(sentinel, pred_tmp)

            write_aligned_safetensors_streaming(
                dst_st, [TensorWriteSpec("w", "BF16", [16], b"\x22" * 32)]
            )
            shard_prov.write_text_atomic(dst_tx, "deadbeef  shard\n")
            # Test hardlink collision retry (first random token collides with symlink) AND EXDEV fallback copy
            colliding_tok = "0011223344556677"
            fresh_tok = "8899aabbccddeeff"
            os.symlink(sentinel, out / f".{dst_ln.name}.{colliding_tok}.tmp")
            with mock.patch.object(shard_prov.secrets, "token_hex", side_effect=[colliding_tok, fresh_tok]):
                shard_prov.link_or_copy_atomic(src_bin, dst_ln)
            self.assertEqual(dst_ln.read_bytes(), b"VALID_SHARD_BYTES_123456")
            self.assertEqual(sentinel.read_bytes(), sentinel_orig)

            dst_exdev = out / "exdev-L000.safetensors"
            os.symlink(sentinel, dst_exdev.with_suffix(dst_exdev.suffix + f".tmp.{pid}"))
            with mock.patch.object(shard_prov.os, "link", side_effect=OSError(errno.EXDEV, "cross-device")):
                shard_prov.link_or_copy_atomic(src_bin, dst_exdev)
            self.assertEqual(dst_exdev.read_bytes(), b"VALID_SHARD_BYTES_123456")
            self.assertEqual(dst_tx.read_text(encoding="utf-8"), "deadbeef  shard\n")
            self.assertEqual(sentinel.read_bytes(), sentinel_orig)

    def test_card_license_symlink_containment_blocks_escape_and_allows_hf_blob(self) -> None:
        from utq.card.license import _detect_license_spdx, _find_license_files

        apache_txt = "Apache License\nVersion 2.0, January 2004\n"
        mit_txt = (
            "MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
            "of this software.\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            outside_apache = root / "outside_apache.txt"
            outside_apache.write_text(apache_txt, encoding="utf-8")

            # 1. Escaping LICENSE symlink in empty dir cannot spoof apache-2.0
            spoof_only = root / "spoof_only"
            spoof_only.mkdir()
            os.symlink(outside_apache, spoof_only / "LICENSE")
            self.assertEqual(_find_license_files(spoof_only), [])
            self.assertEqual(_detect_license_spdx(spoof_only), "other")

            # 2. Escaping LICENSE_EXTRA symlink cannot alter real MIT LICENSE detection
            mixed = root / "mixed"
            mixed.mkdir()
            (mixed / "LICENSE").write_text(mit_txt, encoding="utf-8")
            os.symlink(outside_apache, mixed / "LICENSE_SPOOF")
            self.assertEqual([p.name for p in _find_license_files(mixed)], ["LICENSE"])
            self.assertEqual(_detect_license_spdx(mixed), "mit")

            # 3. Canonical HF Hub 1-hop snapshot blob LICENSE IS accepted
            repo = root / "hub" / "models--org--demo"
            blobs = repo / "blobs"
            snap = repo / "snapshots" / ("b" * 40)
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            (blobs / "licblob").write_text(apache_txt, encoding="utf-8")
            os.symlink(os.path.join("..", "..", "blobs", "licblob"), snap / "LICENSE")
            self.assertEqual([p.name for p in _find_license_files(snap)], ["LICENSE"])
            self.assertEqual(_detect_license_spdx(snap), "apache-2.0")

    def test_ancestor_symlink_nested_blocked_all_writers_and_macos_tmp_allowed(self) -> None:
        import errno
        import secrets
        import types

        from utq._core import shard_prov
        from utq.calibrate.hessians import save_pt_atomic
        from utq.card import generate_model_card
        from utq.eval.footprint import _write_text_atomic as eval_write_text_atomic
        from utq.pack import UTQ_MUL_CONST, finalize_utq_dir

        fake_torch = types.ModuleType("torch")
        fake_torch.save = lambda obj, fh: fh.write(repr(obj).encode("utf-8"))  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            base_dir = root / "base_ckpt"
            model_dir = root / "utq_ckpt"
            base_dir.mkdir()
            model_dir.mkdir()
            (base_dir / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
            (base_dir / "config.json").write_text(
                json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "num_hidden_layers": 1}),
                encoding="utf-8",
            )
            (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
            pfx = "model.layers.0.self_attn.q_proj"
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [
                    TensorWriteSpec(f"{pfx}.weight", "BF16", [32, 128], b"\x11" * (32 * 128 * 2)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * 256),
                ],
            )
            write_aligned_safetensors_streaming(
                model_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 32], b"\x01" * (16 * 32 * 4)),
                    TensorWriteSpec(f"{pfx}.scales", "F32", [32], b"\x00\x00\x80\x3f" * 32),
                    TensorWriteSpec(f"{pfx}.signs", "U32", [4], b"\x55" * 16),
                ],
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "format_version": "1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": "lsb_ring",
                    "layer_idx": "0",
                    "bpw_x2": "8",
                    "codebook_id": "2",
                },
            )
            finalize_utq_dir(model_dir, complete_from=base_dir, require_license=True)

            src_bin = root / "src.bin"
            src_bin.write_bytes(b"COPY_SOURCE_PAYLOAD")

            def _copy_exdev(dst: pathlib.Path) -> None:
                with mock.patch("os.link", side_effect=OSError(errno.EXDEV, "cross-device")):
                    shard_prov.link_or_copy_atomic(src_bin, dst)

            def _save_pt(dst: pathlib.Path) -> None:
                with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                    save_pt_atomic({"H": [1.0]}, dst)

            writers = {
                "safetensors": lambda p: write_aligned_safetensors_streaming(
                    p, [TensorWriteSpec("w", "BF16", [16], b"\x22" * 32)]
                ),
                "text": lambda p: shard_prov.write_text_atomic(p, "TEXT\n"),
                "hardlink": lambda p: shard_prov.link_or_copy_atomic(src_bin, p),
                "copy": _copy_exdev,
                "card": lambda p: generate_model_card(model_dir, repo_id="org/Probe-UTQ", out_path=p),
                "eval": lambda p: eval_write_text_atomic(p, "EVAL\n"),
                "pt": _save_pt,
                "json": lambda p: core_paths.write_json_atomic(p, {"ok": True}),
            }

            sentinel_orig = b"EXTERNAL_SENTINEL_UNTOUCHED"
            for name, writer_fn in writers.items():
                case_dir = root / f"case_{name}"
                out_dir = case_dir / "out"
                ext_dir = case_dir / "external"
                (ext_dir / "real").mkdir(parents=True)
                out_dir.mkdir(parents=True)
                os.symlink(ext_dir, out_dir / "link")
                sentinel = ext_dir / "real" / "payload"
                sentinel.write_bytes(sentinel_orig)

                # 1. Existing nested subdir beneath symlinked ancestor -> sentinel untouched
                with self.assertRaisesRegex(ValueError, "symlink"):
                    writer_fn(out_dir / "link" / "real" / "payload")
                self.assertEqual(sentinel.read_bytes(), sentinel_orig)

                # 2. Non-existent nested subdir beneath symlinked ancestor -> nested/ NEVER created inside victim
                with self.assertRaisesRegex(ValueError, "symlink"):
                    writer_fn(out_dir / "link" / "nested" / "payload")
                self.assertFalse((ext_dir / "nested").exists(), f"{name} created nested/ through symlink")

            # Explicit root containment mode rejects traversal & nested symlinks, allows clean subpaths
            out_r = root / "rooted_out"
            ext_r = root / "rooted_ext"
            out_r.mkdir()
            ext_r.mkdir()
            os.symlink(ext_r, out_r / "link")
            with self.assertRaisesRegex(ValueError, "symlink"):
                core_paths.assert_safe_output_file(out_r / "link" / "nested" / "x.txt", "root_test", root=out_r)
            self.assertFalse((ext_r / "nested").exists())
            with self.assertRaisesRegex(ValueError, "escapes output root"):
                core_paths.assert_safe_output_file(root / "outside.txt", "root_test", root=out_r)
            ok_r = core_paths.assert_safe_output_file(out_r / "sub" / "ok.txt", "root_test", root=out_r)
            self.assertEqual(ok_r, out_r / "sub" / "ok.txt")

        # macOS `/tmp/...` style top-level OS root symlinks succeed cleanly
        if sys.platform == "darwin":
            tok = secrets.token_hex(8)
            tmp_file = pathlib.Path(f"/tmp/utq_macos_tmp_{tok}.md")
            tmp_sub = pathlib.Path(f"/tmp/utq_macos_tmp_dir_{tok}")
            try:
                shard_prov.write_text_atomic(tmp_file, "ok-direct\n")
                self.assertEqual(tmp_file.read_text(encoding="utf-8"), "ok-direct\n")
                shard_prov.write_text_atomic(tmp_sub / "nested.md", "ok-nested\n")
                self.assertEqual((tmp_sub / "nested.md").read_text(encoding="utf-8"), "ok-nested\n")
            finally:
                tmp_file.unlink(missing_ok=True)
                if (tmp_sub / "nested.md").exists():
                    (tmp_sub / "nested.md").unlink(missing_ok=True)
                if tmp_sub.exists():
                    tmp_sub.rmdir()
        else:
            with (
                mock.patch.object(core_paths.sys, "platform", "darwin"),
                mock.patch.object(core_paths.os.path, "islink", side_effect=lambda p: str(p) == "/tmp"),
                mock.patch.object(core_paths.os.path, "realpath", side_effect=lambda p: "/private/tmp"),
            ):
                self.assertTrue(core_paths._is_macos_os_root_symlink(pathlib.Path("/tmp")))
                self.assertFalse(core_paths._is_macos_os_root_symlink(pathlib.Path("/tmp/sub")))

    def test_save_pt_atomic_passes_open_stream_and_rejects_tmp_swap(self) -> None:
        import types

        from utq.calibrate.hessians import save_pt_atomic

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td).resolve()
            victim = root / "victim.txt"
            victim.write_bytes(b"VICTIM_UNTOUCHED")
            dst_ok = root / "ok.pt"
            seen: list[object] = []

            def _ok_save(obj: object, target: object) -> None:
                seen.append(target)
                self.assertFalse(isinstance(target, (str, pathlib.Path)))
                self.assertTrue(hasattr(target, "write") and hasattr(target, "fileno"))
                target.write(b"PT:" + repr(obj).encode("utf-8"))  # type: ignore[attr-defined]

            fake_torch = types.ModuleType("torch")
            fake_torch.save = _ok_save  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                save_pt_atomic({"H": 1}, dst_ok)
            self.assertEqual(len(seen), 1)
            self.assertTrue(dst_ok.is_file() and not dst_ok.is_symlink())
            self.assertEqual(dst_ok.read_bytes(), b"PT:{'H': 1}")

            # Symlink swap on tmp_path during torch.save fails closed without touching victim
            dst_sym = root / "sym_swap.pt"

            def _swap_sym(_obj: object, target: object) -> None:
                tmp_p = pathlib.Path(target.name)  # type: ignore[attr-defined]
                target.write(b"ORIG_INODE")  # type: ignore[attr-defined]
                tmp_p.unlink()
                tmp_p.symlink_to(victim)

            fake_torch.save = _swap_sym  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaisesRegex(ValueError, "temporary file changed"):
                    save_pt_atomic({"H": 2}, dst_sym)
            self.assertEqual(victim.read_bytes(), b"VICTIM_UNTOUCHED")
            self.assertFalse(dst_sym.exists() or dst_sym.is_symlink())

            # Inode swap (replacement regular file) on tmp_path fails closed before os.replace
            dst_ino = root / "ino_swap.pt"

            def _swap_ino(_obj: object, target: object) -> None:
                tmp_p = pathlib.Path(target.name)  # type: ignore[attr-defined]
                target.write(b"ORIG_INODE")  # type: ignore[attr-defined]
                tmp_p.unlink()
                tmp_p.write_bytes(b"ROGUE_INODE")

            fake_torch.save = _swap_ino  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaisesRegex(ValueError, "temporary file changed"):
                    save_pt_atomic({"H": 3}, dst_ino)
            self.assertFalse(dst_ino.exists())

            # Substitution during the final destination revalidation must still be caught before os.replace
            import utq._core.paths as _paths_mod

            orig_validate = _paths_mod.assert_safe_output_file
            for variant in ("regular", "symlink"):
                dst_late = root / f"late_{variant}.pt"
                calls = [0]

                def _late_revalidate(p: pathlib.Path, ctx: str, **kw: object) -> pathlib.Path:
                    calls[0] += 1
                    if calls[0] == 2:
                        (tmp_f,) = list(root.glob(f".{dst_late.name}.*.tmp"))
                        tmp_f.unlink()
                        if variant == "regular":
                            tmp_f.write_bytes(b"LATE_SUB")
                        else:
                            tmp_f.symlink_to(victim)
                    return orig_validate(p, ctx, **kw)

                fake_torch.save = _ok_save  # type: ignore[attr-defined]
                with (
                    mock.patch.dict(sys.modules, {"torch": fake_torch}),
                    mock.patch.object(_paths_mod, "assert_safe_output_file", side_effect=_late_revalidate),
                ):
                    with self.assertRaisesRegex(ValueError, "temporary file changed"):
                        save_pt_atomic({"H": 4}, dst_late)
                self.assertEqual(victim.read_bytes(), b"VICTIM_UNTOUCHED")
                self.assertFalse(dst_late.exists() or dst_late.is_symlink())


if __name__ == "__main__":
    unittest.main()
