#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for symlink containment, content-bound reuse, strict verification, and finalization."""
from __future__ import annotations

import array
import hashlib
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.overlay import base_manifest_sha256, checkpoint_fingerprint, complete_base_manifest_sha256  # noqa: E402
from utq._core.shard import (  # noqa: E402
    copy_model_metadata_files,
    hessian_source_fingerprint,
    layer_weight_content_fingerprint,
    save_to_pool,
    try_resume_or_pool_shard,
)
from utq._core.shard_prov import ShardProvenance  # noqa: E402
from utq.allocate import shard_pool_key  # noqa: E402
from utq.card import generate_model_card, summarize_utq_dir  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    bundle_upstream_notices,
    finalize_utq_dir,
    inspect_utq_safetensors,
    verify_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.pack.notices import _copy_complete_metadata_files  # noqa: E402


def _make_base_and_utq_checkpoint(
    root: pathlib.Path,
    *,
    rate_x2: int = 8,
    cb_id: int = 2,
    weight_byte: int = 0x11,
    base_revision: str | None = "rev-pinned-001",
    complete: bool = True,
) -> tuple[pathlib.Path, pathlib.Path, str]:
    """Create a valid minimal base checkpoint + finalized UTQ checkpoint."""
    base_dir = root / "base_model"
    out_dir = root / "utq_model"
    base_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    (base_dir / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
    (base_dir / "config.json").write_text(
        json.dumps({
            "architectures": ["DemoForCausalLM"],
            "model_type": "demo",
            "num_hidden_layers": 1,
            "hidden_size": 128,
        }) + "\n",
        encoding="utf-8",
    )
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")

    pfx = "model.layers.0.self_attn.q_proj"
    w_bytes = bytes([weight_byte]) * (32 * 128 * 2)
    write_aligned_safetensors_streaming(
        base_dir / "model.safetensors",
        [
            TensorWriteSpec(f"{pfx}.weight", "BF16", [32, 128], w_bytes),
            TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * 256),
        ],
    )

    nw = 4 * rate_x2
    tw = array.array("I", [0x12345678] * (1 * 16 * nw)).tobytes()
    sr = array.array("f", [0.1] * 32).tobytes()
    su = array.array("I", [0x55AA55AA] * 4).tobytes()
    meta = {
        "schema_version": "utq.v1", "format": "utq.v1", "format_version": "1", "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER, "layer_idx": "0",
        "bpw_x2": str(rate_x2), "codebook_id": str(cb_id),
        "bpw_x2_map_json": json.dumps({pfx: rate_x2}, separators=(",", ":")),
        "codebook_map_json": json.dumps({pfx: cb_id}, separators=(",", ":")),
        "model_dir_name": base_dir.name, "model_fingerprint": checkpoint_fingerprint(base_dir),
        "weight_content_fp": layer_weight_content_fingerprint(base_dir, 0),
        "scope": "dense", "adapter": "hf_generic", "block_ldl": "8", "damp": "0.001",
        "shrink_alpha": "200.0", "warm_steps": "64", "seed": "0x55545131",
        "used_hessian": "true", "used_hessian_all": "true", "allow_no_hessian": "false",
        "hessian_mode": "dense", "hessian_fingerprint": "abcd1234abcd1234", "encoder_tag": "enc_test_001",
        "targets_json": json.dumps({pfx: {"used_hessian": True, "hessian_mode": "dense"}}, separators=(",", ":")),
    }
    write_aligned_safetensors_streaming(
        out_dir / "model-utq-L000.safetensors",
        [
            TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, nw], tw),
            TensorWriteSpec(f"{pfx}.scales", "F32", [32], sr),
            TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
        ],
        metadata=meta,
    )
    if complete:
        finalize_utq_dir(out_dir, complete_from=base_dir, base_revision=base_revision, require_license=True)
    else:
        finalize_utq_dir(out_dir, model_dir=base_dir, base_revision=base_revision, require_license=True)
    return base_dir, out_dir, pfx


class TestSymlinkContainmentAndAtomicMetadata(unittest.TestCase):
    def test_source_escape_symlink_rejected_across_metadata_copiers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            outside = root / "outside_secret.txt"
            outside.write_text("SECRET_OUTSIDE_CONTENT\n", encoding="utf-8")

            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()

            os.symlink(outside, src / "LICENSE")
            os.symlink(outside, src / "config.json")
            os.symlink(outside, src / "tokenizer.json")

            with self.assertRaises(FileNotFoundError):
                bundle_upstream_notices(src, dst)
            self.assertFalse((dst / "LICENSE").exists())

            copied_complete = _copy_complete_metadata_files(src, dst)
            self.assertEqual(copied_complete, [])
            self.assertFalse((dst / "config.json").exists())
            self.assertFalse((dst / "tokenizer.json").exists())

            copied_meta = copy_model_metadata_files(src, dst)
            self.assertEqual(copied_meta, [])
            self.assertFalse((dst / "config.json").exists())
            self.assertFalse((dst / "tokenizer.json").exists())

    def test_destination_symlink_rejected_and_external_target_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            victim = root / "victim.txt"
            victim.write_text("ORIGINAL_VICTIM_DATA\n", encoding="utf-8")

            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            (src / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (src / "config.json").write_text('{"model_type":"demo"}\n', encoding="utf-8")

            os.symlink(victim, dst / "LICENSE")
            with self.assertRaises(ValueError):
                bundle_upstream_notices(src, dst)
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL_VICTIM_DATA\n")

            os.symlink(victim, dst / "config.json")
            with self.assertRaises(ValueError):
                _copy_complete_metadata_files(src, dst)
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL_VICTIM_DATA\n")

            with self.assertRaises(ValueError):
                copy_model_metadata_files(src, dst)
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL_VICTIM_DATA\n")

            real_dst = root / "real_dst"
            real_dst.mkdir()
            link_dst = root / "link_dst"
            os.symlink(real_dst, link_dst)
            with self.assertRaises(ValueError):
                copy_model_metadata_files(src, link_dst)


class TestContentBoundReuseAndStrictHessianGuard(unittest.TestCase):
    def test_single_weight_byte_flip_invalidates_resume_and_pool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_a = root / "a" / "same_name"
            base_b = root / "b" / "same_name"
            base_a.mkdir(parents=True)
            base_b.mkdir(parents=True)

            pfx = "model.layers.0.self_attn.q_proj"
            cfg_txt = json.dumps({"model_type": "demo", "num_hidden_layers": 1, "hidden_size": 128}) + "\n"
            (base_a / "config.json").write_text(cfg_txt, encoding="utf-8")
            (base_b / "config.json").write_text(cfg_txt, encoding="utf-8")

            payload_a = bytearray(b"\x11" * (32 * 128 * 2))
            payload_b = bytearray(payload_a)
            payload_b[4096] ^= 0x01  # Flip 1 byte in weight payload; header/size/basename identical!

            write_aligned_safetensors_streaming(
                base_a / "model.safetensors",
                [TensorWriteSpec(f"{pfx}.weight", "BF16", [32, 128], bytes(payload_a))],
            )
            write_aligned_safetensors_streaming(
                base_b / "model.safetensors",
                [TensorWriteSpec(f"{pfx}.weight", "BF16", [32, 128], bytes(payload_b))],
            )

            # Structural O(header) fingerprint stays identical, while content digest changes!
            self.assertEqual(checkpoint_fingerprint(base_a), checkpoint_fingerprint(base_b))
            wfp_a = layer_weight_content_fingerprint(base_a, 0)
            wfp_b = layer_weight_content_fingerprint(base_b, 0)
            self.assertNotEqual(wfp_a, wfp_b)

            prov_a = ShardProvenance(
                expected_rx2=8, expected_cid=2, expected_proj_rates={pfx: 8}, expected_proj_cbs={pfx: 2},
                block_ldl=8, used_hessian=True, hessian_fingerprint="abcd1234abcd1234", seed=0x55545131,
                damp=1e-3, warm_steps=64, model_dir_name=base_a.name,
                model_fingerprint=checkpoint_fingerprint(base_a), scope="dense", adapter="hf_generic",
                encoder_tag="enc_1", shrink_alpha=200.0, weight_content_fp=wfp_a,
            )
            prov_b = ShardProvenance(
                expected_rx2=8, expected_cid=2, expected_proj_rates={pfx: 8}, expected_proj_cbs={pfx: 2},
                block_ldl=8, used_hessian=True, hessian_fingerprint="abcd1234abcd1234", seed=0x55545131,
                damp=1e-3, warm_steps=64, model_dir_name=base_b.name,
                model_fingerprint=checkpoint_fingerprint(base_b), scope="dense", adapter="hf_generic",
                encoder_tag="enc_1", shrink_alpha=200.0, weight_content_fp=wfp_b,
            )
            self.assertNotEqual(
                prov_a.pool_key(0, pool_key_fn=shard_pool_key),
                prov_b.pool_key(0, pool_key_fn=shard_pool_key),
            )

            out_dir, pool_dir = root / "out", root / "pool"
            out_dir.mkdir()
            pool_dir.mkdir()
            shard_p = out_dir / "model-utq-L000.safetensors"
            tw = array.array("I", [0x11223344] * (1 * 16 * 32)).tobytes()
            sr, su = array.array("f", [0.1] * 32).tobytes(), array.array("I", [0x55AA55AA] * 4).tobytes()
            meta_a = prov_a.build_metadata(
                layer_idx=0, format_version=UTQ_FORMAT_VERSION, mul_const=UTQ_MUL_CONST, bit_order=UTQ_BIT_ORDER,
                hessian_mode="dense", cb_map={pfx: 2}, rate_map_proj={pfx: 8},
                target_stats=[{"target": pfx, "used_hessian": True, "hessian_mode": "dense"}],
                orig_shapes={}, su_aliases={},
            )
            write_aligned_safetensors_streaming(
                shard_p,
                [TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 32], tw),
                 TensorWriteSpec(f"{pfx}.scales", "F32", [32], sr),
                 TensorWriteSpec(f"{pfx}.signs", "U32", [4], su)],
                metadata=meta_a,
            )
            save_to_pool(
                shard_p, prov_a.pool_shard_path(pool_dir, 0, pool_key_fn=shard_pool_key),
                inspect_fn=inspect_utq_safetensors,
            )

            # Same weights -> local resume hits; flipped weight byte -> BOTH resume and pool miss!
            common_kw = {
                "layer_idx": 0, "resume": True, "pool_dir": pool_dir,
                "verify_fn": verify_utq_safetensors, "inspect_fn": inspect_utq_safetensors,
                "pool_key_fn": shard_pool_key,
            }
            self.assertEqual(try_resume_or_pool_shard(shard_p, prov=prov_a, **common_kw), "resume")
            self.assertIsNone(try_resume_or_pool_shard(shard_p, prov=prov_b, **common_kw))
            out_b = root / "out_b" / "model-utq-L000.safetensors"
            out_b.parent.mkdir()
            self.assertEqual(try_resume_or_pool_shard(out_b, prov=prov_a, **common_kw), "pool")
            out_b2 = root / "out_b2" / "model-utq-L000.safetensors"
            out_b2.parent.mkdir()
            self.assertIsNone(try_resume_or_pool_shard(out_b2, prov=prov_b, **common_kw))

    def test_hessian_full_file_digest_detects_interior_byte_flip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hdir = pathlib.Path(td)
            hp = hdir / "layer_000.pt"
            # 384 KiB file: flip 1 byte at offset 100 KiB (strictly outside 64 KiB head/mid/tail windows)
            buf = bytearray(384 * 1024)
            hp.write_bytes(bytes(buf))
            fp1 = hessian_source_fingerprint(hdir, 0, 200.0)
            buf[100 * 1024] ^= 0x80
            hp.write_bytes(bytes(buf))
            fp2 = hessian_source_fingerprint(hdir, 0, 200.0)
            self.assertNotEqual(fp1, fp2)

    def test_rtn_fallback_shard_rejected_by_strict_hessian_resume_and_pool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pfx = "model.layers.0.self_attn.q_proj"
            pool_dir = root / "pool"
            pool_dir.mkdir()
            shard_p = root / "model-utq-L000.safetensors"

            # Permissive run produced an RTN fallback shard (one target fell back -> used_hessian_all=false)
            prov_fallback = ShardProvenance(
                expected_rx2=8, expected_cid=2, expected_proj_rates={pfx: 8}, expected_proj_cbs={pfx: 2},
                block_ldl=8, used_hessian=True, hessian_fingerprint="abcd1234abcd1234", seed=0x55545131,
                damp=1e-3, warm_steps=64, model_dir_name="demo", model_fingerprint="0123456789abcdef",
                scope="dense", adapter="hf_generic", encoder_tag="enc_1", shrink_alpha=200.0,
                weight_content_fp="deadbeefcafebabe", allow_no_hessian=True,
            )
            meta_fb = prov_fallback.build_metadata(
                layer_idx=0,
                format_version=UTQ_FORMAT_VERSION,
                mul_const=UTQ_MUL_CONST,
                bit_order=UTQ_BIT_ORDER,
                hessian_mode="none",
                cb_map={pfx: 2},
                rate_map_proj={pfx: 8},
                target_stats=[{"target": pfx, "used_hessian": False, "hessian_mode": "none"}],
                orig_shapes={},
                su_aliases={},
            )
            self.assertEqual(meta_fb["used_hessian"], "false")
            self.assertEqual(meta_fb["used_hessian_all"], "false")

            tw = array.array("I", [0x11223344] * (1 * 16 * 32)).tobytes()
            sr = array.array("f", [0.1] * 32).tobytes()
            su = array.array("I", [0x55AA55AA] * 4).tobytes()
            write_aligned_safetensors_streaming(
                shard_p,
                [
                    TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 32], tw),
                    TensorWriteSpec(f"{pfx}.scales", "F32", [32], sr),
                    TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
                ],
                metadata=meta_fb,
            )

            prov_strict = ShardProvenance(
                expected_rx2=8,
                expected_cid=2,
                expected_proj_rates={pfx: 8},
                expected_proj_cbs={pfx: 2},
                block_ldl=8,
                used_hessian=True,
                hessian_fingerprint="abcd1234abcd1234",
                seed=0x55545131,
                damp=1e-3,
                warm_steps=64,
                model_dir_name="demo",
                model_fingerprint="0123456789abcdef",
                scope="dense",
                adapter="hf_generic",
                encoder_tag="enc_1",
                shrink_alpha=200.0,
                weight_content_fp="deadbeefcafebabe",
                allow_no_hessian=False,
            )
            # Even if copied directly into the strict pool slot with valid sha256, strict run MUST reject it!
            pool_slot = prov_strict.pool_shard_path(pool_dir, 0, pool_key_fn=shard_pool_key)
            save_to_pool(shard_p, pool_slot, inspect_fn=inspect_utq_safetensors)
            self.assertFalse(prov_strict.matches_shard(shard_p, verify_fn=verify_utq_safetensors))
            self.assertIsNone(
                try_resume_or_pool_shard(
                    shard_p,
                    prov=prov_strict,
                    layer_idx=0,
                    resume=True,
                    pool_dir=pool_dir,
                    verify_fn=verify_utq_safetensors,
                    inspect_fn=inspect_utq_safetensors,
                    pool_key_fn=shard_pool_key,
                )
            )

            # Even if tampered to claim used_hessian="true" while targets_json shows fallback, reject!
            tampered_meta = dict(meta_fb)
            tampered_meta["used_hessian"] = "true"
            tampered_meta["used_hessian_all"] = "true"
            tampered_meta["hessian_mode"] = "dense"
            self.assertFalse(prov_strict.matches_metadata(tampered_meta))

            # Verify runner fails closed BEFORE resume/pool lookup when strict hessian file is missing
            from utq.pipeline import QuantizeConfig, quantize_model

            base_dir = root / "base"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"model_type":"demo","num_hidden_layers":1,"hidden_size":128}\n')
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [TensorWriteSpec(f"{pfx}.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2))],
            )
            empty_hdir = root / "empty_hessians"
            empty_hdir.mkdir()
            fake_torch = mock.MagicMock()
            fake_torch.cuda.device_count.return_value = 1
            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch}),
                mock.patch("utq.pipeline.runner.try_resume_or_pool_shard") as m_resume,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "Missing required Hessian file"):
                    quantize_model(
                        QuantizeConfig(
                            model_dir=base_dir,
                            out_dir=root / "strict_out",
                            bpw_spec="4.0",
                            gpus=[0],
                            hessian_dir=empty_hdir,
                            allow_no_hessian=False,
                            require_license=False,
                        )
                    )
                m_resume.assert_not_called()


class TestStrictDirectoryAndShardVerification(unittest.TestCase):
    def test_negative_directory_and_card_invariants_fail_closed(self) -> None:
        # 1. Empty complete index (weight_map == {}) rejected by BOTH verify_utq_dir and utq card
        with tempfile.TemporaryDirectory() as td:
            _, out_dir, _ = _make_base_and_utq_checkpoint(pathlib.Path(td))
            idx_p = out_dir / "model.safetensors.index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            idx_obj["weight_map"] = {}
            idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                verify_utq_dir(out_dir)
            with self.assertRaises(ValueError):
                summarize_utq_dir(out_dir)
            with self.assertRaises(ValueError):
                generate_model_card(out_dir, repo_id="org/Demo-UTQ")

        # 2. Missing complete provenance (base_revision / base_manifest_sha256 / shard_sha256)
        for field in ("base_revision", "base_manifest_sha256", "shard_sha256"):
            with tempfile.TemporaryDirectory() as td:
                _, out_dir, _ = _make_base_and_utq_checkpoint(pathlib.Path(td))
                cfg_p = out_dir / "utq_config.json"
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                del cfg[field]
                cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field):
                    verify_utq_dir(out_dir)

        # 3. Missing overlay index + mismatched mode flags (is_complete, utq_quantized_shards_only, packaging_mode)
        with tempfile.TemporaryDirectory() as td:
            _, ov_dir, _ = _make_base_and_utq_checkpoint(pathlib.Path(td), complete=False)
            (ov_dir / "model.safetensors.index.json").unlink()
            with self.assertRaisesRegex(ValueError, "model.safetensors.index.json"):
                verify_utq_dir(ov_dir)

        with tempfile.TemporaryDirectory() as td:
            _, out_dir, _ = _make_base_and_utq_checkpoint(pathlib.Path(td))
            cfg_p = out_dir / "utq_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["is_complete"] = False
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "is_complete"):
                verify_utq_dir(out_dir)

        with tempfile.TemporaryDirectory() as td:
            _, out_dir, _ = _make_base_and_utq_checkpoint(pathlib.Path(td))
            idx_p = out_dir / "model.safetensors.index.json"
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            del idx_obj["metadata"]["utq_quantized_shards_only"]
            idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "utq_quantized_shards_only"):
                verify_utq_dir(out_dir)

        # 4. Changed tensor kind & invented [1, 1] trim
        with tempfile.TemporaryDirectory() as td:
            _, out_dir, pfx = _make_base_and_utq_checkpoint(pathlib.Path(td))
            cfg_p = out_dir / "utq_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["tensors"][pfx]["kind"] = "embedding"
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest kind"):
                verify_utq_dir(out_dir)

        with tempfile.TemporaryDirectory() as td:
            _, out_dir, pfx = _make_base_and_utq_checkpoint(pathlib.Path(td))
            cfg_p = out_dir / "utq_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["tensors"][pfx]["orig_shape"] = [1, 1]
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "orig_shapes_json"):
                verify_utq_dir(out_dir)

        # 5. Unindexed extra shard & omitted tensor in weight_map
        with tempfile.TemporaryDirectory() as td:
            _, out_dir, _ = _make_base_and_utq_checkpoint(pathlib.Path(td))
            write_aligned_safetensors_streaming(
                out_dir / "extra-orphan.safetensors",
                [TensorWriteSpec("orphan.weight", "BF16", [16], b"\x00" * 32)],
            )
            with self.assertRaisesRegex(ValueError, "unindexed shard"):
                verify_utq_dir(out_dir)

    def test_shard_verifier_rejects_passthrough_with_trellis_unknown_schema_and_float_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pfx = "model.layers.0.self_attn.q_proj"
            tw = array.array("I", [0x11223344] * (1 * 16 * 32)).tobytes()
            sr = array.array("f", [0.1] * 32).tobytes()
            su = array.array("I", [0x55AA55AA] * 4).tobytes()
            specs = [
                TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 32], tw),
                TensorWriteSpec(f"{pfx}.scales", "F32", [32], sr),
                TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
            ]
            base_meta = {
                "schema_version": "utq.v1",
                "format": "utq.v1",
                "format_version": "1",
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "bpw_x2": "8",
                "codebook_id": "2",
            }

            # Quantized shard labeled passthrough
            pt_bad = root / "pt_bad.safetensors"
            write_aligned_safetensors_streaming(pt_bad, specs, metadata={**base_meta, "utq_role": "passthrough"})
            with self.assertRaisesRegex(ValueError, "utq_role='passthrough'"):
                verify_utq_safetensors(pt_bad, strict_utq=False)

            # Unknown shard schema_version
            bad_schema = root / "bad_schema.safetensors"
            write_aligned_safetensors_streaming(bad_schema, specs, metadata={**base_meta, "schema_version": "utq.v99"})
            with self.assertRaisesRegex(ValueError, "unsupported schema_version"):
                verify_utq_safetensors(bad_schema, strict_utq=True)

            # Non-int (float) data_offsets
            float_off = root / "float_off.safetensors"
            hdr_bytes = json.dumps({
                "__metadata__": {"utq_role": "passthrough"},
                "x": {"dtype": "F32", "shape": [4], "data_offsets": [0.0, 16.0]},
            }).encode("utf-8")
            float_off.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * 16))
            with self.assertRaisesRegex(ValueError, "invalid data_offsets"):
                verify_utq_safetensors(float_off, strict_utq=False)


class TestFinalizeProvenanceAndBaseIdentity(unittest.TestCase):
    def test_refinalize_preserves_provenance_without_digest_churn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, out_dir, _ = _make_base_and_utq_checkpoint(
                pathlib.Path(td),
                base_revision="commit-abc123def456",
                complete=True,
            )
            cfg_p = out_dir / "utq_config.json"
            cfg1 = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg1["source_model_id"] = "org/Upstream-Demo"
            cfg_p.write_text(json.dumps(cfg1, indent=2), encoding="utf-8")

            finalize_utq_dir(out_dir, require_license=True)
            cfg2 = json.loads(cfg_p.read_text(encoding="utf-8"))
            self.assertEqual(cfg2["base_revision"], "commit-abc123def456")
            self.assertEqual(cfg2["base_manifest_sha256"], cfg1["base_manifest_sha256"])
            self.assertEqual(cfg2["source_model_id"], "org/Upstream-Demo")
            verify_utq_dir(out_dir, verify_hashes=True)

    def test_finalize_rejects_mismatched_base_identity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _, out_dir, _ = _make_base_and_utq_checkpoint(root / "orig", complete=False)
            other_base, _, _ = _make_base_and_utq_checkpoint(root / "other", weight_byte=0x22, complete=False)
            # Change other_base config so its header fingerprint differs from orig
            (other_base / "config.json").write_text(
                json.dumps({"architectures": ["OtherLM"], "model_type": "other", "num_hidden_layers": 1}) + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(base_manifest_sha256(root / "orig/base_model"), base_manifest_sha256(other_base))
            with self.assertRaisesRegex(ValueError, "Base checkpoint identity mismatch"):
                finalize_utq_dir(out_dir, complete_from=other_base, require_license=True)

    def test_finalize_config_only_fallback_matches_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _, out_dir, _ = _make_base_and_utq_checkpoint(root, complete=True)
            # Remove existing utq_config.json and replace config.json with pre-stamp raw config
            (out_dir / "utq_config.json").unlink()
            raw_cfg = json.dumps({"architectures": ["DemoForCausalLM"], "model_type": "demo", "num_hidden_layers": 1})
            raw_cfg_bytes = (raw_cfg + "\n").encode("utf-8")
            (out_dir / "config.json").write_bytes(raw_cfg_bytes)
            pt_sha = hashlib.sha256((out_dir / "model-utq-passthrough.safetensors").read_bytes()).hexdigest()
            expected_h_hdr = hashlib.sha256(b"config.json\x00" + raw_cfg_bytes).hexdigest()
            expected_bsha = complete_base_manifest_sha256(
                expected_h_hdr, {"model-utq-passthrough.safetensors": pt_sha}
            )

            finalize_utq_dir(out_dir, require_license=True)
            cfg = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["base_manifest_sha256"], expected_bsha)
            self.assertEqual(cfg["base_revision"], f"sha256:{expected_bsha[:16]}")
            verify_utq_dir(out_dir, verify_hashes=True)

    def test_finalize_rejects_single_weight_byte_flip_before_writing_license(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            orig_base, out_dir, pfx = _make_base_and_utq_checkpoint(root / "orig", weight_byte=0x11, complete=False)
            # Stamp sentinel pre-existing LICENSE in out_dir and create wrong_base with identical header/size/basename
            sentinel_lic = "ORIGINAL_OUT_DIR_LICENSE_SENTINEL\n"
            (out_dir / "LICENSE").write_text(sentinel_lic, encoding="utf-8")

            wrong_base = root / "wrong" / orig_base.name
            wrong_base.mkdir(parents=True)
            (wrong_base / "LICENSE").write_text("WRONG_BASE_OVERWRITE_LICENSE\n", encoding="utf-8")
            (wrong_base / "config.json").write_bytes((orig_base / "config.json").read_bytes())
            (wrong_base / "tokenizer.json").write_bytes((orig_base / "tokenizer.json").read_bytes())
            flipped_w = bytearray(b"\x11" * (32 * 128 * 2))
            flipped_w[2048] ^= 0x01
            write_aligned_safetensors_streaming(
                wrong_base / "model.safetensors",
                [
                    TensorWriteSpec(f"{pfx}.weight", "BF16", [32, 128], bytes(flipped_w)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * 256),
                ],
            )
            # Identical structural header digest, but weight_content_fp differs -> rejected BEFORE LICENSE write!
            self.assertEqual(base_manifest_sha256(orig_base), base_manifest_sha256(wrong_base))
            with self.assertRaisesRegex(ValueError, "weight content mismatch"):
                finalize_utq_dir(out_dir, complete_from=wrong_base, require_license=True)
            self.assertEqual((out_dir / "LICENSE").read_text(encoding="utf-8"), sentinel_lic)
            self.assertFalse((out_dir / "model-utq-passthrough.safetensors").exists())

            # Header-mismatched base also leaves pre-existing LICENSE untouched
            (wrong_base / "config.json").write_text(json.dumps({"model_type": "other"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Base checkpoint identity mismatch"):
                finalize_utq_dir(out_dir, complete_from=wrong_base, require_license=True)
            self.assertEqual((out_dir / "LICENSE").read_text(encoding="utf-8"), sentinel_lic)

    def test_aux_embed_and_lm_head_resume_invalidated_by_single_weight_byte_flip(self) -> None:
        from types import SimpleNamespace

        from utq import embed_head as head_embed

        def _fake_aux_q(item: dict[str, object], _enc: object) -> SimpleNamespace:
            v, d = item["orig_shape"]  # type: ignore[misc]
            pad_v = ((int(v) + 31) // 32) * 32
            pad_d = ((int(d) + 127) // 128) * 128
            rx2 = int(item["bpw_x2"])  # type: ignore[arg-type]
            return SimpleNamespace(
                trellis_i32=array.array("I", [0x11223344] * ((pad_v // 32) * (pad_d // 8) * (4 * rx2))).tobytes(),
                s_row_eff_f32=array.array("f", [0.1] * pad_v).tobytes(),
                su_i32=array.array("I", [0x55AA55AA] * (pad_d // 32)).tobytes(),
                orig_shape=[int(v), int(d)],
                padded_shape=[pad_v, pad_d],
                rate_x2=rx2,
                cb_id=int(item["codebook_id"]),  # type: ignore[arg-type]
                snr_db=30.0,
                h_err_pct=0.05,
                tb_closed=10,
                tb_fallback=0,
            )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "aux_base"
            out_dir = root / "aux_out"
            base_dir.mkdir()
            out_dir.mkdir()
            (base_dir / "config.json").write_text(
                json.dumps({"model_type": "demo", "tie_word_embeddings": False, "num_hidden_layers": 1}) + "\n",
                encoding="utf-8",
            )
            emb_buf = bytearray(b"\x10" * (40 * 128 * 2))
            head_buf = bytearray(b"\x20" * (40 * 128 * 2))
            w_path = base_dir / "model.safetensors"

            def _write_base() -> None:
                write_aligned_safetensors_streaming(
                    w_path,
                    [
                        TensorWriteSpec("model.embed_tokens.weight", "BF16", [40, 128], bytes(emb_buf)),
                        TensorWriteSpec("lm_head.weight", "BF16", [40, 128], bytes(head_buf)),
                    ],
                )

            _write_base()
            kw = dict(
                model_dir=base_dir,
                out_dir=out_dir,
                embed_rate="4.0",
                lm_head_rate="5.0",
                allow_no_hessian=True,
                resume=True,
                encoder_tag="enc_aux_01",
                _quantize_fn=_fake_aux_q,
            )
            r0 = head_embed.quantize_embed_and_lm_head(**kw)
            self.assertFalse(r0["embed"]["resumed"])
            self.assertFalse(r0["lm_head"]["resumed"])

            # Unmodified weights -> both resume cleanly
            r1 = head_embed.quantize_embed_and_lm_head(**kw)
            self.assertTrue(r1["embed"]["resumed"])
            self.assertTrue(r1["lm_head"]["resumed"])

            # Flip 1 byte in embed_tokens only (header/size/basename identical) -> embed invalidates, lm_head resumes
            emb_buf[512] ^= 0x01
            _write_base()
            r2 = head_embed.quantize_embed_and_lm_head(**kw)
            self.assertFalse(r2["embed"]["resumed"])
            self.assertTrue(r2["lm_head"]["resumed"])

            # Flip 1 byte in lm_head only -> lm_head invalidates, embed resumes
            head_buf[777] ^= 0x01
            _write_base()
            r3 = head_embed.quantize_embed_and_lm_head(**kw)
            self.assertTrue(r3["embed"]["resumed"])
            self.assertFalse(r3["lm_head"]["resumed"])

    def test_aux_shard_omitting_optional_maps_rejects_flipped_base_before_license(self) -> None:
        from utq._core.paths import read_safetensors_header
        from utq._core.shard import tensor_weight_content_fingerprint
        from utq.pack.finalize_checks import _validate_base_identity

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir, out_dir, _ = _make_base_and_utq_checkpoint(root / "orig", complete=False)
            (base_dir / "config.json").write_text(
                json.dumps({"architectures": ["DemoForCausalLM"], "model_type": "demo", "num_hidden_layers": 1,
                            "tie_word_embeddings": False}) + "\n", encoding="utf-8",
            )
            emb_b, head_b = bytearray(b"\x10" * (32 * 128 * 2)), bytearray(b"\x20" * (32 * 128 * 2))
            write_aligned_safetensors_streaming(
                base_dir / "aux.safetensors",
                [TensorWriteSpec("model.embed_tokens.weight", "BF16", [32, 128], bytes(emb_b)),
                 TensorWriteSpec("lm_head.weight", "BF16", [32, 128], bytes(head_b))],
            )
            (base_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model.safetensors", "model.norm.weight": "model.safetensors",
                "model.embed_tokens.weight": "aux.safetensors", "lm_head.weight": "aux.safetensors",
            }}), encoding="utf-8")
            # Refresh L000 model_fingerprint + write embed/lm_head shards WITHOUT optional map metadata!
            fp_base = checkpoint_fingerprint(base_dir)
            l0_p = out_dir / "model-utq-L000.safetensors"
            h0, d0, _ = read_safetensors_header(l0_p)
            h0["__metadata__"]["model_fingerprint"] = fp_base
            raw0 = json.dumps(h0, separators=(",", ":")).encode("utf-8")
            with l0_p.open("r+b") as f:
                f.seek(8)
                f.write(raw0.ljust(d0 - 8, b" "))
            tw = array.array("I", [0x12345678] * (16 * 32)).tobytes()
            sr, su = array.array("f", [0.1] * 32).tobytes(), array.array("I", [0x55AA55AA] * 4).tobytes()
            for tag, pfx, wkey in (("embed", "model.embed_tokens", "model.embed_tokens.weight"),
                                   ("lm_head", "lm_head", "lm_head.weight")):
                write_aligned_safetensors_streaming(
                    out_dir / f"model-utq-{tag}.safetensors",
                    [TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 32], tw),
                     TensorWriteSpec(f"{pfx}.scales", "F32", [32], sr),
                     TensorWriteSpec(f"{pfx}.signs", "U32", [4], su)],
                    metadata={
                        "schema_version": "utq.v1", "format": "utq.v1", "format_version": "1",
                        "min_reader_version": "1", "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                        "bit_order": UTQ_BIT_ORDER, "bpw_x2": "8", "codebook_id": "2",
                        "model_dir_name": base_dir.name, "model_fingerprint": fp_base,
                        "encoder_tag": "enc_test_001", "utq_role": tag,
                        "weight_content_fp": tensor_weight_content_fingerprint(base_dir, wkey),
                    },
                )
            sentinel = "SENTINEL_LICENSE_KEEP\n"
            (out_dir / "LICENSE").write_text(sentinel, encoding="utf-8")

            # Flip 1 byte in aux.safetensors (embed or lm_head); header digest stays identical
            for flip_which in ("embed", "lm_head"):
                bad_base = root / f"bad_{flip_which}" / base_dir.name
                bad_base.mkdir(parents=True)
                for fn in ("config.json", "tokenizer.json", "model.safetensors", "model.safetensors.index.json"):
                    (bad_base / fn).write_bytes((base_dir / fn).read_bytes())
                (bad_base / "LICENSE").write_text("WRONG_OVERWRITE_LICENSE\n", encoding="utf-8")
                eb, hb = bytearray(emb_b), bytearray(head_b)
                (eb if flip_which == "embed" else hb)[1024] ^= 0x01
                write_aligned_safetensors_streaming(
                    bad_base / "aux.safetensors",
                    [TensorWriteSpec("model.embed_tokens.weight", "BF16", [32, 128], bytes(eb)),
                     TensorWriteSpec("lm_head.weight", "BF16", [32, 128], bytes(hb))],
                )
                self.assertEqual(base_manifest_sha256(base_dir), base_manifest_sha256(bad_base))
                with self.assertRaisesRegex(ValueError, "weight content mismatch"):
                    finalize_utq_dir(out_dir, complete_from=bad_base, require_license=True)
                self.assertEqual((out_dir / "LICENSE").read_text(encoding="utf-8"), sentinel)

            # Unresolvable or non-hex sentinel ('missing') weight_content_fp fails closed
            with self.assertRaisesRegex(ValueError, "Cannot resolve base source weight tensor"):
                _validate_base_identity(
                    base_src_dir=base_dir, inferred_meta={},
                    utq_shard_records=[("model-utq-aux.safetensors", {"weight_content_fp": "deadbeef12345678"}, None)],
                    shard_tensor_keys_by_name={"model-utq-aux.safetensors": ()},
                )
            for bad_wfp in ("missing", "", "   "):
                with self.assertRaisesRegex(ValueError, "Invalid recorded weight_content_fp"):
                    _validate_base_identity(
                        base_src_dir=base_dir, inferred_meta={},
                        utq_shard_records=[("model-utq-aux.safetensors", {"weight_content_fp": bad_wfp}, None)],
                        shard_tensor_keys_by_name={"model-utq-aux.safetensors": ("lm_head.trellis",)},
                    )

            # Matching base passes even with optional maps omitted
            finalize_utq_dir(out_dir, complete_from=base_dir, require_license=True)
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)


if __name__ == "__main__":
    unittest.main()
