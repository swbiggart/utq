#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `tools/repack_wire_names.py` (stdlib-only header-repack migration)."""
from __future__ import annotations

import array
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (str(UTQ_ROOT / "python"), str(UTQ_ROOT / "reference"), str(UTQ_ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import repack_wire_names as rwn  # noqa: E402
import utq_decode_ref as uref  # noqa: E402
from utq._core.overlay import complete_base_manifest_sha256  # noqa: E402
from utq._core.paths import read_safetensors_header  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)


def _u32_bytes(vals: list[int]) -> bytes:
    a = array.array("I", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _f32_bytes(vals: list[float]) -> bytes:
    a = array.array("f", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


class TestRepackWireNames(unittest.TestCase):
    def test_repack_complete_checkpoint_bit_exact_and_strict_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src = root / "old_ckpt"
            dst = root / "new_ckpt"
            src.mkdir()

            pq = "model.layers.0.self_attn.q_proj"
            pk = "model.layers.0.self_attn.k_proj"
            rx2, cid = 8, 2
            N, K, nw = 32, 128, 4 * rx2
            tshape = [N // 32, K // 8, nw]

            tw_q = _u32_bytes([(0x13579BDF + i * 2654435761) & 0xFFFFFFFF for i in range(16 * nw)])
            tw_k = _u32_bytes([(0x2468ACE1 + i * 2246822519) & 0xFFFFFFFF for i in range(16 * nw)])
            sr_q = _f32_bytes([0.12 + 0.003 * i for i in range(N)])
            sr_k = _f32_bytes([0.09 + 0.004 * i for i in range(N)])
            su_q = _u32_bytes([0xA5A55A5A, 0x3C3CC3C3, 0xF00FF00F, 0x0FF00FF0])

            # 1. Write legacy-wire UTQ shard
            utq_shard = src / "model-utq-L000.safetensors"
            write_aligned_safetensors_streaming(
                utq_shard,
                [
                    TensorWriteSpec(f"{pq}.trellis", "U32", tshape, tw_q),
                    TensorWriteSpec(f"{pq}.s_row", "F32", [N], sr_q),
                    TensorWriteSpec(f"{pq}.s_u", "U32", [K // 32], su_q),
                    TensorWriteSpec(f"{pk}.trellis", "U32", tshape, tw_k),
                    TensorWriteSpec(f"{pk}.s_row", "F32", [N], sr_k),
                ],
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "format_version": "1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "rate_x2": str(rx2),
                    "codebook_id": str(cid),
                    "rate_map_json": json.dumps({pq: rx2, pk: rx2}, separators=(",", ":")),
                    "codebook_map_json": json.dumps({pq: cid, pk: cid}, separators=(",", ":")),
                    "s_u_alias_json": json.dumps({pk: f"{pq}.s_u"}, separators=(",", ":")),
                    "s_u_dtype": "packed_1bit_u32",
                    "s_row_scale_factor": "128.0",
                    "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_su"], separators=(",", ":")),
                    "targets_json": json.dumps([{"prefix": pq, "rate_x2": rx2, "cb_id": cid}], separators=(",", ":")),
                },
            )

            # 2. Write passthrough shard + complete metadata files
            pt_shard = src / "model-utq-passthrough.safetensors"
            write_aligned_safetensors_streaming(
                pt_shard,
                [TensorWriteSpec("model.norm.weight", "F32", [K], _f32_bytes([1.0] * K))],
                metadata={"utq_role": "passthrough"},
            )
            cfg_bytes = json.dumps({"model_type": "qwen3", "hidden_size": K}).encode("utf-8")
            (src / "config.json").write_bytes(cfg_bytes)
            (src / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
            (src / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

            utq_sha = hashlib.sha256(utq_shard.read_bytes()).hexdigest()
            pt_sha = hashlib.sha256(pt_shard.read_bytes()).hexdigest()
            h_hdr = hashlib.sha256(b"config.json\x00" + cfg_bytes).hexdigest()
            b_sha = complete_base_manifest_sha256(h_hdr, {pt_shard.name: pt_sha})

            (src / "model.safetensors.index.json").write_text(
                json.dumps({
                    "metadata": {
                        "total_size": utq_shard.stat().st_size + pt_shard.stat().st_size,
                        "packaging_mode": "complete",
                        "utq_quantized_shards_only": False,
                    },
                    "weight_map": {
                        f"{pq}.trellis": utq_shard.name,
                        f"{pq}.s_row": utq_shard.name,
                        f"{pq}.s_u": utq_shard.name,
                        f"{pk}.trellis": utq_shard.name,
                        f"{pk}.s_row": utq_shard.name,
                        "model.norm.weight": pt_shard.name,
                    },
                }),
                encoding="utf-8",
            )
            (src / "utq_config.json").write_text(
                json.dumps({
                    "schema_version": "utq.v1",
                    "min_reader_version": 1,
                    "packaging_mode": "complete",
                    "required_features": ["lsb_ring", "packed_1bit_u32_su"],
                    "format": "utq.v1",
                    "format_version": 1,
                    "bit_order": UTQ_BIT_ORDER,
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "tile_shape": "32x8",
                    "tail_bite": True,
                    "hadamard_block": 128,
                    "rot_out": False,
                    "s_u_dtype": "packed_1bit_u32",
                    "s_row_scale_factor": 128.0,
                    "codebooks": {"0": "wrl128_i8", "1": "wrl512_i8", "2": "wrl1024_i8"},
                    "base_revision": f"sha256:{b_sha[:16]}",
                    "base_manifest_sha256": b_sha,
                    "passthrough_shards": [pt_shard.name],
                    "passthrough_tensors": ["model.norm.weight"],
                    "tensors": {
                        pq: {"kind": "dense", "shape": [N, K], "rate_x2": rx2, "codebook_id": cid, "shard": utq_shard.name},
                        pk: {
                            "kind": "dense",
                            "shape": [N, K],
                            "rate_x2": rx2,
                            "codebook_id": cid,
                            "s_u_alias": f"{pq}.s_u",
                            "shard": utq_shard.name,
                        },
                    },
                    "layers": {
                        "0": {
                            "shard": utq_shard.name,
                            "rate_x2": rx2,
                            "codebook_id": cid,
                            "sha256": utq_sha,
                            "file_bytes": utq_shard.stat().st_size,
                        }
                    },
                    "shard_sha256": {utq_shard.name: utq_sha, pt_shard.name: pt_sha},
                }),
                encoding="utf-8",
            )

            # Old directory MUST be rejected by canonical verifier before repack
            with self.assertRaises(ValueError):
                verify_utq_dir(src, strict_utq=True, strict_align=True, verify_hashes=True)

            # Compute golden decoded planes & FP64 matvec from raw old-wire payloads
            x_in = [((i % 13) - 6) * 0.05 for i in range(K)]
            luts = uref.load_canonical_luts()
            old_q_q, old_w_q = uref.decode_codes_and_wrot_bytes(tw_q, tshape, sr_q, cid, luts=luts, use_numpy=False)
            old_q_k, old_w_k = uref.decode_codes_and_wrot_bytes(tw_k, tshape, sr_k, cid, luts=luts, use_numpy=False)
            old_y_q = uref.ref_matvec_f64(tw_q, tshape, sr_q, su_q, [K // 32], cid, x_in, luts=luts, use_numpy=False)
            old_y_k = uref.ref_matvec_f64(tw_k, tshape, sr_k, su_q, [K // 32], cid, x_in, luts=luts, use_numpy=False)

            # Run CLI entry point via main() using canonical -o / --output
            rc = rwn.main([str(src), "-o", str(dst)])
            self.assertEqual(rc, 0)

            # Strict verification with 16 KiB alignment + SHA-256 verification
            ver = verify_utq_dir(dst, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["n_tensors"], 2)

            # Inspect repacked shard alignment, wire keys, and bit-exact decoded weights
            new_shard = dst / "model-utq-L000.safetensors"
            new_hdr, data_start, _ = read_safetensors_header(new_shard)
            self.assertEqual(data_start % UTQ_ALIGN, 0)
            self.assertIn(f"{pq}.scales", new_hdr)
            self.assertIn(f"{pq}.signs", new_hdr)
            self.assertNotIn(f"{pq}.s_row", new_hdr)
            self.assertNotIn(f"{pq}.s_u", new_hdr)
            new_meta = new_hdr["__metadata__"]
            self.assertEqual(new_meta["bpw_x2"], str(rx2))
            self.assertEqual(new_meta["signs_dtype"], "packed_1bit_u32")
            self.assertEqual(new_meta["scale_factor"], "128.0")
            self.assertEqual(json.loads(new_meta["signs_alias_json"]), {pk: f"{pq}.signs"})
            self.assertEqual(json.loads(new_meta["required_features_json"]), ["lsb_ring", "packed_1bit_u32_signs"])

            # Validate & decode via reference decoder and assert 100% bit-exact parity
            _, new_tensors = uref.validate_and_load_shard(new_shard)
            new_q_q, new_w_q = uref.decode_codes_and_wrot_bytes(
                new_tensors[f"{pq}.trellis"], tshape, new_tensors[f"{pq}.scales"], cid, luts=luts, use_numpy=False
            )
            new_q_k, new_w_k = uref.decode_codes_and_wrot_bytes(
                new_tensors[f"{pk}.trellis"], tshape, new_tensors[f"{pk}.scales"], cid, luts=luts, use_numpy=False
            )
            new_y_q = uref.ref_matvec_f64(
                new_tensors[f"{pq}.trellis"], tshape, new_tensors[f"{pq}.scales"],
                new_tensors[f"{pq}.signs"], [K // 32], cid, x_in, luts=luts, use_numpy=False,
            )
            new_y_k = uref.ref_matvec_f64(
                new_tensors[f"{pk}.trellis"], tshape, new_tensors[f"{pk}.scales"],
                new_tensors[f"{pq}.signs"], [K // 32], cid, x_in, luts=luts, use_numpy=False,
            )
            self.assertEqual(new_q_q, old_q_q)
            self.assertEqual(new_w_q, old_w_q)
            self.assertEqual(new_q_k, old_q_k)
            self.assertEqual(new_w_k, old_w_k)
            self.assertEqual(new_y_q, old_y_q)
            self.assertEqual(new_y_k, old_y_k)

            # Check utq_config.json renamed codebooks and canonical wire fields
            new_cfg = json.loads((dst / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(new_cfg["codebooks"]["0"], "gauss128_i8")
            self.assertEqual(new_cfg["codebooks"]["1"], "gauss512_i8")
            self.assertEqual(new_cfg["codebooks"]["2"], "gauss1024_i8")
            self.assertEqual(new_cfg["tensors"][pk]["signs_alias"], f"{pq}.signs")
            self.assertEqual(new_cfg["tensors"][pq]["bpw_x2"], rx2)

    def test_repack_overlay_migrates_base_non_experts_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src = root / "old_overlay"
            dst = root / "new_overlay"
            src.mkdir()
            (src / "base_non_experts").mkdir()
            (src / "base_non_experts" / "config.json").write_text('{"model_type":"qwen3"}\n', encoding="utf-8")
            (src / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen3",
                    "quantization_config": {
                        "quant_method": "utq",
                        "format": "utq.v1",
                        "min_reader_version": 1,
                        "packaging_mode": "overlay",
                        "required_features": ["lsb_ring", "packed_1bit_u32_su"],
                        "s_u_dtype": "packed_1bit_u32",
                        "s_row_scale_factor": 128.0,
                    },
                }),
                encoding="utf-8",
            )

            pfx = "proj"
            tw = _u32_bytes([0x11223344] * (16 * 20))
            sr = _f32_bytes([0.1] * 32)
            su = _u32_bytes([0x55AA55AA] * 4)
            sp = src / "model-utq-L000.safetensors"
            write_aligned_safetensors_streaming(
                sp,
                [
                    TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 20], tw),
                    TensorWriteSpec(f"{pfx}.s_row", "F32", [32], sr),
                    TensorWriteSpec(f"{pfx}.s_u", "U32", [4], su),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "rate_x2": "5",
                    "codebook_id": "0",
                },
            )
            (src / "model.safetensors.index.json").write_text(
                json.dumps({
                    "metadata": {
                        "total_size": sp.stat().st_size,
                        "packaging_mode": "overlay",
                        "utq_quantized_shards_only": True,
                    },
                    "weight_map": {
                        f"{pfx}.trellis": sp.name,
                        f"{pfx}.s_row": sp.name,
                        f"{pfx}.s_u": sp.name,
                    },
                }),
                encoding="utf-8",
            )
            (src / "utq_config.json").write_text(
                json.dumps({
                    "schema_version": "utq.v1",
                    "min_reader_version": 1,
                    "packaging_mode": "overlay",
                    "required_features": ["lsb_ring", "packed_1bit_u32_su"],
                    "bit_order": UTQ_BIT_ORDER,
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "tile_shape": "32x8",
                    "tail_bite": True,
                    "hadamard_block": 128,
                    "rot_out": False,
                    "s_u_dtype": "packed_1bit_u32",
                    "s_row_scale_factor": 128.0,
                    "base_revision": "sha256:0123456789abcdef",
                    "base_manifest_sha256": "0" * 64,
                    "base_non_experts_manifest_sha256": "a" * 64,
                    "tensors": {pfx: {"kind": "dense", "shape": [32, 128], "rate_x2": 5, "codebook_id": 0, "shard": sp.name}},
                    "shard_sha256": {sp.name: hashlib.sha256(sp.read_bytes()).hexdigest()},
                }),
                encoding="utf-8",
            )

            res = rwn.repack_wire_names(src, dst)
            self.assertTrue(res["ok"])
            self.assertTrue(res["migrated_base_non_experts"])
            self.assertTrue((dst / "base_weights" / "config.json").is_file())
            self.assertFalse((dst / "base_non_experts").exists())
            new_cfg = json.loads((dst / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(new_cfg["base_weights_manifest_sha256"], "a" * 64)
            self.assertNotIn("base_non_experts_manifest_sha256", new_cfg)
            new_mcfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))["quantization_config"]
            self.assertIn("packed_1bit_u32_signs", new_mcfg["required_features"])
            self.assertEqual(new_mcfg["signs_dtype"], "packed_1bit_u32")
            self.assertEqual(new_mcfg["scale_factor"], 128.0)

    def _build_minimal_legacy_ckpt(
        self,
        src: pathlib.Path,
        *,
        extra_meta: dict[str, str] | None = None,
        extra_layer_fields: dict[str, object] | None = None,
        write_summary: bool = False,
    ) -> tuple[pathlib.Path, pathlib.Path]:
        src.mkdir(parents=True, exist_ok=True)
        pfx = "model.layers.0.self_attn.q_proj"
        tw = _u32_bytes([0x11223344] * (16 * 20))
        sr = _f32_bytes([0.1] * 32)
        su = _u32_bytes([0x55AA55AA] * 4)
        sp = src / "model-utq-L000.safetensors"
        meta = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER,
            "rate_x2": "5",
            "codebook_id": "0",
            "s_u_dtype": "packed_1bit_u32",
            "s_row_scale_factor": "128.0",
        }
        if extra_meta:
            meta.update(extra_meta)
        write_aligned_safetensors_streaming(
            sp,
            [
                TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 20], tw),
                TensorWriteSpec(f"{pfx}.s_row", "F32", [32], sr),
                TensorWriteSpec(f"{pfx}.s_u", "U32", [4], su),
            ],
            metadata=meta,
        )
        sp_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
        sp_size = sp.stat().st_size
        (src / "model.safetensors.index.json").write_text(
            json.dumps({
                "metadata": {"total_size": sp_size, "packaging_mode": "overlay", "utq_quantized_shards_only": True},
                "weight_map": {f"{pfx}.trellis": sp.name, f"{pfx}.s_row": sp.name, f"{pfx}.s_u": sp.name},
            }),
            encoding="utf-8",
        )
        layer0: dict[str, object] = {
            "shard": sp.name,
            "rate_x2": 5,
            "codebook_id": 0,
            "sha256": sp_sha,
            "file_bytes": sp_size,
        }
        if extra_layer_fields:
            layer0.update(extra_layer_fields)
        (src / "utq_config.json").write_text(
            json.dumps({
                "schema_version": "utq.v1",
                "min_reader_version": 1,
                "packaging_mode": "overlay",
                "required_features": ["lsb_ring", "packed_1bit_u32_su"],
                "bit_order": UTQ_BIT_ORDER,
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "tile_shape": "32x8",
                "tail_bite": True,
                "hadamard_block": 128,
                "rot_out": False,
                "s_u_dtype": "packed_1bit_u32",
                "s_row_scale_factor": 128.0,
                "base_revision": "sha256:0123456789abcdef",
                "base_manifest_sha256": "0" * 64,
                "tensors": {pfx: {"kind": "dense", "shape": [32, 128], "rate_x2": 5, "codebook_id": 0, "shard": sp.name}},
                "layers": {"0": layer0},
                "shard_sha256": {sp.name: sp_sha},
            }),
            encoding="utf-8",
        )
        if write_summary:
            (src / "utq_quant_summary.json").write_text(
                json.dumps({
                    "format": "utq.v1",
                    "out_dir": src.name,
                    "total_bytes": sp_size,
                    "layers": {"0": dict(layer0)},
                }),
                encoding="utf-8",
            )
        return src, sp

    def test_repack_rejects_overlapping_paths_symlinks_and_corrupt_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src, sp = self._build_minimal_legacy_ckpt(root / "parent" / "src")

            # 1. Overlapping input/output in both directions
            with self.assertRaises(ValueError):
                rwn.repack_wire_names(src, src)
            with self.assertRaises(ValueError):
                rwn.repack_wire_names(src, src / "nested_out")
            with self.assertRaises(ValueError):
                rwn.repack_wire_names(src, src.parent)

            # 2. Destination symlink rejected BEFORE resolution; target stays untouched
            real_target = root / "real_target"
            real_target.mkdir()
            sentinel = real_target / "keep.txt"
            sentinel.write_text("do-not-touch", encoding="utf-8")
            dst_link = root / "dst_symlink"
            dst_link.symlink_to(real_target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                rwn.repack_wire_names(src, dst_link)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "do-not-touch")

            # 3. Source symlink (escaping OR contained) is rejected unconditionally with no staging residue
            outside = root / "outside_secret.txt"
            outside.write_text("secret", encoding="utf-8")
            (src / "escape.txt").symlink_to(outside)
            dst_escape = root / "dst_escape"
            with self.assertRaisesRegex(ValueError, "symlink"):
                rwn.repack_wire_names(src, dst_escape)
            self.assertFalse(dst_escape.exists())
            self.assertEqual([p for p in root.iterdir() if ".repack-" in p.name], [])
            (src / "escape.txt").unlink()

            # 3b. Contained symlink inside source checkpoint (target stays inside src) is STILL rejected
            (src / "note.txt").write_text("internal", encoding="utf-8")
            (src / "note_link.txt").symlink_to(src / "note.txt")
            dst_contained_sym = root / "dst_contained_sym"
            with self.assertRaisesRegex(ValueError, "Refusing symlink inside source checkpoint"):
                rwn.repack_wire_names(src, dst_contained_sym)
            self.assertFalse(dst_contained_sym.exists())
            (src / "note_link.txt").unlink()
            (src / "note.txt").unlink()

            # 3c. Symlinked src, symlinked ancestor of src/dst/base, and symlinked base rejected BEFORE resolve
            src_link = root / "src_symlink"
            src_link.symlink_to(src)
            with self.assertRaisesRegex(ValueError, "symlink"):
                rwn.repack_wire_names(src_link, root / "dst_from_link")

            anc_real = root / "anc_real"
            anc_real.mkdir()
            anc_link = root / "anc_link"
            anc_link.symlink_to(anc_real)
            with self.assertRaisesRegex(ValueError, "symlink"):
                rwn.repack_wire_names(src, anc_link / "dst_under_link")
            with self.assertRaisesRegex(ValueError, "symlink"):
                rwn.repack_wire_names(src, root / "dst_base_anc", base_dir=anc_link / "base")

            parent_link = root / "parent_link"
            parent_link.symlink_to(src.parent)
            with self.assertRaisesRegex(ValueError, "symlink"):
                rwn.repack_wire_names(parent_link / src.name, root / "dst_src_anc")

            # 3d. Overlapping src/base and base/out rejected
            with self.assertRaises(ValueError):
                rwn.repack_wire_names(src, root / "dst_base_ov1", base_dir=src)
            with self.assertRaises(ValueError):
                rwn.repack_wire_names(src, root / "dst_base_ov2", base_dir=src / "sub_base")
            with self.assertRaises(ValueError):
                rwn.repack_wire_names(src, root / "dst_base_ov3", base_dir=src.parent)
            with self.assertRaises(ValueError):
                rwn.repack_wire_names(src, root / "dst_base_ov4", base_dir=root / "dst_base_ov4")

            # 4. Corrupt source shard_sha256 rejected BEFORE touching destination
            sp_bytes = bytearray(sp.read_bytes())
            sp_bytes[-1] ^= 0xFF
            sp.write_bytes(bytes(sp_bytes))
            dst_corrupt = root / "dst_corrupt"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rwn.repack_wire_names(src, dst_corrupt)
            self.assertFalse(dst_corrupt.exists())

    def test_repack_case_insensitive_overlap_rollback_and_malformed_sha_map(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            model_upper = root / "Model"
            src, sp = self._build_minimal_legacy_ckpt(model_upper / "src")
            model_lower = root / "model"

            # 1. Case-insensitive overlap (Model/src vs model): live on APFS/case-insensitive FS, mocked on ext4
            if model_lower.exists() and os.path.samefile(model_upper, model_lower):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    rwn.repack_wire_names(src, model_lower)
            else:
                real_samefile = os.path.samefile

                def _fake_samefile(a: object, b: object) -> bool:
                    pa, pb = pathlib.Path(str(a)), pathlib.Path(str(b))
                    if {pa.resolve(), pb.resolve()} == {model_upper.resolve(), model_lower.resolve()}:
                        return True
                    return real_samefile(a, b)  # type: ignore[arg-type]

                model_lower.mkdir(exist_ok=True)
                with mock.patch("os.path.samefile", side_effect=_fake_samefile):
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        rwn.repack_wire_names(src, model_lower)

            # 2. Injected rename failure preserves pre-existing empty dst (same inode, zero temp residue)
            dst_empty = root / "dst_empty"
            dst_empty.mkdir()
            orig_ino = dst_empty.stat().st_ino
            real_rename = os.rename
            calls = {"n": 0}

            def _flaky_rename(a: object, b: object) -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("injected publish rename failure")
                real_rename(a, b)  # type: ignore[arg-type]

            with mock.patch.object(rwn.os, "rename", side_effect=_flaky_rename):
                with self.assertRaisesRegex(OSError, "injected publish rename failure"):
                    rwn.repack_wire_names(src, dst_empty)
            self.assertTrue(dst_empty.is_dir())
            self.assertEqual(dst_empty.stat().st_ino, orig_ino)
            self.assertEqual(list(dst_empty.iterdir()), [])
            self.assertEqual([p for p in root.iterdir() if ".repack-" in p.name or ".old." in p.name], [])

            # 3. Malformed shard_sha256 (list or non-hex64 entry) fails closed BEFORE staging
            cfg_p = src / "utq_config.json"
            orig_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg_p.write_text(json.dumps({**orig_cfg, "shard_sha256": ["bad"]}), encoding="utf-8")
            dst_bad1 = root / "dst_bad_list"
            with self.assertRaisesRegex(ValueError, "shard_sha256"):
                rwn.repack_wire_names(src, dst_bad1)
            self.assertFalse(dst_bad1.exists())

            cfg_p.write_text(json.dumps({**orig_cfg, "shard_sha256": {sp.name: "not-a-hex64"}}), encoding="utf-8")
            dst_bad2 = root / "dst_bad_hex"
            with self.assertRaisesRegex(ValueError, "64-hex"):
                rwn.repack_wire_names(src, dst_bad2)
            self.assertFalse(dst_bad2.exists())
            self.assertEqual([p for p in root.iterdir() if ".repack-" in p.name], [])

    def test_repack_header_growth_past_16kib_and_projection_rates_migration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Push original header within a few bytes of 16 KiB so canonical key expansion rolls over to 32 KiB
            targets_str = json.dumps(
                [{"prefix": "model.layers.0.self_attn.q_proj", "rate_x2": 5, "cb_id": 0}],
                separators=(",", ":"),
            )
            probe_src, probe_sp = self._build_minimal_legacy_ckpt(
                root / "src_probe",
                extra_meta={
                    "notes_pad": "",
                    "rate_map_json": '{"model.layers.0.self_attn.q_proj":5}',
                    "s_u_alias_json": "{}",
                    "targets_json": targets_str,
                },
            )
            probe_hdr, _, _ = read_safetensors_header(probe_sp)
            probe_compact_len = len(json.dumps(probe_hdr, separators=(",", ":")).encode("utf-8"))
            pad_len = UTQ_ALIGN - 8 - probe_compact_len
            pad_str = "x" * pad_len
            src, sp = self._build_minimal_legacy_ckpt(
                root / "src_grow",
                extra_meta={
                    "notes_pad": pad_str,
                    "rate_map_json": '{"model.layers.0.self_attn.q_proj":5}',
                    "s_u_alias_json": "{}",
                    "targets_json": targets_str,
                },
                extra_layer_fields={
                    "mixed_projection_rates": True,
                    "projection_rates_x2": {"model.layers.0.self_attn.q_proj": 5},
                    "data_start": UTQ_ALIGN,
                    "targets": [{"prefix": "model.layers.0.self_attn.q_proj", "rate_x2": 5, "cb_id": 0}],
                },
                write_summary=True,
            )
            # Inject top-level legacy keys, nested plan cb_id/rate_x2, and summary layer lacking "shard"
            cfg_p = src / "utq_config.json"
            ucfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            ucfg["rate_x2"] = 5
            ucfg["rate_x2_set"] = [5]
            ucfg["cb_id"] = 0
            ucfg["data_start"] = UTQ_ALIGN
            ucfg["plan"] = {"rate_x2_set": [5], "layers": {"0": {"rate_x2": 5, "cb_id": 0}}}
            cfg_p.write_text(json.dumps(ucfg), encoding="utf-8")

            sum_p = src / "utq_quant_summary.json"
            usum = json.loads(sum_p.read_text(encoding="utf-8"))
            usum["rate_x2"] = 5
            usum["cb_id"] = 0
            usum["layers"]["0"].pop("shard", None)
            sum_p.write_text(json.dumps(usum), encoding="utf-8")

            _, old_ds, old_size = read_safetensors_header(sp)
            self.assertEqual(old_ds, UTQ_ALIGN)

            dst = root / "dst_grow"
            rc = rwn.main([str(src), "--output", str(dst)])
            self.assertEqual(rc, 0)

            new_sp = dst / sp.name
            new_hdr, new_ds, new_size = read_safetensors_header(new_sp)
            self.assertEqual(new_ds, 2 * UTQ_ALIGN)
            self.assertEqual(new_size, old_size + UTQ_ALIGN)
            shard_targets = json.loads(new_hdr["__metadata__"]["targets_json"])
            self.assertEqual(shard_targets[0]["bpw_x2"], 5)
            self.assertEqual(shard_targets[0]["codebook_id"], 0)
            self.assertNotIn("rate_x2", shard_targets[0])
            self.assertNotIn("cb_id", shard_targets[0])

            new_idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(new_idx["metadata"]["total_size"], new_size)

            new_sha = hashlib.sha256(new_sp.read_bytes()).hexdigest()
            new_cfg = json.loads((dst / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(new_cfg["data_start"], new_ds)
            self.assertEqual(new_cfg["bpw_x2"], 5)
            self.assertEqual(new_cfg["bpw_x2_set"], [5])
            self.assertEqual(new_cfg["codebook_id"], 0)
            self.assertNotIn("rate_x2", new_cfg)
            self.assertNotIn("rate_x2_set", new_cfg)
            self.assertNotIn("cb_id", new_cfg)
            self.assertEqual(new_cfg["plan"]["bpw_x2_set"], [5])
            self.assertEqual(new_cfg["plan"]["layers"]["0"], {"bpw_x2": 5, "codebook_id": 0})
            l0 = new_cfg["layers"]["0"]
            self.assertEqual(l0["file_bytes"], new_size)
            self.assertEqual(l0["sha256"], new_sha)
            self.assertEqual(l0["data_start"], new_ds)
            self.assertEqual(l0["projection_bpw_x2"], {"model.layers.0.self_attn.q_proj": 5})
            self.assertTrue(l0["mixed_projection_bpw"])
            self.assertNotIn("projection_rates_x2", l0)
            self.assertNotIn("mixed_projection_rates", l0)
            self.assertNotIn("cb_id", l0["targets"][0])
            self.assertEqual(l0["targets"][0]["codebook_id"], 0)

            new_sum = json.loads((dst / "utq_quant_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(new_sum["total_bytes"], new_size)
            self.assertEqual(new_sum["bpw_x2"], 5)
            self.assertEqual(new_sum["codebook_id"], 0)
            self.assertNotIn("rate_x2", new_sum)
            self.assertNotIn("cb_id", new_sum)
            self.assertEqual(new_sum["layers"]["0"]["file_bytes"], new_size)
            self.assertEqual(new_sum["layers"]["0"]["sha256"], new_sha)
            self.assertEqual(new_sum["layers"]["0"]["data_start"], new_ds)
            self.assertNotIn("projection_rates_x2", new_sum["layers"]["0"])
            self.assertNotIn("mixed_projection_rates", new_sum["layers"]["0"])
            self.assertNotIn("cb_id", new_sum["layers"]["0"]["targets"][0])

            # Legacy --out flag MUST NOT be accepted
            with self.assertRaises(SystemExit):
                rwn.build_parser().parse_args([str(src), "--out", str(root / "bad_out")])

    def test_explicit_null_shard_sha256_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src, _ = self._build_minimal_legacy_ckpt(root / "legacy_null_sha")
            dst = root / "out_null_sha"
            cfg_p = src / "utq_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["shard_sha256"] = None
            cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid shard_sha256"):
                rwn.repack_wire_names(src, dst)
            self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
