# SPDX-License-Identifier: Apache-2.0
"""UTQ Python checkpoints tests."""
from __future__ import annotations

import array
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))

from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    finalize_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)


class TestUtqCheckpoints(unittest.TestCase):
    def test_spec_precedence_complete_hardening_and_path_traversal(self) -> None:
        ref_dir = str(pathlib.Path(__file__).resolve().parents[1] / "reference")
        if ref_dir not in sys.path:
            sys.path.insert(0, ref_dir)
        import utq_decode_ref as uref
        from utq.pack import verify_utq_dir

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pfx = "model.layers.0.mlp.gate_proj"
            tw = array.array("I", [0x11223344] * (1 * 16 * 20)).tobytes()
            sr = array.array("f", [0.1] * 32).tobytes()
            su = array.array("I", [0x55AA55AA] * 4).tobytes()
            specs = [
                TensorWriteSpec(f"{pfx}.trellis", "U32", [1, 16, 20], tw),
                TensorWriteSpec(f"{pfx}.scales", "F32", [32], sr),
                TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
            ]
            ok_meta = {
                "format": "utq.v1",
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "bpw_x2": "5",
                "codebook_id": "0",
                "bpw_x2_map_json": json.dumps({pfx: 5}),
                "codebook_map_json": json.dumps({pfx: 0}),
            }

            # 1. Shard precedence & ref decoder parity checks
            bad_cases = [
                ("cb_conflict", specs, dict(ok_meta, codebook_id="1", codebook_map_json=json.dumps({pfx: 0}))),
                ("cb_missing_pfx", specs, dict(ok_meta, codebook_map_json=json.dumps({"other.proj": 0}))),
                ("rate_mismatch", specs, dict(ok_meta, bpw_x2="6")),
                ("orig_shape_oob", specs, dict(ok_meta, orig_shapes_json=json.dumps({pfx: [33, 128]}))),
                ("rot_out_true", specs, dict(ok_meta, rot_out="true")),
                ("tail_bite_false", specs, dict(ok_meta, tail_bite="false")),
                ("su_dtype_f16", specs, dict(ok_meta, signs_dtype="f16")),
                (
                    "su_alias_wrong_dtype",
                    specs[:2],
                    dict(ok_meta, signs_alias_json=json.dumps({pfx: f"{pfx}.scales"})),
                ),
            ]
            for label, sp_list, bmeta in bad_cases:
                bp = root / f"{label}.safetensors"
                write_aligned_safetensors_streaming(bp, sp_list, metadata=bmeta)
                with self.assertRaises(ValueError, msg=f"verify_utq_safetensors did not reject {label}"):
                    verify_utq_safetensors(bp, strict_utq=True)
                with self.assertRaises(ValueError, msg=f"utq_decode_ref did not reject {label}"):
                    uref.validate_and_load_shard(bp)

            # 2. Complete-mode hardening: missing tokenizer, missing LICENSE, empty passthrough,
            #    and content-bound base_manifest_sha256 tamper detection!
            def _make_base(name: str, norm_byte: bytes, *, with_tok: bool = True, with_lic: bool = True) -> pathlib.Path:
                bdir = root / name
                bdir.mkdir()
                (bdir / "config.json").write_text(json.dumps({"num_hidden_layers": 1, "hidden_size": 128}), encoding="utf-8")
                if with_tok:
                    (bdir / "tokenizer.json").write_text("{}", encoding="utf-8")
                if with_lic:
                    (bdir / "LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")
                write_aligned_safetensors_streaming(
                    bdir / "model.safetensors",
                    [
                        TensorWriteSpec(f"{pfx}.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
                        TensorWriteSpec("model.norm.weight", "BF16", [128], norm_byte * (128 * 2)),
                    ],
                )
                return bdir

            def _make_utq_dir(name: str) -> pathlib.Path:
                udir = root / name
                udir.mkdir()
                write_aligned_safetensors_streaming(
                    udir / "model-utq-L000.safetensors",
                    specs,
                    metadata=dict(ok_meta, layer_idx="0"),
                )
                return udir

            b_no_tok = _make_base("base_no_tok", b"\x3f", with_tok=False)
            with self.assertRaises(FileNotFoundError):
                finalize_utq_dir(_make_utq_dir("u_no_tok"), complete_from=b_no_tok)

            b_no_lic = _make_base("base_no_lic", b"\x3f", with_lic=False)
            with self.assertRaises(FileNotFoundError):
                finalize_utq_dir(_make_utq_dir("u_no_lic"), complete_from=b_no_lic)

            b_ok1 = _make_base("base_ok1", b"\x3f")
            b_ok2 = _make_base("base_ok2", b"\x40")  # Identical headers/config/shapes, 1-byte different passthrough weight!
            # Empty passthrough (all unquantized tensors excluded) MUST fail closed by default!
            with self.assertRaises(ValueError):
                finalize_utq_dir(_make_utq_dir("u_empty_pt"), complete_from=b_ok1, exclude_prefixes=["model."])

            u1 = _make_utq_dir("u_ok1")
            u2 = _make_utq_dir("u_ok2")
            finalize_utq_dir(u1, complete_from=b_ok1)
            finalize_utq_dir(u2, complete_from=b_ok2)
            cfg1 = json.loads((u1 / "utq_config.json").read_text(encoding="utf-8"))
            cfg2 = json.loads((u2 / "utq_config.json").read_text(encoding="utf-8"))
            # Two base checkpoints with identical headers/shapes but different passthrough bytes MUST NOT hash equal!
            self.assertNotEqual(cfg1["base_manifest_sha256"], cfg2["base_manifest_sha256"])
            self.assertTrue(verify_utq_dir(u1, verify_hashes=True)["ok"])

            # Verify directory fail-closed checks: path traversal, missing packaging_mode, missing min_reader_version,
            # invalid ABI flags, missing tokenizer/LICENSE, and post-pack passthrough byte tampering!
            cfg_p = u1 / "utq_config.json"
            orig_cfg = cfg_p.read_text(encoding="utf-8")
            for mut_label, mut_fn in (
                ("path_traversal", lambda c: c.update({"passthrough_shards": ["../evil.safetensors"]})),
                ("abs_path", lambda c: c.update({"passthrough_shards": ["/etc/passwd"]})),
                ("missing_pkg_mode", lambda c: c.pop("packaging_mode", None)),
                ("missing_min_ver", lambda c: c.pop("min_reader_version", None)),
                ("rot_out_true", lambda c: c.update({"rot_out": True})),
                ("tail_bite_false", lambda c: c.update({"tail_bite": False})),
                ("bad_su_dtype", lambda c: c.update({"signs_dtype": "f16"})),
                ("overlay_no_base_rev", lambda c: c.update({"packaging_mode": "overlay", "base_revision": ""})),
            ):
                cmut = json.loads(orig_cfg)
                mut_fn(cmut)
                cfg_p.write_text(json.dumps(cmut), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"verify_utq_dir did not reject {mut_label}"):
                    verify_utq_dir(u1)
            cfg_p.write_text(orig_cfg, encoding="utf-8")

            # Missing tokenizer / missing LICENSE in complete mode must fail verify_utq_dir!
            (u1 / "tokenizer.json").unlink()
            with self.assertRaises(ValueError):
                verify_utq_dir(u1)
            (u1 / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            self.assertTrue(verify_utq_dir(u1)["ok"])

            (u1 / "LICENSE.txt").unlink()
            with self.assertRaises(ValueError):
                verify_utq_dir(u1)
            (u1 / "LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")

            # Tamper 1 byte of passthrough shard payload -> verify_hashes=True MUST catch it!
            pt_p = u1 / "model-utq-passthrough.safetensors"
            pt_raw = bytearray(pt_p.read_bytes())
            pt_raw[-1] ^= 0x01
            pt_p.write_bytes(bytes(pt_raw))
            with self.assertRaises(ValueError):
                verify_utq_dir(u1, verify_hashes=True)

    def test_native_locator_stdlib_contracts(self) -> None:
        import os
        from unittest import mock
        from utq import _native

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_so = root / "libutq_cuda_runtime.so"
            fake_so.write_bytes(b"\x7fELF")
            fake_m4 = root / "utq_metal4.metallib"
            fake_m32 = root / "utq_metal32.metallib"
            fake_m4.write_bytes(b"MTLB")
            fake_m32.write_bytes(b"MTLB")

            # 1. Explicit runtime_lib and UTQ_CUDA_RUNTIME_LIB env var override
            self.assertEqual(_native.locate_cuda_runtime(auto_build=False, runtime_lib=fake_so), fake_so)
            with mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": str(fake_so)}, clear=False):
                self.assertEqual(_native.locate_cuda_runtime(auto_build=False), fake_so)
            with mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": str(root / "missing.so")}, clear=False):
                with self.assertRaises(FileNotFoundError):
                    _native.locate_cuda_runtime(auto_build=False)

            # 2. Bundled _libs lookup for CUDA runtime and Metal metallibs (prefer_metal4=True vs False)
            with (
                mock.patch.object(_native, "_libs_dir", return_value=root),
                mock.patch.object(_native.platform, "mac_ver", return_value=("26.0", ("", "", ""), "arm64")),
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_METAL_METALLIB": ""}, clear=False),
            ):
                self.assertEqual(_native.locate_cuda_runtime(auto_build=False), fake_so)
                self.assertEqual(_native.locate_metal_metallib(prefer_metal4=True), fake_m4)
                self.assertEqual(_native.locate_metal_metallib(prefer_metal4=False), fake_m32)

            # 3. Source locator finds utq_cuda_runtime.cu + utq_v1.h in source tree
            src, inc = _native.locate_cuda_runtime_sources()
            self.assertTrue(src.is_file() and src.name == "utq_cuda_runtime.cu")
            self.assertTrue((inc / "utq_v1.h").is_file())

    def test_complete_from_auto_map_py_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base_custom"
            out_dir = root / "utq_out"
            base_dir.mkdir()
            out_dir.mkdir()

            (base_dir / "config.json").write_text(
                json.dumps({
                    "architectures": ["FooForCausalLM"],
                    "model_type": "foo",
                    "auto_map": {
                        "AutoModelForCausalLM": "modeling_foo.FooForCausalLM",
                        "AutoConfig": "other_org/repo--configuration_ext.ExtConfig",
                        "UnsafeRef": "../escape.EvilModel",
                    },
                }) + "\n",
                encoding="utf-8",
            )
            (base_dir / "tokenizer_config.json").write_text(
                json.dumps({
                    "auto_map": {
                        "AutoTokenizer": ["tokenization_foo.FooTokenizer", None],
                    }
                }) + "\n",
                encoding="utf-8",
            )
            (base_dir / "processor_config.json").write_text(
                json.dumps({
                    "auto_map": {
                        "AutoProcessor": "processing_custom.CustomProcessor",
                    }
                }) + "\n",
                encoding="utf-8",
            )
            (base_dir / "image_processor_config.json").write_text(
                json.dumps({
                    "nested": {
                        "auto_map": {
                            "AutoImageProcessor": "image_processing_custom.CustomImageProcessor",
                        }
                    }
                }) + "\n",
                encoding="utf-8",
            )
            (base_dir / "LICENSE").write_text("Apache License\nVersion 2.0\n", encoding="utf-8")
            (base_dir / "modeling_foo.py").write_text(
                "from .helper_foo import helper_fn\nclass FooForCausalLM: pass\n",
                encoding="utf-8",
            )
            (base_dir / "helper_foo.py").write_text("def helper_fn(): return 1\n", encoding="utf-8")
            (base_dir / "tokenization_foo.py").write_text("class FooTokenizer: pass\n", encoding="utf-8")
            (base_dir / "processing_custom.py").write_text("class CustomProcessor: pass\n", encoding="utf-8")
            (base_dir / "image_processing_custom.py").write_text("class CustomImageProcessor: pass\n", encoding="utf-8")
            # Stray scripts that MUST NOT be copied into finalized checkpoints!
            (base_dir / "scratch.py").write_text("print('scratch')\n", encoding="utf-8")
            (base_dir / "bench_local.py").write_text("print('bench')\n", encoding="utf-8")

            p_q = "model.layers.0.self_attn.q_proj"
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [
                    TensorWriteSpec(f"{p_q}.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
                ],
            )
            tw = array.array("I", [0x11223344] * (1 * 16 * (4 * 8))).tobytes()
            sr = array.array("f", [0.1] * 32).tobytes()
            su = array.array("I", [0xA5A5A5A5] * 4).tobytes()
            write_aligned_safetensors_streaming(
                out_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{p_q}.trellis", "U32", [1, 16, 32], tw),
                    TensorWriteSpec(f"{p_q}.scales", "F32", [32], sr),
                    TensorWriteSpec(f"{p_q}.signs", "U32", [4], su),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": "2",
                    "bpw_x2": "8",
                },
            )

            finalize_utq_dir(out_dir, complete_from=base_dir, require_license=True)

            # auto_map-referenced modules across ALL copied JSONs and their local relative imports ARE copied
            self.assertTrue((out_dir / "modeling_foo.py").is_file())
            self.assertTrue((out_dir / "helper_foo.py").is_file())
            self.assertTrue((out_dir / "tokenization_foo.py").is_file())
            self.assertTrue((out_dir / "processing_custom.py").is_file())
            self.assertTrue((out_dir / "image_processing_custom.py").is_file())
            # Stray scripts are NOT copied
            self.assertFalse((out_dir / "scratch.py").exists())
            self.assertFalse((out_dir / "bench_local.py").exists())
            # Summary records basenames only (no host absolute paths leaked into published checkpoints)
            summary = json.loads((out_dir / "utq_quant_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["model_dir"], "base_custom")
            self.assertEqual(summary["out_dir"], "utq_out")
            self.assertNotIn(os.sep, summary["model_dir"])
            self.assertNotIn(os.sep, summary["out_dir"])

    def test_hf_hub_snapshot_symlinks_allowed_and_escapes_rejected(self) -> None:
        from utq.pack import _validate_safe_rel_path, verify_utq_dir

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Build a real complete UTQ checkpoint, then mirror it into HF Hub cache layout:
            #    models--org--demo/blobs/<etag> + models--org--demo/snapshots/<sha>/<file> -> ../../blobs/<etag>
            raw_base = root / "base_src"
            raw_out = root / "utq_src"
            raw_base.mkdir()
            raw_out.mkdir()
            (raw_base / "config.json").write_text(
                json.dumps({
                    "architectures": ["DemoForCausalLM"],
                    "model_type": "demo",
                    "auto_map": {"AutoModelForCausalLM": "modeling_demo.DemoForCausalLM"},
                }) + "\n",
                encoding="utf-8",
            )
            (raw_base / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
            (raw_base / "LICENSE").write_text("Apache License\nVersion 2.0\n", encoding="utf-8")
            (raw_base / "modeling_demo.py").write_text("class DemoForCausalLM: pass\n", encoding="utf-8")
            p_q = "model.layers.0.self_attn.q_proj"
            write_aligned_safetensors_streaming(
                raw_base / "model.safetensors",
                [
                    TensorWriteSpec(f"{p_q}.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
                ],
            )
            tw = array.array("I", [0x11223344] * (1 * 16 * (4 * 8))).tobytes()
            sr = array.array("f", [0.1] * 32).tobytes()
            su = array.array("I", [0xA5A5A5A5] * 4).tobytes()
            write_aligned_safetensors_streaming(
                raw_out / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{p_q}.trellis", "U32", [1, 16, 32], tw),
                    TensorWriteSpec(f"{p_q}.scales", "F32", [32], sr),
                    TensorWriteSpec(f"{p_q}.signs", "U32", [4], su),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": "2",
                    "bpw_x2": "8",
                },
            )
            finalize_utq_dir(raw_out, complete_from=raw_base, require_license=True)

            # Construct canonical HF Hub cache snapshot for the UTQ checkpoint
            repo_cache = root / "hub" / "models--org--demo-utq"
            blobs = repo_cache / "blobs"
            snap = repo_cache / "snapshots" / ("a" * 40)
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            for i, src_file in enumerate(sorted(raw_out.iterdir())):
                if not src_file.is_file():
                    continue
                blob_name = f"etag{i:04d}"
                (blobs / blob_name).write_bytes(src_file.read_bytes())
                os.symlink(os.path.join("..", "..", "blobs", blob_name), snap / src_file.name)

            vr = verify_utq_dir(snap, strict_align=True, verify_hashes=True)
            self.assertTrue(vr["ok"], vr.get("errors"))

            # Caller passing a symlinked model dir (`~/models/x -> .../snapshots/<rev>`) MUST succeed,
            # while symlinked interior directories inside the snapshot still fail closed!
            snap_link = root / "models_alias" / "demo-hub"
            snap_link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(str(snap), snap_link)
            vr_link = verify_utq_dir(snap_link, strict_align=True, verify_hashes=True)
            self.assertTrue(vr_link["ok"], vr_link.get("errors"))
            os.symlink(str(snap), snap / "loop_sub")
            errs_loop: list[str] = []
            self.assertIsNone(
                _validate_safe_rel_path(snap_link, "loop_sub/model-utq-L000.safetensors", "test", errs_loop)
            )
            self.assertTrue(any("escapes checkpoint directory" in e for e in errs_loop))
            (snap / "loop_sub").unlink()

            # Also verify finalize --base-dir works when base_src is an HF Hub snapshot with auto_map .py symlinks
            base_cache = root / "hub" / "models--org--demo-base"
            b_blobs = base_cache / "blobs"
            b_snap = base_cache / "snapshots" / ("b" * 40)
            b_blobs.mkdir(parents=True)
            b_snap.mkdir(parents=True)
            for i, src_file in enumerate(sorted(raw_base.iterdir())):
                if not src_file.is_file():
                    continue
                blob_name = f"betag{i:04d}"
                (b_blobs / blob_name).write_bytes(src_file.read_bytes())
                os.symlink(os.path.join("..", "..", "blobs", blob_name), b_snap / src_file.name)
            out_from_snap = root / "utq_from_snap"
            out_from_snap.mkdir()
            (out_from_snap / "model-utq-L000.safetensors").write_bytes(
                (raw_out / "model-utq-L000.safetensors").read_bytes()
            )
            finalize_utq_dir(out_from_snap, complete_from=b_snap, require_license=True)
            self.assertTrue((out_from_snap / "modeling_demo.py").is_file())

            # 2. Negative security tests: external symlinks, symlinked `blobs` dir, and traversal MUST fail closed
            outside = root / "outside_secret"
            outside.mkdir()
            secret = outside / "secret.bin"
            secret.write_bytes(b"SECRET")

            # Direct escape outside blobs/
            os.symlink(str(secret), snap / "escape.safetensors")
            errs: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(snap, "escape.safetensors", "test", errs))
            self.assertTrue(any("escapes checkpoint directory" in e for e in errs))

            # Explicit `..` traversal into blobs/
            errs2: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(snap, "../../blobs/etag0000", "test", errs2))
            self.assertTrue(any("path traversal" in e for e in errs2))

            # Symlinked `blobs` directory attack: repo/blobs -> outside_secret
            evil_repo = root / "evil_repo"
            evil_snap = evil_repo / "snapshots" / ("c" * 40)
            evil_snap.mkdir(parents=True)
            os.symlink(str(outside), evil_repo / "blobs")
            os.symlink(os.path.join("..", "..", "blobs", "secret.bin"), evil_snap / "evil.safetensors")
            errs3: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(evil_snap, "evil.safetensors", "test", errs3))
            self.assertTrue(any("escapes checkpoint directory" in e for e in errs3))

            # 3. 2-hop `huggingface_hub >= 2.x` shared Xet blob store layout:
            #    hub/blobs/.huggingface-shared-blobs + hub/blobs/<2-hex>/<64-hex>
            #    hub/models--org--xet/blobs/<etag> -> ../../blobs/<2-hex>/<64-hex>
            #    hub/models--org--xet/snapshots/<sha>/<file> -> ../../blobs/<etag>
            xet_hub = root / "xet_hub"
            shared_blobs = xet_hub / "blobs"
            shared_blobs.mkdir(parents=True)
            (shared_blobs / ".huggingface-shared-blobs").write_text("1\n", encoding="utf-8")
            xet_repo = xet_hub / "models--org--demo-xet"
            xet_repo_blobs = xet_repo / "blobs"
            xet_snap = xet_repo / "snapshots" / ("d" * 40)
            xet_repo_blobs.mkdir(parents=True)
            xet_snap.mkdir(parents=True)
            for i, src_file in enumerate(sorted(raw_out.iterdir())):
                if not src_file.is_file():
                    continue
                if src_file.name.endswith(".safetensors"):
                    xet_hash = f"{i:02x}" + ("ab" * 31)
                    pref_dir = shared_blobs / xet_hash[:2]
                    pref_dir.mkdir(exist_ok=True)
                    (pref_dir / xet_hash).write_bytes(src_file.read_bytes())
                    os.symlink(
                        os.path.join("..", "..", "blobs", xet_hash[:2], xet_hash),
                        xet_repo_blobs / f"xetag{i:04d}",
                    )
                    os.symlink(os.path.join("..", "..", "blobs", f"xetag{i:04d}"), xet_snap / src_file.name)
                else:
                    blob_name = f"getag{i:04d}"
                    (xet_repo_blobs / blob_name).write_bytes(src_file.read_bytes())
                    os.symlink(os.path.join("..", "..", "blobs", blob_name), xet_snap / src_file.name)
            vr_xet = verify_utq_dir(xet_snap, strict_align=True, verify_hashes=True)
            self.assertTrue(vr_xet["ok"], vr_xet.get("errors"))

            # 2-hop negative attacks:
            # (a) Missing `.huggingface-shared-blobs` marker -> rejected
            (shared_blobs / ".huggingface-shared-blobs").unlink()
            errs4: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(xet_snap, "model-utq-L000.safetensors", "test", errs4))
            self.assertTrue(any("escapes checkpoint directory" in e for e in errs4))
            (shared_blobs / ".huggingface-shared-blobs").write_text("1\n", encoding="utf-8")

            # (b) Hop 2 pointing outside shared blobs -> rejected
            os.symlink(str(secret), xet_repo_blobs / "badhop2")
            os.symlink(os.path.join("..", "..", "blobs", "badhop2"), xet_snap / "badhop2.safetensors")
            errs5: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(xet_snap, "badhop2.safetensors", "test", errs5))
            self.assertTrue(any("escapes checkpoint directory" in e for e in errs5))

            # (c) Mismatched 2-hex prefix dir -> rejected
            bad_hash = "ff" + ("00" * 31)
            wrong_pref = shared_blobs / "aa"
            wrong_pref.mkdir(exist_ok=True)
            (wrong_pref / bad_hash).write_bytes(b"BAD")
            os.symlink(os.path.join("..", "..", "blobs", "aa", bad_hash), xet_repo_blobs / "wrongpref")
            os.symlink(os.path.join("..", "..", "blobs", "wrongpref"), xet_snap / "wrongpref.safetensors")
            errs6: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(xet_snap, "wrongpref.safetensors", "test", errs6))
            self.assertTrue(any("escapes checkpoint directory" in e for e in errs6))

            # (d) 1-hop directory-symlink lexical-vs-physical divergence attack:
            #     snapshots/<rev>/f -> ../../blobs/S3/../secret.bin where blobs/S3 -> outside_secret/sub
            out_sub = outside / "sub"
            out_sub.mkdir()
            (blobs / "secret.bin").write_bytes(b"DECOY")
            os.symlink(str(out_sub), blobs / "S3")
            os.symlink(os.path.join("..", "..", "blobs", "S3", "..", "secret.bin"), snap / "dirlink_bypass.safetensors")
            errs7: list[str] = []
            self.assertIsNone(_validate_safe_rel_path(snap, "dirlink_bypass.safetensors", "test", errs7))
            self.assertTrue(any("escapes checkpoint directory" in e for e in errs7))

            # (e1) Untrusted `--base-dir`: escaping symlink in tokenizer.json MUST NOT be copied and fails closed
            untrusted_base = root / "untrusted_base"
            untrusted_base.mkdir()
            (untrusted_base / "config.json").write_text(json.dumps({"hidden_size": 128}), encoding="utf-8")
            (untrusted_base / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            os.symlink(str(secret), untrusted_base / "tokenizer.json")
            bad_out = root / "bad_complete_out"
            bad_out.mkdir()
            (bad_out / "model-utq-L000.safetensors").write_bytes(
                (raw_out / "model-utq-L000.safetensors").read_bytes()
            )
            with self.assertRaises(FileNotFoundError):
                finalize_utq_dir(bad_out, complete_from=untrusted_base, require_license=True)
            self.assertFalse((bad_out / "tokenizer.json").exists())

            # (e2) Valid tokenizer.json + `../` entry in base weight_map MUST fail closed with ValueError!
            (untrusted_base / "tokenizer.json").unlink()
            (untrusted_base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (untrusted_base / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.norm.weight": "../outside_secret/secret.bin"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                finalize_utq_dir(bad_out, complete_from=untrusted_base, require_license=True)

    def test_calibrate_iter_layer_linear_groups_dense_and_moe_fail_closed(self) -> None:
        from types import SimpleNamespace
        from utq.calibrate import _iter_layer_linear_groups

        # 1. Dense full-attention decoder layer passes cleanly
        dense_attn_layer = SimpleNamespace(
            self_attn=SimpleNamespace(
                q_proj=object(),
                k_proj=object(),
                v_proj=object(),
                o_proj=object(),
            ),
            mlp=SimpleNamespace(
                gate_proj=object(),
                up_proj=object(),
                down_proj=object(),
            ),
        )
        groups = _iter_layer_linear_groups(dense_attn_layer, "model.layers.0")
        self.assertEqual(
            [(pfx, hkey, sug) for pfx, hkey, sug, _ in groups],
            [
                ("model.layers.0.self_attn.q_proj", "self_attn.qkv", "attn_in"),
                ("model.layers.0.self_attn.k_proj", "self_attn.qkv", "attn_in"),
                ("model.layers.0.self_attn.v_proj", "self_attn.qkv", "attn_in"),
                ("model.layers.0.self_attn.o_proj", "self_attn.o_proj", "attn_out"),
                ("model.layers.0.mlp.gate_proj", "mlp.gate_up", "mlp_in"),
                ("model.layers.0.mlp.up_proj", "mlp.gate_up", "mlp_in"),
                ("model.layers.0.mlp.down_proj", "mlp.down", "mlp_dn"),
            ],
        )

        # 2. Dense hybrid linear-attention layer (with scalar moe=False, None, or empty experts) passes cleanly
        dense_hybrid_layer = SimpleNamespace(
            linear_attn=SimpleNamespace(
                in_proj_qkv=object(),
                in_proj_z=object(),
                out_proj=object(),
            ),
            mlp=SimpleNamespace(
                gate_proj=object(),
                up_proj=object(),
                down_proj=object(),
                experts=None,
                moe=False,
            ),
            block_sparse_moe=None,
            moe=False,
            experts=[],
        )
        hgroups = _iter_layer_linear_groups(dense_hybrid_layer, "model.language_model.layers.1")
        self.assertEqual(len(hgroups), 6)

        # 3. MoE layers (including nested containers and named_modules() trees) MUST fail closed with ValueError
        class _NamedChildrenMock:
            def __init__(self, children: list[tuple[str, object]]) -> None:
                self._children = children

            def named_children(self):
                return iter(self._children)

        class _NamedModulesMock:
            def __init__(self, mods: list[tuple[str, object]]) -> None:
                self._mods = mods

            def named_modules(self):
                return iter(self._mods)

        moe_cases = [
            (
                "qwen_moe_mlp_experts",
                SimpleNamespace(
                    self_attn=SimpleNamespace(q_proj=object(), o_proj=object()),
                    mlp=SimpleNamespace(gate=object(), experts=[object(), object()]),
                ),
            ),
            (
                "mixtral_block_sparse_moe",
                SimpleNamespace(
                    self_attn=SimpleNamespace(q_proj=object(), o_proj=object()),
                    block_sparse_moe=SimpleNamespace(gate=object(), experts=[object(), object()]),
                ),
            ),
            (
                "routed_experts",
                SimpleNamespace(
                    mlp=SimpleNamespace(routed_experts=object()),
                ),
            ),
            (
                "switch_mlp",
                SimpleNamespace(
                    mlp=SimpleNamespace(switch_mlp=object()),
                ),
            ),
            (
                "ffn_named_children_experts",
                SimpleNamespace(
                    ffn=_NamedChildrenMock([("experts", [object()])]),
                ),
            ),
            (
                "mixer_experts_nested",
                SimpleNamespace(
                    self_attn=SimpleNamespace(q_proj=object(), o_proj=object()),
                    mixer=SimpleNamespace(experts=[object(), object()]),
                ),
            ),
            (
                "mlp_moe_experts_deep_nested",
                SimpleNamespace(
                    self_attn=SimpleNamespace(q_proj=object(), o_proj=object()),
                    mlp=SimpleNamespace(moe=SimpleNamespace(experts=[object()])),
                ),
            ),
            (
                "named_modules_nested_experts",
                _NamedModulesMock([
                    ("", SimpleNamespace(moe=False)),
                    ("mixer", SimpleNamespace()),
                    ("mixer.experts", [object()]),
                ]),
            ),
        ]
        for case_name, moe_layer in moe_cases:
            with self.subTest(case=case_name):
                with self.assertRaises(ValueError) as ctx:
                    _iter_layer_linear_groups(moe_layer, "model.layers.2")
                msg = str(ctx.exception)
                self.assertIn("dense decoder layers only", msg)
                self.assertIn("MoE", msg)

        # 4. Unrecognized / zero-group decoder layer (e.g. non-standard input_linear/output_linear) MUST fail closed
        zero_group_layer = SimpleNamespace(
            input_linear=object(),
            output_linear=object(),
        )
        with self.assertRaises(ValueError) as ctx0:
            _iter_layer_linear_groups(zero_group_layer, "model.layers.3")
        self.assertIn("0 supported dense linear projections", str(ctx0.exception))


if __name__ == "__main__":
    unittest.main()
