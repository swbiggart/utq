# SPDX-License-Identifier: Apache-2.0
"""UTQ head embed runtime tests."""
from __future__ import annotations

import array
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock
import utq  # noqa: E402

from test_utq_head_embed import (
    HAS_CUDA,
    HAS_TORCH,
    UTQ_ROOT,
    _make_base_checkpoint,
)
from utq import embed_head as head_embed


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestHeadEmbedTorchHelpers(unittest.TestCase):
    def test_load_lm_head_hessian_strict_validation_and_chunked_parity_d128_d256(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base"
            _make_base_checkpoint(base_dir, vocab=50, hidden=128)
            g = torch.Generator().manual_seed(42)
            A = torch.randn((128, 128), generator=g, dtype=torch.float32)
            H_spd = (A.T @ A) / 128.0 + 0.1 * torch.eye(128, dtype=torch.float32)

            p_dict = root / "hessian_lm_head_cal512.pt"
            torch.save({"H": H_spd, "n_tokens": 512}, p_dict)
            h1 = head_embed.load_lm_head_hessian(p_dict, expected_dim=128)
            self.assertEqual(tuple(h1.shape), (128, 128))
            self.assertEqual(h1.dtype, torch.float64)

            p_raw = root / "hessian_lm_head_raw.pt"
            torch.save(H_spd, p_raw)
            h2 = head_embed.load_lm_head_hessian(p_raw, expected_dim=128)
            self.assertTrue(torch.equal(h1, h2))

            # Reject wrong dim, complex, bool, int, NaN, asymmetric, zero-diag, negative-diag, missing key!
            with self.assertRaises(ValueError):
                head_embed.load_lm_head_hessian(p_dict, expected_dim=256)

            bad_cases = {
                "complex": torch.complex(H_spd, torch.zeros_like(H_spd)),
                "bool": torch.ones((128, 128), dtype=torch.bool),
                "int": torch.eye(128, dtype=torch.int32),
                "asym": H_spd + torch.triu(torch.ones((128, 128), dtype=torch.float32), diagonal=1),
                "zero_diag": H_spd.clone().index_put_((torch.tensor([0]), torch.tensor([0])), torch.tensor([0.0])),
                "neg_diag": H_spd.clone().index_put_((torch.tensor([3]), torch.tensor([3])), torch.tensor([-0.5])),
                "nan": H_spd.clone().index_put_((torch.tensor([0]), torch.tensor([0])), torch.tensor([float("nan")])),
            }
            for tag, bad_t in bad_cases.items():
                bp = root / f"bad_{tag}.pt"
                torch.save({"H": bad_t}, bp)
                with self.assertRaises(ValueError, msg=f"Should reject {tag}"):
                    head_embed.validate_embed_head_plan(
                        model_dir=base_dir,
                        lm_head_rate="5.0",
                        lm_head_hessian=bp,
                        validate_hessian_contents=True,
                    )

            p_missing = root / "bad_dict.pt"
            torch.save({"unrelated": H_spd}, p_missing)
            with self.assertRaises(KeyError):
                head_embed.load_lm_head_hessian(p_missing, expected_dim=128)

            # Bit-exact parity between row_chunk=32 and unchunked for BOTH D=128 and D=256
            class _CpuMockEncoder:
                device_id = 0
                torch_device = "cpu"

                def quantize_device_ldlq(
                    self,
                    d_W: Any,
                    d_L: Any | None,
                    shared_L: bool,
                    d_lut_pos: Any,
                    cb_id: int,
                    rate_x2: int,
                    warm_steps: int = 64,
                    collect_stats: bool = True,
                ) -> tuple[Any, Any, int, int]:
                    E, N, K = d_W.shape
                    nwords = 4 * rate_x2
                    wq = torch.round(d_W * 4.0) / 4.0
                    tiles = wq.reshape(E, N // 32, 32, K // 8, 8).permute(0, 1, 3, 2, 4)
                    sig = (tiles.sum(dim=(-1, -2)) * 1000.0).to(torch.int32).unsqueeze(-1).expand(
                        E, N // 32, K // 8, nwords
                    ).contiguous()
                    return wq, sig, (N // 32) * (K // 8), 0

                def pack_su_device(self, d_su_f32: Any) -> Any:
                    K = int(d_su_f32.shape[-1])
                    bits = (d_su_f32 < 0).to(torch.int32).reshape(K // 32, 32)
                    shifts = torch.arange(32, dtype=torch.int32)
                    return (bits << shifts).sum(dim=-1).to(torch.int32)

            enc = _CpuMockEncoder()
            for dim in (128, 256):
                Ad = torch.randn((dim, dim), generator=g, dtype=torch.float32)
                Hd = ((Ad.T @ Ad) / float(dim) + 0.1 * torch.eye(dim, dtype=torch.float32)).to(torch.float64)
                W = torch.randn((50, dim), generator=g, dtype=torch.float32)
                su = torch.where(torch.randint(0, 2, (dim,), generator=g) == 1, -1.0, 1.0)
                q_full = head_embed.quantize_aux_matrix(
                    enc, W, Hd, su, rate_x2=10, cb_id=2, damp=1e-3, block_ldl=8, warm_steps=64, row_chunk=16384
                )
                q_chunk = head_embed.quantize_aux_matrix(
                    enc, W, Hd, su, rate_x2=10, cb_id=2, damp=1e-3, block_ldl=8, warm_steps=64, row_chunk=32
                )
                self.assertTrue(torch.equal(q_full.trellis_i32, q_chunk.trellis_i32))
                self.assertTrue(torch.equal(q_full.s_row_eff_f32, q_chunk.s_row_eff_f32))
                self.assertTrue(torch.equal(q_full.su_i32, q_chunk.su_i32))
                self.assertAlmostEqual(q_full.snr_db, q_chunk.snr_db, places=6)
                self.assertAlmostEqual(q_full.h_err_pct, q_chunk.h_err_pct, places=6)

    @unittest.skipUnless(HAS_CUDA, "CUDA GPU not available")
    def test_cuda_real_single_shot_vs_chunked_parity_d128_d256(self) -> None:
        """Real CUDA encoder single-shot `quantize_weight_utq` == chunked `quantize_aux_matrix`."""
        import torch

        from utq.encode.cuda import UtqCudaEncoder
        from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq

        g = torch.Generator().manual_seed(1234)
        with UtqCudaEncoder(device_id=0, n_slots=0) as enc:
            for dim in (128, 256):
                W = torch.randn((70, dim), generator=g, dtype=torch.float32)
                A = torch.randn((dim, dim), generator=g, dtype=torch.float32)
                H = ((A.T @ A) / float(dim) + 0.1 * torch.eye(dim, dtype=torch.float32)).to(torch.float64)
                su = make_rademacher_su(dim, 0x55545131 + dim, device="cuda:0")
                q_single = quantize_weight_utq(
                    enc, W, H, su, rate_x2=10, cb_id=2, damp=1e-3, block_ldl=8, shared_H=True, warm_steps=64
                )
                q_chunked = head_embed.quantize_aux_matrix(
                    enc, W, H, su, rate_x2=10, cb_id=2, damp=1e-3, block_ldl=8, warm_steps=64, row_chunk=32
                )
                self.assertTrue(torch.equal(q_single.trellis_i32, q_chunked.trellis_i32))
                torch.testing.assert_close(q_single.s_row_eff_f32, q_chunked.s_row_eff_f32, atol=1e-6, rtol=1e-6)
                self.assertTrue(torch.equal(q_single.su_i32, q_chunked.su_i32))
                self.assertAlmostEqual(q_single.snr_db, q_chunked.snr_db, places=5)
                self.assertAlmostEqual(q_single.h_err_pct, q_chunked.h_err_pct, places=5)


class TestCAbiDiscoveryAndMinimalExample(unittest.TestCase):
    def test_discovery_helpers_source_wheel_cache_and_strict_env(self) -> None:
        # 1. Source checkout include/spec/luts resolution
        inc_dir = pathlib.Path(utq.get_include())
        spec_dir = pathlib.Path(utq.get_spec_dir())
        luts_path = pathlib.Path(utq.get_luts_path())

        self.assertTrue((inc_dir / "utq_v1.h").is_file())
        self.assertTrue((spec_dir / "luts.bin").is_file())
        self.assertTrue((spec_dir / "luts.sha256").is_file())
        self.assertEqual(luts_path, (spec_dir / "luts.bin").resolve())
        self.assertEqual(luts_path.stat().st_size, 1664)

        expected_sha = (spec_dir / "luts.sha256").read_text(encoding="utf-8").splitlines()[0].split()[0]
        self.assertEqual(hashlib.sha256(luts_path.read_bytes()).hexdigest(), expected_sha)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            empty_cache = root / "empty_cache"
            empty_cache.mkdir()
            clean_env = {
                "UTQ_SRC_DIR": "",
                "UTQ_CUDA_RUNTIME_LIB": "",
                "UTQ_METAL_RUNTIME_LIB": "",
                "UTQ_METAL_METALLIB": "",
                "UTQ_CACHE_DIR": str(empty_cache),
            }

            # 2. Unbuilt kernels/metal or unrelated foo.so MUST raise FileNotFoundError!
            unbuilt_repo = root / "unbuilt_repo"
            (unbuilt_repo / "kernels" / "metal").mkdir(parents=True)
            (unbuilt_repo / "kernels" / "metal" / "unrelated.dylib").write_bytes(b"NOPE")
            (unbuilt_repo / "kernels" / "cuda").mkdir(parents=True)
            (unbuilt_repo / "kernels" / "cuda" / "unrelated.so").write_bytes(b"NOPE")
            empty_pkg = root / "empty_pkg" / "utq"
            (empty_pkg / "_libs").mkdir(parents=True)
            with (
                mock.patch.dict(os.environ, clean_env, clear=False),
                mock.patch.object(utq, "_pkg_dir", return_value=empty_pkg),
                mock.patch.object(utq, "_utq_root", return_value=unbuilt_repo),
            ):
                with self.assertRaises(FileNotFoundError):
                    utq.get_lib_dir()

            # 3. Bundled wheel layout precedence (_native_include, _spec, _libs with real libutq_cuda_runtime.so)
            fake_pkg = root / "site_packages" / "utq"
            (fake_pkg / "_native_include").mkdir(parents=True)
            (fake_pkg / "_native_include" / "utq_v1.h").write_text("// stub\n", encoding="utf-8")
            (fake_pkg / "_spec").mkdir(parents=True)
            (fake_pkg / "_spec" / "luts.bin").write_bytes(b"\x00" * 1664)
            (fake_pkg / "_spec" / "luts.sha256").write_text("0" * 64 + "  luts.bin\n", encoding="utf-8")
            (fake_pkg / "_libs").mkdir(parents=True)
            (fake_pkg / "_libs" / "libutq_cuda_runtime.so").write_bytes(b"\x7fELF")
            with (
                mock.patch.dict(os.environ, clean_env, clear=False),
                mock.patch.object(utq, "_pkg_dir", return_value=fake_pkg),
                mock.patch.object(utq, "_utq_root", return_value=unbuilt_repo),
            ):
                self.assertEqual(pathlib.Path(utq.get_include()), (fake_pkg / "_native_include").resolve())
                self.assertEqual(pathlib.Path(utq.get_spec_dir()), (fake_pkg / "_spec").resolve())
                self.assertEqual(pathlib.Path(utq.get_luts_path()), (fake_pkg / "_spec" / "luts.bin").resolve())
                self.assertEqual(pathlib.Path(utq.get_lib_dir()), (fake_pkg / "_libs").resolve())

            # 4. Missing explicit env override MUST raise FileNotFoundError (never fall back to wheel!)
            bad_env = dict(clean_env, UTQ_CUDA_RUNTIME_LIB=str(root / "missing.so"))
            with (
                mock.patch.dict(os.environ, bad_env, clear=False),
                mock.patch.object(utq, "_pkg_dir", return_value=fake_pkg),
            ):
                with self.assertRaises(FileNotFoundError):
                    utq.get_lib_dir()

            # 5. Valid env override wins; cache dir (`~/.cache/utq` / `UTQ_CACHE_DIR`) resolved as fallback
            env_lib_dir = root / "custom_lib"
            env_lib_dir.mkdir()
            env_lib = env_lib_dir / "libutq_cuda_runtime.so"
            env_lib.write_bytes(b"\x7fELF")
            with (
                mock.patch.dict(os.environ, dict(clean_env, UTQ_CUDA_RUNTIME_LIB=str(env_lib)), clear=False),
                mock.patch.object(utq, "_pkg_dir", return_value=fake_pkg),
            ):
                self.assertEqual(pathlib.Path(utq.get_lib_dir()), env_lib_dir.resolve())

            (empty_cache / "libutq_cuda_runtime_sm_89_deadbeef.so").write_bytes(b"\x7fELF")
            with (
                mock.patch.dict(os.environ, clean_env, clear=False),
                mock.patch.object(utq, "_pkg_dir", return_value=empty_pkg),
                mock.patch.object(utq, "_utq_root", return_value=unbuilt_repo),
            ):
                self.assertEqual(pathlib.Path(utq.get_lib_dir()), empty_cache.resolve())

            # 6. Missing include/spec/luts fails closed
            with (
                mock.patch.dict(os.environ, clean_env, clear=False),
                mock.patch.object(utq, "_pkg_dir", return_value=empty_pkg),
                mock.patch.object(utq, "_utq_root", return_value=root / "missing_repo"),
            ):
                with self.assertRaises(FileNotFoundError):
                    utq.get_include()
                with self.assertRaises(FileNotFoundError):
                    utq.get_spec_dir()
                with self.assertRaises(FileNotFoundError):
                    utq.get_luts_path()

    def test_manifest_examples_compile_asan_ubsan_18_positive_and_malformed_negative(self) -> None:
        manifest_text = (UTQ_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("examples", manifest_text)

        example_src = UTQ_ROOT / "examples" / "cpp_reference_decode.cpp"
        self.assertTrue(example_src.is_file() and (UTQ_ROOT / "examples" / "README.md").is_file())
        self.assertTrue((UTQ_ROOT / "examples" / "cuda_runtime.c").is_file() and (UTQ_ROOT / "examples" / "metal_runtime.c").is_file())
        cxx = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
        if cxx is None:
            self.skipTest("No C++17 compiler (clang++/c++/g++) found on PATH")
        inc_dir, luts_path = utq.get_include(), utq.get_luts_path()
        vec_dir = UTQ_ROOT / "conformance" / "vectors" / "v1" / "positive"
        if cc := (shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")):
            for c_ex, hdr_dir in ((UTQ_ROOT / "examples" / "cuda_runtime.c", UTQ_ROOT / "kernels" / "cuda"), (UTQ_ROOT / "examples" / "metal_runtime.c", UTQ_ROOT / "kernels" / "metal")):
                chk = subprocess.run([cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{hdr_dir}", "-fsyntax-only", str(c_ex)], capture_output=True, text=True, timeout=30)
                self.assertEqual(chk.returncode, 0, f"C11 syntax check failed for {c_ex.name}:\n{chk.stderr}")

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_bin = root / "cpp_reference_decode"
            # Compile with strict warnings + ASan/UBSan to catch any UB or integer overflow!
            comp = subprocess.run(
                [
                    cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    f"-I{inc_dir}", str(example_src), "-o", str(out_bin),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(comp.returncode, 0, f"ASan/UBSan compile failed:\n{comp.stderr}")
            self.assertEqual(comp.stderr.strip(), "", f"Expected 0 compiler warnings, got:\n{comp.stderr}")

            # 1. Verify ALL 18 single-tensor dense/embedding positive conformance vectors!
            pos_vectors = (
                "pair_cb0_r03", "pair_cb0_r04", "pair_cb0_r05", "pair_cb0_r06", "pair_cb0_r07",
                "pair_cb1_r08", "pair_cb1_r09", "pair_cb1_r10", "pair_cb1_r11", "pair_cb1_r12",
                "pair_cb2_r08", "pair_cb2_r09", "pair_cb2_r10", "pair_cb2_r11", "pair_cb2_r12",
                "edge_padded_orig_shape", "edge_embedding_tied", "edge_unaligned_reader",
            )
            for vec_id in pos_vectors:
                run = subprocess.run(
                    [str(out_bin), luts_path, str(vec_dir / f"{vec_id}.safetensors"), str(vec_dir / f"{vec_id}.json")],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(run.returncode, 0, f"{vec_id} failed:\n{run.stderr}\n{run.stdout}")
                self.assertEqual(
                    run.stderr.strip(),
                    "",
                    f"Unexpected stderr/sanitizer output on {vec_id}:\n{run.stderr}",
                )
                self.assertIn("utq cpp_reference_decode PASS", run.stdout)
                self.assertIn("luts.bin=OK (3/3)", run.stdout)

            # 2-arg invocation without JSON
            run2 = subprocess.run(
                [str(out_bin), luts_path, str(vec_dir / "pair_cb2_r08.safetensors")],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(run2.returncode, 0, run2.stderr)
            self.assertIn("utq cpp_reference_decode PASS", run2.stdout)

            # 2. Negative malformed headers MUST fail cleanly with stderr diagnostic and ZERO ASan/UBSan hits!
            def _make_raw_shard(hdr_str: str, payload: bytes = b"") -> bytes:
                hb = hdr_str.encode("utf-8")
                return struct.pack("<Q", len(hb)) + hb + payload

            malformed: dict[str, bytes] = {
                "truncated_4b": b"\x01\x02\x03\x04",
                "hdr_len_u64_max": struct.pack("<Q", (1 << 64) - 1) + b"{}",
                "hdr_len_wrap": struct.pack("<Q", (1 << 64) - 4) + b"{}",
                "shape_nan": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2"},"p.trellis":{"shape":[NaN,16,32],"data_offsets":[0,0]},'
                    '"p.scales":{"shape":[32],"data_offsets":[0,0]},"p.signs":{"shape":[4],"data_offsets":[0,0]}}'
                ),
                "shape_inf": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2"},"p.trellis":{"shape":[Inf,16,32],"data_offsets":[0,0]},'
                    '"p.scales":{"shape":[32],"data_offsets":[0,0]},"p.signs":{"shape":[4],"data_offsets":[0,0]}}'
                ),
                "shape_neg": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2"},"p.trellis":{"shape":[-1,16,32],"data_offsets":[0,0]},'
                    '"p.scales":{"shape":[32],"data_offsets":[0,0]},"p.signs":{"shape":[4],"data_offsets":[0,0]}}'
                ),
                "shape_1e300": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2"},"p.trellis":{"shape":[1e300,16,32],"data_offsets":[0,0]},'
                    '"p.scales":{"shape":[32],"data_offsets":[0,0]},"p.signs":{"shape":[4],"data_offsets":[0,0]}}'
                ),
                "shape_u64_overflow": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2"},'
                    '"p.trellis":{"shape":[4294967296,4294967296,32],"data_offsets":[0,0]},'
                    '"p.scales":{"shape":[32],"data_offsets":[0,0]},"p.signs":{"shape":[4],"data_offsets":[0,0]}}'
                ),
                "offsets_neg": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2"},"p.trellis":{"shape":[1,16,32],"data_offsets":[-1,16]},'
                    '"p.scales":{"shape":[32],"data_offsets":[0,0]},"p.signs":{"shape":[4],"data_offsets":[0,0]}}'
                ),
                "orig_shapes_1e300": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2","orig_shapes_json":"{\\"p\\":[1e300,-5]}"},'
                    '"p.trellis":{"shape":[1,16,32],"data_offsets":[0,2048]},'
                    '"p.scales":{"shape":[32],"data_offsets":[2048,2176]},'
                    '"p.signs":{"shape":[4],"data_offsets":[2176,2192]}}',
                    b"\x00" * 2192,
                ),
                "invalid_pair_r5_cb2": _make_raw_shard(
                    '{"__metadata__":{"codebook_id":"2"},'
                    '"p.trellis":{"shape":[1,16,20],"data_offsets":[0,1280]},'
                    '"p.scales":{"shape":[32],"data_offsets":[1280,1408]},'
                    '"p.signs":{"shape":[4],"data_offsets":[1408,1424]}}',
                    b"\x00" * 1424,
                ),
            }
            for name, raw in malformed.items():
                mp = root / f"mal_{name}.safetensors"
                mp.write_bytes(raw)
                neg = subprocess.run([str(out_bin), luts_path, str(mp)], capture_output=True, text=True, timeout=15)
                self.assertNotEqual(neg.returncode, 0, f"Malformed {name} unexpectedly succeeded!")
                self.assertIn("ERROR:", neg.stderr, f"Malformed {name} missing clear stderr diagnostic!")
                for san_tok in ("AddressSanitizer", "UndefinedBehaviorSanitizer", "runtime error:"):
                    self.assertNotIn(san_tok, neg.stderr, f"Sanitizer hit on {name}:\n{neg.stderr}")

            # Unsupported 4D MoE & s_u_alias vectors also exit non-zero with clear diagnostics
            for unsup in ("edge_moe_e4.safetensors", "edge_signs_alias_pair.safetensors"):
                un = subprocess.run(
                    [str(out_bin), luts_path, str(vec_dir / unsup)], capture_output=True, text=True, timeout=15
                )
                self.assertNotEqual(un.returncode, 0)
                self.assertIn("ERROR:", un.stderr)
                self.assertNotIn("Sanitizer", un.stderr)

    def test_prune_stale_aux_shards_invalidates_stale_passthrough(self) -> None:
        from utq.embed_head import EMBED_SHARD_NAME, LM_HEAD_SHARD_NAME, prune_stale_aux_shards

        with tempfile.TemporaryDirectory() as td:
            odir = pathlib.Path(td)
            pt = odir / "model-utq-passthrough.safetensors"
            emb = odir / EMBED_SHARD_NAME
            head = odir / LM_HEAD_SHARD_NAME
            pt.write_bytes(b"pt")
            emb.write_bytes(b"emb")
            head.write_bytes(b"head")

            # When nothing is pruned, passthrough shard stays untouched
            self.assertEqual(prune_stale_aux_shards(odir, keep_embed=True, keep_lm_head=True), [])
            self.assertTrue(pt.is_file())

            # When an aux shard is pruned, stale passthrough MUST also be removed (reverts to overlay)
            removed = prune_stale_aux_shards(odir, keep_embed=False, keep_lm_head=True)
            self.assertIn(EMBED_SHARD_NAME, removed)
            self.assertIn("model-utq-passthrough.safetensors", removed)
            self.assertFalse(emb.exists())
            self.assertFalse(pt.exists())
            self.assertTrue(head.is_file())

    def test_metal_backend_embed_uses_metal_encoder_not_cuda(self) -> None:
        from unittest import mock

        import utq.embed_head as he
        import utq.encode.metal as me
        from utq.encode.math_ops import QuantizedTensorResult
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "tiny_model"
            odir = root / "out_metal"
            mdir.mkdir()
            (mdir / "config.json").write_text(
                json.dumps({"model_type": "demo", "tie_word_embeddings": True}) + "\n",
                encoding="utf-8",
            )
            write_aligned_safetensors_streaming(
                mdir / "model.safetensors",
                [TensorWriteSpec("model.embed_tokens.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2))],
            )

            opened: list[str] = []

            class _FakeMetalEnc:
                torch_device = "cpu"
                device_id = 0

                def __init__(self, **kw: object) -> None:
                    del kw
                    opened.append("metal")

                def __enter__(self) -> "_FakeMetalEnc":
                    return self

                def __exit__(self, *args: object) -> None:
                    del args

            fake_res = QuantizedTensorResult(
                trellis_i32=array.array("I", [0] * (1 * 16 * 32)).tobytes(),
                s_row_eff_f32=array.array("f", [0.1] * 32).tobytes(),
                su_i32=array.array("I", [0x55555555] * 4).tobytes(),
                orig_shape=[32, 128],
                padded_shape=[32, 128],
                rate_x2=8,
                cb_id=1,
                snr_db=22.0,
                h_err_pct=0.0,
                tb_closed=1,
                tb_fallback=0,
            )

            class _FakeIndex:
                def keys(self) -> list[str]:
                    return ["model.embed_tokens.weight"]

                def has(self, key: str) -> bool:
                    return key == "model.embed_tokens.weight"

                def shape(self, key: str) -> list[int]:
                    assert key == "model.embed_tokens.weight"
                    return [32, 128]

                def dequant_shape(self, key: str) -> list[int]:
                    return self.shape(key)

                def load_dequant_f32(self, key: str) -> object:
                    assert key == "model.embed_tokens.weight"
                    return object()

            fake_torch = type("FakeTorch", (), {"device": lambda _s, d: d})()
            fake_math_ops = type(
                "FakeMathOps",
                (),
                {
                    "make_rademacher_su": staticmethod(lambda pad_k, seed, device=None: (pad_k, seed, device)),
                    "pad_up": staticmethod(lambda x, m: ((x + m - 1) // m) * m),
                },
            )()

            with (
                mock.patch.object(me, "ensure_libutq_metal_enc", return_value=(root / "a.dylib", root / "a.metallib")),
                mock.patch.object(me, "UtqMetalEncoder", _FakeMetalEnc),
                mock.patch.object(me, "get_metal_encoder_source_tag", return_value="metal_testtag1234"),
                mock.patch.object(he, "_quantize_2d_row_chunked", return_value=fake_res) as mock_q,
                mock.patch.dict(sys.modules, {"torch": fake_torch, "utq.encode.math_ops": fake_math_ops}),
            ):
                res = he.quantize_embed_and_lm_head(
                    model_dir=mdir,
                    out_dir=odir,
                    embed_rate="4.0",
                    backend="metal",
                    index=_FakeIndex(),
                )
            self.assertEqual(opened, ["metal"])
            self.assertEqual(mock_q.call_count, 1)
            self.assertIsInstance(mock_q.call_args.args[0], _FakeMetalEnc)
            self.assertEqual(res["embed"]["shard"], he.EMBED_SHARD_NAME)
            self.assertTrue((odir / he.EMBED_SHARD_NAME).is_file())


if __name__ == "__main__":
    unittest.main()
