# SPDX-License-Identifier: Apache-2.0
"""Encoder common layer, provenance import closure, shard identity/builder, and quantizer parity tests."""
from __future__ import annotations

import array
import ast
import hashlib
import json
import os
import pathlib
import platform
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
UTQ_PY_PKG = UTQ_PY / "utq"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _native, calibrate  # noqa: E402
from utq.encode import cuda as cuda_enc, metal as metal_enc  # noqa: E402
from utq._core import enc_common, shard as core_shard  # noqa: E402
from utq.allocate import shard_pool_key  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    inspect_utq_safetensors,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)


def _resolve_utq_imports(rel_py: str, tree: ast.Module) -> set[str]:
    """Return dotted `utq.*` module targets referenced by `rel_py`."""
    parts = rel_py[:-3].split("/")
    pkg_parts = ["utq"] + parts[:-1]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "utq" or alias.name.startswith("utq."):
                    out.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module and (node.module == "utq" or node.module.startswith("utq.")):
                    out.add(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            out.add(f"{node.module}.{alias.name}")
            else:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
                if node.module:
                    mod = ".".join(base + node.module.split("."))
                    out.add(mod)
                    for alias in node.names:
                        if alias.name != "*":
                            out.add(f"{mod}.{alias.name}")
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            out.add(".".join(base + [alias.name]))
    return out


def _dotted_to_py_files(pkg_dir: pathlib.Path, dotted: str) -> list[pathlib.Path]:
    """Map a dotted `utq.*` import target to existing `.py` file(s) under `pkg_dir`."""
    if dotted == "utq":
        p = pkg_dir / "__init__.py"
        return [p] if p.is_file() else []
    sub = dotted.split(".", 1)[1].replace(".", "/")
    f = pkg_dir / f"{sub}.py"
    if f.is_file():
        return [f]
    init_p = pkg_dir / sub / "__init__.py"
    if init_p.is_file():
        return [init_p]
    return []


def _compute_encode_import_closure(pkg_dir: pathlib.Path, roots: tuple[str, ...]) -> set[str]:
    """Compute transitive `.py` import closure (relative posix paths) of the encode path."""
    queue_files: list[pathlib.Path] = []
    for root in roots:
        cand = pkg_dir / root
        if cand.is_file():
            queue_files.append(cand)
        else:
            pkg_cand = cand.with_suffix("") if cand.suffix == ".py" else cand
            if pkg_cand.is_dir() and (pkg_cand / "__init__.py").is_file():
                queue_files.extend(sorted(p for p in pkg_cand.rglob("*.py") if "__pycache__" not in p.parts))

    visited: set[str] = set()
    while queue_files:
        cur = queue_files.pop()
        rel = cur.relative_to(pkg_dir).as_posix()
        if rel in visited:
            continue
        visited.add(rel)
        # Importing any submodule also imports its parent packages' __init__.py
        parent = cur.parent
        while parent != pkg_dir and parent.is_dir():
            p_init = parent / "__init__.py"
            if p_init.is_file():
                p_rel = p_init.relative_to(pkg_dir).as_posix()
                if p_rel not in visited:
                    queue_files.append(p_init)
            parent = parent.parent
        tree = ast.parse(cur.read_text(encoding="utf-8"), filename=rel)
        for mod in _resolve_utq_imports(rel, tree):
            for target in _dotted_to_py_files(pkg_dir, mod):
                t_rel = target.relative_to(pkg_dir).as_posix()
                if t_rel not in visited:
                    queue_files.append(target)
    return visited


class TestEncoderCommonAndProvenance(unittest.TestCase):
    def test_provenance_covers_full_encode_import_closure(self) -> None:
        roots = (
            "encode/cuda.py",
            "encode/metal.py",
            "encode/math_ops.py",
            "pipeline.py",
            "embed_head.py",
            "calibrate.py",
            "pack.py",
            "adapters/base.py",
            "adapters/hf_generic.py",
            "_core",
        )
        closure = _compute_encode_import_closure(UTQ_PY_PKG, roots)
        self.assertGreater(len(closure), 15)
        ui_only = {"_core/encode_tui.py", "_core/term.py", "allocate/vram_budget.py"}

        for backend in ("cuda", "metal"):
            hashed = {
                p.relative_to(UTQ_PY_PKG).as_posix()
                for p in enc_common.collect_encoder_provenance_files(UTQ_PY_PKG, backend=backend)
            }
            for ui_mod in ui_only:
                self.assertNotIn(ui_mod, hashed, f"{backend} encoder provenance tag must exclude UI-only {ui_mod}")
            missing = sorted((closure - ui_only) - hashed)
            self.assertEqual(
                missing,
                [],
                f"{backend} encoder provenance tag omitted encode-path module(s): {missing}",
            )
            # Explicitly verify every required encoder / pipeline / core / pack area is represented
            self.assertTrue(any(r.startswith("pack/") or r == "pack.py" for r in hashed))
            self.assertTrue(any(r.startswith("_core/") for r in hashed))
            self.assertTrue(any(r.startswith("pipeline/") or r == "pipeline.py" for r in hashed))
            self.assertTrue(any(r.startswith("embed_head/") or r == "embed_head.py" for r in hashed))
            self.assertTrue(any(r.startswith("calibrate/") or r == "calibrate.py" for r in hashed))
            self.assertIn("encode/math_ops.py", hashed)
            self.assertIn("encode/cuda.py" if backend == "cuda" else "encode/metal.py", hashed)

    def test_provenance_tag_invalidates_on_any_py_dep_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_pkg = root / "pkg" / "utq"
            fake_root = root / "repo"
            (fake_pkg / "adapters").mkdir(parents=True)
            (fake_pkg / "_core").mkdir(parents=True)
            (fake_pkg / "encode").mkdir(parents=True)
            (fake_root / "quantizer").mkdir(parents=True)
            (fake_root / "include").mkdir(parents=True)

            for rel in (
                "adapters/base.py",
                "adapters/hf_generic.py",
                "calibrate.py",
                "decode.py",
                "embed_head.py",
                "encode/math_ops.py",
                "pack.py",
                "pipeline.py",
                "encode/cuda.py",
                "encode/metal.py",
                "_core/__init__.py",
                "_core/enc_common.py",
            ):
                (fake_pkg / rel).write_text(f"# {rel} v1\n", encoding="utf-8")
            (fake_root / "quantizer" / "utq_trellis_enc.cu").write_text("// cu\n", encoding="utf-8")
            (fake_root / "quantizer" / "utq_trellis_enc.metal").write_text("// metal\n", encoding="utf-8")
            (fake_root / "quantizer" / "utq_metal_enc.mm").write_text("// mm\n", encoding="utf-8")
            (fake_root / "include" / "utq_v1.h").write_text("// h\n", encoding="utf-8")

            clean_env = {
                "UTQ_SRC_DIR": "",
                "UTQ_CUDA_ENCODER_LIB": "",
                "UTQ_METAL_ENC_LIB": "",
                "UTQ_METAL_ENC_METALLIB": "",
            }
            with mock.patch.dict(os.environ, clean_env, clear=False):
                c0 = enc_common.cuda_encoder_source_tag(fake_pkg, fake_root)
                m0 = enc_common.metal_encoder_source_tag(fake_pkg, fake_root)
                self.assertEqual(len(c0), 12)
                self.assertTrue(m0.startswith("metal_"))

                # Mutating _core/enc_common.py MUST invalidate both CUDA and Metal tags
                (fake_pkg / "_core" / "enc_common.py").write_text("# enc_common v2\n", encoding="utf-8")
                c1 = enc_common.cuda_encoder_source_tag(fake_pkg, fake_root)
                m1 = enc_common.metal_encoder_source_tag(fake_pkg, fake_root)
                self.assertNotEqual(c0, c1)
                self.assertNotEqual(m0, m1)

    def test_find_nvcc_delegates_to_native_and_handles_empty_env_vars(self) -> None:
        with mock.patch.object(_native, "find_nvcc", return_value=("/opt/cuda/bin/nvcc", [], [])) as m_find:
            self.assertEqual(cuda_enc.find_nvcc(), ("/opt/cuda/bin/nvcc", [], []))
            m_find.assert_called_once()

        with mock.patch.object(_native, "find_nvcc", side_effect=FileNotFoundError("no nvcc")):
            with self.assertRaisesRegex(FileNotFoundError, "UTQ_CUDA_ENCODER_LIB"):
                cuda_enc.find_nvcc()

        # Empty UTQ_CACHE_DIR / UTQ_CUDA_ENCODER_LIB / UTQ_CUDA_ARCH treated as unset (never caches into CWD)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_home = root / "home"
            fake_cache = fake_home / ".cache" / "utq"
            fake_cache.mkdir(parents=True)
            fake_pkg = root / "utq"
            fake_repo = root / "repo"
            (fake_repo / "quantizer").mkdir(parents=True)
            (fake_repo / "include").mkdir(parents=True)
            src = fake_repo / "quantizer" / "utq_trellis_enc.cu"
            hdr = fake_repo / "include" / "utq_v1.h"
            src.write_text("// cu\n", encoding="utf-8")
            hdr.write_text("// h\n", encoding="utf-8")

            h = hashlib.sha256()
            h.update(src.read_bytes())
            h.update(hdr.read_bytes())
            h.update(f"sm_89:arch={platform.machine()}:nvcc=unknown".encode("utf-8"))
            cached_so = fake_cache / f"libutq_enc_sm_89_{h.hexdigest()[:12]}.so"
            cached_so.write_bytes(b"ELF")

            with (
                mock.patch.dict(
                    os.environ,
                    {"UTQ_CACHE_DIR": "", "UTQ_CUDA_ENCODER_LIB": "", "UTQ_SRC_DIR": ""},
                    clear=False,
                ),
                mock.patch.object(pathlib.Path, "home", return_value=fake_home),
                mock.patch.object(_native, "find_nvcc", side_effect=FileNotFoundError("no nvcc")),
            ):
                got = enc_common.ensure_libutq_enc(
                    device_id=0,
                    arch="sm_89",
                    pkg_dir=fake_pkg,
                    utq_root=fake_repo,
                )
                self.assertEqual(got, cached_so)

    def test_cuda_and_metal_public_exports_and_shapes_validation(self) -> None:
        self.assertEqual(cuda_enc.ensure_libutq_enc.__name__, "ensure_libutq_enc")
        self.assertEqual(metal_enc.ensure_libutq_metal_enc.__name__, "ensure_libutq_metal_enc")
        self.assertEqual(enc_common.validate_quantize_shapes((2, 64, 128), (128, 128), True), (2, 64, 128))
        self.assertEqual(enc_common.validate_quantize_shapes((2, 64, 128), (2, 128, 128), False), (2, 64, 128))
        with self.assertRaises(ValueError):
            enc_common.validate_quantize_shapes((2, 64, 128), (128, 128), False)
        with self.assertRaises(ValueError):
            enc_common.validate_quantize_shapes((2, 30, 128), None, True)


class _FakeArray(bytes):
    shape: tuple[int, ...]

    def __new__(cls, shape: list[int], raw: bytes) -> "_FakeArray":
        obj = super().__new__(cls, raw)
        obj.shape = tuple(shape)
        return obj


class TestShardCoreAndPromotedPackages(unittest.TestCase):
    def _make_fake_qres(self, *, rx2: int = 5, cid: int = 0) -> SimpleNamespace:
        tw = _FakeArray([1, 16, 4 * rx2], array.array("I", [0x11223344] * (16 * 4 * rx2)).tobytes())
        sr = _FakeArray([32], array.array("f", [0.25] * 32).tobytes())
        su = _FakeArray([4], array.array("I", [0x55AA55AA] * 4).tobytes())
        return SimpleNamespace(
            trellis_i32=tw,
            s_row_eff_f32=sr,
            su_i32=su,
            orig_shape=[30, 128],
            padded_shape=[32, 128],
            rate_x2=rx2,
            cb_id=cid,
            snr_db=19.5,
            h_err_pct=0.042,
            tb_closed=15,
            tb_fallback=1,
        )

    def test_shard_provenance_accumulator_resume_and_pool_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_dir = root / "out"
            pool_dir = root / "pool"
            out_dir.mkdir()
            pool_dir.mkdir()

            prov = core_shard.ShardProvenance(
                expected_rx2=5,
                expected_cid=0,
                expected_proj_rates=None,
                expected_proj_cbs=None,
                block_ldl=8,
                used_hessian=True,
                hessian_fingerprint="deadbeef12345678",
                seed=0x55545131,
                damp=1e-3,
                warm_steps=64,
                model_dir_name="demo-model",
                model_fingerprint="fp1234",
                scope="auto",
                adapter="hf_generic",
                encoder_tag="abc123def456",
                shrink_alpha=200.0,
                hessian_mode="fp",
            )

            acc = core_shard.LayerShardAccumulator()
            q0 = self._make_fake_qres(rx2=5, cid=0)
            q1 = self._make_fake_qres(rx2=5, cid=0)
            acc.add_target(
                "model.layers.0.self_attn.q_proj",
                q0,
                rate_x2=5,
                cb_id=0,
                su_group="L0_qkv",
                used_hessian=True,
                hessian_mode="pooled",
                tensor_spec_cls=TensorWriteSpec,
            )
            acc.add_target(
                "model.layers.0.self_attn.k_proj",
                q1,
                rate_x2=5,
                cb_id=0,
                su_group="L0_qkv",
                used_hessian=True,
                hessian_mode="pooled",
                tensor_spec_cls=TensorWriteSpec,
            )
            self.assertEqual(
                acc.su_aliases,
                {"model.layers.0.self_attn.k_proj": "model.layers.0.self_attn.q_proj.signs"},
            )
            self.assertEqual(
                acc.orig_shapes,
                {
                    "model.layers.0.self_attn.q_proj": [30, 128],
                    "model.layers.0.self_attn.k_proj": [30, 128],
                },
            )
            fb_pct, mean_snr, mean_herr = acc.summary_metrics()
            self.assertAlmostEqual(fb_pct, 100.0 * 2 / 32)
            self.assertAlmostEqual(mean_snr, 19.5)
            self.assertAlmostEqual(mean_herr, 0.042)

            meta = prov.build_metadata(
                layer_idx=0,
                format_version=UTQ_FORMAT_VERSION,
                mul_const=UTQ_MUL_CONST,
                bit_order=UTQ_BIT_ORDER,
                hessian_mode="pooled",
                cb_map=acc.cb_map,
                rate_map_proj=acc.rate_map_proj,
                target_stats=acc.target_stats,
                orig_shapes=acc.orig_shapes,
                su_aliases=acc.su_aliases,
            )
            shard_p = out_dir / "model-utq-L000.safetensors"
            write_aligned_safetensors_streaming(shard_p, acc.write_specs, metadata=meta)
            self.assertEqual(json.loads(meta["bpw_x2_map_json"])["model.layers.0.self_attn.q_proj"], 5)

            # 1. Exact resume hit
            self.assertEqual(
                core_shard.try_resume_or_pool_shard(
                    shard_p,
                    prov=prov,
                    layer_idx=0,
                    resume=True,
                    pool_dir=pool_dir,
                    verify_fn=verify_utq_safetensors,
                    inspect_fn=inspect_utq_safetensors,
                    pool_key_fn=shard_pool_key,
                ),
                "resume",
            )
            # 2. --no-resume bypasses both local resume and pool
            self.assertIsNone(
                core_shard.try_resume_or_pool_shard(
                    shard_p,
                    prov=prov,
                    layer_idx=0,
                    resume=False,
                    pool_dir=pool_dir,
                    verify_fn=verify_utq_safetensors,
                    inspect_fn=inspect_utq_safetensors,
                    pool_key_fn=shard_pool_key,
                )
            )
            # 3. Provenance mismatch (encoder_tag or seed change) invalidates resume
            bad_prov = core_shard.ShardProvenance(**{**prov.__dict__, "encoder_tag": "other_tag_12"})
            self.assertFalse(bad_prov.matches_shard(shard_p, verify_fn=verify_utq_safetensors))

            # 4. Pool save + reuse into fresh directory + tamper rejection
            pool_p = prov.pool_shard_path(pool_dir, 0, pool_key_fn=shard_pool_key)
            core_shard.save_to_pool(shard_p, pool_p, inspect_fn=inspect_utq_safetensors)
            out2_p = root / "out2" / "model-utq-L000.safetensors"
            self.assertEqual(
                core_shard.try_resume_or_pool_shard(
                    out2_p,
                    prov=prov,
                    layer_idx=0,
                    resume=True,
                    pool_dir=pool_dir,
                    verify_fn=verify_utq_safetensors,
                    inspect_fn=inspect_utq_safetensors,
                    pool_key_fn=shard_pool_key,
                ),
                "pool",
            )
            self.assertTrue(out2_p.is_file())
            self.assertEqual(out2_p.read_bytes(), shard_p.read_bytes())

            # Corrupt pool SHA-256 sidecar -> fail closed
            pool_p.with_suffix(pool_p.suffix + ".sha256").write_text("0" * 64 + "  bad.safetensors\n", encoding="utf-8")
            out3_p = root / "out3" / "model-utq-L000.safetensors"
            self.assertIsNone(
                core_shard.try_resume_or_pool_shard(
                    out3_p,
                    prov=prov,
                    layer_idx=0,
                    resume=True,
                    pool_dir=pool_dir,
                    verify_fn=verify_utq_safetensors,
                    inspect_fn=inspect_utq_safetensors,
                    pool_key_fn=shard_pool_key,
                )
            )
            self.assertFalse(out3_p.exists())

    def test_calibrate_dense_guard_wording_and_su_tags_frozen(self) -> None:
        cal_dir = UTQ_PY_PKG / "calibrate"
        self.assertTrue(cal_dir.is_dir())
        for pyf in sorted(cal_dir.rglob("*.py")):
            src = pyf.read_text(encoding="utf-8")
            self.assertNotIn(
                "`utq calibrate` in v0.1.0 supports dense decoder layers only",
                src,
                f"Stale dense-only calibrate claim found in {pyf.name}",
            )
            self.assertNotIn(
                "`utq calibrate` in v0.1.0 supports standard dense/hybrid decoder layers",
                src,
                f"Stale dense-only calibrate claim found in {pyf.name}",
            )

        # Frozen s_u tag derivation parity
        dense_layer = SimpleNamespace(
            self_attn=SimpleNamespace(q_proj=object(), k_proj=object(), v_proj=object(), o_proj=object()),
            linear_attn=SimpleNamespace(in_proj_qkv=object(), in_proj_z=object(), out_proj=object()),
            mlp=SimpleNamespace(gate_proj=object(), up_proj=object(), down_proj=object()),
        )
        tags = [sug for _, _, sug, _ in calibrate._iter_layer_linear_groups(dense_layer, "model.layers.0")]
        self.assertEqual(
            tags,
            ["attn_in", "attn_in", "attn_in", "attn_out", "lin_in", "lin_in", "lin_out", "mlp_in", "mlp_in", "mlp_dn"],
        )
        # Verify frozen seed formula matches 0.1.0 bit-for-bit
        kh = int.from_bytes(hashlib.sha256(b"L3_attn_in").digest()[:4], "little")
        expected_seed = (0x55545131 ^ (3 * 0x9E3779B9) ^ kh) & 0xFFFFFFFF
        self.assertEqual(core_shard.derive_layer_su_seed(0x55545131, 3, "L3_attn_in"), expected_seed)


ALL_15_UTQ_MODES: tuple[tuple[int, int], ...] = (
    (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
    (1, 8), (2, 8), (1, 9), (2, 9), (1, 10),
    (2, 10), (1, 11), (2, 11), (1, 12), (2, 12),
)


class TestUnifiedQuantizerDelegationOffline(unittest.TestCase):
    def test_head_embed_and_calibrate_delegate_to_quantize_weight_utq(self) -> None:
        from utq import embed_head as head_embed
        from utq.encode import math_ops

        fake_w = SimpleNamespace(ndim=2, shape=(64, 128))
        sentinel = object()

        with mock.patch.object(math_ops, "quantize_weight_utq", return_value=sentinel) as m_q:
            res = head_embed.quantize_aux_matrix(
                enc="ENC",
                W=fake_w,
                H="H_MAT",
                su_f32="SU",
                rate_x2=8,
                cb_id=2,
                damp=1e-3,
                block_ldl=8,
                warm_steps=64,
                row_chunk=32,
            )
            self.assertIs(res, sentinel)
            self.assertEqual(m_q.call_count, 1)
            self.assertEqual(m_q.call_args.kwargs["row_chunk"], 32)
            self.assertIs(m_q.call_args.kwargs["W"], fake_w)

        with self.assertRaises(ValueError):
            head_embed.quantize_aux_matrix(
                enc="ENC", W=fake_w, H=None, su_f32="SU",
                rate_x2=8, cb_id=2, damp=1e-3, block_ldl=8, warm_steps=64, row_chunk=33,
            )

        with mock.patch.object(math_ops, "quantize_weight_utq", return_value=sentinel) as m_q:
            res2 = calibrate._quantize_dense_precomputed(
                enc="ENC", W=fake_w, su_dev="SU", H128="H128", H_rot="HROT", d_L="DL",
                rate_x2=5, cb_id=0, warm_steps=64,
            )
            self.assertIs(res2, sentinel)
            self.assertEqual(m_q.call_count, 1)
            pre = m_q.call_args.kwargs["precomputed"]
            self.assertIsInstance(pre, math_ops.PrecomputedRotation)
            self.assertEqual((pre.H128, pre.H_rot, pre.d_L), ("H128", "HROT", "DL"))


_RUN_ENC_PARITY = os.environ.get("UTQ_RUN_ENC_PARITY", "").strip().lower() in ("1", "true", "yes")


def _det_f32_tensor(shape: tuple[int, ...], seed: int, scale: float = 1.0) -> object:
    import torch

    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    acc = torch.zeros(n, dtype=torch.int64)
    for k in range(4):
        x = (idx + ((seed + k * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        x = (x ^ (x >> 16)) & 0xFFFFFFFF
        acc = acc + ((x >> 10) - (1 << 21))
    return (acc.to(torch.float32) * (scale / float(1 << 21))).reshape(shape).contiguous()


def _qres_payload_sha256(qres: object) -> dict[str, object]:
    def _sha(t: object) -> str:
        raw = t.detach().cpu().contiguous().numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    out: dict[str, object] = {
        "trellis_sha256": _sha(qres.trellis_i32),
        "s_row_sha256": _sha(qres.s_row_eff_f32),
        "su_sha256": _sha(qres.su_i32),
        "orig_shape": list(qres.orig_shape),
        "padded_shape": list(qres.padded_shape),
        "tb_closed": int(qres.tb_closed),
        "tb_fallback": int(qres.tb_fallback),
        "snr_db": round(float(qres.snr_db), 4),
        "h_err_pct": round(float(qres.h_err_pct), 5),
    }
    if getattr(qres, "Wq_orig", None) is not None:
        out["wq_sha256"] = _sha(qres.Wq_orig)
        out["wq_shape"] = list(qres.Wq_orig.shape)
    return out


@unittest.skipUnless(
    _RUN_ENC_PARITY,
    "Opt-in live CUDA/Metal 15-mode bit-exact parity disabled (set UTQ_RUN_ENC_PARITY=1)",
)
class TestQuantizer15ModeBitExactParity(unittest.TestCase):
    """Bit-exact 15-mode payload SHA-256 verification across dense, MoE, and embed/lm_head on CUDA & Metal."""

    @staticmethod
    def _open_backend_encoder() -> tuple[str, object]:
        import torch

        req = os.environ.get("UTQ_ENC_BACKEND", "auto").strip().lower()
        if req in ("cuda", "auto") and torch.cuda.is_available():
            return "cuda", cuda_enc.UtqCudaEncoder(device_id=0)
        if req in ("metal", "auto") and metal_enc.is_metal_encoder_available():
            return "metal", metal_enc.UtqMetalEncoder(device_id=0)
        raise unittest.SkipTest(f"Requested encoder backend {req!r} unavailable on this host")

    def test_all_15_modes_dense_moe_and_head_embed_bit_exact(self) -> None:
        import torch

        from utq import embed_head as head_embed
        from utq.encode import math_ops

        backend, enc = self._open_backend_encoder()
        enc_dev = getattr(enc, "torch_device", None)
        dev = torch.device(enc_dev) if enc_dev is not None else torch.device(f"cuda:{enc.device_id}")

        # Deterministic SPD Hessians & weights (dense unaligned N=50, MoE E=4 N=64, aux N=100, padded K=200->256)
        k_dim = 128
        a_dense = _det_f32_tensor((k_dim, k_dim), seed=1001, scale=0.25).to(torch.float64)
        h_dense = (a_dense.T @ a_dense) / float(k_dim) + 0.5 * torch.eye(k_dim, dtype=torch.float64)
        w_dense = _det_f32_tensor((50, k_dim), seed=1002, scale=0.5)

        k_pad_orig = 200
        a_padk = _det_f32_tensor((k_pad_orig, k_pad_orig), seed=4001, scale=0.25).to(torch.float64)
        h_padk = (a_padk.T @ a_padk) / float(k_pad_orig) + 0.5 * torch.eye(k_pad_orig, dtype=torch.float64)
        w_padk = _det_f32_tensor((50, k_pad_orig), seed=4002, scale=0.5)
        su_256 = math_ops.make_rademacher_su(256, 0x55545132, device=dev)

        a_moe = _det_f32_tensor((4, k_dim, k_dim), seed=2001, scale=0.25).to(torch.float64)
        h_moe = torch.bmm(a_moe.transpose(-1, -2), a_moe) / float(k_dim) + 0.5 * torch.eye(
            k_dim, dtype=torch.float64
        ).unsqueeze(0)
        w_moe = _det_f32_tensor((4, 64, k_dim), seed=2002, scale=0.5)

        w_aux = _det_f32_tensor((100, k_dim), seed=3001, scale=0.5)
        su = math_ops.make_rademacher_su(k_dim, 0x55545131, device=dev)
        h128 = math_ops.make_hadamard_128(dev, dtype=torch.float32)
        h_rot_dense = math_ops.rotate_hessian_su_h128(h_dense.to(device=dev), su, h128)
        d_l_dense = math_ops.compute_ldlq_factor_fp64(h_rot_dense, damp=1e-3, block_size=8)
        h_rot_dense_cpu = h_rot_dense.cpu()

        digests: dict[str, dict[str, object]] = {}
        with enc:
            for cb_id, rx2 in ALL_15_UTQ_MODES:
                mkey = f"cb{cb_id}_rx2_{rx2}"
                q_dense = math_ops.quantize_weight_utq(
                    enc, w_dense, h_dense, su, rx2, cb_id=cb_id, damp=1e-3, block_ldl=8,
                    shared_H=True, chunk_experts=1, warm_steps=64,
                )
                q_pre = calibrate._quantize_dense_precomputed(
                    enc, w_dense.to(device=dev), su, h128, h_rot_dense_cpu, d_l_dense,
                    rate_x2=rx2, cb_id=cb_id, warm_steps=64,
                )
                d_dense = _qres_payload_sha256(q_dense)
                d_pre = _qres_payload_sha256(q_pre)
                self.assertEqual(d_dense, d_pre, f"[{backend} {mkey}] dense vs precomputed mismatch")

                q_moe = math_ops.quantize_weight_utq(
                    enc, w_moe, h_moe, su, rx2, cb_id=cb_id, damp=1e-3, block_ldl=8,
                    shared_H=False, chunk_experts=2, warm_steps=64,
                )
                d_moe = _qres_payload_sha256(q_moe)

                q_emb_full = head_embed.quantize_aux_matrix(
                    enc, w_aux, None, su, rate_x2=rx2, cb_id=cb_id, damp=1e-3, block_ldl=8,
                    warm_steps=64, row_chunk=16384,
                )
                q_emb_chk = head_embed.quantize_aux_matrix(
                    enc, w_aux, None, su, rate_x2=rx2, cb_id=cb_id, damp=1e-3, block_ldl=8,
                    warm_steps=64, row_chunk=32,
                )
                d_emb_full = _qres_payload_sha256(q_emb_full)
                d_emb_chk = _qres_payload_sha256(q_emb_chk)
                self.assertEqual(d_emb_full, d_emb_chk, f"[{backend} {mkey}] embed full vs chunked mismatch")

                q_head_full = head_embed.quantize_aux_matrix(
                    enc, w_aux, h_dense, su, rate_x2=rx2, cb_id=cb_id, damp=1e-3, block_ldl=8,
                    warm_steps=64, row_chunk=16384,
                )
                q_head_chk = head_embed.quantize_aux_matrix(
                    enc, w_aux, h_dense, su, rate_x2=rx2, cb_id=cb_id, damp=1e-3, block_ldl=8,
                    warm_steps=64, row_chunk=32,
                )
                d_head_full = _qres_payload_sha256(q_head_full)
                d_head_chk = _qres_payload_sha256(q_head_chk)
                self.assertEqual(d_head_full, d_head_chk, f"[{backend} {mkey}] lm_head full vs chunked mismatch")

                digests[mkey] = {
                    "dense": d_dense,
                    "moe": d_moe,
                    "embed": d_emb_chk,
                    "lm_head": d_head_chk,
                }

            # Verify padded-K (K=200 -> 256) and return_wq=True exactness + chunked parity
            q_padk_full = math_ops.quantize_weight_utq(
                enc, w_padk, h_padk, su_256, 8, cb_id=2, damp=1e-3, block_ldl=8,
                shared_H=True, chunk_experts=1, warm_steps=64, return_wq=True,
            )
            q_padk_chk = math_ops.quantize_weight_utq(
                enc, w_padk, h_padk, su_256, 8, cb_id=2, damp=1e-3, block_ldl=8,
                shared_H=True, chunk_experts=1, warm_steps=64, return_wq=True, row_chunk=32,
            )
            self.assertEqual(tuple(q_padk_full.Wq_orig.shape), (50, 200))
            self.assertEqual(q_padk_full.padded_shape, [64, 256])
            self.assertEqual(
                _qres_payload_sha256(q_padk_full),
                _qres_payload_sha256(q_padk_chk),
                f"[{backend}] padded-K (200->256) return_wq full vs chunked mismatch",
            )
            digests["padded_k200_return_wq"] = _qres_payload_sha256(q_padk_full)

        dump_p = os.environ.get("UTQ_ENC_DUMP_JSON", "").strip()
        if dump_p:
            pathlib.Path(dump_p).write_text(
                json.dumps({"backend": backend, "digests": digests}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        cmp_p = os.environ.get("UTQ_ENC_COMPARE_JSON", "").strip()
        if cmp_p:
            ref = json.loads(pathlib.Path(cmp_p).read_text(encoding="utf-8"))
            self.assertEqual(ref.get("backend"), backend)
            self.assertEqual(digests, ref["digests"], f"[{backend}] bit-exact 15-mode encoder SHA-256 mismatch!")


if __name__ == "__main__":
    unittest.main()
