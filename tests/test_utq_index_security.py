# SPDX-License-Identifier: Apache-2.0
"""Negative & security regression tests for Source Bank, Range Assembly, Publish, MLX TP, and Verifier."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import socketserver
import struct
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core.compat import shard_compat_fingerprint_from_header  # noqa: E402
from utq.allocate import evaluate_kl_gate, plan_source_mix  # noqa: E402
from utq.index import (  # noqa: E402
    mix_from_recipe,
    compute_source_stats,
    build_utq_index,
    publish_recipe_to_hf,
    verify_utq_index,
)
from utq.index.builder import _inspect_hf_source  # noqa: E402
from utq.index.range_io import _RangeShardSource  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    finalize_utq_dir,
    validate_index_doc,
    validate_recipe_doc,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)


def _mk_donor(
    donor_dir: pathlib.Path,
    *,
    rate_x2: int = 3,
    cb_id: int = 0,
    n_layers: int = 1,
    e_dim: int = 4,
    wfp: str = "c" * 64,
    seed: str | None = "0x55545131",
    model_fp: str | None = "a" * 64,
    weight_fp_prefix: str | None = "ab",
    encoder_tag: str = "enc_v1",
    tw_salt: int = 0,
    packaging_mode: str = "overlay",
    extra_lm_head: bool = False,
    orig_shapes: bool = False,
) -> None:
    donor_dir.mkdir(parents=True, exist_ok=True)
    nw = 4 * rate_x2
    su_raw = struct.pack("<4I", 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)
    for li in range(n_layers):
        pfx = f"model.layers.{li}.mlp.experts"
        sr_vals = [float(e + 1) * (1.0 + 0.5 * li) for e in range(e_dim) for _ in range(32)]
        sr_raw = struct.pack(f"<{e_dim * 32}f", *sr_vals)
        tw_raw = struct.pack(
            f"<{e_dim * 16 * nw}I",
            *([(e * 1000 + li * 100 + i + rate_x2 + tw_salt) & 0xFFFFFFFF for e in range(e_dim) for i in range(16 * nw)]),
        )
        specs = [
            TensorWriteSpec(f"{pfx}.gate_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_raw),
            TensorWriteSpec(f"{pfx}.gate_proj.scales", "F32", [e_dim, 32], sr_raw),
            TensorWriteSpec(f"{pfx}.gate_proj.signs", "U32", [4], su_raw),
            TensorWriteSpec(f"{pfx}.up_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_raw),
            TensorWriteSpec(f"{pfx}.up_proj.scales", "F32", [e_dim, 32], sr_raw),
            TensorWriteSpec(f"{pfx}.down_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_raw),
            TensorWriteSpec(f"{pfx}.down_proj.scales", "F32", [e_dim, 32], sr_raw),
            TensorWriteSpec(f"{pfx}.down_proj.signs", "U32", [4], su_raw),
        ]
        meta: dict[str, str] = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
            "mul_const": "0x6B859E4D",
            "bit_order": "lsb_ring",
            "scale_factor": "128.0",
            "bpw_x2": str(rate_x2),
            "codebook_id": str(cb_id),
            "encoder_tag": encoder_tag,
            "scope": "experts",
            "layer_idx": str(li),
            "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
        }
        if model_fp is not None:
            meta["model_fingerprint"] = model_fp
        if weight_fp_prefix is not None:
            meta["weight_content_fp"] = f"{weight_fp_prefix}{li:02x}" + wfp[4:]
        if seed is not None:
            meta["seed"] = seed
        if orig_shapes:
            meta["orig_shapes_json"] = json.dumps({f"{pfx}.gate_proj": [e_dim, 30, 120]})
        write_aligned_safetensors_streaming(donor_dir / f"model-utq-L{li:03d}.safetensors", specs, metadata=meta)

    if extra_lm_head:
        dense_tw = struct.pack(f"<{16 * nw}I", *([1] * (16 * nw)))
        dense_sr = struct.pack("<32f", *([1.0] * 32))
        d_specs = [
            TensorWriteSpec("lm_head.trellis", "U32", [1, 16, nw], dense_tw),
            TensorWriteSpec("lm_head.scales", "F32", [32], dense_sr),
            TensorWriteSpec("lm_head.signs", "U32", [4], su_raw),
        ]
        d_meta = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "mul_const": "0x6B859E4D",
            "bit_order": "lsb_ring",
            "bpw_x2": str(rate_x2),
            "codebook_id": str(cb_id),
            "model_fingerprint": model_fp or ("a" * 64),
            "seed": seed or "0x55545131",
        }
        write_aligned_safetensors_streaming(donor_dir / "model-utq-lm_head.safetensors", d_specs, metadata=d_meta)

    (donor_dir / "utq_config.json").write_text(
        json.dumps(
            {
                "packaging_mode": packaging_mode,
                "base_model": "org/TestMoE",
                "base_revision": "0" * 40,
                "base_manifest_sha256": "d" * 64,
            }
        ),
        encoding="utf-8",
    )


class _SimpleRangeServer:
    def __init__(self, root_dir: pathlib.Path, *, bad_content_range: bool = False) -> None:
        self.root_dir = root_dir
        self.bad_content_range = bad_content_range

    def __enter__(self) -> "_SimpleRangeServer":
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                rel = self.path.lstrip("/")
                fp = parent.root_dir / rel
                if not fp.is_file():
                    self.send_error(404)
                    return
                data = fp.read_bytes()
                rng = self.headers.get("Range", "")
                if rng.startswith("bytes="):
                    s_s, e_s = rng[6:].split("-", 1)
                    s, e = int(s_s), int(e_s)
                    chunk = data[s : e + 1]
                    self.send_response(206)
                    tot_hdr = e if parent.bad_content_range else len(data)
                    self.send_header("Content-Range", f"bytes {s}-{e}/{tot_hdr}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_error(400)

        self.srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2)


class TestBankHardeningPass2(unittest.TestCase):
    def test_publish_privacy_fails_closed_on_503_and_post_create_public(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/M")
            sz = (d15 / "model-utq-L000.safetensors").stat().st_size
            rec = plan_source_mix(bank, target_gib=(sz + 64) / float(1 << 30), granularity="layer")

            class _Error503Api:
                def repo_info(self, **_kw: Any) -> Any:
                    raise RuntimeError("503 Service Unavailable")

                def create_repo(self, **_kw: Any) -> None:
                    raise AssertionError("must not call create_repo after repo_info failure")

            with self.assertRaisesRegex(RuntimeError, "failed to verify repo visibility"):
                publish_recipe_to_hf(rec, "alice/Priv", private=True, _api=_Error503Api())

            class RepositoryNotFoundError(Exception):
                response = SimpleNamespace(status_code=404)

            class _FlipPublicApi:
                def __init__(self) -> None:
                    self.created = False

                def repo_info(self, **_kw: Any) -> Any:
                    if not self.created:
                        raise RepositoryNotFoundError("404")
                    return SimpleNamespace(private=False)

                def create_repo(self, **_kw: Any) -> None:
                    self.created = True

                def upload_file(self, **_kw: Any) -> None:
                    raise AssertionError("must not upload when post-create repo is public")

            with self.assertRaisesRegex(ValueError, "existing PUBLIC repo"):
                publish_recipe_to_hf(rec, "alice/Priv", private=True, _api=_FlipPublicApi())

    def test_publish_zero_upload_rejects_tampered_remote_header_and_sanitizes_components(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20_tampered = root / "d20_bad"
            _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=1, orig_shapes=True)
            _mk_donor(d20_tampered, rate_x2=6, cb_id=0, n_layers=1)  # rate=6 served under rate=4 donor!
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/M")
            cfp = bank["compat_fingerprint"]
            bad_sz = (d20_tampered / "model-utq-L000.safetensors").stat().st_size

            class _PrivApi:
                def repo_info(self, **_kw: Any) -> Any:
                    return SimpleNamespace(private=True)

                def create_repo(self, **_kw: Any) -> None:
                    pass

                def create_commit(self, **_kw: Any) -> None:
                    raise AssertionError("must not commit tampered remote header")

            class _Op:
                def __init__(self, **kw: Any) -> None:
                    self.__dict__.update(kw)

            bad_rec = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/M",
                "base_manifest_sha256": "d" * 64,
                "compat_fingerprint": cfp,
                "sources": {
                    "r4_cb0": {
                        "source_kind": "hf",
                        "author": "alice",
                        "repo_id": "alice/d20_bad",
                        "revision": "1" * 40,
                        "bpw_x2": 4,
                        "codebook_id": 0,
                        "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": bad_sz}},
                    }
                },
                "layers": {"0": {"mode": "whole_layer", "source": "r4_cb0"}},
            }
            fake_hub = types.SimpleNamespace(CommitOperationAdd=_Op, CommitOperationCopy=_Op)
            with _SimpleRangeServer(root) as srv:
                def rurl(repo_id: str, rev: str, fn: str) -> str:
                    return f"http://127.0.0.1:{srv.port}/{repo_id.split('/', 1)[1]}/{fn}"

                with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                    with self.assertRaisesRegex(ValueError, "remote header"):
                        publish_recipe_to_hf(bad_rec, "alice/Out", private=True, _api=_PrivApi(), url_resolver=rurl)

            # Streaming local publish must allowlist-sanitize selected_components, redact local donors, and match recipe_sha256
            sz15 = (d15 / "model-utq-L000.safetensors").stat().st_size
            rec_loc = plan_source_mix(bank, target_gib=(sz15 + 64) / float(1 << 30), granularity="layer")
            rec_loc.pop("recipe_sha256", None)
            rec_loc["selected_components"] = {
                "dense": {
                    "variant": "bf16",
                    "path": "/secret/local/dense",
                    "local_dir": "/secret/local_dir",
                    "files": "/etc/passwd",
                },
                "per_layer_embed": {"variant": "bf16", "files": ["C:/data/secret/file.bin"]},
            }
            uploads: dict[str, bytes] = {}

            class _UploadApi:
                def repo_info(self, **_kw: Any) -> Any:
                    return SimpleNamespace(private=True, sha="1" * 40)

                def list_repo_files(self, **_kw: Any) -> list[str]:
                    return []

                def create_commit(self, **kw: Any) -> None:
                    for op in kw["operations"]:
                        uploads[op.path_in_repo] = op.path_or_fileobj

                def create_repo(self, **_kw: Any) -> None:
                    pass

                def upload_file(self, **kw: Any) -> None:
                    uploads[kw["path_in_repo"]] = pathlib.Path(kw["path_or_fileobj"]).read_bytes()

            publish_recipe_to_hf(rec_loc, "alice/CleanOut", private=True, _api=_UploadApi())
            up_txt = uploads["utq_recipe.json"].decode("utf-8")
            up_rec = json.loads(up_txt)
            up_cfg = json.loads(uploads["utq_config.json"].decode("utf-8"))
            for leaked in ("/secret/local/dense", "/secret/local_dir", "/etc/passwd", "C:/data/secret"):
                self.assertNotIn(leaked, up_txt)
            self.assertTrue(up_rec.get("provenance_only"))
            validate_recipe_doc(up_rec, allow_local=False, allow_redacted=True)
            with self.assertRaisesRegex(ValueError, "local_redacted"):
                mix_from_recipe(up_rec, root / "no_replay")
            self.assertEqual(up_cfg["recipe_sha256"], up_rec["recipe_sha256"])

    def test_provenance_missing_from_all_donors_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required provenance"):
            shard_compat_fingerprint_from_header({"__metadata__": {}})
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0, weight_fp_prefix=None)
            _mk_donor(d20, rate_x2=4, cb_id=0, weight_fp_prefix=None)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/M")
            sz20 = (d20 / "model-utq-L000.safetensors").stat().st_size
            rec = plan_source_mix(bank, target_gib=(sz20 + 64) / float(1 << 30), granularity="projection")
            rec.pop("recipe_sha256", None)
            rec["layers"]["0"] = {
                "mode": "per_projection",
                "projections": {"gate_proj": "r3_cb0", "up_proj": "r3_cb0", "down_proj": "r4_cb0"},
            }
            with self.assertRaisesRegex(ValueError, "weight_content_fp"):
                mix_from_recipe(rec, root / "out")

    def test_same_rate_donor_swap_re_assembles_and_symlink_destination_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d_a = root / "mint_a"
            d_b = root / "mint_b"
            _mk_donor(d_a, rate_x2=3, cb_id=0, tw_salt=1, encoder_tag="mint_A")
            _mk_donor(d_b, rate_x2=3, cb_id=0, tw_salt=999, encoder_tag="mint_B")
            bank_a = build_utq_index([d_a], out_path=root / "ba.json", base_model="org/M")
            bank_b = build_utq_index([d_b], out_path=root / "bb.json", base_model="org/M")
            sz = (d_a / "model-utq-L000.safetensors").stat().st_size
            rec_a = plan_source_mix(bank_a, target_gib=(sz + 64) / float(1 << 30), granularity="layer")
            rec_b = plan_source_mix(bank_b, target_gib=(sz + 64) / float(1 << 30), granularity="layer")
            # Strip sha256 from both recipes to simulate legacy HF donor without sha256
            rec_a.pop("recipe_sha256", None)
            rec_b.pop("recipe_sha256", None)
            rec_a["sources"]["r3_cb0"]["shards"]["0"].pop("sha256", None)
            rec_b["sources"]["r3_cb0"]["shards"]["0"].pop("sha256", None)

            out = root / "out"
            mix_from_recipe(rec_a, out)
            # Same recipe resumes cleanly via utq_mix_state.json
            r_same = mix_from_recipe(rec_a, out)
            self.assertEqual(r_same["skipped_verified"], 1)
            # Switching to same-size mint B MUST re-assemble (never skip stale mint A!)
            r_swap = mix_from_recipe(rec_b, out)
            self.assertEqual(r_swap["mixed_layers"], 1)
            self.assertEqual(r_swap["skipped_verified"], 0)
            self.assertEqual(
                (out / "model-utq-L000.safetensors").read_bytes(),
                (d_b / "model-utq-L000.safetensors").read_bytes(),
            )

            # Symlink destination must fail closed without touching target
            sym_out = root / "sym_out"
            sym_out.mkdir()
            victim = root / "victim.bin"
            victim.write_bytes(b"KEEP_ME")
            os.symlink(victim, sym_out / "model-utq-L000.safetensors")
            with self.assertRaisesRegex(ValueError, "symlink"):
                mix_from_recipe(rec_a, sym_out)
            self.assertEqual(victim.read_bytes(), b"KEEP_ME")

    def test_builder_overlay_only_manifest_lm_head_mixed_tag_and_hf_lfs_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d_comp = root / "d_complete"
            _mk_donor(d_comp, rate_x2=3, cb_id=0, packaging_mode="complete", extra_lm_head=True)
            # Extra lm_head shard must NOT break bank build or backfill!
            st = compute_source_stats(d_comp, base_model="org/M")
            self.assertIn("0", st["layers"])
            bank = build_utq_index([d_comp], out_path=root / "b.json", base_model="org/M")
            # Complete-mode base_manifest_sha256 must NOT leak into overlay bank!
            self.assertNotIn("base_manifest_sha256", bank)

            # Tampered local shard same size must fail verify_utq_index via SHA-256!
            sp = d_comp / "model-utq-L000.safetensors"
            orig_b = bytearray(sp.read_bytes())
            orig_b[-1] ^= 0xFF
            sp.write_bytes(bytes(orig_b))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_utq_index(root / "b.json")

            # Mixed encoder_tag donors must fail early at build_utq_index!
            d1 = root / "d1"
            d2 = root / "d2"
            _mk_donor(d1, rate_x2=3, cb_id=0, encoder_tag="tag_one")
            _mk_donor(d2, rate_x2=4, cb_id=0, encoder_tag="tag_two")
            with self.assertRaisesRegex(ValueError, "encoder_tag"):
                build_utq_index([d1, d2], out_path=root / "bmix.json", base_model="org/M")

            # _inspect_hf_source extracts LFS sha256 from repo_info(files_metadata=True)
            cfg_p = root / "hf_cfg.json"
            cfg_p.write_text(
                json.dumps(
                    {
                        "packaging_mode": "overlay",
                        "base_model": "org/M",
                        "compat_fingerprint": "f" * 64,
                        "tensors": {"m.0.w": {"kind": "moe", "bpw_x2": 3, "codebook_id": 0}},
                    }
                ),
                encoding="utf-8",
            )
            fake_info = SimpleNamespace(
                sha="9" * 40,
                siblings=[
                    SimpleNamespace(rfilename="utq_config.json", size=128, lfs=None),
                    SimpleNamespace(
                        rfilename="model-utq-L000.safetensors",
                        size=16384,
                        lfs={"sha256": "e" * 64},
                    ),
                ],
            )

            class _FakeHubApi:
                def __init__(self, **_kw: Any) -> None:
                    pass

                def repo_info(self, **_kw: Any) -> Any:
                    return fake_info

            fake_hub = types.SimpleNamespace(
                HfApi=_FakeHubApi,
                hf_hub_download=lambda **_kw: str(cfg_p),
            )
            with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                insp = _inspect_hf_source("alice/M-UTQ-1.5bpw")
            self.assertEqual(insp["shards"]["0"]["sha256"], "e" * 64)

    def test_dup_shard_filename_incomplete_proj_and_stale_pruning(self) -> None:
        bad_bank = {
            "schema_version": "utq.index.v1",
            "base_model": "org/M",
            "compat_fingerprint": "a" * 64,
            "sources": [
                {
                    "source_kind": "hf",
                    "repo_id": "alice/M",
                    "revision": "1" * 40,
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "shards": {
                        "0": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384},
                        "1": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384},
                    },
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "duplicate shard filename"):
            validate_index_doc(bad_bank)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            _mk_donor(d20, rate_x2=4, cb_id=0)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/M")
            sz20 = (d20 / "model-utq-L000.safetensors").stat().st_size
            rec = plan_source_mix(bank, target_gib=(sz20 + 64) / float(1 << 30), granularity="layer")

            # Incomplete per_proj omitting down_proj must fail closed
            bad_proj = json.loads(json.dumps(rec))
            bad_proj.pop("recipe_sha256", None)
            bad_proj["layers"]["0"] = {"mode": "per_projection", "projections": {"gate_proj": "r3_cb0", "up_proj": "r4_cb0"}}
            with self.assertRaisesRegex(ValueError, "do not match source shard roles"):
                mix_from_recipe(bad_proj, root / "bad_out")

            # Pruning must delete ONLY prior assembled layer shards whose current SHA matches owned state
            out = root / "clean_out"
            out.mkdir()
            stale = out / "model-utq-L099.safetensors"
            stale.write_bytes(b"stale")
            stale_sha = hashlib.sha256(b"stale").hexdigest()
            user_keep = out / "model-utq-lm_head.safetensors"
            user_keep.write_bytes(b"USER_LM_HEAD")
            (out / "utq_mix_state.json").write_text(
                json.dumps({"old_recipe": {"99": {"filename": "model-utq-L099.safetensors", "sha256": stale_sha}}}),
                encoding="utf-8",
            )
            mix_from_recipe(rec, out, finalize=False)
            self.assertFalse(stale.exists())
            self.assertTrue(user_keep.exists())
            user_keep.unlink()
            mix_from_recipe(rec, out, finalize=True)
            self.assertTrue(verify_utq_dir(out, strict_utq=True)["ok"])

    def test_stage1_kl_gate_mlx_tp_handle_content_range_and_complete_v2_config(self) -> None:
        # P1 #7: uniform_kl < 0.010 without domain/fit override MUST STOP even if top1 < 98.5
        gate = evaluate_kl_gate(0.009, 0.005, uniform_top1=98.0)
        self.assertEqual(gate["decision"], "STOP")
        self.assertFalse(gate["proceed"])

        # P1 #6: _UTQPerExpertProjHandle inherits _UTQSwitchProjHandle for mlx_plugin/tp.py
        from utq.mlx.moe import _UTQSwitchProjHandle
        from utq.mlx.per_expert import _UTQPerExpertProjHandle

        self.assertTrue(issubclass(_UTQPerExpertProjHandle, _UTQSwitchProjHandle))
        calls: list[tuple[Any, ...]] = []

        class _FakeOwner:
            def shard_projection(self, role: str, sharding: str, **kw: Any) -> None:
                calls.append((role, sharding, kw.get("_from_shard_inplace")))

        h = _UTQPerExpertProjHandle(_FakeOwner(), "down")
        self.assertIsInstance(h, _UTQSwitchProjHandle)
        h.owner.shard_projection(h.role, "sharded-to-all", _from_shard_inplace=True)
        self.assertEqual(calls, [("down", "sharded-to-all", True)])

        # P2: stats.py rejects empty Hessian dict when hessian_dir is given
        try:
            import torch

            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                d15 = root / "d15"
                d20 = root / "d20"
                hdir = root / "hess"
                hdir.mkdir()
                _mk_donor(d15, rate_x2=3, cb_id=0)
                _mk_donor(d20, rate_x2=4, cb_id=0)
                torch.save({}, str(hdir / "layer_000.pt"))
                with self.assertRaisesRegex(ValueError, "non-empty dict"):
                    compute_source_stats(d15, high_ref_dir=d20, hessian_dir=hdir, base_model="org/M")
        except ImportError:
            pass

        # P2: Content-Range with r_e >= total rejected
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "a.bin").write_bytes(b"0123456789ABCDEF")
            with _SimpleRangeServer(root, bad_content_range=True) as srv:
                src = _RangeShardSource(url=f"http://127.0.0.1:{srv.port}/a.bin")
                with self.assertRaisesRegex(IOError, "Content-Range"):
                    src.read_range(0, 8)

        # P1 #8: verify_utq_dir complete-mode rejects config.json missing per_expert_bpw for .trellis_flat
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            _mk_donor(d20, rate_x2=4, cb_id=0)
            compute_source_stats(d15, base_model="org/M")
            compute_source_stats(d20, base_model="org/M")
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/M")
            sz15 = (d15 / "model-utq-L000.safetensors").stat().st_size
            rec_pe = plan_source_mix(bank, target_gib=(sz15 + 24 + 5 * 256) / float(1 << 30), granularity="expert")
            out_pe = root / "pe_dir"
            mix_from_recipe(rec_pe, out_pe, finalize=False)
            # Turn into synthetic complete checkpoint with stale config.json quantization_config missing per_expert_bpw
            finalize_utq_dir(out_pe, base_revision="0" * 40)
            ucfg = json.loads((out_pe / "utq_config.json").read_text(encoding="utf-8"))
            ucfg["packaging_mode"] = "complete"
            ucfg["passthrough_shards"] = []
            (out_pe / "utq_config.json").write_text(json.dumps(ucfg), encoding="utf-8")
            (out_pe / "tokenizer.json").write_text("{}", encoding="utf-8")
            (out_pe / "LICENSE").write_text("Apache-2.0", encoding="utf-8")
            (out_pe / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "utq", "min_reader_version": 1}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "quantization_config.*per_expert_bpw"):
                verify_utq_dir(out_pe, strict_utq=True, allow_empty_passthrough=True)
            # Missing quantization_config or non-utq method must also fail for complete per_expert_bpw checkpoints
            (out_pe / "config.json").write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires quantization_config"):
                verify_utq_dir(out_pe, strict_utq=True, allow_empty_passthrough=True)

    def test_pass3_symlink_outdir_overlap_collision_whole_layer_prov_and_dup_pairs(self) -> None:
        from utq.pack import verify_utq_safetensors_header

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=2)
            _mk_donor(d20, rate_x2=4, cb_id=0, n_layers=2)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/M")
            sz15 = sum((d15 / f"model-utq-L{i:03d}.safetensors").stat().st_size for i in range(2))
            rec = plan_source_mix(bank, target_gib=(sz15 + 128) / float(1 << 30), granularity="layer")

            # 1. Symlinked out_dir & donor/output overlap must fail closed
            sym_dir = root / "sym_dir"
            os.symlink(d15, sym_dir)
            with self.assertRaisesRegex(ValueError, "symlink"):
                mix_from_recipe(rec, sym_dir, finalize=False)
            with self.assertRaisesRegex(ValueError, "must not overlap local source"):
                mix_from_recipe(rec, d15, finalize=False)

            # 2. Cross-donor output filename collision must fail before writing
            coll_rec = json.loads(json.dumps(rec))
            coll_rec.pop("recipe_sha256", None)
            coll_rec["sources"]["r4_cb0"]["shards"]["1"]["filename"] = "model-utq-L000.safetensors"
            coll_rec["sources"]["r4_cb0"]["shards"].pop("0", None)
            coll_rec["layers"]["0"] = {"mode": "whole_layer", "source": "r3_cb0"}
            coll_rec["layers"]["1"] = {"mode": "whole_layer", "source": "r4_cb0"}
            with self.assertRaisesRegex(ValueError, "filename collision"):
                mix_from_recipe(coll_rec, root / "coll_out", finalize=False)

            # 3. Whole-layer layer_idx swap (layer 1 shard supplied for layer 0) must fail closed
            swap_rec = json.loads(json.dumps(rec))
            swap_rec.pop("recipe_sha256", None)
            swap_rec["sources"]["r3_cb0"]["shards"] = {"0": dict(swap_rec["sources"]["r3_cb0"]["shards"]["1"])}
            swap_rec["layers"] = {"0": {"mode": "whole_layer", "source": "r3_cb0"}}
            with self.assertRaisesRegex(ValueError, "layer_idx"):
                mix_from_recipe(swap_rec, root / "swap_out", finalize=False)

            # 4. Duplicate (bpw_x2, cb_id) donor pair in recipe must fail validation
            dup_rec = json.loads(json.dumps(rec))
            dup_rec.pop("recipe_sha256", None)
            dup_rec["sources"]["r3_cb0_dup"] = json.loads(json.dumps(dup_rec["sources"]["r3_cb0"]))
            with self.assertRaisesRegex(ValueError, "duplicate source"):
                validate_recipe_doc(dup_rec)

            # 5. Complete donor without base_manifest_sha256 fails closed at finalize/publish
            d_comp = root / "d_comp"
            _mk_donor(d_comp, rate_x2=3, cb_id=0, packaging_mode="complete")
            b_comp = build_utq_index([d_comp], out_path=root / "bc.json", base_model="org/M")
            sz_c = (d_comp / "model-utq-L000.safetensors").stat().st_size
            r_comp = plan_source_mix(b_comp, target_gib=(sz_c + 64) / float(1 << 30), granularity="layer")
            with self.assertRaisesRegex(ValueError, "base_manifest_sha256"):
                mix_from_recipe(r_comp, root / "comp_out", finalize=True)
            mix_from_recipe(r_comp, root / "comp_out_ok", finalize=True, base_manifest_sha256="e" * 64)
            self.assertTrue(verify_utq_dir(root / "comp_out_ok", strict_utq=True)["ok"])

            # 6. source_kind="published" and floating revision rejected
            pub_bad = json.loads(json.dumps(rec))
            pub_bad.pop("recipe_sha256", None)
            pub_bad["sources"]["r3_cb0"] = {
                "source_kind": "published",
                "repo_id": "alice/M",
                "revision": "main",
                "bpw_x2": 3,
                "codebook_id": 0,
                "shards": rec["sources"]["r3_cb0"]["shards"],
            }
            with self.assertRaisesRegex(ValueError, "unsupported source_kind"):
                validate_recipe_doc(pub_bad, allow_local=False)

            # 7. Header-only verification rejects orphan .expert_bpw_x2
            orphan_hdr = {
                "__metadata__": {
                    "format": "utq.v1",
                    "mul_const": "0x6B859E4D",
                    "bit_order": "lsb_ring",
                    "codebook_id": "0",
                },
                "m.0.expert_bpw_x2": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            }
            with self.assertRaisesRegex(ValueError, "orphan .expert_bpw_x2"):
                verify_utq_safetensors_header(orphan_hdr, 64, 68, name="orphan.safetensors")

            # 8. Wrong remote SHA-256 ("0"*64) rejected during Range splice AND zero-upload publish
            bad_sha_rec = json.loads(json.dumps(rec))
            bad_sha_rec.pop("recipe_sha256", None)
            for dk, sub in (("r3_cb0", "d15"), ("r4_cb0", "d20")):
                bad_sha_rec["sources"][dk] = {
                    "source_kind": "hf",
                    "author": "alice",
                    "repo_id": f"alice/{sub}",
                    "revision": "1" * 40,
                    "bpw_x2": bad_sha_rec["sources"][dk]["bpw_x2"],
                    "codebook_id": 0,
                    "shards": {
                        "0": {
                            "filename": "model-utq-L000.safetensors",
                            "size_bytes": bad_sha_rec["sources"][dk]["shards"]["0"]["size_bytes"],
                            "sha256": "0" * 64,
                        }
                    },
                }
            bad_sha_rec["layers"] = {
                "0": {
                    "mode": "per_projection",
                    "projections": {"gate_proj": "r3_cb0", "up_proj": "r3_cb0", "down_proj": "r4_cb0"},
                }
            }
            with _SimpleRangeServer(root) as srv:
                def rurl(repo_id: str, rev: str, fn: str) -> str:
                    return f"http://127.0.0.1:{srv.port}/{repo_id.split('/', 1)[1]}/{fn}"

                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    mix_from_recipe(bad_sha_rec, root / "bad_sha_out", finalize=False, url_resolver=rurl)

            # 9. HF donor encoder_metadata mismatch rejected at build_utq_index
            cfg_a = root / "hf_a.json"
            cfg_b = root / "hf_b.json"
            for cp, tag in ((cfg_a, "tag_A"), (cfg_b, "tag_B")):
                cp.write_text(
                    json.dumps(
                        {
                            "packaging_mode": "overlay",
                            "base_model": "org/M",
                            "base_manifest_sha256": "d" * 64,
                            "compat_fingerprint": "f" * 64,
                            "encoder_metadata": {"encoder_tag": tag, "damp": "0.001"},
                            "tensors": {"m.0.w": {"kind": "moe", "bpw_x2": 3 if tag == "tag_A" else 4, "codebook_id": 0}},
                        }
                    ),
                    encoding="utf-8",
                )
            fake_info = SimpleNamespace(
                sha="9" * 40,
                siblings=[
                    SimpleNamespace(rfilename="utq_config.json", size=128, lfs=None),
                    SimpleNamespace(rfilename="model-utq-L000.safetensors", size=16384, lfs={"sha256": "e" * 64}),
                ],
            )

            class _TagApi:
                def __init__(self, **_kw: Any) -> None:
                    pass

                def repo_info(self, **_kw: Any) -> Any:
                    return fake_info

            def _dl(**kw: Any) -> str:
                return str(cfg_a if kw["repo_id"] == "alice/a" else cfg_b)

            with patch.dict(sys.modules, {"huggingface_hub": types.SimpleNamespace(HfApi=_TagApi, hf_hub_download=_dl)}):
                with self.assertRaisesRegex(ValueError, "encoder_tag"):
                    build_utq_index(["alice/a", "alice/b"], out_path=root / "hf_mix.json")


if __name__ == "__main__":
    unittest.main()
