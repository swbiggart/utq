# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Pass #6 bank sanitization, base identity, pruning, and range binding."""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import socketserver
import struct
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core.overlay import base_manifest_sha256  # noqa: E402
from utq._core.shard import layer_weight_content_fingerprint  # noqa: E402
from utq.allocate import plan_source_mix  # noqa: E402
from utq.index import mix_from_recipe, build_utq_index, publish_recipe_to_hf  # noqa: E402
from utq.index._sanitize import _sanitize_recipe_for_hf  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    encode_u8_b64,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)


def _mk_base_ckpt(base_dir: pathlib.Path, *, seed_val: float = 1.0) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "demo", "num_hidden_layers": 1, "hidden_size": 128}) + "\n",
        encoding="utf-8",
    )
    raw = struct.pack("<16f", *[seed_val + float(i) for i in range(16)])
    write_aligned_safetensors_streaming(
        base_dir / "model.safetensors",
        [TensorWriteSpec("model.layers.0.mlp.experts.gate_proj.weight", "F32", [16], raw)],
    )


def _mk_shard(
    out_path: pathlib.Path,
    *,
    layer_idx: int = 0,
    rate_x2: int = 3,
    cb_id: int = 0,
    e_dim: int = 4,
    up_e_dim: int | None = None,
    model_fp: str = "a" * 16,
    wfp: str = "c" * 16,
    tw_salt: int = 0,
) -> None:
    ue = e_dim if up_e_dim is None else up_e_dim
    nw = 4 * rate_x2
    pfx = f"model.layers.{layer_idx}.mlp.experts"
    su_raw = struct.pack("<4I", 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)
    sr_g = struct.pack(f"<{e_dim * 32}f", *[float(e + 1) for e in range(e_dim) for _ in range(32)])
    sr_u = struct.pack(f"<{ue * 32}f", *[float(e + 1) for e in range(ue) for _ in range(32)])
    tw_g = struct.pack(
        f"<{e_dim * 16 * nw}I",
        *([(e * 1000 + layer_idx * 100 + i + rate_x2 + tw_salt) & 0xFFFFFFFF for e in range(e_dim) for i in range(16 * nw)]),
    )
    tw_u = struct.pack(
        f"<{ue * 16 * nw}I",
        *([(e * 1000 + layer_idx * 100 + i + rate_x2 + tw_salt) & 0xFFFFFFFF for e in range(ue) for i in range(16 * nw)]),
    )
    specs = [
        TensorWriteSpec(f"{pfx}.gate_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_g),
        TensorWriteSpec(f"{pfx}.gate_proj.scales", "F32", [e_dim, 32], sr_g),
        TensorWriteSpec(f"{pfx}.gate_proj.signs", "U32", [4], su_raw),
        TensorWriteSpec(f"{pfx}.up_proj.trellis", "U32", [ue, 1, 16, nw], tw_u),
        TensorWriteSpec(f"{pfx}.up_proj.scales", "F32", [ue, 32], sr_u),
        TensorWriteSpec(f"{pfx}.down_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_g),
        TensorWriteSpec(f"{pfx}.down_proj.scales", "F32", [e_dim, 32], sr_g),
        TensorWriteSpec(f"{pfx}.down_proj.signs", "U32", [4], su_raw),
    ]
    meta = {
        "format": "utq.v1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "scale_factor": "128.0",
        "bpw_x2": str(rate_x2),
        "codebook_id": str(cb_id),
        "encoder_tag": "enc_v1",
        "scope": "experts",
        "layer_idx": str(layer_idx),
        "model_fingerprint": model_fp,
        "weight_content_fp": wfp,
        "seed": "0x55545131",
        "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
        "codebook_map_json": json.dumps(
            {f"{pfx}.gate_proj": cb_id, f"{pfx}.up_proj": cb_id, f"{pfx}.down_proj": cb_id}
        ),
    }
    write_aligned_safetensors_streaming(out_path, specs, meta)


def _mk_donor(
    donor_dir: pathlib.Path,
    *,
    rate_x2: int = 3,
    cb_id: int = 0,
    n_layers: int = 1,
    e_dim: int = 4,
    up_e_dim: int | None = None,
    packaging_mode: str = "overlay",
    base_msha: str | None = "d" * 64,
    base_rev: str = "sha256:0123456789abcdef",
    model_fp: str = "a" * 16,
    wfp: str = "c" * 16,
    tw_salt: int = 0,
) -> None:
    donor_dir.mkdir(parents=True, exist_ok=True)
    for li in range(n_layers):
        _mk_shard(
            donor_dir / f"model-utq-L{li:03d}.safetensors",
            layer_idx=li,
            rate_x2=rate_x2,
            cb_id=cb_id,
            e_dim=e_dim,
            up_e_dim=up_e_dim,
            model_fp=model_fp,
            wfp=wfp,
            tw_salt=tw_salt,
        )
    cfg: dict[str, Any] = {
        "packaging_mode": packaging_mode,
        "base_model": "org/ModelX",
        "base_revision": base_rev,
    }
    if packaging_mode == "overlay" and base_msha is not None:
        cfg["base_manifest_sha256"] = base_msha
    (donor_dir / "utq_config.json").write_text(json.dumps(cfg), encoding="utf-8")


class _CaptureApi:
    def __init__(self) -> None:
        self.created = False
        self.commit_messages: list[str] = []
        self.files: dict[str, bytes] = {}

    def repo_info(self, **kwargs: Any) -> Any:
        if kwargs.get("repo_id") == "alice/Target":
            if not self.created:
                class RepositoryNotFoundError(Exception):
                    response = SimpleNamespace(status_code=404)

                raise RepositoryNotFoundError("404")
            return SimpleNamespace(private=True, sha="1" * 40)
        return SimpleNamespace(private=True, siblings=None)

    def list_repo_files(self, **_kw: Any) -> list[str]:
        return []

    def create_repo(self, **_kw: Any) -> None:
        self.created = True

    def create_commit(self, **kwargs: Any) -> None:
        self.commit_messages.append(str(kwargs.get("commit_message", "")))
        for op in kwargs.get("operations") or []:
            pin = getattr(op, "path_in_repo", "")
            raw = getattr(op, "path_or_fileobj", None)
            if isinstance(raw, (bytes, bytearray)):
                self.files[pin] = bytes(raw)

    def upload_file(self, **kwargs: Any) -> None:
        pin = str(kwargs.get("path_in_repo", ""))
        src = kwargs.get("path_or_fileobj")
        if isinstance(src, (bytes, bytearray)):
            self.files[pin] = bytes(src)
        elif isinstance(src, (str, pathlib.Path)):
            self.files[pin] = pathlib.Path(src).read_bytes()


def _serve_custom(
    root_dir: pathlib.Path,
    *,
    unknown_total_star: bool = False,
    mutate_after_reqs: int | None = None,
) -> tuple[socketserver.TCPServer, int]:
    req_count = {"n": 0}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            p = (root_dir / self.path.lstrip("/")).resolve()
            if not p.is_file():
                self.send_response(404)
                self.end_headers()
                return
            req_count["n"] += 1
            data = bytearray(p.read_bytes())
            if mutate_after_reqs is not None and req_count["n"] > mutate_after_reqs:
                data[-1] ^= 0xFF
            total = len(data)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                s_s, e_s = rng[len("bytes="):].split("-", 1)
                s = int(s_s)
                e = min(int(e_s), total - 1) if e_s else total - 1
                chunk = bytes(data[s : e + 1])
                self.send_response(206)
                tot_hdr = "*" if unknown_total_star else str(total)
                self.send_header("Content-Range", f"bytes {s}-{e}/{tot_hdr}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(bytes(data))

    srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


class TestBankHardeningPass6(unittest.TestCase):
    def test_publish_per_expert_mixed_string_and_dict_projections_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15, d20 = root / "d15", root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            _mk_donor(d20, rate_x2=4, cb_id=0)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/ModelX")
            rec = plan_source_mix(bank, target_gib=1.0, granularity="layer")
            rec.pop("recipe_sha256", None)
            rec["layers"]["0"] = {
                "mode": "per_expert",
                "num_experts": 4,
                "projections": {
                    "gate_proj": {
                        "expert_bpw_x2_b64": encode_u8_b64([3, 4, 3, 4]),
                        "expert_codebook_id_b64": encode_u8_b64([0, 0, 0, 0]),
                    },
                    "up_proj": "r3_cb0",
                    "down_proj": "r4_cb0",
                },
            }

            api = _CaptureApi()
            publish_recipe_to_hf(rec, "alice/Target", private=True, _api=api)
            pub_rec = json.loads(api.files["utq_recipe.json"].decode("utf-8"))
            self.assertEqual(set(pub_rec["layers"]["0"]["projections"].keys()), {"gate_proj", "up_proj", "down_proj"})
            self.assertEqual(pub_rec["layers"]["0"]["projections"]["up_proj"], "r3_cb0")
            self.assertEqual(pub_rec["layers"]["0"]["projections"]["down_proj"], "r4_cb0")

            # Restore local donor source to re-assemble directly from published layer spec & compare exact bytes
            pub_rec["sources"] = rec["sources"]
            pub_rec.pop("provenance_only", None)
            pub_rec.pop("recipe_sha256", None)
            out_dir = root / "reassembled"
            mix_from_recipe(pub_rec, out_dir, finalize=True)
            self.assertTrue(verify_utq_dir(out_dir, strict_utq=True)["ok"])
            # Re-assembled shard must have bit-identical tensor payload and matching tensor headers
            reasm_raw = (out_dir / "model-utq-L000.safetensors").read_bytes()
            pub_raw = api.files["model-utq-L000.safetensors"]
            h1 = struct.unpack("<Q", reasm_raw[:8])[0]
            h2 = struct.unpack("<Q", pub_raw[:8])[0]
            self.assertEqual(reasm_raw[8 + h1 :], pub_raw[8 + h2 :])
            hdr1 = {k: v for k, v in json.loads(reasm_raw[8 : 8 + h1]).items() if k != "__metadata__"}
            hdr2 = {k: v for k, v in json.loads(pub_raw[8 : 8 + h2]).items() if k != "__metadata__"}
            self.assertEqual(hdr1, hdr2)

    def test_zero_upload_rejects_16hex_wfp_mismatch_and_preserves_sha256_base_rev(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            _mk_donor(d15, rate_x2=3, cb_id=0, wfp="1234567890abcdef", base_rev="sha256:0123456789abcdef")
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/ModelX")
            sz = (d15 / "model-utq-L000.safetensors").stat().st_size

            rec = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/ModelX",
                "base_revision": "sha256:0123456789abcdef",
                "base_manifest_sha256": "d" * 64,
                "compat_fingerprint": bank["compat_fingerprint"],
                "effective_bpw": 1.5,
                "sources": {
                    "r3_cb0": {
                        "source_kind": "hf",
                        "author": "alice",
                        "repo_id": "alice/d15",
                        "revision": "1" * 40,
                        "bpw_x2": 3,
                        "codebook_id": 0,
                        "shards": {
                            "0": {
                                "filename": "model-utq-L000.safetensors",
                                "size_bytes": sz,
                                "weight_content_fp": "fedcba0987654321",
                            }
                        },
                    }
                },
                "layers": {"0": {"mode": "whole_layer", "source": "r3_cb0"}},
            }
            srv, port = _serve_custom(root)
            try:
                api_bad = _CaptureApi()
                with self.assertRaisesRegex(ValueError, "weight_content_fp=.*!= declared"):
                    publish_recipe_to_hf(
                        rec,
                        "alice/Target",
                        private=True,
                        url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port}/{r.split('/')[-1]}/{fn}",
                        _api=api_bad,
                    )
                self.assertFalse(api_bad.created)

                # Matching 16-hex fingerprint succeeds and preserves sha256: base_revision
                rec["sources"]["r3_cb0"]["shards"]["0"]["weight_content_fp"] = "1234567890abcdef"
                api_ok = _CaptureApi()
                publish_recipe_to_hf(
                    rec,
                    "alice/Target",
                    private=True,
                    url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port}/{r.split('/')[-1]}/{fn}",
                    _api=api_ok,
                )
                cfg = json.loads(api_ok.files["utq_config.json"].decode("utf-8"))
                pub_rec = json.loads(api_ok.files["utq_recipe.json"].decode("utf-8"))
                self.assertEqual(cfg["base_revision"], "sha256:0123456789abcdef")
                self.assertEqual(pub_rec["sources"]["r3_cb0"]["shards"]["0"]["weight_content_fp"], "1234567890abcdef")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_case_only_filename_change_and_resume_compaction_retention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=2)
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/ModelX")
            rec01 = plan_source_mix(bank, target_gib=1.0, granularity="layer")
            out = root / "out"
            mix_from_recipe(rec01, out, finalize=True)

            # Switch {0,1} -> {0} -> {1}: reused L0 must stay tracked in state and prune cleanly on {1}
            rec0 = json.loads(json.dumps(rec01))
            rec0.pop("recipe_sha256", None)
            rec0["layers"] = {"0": rec01["layers"]["0"]}
            st0 = mix_from_recipe(rec0, out, finalize=True)
            self.assertEqual(st0["skipped_verified"], 1)
            self.assertFalse((out / "model-utq-L001.safetensors").exists())

            rec1 = json.loads(json.dumps(rec01))
            rec1.pop("recipe_sha256", None)
            rec1["layers"] = {"1": rec01["layers"]["1"]}
            mix_from_recipe(rec1, out, finalize=True)
            self.assertFalse((out / "model-utq-L000.safetensors").exists())
            self.assertTrue((out / "model-utq-L001.safetensors").is_file())
            self.assertTrue(verify_utq_dir(out, strict_utq=True)["ok"])

            # Case-only filename change must NEVER delete the active shard on case-insensitive FS
            out_case = root / "out_case"
            mix_from_recipe(rec0, out_case, finalize=False)
            rec_upper = json.loads(json.dumps(rec0))
            rec_upper.pop("recipe_sha256", None)
            rec_upper["sources"]["r3_cb0"]["shards"]["0"]["filename"] = "Model-utq-L000.safetensors"
            if (d15 / "Model-utq-L000.safetensors").exists():
                mix_from_recipe(rec_upper, out_case, finalize=False)
                self.assertTrue((out_case / "Model-utq-L000.safetensors").is_file())

    def test_inline_sha_binds_verified_buffer_and_rejects_unknown_total_star(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15, d20 = root / "d15", root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            _mk_donor(d20, rate_x2=4, cb_id=0)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/ModelX")
            rec_local = plan_source_mix(bank, target_gib=1.0, granularity="layer")
            rec_local.pop("recipe_sha256", None)
            rec_local["layers"]["0"] = {
                "mode": "per_projection",
                "projections": {"gate_proj": "r3_cb0", "up_proj": "r4_cb0", "down_proj": "r4_cb0"},
            }
            ref_out = root / "ref_out"
            mix_from_recipe(rec_local, ref_out, finalize=True)
            ref_bytes = (ref_out / "model-utq-L000.safetensors").read_bytes()

            rec_hf = json.loads(json.dumps(rec_local))
            for dk, folder in (("r3_cb0", "d15"), ("r4_cb0", "d20")):
                rec_hf["sources"][dk] = {
                    "source_kind": "hf",
                    "author": "alice",
                    "repo_id": f"alice/{folder}",
                    "revision": "1" * 40,
                    "bpw_x2": rec_local["sources"][dk]["bpw_x2"],
                    "codebook_id": 0,
                    "shards": rec_local["sources"][dk]["shards"],
                }

            # Server mutates payload after first 8 requests (4 per donor: resolve + len + hdr + inline SHA);
            # because inline SHA pins _verified_buf, subsequent tensor reads make ZERO extra HTTP requests!
            srv_mut, port_mut = _serve_custom(root, mutate_after_reqs=8)
            try:
                out_mut = root / "out_mut"
                st_mut = mix_from_recipe(
                    rec_hf,
                    out_mut,
                    url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port_mut}/{r.split('/')[-1]}/{fn}",
                    finalize=True,
                )
                self.assertLessEqual(st_mut["http_requests"], 8)
                reasm_raw = (out_mut / "model-utq-L000.safetensors").read_bytes()
                h1 = struct.unpack("<Q", reasm_raw[:8])[0]
                h2 = struct.unpack("<Q", ref_bytes[:8])[0]
                self.assertEqual(reasm_raw[8 + h1 :], ref_bytes[8 + h2 :])
            finally:
                srv_mut.shutdown()
                srv_mut.server_close()

            # HTTP 206 unknown Content-Range total '*' must fail closed
            srv_star, port_star = _serve_custom(root, unknown_total_star=True)
            try:
                rec_wl = json.loads(json.dumps(rec_hf))
                rec_wl["layers"]["0"] = {"mode": "whole_layer", "source": "r3_cb0"}
                with self.assertRaisesRegex(IOError, "unknown Content-Range total"):
                    mix_from_recipe(
                        rec_wl,
                        root / "out_star",
                        url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port_star}/{r.split('/')[-1]}/{fn}",
                        finalize=False,
                    )
            finally:
                srv_star.shutdown()
                srv_star.server_close()

    def test_base_dir_identity_verification_and_index_only_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            real_base = root / "real_base"
            wrong_base = root / "wrong_base"
            idx_only = root / "idx_only"
            _mk_base_ckpt(real_base, seed_val=1.0)
            _mk_base_ckpt(wrong_base, seed_val=99.0)
            idx_only.mkdir()
            (idx_only / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "missing-00001.safetensors"}}), encoding="utf-8"
            )

            real_mfp = base_manifest_sha256(real_base)[:16]
            real_wfp = layer_weight_content_fingerprint(real_base, 0)
            d_comp = root / "d_complete"
            _mk_donor(
                d_comp,
                rate_x2=3,
                cb_id=0,
                packaging_mode="complete",
                base_msha=None,
                model_fp=real_mfp,
                wfp=real_wfp,
            )

            # Index-only base dir (no shards on disk) rejected
            with self.assertRaisesRegex(ValueError, "references no readable shard"):
                build_utq_index([d_comp], out_path=root / "b_idx.json", base_dir=idx_only)

            # Unrelated base dir rejected in build_utq_index, mix_from_recipe, and publish_recipe_to_hf
            with self.assertRaisesRegex(ValueError, "Base checkpoint .* mismatch"):
                build_utq_index([d_comp], out_path=root / "b_wrong.json", base_dir=wrong_base)

            bank_no_base = build_utq_index([d_comp], out_path=root / "b_none.json", base_model="org/ModelX")
            rec_no_base = plan_source_mix(bank_no_base, target_gib=1.0, granularity="layer")
            with self.assertRaisesRegex(ValueError, "Base checkpoint .* mismatch"):
                mix_from_recipe(rec_no_base, root / "out_wrong", base_dir=wrong_base, finalize=True)

            api_wrong = _CaptureApi()
            with self.assertRaisesRegex(ValueError, "Base checkpoint .* mismatch"):
                publish_recipe_to_hf(rec_no_base, "alice/Target", private=True, base_dir=wrong_base, _api=api_wrong)
            self.assertFalse(api_wrong.created)

            # Matching real_base succeeds cleanly everywhere
            bank_ok = build_utq_index([d_comp], out_path=root / "b_ok.json", base_dir=real_base)
            rec_ok = plan_source_mix(bank_ok, target_gib=1.0, granularity="layer")
            out_ok = root / "out_ok"
            mix_from_recipe(rec_ok, out_ok, base_dir=real_base, finalize=True)
            self.assertTrue(verify_utq_dir(out_ok, strict_utq=True)["ok"])

    def test_unsafe_keys_stray_local_dir_per_proj_edim_and_mixed_shard_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1) Sanitizer rejects unsafe donor/layer keys and HF donor carrying stray local_dir
            base_rec = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/ModelX",
                "base_manifest_sha256": "d" * 64,
                "compat_fingerprint": "a" * 64,
                "effective_bpw": 1.5,
                "sources": {
                    "/opt/bad": {
                        "source_kind": "local",
                        "author": "local",
                        "local_dir": "/opt/d",
                        "bpw_x2": 3,
                        "codebook_id": 0,
                        "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 128}},
                    }
                },
                "layers": {"0": {"mode": "whole_layer", "source": "/opt/bad"}},
            }
            with self.assertRaisesRegex(ValueError, "Unsafe sources key"):
                _sanitize_recipe_for_hf(base_rec, base_manifest_sha="d" * 64)

            hf_stray = json.loads(json.dumps(base_rec))
            hf_stray["sources"] = {
                "r3_cb0": {
                    "source_kind": "hf",
                    "author": "alice",
                    "repo_id": "alice/d15",
                    "revision": "1" * 40,
                    "local_dir": "/opt/stray",
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 128}},
                }
            }
            hf_stray["layers"] = {"0": {"mode": "whole_layer", "source": "r3_cb0"}}
            with self.assertRaisesRegex(ValueError, "must not carry local_dir"):
                _sanitize_recipe_for_hf(hf_stray, base_manifest_sha="d" * 64)

            # 2) per_proj cross-projection e_dim mismatch caught BEFORE create_repo
            d15_m, d20_m = root / "d15_m", root / "d20_m"
            _mk_donor(d15_m, rate_x2=3, cb_id=0, e_dim=4, up_e_dim=2)
            _mk_donor(d20_m, rate_x2=4, cb_id=0, e_dim=4, up_e_dim=2)
            bank_m = build_utq_index([d15_m, d20_m], out_path=root / "bm.json", base_model="org/ModelX")
            rec_m = plan_source_mix(bank_m, target_gib=1.0, granularity="layer")
            rec_m.pop("recipe_sha256", None)
            rec_m["layers"]["0"] = {
                "mode": "per_projection",
                "projections": {"gate_proj": "r3_cb0", "up_proj": "r4_cb0", "down_proj": "r4_cb0"},
            }
            api_m = _CaptureApi()
            with self.assertRaisesRegex(ValueError, "recipe e_dim=4 != source"):
                publish_recipe_to_hf(rec_m, "alice/Target", private=True, _api=api_m)
            self.assertFalse(api_m.created)

            # 3) Mixed model-utq-* and non-model-utq-* shard filenames fail closed at finalize=True
            d_mix = root / "d_mix"
            _mk_donor(d_mix, rate_x2=3, cb_id=0, n_layers=2)
            (d_mix / "model-utq-L001.safetensors").rename(d_mix / "other.safetensors")
            bank_mix = build_utq_index([d_mix], out_path=root / "bmix.json", base_model="org/ModelX")
            rec_mix = plan_source_mix(bank_mix, target_gib=1.0, granularity="layer")
            with self.assertRaisesRegex(ValueError, "Cannot finalize mixed 'model-utq-\\*'"):
                mix_from_recipe(rec_mix, root / "out_mix", finalize=True)

    def test_pass7_header_pin_streaming_toctou_uppercase_wfp_estimated_keys_and_home_base(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            real_base = root / "real_base"
            wrong_base = root / "wrong_base"
            _mk_base_ckpt(real_base, seed_val=1.0)
            _mk_base_ckpt(wrong_base, seed_val=99.0)
            real_mfp = base_manifest_sha256(real_base)[:16]
            real_wfp = layer_weight_content_fingerprint(real_base, 0)

            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=2, model_fp=real_mfp, wfp=real_wfp, base_msha=None, packaging_mode="complete")
            _mk_donor(d20, rate_x2=4, cb_id=0, n_layers=2, model_fp=real_mfp, wfp=real_wfp, base_msha=None, packaging_mode="complete")

            # 1) set_verified_buffer rejects a forged initial header disagreeing with the SHA-verified buffer
            from utq.index.range_io import _RangeShardSource

            raw_a = (d15 / "model-utq-L000.safetensors").read_bytes()
            raw_b = (d20 / "model-utq-L000.safetensors").read_bytes()
            src = _RangeShardSource(local_path=d20 / "model-utq-L000.safetensors")
            src.header()
            with self.assertRaisesRegex(ValueError, "header disagrees with SHA-verified shard bytes"):
                src.set_verified_buffer(raw_a)
            src.set_verified_buffer(raw_b)  # matching header succeeds

            # 2) Streaming publish rejects local donor mutated between preflight and upload (even without sha256/wfp)
            bank_ok = build_utq_index([d15, d20], out_path=root / "b.json", base_dir=real_base)
            rec = plan_source_mix(bank_ok, target_gib=1.0, granularity="layer")
            rec.pop("recipe_sha256", None)
            rec["layers"] = {"0": {"mode": "whole_layer", "source": "r3_cb0"}}
            rec["sources"]["r3_cb0"]["shards"]["0"].pop("sha256", None)
            rec["sources"]["r3_cb0"]["shards"]["0"].pop("weight_content_fp", None)

            class _MutateOnCreateApi(_CaptureApi):
                def create_repo(self, **_kw: Any) -> None:
                    super().create_repo(**_kw)
                    _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=2, model_fp=real_mfp, wfp=real_wfp, tw_salt=777, base_msha=None, packaging_mode="complete")

            api_mut = _MutateOnCreateApi()
            with self.assertRaisesRegex(ValueError, "changed after preflight"):
                publish_recipe_to_hf(rec, "alice/Target", private=True, base_dir=real_base, _api=api_mut)
            self.assertEqual(api_mut.files, {})
            _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=2, model_fp=real_mfp, wfp=real_wfp, base_msha=None, packaging_mode="complete")

            # 3) Uppercase weight_content_fp rejected consistently & planner estimated_* keys preserved
            rec_up = json.loads(json.dumps(rec))
            rec_up["sources"]["r3_cb0"]["shards"]["0"]["weight_content_fp"] = real_wfp.upper()
            with self.assertRaisesRegex(ValueError, "invalid weight_content_fp"):
                _sanitize_recipe_for_hf(rec_up, base_manifest_sha=bank_ok["base_manifest_sha256"])

            san = _sanitize_recipe_for_hf(rec, base_manifest_sha=bank_ok["base_manifest_sha256"])
            self.assertIn("estimated_resident_gib", san)
            self.assertIn("estimated_moe_gib", san)

            # 4) Home-relative ~/real_base works cleanly in mix_from_recipe(..., finalize=True)
            with patch.dict(os.environ, {"HOME": str(root)}):
                out_home = root / "out_home"
                mix_from_recipe(rec, out_home, base_dir="~/real_base", finalize=True)
                self.assertTrue(verify_utq_dir(out_home, strict_utq=True)["ok"])

            # 5) Native macOS L0 -> case-renamed L0 -> L1 retains ownership and prunes L0 cleanly
            out_r = root / "out_rename"
            rec_l0 = json.loads(json.dumps(rec))
            rec_l0["layers"] = {"0": {"mode": "whole_layer", "source": "r3_cb0"}}
            mix_from_recipe(rec_l0, out_r, finalize=True)
            if (d15 / "Model-utq-L000.safetensors").exists():
                rec_l0_up = json.loads(json.dumps(rec_l0))
                rec_l0_up["sources"]["r3_cb0"]["shards"]["0"]["filename"] = "Model-utq-L000.safetensors"
                mix_from_recipe(rec_l0_up, out_r, finalize=True)
                rec_l1 = json.loads(json.dumps(rec_l0))
                rec_l1["layers"] = {"1": {"mode": "whole_layer", "source": "r3_cb0"}}
                mix_from_recipe(rec_l1, out_r, finalize=True)
                self.assertTrue(verify_utq_dir(out_r, strict_utq=True)["ok"])

            # 6) HF source bank certification with --base-dir fetches per-layer shard headers & rejects wrong_base
            srv, port = _serve_custom(root)
            try:
                fake_hf_donor = {
                    "source_kind": "hf",
                    "repo_id": "alice/d15",
                    "revision": "1" * 40,
                    "author": "alice",
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "compat_fingerprint": bank_ok["compat_fingerprint"],
                    "encoder_metadata": {"model_fingerprint": real_mfp, "encoder_tag": "enc_v1", "seed": "0x55545131"},
                    "base_model": "org/ModelX",
                    "base_manifest_sha256": None,
                    "base_revision": None,
                    "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": (d15 / "model-utq-L000.safetensors").stat().st_size}},
                    "shard_metas": None,
                    "stats_embedded": None,
                }
                with patch("utq.index.builder._inspect_hf_source", return_value=fake_hf_donor):
                    with self.assertRaisesRegex(ValueError, "Base checkpoint .* mismatch"):
                        build_utq_index(
                            ["alice/d15"],
                            out_path=root / "b_hf_bad.json",
                            base_dir=wrong_base,
                            url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port}/{r.split('/')[-1]}/{fn}",
                        )
                    b_hf_ok = build_utq_index(
                        ["alice/d15"],
                        out_path=root / "b_hf_ok.json",
                        base_dir=real_base,
                        url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port}/{r.split('/')[-1]}/{fn}",
                    )
                    self.assertEqual(b_hf_ok["base_manifest_sha256"], bank_ok["base_manifest_sha256"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_bank_build_base_dir_sends_hf_bearer_token_and_caches_base_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            real_base = root / "real_base"
            _mk_base_ckpt(real_base, seed_val=1.0)
            real_mfp = base_manifest_sha256(real_base)[:16]
            real_wfp = layer_weight_content_fingerprint(real_base, 0)
            d15 = root / "d15"
            _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=1, model_fp=real_mfp, wfp=real_wfp, base_msha=None, packaging_mode="complete")
            bank_local = build_utq_index([d15], out_path=root / "b_loc.json", base_dir=real_base)

            seen_auth: list[str] = []

            class _AuthHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:
                    return

                def do_GET(self) -> None:
                    auth = self.headers.get("Authorization") or ""
                    seen_auth.append(auth)
                    if auth != "Bearer hf_test_secret_tok":
                        self.send_response(401)
                        self.end_headers()
                        return
                    p = (root / self.path.lstrip("/")).resolve()
                    data = p.read_bytes()
                    total = len(data)
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        s_s, e_s = rng[len("bytes="):].split("-", 1)
                        s, e = int(s_s), min(int(e_s), total - 1) if e_s else total - 1
                        chunk = data[s : e + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {s}-{e}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", str(total))
                        self.end_headers()
                        self.wfile.write(data)

            srv = socketserver.TCPServer(("127.0.0.1", 0), _AuthHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                fake_hf = {
                    "source_kind": "hf",
                    "repo_id": "alice/d15",
                    "revision": "1" * 40,
                    "author": "alice",
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "compat_fingerprint": bank_local["compat_fingerprint"],
                    "encoder_metadata": {"model_fingerprint": real_mfp, "encoder_tag": "enc_v1", "seed": "0x55545131"},
                    "base_model": "org/ModelX",
                    "base_manifest_sha256": None,
                    "base_revision": None,
                    "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": (d15 / "model-utq-L000.safetensors").stat().st_size}},
                    "shard_metas": None,
                    "stats_embedded": None,
                }
                def _resolver(r: str, rev: str, fn: str) -> str:
                    return f"http://127.0.0.1:{port}/{r.split('/')[-1]}/{fn}"

                with patch("utq.index.builder._inspect_hf_source", return_value=fake_hf):
                    # hf_token=False sends no auth header -> 401
                    with self.assertRaises(Exception):
                        build_utq_index(
                            ["alice/d15"], out_path=root / "b_noauth.json", base_dir=real_base,
                            hf_token=False, url_resolver=_resolver,
                        )
                    # hf_token=None / hf_token=True resolves HF_TOKEN env and sends Bearer auth cleanly
                    with patch.dict(os.environ, {"HF_TOKEN": "hf_test_secret_tok"}):
                        seen_auth.clear()
                        fake_hf["shard_metas"] = None
                        doc = build_utq_index(
                            ["alice/d15"], out_path=root / "b_auth.json", base_dir=real_base,
                            hf_token=True, url_resolver=_resolver,
                        )
                        self.assertEqual(doc["base_manifest_sha256"], bank_local["base_manifest_sha256"])
                        self.assertTrue(all(a == "Bearer hf_test_secret_tok" for a in seen_auth) and seen_auth)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
