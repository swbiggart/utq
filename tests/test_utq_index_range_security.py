# SPDX-License-Identifier: Apache-2.0
"""Security and invariant regression tests for source bank, assembly, range I/O, and Hub publish."""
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
import unittest
from types import SimpleNamespace
from typing import Any

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.allocate import plan_source_mix  # noqa: E402
from utq.index import (  # noqa: E402
    mix_from_recipe,
    build_utq_index,
    publish_recipe_to_hf,
)
from utq.index.publish import _sanitize_component_entry, _sanitize_recipe_for_hf  # noqa: E402
from utq.index.range_io import _default_hf_shard_url  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    encode_u8_b64,
    validate_recipe_doc,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)


def _mk_shard(
    out_path: pathlib.Path,
    *,
    layer_idx: int = 0,
    tensor_layer_idx: int | None = None,
    rate_x2: int = 3,
    cb_id: int = 0,
    e_dim: int = 4,
    wfp: str = "c" * 64,
    damp: str = "0.01",
    su_word0: int = 0x11223344,
    tw_salt: int = 0,
    dup_gate: bool = False,
) -> None:
    tli = layer_idx if tensor_layer_idx is None else tensor_layer_idx
    nw = 4 * rate_x2
    pfx = f"model.layers.{tli}.mlp.experts"
    su_raw = struct.pack("<4I", su_word0, 0x55667788, 0x99AABBCC, 0xDDEEFF00)
    sr_raw = struct.pack(f"<{e_dim * 32}f", *[float(e + 1) for e in range(e_dim) for _ in range(32)])
    tw_raw = struct.pack(
        f"<{e_dim * 16 * nw}I",
        *([(e * 1000 + layer_idx * 100 + i + rate_x2 + tw_salt) & 0xFFFFFFFF for e in range(e_dim) for i in range(16 * nw)]),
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
    if dup_gate:
        specs.extend(
            [
                TensorWriteSpec(f"{pfx}.extra.gate_proj.trellis", "U32", [e_dim, 1, 16, nw], tw_raw),
                TensorWriteSpec(f"{pfx}.extra.gate_proj.scales", "F32", [e_dim, 32], sr_raw),
                TensorWriteSpec(f"{pfx}.extra.gate_proj.signs", "U32", [4], su_raw),
            ]
        )
    cb_map = {f"{pfx}.gate_proj": cb_id, f"{pfx}.up_proj": cb_id, f"{pfx}.down_proj": cb_id}
    if dup_gate:
        cb_map[f"{pfx}.extra.gate_proj"] = cb_id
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
        "model_fingerprint": "a" * 64,
        "weight_content_fp": wfp,
        "seed": "0x55545131",
        "damp": damp,
        "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
        "codebook_map_json": json.dumps(cb_map),
    }
    write_aligned_safetensors_streaming(out_path, specs, meta)


def _mk_donor(
    donor_dir: pathlib.Path,
    *,
    rate_x2: int = 3,
    cb_id: int = 0,
    n_layers: int = 1,
    base_msha: str = "d" * 64,
    wfp: str = "c" * 64,
    damp: str = "0.01",
    su_word0: int = 0x11223344,
    tw_salt: int = 0,
    tensor_layer_idx: int | None = None,
    dup_gate: bool = False,
) -> None:
    donor_dir.mkdir(parents=True, exist_ok=True)
    for li in range(n_layers):
        _mk_shard(
            donor_dir / f"model-utq-L{li:03d}.safetensors",
            layer_idx=li,
            tensor_layer_idx=tensor_layer_idx,
            rate_x2=rate_x2,
            cb_id=cb_id,
            wfp=wfp,
            damp=damp,
            su_word0=su_word0,
            tw_salt=tw_salt,
            dup_gate=dup_gate,
        )
    (donor_dir / "utq_config.json").write_text(
        json.dumps(
            {
                "packaging_mode": "overlay",
                "base_model": "org/ModelX",
                "base_revision": "1" * 40,
                "base_manifest_sha256": base_msha,
            }
        ),
        encoding="utf-8",
    )


def _serve_http(root_dir: pathlib.Path, *, spoof_etag: str | None = None) -> tuple[socketserver.TCPServer, int]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            p = (root_dir / self.path.lstrip("/")).resolve()
            if not p.is_file():
                self.send_response(404)
                self.end_headers()
                return
            data = p.read_bytes()
            total = len(data)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                s_s, e_s = rng[len("bytes="):].split("-", 1)
                s = int(s_s)
                e = min(int(e_s), total - 1) if e_s else total - 1
                chunk = data[s : e + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {s}-{e}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                if spoof_etag is not None:
                    self.send_header("ETag", f'"{spoof_etag}"')
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                if spoof_etag is not None:
                    self.send_header("ETag", f'"{spoof_etag}"')
                self.end_headers()
                self.wfile.write(data)

    srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


class _StrictMockApi:
    """Fake HF Hub API that tracks calls and fails closed on non-404 errors."""

    def __init__(self, *, not_found_status: int | None = 404) -> None:
        self.created = False
        self.committed = False
        self.uploaded: list[str] = []
        self.uploaded_bytes: dict[str, bytes] = {}
        self.commit_ops: list[Any] = []
        self._nf_status = not_found_status

    def repo_info(self, **kwargs: Any) -> Any:
        if kwargs.get("repo_id") == "alice/Target":
            if not self.created:
                class RepositoryNotFoundError(Exception):
                    pass

                exc = RepositoryNotFoundError("missing")
                if self._nf_status is not None:
                    exc.response = SimpleNamespace(status_code=self._nf_status)  # type: ignore[attr-defined]
                raise exc
            return SimpleNamespace(private=True, sha="1" * 40)
        return SimpleNamespace(private=True, siblings=None)

    def list_repo_files(self, **_kw: Any) -> list[str]:
        return []

    def create_repo(self, **_kw: Any) -> None:
        self.created = True

    def create_commit(self, **kwargs: Any) -> None:
        self.committed = True
        self.commit_ops = list(kwargs.get("operations") or [])

    def upload_file(self, **kwargs: Any) -> None:
        pin = str(kwargs.get("path_in_repo", ""))
        self.uploaded.append(pin)
        src = kwargs.get("path_or_fileobj")
        if isinstance(src, (bytes, bytearray)):
            self.uploaded_bytes[pin] = bytes(src)
        elif isinstance(src, (str, pathlib.Path)):
            self.uploaded_bytes[pin] = pathlib.Path(src).read_bytes()


class TestBankHardeningPass4(unittest.TestCase):
    def test_overlap_symlink_case_insensitive_and_base_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            base = root / "base_ckpt"
            base.mkdir()
            (base / "config.json").write_text('{"model_type": "demo"}\n', encoding="utf-8")
            _mk_donor(d15, rate_x2=3, cb_id=0)
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/ModelX")
            sz = (d15 / "model-utq-L000.safetensors").stat().st_size
            rec = plan_source_mix(bank, target_gib=(sz + 64) / float(1 << 30), granularity="layer")

            # Symlink to donor directory (and donor pointing via symlink to output) must fail closed
            sym = root / "d15_link"
            os.symlink(d15, sym)
            with self.assertRaisesRegex(ValueError, "symlink|must not overlap"):
                mix_from_recipe(rec, sym, finalize=False)
            rec_sym_donor = json.loads(json.dumps(rec))
            rec_sym_donor.pop("recipe_sha256", None)
            rec_sym_donor["sources"]["r3_cb0"]["local_dir"] = str(sym)
            with self.assertRaisesRegex(ValueError, "must not overlap local source"):
                mix_from_recipe(rec_sym_donor, d15, finalize=False)

            # Output overlapping base_dir must fail closed
            with self.assertRaisesRegex(ValueError, "must not overlap base checkpoint"):
                mix_from_recipe(rec, base, base_dir=base, finalize=False)

            # Case-variant path on case-insensitive filesystems (e.g. macOS APFS) must fail closed
            alt_case = root / "D15"
            if alt_case.exists() and os.path.samefile(d15, alt_case):
                with self.assertRaisesRegex(ValueError, "must not overlap local source"):
                    mix_from_recipe(rec, alt_case, finalize=False)

    def test_pruning_requires_owned_layer_regex_and_sha_plus_stray_disk_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/ModelX")
            sz = (d15 / "model-utq-L000.safetensors").stat().st_size
            rec = plan_source_mix(bank, target_gib=(sz + 64) / float(1 << 30), granularity="layer")

            out = root / "out"
            out.mkdir()
            owned_stale = out / "model-utq-L099.safetensors"
            owned_stale.write_bytes(b"owned-stale")
            user_replaced = out / "model-utq-L098.safetensors"
            user_replaced.write_bytes(b"USER-REPLACED-CONTENT")
            notes = out / "notes.txt"
            notes.write_bytes(b"do-not-delete")

            state = {
                "old_recipe": {
                    "99": {
                        "filename": "model-utq-L099.safetensors",
                        "sha256": hashlib.sha256(b"owned-stale").hexdigest(),
                    },
                    "98": {
                        "filename": "model-utq-L098.safetensors",
                        "sha256": hashlib.sha256(b"old-owned-bytes").hexdigest(),
                    },
                    "97": {
                        "filename": "notes.txt",
                        "sha256": hashlib.sha256(b"do-not-delete").hexdigest(),
                    },
                }
            }
            (out / "utq_mix_state.json").write_text(json.dumps(state), encoding="utf-8")

            # finalize=False: owned stale pruned; user-replaced shard and notes.txt preserved; state compacted
            mix_from_recipe(rec, out, finalize=False)
            self.assertFalse(owned_stale.exists())
            self.assertTrue(user_replaced.exists())
            self.assertTrue(notes.exists())
            new_state = json.loads((out / "utq_mix_state.json").read_text(encoding="utf-8"))
            self.assertNotIn("old_recipe", new_state)

            # finalize=True MUST fail closed because stray user_replaced .safetensors is on disk
            with self.assertRaisesRegex(ValueError, "contains unexpected shard"):
                mix_from_recipe(rec, out, finalize=True)

            user_replaced.unlink()
            mix_from_recipe(rec, out, finalize=True)
            self.assertTrue(verify_utq_dir(out, strict_utq=True)["ok"])

    def test_case_insensitive_dest_collision_and_unused_donor_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0, n_layers=2)
            _mk_donor(d20, rate_x2=4, cb_id=0, n_layers=2)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/ModelX")
            rec = plan_source_mix(bank, target_gib=1.0, granularity="layer")

            # Case-folded collision between L0 and L1 must fail closed
            bad = json.loads(json.dumps(rec))
            bad.pop("recipe_sha256", None)
            bad["layers"]["0"] = {"mode": "whole_layer", "source": "r3_cb0"}
            bad["layers"]["1"] = {"mode": "whole_layer", "source": "r4_cb0"}
            bad["sources"]["r4_cb0"]["shards"]["1"]["filename"] = "Model-utq-L000.safetensors"
            with self.assertRaisesRegex(ValueError, "filename collision"):
                mix_from_recipe(bad, root / "out_col", finalize=False)

            # Unused donor lacking layer shard must not block assembly of layers that do not reference it
            ok_unused = json.loads(json.dumps(rec))
            ok_unused.pop("recipe_sha256", None)
            ok_unused["layers"] = {"0": {"mode": "whole_layer", "source": "r3_cb0"}}
            ok_unused["sources"]["r4_cb0"]["shards"].pop("0", None)
            out_ok = root / "out_ok"
            mix_from_recipe(ok_unused, out_ok, finalize=True)
            self.assertTrue(verify_utq_dir(out_ok, strict_utq=True)["ok"])

    def test_tensor_layer_binding_and_declared_wfp_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1) Wrong tensor layer prefix inside layer_idx=0 shard
            d_bad_tli = root / "d_bad_tli"
            _mk_donor(d_bad_tli, rate_x2=3, cb_id=0, tensor_layer_idx=9)
            bank_bad = build_utq_index([d_bad_tli], out_path=root / "b_tli.json", base_model="org/ModelX")
            rec_bad = plan_source_mix(bank_bad, target_gib=1.0, granularity="layer")
            with self.assertRaisesRegex(ValueError, "belongs to layer 9, contradicting layer_idx"):
                mix_from_recipe(rec_bad, root / "out_tli", finalize=False)

            # 2) Declared weight_content_fp mismatch in whole_layer, splice, and zero-upload publish
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            _mk_donor(d20, rate_x2=4, cb_id=0)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/ModelX")
            rec_w = plan_source_mix(bank, target_gib=1.0, granularity="layer")
            rec_w.pop("recipe_sha256", None)
            rec_w["layers"]["0"] = {"mode": "whole_layer", "source": "r3_cb0"}
            rec_w["sources"]["r3_cb0"]["shards"]["0"]["weight_content_fp"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "weight_content_fp=.*!= declared"):
                mix_from_recipe(rec_w, root / "out_wfp_w", finalize=False)

            rec_s = json.loads(json.dumps(rec_w))
            rec_s["layers"]["0"] = {
                "mode": "per_projection",
                "projections": {"gate_proj": "r3_cb0", "up_proj": "r4_cb0", "down_proj": "r4_cb0"},
            }
            with self.assertRaisesRegex(ValueError, "weight_content_fp=.*!= declared"):
                mix_from_recipe(rec_s, root / "out_wfp_s", finalize=False)

            # Zero-upload remote check for declared weight_content_fp mismatch
            srv, port = _serve_http(root)
            try:
                rec_hf = json.loads(json.dumps(rec_w))
                rec_hf["sources"] = {
                    "r3_cb0": {
                        "source_kind": "hf",
                        "author": "alice",
                        "repo_id": "alice/d15",
                        "revision": "1" * 40,
                        "bpw_x2": 3,
                        "codebook_id": 0,
                        "shards": rec_w["sources"]["r3_cb0"]["shards"],
                    }
                }
                api = _StrictMockApi()
                with self.assertRaisesRegex(ValueError, "weight_content_fp=.*!= declared"):
                    publish_recipe_to_hf(
                        rec_hf,
                        "alice/Target",
                        private=True,
                        url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port}/{r.split('/')[-1]}/{fn}",
                        _api=api,
                    )
                self.assertFalse(api.created)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_legacy_state_without_local_source_shas_invalidates_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0, tw_salt=1)
            _mk_donor(d20, rate_x2=4, cb_id=0, tw_salt=2)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/ModelX")
            rec = plan_source_mix(bank, target_gib=1.0, granularity="layer")
            rec.pop("recipe_sha256", None)
            rec["layers"]["0"] = {
                "mode": "per_projection",
                "projections": {"gate_proj": "r3_cb0", "up_proj": "r4_cb0", "down_proj": "r4_cb0"},
            }
            for d in rec["sources"].values():
                d["shards"]["0"].pop("sha256", None)

            out = root / "out"
            mix_from_recipe(rec, out, finalize=True)
            sha_before = hashlib.sha256((out / "model-utq-L000.safetensors").read_bytes()).hexdigest()

            # Simulate legacy utq_mix_state.json lacking local_source_shas and mutate donor in-place
            sp = out / "utq_mix_state.json"
            st = json.loads(sp.read_text(encoding="utf-8"))
            for rmap in st.values():
                rmap["0"].pop("local_source_shas", None)
            sp.write_text(json.dumps(st), encoding="utf-8")

            _mk_donor(d15, rate_x2=3, cb_id=0, tw_salt=999)
            mix_from_recipe(rec, out, finalize=True)
            sha_after = hashlib.sha256((out / "model-utq-L000.safetensors").read_bytes()).hexdigest()
            self.assertNotEqual(sha_before, sha_after)

    def test_base_dir_validation_conflict_and_donor_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _mk_donor(d15, rate_x2=3, cb_id=0, base_msha="1" * 64)
            _mk_donor(d20, rate_x2=4, cb_id=0, base_msha="2" * 64)

            empty_dir = root / "empty_base"
            empty_dir.mkdir()
            cfg_only = root / "cfg_only"
            cfg_only.mkdir()
            (cfg_only / "config.json").write_text('{"model_type": "demo"}\n', encoding="utf-8")
            (cfg_only / "empty.safetensors").write_bytes(b"")
            valid_base = root / "valid_base"
            valid_base.mkdir()
            (valid_base / "config.json").write_text('{"model_type": "demo"}\n', encoding="utf-8")
            write_aligned_safetensors_streaming(
                valid_base / "model-00001.safetensors",
                [TensorWriteSpec("model.embed_tokens.weight", "F32", [4], struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))],
            )
            (valid_base / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001.safetensors"}}),
                encoding="utf-8",
            )

            # Missing, empty, config-only, or 0-byte safetensors --base-dir must fail closed
            with self.assertRaisesRegex(ValueError, "does not exist"):
                build_utq_index([d15], out_path=root / "b1.json", base_dir=root / "nope")
            with self.assertRaisesRegex(ValueError, "expected valid model.safetensors.index.json"):
                build_utq_index([d15], out_path=root / "b2.json", base_dir=empty_dir)
            with self.assertRaisesRegex(ValueError, "expected valid model.safetensors.index.json"):
                build_utq_index([d15], out_path=root / "b2b.json", base_dir=cfg_only)

            # Invalid donor base_manifest_sha256 fails immediately in build_utq_index
            d_bad_bm = root / "d_bad_bm"
            _mk_donor(d_bad_bm, rate_x2=3, cb_id=0, base_msha="not-a-hex-digest")
            with self.assertRaisesRegex(ValueError, "Invalid source base_manifest_sha256"):
                build_utq_index([d_bad_bm], out_path=root / "b_bad.json", base_model="org/ModelX")

            # Conflicting donor base_manifest_sha256 MUST fail even when base_dir override is supplied
            with self.assertRaisesRegex(ValueError, "Mismatched base_manifest_sha256"):
                build_utq_index([d15, d20], out_path=root / "b3.json", base_dir=valid_base)

            # Explicit override conflicting with donor digest must fail closed
            with self.assertRaisesRegex(ValueError, "Conflicting base_manifest_sha256"):
                build_utq_index([d15], out_path=root / "b4.json", base_manifest_sha256="9" * 64)

            # Recipe digest conflicting with explicit base_dir/base_manifest_sha256 at assemble time must fail
            bank_ok = build_utq_index([d15], out_path=root / "b_ok.json", base_model="org/ModelX")
            rec = plan_source_mix(bank_ok, target_gib=1.0, granularity="layer")
            with self.assertRaisesRegex(ValueError, "Conflicting base_manifest_sha256"):
                mix_from_recipe(rec, root / "out_c1", base_dir=valid_base, finalize=True)
            with self.assertRaisesRegex(ValueError, "Conflicting base_manifest_sha256"):
                mix_from_recipe(rec, root / "out_c2", base_manifest_sha256="9" * 64, finalize=True)

    def test_strict_schema_repo_id_trailing_newline_source_kind_and_404_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/ModelX")
            rec = plan_source_mix(bank, target_gib=1.0, granularity="layer")

            # Missing or padded source_kind must fail closed
            no_kind = json.loads(json.dumps(rec))
            no_kind.pop("recipe_sha256", None)
            no_kind["sources"]["r3_cb0"].pop("source_kind")
            with self.assertRaisesRegex(ValueError, "source_kind is required"):
                validate_recipe_doc(no_kind, allow_local=True)
            pad_kind = json.loads(json.dumps(rec))
            pad_kind.pop("recipe_sha256", None)
            pad_kind["sources"]["r3_cb0"]["source_kind"] = " local"
            with self.assertRaisesRegex(ValueError, "unsupported source_kind"):
                validate_recipe_doc(pad_kind, allow_local=True)

            # Unsafe HF repo_ids rejected everywhere
            for bad_repo in ("alice/repo?x=1", "alice/repo#frag", "alice/repo%2fbad", "alice/repo bad", "alice/a..b"):
                with self.assertRaisesRegex(ValueError, "Invalid HF repo_id"):
                    _default_hf_shard_url(bad_repo, "1" * 40, "model-utq-L000.safetensors")

            # Trailing newline in 40-char revision, 64-char SHA, and shard filename rejected
            bad_nl = json.loads(json.dumps(rec))
            bad_nl.pop("recipe_sha256", None)
            bad_nl["sources"]["r3_cb0"]["shards"]["0"]["sha256"] = ("a" * 64) + "\n"
            with self.assertRaisesRegex(ValueError, "64-char lowercase SHA-256"):
                validate_recipe_doc(bad_nl, allow_local=True)

            bad_fn = json.loads(json.dumps(rec))
            bad_fn.pop("recipe_sha256", None)
            bad_fn["sources"]["r3_cb0"]["shards"]["0"]["filename"] = "model-utq-L000.safetensors\n"
            with self.assertRaisesRegex(ValueError, "unsafe shard filename"):
                validate_recipe_doc(bad_fn, allow_local=True)

            # Status-less RepositoryNotFoundError fails closed on private publish
            api_no_status = _StrictMockApi(not_found_status=None)
            with self.assertRaisesRegex(RuntimeError, "failed to verify repo visibility"):
                publish_recipe_to_hf(rec, "alice/Target", private=True, _api=api_no_status)
            self.assertFalse(api_no_status.created)

    def test_component_sanitizer_strips_paths_and_nested_objects(self) -> None:
        dirty = {
            "variant": "fp8_kv",
            "dtype": ["bf16"],
            "resident_gib": 1.25,
            "kl_delta": float("nan"),
            "bytes": 4096,
            "repo": "/opt/secret/local/repo",
            "revision": "main",
            "notes": {"local_dir": "/opt/secret"},
            "files": ["../escape.bin"],
            "extra_secret": "/var/tmp/leaked",
        }
        clean = _sanitize_component_entry(dirty)
        self.assertEqual(clean, {"variant": "fp8_kv", "resident_gib": 1.25, "bytes": 4096})

        safe = {
            "variant": "fp8_kv",
            "dtype": "fp8_e4m3",
            "resident_gib": 2.5,
            "kl_delta": 0.001,
            "bytes": 1234,
            "repo": "alice/ModelX-UTQ",
            "revision": "a" * 40,
            "notes": "calibrated on mixed chat",
            "files": ["base_weights/model.safetensors"],
        }
        self.assertEqual(_sanitize_component_entry(safe), safe)
        for bad_note in ("saved in /var/tmp/run1", "`/opt/x`", "a,~/priv", "$HOME/run", "//nas/share"):
            self.assertNotIn("notes", _sanitize_component_entry({"notes": bad_note}))
        self.assertNotIn("files", _sanitize_component_entry({"files": ["~/secret/model.bin"]}))

        # Strict schema rebuild strips extra keys at top-level, donors, shards, layers, and domain_blend
        leaked_rec = {
            "schema_version": "utq.recipe.v1",
            "base_model": "/opt/local/secret_model",
            "base_manifest_sha256": "d" * 64,
            "compat_fingerprint": "a" * 64,
            "effective_bpw": 1.5,
            "extra_top_secret": "/opt/secret/top",
            "domain_blend": {"chat": 0.5, "/opt/secret": 0.5},
            "sources": {
                "r3_cb0": {
                    "source_kind": "local",
                    "author": "/opt/secret",
                    "local_dir": "/opt/secret/donor",
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "extra_donor_key": "/opt/secret/d",
                    "shards": {
                        "0": {
                            "filename": "model-utq-L000.safetensors",
                            "size_bytes": 128,
                            "extra_shard_path": "/opt/secret/s",
                        }
                    },
                }
            },
            "layers": {"0": {"mode": "whole_layer", "source": "r3_cb0", "extra_layer": "/opt/secret/l"}},
        }
        san = _sanitize_recipe_for_hf(leaked_rec, base_manifest_sha="d" * 64)
        self.assertNotIn("/opt/", json.dumps(san))
        self.assertEqual(san["base_model"], "local-redacted")
        self.assertEqual(san["domain_blend"], {"chat": 0.5})

    def test_remote_size_mismatch_spoofed_etag_and_zero_upload_sha_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/ModelX")
            s_path = d15 / "model-utq-L000.safetensors"
            orig_bytes = s_path.read_bytes()
            orig_sz = len(orig_bytes)
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()

            base_hf_rec = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/ModelX",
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
                                "size_bytes": orig_sz,
                                "sha256": orig_sha,
                            }
                        },
                    }
                },
                "layers": {"0": {"mode": "whole_layer", "source": "r3_cb0"}},
            }

            # 1) Trailing bytes on remote server (Content-Range total > declared size) rejected on publish & whole-layer assemble
            s_path.write_bytes(orig_bytes + b"EXTRA")
            srv1, port1 = _serve_http(root)
            try:
                api1 = _StrictMockApi()
                with self.assertRaisesRegex(ValueError, "actual HTTP size"):
                    publish_recipe_to_hf(
                        base_hf_rec,
                        "alice/Target",
                        private=True,
                        url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port1}/{r.split('/')[-1]}/{fn}",
                        _api=api1,
                    )
                self.assertFalse(api1.created)
                rec_wl_nosha = json.loads(json.dumps(base_hf_rec))
                rec_wl_nosha["sources"]["r3_cb0"]["shards"]["0"].pop("sha256")
                with self.assertRaisesRegex(ValueError, "actual HTTP size"):
                    mix_from_recipe(
                        rec_wl_nosha,
                        root / "out_wl_extra",
                        url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port1}/{r.split('/')[-1]}/{fn}",
                        finalize=False,
                    )
            finally:
                srv1.shutdown()
                srv1.server_close()

            # 2) Same-size tampered payload with SPOOFED matching ETag MUST be rejected by inline SHA hash
            tampered = bytearray(orig_bytes)
            tampered[-1] ^= 0xFF
            s_path.write_bytes(bytes(tampered))
            srv2, port2 = _serve_http(root, spoof_etag=orig_sha)
            try:
                api2 = _StrictMockApi()
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    publish_recipe_to_hf(
                        base_hf_rec,
                        "alice/Target",
                        private=True,
                        url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port2}/{r.split('/')[-1]}/{fn}",
                        _api=api2,
                    )
                self.assertFalse(api2.created)
            finally:
                srv2.shutdown()
                srv2.server_close()

            # 3) Clean shard with NO declared sha256 still gets inline-hashed & populated in zero-upload config
            s_path.write_bytes(orig_bytes)
            rec_nosha = json.loads(json.dumps(base_hf_rec))
            rec_nosha["sources"]["r3_cb0"]["shards"]["0"].pop("sha256")
            srv3, port3 = _serve_http(root)
            try:
                api3 = _StrictMockApi()
                publish_recipe_to_hf(
                    rec_nosha,
                    "alice/Target",
                    private=True,
                    url_resolver=lambda r, rev, fn: f"http://127.0.0.1:{port3}/{r.split('/')[-1]}/{fn}",
                    _api=api3,
                )
                if api3.committed:
                    cfg_ops = [op for op in api3.commit_ops if getattr(op, "path_in_repo", "") == "utq_config.json"]
                    self.assertEqual(len(cfg_ops), 1)
                    cfg_doc = json.loads(cfg_ops[0].path_or_fileobj.decode("utf-8"))
                else:
                    self.assertIn("utq_config.json", api3.uploaded_bytes)
                    cfg_doc = json.loads(api3.uploaded_bytes["utq_config.json"].decode("utf-8"))
                self.assertEqual(cfg_doc["shard_sha256"]["model-utq-L000.safetensors"], orig_sha)
            finally:
                srv3.shutdown()
                srv3.server_close()

    def test_splice_dup_role_second_donor_and_streaming_preflight_before_create_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d15_dup = root / "d15_dup"
            d20_dup = root / "d20_dup"
            _mk_donor(d15, rate_x2=3, cb_id=0)
            _mk_donor(d15_dup, rate_x2=3, cb_id=0, dup_gate=True)
            _mk_donor(d20_dup, rate_x2=4, cb_id=0, dup_gate=True)
            bank_dup = build_utq_index([d15_dup, d20_dup], out_path=root / "b_dup.json", base_model="org/ModelX")
            rec_dup = plan_source_mix(bank_dup, target_gib=1.0, granularity="layer")
            rec_dup.pop("recipe_sha256", None)
            rec_dup["layers"]["0"] = {
                "mode": "per_projection",
                "projections": {"gate_proj": "r3_cb0", "up_proj": "r4_cb0", "down_proj": "r4_cb0"},
            }
            with self.assertRaisesRegex(ValueError, "ambiguous duplicate"):
                mix_from_recipe(rec_dup, root / "out_dup", finalize=False)

            # Streaming preflight must reject bad local SHA, damp mismatch, s_u mismatch, & trailing bytes BEFORE create_repo
            d20_ok = root / "d20_ok"
            _mk_donor(d20_ok, rate_x2=4, cb_id=0)
            bank_ok = build_utq_index([d15, d20_ok], out_path=root / "b_ok.json", base_model="org/ModelX")
            rec_st = plan_source_mix(bank_ok, target_gib=1.0, granularity="layer")
            rec_st.pop("recipe_sha256", None)
            rec_st["layers"]["0"] = {
                "mode": "per_projection",
                "projections": {"gate_proj": "r3_cb0", "up_proj": "r4_cb0", "down_proj": "r4_cb0"},
            }

            # (a) Local SHA mismatch
            rec_bad_sha = json.loads(json.dumps(rec_st))
            rec_bad_sha["sources"]["r3_cb0"]["shards"]["0"]["sha256"] = "0" * 64
            api_a = _StrictMockApi()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                publish_recipe_to_hf(rec_bad_sha, "alice/Target", private=True, _api=api_a)
            self.assertFalse(api_a.created)

            # (b) Cross-donor damp mismatch
            d20_damp = root / "d20_damp"
            _mk_donor(d20_damp, rate_x2=4, cb_id=0, damp="0.05")
            rec_damp = json.loads(json.dumps(rec_st))
            rec_damp["sources"]["r4_cb0"]["local_dir"] = str(d20_damp)
            rec_damp["sources"]["r4_cb0"]["shards"]["0"]["size_bytes"] = (
                d20_damp / "model-utq-L000.safetensors"
            ).stat().st_size
            rec_damp["sources"]["r4_cb0"]["shards"]["0"].pop("sha256", None)
            api_b = _StrictMockApi()
            with self.assertRaisesRegex(ValueError, "provenance mismatch on 'damp'"):
                publish_recipe_to_hf(rec_damp, "alice/Target", private=True, _api=api_b)
            self.assertFalse(api_b.created)

            # (c) Cross-donor s_u byte mismatch
            d20_su = root / "d20_su"
            _mk_donor(d20_su, rate_x2=4, cb_id=0, su_word0=0xDEADBEEF)
            rec_su = json.loads(json.dumps(rec_st))
            rec_su["sources"]["r4_cb0"]["local_dir"] = str(d20_su)
            rec_su["sources"]["r4_cb0"]["shards"]["0"]["size_bytes"] = (
                d20_su / "model-utq-L000.safetensors"
            ).stat().st_size
            rec_su["sources"]["r4_cb0"]["shards"]["0"].pop("sha256", None)
            api_c = _StrictMockApi()
            with self.assertRaisesRegex(ValueError, "signs mismatch"):
                publish_recipe_to_hf(rec_su, "alice/Target", private=True, _api=api_c)
            self.assertFalse(api_c.created)

            # (d) Per-expert wrong e_dim (2 vs donor's 4 experts) rejected BEFORE create_repo
            rec_edim = json.loads(json.dumps(rec_st))
            rec_edim["layers"]["0"] = {
                "mode": "per_expert",
                "num_experts": 2,
                "projections": {
                    role: {"expert_bpw_x2_b64": encode_u8_b64([3, 4]), "expert_codebook_id_b64": encode_u8_b64([0, 0])}
                    for role in ("gate_proj", "up_proj", "down_proj")
                },
            }
            api_d = _StrictMockApi()
            with self.assertRaisesRegex(ValueError, "recipe e_dim=2 != source"):
                publish_recipe_to_hf(rec_edim, "alice/Target", private=True, _api=api_d)
            self.assertFalse(api_d.created)


if __name__ == "__main__":
    unittest.main()
