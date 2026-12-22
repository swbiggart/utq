# SPDX-License-Identifier: Apache-2.0
"""Regression tests for UTQ 0.1.1 pre-release review findings (P0 #1, P1 #2/#4/#5/#6, P2 #9/#10)."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import threading
import unittest
import urllib.error
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if str(UTQ_ROOT) not in sys.path:
    sys.path.insert(0, str(UTQ_ROOT))
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from tests._local_ckpt_fixture import (  # noqa: E402
    ROLES,
    build_synthetic_ecosystem,
    sha256_file,
)
from utq import cli  # noqa: E402
from utq._core.paths import read_safetensors_header, write_json_atomic  # noqa: E402
from utq.cli.cmd_bench import _run_stream_once  # noqa: E402
from utq.index import mix_from_recipe  # noqa: E402
from utq.index.range_io import (  # noqa: E402
    RemoteShardChangedError,
    _open_with_safe_redirects,
    _RangeShardSource,
    _url_origin,
)
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    canonical_json_sha256,
    encode_u8_b64,
    validate_index_doc,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)
from tools import build_reuse_hashes  # noqa: E402


class _FakeRangeResp:
    def __init__(self, body: bytes, status: int, headers: dict[str, str], on_enter: threading.Event | None = None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers
        self._on_enter = on_enter

    def read(self, n: int = -1) -> bytes:
        if self._on_enter is not None:
            self._on_enter.set()
        return self._buf.read(n)

    def close(self) -> None:
        return None


def _k2_recipe(eco: dict[str, object], *, include_sidecar_sha: bool = True) -> dict[str, object]:
    rec: dict[str, object] = {
        "schema_version": "utq.recipe.v1",
        "base_model": "org/SyntheticMoE",
        "base_manifest_sha256": eco["ov_base_sha"],
        "compat_fingerprint": eco["compat_fp"],
        "author": "tester",
        "granularity": "expert",
        "sources": {s["key"]: s for s in eco["index_doc"]["sources"]},  # type: ignore[index]
        "layers": {
            "0": {
                "mode": "per_expert",
                "num_experts": 4,
                "projections": {
                    r: {
                        "expert_bpw_x2_b64": encode_u8_b64([8, 6, 6, 6]),
                        "expert_codebook_id_b64": encode_u8_b64([2, 0, 0, 0]),
                    }
                    for r in ROLES
                },
            },
            "1": {"mode": "whole_layer", "source": "r6_cb0"},
        },
    }
    if include_sidecar_sha:
        rec["expert_hashes_sha256"] = eco["sidecar_sha"]
    return rec


def _rewrite_shard_meta(
    local_dir: pathlib.Path,
    shard_name: str,
    *,
    meta_updates: dict[str, str | None],
) -> str:
    sp = local_dir / shard_name
    hdr, dstart, _ = read_safetensors_header(sp)
    meta = dict(hdr.get("__metadata__", {}))
    for k, v in meta_updates.items():
        if v is None:
            meta.pop(k, None)
        else:
            meta[k] = v
    specs = []
    with sp.open("rb") as f:
        for k, v in sorted(hdr.items()):
            if k == "__metadata__":
                continue
            o0, o1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            f.seek(dstart + o0)
            specs.append(TensorWriteSpec(k, str(v["dtype"]), list(v["shape"]), f.read(o1 - o0)))
    write_aligned_safetensors_streaming(sp, specs, metadata=meta)
    new_sha = sha256_file(sp)
    cfg_p = local_dir / "utq_config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["shard_sha256"][shard_name] = new_sha
        lid = str(int(shard_name.split("L")[-1].split(".")[0]))
        if lid in cfg.get("layers", {}):
            cfg["layers"][lid]["sha256"] = new_sha
        write_json_atomic(cfg_p, cfg)
    return new_sha


class TestUtq011Regressions(unittest.TestCase):
    def test_p0_concurrent_range_refresh_rejects_conflicting_etag_without_overwrite(self) -> None:
        etag_v0 = "a" * 64
        etag_v1 = "b" * 64
        src = _RangeShardSource(url="https://example.test/org/repo/resolve/main/model.safetensors")
        gen0_entered = threading.Event()
        release_gen0 = threading.Event()
        errors: list[BaseException] = []

        def _fake_open(url: str, *, byte_range: tuple[int, int], **kwargs: object) -> tuple[Any, str, bool]:
            s, e = byte_range
            if url == src.url:
                return _FakeRangeResp(b"0", 206, {"ETag": f'"{etag_v1}"', "Content-Range": "bytes 0-0/8"}), (
                    "https://cdn-v1.example.test/blob"
                ), False
            if "cdn-v0" in url:
                gen0_entered.set()
                release_gen0.wait(timeout=5.0)
                return (
                    _FakeRangeResp(
                        b"AAAA", 206, {"ETag": f'"{etag_v0}"', "Content-Range": f"bytes {s}-{e}/8"}
                    ),
                    url,
                    False,
                )
            return (
                _FakeRangeResp(
                    b"BBBB", 206, {"ETag": f'"{etag_v1}"', "Content-Range": f"bytes {s}-{e}/8"}
                ),
                url,
                False,
            )

        with src._lock:
            src._resolved_url = "https://cdn-v0.example.test/blob"
            src._same_host_as_auth = False
            src._resolve_gen = 0

        def _delayed_gen0() -> None:
            try:
                src.read_range(0, 4)
            except BaseException as exc:
                errors.append(exc)

        with mock.patch("utq.index.range_io._open_with_safe_redirects", side_effect=_fake_open):
            t = threading.Thread(target=_delayed_gen0)
            t.start()
            self.assertTrue(gen0_entered.wait(timeout=5.0))
            with src._lock:
                src._resolve_gen = 1
                src._resolved_url = None
            data_v1 = src.read_range(4, 4)
            self.assertEqual(data_v1, b"BBBB")
            self.assertEqual(src.last_etag, etag_v1)
            release_gen0.set()
            t.join(timeout=5.0)

        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RemoteShardChangedError)
        self.assertEqual(src.last_etag, etag_v1)

    def test_p0_mix_restarts_whole_layer_once_on_remote_shard_changed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_restart_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=False, source_kind="local")
            rec = _k2_recipe(eco)
            rec["layers"] = {"0": {"mode": "whole_layer", "source": "r6_cb0"}}
            out_dir = root / "out_restart"
            orig_stream = _RangeShardSource.stream_full_to
            calls = {"n": 0}

            def _flaky_stream(self_src: _RangeShardSource, dst: pathlib.Path, total: int) -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    dst.write_bytes(b"partial")
                    raise RemoteShardChangedError("simulated ETag flip")
                orig_stream(self_src, dst, total)

            with mock.patch.object(_RangeShardSource, "stream_full_to", _flaky_stream):
                res = mix_from_recipe(rec, out_dir, finalize=False)
            self.assertTrue(res["ok"])
            self.assertEqual(calls["n"], 2)

            # Persistent flips fail closed after 2 attempts.
            out_fail = root / "out_fail"
            with mock.patch.object(
                _RangeShardSource, "stream_full_to", side_effect=RemoteShardChangedError("persistent flip")
            ):
                with self.assertRaises(RemoteShardChangedError):
                    mix_from_recipe(rec, out_fail, finalize=False)

    def test_p1_legacy_010_mixed_checkpoint_without_hessian_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_legacy_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 2), (8, 2), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(6, 0), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=True)
            fake_mix_sha = "1" * 64
            _rewrite_shard_meta(
                eco["local_dir"],
                "model-utq-L000.safetensors",
                meta_updates={"mix_recipe_sha256": fake_mix_sha, "hessian_fingerprint": None},
            )
            _rewrite_shard_meta(
                eco["local_dir"],
                "model-utq-L001.safetensors",
                meta_updates={"mix_recipe_sha256": fake_mix_sha, "hessian_fingerprint": None},
            )
            rec = _k2_recipe(eco)

            # 1. With pinned sidecar (0 remote fetches on L0): succeeds and upgrades L000 with hessian_fingerprint.
            # Keep L001 uniform (flat=False) with hessian_fingerprint intact, matching real 0.1.0 checkpoints.
            _rewrite_shard_meta(
                eco["local_dir"],
                "model-utq-L001.safetensors",
                meta_updates={"mix_recipe_sha256": None, "hessian_fingerprint": "h" * 16},
            )
            out_side = root / "out_side"
            res_side = mix_from_recipe(
                rec, out_side, local_checkpoint_dir=eco["local_dir"], expert_hashes_path=eco["sidecar_path"]
            )
            self.assertEqual(res_side["reused_experts"], 21)
            self.assertEqual(res_side["changed_experts"], 3)
            hdr0, _, _ = read_safetensors_header(out_side / "model-utq-L000.safetensors")
            self.assertEqual(hdr0["__metadata__"].get("hessian_fingerprint"), "h" * 16)
            verify_utq_dir(out_side, strict_align=True, verify_hashes=True)

            # 2. Without sidecar (conservative refetch): also succeeds and restores hessian_fingerprint.
            out_no = root / "out_no"
            res_no = mix_from_recipe(rec, out_no, local_checkpoint_dir=eco["local_dir"])
            self.assertEqual(res_no["reused_experts"], 0)
            hdr_no, _, _ = read_safetensors_header(out_no / "model-utq-L000.safetensors")
            self.assertEqual(hdr_no["__metadata__"].get("hessian_fingerprint"), "h" * 16)

            # 3. Conflicting hessian_fingerprint or wrong encoder_tag on legacy mixed shard MUST still fail closed.
            eco_bad = build_synthetic_ecosystem(root / "bad", local_pairs=local_pairs, with_dense=True)
            _rewrite_shard_meta(
                eco_bad["local_dir"],
                "model-utq-L000.safetensors",
                meta_updates={"mix_recipe_sha256": fake_mix_sha, "hessian_fingerprint": "f" * 16},
            )
            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(_k2_recipe(eco_bad), root / "out_bad_hfp", local_checkpoint_dir=eco_bad["local_dir"])

            eco_enc = build_synthetic_ecosystem(root / "enc", local_pairs=local_pairs, with_dense=True)
            _rewrite_shard_meta(
                eco_enc["local_dir"],
                "model-utq-L000.safetensors",
                meta_updates={
                    "mix_recipe_sha256": fake_mix_sha,
                    "hessian_fingerprint": None,
                    "encoder_tag": "deadbeef1234",
                },
            )
            with self.assertRaisesRegex(ValueError, "encoder_tag"):
                mix_from_recipe(_k2_recipe(eco_enc), root / "out_bad_enc", local_checkpoint_dir=eco_enc["local_dir"])

            # 4. Uniform shard (flat=False) missing hessian_fingerprint with synthetic mix_recipe_sha256 MUST fail.
            eco_unif = build_synthetic_ecosystem(root / "unif", with_dense=False)
            _rewrite_shard_meta(
                eco_unif["local_dir"],
                "model-utq-L000.safetensors",
                meta_updates={"mix_recipe_sha256": fake_mix_sha, "hessian_fingerprint": None},
            )
            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(
                    _k2_recipe(eco_unif), root / "out_unif_bad", local_checkpoint_dir=eco_unif["local_dir"]
                )

            # 5. Partial reuse on legacy mixed shard with conflicting declared hessian_fingerprint A vs B MUST fail.
            rec_conf = _k2_recipe(eco)
            rec_conf["sources"]["r8_cb2"]["shards"]["0"]["hessian_fingerprint"] = "a" * 16  # type: ignore[index]
            rec_conf["sources"]["r6_cb0"]["shards"]["0"]["hessian_fingerprint"] = "b" * 16  # type: ignore[index]
            with self.assertRaisesRegex(ValueError, "conflicting hessian_fingerprint"):
                mix_from_recipe(
                    rec_conf,
                    root / "out_conf_hfp",
                    local_checkpoint_dir=eco["local_dir"],
                    expert_hashes_path=eco["sidecar_path"],
                )

    def test_p1_complete_local_mix_records_packaged_recipe_sha256(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_rsha_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=True)
            rec = _k2_recipe(eco)
            rec["extra_planner_note"] = "should-be-stripped-by-sanitize"
            input_sha = canonical_json_sha256(rec)
            out_dir = root / "out_rsha"
            mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            pkg_rec = json.loads((out_dir / "utq_recipe.json").read_text(encoding="utf-8"))
            cfg = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
            pkg_body = {k: v for k, v in pkg_rec.items() if k != "recipe_sha256"}
            self.assertEqual(pkg_rec["recipe_sha256"], canonical_json_sha256(pkg_body))
            self.assertEqual(cfg["recipe_sha256"], pkg_rec["recipe_sha256"])
            self.assertEqual(cfg["input_recipe_sha256"], input_sha)
            self.assertNotEqual(cfg["recipe_sha256"], cfg["input_recipe_sha256"])

    def test_p1_sparse_source_recipe_plans_and_mixes_locally(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_sparse_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=False)
            srcs = {s["key"]: json.loads(json.dumps(s)) for s in eco["index_doc"]["sources"]}
            # Source A only has layer 0; source B only has layer 1.
            srcs["r8_cb2"]["shards"] = {"0": srcs["r8_cb2"]["shards"]["0"]}
            srcs["r6_cb0"]["shards"] = {"1": srcs["r6_cb0"]["shards"]["1"]}
            srcs.pop("r4_cb0", None)
            rec = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/SyntheticMoE",
                "base_manifest_sha256": eco["ov_base_sha"],
                "compat_fingerprint": eco["compat_fp"],
                "author": "tester",
                "granularity": "projection",
                "sources": srcs,
                "layers": {
                    "0": {"mode": "per_projection", "projections": {r: "r8_cb2" for r in ROLES}},
                    "1": {"mode": "whole_layer", "source": "r6_cb0"},
                },
            }
            out_dir = root / "out_sparse"
            res = mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertTrue(res["ok"])
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

    def test_p1_bench_rejects_failure_finish_reason_with_or_without_done(self) -> None:
        for with_done in (False, True):
            lines = [
                b'data: {"choices":[{"delta":{"content":"partial"}}]}\n',
                b"\n",
                b'data: {"choices":[{"delta":{},"finish_reason":"error"}]}\n',
                b"\n",
            ]
            if with_done:
                lines.extend([b"data: [DONE]\n", b"\n"])
            fake_resp = mock.MagicMock()
            fake_resp.__iter__.return_value = iter(lines)
            fake_resp.close.return_value = None
            with mock.patch("utq.cli.cmd_bench._open_safe", return_value=fake_resp):
                with self.assertRaisesRegex(RuntimeError, "finish_reason"):
                    _run_stream_once(
                        "http://127.0.0.1:8000",
                        "/v1/chat/completions",
                        {"model": "m", "messages": [], "stream": True},
                        api_key=None,
                        timeout=5,
                    )

    def test_p2_local_mix_preserves_routed_shards_only_warning_and_scope(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_warn_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=True)
            idx_doc = dict(eco["index_doc"])
            idx_doc.pop("base_components", None)
            idx_p = root / "idx_routed.json"
            idx_doc.pop("index_sha256", None)
            idx_doc["index_sha256"] = canonical_json_sha256(idx_doc)
            write_json_atomic(idx_p, idx_doc)

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = cli.main([
                    "mix", "--index", str(idx_p),
                    "--local-checkpoint", str(eco["local_dir"]),
                    "--granularity", "expert", "--tie-mode", "gud", "--max-k", "2",
                    "--target-bytes", "200000",
                    "-o", str(root / "out_routed"), "--dry-run",
                ])
            self.assertEqual(rc, 0, err_buf.getvalue())
            self.assertIn("GiB routed)", out_buf.getvalue())
            self.assertIn("budget caps layer shard bytes only", err_buf.getvalue())

    def test_p2_build_reuse_hashes_rejects_empty_and_pins_index(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_sidecar_") as td:
            root = pathlib.Path(td)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "No eligible"):
                build_reuse_hashes.build_sidecar_from_sources([empty_dir], root / "bad.bin")

            eco = build_synthetic_ecosystem(root / "eco", with_dense=False)
            idx_p = root / "utq_index.json"
            idx_doc = json.loads(json.dumps(eco["index_doc"]))
            idx_doc.pop("expert_hashes_sha256", None)
            idx_doc.pop("index_sha256", None)
            idx_doc["index_sha256"] = canonical_json_sha256(idx_doc)
            write_json_atomic(idx_p, idx_doc)

            sc_out = root / "sidecar.bin"
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = build_reuse_hashes.main([
                    "--source", str(eco["src_dirs"]["r6_cb0"]),
                    "-o", str(sc_out),
                    "--pin-index", str(idx_p),
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(out_buf.getvalue())
            updated = json.loads(idx_p.read_text(encoding="utf-8"))
            validate_index_doc(updated)
            self.assertEqual(updated["expert_hashes_sha256"], payload["sha256"])
            self.assertEqual(updated["index_sha256"], payload["index_sha256"])

    def test_p0_sequential_unvalidated_refresh_rejected_and_signed_url_redacted(self) -> None:
        secret = "SECRET_SIG_TOKEN_XYZ"
        signed_v0 = f"https://cdn-v0.example.test/blob?X-Amz-Signature={secret}#frag"
        signed_v1 = f"https://cdn-v1.example.test/blob?X-Amz-Signature={secret}#frag"
        for label, etag0, etag1 in (("missing", None, None), ("weak", 'W/"v0"', 'W/"v1"')):
            with self.subTest(validator=label):
                src = _RangeShardSource(url="https://example.test/org/repo/resolve/main/model.safetensors")

                def _fake_open(url: str, *, byte_range: tuple[int, int], **_kw: object) -> tuple[Any, str, bool]:
                    s, e = byte_range
                    if url == src.url:
                        hdrs = {"Content-Range": "bytes 0-0/8"}
                        if etag1 is not None:
                            hdrs["ETag"] = etag1
                        return _FakeRangeResp(b"B", 206, hdrs), signed_v1, False
                    if url == signed_v0:
                        if s == 0:
                            hdrs = {"Content-Range": f"bytes {s}-{e}/8"}
                            if etag0 is not None:
                                hdrs["ETag"] = etag0
                            return _FakeRangeResp(b"AAAA", 206, hdrs), signed_v0, False
                        raise urllib.error.HTTPError(signed_v0, 403, "Expired", {}, None)  # type: ignore[arg-type]
                    hdrs = {"Content-Range": f"bytes {s}-{e}/8"}
                    if etag1 is not None:
                        hdrs["ETag"] = etag1
                    return _FakeRangeResp(b"BBBB", 206, hdrs), signed_v1, False

                with src._lock:
                    src._resolved_url = signed_v0
                    src._same_host_as_auth = False
                    src._resolve_gen = 0
                with mock.patch("utq.index.range_io._open_with_safe_redirects", side_effect=_fake_open):
                    self.assertEqual(src.read_range(0, 4), b"AAAA")
                    with self.assertRaises(RemoteShardChangedError) as cm:
                        src.read_range(4, 4)
                self.assertNotIn(secret, str(cm.exception))
                self.assertNotIn("#frag", str(cm.exception))
                self.assertIn("https://cdn-v0.example.test/blob", str(cm.exception))

    def test_p1_p2_build_reuse_hashes_aliasing_flat_skip_and_index_match(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_bhsafe_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(6, 0), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=False)
            idx_p = root / "utq_index.json"
            idx_doc = json.loads(json.dumps(eco["index_doc"]))
            idx_doc.pop("index_sha256", None)
            idx_doc["index_sha256"] = canonical_json_sha256(idx_doc)
            write_json_atomic(idx_p, idx_doc)
            orig_idx = idx_p.read_text(encoding="utf-8")

            # 1. Output aliasing --pin-index must fail before modifying the index.
            with self.assertRaisesRegex(ValueError, "alias"):
                build_reuse_hashes.build_sidecar_from_sources(
                    [eco["src_dirs"]["r6_cb0"]], idx_p, pin_index=idx_p
                )
            self.assertEqual(idx_p.read_text(encoding="utf-8"), orig_idx)

            # 2. Output aliasing a source shard must fail before modifying the shard.
            shard_p = eco["src_dirs"]["r6_cb0"] / "model-utq-L000.safetensors"
            orig_sha = sha256_file(shard_p)
            with self.assertRaisesRegex(ValueError, "alias"):
                build_reuse_hashes.build_sidecar_from_sources([eco["src_dirs"]["r6_cb0"]], shard_p)
            self.assertEqual(sha256_file(shard_p), orig_sha)

            # 3. Mixed (.trellis_flat) shards are skipped; all-mixed dir produces zero eligible uniform shards.
            mixed_only = root / "mixed_only"
            mixed_only.mkdir()
            (mixed_only / "model-utq-L000.safetensors").write_bytes(
                (eco["local_dir"] / "model-utq-L000.safetensors").read_bytes()
            )
            with self.assertRaisesRegex(ValueError, "No eligible"):
                build_reuse_hashes.build_sidecar_from_sources([mixed_only], root / "flat.bin")

            # 4. --pin-index with zero matching shard SHAs fails closed without writing output or index.
            other_eco = build_synthetic_ecosystem(root / "other", with_dense=False)
            other_idx = root / "other_index.json"
            other_doc = json.loads(json.dumps(other_eco["index_doc"]))
            for s in other_doc["sources"]:
                for sh in s["shards"].values():
                    sh["sha256"] = "0" * 64
            other_doc.pop("index_sha256", None)
            other_doc["index_sha256"] = canonical_json_sha256(other_doc)
            write_json_atomic(other_idx, other_doc)
            no_match_out = root / "nomatch.bin"
            with self.assertRaisesRegex(ValueError, "match --pin-index"):
                build_reuse_hashes.build_sidecar_from_sources(
                    [eco["src_dirs"]["r6_cb0"]], no_match_out, pin_index=other_idx
                )
            self.assertFalse(no_match_out.exists())

    def test_p2_sanitize_preserves_routed_scope_and_retry_accounting(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_p2_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=True)
            rec = _k2_recipe(eco)
            rec["budget_scope"] = "routed_shards_only"
            out_dir = root / "out_scope"
            mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            pkg = json.loads((out_dir / "utq_recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(pkg.get("budget_scope"), "routed_shards_only")
            self.assertTrue(any("budget caps layer shard bytes only" in w for w in (pkg.get("warnings") or [])))

            # Whole-layer retry accounting includes failed attempt bytes and requests.
            rec_wl = _k2_recipe(eco)
            rec_wl["layers"] = {"0": {"mode": "whole_layer", "source": "r6_cb0"}}
            orig_stream = _RangeShardSource.stream_full_to
            calls = {"n": 0}

            def _flaky_wl(self_src: _RangeShardSource, dst: pathlib.Path, total: int) -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    self_src.bytes_fetched += 123
                    self_src.http_requests += 2
                    raise RemoteShardChangedError("flip")
                orig_stream(self_src, dst, total)

            with mock.patch.object(_RangeShardSource, "stream_full_to", _flaky_wl):
                res_wl = mix_from_recipe(rec_wl, root / "out_wl_acct", finalize=False)
            self.assertGreaterEqual(res_wl["bytes_fetched"], 123)
            self.assertGreaterEqual(res_wl["http_requests"], 2)

    def test_p0_unvalidated_lifetime_blocks_late_etag_and_redirect(self) -> None:
        # 1. Accepting unvalidated data locks the reader against late strong ETags and later 403 refresh.
        src = _RangeShardSource(url="https://example.test/org/repo/resolve/main/model.safetensors")
        url_a = "https://cdn-a.example.test/blob?sig=SECRET_A"
        url_b = "https://cdn-b.example.test/blob?sig=SECRET_B"
        step = {"n": 0}

        def _fake_late_etag(url: str, *, byte_range: tuple[int, int], **_kw: object) -> tuple[Any, str, bool]:
            step["n"] += 1
            if step["n"] == 1:
                return _FakeRangeResp(b"AAAA", 206, {"Content-Range": "bytes 0-3/8"}), url_a, False
            if step["n"] == 2:
                return _FakeRangeResp(b"BBBB", 206, {"Content-Range": "bytes 4-7/8", "ETag": '"v2"'}), url_a, False
            raise urllib.error.HTTPError(url_a, 403, "Expired", {}, None)  # type: ignore[arg-type]

        with src._lock:
            src._resolved_url, src._same_host_as_auth, src._resolve_gen = url_a, False, 0
        with mock.patch("utq.index.range_io._open_with_safe_redirects", side_effect=_fake_late_etag):
            self.assertEqual(src.read_range(0, 4), b"AAAA")
            with self.assertRaises(RemoteShardChangedError):
                src.read_range(4, 4)
            self.assertIsNone(src._pinned_validator)
            with self.assertRaises(RemoteShardChangedError):
                src.read_range(4, 4)

        # 2. Ordinary redirect after unvalidated data raises without mutating _resolved_url.
        src2 = _RangeShardSource(url="https://example.test/org/repo/resolve/main/model.safetensors")
        step2 = {"n": 0}

        def _fake_redirect(url: str, *, byte_range: tuple[int, int], **_kw: object) -> tuple[Any, str, bool]:
            step2["n"] += 1
            if step2["n"] == 1:
                return _FakeRangeResp(b"AAAA", 206, {"Content-Range": "bytes 0-3/8"}), url_a, False
            return _FakeRangeResp(b"BBBB", 206, {"Content-Range": "bytes 4-7/8"}), url_b, False

        with src2._lock:
            src2._resolved_url, src2._same_host_as_auth, src2._resolve_gen = url_a, False, 0
        with mock.patch("utq.index.range_io._open_with_safe_redirects", side_effect=_fake_redirect):
            self.assertEqual(src2.read_range(0, 4), b"AAAA")
            with self.assertRaises(RemoteShardChangedError) as cm:
                src2.read_range(4, 4)
        self.assertEqual(src2._resolved_url, url_a)
        self.assertNotIn("SECRET_B", str(cm.exception))

    def test_p1_partial_reuse_rejects_asymmetric_hfp_and_propagates_match(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_reg_asym_") as td:
            root = pathlib.Path(td)
            # Legacy mixed L000: [(6,0),(6,0),(6,0),(8,2)]. Recipe: [(8,2),(6,0),(6,0),(8,2)].
            # Thus r6_cb0 is exclusively reused (experts 1,2) and only r8_cb2 is fetched (expert 0).
            local_pairs = {
                0: {r: [(6, 0), (6, 0), (6, 0), (8, 2)] for r in ROLES},
                1: {r: [(6, 0), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }

            def _mixed_recipe(eco_d: dict[str, object]) -> dict[str, object]:
                r_doc = _k2_recipe(eco_d)
                r_doc["layers"]["0"]["projections"] = {  # type: ignore[index]
                    r: {
                        "expert_bpw_x2_b64": encode_u8_b64([8, 6, 6, 8]),
                        "expert_codebook_id_b64": encode_u8_b64([2, 0, 0, 2]),
                    }
                    for r in ROLES
                }
                return r_doc

            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=True)
            _rewrite_shard_meta(
                eco["local_dir"],
                "model-utq-L000.safetensors",
                meta_updates={"mix_recipe_sha256": "2" * 64, "hessian_fingerprint": None},
            )
            new_r8_sha = _rewrite_shard_meta(
                eco["src_dirs"]["r8_cb2"],
                "model-utq-L000.safetensors",
                meta_updates={"hessian_fingerprint": None},
            )
            rec = _mixed_recipe(eco)
            # r6_cb0 declares hfp="h"*16 (exclusively reused on L000); r8_cb2 header omits hfp (fetched).
            rec["sources"]["r8_cb2"].pop("hessian_fingerprint", None)  # type: ignore[index]
            rec["sources"]["r8_cb2"]["shards"]["0"].pop("hessian_fingerprint", None)  # type: ignore[index]
            rec["sources"]["r8_cb2"]["shards"]["0"]["sha256"] = new_r8_sha  # type: ignore[index]
            with self.assertRaisesRegex(ValueError, r"hessian_fingerprint present in 'r6_cb0' but absent"):
                mix_from_recipe(
                    rec, root / "out_asym_fail",
                    local_checkpoint_dir=eco["local_dir"], expert_hashes_path=eco["sidecar_path"],
                )

            # Control: matching hfp on fetched source succeeds and writes hfp into output metadata.
            eco_ok = build_synthetic_ecosystem(root / "ok", local_pairs=local_pairs, with_dense=True)
            _rewrite_shard_meta(
                eco_ok["local_dir"],
                "model-utq-L000.safetensors",
                meta_updates={"mix_recipe_sha256": "2" * 64, "hessian_fingerprint": None},
            )
            out_ok = root / "out_asym_ok"
            mix_from_recipe(
                _mixed_recipe(eco_ok), out_ok,
                local_checkpoint_dir=eco_ok["local_dir"], expert_hashes_path=eco_ok["sidecar_path"],
            )
            hdr0, _, _ = read_safetensors_header(out_ok / "model-utq-L000.safetensors")
            self.assertEqual(hdr0["__metadata__"].get("hessian_fingerprint"), "h" * 16)

    def test_p1_redirect_exhaustion_and_url_origin_redact_secrets(self) -> None:
        secret_url = "https://cdn.example.com/shard.safetensors?X-Amz-Signature=SECRET_SIG#SECRET_FRAG"

        def _loop_open(url: str, *_a: object, **_kw: object) -> Any:
            raise urllib.error.HTTPError(url, 302, "Found", {"Location": secret_url}, None)  # type: ignore[arg-type]

        with mock.patch("utq.index.range_io.open_http_once", side_effect=_loop_open):
            with self.assertRaises(urllib.error.URLError) as cm:
                _open_with_safe_redirects(
                    secret_url, byte_range=(0, 3), auth_token=None, auth_origin=None,
                )
        msg = str(cm.exception)
        self.assertNotIn("SECRET_SIG", msg)
        self.assertNotIn("SECRET_FRAG", msg)

        # Python 3.9 HTTPError(fp=None).close() can raise KeyError('file'); redirect handler must tolerate it.
        class _Py39HTTPError(urllib.error.HTTPError):
            def close(self) -> None:
                raise KeyError("file")

        calls_39 = {"n": 0}

        def _py39_open(url: str, *_a: object, **_kw: object) -> Any:
            calls_39["n"] += 1
            if calls_39["n"] == 1:
                raise _Py39HTTPError(url, 302, "Found", {"Location": "https://cdn.example.com/ok"}, None)  # type: ignore[arg-type]
            return _FakeRangeResp(b"OK", 206, {"Content-Range": "bytes 0-1/2"})

        with mock.patch("utq.index.range_io.open_http_once", side_effect=_py39_open):
            resp_ok, final_ok, _ = _open_with_safe_redirects(
                "https://example.test/start", byte_range=(0, 1), auth_token=None, auth_origin=None,
            )
            self.assertEqual(resp_ok.read(2), b"OK")
            self.assertEqual(final_ok, "https://cdn.example.com/ok")

        for bad_url in (
            "ftp://user:SECRET_PASS@h.example/p?tok=SECRET_Q#SECRET_F",
            "https:///p?tok=SECRET_Q#SECRET_F",
            "https://user:SECRET_PASS@h.example/p?tok=SECRET_Q#SECRET_F",
        ):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ValueError) as vcm:
                    _url_origin(bad_url)
                vmsg = str(vcm.exception)
                for needle in ("SECRET_PASS", "SECRET_Q", "SECRET_F"):
                    self.assertNotIn(needle, vmsg)


if __name__ == "__main__":
    unittest.main()
