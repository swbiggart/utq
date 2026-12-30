# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for `utq discover`, Source Bank `plan`, coalesced HTTP Range `assemble`, and `remix`."""
from __future__ import annotations

import http.server
import io
import json
import pathlib
import socketserver
import struct
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from typing import Any

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.allocate import parse_domain_blend, plan_source_mix  # noqa: E402
from utq.index import (  # noqa: E402
    mix_from_recipe,
    compute_source_stats,
    build_utq_index,
    search_utq_models,
    format_search_table,
    publish_recipe_to_hf,
)
from utq.cli import main as cli_main  # noqa: E402
from utq.pack import (  # noqa: E402
    TensorWriteSpec,
    encode_f16_b64,
    encode_u32_b64,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)


def _write_donor(
    donor_dir: pathlib.Path,
    *,
    rate_x2: int,
    cb_id: int,
    wfp: str = "c" * 64,
    n_layers: int = 2,
    e_dim: int = 4,
) -> None:
    donor_dir.mkdir(parents=True, exist_ok=True)
    nw = 4 * rate_x2
    su_raw = struct.pack("<4I", 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)
    for li in range(n_layers):
        pfx = f"model.layers.{li}.mlp.experts"
        # Give experts distinct s_row energies so knapsack differentiates experts cleanly
        sr_vals = [float(e + 1) * (1.0 + 0.5 * li) for e in range(e_dim) for _ in range(32)]
        sr_raw = struct.pack(f"<{e_dim * 32}f", *sr_vals)
        tw_raw = struct.pack(
            f"<{e_dim * 16 * nw}I",
            *([(e * 1000 + li * 100 + i + rate_x2) & 0xFFFFFFFF for e in range(e_dim) for i in range(16 * nw)]),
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
        meta = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
            "mul_const": "0x6B859E4D",
            "bit_order": "lsb_ring",
            "scale_factor": "128.0",
            "bpw_x2": str(rate_x2),
            "codebook_id": str(cb_id),
            "base_weights_fingerprint": wfp,
            "model_fingerprint": "a" * 64,
            "weight_content_fp": f"{li:02x}" + wfp[2:],
            "seed": "0x55545131",
            "layer_idx": str(li),
            "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
        }
        write_aligned_safetensors_streaming(donor_dir / f"model-utq-L{li:03d}.safetensors", specs, metadata=meta)
    (donor_dir / "utq_config.json").write_text(
        json.dumps(
            {
                "packaging_mode": "overlay",
                "base_model": "org/TestMoE",
                "base_revision": "0" * 40,
                "base_manifest_sha256": "d" * 64,
            }
        ),
        encoding="utf-8",
    )


class _RangeRedirectServer:
    """Local HTTP server simulating HF `/resolve/<rev>/<file>` -> 302 redirect -> CDN 206 Partial Content."""

    def __init__(self, root_dir: pathlib.Path) -> None:
        self.root_dir = root_dir
        self.auth_seen_on_cdn: list[str] = []
        self.redirect_count = 0
        self.range_requests = 0
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/hub/"):
                    parent.redirect_count += 1
                    rel = self.path[len("/hub/") :]
                    host, port = parent.server.server_address
                    # Redirect to a different origin alias (localhost vs 127.0.0.1) to test Bearer strip
                    cdn_host = "localhost" if host == "127.0.0.1" else "127.0.0.1"
                    self.send_response(302)
                    self.send_header("Location", f"http://{cdn_host}:{port}/cdn/{rel}")
                    self.end_headers()
                    return
                if self.path.startswith("/cdn/"):
                    if self.headers.get("Authorization"):
                        parent.auth_seen_on_cdn.append(str(self.headers.get("Authorization")))
                    rel = self.path[len("/cdn/") :]
                    fp = parent.root_dir / rel
                    if not fp.is_file():
                        self.send_error(404)
                        return
                    data = fp.read_bytes()
                    rng = self.headers.get("Range", "")
                    if rng.startswith("bytes="):
                        parent.range_requests += 1
                        s_str, e_str = rng[len("bytes=") :].split("-", 1)
                        s = int(s_str)
                        e = int(e_str) if e_str else len(data) - 1
                        chunk = data[s : e + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {s}-{e}/{len(data)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404)

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        self.server = Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _RangeRedirectServer:
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])


class TestDiscoverAndPublish(unittest.TestCase):
    def test_discover_groups_by_author_zero_hardcoded_usernames(self) -> None:
        class FakeApi:
            def list_models(self, **kwargs: Any) -> list[Any]:
                return [
                    SimpleNamespace(
                        id="alice/ModelX-UTQ-Index",
                        tags=["utq", "utq_index", "base_model:org/ModelX", "utq_compat_id:abc123"],
                        downloads=5000,
                        likes=42,
                        sha="1" * 40,
                    ),
                    SimpleNamespace(
                        id="alice/ModelX-UTQ-1.5bpw",
                        tags=["utq", "base_model:org/ModelX", "utq_bpw:1.5"],
                        downloads=1200,
                        likes=10,
                        sha="2" * 40,
                    ),
                    SimpleNamespace(
                        id="bob/ModelX-UTQ-Index",
                        tags=["utq", "utq_index", "base_model:org/ModelX", "utq_compat_id:def456"],
                        downloads=250,
                        likes=5,
                        sha="3" * 40,
                    ),
                ]

        res = search_utq_models("org/ModelX", _api=FakeApi())
        self.assertTrue(res["ok"])
        self.assertEqual(res["total_repos"], 3)
        self.assertEqual([a["author"] for a in res["authors"]], ["alice", "bob"])
        self.assertEqual(len(res["authors"][0]["indexes"]), 1)
        self.assertEqual(len(res["authors"][0]["sources"]), 1)
        txt = format_search_table(res)
        self.assertIn("alice/ModelX-UTQ-Index", txt)
        self.assertIn("bob/ModelX-UTQ-Index", txt)

    def test_publish_whole_layer_uses_zero_upload_commit_copy_and_private_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _write_donor(d15, rate_x2=3, cb_id=0, n_layers=2, e_dim=4)
            _write_donor(d20, rate_x2=4, cb_id=0, n_layers=2, e_dim=4)
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/ModelX")
            compat_fp = bank["compat_fingerprint"]
            sz0 = (d15 / "model-utq-L000.safetensors").stat().st_size
            sz1 = (d20 / "model-utq-L001.safetensors").stat().st_size

            captured: dict[str, Any] = {}

            class RepositoryNotFoundError(Exception):
                response = SimpleNamespace(status_code=404)

            class FakeApi:
                def __init__(self) -> None:
                    self.created = False

                def repo_info(self, **kwargs: Any) -> Any:
                    if kwargs.get("repo_id") == "alice/ModelX-UTQ-1.75bpw":
                        if not self.created:
                            raise RepositoryNotFoundError("not yet created")
                        return SimpleNamespace(private=True, sha="1" * 40)
                    return SimpleNamespace(private=True, siblings=None)

                def list_repo_files(self, **_kw: Any) -> list[str]:
                    return []

                def create_repo(self, **kwargs: Any) -> None:
                    self.created = True
                    captured["create_repo"] = kwargs

                def create_commit(self, **kwargs: Any) -> None:
                    captured["create_commit"] = kwargs

            recipe = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/ModelX",
                "base_manifest_sha256": "d" * 64,
                "compat_fingerprint": compat_fp,
                "avg_quant_bpw": 1.75,
                "sources": {
                    "r3_cb0": {
                        "source_kind": "hf",
                        "author": "alice",
                        "repo_id": "alice/d15",
                        "revision": "1" * 40,
                        "bpw_x2": 3,
                        "codebook_id": 0,
                        "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": sz0}},
                    },
                    "r4_cb0": {
                        "source_kind": "hf",
                        "author": "alice",
                        "repo_id": "alice/d20",
                        "revision": "2" * 40,
                        "bpw_x2": 4,
                        "codebook_id": 0,
                        "shards": {"1": {"filename": "model-utq-L001.safetensors", "size_bytes": sz1}},
                    },
                },
                "layers": {
                    "0": {"mode": "whole_layer", "source": "r3_cb0"},
                    "1": {"mode": "whole_layer", "source": "r4_cb0"},
                },
            }
            import types
            from unittest.mock import patch

            class _FakeOpAdd:
                def __init__(self, **kw: Any) -> None:
                    self.__dict__.update(kw)

            class _FakeOpCopy:
                def __init__(self, **kw: Any) -> None:
                    self.__dict__.update(kw)

            fake_hub = types.SimpleNamespace(CommitOperationAdd=_FakeOpAdd, CommitOperationCopy=_FakeOpCopy)
            with _RangeRedirectServer(root) as srv:
                def resolve_url(repo_id: str, rev: str, fn: str) -> str:
                    sub = repo_id.split("/", 1)[1]
                    return f"http://127.0.0.1:{srv.port}/hub/{sub}/{fn}"

                with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                    res = publish_recipe_to_hf(
                        recipe,
                        "alice/ModelX-UTQ-1.75bpw",
                        _api=FakeApi(),
                        url_resolver=resolve_url,
                    )
            self.assertTrue(res["ok"])
            self.assertTrue(res["private"])
            self.assertTrue(captured["create_repo"]["private"])
            self.assertEqual(res["mode"], "server_side_copy_zero_upload")
            self.assertEqual(res["copied_shards"], 2)
            ops = captured["create_commit"]["operations"]
            self.assertEqual(len(ops), 6)
            by_name = {op.path_in_repo: op for op in ops if isinstance(op, _FakeOpAdd)}
            self.assertIn("README.md", by_name)
            card_md = by_name["README.md"].path_or_fileobj.decode("utf-8")
            self.assertIn("utq_source", card_md)
            self.assertIn("utq_bpw:", card_md)
            self.assertIn(f"utq_compat_id:{compat_fp}", card_md)
            rec_up = json.loads(by_name["utq_recipe.json"].path_or_fileobj.decode("utf-8"))
            cfg_up = json.loads(by_name["utq_config.json"].path_or_fileobj.decode("utf-8"))
            self.assertEqual(cfg_up["recipe_sha256"], rec_up["recipe_sha256"])
            self.assertEqual(len(cfg_up["tensors"]), 6)


class TestPlanAssembleAndRemixEndToEnd(unittest.TestCase):
    def test_domain_blend_parser(self) -> None:
        self.assertEqual(parse_domain_blend("general"), {"general": 1.0})
        b = parse_domain_blend("0.6:tool_calling,0.4:code")
        self.assertAlmostEqual(b["tool_calling"], 0.6)
        self.assertAlmostEqual(b["code"], 0.4)
        with self.assertRaises(ValueError):
            parse_domain_blend("-1:code")

    def test_http_range_per_expert_plan_assemble_resume_and_cli_remix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _write_donor(d15, rate_x2=3, cb_id=0, n_layers=2, e_dim=4)
            _write_donor(d20, rate_x2=4, cb_id=0, n_layers=2, e_dim=4)
            compute_source_stats(d15, base_model="org/TestMoE")
            compute_source_stats(d20, base_model="org/TestMoE")

            bank_p = root / "utq_index.json"
            dom_profiles = {
                "tool_calling": {
                    "layers": {
                        "0": {
                            "num_experts": 4,
                            "routing_weight_sq_share_f16_b64": encode_f16_b64([0.7, 0.1, 0.1, 0.1]),
                            "expert_hits_u32_b64": encode_u32_b64([70, 10, 10, 10]),
                        },
                        "1": {
                            "num_experts": 4,
                            "routing_weight_sq_share_f16_b64": encode_f16_b64([0.1, 0.1, 0.1, 0.7]),
                            "expert_hits_u32_b64": encode_u32_b64([10, 10, 10, 70]),
                        },
                    }
                }
            }
            bank = build_utq_index(
                [d15, d20],
                out_path=bank_p,
                base_model="org/TestMoE",
                domain_profiles=dom_profiles,
            )

            # Pick budget midway between actual uniform 1.5b shards and uniform 2.0b shards (including fixed overhead)
            base_bytes = sum(int(s["size_bytes"]) for s in bank["sources"][0]["shards"].values())
            mid_gib = (base_bytes + 48 + 10 * 256) / float(1 << 30)
            recipe = plan_source_mix(
                bank,
                target_gib=mid_gib,
                granularity="expert",
                domain="tool_calling",
                min_rate_x2=3,
            )
            self.assertEqual(recipe["granularity"], "expert")
            self.assertTrue(any(ls["mode"] == "per_expert" for ls in recipe["layers"].values()))
            self.assertLessEqual(recipe["estimated_moe_gib"], mid_gib + 1e-4)

            # Convert donor entries to simulated HF URLs served by our local HTTP Range + 302 redirect server
            hf_recipe = json.loads(json.dumps(recipe))
            hf_recipe.pop("recipe_sha256", None)
            hf_recipe["sources"]["r3_cb0"] = {
                **hf_recipe["sources"]["r3_cb0"],
                "source_kind": "hf",
                "author": "tester",
                "repo_id": "tester/d15",
                "revision": "1" * 40,
            }
            hf_recipe["sources"]["r4_cb0"] = {
                **hf_recipe["sources"]["r4_cb0"],
                "source_kind": "hf",
                "author": "tester",
                "repo_id": "tester/d20",
                "revision": "2" * 40,
            }
            hf_recipe["sources"]["r3_cb0"].pop("local_dir", None)
            hf_recipe["sources"]["r4_cb0"].pop("local_dir", None)

            with _RangeRedirectServer(root) as srv:
                def resolve_url(repo_id: str, rev: str, fn: str) -> str:
                    sub = repo_id.split("/", 1)[1]
                    return f"http://127.0.0.1:{srv.port}/hub/{sub}/{fn}"

                out_http = root / "assembled_http"
                res1 = mix_from_recipe(
                    hf_recipe,
                    out_http,
                    hf_token="secret_test_token",
                    url_resolver=resolve_url,
                )
                self.assertTrue(res1["ok"])
                self.assertEqual(res1["mixed_layers"], 2)
                self.assertGreater(srv.range_requests, 0)
                # Security check: Bearer token MUST NOT be forwarded across 302 CDN redirects!
                self.assertEqual(srv.auth_seen_on_cdn, [])
                # Verify assembled checkpoint passes strict UTQ dir verification (min_reader_version=1 + per_expert_bpw)!
                vdir = verify_utq_dir(out_http, strict_utq=True, strict_align=True)
                self.assertTrue(vdir["ok"])
                self.assertEqual(vdir["min_reader_version"], 1)

                # Resumability check: second run skips all already-verified shards with 0 fetches!
                res2 = mix_from_recipe(hf_recipe, out_http, url_resolver=resolve_url)
                self.assertEqual(res2["mixed_layers"], 0)
                self.assertEqual(res2["skipped_verified"], 2)
                self.assertEqual(res2["bytes_fetched"], 0)

            # Test CLI `utq mix` (1-shot mode) end-to-end on local UTQ Index!
            out_cli = root / "mixed_cli"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "mix",
                    "--index", str(bank_p),
                    "--target-gib", str(mid_gib),
                    "--granularity", "expert",
                    "--domain", "tool_calling",
                    "--min-bpw", "1.5",
                    "--output", str(out_cli),
                    "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["mix"]["ok"])
            self.assertEqual(verify_utq_dir(out_cli, strict_utq=True)["min_reader_version"], 1)

            # Test CLI `utq mix --recipe` (2-step mode) end-to-end!
            rec_path = root / "saved_recipe.json"
            rec_path.write_text(json.dumps(payload["plan"], indent=2), encoding="utf-8")
            out_cli2 = root / "mixed_cli_recipe"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main([
                    "mix",
                    "--recipe", str(rec_path),
                    "-o", str(out_cli2),
                ])
            self.assertEqual(rc2, 0)
            payload2 = json.loads(buf2.getvalue())
            self.assertTrue(payload2["ok"])
            self.assertEqual(verify_utq_dir(out_cli2, strict_utq=True)["min_reader_version"], 1)

    def test_zero_bank_analytic_fallback_and_cross_author_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _write_donor(d15, rate_x2=3, cb_id=0, n_layers=2, e_dim=4)
            _write_donor(d20, rate_x2=4, cb_id=0, n_layers=2, e_dim=4)
            # No utq_stats.json backfilled -> zero-bank analytic fallback!
            bank = build_utq_index([d15, d20], out_path=root / "nostats_bank.json", base_model="org/Test")
            mid_gib = (d15 / "model-utq-L000.safetensors").stat().st_size * 2.5 / float(1 << 30)
            rec = plan_source_mix(bank, target_gib=mid_gib, granularity="projection")
            self.assertEqual(rec["metric_source"], "analytic_fallback")
            # granularity='expert' without stats must fail closed cleanly!
            with self.assertRaisesRegex(ValueError, "utq_stats.json"):
                plan_source_mix(bank, target_gib=mid_gib, granularity="expert")

            # Mutating an index without updating index_sha256 must fail closed inside validate_index_doc!
            bank_multi = json.loads(json.dumps(bank))
            bank_multi["sources"][0]["author"] = "alice"
            bank_multi["sources"][1]["author"] = "bob"
            with self.assertRaisesRegex(ValueError, "index_sha256 mismatch"):
                plan_source_mix(bank_multi, target_gib=mid_gib, granularity="layer")
            bank_multi.pop("index_sha256", None)
            from utq.pack import canonical_json_sha256
            bank_multi["index_sha256"] = canonical_json_sha256(bank_multi)
            # Cross-author fail closed unless allow_cross_author=True
            with self.assertRaisesRegex(ValueError, "multiple source authors"):
                plan_source_mix(bank_multi, target_gib=mid_gib, granularity="layer")
            rec_ok = plan_source_mix(bank_multi, target_gib=mid_gib, granularity="layer", allow_cross_author=True)
            self.assertEqual(rec_ok["granularity"], "layer")


class TestSecurityAndHardeningRegressions(unittest.TestCase):
    def test_rejects_path_traversal_and_remote_local_donors(self) -> None:
        from utq.pack import validate_recipe_doc

        bad_rec = {
            "schema_version": "utq.recipe.v1",
            "base_model": "org/M",
            "compat_fingerprint": "a" * 64,
            "sources": {
                "r3_cb0": {
                    "source_kind": "hf",
                    "author": "alice",
                    "repo_id": "alice/M-1.5b",
                    "revision": "1" * 40,
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "shards": {"0": {"filename": "../escape.safetensors", "size_bytes": 16384}},
                }
            },
            "layers": {"0": {"mode": "whole_layer", "source": "r3_cb0"}},
        }
        with self.assertRaisesRegex(ValueError, "unsafe shard filename"):
            validate_recipe_doc(bad_rec)

        bad_rec["sources"]["r3_cb0"]["shards"]["0"]["filename"] = "/tmp/pwn.safetensors"
        with self.assertRaisesRegex(ValueError, "unsafe shard filename"):
            validate_recipe_doc(bad_rec)

        local_rec = {
            "schema_version": "utq.recipe.v1",
            "base_model": "org/M",
            "compat_fingerprint": "a" * 64,
            "sources": {
                "r3_cb0": {
                    "source_kind": "local",
                    "author": "local",
                    "local_dir": "/tmp/d",
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384}},
                }
            },
            "layers": {"0": {"mode": "whole_layer", "source": "r3_cb0"}},
        }
        with self.assertRaisesRegex(ValueError, "forbidden in remote"):
            validate_recipe_doc(local_rec, allow_local=False)

    def test_resume_re_assembles_when_recipe_changes_and_card_supports_v2(self) -> None:
        from utq.card.summary import summarize_utq_dir

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            _write_donor(d15, rate_x2=3, cb_id=0, n_layers=1, e_dim=4)
            _write_donor(d20, rate_x2=4, cb_id=0, n_layers=1, e_dim=4)
            compute_source_stats(d15, base_model="org/TestM")
            compute_source_stats(d20, base_model="org/TestM")
            bank = build_utq_index([d15, d20], out_path=root / "b.json", base_model="org/TestM")

            sz15 = (d15 / "model-utq-L000.safetensors").stat().st_size
            sz20 = (d20 / "model-utq-L000.safetensors").stat().st_size
            rec15 = plan_source_mix(bank, target_gib=(sz15 + 64) / float(1 << 30), granularity="layer")
            rec20 = plan_source_mix(bank, target_gib=(sz20 + 64) / float(1 << 30), granularity="layer")
            out = root / "out"
            mix_from_recipe(rec15, out)
            # Switching from 1.5b -> 2.0b recipe MUST NOT skip the 1.5b shard!
            res2 = mix_from_recipe(rec20, out)
            self.assertEqual(res2["mixed_layers"], 1)
            self.assertEqual(res2["skipped_verified"], 0)
            self.assertEqual((out / "model-utq-L000.safetensors").stat().st_size, sz20)

            # Per-expert assembly + card summary check (v2 per_expert entries must not KeyError!)
            rec_pe = plan_source_mix(bank, target_gib=(sz15 + 24 + 5 * 256) / float(1 << 30), granularity="expert")
            out_pe = root / "out_pe"
            mix_from_recipe(rec_pe, out_pe)
            summ = summarize_utq_dir(out_pe)
            self.assertGreater(summ["avg_quant_bpw"], 1.5)

    def test_publish_rejects_public_repo_when_private_and_strips_local_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            _write_donor(d15, rate_x2=3, cb_id=0, n_layers=1, e_dim=4)
            bank = build_utq_index([d15], out_path=root / "b.json", base_model="org/TestM")
            sz15 = (d15 / "model-utq-L000.safetensors").stat().st_size
            rec = plan_source_mix(bank, target_gib=(sz15 + 64) / float(1 << 30), granularity="layer")

            class _PublicApi:
                def repo_info(self, **_kw: Any) -> Any:
                    return SimpleNamespace(private=False)

                def create_repo(self, **_kw: Any) -> None:
                    raise AssertionError("must not create/upload to public repo")

            with self.assertRaisesRegex(ValueError, "existing PUBLIC repo"):
                publish_recipe_to_hf(rec, "alice/PublicRepo", private=True, _api=_PublicApi())

            uploads: dict[str, bytes] = {}

            class _PrivateApi:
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

            publish_recipe_to_hf(rec, "alice/PrivRepo", private=True, _api=_PrivateApi())
            self.assertIn("utq_config.json", uploads)
            self.assertIn("model.safetensors.index.json", uploads)
            self.assertIn("utq_recipe.json", uploads)
            self.assertNotIn(str(d15), uploads["utq_recipe.json"].decode("utf-8"))

    def test_knapsack_equal_cost_rungs_do_not_stall_higher_rates(self) -> None:
        from utq.allocate.mix_planner import _greedy_upgrade_knapsack

        # Tier 0: 100B loss=10, Tier 1: 200B loss=5, Tier 2: 200B (equal bytes!) loss=4, Tier 3: 300B loss=1
        units = [{"bytes": [100, 200, 200, 300], "loss": [10.0, 5.0, 4.0, 1.0]}]
        chosen, used = _greedy_upgrade_knapsack(units, budget_bytes=500)
        self.assertEqual(chosen, [3])
        self.assertEqual(used, 300)


if __name__ == "__main__":
    unittest.main()
