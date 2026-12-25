# SPDX-License-Identifier: Apache-2.0
"""Offline tests for `--local-checkpoint` delta reuse (shrink, expand, re-mix, hardlink, byte-exactness)."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
UTQ_TESTS = str(UTQ_ROOT / "tests")
for _p in (UTQ_PY, UTQ_TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _local_ckpt_fixture import (  # noqa: E402
    ROLES,
    RangeTestServer,
    build_synthetic_ecosystem,
)
from utq._core.paths import read_safetensors_header  # noqa: E402
from utq.index import mix_from_recipe, plan_exact_per_expert_mix  # noqa: E402
from utq.index._local_reuse import load_expert_hash_sidecar  # noqa: E402
from utq.pack import UTQ_FEATURE_PER_EXPERT, encode_u8_b64, verify_utq_dir  # noqa: E402


def _read_tensor_map(shard_path: pathlib.Path) -> dict[str, bytes]:
    hdr, dstart, _ = read_safetensors_header(shard_path)
    out: dict[str, bytes] = {}
    with shard_path.open("rb") as f:
        for k, v in sorted(hdr.items()):
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            o0, o1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            f.seek(dstart + o0)
            out[k] = f.read(o1 - o0)
    return out


class TestLocalCheckpointReuse(unittest.TestCase):
    def test_k2_to_k2_shrink_with_sidecar_byte_identical_and_strict_delta_http(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_loc_k2k2_") as td:
            root = pathlib.Path(td)
            # Local K=2 checkpoint: L0 mixes (6,0) and (8,2), L1 mixes (6,0) and (8,2)
            local_pairs = {
                0: {r: [(8, 2), (8, 2), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(
                root, n_layers=2, n_experts=4, local_pairs=local_pairs,
                with_dense=True, source_kind="hf",
            )
            # Target K=2 shrink: L0 keeps e0=(8,2),e2=(6,0),e3=(6,0) and shrinks e1 -> (6,0);
            # L1 stays identical to local -> 0 HTTP requests for L1!
            recipe = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/SyntheticMoE",
                "base_manifest_sha256": eco["ov_base_sha"],
                "compat_fingerprint": eco["compat_fp"],
                "expert_hashes_sha256": eco["sidecar_sha"],
                "author": "tester",
                "granularity": "expert",
                "sources": {s["key"]: s for s in eco["index_doc"]["sources"]},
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
                    "1": {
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
                },
            }
            out_delta = root / "out_delta"
            out_clean = root / "out_clean"
            with RangeTestServer(eco["src_dirs"]) as srv:
                res = mix_from_recipe(
                    recipe, out_delta,
                    local_checkpoint_dir=eco["local_dir"],
                    expert_hashes_path=eco["sidecar_path"],
                    url_resolver=srv.url_resolver,
                    _api=srv.make_mock_api(),
                )
                delta_http_bytes = srv.total_bytes
                delta_paths = [p for p, _, _ in srv.requests]

            self.assertEqual(res["packaging_mode"], "complete")
            # 2 layers * 3 roles * 4 experts = 24 total; only L0 e1 (3 roles) changed!
            self.assertEqual(res["reused_experts"], 21)
            self.assertEqual(res["changed_experts"], 3)
            self.assertEqual(res["unproven_experts"], 0)
            # Layer 1 had 0 changed experts -> ZERO HTTP requests to L001!
            self.assertFalse(any("L001" in p for p in delta_paths))
            # Only r6_cb0 was needed for L0 e1 -> r8_cb2 was never fetched!
            self.assertFalse(any("r8_cb2" in p for p in delta_paths))
            self.assertGreater(delta_http_bytes, 0)

            # Assemble cleanly via dense_carrier without local expert reuse and compare EVERY weight tensor!
            with RangeTestServer(eco["src_dirs"]) as srv_clean:
                mix_from_recipe(
                    recipe, out_clean,
                    dense_carrier_dir=eco["local_dir"],
                    finalize=False,
                    url_resolver=srv_clean.url_resolver,
                    _api=srv_clean.make_mock_api(),
                )
                clean_http_bytes = srv_clean.total_bytes

            self.assertLess(delta_http_bytes, clean_http_bytes)
            for lid in (0, 1):
                fn = f"model-utq-L{lid:03d}.safetensors"
                self.assertEqual(_read_tensor_map(out_delta / fn), _read_tensor_map(out_clean / fn))
            verify_utq_dir(out_delta, strict_align=True, verify_hashes=True)

    def test_k2_to_k1_uniform_shrink_drops_per_expert_feature(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_loc_k2k1_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(8, 2), (8, 2), (6, 0), (6, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=True)
            # Confirm input has per_expert_bpw
            in_cfg = json.loads((eco["local_dir"] / "utq_config.json").read_text())
            self.assertIn(UTQ_FEATURE_PER_EXPERT, in_cfg["required_features"])

            recipe = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/SyntheticMoE",
                "base_manifest_sha256": eco["ov_base_sha"],
                "compat_fingerprint": eco["compat_fp"],
                "expert_hashes_sha256": eco["sidecar_sha"],
                "author": "tester",
                "granularity": "layer",
                "sources": {s["key"]: s for s in eco["index_doc"]["sources"]},
                "layers": {
                    "0": {"mode": "whole_layer", "source": "r6_cb0"},
                    "1": {"mode": "whole_layer", "source": "r6_cb0"},
                },
            }
            out_dir = root / "out_uniform"
            res = mix_from_recipe(
                recipe, out_dir,
                local_checkpoint_dir=eco["local_dir"],
                expert_hashes_path=eco["sidecar_path"],
            )
            self.assertEqual(res["packaging_mode"], "complete")
            self.assertEqual(res["reused_experts"], 15)  # L0: 3*3=9, L1: 2*3=6
            self.assertEqual(res["changed_experts"], 9)
            self.assertNotIn(UTQ_FEATURE_PER_EXPERT, res["required_features"])
            out_cfg = json.loads((out_dir / "utq_config.json").read_text())
            m_cfg = json.loads((out_dir / "config.json").read_text())
            self.assertNotIn(UTQ_FEATURE_PER_EXPERT, out_cfg["required_features"])
            self.assertNotIn(UTQ_FEATURE_PER_EXPERT, m_cfg["quantization_config"].get("required_features", []))
            for lid in (0, 1):
                hdr, _, _ = read_safetensors_header(out_dir / f"model-utq-L{lid:03d}.safetensors")
                self.assertFalse(any(k.endswith(".trellis_flat") for k in hdr if k != "__metadata__"))
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

    def test_k1_to_k2_expand_uniform_zero_sidecar_and_whole_layer_hardlink(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_loc_k1k2_") as td:
            root = pathlib.Path(td)
            # Uniform local checkpoint (no colocated dense) matches src_r4_cb0 shard SHA exactly!
            eco = build_synthetic_ecosystem(root, with_dense=False, source_kind="hf")
            # L0 stays whole_layer r4_cb0 (zero-HTTP hardlink!), L1 expands e0,e1 -> r8_cb2 (keeps e2,e3 from local!)
            recipe = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/SyntheticMoE",
                "base_manifest_sha256": eco["ov_base_sha"],
                "compat_fingerprint": eco["compat_fp"],
                "expert_hashes_sha256": eco["sidecar_sha"],
                "author": "tester",
                "granularity": "expert",
                "sources": {s["key"]: s for s in eco["index_doc"]["sources"]},
                "layers": {
                    "0": {"mode": "whole_layer", "source": "r4_cb0"},
                    "1": {
                        "mode": "per_expert",
                        "num_experts": 4,
                        "projections": {
                            r: {
                                "expert_bpw_x2_b64": encode_u8_b64([8, 8, 4, 4]),
                                "expert_codebook_id_b64": encode_u8_b64([2, 2, 0, 0]),
                            }
                            for r in ROLES
                        },
                    },
                },
            }
            out_dir = root / "out_expand"
            with RangeTestServer(eco["src_dirs"]) as srv:
                res = mix_from_recipe(
                    recipe, out_dir,
                    local_checkpoint_dir=eco["local_dir"],
                    # ZERO sidecar! Uniform SHA proof handles both L0 hardlink & L1 matching experts!
                    url_resolver=srv.url_resolver,
                    _api=srv.make_mock_api(),
                )
                req_paths = [p for p, _, _ in srv.requests]

            self.assertEqual(res["whole_layer_hardlinks"], 1)
            self.assertEqual(res["reused_experts"], 18)  # L0: 12, L1: 6
            self.assertEqual(res["changed_experts"], 6)
            self.assertEqual(res["unproven_experts"], 0)
            self.assertFalse(any("L000" in p for p in req_paths))
            self.assertTrue(
                os.path.samefile(
                    eco["local_dir"] / "model-utq-L000.safetensors",
                    out_dir / "model-utq-L000.safetensors",
                )
            )
            self.assertIn(UTQ_FEATURE_PER_EXPERT, res["required_features"])
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

    def test_equal_bpw_different_codebook_not_reused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_loc_cb_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 1), (8, 1), (8, 1), (8, 1)] for r in ROLES},
                1: {r: [(8, 1), (8, 1), (8, 1), (8, 1)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=False)
            # Same bpw_x2=8, but target codebook_id=2 on e0,e1!
            recipe = {
                "schema_version": "utq.recipe.v1",
                "base_model": "org/SyntheticMoE",
                "base_manifest_sha256": eco["ov_base_sha"],
                "compat_fingerprint": eco["compat_fp"],
                "expert_hashes_sha256": eco["sidecar_sha"],
                "author": "tester",
                "granularity": "expert",
                "sources": {s["key"]: s for s in eco["index_doc"]["sources"]},
                "layers": {
                    "0": {
                        "mode": "per_expert",
                        "num_experts": 4,
                        "projections": {
                            r: {
                                "expert_bpw_x2_b64": encode_u8_b64([8, 8, 8, 8]),
                                "expert_codebook_id_b64": encode_u8_b64([2, 2, 1, 1]),
                            }
                            for r in ROLES
                        },
                    },
                    "1": {"mode": "whole_layer", "source": "r8_cb1"},
                },
            }
            out_dir = root / "out_cb"
            res = mix_from_recipe(
                recipe, out_dir,
                local_checkpoint_dir=eco["local_dir"],
                expert_hashes_path=eco["sidecar_path"],
            )
            self.assertEqual(res["reused_experts"], 18)  # L0 e2,e3 (6) + L1 all (12)
            self.assertEqual(res["changed_experts"], 6)  # L0 e0,e1 switched cb 1 -> 2
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

    def test_domain_remix_and_build_reuse_hashes_tool_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_loc_dom_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=True)
            sidecar_cli = root / "cli_hashes.bin"
            cmd = [
                sys.executable,
                str(UTQ_ROOT / "tools" / "build_reuse_hashes.py"),
                "--source", str(eco["src_dirs"]["r4_cb0"]),
                "--source", str(eco["src_dirs"]["r6_cb0"]),
                "--source", str(eco["src_dirs"]["r8_cb2"]),
                "-o", str(sidecar_cli),
                "--json",
            ]
            env = {**os.environ, "PYTHONPATH": UTQ_PY}
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
            info = json.loads(proc.stdout)
            self.assertTrue(info["ok"])
            tbl = load_expert_hash_sidecar(sidecar_cli, expected_sha256=info["sha256"])
            self.assertEqual(len(tbl), info["records"])
            idx_cli = json.loads(json.dumps(eco["index_doc"]))
            idx_cli["expert_hashes_sha256"] = info["sha256"]

            # Plan code domain vs math domain from same local checkpoint.
            sz_l0 = (eco["local_dir"] / "model-utq-L000.safetensors").stat().st_size
            target_b = 2 * sz_l0 + 24 * 2048  # room to upgrade ~half of experts
            rec_code = plan_exact_per_expert_mix(
                idx_cli, target_bytes=target_b, domain="code",
                local_checkpoint_dir=eco["local_dir"],
            )
            rec_math = plan_exact_per_expert_mix(
                idx_cli, target_bytes=target_b, domain="math",
                local_checkpoint_dir=eco["local_dir"],
            )
            self.assertNotEqual(rec_code["layers"], rec_math["layers"])
            out_math = root / "out_math"
            res = mix_from_recipe(
                rec_math, out_math,
                local_checkpoint_dir=eco["local_dir"],
                expert_hashes_path=sidecar_cli,
            )
            self.assertEqual(res["packaging_mode"], "complete")
            self.assertGreater(res["reused_experts"], 0)
            verify_utq_dir(out_math, strict_align=True, verify_hashes=True)


if __name__ == "__main__":
    unittest.main()
