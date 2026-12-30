# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.stats.v1`, `utq.index.v1`, `utq.recipe.v1`, `utq.router_profile.v1`, and `utq.bank`."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.index import (  # noqa: E402
    compute_source_stats,
    build_utq_index,
    collect_router_stats_from_tensors,
    verify_utq_index,
)
from utq.pack import (  # noqa: E402
    UTQ_RECIPE_SCHEMA,
    TensorWriteSpec,
    decode_f16_b64,
    decode_u8_b64,
    decode_u32_b64,
    encode_f16_b64,
    encode_u8_b64,
    encode_u32_b64,
    validate_index_doc,
    validate_recipe_doc,
    write_aligned_safetensors_streaming,
)


def _write_uniform_moe_donor(
    donor_dir: pathlib.Path,
    *,
    rate_x2: int,
    cb_id: int,
    wfp: str = "a" * 64,
    n_layers: int = 2,
    e_dim: int = 4,
    srow_scale: float = 1.0,
) -> None:
    donor_dir.mkdir(parents=True, exist_ok=True)
    # N=32 (1 rt), K=128 (16 cb)
    nw = 4 * rate_x2
    tw_raw = struct.pack(f"<{e_dim * 1 * 16 * nw}I", *([(i * 17 + rate_x2) & 0xFFFFFFFF for i in range(e_dim * 16 * nw)]))
    sr_vals = [srow_scale * (1.0 + 0.25 * (i // 32)) for i in range(e_dim * 32)]
    sr_raw = struct.pack(f"<{e_dim * 32}f", *sr_vals)
    su_raw = struct.pack("<4I", 0x12345678, 0x9ABCDEF0, 0x0F0F0F0F, 0xF0F0F0F0)

    for li in range(n_layers):
        pfx = f"model.layers.{li}.mlp.experts"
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
            "model_fingerprint": wfp,
            "weight_content_fp": f"{li:02x}" + wfp[2:],
            "seed": "0x55545131",
            "layer_idx": str(li),
            "signs_alias_json": json.dumps({f"{pfx}.up_proj": f"{pfx}.gate_proj.signs"}),
        }
        write_aligned_safetensors_streaming(donor_dir / f"model-utq-L{li:03d}.safetensors", specs, metadata=meta)


class TestBankSchemasAndCodecs(unittest.TestCase):
    def test_compact_binary_codecs_roundtrip(self) -> None:
        f_in = [0.0, 0.25, 1.5, 12.25]
        self.assertEqual(decode_f16_b64(encode_f16_b64(f_in), expected_len=4), f_in)
        u32_in = [0, 1, 42, 100000]
        self.assertEqual(decode_u32_b64(encode_u32_b64(u32_in), expected_len=4), u32_in)
        u8_in = [3, 4, 8, 12]
        self.assertEqual(decode_u8_b64(encode_u8_b64(u8_in), expected_len=4), u8_in)

        with self.assertRaises(ValueError):
            encode_f16_b64([float("nan")])
        with self.assertRaises(ValueError):
            decode_u8_b64(encode_u8_b64([3, 4]), expected_len=3)

    def test_bank_schema_rejects_floating_hf_revision(self) -> None:
        bad = {
            "schema_version": "utq.index.v1",
            "base_model": "org/model",
            "compat_fingerprint": "a" * 64,
            "sources": [
                {
                    "source_kind": "hf",
                    "repo_id": "owner/model-utq-1.5bpw",
                    "revision": "main",  # floating branch must fail closed!
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384}},
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "40-char commit SHA"):
            validate_index_doc(bad)

    def test_recipe_schema_validates_per_expert_and_rejects_bad_pair(self) -> None:
        recipe = {
            "schema_version": UTQ_RECIPE_SCHEMA,
            "base_model": "org/model",
            "compat_fingerprint": "b" * 64,
            "sources": {
                "r3_cb0": {
                    "source_kind": "hf",
                    "author": "owner",
                    "repo_id": "owner/m-1.5",
                    "revision": "1" * 40,
                    "bpw_x2": 3,
                    "codebook_id": 0,
                    "shards": {
                        "0": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384},
                        "1": {"filename": "model-utq-L001.safetensors", "size_bytes": 16384},
                    },
                },
                "r4_cb0": {
                    "source_kind": "hf",
                    "author": "owner",
                    "repo_id": "owner/m-2.0",
                    "revision": "2" * 40,
                    "bpw_x2": 4,
                    "codebook_id": 0,
                    "shards": {
                        "0": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384},
                        "1": {"filename": "model-utq-L001.safetensors", "size_bytes": 16384},
                    },
                },
            },
            "layers": {
                "0": {"mode": "whole_layer", "source": "r4_cb0"},
                "1": {
                    "mode": "per_expert",
                    "num_experts": 4,
                    "projections": {
                        "gate_proj": "r3_cb0",
                        "up_proj": "r3_cb0",
                        "down_proj": {
                            "expert_bpw_x2_b64": encode_u8_b64([3, 4, 3, 4]),
                            "expert_codebook_id_b64": encode_u8_b64([0, 0, 0, 0]),
                        },
                    },
                },
            },
        }
        validate_recipe_doc(recipe)

        bad = json.loads(json.dumps(recipe))
        bad["layers"]["1"]["projections"]["down_proj"]["expert_codebook_id_b64"] = encode_u8_b64([0, 1, 0, 0])
        with self.assertRaisesRegex(ValueError, "invalid"):
            validate_recipe_doc(bad)


class TestBankBuildBackfillAndTrace(unittest.TestCase):
    def test_analytic_error_halves_per_half_bit(self) -> None:
        errors = []
        with tempfile.TemporaryDirectory() as td:
            for rx2 in (4, 5, 6):
                donor = pathlib.Path(td) / str(rx2)
                _write_uniform_moe_donor(donor, rate_x2=rx2, cb_id=0, n_layers=1)
                stats = compute_source_stats(donor, base_model="org/test-moe")
                proj = stats["layers"]["0"]["projections"]["gate_proj"]
                errors.append(decode_f16_b64(proj["h_err_f16_b64"], expected_len=4))
        for first, second, third in zip(*errors):
            self.assertGreater(first, 0.0)
            self.assertEqual(second, 0.5 * first)
            self.assertEqual(third, 0.25 * first)

    def test_backfill_build_and_verify_local_donors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "donor_1p5"
            d20 = root / "donor_2p0"
            _write_uniform_moe_donor(d15, rate_x2=3, cb_id=0, srow_scale=1.0)
            _write_uniform_moe_donor(d20, rate_x2=4, cb_id=0, srow_scale=1.0)

            # Scale-energy proxy backfill (works offline with zero torch required)
            st15 = compute_source_stats(d15, base_model="org/test-moe")
            st20 = compute_source_stats(d20, base_model="org/test-moe")
            self.assertEqual(st15["compat_fingerprint"], st20["compat_fingerprint"])
            self.assertIn("0", st15["layers"])
            self.assertIn("down_proj", st15["layers"]["0"]["projections"])

            # Optional selectable base_components (Q9)
            base_components = {
                "dense": {
                    "default_variant": "bf16",
                    "variants": {
                        "bf16": {"resident_gib": 10.45, "files": ["base_weights/"]},
                        "utq_4bpw": {"resident_gib": 4.20, "files": ["model-utq-non-moe.safetensors"]},
                    },
                },
                "per_layer_embed": {
                    "default_variant": "fp8",
                    "variants": {
                        "bf16": {"resident_gib": 4.0},
                        "fp8": {"resident_gib": 2.0},
                    },
                },
            }

            bank_p = root / "utq_index.json"
            bank = build_utq_index(
                [d15, d20],
                out_path=bank_p,
                base_model="org/test-moe",
                base_components=base_components,
            )
            self.assertEqual(len(bank["sources"]), 2)
            self.assertEqual(bank["sources"][0]["bpw_x2"], 3)
            self.assertEqual(bank["sources"][1]["bpw_x2"], 4)
            self.assertIn("source_stats", bank)

            ver = verify_utq_index(bank_p)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["num_sources"], 2)
            self.assertEqual(ver["checked_shards"], 4)

            # Tamper sha256 -> fail closed
            tampered = json.loads(bank_p.read_text(encoding="utf-8"))
            tampered["author"] = "evil"
            bank_p.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "index_sha256 mismatch"):
                verify_utq_index(bank_p)

    def test_build_bank_rejects_mismatched_compat_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "donor_1p5"
            d20 = root / "donor_2p0"
            _write_uniform_moe_donor(d15, rate_x2=3, cb_id=0, wfp="a" * 64)
            _write_uniform_moe_donor(d20, rate_x2=4, cb_id=0, wfp="b" * 64)
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                build_utq_index([d15, d20], out_path=root / "bank.json")

    def test_collect_router_stats(self) -> None:
        doc = collect_router_stats_from_tensors(
            layer_events={
                0: [([0, 2], [0.8, 0.2]), ([0, 1], [0.6, 0.4])],
                1: [([3], [1.0])],
            },
            num_experts_by_layer={0: 4, 1: 4},
            base_model="org/test-moe",
            profile_name="tool_calling",
            tokens_traced=2,
        )
        g2_l0 = decode_f16_b64(doc["layers"]["0"]["routing_weight_sq_share_f16_b64"], expected_len=4)
        hits_l0 = decode_u32_b64(doc["layers"]["0"]["expert_hits_u32_b64"], expected_len=4)
        self.assertEqual(hits_l0, [2, 1, 1, 0])
        self.assertAlmostEqual(sum(g2_l0), 1.0, places=2)
        self.assertGreater(g2_l0[0], g2_l0[1])
        self.assertGreater(g2_l0[1], g2_l0[2])
        self.assertEqual(g2_l0[3], 0.0)

    def test_custom_proj_name_stats_and_remote_geometry_validation(self) -> None:
        from utq._core.compat import extract_moe_shard_geometry, verify_remote_source_geometry_and_stats
        from utq.pack import finalize_utq_dir
        from utq.pack.index_schemas import check_source_stats_coverage

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d = root / "custom_proj_src"
            d.mkdir()
            pfx = "model.layers.0.mlp.experts.proj_down"
            tw = struct.pack("<" + "I" * (2 * 1 * 16 * 12), *([0x12345678] * (2 * 1 * 16 * 12)))
            sr = struct.pack("<" + "f" * (2 * 32), *([0.25] * (2 * 32)))
            su = struct.pack("<" + "I" * 4, 0xAAAAAAAA, 0x55555555, 0xAAAAAAAA, 0x55555555)
            write_aligned_safetensors_streaming(
                d / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{pfx}.trellis", "U32", [2, 1, 16, 12], tw),
                    TensorWriteSpec(f"{pfx}.scales", "F32", [2, 32], sr),
                    TensorWriteSpec(f"{pfx}.signs", "U32", [4], su),
                ],
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": "0x6B859E4D",
                    "bit_order": "lsb_ring",
                    "bpw_x2": "3",
                    "codebook_id": "0",
                    "signs_dtype": "packed_1bit_u32",
                    "scale_factor": "128.0",
                    "bpw_x2_map_json": json.dumps({pfx: 3}),
                    "codebook_map_json": json.dumps({pfx: 0}),
                    "kind_map_json": json.dumps({pfx: "moe"}),
                    "model_fingerprint": "f" * 16,
                    "weight_content_fp": "c" * 64,
                    "seed": "0x55545131",
                    "layer_idx": "0",
                },
            )
            (d / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            finalize_utq_dir(d, base_revision="sha256:" + "0" * 16, extra_config={"base_manifest_sha256": "a" * 64})
            compute_source_stats(d)
            idx = build_utq_index([d], out_path=root / "idx_custom.json", base_model="org/custom")
            ok, gap = check_source_stats_coverage(idx["source_stats"], ["r3_cb0"], ["0"], sources=idx["sources"])
            self.assertTrue(ok, f"unexpected gap: {gap}")
            self.assertEqual(idx["sources"][0]["shards"]["0"]["projection_roles"], [pfx])

            # Remote HF source lacking geometry must NEVER report complete coverage!
            hf_src_missing = {
                "key": "r3_cb0",
                "source_kind": "hf",
                "repo_id": "org/r3",
                "revision": "1" * 40,
                "bpw_x2": 3,
                "codebook_id": 0,
                "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 16384}},
            }
            ok_hf, gap_hf = check_source_stats_coverage(
                idx["source_stats"], ["r3_cb0"], ["0"], sources=[hf_src_missing]
            )
            self.assertFalse(ok_hf)
            self.assertIn("lacks verified shard geometry", str(gap_hf))

            # Remote verifier cross-check rejects false declared geometry and truncated remote stats!
            real_probe = {
                **hf_src_missing,
                "shards": {
                    "0": {
                        "filename": "model-utq-L000.safetensors",
                        "size_bytes": 16384,
                        "projection_roles": ["down_proj", "gate_proj", "up_proj"],
                        "num_experts": 2,
                    }
                },
            }
            false_decl = {
                **hf_src_missing,
                "shards": {
                    "0": {
                        "filename": "model-utq-L000.safetensors",
                        "size_bytes": 16384,
                        "projection_roles": ["gate_proj"],
                        "num_experts": 1,
                    }
                },
            }
            with self.assertRaisesRegex(ValueError, "projection_roles"):
                verify_remote_source_geometry_and_stats(false_decl, real_probe, None)
            with self.assertRaisesRegex(ValueError, "source_stats projections"):
                verify_remote_source_geometry_and_stats(hf_src_missing, real_probe, idx["source_stats"])
            hdr = {f"{pfx}.trellis": {"shape": [2, 1, 16, 12]}}
            self.assertEqual(extract_moe_shard_geometry(hdr), ([pfx], 2))

            # Mixed expert counts across projections (e.g. 2 gate/up vs 3 down) must fail closed in builder!
            bad_d = root / "mixed_e_src"
            bad_d.mkdir()
            g, u, dn = (
                "model.layers.0.mlp.experts.gate_proj",
                "model.layers.0.mlp.experts.up_proj",
                "model.layers.0.mlp.experts.down_proj",
            )
            tw3 = struct.pack("<" + "I" * (3 * 1 * 16 * 12), *([0x12345678] * (3 * 1 * 16 * 12)))
            sr3 = struct.pack("<" + "f" * (3 * 32), *([0.25] * (3 * 32)))
            write_aligned_safetensors_streaming(
                bad_d / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{g}.trellis", "U32", [2, 1, 16, 12], tw),
                    TensorWriteSpec(f"{g}.scales", "F32", [2, 32], sr),
                    TensorWriteSpec(f"{g}.signs", "U32", [4], su),
                    TensorWriteSpec(f"{u}.trellis", "U32", [2, 1, 16, 12], tw),
                    TensorWriteSpec(f"{u}.scales", "F32", [2, 32], sr),
                    TensorWriteSpec(f"{u}.signs", "U32", [4], su),
                    TensorWriteSpec(f"{dn}.trellis", "U32", [3, 1, 16, 12], tw3),
                    TensorWriteSpec(f"{dn}.scales", "F32", [3, 32], sr3),
                    TensorWriteSpec(f"{dn}.signs", "U32", [4], su),
                ],
                metadata={
                    "schema_version": "utq.v1", "format": "utq.v1", "min_reader_version": "1",
                    "mul_const": "0x6B859E4D", "bit_order": "lsb_ring", "bpw_x2": "3", "codebook_id": "0",
                    "signs_dtype": "packed_1bit_u32", "scale_factor": "128.0",
                    "bpw_x2_map_json": json.dumps({g: 3, u: 3, dn: 3}),
                    "codebook_map_json": json.dumps({g: 0, u: 0, dn: 0}),
                    "kind_map_json": json.dumps({g: "moe", u: "moe", dn: "moe"}),
                    "model_fingerprint": "f" * 16, "weight_content_fp": "c" * 64,
                    "seed": "0x55545131", "layer_idx": "0",
                },
            )
            idx_bad_e = build_utq_index([bad_d], out_path=root / "idx_bad_e.json", base_model="org/bad")
            self.assertNotIn("num_experts", idx_bad_e["sources"][0]["shards"]["0"])
            # Probe with mixed expert counts must clear stale declared num_experts=2 and fail remote verification!
            probe_mixed = {
                **hf_src_missing,
                "shards": {
                    "0": {
                        "filename": "model-utq-L000.safetensors",
                        "size_bytes": 16384,
                        "projection_roles": ["down_proj", "gate_proj", "up_proj"],
                    }
                },
            }
            decl_2 = {
                **hf_src_missing,
                "shards": {
                    "0": {
                        "filename": "model-utq-L000.safetensors",
                        "size_bytes": 16384,
                        "projection_roles": ["down_proj", "gate_proj", "up_proj"],
                        "num_experts": 2,
                    }
                },
            }
            with self.assertRaisesRegex(ValueError, "num_experts"):
                verify_remote_source_geometry_and_stats(decl_2, probe_mixed, None)
            ok_mixed, gap_mixed = check_source_stats_coverage(
                idx["source_stats"], ["r3_cb0"], ["0"], sources=[probe_mixed]
            )
            self.assertFalse(ok_mixed)
            self.assertIn("lacks verified shard geometry", str(gap_mixed))


if __name__ == "__main__":
    unittest.main()
