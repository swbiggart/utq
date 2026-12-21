# SPDX-License-Identifier: Apache-2.0
"""Additive `utq.v1` `per_expert_bpw` extension conformance suite."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.paths import read_safetensors_header  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_FEATURE_PER_EXPERT,
    TensorWriteSpec,
    checkpoint_fingerprint,
    finalize_utq_dir,
    verify_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq._core.shard import layer_weight_content_fingerprint  # noqa: E402

sys.path.insert(0, str(UTQ_ROOT / "tools"))
sys.path.insert(0, str(UTQ_ROOT / "reference"))
import repack_wire_names  # noqa: E402
import utq_decode_ref  # noqa: E402

_E = 3
_N = 32
_K = 128
_N_RT = _N // 32
_N_CB = _K // 8


def _base_meta(*, per_expert: bool = True, extra: dict[str, str] | None = None) -> dict[str, str]:
    feats = ["lsb_ring", "packed_1bit_u32_signs"]
    if per_expert:
        feats.append(UTQ_FEATURE_PER_EXPERT)
    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(feats, separators=(",", ":")),
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "tile_shape": "32x8",
        "tail_bite": "true",
        "hadamard_block": "128",
        "rot_out": "false",
        "signs_dtype": "packed_1bit_u32",
        "scale_factor": "128.0",
        "layer_idx": "0",
        "model_dir_name": "TestMoE",
        "model_fingerprint": "0123456789abcdef",
        "weight_content_fp": "fedcba9876543210",
        "seed": "0x55545101",
    }
    if extra:
        meta.update(extra)
    return meta


def _flat_proj_specs(
    pfx: str,
    rates: list[int],
    cbs: list[int],
    *,
    per_expert_signs: bool = False,
    omit_signs: bool = False,
    include_rate_tbl: bool = True,
    include_cb_tbl: bool = True,
) -> tuple[list[TensorWriteSpec], list[TensorWriteSpec]]:
    e_dim = len(rates)
    words = bytearray()
    for e_idx, r in enumerate(rates):
        n_words = _N_RT * _N_CB * 4 * r
        for w in range(n_words):
            words.extend(struct.pack("<I", (0x13579BDF ^ (e_idx << 20) ^ w) & 0xFFFFFFFF))
    scales = struct.pack(f"<{e_dim * _N}f", *[0.5 + 0.01 * i for i in range(e_dim * _N)])

    mb: list[TensorWriteSpec] = [
        TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [len(words) // 4], bytes(words)),
        TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, _N], scales),
    ]
    if not omit_signs:
        if per_expert_signs:
            su_words = e_dim * (_K // 32)
            su_shape = [e_dim, _K // 32]
        else:
            su_words = _K // 32
            su_shape = [_K // 32]
        su = struct.pack(f"<{su_words}I", *[0xA5A55A5A ^ i for i in range(su_words)])
        mb.append(TensorWriteSpec(f"{pfx}.signs", "U32", su_shape, su))
    u8: list[TensorWriteSpec] = []
    if include_rate_tbl:
        u8.append(TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [e_dim], bytes(rates)))
    if include_cb_tbl:
        u8.append(TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [e_dim], bytes(cbs)))
    return mb, u8


def _rect_proj_specs(pfx: str, rx2: int, e_dim: int = _E, *, omit_signs: bool = False) -> list[TensorWriteSpec]:
    n_words = e_dim * _N_RT * _N_CB * 4 * rx2
    tw = struct.pack(f"<{n_words}I", *[(0x2468ACE1 ^ i) & 0xFFFFFFFF for i in range(n_words)])
    sr = struct.pack(f"<{e_dim * _N}f", *[0.25 + 0.01 * i for i in range(e_dim * _N)])
    out = [
        TensorWriteSpec(f"{pfx}.trellis", "U32", [e_dim, _N_RT, _N_CB, 4 * rx2], tw),
        TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, _N], sr),
    ]
    if not omit_signs:
        su = struct.pack(f"<{_K // 32}I", *[0x5A5AA5A5 ^ i for i in range(_K // 32)])
        out.append(TensorWriteSpec(f"{pfx}.signs", "U32", [_K // 32], su))
    return out


def _write_raw_safetensors(
    path: pathlib.Path,
    entries: list[tuple[str, str, list[int], bytes]],
    metadata: dict[str, str],
) -> None:
    header: dict[str, Any] = {"__metadata__": metadata}
    off = 0
    for name, dtype, shape, raw in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (UTQ_ALIGN - ((8 + len(hb)) % UTQ_ALIGN)) % UTQ_ALIGN
    hb += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for _, _, _, raw in entries:
            fh.write(raw)


class TestPerExpertExtensionConformance(unittest.TestCase):
    def test_01_all_flat_per_expert_shard_and_dir_finalize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            shard = root / "model-utq-L000.safetensors"
            mb_g, u8_g = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1])
            mb_u, u8_u = _flat_proj_specs("model.layers.0.mlp.experts.up_proj", [4, 6, 8], [0, 0, 1], omit_signs=True)
            mb_d, u8_d = _flat_proj_specs("model.layers.0.mlp.experts.down_proj", [5, 7, 9], [0, 0, 2])
            meta = _base_meta(
                per_expert=True,
                extra={
                    "signs_alias_json": json.dumps(
                        {"model.layers.0.mlp.experts.up_proj": "model.layers.0.mlp.experts.gate_proj.signs"},
                        separators=(",", ":"),
                    )
                },
            )
            write_aligned_safetensors_streaming(shard, mb_g + mb_u + mb_d + u8_g + u8_u + u8_d, metadata=meta)
            info = verify_utq_safetensors(shard, strict_utq=True, strict_align=True)
            self.assertEqual(info["n_trellis_flat"], 3)
            self.assertEqual(info["n_trellis"], 3)

            finalize_utq_dir(root, base_revision="test-rev", extra_config={"base_manifest_sha256": "a" * 64})
            ver = verify_utq_dir(root, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertEqual(ver["min_reader_version"], 1)
            cfg = json.loads((root / "utq_config.json").read_text(encoding="utf-8"))
            self.assertIn(UTQ_FEATURE_PER_EXPERT, cfg["required_features"])
            # Mixed layer omits conflicting scalar bpw_x2/codebook_id and reports sets
            self.assertNotIn("bpw_x2", cfg["layers"]["0"])
            self.assertNotIn("codebook_id", cfg["layers"]["0"])
            self.assertEqual(cfg["layers"]["0"]["bpw_x2_set"], [4, 5, 6, 7, 8, 9])

    def test_02_mixed_rectangular_and_flat_projections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shard = pathlib.Path(td) / "model-utq-L000.safetensors"
            rect_g = _rect_proj_specs("model.layers.0.mlp.experts.gate_proj", rx2=6)
            rect_u = _rect_proj_specs("model.layers.0.mlp.experts.up_proj", rx2=6, omit_signs=True)
            mb_d, u8_d = _flat_proj_specs("model.layers.0.mlp.experts.down_proj", [5, 7, 8], [0, 0, 2])
            meta = _base_meta(
                per_expert=True,
                extra={
                    "bpw_x2_map_json": json.dumps(
                        {
                            "model.layers.0.mlp.experts.gate_proj": 6,
                            "model.layers.0.mlp.experts.up_proj": 6,
                        },
                        separators=(",", ":"),
                    ),
                    "codebook_map_json": json.dumps(
                        {
                            "model.layers.0.mlp.experts.gate_proj": 0,
                            "model.layers.0.mlp.experts.up_proj": 0,
                        },
                        separators=(",", ":"),
                    ),
                    "signs_alias_json": json.dumps(
                        {"model.layers.0.mlp.experts.up_proj": "model.layers.0.mlp.experts.gate_proj.signs"},
                        separators=(",", ":"),
                    ),
                },
            )
            write_aligned_safetensors_streaming(shard, rect_g + rect_u + mb_d + u8_d, metadata=meta)
            info = verify_utq_safetensors(shard, strict_utq=True, strict_align=True)
            self.assertEqual(info["n_trellis_flat"], 1)
            self.assertEqual(info["n_trellis"], 3)

    def test_03_shared_and_per_expert_packed_signs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for per_exp in (False, True):
                shard = root / f"shard_pe_{int(per_exp)}.safetensors"
                mb, u8 = _flat_proj_specs(
                    "model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1], per_expert_signs=per_exp
                )
                write_aligned_safetensors_streaming(shard, mb + u8, metadata=_base_meta(per_expert=True))
                info = verify_utq_safetensors(shard, strict_utq=True, strict_align=True)
                self.assertEqual(info["n_trellis_flat"], 1)

    def test_04_missing_and_orphan_expert_tables_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Missing .expert_bpw_x2
            p1 = root / "missing_rate.safetensors"
            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1], include_rate_tbl=False)
            write_aligned_safetensors_streaming(p1, mb + u8, metadata=_base_meta(per_expert=True))
            with self.assertRaisesRegex(ValueError, "expert_bpw_x2"):
                verify_utq_safetensors(p1, strict_utq=True)

            # Missing .expert_codebook_id
            p2 = root / "missing_cb.safetensors"
            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1], include_cb_tbl=False)
            write_aligned_safetensors_streaming(p2, mb + u8, metadata=_base_meta(per_expert=True))
            with self.assertRaisesRegex(ValueError, "expert_codebook_id"):
                verify_utq_safetensors(p2, strict_utq=True)

            # Orphan .expert_bpw_x2 on rectangular shard
            p3 = root / "orphan_rate.safetensors"
            rect = _rect_proj_specs("model.layers.0.mlp.experts.gate_proj", rx2=6)
            orphan = TensorWriteSpec("model.layers.0.mlp.experts.gate_proj.expert_bpw_x2", "U8", [_E], bytes([6, 6, 6]))
            write_aligned_safetensors_streaming(
                p3, rect + [orphan], metadata=_base_meta(per_expert=False, extra={"codebook_id": "0"})
            )
            with self.assertRaisesRegex(ValueError, "orphan .expert_bpw_x2"):
                verify_utq_safetensors(p3, strict_utq=True)

            # Ambiguous dual .trellis and .trellis_flat for same prefix
            p4 = root / "dual.safetensors"
            rect = _rect_proj_specs("model.layers.0.mlp.experts.gate_proj", rx2=6)
            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1], omit_signs=True)
            # Only add trellis_flat + u8 alongside rect
            write_aligned_safetensors_streaming(
                p4, rect + [mb[0]] + u8, metadata=_base_meta(per_expert=True, extra={"codebook_map_json": '{"model.layers.0.mlp.experts.gate_proj":0}'})
            )
            with self.assertRaisesRegex(ValueError, "both .trellis and .trellis_flat"):
                verify_utq_safetensors(p4, strict_utq=True)

    def test_05_invalid_bpw_codebook_pairs_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for label, rates, cbs in (
                ("r5_cb2", [4, 5, 6], [0, 2, 0]),
                ("r8_cb0", [4, 8, 6], [0, 0, 0]),
                ("r13_cb1", [4, 13, 6], [0, 1, 0]),
            ):
                p = root / f"bad_{label}.safetensors"
                mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", rates, cbs)
                write_aligned_safetensors_streaming(p, mb + u8, metadata=_base_meta(per_expert=True))
                with self.assertRaisesRegex(ValueError, "invalid \\(bpw_x2="):
                    verify_utq_safetensors(p, strict_utq=True)

    def test_06_missing_required_feature_and_unsupported_reader_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1])

            p_no_feat = root / "no_feat.safetensors"
            write_aligned_safetensors_streaming(p_no_feat, mb + u8, metadata=_base_meta(per_expert=False))
            with self.assertRaisesRegex(ValueError, "per_expert_bpw"):
                verify_utq_safetensors(p_no_feat, strict_utq=True)

            p_v2 = root / "reader_v2.safetensors"
            write_aligned_safetensors_streaming(
                p_v2, mb + u8, metadata=_base_meta(per_expert=True, extra={"min_reader_version": "2"})
            )
            with self.assertRaisesRegex(ValueError, "min_reader_version"):
                verify_utq_safetensors(p_v2, strict_utq=True)

    def test_07_scalar_and_map_metadata_conflicts_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1])
            for label, extra in (
                ("scalar_bpw", {"bpw_x2": "6"}),
                ("scalar_cb", {"codebook_id": "0"}),
                ("map_bpw", {"bpw_x2_map_json": '{"model.layers.0.mlp.experts.gate_proj":6}'}),
                ("map_cb", {"codebook_map_json": '{"model.layers.0.mlp.experts.gate_proj":0}'}),
            ):
                p = root / f"conflict_{label}.safetensors"
                write_aligned_safetensors_streaming(p, mb + u8, metadata=_base_meta(per_expert=True, extra=extra))
                with self.assertRaisesRegex(ValueError, "conflicts with ragged"):
                    verify_utq_safetensors(p, strict_utq=True)

    def test_08_misaligned_multibyte_after_u8_tables_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "misaligned.safetensors"
            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1])
            # Deliberately put odd-length 3-byte U8 table first so U32 trellis_flat starts at offset 3!
            entries = [(s.name, s.dtype, list(s.shape), s.source) for s in (u8[:1] + mb + u8[1:])]
            _write_raw_safetensors(p, entries, _base_meta(per_expert=True))
            with self.assertRaisesRegex(ValueError, "not 4-byte aligned"):
                verify_utq_safetensors(p, strict_utq=True)

    def test_09_scales_passthrough_coexistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base"
            out_dir = root / "out"
            base_dir.mkdir()
            out_dir.mkdir()
            (base_dir / "config.json").write_text(
                json.dumps({"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]}),
                encoding="utf-8",
            )
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            # Base checkpoint has a non-UTQ quantized projection with its own `.scales` tensor!
            pt_q_weight = struct.pack("<16H", *([0x3C00] * 16))
            pt_q_scales = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            _write_raw_safetensors(
                base_dir / "model.safetensors",
                [
                    ("model.layers.0.self_attn.q_proj.weight", "BF16", [4, 4], pt_q_weight),
                    ("model.layers.0.self_attn.q_proj.scales", "F32", [4], pt_q_scales),
                    ("model.layers.0.mlp.experts.gate_proj.weight", "BF16", [_E, _N, _K], b"\x00" * (_E * _N * _K * 2)),
                ],
                {"format": "pt"},
            )
            base_fp = checkpoint_fingerprint(base_dir)
            base_wfp = layer_weight_content_fingerprint(base_dir, 0)
            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1])
            write_aligned_safetensors_streaming(
                out_dir / "model-utq-L000.safetensors",
                mb + u8,
                metadata=_base_meta(per_expert=True, extra={"model_fingerprint": base_fp, "weight_content_fp": base_wfp}),
            )
            finalize_utq_dir(out_dir, model_dir=base_dir, complete_from=base_dir, base_revision="rev1")
            ver = verify_utq_dir(out_dir, strict_utq=True, strict_align=False, verify_hashes=True)
            self.assertEqual(ver["packaging_mode"], "complete")
            idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertIn("model.layers.0.mlp.experts.gate_proj.scales", idx["weight_map"])
            self.assertIn("model.layers.0.self_attn.q_proj.scales", idx["weight_map"])
            self.assertNotEqual(
                idx["weight_map"]["model.layers.0.mlp.experts.gate_proj.scales"],
                idx["weight_map"]["model.layers.0.self_attn.q_proj.scales"],
            )

    def test_10_legacy_per_expert_repack_preserves_trellis_payload_and_decoded_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            legacy_dir = root / "legacy"
            repacked_dir = root / "repacked"
            legacy_dir.mkdir()

            mb, u8 = _flat_proj_specs("model.layers.0.mlp.experts.gate_proj", [4, 6, 8], [0, 0, 1])
            trellis_bytes_orig = mb[0].source
            scales_bytes_orig = mb[1].source
            signs_bytes_orig = mb[2].source
            legacy_entries = [
                ("model.layers.0.mlp.experts.gate_proj.trellis_flat", "U32", list(mb[0].shape), trellis_bytes_orig),
                ("model.layers.0.mlp.experts.gate_proj.s_row", "F32", list(mb[1].shape), scales_bytes_orig),
                ("model.layers.0.mlp.experts.gate_proj.s_u", "U32", list(mb[2].shape), signs_bytes_orig),
                ("model.layers.0.mlp.experts.gate_proj.expert_rate_x2", "U8", list(u8[0].shape), u8[0].source),
                ("model.layers.0.mlp.experts.gate_proj.expert_cb_id", "U8", list(u8[1].shape), u8[1].source),
            ]
            legacy_meta = {
                "format": "utq.v1",
                "min_reader_version": "2",
                "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_su", "per_expert_rates"]),
                "mul_const": "0x6B859E4D",
                "bit_order": "lsb_ring",
                "s_u_dtype": "packed_1bit_u32",
                "s_row_scale_factor": "128.0",
                "tile_shape": "32x8",
                "hadamard_block": "128",
                "rot_out": "false",
                "tail_bite": "true",
            }
            _write_raw_safetensors(legacy_dir / "model-utq-L000.safetensors", legacy_entries, legacy_meta)
            (legacy_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {
                            "total_size": (legacy_dir / "model-utq-L000.safetensors").stat().st_size,
                            "utq_quantized_shards_only": True,
                        },
                        "weight_map": {name: "model-utq-L000.safetensors" for name, _, _, _ in legacy_entries},
                    }
                ),
                encoding="utf-8",
            )
            (legacy_dir / "utq_config.json").write_text(
                json.dumps(
                    {
                        "schema_version": "utq.v1",
                        "format": "utq.v1",
                        "min_reader_version": 2,
                        "packaging_mode": "overlay",
                        "required_features": ["lsb_ring", "packed_1bit_u32_su", "per_expert_rates"],
                        "mul_const": "0x6B859E4D",
                        "bit_order": "lsb_ring",
                        "tile_shape": "32x8",
                        "hadamard_block": 128,
                        "rot_out": False,
                        "tail_bite": True,
                        "s_u_dtype": "packed_1bit_u32",
                        "base_revision": "legacy-rev",
                        "base_manifest_sha256": "b" * 64,
                        "tensors": {
                            "model.layers.0.mlp.experts.gate_proj": {
                                "kind": "moe",
                                "per_expert": True,
                                "shape": [_E, _N, _K],
                                "rate_x2_set": [4, 6, 8],
                                "codebook_id_set": [0, 1],
                                "avg_bpw": 3.0,
                                "shard": "model-utq-L000.safetensors",
                            }
                        },
                        "layers": {"0": {"shard": "model-utq-L000.safetensors", "mixed_projection_rates": True}},
                        "shard_sha256": {},
                    }
                ),
                encoding="utf-8",
            )

            res = repack_wire_names.repack_utq_checkpoint(legacy_dir, repacked_dir, verify=True)
            self.assertTrue(res["verified"])
            self.assertTrue(res["has_per_expert"])
            out_shard = repacked_dir / "model-utq-L000.safetensors"
            hdr, ds, _ = read_safetensors_header(out_shard)
            self.assertEqual(hdr["__metadata__"]["min_reader_version"], "1")
            self.assertIn("per_expert_bpw", json.loads(hdr["__metadata__"]["required_features_json"]))
            # Verify trellis, scales, and signs payload bytes AND decoded L1/L2 outputs are bit-identical!
            with out_shard.open("rb") as fh:
                repacked_blobs: dict[str, bytes] = {}
                for key, expected in (
                    ("model.layers.0.mlp.experts.gate_proj.trellis_flat", trellis_bytes_orig),
                    ("model.layers.0.mlp.experts.gate_proj.scales", scales_bytes_orig),
                    ("model.layers.0.mlp.experts.gate_proj.signs", signs_bytes_orig),
                ):
                    s0, s1 = hdr[key]["data_offsets"]
                    fh.seek(ds + s0)
                    got = fh.read(s1 - s0)
                    self.assertEqual(got, expected, f"Payload drifted for {key}")
                    repacked_blobs[key] = got

            luts = utq_decode_ref.load_canonical_luts()
            byte_off = 0
            for e_idx, (rx2, cid) in enumerate(zip([4, 6, 8], [0, 0, 1])):
                n_bytes = _N_RT * _N_CB * 4 * rx2 * 4
                sr_slice_orig = scales_bytes_orig[e_idx * _N * 4 : (e_idx + 1) * _N * 4]
                sr_slice_new = repacked_blobs["model.layers.0.mlp.experts.gate_proj.scales"][
                    e_idx * _N * 4 : (e_idx + 1) * _N * 4
                ]
                q_orig, w_orig = utq_decode_ref.decode_codes_and_wrot_bytes(
                    trellis_bytes_orig[byte_off : byte_off + n_bytes],
                    [_N_RT, _N_CB, 4 * rx2],
                    sr_slice_orig,
                    cid,
                    luts=luts,
                )
                q_new, w_new = utq_decode_ref.decode_codes_and_wrot_bytes(
                    repacked_blobs["model.layers.0.mlp.experts.gate_proj.trellis_flat"][byte_off : byte_off + n_bytes],
                    [_N_RT, _N_CB, 4 * rx2],
                    sr_slice_new,
                    cid,
                    luts=luts,
                )
                self.assertEqual(q_orig, q_new)
                self.assertEqual(w_orig, w_new)
                byte_off += n_bytes

    def test_11_metric_source_honesty_and_verify_flags(self) -> None:
        from utq.allocate.mix_planner import plan_source_mix
        from utq.index.builder import build_utq_index, verify_utq_index
        from utq.index.stats import compute_source_stats

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d15 = root / "d15"
            d20 = root / "d20"
            d15.mkdir()
            d20.mkdir()
            for dd, rx2 in ((d15, 3), (d20, 4)):
                rect_g = _rect_proj_specs("model.layers.0.mlp.experts.gate_proj", rx2=rx2)
                rect_u = _rect_proj_specs("model.layers.0.mlp.experts.up_proj", rx2=rx2, omit_signs=True)
                rect_d = _rect_proj_specs("model.layers.0.mlp.experts.down_proj", rx2=rx2)
                meta = _base_meta(
                    per_expert=False,
                    extra={
                        "bpw_x2": str(rx2),
                        "codebook_id": "0",
                        "signs_alias_json": json.dumps(
                            {"model.layers.0.mlp.experts.up_proj": "model.layers.0.mlp.experts.gate_proj.signs"},
                            separators=(",", ":"),
                        ),
                    },
                )
                write_aligned_safetensors_streaming(dd / "model-utq-L000.safetensors", rect_g + rect_u + rect_d, metadata=meta)
                finalize_utq_dir(dd, base_revision="rev1", extra_config={"base_manifest_sha256": "c" * 64})
                with self.assertRaisesRegex(ValueError, "high_ref_dir"):
                    compute_source_stats(dd, base_model="org/TestM", hessian_dir=root)
                st = compute_source_stats(dd, base_model="org/TestM")
                self.assertEqual(st["metric_source"], "scale_energy_proxy")
            idx = build_utq_index([d15, d20], out_path=root / "idx.json", base_model="org/TestM")
            self.assertEqual(idx["stats_metric_source"], "scale_energy_proxy")
            ver = verify_utq_index(root / "idx.json")
            self.assertTrue(ver["ok"])
            self.assertIn("revision_checked", ver)
            self.assertIn("size_checked", ver)
            self.assertIn("sha256_checked", ver)
            sz15 = (d15 / "model-utq-L000.safetensors").stat().st_size
            rec = plan_source_mix(idx, target_gib=(sz15 + 4096) / float(1 << 30), granularity="expert")
            self.assertEqual(rec["metric_source"], "scale_energy_proxy")
            self.assertNotEqual(rec["metric_source"], "empirical_stats")


if __name__ == "__main__":
    unittest.main()
