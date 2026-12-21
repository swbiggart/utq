# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.v1` `per_expert_bpw` verifier, finalizer, and compat_fingerprint."""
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

from utq._core.compat import (  # noqa: E402
    check_sources_compatible,
    compute_allocation_digest,
    compute_layer_provenance_fingerprint,
)
from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_FEATURE_PER_EXPERT,
    UTQ_MUL_CONST,
    finalize_utq_dir,
    verify_utq_dir,
    verify_utq_safetensors,
)


def _write_raw_safetensors(
    path: pathlib.Path,
    tensors: list[tuple[str, str, list[int], bytes]],
    meta: dict[str, str],
    *,
    align_16kb: bool = True,
) -> None:
    hdr: dict[str, object] = {"__metadata__": meta}
    off = 0
    for name, dtype, shape, raw in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    if align_16kb:
        rem = (8 + len(hb)) % UTQ_ALIGN
        if rem:
            hb += b" " * (UTQ_ALIGN - rem)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for _, _, _, raw in tensors:
            fh.write(raw)


def _make_per_expert_shard(
    path: pathlib.Path,
    *,
    e_dim: int = 3,
    n_dim: int = 64,
    k_dim: int = 128,
    rates: list[int] | None = None,
    cbs: list[int] | None = None,
    meta_override: dict[str, str] | None = None,
    u8_first: bool = False,
    bad_srow_dtype: str = "F32",
    extra_tensors: list[tuple[str, str, list[int], bytes]] | None = None,
    truncate_words: int = 0,
) -> None:
    rates = rates if rates is not None else [3, 4, 8][:e_dim]
    cbs = cbs if cbs is not None else [0, 0, 2][:e_dim]
    n_rt, n_cb = n_dim // 32, k_dim // 8
    total_words = sum(n_rt * n_cb * 4 * r for r in rates) - truncate_words
    pfx = "model.layers.0.mlp.experts.gate_proj"

    multibyte = [
        (f"{pfx}.trellis_flat", "U32", [total_words], b"\x00" * (total_words * 4)),
        (f"{pfx}.scales", bad_srow_dtype, [e_dim, n_dim], b"\x00" * (e_dim * n_dim * (2 if bad_srow_dtype == "F16" else 4))),
        (f"{pfx}.signs", "U32", [k_dim // 32], b"\x00" * ((k_dim // 32) * 4)),
    ]
    u8_tables = [
        (f"{pfx}.expert_bpw_x2", "U8", [e_dim], bytes(rates)),
        (f"{pfx}.expert_codebook_id", "U8", [e_dim], bytes(cbs)),
    ]
    tensors = (u8_tables + multibyte) if u8_first else (multibyte + u8_tables)
    if extra_tensors:
        tensors.extend(extra_tensors)

    meta: dict[str, str] = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs", UTQ_FEATURE_PER_EXPERT]),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": "lsb_ring",
        "layer_idx": "0",
        "model_dir_name": "tiny-moe",
        "model_fingerprint": "fp-tiny-moe-001",
        "weight_content_fp": "wfp-tiny-moe-abc",
        "seed": "0x55545101",
        "encoder_tag": "utq-test",
        "kind_map_json": json.dumps({pfx: "moe"}),
        "orig_shapes_json": json.dumps({pfx: [e_dim, n_dim, k_dim]}),
    }
    if meta_override:
        for k, v in meta_override.items():
            if v is None:
                meta.pop(k, None)
            else:
                meta[k] = v
    _write_raw_safetensors(path, tensors, meta)


class TestUtqPerExpertSpecV2(unittest.TestCase):
    def test_positive_v2_shard_and_overlay_finalize_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            sp = d / "model-utq-L000.safetensors"
            _make_per_expert_shard(sp)

            res = verify_utq_safetensors(sp, strict_utq=True, strict_align=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["n_trellis_flat"], 1)
            self.assertEqual(res["flat_info"]["model.layers.0.mlp.experts.gate_proj"]["bpw_x2_set"], [3, 4, 8])

            finalize_utq_dir(
                d,
                base_revision="rev-test-001",
                extra_config={"base_manifest_sha256": "a" * 64},
            )
            cfg = json.loads((d / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["min_reader_version"], 1)
            self.assertIn(UTQ_FEATURE_PER_EXPERT, cfg["required_features"])
            tentry = cfg["tensors"]["model.layers.0.mlp.experts.gate_proj"]
            self.assertTrue(tentry["per_expert"])
            self.assertEqual(tentry["bpw_x2_set"], [3, 4, 8])
            self.assertEqual(tentry["codebook_id_set"], [0, 2])

            vdir = verify_utq_dir(d, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(vdir["ok"])
            self.assertEqual(vdir["min_reader_version"], 1)

    def test_negative_rejections_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            cases: list[tuple[str, dict[str, object], str]] = [
                ("missing_feature", {"meta_override": {"required_features_json": json.dumps(["lsb_ring"])}}, "per_expert_bpw"),
                ("reader_v2", {"meta_override": {"min_reader_version": "2"}}, "min_reader_version"),
                ("bad_pair", {"rates": [3, 5, 8], "cbs": [0, 2, 2]}, "invalid (bpw_x2=5, codebook_id=2)"),
                ("bad_len", {"truncate_words": 4}, "derived sum"),
                ("u8_misalign", {"u8_first": True}, "not 4-byte aligned"),
                ("f16_srow", {"bad_srow_dtype": "F16"}, "scales must be F32"),
                ("scalar_rate_conflict", {"meta_override": {"bpw_x2": "3"}}, "scalar bpw_x2=3 conflicts"),
                ("scalar_cb_conflict", {"meta_override": {"codebook_id": "0"}}, "scalar codebook_id=0 conflicts"),
            ]
            for label, kwargs, needle in cases:
                sp = d / f"{label}.safetensors"
                _make_per_expert_shard(sp, **kwargs)  # type: ignore[arg-type]
                with self.assertRaises(ValueError, msg=f"case {label} did not fail") as ctx:
                    verify_utq_safetensors(sp, strict_utq=True)
                self.assertIn(needle, str(ctx.exception), f"case {label}: {ctx.exception}")

    def test_ambiguous_trellis_and_orphan_u8_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            pfx = "model.layers.0.mlp.experts.gate_proj"
            # Ambiguous .trellis + .trellis_flat on same prefix
            sp_amb = d / "amb.safetensors"
            _make_per_expert_shard(
                sp_amb,
                extra_tensors=[(f"{pfx}.trellis", "U32", [3, 2, 16, 12], b"\x00" * (3 * 2 * 16 * 12 * 4))],
                meta_override={"codebook_id": None, "codebook_map_json": json.dumps({pfx: 0})},
            )
            with self.assertRaises(ValueError) as ctx:
                verify_utq_safetensors(sp_amb, strict_utq=True)
            self.assertIn("ambiguous shard", str(ctx.exception))

            # Orphan expert_bpw_x2 without trellis_flat
            sp_orp = d / "orphan.safetensors"
            _write_raw_safetensors(
                sp_orp,
                [
                    (f"{pfx}.trellis", "U32", [2, 2, 16, 12], b"\x00" * (2 * 2 * 16 * 12 * 4)),
                    (f"{pfx}.scales", "F32", [2, 64], b"\x00" * (2 * 64 * 4)),
                    (f"{pfx}.signs", "U32", [4], b"\x00" * 16),
                    (f"{pfx}.expert_bpw_x2", "U8", [2], bytes([3, 3])),
                ],
                {
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": "lsb_ring",
                    "codebook_id": "0",
                },
            )
            with self.assertRaises(ValueError) as ctx2:
                verify_utq_safetensors(sp_orp, strict_utq=True)
            self.assertIn("orphan .expert_bpw_x2", str(ctx2.exception))

    def test_dir_verify_rejects_missing_per_expert_feature_and_v2_reader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _make_per_expert_shard(d / "model-utq-L000.safetensors")
            finalize_utq_dir(d, base_revision="rev-1", extra_config={"base_manifest_sha256": "b" * 64})
            cfg_p = d / "utq_config.json"
            orig_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg = dict(orig_cfg)
            cfg["required_features"] = ["lsb_ring", "packed_1bit_u32_signs"]
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                verify_utq_dir(d, strict_utq=True)
            self.assertIn("per_expert_bpw", str(ctx.exception))

            cfg2 = dict(orig_cfg)
            cfg2["min_reader_version"] = 2
            cfg_p.write_text(json.dumps(cfg2), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx2:
                verify_utq_dir(d, strict_utq=True)
            self.assertIn("min_reader_version", str(ctx2.exception))

    def test_compat_fingerprint_blocks_different_weights_same_seed(self) -> None:
        m1 = {
            "model_fingerprint": "fp-A",
            "weight_content_fp": "wfp-base-v1",
            "seed": "0x55545101",
            "layer_idx": "0",
        }
        m2 = dict(m1, weight_content_fp="wfp-finetune-v2")
        self.assertNotEqual(
            compute_layer_provenance_fingerprint(model_fingerprint="fp-A", weight_content_fp="wfp-base-v1", s_u_seed=0x55545101),
            compute_layer_provenance_fingerprint(model_fingerprint="fp-A", weight_content_fp="wfp-finetune-v2", s_u_seed=0x55545101),
        )
        res = check_sources_compatible([("d1", m1), ("d2", dict(m1))])
        self.assertIn("layer_provenance_fingerprint", res)
        with self.assertRaises(ValueError) as ctx:
            check_sources_compatible([("d1", m1), ("d2", m2)])
        self.assertIn("weight_content_fp", str(ctx.exception))

        d1 = compute_allocation_digest({"p": [3, 4]}, {"p": [0, 0]})
        d2 = compute_allocation_digest({"p": [4, 3]}, {"p": [0, 0]})
        self.assertNotEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
