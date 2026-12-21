# SPDX-License-Identifier: Apache-2.0
"""Adversarial unit tests for hardened streaming `pack_per_expert_moe_shard`."""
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

from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_MUL_CONST,
    default_codebook_for_bpw_x2,
    finalize_utq_dir,
    verify_utq_dir,
    verify_utq_safetensors,
)
from utq.pack.per_expert import pack_per_expert_moe_shard  # noqa: E402


def _make_uniform_moe_shard(
    path: pathlib.Path,
    *,
    rate_x2: int,
    cb_id: int | None = None,
    e_dim: int = 3,
    h_dim: int = 128,
    i_dim: int = 128,
    fill_byte: int = 1,
    srow_dtype: str = "F32",
    weight_fp: str = "wfp-base-001",
    model_fp: str = "mfp-tiny-001",
    omit_cb_meta: bool = False,
    extra_feature: str | None = None,
    add_extra_dense: bool = False,
) -> None:
    cid = default_codebook_for_bpw_x2(rate_x2) if cb_id is None else cb_id
    g_pfx = "model.layers.0.mlp.experts.gate_proj"
    u_pfx = "model.layers.0.mlp.experts.up_proj"
    d_pfx = "model.layers.0.mlp.experts.down_proj"

    tensors: list[tuple[str, str, list[int], bytes]] = []
    orig_shapes: dict[str, list[int]] = {}
    cb_map: dict[str, int] = {}
    rate_map: dict[str, int] = {}
    kind_map: dict[str, str] = {}
    sr_item = 2 if srow_dtype == "F16" else 4

    for idx, (pfx, n_dim, k_dim) in enumerate([(g_pfx, i_dim, h_dim), (u_pfx, i_dim, h_dim), (d_pfx, h_dim, i_dim)]):
        n_rt, n_cb, nw = n_dim // 32, k_dim // 8, 4 * rate_x2
        tw_bytes = bytes([(fill_byte + idx + e) & 0xFF for e in range(e_dim) for _ in range(n_rt * n_cb * nw * 4)])
        sr_bytes = b"\x00\x00\x80\x3f" * (e_dim * n_dim) if sr_item == 4 else b"\x00\x3c" * (e_dim * n_dim)
        tensors.append((f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, nw], tw_bytes))
        tensors.append((f"{pfx}.scales", srow_dtype, [e_dim, n_dim], sr_bytes))
        if idx != 1:
            su_bytes = struct.pack("<I", 0x55555555 ^ idx) * (k_dim // 32)
            tensors.append((f"{pfx}.signs", "U32", [k_dim // 32], su_bytes))
        orig_shapes[pfx] = [e_dim, n_dim, k_dim]
        cb_map[pfx] = cid
        rate_map[pfx] = rate_x2
        kind_map[pfx] = "moe"

    if add_extra_dense:
        dp = "model.layers.0.self_attn.q_proj"
        tensors.append((f"{dp}.trellis", "U32", [2, 16, 4 * rate_x2], b"\x00" * (2 * 16 * 4 * rate_x2 * 4)))
        tensors.append((f"{dp}.scales", "F32", [64], b"\x00" * (64 * 4)))
        tensors.append((f"{dp}.signs", "U32", [4], b"\x00" * 16))
        cb_map[dp] = cid
        rate_map[dp] = rate_x2
        kind_map[dp] = "dense"

    req_feats = ["lsb_ring", "packed_1bit_u32_signs"]
    if extra_feature:
        req_feats.append(extra_feature)

    meta: dict[str, str] = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(req_feats),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": "lsb_ring",
        "layer_idx": "0",
        "model_dir_name": "tiny-moe",
        "model_fingerprint": model_fp,
        "weight_content_fp": weight_fp,
        "seed": "0x55545101",
        "encoder_tag": "utq-test",
        "scope": "experts",
        "signs_alias_json": json.dumps({u_pfx: f"{g_pfx}.signs"}),
        "orig_shapes_json": json.dumps(orig_shapes),
        "bpw_x2_map_json": json.dumps(rate_map),
        "kind_map_json": json.dumps(kind_map),
        "bpw_x2": str(rate_x2),
    }
    if not omit_cb_meta:
        meta["codebook_map_json"] = json.dumps(cb_map)
        meta["codebook_id"] = str(cid)

    hdr: dict[str, object] = {"__metadata__": meta}
    off = 0
    for name, dt, sh, raw in tensors:
        hdr[name] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    rem = (8 + len(hb)) % UTQ_ALIGN
    if rem:
        hb += b" " * (UTQ_ALIGN - rem)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for _, _, _, raw in tensors:
            fh.write(raw)


class TestUtqPerExpertPacker(unittest.TestCase):
    def test_streaming_pack_roundtrip_odd_e3_and_finalize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            s3 = d / "src_r3.safetensors"
            s4 = d / "src_r4.safetensors"
            s8 = d / "src_r8.safetensors"
            _make_uniform_moe_shard(s3, rate_x2=3, e_dim=3, fill_byte=0x11)
            _make_uniform_moe_shard(s4, rate_x2=4, e_dim=3, fill_byte=0x22)
            _make_uniform_moe_shard(s8, rate_x2=8, cb_id=2, e_dim=3, fill_byte=0x33)

            out_dir = d / "mixed_ckpt"
            out_dir.mkdir()
            out_shard = out_dir / "model-utq-L000.safetensors"
            summary = pack_per_expert_moe_shard(
                {3: s3, 4: s4, 8: s8},
                {"gate": [3, 4, 8], "up": [3, 4, 8], "down": [4, 4, 4]},
                out_shard,
            )
            self.assertEqual(summary["min_reader_version"], 1)
            self.assertEqual(summary["experts"], 3)
            self.assertTrue(summary["compat_fingerprint"])
            self.assertTrue(summary["allocation_digest"])

            # Output passes strict verify with strict 16 KiB + multibyte 4B alignment even for odd E=3!
            v = verify_utq_safetensors(out_shard, strict_utq=True, strict_align=True)
            self.assertEqual(v["n_trellis_flat"], 2)  # gate + up flat; down uniform stayed rectangular .trellis!
            self.assertEqual(v["n_trellis"], 3)
            self.assertEqual(v["metadata"]["weight_content_fp"], "wfp-base-001")
            self.assertEqual(v["metadata"]["model_fingerprint"], "mfp-tiny-001")

            finalize_utq_dir(out_dir, base_revision="rev-mix-1", extra_config={"base_manifest_sha256": "c" * 64})
            vdir = verify_utq_dir(out_dir, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(vdir["ok"])
            self.assertEqual(vdir["min_reader_version"], 1)

    def test_rejects_corrupt_or_mismatched_donors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            good3 = d / "good3.safetensors"
            _make_uniform_moe_shard(good3, rate_x2=3, e_dim=3)

            # 1. F16 s_row rejected
            bad_f16 = d / "bad_f16.safetensors"
            _make_uniform_moe_shard(bad_f16, rate_x2=4, e_dim=3, srow_dtype="F16")
            with self.assertRaises(ValueError):
                pack_per_expert_moe_shard({3: good3, 4: bad_f16}, [3, 4, 3], d / "o1.safetensors")

            # 2. Missing codebook metadata rejected (no silent guessing)
            bad_cb = d / "bad_cb.safetensors"
            _make_uniform_moe_shard(bad_cb, rate_x2=8, e_dim=3, omit_cb_meta=True)
            with self.assertRaises(ValueError):
                pack_per_expert_moe_shard({3: good3, 8: bad_cb}, [3, 8, 3], d / "o2.safetensors")

            # 3. Unknown mandatory feature rejected
            bad_feat = d / "bad_feat.safetensors"
            _make_uniform_moe_shard(bad_feat, rate_x2=4, e_dim=3, extra_feature="future_magic_v9")
            with self.assertRaises(ValueError):
                pack_per_expert_moe_shard({3: good3, 4: bad_feat}, [3, 4, 3], d / "o3.safetensors")

            # 4. Different base weights (same seed/s_u) rejected
            bad_wfp = d / "bad_wfp.safetensors"
            _make_uniform_moe_shard(bad_wfp, rate_x2=4, e_dim=3, weight_fp="wfp-different-finetune")
            with self.assertRaises(ValueError) as ctx:
                pack_per_expert_moe_shard({3: good3, 4: bad_wfp}, [3, 4, 3], d / "o4.safetensors")
            self.assertIn("weight_content_fp", str(ctx.exception))

            # 5. Extra dense tensors not silently dropped
            bad_extra = d / "bad_extra.safetensors"
            _make_uniform_moe_shard(bad_extra, rate_x2=3, e_dim=3, add_extra_dense=True)
            with self.assertRaises(ValueError) as ctx2:
                pack_per_expert_moe_shard({3: bad_extra}, [3, 3, 3], d / "o5.safetensors")
            self.assertIn("non-MoE", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
