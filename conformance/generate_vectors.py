#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic generator for `conformance/vectors/v1/` (positive L1/L2 + negative L3).

Uses Python 3.9+ stdlib only (no torch/GPU required). Total fixture footprint stays < 1 MB.
"""
from __future__ import annotations

import array
import hashlib
import json
import pathlib
import shutil
import struct
import sys
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UTQ_ROOT / "python"))
sys.path.insert(0, str(UTQ_ROOT / "reference"))

from utq.pack import (  # noqa: E402
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_FEATURE_RATE_1P0,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)
from utq_decode_ref import (  # noqa: E402
    decode_codes_and_wrot_bytes,
    embedding_lookup_f64,
    load_canonical_luts,
    ref_matvec_f64,
)


class _Lcg:
    """Simple deterministic 32-bit PRNG (portable across all Python versions)."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def u32(self) -> int:
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return self.state

    def f32_signed(self, scale: float = 0.5) -> float:
        v = ((self.u32() & 0xFFFF) / 32768.0 - 1.0) * scale
        return struct.unpack("<f", struct.pack("<f", v))[0]

    def f32_pos(self, lo: float = 0.05, hi: float = 0.35) -> float:
        v = lo + (hi - lo) * ((self.u32() & 0xFFFF) / 65535.0)
        return struct.unpack("<f", struct.pack("<f", v))[0]


def _u32_bytes(vals: list[int]) -> bytes:
    a = array.array("I", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _f32_bytes(vals: list[float]) -> bytes:
    a = array.array("f", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _base_meta(
    cb_map: dict[str, int],
    rate_map: dict[str, int],
    *,
    su_aliases: dict[str, str] | None = None,
    orig_shapes: dict[str, list[int]] | None = None,
    kind_map: dict[str, str] | None = None,
    tied_map: dict[str, bool] | None = None,
    min_ver: int = UTQ_MIN_READER_VERSION,
    req_feats: list[str] | None = None,
) -> dict[str, str]:
    m: dict[str, str] = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": str(min_ver),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "codebook_map_json": json.dumps(cb_map, separators=(",", ":")),
        "bpw_x2_map_json": json.dumps(rate_map, separators=(",", ":")),
    }
    if len(set(cb_map.values())) == 1:
        m["codebook_id"] = str(next(iter(cb_map.values())))
    if len(set(rate_map.values())) == 1:
        m["bpw_x2"] = str(next(iter(rate_map.values())))
    if su_aliases:
        m["signs_alias_json"] = json.dumps(su_aliases, separators=(",", ":"))
    if orig_shapes:
        m["orig_shapes_json"] = json.dumps(orig_shapes, separators=(",", ":"))
    if kind_map:
        m["kind_map_json"] = json.dumps(kind_map, separators=(",", ":"))
    if tied_map:
        m["tied_weights_json"] = json.dumps(tied_map, separators=(",", ":"))
    if req_feats:
        m["required_features_json"] = json.dumps(req_feats, separators=(",", ":"))
    return m


def _write_unaligned_safetensors(
    path: pathlib.Path, specs: list[TensorWriteSpec], metadata: dict[str, str]
) -> None:
    """Write a valid zero-gap safetensors file whose data_start is intentionally NOT 16 KB aligned."""
    hdr: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    off = 0
    chunks: list[bytes] = []
    for s in specs:
        raw = bytes(s.source)
        assert len(raw) == s.nbytes
        hdr[s.name] = {"dtype": s.dtype, "shape": list(s.shape), "data_offsets": [off, off + s.nbytes]}
        chunks.append(raw)
        off += s.nbytes
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    if (8 + len(raw_hdr)) % UTQ_ALIGN == 0:
        raw_hdr += b" "
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"".join(chunks))


def generate_all(out_root: pathlib.Path | None = None, *, rate_high: bool = False) -> dict[str, Any]:
    if rate_high and out_root is None:
        raise ValueError("Extended fixtures require a separate output directory")
    root = out_root or (UTQ_ROOT / "conformance" / "vectors" / "v1")
    if root.exists():
        shutil.rmtree(root)
    pos_dir = root / "positive"
    neg_dir = root / "negative"
    pos_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)

    luts = load_canonical_luts()
    positive_index: list[dict[str, Any]] = []
    negative_index: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1..16: All 16 canonical (cb_id, bpw_x2) pairs (dense 32x128, incl. additive 1.0 bpw)
    # ------------------------------------------------------------------
    valid_pairs = [(0, r) for r in range(2, 8)] + [(1, r) for r in range(8, 13)] + [(2, r) for r in range(8, 13)]
    if rate_high:
        valid_pairs.extend((c, r) for c in (1, 2) for r in range(13, 17))
    for idx, (cid, rx2) in enumerate(valid_pairs):
        rng = _Lcg(0x10000 + cid * 100 + rx2)
        name = f"pair_cb{cid}_r{rx2:02d}"
        pfx = "proj"
        N, K, nw = 32, 128, 4 * rx2
        tshape = [N // 32, K // 8, nw]
        tw_b = _u32_bytes([rng.u32() for _ in range((N // 32) * (K // 8) * nw)])
        sr_b = _f32_bytes([rng.f32_pos() for _ in range(N)])
        su_b = _u32_bytes([rng.u32() for _ in range(K // 32)])
        x_in = [rng.f32_signed() for _ in range(K)]

        shard_name = f"{name}.safetensors"
        pair_feats = ["lsb_ring", "packed_1bit_u32_signs", UTQ_FEATURE_RATE_1P0] if rx2 == 2 else None
        if rx2 >= 13:
            pair_feats = ["lsb_ring", "packed_1bit_u32_signs", "rate_high"]
        write_aligned_safetensors_streaming(
            pos_dir / shard_name,
            [
                TensorWriteSpec(f"{pfx}.trellis", "U32", tshape, tw_b),
                TensorWriteSpec(f"{pfx}.scales", "F32", [N], sr_b),
                TensorWriteSpec(f"{pfx}.signs", "U32", [K // 32], su_b),
            ],
            metadata=_base_meta({pfx: cid}, {pfx: rx2}, req_feats=pair_feats),
        )
        q_b, wrot_b = decode_codes_and_wrot_bytes(tw_b, tshape, sr_b, cid, luts=luts, use_numpy=False)
        y_ref = ref_matvec_f64(tw_b, tshape, sr_b, su_b, [K // 32], cid, x_in, luts=luts, use_numpy=False)
        vec = {
            "id": name,
            "shard": shard_name,
            "aligned_16kb": True,
            "tensors": [
                {
                    "prefix": pfx,
                    "kind": "dense",
                    "bpw_x2": rx2,
                    "codebook_id": cid,
                    "padded_shape": [N, K],
                    "orig_shape": None,
                    "l1_q_i8_sha256": hashlib.sha256(q_b).hexdigest(),
                    "l1_w_rot_f32_sha256": hashlib.sha256(wrot_b).hexdigest(),
                    "l2_x_f32": x_in,
                    "l2_y_ref_f64": y_ref,
                    "rtol": 1e-4,
                    "atol": 1e-5,
                }
            ],
        }
        (pos_dir / f"{name}.json").write_text(json.dumps(vec, indent=2) + "\n", encoding="utf-8")
        positive_index.append({"id": name, "json": f"positive/{name}.json", "shard": f"positive/{shard_name}"})

    # ------------------------------------------------------------------
    # 16: Non-aligned padded orig_shape [45, 190] -> padded [64, 256]
    # ------------------------------------------------------------------
    rng = _Lcg(0x20001)
    name = "edge_padded_orig_shape"
    pfx, cid, rx2 = "model.layers.0.mlp.odd_proj", 2, 9
    orig_N, orig_K, pad_N, pad_K = 45, 190, 64, 256
    nw = 4 * rx2
    tshape = [pad_N // 32, pad_K // 8, nw]
    tw_b = _u32_bytes([rng.u32() for _ in range((pad_N // 32) * (pad_K // 8) * nw)])
    sr_vals = [rng.f32_pos() if r < orig_N else 0.0 for r in range(pad_N)]
    sr_b = _f32_bytes(sr_vals)
    su_b = _u32_bytes([rng.u32() for _ in range(pad_K // 32)])
    x_in = [rng.f32_signed() for _ in range(orig_K)]
    shard_name = f"{name}.safetensors"
    write_aligned_safetensors_streaming(
        pos_dir / shard_name,
        [
            TensorWriteSpec(f"{pfx}.trellis", "U32", tshape, tw_b),
            TensorWriteSpec(f"{pfx}.scales", "F32", [pad_N], sr_b),
            TensorWriteSpec(f"{pfx}.signs", "U32", [pad_K // 32], su_b),
        ],
        metadata=_base_meta({pfx: cid}, {pfx: rx2}, orig_shapes={pfx: [orig_N, orig_K]}),
    )
    q_b, wrot_b = decode_codes_and_wrot_bytes(tw_b, tshape, sr_b, cid, luts=luts, use_numpy=False)
    y_ref = ref_matvec_f64(
        tw_b, tshape, sr_b, su_b, [pad_K // 32], cid, x_in, orig_shape=[orig_N, orig_K], luts=luts, use_numpy=False
    )
    vec = {
        "id": name,
        "shard": shard_name,
        "aligned_16kb": True,
        "tensors": [
            {
                "prefix": pfx,
                "kind": "dense",
                "bpw_x2": rx2,
                "codebook_id": cid,
                "padded_shape": [pad_N, pad_K],
                "orig_shape": [orig_N, orig_K],
                "l1_q_i8_sha256": hashlib.sha256(q_b).hexdigest(),
                "l1_w_rot_f32_sha256": hashlib.sha256(wrot_b).hexdigest(),
                "l2_x_f32": x_in,
                "l2_y_ref_f64": y_ref,
                "rtol": 1e-4,
                "atol": 1e-5,
            }
        ],
    }
    (pos_dir / f"{name}.json").write_text(json.dumps(vec, indent=2) + "\n", encoding="utf-8")
    positive_index.append({"id": name, "json": f"positive/{name}.json", "shard": f"positive/{shard_name}"})

    # ------------------------------------------------------------------
    # 17: signs_alias pair (q_proj owns signs, k_proj aliases q_proj.signs)
    # ------------------------------------------------------------------
    rng = _Lcg(0x20002)
    name = "edge_signs_alias_pair"
    pq, pk = "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"
    cid, rx2 = 2, 8
    N, K, nw = 32, 128, 4 * rx2
    tshape = [N // 32, K // 8, nw]
    tw_q = _u32_bytes([rng.u32() for _ in range((N // 32) * (K // 8) * nw)])
    tw_k = _u32_bytes([rng.u32() for _ in range((N // 32) * (K // 8) * nw)])
    sr_q = _f32_bytes([rng.f32_pos() for _ in range(N)])
    sr_k = _f32_bytes([rng.f32_pos() for _ in range(N)])
    su_b = _u32_bytes([rng.u32() for _ in range(K // 32)])
    x_in = [rng.f32_signed() for _ in range(K)]
    shard_name = f"{name}.safetensors"
    write_aligned_safetensors_streaming(
        pos_dir / shard_name,
        [
            TensorWriteSpec(f"{pq}.trellis", "U32", tshape, tw_q),
            TensorWriteSpec(f"{pq}.scales", "F32", [N], sr_q),
            TensorWriteSpec(f"{pq}.signs", "U32", [K // 32], su_b),
            TensorWriteSpec(f"{pk}.trellis", "U32", tshape, tw_k),
            TensorWriteSpec(f"{pk}.scales", "F32", [N], sr_k),
        ],
        metadata=_base_meta({pq: cid, pk: cid}, {pq: rx2, pk: rx2}, su_aliases={pk: f"{pq}.signs"}),
    )
    t_entries = []
    for pfx_i, tw_i, sr_i, alias_i in ((pq, tw_q, sr_q, None), (pk, tw_k, sr_k, f"{pq}.signs")):
        qb, wb = decode_codes_and_wrot_bytes(tw_i, tshape, sr_i, cid, luts=luts, use_numpy=False)
        yr = ref_matvec_f64(tw_i, tshape, sr_i, su_b, [K // 32], cid, x_in, luts=luts, use_numpy=False)
        t_entries.append({
            "prefix": pfx_i,
            "kind": "dense",
            "bpw_x2": rx2,
            "codebook_id": cid,
            "padded_shape": [N, K],
            "orig_shape": None,
            "signs_alias": alias_i,
            "l1_q_i8_sha256": hashlib.sha256(qb).hexdigest(),
            "l1_w_rot_f32_sha256": hashlib.sha256(wb).hexdigest(),
            "l2_x_f32": x_in,
            "l2_y_ref_f64": yr,
            "rtol": 1e-4,
            "atol": 1e-5,
        })
    vec = {"id": name, "shard": shard_name, "aligned_16kb": True, "tensors": t_entries}
    (pos_dir / f"{name}.json").write_text(json.dumps(vec, indent=2) + "\n", encoding="utf-8")
    positive_index.append({"id": name, "json": f"positive/{name}.json", "shard": f"positive/{shard_name}"})

    # ------------------------------------------------------------------
    # 18: Stacked MoE (E=4, N=32, K=128) with shared signs + alias + per-expert signs
    # ------------------------------------------------------------------
    rng = _Lcg(0x20003)
    name = "edge_moe_e4"
    E, N, K, cid, rx2 = 4, 32, 128, 0, 5
    nw = 4 * rx2
    tshape = [E, N // 32, K // 8, nw]
    pg = "model.layers.0.mlp.experts.gate_proj"
    pu = "model.layers.0.mlp.experts.up_proj"
    pd = "model.layers.0.mlp.experts.down_proj"
    tw_g = _u32_bytes([rng.u32() for _ in range(E * (N // 32) * (K // 8) * nw)])
    tw_u = _u32_bytes([rng.u32() for _ in range(E * (N // 32) * (K // 8) * nw)])
    tw_d = _u32_bytes([rng.u32() for _ in range(E * (N // 32) * (K // 8) * nw)])
    sr_g = _f32_bytes([rng.f32_pos() for _ in range(E * N)])
    sr_u = _f32_bytes([rng.f32_pos() for _ in range(E * N)])
    sr_d = _f32_bytes([rng.f32_pos() for _ in range(E * N)])
    su_shared = _u32_bytes([rng.u32() for _ in range(K // 32)])
    su_per_e = _u32_bytes([rng.u32() for _ in range(E * (K // 32))])
    x_in = [rng.f32_signed() for _ in range(K)]
    shard_name = f"{name}.safetensors"
    write_aligned_safetensors_streaming(
        pos_dir / shard_name,
        [
            TensorWriteSpec(f"{pg}.trellis", "U32", tshape, tw_g),
            TensorWriteSpec(f"{pg}.scales", "F32", [E, N], sr_g),
            TensorWriteSpec(f"{pg}.signs", "U32", [K // 32], su_shared),
            TensorWriteSpec(f"{pu}.trellis", "U32", tshape, tw_u),
            TensorWriteSpec(f"{pu}.scales", "F32", [E, N], sr_u),
            TensorWriteSpec(f"{pd}.trellis", "U32", tshape, tw_d),
            TensorWriteSpec(f"{pd}.scales", "F32", [E, N], sr_d),
            TensorWriteSpec(f"{pd}.signs", "U32", [E, K // 32], su_per_e),
        ],
        metadata=_base_meta(
            {pg: cid, pu: cid, pd: cid},
            {pg: rx2, pu: rx2, pd: rx2},
            su_aliases={pu: f"{pg}.signs"},
            kind_map={pg: "moe", pu: "moe", pd: "moe"},
        ),
    )
    moe_entries = []
    for pfx_i, tw_i, sr_i, su_i, su_sh_i, alias_i in (
        (pg, tw_g, sr_g, su_shared, [K // 32], None),
        (pu, tw_u, sr_u, su_shared, [K // 32], f"{pg}.signs"),
        (pd, tw_d, sr_d, su_per_e, [E, K // 32], None),
    ):
        qb, wb = decode_codes_and_wrot_bytes(tw_i, tshape, sr_i, cid, luts=luts, use_numpy=False)
        y_by_e = [
            ref_matvec_f64(tw_i, tshape, sr_i, su_i, su_sh_i, cid, x_in, expert_idx=e, luts=luts, use_numpy=False)
            for e in range(E)
        ]
        moe_entries.append({
            "prefix": pfx_i,
            "kind": "moe",
            "bpw_x2": rx2,
            "codebook_id": cid,
            "padded_shape": [E, N, K],
            "orig_shape": None,
            "signs_alias": alias_i,
            "l1_q_i8_sha256": hashlib.sha256(qb).hexdigest(),
            "l1_w_rot_f32_sha256": hashlib.sha256(wb).hexdigest(),
            "l2_x_f32": x_in,
            "l2_y_ref_f64_by_expert": y_by_e,
            "rtol": 1e-4,
            "atol": 1e-5,
        })
    vec = {"id": name, "shard": shard_name, "aligned_16kb": True, "tensors": moe_entries}
    (pos_dir / f"{name}.json").write_text(json.dumps(vec, indent=2) + "\n", encoding="utf-8")
    positive_index.append({"id": name, "json": f"positive/{name}.json", "shard": f"positive/{shard_name}"})

    # ------------------------------------------------------------------
    # 19: kind="embedding" + orig_shape=[50, 128] + tied_weights=true
    # ------------------------------------------------------------------
    rng = _Lcg(0x20004)
    name = "edge_embedding_tied"
    pfx, cid, rx2 = "model.embed_tokens", 2, 8
    orig_V, orig_D, pad_V, pad_D = 50, 128, 64, 128
    nw = 4 * rx2
    tshape = [pad_V // 32, pad_D // 8, nw]
    tw_b = _u32_bytes([rng.u32() for _ in range((pad_V // 32) * (pad_D // 8) * nw)])
    sr_b = _f32_bytes([rng.f32_pos() if r < orig_V else 0.0 for r in range(pad_V)])
    su_b = _u32_bytes([rng.u32() for _ in range(pad_D // 32)])
    token_ids = [0, 7, 31, 32, 49]
    x_in = [rng.f32_signed() for _ in range(orig_D)]
    shard_name = f"{name}.safetensors"
    write_aligned_safetensors_streaming(
        pos_dir / shard_name,
        [
            TensorWriteSpec(f"{pfx}.trellis", "U32", tshape, tw_b),
            TensorWriteSpec(f"{pfx}.scales", "F32", [pad_V], sr_b),
            TensorWriteSpec(f"{pfx}.signs", "U32", [pad_D // 32], su_b),
        ],
        metadata=_base_meta(
            {pfx: cid},
            {pfx: rx2},
            orig_shapes={pfx: [orig_V, orig_D]},
            kind_map={pfx: "embedding"},
            tied_map={pfx: True},
            req_feats=["lsb_ring", "packed_1bit_u32_signs", "embedding", "tied_weights"],
        ),
    )
    q_b, wrot_b = decode_codes_and_wrot_bytes(tw_b, tshape, sr_b, cid, luts=luts, use_numpy=False)
    emb_ref = embedding_lookup_f64(
        tw_b, tshape, sr_b, su_b, [pad_D // 32], cid, token_ids, orig_shape=[orig_V, orig_D], luts=luts, use_numpy=False
    )
    tied_y_ref = ref_matvec_f64(
        tw_b, tshape, sr_b, su_b, [pad_D // 32], cid, x_in, orig_shape=[orig_V, orig_D], luts=luts, use_numpy=False
    )
    vec = {
        "id": name,
        "shard": shard_name,
        "aligned_16kb": True,
        "tensors": [
            {
                "prefix": pfx,
                "kind": "embedding",
                "tied_weights": True,
                "bpw_x2": rx2,
                "codebook_id": cid,
                "padded_shape": [pad_V, pad_D],
                "orig_shape": [orig_V, orig_D],
                "l1_q_i8_sha256": hashlib.sha256(q_b).hexdigest(),
                "l1_w_rot_f32_sha256": hashlib.sha256(wrot_b).hexdigest(),
                "l2_token_ids": token_ids,
                "l2_embed_ref_f64": emb_ref,
                "l2_x_f32": x_in,
                "l2_y_ref_f64": tied_y_ref,
                "rtol": 1e-4,
                "atol": 1e-5,
            }
        ],
    }
    (pos_dir / f"{name}.json").write_text(json.dumps(vec, indent=2) + "\n", encoding="utf-8")
    positive_index.append({"id": name, "json": f"positive/{name}.json", "shard": f"positive/{shard_name}"})

    # ------------------------------------------------------------------
    # 20: Unaligned reader compatibility vector (valid utq.v1, NOT 16 KB aligned)
    # ------------------------------------------------------------------
    rng = _Lcg(0x20005)
    name = "edge_unaligned_reader"
    pfx, cid, rx2 = "proj", 0, 6
    N, K, nw = 32, 128, 4 * rx2
    tshape = [N // 32, K // 8, nw]
    tw_b = _u32_bytes([rng.u32() for _ in range((N // 32) * (K // 8) * nw)])
    sr_b = _f32_bytes([rng.f32_pos() for _ in range(N)])
    su_b = _u32_bytes([rng.u32() for _ in range(K // 32)])
    x_in = [rng.f32_signed() for _ in range(K)]
    shard_name = f"{name}.safetensors"
    _write_unaligned_safetensors(
        pos_dir / shard_name,
        [
            TensorWriteSpec(f"{pfx}.trellis", "U32", tshape, tw_b),
            TensorWriteSpec(f"{pfx}.scales", "F32", [N], sr_b),
            TensorWriteSpec(f"{pfx}.signs", "U32", [K // 32], su_b),
        ],
        metadata=_base_meta({pfx: cid}, {pfx: rx2}),
    )
    q_b, wrot_b = decode_codes_and_wrot_bytes(tw_b, tshape, sr_b, cid, luts=luts, use_numpy=False)
    y_ref = ref_matvec_f64(tw_b, tshape, sr_b, su_b, [K // 32], cid, x_in, luts=luts, use_numpy=False)
    vec = {
        "id": name,
        "shard": shard_name,
        "aligned_16kb": False,
        "tensors": [
            {
                "prefix": pfx,
                "kind": "dense",
                "bpw_x2": rx2,
                "codebook_id": cid,
                "padded_shape": [N, K],
                "orig_shape": None,
                "l1_q_i8_sha256": hashlib.sha256(q_b).hexdigest(),
                "l1_w_rot_f32_sha256": hashlib.sha256(wrot_b).hexdigest(),
                "l2_x_f32": x_in,
                "l2_y_ref_f64": y_ref,
                "rtol": 1e-4,
                "atol": 1e-5,
            }
        ],
    }
    (pos_dir / f"{name}.json").write_text(json.dumps(vec, indent=2) + "\n", encoding="utf-8")
    positive_index.append({"id": name, "json": f"positive/{name}.json", "shard": f"positive/{shard_name}"})

    # ------------------------------------------------------------------
    # Negative vectors (conformant readers MUST reject 100%)
    # ------------------------------------------------------------------
    def _small_specs(rx2_n: int, include_su: bool = True) -> list[TensorWriteSpec]:
        nw_n = 4 * rx2_n
        out = [
            TensorWriteSpec("proj.trellis", "U32", [1, 16, nw_n], b"\x11" * (1 * 16 * nw_n * 4)),
            TensorWriteSpec("proj.scales", "F32", [32], _f32_bytes([0.1] * 32)),
        ]
        if include_su:
            out.append(TensorWriteSpec("proj.signs", "U32", [4], b"\x55" * 16))
        return out

    # N1: unknown codebook_id = 3
    n1 = "neg_unknown_cb_id.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n1, _small_specs(8), metadata=_base_meta({"proj": 3}, {"proj": 8})
    )
    negative_index.append({"id": "neg_unknown_cb_id", "path": f"negative/{n1}", "kind": "shard", "reason": "unknown cb_id=3"})

    # N2: invalid bpw_x2 = 1
    n2 = "neg_bpw_x2_1.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n2, _small_specs(1), metadata=_base_meta({"proj": 0}, {"proj": 1})
    )
    negative_index.append({"id": "neg_bpw_x2_1", "path": f"negative/{n2}", "kind": "shard", "reason": "bpw_x2=1 < 2"})

    # N3: frozen negative fixture lacks the mandatory rate_high feature
    n3 = "neg_bpw_x2_13.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n3, _small_specs(13), metadata=_base_meta({"proj": 2}, {"proj": 13})
    )
    negative_index.append({"id": "neg_bpw_x2_13", "path": f"negative/{n3}", "kind": "shard", "reason": "bpw_x2=13 > 12"})

    # N4: invalid (bpw_x2=5, cb_id=2) pairing
    n4 = "neg_invalid_pair_r5_cb2.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n4, _small_specs(5), metadata=_base_meta({"proj": 2}, {"proj": 5})
    )
    negative_index.append({"id": "neg_invalid_pair_r5_cb2", "path": f"negative/{n4}", "kind": "shard", "reason": "invalid (bpw_x2=5, cb=2)"})

    def _make_valid_overlay_dir(dpath: pathlib.Path) -> pathlib.Path:
        """Create a 100% spec-valid overlay dir (including pinned base_revision & base_manifest_sha256)."""
        dpath.mkdir(parents=True, exist_ok=True)
        shard_p = dpath / "model-utq-L000.safetensors"
        write_aligned_safetensors_streaming(
            shard_p,
            _small_specs(5),
            metadata=_base_meta({"proj": 0}, {"proj": 5}, min_ver=1),
        )
        finalize_utq_dir(
            dpath,
            expected_layers=[0],
            require_license=False,
            base_revision="sha256:0123456789abcdef",
            extra_config={"base_manifest_sha256": "0" * 64},
        )
        (dpath / "utq_quant_summary.json").unlink(missing_ok=True)
        return shard_p

    # N5: manifest-only min_reader_version = 99 (underlying shard stays 100% valid!)
    n5_dir = neg_dir / "neg_min_reader_version_99"
    _make_valid_overlay_dir(n5_dir)
    cfg5 = json.loads((n5_dir / "utq_config.json").read_text(encoding="utf-8"))
    cfg5["min_reader_version"] = 99
    (n5_dir / "utq_config.json").write_text(json.dumps(cfg5, indent=2) + "\n", encoding="utf-8")
    negative_index.append({
        "id": "neg_min_reader_version_99",
        "path": "negative/neg_min_reader_version_99",
        "shard": "negative/neg_min_reader_version_99/model-utq-L000.safetensors",
        "kind": "dir",
        "shard_valid": True,
        "reason": "manifest-only unsupported min_reader_version=99 (shard valid)",
    })

    # N6: truncated payload
    n6 = "neg_truncated_payload.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n6, _small_specs(5), metadata=_base_meta({"proj": 0}, {"proj": 5})
    )
    raw6 = (neg_dir / n6).read_bytes()
    (neg_dir / n6).write_bytes(raw6[:-16])
    negative_index.append({"id": "neg_truncated_payload", "path": f"negative/{n6}", "kind": "shard", "reason": "truncated payload (-16 bytes)"})

    # N7: broken signs_alias
    n7 = "neg_broken_signs_alias.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n7,
        _small_specs(5, include_su=False),
        metadata=_base_meta({"proj": 0}, {"proj": 5}, su_aliases={"proj": "missing_owner.signs"}),
    )
    negative_index.append({"id": "neg_broken_signs_alias", "path": f"negative/{n7}", "kind": "shard", "reason": "broken signs_alias target"})

    # N8: manifest-only unknown mandatory feature in required_features (underlying shard stays 100% valid!)
    n8_dir = neg_dir / "neg_unknown_required_feature"
    _make_valid_overlay_dir(n8_dir)
    cfg8 = json.loads((n8_dir / "utq_config.json").read_text(encoding="utf-8"))
    cfg8["required_features"] = ["lsb_ring", "unknown_mandatory_v9"]
    (n8_dir / "utq_config.json").write_text(json.dumps(cfg8, indent=2) + "\n", encoding="utf-8")
    negative_index.append({
        "id": "neg_unknown_required_feature",
        "path": "negative/neg_unknown_required_feature",
        "shard": "negative/neg_unknown_required_feature/model-utq-L000.safetensors",
        "kind": "dir",
        "shard_valid": True,
        "reason": "manifest-only unknown mandatory required_features entry (shard valid)",
    })

    # N9: shard-level min_reader_version = 99
    n9 = "neg_shard_min_reader_version_99.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n9, _small_specs(5), metadata=_base_meta({"proj": 0}, {"proj": 5}, min_ver=99)
    )
    negative_index.append({"id": "neg_shard_min_reader_version_99", "path": f"negative/{n9}", "kind": "shard", "reason": "shard-level unsupported min_reader_version=99"})

    # N10: shard-level unknown required_features_json
    n10 = "neg_shard_unknown_required_feature.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n10,
        _small_specs(5),
        metadata=_base_meta({"proj": 0}, {"proj": 5}, req_feats=["lsb_ring", "unknown_mandatory_v9"]),
    )
    negative_index.append({"id": "neg_shard_unknown_required_feature", "path": f"negative/{n10}", "kind": "shard", "reason": "shard-level unknown required_features_json"})

    # N11: signs_alias targeting wrong-dtype tensor (F32 scales instead of U32)
    n11 = "neg_signs_alias_wrong_dtype.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n11,
        _small_specs(5, include_su=False),
        metadata=_base_meta({"proj": 0}, {"proj": 5}, su_aliases={"proj": "proj.scales"}),
    )
    negative_index.append({"id": "neg_signs_alias_wrong_dtype", "path": f"negative/{n11}", "kind": "shard", "reason": "signs_alias points to F32 tensor"})

    # N12: out-of-range orig_shape ([33, 128] > padded [32, 128])
    n12 = "neg_orig_shape_oob.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n12,
        _small_specs(5),
        metadata=_base_meta({"proj": 0}, {"proj": 5}, orig_shapes={"proj": [33, 128]}),
    )
    negative_index.append({"id": "neg_orig_shape_oob", "path": f"negative/{n12}", "kind": "shard", "reason": "orig_shape [33, 128] exceeds padded [32, 128]"})

    # N13: codebook_id vs codebook_map_json conflict (scalar cb=2 vs map cb=1 on bpw_x2=8)
    n13 = "neg_codebook_map_conflict.safetensors"
    m13 = _base_meta({"proj": 1}, {"proj": 8})
    m13["codebook_id"] = "2"
    write_aligned_safetensors_streaming(neg_dir / n13, _small_specs(8), metadata=m13)
    negative_index.append({"id": "neg_codebook_map_conflict", "path": f"negative/{n13}", "kind": "shard", "reason": "codebook_id=2 conflicts with codebook_map_json={proj:1}"})

    # N14: shard scalar bpw_x2 contradicts trellis width (bpw_x2=6 on bpw_x2=5 trellis)
    n14 = "neg_bpw_x2_mismatch.safetensors"
    m14 = _base_meta({"proj": 0}, {"proj": 5})
    m14["bpw_x2"] = "6"
    write_aligned_safetensors_streaming(neg_dir / n14, _small_specs(5), metadata=m14)
    negative_index.append({"id": "neg_bpw_x2_mismatch", "path": f"negative/{n14}", "kind": "shard", "reason": "shard bpw_x2=6 contradicts trellis width bpw_x2=5"})

    # N15: shard path traversal in utq_config.json (manifest-only, shard valid)
    n15_dir = neg_dir / "neg_path_traversal"
    _make_valid_overlay_dir(n15_dir)
    cfg15 = json.loads((n15_dir / "utq_config.json").read_text(encoding="utf-8"))
    cfg15["tensors"]["proj"]["shard"] = "../escape.safetensors"
    (n15_dir / "utq_config.json").write_text(json.dumps(cfg15, indent=2) + "\n", encoding="utf-8")
    negative_index.append({
        "id": "neg_path_traversal",
        "path": "negative/neg_path_traversal",
        "shard": "negative/neg_path_traversal/model-utq-L000.safetensors",
        "kind": "dir",
        "shard_valid": True,
        "reason": "shard path traversal (../escape.safetensors) in manifest",
    })

    # N16: invalid frozen ABI flag (rot_out=true) in utq_config.json (manifest-only, shard valid)
    n16_dir = neg_dir / "neg_invalid_abi_flags"
    _make_valid_overlay_dir(n16_dir)
    cfg16 = json.loads((n16_dir / "utq_config.json").read_text(encoding="utf-8"))
    cfg16["rot_out"] = True
    (n16_dir / "utq_config.json").write_text(json.dumps(cfg16, indent=2) + "\n", encoding="utf-8")
    negative_index.append({
        "id": "neg_invalid_abi_flags",
        "path": "negative/neg_invalid_abi_flags",
        "shard": "negative/neg_invalid_abi_flags/model-utq-L000.safetensors",
        "kind": "dir",
        "shard_valid": True,
        "reason": "unsupported rot_out=true in utq_config.json",
    })

    # N17: invalid (bpw_x2=2, cb_id=1) pairing
    n17 = "neg_invalid_pair_r2_cb1.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n17, _small_specs(2), metadata=_base_meta({"proj": 1}, {"proj": 2})
    )
    negative_index.append({
        "id": "neg_invalid_pair_r2_cb1",
        "path": f"negative/{n17}",
        "kind": "shard",
        "reason": "invalid (bpw_x2=2, cb=1)",
    })

    # N18: invalid (bpw_x2=2, cb_id=2) pairing
    n18 = "neg_invalid_pair_r2_cb2.safetensors"
    write_aligned_safetensors_streaming(
        neg_dir / n18, _small_specs(2), metadata=_base_meta({"proj": 2}, {"proj": 2})
    )
    negative_index.append({
        "id": "neg_invalid_pair_r2_cb2",
        "path": f"negative/{n18}",
        "kind": "shard",
        "reason": "invalid (bpw_x2=2, cb=2)",
    })

    manifest = {
        "schema_version": "utq.conformance.v1",
        "format_version": "utq.v1",
        "min_reader_version": UTQ_MIN_READER_VERSION,
        "positive_count": len(positive_index),
        "negative_count": len(negative_index),
        "positive": positive_index,
        "negative": negative_index,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate_all()
    root = UTQ_ROOT / "conformance" / "vectors" / "v1"
    tot = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print(
        f"Generated utq.v1 conformance vectors -> {root} "
        f"(positive={m['positive_count']}, negative={m['negative_count']}, total={tot / 1024:.1f} KiB)"
    )
