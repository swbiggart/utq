# SPDX-License-Identifier: Apache-2.0
"""Cryptographic per-expert identity proofs, local delta read plans, and byte accounting."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import struct
from typing import Any

from .._core.compat import check_sources_compatible, shard_compat_fingerprint_from_header
from .._core.paths import read_safetensors_header
from ..pack import decode_u8_b64
from ..pack.constants import encoder_tags_equivalent
from ..pack.verify_per_expert import read_per_expert_tables
from ._helpers import (
    _HEX64_RX, _mixed_hessian_fingerprint, _needed_sources_for_layer,
    _verify_declared_wfp, _verify_shard_tensor_layer_binding,
)
from ._local_base import LocalCheckpointInfo

EXPERT_HASH_MAGIC = b"UTQEH01\x00"


def expert_payload_sha256(
    lkey: str,
    proj_prefix: str,
    expert_idx: int,
    bpw_x2: int,
    codebook_id: int,
    trellis_bytes: bytes,
    scale_bytes: bytes,
    signs_bytes: bytes,
) -> bytes:
    """Return canonical 32-byte SHA-256 digest binding an expert's descriptor and raw payload bytes."""
    h = hashlib.sha256()
    h.update(b"utq.expert.v1\x00")
    h.update(str(lkey).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(proj_prefix).encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<IBB", int(expert_idx), int(bpw_x2), int(codebook_id)))
    h.update(struct.pack("<QQQ", len(trellis_bytes), len(scale_bytes), len(signs_bytes)))
    h.update(trellis_bytes)
    h.update(scale_bytes)
    h.update(signs_bytes)
    return h.digest()


def encode_expert_hash_sidecar(
    records: list[tuple[str, str, int, int, int, bytes]],
) -> bytes:
    """Serialize `(source_shard_sha256, proj_prefix, expert_idx, bpw_x2, codebook_id, digest32)`."""
    out = bytearray(EXPERT_HASH_MAGIC)
    out.extend(struct.pack("<I", len(records)))
    for sha_hex, pfx, e_idx, rx2, cb_id, dig in records:
        sha_b = bytes.fromhex(str(sha_hex).lower())
        if len(sha_b) != 32:
            raise ValueError(f"Invalid 32-byte shard SHA-256: {sha_hex!r}")
        if len(dig) != 32:
            raise ValueError(f"Invalid 32-byte expert digest for {pfx}[{e_idx}]")
        pfx_b = str(pfx).encode("utf-8")
        if len(pfx_b) > 65535:
            raise ValueError(f"Projection prefix too long: {pfx!r}")
        out.extend(sha_b)
        out.extend(struct.pack("<HIBB", len(pfx_b), int(e_idx), int(rx2), int(cb_id)))
        out.extend(pfx_b)
        out.extend(dig)
    return bytes(out)


def load_expert_hash_sidecar(
    raw_or_path: bytes | str | pathlib.Path,
    *,
    expected_sha256: str | None = None,
) -> dict[tuple[str, str, int, int, int], bytes]:
    """Load and validate a pinned `utq_expert_hashes.bin` sidecar."""
    if isinstance(raw_or_path, (bytes, bytearray)):
        raw = bytes(raw_or_path)
    else:
        raw = pathlib.Path(raw_or_path).expanduser().read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != str(expected_sha256).lower():
            raise ValueError(
                f"Expert hash sidecar SHA-256 mismatch ({actual} != expected {expected_sha256})"
            )
    if len(raw) < 12 or raw[:8] != EXPERT_HASH_MAGIC:
        raise ValueError("Invalid expert hash sidecar magic (expected UTQEH01)")
    (count,) = struct.unpack_from("<I", raw, 8)
    pos = 12
    table: dict[tuple[str, str, int, int, int], bytes] = {}
    for _ in range(count):
        if pos + 40 > len(raw):
            raise ValueError("Truncated expert hash sidecar record header")
        sha_hex = raw[pos : pos + 32].hex()
        pos += 32
        pfx_len, e_idx, rx2, cb_id = struct.unpack_from("<HIBB", raw, pos)
        pos += 8
        if pos + pfx_len + 32 > len(raw):
            raise ValueError("Truncated expert hash sidecar record payload")
        pfx = raw[pos : pos + pfx_len].decode("utf-8")
        pos += pfx_len
        dig = raw[pos : pos + 32]
        pos += 32
        key = (sha_hex, pfx, int(e_idx), int(rx2), int(cb_id))
        if key in table:
            raise ValueError(f"Duplicate expert hash sidecar entry for {key}")
        table[key] = dig
    if pos != len(raw):
        raise ValueError(f"Trailing {len(raw) - pos} bytes in expert hash sidecar")
    return table


@dataclasses.dataclass(frozen=True)
class LocalProjectionLayout:
    """Normalized local per-expert byte layout for one 4D uniform or 1D flat routed projection."""

    proj_prefix: str
    is_flat: bool
    num_experts: int
    n_rt: int
    n_cb: int
    n_dim: int
    unit_bytes: int
    trellis_base: int
    scales_base: int
    signs_key: str
    signs_bytes: bytes
    rates: tuple[int, ...]
    codebooks: tuple[int, ...]
    trellis_offsets: tuple[int, ...]


def read_local_projection_layouts(
    shard_path: pathlib.Path,
    lkey: str,
) -> tuple[dict[str, Any], int, dict[str, LocalProjectionLayout], int]:
    """Parse all routed MoE projections (4D uniform or 1D flat) and count colocated 3D dense bytes."""
    hdr, dstart, _ = read_safetensors_header(shard_path)
    meta = dict(hdr.get("__metadata__", {}) or {})
    su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
    rate_map = json.loads(meta.get("bpw_x2_map_json", "{}"))
    cb_map = json.loads(meta.get("codebook_map_json", "{}"))
    default_cb = int(meta.get("codebook_id", 0))

    routed: dict[str, LocalProjectionLayout] = {}
    dense_bytes = 0
    seen_dense_su: set[str] = set()

    with shard_path.open("rb") as f:
        def _read_tensor(k: str) -> bytes:
            o0, o1 = int(hdr[k]["data_offsets"][0]), int(hdr[k]["data_offsets"][1])
            f.seek(dstart + o0)
            buf = f.read(o1 - o0)
            if len(buf) != o1 - o0:
                raise ValueError(f"Short read on local tensor {k} in {shard_path}")
            return buf

        for k, v in sorted(hdr.items()):
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            if k.endswith(".trellis") and len(v.get("shape") or ()) == 3:
                dpfx = k[: -len(".trellis")]
                o0, o1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
                dense_bytes += o1 - o0
                sc_info = hdr.get(f"{dpfx}.scales")
                if isinstance(sc_info, dict):
                    dense_bytes += int(sc_info["data_offsets"][1]) - int(sc_info["data_offsets"][0])
                su_k = f"{dpfx}.signs" if f"{dpfx}.signs" in hdr else su_aliases.get(dpfx)
                if su_k and su_k in hdr and su_k not in seen_dense_su:
                    seen_dense_su.add(su_k)
                    dense_bytes += int(hdr[su_k]["data_offsets"][1]) - int(hdr[su_k]["data_offsets"][0])
                continue

            if k.endswith(".trellis") and len(v.get("shape") or ()) == 4:
                pfx = k[: -len(".trellis")]
                e_dim, n_rt, n_cb, w4 = [int(d) for d in v["shape"]]
                if w4 % 4 != 0:
                    raise ValueError(f"Layer {lkey} {pfx}: invalid trellis width {w4}")
                rx2 = int(rate_map.get(pfx, w4 // 4))
                if rx2 * 4 != w4:
                    raise ValueError(f"Layer {lkey} {pfx}: bpw_x2={rx2} mismatches shape width {w4}")
                cb_id = int(cb_map.get(pfx, default_cb))
                sr_info = hdr[f"{pfx}.scales"]
                sr_sh = [int(d) for d in sr_info["shape"]]
                n_dim = sr_sh[1]
                if sr_sh[0] != e_dim or n_rt * 32 != n_dim:
                    raise ValueError(f"Layer {lkey} {pfx}: local geometry mismatch {v['shape']} vs {sr_sh}")
                su_key = f"{pfx}.signs" if f"{pfx}.signs" in hdr else su_aliases.get(pfx)
                if not su_key or su_key not in hdr:
                    raise KeyError(f"Layer {lkey} {pfx}: missing local signs tensor")
                su_bytes = _read_tensor(su_key)
                unit_b = n_rt * n_cb * 16
                exp_b = unit_b * rx2
                tw_offs = v["data_offsets"]
                if int(tw_offs[1]) - int(tw_offs[0]) != e_dim * exp_b:
                    raise ValueError(f"Layer {lkey} {pfx}: local 4D trellis byte length mismatch")
                offs = tuple(e * exp_b for e in range(e_dim + 1))
                routed[pfx] = LocalProjectionLayout(
                    proj_prefix=pfx, is_flat=False, num_experts=e_dim, n_rt=n_rt, n_cb=n_cb,
                    n_dim=n_dim, unit_bytes=unit_b, trellis_base=dstart + int(tw_offs[0]),
                    scales_base=dstart + int(sr_info["data_offsets"][0]),
                    signs_key=su_key, signs_bytes=su_bytes,
                    rates=(rx2,) * e_dim, codebooks=(cb_id,) * e_dim, trellis_offsets=offs,
                )
            elif k.endswith(".trellis_flat"):
                pfx = k[: -len(".trellis_flat")]
                rates_list, cbs_list = read_per_expert_tables(shard_path, hdr, dstart, pfx)
                e_dim = len(rates_list)
                sr_info = hdr[f"{pfx}.scales"]
                sr_sh = [int(d) for d in sr_info["shape"]]
                n_dim = sr_sh[1]
                if sr_sh[0] != e_dim or n_dim % 32 != 0:
                    raise ValueError(f"Layer {lkey} {pfx}: local flat scales shape invalid: {sr_sh}")
                su_key = f"{pfx}.signs" if f"{pfx}.signs" in hdr else su_aliases.get(pfx)
                if not su_key or su_key not in hdr:
                    raise KeyError(f"Layer {lkey} {pfx}: missing local signs tensor for flat projection")
                su_bytes = _read_tensor(su_key)
                su_sh = [int(d) for d in hdr[su_key]["shape"]]
                k_dim = int(su_sh[-1]) * 32
                if k_dim % 8 != 0:
                    raise ValueError(f"Layer {lkey} {pfx}: invalid signs k_dim={k_dim}")
                n_rt, n_cb = n_dim // 32, k_dim // 8
                unit_b = n_rt * n_cb * 16
                offs_list = [0]
                for r in rates_list:
                    offs_list.append(offs_list[-1] + unit_b * int(r))
                tw_offs = v["data_offsets"]
                if int(tw_offs[1]) - int(tw_offs[0]) != offs_list[-1]:
                    raise ValueError(
                        f"Layer {lkey} {pfx}: local trellis_flat bytes {int(tw_offs[1]) - int(tw_offs[0])} "
                        f"!= expected {offs_list[-1]}"
                    )
                routed[pfx] = LocalProjectionLayout(
                    proj_prefix=pfx, is_flat=True, num_experts=e_dim, n_rt=n_rt, n_cb=n_cb,
                    n_dim=n_dim, unit_bytes=unit_b, trellis_base=dstart + int(tw_offs[0]),
                    scales_base=dstart + int(sr_info["data_offsets"][0]),
                    signs_key=su_key, signs_bytes=su_bytes,
                    rates=tuple(int(r) for r in rates_list),
                    codebooks=tuple(int(c) for c in cbs_list),
                    trellis_offsets=tuple(offs_list),
                )

    return hdr, dstart, routed, dense_bytes


@dataclasses.dataclass(frozen=True)
class ExpertLocalSlice:
    """Verified local file offsets for one reused expert (trellis + scales together)."""

    expert_idx: int
    trellis_offset: int
    trellis_len: int
    scales_offset: int
    scales_len: int


@dataclasses.dataclass(frozen=True)
class ProjectionReadPlan:
    """Immutable read plan for one routed projection in a layer."""

    role: str
    proj_prefix: str
    target_rates: tuple[int, ...]
    target_codebooks: tuple[int, ...]
    local_slices: dict[int, ExpertLocalSlice]
    remote_by_dk: dict[str, tuple[int, ...]]
    local_expert_bytes: int
    remote_delta_bytes: int
    reused_experts: int
    changed_experts: int
    unproven_experts: int


@dataclasses.dataclass(frozen=True)
class LayerReadPlan:
    """Immutable layer plan shared by `--dry-run --json` and execution."""

    lkey: str
    local_shard_path: pathlib.Path
    local_shard_sha: str
    whole_layer_hardlink: bool
    local_dense_bytes: int
    local_expert_bytes: int
    remote_delta_bytes: int
    reused_experts: int
    changed_experts: int
    unproven_experts: int
    projections: dict[str, ProjectionReadPlan]


def _normalize_target_assignments(
    layer_spec: dict[str, Any],
    sources: dict[str, dict[str, Any]],
    lkey: str,
    role_to_pfx: dict[str, str],
    e_dim: int,
) -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Normalize `whole_layer`, `per_projection`, or `per_expert` into per-role `(rates, codebooks)`."""
    mode = str(layer_spec["mode"])
    out: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    if mode == "whole_layer":
        dk = str(layer_spec["source"])
        rx2, cb = int(sources[dk]["bpw_x2"]), int(sources[dk]["codebook_id"])
        for role in sorted(role_to_pfx):
            out[role] = ((rx2,) * e_dim, (cb,) * e_dim)
        return out
    pmap = layer_spec["projections"]
    for role in sorted(role_to_pfx):
        pspec = pmap[role]
        if isinstance(pspec, str):
            rx2, cb = int(sources[pspec]["bpw_x2"]), int(sources[pspec]["codebook_id"])
            out[role] = ((rx2,) * e_dim, (cb,) * e_dim)
        else:
            rates = tuple(int(x) for x in decode_u8_b64(pspec["expert_bpw_x2_b64"], expected_len=e_dim))
            cbs = tuple(int(x) for x in decode_u8_b64(pspec["expert_codebook_id_b64"], expected_len=e_dim))
            out[role] = (rates, cbs)
    return out


def declared_source_prov_field(sources: dict[str, dict[str, Any]], dk: str, lkey: str, field: str) -> str:
    """Return normalized non-whitespace declared provenance value (`encoder_tag` / `hessian_fingerprint`)."""
    sspec = sources[dk]
    sinfo = (sspec.get("shards") or {}).get(lkey)
    raw_sh = str(sinfo.get(field) or "").strip() if isinstance(sinfo, dict) else ""
    if raw_sh:
        return raw_sh
    return str(sspec.get(field) or "").strip()


def source_declares_full_provenance(sources: dict[str, dict[str, Any]], dks: list[str], lkey: str) -> bool:
    """Return True iff every source in `dks` declares non-whitespace `encoder_tag` and `hessian_fingerprint`."""
    return all(
        bool(declared_source_prov_field(sources, dk, lkey, "encoder_tag"))
        and bool(declared_source_prov_field(sources, dk, lkey, "hessian_fingerprint"))
        for dk in dks
    )


def _is_legacy_mixed_without_hfp(hdr: dict[str, Any], meta: dict[str, Any]) -> bool:
    """True only for 0.1.0 per-expert mixed shards (`.trellis_flat`) omitting `hessian_fingerprint`."""
    return (
        not str(meta.get("hessian_fingerprint") or "").strip()
        and bool(_HEX64_RX.fullmatch(str(meta.get("mix_recipe_sha256") or "").strip()))
        and bool(str(meta.get("encoder_tag") or "").strip())
        and "targets_json" not in meta and "hessian_mode" not in meta
        and any(k.endswith(".trellis_flat") for k in hdr if k != "__metadata__")
    )


def verify_participating_sources_provenance(
    lkey: str, participating_dks: list[str], sources: dict[str, dict[str, Any]],
    headers: dict[str, tuple[dict[str, Any], int]] | None = None, *, allow_cross_hessian: bool = False,
) -> dict[str, str]:
    """Fail closed if declared/header `encoder_tag` or `hessian_fingerprint` conflict or are asymmetric."""
    agreed: dict[str, str] = {}
    hdrs = headers or {}
    for field in ("encoder_tag", "hessian_fingerprint"):
        known: dict[str, str] = {}
        for dk in participating_dks:
            decl = declared_source_prov_field(sources, dk, lkey, field)
            if dk in hdrs:
                hv = str((hdrs[dk][0].get("__metadata__", {}) or {}).get(field) or "").strip()
                if decl and (not encoder_tags_equivalent((hv, decl)) if field == "encoder_tag" else hv != decl):
                    raise ValueError(f"Layer {lkey}: source {dk!r} header {field}={hv!r} != declared {decl!r}")
                known[dk] = hv
            elif decl:
                known[dk] = decl
        present, absent = {dk: v for dk, v in known.items() if v}, sorted(dk for dk, v in known.items() if not v)
        if present and absent:
            raise ValueError(f"Layer {lkey}: {field} present in {sorted(present)[0]!r} but absent in {absent}")
        vals = list(present.values())
        if field == "encoder_tag":
            if len(vals) > 1 and not encoder_tags_equivalent(vals):
                raise ValueError(f"Layer {lkey}: conflicting {field} across participating sources: {sorted(set(vals))}")
        elif len(set(vals)) > 1:
            if not allow_cross_hessian:
                raise ValueError(f"Layer {lkey}: conflicting {field} across participating sources: {sorted(set(vals))}")
            uh_bad = [
                dk for dk in participating_dks
                if (dk in hdrs and str((hdrs[dk][0].get("__metadata__") or {}).get("used_hessian") or "") != "true")
                or ((d_uh := declared_source_prov_field(sources, dk, lkey, "used_hessian")) and d_uh != "true")
            ]
            if uh_bad:
                raise ValueError(f"Layer {lkey}: --allow-cross-hessian requires used_hessian='true' on {uh_bad}")
            if len(present) == len(participating_dks):
                agreed[field] = _mixed_hessian_fingerprint(vals)
            continue
        if vals and len(present) == len(participating_dks):
            agreed[field] = vals[0]
    return agreed


def verify_local_layer_declared_sources(
    local_path: pathlib.Path, local_hdr: dict[str, Any], lkey: str,
    sources: dict[str, dict[str, Any]], expected_compat_fp: str, *, allow_cross_hessian: bool = False,
) -> None:
    """Validate local shard provenance offline against declared recipe/index source metadata."""
    lbl = f"local:L{lkey}"
    l_fp = shard_compat_fingerprint_from_header(local_hdr, ctx=str(local_path))
    if not l_fp or l_fp != expected_compat_fp:
        raise ValueError(f"Layer {lkey}: local shard compat_fingerprint={l_fp!r} != expected {expected_compat_fp!r}")
    l_meta = dict(local_hdr.get("__metadata__", {}) or {})
    _verify_shard_tensor_layer_binding(local_hdr, lkey, l_meta, lbl)
    l_enc, l_hfp = str(l_meta.get("encoder_tag") or "").strip(), str(l_meta.get("hessian_fingerprint") or "").strip()
    l_uh = str(l_meta.get("used_hessian") or "")
    legacy_mix = _is_legacy_mixed_without_hfp(local_hdr, l_meta)
    for dk, sspec in sorted(sources.items()):
        sinfo = (sspec.get("shards") or {}).get(lkey)
        if not isinstance(sinfo, dict):
            continue
        _verify_declared_wfp(sinfo, l_meta, lbl)
        d_enc = declared_source_prov_field(sources, dk, lkey, "encoder_tag")
        if d_enc and (not l_enc or not encoder_tags_equivalent((l_enc, d_enc))):
            raise ValueError(f"Layer {lkey}: local encoder_tag={l_enc!r} != declared {dk!r} {d_enc!r}")
        d_hfp = declared_source_prov_field(sources, dk, lkey, "hessian_fingerprint")
        d_uh = declared_source_prov_field(sources, dk, lkey, "used_hessian")
        cross_ok = (
            allow_cross_hessian and bool(l_hfp and d_hfp) and l_uh == "true" and (not d_uh or d_uh == "true")
        )
        if d_hfp and l_hfp != d_hfp and not legacy_mix and not cross_ok:
            raise ValueError(f"Layer {lkey}: local hessian_fingerprint={l_hfp!r} != declared {dk!r} {d_hfp!r}")


def verify_local_layer_provenance(
    local_path: pathlib.Path, local_hdr: dict[str, Any], lkey: str, expected_compat_fp: str,
    source_headers: dict[str, tuple[dict[str, Any], int]], *, allow_cross_hessian: bool = False,
) -> None:
    """Fail closed if local shard provenance (compat_fp, layer_idx, encoder/calib/wfp) mismatches sources."""
    l_fp = shard_compat_fingerprint_from_header(local_hdr, ctx=str(local_path))
    if not l_fp or l_fp != expected_compat_fp:
        raise ValueError(f"Layer {lkey}: local shard compat_fingerprint={l_fp!r} != expected {expected_compat_fp!r}")
    l_meta = dict(local_hdr.get("__metadata__", {}) or {})
    _verify_shard_tensor_layer_binding(local_hdr, lkey, l_meta, f"local:L{lkey}")
    l_check_meta = dict(l_meta)
    pairs: list[tuple[str, dict[str, Any]]] = [(f"local:L{lkey}", l_check_meta)]
    for dk, (dhdr, _) in sorted(source_headers.items()):
        d_m = dict(dhdr.get("__metadata__", {}) or {})
        if l_check_meta.get("scope") == "all" and d_m.get("scope") == "experts":
            d_m["scope"] = "all"
        pairs.append((f"{dk}:L{lkey}", d_m))
    check_sources_compatible(pairs, require_weight_fp=False)
    l_enc, l_hfp = str(l_meta.get("encoder_tag") or "").strip(), str(l_meta.get("hessian_fingerprint") or "").strip()
    l_uh = str(l_meta.get("used_hessian") or "")
    legacy_mix = _is_legacy_mixed_without_hfp(local_hdr, l_meta)
    for dk, (dhdr, _) in sorted(source_headers.items()):
        d_meta = dict(dhdr.get("__metadata__", {}) or {})
        d_enc = str(d_meta.get("encoder_tag") or "").strip()
        if bool(l_enc) != bool(d_enc) or (l_enc and not encoder_tags_equivalent((l_enc, d_enc))):
            raise ValueError(f"Layer {lkey}: local encoder_tag={l_enc!r} != source {dk!r} encoder_tag={d_enc!r}")
        d_hfp = str(d_meta.get("hessian_fingerprint") or "").strip()
        d_uh = str(d_meta.get("used_hessian") or "")
        cross_ok = allow_cross_hessian and bool(l_hfp and d_hfp) and l_uh == "true" and d_uh == "true"
        if not legacy_mix and (bool(l_hfp) != bool(d_hfp) or (l_hfp != d_hfp and not cross_ok)):
            raise ValueError(f"Layer {lkey}: local hessian_fingerprint={l_hfp!r} != source {dk!r} {d_hfp!r}")


def build_local_layer_read_plan(
    local_info: LocalCheckpointInfo, lkey: str, layer_spec: dict[str, Any], sources: dict[str, dict[str, Any]], *,
    expected_compat_fp: str, role_to_pfx: dict[str, str],
    expert_hashes: dict[tuple[str, str, int, int, int], bytes] | None = None,
    source_headers: dict[str, tuple[dict[str, Any], int]] | None = None, allow_cross_hessian: bool = False,
) -> LayerReadPlan:
    """Build a fail-closed, cryptographically verified per-expert read plan for one layer."""
    lpath = local_info.routed_layer_shards[lkey]
    lsha = local_info.routed_layer_shas[lkey]
    lhdr, _, layouts, dense_bytes = read_local_projection_layouts(lpath, lkey)

    verify_local_layer_declared_sources(lpath, lhdr, lkey, sources, expected_compat_fp,
                                        allow_cross_hessian=allow_cross_hessian)
    verify_participating_sources_provenance(lkey, _needed_sources_for_layer(layer_spec, sources, lkey), sources,
                                            source_headers, allow_cross_hessian=allow_cross_hessian)
    if source_headers:
        verify_local_layer_provenance(lpath, lhdr, lkey, expected_compat_fp, source_headers,
                                      allow_cross_hessian=allow_cross_hessian)

    if set(role_to_pfx.values()) != set(layouts.keys()):
        raise ValueError(
            f"Layer {lkey}: local routed projections {sorted(layouts)} != target {sorted(role_to_pfx.values())}"
        )

    e_dim = next(iter(layouts.values())).num_experts
    targets = _normalize_target_assignments(layer_spec, sources, lkey, role_to_pfx, e_dim)
    pair_to_dk = {(int(s["bpw_x2"]), int(s["codebook_id"])): dk for dk, s in sources.items()}

    # Fast exact whole-layer proof: local shard SHA equals pinned uniform source shard SHA.
    mode = str(layer_spec["mode"])
    if mode == "whole_layer":
        dk_wl = str(layer_spec["source"])
        decl_sha = str(sources[dk_wl]["shards"][lkey].get("sha256") or "").lower()
        if decl_sha and lsha == decl_sha:
            proj_plans: dict[str, ProjectionReadPlan] = {}
            tot_exp_bytes = 0
            tot_reused = 0
            for role, pfx in sorted(role_to_pfx.items()):
                lay = layouts[pfx]
                rates, cbs = targets[role]
                slices: dict[int, ExpertLocalSlice] = {}
                p_bytes = 0
                for e in range(e_dim):
                    tw_len = lay.trellis_offsets[e + 1] - lay.trellis_offsets[e]
                    sr_len = lay.n_dim * 4
                    slices[e] = ExpertLocalSlice(
                        e, lay.trellis_base + lay.trellis_offsets[e], tw_len, lay.scales_base + e * sr_len, sr_len,
                    )
                    p_bytes += tw_len + sr_len
                proj_plans[role] = ProjectionReadPlan(
                    role=role, proj_prefix=pfx, target_rates=rates, target_codebooks=cbs,
                    local_slices=slices, remote_by_dk={}, local_expert_bytes=p_bytes,
                    remote_delta_bytes=0, reused_experts=e_dim, changed_experts=0, unproven_experts=0,
                )
                tot_exp_bytes += p_bytes
                tot_reused += e_dim
            return LayerReadPlan(
                lkey=lkey, local_shard_path=lpath, local_shard_sha=lsha,
                whole_layer_hardlink=True, local_dense_bytes=dense_bytes,
                local_expert_bytes=tot_exp_bytes, remote_delta_bytes=0,
                reused_experts=tot_reused, changed_experts=0, unproven_experts=0,
                projections=proj_plans,
            )

    # Check if local uniform shard SHA matches any single pinned source tier (proves all matching experts!).
    sha_matched_dk: str | None = None
    for dk, sspec in sources.items():
        sinfo = (sspec.get("shards") or {}).get(lkey)
        if not isinstance(sinfo, dict):
            continue
        dsha = str(sinfo.get("sha256") or "").lower()
        if dsha and lsha == dsha:
            sha_matched_dk = dk
            break

    proj_plans = {}
    tot_local_exp = tot_remote_delta = tot_reused = tot_changed = tot_unproven = 0

    with lpath.open("rb") as lf:
        for role, pfx in sorted(role_to_pfx.items()):
            lay = layouts[pfx]
            rates, cbs = targets[role]
            local_slices: dict[int, ExpertLocalSlice] = {}
            remote_lists: dict[str, list[int]] = {}
            p_local = p_remote = p_reused = p_changed = p_unproven = 0

            for e in range(e_dim):
                t_r, t_cb = rates[e], cbs[e]
                dk = pair_to_dk[(t_r, t_cb)]
                target_tw_len = lay.unit_bytes * t_r
                sr_len = lay.n_dim * 4
                tier_matches = (lay.rates[e] == t_r and lay.codebooks[e] == t_cb)
                proven = False
                if tier_matches:
                    tw_off = lay.trellis_base + lay.trellis_offsets[e]
                    tw_len = lay.trellis_offsets[e + 1] - lay.trellis_offsets[e]
                    sr_off = lay.scales_base + e * sr_len
                    if sha_matched_dk == dk and tw_len == target_tw_len:
                        proven = True
                    elif expert_hashes is not None and tw_len == target_tw_len:
                        src_sha = str(sources[dk]["shards"][lkey].get("sha256") or "").lower()
                        exp_dig = expert_hashes.get((src_sha, pfx, e, t_r, t_cb)) if src_sha else None
                        if exp_dig is not None:
                            lf.seek(tw_off)
                            tw_b = lf.read(tw_len)
                            lf.seek(sr_off)
                            sr_b = lf.read(sr_len)
                            act_dig = expert_payload_sha256(lkey, pfx, e, t_r, t_cb, tw_b, sr_b, lay.signs_bytes)
                            if act_dig == exp_dig:
                                proven = True
                    if proven:
                        local_slices[e] = ExpertLocalSlice(e, tw_off, tw_len, sr_off, sr_len)
                        p_local += tw_len + sr_len
                        p_reused += 1
                    else:
                        remote_lists.setdefault(dk, []).append(e)
                        p_remote += target_tw_len + sr_len
                        p_unproven += 1
                else:
                    remote_lists.setdefault(dk, []).append(e)
                    p_remote += target_tw_len + sr_len
                    p_changed += 1

            proj_plans[role] = ProjectionReadPlan(
                role, pfx, rates, cbs, local_slices, {dk: tuple(exps) for dk, exps in remote_lists.items()},
                p_local, p_remote, p_reused, p_changed, p_unproven,
            )
            tot_local_exp += p_local
            tot_remote_delta += p_remote
            tot_reused += p_reused
            tot_changed += p_changed
            tot_unproven += p_unproven

    return LayerReadPlan(
        lkey, lpath, lsha, False, dense_bytes, tot_local_exp, tot_remote_delta,
        tot_reused, tot_changed, tot_unproven, proj_plans,
    )
