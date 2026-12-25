# SPDX-License-Identifier: Apache-2.0
"""Shard decoding, inspection, geometry validation, and compatibility re-exports for `utq.sequential`."""
from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from utq._core.paths import read_safetensors_header
from utq.decode import load_utq_shard_dequant, unpack_signs_u32
from utq.pack import UTQ_STREAM_CHUNK

_FORBIDDEN_DENSE_SUFFIXES: tuple[str, ...] = (".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id")
_ALLOWED_DENSE_SUFFIXES: tuple[str, ...] = (".trellis", ".scales", ".signs")


@dataclass
class DecodedHealShard:
    """Dequantized weights and frozen wire metadata extracted from a `utq.v1` shard for healing."""

    shard_path: pathlib.Path
    weights: dict[str, Any]
    scales: dict[str, Any]
    signs: dict[str, Any]
    orig_shapes: dict[str, list[int]]
    signs_aliases: dict[str, str]
    metadata: dict[str, str]
    rect_prefixes: tuple[str, ...]
    flat_prefixes: tuple[str, ...]


def decode_shard_weights_for_heal(
    shard_path: str | pathlib.Path, *, device: str = "cpu", out_dtype: Any = None, chunk_experts: int = 32
) -> DecodedHealShard:
    """Verify and decode a uniform `.trellis` or ragged `.trellis_flat` shard plus frozen `.signs`/`.scales`."""
    from safetensors import safe_open

    p = pathlib.Path(shard_path)
    weights = load_utq_shard_dequant(p, device=device, out_dtype=out_dtype, chunk_experts=chunk_experts)
    hdr, _, _ = read_safetensors_header(p)
    meta = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
    signs_aliases = json.loads(meta.get("signs_alias_json", "{}"))

    scales: dict[str, Any] = {}
    signs: dict[str, Any] = {}
    rect_pfxs: list[str] = []
    flat_pfxs: list[str] = []
    with safe_open(str(p), framework="pt", device="cpu") as fh:
        keys = set(fh.keys())
        for k in sorted(keys):
            if k.endswith(".trellis"):
                rect_pfxs.append(k.removesuffix(".trellis"))
            elif k.endswith(".trellis_flat"):
                flat_pfxs.append(k.removesuffix(".trellis_flat"))
        for pfx in sorted(weights.keys()):
            scales[pfx] = fh.get_tensor(f"{pfx}.scales")
            su_k = f"{pfx}.signs" if f"{pfx}.signs" in keys else signs_aliases.get(pfx, "")
            if not su_k or su_k not in keys:
                raise KeyError(f"Missing .signs tensor for {pfx!r} in {p}")
            signs[pfx] = fh.get_tensor(su_k)

    return DecodedHealShard(
        shard_path=p, weights=weights, scales=scales, signs=signs, orig_shapes=orig_shapes,
        signs_aliases=signs_aliases, metadata=meta,
        rect_prefixes=tuple(rect_pfxs), flat_prefixes=tuple(flat_pfxs),
    )


def resolve_preserved_su_f32(decoded_shard: DecodedHealShard, prefix: str, *, device: Any = "cpu") -> Any:
    """Unpack the alias-resolved `.signs` U32 tensor from `decoded_shard` into FP32 `+/-1.0` for preserve mode."""
    import torch

    with torch.no_grad():
        if prefix not in decoded_shard.signs:
            raise KeyError(f"Prefix {prefix!r} not found in decoded shard {decoded_shard.shard_path}")
        return unpack_signs_u32(decoded_shard.signs[prefix].detach(), torch.device(device)).contiguous()


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_tensor_raw_bytes(src_path: pathlib.Path, hdr: Mapping[str, Any], data_start: int, tname: str) -> bytes:
    tinfo = hdr.get(tname)
    if not isinstance(tinfo, dict):
        raise KeyError(f"Tensor {tname!r} missing from header of {src_path}")
    start, end = int(tinfo["data_offsets"][0]), int(tinfo["data_offsets"][1])
    with src_path.open("rb") as sf:
        sf.seek(data_start + start)
        data = sf.read(end - start)
    if len(data) != end - start:
        raise EOFError(f"Short read for {tname!r} in {src_path}")
    return data


def _source_to_raw_bytes(source: Any) -> bytes:
    import numpy as np
    import torch

    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if torch.is_tensor(source):
        return source.detach().to(device="cpu").contiguous().numpy().tobytes()
    if isinstance(source, np.ndarray):
        return np.ascontiguousarray(source).tobytes()
    raise TypeError(f"Cannot extract raw bytes from TensorWriteSpec source of type {type(source).__name__}")


def _validate_scale_tensor(raw_sc: Any, *, sk: str, exp_shape: list[int], orig_n: int) -> Any:
    import numpy as np
    import torch

    with torch.no_grad():
        if torch.is_tensor(raw_sc):
            if raw_sc.dtype != torch.float32:
                raise ValueError(f"Scale update {sk!r} must have exact dtype float32, got {raw_sc.dtype}")
            sc_t = raw_sc.detach().to(device="cpu").contiguous()
        elif isinstance(raw_sc, np.ndarray):
            if raw_sc.dtype != np.float32:
                raise ValueError(f"Scale update {sk!r} must have exact dtype float32, got {raw_sc.dtype}")
            sc_t = torch.from_numpy(np.ascontiguousarray(raw_sc))
        else:
            raise ValueError(f"Scale update {sk!r} must be a float32 tensor or ndarray, got {type(raw_sc).__name__}")

        if [int(d) for d in sc_t.shape] != exp_shape:
            raise ValueError(f"Scale update {sk!r} shape {list(sc_t.shape)} != expected {exp_shape}")
        if not bool(torch.isfinite(sc_t).all().item()):
            raise ValueError(f"Scale update {sk!r} contains non-finite values")
        if sc_t.ndim == 1:
            if bool((sc_t[:orig_n] <= 0.0).any().item()):
                raise ValueError(f"Scale update {sk!r} valid rows (:{orig_n}) must be strictly positive")
            if int(sc_t.shape[0]) > orig_n and bool((sc_t[orig_n:] != 0.0).any().item()):
                raise ValueError(f"Scale update {sk!r} padding rows ({orig_n}:) must be exact 0.0")
        elif sc_t.ndim == 2:
            if bool((sc_t[:, :orig_n] <= 0.0).any().item()):
                raise ValueError(f"Scale update {sk!r} valid rows (:{orig_n}) must be strictly positive")
            if int(sc_t.shape[1]) > orig_n and bool((sc_t[:, orig_n:] != 0.0).any().item()):
                raise ValueError(f"Scale update {sk!r} padding rows ({orig_n}:) must be exact 0.0")
        else:
            raise ValueError(f"Scale update {sk!r} has unsupported rank {sc_t.ndim}")
        return sc_t


def _classify_shard_prefixes(hdr: Mapping[str, Any], kind_map: Mapping[str, str]) -> tuple[set[str], set[str]]:
    moe_pfxs: set[str] = set()
    dense_pfxs: set[str] = set()
    for tname, tinfo in hdr.items():
        if tname == "__metadata__" or not isinstance(tinfo, dict):
            continue
        if tname.endswith(_FORBIDDEN_DENSE_SUFFIXES):
            for suf in _FORBIDDEN_DENSE_SUFFIXES:
                if tname.endswith(suf):
                    moe_pfxs.add(tname.removesuffix(suf))
        elif tname.endswith(".trellis"):
            pfx = tname.removesuffix(".trellis")
            sh = tinfo.get("shape", ())
            if len(sh) == 4 or kind_map.get(pfx) == "moe":
                moe_pfxs.add(pfx)
            elif len(sh) == 3:
                dense_pfxs.add(pfx)
    dense_pfxs -= moe_pfxs
    return dense_pfxs, moe_pfxs


def _split_dense_tensor_name(tname: str) -> tuple[str, str]:
    for bad_suf in _FORBIDDEN_DENSE_SUFFIXES:
        if tname.endswith(bad_suf):
            raise ValueError(f"dense_tensor_updates cannot target frozen MoE tensor {tname!r}")
    for suf in _ALLOWED_DENSE_SUFFIXES:
        if tname.endswith(suf):
            return tname.removesuffix(suf), suf
    raise ValueError(f"dense_tensor_updates tensor name {tname!r} has unsupported suffix")


def _expected_dense_geometry(
    pfx: str,
    hdr: Mapping[str, Any],
    alias_map: Mapping[str, str],
    orig_shapes_snapshot: Mapping[str, Any],
    targets_by_pfx: Mapping[str, Mapping[str, Any]],
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    tr_k, sc_k = f"{pfx}.trellis", f"{pfx}.scales"
    su_k = f"{pfx}.signs" if f"{pfx}.signs" in hdr else alias_map.get(pfx, "")
    if tr_k not in hdr or sc_k not in hdr or not su_k or su_k not in hdr:
        raise KeyError(f"Original dense geometry tensors incomplete for {pfx!r}")
    orig_tr_sh = [int(d) for d in hdr[tr_k]["shape"]]
    orig_sc_sh = [int(d) for d in hdr[sc_k]["shape"]]
    orig_su_sh = [int(d) for d in hdr[su_k]["shape"]]
    if len(orig_tr_sh) != 3 or len(orig_sc_sh) != 1 or len(orig_su_sh) != 1:
        raise ValueError(
            f"Unexpected original dense tensor ranks for {pfx!r}: "
            f"trellis={orig_tr_sh}, scales={orig_sc_sh}, signs={orig_su_sh}"
        )
    exp_pad_sh = [orig_sc_sh[0], orig_tr_sh[1] * 8]
    exp_orig_sh = [int(d) for d in orig_shapes_snapshot[pfx]] if pfx in orig_shapes_snapshot else list(exp_pad_sh)
    trec = targets_by_pfx.get(pfx)
    if trec is not None:
        for tkey in ("orig_shape", "shape"):
            raw_tsh = trec.get(tkey)
            if raw_tsh is not None and (not isinstance(raw_tsh, list) or [int(d) for d in raw_tsh] != exp_orig_sh):
                raise ValueError(
                    f"targets_json[{pfx!r}][{tkey!r}]={raw_tsh!r} disagrees with "
                    f"original shard geometry {exp_orig_sh}"
                )
        raw_psh = trec.get("padded_shape")
        if raw_psh is not None and (not isinstance(raw_psh, list) or [int(d) for d in raw_psh] != exp_pad_sh):
            raise ValueError(
                f"targets_json[{pfx!r}]['padded_shape']={raw_psh!r} disagrees with "
                f"original shard padded geometry {exp_pad_sh}"
            )
    return orig_tr_sh, orig_sc_sh, orig_su_sh, exp_orig_sh, exp_pad_sh


def _validate_moe_expert_entry(
    pfx: str, e_idx: int, e_dim: int, qres: Any, su_sh: list[int], su_raw: bytes, su_k: str,
) -> None:
    if e_idx >= e_dim:
        raise IndexError(f"expert_idx={e_idx} out of range for {pfx} (E={e_dim})")
    if not (hasattr(qres, "trellis_i32") and hasattr(qres, "s_row_eff_f32") and hasattr(qres, "su_i32")):
        raise TypeError(f"Unsupported moe_expert_updates value for {pfx}[{e_idx}]: {type(qres).__name__}")
    got_su_bytes = _source_to_raw_bytes(qres.su_i32)
    if len(su_sh) == 1:
        exp_su_bytes = su_raw
    elif len(su_sh) == 2 and su_sh[0] == e_dim:
        row_b = int(su_sh[1]) * 4
        exp_su_bytes = su_raw[e_idx * row_b : (e_idx + 1) * row_b]
    else:
        raise ValueError(f"Unsupported MoE signs shape {su_sh} for {su_k!r}")
    if got_su_bytes != exp_su_bytes:
        raise ValueError(
            f"MoE discrete update for {pfx}[{e_idx}] altered .signs; MoE .signs must be preserved exactly"
        )


def _range_streamer(src_path: pathlib.Path, abs_offset: int, nbytes: int) -> Callable[[Any], int]:
    def _write(dst: Any) -> int:
        written = 0
        with src_path.open("rb") as sf:
            sf.seek(abs_offset)
            rem = nbytes
            while rem > 0:
                buf = sf.read(min(rem, UTQ_STREAM_CHUNK))
                if not buf:
                    raise EOFError(f"Unexpected EOF streaming {src_path} at offset {abs_offset + written}")
                dst.write(buf)
                written += len(buf)
                rem -= len(buf)
        return written

    return _write


from .shard_write import (  # noqa: E402
    _apply_dense_updates,
    _apply_moe_expert_updates,
    write_healed_shard_atomic,
)

__all__ = [
    "DecodedHealShard",
    "_apply_dense_updates",
    "_apply_moe_expert_updates",
    "decode_shard_weights_for_heal",
    "resolve_preserved_su_f32",
    "write_healed_shard_atomic",
]
