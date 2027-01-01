# SPDX-License-Identifier: Apache-2.0
"""Zero-RAM `np.memmap` FP8 PLE (`F8_E4M3` + scalar `weight_scale`) loader for `utq.mlx`."""
from __future__ import annotations

import math
import pathlib
import re
import struct
from typing import Any

from .._core.paths import read_safetensors_header
from ._state import _pkg

_OFFLOADED_FP8_NGRAM_CLS: type | None = None

_PLE_SHARD_RX = re.compile(
    r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)
_PLE_SCALE_RX = re.compile(
    r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.weight_scale$"
)
_PLE_UNSHARDED_RX = re.compile(
    r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.weight$"
)
_DISK_BACKED_PLE_RX = re.compile(
    r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding(?:\.(?:shard_\d+|shards\.\d+))?\.weight$"
)
_DISK_BACKED_PLE_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32", "F8_E4M3"})
_SCALE_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32"})


def _get_offloaded_fp8_ngram_embedding_cls() -> type:
    """Lazily construct and cache `OffloadedFP8NGramEmbedding(mlx.nn.Module)`."""
    global _OFFLOADED_FP8_NGRAM_CLS
    if _OFFLOADED_FP8_NGRAM_CLS is not None:
        return _OFFLOADED_FP8_NGRAM_CLS

    mx, nn = _pkg()._require_mlx()
    import numpy as np

    class OffloadedFP8NGramEmbedding(nn.Module):
        """Demand-paged `np.memmap` view over `F8_E4M3` PLE rows with 0-ULP on-the-fly FP8 dequant."""

        def __init__(
            self,
            file_path: str | pathlib.Path,
            tensor: dict[str, Any],
            payload_offset: int,
            scale: Any,
            *,
            row_offset: int = 0,
            num_rows: int | None = None,
        ) -> None:
            super().__init__()
            dtype_name = str(tensor.get("dtype") or "")
            shape = tensor.get("shape")
            offs = tensor.get("data_offsets")
            if (
                dtype_name != "F8_E4M3"
                or not isinstance(shape, list)
                or len(shape) != 2
                or not isinstance(offs, list)
                or len(offs) != 2
            ):
                raise ValueError(f"Expected 2D F8_E4M3 PLE tensor descriptor, got {tensor!r}")
            total_rows, cols = int(shape[0]), int(shape[1])
            start, end = int(offs[0]), int(offs[1])
            if total_rows <= 0 or cols <= 0 or end - start != math.prod((total_rows, cols)):
                raise ValueError(f"Invalid F8_E4M3 PLE tensor bounds/shape: {tensor!r}")
            r_off = int(row_offset)
            n_rows = (total_rows - r_off) if num_rows is None else int(num_rows)
            if r_off < 0 or n_rows <= 0 or r_off + n_rows > total_rows:
                raise ValueError(
                    f"PLE row slice [{r_off}:{r_off + n_rows}] exceeds shard rows {total_rows}"
                )

            scale_arr = scale if scale.shape == () else scale.reshape(())
            mx.eval(scale_arr)
            out_dtype = mx.result_type(mx.bfloat16, scale_arr.dtype)
            # Store arrays via object.__setattr__ so `model.parameters()` omits them (0 GB eager eval).
            object.__setattr__(self, "_file_path", pathlib.Path(file_path))
            object.__setattr__(self, "_scale", scale_arr)
            object.__setattr__(self, "_out_dtype", out_dtype)
            object.__setattr__(self, "_num_rows", n_rows)
            object.__setattr__(self, "_cols", cols)
            object.__setattr__(
                self,
                "_rows",
                np.memmap(
                    self._file_path,
                    mode="r",
                    dtype=np.uint8,
                    offset=int(payload_offset) + start + r_off * cols,
                    shape=(n_rows, cols),
                ),
            )

        @property
        def num_embeddings(self) -> int:
            return int(self._num_rows)

        @property
        def dims(self) -> int:
            return int(self._cols)

        def _extra_repr(self) -> str:
            return f"{self._num_rows}, {self._cols}, dtype=float8_e4m3fn, mode=mmap"

        def __call__(self, indices: Any) -> Any:
            idx_np = np.asarray(indices)
            if idx_np.size == 0:
                return mx.zeros((*idx_np.shape, self._cols), dtype=self._out_dtype)
            if int(idx_np.min()) < 0 or int(idx_np.max()) >= self._num_rows:
                raise IndexError(
                    f"OffloadedFP8NGramEmbedding index out of range [0, {self._num_rows})"
                )
            raw_u8 = np.ascontiguousarray(self._rows[idx_np])
            return mx.from_fp8(mx.array(raw_u8, dtype=mx.uint8), dtype=mx.bfloat16) * self._scale

    OffloadedFP8NGramEmbedding.__module__ = "utq.mlx"
    OffloadedFP8NGramEmbedding.__qualname__ = "OffloadedFP8NGramEmbedding"
    _OFFLOADED_FP8_NGRAM_CLS = OffloadedFP8NGramEmbedding
    return OffloadedFP8NGramEmbedding


def _read_scalar_scale_mx(
    mx: Any, file_path: pathlib.Path, tensor: dict[str, Any], payload_offset: int
) -> Any:
    """Read a scalar `weight_scale` tensor directly from its safetensors byte range (0 GB file load)."""
    import numpy as np

    dtype_name = str(tensor.get("dtype") or "")
    shape = tensor.get("shape")
    offs = tensor.get("data_offsets")
    if dtype_name not in _SCALE_DTYPES or not isinstance(shape, list) or shape not in ([], [1]):
        raise ValueError(
            f"Unsupported FP8 PLE weight_scale descriptor in {file_path.name}: {tensor!r}"
        )
    if not isinstance(offs, list) or len(offs) != 2:
        raise ValueError(f"Invalid FP8 PLE weight_scale offsets in {file_path.name}: {tensor!r}")
    start, end = int(offs[0]), int(offs[1])
    expected_bytes = 4 if dtype_name == "F32" else 2
    if end - start != expected_bytes:
        raise ValueError(
            f"FP8 PLE weight_scale byte span {end - start} != expected {expected_bytes} in {file_path.name}"
        )
    with open(file_path, "rb") as fh:
        fh.seek(int(payload_offset) + start)
        raw = fh.read(expected_bytes)
    if len(raw) != expected_bytes:
        raise EOFError(f"Unexpected EOF reading FP8 PLE weight_scale from {file_path}")

    if dtype_name == "BF16":
        u16 = struct.unpack("<H", raw)[0]
        arr = mx.array(np.array(u16, dtype=np.uint16)).view(mx.bfloat16)
    elif dtype_name == "F16":
        val = np.frombuffer(raw, dtype="<f2")[0]
        arr = mx.array(val, dtype=mx.float16)
    else:
        val = np.frombuffer(raw, dtype="<f4")[0]
        arr = mx.array(val, dtype=mx.float32)
    mx.eval(arr)
    return arr


def _find_model_layers(model: Any) -> list[Any]:
    lm = getattr(model, "language_model", None)
    if lm is not None:
        lm_layers = getattr(lm, "layers", None)
        if isinstance(lm_layers, list):
            return lm_layers
        inner = getattr(lm, "model", None)
        if inner is not None and isinstance(getattr(inner, "layers", None), list):
            return inner.layers
    inner_m = getattr(model, "model", None)
    if inner_m is not None and isinstance(getattr(inner_m, "layers", None), list):
        return inner_m.layers
    if isinstance(getattr(model, "layers", None), list):
        return model.layers
    return []


def prepare_mlx_fp8_ple_offload(
    model: Any,
    shard_paths: list[pathlib.Path],
) -> tuple[set[pathlib.Path], set[str]]:
    """Bind `OffloadedFP8NGramEmbedding` mmap views BEFORE `mx.load()` / `sanitize()` for FP8 PLE.

    Returns `(skip_files, skip_keys)` where `skip_files` are pure FP8-PLE `.safetensors` files that
    need not be passed to `mx.load()` at all, and `skip_keys` are handled FP8 PLE keys to omit from
    mixed shards before `mlx_vlm` sanitization.
    """
    layers = _find_model_layers(model)
    ple_layers: dict[int, Any] = {}
    for layer_idx, layer in enumerate(layers):
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        ple_emb = getattr(ple, "ple_embedding", None)
        ngram = getattr(ple_emb, "ngram_embedding", None)
        if ngram is not None and isinstance(getattr(ngram, "shards", None), list) and ngram.shards:
            ple_layers[layer_idx] = ngram
    if not ple_layers or not shard_paths:
        return set(), set()

    file_keys: dict[pathlib.Path, list[str]] = {}
    sharded_fp8: dict[int, dict[int, tuple[str, pathlib.Path, dict[str, Any], int]]] = {}
    unsharded_fp8: dict[int, tuple[str, pathlib.Path, dict[str, Any], int]] = {}
    scales_by_layer: dict[int, tuple[str, pathlib.Path, dict[str, Any], int]] = {}
    non_fp8_ple_layers: set[int] = set()

    for sp in shard_paths:
        if not sp.is_file():
            continue
        hdr, payload_off, _ = read_safetensors_header(sp)
        keys = [k for k in hdr if k != "__metadata__"]
        file_keys[sp] = keys
        for k in keys:
            tinfo = hdr[k]
            if not isinstance(tinfo, dict):
                continue
            m_sh = _PLE_SHARD_RX.match(k)
            if m_sh is not None:
                lid, sidx = int(m_sh.group(1)), int(m_sh.group(2))
                if str(tinfo.get("dtype") or "") == "F8_E4M3":
                    grp = sharded_fp8.setdefault(lid, {})
                    if sidx in grp:
                        raise ValueError(f"Duplicate FP8 PLE shard {sidx} on layer {lid}")
                    grp[sidx] = (k, sp, tinfo, payload_off)
                else:
                    non_fp8_ple_layers.add(lid)
                continue
            m_sc = _PLE_SCALE_RX.match(k)
            if m_sc is not None:
                lid = int(m_sc.group(1))
                scales_by_layer[lid] = (k, sp, tinfo, payload_off)
                continue
            m_un = _PLE_UNSHARDED_RX.match(k)
            if m_un is not None:
                lid = int(m_un.group(1))
                if str(tinfo.get("dtype") or "") == "F8_E4M3":
                    unsharded_fp8[lid] = (k, sp, tinfo, payload_off)
                else:
                    non_fp8_ple_layers.add(lid)

    fp8_layer_ids = sorted(set(sharded_fp8) | set(unsharded_fp8))
    if not fp8_layer_ids:
        return set(), set()

    mx, _ = _pkg()._require_mlx()
    fp8_cls = _get_offloaded_fp8_ngram_embedding_cls()
    handled_keys: set[str] = set()

    for lid in fp8_layer_ids:
        if lid in non_fp8_ple_layers:
            raise ValueError(f"Mixed FP8 and non-FP8 PLE shards found on layer {lid}")
        ngram = ple_layers.get(lid)
        if ngram is None:
            continue
        if lid not in scales_by_layer:
            raise ValueError(
                f"FP8 PLE on layer {lid} is missing required companion weight_scale tensor"
            )
        sc_key, sc_path, sc_info, sc_off = scales_by_layer[lid]
        scale_mx = _read_scalar_scale_mx(mx, sc_path, sc_info, sc_off)
        handled_keys.add(sc_key)

        n_shards = len(ngram.shards)
        if lid in sharded_fp8:
            grp = sharded_fp8[lid]
            if set(grp.keys()) != set(range(n_shards)):
                missing = sorted(set(range(n_shards)) - set(grp.keys()))
                raise ValueError(
                    f"Incomplete FP8 PLE shards on layer {lid}: expected {n_shards} shard(s), "
                    f"missing {missing[:8]}"
                )
            for sidx in range(n_shards):
                k, sp, tinfo, poff = grp[sidx]
                exp_shape = tuple(int(d) for d in ngram.shards[sidx].weight.shape)
                got_shape = tuple(int(d) for d in tinfo["shape"])
                if got_shape != exp_shape:
                    raise ValueError(
                        f"FP8 PLE shard {k!r} shape {got_shape} != model skeleton {exp_shape}"
                    )
                ngram.shards[sidx] = fp8_cls(sp, tinfo, poff, scale_mx)
                handled_keys.add(k)
        else:
            k, sp, tinfo, poff = unsharded_fp8[lid]
            row_off = 0
            for sidx in range(n_shards):
                exp_rows, exp_cols = (int(d) for d in ngram.shards[sidx].weight.shape)
                if int(tinfo["shape"][1]) != exp_cols:
                    raise ValueError(
                        f"FP8 PLE tensor {k!r} width {tinfo['shape'][1]} != model skeleton {exp_cols}"
                    )
                ngram.shards[sidx] = fp8_cls(
                    sp, tinfo, poff, scale_mx, row_offset=row_off, num_rows=exp_rows
                )
                row_off += exp_rows
            if row_off != int(tinfo["shape"][0]):
                raise ValueError(
                    f"FP8 PLE tensor {k!r} total rows {tinfo['shape'][0]} != model skeleton {row_off}"
                )
            handled_keys.add(k)

    skip_files = {
        sp for sp, keys in file_keys.items() if keys and all(k in handled_keys for k in keys)
    }
    return skip_files, handled_keys


def _skip_disk_backed_ple_shards(
    model: Any,
    shard_paths: list[pathlib.Path],
) -> tuple[set[pathlib.Path], set[str]]:
    """Skip floating-point/FP8 PLE weight shards already owned by a disk-backed embedding."""
    owned_keys: set[str] = set()
    for layer in _find_model_layers(model):
        ple = getattr(layer, "ple", None)
        ple_emb = getattr(ple, "ple_embedding", None)
        ngram = getattr(ple_emb, "ngram_embedding", None)
        if ngram is None or getattr(ngram, "shards", None):
            continue
        readers = getattr(ngram, "_tensor_readers", None)
        if isinstance(readers, dict) and readers:
            owned_keys.update(k for k in readers if isinstance(k, str))
    if not owned_keys or not shard_paths:
        return set(), set()

    skip_files: set[pathlib.Path] = set()
    skip_keys: set[str] = set()
    for sp in shard_paths:
        if not sp.is_file():
            continue
        hdr, _, _ = read_safetensors_header(sp)
        keys = [k for k in hdr if k != "__metadata__"]
        matched: set[str] = set()
        for k in keys:
            tinfo = hdr[k]
            if not isinstance(tinfo, dict):
                continue
            if (
                k in owned_keys
                and _DISK_BACKED_PLE_RX.match(k) is not None
                and str(tinfo.get("dtype") or "") in _DISK_BACKED_PLE_DTYPES
            ):
                matched.add(k)
        if matched:
            skip_keys.update(matched)
            if keys and all(k in matched for k in keys):
                skip_files.add(sp)
    return skip_files, skip_keys


def prepare_mlx_ple_offload(
    model: Any,
    shard_paths: list[pathlib.Path],
    *,
    out_dtype: Any = None,
    extra_required_bytes: int = 0,
    allow_nf4: bool = True,
    allow_int8: bool = True,
) -> tuple[set[pathlib.Path], set[str]]:
    """Bind FP8 and grouped PLE tables before dense weight loading and sanitization."""
    from .ple_int8 import prepare_mlx_int8_ple
    from .ple_nf4 import prepare_mlx_nf4_ple

    fp8_files, fp8_keys = prepare_mlx_fp8_ple_offload(model, shard_paths)
    grouped_files: set[pathlib.Path] = set()
    grouped_keys: set[str] = set()
    for enabled, prepare in ((allow_nf4, prepare_mlx_nf4_ple), (allow_int8, prepare_mlx_int8_ple)):
        if enabled:
            grouped_files, grouped_keys, _ = prepare(
                model, shard_paths, out_dtype=out_dtype, extra_required_bytes=extra_required_bytes,
            )
            if grouped_keys:
                break
    disk_files, disk_keys = _skip_disk_backed_ple_shards(model, shard_paths)
    if fp8_keys and not grouped_keys:
        from .ple_resident_fp8 import install_resident_fp8_ple

        install_resident_fp8_ple(model, extra_required_bytes=extra_required_bytes)
    handled = fp8_keys | grouped_keys | disk_keys
    skip_files = fp8_files | grouped_files | disk_files
    if sum(bool(s) for s in (fp8_keys, grouped_keys, disk_keys)) > 1:
        # Files mixing FP8, grouped, or disk-backed PLE tensors are skippable once handled together.
        for sp in shard_paths:
            if sp.is_file() and sp not in skip_files:
                hdr, _, _ = read_safetensors_header(sp)
                keys = [k for k in hdr if k != "__metadata__"]
                if keys and all(k in handled for k in keys):
                    skip_files.add(sp)
    return skip_files, handled


__all__ = [
    "_get_offloaded_fp8_ngram_embedding_cls",
    "prepare_mlx_fp8_ple_offload",
    "prepare_mlx_ple_offload",
]
