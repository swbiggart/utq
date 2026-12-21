# SPDX-License-Identifier: Apache-2.0
"""Streaming 16 KB-aligned `.safetensors` writer and O(header) shard inspector."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import struct
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Iterable

from .._core.paths import assert_safe_output_file, read_safetensors_header
from .constants import DTYPE_ITEMSIZE, UTQ_ALIGN, UTQ_STREAM_CHUNK


@dataclass(frozen=True)
class TensorWriteSpec:
    """Descriptor for one tensor to stream into a 16 KB-aligned `.safetensors` file.

    `source` may be:
      - `bytes` / `bytearray` / `memoryview`
      - a NumPy `ndarray` (contiguous little-endian) or PyTorch `Tensor` (CPU contiguous)
      - a callable `writer(file_obj) -> int` that writes exact `nbytes` to `file_obj`
    """

    name: str
    dtype: str
    shape: list[int]
    source: Any

    @property
    def nbytes(self) -> int:
        n = DTYPE_ITEMSIZE[self.dtype]
        for d in self.shape:
            n *= int(d)
        return n


def _tensor_sort_key(name: str) -> tuple[int, str]:
    if name.endswith((".trellis", ".trellis_flat")):
        return (0, name)
    if name.endswith(".scales"):
        return (1, name)
    if name.endswith(".signs"):
        return (2, name)
    if name.endswith((".expert_bpw_x2", ".expert_codebook_id")):
        return (4, name)
    return (3, name)


def _stream_source_to_file(src: Any, f: Any, expected_bytes: int) -> None:
    """Stream raw bytes from bytes/memoryview/numpy/torch/callable without duplicating in RAM."""
    if callable(src):
        written = int(src(f))
        if written != expected_bytes:
            raise ValueError(f"Streaming writer emitted {written} bytes, expected {expected_bytes}")
        return

    # PyTorch CPU tensor support without importing torch (pure stdlib zero-copy via data_ptr!)
    if hasattr(src, "detach") and hasattr(src, "data_ptr") and hasattr(src, "element_size"):
        t = src.detach().cpu().contiguous()
        nbytes_t = int(t.numel()) * int(t.element_size())
        if nbytes_t != expected_bytes:
            raise ValueError(f"Tensor byte length {nbytes_t} != expected {expected_bytes}")
        buf_t = (ctypes.c_ubyte * nbytes_t).from_address(int(t.data_ptr()))
        mv = memoryview(buf_t).cast("B")
    elif hasattr(src, "tobytes") and hasattr(src, "nbytes") and hasattr(src, "flags"):
        # NumPy ndarray (zero-copy view when C-contiguous!)
        arr = src if src.flags["C_CONTIGUOUS"] else src.copy(order="C")
        if sys.byteorder != "little" and arr.dtype.itemsize > 1:
            arr = arr.byteswap()
        mv = memoryview(arr).cast("B")
    else:
        mv = memoryview(src).cast("B")

    if len(mv) != expected_bytes:
        raise ValueError(f"Tensor byte length {len(mv)} != expected {expected_bytes}")

    # Write in 16 MiB chunks so OS page cache stays bounded on multi-GB shards
    off = 0
    total = len(mv)
    while off < total:
        end = min(off + UTQ_STREAM_CHUNK, total)
        f.write(mv[off:end])
        off = end


def write_aligned_safetensors_streaming(
    path: str | pathlib.Path,
    tensors: Iterable[TensorWriteSpec],
    metadata: dict[str, str] | None = None,
    align: int = UTQ_ALIGN,
) -> int:
    """Atomically stream a strict zero-gap `.safetensors` file with `(8 + header_len) % align == 0`.

    Writes to an exclusive temporary file in the same directory and calls
    `os.replace()` on completion so interrupted multi-GPU runs never leave
    truncated shards behind. Returns `data_start`.
    """
    specs = sorted(list(tensors), key=lambda s: _tensor_sort_key(s.name))
    hdr: dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    off = 0
    for spec in specs:
        nb = spec.nbytes
        hdr[spec.name] = {
            "dtype": spec.dtype,
            "shape": [int(d) for d in spec.shape],
            "data_offsets": [off, off + nb],
        }
        off += nb

    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    rem = (8 + len(raw_hdr)) % align
    pad = (align - rem) % align
    padded_hdr = raw_hdr + (b" " * pad)
    data_start = 8 + len(padded_hdr)
    assert data_start % align == 0

    out_path = assert_safe_output_file(pathlib.Path(path), "write_aligned_safetensors_streaming")
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = pathlib.Path(f.name)
            f.write(struct.pack("<Q", len(padded_hdr)))
            f.write(padded_hdr)
            for spec in specs:
                _stream_source_to_file(spec.source, f, spec.nbytes)
            f.flush()
            os.fsync(f.fileno())
        assert_safe_output_file(out_path, "write_aligned_safetensors_streaming")
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return data_start


def inspect_utq_safetensors(path: str | pathlib.Path, compute_sha256: bool = True) -> dict[str, Any]:
    """Inspect a `utq.v1` safetensors shard without loading payload into RAM."""
    p = pathlib.Path(path)
    hdr, data_start, fsize = read_safetensors_header(p)
    meta = hdr.get("__metadata__", {})
    n_tensors = sum(1 for k in hdr if k != "__metadata__")
    digest = None
    if compute_sha256:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                buf = f.read(UTQ_STREAM_CHUNK)
                if not buf:
                    break
                h.update(buf)
        digest = h.hexdigest()
    return {
        "path": str(p),
        "file_bytes": fsize,
        "data_start": data_start,
        "aligned_16kb": (data_start % UTQ_ALIGN) == 0,
        "n_tensors": n_tensors,
        "metadata": meta,
        "sha256": digest,
    }
