# SPDX-License-Identifier: Apache-2.0
"""Lazy signed INT8 PLE embeddings for resident Metal gather and memory-mapped row lookup."""
from __future__ import annotations

import pathlib
from typing import Any

from .aux_quant import _make_offloaded_ple_cls, _make_resident_ple_cls
from .ple_nf4 import _prepare_grouped_ple

_OFFLOADED_INT8_CLS: type | None = None
_RESIDENT_INT8_CLS: type | None = None


def _get_offloaded_int8_ngram_embedding_cls() -> type:
    global _OFFLOADED_INT8_CLS
    if _OFFLOADED_INT8_CLS is None:
        _OFFLOADED_INT8_CLS = _make_offloaded_ple_cls(int8=True)
    return _OFFLOADED_INT8_CLS


def _get_resident_int8_ngram_embedding_cls() -> type:
    global _RESIDENT_INT8_CLS
    if _RESIDENT_INT8_CLS is None:
        _RESIDENT_INT8_CLS = _make_resident_ple_cls(int8=True)
    return _RESIDENT_INT8_CLS


def __getattr__(name: str) -> Any:
    if name == "ResidentInt8NGramEmbedding":
        return _get_resident_int8_ngram_embedding_cls()
    if name == "OffloadedInt8NGramEmbedding":
        return _get_offloaded_int8_ngram_embedding_cls()
    raise AttributeError(name)


def prepare_mlx_int8_ple(
    model: Any, shard_paths: list[pathlib.Path], *, out_dtype: Any = None, extra_required_bytes: int = 0,
) -> tuple[set[pathlib.Path], set[str], dict[str, Any]]:
    """Bind full-width INT8 PLE shards before dense weight loading."""
    return _prepare_grouped_ple(
        model, shard_paths, int8=True, offloaded=_get_offloaded_int8_ngram_embedding_cls,
        resident_cls=_get_resident_int8_ngram_embedding_cls, out_dtype=out_dtype,
        extra_required_bytes=extra_required_bytes,
    )
