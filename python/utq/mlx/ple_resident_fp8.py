# SPDX-License-Identifier: Apache-2.0
"""Optional packed FP8 Qwen4 PLE gather. Keep the original checked mmap interface."""
from __future__ import annotations

import copy
import sys
from itertools import accumulate
from typing import Any

from ._state import _pkg
from .ple_fp8 import _find_model_layers, _get_offloaded_fp8_ngram_embedding_cls
from .ple_nf4 import resident_ple_mode, want_resident_ple

# Each block fits signed 32-bit byte offsets. Leave spare Metal buffer slots for I/O.
_BLOCK_BYTES = 1 << 30
_MAX_BLOCKS = 24
_LANGUAGE = "mlx_vlm.models.qwen4_exp.language"


def _layout(embedding: Any, mx: Any, fp8_cls: type) -> tuple[int, int] | None:
    table = getattr(embedding, "ngram_embedding", None)
    if (
        type(embedding).__module__ != _LANGUAGE
        or type(embedding).__name__ != "Qwen4ExpNGramEmbedding"
        or type(table).__module__ != _LANGUAGE
        or type(table).__name__ != "ShardedEmbedding"
        or not table.shards
        or not all(type(shard) is fp8_cls for shard in table.shards)
    ):
        return None
    width = table.dims
    sizes = tuple(s.num_embeddings for s in table.shards)
    offsets = tuple(accumulate(sizes, initial=0))
    scale = table.shards[0]._scale
    if (
        width <= 0 or width > _BLOCK_BYTES or width % 4
        or table.shard_sizes != sizes or table.shard_offsets != offsets
        or offsets[-1] >= 2**31 or min(sizes) <= 0
        or scale.shape != () or scale.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or any(s.dims != width or s._scale is not scale for s in table.shards)
    ):
        return None
    block_rows = _BLOCK_BYTES // width
    if offsets[-1] > _MAX_BLOCKS * block_rows:
        return None
    return offsets[-1] * width, block_rows


def _upload(mx: Any, table: Any, block_rows: int) -> list[Any]:
    """Stream each source row once, staging at most one block at a time."""
    import numpy as np

    rows = table.shard_offsets[-1]
    source = iter(table.shards)
    shard, pos = next(source), 0
    blocks = []
    for start in range(0, rows, block_rows):
        n = min(rows - start, block_rows)
        buf = np.empty((n, table.dims), dtype=np.uint8)
        dest = 0
        while dest < n:
            if pos == shard.num_embeddings:
                shard, pos = next(source), 0
            take = min(n - dest, shard.num_embeddings - pos)
            buf[dest:dest + take] = shard._rows[pos:pos + take]
            dest += take
            pos += take
        block = mx.array(buf.view(np.uint32), dtype=mx.uint32)
        mx.eval(block)
        blocks.append(block)
        del buf
    return blocks


def _make_gather(mx: Any, table: Any, block_rows: int) -> Any:
    blocks = _upload(mx, table, block_rows)
    rows, words = table.shard_offsets[-1], table.dims // 4
    names = [f"block{i}" for i in range(len(blocks))]
    cases = "\n".join(f"case {i}u: value = {name}[idx]; break;" for i, name in enumerate(names))
    source = f"""
        uint p = thread_position_in_grid.x;
        uint row = uint(ids[p / {words}u]);
        uint idx = (row % {block_rows}u) * {words}u + p % {words}u;
        uint value = 0u;
        if (row < {rows}u) {{
            switch (row / {block_rows}u) {{
                {cases}
                default: break;
            }}
        }}
        packed[p] = value;
    """
    kernel = mx.fast.metal_kernel(
        name=f"utq_fp8_ple_{rows}_{words}_{block_rows}",
        input_names=["ids", *names], output_names=["packed"], source=source,
    )
    scale = table.shards[0]._scale

    def gather(ids: Any) -> Any:
        # Only called inside Qwen4's modulo-and-offset hash. The public
        # ShardedEmbedding still checks arbitrary user-provided indices.
        count = ids.size * words
        if not count or count >= 2**32 or ids.dtype != mx.int64:
            return table(ids)
        packed, = kernel(
            inputs=[ids, *blocks], grid=(count, 1, 1),
            threadgroup=(min(count, 256), 1, 1),
            output_shapes=[(*ids.shape, words)], output_dtypes=[mx.uint32],
        )
        values = mx.from_fp8(packed.view(mx.uint8), dtype=mx.bfloat16) * scale
        # The sharded implementation scatters each value into +0 exactly once.
        return mx.zeros_like(values) + values

    return gather


def _resident(embedding: Any, gather: Any) -> Any:
    base = type(embedding)

    class ResidentFP8NGramEmbedding(base):
        def __init__(self) -> None:
            # Preserve the MLX module dictionary, including the original
            # checked table and the config-derived, loadable hash parameters.
            dict.update(self, embedding)
            vars(self).update(vars(embedding))

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            # A shallow per-call view sees current parameters and cache state.
            # Never rebind a shared module or change mlx-vlm's class globally.
            view = copy.copy(self)
            object.__setattr__(view, "ngram_embedding", gather)
            return base.__call__(view, *args, **kwargs)

    return ResidentFP8NGramEmbedding()


def install_resident_fp8_ple(model: Any, *, extra_required_bytes: int) -> int:
    """Opt in with UTQ_MLX_RESIDENT_PLE=1. Return the number of promoted tables."""
    if resident_ple_mode() != "1" or getattr(sys.modules.get("mlx_vlm"), "__version__", None) != "0.8.5":
        return 0
    mx, _ = _pkg()._require_mlx()
    fp8_cls = _get_offloaded_fp8_ngram_embedding_cls()
    targets = []
    for layer in _find_model_layers(model):
        ple = getattr(layer, "ple", None)
        embedding = getattr(ple, "ple_embedding", None)
        layout = _layout(embedding, mx, fp8_cls)
        if layout is not None:
            targets.append((ple, *layout))
    if not targets:
        return 0
    info = dict(mx.device_info())
    if not (info.get("max_recommended_working_set_size") or info.get("memory_size")):
        raise MemoryError("Cannot determine the working set for resident FP8 PLE")
    total = sum(size for _, size, _ in targets)
    staging = min(_BLOCK_BYTES, max(size for _, size, _ in targets))
    if not want_resident_ple(
        "1", total + staging, info, int(mx.get_active_memory()),
        extra_required_bytes=extra_required_bytes,
    ):
        return 0
    replacements = []
    for ple, _, block_rows in targets:
        embedding = ple.ple_embedding
        gather = _make_gather(mx, embedding.ngram_embedding, block_rows)
        replacements.append((ple, _resident(embedding, gather)))
    for ple, replacement in replacements:
        ple.ple_embedding = replacement
    setattr(model, "_utq_fp8_ple_resident", True)
    return len(replacements)
