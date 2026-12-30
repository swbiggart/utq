# SPDX-License-Identifier: Apache-2.0
"""Build a pinned table of per-expert payload hashes for local reuse."""
from __future__ import annotations

import hashlib
import pathlib
import sys
from typing import Any

from .._core.paths import assert_safe_output_file, atomic_write_binary_stream, same_dir_path
from ..pack import validate_safe_shard_filename
from ._helpers import _HEX64_RX
from ._local_reuse import encode_expert_hash_sidecar, expert_payload_sha256, read_local_projection_layouts


def _check_outputs(outputs: list[pathlib.Path], sources: list[dict[str, Any]]) -> None:
    resolved = [p.resolve() for p in outputs]

    # On case-insensitive volumes, two new paths can alias before samefile can compare them.
    def comparison_path(path: pathlib.Path) -> pathlib.Path:
        return pathlib.Path(str(path).casefold()) if sys.platform in ("darwin", "win32") else path

    names = [comparison_path(p) for p in resolved]
    if len(outputs) == 2:
        a, b = names
        if a.is_relative_to(b) or b.is_relative_to(a) or same_dir_path(*resolved):
            raise ValueError("Expert hash output must not overlap the index output")
    for source in sources:
        if source.get("source_kind") != "local":
            raise ValueError("Expert hashes require local sources")
        root = pathlib.Path(source["local_dir"]).resolve()
        if any(p.is_relative_to(comparison_path(root)) for p in names):
            raise ValueError(f"Output must not overlap source directory {root}")
        shards = source.get("shards")
        if not shards:
            raise ValueError(f"Missing source shards in {root}")
        for shard in shards.values():
            sha = shard.get("sha256")
            if not isinstance(sha, str) or not _HEX64_RX.fullmatch(sha.lower()):
                raise ValueError(f"Missing or invalid shard sha256 in {root}")
            path = root / validate_safe_shard_filename(shard["filename"], str(root))
            if any(same_dir_path(p, path) for p in resolved):
                raise ValueError(f"Output must not alias source shard {path}")
    for path in outputs:
        if path.exists() and not path.is_file():
            raise ValueError(f"Expected a regular output file at {path}")
        assert_safe_output_file(path, "utq index build")


def build_expert_hash_sidecar(
    sources: list[dict[str, Any]],
    out_path: str | pathlib.Path,
    *,
    index_path: str | pathlib.Path | None = None,
) -> str:
    """Hash indexed local experts in source order and return the sidecar SHA-256."""
    dest = pathlib.Path(out_path).expanduser()
    _check_outputs([dest] if index_path is None else [dest, pathlib.Path(index_path)], sources)
    records = []
    for source in sources:
        root = pathlib.Path(source["local_dir"])
        for layer, shard in sorted(source["shards"].items()):
            path = root / shard["filename"]
            sha = shard["sha256"].lower()
            _, _, layouts, _ = read_local_projection_layouts(path, layer)
            if not layouts:
                raise ValueError(f"No routed projections in {path}")
            with path.open("rb") as stream:
                for prefix, layout in sorted(layouts.items()):
                    scale_size = layout.n_dim * 4
                    stream.seek(layout.scales_base)
                    scales = stream.read(scale_size * layout.num_experts)
                    if len(scales) != scale_size * layout.num_experts:
                        raise ValueError(f"Truncated scales for {prefix} in {path}")
                    stream.seek(layout.trellis_base)
                    offsets = layout.trellis_offsets
                    for i, (rate, codebook) in enumerate(zip(layout.rates, layout.codebooks)):
                        size = offsets[i + 1] - offsets[i]
                        trellis = stream.read(size)
                        if len(trellis) != size:
                            raise ValueError(f"Truncated trellis for {prefix}[{i}] in {path}")
                        digest = expert_payload_sha256(
                            layer, prefix, i, rate, codebook, trellis,
                            scales[i * scale_size : (i + 1) * scale_size], layout.signs_bytes,
                        )
                        records.append((sha, prefix, i, rate, codebook, digest))
    if not records:
        raise ValueError("No local experts to hash")
    blob = encode_expert_hash_sidecar(records)
    atomic_write_binary_stream(dest, "utq index build", lambda stream: stream.write(blob))
    return hashlib.sha256(blob).hexdigest()
