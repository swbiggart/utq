#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a pinned `utq_expert_hashes.bin` sidecar from uniform `utq.v1` source checkpoints.

Enables cryptographically verified per-expert local reuse from mixed K=2 checkpoints
(`utq mix --local-checkpoint`) without modifying `utq.v1` shards or requiring BF16 weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq.index._local_base import _sha256_file  # noqa: E402
from utq.index._local_reuse import (  # noqa: E402
    encode_expert_hash_sidecar,
    expert_payload_sha256,
    read_local_projection_layouts,
)


def build_sidecar_from_sources(
    source_dirs: list[pathlib.Path],
    out_path: pathlib.Path,
) -> dict[str, object]:
    records: list[tuple[str, str, int, int, int, bytes]] = []
    seen_shas: set[str] = set()
    for sdir in source_dirs:
        root = sdir.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Source checkpoint directory not found: {root}")
        for sp in sorted(root.glob("*.safetensors")):
            if "L" not in sp.stem:
                continue
            sha = _sha256_file(sp)
            if sha in seen_shas:
                continue
            hdr, _, layouts, _ = read_local_projection_layouts(sp, sp.stem)
            if not layouts:
                continue
            seen_shas.add(sha)
            meta = hdr.get("__metadata__", {}) or {}
            lkey = str(meta.get("layer_idx") or sp.stem.rsplit("L", 1)[-1].lstrip("0") or "0")
            with sp.open("rb") as f:
                for pfx, lay in sorted(layouts.items()):
                    for e in range(lay.num_experts):
                        tw_off = lay.trellis_base + lay.trellis_offsets[e]
                        tw_len = lay.trellis_offsets[e + 1] - lay.trellis_offsets[e]
                        sr_len = lay.n_dim * 4
                        sr_off = lay.scales_base + e * sr_len
                        f.seek(tw_off)
                        tw_b = f.read(tw_len)
                        f.seek(sr_off)
                        sr_b = f.read(sr_len)
                        dig = expert_payload_sha256(
                            lkey, pfx, e, lay.rates[e], lay.codebooks[e], tw_b, sr_b, lay.signs_bytes
                        )
                        records.append((sha, pfx, e, lay.rates[e], lay.codebooks[e], dig))

    blob = encode_expert_hash_sidecar(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    sha256 = hashlib.sha256(blob).hexdigest()
    return {
        "ok": True,
        "out_path": str(out_path),
        "records": len(records),
        "unique_shards": len(seen_shas),
        "bytes": len(blob),
        "sha256": sha256,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build utq_expert_hashes.bin sidecar from uniform UTQ source checkpoints.")
    ap.add_argument("--source", action="append", required=True, help="Local uniform UTQ source dir (repeatable)")
    ap.add_argument("-o", "--output", required=True, help="Output utq_expert_hashes.bin path")
    ap.add_argument("--json", action="store_true", help="Output JSON summary (default)")
    args = ap.parse_args(argv)
    res = build_sidecar_from_sources([pathlib.Path(s) for s in args.source], pathlib.Path(args.output))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
