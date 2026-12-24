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
import os
import pathlib
import sys
import tempfile

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq._core.paths import same_dir_path, write_json_atomic  # noqa: E402
from utq.index._local_base import _sha256_file  # noqa: E402
from utq.index._local_reuse import (  # noqa: E402
    encode_expert_hash_sidecar,
    expert_payload_sha256,
    read_local_projection_layouts,
)
from utq.pack import canonical_json_sha256, validate_index_doc  # noqa: E402


def _load_validated_index(index_path: pathlib.Path) -> tuple[pathlib.Path, dict[str, object]]:
    idx_p = index_path.expanduser().resolve()
    doc = json.loads(idx_p.read_text(encoding="utf-8"))
    validate_index_doc(doc)
    return idx_p, doc


def _index_declared_shard_shas(doc: dict[str, object]) -> set[str]:
    shas: set[str] = set()
    for s in doc.get("sources") or []:  # type: ignore[union-attr]
        if not isinstance(s, dict):
            continue
        for sinfo in (s.get("shards") or {}).values():
            if isinstance(sinfo, dict) and sinfo.get("sha256"):
                shas.add(str(sinfo["sha256"]).lower())
    return shas


def pin_sidecar_in_index(index_path: pathlib.Path, sidecar_sha256: str) -> str:
    """Stamp `expert_hashes_sha256` into `utq_index.json` and recompute canonical `index_sha256`."""
    idx_p, doc = _load_validated_index(index_path)
    doc["expert_hashes_sha256"] = sidecar_sha256
    doc.pop("index_sha256", None)
    validate_index_doc(doc)
    new_sha = canonical_json_sha256(doc)
    doc["index_sha256"] = new_sha
    write_json_atomic(idx_p, doc)
    return new_sha


def _write_bytes_atomic(out_p: pathlib.Path, blob: bytes) -> None:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".tmp", dir=str(out_p.parent))
    tmp_p = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_p, out_p)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise


def build_sidecar_from_sources(
    source_dirs: list[pathlib.Path],
    out_path: pathlib.Path,
    *,
    pin_index: pathlib.Path | None = None,
) -> dict[str, object]:
    out_p = out_path.expanduser().resolve()
    resolved_sources = [sdir.expanduser().resolve() for sdir in source_dirs]
    for root in resolved_sources:
        if not root.is_dir():
            raise FileNotFoundError(f"Source checkpoint directory not found: {root}")
        if out_p == root or (out_p.exists() and same_dir_path(out_p, root)):
            raise ValueError(f"Output path {out_p} must not alias source directory {root}")

    idx_p: pathlib.Path | None = None
    idx_doc: dict[str, object] | None = None
    if pin_index is not None:
        idx_p, idx_doc = _load_validated_index(pin_index)
        if out_p == idx_p or (out_p.exists() and same_dir_path(out_p, idx_p)):
            raise ValueError(f"Output path {out_p} must not alias --pin-index {idx_p}")

    records: list[tuple[str, str, int, int, int, bytes]] = []
    seen_shas: set[str] = set()
    for root in resolved_sources:
        for sp in sorted(root.glob("*.safetensors")):
            if out_p == sp.resolve() or (out_p.exists() and same_dir_path(out_p, sp)):
                raise ValueError(f"Output path {out_p} must not alias source shard {sp}")
            if "L" not in sp.stem:
                continue
            sha = _sha256_file(sp)
            if sha in seen_shas:
                continue
            hdr, _, layouts, _ = read_local_projection_layouts(sp, sp.stem)
            if not layouts or any(k.endswith(".trellis_flat") for k in hdr if k != "__metadata__"):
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

    if not records:
        raise ValueError("No eligible uniform UTQ layer shards found in --source directories")
    if idx_doc is not None:
        declared_shas = _index_declared_shard_shas(idx_doc)
        if not (seen_shas & declared_shas):
            raise ValueError(
                f"None of the {len(seen_shas)} generated uniform shard SHA-256 digests match --pin-index {idx_p}"
            )

    blob = encode_expert_hash_sidecar(records)
    sha256 = hashlib.sha256(blob).hexdigest()
    _write_bytes_atomic(out_p, blob)
    res: dict[str, object] = {
        "ok": True,
        "out_path": str(out_p),
        "records": len(records),
        "unique_shards": len(seen_shas),
        "bytes": len(blob),
        "sha256": sha256,
    }
    if idx_p is not None:
        res["pinned_index"] = str(idx_p)
        res["index_sha256"] = pin_sidecar_in_index(idx_p, sha256)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build utq_expert_hashes.bin sidecar from uniform UTQ source checkpoints.")
    ap.add_argument("--source", action="append", required=True, help="Local uniform UTQ source dir (repeatable)")
    ap.add_argument("-o", "--output", required=True, help="Output utq_expert_hashes.bin path")
    ap.add_argument("--pin-index", default=None, help="Optional utq_index.json path to pin and rehash atomically")
    ap.add_argument("--json", action="store_true", help="Output JSON summary (default)")
    args = ap.parse_args(argv)
    res = build_sidecar_from_sources(
        [pathlib.Path(s) for s in args.source],
        pathlib.Path(args.output),
        pin_index=pathlib.Path(args.pin_index) if args.pin_index else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
