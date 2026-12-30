# SPDX-License-Identifier: Apache-2.0
"""Select vision matrices from source headers without loading weights."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .._core.shard import _scan_checkpoint_shard_keys, tensor_weight_content_fingerprint
from ..allocate import bpw_to_bpw_x2, read_checkpoint_tensor_headers
from ..pack import default_codebook_for_bpw_x2, valid_bpw_codebook
from .detect import is_vision_tensor_key

VISION_SHARD_NAME = "model-utq-vision.safetensors"
_NON_LINEAR = re.compile(
    r"embed|bias|norm|token|latent|scale|temperature|lookup|position|(?:^|_)pos(?:_|$)|(?:^|_)ln(?:_|[0-9]|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VisionTarget:
    key: str
    dtype: str
    shape: tuple[int, int]

    @property
    def prefix(self) -> str:
        return self.key.removesuffix(".weight")


@dataclass(frozen=True)
class VisionPlan:
    targets: tuple[VisionTarget, ...]
    bpw_x2: int
    codebook_id: int
    vision_weights_sha256: str


def parse_vision_bpw(bpw: str | float, flag_name: str = "--vision-bpw") -> int:
    """Return twice the requested precision, rejecting even near half-bit values."""
    try:
        value = bpw_to_bpw_x2(bpw)
        if Decimal(str(bpw)) == Decimal(value) / 2:
            return value
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        pass
    raise ValueError(f"Invalid {flag_name} {bpw!r}: expected exact half-bit bpw in 1.0..6.0")


def discover_vision_linear_targets(model_dir, *, exclude_prefixes=None, omit_passthrough=False) -> list[VisionTarget]:
    excluded = (exclude_prefixes,) if isinstance(exclude_prefixes, str) else tuple(exclude_prefixes or ())
    if not all(isinstance(p, str) and p.strip() for p in excluded):
        raise ValueError("--exclude-prefix requires a non-empty prefix")
    targets = []
    headers = read_checkpoint_tensor_headers(model_dir)
    for key, (dtype, shape, _) in sorted(headers.items()):
        if not is_vision_tensor_key(key):
            continue
        if key.startswith(excluded):
            if omit_passthrough:
                raise ValueError(
                    f"--exclude-prefix omits tensors from the output checkpoint, including {key!r}. "
                    "With --vision-bpw, utq convert cannot exclude a prefix that overlaps visual weights."
                )
            continue
        if not key.endswith(".weight") or dtype not in ("BF16", "F16", "F32") or len(shape) != 2 or min(shape) < 32:
            continue
        if key.endswith(".out_proj.weight"):
            # MultiheadAttention reads out_proj.weight directly instead of calling the module.
            stem = key.removesuffix(".out_proj.weight")
            if f"{stem}.in_proj_weight" in headers or f"{stem}.q_proj_weight" in headers:
                continue
        parts = key.removesuffix(".weight").split(".")
        leaf = next(part for part in reversed(parts) if not part.isdigit())
        if leaf.lower() in ("gate", "router") or _NON_LINEAR.search(leaf):
            continue
        targets.append(VisionTarget(key, dtype, tuple(shape)))
    return targets


def weights_digest(model_dir, targets, *, content: bool) -> str:
    """Bind sorted tensor identities to either header geometry or source byte-range fingerprints."""
    shards = _scan_checkpoint_shard_keys(Path(model_dir)) if content else None
    digest = hashlib.sha256()
    for t in sorted(targets, key=lambda t: t.key):
        row = [t.key, t.dtype, t.shape]
        if content:
            fp = tensor_weight_content_fingerprint(model_dir, t.key, shard_map_cache=shards)
            if fp in ("missing", "empty"):
                raise ValueError(f"Missing source tensor {t.key}")
        else:
            fp = hashlib.sha256(json.dumps(row).encode()).hexdigest()
        digest.update(json.dumps([*row, fp], separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def validate_vision_plan(
    model_dir, vision_bpw, *, cb_id=None, exclude_prefixes=None, omit_passthrough=False,
) -> VisionPlan:
    rx2 = parse_vision_bpw(vision_bpw)
    cb = default_codebook_for_bpw_x2(rx2) if cb_id is None else cb_id
    if not valid_bpw_codebook(rx2, cb):
        raise ValueError(f"--vision-bpw {vision_bpw} is incompatible with --codebook-id {cb}")
    try:
        targets = tuple(discover_vision_linear_targets(
            model_dir, exclude_prefixes=exclude_prefixes, omit_passthrough=omit_passthrough,
        ))
    except FileNotFoundError as exc:
        raise ValueError(f"--vision-bpw: no eligible 2D visual linear weights available: {exc}") from exc
    if not targets:
        raise ValueError("--vision-bpw: no eligible 2D visual linear weights found or all excluded by --exclude-prefix")
    return VisionPlan(targets, rx2, cb, weights_digest(model_dir, targets, content=False))
