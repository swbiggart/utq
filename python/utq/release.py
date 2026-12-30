# SPDX-License-Identifier: Apache-2.0
"""Generate, validate and render a portable utq.release.v1 checkpoint manifest."""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

from ._core.paths import require_safe_rel_path, unique_object
from ._core.shard import sha256_file_cached
from .pack import verify_utq_dir

SCHEMA_VERSION = "utq.release.v1"
CAPABILITIES = frozenset({
    "cuda_tp", "mlx_standalone", "split_moe_remote", "contiguous_layer_partition", "metal_standalone",
})
_CONFIG = "utq_config.json"
_INDEX = "model.safetensors.index.json"
_METADATA = {_CONFIG, _INDEX}
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHARD = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors")


def _read_object(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except RecursionError as exc:
        raise ValueError(f"JSON nesting too deep in {path.name}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return obj


def _check_shard_name(name: str) -> None:
    if not isinstance(name, str) or not _SHARD.fullmatch(name):
        raise ValueError(f"Invalid release filename {name!r}")


def _fields(obj, names: set[str], label: str) -> None:
    if not isinstance(obj, dict) or obj.keys() != names:
        raise ValueError(f"{label} requires exactly {', '.join(sorted(names))}")


def _identity(model_id, capabilities) -> None:
    if not isinstance(model_id, str) or not _MODEL.fullmatch(model_id):
        raise ValueError("model_id must be an owner/model identifier")
    if not isinstance(capabilities, list) or not capabilities:
        raise ValueError("capabilities must be a nonempty array")
    for tag in capabilities:
        if not isinstance(tag, str) or tag not in CAPABILITIES:
            raise ValueError(f"Unknown capability {tag!r}")
    if len(set(capabilities)) != len(capabilities):
        raise ValueError("Duplicate capability")


def _footprint(files: dict) -> dict[str, int]:
    return {
        "total_bytes": sum(item["bytes"] for item in files.values()),
        "weight_files_bytes": sum(item["bytes"] for name, item in files.items() if name not in _METADATA),
    }


def validate_manifest(manifest: dict) -> None:
    """Raise ValueError on any schema violation or inconsistent byte total."""
    _fields(manifest, {"schema_version", "model_id", "packaging_mode", "capabilities", "files", "footprint"},
            "release manifest")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version {SCHEMA_VERSION}")
    if manifest["packaging_mode"] not in ("complete", "overlay"):
        raise ValueError("Invalid packaging_mode")
    _identity(manifest["model_id"], manifest["capabilities"])
    files = manifest["files"]
    if not isinstance(files, dict) or not _METADATA < files.keys():
        raise ValueError("files must include the UTQ config, weight index and at least one shard")
    for name, item in files.items():
        if name not in _METADATA:
            _check_shard_name(name)
        _fields(item, {"sha256", "bytes"}, name)
        if not isinstance(item["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
            raise ValueError(f"Invalid sha256 for {name}")
        if type(item["bytes"]) is not int or item["bytes"] <= 0:
            raise ValueError(f"Invalid byte count for {name}")
    footprint = manifest["footprint"]
    totals = _footprint(files)
    _fields(footprint, set(totals), "footprint")
    for key, expected in totals.items():
        if type(footprint[key]) is not int or footprint[key] != expected:
            raise ValueError(f"footprint.{key} must equal {expected}")


def load_manifest(path: str | Path) -> dict:
    """Read a local manifest, rejecting duplicate keys before validation."""
    manifest = _read_object(Path(path))
    validate_manifest(manifest)
    return manifest


def generate_manifest(model_dir: str | Path, model_id: str, capabilities: list[str]) -> dict:
    """Verify a local checkpoint and describe its config, weight index and all listed shards."""
    _identity(model_id, capabilities)
    root = Path(model_dir)
    config = require_safe_rel_path(root, _CONFIG, "release config")
    digests = _read_object(config).get("shard_sha256")
    if not isinstance(digests, dict) or not digests:
        raise ValueError("utq_config.json requires a nonempty shard_sha256 map")
    for name in digests:
        _check_shard_name(name)
    # Only stream the weights after every release filename passes validation.
    # Reuse the verified digests to avoid a second pass over the shards.
    report = verify_utq_dir(root, verify_hashes=True)
    files = {}
    for name in sorted(_METADATA | digests.keys()):
        path = require_safe_rel_path(root, name, "release file")
        digest = sha256_file_cached(path) if name in _METADATA else digests[name]
        files[name] = {"sha256": digest, "bytes": path.stat().st_size}
    manifest = dict(schema_version=SCHEMA_VERSION, model_id=model_id, packaging_mode=report["packaging_mode"],
                    capabilities=sorted(capabilities), files=files, footprint=_footprint(files))
    validate_manifest(manifest)
    return manifest


def render_commands(manifest: dict, *, tensor_parallel_size: int = 1) -> list[str]:
    """Return standalone serving examples only for declared backends. Never execute them."""
    validate_manifest(manifest)
    if type(tensor_parallel_size) is not int or tensor_parallel_size < 1:
        raise ValueError("tensor_parallel_size must be a positive integer")
    if manifest["packaging_mode"] != "complete":
        return []
    model = manifest["model_id"]
    tags = manifest["capabilities"]
    commands = []
    if "cuda_tp" in tags:
        tp = f"--tensor-parallel-size={tensor_parallel_size}"
        commands.append(shlex.join(["utq", "serve", model, "--backend", "vllm", f"--extra-arg={tp}"]))
        commands.append(shlex.join(["vllm", "serve", model, "--quantization", "utq", tp]))
    if "mlx_standalone" in tags:
        commands.append(shlex.join(["utq", "mlx", "serve", model]))
    return commands
