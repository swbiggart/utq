# SPDX-License-Identifier: Apache-2.0
"""Deterministic local checkpoint inventory. Weight payloads are outside the fingerprint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .._core.overlay import OVERLAY_BUNDLED_SUBDIR
from .._core.paths import assert_contained_file, assert_non_symlink_subdir, is_hf_hub_snapshot_blob, unique_object
from .._core.target_coverage import source_headers
from .classify import DiscoveryReportError, discover_tensors

DISCOVERY_REPORT_SCHEMA = "utq.discovery.v1"


def _json_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_CODE_SUFFIXES = {".py", ".pyw", ".pyc", ".pyo", ".so", ".pyd", ".dylib"}
_CONFIGS = {
    "config.json", "params.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json",
    "video_preprocessor_config.json", "image_processor_config.json", "feature_extractor_config.json",
    "generation_config.json", "adapter_config.json",
}
_EXCLUDED = {
    "utq_config.json", "utq_stats.json", "utq_quant_summary.json", "utq_recipe.json", "utq_plan.json", "utq_eval.json",
    "tokenizer.json", "vocab.json", "added_tokens.json", "special_tokens_map.json",
}
_LINK_WARNING = "Materialize symlinked files with hf download --local-dir before signing or verifying a checkpoint."
_SELECTORS = {"auto_map", "model_file", "custom_generate", "base_model_name_or_path"}


def _regular_file(root, name, linked=None):
    path = assert_contained_file(root, name, "discovery", allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,))
    if path is None:
        raise DiscoveryReportError(f"Expected a regular discovery file: {name}")
    if path.resolve(strict=True) != path:
        # Only read canonical cache links during inspection. Approval always requires materialized files.
        if linked is None or not is_hf_hub_snapshot_blob(
            root, path, mdir=root, allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,)
        ):
            raise DiscoveryReportError(f"Expected an unlinked discovery file: {name}. {_LINK_WARNING}")
        linked.add(path)
    return path


def _walk_files(root):
    # Walk explicitly so unreadable or linked subtrees cannot silently drop out of the inventory.
    todo = [root]
    while todo:
        parent = todo.pop()
        for child in sorted(parent.iterdir()):
            if child.is_dir() or (parent == root and child.name == OVERLAY_BUNDLED_SUBDIR):
                directory = assert_non_symlink_subdir(parent, child.name, "discovery directory")
                if directory is None or child.suffix.lower() == ".json":
                    raise DiscoveryReportError(f"Unexpected directory: {child}")
                todo.append(directory)
            else:
                yield child


def _code_files(root, paths, linked):
    files = []
    for rel in sorted(paths):
        digest = hashlib.sha256()
        size = 0
        with _regular_file(root, rel, linked).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
                size += len(chunk)
        files.append({"rel_path": rel, "sha256": digest.hexdigest(), "size_bytes": size})
    return files


def _selectors(obj, prefix=""):
    if isinstance(obj, list):
        for index, item in enumerate(obj):
            yield from _selectors(item, f"{prefix}{index}.")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if key in _SELECTORS:
                yield prefix, key, value
            elif isinstance(value, (dict, list)):
                yield from _selectors(value, f"{prefix}{key}.")


def _inventory_paths(root):
    configs, code = [], set()
    for path in _walk_files(root):
        name = path.name.lower()
        if path.suffix.lower() in _CODE_SUFFIXES:
            code.add(path.relative_to(root).as_posix())
        elif name.endswith(".json") and not name.endswith(".safetensors.index.json") and name not in _EXCLUDED:
            configs.append(path)
    return configs, code


def _configs(root, paths, linked):
    for path in paths:
        name = path.name.lower()
        rel = path.relative_to(root).as_posix()
        raw = _regular_file(root, rel, linked).read_bytes()
        obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
        if name in _CONFIGS and not isinstance(obj, dict):
            raise DiscoveryReportError(f"{name} must contain an object")
        selectors = list(_selectors(obj))
        if name in _CONFIGS or selectors:
            yield path, obj, hashlib.sha256(raw).hexdigest(), selectors


def _add_auto_map(auto_map, prefix, mapping, tokenizer):
    if tokenizer and isinstance(mapping, list):
        mapping = {"AutoTokenizer": mapping}
    if not isinstance(mapping, dict):
        raise DiscoveryReportError(f"Invalid {prefix}auto_map")
    for key, value in mapping.items():
        qualified = prefix + key
        if qualified in auto_map:
            raise DiscoveryReportError(f"Ambiguous auto_map entry: {qualified}")
        auto_map[qualified] = value


def _inventory(root, *, linked=None):
    config, params = {}, {}
    hashes, auto_map, redirects = {}, {}, {}
    declared = set()
    configs, code_paths = _inventory_paths(root)
    for path, obj, digest, selectors in _configs(root, configs, linked):
        rel = path.relative_to(root).as_posix()
        hashes[rel] = digest
        if rel == "config.json":
            config = obj
        elif rel == "params.json":
            params = obj
        for nested, key, value in selectors:
            prefix = ("" if rel == "config.json" else rel[:-5] + ".") + nested
            if key == "auto_map":
                _add_auto_map(auto_map, prefix, value, path.name.lower() == "tokenizer_config.json")
            elif key == "model_file":
                targets = value if isinstance(value, list) else [value]
                if not targets or not all(isinstance(target, str) and target for target in targets):
                    raise DiscoveryReportError(f"Invalid {prefix}model_file")
                for target in targets:
                    declared.add(_regular_file(path.parent, target, linked).relative_to(root).as_posix())
            else:
                field = prefix + key
                if field in redirects:
                    raise DiscoveryReportError(f"Ambiguous redirect: {field}")
                redirects[field] = value
    files = _code_files(root, code_paths | declared, linked)
    remote = {
        "required": bool(auto_map or files or redirects), "auto_map": dict(sorted(auto_map.items())),
        "python_files": files, "model_files": sorted(declared), "redirects": redirects,
    }
    return config, params, hashes, remote


def _remote_errors(remote):
    errors = []
    for key, value in remote["auto_map"].items():
        refs = value if isinstance(value, list) else [value]
        for ref in refs:
            if ref is not None and (
                not isinstance(ref, str) or "--" in ref or not all(part.isidentifier() for part in ref.split("."))
            ):
                errors.append(f"Expected a local Python reference for auto_map entry {key}")
                break
    # These loader redirects can resolve independently of the reviewed checkpoint.
    for field in sorted(remote["redirects"]):
        errors.append(f"Cannot approve a checkpoint redirect through {field}")
    return errors


def _snapshot(model_dir, *, linked):
    root = Path(model_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise DiscoveryReportError("Discovery requires a local checkpoint directory")
    config, params, hashes, remote = _inventory(root, linked=linked)
    headers = source_headers(root)
    if not headers:
        raise DiscoveryReportError("Checkpoint contains no tensor headers")
    fingerprint = _json_digest({
        "headers": [(key, *headers[key]) for key in sorted(headers)],
        "config_sha256": hashes, "python_files": remote["python_files"],
    })
    return root, headers, config, params, remote, fingerprint


def compute_checkpoint_fingerprint(model_dir: str | Path) -> str:
    """Hash header tuples, raw configuration digests and the recursive code inventory."""
    try:
        return _snapshot(model_dir, linked=set())[-1]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        raise DiscoveryReportError(str(exc)) from exc


def _summary(tensors):
    result = {"by_decision": {}, "by_reason": {}}
    for entry in tensors:
        for field in ("decision", "reason"):
            bucket = result[f"by_{field}"].setdefault(entry[field], {"count": 0, "bytes": 0})
            bucket["count"] += 1
            bucket["bytes"] += entry["nbytes"]
    return result


def build_discovery_report(model_dir: str | Path, *, scope: str = "auto", for_approval: bool = False) -> dict:
    """Read a single header snapshot and derive both decisions and fingerprint from it."""
    try:
        linked = None if for_approval else set()
        root, headers, config, params, remote, fingerprint = _snapshot(model_dir, linked=linked)
        discovery = discover_tensors(headers, config, scope=scope, params=params)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        raise DiscoveryReportError(str(exc)) from exc
    backbone = discovery["backbone"]
    warnings = [_LINK_WARNING] if linked else []
    if not backbone["layer_ids"]:
        warnings.append("No text backbone found")
    elif backbone["config_num_hidden_layers"] not in (None, backbone["num_layers"]):
        warnings.append("Discovered layer count differs from configuration")
    return {
        "schema_version": DISCOVERY_REPORT_SCHEMA, "model_dir_name": root.name,
        "checkpoint_fingerprint_sha256": fingerprint, **discovery, "remote_code": remote,
        "summary": _summary(discovery["tensors"]), "warnings": warnings,
        "errors": _remote_errors(remote), "approval": None,
    }
