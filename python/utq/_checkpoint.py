# SPDX-License-Identifier: Apache-2.0
"""Local-first Hub resolution for commands that need checkpoint files."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from ._cli_util import CliUsageError
from ._core.hub import resolve_repo_or_dir
from ._core.paths import is_regular_file_or_symlink


def repo_id(value: str) -> str:
    name = value.strip().rstrip("/")
    parts = name.split("/")
    if name.lower().endswith((".json", ".safetensors")) or len(parts) != 2 or any(
        not re.fullmatch(r"[\w.-]{1,96}", part, re.ASCII) or part.startswith((".", "-"))
        or part.endswith((".", "-", ".git")) or ".." in part or "--" in part for part in parts
    ):
        raise CliUsageError(f"Expected a Hub repository ID in org/model form, got {value!r}")
    return name


def checkpoint_path(value: str, *, revision: str | None = None, cached: bool = False) -> Path:
    return resolve_checkpoint(value, revision=revision, cached=cached)[0]


def resolve_checkpoint(value: str, *, revision: str | None = None, cached: bool = False,
                       metadata_only: bool = False, plan: dict | None = None) -> tuple[Path, dict]:
    """Return the local path and, for Hub inputs, the identity of the immutable snapshot."""
    path = Path(value).expanduser()
    if path.exists() or is_regular_file_or_symlink(path) or value.startswith((".", "~", "/")):
        return path, {}
    try:
        repo = repo_id(value)
    except CliUsageError:
        return path, {}
    pin = (plan or {}).get("source_revision")
    if plan and plan.get("source_repo_id"):
        if plan["source_repo_id"] != repo:
            raise CliUsageError(f"--plan source repository does not match {repo}")
        if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{40}", pin):
            raise CliUsageError("Expected a source commit SHA in --plan")
        if revision and revision != pin:
            raise CliUsageError("--base-revision conflicts with the source commit in --plan")
        revision = pin
    options = {"allow_patterns": ["config.json", "model.safetensors.index.json"]} if metadata_only else {}
    try:
        path = resolve_repo_or_dir(repo, revision=revision, local_files_only=cached, **options)
    except OSError as exc:
        if isinstance(exc.__cause__, ImportError):
            raise CliUsageError('Install Hub support with pip install "utq[hub]".') from exc
        hint = " Download the source first or run utq doctor for metadata only." if cached else ""
        raise CliUsageError(f"Cannot resolve {repo}: {exc}.{hint}") from exc
    if not re.fullmatch("[0-9a-f]{40}", path.name) or (pin and path.name != pin):
        raise CliUsageError(f"Cannot verify the resolved Hub commit for {repo}")
    return path, {"source_repo_id": repo, "source_revision": path.name, "model_dir_name": repo.split("/")[1]}


def two_matrix(names: str, cfg: dict, keys: set[str]) -> bool:
    banks = defaultdict(set)
    for key in keys:
        match = re.match(r"((?:.*\.)?experts\.(?:\d+\.)?)(w[123]|(?:gate_|gate_up_|up_|down_)proj)(?:\.|$)", key)
        if match:
            banks[match[1]].add(match[2])
    ungated = any(b in ({"w1", "w2"}, {"up_proj", "down_proj"}) for b in banks.values())
    return "nemochonk" in names or ungated or (
        "hybrid_layer_pattern" in cfg and "gdp" in cfg and isinstance(cfg.get("moe"), dict)
    )
