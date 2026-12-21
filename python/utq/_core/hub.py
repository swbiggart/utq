# SPDX-License-Identifier: Apache-2.0
"""Local-first checkpoint path / Hugging Face Hub snapshot resolver (stdlib top-level; lazy hub import)."""
from __future__ import annotations

import pathlib
from typing import Iterable


def is_local_checkpoint_dir(repo_or_dir: str | pathlib.Path) -> bool:
    """Return True if `repo_or_dir` resolves to an existing local directory."""
    return pathlib.Path(repo_or_dir).expanduser().is_dir()


def resolve_repo_or_dir(
    repo_or_dir: str | pathlib.Path,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    allow_patterns: Iterable[str] | None = None,
    ignore_patterns: Iterable[str] | None = None,
) -> pathlib.Path:
    """Return local directory path for a checkpoint directory or Hugging Face Hub repo ID.

    Local directories return immediately with zero third-party imports. Hub repo IDs
    lazily import `huggingface_hub.snapshot_download` only when needed.
    """
    cand = pathlib.Path(repo_or_dir).expanduser()
    if cand.is_dir():
        return cand

    repo_id = str(repo_or_dir).strip()
    if not repo_id:
        raise ValueError("Empty checkpoint path or Hugging Face repo ID")

    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FileNotFoundError(
            f"Checkpoint directory does not exist locally ({cand}) and `huggingface_hub` is not installed "
            "to download a Hub repo ID (install with `pip install huggingface_hub`)."
        ) from exc

    kwargs: dict[str, object] = {
        "repo_id": repo_id,
        "revision": revision,
        "local_files_only": local_files_only,
    }
    if allow_patterns is not None:
        kwargs["allow_patterns"] = list(allow_patterns)
    if ignore_patterns is not None:
        kwargs["ignore_patterns"] = list(ignore_patterns)
    local_dir = snapshot_download(**kwargs)
    return pathlib.Path(local_dir)


__all__ = [
    "is_local_checkpoint_dir",
    "resolve_repo_or_dir",
]
