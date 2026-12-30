# SPDX-License-Identifier: Apache-2.0
"""Destination checks and upstream license files for overlay publication."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def _is_repo_not_found_error(exc: Exception) -> bool:
    if type(exc).__name__ != "RepositoryNotFoundError":
        return False
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    return status is not None and int(status) == 404


def _assert_repo_visibility_safe(
    api: Any,
    repo_id: str,
    *,
    want_private: bool,
    must_exist: bool = False,
) -> None:
    """Fail closed if `want_private=True` and visibility cannot be confirmed strictly private."""
    if not want_private:
        return
    if not hasattr(api, "repo_info"):
        raise RuntimeError(
            f"Refusing to publish private UTQ recipe to {repo_id!r}: API client lacks repo_info() visibility check"
        )
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model")
    except Exception as exc:
        if not must_exist and _is_repo_not_found_error(exc):
            return
        raise RuntimeError(
            f"Refusing to publish private UTQ recipe to {repo_id!r}: failed to verify repo visibility ({exc})"
        ) from exc
    priv = getattr(info, "private", None) if info is not None else None
    if priv is False:
        raise ValueError(
            f"Refusing to publish private UTQ recipe to existing PUBLIC repo {repo_id!r}; "
            "pass --public explicitly or target a new/private repo."
        )
    if priv is not True:
        raise ValueError(
            f"Refusing to publish private UTQ recipe to {repo_id!r}: could not confirm private visibility "
            f"(got private={priv!r})."
        )


def _license_files(base: Path | None) -> dict[str, bytes]:
    from .._core.paths import assert_contained_file
    from ..cli.cmd_publish import _scan

    files = {}
    if base is not None:
        for item in sorted(base.iterdir()):
            if not item.name.upper().startswith(("LICENSE", "MODEL_LICENSE")):
                continue
            path = assert_contained_file(base, item.name, "publish upstream license")
            if path is not None:
                data = path.read_bytes()
                _scan(item.name, item.name)
                _scan(data.decode("utf-8"), item.name)
                files[item.name] = data
    return files
