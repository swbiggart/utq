# SPDX-License-Identifier: Apache-2.0
"""Operator approvals scoped to one reproducible local discovery report."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import stat
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from .._core.env import env_str
from .._core.overlay import (
    OVERLAY_BUNDLED_SUBDIR, reject_untrusted_config_keys, resolve_overlay_base_dir,
)
from .._core.paths import (
    assert_contained_file, assert_non_symlink_subdir, assert_safe_output_file,
    is_regular_file_or_symlink, unique_object,
)
from .classify import DiscoveryReportError
from .report import (
    DISCOVERY_REPORT_SCHEMA, _LINK_WARNING, _inventory, _json_digest, _remote_errors, build_discovery_report,
)


class CliUsageError(Exception):
    """CLI argument or usage error (exits with status code 2)."""


def init_operator_key(path: str | Path) -> Path:
    """Create a private key exclusively, including when two operators race to initialize it."""
    path = assert_safe_output_file(Path(path).expanduser(), "discovery key")
    key = (secrets.token_hex(32) + "\n").encode("ascii")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(key)
        stream.flush()
        os.fsync(fd)
    return path


def _read_path(filename, label):
    path = Path(filename).expanduser()
    if not path.is_file():
        raise DiscoveryReportError(f"Expected a regular {label} file")
    try:
        return assert_safe_output_file(path, label)
    except (OSError, ValueError, RuntimeError) as exc:
        raise DiscoveryReportError(f"Cannot read {label} through an unsafe path or symlink: {path}") from exc


def _read_key_bytes(key_file: str | Path) -> bytes:
    path = _read_path(key_file, "discovery key")
    with path.open("rb") as stream:
        mode = os.fstat(stream.fileno()).st_mode
        if not stat.S_ISREG(mode):
            raise DiscoveryReportError("Discovery key must be a regular file")
        if os.name == "posix" and mode & 0o077:
            raise DiscoveryReportError("Discovery key must be private (chmod 600)")
        key = stream.read().strip()
    if len(b"".join(key.split())) < 32:
        raise DiscoveryReportError("Discovery key needs at least 32 non-whitespace bytes")
    return key


def canonical_report_sha256(report: dict) -> str:
    return _json_digest({key: value for key, value in report.items() if key != "approval"})


def _check_report(report):
    if not isinstance(report, dict) or report.get("schema_version") != DISCOVERY_REPORT_SCHEMA:
        raise DiscoveryReportError(f"Expected a {DISCOVERY_REPORT_SCHEMA} report")
    try:
        if _LINK_WARNING in report.get("warnings", []):
            raise DiscoveryReportError(_LINK_WARNING)
        if report.get("errors") != [] or _remote_errors(report["remote_code"]):
            raise DiscoveryReportError("Cannot approve a report with errors")
    except (AttributeError, KeyError, TypeError) as exc:
        raise DiscoveryReportError("Malformed remote code inventory") from exc
    fingerprint = report.get("checkpoint_fingerprint_sha256")
    if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
        raise DiscoveryReportError("Invalid checkpoint fingerprint")


def _signature(key, digest, fingerprint, operator, approved_at, allow_remote_code):
    for name, value in (("operator", operator), ("approved_at", approved_at)):
        if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
            raise DiscoveryReportError(f"Expected a nonempty, single-line {name}")
    if type(allow_remote_code) is not bool:
        raise DiscoveryReportError("allow_remote_code must be boolean")
    message = (
        f"{DISCOVERY_REPORT_SCHEMA}\n{digest}\n{fingerprint}\n{operator}\n{approved_at}\n{int(allow_remote_code)}\n"
    )
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def sign_discovery_report(report, *, key_file, operator, allow_remote_code=False, approved_at=None):
    """Sign the complete inventory and decisions, including the explicit remote-code consent bit."""
    _check_report(report)
    if approved_at is None:
        approved_at = datetime.now(timezone.utc).isoformat()
    key = _read_key_bytes(key_file)
    digest = canonical_report_sha256(report)
    signature = _signature(
        key, digest, report["checkpoint_fingerprint_sha256"], operator, approved_at, allow_remote_code
    )
    return {**deepcopy(report), "approval": {
        "scheme": "hmac-sha256", "operator": operator, "approved_at": approved_at,
        "allow_remote_code": allow_remote_code, "report_sha256": digest,
        "key_fingerprint": hashlib.sha256(key).hexdigest()[:16], "signature": signature,
    }}


def _match(actual, expected, field):
    if not isinstance(actual, str) or not actual.isascii() or not hmac.compare_digest(actual, expected):
        raise DiscoveryReportError(f"Discovery {field} mismatch")


def _verify(report, model_dir, key_file, require_remote_code_approval):
    _check_report(report)
    approval = report.get("approval")
    if not isinstance(approval, dict) or approval.get("scheme") != "hmac-sha256":
        raise DiscoveryReportError("Expected a signed discovery report with hmac-sha256 approval")
    if approval.keys() != {
        "scheme", "operator", "approved_at", "allow_remote_code", "report_sha256", "key_fingerprint", "signature",
    }:
        raise DiscoveryReportError("Malformed discovery approval")
    key = _read_key_bytes(key_file)
    digest = canonical_report_sha256(report)
    fingerprint = report["checkpoint_fingerprint_sha256"]
    _match(approval["report_sha256"], digest, "report digest")
    _match(approval["key_fingerprint"], hashlib.sha256(key).hexdigest()[:16], "key fingerprint")
    signature = _signature(
        key, digest, fingerprint, approval["operator"], approval["approved_at"], approval["allow_remote_code"]
    )
    _match(approval["signature"], signature, "signature")
    if require_remote_code_approval and approval["allow_remote_code"] is not True:
        raise DiscoveryReportError("Remote code requires explicit --approve-remote-code")
    live = build_discovery_report(model_dir, scope=report["scope"], for_approval=True)
    if live["errors"] or live["remote_code"] != report["remote_code"]:
        raise DiscoveryReportError("Live remote code inventory changed or discovery failed")
    _match(live["checkpoint_fingerprint_sha256"], fingerprint, "checkpoint fingerprint")
    _match(canonical_report_sha256(live), digest, "live report digest")
    return report


def verify_discovery_report(report_path, *, model_dir, key_file, require_remote_code_approval=False):
    """Verify the signature and regenerate the complete report from the local checkpoint."""
    try:
        path = _read_path(report_path, "discovery report")
        report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        return _verify(report, model_dir, key_file, require_remote_code_approval)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise DiscoveryReportError(str(exc)) from exc


def _local(spec):
    if not spec or not str(spec).strip() or not Path(spec).expanduser().is_dir():
        raise DiscoveryReportError("Download the checkpoint first and use a local directory instead of a Hub ID")
    return Path(spec).expanduser().resolve(strict=True)


def _is_overlay(root):
    name = "utq_config.json"
    path = assert_contained_file(root, name, "discovery overlay")
    if path is None:
        if (root / name).exists() or is_regular_file_or_symlink(root / name):
            raise DiscoveryReportError(f"Expected a regular file for {name}")
        return False
    cfg = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(cfg, dict):
        raise DiscoveryReportError(f"Expected an object in {name}")
    reject_untrusted_config_keys(cfg, ctx=name, forbidden=("base_dir", "base_model_dir"))
    return cfg.get("packaging_mode") == "overlay"


def approval_secondary_specs(primary, secondary, *, base_dir, policy):
    """Resolve checkpoints and bases before approval, including bases of a teacher or student."""
    primary = _local(primary)
    models = {primary, *(_local(spec) for spec in secondary if spec)}
    env_base = env_str("UTQ_BASE_MODEL_DIR")
    others = models.union(_local(spec) for spec in (base_dir, env_base) if spec)
    primary_base = None
    for model in sorted(models):
        bundled = assert_non_symlink_subdir(model, OVERLAY_BUNDLED_SUBDIR, "discovery base")
        if bundled is not None:
            others.add(bundled)
        if not _is_overlay(model):
            continue
        explicit = base_dir or (env_base if policy.allow_env_base_dir else None)
        resolved = resolve_overlay_base_dir(
            model, explicit, allow_pruned_index_shards=policy.allow_pruned_index_shards,
            use_non_expert_index=policy.use_non_expert_index, allow_env_base_dir_hint=policy.allow_env_base_dir,
        ).resolve(strict=True)
        others.add(resolved)
        if model == primary:
            primary_base = resolved
    return tuple(sorted(others - {primary})), primary_base


def verify_remote_code_approval(
    *, primary_model_spec, report_path, key_file, secondary_model_specs=(), overlay_base=None,
):
    """Require verified local code for every model participating in the command."""
    try:
        if not report_path or not key_file:
            raise DiscoveryReportError("Supply --discovery-report FILE and --discovery-key-file FILE")
        primary = _local(primary_model_spec)
        others = {_local(spec) for spec in secondary_model_specs if spec} - {primary}
        if overlay_base is not None:
            base = _local(overlay_base)
            others.add(base)
        else:
            # A direct API call can supply the external base as its sole secondary.
            base = next(iter(others)) if len(others) == 1 else None
        try:
            report = verify_discovery_report(
                report_path, model_dir=primary, key_file=key_file, require_remote_code_approval=True
            )
        except DiscoveryReportError:
            if base is None or base == primary or not _is_overlay(primary) or _inventory(primary)[-1]["required"]:
                raise
            report = verify_discovery_report(
                report_path, model_dir=base, key_file=key_file, require_remote_code_approval=True
            )
            others.remove(base)
        else:
            # The live report comparison above already checks every bundled code and config
            # digest with its base_weights/ prefix. Only external bases need a separate inventory.
            if base == primary / OVERLAY_BUNDLED_SUBDIR and _is_overlay(primary):
                others.discard(base)
        approved = _json_digest(report["remote_code"])
        for secondary in sorted(others):
            *_, other = _inventory(secondary)
            if other["required"] and _json_digest(other) != approved:
                raise DiscoveryReportError("Secondary checkpoint code differs from the approved inventory")
        return report
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        raise CliUsageError(
            f"--trust-remote-code: {exc}. Review the local files and sign with utq discover --approve-remote-code."
        ) from exc
