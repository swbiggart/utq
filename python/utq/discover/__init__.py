# SPDX-License-Identifier: Apache-2.0
"""Offline tensor discovery and operator approvals."""
from .classify import DiscoveryReportError, discover_tensors
from .report import DISCOVERY_REPORT_SCHEMA, build_discovery_report, compute_checkpoint_fingerprint
from .signing import init_operator_key, sign_discovery_report, verify_discovery_report, verify_remote_code_approval

__all__ = [
    "DISCOVERY_REPORT_SCHEMA", "DiscoveryReportError", "discover_tensors", "build_discovery_report",
    "compute_checkpoint_fingerprint", "init_operator_key", "sign_discovery_report", "verify_discovery_report",
    "verify_remote_code_approval",
]
