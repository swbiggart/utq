# SPDX-License-Identifier: Apache-2.0
"""CLI wrapper for `utq finalize --repackage-ple`."""
from __future__ import annotations

import argparse
import json
import pathlib

from .._cli_util import CliUsageError, fmt_size


def run_repackage_ple_cli(args: argparse.Namespace, src_dir: pathlib.Path) -> int:
    """Execute `utq finalize --repackage-ple` and print JSON or concise summary."""
    from ..pack.repackage_ple import repackage_ple_checkpoint

    raw_out = getattr(args, "output", None)
    if not raw_out or not str(raw_out).strip():
        raise CliUsageError("--repackage-ple requires -o/--output DIR")
    out_dir = pathlib.Path(str(raw_out).strip()).expanduser()
    ple_quant = str(getattr(args, "ple_quant", "none") or "none")
    ple_dir = getattr(args, "ple_dir", None)
    base_dir = getattr(args, "base_dir", None)
    verify_hashes = bool(getattr(args, "check_sha256", False))

    try:
        res = repackage_ple_checkpoint(
            src_dir,
            out_dir,
            ple_quant=ple_quant,
            ple_dir=ple_dir,
            base_model_dir=base_dir,
            verify_hashes=verify_hashes,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise CliUsageError(str(exc)) from exc

    plan_p = out_dir / "utq_plan.json"
    if plan_p.is_file():
        import json as _json
        from .plan_replay import compute_checkpoint_byte_breakdown, write_json_atomic
        try:
            plan_obj = _json.loads(plan_p.read_text(encoding="utf-8"))
            if isinstance(plan_obj, dict):
                plan_obj["byte_breakdown"] = compute_checkpoint_byte_breakdown(out_dir)
                cp = plan_obj.get("convert_params")
                eff_dtype = str(res.get("ple_embedding_dtype") or ple_quant)
                if isinstance(cp, dict):
                    cp["ple_quant"] = eff_dtype if eff_dtype in ("nf4_gs64", "int8_gs64") else "none"
                prov = plan_obj.get("provenance")
                if isinstance(prov, dict):
                    prov["repackaged_ple_dtype"] = eff_dtype
                write_json_atomic(plan_p, plan_obj)
        except (OSError, ValueError):
            pass

    if bool(getattr(args, "json", False)):
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Repackaged PLE {src_dir} -> {res.get('out_dir', out_dir)} "
            f"({res.get('ple_embedding_dtype', 'unknown')}, {fmt_size(int(res.get('total_bytes', 0)))})"
        )
    return 0


__all__ = ["run_repackage_ple_cli"]
