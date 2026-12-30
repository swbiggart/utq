# SPDX-License-Identifier: Apache-2.0
"""CLI integration for vision weights, independent of decoder calibration and allocation."""
from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path

from .._cli_util import CliUsageError
from .._core.paths import (
    assert_contained_file, assert_safe_output_dir, assert_safe_output_file, is_regular_file_or_symlink,
    read_safetensors_header,
)
from .._core.shard import link_or_copy_atomic
from ..allocate import read_checkpoint_tensor_headers
from ..pack import verify_utq_dir
from .detect import is_vision_tensor_key
from .plan import VISION_SHARD_NAME, validate_vision_plan
from .runner import prune_stale_vision_shard, quantize_vision_tower, verify_vision_source


def add_vision_option(parser):
    parser.add_argument("--vision-bpw", metavar="BPW",
                        help="Quantize 2D visual linear weights at 1.0-8.0 bpw in half-bit steps (identity Hessian)")


def preflight_vision(args, model_dir, *, omit_passthrough=False):
    bpw = getattr(args, "vision_bpw", None)
    if bpw is None:
        return None
    try:
        plan = validate_vision_plan(
            model_dir, bpw, cb_id=args.codebook_id, exclude_prefixes=args.exclude_prefix,
            omit_passthrough=omit_passthrough,
        )
    except (ValueError, OSError) as exc:
        raise CliUsageError(str(exc)) from exc
    return {"vision_bpw": plan.bpw_x2 / 2, "vision_tensor_count": len(plan.targets),
            "vision_header_sha256": plan.vision_weights_sha256}


def _has_quantized_vision(root: Path) -> bool:
    if (root / VISION_SHARD_NAME).is_file():
        return True
    for shard in root.glob("*.safetensors"):
        path = assert_contained_file(root, shard.name, "utq finalize")
        if path is None:
            continue
        header = read_safetensors_header(path)[0]
        if any(key.endswith(".trellis") and is_vision_tensor_key(key) for key in header):
            return True
    return False


def preflight_finalize_vision(out_dir, base_dir, *, exclude_prefixes=None, complete=False):
    """Keep the visual passthrough weights needed alongside quantized projections."""
    verify_vision_source(out_dir, base_dir)
    if not complete or base_dir is None or not exclude_prefixes or not _has_quantized_vision(Path(out_dir)):
        return
    excluded = (exclude_prefixes,) if isinstance(exclude_prefixes, str) else tuple(exclude_prefixes)
    for key in read_checkpoint_tensor_headers(base_dir):
        if key.startswith(excluded) and is_vision_tensor_key(key):
            raise CliUsageError(
                f"--exclude-prefix cannot omit visual weights such as {key!r} from complete packaging "
                f"while {out_dir} contains quantized vision tensors."
            )


def run_vision(args, model_dir, out_dir, gpus, block_ldl, warm_steps):
    if getattr(args, "vision_bpw", None) is None:
        prune_stale_vision_shard(out_dir)
        return None
    import torch

    from ..pipeline.config import _resolve_quantize_backend
    from ..sequential.progress import deterministic_execution

    backend, devices = _resolve_quantize_backend(args.device, gpus, torch)
    with deterministic_execution(args.deterministic, seed=args.seed):
        result = quantize_vision_tower(
            model_dir=model_dir, out_dir=out_dir, vision_bpw=args.vision_bpw, cb_id=args.codebook_id,
            backend=backend, device_id=devices[0], damp=args.hessian_damping, block_ldl=block_ldl,
            warm_steps=warm_steps, seed=args.seed, resume=not args.no_resume, exclude_prefixes=args.exclude_prefix,
        )
    verify_vision_source(out_dir, model_dir, required=True)
    return result


def _preflight_decoder(cfg):
    """Run the decoder's read-only checks before changing the vision shard."""
    from ..allocate import bpw_to_bpw_x2, extract_plan_aux_bpw
    from ..embed_head import validate_embed_head_plan
    from ..pack.verify_dir import _has_license_file
    from ..pipeline.config import _prepare_plan_and_scope, _resolve_dense_rate_cb, _resolve_plan_rates

    if cfg.hessian_dir is None and cfg.dense_hessian_dir is None:
        if cfg.mode == "sequential":
            raise ValueError("Sequential mode requires Hessians. Pass --hessian-dir.")
        if not cfg.allow_no_hessian:
            raise ValueError("Refusing to quantize without Hessians. Pass --hessian-dir or --allow-rtn-fallback.")
    plan, _, selected = _prepare_plan_and_scope(cfg)  # Includes per-target Hessian validation.
    if selected is not None:
        _resolve_plan_rates(cfg, plan, selected)
    _resolve_dense_rate_cb(cfg, plan)
    embed, head = extract_plan_aux_bpw(plan) if plan else (None, None)
    for flag, value, planned in (("--embed-bpw", cfg.embed_rate, embed), ("--lm-head-bpw", cfg.lm_head_rate, head)):
        if value is not None and planned is not None and bpw_to_bpw_x2(value) != bpw_to_bpw_x2(planned):
            raise ValueError(f"{flag} {value} conflicts with planned bpw {planned} in {cfg.plan_path}")
    validate_embed_head_plan(
        model_dir=cfg.model_dir, embed_rate=cfg.embed_rate or embed, lm_head_rate=cfg.lm_head_rate or head,
        lm_head_hessian=cfg.lm_head_hessian, lm_head_fisher=cfg.lm_head_fisher, no_lm_head_fisher=cfg.no_lm_head_fisher,
        hessian_dir=cfg.hessian_dir, cb_id=cfg.codebook_id, allow_no_hessian=cfg.allow_no_hessian,
        validate_hessian_contents=True,
    )
    if cfg.require_license and not _has_license_file(cfg.model_dir):
        raise FileNotFoundError(f"Missing upstream LICENSE in {cfg.model_dir}")


@contextmanager
def _preserve_vision(root, *, prune):
    """Hide stale shards from finalization or keep the old vision file available for resume."""
    shard = root / VISION_SHARD_NAME
    assert_safe_output_dir(root, "utq quantize")
    with tempfile.TemporaryDirectory(dir=root, prefix=".utq-vision-") as folder:
        stash = Path(folder)
        if not prune and assert_safe_output_file(shard, "utq quantize").is_file():
            # The writer publishes by atomic replacement, so a hard link retains the old bytes.
            link_or_copy_atomic(shard, stash / shard.name)
        try:
            if prune:
                for path in [shard, *root.glob("model-utq-passthrough*.safetensors")]:
                    if is_regular_file_or_symlink(path):
                        path.replace(stash / path.name)
            yield
        except BaseException:
            if not prune and not is_regular_file_or_symlink(stash / shard.name):
                shard.unlink(missing_ok=True)
            for backup in stash.iterdir():
                backup.replace(root / backup.name)
            raise


def quantize_with_vision(args, cfg, quantize_model, resolved_plugin):
    """Let the decoder runner finalize all shards with its complete layer records."""
    kwargs = {"resolved_plugin": resolved_plugin} if resolved_plugin is not None else {}
    requested = getattr(args, "vision_bpw", None) is not None
    if not requested and (not cfg.finalize or cfg.layers is not None):
        if cfg.finalize:
            verify_vision_source(cfg.out_dir, cfg.model_dir)
        return quantize_model(cfg, **kwargs)

    if resolved_plugin is None:
        _preflight_decoder(cfg)
    with _preserve_vision(cfg.out_dir, prune=not requested):
        if requested:
            vision = run_vision(args, cfg.model_dir, cfg.out_dir, cfg.gpus, cfg.block_ldl, cfg.warm_steps)
        result = quantize_model(cfg, **kwargs)
    if requested:
        if cfg.finalize:
            verify_utq_dir(cfg.out_dir, strict_utq=True, strict_align=True)
        result["vision"] = vision
    return result
