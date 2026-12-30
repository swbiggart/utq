# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible `mlx-lm` HTTP server integration (`utq mlx serve`)."""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import pathlib

from .._cli_util import CliUsageError, validate_explicit_local_path
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR
from .._core.paths import assert_contained_file, assert_non_symlink_subdir
from ._state import DEFAULT_MLX_CORS_ORIGINS, _pkg
from .skeleton import _resolve_model_dir, _server_model_pin
from .vlm import read_mlx_raw_config, run_mlx_vlm_server, should_use_mlx_vlm


def _resolve_cors_origins(raw_origins: list[str] | None) -> list[str]:
    """Normalize `--allowed-origins` values, defaulting to localhost origins (never wildcard `*`)."""
    if not raw_origins:
        return list(DEFAULT_MLX_CORS_ORIGINS)
    origins: list[str] = []
    for item in raw_origins:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok and tok not in origins:
                origins.append(tok)
    return origins or list(DEFAULT_MLX_CORS_ORIGINS)


def _cmd_mlx_serve(args: argparse.Namespace) -> int:
    from .cli import _resolve_cli_model

    model_ref = _resolve_cli_model(args, "mlx serve")
    temp_val = getattr(args, "temperature", None)
    temperature = 0.0 if temp_val is None else float(temp_val)
    raw_origins = getattr(args, "allowed_origins", None)

    port = int(args.port)
    if not (1 <= port <= 65535):
        raise CliUsageError(f"--port must be between 1 and 65535, got {port}")
    if int(args.max_tokens) < 0:
        raise CliUsageError(f"--max-tokens must be >= 0, got {args.max_tokens}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise CliUsageError(f"--temperature must be a finite number >= 0, got {temperature}")
    top_p = float(args.top_p)
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise CliUsageError(f"--top-p must be in (0, 1], got {args.top_p}")
    if int(args.decode_concurrency) <= 0:
        raise CliUsageError(f"--decode-concurrency must be > 0, got {args.decode_concurrency}")
    if int(args.prompt_concurrency) <= 0:
        raise CliUsageError(f"--prompt-concurrency must be > 0, got {args.prompt_concurrency}")
    if int(args.prefill_step_size) <= 0:
        raise CliUsageError(f"--prefill-step-size must be > 0, got {args.prefill_step_size}")
    if int(args.prompt_cache_size) < 0:
        raise CliUsageError(f"--prompt-cache-size must be >= 0, got {args.prompt_cache_size}")
    try:
        parsed_tpl_args = json.loads(args.chat_template_args)
    except json.JSONDecodeError as exc:
        raise CliUsageError(f"--chat-template-args is not valid JSON: {exc}") from exc
    if not isinstance(parsed_tpl_args, dict):
        raise CliUsageError("--chat-template-args must decode to a JSON object (e.g. '{\"enable_thinking\": false}')")

    pkg = _pkg()
    mx, _ = pkg._require_mlx()
    validate_explicit_local_path(model_ref, "model path")
    validate_explicit_local_path(getattr(args, "base_dir", None), "--base-dir path")
    validate_explicit_local_path(getattr(args, "engram_dir", None), "--engram-dir path")

    req_backend = str(getattr(args, "backend", None) or "auto")
    if req_backend not in ("auto", "mlx_lm", "mlx_vlm"):
        raise CliUsageError(f"--backend must be 'auto', 'mlx_lm', or 'mlx_vlm', got {req_backend!r}")
    use_vlm_server = req_backend == "mlx_vlm"
    if req_backend == "auto":
        probe_dir: pathlib.Path | None = None
        try:
            probe_dir = _resolve_model_dir(model_ref, revision=args.revision)
        except Exception:
            probe_dir = None
        if probe_dir is not None:
            probe_base = (
                pathlib.Path(args.base_dir).expanduser()
                if getattr(args, "base_dir", None)
                else assert_non_symlink_subdir(
                    probe_dir, OVERLAY_BUNDLED_SUBDIR, "bundled overlay base_weights"
                )
            )
            has_cfg = (
                assert_contained_file(
                    probe_dir,
                    "config.json",
                    "model config.json",
                    allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,),
                )
                is not None
                or (
                    probe_base is not None
                    and assert_contained_file(
                        probe_base,
                        "config.json",
                        "base config.json",
                        allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,),
                    )
                    is not None
                )
            )
            if has_cfg:
                raw_cfg = read_mlx_raw_config(probe_dir, probe_base)
                use_vlm_server = should_use_mlx_vlm(raw_cfg, backend="auto")

    if use_vlm_server:
        logging.basicConfig(
            level=getattr(logging, args.log_level.upper(), logging.INFO),
            format="%(asctime)s - %(levelname)s - %(message)s",
        )
        return run_mlx_vlm_server(args, model_ref=model_ref, port=port)

    from mlx_lm import server as mlx_server
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.processors import load_processor
    from mlx_lm.utils import maybe_set_recommended_wired_limit

    select_model = _server_model_pin(model_ref, args.trust_remote_code)

    class UTQModelProvider(mlx_server.ModelProvider):
        """Drop-in `mlx_lm.server.ModelProvider` that loads `utq.v1` checkpoints (single-node and TP)."""

        def _load(
            self,
            model_path: str,
            adapter_path: str | None = None,
            draft_model_path: str | None = None,
        ) -> None:
            requested_model_path = model_path
            resolved_path = select_model(model_path, adapter_path, draft_model_path)
            if adapter_path is not None or draft_model_path is not None:
                return super()._load(resolved_path, adapter_path, draft_model_path)

            mdir = _resolve_model_dir(resolved_path, revision=getattr(self.cli_args, "revision", None))
            if not (mdir / "utq_config.json").is_file():
                super()._load(resolved_path, adapter_path, draft_model_path)
                self.model_key = (requested_model_path, adapter_path, draft_model_path)
                return

            if self.pipeline_group is not None:
                raise ValueError(
                    "UTQ MLX server supports tensor parallelism (TP), not pipeline parallelism."
                )

            self.reset()
            gc.collect()
            mx.clear_cache()

            model, tokenizer, config = pkg.load(
                mdir,
                base_dir=getattr(self.cli_args, "base_dir", None),
                engram_dir=getattr(self.cli_args, "engram_dir", None),
                allow_unverified_base=bool(getattr(self.cli_args, "allow_unverified_base", False)),
                tokenizer_config=self._tokenizer_config,
                return_config=True,
                trust_remote_code=self.cli_args.trust_remote_code,
                materialize_embedding=bool(getattr(self.cli_args, "materialize_embedding", False)),
                distributed_group=self.tensor_group,
                backend=str(getattr(self.cli_args, "backend", "mlx_lm")),
            )
            if self.is_distributed:
                mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))
            if self.cli_args.use_default_chat_template and tokenizer.chat_template is None:
                tokenizer.chat_template = tokenizer.default_chat_template

            is_batchable = all(hasattr(c, "merge") for c in make_prompt_cache(model))
            self.model_key = (requested_model_path, adapter_path, draft_model_path)
            self.model = model
            self.tokenizer = tokenizer
            self.processor = load_processor(model, config)
            self.draft_model = None
            self.is_batchable = is_batchable

    _ = maybe_set_recommended_wired_limit()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    server_ns = argparse.Namespace(
        model=model_ref,
        base_dir=getattr(args, "base_dir", None),
        engram_dir=getattr(args, "engram_dir", None),
        allow_unverified_base=bool(getattr(args, "allow_unverified_base", False)),
        revision=args.revision,
        backend="mlx_lm",
        adapter_path=None,
        host=args.host,
        port=port,
        allowed_origins=_resolve_cors_origins(raw_origins),
        draft_model=None,
        num_draft_tokens=3,
        trust_remote_code=args.trust_remote_code,
        materialize_embedding=bool(getattr(args, "materialize_embedding", False)),
        log_level=args.log_level,
        chat_template=args.chat_template,
        use_default_chat_template=args.use_default_chat_template,
        temp=temperature,
        top_p=top_p,
        top_k=0,
        min_p=0.0,
        max_tokens=int(args.max_tokens),
        chat_template_args=parsed_tpl_args,
        decode_concurrency=int(args.decode_concurrency),
        prompt_concurrency=int(args.prompt_concurrency),
        prefill_step_size=int(args.prefill_step_size),
        prompt_cache_size=int(args.prompt_cache_size),
        prompt_cache_bytes=None,
        kv_bits=None,
        kv_group_size=64,
        quantized_kv_start=0,
        pipeline=False,
    )
    mlx_server.run(args.host, port, UTQModelProvider(server_ns))
    return 0
