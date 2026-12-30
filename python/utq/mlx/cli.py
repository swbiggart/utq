# SPDX-License-Identifier: Apache-2.0
"""CLI registration (`register_cli`) and `utq mlx {generate,serve}` subcommands for `utq.mlx`."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from typing import Any

from .._cli_util import (
    add_discovery_approval_args, check_discovery_approval,
    CliUsageError,
    add_debug_flag,
    resolve_single_value,
    validate_explicit_local_path,
)
from .._core.overlay import POLICY_MLX
from ._state import _pkg
from .server import _cmd_mlx_serve


def _resolve_cli_model(args: argparse.Namespace, cmd: str) -> str:
    resolved = resolve_single_value(
        ("MODEL", getattr(args, "model_pos", None)),
        ("--model", getattr(args, "model", None)),
        required=True,
        missing_message="model path or HF repo ID is required (pass MODEL or -m/--model)",
    )
    check_discovery_approval(args, resolved, overlay_policy=POLICY_MLX)
    return str(resolved)


def _cmd_mlx_generate(args: argparse.Namespace) -> int:
    model_ref = _resolve_cli_model(args, "mlx generate")
    temp_val = getattr(args, "temperature", None)
    temperature = 0.0 if temp_val is None else float(temp_val)
    system_prompt = getattr(args, "system_prompt", None)
    thinking = getattr(args, "thinking", None)
    ignore_chat_template = bool(getattr(args, "ignore_chat_template", False))

    if int(args.max_tokens) < 0:
        raise CliUsageError(f"--max-tokens must be >= 0, got {args.max_tokens}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise CliUsageError(f"--temperature must be a finite number >= 0, got {temperature}")
    top_p = float(args.top_p)
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise CliUsageError(f"--top-p must be in (0, 1], got {args.top_p}")

    req_images = list(getattr(args, "image", None) or [])
    raw_backend = str(getattr(args, "backend", None) or "auto")
    if req_images and raw_backend == "mlx_lm":
        raise CliUsageError(
            "--image requires the mlx_vlm backend (pass --backend mlx_vlm or --backend auto, not --backend mlx_lm)"
        )
    req_backend = "mlx_vlm" if (req_images and raw_backend == "auto") else raw_backend

    pkg = _pkg()
    mx, _ = pkg._require_mlx()
    validate_explicit_local_path(model_ref, "model path")
    validate_explicit_local_path(getattr(args, "base_dir", None), "--base-dir path")
    validate_explicit_local_path(getattr(args, "engram_dir", None), "--engram-dir path")

    try:
        from mlx_lm.utils import maybe_set_recommended_wired_limit

        _ = maybe_set_recommended_wired_limit()
    except ImportError:
        pass

    dist_group = mx.distributed.init()
    use_dist = dist_group if int(dist_group.size()) > 1 else None
    is_rank0 = int(dist_group.rank()) == 0

    if args.seed is not None:
        mx.random.seed(int(args.seed))
    elif use_dist is not None and temperature > 0.0:
        mx.random.seed(0)

    t_load0 = time.perf_counter()
    loaded = pkg.load_mlx_model(
        model_ref,
        base_dir=getattr(args, "base_dir", None),
        engram_dir=getattr(args, "engram_dir", None),
        allow_unverified_base=bool(getattr(args, "allow_unverified_base", False)),
        revision=args.revision,
        return_config=True,
        trust_remote_code=args.trust_remote_code,
        materialize_embedding=bool(getattr(args, "materialize_embedding", False)),
        distributed_group=use_dist,
        backend=req_backend,
    )
    if len(loaded) == 3:
        model, tokenizer, model_cfg = loaded
    else:
        model, tokenizer = loaded
        model_cfg = {}
    if use_dist is not None:
        mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))
    load_s = time.perf_counter() - t_load0

    effective_backend = getattr(model, "_utq_mlx_backend", None) or req_backend
    use_vlm_gen = effective_backend == "mlx_vlm"
    if use_vlm_gen:
        from .vlm import iter_mlx_vlm_generate

        gen_iter = iter_mlx_vlm_generate(
            model=model,
            processor=tokenizer,
            config=model_cfg,
            prompt=args.prompt,
            images=req_images,
            max_tokens=int(args.max_tokens),
            temperature=temperature,
            top_p=top_p,
            system_prompt=system_prompt,
            thinking=thinking,
            ignore_chat_template=ignore_chat_template,
        )
    else:
        from mlx_lm.generate import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt_text = args.prompt
        if not ignore_chat_template and getattr(tokenizer, "has_chat_template", False):
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt_text})
            tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if thinking is not None:
                tpl_kwargs["enable_thinking"] = bool(thinking)
            try:
                prompt_text = tokenizer.apply_chat_template(messages, **tpl_kwargs)
            except TypeError as exc:
                if thinking is not None:
                    raise ValueError(
                        f"Tokenizer apply_chat_template() rejected explicit --thinking/--no-thinking: {exc}. "
                        "Omit --thinking/--no-thinking for tokenizers without thinking controls."
                    ) from exc
                raise

        sampler = make_sampler(temp=temperature, top_p=top_p)
        gen_iter = stream_generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=int(args.max_tokens),
            sampler=sampler,
        )

    pieces: list[str] = []
    last_resp = None
    for resp in gen_iter:
        pieces.append(resp.text)
        last_resp = resp
        if is_rank0 and not args.json:
            sys.stdout.write(resp.text)
            sys.stdout.flush()

    if is_rank0:
        full_text = "".join(pieces)
        if args.json:
            payload = {
                "text": full_text,
                "load_seconds": round(load_s, 3),
                "prompt_tokens": int(last_resp.prompt_tokens) if last_resp is not None else 0,
                "prompt_tps": round(float(last_resp.prompt_tps), 2) if last_resp is not None else 0.0,
                "generation_tokens": int(last_resp.generation_tokens) if last_resp is not None else 0,
                "generation_tps": round(float(last_resp.generation_tps), 2) if last_resp is not None else 0.0,
                "peak_memory_gb": round(float(last_resp.peak_memory), 3) if last_resp is not None else 0.0,
                "finish_reason": last_resp.finish_reason if last_resp is not None else None,
            }
            if use_dist is not None:
                payload["tp_size"] = int(use_dist.size())
            print(json.dumps(payload, indent=2))
        else:
            print()
            if args.verbose and last_resp is not None:
                tp_note = f" | tp={int(use_dist.size())}" if use_dist is not None else ""
                print(
                    f"utq: load={load_s:.2f}s{tp_note} | prompt={last_resp.prompt_tokens} tok "
                    f"({last_resp.prompt_tps:.1f} tok/s) | gen={last_resp.generation_tokens} tok "
                    f"({last_resp.generation_tps:.2f} tok/s) | peak_mem={last_resp.peak_memory:.2f} GB",
                    file=sys.stderr,
                )
    return 0


def register_cli(subparsers: Any) -> None:
    """Register nested `utq mlx {generate,serve}` subcommands on a UTQ argparse subparsers group."""
    s_mlx = subparsers.add_parser(
        "mlx",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Run or serve utq.v1 checkpoints on Apple Silicon via MLX.",
        epilog=(
            "Examples:\n"
            '  utq mlx generate ./model-utq -p "Explain trellis quantization in two sentences."\n'
            "  utq mlx serve ./model-utq --port 8080"
        ),
    )
    add_debug_flag(s_mlx)
    msub = s_mlx.add_subparsers(
        dest="mlx_cmd",
        required=True,
        metavar="ACTION",
        help="MLX subcommand (generate, serve)",
    )

    s_gen = msub.add_parser(
        "generate",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Generate text from a utq.v1 checkpoint (complete or overlay) on Apple Silicon via MLX.",
        epilog=(
            "Examples:\n"
            '  utq mlx generate ./model-utq -p "Explain trellis quantization in two sentences."\n'
            "  utq mlx generate ./model-utq -p Hello "
            "--trust-remote-code --discovery-report signed.json --discovery-key-file ./operator.key\n"
            '  utq mlx generate org/Model-UTQ -p "Hello" -n 128 --temperature 0.7 --no-thinking'
        ),
    )
    s_gen.add_argument(
        "model_pos",
        nargs="?",
        default=None,
        metavar="MODEL",
        help="Local UTQ checkpoint directory or Hugging Face repo ID",
    )
    s_gen.add_argument(
        "-m",
        "--model",
        default=None,
        help="Local UTQ checkpoint directory or repo ID (alternative to positional MODEL)",
    )
    s_gen.add_argument("-p", "--prompt", required=True, help="Input prompt text")
    s_gen.add_argument(
        "--image",
        action="append",
        default=None,
        help="Optional image path or URL for multimodal VLM generation (repeatable; routes via mlx-vlm)",
    )
    s_gen.add_argument(
        "--backend",
        choices=["auto", "mlx_lm", "mlx_vlm"],
        default="auto",
        help="MLX model backend: auto (default), mlx_lm, or mlx_vlm",
    )
    s_gen.add_argument("-n", "--max-tokens", type=int, default=256, help="Maximum tokens to generate (default: 256)")
    s_gen.add_argument(
        "--system-prompt",
        dest="system_prompt",
        default=None,
        help="Optional system prompt when applying a chat template",
    )
    s_gen.add_argument(
        "--ignore-chat-template",
        dest="ignore_chat_template",
        action="store_true",
        help="Send raw prompt without applying a chat template",
    )
    s_gen.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable reasoning/thinking mode in the chat template",
    )
    s_gen.add_argument(
        "--temperature",
        dest="temperature",
        type=float,
        default=None,
        help="Sampling temperature (0.0 for greedy; default: 0.0)",
    )
    s_gen.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling probability threshold in (0, 1] (default: 1.0)",
    )
    s_gen.add_argument("--seed", type=int, default=None, help="Optional RNG seed for sampling")
    s_gen.add_argument("--revision", default=None, help="Optional Hugging Face revision, branch, or commit SHA")
    s_gen.add_argument(
        "--base-dir",
        default=None,
        help="Base checkpoint directory for packaging_mode='overlay' (defaults to <model>/base_weights)",
    )
    s_gen.add_argument(
        "--engram-dir",
        default=None,
        help="External directory holding shared external Engram safetensors shards (or set UTQ_ENGRAM_DIR)",
    )
    s_gen.add_argument(
        "--allow-unverified-base",
        action="store_true",
        help="Allow loading an overlay base directory whose manifest SHA-256 differs from utq_config.json",
    )
    s_gen.add_argument(
        "--materialize-embedding",
        action="store_true",
        help="Materialize dense embedding table in memory instead of on-the-fly native Metal lookup",
    )
    add_discovery_approval_args(s_gen)
    s_gen.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow executing custom modeling/tokenizer Python modules from the checkpoint",
    )
    s_gen.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print load and token throughput statistics to stderr",
    )
    s_gen.add_argument(
        "--json",
        action="store_true",
        help="Output generated text and timing statistics as JSON",
    )
    add_debug_flag(s_gen)
    s_gen.set_defaults(func=_cmd_mlx_generate)

    s_srv = msub.add_parser(
        "serve",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Serve a utq.v1 checkpoint (complete or overlay) on Apple Silicon via mlx-lm HTTP server.",
        epilog=(
            "Examples:\n"
            "  utq mlx serve ./model-utq --port 8080\n"
            "  utq mlx serve ./model-utq --port 8080 "
            "--trust-remote-code --discovery-report signed.json --discovery-key-file ./operator.key\n"
            "  utq mlx serve org/Model-UTQ --host 127.0.0.1 --allowed-origins http://localhost:3000"
        ),
    )
    s_srv.add_argument(
        "model_pos",
        nargs="?",
        default=None,
        metavar="MODEL",
        help="Local UTQ checkpoint directory or Hugging Face repo ID",
    )
    s_srv.add_argument(
        "-m",
        "--model",
        default=None,
        help="Local UTQ checkpoint directory or repo ID (alternative to positional MODEL)",
    )
    s_srv.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    s_srv.add_argument("--port", type=int, default=8080, help="HTTP port in 1-65535 (default: 8080)")
    s_srv.add_argument(
        "-n",
        "--max-tokens",
        type=int,
        default=512,
        help="Default maximum tokens per response (default: 512)",
    )
    s_srv.add_argument(
        "--temperature",
        dest="temperature",
        type=float,
        default=None,
        help="Default sampling temperature (0.0 for greedy; default: 0.0)",
    )
    s_srv.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Default nucleus sampling threshold in (0, 1] (default: 1.0)",
    )
    s_srv.add_argument(
        "--allowed-origins",
        dest="allowed_origins",
        action="append",
        default=None,
        metavar="ORIGIN",
        help=(
            "Allowed CORS origins with scheme and port (e.g. http://localhost:3000; repeatable or comma-separated; "
            "default: http://localhost, http://127.0.0.1)"
        ),
    )
    s_srv.add_argument("--revision", default=None, help="Optional Hugging Face revision, branch, or commit SHA")
    s_srv.add_argument(
        "--base-dir",
        default=None,
        help="Base checkpoint directory for packaging_mode='overlay' (defaults to <model>/base_weights)",
    )
    s_srv.add_argument(
        "--engram-dir",
        default=None,
        help="External directory holding shared external Engram safetensors shards (or set UTQ_ENGRAM_DIR)",
    )
    s_srv.add_argument(
        "--allow-unverified-base",
        action="store_true",
        help="Allow loading an overlay base directory whose manifest SHA-256 differs from utq_config.json",
    )
    s_srv.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Server log verbosity (default: INFO)",
    )

    srv_adv = s_srv.add_argument_group("Advanced options")
    srv_adv.add_argument(
        "--chat-template",
        default="",
        help="Custom Jinja chat template string or path (default: tokenizer template)",
    )
    srv_adv.add_argument(
        "--use-default-chat-template",
        action="store_true",
        help="Use tokenizer default_chat_template when chat_template is unset",
    )
    srv_adv.add_argument(
        "--chat-template-args",
        default="{}",
        help="JSON object of extra kwargs for apply_chat_template (default: {})",
    )
    srv_adv.add_argument(
        "--decode-concurrency", type=int, default=8, help="Maximum concurrent decode requests (default: 8)"
    )
    srv_adv.add_argument(
        "--prompt-concurrency", type=int, default=4, help="Maximum concurrent prompt prefill requests (default: 4)"
    )
    srv_adv.add_argument(
        "--prefill-step-size", type=int, default=512, help="Prompt prefill chunk size in tokens (default: 512)"
    )
    srv_adv.add_argument(
        "--prompt-cache-size", type=int, default=10, help="Maximum cached prompt prefixes (default: 10)"
    )
    srv_adv.add_argument(
        "--materialize-embedding",
        action="store_true",
        help="Materialize dense embedding table in memory instead of on-the-fly native Metal lookup",
    )
    srv_adv.add_argument(
        "--backend",
        choices=["auto", "mlx_lm", "mlx_vlm"],
        default="auto",
        help="MLX serving backend: auto (default), mlx_lm, or mlx_vlm",
    )
    add_discovery_approval_args(srv_adv)
    srv_adv.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow executing custom modeling/tokenizer Python modules from the checkpoint",
    )
    add_debug_flag(s_srv)
    s_srv.set_defaults(func=_cmd_mlx_serve)
