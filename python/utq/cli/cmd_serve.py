# SPDX-License-Identifier: Apache-2.0
"""Unified serve wrapper for vLLM (CUDA) and oMLX/MLX (Apple Silicon) (`utq serve`, stdlib-only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import shlex
import shutil
import subprocess
import sys
from typing import Any

from .._cli_util import CliUsageError, add_global_flags
from .._core.env import env_copy
from .._ple_policy import resolve_vllm_ple_mmap
from .cmd_doctor import detect_hardware
from .doctor_model import inspect_model_target

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_local_model_dir(model: str) -> bool:
    p = pathlib.Path(model).expanduser()
    return p.is_dir()


def _resolve_backend(requested: str, hw: dict[str, Any], model: str) -> str:
    if requested != "auto":
        return requested
    if hw["platform"] == "macos":
        if importlib.util.find_spec("omlx") is not None and _is_local_model_dir(model):
            return "omlx"
        return "mlx"
    return "vllm"


def _redact_command(cmd: list[str]) -> list[str]:
    """Return a display-safe copy of `cmd` with `--api-key` secret values redacted."""
    out: list[str] = []
    redact_next = False
    for tok in cmd:
        if redact_next:
            out.append("<redacted>")
            redact_next = False
            continue
        if tok == "--api-key":
            out.append(tok)
            redact_next = True
        elif tok.startswith("--api-key="):
            out.append("--api-key=<redacted>")
        else:
            out.append(tok)
    return out


def _build_serve_plan(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if args.json and not args.dry_run:
        raise CliUsageError("--json is only supported with --dry-run")
    model = str(args.model).strip()
    if not model:
        raise CliUsageError("MODEL must not be empty")
    profile = inspect_model_target(model) if _is_local_model_dir(model) else None
    model = profile["model"] if profile else model.rstrip("/")
    repo = model.rsplit("/", 1)[-1].lower()
    if (profile and profile["is_2matrix_moe"] and not profile["is_dense_only"]) or (
        not profile and "nemochonk" in repo
    ):
        raise CliUsageError(
            "Quantized two-matrix NemoChonk experts require TensorFold. For --scope dense output, "
            "pass a local checkpoint with a dense-only manifest and use a runtime that supports "
            "the source-format experts."
        )
    hw = detect_hardware(platform_override="auto", profile=profile)
    backend = _resolve_backend(str(args.backend), hw, model)
    qwen4 = profile["is_qwen4"] if profile else "qwen4" in repo
    vision = profile["has_vision"] if profile else qwen4 or any(
        marker in repo for marker in ("qwen2-vl", "qwen2.5-vl", "qwen3-vl", "llava")
    )
    ple = profile["has_ple"] if profile else qwen4
    if args.mtp and (backend != "vllm" or not qwen4 or (profile and not profile["has_mtp"])):
        raise CliUsageError(
            "--mtp configures qwen4_mtp on vLLM and requires a Qwen4 draft head. "
            "For another method pass --extra-arg=--speculative-config --extra-arg='<JSON>' to vLLM."
        )
    host = str(args.host).strip() or "127.0.0.1"
    port = int(args.port)
    if not 1 <= port <= 65535:
        raise CliUsageError(f"--port must be in [1, 65535], got {port}")
    if args.api_key and backend != "vllm":
        raise CliUsageError(
            f"--api-key is only supported with --backend vllm (backend {backend!r} does not accept --api-key)"
        )

    env_overrides: dict[str, str] = {}
    warnings: list[str] = []
    if profile and profile["is_2matrix_moe"]:
        warnings.append(f"{backend} must support the source-format experts left by --scope dense.")
    extra = list(getattr(args, "extra_arg", None) or [])
    raw_engram_dir = getattr(args, "engram_dir", None)
    if raw_engram_dir is not None:
        if backend not in ("omlx", "mlx"):
            raise CliUsageError(
                f"--engram-dir is only supported with --backend omlx or --backend mlx "
                f"(backend {backend!r} does not load external Engram offload)"
            )
        cleaned_ed = str(raw_engram_dir).strip()
        if not cleaned_ed:
            raise CliUsageError("--engram-dir must not be empty")
        env_overrides["UTQ_ENGRAM_DIR"] = str(pathlib.Path(cleaned_ed).expanduser())

    if host not in _LOOPBACK_HOSTS and not args.api_key:
        warnings.append(
            f"Binding non-loopback host {host!r} without --api-key; confirm firewall isolation or pass --api-key."
        )

    if backend == "vllm":
        vllm_bin = shutil.which("vllm") or "vllm"
        cmd = [
            vllm_bin, "serve", model,
            "--quantization", "utq",
            "--host", host,
            "--port", str(port),
            "--kv-cache-dtype", str(args.kv_cache_dtype),
        ]
        if args.max_model_len is not None:
            if int(args.max_model_len) <= 0:
                raise CliUsageError(f"--max-model-len must be > 0, got {args.max_model_len}")
            cmd.extend(["--max-model-len", str(int(args.max_model_len))])
        if args.gpu_memory_utilization is not None:
            gmu = float(args.gpu_memory_utilization)
            if not 0.1 <= gmu <= 0.99:
                raise CliUsageError(f"--gpu-memory-utilization must be in [0.1, 0.99], got {gmu}")
            cmd.extend(["--gpu-memory-utilization", f"{gmu:.2f}"])
        auto_lm_only = (
            args.lm_only is None and vision
            and hw["platform"] == "cuda"
            and 0.0 < float(hw.get("vram_gib") or 0.0) <= 17.0
        )
        if args.lm_only is True or auto_lm_only:
            cmd.append("--language-model-only")
            if auto_lm_only:
                warnings.append("Auto-enabled --language-model-only on a small GPU (override with --no-lm-only).")
        if args.mtp:
            cmd.extend(["--speculative-config", '{"method":"qwen4_mtp","num_speculative_tokens":1}'])
        if args.api_key:
            cmd.extend(["--api-key", str(args.api_key)])

        if ple or args.ple_mmap != "auto":
            ple_mmap_active, _ple_src = resolve_vllm_ple_mmap(
                str(args.ple_mmap),
                total_gib=hw.get("host_ram_gib"),
                avail_gib=hw.get("host_ram_avail_gib"),
                ple_dtype=profile.get("ple_embedding_dtype") if profile else None,
            )
            env_overrides["UTQ_VLLM_PLE_MMAP"] = "1" if ple_mmap_active else "0"
            if ple and ple_mmap_active and "--enforce-eager" not in extra:
                cmd.append("--enforce-eager")
                warnings.append(
                    "Enabled --enforce-eager because disk-backed mmap quantized PLE "
                    "does not run inside CUDA Graph capture."
                )
        cmd.extend(extra)
    elif backend == "omlx":
        model_p = pathlib.Path(model).expanduser()
        if not model_p.is_dir():
            raise CliUsageError(
                f"backend 'omlx' requires an existing local checkpoint or models directory, got {model!r}; "
                "download first with `hf download ... --local-dir ./models/<name>` or pass --backend mlx."
            )
        model_dir = str(model_p.parent if (model_p / "utq_config.json").is_file() else model_p)
        cmd = [
            sys.executable, "-m", "utq", "omlx", "serve",
            "--model-dir", model_dir, "--host", host, "--port", str(port),
        ]
        cmd.extend(extra)
    elif backend == "mlx":
        cmd = [sys.executable, "-m", "utq", "mlx", "serve", model, "--host", host, "--port", str(port)]
        cmd.extend(extra)
    else:
        raise CliUsageError(f"unsupported backend {backend!r}")

    display_cmd = _redact_command(cmd)
    plan = {
        "ok": True,
        "backend": backend,
        "model": model,
        "host": host,
        "port": port,
        "command": display_cmd,
        "command_shell": shlex.join(display_cmd),
        "env_overrides": env_overrides,
        "warnings": warnings,
    }
    if profile is not None:
        plan["model_profile"] = profile
    return plan, cmd


def _cmd_serve(args: argparse.Namespace) -> int:
    plan, exec_cmd = _build_serve_plan(args)
    if args.dry_run:
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True))
        else:
            for w in plan["warnings"]:
                print(f"[utq serve] warning: {w}", file=sys.stderr)
            prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(plan["env_overrides"].items()))
            line = f"{prefix} {plan['command_shell']}".strip()
            print(line)
        return 0

    for w in plan["warnings"]:
        print(f"[utq serve] warning: {w}", file=sys.stderr)
    prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(plan["env_overrides"].items()))
    print(f"[utq serve] exec: {f'{prefix} ' if prefix else ''}{plan['command_shell']}", file=sys.stderr, flush=True)
    env = env_copy()
    env.update(plan["env_overrides"])
    proc = subprocess.run(exec_cmd, env=env, check=False)
    return int(proc.returncode)


def register_serve_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "serve",
        allow_abbrev=False,
        help="Launch a UTQ model server with hardware-appropriate defaults (vLLM or oMLX/MLX)",
        description=(
            "Unified launcher for UTQ checkpoints. Selects vLLM on NVIDIA CUDA and oMLX or MLX on "
            "Apple Silicon, applies safe memory defaults, and prints the exact underlying command."
        ),
        epilog=(
            "Examples:\n"
            "  utq serve ./model-utq --dry-run --json\n"
            "  utq serve swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --dry-run\n"
            "  utq serve swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --mtp --max-model-len 32768\n"
            "  utq serve ./models/Qwen4-35B-A3B-UTQ-3.6bpw-18G --ple-mmap on --dry-run --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("model", help="Hugging Face repo ID or local checkpoint directory")
    p.add_argument("--backend", choices=("auto", "vllm", "omlx", "mlx"), default="auto", help="Serving backend")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Listen port (default: 8000)")
    p.add_argument("--max-model-len", type=int, default=None, help="Maximum context length (vLLM)")
    p.add_argument("--kv-cache-dtype", choices=("fp8", "auto"), default="fp8", help="vLLM KV cache dtype")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="vLLM GPU memory fraction (0.10-0.99)")
    p.add_argument("--mtp", action="store_true", help="Enable Qwen4 1-token MTP speculative decoding (vLLM)")
    lm_grp = p.add_mutually_exclusive_group()
    lm_grp.add_argument(
        "--lm-only", dest="lm_only", action="store_true", default=None, help="Pass --language-model-only"
    )
    lm_grp.add_argument("--no-lm-only", dest="lm_only", action="store_false", help="Disable auto --language-model-only")
    p.add_argument(
        "--ple-mmap",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "Disk-backed mmap quantized PLE mode on Linux "
            "(auto: <24/15 GiB RAM for NF4, <32/25 GiB for INT8, with --enforce-eager)"
        ),
    )
    p.add_argument(
        "--engram-dir",
        default=None,
        help="External directory holding shared external Engram safetensors shards (sets UTQ_ENGRAM_DIR)",
    )
    p.add_argument("--api-key", default=None, help="Optional API key for vLLM serving (redacted from logs/JSON)")
    p.add_argument("--extra-arg", action="append", default=[], help="Extra argument forwarded to backend (repeatable)")
    p.add_argument("--dry-run", action="store_true", help="Print resolved command and exit without starting server")
    p.add_argument("--json", action="store_true", help="Emit JSON output (requires --dry-run)")
    add_global_flags(p)
    p.set_defaults(func=_cmd_serve)
