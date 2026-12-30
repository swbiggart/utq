# SPDX-License-Identifier: Apache-2.0
"""Scoped loader overrides for the optional mlx-vlm server."""
from __future__ import annotations

import importlib
import inspect
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .._core.env import temporary_env
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR
from .._core.paths import assert_contained_file
from ._state import _pkg
from .skeleton import _resolve_model_dir, _server_model_pin


def _server_module(name):
    try:
        return importlib.import_module(f"mlx_vlm.server.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"mlx_vlm.server.{name}":
            raise
        return None


def _replace(stack, obj, name, value):
    if hasattr(obj, name):
        stack.callback(setattr, obj, name, getattr(obj, name))
    else:
        stack.callback(delattr, obj, name)
    setattr(obj, name, value)


def _block_drafter(*args, **kwargs):
    raise ValueError("Speculative drafter loading is disabled while pinned under --trust-remote-code")


def _disable_drafters(stack, server, app, generation):
    modules = [server, app, generation]
    modules.extend(mod for name, mod in tuple(sys.modules.items()) if name.startswith("mlx_vlm.server."))
    for mod in modules:
        loader = getattr(mod, "load_local_drafter", None)
        if callable(loader) and loader is not _block_drafter:
            _replace(stack, mod, "load_local_drafter", _block_drafter)

    options = getattr(app, "_draft_generator_options", None)
    if callable(options):
        def pinned_options(*args, **kwargs):
            result = options(*args, **kwargs)
            # 0.8.5 calls any non-null loader even on ordinary, draft-free startup.
            result["draft_loader"] = _block_drafter if result.get("draft_model_path") else None
            return result

        _replace(stack, app, "_draft_generator_options", pinned_options)


def _guard_load_model(original, select_model, trc_default):
    signature = inspect.signature(original)

    def load_model(model_path, *args, **kwargs):
        approved = select_model(model_path, kwargs.get("adapter_path"))
        # Upstream accepts trust_remote_code positionally as well as by keyword.
        bound = signature.bind(Path(approved), *args, **kwargs)
        if bound.arguments.get("trust_remote_code", kwargs.get("trust_remote_code")) and not trc_default:
            raise ValueError("Remote code requires startup approval")
        if "trust_remote_code" in signature.parameters:
            bound.arguments["trust_remote_code"] = trc_default
            return original(*bound.args, **bound.kwargs)
        kwargs["trust_remote_code"] = trc_default
        return original(Path(approved), *args, **kwargs)

    return load_model


def _guard_load(original, select_model, trc_default, args):
    pkg = _pkg()
    revision = getattr(args, "revision", None)

    def _utq_vlm_load(path_or_hf_repo, adapter_path=None, *pos_args, **kw):
        selected = select_model(path_or_hf_repo, adapter_path)
        if kw.get("trust_remote_code") and not trc_default:
            raise ValueError("Remote code requires startup approval")
        kw["trust_remote_code"] = trc_default
        if adapter_path is not None:
            return original(selected, adapter_path, *pos_args, **kw)
        mdir = _resolve_model_dir(selected, revision=revision)
        if assert_contained_file(
            mdir, "utq_config.json", "model", allowed_snapshot_subdirs=(OVERLAY_BUNDLED_SUBDIR,)
        ) is None:
            return original(selected, adapter_path, *pos_args, **kw)
        return pkg.load(
            mdir,
            base_dir=getattr(args, "base_dir", None),
            engram_dir=getattr(args, "engram_dir", None),
            allow_unverified_base=bool(getattr(args, "allow_unverified_base", False)),
            revision=revision if revision is not None else kw.get("revision"),
            trust_remote_code=trc_default,
            materialize_embedding=bool(getattr(args, "materialize_embedding", False)),
            backend="mlx_vlm",
        )

    return _utq_vlm_load


def run_mlx_vlm_server(
    args: Any,
    *,
    model_ref: str,
    port: int,
) -> int:
    """Serve a `utq.v1` VLM checkpoint via `mlx_vlm.server` with UTQ loader interception."""
    from .._cli_util import CliUsageError

    # Validate options that mlx_vlm.server does not support so policies (especially CORS) are never silently ignored.
    if getattr(args, "allowed_origins", None):
        raise CliUsageError(
            "--allowed-origins is not supported with the mlx_vlm server backend "
            "(use --backend mlx_lm or a reverse proxy to enforce explicit CORS origin policies)"
        )
    unsupported: list[str] = []
    if getattr(args, "chat_template", ""):
        unsupported.append("--chat-template")
    if bool(getattr(args, "use_default_chat_template", False)):
        unsupported.append("--use-default-chat-template")
    if str(getattr(args, "chat_template_args", "{}") or "{}").strip() not in ("", "{}"):
        unsupported.append("--chat-template-args")
    if unsupported:
        raise CliUsageError(f"{', '.join(unsupported)} not supported with the mlx_vlm server backend")

    from .vlm import _require_mlx_vlm

    trc_default = bool(getattr(args, "trust_remote_code", False))
    select_model = _server_model_pin(model_ref, trc_default)
    env_updates = {
        "MLX_TRUST_REMOTE_CODE": "false",
        "PREFILL_STEP_SIZE": str(int(args.prefill_step_size)),
        "MLX_VLM_PRELOAD_MODEL": model_ref,
    }
    if trc_default:
        env_updates["MLX_VLM_DRAFT_MODEL"] = ""

    # Some versions build the runtime config at import time.
    with temporary_env(env_updates), ExitStack() as stack:
        utils = _require_mlx_vlm()
        import mlx_vlm
        import uvicorn
        from mlx_vlm import server

        generation = _server_module("generation")
        app = _server_module("app")
        runtime = getattr(_server_module("runtime"), "runtime", None)
        config = getattr(_server_module("runtime_config"), "RuntimeConfig", None)
        if runtime is not None and config is not None:
            _replace(stack, runtime, "config", config.from_env())
        _replace(stack, server, "DEFAULT_MODEL_PATH", model_ref)
        if hasattr(generation, "DEFAULT_MODEL_PATH"):
            _replace(stack, generation, "DEFAULT_MODEL_PATH", model_ref)

        for mod in (server, generation, app, utils, mlx_vlm):
            load = getattr(mod, "load", None)
            if callable(load):
                _replace(stack, mod, "load", _guard_load(load, select_model, trc_default, args))
        load_model = getattr(utils, "load_model", None)
        if callable(load_model):
            _replace(stack, utils, "load_model", _guard_load_model(load_model, select_model, trc_default))
        if trc_default:
            _disable_drafters(stack, server, app, generation)

        update = getattr(server, "update_runtime_settings", None)
        if callable(update) and not inspect.iscoroutinefunction(update):
            update(trust_remote_code=False, prefill_step_size=int(args.prefill_step_size))
        uvicorn.run(server.app, host=str(args.host), port=int(port), log_level=str(args.log_level).lower())
    return 0
