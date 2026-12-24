# SPDX-License-Identifier: Apache-2.0
"""Lazy `mlx-vlm >= 0.8.5` adapter for composite VLMs & offloaded PLE/Engram checkpoints.

Supports `qwen4_moe` / `qwen4_exp` (38.2 GiB zero-RAM mmap PLE N-gram tables via
`OffloadedNGramEmbedding`) and `deepseek_v41` / `deepseek_v4` (188.8 GiB zero-RAM mmap
Engram tables via `OffloadedEngramEmbedding`), plus general `mlx-vlm` VLM architectures.
All third-party imports (`mlx_vlm`, `uvicorn`) remain strictly lazy so `import utq` stays stdlib-only.
"""
from __future__ import annotations

import functools
import importlib
import importlib.util
import inspect
import json
import pathlib
import sys
import threading
from typing import Any, Iterator

from .._core.env import temporary_env
from .._core.overlay import OVERLAY_BUNDLED_SUBDIR
from .._core.paths import assert_contained_file
from . import linear as _mlx_linear_mod
from ._state import _pkg
from .exact_verify import utq_exact_verify_linear, utq_exact_verify_linears
from .siblings import _run_c1_fused_linears_direct, _sibling_fusion_scope
from .skeleton import _resolve_model_dir, _resolve_vlm_model_class

_OVERLAY_SUBDIRS = (OVERLAY_BUNDLED_SUBDIR,)
_VERIFY_HOOK_LOCK = threading.Lock()
_UTQ_VERIFY_MAX_TOKENS = 16

MLX_VLM_PREFERRED_MODEL_TYPES: frozenset[str] = frozenset({"qwen4_moe", "qwen4_exp", "deepseek_v41", "deepseek_v4"})


def read_mlx_raw_config(
    mdir: pathlib.Path, base_path: pathlib.Path | None, model_config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Read raw `config.json` (plus overlay quantization sidecars) using stdlib only."""
    cfg_p: pathlib.Path | None = None
    if base_path is not None:
        cfg_p = assert_contained_file(
            base_path, "config.json", "base config.json", allowed_snapshot_subdirs=_OVERLAY_SUBDIRS
        )
    if cfg_p is None:
        cfg_p = assert_contained_file(
            mdir, "config.json", "model config.json", allowed_snapshot_subdirs=_OVERLAY_SUBDIRS
        )
    if cfg_p is None:
        raise FileNotFoundError(f"Missing config.json in {base_path or mdir}")
    config = json.loads(cfg_p.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{cfg_p} must decode to a JSON object")

    if base_path is not None:
        if "quantization_config" not in config:
            text_cfg = config.get("text_config", {})
            if isinstance(text_cfg, dict) and "quantization_config" in text_cfg:
                config["quantization_config"] = text_cfg["quantization_config"]
        if "quantization_config" not in config:
            hf_qcfg = assert_contained_file(
                base_path,
                "hf_quant_config.json",
                "base hf_quant_config.json",
                allowed_snapshot_subdirs=_OVERLAY_SUBDIRS,
            )
            if hf_qcfg is not None:
                config["quantization_config"] = json.loads(hf_qcfg.read_text(encoding="utf-8"))

    if model_config is not None:
        config.update(model_config)
    return config


def should_use_mlx_vlm(config: dict[str, Any], *, backend: str = "auto") -> bool:
    """Decide whether to load via `mlx-vlm` (`True`) or `mlx-lm` (`False`)."""
    b = str(backend or "auto").strip().lower()
    if b == "mlx_lm":
        return False
    if b == "mlx_vlm":
        return True
    if b != "auto":
        raise ValueError(f"Unsupported MLX backend={backend!r} (expected 'auto', 'mlx_lm', or 'mlx_vlm')")

    mtype = str(config.get("model_type") or "").strip().lower()
    if mtype in MLX_VLM_PREFERRED_MODEL_TYPES:
        return True
    if config.get("model_file") is not None:
        return False

    try:
        from mlx_lm.utils import _get_classes

        _get_classes(config)
        return False
    except Exception:
        return importlib.util.find_spec("mlx_vlm") is not None


def _require_mlx_vlm() -> Any:
    try:
        from mlx_vlm import utils as vlm_utils

        return vlm_utils
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Loading this VLM / offloaded-table checkpoint on MLX requires `mlx-vlm >= 0.8.5`. "
            'Install with: pip install "utq[mlx,vlm]" (requires Python 3.11+ on Apple Silicon)',
            name=exc.name or "mlx_vlm",
        ) from exc


def load_mlx_vlm_skeleton(
    mdir: pathlib.Path,
    base_path: pathlib.Path | None,
    config: dict[str, Any],
    *,
    trust_remote_code: bool = False,
) -> tuple[Any, Any, Any, dict[str, Any], pathlib.Path]:
    """Instantiate an `mlx-vlm` model skeleton with `model_config.model_path` pinned for mmap offload."""
    vlm_utils = _require_mlx_vlm()
    ple_source_dir = base_path if base_path is not None else mdir

    cfg = dict(config)
    cfg.setdefault("text_config", cfg.pop("llm_config", {}) if "llm_config" in cfg else {})
    cfg.setdefault("vision_config", {})
    cfg.setdefault("audio_config", {})
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        ple_storage = text_cfg.get("ple_storage")
        if isinstance(ple_storage, dict) and ple_storage.get("manifest"):
            raw_manifest = str(ple_storage["manifest"])
            if "\x00" in raw_manifest or "\\" in raw_manifest:
                raise ValueError(f"ple_storage.manifest: unsafe manifest path {raw_manifest!r}")
            manifest_path = pathlib.Path(raw_manifest)
            if manifest_path.is_absolute():
                if ".." in manifest_path.parts:
                    raise ValueError(f"ple_storage.manifest: path traversal rejected: {raw_manifest!r}")
                try:
                    rel_manifest = manifest_path.relative_to(ple_source_dir.resolve()).as_posix()
                except ValueError:
                    try:
                        rel_manifest = manifest_path.relative_to(ple_source_dir).as_posix()
                    except ValueError as exc:
                        raise ValueError(
                            f"ple_storage.manifest: path {raw_manifest!r} escapes {ple_source_dir}"
                        ) from exc
            else:
                rel_manifest = raw_manifest
            contained_manifest = assert_contained_file(
                ple_source_dir, rel_manifest, "ple_storage.manifest", allowed_snapshot_subdirs=_OVERLAY_SUBDIRS
            )
            if contained_manifest is None:
                raise ValueError(f"ple_storage.manifest: manifest {raw_manifest!r} not found in {ple_source_dir}")
            cfg["text_config"] = {**text_cfg, "ple_storage": {**ple_storage, "manifest": str(contained_manifest)}}

    model_class = _resolve_vlm_model_class(vlm_utils, cfg, ple_source_dir, trust_remote_code)
    model_config = model_class.ModelConfig.from_dict(cfg)
    update_fn = getattr(vlm_utils, "update_module_configs", None)
    if callable(update_fn):
        model_config = update_fn(model_config, model_class, cfg, ["text", "vision", "perceiver", "projector", "audio"])
    gen_fn = getattr(vlm_utils, "apply_generation_config_defaults", None)
    if callable(gen_fn):
        model_config = gen_fn(model_config, cfg)

    # CRITICAL: pin model_path BEFORE model instantiation & sanitize() so OffloadedNGramEmbedding
    # (38.2 GiB Qwen4 PLE) and OffloadedEngramEmbedding (188.8 GiB DS4.1 Engram) mmap directly
    # from disk and pop those tables out of eager parameters BEFORE mx.eval().
    if hasattr(model_config, "model_path"):
        model_config.model_path = str(ple_source_dir)

    from .ple_nf4 import instantiate_vlm_skeleton_for_ple
    model = instantiate_vlm_skeleton_for_ple(model_class, model_config, cfg, mdir)
    return model, model_class, model_config, cfg, ple_source_dir


def sanitize_mlx_vlm_weights(
    model: Any,
    model_class: Any,
    model_config: Any,
    raw_passthrough: dict[str, Any],
) -> dict[str, Any]:
    """Run model + VisionModel/LanguageModel/AudioModel sanitizers matching `mlx_vlm.utils.load_model`."""
    vlm_utils = _require_mlx_vlm()
    sanitize_fn = getattr(vlm_utils, "sanitize_weights", None)
    weights: dict[str, Any]
    if callable(sanitize_fn):
        weights = dict(sanitize_fn(model, raw_passthrough))
        for attr, cfg_attr in (
            ("VisionModel", "vision_config"),
            ("LanguageModel", "text_config"),
            ("AudioModel", "audio_config"),
        ):
            sub_cls = getattr(model_class, attr, None)
            sub_cfg = getattr(model_config, cfg_attr, None)
            if sub_cls is not None and sub_cfg is not None:
                weights = dict(sanitize_fn(sub_cls, weights, sub_cfg))
        return weights
    return dict(model.sanitize(raw_passthrough)) if hasattr(model, "sanitize") else dict(raw_passthrough)


def _is_utq_mlx_linear(mod: Any) -> bool:
    """Return True if `mod` is a `UTQMLXLinear` instance without eagerly importing MLX."""
    cls = _mlx_linear_mod._UTQ_MLX_LINEAR_CLS
    if cls is not None:
        if type(mod) is cls or isinstance(mod, cls):
            return True
    return (
        getattr(type(mod), "__name__", "") == "UTQMLXLinear"
        and hasattr(mod, "trellis")
        and hasattr(mod, "s_row")
        and hasattr(mod, "s_u")
    )


def _model_has_utq_linear(model: Any) -> bool:
    named_fn = getattr(model, "named_modules", None)
    if callable(named_fn):
        return any(_is_utq_mlx_linear(mod) for _, mod in named_fn())
    return False


def _should_singleton_verify_utq(x: Any) -> bool:
    if getattr(x, "ndim", 0) != 3:
        return False
    m = x.shape[0] * x.shape[1]
    return 1 < m <= _UTQ_VERIFY_MAX_TOKENS


def _utq_singleton_eval_linear(mx: Any, linear: Any, x: Any) -> Any:
    """Evaluate `UTQMLXLinear(x)` in a single-pass 0-ULP Metal dispatch matching `dec_c1_1`."""
    return utq_exact_verify_linear(mx, linear, x)


def _utq_singleton_eval_linears(mx: Any, utq_linears: list[Any], x: Any) -> list[Any]:
    """Evaluate sibling `UTQMLXLinear` projections in single-pass 0-ULP fused Metal dispatches."""
    if x.shape[0] == 1 and x.shape[1] == 1:
        return _run_c1_fused_linears_direct(mx, utq_linears, x, _mlx_linear_mod._UTQ_MLX_LINEAR_CLS)
    return utq_exact_verify_linears(mx, utq_linears, x)


def _sync_mlx_vlm_verify_bindings(origs: dict[str, Any], wrapped: dict[str, Any]) -> None:
    """Rebind already-imported `mlx_vlm.*` module globals that copied `_target_verify_*` by value."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("mlx_vlm."):
            continue
        for attr, orig_fn in origs.items():
            if getattr(mod, attr, None) is orig_fn:
                setattr(mod, attr, wrapped[attr])


def install_mlx_vlm_utq_verify_hook() -> bool:
    """Idempotently patch `mlx_vlm.speculative.ops.linear` for 0-ULP `UTQMLXLinear` MTP verify."""
    with _VERIFY_HOOK_LOCK:
        try:
            import mlx.core as mx
            from mlx_vlm.speculative.ops import linear as vops
        except Exception:
            return False

        if getattr(vops, "_utq_verify_hooked", False):
            origs = getattr(vops, "_utq_verify_origs", None)
            wrapped = getattr(vops, "_utq_verify_wrapped", None)
            if isinstance(origs, dict) and isinstance(wrapped, dict):
                _sync_mlx_vlm_verify_bindings(origs, wrapped)
            return True

        orig_linear = getattr(vops, "_target_verify_linear", None)
        orig_linears = getattr(vops, "_target_verify_linears", None)
        if not callable(orig_linear) or not callable(orig_linears):
            return False
        orig_quant_linear = getattr(vops, "_target_verify_quantized_linear", None)

        try:
            import mlx.nn as _nn

            nn_lin_cls, nn_qlin_cls = getattr(_nn, "Linear", None), getattr(_nn, "QuantizedLinear", None)
        except Exception:
            nn_lin_cls = nn_qlin_cls = None

        @functools.wraps(orig_linear)
        def _utq_target_verify_linear(linear: Any, x: Any) -> Any:
            t_lin = type(linear)
            if t_lin is nn_lin_cls or t_lin is nn_qlin_cls:
                return orig_linear(linear, x)
            cls = _mlx_linear_mod._UTQ_MLX_LINEAR_CLS
            if (cls is not None and t_lin is cls) or _is_utq_mlx_linear(linear):
                if getattr(x, "ndim", 0) == 3 and 1 < (x.shape[0] * x.shape[1]) <= _UTQ_VERIFY_MAX_TOKENS:
                    return _utq_singleton_eval_linear(mx, linear, x)
                return linear(x)
            return orig_linear(linear, x)

        @functools.wraps(orig_linears)
        def _utq_target_verify_linears(linears: Any, x: Any) -> Any:
            lin_tuple = linears if isinstance(linears, tuple) else tuple(linears)
            cls = _mlx_linear_mod._UTQ_MLX_LINEAR_CLS
            utq_idx: list[int] = []
            other_idx: list[int] = []
            for i, lin in enumerate(lin_tuple):
                t_lin = type(lin)
                if t_lin is not nn_lin_cls and t_lin is not nn_qlin_cls and (
                    (cls is not None and t_lin is cls) or _is_utq_mlx_linear(lin)
                ):
                    utq_idx.append(i)
                else:
                    other_idx.append(i)
            if not utq_idx:
                return orig_linears(lin_tuple, x)
            utq_lins = [lin_tuple[i] for i in utq_idx]
            if getattr(x, "ndim", 0) == 3 and 1 <= (x.shape[0] * x.shape[1]) <= _UTQ_VERIFY_MAX_TOKENS:
                utq_outs = _utq_singleton_eval_linears(mx, utq_lins, x)
            else:
                with _sibling_fusion_scope(*utq_lins):
                    utq_outs = [lin(x) for lin in utq_lins]
            if not other_idx:
                return tuple(utq_outs)
            other_outs = (
                tuple(lin_tuple[i](x) for i in other_idx)
                if getattr(x, "size", 1) == 0
                else orig_linears(tuple(lin_tuple[i] for i in other_idx), x)
            )
            merged: list[Any] = [None] * len(lin_tuple)
            for pos, out in zip(utq_idx, utq_outs):
                merged[pos] = out
            for pos, out in zip(other_idx, other_outs):
                merged[pos] = out
            return tuple(merged)

        origs = {
            "_target_verify_linear": orig_linear,
            "_target_verify_linears": orig_linears,
        }
        wrapped = {
            "_target_verify_linear": _utq_target_verify_linear,
            "_target_verify_linears": _utq_target_verify_linears,
        }
        if callable(orig_quant_linear):

            @functools.wraps(orig_quant_linear)
            def _utq_target_verify_quantized_linear(linear: Any, x: Any) -> Any:
                if _is_utq_mlx_linear(linear):
                    if _should_singleton_verify_utq(x):
                        return _utq_singleton_eval_linear(mx, linear, x)
                    return linear(x)
                return orig_quant_linear(linear, x)

            origs["_target_verify_quantized_linear"] = orig_quant_linear
            wrapped["_target_verify_quantized_linear"] = _utq_target_verify_quantized_linear

        for attr, fn in wrapped.items():
            setattr(vops, attr, fn)
        vops._utq_verify_origs = origs
        vops._utq_verify_wrapped = wrapped
        vops._utq_verify_hooked = True
        _sync_mlx_vlm_verify_bindings(origs, wrapped)
        return True


def finalize_mlx_vlm_after_eval(model: Any, ple_source_dir: pathlib.Path) -> None:
    """Restore lazy offloaded PLE/Engram references and install speculative verify hook if needed."""
    if hasattr(model, "model_path"):
        model.model_path = ple_source_dir
    if _model_has_utq_linear(model):
        install_mlx_vlm_utq_verify_hook()


def load_mlx_vlm_processor(
    tok_dir: pathlib.Path,
    model: Any,
    config: dict[str, Any],
    *,
    tokenizer_config: dict[str, Any] | None = None,
    trust_remote_code: bool = False,
) -> Any:
    """Load `mlx-vlm` multimodal processor + image processor and attach to `model`."""
    vlm_utils = _require_mlx_vlm()
    proc_kw: dict[str, Any] = dict(tokenizer_config or {})
    if trust_remote_code:
        proc_kw.setdefault("trust_remote_code", True)

    image_processor = None
    load_img_fn = getattr(vlm_utils, "load_image_processor", None)
    if callable(load_img_fn):
        image_processor = load_img_fn(tok_dir, **proc_kw)

    model_cfg = getattr(model, "config", None)
    eos_token_id = getattr(model_cfg, "eos_token_id", None)
    if eos_token_id is None:
        eos_token_id = getattr(getattr(model_cfg, "text_config", None), "eos_token_id", None)
    if eos_token_id is None:
        eos_token_id = config.get("eos_token_id", None)
    if eos_token_id is None and isinstance(config.get("text_config"), dict):
        eos_token_id = config["text_config"].get("eos_token_id", None)

    processor = vlm_utils.load_processor(
        tok_dir,
        add_detokenizer=True,
        eos_token_ids=eos_token_id,
        **proc_kw,
    )
    # Custom remote-code tokenizers (e.g. Qwen4Tokenizer backed by tiktoken)
    # expose `.get_vocab()` / `.decode()` without `.vocab`; `mlx_vlm`'s
    # `BPEStreamingDetokenizer` raises `AttributeError` on `.vocab` and
    # `load_processor` returns early before attaching detokenizer or
    # `stopping_criteria`. Recover cleanly with `NaiveStreamingDetokenizer`.
    tok_obj = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if not hasattr(processor, "detokenizer") and callable(getattr(tok_obj, "decode", None)):
        from mlx_vlm.tokenizer_utils import NaiveStreamingDetokenizer

        processor.detokenizer = NaiveStreamingDetokenizer(tok_obj)
    if not hasattr(tok_obj, "stopping_criteria") and hasattr(vlm_utils, "StoppingCriteria"):
        tok_obj.stopping_criteria = vlm_utils.StoppingCriteria(
            eos_token_id,
            tok_obj,
            additional_eos_token_ids=getattr(processor, "additional_eos_token_ids", ()),
        )
    if image_processor is not None:
        processor.image_processor = image_processor
    if hasattr(model, "attach_processor"):
        model.attach_processor(processor)
    return processor


def iter_mlx_vlm_generate(
    *,
    model: Any,
    processor: Any,
    config: dict[str, Any],
    prompt: str,
    images: list[str] | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    system_prompt: str | None = None,
    thinking: bool | None = None,
    ignore_chat_template: bool = False,
) -> Iterator[Any]:
    """Stream `mlx_vlm.stream_generate` responses for text or multimodal `--image` prompts."""
    import mlx_vlm

    img_list = list(images or [])
    prompt_text = str(prompt)
    if not ignore_chat_template:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt_text})
        tpl_kw: dict[str, Any] = {"num_images": len(img_list)}
        if thinking is not None:
            tpl_kw["enable_thinking"] = bool(thinking)
        prompt_text = mlx_vlm.apply_chat_template(processor, config, messages, **tpl_kw)

    yield from mlx_vlm.stream_generate(
        model,
        processor,
        prompt=prompt_text,
        image=img_list if img_list else None,
        max_tokens=int(max_tokens),
        temperature=temperature,
        top_p=top_p,
    )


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
        raise CliUsageError(
            f"{', '.join(unsupported)} not supported with the mlx_vlm server backend"
        )

    _require_mlx_vlm()
    import uvicorn
    from mlx_vlm import server as vlm_server

    pkg = _pkg()
    load_targets: list[tuple[Any, Any]] = []
    try:
        gen_mod: Any = importlib.import_module("mlx_vlm.server.generation")
    except Exception:
        gen_mod = None
    for mod in (vlm_server, gen_mod):
        if mod is not None and callable(getattr(mod, "load", None)):
            load_targets.append((mod, getattr(mod, "load")))
    if not load_targets:
        vlm_utils = _require_mlx_vlm()
        load_targets.append((vlm_utils, vlm_utils.load))
    orig_load = load_targets[0][1]
    base_dir_arg, engram_dir_arg = getattr(args, "base_dir", None), getattr(args, "engram_dir", None)
    allow_unverified = bool(getattr(args, "allow_unverified_base", False))
    revision_arg = getattr(args, "revision", None)
    materialize_emb = bool(getattr(args, "materialize_embedding", False))
    trc_default = bool(getattr(args, "trust_remote_code", False))

    def _utq_vlm_load(
        path_or_hf_repo: str, adapter_path: str | None = None, *pos_args: Any, **kw: Any
    ) -> tuple[Any, Any]:
        if adapter_path is not None:
            return orig_load(path_or_hf_repo, adapter_path=adapter_path, *pos_args, **kw)
        mdir = _resolve_model_dir(path_or_hf_repo, revision=revision_arg)
        utq_cfg = assert_contained_file(
            mdir, "utq_config.json", "model utq_config.json", allowed_snapshot_subdirs=_OVERLAY_SUBDIRS
        )
        if utq_cfg is None:
            return orig_load(path_or_hf_repo, adapter_path=adapter_path, *pos_args, **kw)
        trc = bool(kw.get("trust_remote_code", trc_default))
        rev = revision_arg if revision_arg is not None else kw.get("revision")
        return pkg.load(
            mdir,
            base_dir=base_dir_arg,
            engram_dir=engram_dir_arg,
            allow_unverified_base=allow_unverified,
            revision=rev,
            trust_remote_code=trc,
            materialize_embedding=materialize_emb,
            backend="mlx_vlm",
        )

    missing = object()
    orig_srv_default = getattr(vlm_server, "DEFAULT_MODEL_PATH", missing)
    orig_gen_default = getattr(gen_mod, "DEFAULT_MODEL_PATH", missing) if gen_mod is not None else missing
    rt_mod: Any = None
    orig_rt_config: Any = missing
    rt_config_set = False
    env_updates = {
        "MLX_TRUST_REMOTE_CODE": "true" if trc_default else "false",
        "PREFILL_STEP_SIZE": str(int(args.prefill_step_size)),
        "MLX_VLM_PRELOAD_MODEL": model_ref,
    }
    try:
        for mod, _ in load_targets:
            setattr(mod, "load", _utq_vlm_load)
        vlm_server.DEFAULT_MODEL_PATH = model_ref
        if gen_mod is not None and hasattr(gen_mod, "DEFAULT_MODEL_PATH"):
            gen_mod.DEFAULT_MODEL_PATH = model_ref
        with temporary_env(env_updates):
            try:
                rt_mod = importlib.import_module("mlx_vlm.server.runtime")
                rc_mod = importlib.import_module("mlx_vlm.server.runtime_config")
                if hasattr(rt_mod, "runtime") and hasattr(rc_mod, "RuntimeConfig"):
                    orig_rt_config = getattr(rt_mod.runtime, "config", missing)
                    rt_mod.runtime.config = rc_mod.RuntimeConfig.from_env()
                    rt_config_set = True
            except Exception:
                pass
            upd_fn = getattr(vlm_server, "update_runtime_settings", None)
            if callable(upd_fn) and not inspect.iscoroutinefunction(upd_fn):
                upd_fn(trust_remote_code=trc_default, prefill_step_size=int(args.prefill_step_size))
            uvicorn.run(vlm_server.app, host=str(args.host), port=int(port), log_level=str(args.log_level).lower())
    finally:
        for mod, orig_fn in load_targets:
            setattr(mod, "load", orig_fn)
        if orig_srv_default is missing:
            if hasattr(vlm_server, "DEFAULT_MODEL_PATH"):
                delattr(vlm_server, "DEFAULT_MODEL_PATH")
        else:
            vlm_server.DEFAULT_MODEL_PATH = orig_srv_default
        if gen_mod is not None and orig_gen_default is not missing:
            gen_mod.DEFAULT_MODEL_PATH = orig_gen_default
        if rt_config_set and rt_mod is not None and hasattr(rt_mod, "runtime"):
            if orig_rt_config is missing:
                if hasattr(rt_mod.runtime, "config"):
                    delattr(rt_mod.runtime, "config")
            else:
                rt_mod.runtime.config = orig_rt_config
    return 0


__all__ = [
    "MLX_VLM_PREFERRED_MODEL_TYPES",
    "finalize_mlx_vlm_after_eval",
    "install_mlx_vlm_utq_verify_hook",
    "iter_mlx_vlm_generate",
    "load_mlx_vlm_processor",
    "load_mlx_vlm_skeleton",
    "read_mlx_raw_config",
    "run_mlx_vlm_server",
    "sanitize_mlx_vlm_weights",
    "should_use_mlx_vlm",
]
