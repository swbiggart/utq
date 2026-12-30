# SPDX-License-Identifier: Apache-2.0
"""Calibration corpus loading, HF model loader, and `CalibrationConfig` for `utq.calibrate`."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import pathlib
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from .._core.env import env_int, env_str
from .._core.shard import sha256_file_short
from ._chat import render_chat_messages as _render_chat_messages
from .presets import (
    CALIBRATION_DATASETS,
    calibration_limits,
    validate_preset,
    allocate_corpus_quotas,
    resolve_preset,
    parse_mix_weights,
)


@dataclass
class CalibrationConfig:
    model_dir: pathlib.Path
    cal_path: pathlib.Path | None = None
    out_dirs: dict[str, pathlib.Path] = field(default_factory=dict)  # rate_spec (or `plan:<path>`) -> output dir
    cb_id: int | None = None
    shard_pool_dir: pathlib.Path | None = None
    device_id: int = 0
    layers: list[int] | None = None
    layers_per_wave: int = 4
    cal_docs: int | None = None
    cal_len: int | None = None
    cal_shuffle_seed: int | None = 42
    damp: float = 1e-3
    block_ldl: int = 8
    warm_steps: int = 128
    seed: int = 0x55545131
    resume: bool = True
    require_license: bool = True
    finalize: bool = True
    save_hessians_dir: pathlib.Path | None = None
    scope: str = "auto"
    shrink_alpha: float = 50.0
    chunk_experts: int = 32
    hessians_only: bool = False
    stream_layers: bool = False
    gpus: list[int] | None = None
    trust_remote_code: bool = False
    mix_cal_paths: list[pathlib.Path] = field(default_factory=list)
    mix_weights: list[float] | None = None
    dataset: str | None = None
    chat_template: str | None = None
    capture_lm_head_fisher: bool = False
    antithetic_mlp: bool = False
    dense_rate: str | float | None = None
    dense_hessian_dir: pathlib.Path | None = None
    exclude_proj: tuple[str, ...] = ()
    lm_head_rate: str | float | None = None
    embed_rate: str | float | None = None
    lm_head_hessian: pathlib.Path | None = None
    lm_head_fisher: pathlib.Path | None = None
    no_lm_head_fisher: bool = False
    device: str | None = None
    no_tui: bool = False
    progress_jsonl: pathlib.Path | None = None
    apply_int8_aux_in_student: bool = True
    deterministic: bool = False
    stream_from_disk: bool = False
    activation_dir: pathlib.Path | None = None
    activation_cap_gib: float | None = None

    def __post_init__(self) -> None:
        validate_disk_options(self.stream_layers, self.stream_from_disk, self.activation_dir, self.activation_cap_gib)
        self.cal_docs, self.cal_len = calibration_limits(self.dataset, self.cal_docs, self.cal_len)
        if self.chat_template is None:
            self.chat_template = "auto" if self.dataset in CALIBRATION_DATASETS else "off"


def validate_disk_options(stream_layers, stream_from_disk, activation_dir, cap):
    if stream_layers and stream_from_disk:
        raise ValueError("--stream-layers and --stream-from-disk are mutually exclusive")
    if not stream_from_disk and (activation_dir is not None or cap is not None):
        raise ValueError("Activation storage options require --stream-from-disk")
    if cap is not None and (not math.isfinite(cap) or cap <= 0):
        raise ValueError("--activation-cap-gib must be finite and positive")


def _validate_calibrate_config(
    cfg: CalibrationConfig, *, allow_mps_inline: bool = False
) -> tuple[str, int]:
    """Validate `CalibrationConfig` flags and normalize `(device_kind, primary_gpu_id)`."""
    validate_preset(cfg)
    has_lm_target = (cfg.lm_head_rate is not None) or any(":lm_head=" in r for r in cfg.out_dirs)
    if cfg.capture_lm_head_fisher and cfg.save_hessians_dir is None and not has_lm_target:
        raise ValueError("capture_lm_head_fisher=True requires save_hessians_dir (or --lm-head-bpw) to be specified")
    if cfg.lm_head_fisher is not None and cfg.no_lm_head_fisher:
        raise ValueError("Cannot combine lm_head_fisher and no_lm_head_fisher")
    if cfg.hessians_only:
        if cfg.save_hessians_dir is None:
            raise ValueError("hessians_only=True requires save_hessians_dir to be specified")
        if cfg.out_dirs:
            raise ValueError("hessians_only=True cannot be combined with out_dirs quantization targets")
        if cfg.embed_rate is not None:
            raise ValueError("embed_rate cannot be combined with hessians_only=True")
    elif not cfg.out_dirs:
        raise ValueError("At least one out_dirs target is required when hessians_only=False")
    if cfg.gpus is not None:
        if not cfg.gpus:
            raise ValueError("gpus must not be empty when specified")
        if len(set(cfg.gpus)) != len(cfg.gpus):
            raise ValueError(f"Duplicate GPU indices in gpus={cfg.gpus!r}")
        if any(int(g) < 0 for g in cfg.gpus):
            raise ValueError(f"GPU indices must be non-negative, got gpus={cfg.gpus!r}")
        if cfg.stream_layers and len(cfg.gpus) > 1:
            raise ValueError("stream_layers=True streams onto a single GPU and cannot be combined with multi-GPU gpus")
        if cfg.device is not None and str(cfg.device).strip().lower() not in ("", "auto"):
            raise ValueError("Cannot combine device and gpus; specify either device or gpus")
        return "cuda", int(cfg.gpus[0])
    raw_dev = None if cfg.device is None else str(cfg.device).strip().lower()
    if not raw_dev or raw_dev == "auto":
        return "auto", int(cfg.device_id)
    if raw_dev in ("mps", "mps:0", "metal"):
        if not cfg.hessians_only and not allow_mps_inline:
            raise ValueError("device='mps'/'metal' requires hessians_only=True (use utq quantize --device metal next)")
        return "mps", 0
    if raw_dev == "cpu":
        if not cfg.hessians_only:
            raise ValueError("device='cpu' requires hessians_only=True")
        return "cpu", 0
    if raw_dev == "cuda":
        return "cuda", int(cfg.device_id)
    if raw_dev.startswith("cuda:") or raw_dev.isdigit():
        idx_s = raw_dev[5:].strip() if raw_dev.startswith("cuda:") else raw_dev
        if not idx_s or not idx_s.isdigit():
            raise ValueError(
                f"Invalid device={cfg.device!r}: expected 'auto', 'cuda[:N]', 'N', 'mps', 'metal', or 'cpu'"
            )
        return "cuda", int(idx_s)
    raise ValueError(f"Invalid device={cfg.device!r}: expected 'auto', 'cuda[:N]', 'N', 'mps', 'metal', or 'cpu'")


def _extract_jsonl_text(
    obj: dict[str, Any], tokenizer: Any, chat_template: str, warned: list[bool] | None = None
) -> str:
    if chat_template in ("auto", "on"):
        msgs = obj.get("messages")
        if isinstance(msgs, list) and msgs:
            tools = obj.get("tools")
            if tools is not None and not isinstance(tools, list):
                raise ValueError("JSONL 'tools' must be a list of tool definitions")
            rendered = _render_chat_messages(
                msgs, tokenizer, warned=warned, tools=tools, strict=(chat_template == "on")
            )
            if rendered:
                return rendered
    return str(obj.get("text") or obj.get("prompt") or obj.get("content") or "")


def load_calibration_tokens(
    cal_path: pathlib.Path,
    tokenizer: Any,
    n_docs: int = 64,
    seq_len: int = 1024,
    shuffle_seed: int | None = None,
    strict_count: bool = True,
    chat_template: str = "off",
    _warned_no_tpl: list[bool] | None = None,
) -> list[Any]:
    """Load tokenized calibration sequences (`[1, L]`) from JSONL (`text`/`prompt`/`content`/`messages`) or text."""
    import torch

    if chat_template not in ("off", "auto", "on"):
        raise ValueError(f"Unsupported chat_template={chat_template!r} (expected 'off', 'auto' or 'on')")

    raw_texts: list[str] = []
    warned_no_tpl = _warned_no_tpl if _warned_no_tpl is not None else [False]
    with open(cal_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if cal_path.suffix.lower() == ".jsonl":
                obj = json.loads(line)
                txt = _extract_jsonl_text(obj, tokenizer, chat_template, warned=warned_no_tpl)
            else:
                txt = line
            if txt:
                raw_texts.append(str(txt))

    if shuffle_seed is not None:
        rng = random.Random(int(shuffle_seed))
        rng.shuffle(raw_texts)

    docs: list[torch.Tensor] = []
    text_buf: list[str] = []
    for txt in raw_texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= 64:
            docs.append(torch.tensor([ids[:seq_len]], dtype=torch.long))
            if len(docs) >= n_docs:
                break
        else:
            text_buf.append(txt)

    if len(docs) < n_docs and text_buf:
        joined = "\n\n".join(text_buf)
        all_ids = tokenizer.encode(joined, add_special_tokens=False)
        for off in range(0, len(all_ids) - seq_len + 1, seq_len):
            docs.append(torch.tensor([all_ids[off : off + seq_len]], dtype=torch.long))
            if len(docs) >= n_docs:
                break

    if not docs:
        raise RuntimeError(f"Loaded 0 calibration documents from {cal_path}")
    if strict_count and len(docs) < n_docs:
        raise ValueError(
            f"Requested {n_docs} calibration docs from {cal_path}, but only {len(docs)} valid docs (>=64 tok) "
            "were found; point --corpus to a larger corpus or lower --max-docs"
        )
    return docs


def load_mixed_calibration_tokens(
    cal_paths: list[pathlib.Path],
    tokenizer: Any,
    *,
    n_docs: int = 64,
    seq_len: int = 1024,
    shuffle_seed: int | None = None,
    strict_count: bool = True,
    chat_template: str = "off",
    weights: Sequence[float] | None = None,
) -> list[Any]:
    """Load balanced or weighted multi-domain calibration sequences across one or more corpora."""
    if not cal_paths:
        raise ValueError("cal_paths must contain at least one corpus path")
    k = len(cal_paths)
    if weights is not None:
        parse_mix_weights(weights, n_corpora=k)
    if k == 1:
        return load_calibration_tokens(
            cal_paths[0],
            tokenizer,
            n_docs=n_docs,
            seq_len=seq_len,
            shuffle_seed=shuffle_seed,
            strict_count=strict_count,
            chat_template=chat_template,
        )
    quotas = allocate_corpus_quotas(n_docs, k, weights=weights)
    per_corpus: list[list[Any]] = []
    warned_no_tpl = [False]
    for idx, (cpath, quota) in enumerate(zip(cal_paths, quotas)):
        sub_seed = None if shuffle_seed is None else (int(shuffle_seed) + idx * 1009)
        per_corpus.append(
            load_calibration_tokens(
                cpath,
                tokenizer,
                n_docs=quota,
                seq_len=seq_len,
                shuffle_seed=sub_seed,
                strict_count=strict_count,
                chat_template=chat_template,
                _warned_no_tpl=warned_no_tpl,
            )
        )
    if weights is None:
        interleaved: list[Any] = []
        max_len = max(len(chunk) for chunk in per_corpus)
        for pos in range(max_len):
            for chunk in per_corpus:
                if pos < len(chunk):
                    interleaved.append(chunk[pos])
        return interleaved

    tagged: list[tuple[float, int, Any]] = []
    for c_idx, chunk in enumerate(per_corpus):
        m = max(1, len(chunk))
        for j, doc in enumerate(chunk):
            tagged.append(((j + 0.5) / float(m), c_idx, doc))
    tagged.sort(key=lambda item: (item[0], item[1]))
    return [doc for _, _, doc in tagged]


def resolve_calibration_paths(cfg: CalibrationConfig) -> tuple[list[pathlib.Path], list[float] | None]:
    """Resolve calibration corpus paths and validated weights from `cal_path`/`mix_cal_paths` or `dataset`."""
    if cfg.dataset is not None:
        return resolve_preset(cfg)
    if cfg.cal_path is None:
        raise ValueError("Either cal_path or a dataset preset must be specified")
    paths = [cfg.cal_path] + list(cfg.mix_cal_paths)
    norm_w = parse_mix_weights(cfg.mix_weights, n_corpora=len(paths))
    return paths, norm_w


def _hash_effective_token_docs(h: Any, cal_docs: list[Any] | None) -> None:
    """Fold exact ordered tokenized calibration sequences into provenance hash `h`."""
    if not cal_docs:
        return
    h.update(f"tok_docs={len(cal_docs)}\n".encode("utf-8"))
    for doc in cal_docs:
        if hasattr(doc, "detach"):
            flat = doc.detach().to(device="cpu").reshape(-1).tolist()
        elif isinstance(doc, (list, tuple)):
            flat = [int(x) for row in doc for x in (row if isinstance(row, (list, tuple)) else [row])]
        else:
            continue
        h.update(f"{len(flat)}:".encode("utf-8"))
        h.update(",".join(str(int(t)) for t in flat).encode("utf-8"))
        h.update(b"\n")


def build_calibration_provenance(
    cfg: CalibrationConfig,
    n_docs_loaded: int,
    cal_docs: list[Any] | None = None,
    *,
    resolved_paths: list[pathlib.Path] | None = None,
) -> tuple[str, str, str, list[dict[str, Any]]]:
    """Compute `(cal_file_name, cal_sha, cal_hfp, mix_cal_meta)` preserving exact single-corpus hashes."""
    if resolved_paths is not None:
        all_paths = list(resolved_paths)
    else:
        if cfg.cal_path is None:
            raise ValueError("build_calibration_provenance requires cfg.cal_path or resolved_paths")
        all_paths = [cfg.cal_path] + list(cfg.mix_cal_paths)

    norm_w = parse_mix_weights(cfg.mix_weights, n_corpora=len(all_paths)) if cfg.mix_weights is not None else None
    if len(all_paths) == 1 and cfg.chat_template == "off" and norm_w is None and cfg.dataset is None:
        cal_sha = sha256_file_short(all_paths[0])
        cal_hfp = f"wave:{cal_sha}:{n_docs_loaded}x{cfg.cal_len}:shuf={cfg.cal_shuffle_seed}"
        return all_paths[0].name, cal_sha, cal_hfp, []

    mix_meta: list[dict[str, Any]] = []
    for idx, p in enumerate(all_paths):
        entry: dict[str, Any] = {"file": p.name, "sha256": sha256_file_short(p)}
        if norm_w is not None:
            entry["weight"] = round(float(norm_w[idx]), 6)
        mix_meta.append(entry)
    h = hashlib.sha256()
    if cfg.dataset is not None:
        h.update(f"dataset={cfg.dataset}\n".encode("utf-8"))
    h.update(f"tpl={cfg.chat_template}\n".encode("utf-8"))
    if norm_w is not None:
        h.update(("weights=" + ",".join(f"{w:.6f}" for w in norm_w) + "\n").encode("utf-8"))
    for entry in mix_meta:
        h.update(f"{entry['file']}:{entry['sha256']}\n".encode("utf-8"))
    _hash_effective_token_docs(h, cal_docs)
    cal_sha = h.hexdigest()[:16]
    cal_name = "+".join(p.name for p in all_paths)
    cal_hfp = f"wave:{cal_sha}:{n_docs_loaded}x{cfg.cal_len}:shuf={cfg.cal_shuffle_seed}:tpl={cfg.chat_template}"
    return cal_name, cal_sha, cal_hfp, mix_meta


def _build_multi_gpu_max_memory(gpus: list[int], *, hessian_reserve_mib: int = 0) -> dict[int, str]:
    """Build an `accelerate` `max_memory` map restricted strictly to the requested CUDA GPU IDs."""
    import torch

    if not gpus:
        raise ValueError("gpus list must not be empty")
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"Duplicate GPU indices in gpus={gpus!r}")
    if any(int(g) < 0 for g in gpus):
        raise ValueError(f"GPU indices must be non-negative, got gpus={gpus!r}")

    n_vis = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if n_vis <= 0:
        raise RuntimeError(f"Multi-GPU calibration requested (--gpus {gpus}), but no CUDA GPUs are available.")
    bad = [g for g in gpus if g >= n_vis]
    if bad:
        raise ValueError(f"Requested CUDA GPU index(es) {bad} out of range (visible CUDA GPUs: 0..{n_vis - 1})")

    from .hooks import _MOE_RUNTIME_RESERVE_MIB

    if hessian_reserve_mib < 0:
        raise ValueError("Hessian reserve must be non-negative")
    max_mem: dict[int, str] = {}
    for gid in gpus:
        free_b, _total_b = torch.cuda.mem_get_info(gid)
        avail_mib = int((free_b * 0.88) // (1 << 20))
        if hessian_reserve_mib:
            # Any selected GPU can host accumulators. Apply the same headroom
            # as _select_moe_accum_device before balanced weight placement.
            avail_mib = min(avail_mib, (free_b >> 20) - _MOE_RUNTIME_RESERVE_MIB) - hessian_reserve_mib
            if avail_mib < 1024:
                raise RuntimeError(
                    f"CUDA GPU {gid} has less than 1 GiB for model weights after reserves. "
                    "Free VRAM, reduce UTQ_CALIBRATE_HESSIAN_RESERVE_MIB or use --stream-layers."
                )
        else:
            avail_mib = max(1024, avail_mib)
        max_mem[int(gid)] = f"{avail_mib}MiB"
    return max_mem


def _load_hf_config_with_fallback(model_dir: pathlib.Path, *, trust_remote_code: bool) -> tuple[Any, bool]:
    """Load HF config with `qwen4_moe -> Qwen4ExpConfig` fallback; return `(cfg, used_fallback)`."""
    import transformers
    from transformers import AutoConfig

    from .._core.model_specs import patch_qwen4_moe_config_dict

    try:
        return AutoConfig.from_pretrained(str(model_dir), trust_remote_code=trust_remote_code), False
    except (KeyError, ValueError) as exc:
        cfg_p = model_dir / "config.json"
        if not cfg_p.is_file():
            raise
        raw = json.loads(cfg_p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("model_type") != "qwen4_moe":
            raise
        q4_cfg_cls = getattr(transformers, "Qwen4ExpConfig", None)
        if q4_cfg_cls is None:
            try:
                from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

                q4_cfg_cls = Qwen4ExpConfig
            except ImportError as imp_exc:
                raise exc from imp_exc
        return q4_cfg_cls(**patch_qwen4_moe_config_dict(raw)), True


def _resolve_hf_model_class(cfg: Any) -> Any:
    """Resolve explicit ConditionalGeneration / ImageTextToText / CausalLM model class for `cfg`."""
    import transformers
    from transformers import AutoModelForCausalLM

    archs = list(getattr(cfg, "architectures", []) or [])
    for cls_name in archs:
        if "ConditionalGeneration" in cls_name:
            cls = getattr(transformers, cls_name, None)
            if cls is not None:
                return cls
            if cls_name == "Qwen4MoeForConditionalGeneration":
                q4_cls = getattr(transformers, "Qwen4ExpForConditionalGeneration", None)
                if q4_cls is None:
                    try:
                        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
                            Qwen4ExpForConditionalGeneration,
                        )

                        q4_cls = Qwen4ExpForConditionalGeneration
                    except ImportError:
                        q4_cls = None
                if q4_cls is not None:
                    return q4_cls
            auto_it = getattr(transformers, "AutoModelForImageTextToText", None)
            if auto_it is not None:
                return auto_it
        if cls_name.endswith("ForCausalLM"):
            cls = getattr(transformers, cls_name, None)
            if getattr(cls, "_no_placement_params", None):
                return cls
    return AutoModelForCausalLM


def _discover_cpu_only_module_paths(model_dir: pathlib.Path, no_place_params: list[str]) -> list[str]:
    """Dynamically resolve module paths in `model_dir` matching `_no_placement_params` suffixes."""
    from .._core.shard import _scan_checkpoint_shard_keys

    suffixes: list[str] = []
    for item in no_place_params:
        s = str(item).strip()
        for leaf in (".weight", ".bias"):
            if s.endswith(leaf):
                s = s[: -len(leaf)]
                break
        if s and s not in suffixes:
            suffixes.append(s)
    if not suffixes:
        return []

    shard_map = _scan_checkpoint_shard_keys(model_dir)
    paths: set[str] = set()
    for keys in shard_map.values():
        for k in keys:
            for suf in suffixes:
                marker = f".{suf}."
                if k.startswith(f"{suf}."):
                    paths.add(suf)
                elif marker in k:
                    idx = k.find(marker)
                    paths.add(k[: idx + 1 + len(suf)])
                elif k == suf or k.endswith(f".{suf}"):
                    paths.add(k)
    return sorted(paths)


def _load_hf_model(
    model_dir: pathlib.Path,
    device_id: int,
    *,
    device: Any | None = None,
    trust_remote_code: bool = False,
    gpus: list[int] | None = None,
    stream_layers: bool = False,
) -> tuple[Any, Any]:
    """Load HF tokenizer + BF16 model (single CUDA/MPS/CPU, multi-GPU via `accelerate`, or `--stream-layers`)."""
    import torch
    from transformers import AutoTokenizer

    from .stream import _extract_cpu_only_suffixes, _move_module_respecting_cpu_only

    mode = env_str("UTQ_CALIBRATE_NO_PLACE_ON_GPU", "auto")
    if mode not in ("auto", "1", "0"):
        raise ValueError("UTQ_CALIBRATE_NO_PLACE_ON_GPU must be auto, 1 or 0")
    trc = bool(trust_remote_code)
    has_accelerate = importlib.util.find_spec("accelerate") is not None
    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "trust_remote_code": trc}
    move_to_dev_after: str | None = None

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trc)
    cfg, used_cfg_fallback = _load_hf_config_with_fallback(model_dir, trust_remote_code=trc)
    if stream_layers:
        from .stream import refuse_looped
        refuse_looped(cfg)
    model_cls = _resolve_hf_model_class(cfg)
    no_place = list(getattr(model_cls, "_no_placement_params", ()) or ())
    cpu_only_paths = _discover_cpu_only_module_paths(model_dir, no_place) if no_place else []

    targets = gpus or [int(device_id)]
    dev_str = str(device) if device is not None else f"cuda:{targets[0]}"
    if stream_layers:
        if has_accelerate:
            load_kw["device_map"] = {"": "cpu"}
            load_kw["low_cpu_mem_usage"] = True
    elif dev_str.split(":")[0] in ("cpu", "mps"):
        dev_str = dev_str.split(":")[0]
        if has_accelerate:
            load_kw["device_map"] = {"": dev_str}
            if dev_str == "mps":
                load_kw["device_map"].update(dict.fromkeys(cpu_only_paths, "cpu"))
        elif dev_str == "mps":
            move_to_dev_after = "mps"
    elif not has_accelerate:
        if len(targets) > 1:
            raise ModuleNotFoundError(
                "Multi-GPU calibration (--gpus) requires `accelerate` (pip install accelerate).",
                name="accelerate",
            )
        move_to_dev_after = f"cuda:{targets[0]}"
    else:
        reserve = 0
        if len(targets) > 1 or (cpu_only_paths and mode != "0"):
            reserve = env_int("UTQ_CALIBRATE_HESSIAN_RESERVE_MIB", 0, min_value=0) or 0
        if len(targets) > 1:
            load_kw["device_map"] = "balanced" if reserve else "auto"
            load_kw["max_memory"] = _build_multi_gpu_max_memory(targets, hessian_reserve_mib=reserve)
        else:
            load_kw["device_map"] = {"": targets[0]}
        if cpu_only_paths:
            from ._placement import admit_tables, table_device_map

            admitted = admit_tables(model_dir, cpu_only_paths, mode, targets, reserve)
            if admitted or len(targets) == 1:
                placement = table_device_map(
                    model_cls, cfg, cpu_only_paths, targets, load_kw.get("max_memory"), admitted,
                )
                if placement is not None:
                    load_kw["device_map"] = placement

    if used_cfg_fallback:
        load_kw["config"] = cfg
    model = model_cls.from_pretrained(str(model_dir), **load_kw)
    if move_to_dev_after is not None:
        cpu_sufs = _extract_cpu_only_suffixes(model)
        _move_module_respecting_cpu_only(model, move_to_dev_after, cpu_sufs)
    model.eval()
    return tokenizer, model
