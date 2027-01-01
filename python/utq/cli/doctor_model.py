# SPDX-License-Identifier: Apache-2.0
"""Inspect checkpoint metadata and size a single model without loading weights."""
from __future__ import annotations

import json
import re
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any

from .._checkpoint import repo_id, two_matrix
from .._cli_util import CliUsageError
from .._core.geometry import GIB
from .._core.model_specs import config_has_ple_layers, is_mtp_key, is_visual_key
from .._core.paths import assert_contained_file, read_safetensors_header
from .._core.target_coverage import select_unindexed_safetensors
from .._ple_policy import resolve_vllm_ple_mmap
from ..vision.detect import detect_vision_quantization, vision_label

_FILES = ("config.json", "utq_config.json", "model.safetensors.index.json", "params.json")
_CONSOLIDATED = "consolidated.safetensors.index.json"
EXAMPLES = {
    "split_dense": "utq doctor ./llama",
    "fused_dense": "utq doctor ./phi3",
    "moe_3matrix": "utq doctor ./mixtral",
    "hybrid_gdn_ple": "utq doctor ./Qwen4",
}


def _read_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise CliUsageError(f"Expected a JSON object in {path.name}")
    return data


def _hub_metadata(repo: str) -> tuple[dict, dict]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise CliUsageError("Install utq[hub] to inspect a Hub repo or pass a local directory.") from exc

    files, sizes = {}, {}
    for name in (*_FILES, _CONSOLIDATED):
        if name == _CONSOLIDATED and "model.safetensors.index.json" in files:
            continue
        try:
            path = hf_hub_download(repo_id=repo, filename=name)
        except Exception:
            # Each metadata file is optional, including config.json on consolidated models.
            continue
        files[name] = _read_object(Path(path))
    if not files:
        raise CliUsageError(f"No accessible model metadata for {repo!r}. Check the repo ID, connection and access.")
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, files_metadata=True)
        sizes = {f.rfilename: f.size for f in info.siblings if f.rfilename.endswith(".safetensors")}
    except Exception:
        pass  # The index may still provide total_size when file sizes are unavailable.
    return files, sizes


def _component(key: str) -> str:
    if is_visual_key(key) or ".vision." in key:
        return "vision"
    # PLE projection layers remain on device. Only the lookup table is offloaded.
    if any(part in key for part in ("ngram_embedding", "ple_table", ".ple_embedding.weight", ".ple.weight")):
        return "ple"
    if re.search(r"(?:^|\.)engram\.(?:embed\w*|table\w*|weight)(?:\.|$)", key):
        return "engram"
    return "decoder"


def _measure(root: Path | None, index: dict, sizes: dict, keys: set[str]) -> dict:
    """Prefer tensor offsets. Remote file metadata can only separate single-component shards."""
    groups = defaultdict(set)
    for key, shard in (index.get("weight_map") or {}).items():
        groups[shard].add(_component(key))
        keys.add(key)
    counts = {"vision": 0, "ple": 0, "engram": 0, "decoder": 0}
    file_bytes = 0
    if root is not None:
        names = set(groups) or set(select_unindexed_safetensors(root))
        for name in sorted(names):
            if not name.endswith(".safetensors"):
                raise CliUsageError(f"Invalid safetensors shard name {name!r}")
            path = assert_contained_file(root, name, "utq doctor")
            if path is None:
                file_bytes = 0
                break
            header, start, size = read_safetensors_header(path)
            file_bytes += size
            for key, tensor in header.items():
                if key == "__metadata__":
                    continue
                lo, hi = tensor["data_offsets"]
                if not 0 <= lo <= hi <= size - start:
                    raise CliUsageError(f"Invalid tensor offsets for {key!r} in {name}")
                counts[_component(key)] += hi - lo
                keys.add(key)
        else:
            if names:
                return {**counts, "total": sum(counts.values()), "file_bytes": file_bytes, "size_source": "headers"}

    declared = (index.get("metadata") or {}).get("total_size")
    shards = groups.keys() or sizes.keys()
    if shards and all(isinstance(sizes.get(k), int) for k in shards):
        file_bytes = sum(sizes[k] for k in shards)
        if groups and all(len(parts) == 1 for parts in groups.values()):
            for name, parts in groups.items():
                counts[next(iter(parts))] += sizes[name]
            return {**counts, "total": file_bytes, "file_bytes": file_bytes, "size_source": "shard_sizes"}
    total = int(declared) if declared else (file_bytes or None)
    origin = "index" if declared else "file_sizes" if file_bytes else "unknown"
    return {"total": total, "file_bytes": file_bytes or None, "size_source": origin}


def _dense_only(utq: dict, keys: set[str]) -> bool:
    """Require a dense conversion record and reject contradictory expert payloads."""
    records = (utq, utq.get("encoder_metadata"), utq.get("plan"))
    scopes = [record["scope"] for record in records if isinstance(record, dict) and "scope" in record]
    tensors = utq.get("tensors")
    if not scopes or any(scope != "dense" for scope in scopes) or not isinstance(tensors, dict) or not tensors:
        return False
    for name, info in tensors.items():
        if ("experts" in name.split(".") or not isinstance(info, dict)
                or info.get("kind") not in ("dense", "embedding")):
            return False
    # The index and local headers can reveal expert payloads omitted from the manifest.
    return not any(
        key.endswith(".trellis_flat") or (key.endswith(".trellis") and "experts" in key.split("."))
        for key in keys
    )


def _features(config: dict, params: dict, utq: dict, keys: set[str]) -> dict:
    cfg = {**params, **config, **(config.get("text_config") or {})}
    arch = config.get("architectures") or cfg.get("architectures") or []
    model_type = config.get("model_type") or cfg.get("model_type") or utq.get("model_type")
    names = " ".join([str(model_type), str(cfg.get("model_type")), *arch]).lower()
    two = two_matrix(names, cfg, keys)
    components = {_component(k) for k in keys}
    vision = not config.get("language_model_only") and (
        "vision" in components
        or isinstance(cfg.get("vision_config"), dict)
        or isinstance(cfg.get("vision_encoder"), dict)
        or bool(cfg.get("vision_tower"))
    )
    ple = config_has_ple_layers(config) or "ple" in components or bool(
        cfg.get("ple_embedding_dtype") or utq.get("ple_embedding_dtype")
    )
    engram = "engram" in components or bool(cfg.get("engram_layer_ids") or cfg.get("engram_config"))
    mtp = bool(utq.get("nf4_mtp_gs64_tensors")) or any(
        is_mtp_key(k) or k.startswith("mtp_layers.") for k in keys
    ) or any(
        cfg.get(k) for k in ("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers", "mtp_config")
    )
    gdn = ("qwen4" in names or "qwen3_5" in names or any(".linear_attn." in k for k in keys)
           or any(t in ("linear_attention", "gated_delta_net", "gated_deltanet") for t in cfg.get("layer_types") or []))
    moe = ("moe" in names or "mixtral" in names or any(".experts." in k for k in keys)
           or any(cfg.get(k) for k in ("num_local_experts", "num_experts", "n_routed_experts", "moe")))
    mla = cfg.get("kv_lora_rank") or "deepseek_v" in names or any(".kv_a_proj_with_mqa." in k for k in keys)
    if two:
        family = "nemochonk_2matrix"
    elif gdn or ple:
        family = "hybrid_gdn_ple"
    elif mla and (moe or "deepseek_v" in names):
        family = "mla_moe"
    elif moe:
        family = "moe_3matrix"
    elif "phi3" in names or any(re.search(r"\.(qkv_proj|gate_up_proj)(?:\.|$)", k) for k in keys):
        family = "fused_dense"
    elif any(x in names for x in ("llama", "mistral", "qwen", "gemma")) or any(".q_proj." in k for k in keys):
        family = "split_dense"
    else:
        family = "generic"
    return {
        "family": family, "model_type": model_type or ("nemochonk" if two else "unknown"),
        "architectures": arch, "is_2matrix_moe": two, "is_qwen4": "qwen4" in names,
        "is_dense_only": _dense_only(utq, keys),
        "has_vision": vision, "has_ple": ple, "has_gdn": gdn, "has_engram": engram, "has_mtp": mtp,
    }


def inspect_model_target(model_spec: str) -> dict[str, Any]:
    """Read local headers or optional Hub metadata. Never request a remote tensor file."""
    if not str(model_spec).strip():
        raise CliUsageError("MODEL must not be empty")
    path = Path(model_spec).expanduser()
    root = path if path.is_dir() else None
    try:
        if root is not None:
            files = {name: _read_object(p) for name in (*_FILES, _CONSOLIDATED)
                     if (p := assert_contained_file(root, name, "utq doctor")) is not None}
            sizes = {}
        else:
            if path.exists() or path.is_absolute() or model_spec.startswith((".", "~")) or not model_spec.strip():
                raise CliUsageError(f"Model directory does not exist: {model_spec}")
            model_spec = repo_id(model_spec)
            files, sizes = _hub_metadata(model_spec)
        config, utq = files.get("config.json", {}), files.get("utq_config.json", {})
        index = files.get("model.safetensors.index.json") or files.get(_CONSOLIDATED, {})
        keys = set(utq.get("tensors") or {})
        keys.update(utq.get("passthrough_tensors") or {})
        measured = _measure(root, index, sizes, keys)
        profile = _features(config, files.get("params.json", {}), utq, keys)
        quant = config.get("quantization_config") or {}
        is_utq = ("utq_config.json" in files or quant.get("quant_method") == "utq"
                  or any(k.endswith((".trellis", ".trellis_flat")) for k in keys))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CliUsageError(f"Cannot inspect metadata for {model_spec!r}: {exc}") from exc
    local_name = str(path) if model_spec.startswith("~") else model_spec
    profile["ple_embedding_dtype"] = (
        utq.get("ple_embedding_dtype")
        or (config.get("text_config") or {}).get("ple_embedding_dtype")
        or quant.get("ple_embedding_dtype")
    )
    profile["vision_quantization"] = detect_vision_quantization(utq)
    profile.update(model=local_name, local=root is not None, is_utq=is_utq,
                   size_source=measured["size_source"], file_bytes=measured["file_bytes"])
    for name in ("total", "vision", "ple", "engram"):
        value = measured.get(name, None if name == "total" or profile["has_" + name] else 0)
        profile[name + "_bytes"] = value
        profile[name + "_gib"] = value / GIB if value is not None else None
    total = profile["total_bytes"]
    offload = (profile["ple_bytes"], profile["engram_bytes"])
    overlay = (utq.get("packaging_mode") or quant.get("packaging_mode")) == "overlay"
    active = None if overlay or total is None or None in offload else total - sum(offload)
    profile["active_gpu_bytes"] = active
    profile["active_gpu_gib"] = active / GIB if active is not None else None
    dtype = str(config.get("torch_dtype") or config.get("dtype") or "bfloat16").lower()
    if not is_utq and not profile["is_2matrix_moe"] and not quant and total and dtype in ("bf16", "bfloat16"):
        profile["estimated_utq_gib"] = {str(b): total / GIB * b / 16 for b in (4.0, 3.0)}
    return profile


def _compatibility(profile: dict) -> dict[str, str]:
    notes = {"utq_hf": "Use utq.hf.load with a compatible Transformers model.",
             "tensorfold": "Check architecture and checkpoint support in your TensorFold build."}
    if profile["is_2matrix_moe"]:
        if profile["is_dense_only"]:
            return {key: "Requires architecture support for the source-format experts left by --scope dense."
                    for key in (*notes, "vllm", "mlx", "omlx")}
        return {
            "utq_hf": "Unsupported for quantized experts. --scope dense needs a compatible source expert loader.",
            "tensorfold": "Use a TensorFold build with two-matrix NemoChonk UTQ support.",
            "vllm": "Unsupported. Stock vLLM MoE requires three expert matrices.",
            "mlx": "Unsupported for two-matrix experts.",
            "omlx": "Unsupported for two-matrix experts.",
        }
    if profile["family"] in ("split_dense", "fused_dense", "moe_3matrix"):
        vllm = "Stable vLLM with the UTQ plugin and upstream architecture support."
    elif profile["is_qwen4"]:
        vllm = "Use a Qwen4-compatible vLLM build with the UTQ plugin."
    else:
        vllm = "Check architecture support in vLLM and install the UTQ plugin."
    mlx = "mlx-vlm for vision" if profile["has_vision"] else "stock mlx-lm for supported text architectures"
    return {**notes, "vllm": vllm, "mlx": f"Use {mlx}.", "omlx": "Use a local checkpoint with the UTQ wrapper."}


def _size(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.2f} GiB"


def recommend_model(hw: dict, profile: dict, lm_only: bool, overhead: float) -> dict:
    cuda = hw["platform"] == "cuda"
    capacity = hw.get("vram_gib") if cuda else hw.get("ram_gib")
    skip_vision = cuda and profile["has_vision"] and (lm_only or 0 < (capacity or 0) <= 17)
    active = profile["active_gpu_gib"]
    if skip_vision and active is not None:
        vision = profile["vision_gib"]
        active = active - vision if vision is not None else None
    kv = None
    if capacity and active is not None:
        kv = (capacity - overhead if cuda else capacity * 0.75) - active
    rec = {"active_gpu_gib": active, "est_kv_gib": kv, "use_lm_only": skip_vision,
           "runtime_compatibility": _compatibility(profile),
           "status": "unknown" if kv is None else "fits" if kv >= 0 else "too_large"}
    model = profile["model"]
    if not profile["is_utq"]:
        source = model if profile["local"] else "./model-source"
        if not profile["local"]:
            rec["download_command"] = shlex.join(["hf", "download", model, "--local-dir", source])
        source_path = Path(source)
        if source_path.name in ("", ".."):
            source_path = source_path.resolve()
        model = str(source_path.with_name(source_path.name + "-utq")) if source_path.name else "./model-utq"
        rec["convert_command"] = shlex.join(["utq", "convert", source, "-o", model, "-b", "4"])
    if profile["is_2matrix_moe"] and profile["is_dense_only"] and not profile["local"]:
        # serve does not fetch Hub metadata to check the expert layout.
        rec["download_command"] = shlex.join(["hf", "download", model, "--local-dir", "./model-utq"])
        model = "./model-utq"
    serve = ["utq", "serve", model, "--backend", "vllm" if cuda else "mlx"]
    raw = ["vllm", "serve", model, "--quantization", "utq", "--kv-cache-dtype", "fp8"] if cuda else [
        "utq", "mlx", "serve", model]
    raw.extend(["--host", "127.0.0.1", "--port", "8000"])
    if skip_vision:
        serve.append("--lm-only")
        raw.append("--language-model-only")
    if profile["has_ple"]:
        rec["ple_host_ram"] = f"PLE table {_size(profile['ple_gib'])}. Allow additional RAM for the runtime."
        if cuda:
            mmap, _ = resolve_vllm_ple_mmap(
                total_gib=hw.get("host_ram_gib"),
                avail_gib=hw.get("host_ram_avail_gib"),
                ple_dtype=profile.get("ple_embedding_dtype"),
            )
            rec["use_ple_mmap"] = mmap
            serve.extend(["--ple-mmap", "on" if mmap else "off"])
            raw.insert(0, f"UTQ_VLLM_PLE_MMAP={int(mmap)}")
            if mmap:
                raw.append("--enforce-eager")
    if profile["has_engram"]:
        rec["engram_host_ram"] = f"Engram tables {_size(profile['engram_gib'])}. Check host RAM or SSD offload."
    if profile["is_2matrix_moe"] and not profile["is_dense_only"]:
        rec["serve_command"] = None
        rec["raw_command"] = None
    else:
        rec.update(serve_command=shlex.join(serve), raw_command=shlex.join(raw))
    return rec


def render_model(profile: dict, hw: dict, rec: dict) -> str:
    lines = [f"{profile['model']} ({profile['model_type']}, {profile['family']})",
             f"Hardware: {hw['platform']} · {hw.get('gpu_name') or hw.get('chip')}",
             f"RAM: {_size(hw.get('host_ram_gib') or hw.get('ram_gib'))}",
             f"Weights: {_size(profile['total_gib'])} · active: {_size(rec['active_gpu_gib'])}",
             f"Estimated KV headroom: {_size(rec['est_kv_gib'])} ({rec['status']})"]
    if hw["platform"] == "cuda":
        lines.insert(2, f"VRAM: {_size(hw.get('vram_gib'))}")
    if profile["has_vision"]:
        mode = "skipped" if rec["use_lm_only"] else "included"
        lines.append(f"Vision: {_size(profile['vision_gib'])} ({mode})")
    vision = profile.get("vision_quantization")
    if vision and (profile.get("vision_bytes") or vision["vision_quantized"]):
        lines.append(vision_label(vision))
    for rate, size in profile.get("estimated_utq_gib", {}).items():
        lines.append(f"Estimated UTQ at {rate} bpw: {_size(size)}")
    lines.extend(rec[k] for k in ("ple_host_ram", "engram_host_ram") if k in rec)
    lines.extend(f"{k}: {v}" for k, v in rec["runtime_compatibility"].items())
    lines.extend(f"Warning: {w}" for w in hw["warnings"])
    for key in ("download_command", "convert_command", "serve_command", "raw_command"):
        if rec.get(key):
            lines.append(rec[key])
    return "\n".join(lines)


def render_published(hw: dict[str, Any], rec: dict[str, Any]) -> str:
    lines: list[str] = ["UTQ Hardware & Runtime Doctor (zero-download pre-flight)", ""]
    if hw["platform"] == "cuda":
        lines.append(f"  Platform:   NVIDIA CUDA ({hw['os']} {hw['arch']}, Python {hw['python']})")
        gpu_desc = f"{hw['gpu_name']} ({hw['vram_gib']:.1f} GiB VRAM, {hw['sm']}, driver {hw['driver']})"
        lines.append(f"  GPU:        {gpu_desc}")
        ram_s = f"{hw['host_ram_gib']:.1f} GiB" if hw.get("host_ram_gib") is not None else "unknown"
        ple_mode = "mmap ~4 GiB RSS" if rec["use_ple_mmap"] else "pinned ~15 GiB RSS"
        lines.append(f"  Host RAM:   {ram_s} (NF4 PLE table {rec['ple_table_gib']:.1f} GiB; mode: {ple_mode})")
        cublas_s = hw.get("cublas_grouped_prefill_lib") or "not found (fused TC fallback)"
        lines.append(f"  cuBLAS:     {cublas_s}")
        vllm_s = hw.get("vllm_version") or "not installed"
        plug_s = "yes" if hw.get("vllm_plugin_registered") else "no"
        lines.append(f"  vLLM:       {vllm_s} (utq plugin registered: {plug_s})")
        if hw.get("gdn_kernels") is not None:
            from .gdn_preflight import format_gdn_doctor_line
            lines.append(f"  GDN (FLA):  {format_gdn_doctor_line(hw['gdn_kernels'])}")
    else:
        lines.append(f"  Platform:   Apple Silicon ({hw['chip']}, Python {hw['python']})")
        ram_s = f"{hw['ram_gib']:.1f} GiB" if hw.get("ram_gib") is not None else "unknown"
        wl, sw = hw.get("wired_limit_mb"), hw.get("swap_used_mb")
        lines.append(f"  Memory:     {ram_s} unified (wired_limit_mb={wl}, swap={sw} MiB)")
        omlx_s = "installed" if hw.get("omlx_installed") else "missing"
        mlx_lm_s = hw.get("mlx_lm_version") or "missing"
        mlx_vlm_s = hw.get("mlx_vlm_version") or "missing"
        lines.append(f"  Runtimes:   oMLX={omlx_s}, mlx-lm={mlx_lm_s}, mlx-vlm={mlx_vlm_s}")
    lines.append(f"  Disk free:  {hw['disk_free_gib']:.1f} GiB")

    if hw["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        for w in hw["warnings"]:
            lines.append(f"  - {w}")

    lines.append("")
    lines.append("Published Qwen4-35B-A3B Checkpoint Fit:")
    if hw["platform"] == "cuda":
        lines.append(f"  {'Checkpoint':<14} {'GPU Non-PLE':>11} {'Disk':>8} {'Est KV':>8}  Status")
        for s in rec["slots"]:
            lines.append(
                f"  {s['slug']:<14} {s['non_ple_gib']:>8.2f} GiB {s['disk_gib']:>5.1f} GiB "
                f"{s['est_kv_gib']:>5.1f} GiB  {s['status']}"
            )
    else:
        lines.append(f"  {'Checkpoint':<14} {'Non-PLE':>11} {'Disk':>8}  Status")
        for s in rec["slots"]:
            lines.append(f"  {s['slug']:<14} {s['non_ple_gib']:>8.2f} GiB {s['disk_gib']:>5.1f} GiB  {s['status']}")

    lines.append("")
    if rec["recommended"]:
        lines.append(f"Recommended: {rec['recommended']['repo']}")
        lines.append(f"  Quick serve: {rec['serve_command']}")
        lines.append(f"  Direct cmd:  {rec['raw_command']}")
        if rec.get("mix_hint"):
            lines.append(f"  Custom mix:  {rec['mix_hint']}")
    else:
        lines.append("Recommended: none of the published Qwen4-35B-A3B slots fit this memory budget.")
    return "\n".join(lines)


def next_command(final_dir: str, packaging: str) -> str:
    path = shlex.quote(final_dir)
    if packaging == "overlay":
        return f"Next: utq verify {path} --check-sha256 (keep the source checkpoint for loading)"
    try:
        profile = inspect_model_target(final_dir)
    except (CliUsageError, OSError, ValueError):
        return f"Next: utq verify {path} --check-sha256"
    if profile["is_2matrix_moe"] and not profile["is_dense_only"]:
        return "Use TensorFold for full two-matrix experts or a compatible source expert loader for --scope dense."
    return f"Next: utq serve {path}"
