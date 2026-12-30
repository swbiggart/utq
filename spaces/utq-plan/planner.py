# SPDX-License-Identifier: Apache-2.0
"""CPU-only UTQ planning from reference geometries, Hub metadata or JSON headers."""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import re
import shlex
import struct
import tempfile
import time
import zlib
from collections import OrderedDict
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import Lock

from utq._core.discovery import discover_targets
from utq._core.paths import unique_object
from utq.allocate.vram_budget import DEFAULT_GPU_MEMORY_UTILIZATION, DEFAULT_MAX_MODEL_LEN, VALID_KV_CACHE_DTYPES
from utq.cli._plan_profiles import plan_checkpoint
from utq.cli._toml import dumps_toml
from utq.cli.plan_render import render_plan
from utq.cli.plan_replay import contains_private_text, plan_inputs
from utq.index.range_io import _extract_strong_etag, _open_with_safe_redirects
from utq.pack import DTYPE_ITEMSIZE
from utq.pack.index_schemas import validate_safe_shard_filename

MAX_BYTES = 8 << 20
MAX_PROJECTION_ITEMS = 256
MAX_PROJECTION_TARGETS = 4
PLAN_TIMEOUT_S = 20.0
CACHE_SECONDS = 300
FAILURE_SECONDS = 60
_HUB_CACHE = OrderedDict()
_HUB_LOCK = Lock()
PROFILES = ("default", "quality", "balanced", "speed")
SCOPES = ("auto", "experts", "dense", "all")
GRANULARITIES = ("auto", "layer", "projection")
BUDGETS = ("target_bpw", "target_gib", "device_memory_gib", "targets")
# Layers, hidden width, MLP width, KV heads, vocabulary, routed experts, active experts.
PRESETS = {
    "Dense 8B": (32, 4096, 14336, 8, 128256, 0, 0),
    "Dense 70B": (80, 8192, 28672, 8, 128256, 0, 0),
    "Sparse 35B": (40, 2048, 512, 4, 151936, 256, 8),
    "Sparse 106B": (48, 4096, 1408, 8, 131072, 128, 8),
}
_SHARD = "model.safetensors"
_ID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
_SIZES = {**DTYPE_ITEMSIZE, "F8_E4M3FN": 1}


def _preset(name):
    if name not in PRESETS:
        raise ValueError("Select a reference preset.")
    layers, h, width, kv, vocab, experts, active = PRESETS[name]
    cfg = dict(num_hidden_layers=layers, hidden_size=h, intermediate_size=width, num_attention_heads=h // 128,
               head_dim=128, num_key_value_heads=kv, vocab_size=vocab, dtype="bfloat16", tie_word_embeddings=False)
    names = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"]
    if experts:
        cfg.update(num_experts=experts, num_experts_per_tok=active, moe_intermediate_size=width)
    for i in range(layers):
        prefix = f"model.layers.{i}."
        names.extend(prefix + leaf + ".weight" for leaf in ("input_layernorm", "post_attention_layernorm"))
        names.extend(f"{prefix}self_attn.{leaf}_proj.weight" for leaf in "qkvo")
        if experts:
            leaves = ("gate.weight", "experts.gate_up_proj", "experts.down_proj")
            names.extend(prefix + "mlp." + leaf for leaf in leaves)
        else:
            names.extend(f"{prefix}mlp.{leaf}_proj.weight" for leaf in ("gate", "up", "down"))
    return cfg, dict.fromkeys(names, _SHARD)


def _infer(cfg, owners):
    """Infer only conventional unquantized matrices with known dimensions."""
    cfg = {**cfg, **cfg.get("text_config", {})}
    dtype = cfg.get("dtype") or cfg.get("torch_dtype") or "bfloat16"
    dt = {"bfloat16": "BF16", "float16": "F16", "float32": "F32"}.get(str(dtype), dtype)
    if cfg.get("quantization_config") or dt not in ("BF16", "F16", "F32"):
        raise ValueError("Supply explicit headers for this source precision.")
    h = cfg.get("hidden_size")
    heads = cfg.get("num_attention_heads")
    dim = cfg.get("head_dim") or (h // heads if h and heads and h % heads == 0 else None)
    kv = cfg.get("num_key_value_heads", heads)
    e = cfg.get("num_experts") or cfg.get("n_routed_experts") or cfg.get("num_local_experts")
    width = cfg.get("moe_intermediate_size")
    vocab = cfg.get("vocab_size")
    shapes = {"model.embed_tokens.weight": [vocab, h], "lm_head.weight": [vocab, h], "model.norm.weight": [h],
              "input_layernorm.weight": [h], "post_attention_layernorm.weight": [h], "mlp.gate.weight": [e, h]}
    if dim and heads and kv:
        for leaf, n in zip("qkv", (heads, kv, kv)):
            shapes[f"self_attn.{leaf}_proj.weight"] = [dim * n, h]
        shapes["self_attn.o_proj.weight"] = [h, dim * heads]
    if width and e:
        shapes["mlp.experts.gate_up_proj"] = [e, 2 * width, h]
        shapes["mlp.experts.down_proj"] = [e, h, width]
    for parent, size in (("mlp", cfg.get("intermediate_size")), ("mlp.experts", width)):
        for leaf in ("gate", "up", "down"):
            shapes[f"{parent}.{leaf}_proj.weight"] = [h, size] if leaf == "down" else [size, h]
    tensors = {}
    for key in owners:
        leaf = re.sub(r"^model\.layers\.\d+\.", "", key)
        leaf = re.sub(r"^mlp\.experts\.\d+\.", "mlp.experts.", leaf)
        shape = shapes.get(leaf)
        if not shape or not all(shape):
            raise ValueError(f"Cannot infer {key}. Supply the safetensors headers.")
        tensors[key] = {"dtype": dt, "shape": shape}
    return tensors


def _object(raw, label):
    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return number

    try:
        obj = json.loads(raw, object_pairs_hook=unique_object, parse_constant=finite, parse_float=finite)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ValueError(f"Invalid {label}. Use valid JSON with unique keys and finite numbers.") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object for {label}.")
    return obj


def _validate_config(cfg):
    if not isinstance(cfg.get("text_config", {}), dict):
        raise ValueError("Expected a text_config object.")
    for section in (cfg, cfg.get("text_config", {})):
        for key in ("num_hidden_layers", "num_layers", "n_layer", "hidden_size", "vocab_size", "intermediate_size",
                    "num_attention_heads", "num_key_value_heads", "head_dim", "num_experts", "n_routed_experts",
                    "num_local_experts", "num_experts_per_tok", "moe_intermediate_size"):
            limit = 512 if key in ("num_hidden_layers", "num_layers", "n_layer") else 1 << 24
            if key in section and (type(section[key]) is not int or not 0 < section[key] <= limit):
                raise ValueError(f"Invalid {key} in config.json.")


def _index(index):
    owners = index.get("weight_map")
    if not isinstance(owners, dict) or not owners:
        raise ValueError("Expected a nonempty weight_map in the index.")
    for key, shard in owners.items():
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,511}", key) or ".." in key or key == "__metadata__":
            raise ValueError("Invalid tensor name in the index.")
        validate_safe_shard_filename(shard)
    layer_ids = {m[1] for key in owners if (m := re.search(r"(?:^|\.)(?:layers|h)\.(\d+)\.", key))}
    if len(layer_ids) > 512:
        raise ValueError("The Space supports up to 512 layers.")
    if len(set(owners.values())) > 512:
        raise ValueError("The Space supports up to 512 shards.")
    return owners


def _flatten(owners, headers):
    shards = set(owners.values())
    if len(shards) == 1 and set(headers) - {"__metadata__"} == owners.keys():
        headers = {next(iter(shards)): headers}
    if headers.keys() != shards:
        raise ValueError("Supply headers for exactly the shards in the index.")
    tensors = {}
    for shard, header in headers.items():
        if not isinstance(header, dict):
            raise ValueError("Expected a JSON object for each shard header.")
        spans = []
        for key, info in header.items():
            if key == "__metadata__":
                continue
            if owners.get(key) != shard or not isinstance(info, dict):
                raise ValueError("Tensor metadata or shard ownership disagrees with the index.")
            tensors[key] = info
            if "data_offsets" in info:
                offsets = info["data_offsets"]
                if (not isinstance(offsets, list) or len(offsets) != 2
                        or any(type(x) is not int or x < 0 for x in offsets)):
                    raise ValueError("Invalid tensor data_offsets.")
                spans.append(offsets)
        spans.sort()
        if any(b[0] < a[1] for a, b in zip(spans, spans[1:])):
            raise ValueError("Overlapping tensor data_offsets.")
    if tensors.keys() != owners.keys():
        raise ValueError("Tensor headers do not cover the index.")
    return tensors


def _write_checkpoint(root, cfg, tensors):
    # Only constant filenames are ever opened. Repack logical offsets into one header.
    header, offset = {}, 0
    for key, info in tensors.items():
        shape, dtype = info.get("shape"), info.get("dtype")
        if not isinstance(dtype, str) or dtype not in _SIZES:
            raise ValueError(f"Invalid dtype for {key}.")
        if (not isinstance(shape, list) or not 1 <= len(shape) <= 8
                or any(type(d) is not int or not 0 < d <= 1 << 24 for d in shape)):
            raise ValueError(f"Invalid shape for {key}.")
        size = math.prod(shape) * _SIZES[dtype]
        if offset + size > 1 << 50:
            raise ValueError("Tensor dimensions exceed the supported checkpoint size.")
        if "data_offsets" in info:
            start, end = info["data_offsets"]
            if end - start != size or end > 1 << 50:
                raise ValueError(f"Tensor data_offsets disagree with shape or dtype for {key}.")
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
        offset += size
    index = {"metadata": {"total_size": offset}, "weight_map": dict.fromkeys(header, _SHARD)}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    for filename, data in (("config.json", json.dumps(cfg).encode()),
                           ("model.safetensors.index.json", json.dumps(index).encode()),
                           (_SHARD, struct.pack("<Q", len(raw)) + raw)):
        with (root / filename).open("xb") as stream:
            stream.write(data)


def _pasted(config_json, index_json, headers_json):
    parts = (config_json, index_json, headers_json)
    if any(not isinstance(part, (str, bytes)) for part in parts):
        raise ValueError("Provide JSON text or uploaded bytes only.")
    remaining = MAX_BYTES
    for part in parts:
        if len(part) > remaining:
            raise ValueError("Combined JSON input exceeds 8 MiB.")
        remaining -= len(part.encode() if isinstance(part, str) else part)
    if remaining < 0:
        raise ValueError("Combined JSON input exceeds 8 MiB.")
    cfg = _object(config_json, "config.json")
    _validate_config(cfg)
    owners = _index(_object(index_json, "model.safetensors.index.json"))
    if not headers_json:
        return cfg, _infer(cfg, owners), "Inferred shapes and precision from config and index. Verify with headers."
    return cfg, _flatten(owners, _object(headers_json, "headers")), ""


def validate_hub(repo_id, revision):
    if not isinstance(repo_id, str) or not isinstance(revision, str):
        raise ValueError("Expected a Hub ID and revision.")
    repo_id, revision = repo_id.strip(), revision.strip()
    for part in (repo_id, revision):
        if len(part) > 193 or ".." in part or contains_private_text(part) or re.search(
            r"(?:^|/)(?:hf_|gh[pousr]_|github_pat_|sk-(?:proj|ant|live|test)-)", part, re.I
        ):
            raise ValueError("Enter a public Hub ID and optional revision without credentials or paths.")
    if not re.fullmatch(f"{_ID}/{_ID}", repo_id) or any(
        p.endswith((".", "-", ".git")) or "--" in p for p in repo_id.split("/")
    ) or repo_id.lower().endswith((".json", ".safetensors")):
        raise ValueError("Expected a public Hub repository ID in owner/repo form.")
    if revision and (not re.fullmatch(_ID, revision) or revision.endswith(".")):
        raise ValueError("Use a simple branch, tag or commit as the revision.")
    if os.path.lexists(repo_id.split("/")[0]):
        raise ValueError("Repository ID conflicts with a local path.")
    return repo_id, revision


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("Planning timed out. Run utq plan locally.")
    return remaining


def _http_timeout(deadline):
    return max(0.1, min(_remaining(deadline), 5.0))


def _read_hub(url, start, size, deadline, *, metadata=False):
    # Use the redirect guard directly, without the bulk reader's retries and backoff.
    end = start + size - 1
    response, resolved, _ = _open_with_safe_redirects(
        url, byte_range=(start, end), auth_token=None, auth_origin=None, timeout=_http_timeout(deadline)
    )
    try:
        validator = None
        if response.status == 206:
            match = re.fullmatch(rf"bytes {start}-{end}/([0-9]+)", response.headers.get("Content-Range", ""), re.I)
            if not match or int(match[1]) <= end or (metadata and int(match[1]) != size):
                raise ValueError("Unexpected Hub range.")
            validator = int(match[1]), _extract_strong_etag(response.headers) or resolved
        elif not metadata or response.status != 200:
            raise ValueError("Expected a partial shard response.")
        raw = response.read(size + 1)
        _remaining(deadline)
        if len(raw) != size:
            raise ValueError("Unexpected Hub response length.")
        return raw, resolved, validator
    finally:
        response.close()


def _fetch_hub(repo_id, revision, deadline):
    from huggingface_hub import HfApi, hf_hub_url

    meta = HfApi(token=False).model_info(repo_id, revision=revision or None, files_metadata=True,
                                         timeout=_http_timeout(deadline))
    if not re.fullmatch("[0-9a-f]{40}", meta.sha):
        raise ValueError("Invalid Hub revision.")
    sizes = {item.rfilename: item.size for item in meta.siblings}
    index_name = "model.safetensors.index.json"
    limits = {"config.json": MAX_BYTES}
    if index_name in sizes or _SHARD not in sizes:
        limits[index_name] = 4 * MAX_BYTES
    # Check every required file before downloading even the config.
    for name, limit in limits.items():
        size = sizes.get(name)
        if type(size) is not int or not 0 < size <= limit:
            raise ValueError(f"Missing, unknown or oversized {name}.")
    documents = {}
    for name in limits:
        url = hf_hub_url(repo_id, name, revision=meta.sha)
        raw, _, _ = _read_hub(url, 0, sizes[name], deadline, metadata=True)
        documents[name] = _object(raw, name)
    cfg = documents["config.json"]
    _validate_config(cfg)
    owners = _index(documents[index_name]) if index_name in documents else None
    headers = {}
    remaining = 64 << 20
    for shard in sorted(set(owners.values()) if owners else {_SHARD}):
        if remaining < 8:
            raise ValueError("Oversized shard headers.")
        url = hf_hub_url(repo_id, shard, revision=meta.sha)
        prefix, resolved, validator = _read_hub(url, 0, 8, deadline)
        length, = struct.unpack("<Q", prefix)
        if not 0 < length <= remaining - 8:
            raise ValueError("Invalid shard header length.")
        raw, _, current = _read_hub(resolved, 8, length, deadline)
        if current != validator:
            raise ValueError("Shard changed during header read.")
        headers[shard] = _object(raw, "shard header")
        remaining -= length + 8
    if not owners:
        owners = _index({"weight_map": {k: _SHARD for k in headers[_SHARD] if k != "__metadata__"}})
    identity = dict(source_repo_id=repo_id, source_revision=meta.sha, model_dir_name=repo_id.split("/")[1])
    payload = zlib.compress(json.dumps([cfg, _flatten(owners, headers), identity]).encode(), level=1)
    if len(payload) > MAX_BYTES:
        raise ValueError("Oversized metadata.")
    return payload


def _hub_worker(repo_id, revision, deadline, output):
    try:
        payload = _fetch_hub(repo_id, revision, deadline)
    except Exception:
        payload = b""  # Never surface remote errors or credentials.
    output.write_bytes(payload)


def _hub_metadata(repo_id, revision, deadline):
    """Cache compressed metadata or a short-lived failure without retaining exceptions."""
    key = repo_id, revision
    with _HUB_LOCK:
        entry = _HUB_CACHE.get(key)
        if entry and time.monotonic() < entry[0]:
            _HUB_CACHE.move_to_end(key)
            return entry[1]
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "metadata"
        _run_process(_hub_worker, (repo_id, revision, deadline), output, deadline)
        payload = output.read_bytes() or None
        _remaining(deadline)
    with _HUB_LOCK:
        ttl = CACHE_SECONDS if payload else FAILURE_SECONDS
        _HUB_CACHE[key] = time.monotonic() + ttl, payload
        _HUB_CACHE.move_to_end(key)
        if len(_HUB_CACHE) > 64:
            _HUB_CACHE.popitem(last=False)
    return payload


def _number(value, label, *, integer=False):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"Enter a number for {label}.") from None
    if isinstance(value, bool) or not math.isfinite(number) or not 0 <= number <= 2**32:
        raise ValueError(f"Invalid {label}. Enter a finite nonnegative number.")
    if integer and not number.is_integer():
        raise ValueError(f"Enter an integer for {label}.")
    return int(number) if integer else number


def _summary(plan, warning):
    breakdown = plan["active_bytes_breakdown"]
    lines = ["```text", render_plan(plan, color=False, width=96), "```", "",
             f"**KV reserve** {plan['kv_reserve_gib']:,} GiB · "
             f"**Active bytes/token** {plan['active_bytes_per_token']:,} (estimated)", ""]
    if warning:
        lines += [f"> {warning}", ""]
    lines += ["| Active weights | Bytes/token |", "|---|---:|"]
    for key in ("dense_quant", "dense_bf16", "dense_other", "shared_expert", "routed_moe_active",
                "aux_int8", "embed_lookup", "lm_head"):
        lines.append(f"| {key.replace('_', ' ')} | {breakdown[key + '_bytes']:,} |")
    lines += ["", "| Layer | Projection | bpw | Bytes |", "|---:|---|---:|---:|"]
    rows = 0
    for layer, row in plan["layers"].items():
        for key, item in row.get("projections", {"all": row}).items():
            if rows >= 64:
                return "\n".join(lines + ["", "Showing the first 64 rows. See JSON or TOML for all allocations."])
            rows += 1
            lines.append(f"| {layer} | `{key}` | {item['bpw']} | {item['bytes']:,} |")
    return "\n".join(lines)


def _export(plan, warning, label, multi, compressed):
    source = plan.get("source_repo_id", "./" + plan["model_dir_name"])
    suffix = f"-{label}" if multi else ""
    argv = ["utq", "convert", source, "--scope", plan["scope"], "--plan", f"plan{suffix}.toml",
            "--output", f"./converted{suffix}"]
    if compressed:
        argv.extend(["--hessian-dir", "./hessians"])
        warning = (warning + " Supply matching calibration Hessians for compressed weights.").strip()
    if multi:
        argv.extend(["--shard-pool", "./shard-pool"])
    return {"summary": _summary(plan, warning), "command": " ".join(map(shlex.quote, argv)),
            "json": json.dumps(plan, indent=2, allow_nan=False), "toml": dumps_toml(plan)}


def plan(*, source="preset", preset="Dense 8B", repo_id="", revision="", config_json="", index_json="",
         headers_json="", target_bpw=None, target_gib=None, device_memory_gib=None, targets=None, targets_mode="gib",
         max_model_len=DEFAULT_MAX_MODEL_LEN, tensor_parallel_size=1, kv_cache_dtype="fp8",
         gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION, reserve_gib=None, plan_profile="default",
         scope="auto", granularity="auto", kv_gib=0, fixed_overhead_gib=0, min_bpw=2, max_bpw=6,
         embed_bpw=None, lm_head_bpw=None, _timeout_s=PLAN_TIMEOUT_S):
    """Return one replayable export and, for comparisons, all individual exports."""
    deadline = time.monotonic() + _timeout_s
    if plan_profile not in PROFILES or scope not in SCOPES or granularity not in GRANULARITIES:
        raise ValueError("Invalid profile, scope or granularity.")
    profile = None if plan_profile == "default" else plan_profile
    options = dict(profile=profile, scope=scope, granularity=granularity, sensitivity="uniform",
                   sensitivity_combine="max",
                   pin_spec=None, offload_patterns=None, exclude_proj=None, min_bpw=_number(min_bpw, "minimum bpw"),
                   max_bpw=_number(max_bpw, "maximum bpw"), kv_gib=_number(kv_gib, "KV reserve"),
                   fixed_overhead_gib=_number(fixed_overhead_gib, "fixed overhead"))
    for key, value in (("embed_bpw", embed_bpw), ("lm_head_bpw", lm_head_bpw)):
        if value is not None:
            options[key] = _number(value, key)
    budgets = dict(target_bpw=target_bpw, target_gib=target_gib, device_memory_gib=device_memory_gib, targets=targets)
    selected = [key for key, value in budgets.items() if value is not None]
    if len(selected) != 1:
        raise ValueError("Select exactly one budget.")
    if targets is not None:
        if (not isinstance(targets, str) or len(targets) > 256 or targets.count(",") >= 8
                or targets_mode not in ("gib", "bpw")):
            raise ValueError("Enter up to eight comma-separated targets in GiB or bpw.")
        values = [_number(val, "target") for val in targets.split(",")]
        if not all(values):
            raise ValueError("Targets must be positive.")
        if granularity == "projection" and len(values) > MAX_PROJECTION_TARGETS:
            raise ValueError(f"Projection planning supports at most {MAX_PROJECTION_TARGETS} targets on hosted CPU.")
        options.update(targets=tuple(values), mode=f"target_{targets_mode}")
    else:
        key = selected[0]
        options[key] = _number(budgets[key], key)
    if device_memory_gib is not None:
        if kv_cache_dtype not in VALID_KV_CACHE_DTYPES:
            raise ValueError("Invalid KV cache dtype.")
        options.update(max_model_len=_number(max_model_len, "maximum length", integer=True),
                       tensor_parallel_size=_number(tensor_parallel_size, "parallel size", integer=True),
                       kv_cache_dtype=kv_cache_dtype,
                       gpu_memory_utilization=_number(gpu_memory_utilization, "utilization"),
                       reserve_gib=None if reserve_gib is None else _number(reserve_gib, "reserve"))
    if source == "preset":
        result = deepcopy(_preset_plan(preset, tuple(options.items()), _timeout_s))
        _remaining(deadline)
        return result
    identity = {}
    if source == "headers":
        cfg, tensors, warning = _pasted(config_json, index_json, headers_json)
    elif source == "hub":
        revision = "" if revision is None else revision
        repo_id, revision = validate_hub(repo_id, revision)
        cached = _hub_metadata(repo_id, revision, deadline)
        _remaining(deadline)
        if cached is None:
            raise ValueError(
                "Cannot read Hub headers. Check the ID, revision and network access. The repository may be missing, "
                "gated, oversized or lack supported safetensors. You can also paste JSON offline."
            )
        cfg, tensors, identity = json.loads(zlib.decompress(cached))
        warning = ""
    else:
        raise ValueError("Select a preset, Hub repository or JSON headers.")
    return _calculate(identity.get("model_dir_name", "source-checkpoint"), cfg, tensors, identity, warning,
                      options, deadline)


@lru_cache(maxsize=128)
def _preset_plan(preset, settings, timeout_s):
    deadline = time.monotonic() + timeout_s
    cfg, owners = _preset(preset)
    warning = "Reference geometry only. Use matching checkpoint headers before converting."
    return _calculate(preset, cfg, _infer(cfg, owners), {}, warning, dict(settings), deadline)


def _plan_worker(root, options, output):
    """Keep discovery and allocation inside the same killable deadline."""
    switched = False
    try:
        auto = options["granularity"] == "auto"
        profile = options["profile"]
        if auto:
            options["granularity"] = "projection" if profile else "layer"
        if options["granularity"] == "projection" and (not auto or profile in ("quality", "balanced")):
            _, _, headers, config, _ = plan_inputs(str(root))
            _, groups, _ = discover_targets(headers, scope=options["scope"], config=config)
            count = sum(map(len, groups.values()))
            if count > MAX_PROJECTION_ITEMS or len(options.get("targets", ())) > MAX_PROJECTION_TARGETS:
                if not auto:
                    raise ValueError(f"Projection planning supports at most {MAX_PROJECTION_ITEMS} projections "
                                     "on hosted CPU. Select layer granularity or run utq plan locally.")
                options["granularity"] = "layer"
                switched = True
        response = {"plan": plan_checkpoint(str(root), **options), "switched": switched}
    except (ValueError, RuntimeError) as exc:
        response = {"error": str(exc)}
    except Exception:
        response = {"error": "Cannot plan this checkpoint. Check the config, index and tensor shapes."}
    output.write_text(json.dumps(response), encoding="utf-8")


def _run_process(target, args, output, deadline):
    # The parent owns the output directory even if a socket read or allocation hangs.
    _remaining(deadline)
    worker = multiprocessing.get_context("spawn").Process(target=target, args=(*args, output))
    worker.start()
    try:
        worker.join(_remaining(deadline))
        _remaining(deadline)
        if worker.is_alive():
            raise ValueError("Planning timed out. Run utq plan locally.")
        if worker.exitcode or not output.is_file():
            raise ValueError("Planning worker failed. Check the checkpoint or run utq plan locally.")
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()


def _run_worker(root, options, deadline):
    output = root.parent / "result.json"
    _run_process(_plan_worker, (root, options), output, deadline)
    response = json.loads(output.read_bytes())
    if "error" in response:
        raise ValueError(response["error"])
    return response["plan"], response["switched"]


def _calculate(name, cfg, tensors, identity, warning, options, deadline):
    _remaining(deadline)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / name
        root.mkdir()
        _write_checkpoint(root, cfg, tensors)
        result, switched = _run_worker(root, options, deadline)
    if switched:
        warning = (warning + " Switched granularity to layer for hosted CPU responsiveness; "
                   "run utq plan locally for per-projection profiling.").strip()
    compressed = any(info["dtype"] in ("F8_E4M3", "F8_E4M3FN", "I8", "U8") and len(info["shape"]) in (2, 3)
                     and (key.endswith((".weight", ".weight_packed")) or ".experts." in key)
                     and not key.endswith(("_scale", "_scale_inv", ".scale")) for key, info in tensors.items())
    multi = "plans" in result
    exports = {}
    for label, item in result.get("plans", {"Plan": result}).items():
        item.update(identity)
        exports[label] = _export(item, warning, label, multi, compressed)
    response = dict(next(iter(exports.values())))
    if multi:
        response["exports"] = exports
        response["comparison"] = "```text\n" + render_plan(result, color=False, width=96) + "\n```"
    _remaining(deadline)
    return response
