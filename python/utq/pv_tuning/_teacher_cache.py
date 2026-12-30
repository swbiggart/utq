# SPDX-License-Identifier: Apache-2.0
"""Validated, size-bounded Stage-2 teacher top-K logit cache helpers."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
from collections.abc import Sequence
from typing import Any

from .._core.paths import validate_safe_rel_path
from .shard_write import PVGuardError, sha256_file
from .stage2_runtime import CachedTopKLogits

_MAX_TEACHER_LOGITS_CACHE_BYTES = 4 * (1 << 30)
_MAX_CACHE_FILE_OVERHEAD_BYTES = 64 * (1 << 20)
_LOCAL_IDENTITY_FILES: tuple[str, ...] = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "config.json",
    "adapter_config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "tekken.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "sentencepiece.bpe.model",
    "spiece.model",
)


def _estimate_logits_cache_bytes(batches: Sequence[Any], cache_k: int) -> int:
    total_toks = 0
    for b in batches:
        t_obj = b.get("input_ids") if isinstance(b, dict) else b
        if t_obj is not None and hasattr(t_obj, "numel"):
            total_toks += int(t_obj.numel())
    return total_toks * int(cache_k) * 6


def _hash_batch_tokens(batches: Sequence[Any]) -> str:
    h = hashlib.sha256()
    for bi, b in enumerate(batches):
        h.update(f"b:{bi}:".encode("utf-8"))
        items = sorted(b.items()) if isinstance(b, dict) else [("input_ids", b)]
        for k, v in items:
            if v is not None and hasattr(v, "detach") and hasattr(v, "cpu"):
                tc = v.detach().cpu().contiguous()
                h.update(f"{k}:{tuple(tc.shape)}:{tc.dtype}:".encode("utf-8"))
                h.update(tc.numpy().tobytes())
            else:
                h.update(f"{k}:{v!r}".encode("utf-8"))
    return h.hexdigest()


def _fingerprint_weight_file(fp: pathlib.Path, rel: str) -> str:
    size = int(fp.stat().st_size)
    return f"shard:{rel}:{size}:{sha256_file(fp)}"


def _discover_local_weight_shards(bp: pathlib.Path) -> tuple[list[tuple[str, pathlib.Path]], bool]:
    found: dict[str, pathlib.Path] = {}
    base_res = bp.resolve()
    complete = True
    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx_p = bp / idx_name
        if not idx_p.is_file():
            continue
        try:
            raw_idx = json.loads(idx_p.read_text(encoding="utf-8"))
        except Exception:
            return [], False
        wmap = raw_idx.get("weight_map") if isinstance(raw_idx, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            return [], False
        shard_names: set[str] = set()
        for k, v in wmap.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
                return [], False
            shard_names.add(v.strip())
        for sname in shard_names:
            cand = (bp / sname).resolve()
            try:
                rel = cand.relative_to(base_res).as_posix()
            except ValueError:
                return [], False
            if not cand.is_file():
                return [], False
            found[rel] = cand
    for pat in ("*.safetensors", "*.bin"):
        for sp in sorted(bp.glob(pat)):
            if sp.is_file():
                found[sp.name] = sp
    return sorted(found.items(), key=lambda kv: kv[0]), complete


def _discover_local_code_files(bp: pathlib.Path) -> tuple[list[tuple[str, pathlib.Path]], bool]:
    found: list[tuple[str, pathlib.Path]] = []
    for sp in sorted(bp.rglob("*.py")):
        rel_p = sp.relative_to(bp)
        if "__pycache__" in rel_p.parts:
            continue
        rel = rel_p.as_posix()
        errs: list[str] = []
        safe = validate_safe_rel_path(bp, rel, "teacher_logits_cache", errs)
        if errs or safe is None:
            return [], False
        if safe.is_dir():
            continue
        if not safe.is_file():
            return [], False
        found.append((rel, safe))
    return found, True


def _without_runtime_paths(fields: dict[str, Any]) -> dict[str, Any]:
    # Transformers also serializes location hints in nested text/vision configs.
    fields.pop("_name_or_path", None)
    fields.pop("name_or_path", None)
    return fields


def _teacher_model_identity(teacher_model: Any, *, is_local_dir: bool) -> tuple[list[str], bool]:
    parts: list[str] = []
    cfg = getattr(teacher_model, "config", None)
    commit_hash = getattr(teacher_model, "_commit_hash", None) or getattr(cfg, "_commit_hash", None)
    has_commit = isinstance(commit_hash, str) and bool(commit_hash.strip())
    if has_commit:
        parts.append(f"commit:{commit_hash.strip()}")
    name_or_path = getattr(teacher_model, "name_or_path", None) or getattr(cfg, "_name_or_path", None)
    if not is_local_dir and isinstance(name_or_path, str) and name_or_path.strip():
        parts.append(f"name:{name_or_path.strip()}")
    if cfg is not None and callable(to_json := getattr(cfg, "to_json_string", None)):
        try:
            serialized = str(to_json(use_diff=False))
        except TypeError:
            serialized = str(to_json())
        if is_local_dir:
            config = json.loads(serialized, object_hook=_without_runtime_paths)
            serialized = json.dumps(config, sort_keys=True, separators=(",", ":"))
        parts.append(f"cfg:{hashlib.sha256(serialized.encode('utf-8')).hexdigest()}")
    return parts, (is_local_dir or has_commit)


def _teacher_logits_cache_key(
    base_model: str | pathlib.Path,
    corp_sha: str,
    n_docs: int,
    cal_len: int,
    seed: int,
    top_k: int,
    n_layers: int,
    *,
    batches: Sequence[Any] | None = None,
    teacher_model: Any | None = None,
) -> str | None:
    bp = pathlib.Path(base_model).expanduser()
    is_local_dir = bp.is_dir()
    parts = ["v5"]
    if is_local_dir:
        for name in _LOCAL_IDENTITY_FILES:
            errs: list[str] = []
            safe = validate_safe_rel_path(bp, name, "teacher_logits_cache", errs)
            if errs or safe is None:
                return None
            if safe.is_file():
                parts.append(f"{name}:{sha256_file(safe)}")
        code_files, code_ok = _discover_local_code_files(bp)
        if not code_ok:
            return None
        for rel, fp in code_files:
            parts.append(f"py:{rel}:{sha256_file(fp)}")
        shards, shards_ok = _discover_local_weight_shards(bp)
        if not shards_ok or not shards:
            return None
        for rel, sp in shards:
            parts.append(_fingerprint_weight_file(sp, rel))
    else:
        parts.append(str(base_model))
    immutable = is_local_dir
    if teacher_model is not None:
        m_parts, m_immutable = _teacher_model_identity(teacher_model, is_local_dir=is_local_dir)
        parts.extend(m_parts)
        immutable = immutable or m_immutable
    if not immutable:
        return None
    if batches is not None:
        parts.append(f"batches:{_hash_batch_tokens(batches)}")
    parts.extend([str(corp_sha), str(n_docs), str(cal_len), str(seed), str(top_k), str(n_layers)])
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _validate_cached_entry(
    entry: Any,
    idx: int,
    *,
    expected_batch: Any | None,
    expected_top_k: int | None,
    expected_vocab_size: int | None,
    torch_mod: Any,
) -> tuple[CachedTopKLogits, int] | None:
    if not isinstance(entry, (tuple, list)) or len(entry) != 4:
        return None
    tv, ti, vs, tk = entry
    if (
        not torch_mod.is_tensor(tv)
        or not torch_mod.is_tensor(ti)
        or tv.dtype != torch_mod.float16
        or ti.dtype != torch_mod.int32
        or tv.ndim != 3
        or ti.ndim != 3
        or tuple(tv.shape) != tuple(ti.shape)
        or isinstance(vs, bool)
        or not isinstance(vs, int)
        or isinstance(tk, bool)
        or not isinstance(tk, int)
        or tk < 1
        or vs < tk
        or int(tv.shape[-1]) != tk
    ):
        return None
    if expected_vocab_size is not None and vs != int(expected_vocab_size):
        return None
    if expected_top_k is not None and tk != min(int(expected_top_k), vs):
        return None
    if expected_batch is not None:
        b_ids = expected_batch.get("input_ids") if isinstance(expected_batch, dict) else expected_batch
        if b_ids is not None and hasattr(b_ids, "shape") and len(b_ids.shape) >= 2:
            if tuple(tv.shape[:2]) != tuple(int(d) for d in b_ids.shape[:2]):
                return None
    try:
        item = CachedTopKLogits(tv, ti, int(vs), int(tk))
    except (TypeError, ValueError):
        return None
    nbytes = int(tv.numel()) * int(tv.element_size()) + int(ti.numel()) * int(ti.element_size())
    del idx
    return item, nbytes


def _load_cached_teacher_topk(
    cache_path: pathlib.Path,
    cache_key: str,
    expected_len: int,
    *,
    overwrite: bool = False,
    max_bytes: int | None = None,
    expected_batches: Sequence[Any] | None = None,
    expected_top_k: int | None = None,
    expected_vocab_size: int | None = None,
) -> list[CachedTopKLogits] | None:
    if not cache_path.is_file():
        return None
    cap = _MAX_TEACHER_LOGITS_CACHE_BYTES if max_bytes is None else int(max_bytes)
    fsize = cache_path.stat().st_size
    if fsize > cap + _MAX_CACHE_FILE_OVERHEAD_BYTES:
        raise ValueError(
            f"Teacher logits cache file {cache_path} ({fsize / (1 << 30):.2f} GiB) exceeds "
            f"{cap / (1 << 30):.2f} GiB cap."
        )
    import torch

    try:
        payload = torch.load(str(cache_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        if overwrite:
            return None
        raise PVGuardError(
            f"Teacher logits cache mismatch or unreadable file at {cache_path} ({type(exc).__name__}: {exc}); "
            "pass --overwrite or pick a new --teacher-logits-cache path."
        ) from exc
    ok = (
        isinstance(payload, dict)
        and payload.get("cache_key") == cache_key
        and isinstance(payload.get("items"), list)
        and len(payload["items"]) == expected_len
    )
    loaded: list[CachedTopKLogits] = []
    tot_bytes = 0
    if ok:
        for i, entry in enumerate(payload["items"]):
            exp_b = expected_batches[i] if (expected_batches is not None and i < len(expected_batches)) else None
            val = _validate_cached_entry(
                entry, i, expected_batch=exp_b, expected_top_k=expected_top_k,
                expected_vocab_size=expected_vocab_size, torch_mod=torch,
            )
            if val is None:
                ok = False
                break
            item, nb = val
            tot_bytes += nb
            if tot_bytes > cap:
                raise ValueError(
                    f"Loaded teacher logits cache ({tot_bytes} bytes) exceeds {cap} byte cap at {cache_path}."
                )
            loaded.append(item)
    if not ok:
        if overwrite:
            return None
        raise PVGuardError(
            f"Teacher logits cache mismatch at {cache_path} (key, length, or tensor schema differs from current "
            "model/corpus/config); pass --overwrite or pick a new --teacher-logits-cache path."
        )
    return loaded


def _save_cached_teacher_topk(cache_path: pathlib.Path, cache_key: str, items: list[CachedTopKLogits]) -> None:
    import torch

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    payload = {
        "cache_key": cache_key,
        "items": [(c.top_vals_fp16.cpu(), c.top_idx_int32.cpu(), int(c.vocab_size), int(c.top_k)) for c in items],
    }
    try:
        torch.save(payload, str(tmp_p))
        os.replace(tmp_p, cache_path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


__all__ = [
    "_MAX_TEACHER_LOGITS_CACHE_BYTES",
    "_estimate_logits_cache_bytes",
    "_load_cached_teacher_topk",
    "_save_cached_teacher_topk",
    "_teacher_logits_cache_key",
]
