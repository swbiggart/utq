# SPDX-License-Identifier: Apache-2.0
"""Full-vocabulary validation records, host memory admission and KL scoring."""
from __future__ import annotations

import gc
import gzip
import json
import math
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path

from .._core.geometry import GIB
from .._core.paths import assert_safe_output_dir, require_safe_rel_path, write_json_atomic
from ..pack import canonical_json_sha256
from ._helpers import _sha256_file

Document = tuple[str, str, list[int]]

# Cached candidates can reach different lazy wrappers during model construction.
# Keep the guard local to loading so workers still run inference in parallel.
_LOAD_LOCK = threading.Lock()


def available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1 << 20)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def memory_plan(available: float, workers: int, cache_bytes: int, per_worker_gib: float = 54) -> tuple[int, bool]:
    """Leave 40 GiB for the system and allow at least 50 GiB for a preloaded cache."""
    spare = available - 40
    count = max(1, min(workers, int(spare // per_worker_gib)))
    return count, spare >= count * per_worker_gib + max(50, 1.1 * cache_bytes / GIB)


def documents(base: Path, corpus: Path, limit: int) -> list[Document]:
    from transformers import AutoTokenizer

    from ..calibrate._chat import render_chat_messages

    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=False, local_files_only=True)
    records = []
    seen = set()
    warned = [False]
    opener = gzip.open if corpus.suffix == ".gz" else open
    with opener(corpus, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at validation line {number}")
            key = str(row.get("id", number))
            if key in seen:
                raise ValueError(f"Duplicate validation document ID at line {number}")
            seen.add(key)
            if row.get("messages"):
                if not isinstance(row["messages"], list):
                    raise ValueError(f"Expected a list of messages at validation line {number}")
                text = render_chat_messages(
                    row["messages"], tok, warned=warned, tools=row.get("tools"), strict=False,
                )
            else:
                text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Expected non-empty text or messages at validation line {number}")
            ids = tok.encode(text, add_special_tokens=False)[:limit]
            if len(ids) >= 2:
                records.append((key, str(row.get("domain", "general")), ids))
    if not records:
        raise ValueError("No validation documents with at least two tokens")
    return records


def teacher_signature(base: Path, corpus: Path, docs: list[Document], limit: int) -> str:
    """Use file contents and token IDs, never absolute mount paths."""
    index = base / "model.safetensors.index.json"
    return canonical_json_sha256({
        "format": "full_vocab_fp16.v1", "config": _sha256_file(base / "config.json"),
        "index": _sha256_file(index) if index.is_file() else None,
        "weights": {p.name: _sha256_file(p) for p in sorted(base.glob("*.safetensors"))},
        "corpus": _sha256_file(corpus), "tokens": docs, "tokens_per_doc": limit,
    })


def check_nll(nll: float) -> None:
    if not math.isfinite(nll) or not 0.2 <= nll <= 4.0:
        raise ValueError(f"Teacher NLL {nll} outside [0.2, 4.0]")


def _generate(base: Path, docs: list[Document], dest: Path, gpus: tuple[int, ...]) -> float:
    import torch
    from torch.nn import functional as F

    from ..calibrate.data import _load_hf_model

    _, model = _load_hf_model(base, device_id=gpus[0], gpus=list(gpus) if len(gpus) > 1 else None,
                              trust_remote_code=False)
    model.eval()
    device = model.get_input_embeddings().weight.device
    total = 0.0
    tokens = 0
    with torch.inference_mode():
        for j, (_, _, ids) in enumerate(docs):
            inputs = torch.tensor([ids], device=device)
            logits = model(inputs, use_cache=False).logits[0, :-1]
            lp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
            total += F.nll_loss(lp, inputs[0, 1:].to(lp.device), reduction="sum").item()
            tokens += len(ids) - 1
            torch.save(lp.to(device="cpu", dtype=torch.float16), dest / f"{j}.pt")
            del logits, lp
    return total / tokens


def prepare_teacher(base: Path, corpus: Path, cache: Path, docs: list[Document], limit: int,
                    gpus: tuple[int, ...]) -> tuple[list[Path], dict]:
    sig = teacher_signature(base, corpus, docs, limit)
    assert_safe_output_dir(cache, "teacher cache")
    folder = require_safe_rel_path(cache, sig, "teacher cache")
    if not folder.exists():
        import torch

        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path = Path(tmp)
            nll = _generate(base, docs, path, gpus)
            gc.collect()
            torch.cuda.empty_cache()
            check_nll(nll)
            write_json_atomic(path / "ready.json", dict(signature=sig, docs=len(docs), teacher_mean_nll=nll))
            try:
                path.rename(folder)
            except OSError:
                if not folder.exists():
                    raise
    meta = json.loads(require_safe_rel_path(folder, "ready.json", "teacher marker").read_text())
    if meta["signature"] != sig or meta["docs"] != len(docs):
        raise ValueError("Invalid teacher cache marker")
    check_nll(meta["teacher_mean_nll"])
    paths = [require_safe_rel_path(folder, f"{j}.pt", "teacher record") for j in range(len(docs))]
    if not all(p.is_file() for p in paths):
        raise ValueError("Incomplete teacher cache")
    return paths, meta


def read_records(paths: list[Path]):
    import torch

    for path in paths:
        yield torch.load(path, map_location="cpu", weights_only=True)


def full_vocab_kl(cached, logits) -> float:
    """Renormalize FP16 records and bound temporary allocations along the token axis."""
    import torch
    from torch.nn import functional as F

    if cached.shape != logits.shape or cached.dtype != torch.float16 or logits.ndim != 2 or not len(logits):
        raise ValueError("Teacher and candidate logits are incompatible")
    total = 0.0
    for start in range(0, len(logits), 128):
        chunk = slice(start, start + 128)
        p = F.log_softmax(cached[chunk].to(logits.device, dtype=torch.float32), dim=-1)
        q = F.log_softmax(logits[chunk], dim=-1, dtype=torch.float32)
        total += (p.exp() * (p - q)).sum().item()
    return total / len(logits)


def _release_runtime(cuda, gpu, runtime):
    close = getattr(runtime, "close", None) or getattr(runtime, "release", None)
    if callable(close):
        with cuda.device(gpu):
            close()


def _empty_cache(cuda, gpu):
    with cuda.device(gpu):
        cuda.empty_cache()


def score_checkpoint(root: Path, base: Path | None, gpu: int | tuple[int, ...], docs: list[Document], records) -> dict:
    import torch

    from ._tune_search import summarize

    gpus = (gpu,) if isinstance(gpu, int) else gpu
    device = f"cuda:{gpus[0]}"
    options = {"gpus": gpus} if len(gpus) > 1 else {}
    scores = {}
    with torch.cuda.device(gpus[0]), torch.inference_mode(), ExitStack() as cleanup:
        for g in reversed(gpus):
            cleanup.callback(_empty_cache, torch.cuda, g)
        cleanup.callback(gc.collect)
        with _LOAD_LOCK:
            from ..hf import load

            model = load(root, base_dir=base, device=device, dtype=torch.bfloat16, return_tokenizer=False, **options)
        logits = None
        try:
            for g in getattr(model, "_utq_cuda_runtimes", {}):
                cleanup.callback(_release_runtime, torch.cuda, g, model._utq_cuda_runtimes[g])
            model.eval()
            if len(gpus) > 1:
                device = getattr(getattr(model.get_input_embeddings(), "weight", None), "device", device)
            for (key, _, ids), cached in zip(docs, records):
                logits = model(torch.tensor([ids], device=device), use_cache=False).logits[0, :-1]
                scores[key] = full_vocab_kl(cached, logits)
                del cached
                logits = None
        finally:
            del model, logits
    return summarize(scores, {key: domain for key, domain, _ in docs})
