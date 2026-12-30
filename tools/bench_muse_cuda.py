# SPDX-License-Identifier: Apache-2.0
"""Paired, single-request generation through UTQ's native HF loader on a local Muse-Glimmer checkpoint.

Run with the same UTQ Python package on PYTHONPATH and two separately compiled CUDA runtimes.
Both model instances stay on one CUDA device. Each replay consumes the previous greedy token.
The first generated token is timed with prefill. Decode counts only the remaining generated tokens.
Example invocation from a source checkout with the optional Hugging Face dependencies installed

    PYTHONPATH=python python tools/bench_muse_cuda.py CHECKPOINT STOCK.so CANDIDATE.so
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

PROMPTS = [
    "Write a comprehensive guide to building a small garden on an apartment balcony. "
    "Cover planning, planting, irrigation, pests and seasonal care, with practical examples.",
    "Explain how a database index works to a programmer who knows Python. "
    "Include a complete runnable example, a worked search trace and a discussion of insert costs.",
    "Describe the water cycle in a mountain watershed in detail. "
    "Follow a snowflake from the summit to the sea, including groundwater and seasonal changes.",
]


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, sort_keys=True), flush=True)


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class Decoder:
    def __init__(self, model_dir, library, label, capacity):
        from transformers import StaticCache
        from utq.hf import load
        from utq.hf.linear import UTQLinear

        self.label = label
        started = time.perf_counter()
        self.model, self.tok = load(
            model_dir,
            device="cuda:0",
            dtype=torch.bfloat16,
            runtime_lib=library,
            auto_build_cuda=False,
            local_files_only=True,
            capture_safe_embeddings=True,
        )
        # Move nonpersistent rotary buffers once, preserving their original dtype.
        model = self.model.to("cuda:0")
        rt = model._utq_cuda_runtime
        require(rt is not None and rt.has_roofline_dense_api and rt.vram_bytes > 0, "Native decode required")
        require(Path(rt.so_path).samefile(library), "Unexpected CUDA runtime")
        modules = [m for m in model.modules() if isinstance(m, UTQLinear)]
        tensors = model._utq_config["tensors"]
        require(len(modules) == len(tensors) > 0, "Missing native projections")
        require(all(m._runtime is rt and m.weight is None for m in modules), "Materialized projection")
        self.input_ids = []
        for prompt in PROMPTS:
            s = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                current_date="2026-12-26",
                reasoning_effort="low",
                tokenize=False,
                add_generation_prompt=True,
            )
            self.input_ids.append(self.tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda"))
        cfg = model.config.text_config
        require(
            model.config.model_type == "muse_glimmer" and capacity < cfg.sliding_window,
            "Use a Muse-Glimmer context within its sliding window",
        )
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.pos = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.token = torch.empty_like(self.pos)
        self.trace = torch.full((capacity,), -1, dtype=torch.long, device="cuda")
        self.cols = torch.arange(capacity, device="cuda")
        self.zero = torch.zeros((), device="cuda", dtype=torch.bfloat16)
        self.neg = torch.full_like(self.zero, -float("inf"))
        self.graph = None
        self.capacity = capacity
        torch.cuda.synchronize()
        emit(
            "loaded",
            label=label,
            gpu=torch.cuda.get_device_name(),
            library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            native_bytes=rt.vram_bytes,
            native_modules=len(modules),
            projection_types=sorted(set((v["bpw_x2"], v["codebook_id"]) for v in tensors.values())),
            model_type=model.config.model_type,
            attention=cfg._attn_implementation,
            seconds=time.perf_counter() - started,
            prompts=[{"tokens": x.numel(), "hash": digest(x)} for x in self.input_ids],
        )

    def forward(self, x, positions):
        # All positions are valid, with no padding or window rollover. Keep the causal
        # mask and positions on the GPU so each replay advances the attended prefix.
        mask = torch.where(self.cols <= positions.view(-1, 1), self.zero, self.neg)[None, None]
        return self.model(
            input_ids=x,
            position_ids=positions,
            cache=self.cache,
            use_cache=True,
            logits_to_keep=1,
            attention_mask={"full_attention": mask, "sliding_attention": mask},
        ).logits[:, -1, :]

    def start(self, x):
        self.cache.reset()
        self.trace.fill_(-1)
        self.pos.fill_(x.numel())
        first = self.forward(x, self.cols[: x.numel()].view(1, -1))
        self.token.copy_(first.argmax(-1, keepdim=True))
        self.trace[x.numel() - 1 : x.numel()].copy_(self.token.view(-1))
        return first

    def step(self):
        logits = self.forward(self.token, self.pos)
        self.token.copy_(logits.argmax(-1, keepdim=True))
        self.trace.index_copy_(0, self.pos.view(-1), self.token.view(-1))
        self.pos.add_(1)
        return logits

    def prepare(self):
        rt = self.model._utq_cuda_runtime
        x = self.input_ids[0]
        self.start(x)
        original = rt.dense_multi_decode_dev_bf16
        calls = 0

        def counted(*a, **kw):
            nonlocal calls
            calls += 1
            return original(*a, **kw)

        rt.dense_multi_decode_dev_bf16 = counted
        try:
            self.step()
        finally:
            del rt.dense_multi_decode_dev_bf16
        require(calls == len(self.model._utq_config["tensors"]), f"Unexpected one-token dispatch count {calls}")
        self.step()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.last = self.step()
        a = self.request(0, 16, graph=False)
        b = self.request(0, 16)
        require(a["trace"] == b["trace"] and a["last"] == b["last"], "Graph differs from eager decode")
        emit("warmup", label=self.label, calls=calls, graph_matches_eager=True, **b)

    def request(self, index, steps, graph=True):
        x = self.input_ids[index]
        n = x.numel()
        require(n + steps <= self.capacity, "Cache too short")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        first = self.start(x)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if graph:
            for _ in range(steps):
                self.graph.replay()
            last = self.last
        else:
            for _ in range(steps):
                last = self.step()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        tokens = self.trace[n - 1 : n + steps]
        require(tokens.numel() == steps + 1 and bool((tokens >= 0).all()), "Missing token")
        require(bool(torch.isfinite(first).all() & torch.isfinite(last).all()), "Nonfinite logits")
        require(
            all(int(layer.cumulative_length) == n + steps for layer in self.cache.layers), "Cache failed to advance"
        )
        eos = self.model.generation_config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos or [])
        require(not stops.intersection(tokens[:-1].tolist()), "Prompt reached EOS before fixed token budget")
        return dict(
            prompt=index,
            input_tokens=n,
            generated=steps + 1,
            trace=digest(tokens),
            first=digest(first),
            last=digest(last),
            prefill_ms=1000 * (t1 - t0),
            decode_s=t2 - t1,
            decode_tps=steps / (t2 - t1),
            total_tps=(steps + 1) / (t2 - t0),
        )


def run(args):
    import transformers

    emit(
        "settings",
        torch=torch.__version__,
        transformers=transformers.__version__,
        steps=args.steps,
        pairs=args.pairs,
        capacity=args.capacity,
        model=args.checkpoint.name,
    )
    models = [
        Decoder(args.checkpoint, lib, label, args.capacity)
        for lib, label in ((args.stock, "stock"), (args.candidate, "optimized"))
    ]
    require(all(torch.equal(a, b) for a, b in zip(models[0].input_ids, models[1].input_ids)), "Prompt mismatch")
    longest = max(x.numel() for x in models[0].input_ids)
    require(longest + max(16, args.steps) <= args.capacity, "Cache too short for prompts, warmup or decode")
    for m in models:
        m.prepare()
    results = [[], []]
    for i in range(args.pairs):
        for j in (i % 2, 1 - i % 2):
            m = models[j]
            row = m.request(i % len(PROMPTS), args.steps)
            results[j].append(row)
            emit("sample", pair=i, label=m.label, **row)
        a, b = results[0][-1], results[1][-1]
        require(all(a[key] == b[key] for key in ("trace", "first", "last")), f"Output mismatch in pair {i}")
    for key in ("decode_tps", "total_tps", "prefill_ms"):
        ratios = [b[key] / a[key] for a, b in zip(*results)]
        emit(
            "summary",
            metric=key,
            medians=[statistics.median(x[key] for x in r) for r in results],
            paired_ratio=statistics.median(ratios),
            ratios=ratios,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--steps", type=int, default=96, help="Decode steps after the first token")
    parser.add_argument("--pairs", type=int, default=6, help="Paired requests, alternating execution order")
    parser.add_argument("--capacity", type=int, default=512, help="Positions in the static KV cache")
    args = parser.parse_args()
    require(args.steps > 0 and args.pairs > 0 and not args.stock.samefile(args.candidate), "Invalid comparison")
    os.environ.update(UTQ_DENSE_PREFILL_MODE="bf16", UTQ_MOE_PREFILL_MODE="bf16", HF_HUB_OFFLINE="1")
    import torch

    torch.manual_seed(1234)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(args)
