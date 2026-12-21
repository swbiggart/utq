# SPDX-License-Identifier: Apache-2.0
"""Opt-in replay for pinned, single-GPU, greedy Qwen4 text inference."""

from __future__ import annotations

import functools
import math

from .replay import checked_module

_WIDTH = 8
_PROMPT = 8192
_CONTEXT = 16384
_SCHEDULER = __name__ + ".FixedBatchScheduler"


def _require(condition, message):
    if not condition:
        raise ValueError(f"UTQ deterministic batch requires {message}")


def validate_config(cfg):
    scheduler, model, graph = cfg.scheduler_config, cfg.model_config, cfg.compilation_config
    _require(model.quantization == "utq" and cfg.quant_config._fixed_batch, "an opted-in UTQ checkpoint")
    _require(
        "lm_head" in cfg.quant_config.tensors and not cfg.quant_config.tie_word_embeddings,
        "a dedicated UTQ output projection",
    )
    _require(model.max_model_len == _CONTEXT and not model.enforce_eager, "16384 context and CUDA graphs")
    _require(cfg.device_config.device_type == "cuda", "CUDA")
    _require(str(model.dtype) == "torch.bfloat16", "BF16 activations")
    _require(not cfg.cache_config.enable_prefix_caching, "prefix caching disabled")
    _require(cfg.cache_config.cache_dtype == "auto", "automatic KV dtype")
    _require(cfg.speculative_config is None and cfg.lora_config is None, "no drafting or LoRA")
    _require(cfg.kv_transfer_config is None and cfg.ec_transfer_config is None, "no external cache transfers")
    parallel = cfg.parallel_config
    _require(
        parallel.tensor_parallel_size
        == parallel.pipeline_parallel_size
        == parallel.data_parallel_size
        == parallel.decode_context_parallel_size
        == 1
        and not parallel.enable_expert_parallel,
        "one GPU without parallelism",
    )
    _require(scheduler.scheduler_cls in (None, _SCHEDULER), "the built-in UTQ scheduler")
    _require(scheduler.async_scheduling and scheduler.async_scheduling_depth == 2, "async scheduling at depth 2")
    _require(scheduler.max_num_seqs == _WIDTH and scheduler.max_num_active_seqs in (None, _WIDTH), "8 active slots")
    _require(
        scheduler.max_num_batched_tokens == _PROMPT and scheduler.max_num_scheduled_tokens in (None, _PROMPT),
        "an 8192-token prefill budget",
    )
    _require(
        scheduler.max_num_queued_reqs in (None, _WIDTH)
        and scheduler.max_num_queued_tokens is None
        and scheduler.policy == "fcfs"
        and not scheduler.cache_aware_admission_window
        and not scheduler.watermark
        and scheduler.scheduler_reserve_full_isl,
        "default FCFS admission with a maximum of 8 outstanding requests",
    )
    _require(
        not scheduler.long_prefill_token_threshold
        and not scheduler.long_prefill_token_threshold_adaptive
        and scheduler.prefill_schedule_interval == 1
        and not scheduler.enable_prefill_hold,
        "one complete prefill per admission step",
    )
    _require(
        graph.decode_cudagraph_capture_request_sizes == [_WIDTH] and graph.cudagraph_mode.name == "FULL_AND_PIECEWISE",
        "FULL_AND_PIECEWISE with decode_cudagraph_capture_request_sizes=[8]",
    )


def validate_request(request):
    params = request.sampling_params
    ids = request.prompt_token_ids
    _require(
        ids is not None
        and 1 <= len(ids) <= _PROMPT
        and request.prompt_embeds is None
        and request.prompt_is_token_ids is None
        and not request.mm_features,
        "1..8192 text tokens without embeddings or multimodal inputs",
    )
    _require(
        not request.resumable
        and request.session_id is None
        and request.lora_request is None
        and request.pooling_params is None
        and not request.priority
        and not request.kv_hints,
        "ordinary independent generation requests",
    )
    _require(
        params is not None
        and params.temperature == 0
        and params.n == 1
        and params.max_tokens is not None
        and 1 <= params.max_tokens <= 128
        and len(ids) + params.max_tokens <= _CONTEXT,
        "one greedy sample of 1..128 tokens",
    )
    _require(
        params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.trace_decode_token_ids is None
        and params.thinking_token_budget is None
        and params.repetition_detection is None
        and params.structured_outputs is None
        and not params.extra_args
        and not params.allowed_token_ids
        and not params.logit_bias
        and not params.bad_words
        and params.presence_penalty == params.frequency_penalty == 0
        and params.repetition_penalty == 1,
        "plain sampling without logprobs, constraints or penalties",
    )


def validate_cache(cache, kv):
    capacity = cache.kv_cache_max_concurrency
    _require(
        capacity is not None
        and math.isfinite(capacity)
        and capacity > _WIDTH
        and cache.kv_cache_size_tokens is not None
        and cache.kv_cache_size_tokens >= _WIDTH * _CONTEXT
        and kv.num_blocks is not None
        and cache.num_gpu_blocks == kv.num_blocks
        and kv.num_blocks > 0,
        "resolved KV capacity for eight full contexts with headroom and consistent block counts",
    )


class _IsolatedPrefill:
    """Keep live KV slots in place while deferring all decodes for a single prefill."""

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        validate_config(vllm_config)
        validate_cache(vllm_config.cache_config, kv_cache_config)
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        self._initial_blocks = kv_cache_config.num_blocks

    def add_request(self, request):
        validate_request(request)
        _require(len(self.requests) < _WIDTH and request.request_id not in self.requests, "at most 8 unique requests")
        _require(
            request.num_prompt_tokens == len(request.prompt_token_ids)
            and request.max_tokens == request.sampling_params.max_tokens
            and not request.num_computed_tokens
            and not request.num_preemptions
            and not request.is_prefill_chunk,
            "a fresh, unchunked prompt",
        )
        return super().add_request(request)

    def _preempt_request(self, *args, **kwargs):
        raise RuntimeError("UTQ deterministic batch cannot preempt requests under cache pressure")

    def schedule(self, throttle_prefills=False):
        active = len(self.running)
        _require(
            self.max_num_running_reqs == self.max_num_active_reqs == _WIDTH
            and active <= _WIDTH
            and len(self.requests) <= _WIDTH
            and self.max_num_scheduled_tokens == _PROMPT
            and self.scheduler_config.async_scheduling
            and not throttle_prefills,
            "unchanged async admission limits without throttling",
        )
        _require(
            not self.cache_config.enable_prefix_caching
            and self._initial_blocks == self.cache_config.num_gpu_blocks == self.kv_cache_config.num_blocks
            and 0 <= self.kv_cache_manager.usage < 1,
            "unchanged KV allocation with free space and prefix caching disabled",
        )
        _require(not any(r.is_prefill_chunk or r.num_preemptions for r in self.running), "uninterrupted decodes")
        prompt = self.waiting.peek_request() if self.waiting else None
        if prompt is None:
            out = super().schedule(False)
            counts = out.num_scheduled_tokens
            valid = counts.keys() <= {r.request_id for r in self.running} and all(n == 1 for n in counts.values())
            if not counts and any(not self._needs_no_more_steps(r) for r in self.running):
                valid = False
        else:
            _require(active < _WIDTH and 0 < prompt.num_prompt_tokens <= _PROMPT, "a free slot and a complete prompt")
            deferred = [(r, r.next_decode_eligible_step) for r in self.running]
            try:
                for r, prev in deferred:
                    r.next_decode_eligible_step = max(prev, self.current_step + 2)
                self.max_num_active_reqs = active + 1
                out = super().schedule(False)
            finally:
                self.max_num_active_reqs = _WIDTH
                for r, prev in deferred:
                    r.next_decode_eligible_step = prev
            valid = out.num_scheduled_tokens == {prompt.request_id: prompt.num_prompt_tokens}
        if not valid or out.preempted_req_ids or any(r.is_prefill_chunk or r.num_preemptions for r in self.running):
            raise RuntimeError("UTQ deterministic batch encountered mixed, stalled, preempted or partial scheduling")
        return out


def install():
    """Validate every private hook before mutating either class. Only opted-in engines use these paths."""
    global FixedBatchScheduler
    checked_module(
        "vllm.config.scheduler",
        "f9dbf0b8c6daa832d5bb006e566ceb9b0144bb2be140a9e119d48b4d975deeb4",
        "SchedulerConfig.get_scheduler_cls",
    )
    checked_module(
        "vllm.v1.core.sched.scheduler",
        "fa0f7c2ef785b92d97542e9e071d94c0d9ac07a01c75233f22d58287fe744880",
        "Scheduler.schedule",
        "Scheduler.add_request",
    )
    base = checked_module(
        "vllm.v1.core.sched.async_scheduler",
        "e5bbb50bffd21672493288361160354938fd0c45588ab6ae2197ab7d7dfcba91",
        "AsyncScheduler._update_after_schedule",
    ).AsyncScheduler
    core = checked_module(
        "vllm.v1.engine.core",
        "97a0f146fd8011002daccd4a12bf6d4f5395c72d9d9ec48d3c091420b9022e02",
        "EngineCore.__init__",
    ).EngineCore
    processor = checked_module(
        "vllm.v1.engine.input_processor",
        "ae70e672a4b835441d0b64677edaef617ae98d5aabe7b7b62930fe9f66a698d2",
        "InputProcessor.process_inputs",
    ).InputProcessor
    init, process = core.__init__, processor.process_inputs

    @functools.wraps(init)
    def start(self, vllm_config, *args, **kwargs):
        if getattr(vllm_config.quant_config, "_fixed_batch", False):
            validate_config(vllm_config)
            vllm_config.scheduler_config.scheduler_cls = _SCHEDULER
        return init(self, vllm_config, *args, **kwargs)

    @functools.wraps(process)
    def admit(self, *args, **kwargs):
        request = process(self, *args, **kwargs)
        if getattr(self.vllm_config.quant_config, "_fixed_batch", False):
            validate_request(request)
        return request

    FixedBatchScheduler = type("FixedBatchScheduler", (_IsolatedPrefill, base), {"__module__": __name__})
    core.__init__ = start
    processor.process_inputs = admit
