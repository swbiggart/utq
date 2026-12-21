# SPDX-License-Identifier: Apache-2.0
"""Offline guard tests. CUDA parity requires an explicit opt-in and an installed CUDA wheel."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock, patch

from utq.vllm import fixed_batch as fixed, replay

_ARCH = ["Qwen4MoeForConditionalGeneration"]


class TestPins(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        module = self.indexer = ModuleType(replay._INDEXER)
        file = Path(temp.name) / "indexer.py"
        file.write_text("def _topk(*args): return 11\n")
        module.__file__ = str(file)
        exec(compile(file.read_bytes(), str(file), "exec", dont_inherit=True), vars(module))
        self.stock = module._topk
        for ctx in (
            patch.dict(sys.modules, {replay._INDEXER: module}),
            patch.dict(os.environ, {replay._FLAG: ""}),
            patch.object(replay, "_installed", None),
            patch.object(replay, "_DIGEST", hashlib.sha256(file.read_bytes()).hexdigest()),
            patch.object(replay, "version", return_value=replay._VERSION),
            patch.object(replay, "load_selector", return_value=object()),
            patch.object(fixed, "install"),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_default_pins_pass_once_and_fixed_is_off(self):
        self.assertFalse(replay.configure(_ARCH))
        wrapped = self.indexer._topk
        self.assertIsNot(wrapped, self.stock)
        self.assertFalse(replay.configure(_ARCH))
        self.assertIs(self.indexer._topk, wrapped)
        fixed.install.assert_not_called()
        replay.load_selector.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "Restart"), patch.dict(os.environ, {replay._FLAG: "1"}):
            replay.configure(_ARCH)

    def test_version_mismatch_is_nonfatal(self):
        replay.version.return_value = replay._VERSION + ".other"
        self.check_fallback("expected vLLM")

    def test_digest_mismatch_is_nonfatal(self):
        with patch.object(replay, "_DIGEST", "0" * 64):
            self.check_fallback("SHA-256")

    def test_replaced_symbol_is_preserved(self):
        self.indexer._topk = self.stock = lambda *args: None
        self.check_fallback("modified")

    def test_missing_library_is_nonfatal(self):
        replay.load_selector.side_effect = OSError("missing library")
        self.check_fallback("missing library")

    def check_fallback(self, reason):
        with self.assertLogs(replay.__name__, "WARNING") as logged:
            self.assertFalse(replay.configure(_ARCH))
        self.assertIn(reason, logged.output[0])
        self.assertIn("stock vLLM", logged.output[0])
        self.assertIs(self.indexer._topk, self.stock)
        self.assertIsNone(replay._installed)

    def test_explicit_opt_in_and_worker_mode(self):
        with patch.dict(os.environ, {replay._FLAG: "1"}):
            self.assertTrue(replay.configure(_ARCH))
            fixed.install.assert_called_once()
            self.assertTrue(replay.configure(_ARCH, expected=True))
        with self.assertRaisesRegex(ValueError, "engine and worker"):
            replay.configure(_ARCH, expected=True)

    def test_fixed_is_atomic_on_unverified_hooks(self):
        with patch.dict(os.environ, {replay._FLAG: "1"}):
            for obj, attr, value in ((replay, "_DIGEST", "x"), (replay, "version", lambda _: "wrong")):
                with patch.object(obj, attr, value), self.assertRaisesRegex(RuntimeError, "pinned"):
                    replay.configure(_ARCH)
            fixed.install.assert_not_called()
            fixed.install.side_effect = RuntimeError("unverified scheduler")
            with self.assertRaisesRegex(RuntimeError, "unverified scheduler"):
                replay.configure(_ARCH)
            self.assertIs(self.indexer._topk, self.stock)
            self.assertIsNone(replay._installed)

    def test_non_qwen_and_invalid_flag(self):
        self.assertFalse(replay.configure(["OtherModel"]))
        replay.version.assert_not_called()
        for flag in ("1", "typo"):
            with patch.dict(os.environ, {replay._FLAG: flag}), self.assertRaises(ValueError):
                replay.configure(["OtherModel"])

    def test_fast_short_rows_and_unknown_layout_use_stock(self):
        x, out = NS(size=lambda dim: (1, 512)[dim]), NS(shape=(1, 512))
        selector = replay._selector(self.stock, None, False)
        self.assertEqual(selector(x, None, 2048, 4, out, None, "auto", False), 11)
        self.assertEqual(selector(x, None, 2048, 2, out, None, "auto", False), 11)
        with self.assertRaisesRegex(ValueError, "layout"):
            replay._selector(self.stock, None, True)(x, None, 2048, 2, out, None, "auto", False)
        self.assertEqual(selector.launches, 0)

    def test_over_4608_guard_fixed_rejects_and_default_uses_full_sort(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch required")
        x = torch.zeros((2, 4609))
        vis = torch.tensor([10, 600], dtype=torch.int32)
        out = torch.empty((2, 512), dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "4608"):
            replay._selector(self.stock, None, True)(x, vis, 2048, 4, out, None, "auto", False)
        selector = replay._selector(self.stock, None, False)
        selector(x, vis, 2048, 4, out, None, "auto", False)
        self.assertEqual(out[0].tolist(), list(range(10)) + [-1] * 502)
        self.assertEqual(out[1].tolist(), list(range(512)))
        # Invalid >4608 visible_blocks shape falls back cleanly to stock with warning in default mode
        with self.assertLogs(replay.__name__, "WARNING"):
            res = selector(x, torch.tensor([[10], [600]], dtype=torch.int32), 2048, 4, out, None, "auto", False)
        self.assertEqual(res, 11)


def config():
    return NS(
        model_config=NS(quantization="utq", max_model_len=16384, enforce_eager=False, dtype="torch.bfloat16"),
        quant_config=NS(_fixed_batch=True, tensors={"lm_head": {}}, tie_word_embeddings=False),
        device_config=NS(device_type="cuda"),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        cache_config=NS(
            enable_prefix_caching=False,
            cache_dtype="auto",
            kv_cache_max_concurrency=10.0,
            kv_cache_size_tokens=163840,
            num_gpu_blocks=1234,
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        compilation_config=NS(decode_cudagraph_capture_request_sizes=[8], cudagraph_mode=NS(name="FULL_AND_PIECEWISE")),
        scheduler_config=NS(
            scheduler_cls=None,
            async_scheduling=True,
            async_scheduling_depth=2,
            max_num_seqs=8,
            max_num_active_seqs=None,
            max_num_batched_tokens=8192,
            max_num_scheduled_tokens=None,
            max_num_queued_reqs=None,
            max_num_queued_tokens=None,
            policy="fcfs",
            cache_aware_admission_window=0,
            watermark=0,
            scheduler_reserve_full_isl=True,
            long_prefill_token_threshold=0,
            long_prefill_token_threshold_adaptive=False,
            prefill_schedule_interval=1,
            enable_prefill_hold=False,
        ),
    )


def request(key="a"):
    return NS(
        request_id=key,
        prompt_token_ids=[3, 5],
        num_prompt_tokens=2,
        prompt_embeds=None,
        prompt_is_token_ids=None,
        mm_features=[],
        pooling_params=None,
        resumable=False,
        session_id=None,
        priority=0,
        lora_request=None,
        kv_hints=None,
        num_computed_tokens=0,
        num_preemptions=0,
        is_prefill_chunk=False,
        next_decode_eligible_step=1,
        max_tokens=128,
        sampling_params=NS(
            n=1,
            temperature=0,
            max_tokens=128,
            logprobs=None,
            prompt_logprobs=None,
            prompt_logprob_token_ids=None,
            logprob_token_ids=None,
            trace_decode_token_ids=None,
            thinking_token_budget=None,
            repetition_detection=None,
            structured_outputs=None,
            extra_args=None,
            allowed_token_ids=None,
            logit_bias=None,
            bad_words=[],
            presence_penalty=0,
            frequency_penalty=0,
            repetition_penalty=1,
        ),
    )


class Base:
    def __init__(self, cfg, kv):
        self.cache_config = cfg.cache_config
        self.kv_cache_config = kv
        self.scheduler_config = cfg.scheduler_config
        self.kv_cache_manager = NS(usage=0.5)
        self.max_num_running_reqs = self.max_num_active_reqs = 8
        self.max_num_scheduled_tokens = 8192
        self.running = [request()]
        self.requests = {"a": self.running[0]}
        self.waiting = []
        self.current_step = 3
        self.output = NS(num_scheduled_tokens={"a": 1}, preempted_req_ids=[])

    def schedule(self, throttle):
        self.captured = (self.max_num_active_reqs, self.running[0].next_decode_eligible_step)
        return self.output

    def _needs_no_more_steps(self, item):
        return False

    def add_request(self, item):
        self.requests[item.request_id] = item


class Scheduler(fixed._IsolatedPrefill, Base):
    pass


class TestGuards(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.kv = NS(num_blocks=1234)
        self.s = Scheduler(self.cfg, self.kv)

    def check_bad(self, validate, obj, **bad):
        for name, value in bad.items():
            with (
                self.subTest(name=name),
                patch.object(obj, name, value),
                self.assertRaisesRegex(ValueError, "requires"),
            ):
                validate()

    def test_no_incompatible_engines(self):
        c = self.cfg
        validate = lambda: fixed.validate_config(c)  # noqa: E731
        self.check_bad(validate, c, speculative_config=1, kv_transfer_config=1, ec_transfer_config=1, lora_config=1)
        self.check_bad(validate, c.quant_config, tensors={}, tie_word_embeddings=True)
        self.check_bad(validate, c.model_config, max_model_len=8192, enforce_eager=True, dtype="torch.float16")
        self.check_bad(validate, c.cache_config, enable_prefix_caching=True, cache_dtype="fp8")
        self.check_bad(
            validate, c.parallel_config, tensor_parallel_size=2, pipeline_parallel_size=2, data_parallel_size=2
        )
        self.check_bad(
            validate,
            c.compilation_config,
            decode_cudagraph_capture_request_sizes=[1, 8],
            cudagraph_mode=NS(name="NONE"),
        )

    def test_no_incompatible_admission(self):
        self.check_bad(
            lambda: fixed.validate_config(self.cfg),
            self.cfg.scheduler_config,
            async_scheduling=False,
            max_num_active_seqs=4,
            max_num_seqs=9,
            max_num_batched_tokens=4096,
            max_num_scheduled_tokens=64,
            max_num_queued_reqs=12,
            max_num_queued_tokens=4,
            watermark=0.2,
            scheduler_cls="custom",
            policy="priority",
            long_prefill_token_threshold=512,
            prefill_schedule_interval=3,
            enable_prefill_hold=True,
        )

    def test_no_undersized_or_uncertain_cache(self):
        for bad in (None, 8, 7, float("nan"), float("inf")):
            self.check_bad(
                lambda: fixed.validate_cache(self.cfg.cache_config, self.kv),
                self.cfg.cache_config,
                kv_cache_max_concurrency=bad,
            )
        self.check_bad(
            lambda: fixed.validate_cache(self.cfg.cache_config, self.kv),
            self.cfg.cache_config,
            num_gpu_blocks=100,
            kv_cache_size_tokens=1,
        )
        self.check_bad(self.s.schedule, self.s.kv_cache_manager, usage=1.0)
        self.check_bad(self.s.schedule, self.kv, num_blocks=100)
        self.check_bad(self.s.schedule, self.s.cache_config, enable_prefix_caching=True)

    def test_only_fresh_plain_text(self):
        item = request("b")
        for ids in ([], [1] * 8193, None):
            self.check_bad(lambda: fixed.validate_request(item), item, prompt_token_ids=ids)
        self.check_bad(
            lambda: self.s.add_request(item),
            item,
            prompt_embeds=1,
            mm_features=[1],
            pooling_params=1,
            lora_request=1,
            resumable=True,
            num_preemptions=1,
            num_computed_tokens=1,
            is_prefill_chunk=True,
            session_id="stream",
            num_prompt_tokens=3,
            kv_hints=1,
        )
        self.check_bad(
            lambda: fixed.validate_request(item),
            item.sampling_params,
            n=2,
            temperature=1,
            logprobs=0,
            max_tokens=129,
            prompt_logprobs=1,
            extra_args={"kv": 0},
            structured_outputs=1,
            trace_decode_token_ids=[1],
            logprob_token_ids=[1],
            logit_bias={1: 1},
        )
        self.s.add_request(item)
        self.assertIn("b", self.s.requests)

    def test_ninth_or_duplicate_request_rejected_before_enqueue(self):
        with self.assertRaises(ValueError):
            self.s.add_request(request())
        for i in range(7):
            self.s.add_request(request(str(i)))
        with self.assertRaises(ValueError):
            self.s.add_request(request("overflow"))
        self.assertEqual(len(self.s.requests), 8)

    def test_prompt_isolation_and_restoration(self):
        self.s.waiting = NS(peek_request=lambda: request("b"))
        self.s.output.num_scheduled_tokens = {"b": 2}
        self.s.schedule()
        self.assertEqual(self.s.captured, (2, 5))
        for bad in ({}, {"a": 1, "b": 2}, {"b": 1}):
            self.s.output.num_scheduled_tokens = bad
            with self.assertRaises(RuntimeError):
                self.s.schedule()
            self.assertEqual(self.s.max_num_active_reqs, 8)
            self.assertEqual(self.s.running[0].next_decode_eligible_step, 1)
        with patch.object(Base, "schedule", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            self.s.schedule()
        self.assertEqual(self.s.max_num_active_reqs, 8)
        self.assertEqual(self.s.running[0].next_decode_eligible_step, 1)

    def test_decode_only_preemption_and_invalid_steps(self):
        self.s.schedule()
        for counts in ({}, {"unexpected": 1}):
            with patch.object(self.s.output, "num_scheduled_tokens", counts), self.assertRaises(RuntimeError):
                self.s.schedule()
        self.check_bad(self.s.schedule, self.s, max_num_active_reqs=4, max_num_scheduled_tokens=2000)
        self.check_bad(self.s.schedule, self.s.running[0], is_prefill_chunk=True, num_preemptions=1)
        with self.assertRaises(RuntimeError):
            self.s._preempt_request()
        with self.assertRaises(ValueError):
            self.s.schedule(True)
        for key, val in (("preempted_req_ids", ["a"]), ("num_scheduled_tokens", {"a": 2})):
            with patch.object(self.s.output, key, val), self.assertRaises(RuntimeError):
                self.s.schedule()

    def test_fixed_head_uses_eight_rows_then_trims(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch required")
        from utq.vllm.methods import _make_vllm_method_classes

        linear, _ = _make_vllm_method_classes(object, object)
        method = linear(self.cfg.quant_config, "lm_head", [], is_lm_head=True)
        op = Mock(side_effect=lambda x, *args: x)
        layer = NS(
            _utq_handles=[1],
            _utq_device_id=0,
            _utq_handle_ids=[],
            _utq_col_offsets=[],
            _utq_padded_outs=[],
            _utq_orig_outs=[],
            _utq_su_group_ids=[],
            _utq_padded_in=2,
            _utq_prefill_threshold=64,
            _utq_legacy_prefill_threshold=64,
            _utq_expected_in=2,
            _utq_expected_out=2,
            _utq_fused_op=op,
        )
        for count in (1, 4, 8):
            x = torch.ones(count, 2)
            self.assertTrue(torch.equal(method.apply(layer, x), x))
            self.assertEqual(op.call_args.args[0].shape, (8, 2))
        # The pinned sampler warms up prompt logprobs before the scheduler
        # exists. It projects multiple tokens for each of eight dummy requests.
        warmup = torch.arange(32).reshape(16, 2)
        self.assertTrue(torch.equal(method.apply(layer, warmup), warmup))
        self.assertEqual(op.call_args.args[0].shape, (16, 2))
        item = request("no-logprobs")
        item.sampling_params.prompt_logprobs = 1
        with self.assertRaisesRegex(ValueError, "logprobs"):
            self.s.add_request(item)


class TestSelector(unittest.TestCase):
    def test_full_sort_ties_and_padding(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch required")
        x = torch.zeros((3, 4609))
        x[1, :3] = -torch.inf
        out = torch.empty((3, 512), dtype=torch.int32)
        replay.full_sort(x, torch.tensor([0, 3, 513]), out)
        self.assertEqual(out[0].tolist(), [-1] * 512)
        self.assertEqual(out[1].tolist(), [0, 1, 2] + [-1] * 509)
        self.assertEqual(out[2].tolist(), list(range(512)))

    @unittest.skipUnless(os.environ.get("UTQ_TEST_SELECTOR_CUDA") == "1", "opt-in installed CUDA wheel test")
    def test_cuda_vs_stable_full_sort(self):
        import torch

        op = replay.load_selector()
        generator = torch.Generator(device="cuda").manual_seed(47)
        with torch.cuda.stream(torch.cuda.Stream()):
            for width in (512, 513, 544, 1024, 1025, 1088, 2048, 2049, 2176, 4096, 4352, 4608):
                rows = 513
                v = torch.randint(0, width + 1, (rows,), generator=generator, device="cuda", dtype=torch.int32)
                v[:14] = torch.tensor(
                    [0, 1, 511, 512, 513, width, width - 1, width, width, width, 1024, 1025, 2048, 2049], device="cuda"
                )
                x = torch.randn(rows, width + 13, device="cuda", generator=generator)[:, :width]
                x[1::2] = x[1::2].round()
                x[6].zero_()
                x[7, ::2], x[7, 1::2] = -0.0, 0.0
                x[8].fill_(-torch.inf)
                x[9, :512] = 2
                x[9, 511:] = 1
                buf = torch.full((rows, 519), -7, device="cuda", dtype=torch.int32)
                out = buf[:, :512]
                expected = torch.empty_like(out)
                replay.full_sort(x, v, expected)
                replay.launch(op, x, v, out)
                self.assertTrue(torch.equal(out, expected), width)
                self.assertTrue(torch.all(buf[:, 512:] == -7).item())
                print("selector2 exact", width, rows, flush=True)
