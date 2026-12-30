# SPDX-License-Identifier: Apache-2.0
"""Compare full-chunk sparse attention with the installed vLLM kernel."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def _unscaled(q, k_cache, v_cache, indices, block_table, token_to_req, use_prefill_config, out=None, *,
              output_gate, positions=None, compress_ratio=0, valid_counts=None):
    return out


def _scaled(q, k_cache, v_cache, indices, block_table, token_to_req, use_prefill_config, out=None,
            k_scale=None, v_scale=None, *, output_gate, positions=None, compress_ratio=0, valid_counts=None):
    return k_scale, v_scale


class _Merge:
    def __getitem__(self, grid):
        raise AssertionError("unexpected kernel launch")

    @staticmethod
    def fn(*args, HEAD_DIM, NUM_QUERY_HEADS, NUM_SPLITS, BLOCK_SPLITS):
        raise AssertionError("unexpected kernel invocation")


class TestQwen4Hooks(unittest.TestCase):
    def setUp(self):
        self.qsa = SimpleNamespace(
            qsa_sparse_paged_attention=_unscaled,
            _select_config=lambda rows, heads, prefill, tokens, fp8: (64, 2, 33, 2),
            current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False),
            _qsa_merge_splitk_kernel=_Merge(),
        )
        triton_utils = SimpleNamespace(triton=SimpleNamespace(jit=lambda f: f), tl=SimpleNamespace(constexpr=int))
        torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda device: (12, 0)))
        spec = importlib.util.find_spec("utq.vllm.qwen4_prefill")
        self.plugin = importlib.util.module_from_spec(spec)
        modules = patch.dict(sys.modules, {
            "torch": torch, "vllm.triton_utils": triton_utils,
            "vllm.models.qwen4_exp.nvidia.ops": SimpleNamespace(qsa=self.qsa),
        })
        modules.start()
        self.addCleanup(modules.stop)
        spec.loader.exec_module(self.plugin)
        self.args = (SimpleNamespace(device=0), None, None, None, None, None, True, Mock())

    def test_no_scale_parameters_and_compare(self):
        compare = Mock()
        self.assertTrue(self.plugin.install(compare))
        self.assertFalse(self.plugin.install())
        attention = self.qsa.qsa_sparse_paged_attention
        self.assertIs(attention(*self.args, output_gate=None, k_scale=None, v_scale=None), self.args[-1])
        self.plugin._eligible = Mock(return_value=True)
        self.plugin._forward = Mock(return_value="candidate")
        self.assertEqual(attention(*self.args, output_gate=1), "candidate")
        compare.assert_called_once_with(self.args[-1].clone.return_value, "candidate")
        with self.assertRaises(TypeError):
            attention(*self.args, output_gate=1, k_scale=2)

    def test_scales_always_go_to_original(self):
        self.qsa.qsa_sparse_paged_attention = _scaled
        self.plugin._eligible = Mock(side_effect=AssertionError("scaled fast path"))
        self.plugin.install()
        attention = self.qsa.qsa_sparse_paged_attention
        self.assertEqual(attention(*self.args, 0, None, output_gate=1), (0, None))
        self.assertEqual(attention(*self.args, output_gate=1, v_scale=2), (None, 2))

    def test_keyword_only_scales_preserve_defaults_and_errors(self):
        def keyword_only(q, k_cache, v_cache, indices, block_table, token_to_req, use_prefill_config, *,
                         out=None, output_gate, positions=None, compress_ratio=0, valid_counts=None,
                         k_scale=None, v_scale=3):
            if k_scale is not None:
                raise TypeError("original kernel error")
            return v_scale

        self.qsa.qsa_sparse_paged_attention = keyword_only
        self.plugin._eligible = Mock(side_effect=AssertionError("scaled fast path"))
        self.plugin.install()
        attention = self.qsa.qsa_sparse_paged_attention
        self.assertEqual(attention(*self.args[:7], output_gate=1), 3)
        with self.assertRaisesRegex(TypeError, "original kernel error"):
            attention(*self.args[:7], output_gate=1, k_scale=2)

    def test_unsupported_api_leaves_hook_untouched(self):
        for hook, value in (
            ("_select_config", None), ("_select_config", lambda a: a),
            ("_qsa_merge_splitk_kernel", object()), ("current_platform", SimpleNamespace()),
            ("qsa_sparse_paged_attention", lambda *args, **kwargs: None),
        ):
            with self.subTest(hook=hook), patch.object(self.qsa, hook, value):
                original = self.qsa.qsa_sparse_paged_attention
                with self.assertRaisesRegex(RuntimeError, "Unsupported vLLM"):
                    self.plugin.install()
                self.assertIs(self.qsa.qsa_sparse_paged_attention, original)
        with patch.object(self.qsa._qsa_merge_splitk_kernel, "fn", lambda x: None):
            with self.assertRaisesRegex(RuntimeError, "Unsupported vLLM"):
                self.plugin.install()
            self.assertIs(self.qsa.qsa_sparse_paged_attention, _unscaled)
        del self.qsa._select_config
        with self.assertRaisesRegex(RuntimeError, "_select_config"):
            self.plugin.install()
        self.assertIs(self.qsa.qsa_sparse_paged_attention, _unscaled)


@unittest.skipUnless(
    importlib.util.find_spec("vllm") and importlib.util.find_spec("torch"), "requires vLLM and PyTorch"
)
class TestQwen4Prefill(unittest.TestCase):
    def test_same_bf16_outputs_and_fallback(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
            self.skipTest("requires sm_120 or sm_121")
        try:
            from vllm.models.qwen4_exp.nvidia.ops import qsa
        except ImportError:
            self.skipTest("requires the Qwen4 NVIDIA ops API")
        from utq.vllm import qwen4_prefill

        original = qsa.qsa_sparse_paged_attention
        cfg = qsa._select_config(8192, 2, True, 2051, False)
        if cfg != {(12, 0): (64, 2, 33, 2), (12, 1): (32, 1, 65, 1)}[torch.cuda.get_device_capability()]:
            self.skipTest("untuned vLLM configuration")
        compared = []

        def compare(x, y):
            self.assertTrue(torch.equal(x.view(torch.int16), y.view(torch.int16)))
            compared.append(x.shape)

        self.addCleanup(setattr, qsa, "qsa_sparse_paged_attention", original)
        self.assertTrue(qwen4_prefill.install(compare))
        self.assertFalse(qwen4_prefill.install())
        with torch.device("cuda"):
            rng = torch.Generator(device="cuda").manual_seed(17)
            q = torch.randn((8192, 16, 256), dtype=torch.bfloat16, generator=rng)
            k, v = torch.randn((62, 1088, 2, 2, 256), dtype=q.dtype, generator=rng).unbind(3)
            gate = torch.randn(q.shape, dtype=q.dtype, generator=rng)
            pages = torch.randperm(62, dtype=torch.int32, generator=rng)[None, :]
            req = torch.zeros(8192, dtype=torch.int32)
            out = torch.empty_like(q)
            for start in (0, 57344):
                # Cover empty selections, every causal tail, full blocks and shuffled KV pages.
                pos = torch.arange(8192) + start
                visible = (pos + 1)[:, None] // 4
                col = torch.arange(512)[None, :]
                ids = torch.where(col < visible, col + (visible - 512).clamp(min=0), -1).int()
                order = torch.rand(ids.shape, generator=rng).masked_fill_(ids < 0, 2).argsort(1)
                ids = ids.gather(1, order)
                qsa.qsa_sparse_paged_attention(
                    q, k, v, ids, pages, req, True, out, output_gate=gate, positions=pos, compress_ratio=4
                )
            # Partially filled chunks stay on vLLM's path.
            args = q[:19], k, v, ids[:19], pages, req[:19], True
            kw = dict(output_gate=gate[:19], positions=pos[:19], compress_ratio=4)
            ref = original(*args, out[:19], **kw).clone()
            got = qsa.qsa_sparse_paged_attention(*args, out[:19], **kw)
            self.assertTrue(torch.equal(ref.view(torch.int16), got.view(torch.int16)))
            self.assertEqual(compared, [q.shape, q.shape])


if __name__ == "__main__":
    unittest.main()
