# SPDX-License-Identifier: Apache-2.0
"""UTQ vLLM integration tests."""
from __future__ import annotations

import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

from test_utq_vllm import (
    HAS_CUDA,
    HAS_TORCH,
    HAS_VLLM,
    _build_synthetic_complete_dense_dir,
    torch,
)


@unittest.skipUnless(HAS_VLLM and HAS_TORCH, "vllm + torch not installed; skipping vLLM integration tests")
class TestUtqVllmIntegration(unittest.TestCase):
    def test_register_idempotent_mapper_and_custom_op_contracts(self) -> None:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.quantization import (
            QUANTIZATION_METHODS,
            get_quantization_config,
        )
        from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

        from utq.vllm import (
            UTQConfig,
            UTQLinearMethod,
            _utq_dense_forward_bf16_cuda,
            ensure_utq_custom_op,
            register,
        )

        # Idempotent registration
        c1 = register()
        c2 = register()
        self.assertIs(c1, UTQConfig)
        self.assertIs(c2, UTQConfig)
        self.assertTrue(issubclass(UTQConfig, QuantizationConfig))
        self.assertIn("utq", QUANTIZATION_METHODS)
        self.assertIs(get_quantization_config("utq"), UTQConfig)

        # Fake tensor propagation for torch.compile custom op
        op = ensure_utq_custom_op()
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            fake_x = torch.empty((7, 128), dtype=torch.bfloat16)
            fake_y = op(fake_x, 0, 0, 128, 64, 45, 4)
            self.assertEqual(tuple(fake_y.shape), (7, 45))
            self.assertEqual(fake_y.dtype, torch.bfloat16)

        # Verify is_prefill is STRICTLY 0 or 1 (NEVER 2 — avoids lazy INT8 scratch cudaMalloc!)
        recorded_prefill: list[int] = []

        class _MockCudaRt:
            def dense_forward_dev_bf16(self, stream_ptr, proj_handle, x_ptr, m, is_prefill, y_ptr):
                recorded_prefill.append(int(is_prefill))

        with (
            mock.patch("utq.vllm._get_cuda_runtime", return_value=_MockCudaRt()),
            mock.patch.object(torch.cuda, "current_stream", return_value=types.SimpleNamespace(cuda_stream=0)),
        ):
            for m_tok, exp_pre in ((1, 0), (3, 0), (4, 1), (16, 1)):
                _utq_dense_forward_bf16_cuda(
                    torch.zeros((m_tok, 128), dtype=torch.bfloat16),
                    0,
                    0,
                    128,
                    64,
                    45,
                    4,
                )
                self.assertEqual(recorded_prefill[-1], exp_pre)
        self.assertNotIn(2, recorded_prefill)

        # Checkpoint weight mapper skips .trellis/.s_row/.s_u, materializes embed_tokens, keeps passthrough!
        with tempfile.TemporaryDirectory() as td:
            utq_dir = _build_synthetic_complete_dense_dir(pathlib.Path(td), with_embed=True, with_moe=False)
            cfg = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1})
            cfg.maybe_update_config(str(utq_dir))

            mapper = cfg.get_checkpoint_weight_mapper()
            fake_stream = [
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.trellis", torch.zeros(1)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.scales", torch.zeros(1)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.signs", torch.zeros(1)),
                ("model.language_model.embed_tokens.trellis", torch.zeros(1)),
                ("model.language_model.embed_tokens.scales", torch.zeros(1)),
                ("model.language_model.embed_tokens.signs", torch.zeros(1)),
                ("model.language_model.layers.0.linear_attn.in_proj_a.weight", torch.ones(16, 128, dtype=torch.bfloat16)),
                ("model.language_model.layers.0.linear_attn.in_proj_b.weight", torch.ones(16, 128, dtype=torch.bfloat16)),
                ("model.language_model.norm.weight", torch.ones(128, dtype=torch.bfloat16)),
            ]
            out_dict = dict(mapper.apply(fake_stream))
            self.assertIn("model.language_model.embed_tokens.weight", out_dict)
            self.assertEqual(tuple(out_dict["model.language_model.embed_tokens.weight"].shape), (64, 128))
            self.assertIn("model.language_model.norm.weight", out_dict)
            for k in out_dict:
                self.assertFalse(k.endswith((".trellis", ".scales", ".signs")), f"UTQ packed key leaked: {k}")

            # Verify UTQEmbeddingMethod is returned by default for kind="embedding" and skips materialization!
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                UnquantizedEmbeddingMethod,
                VocabParallelEmbedding,
                method_has_implemented_embedding,
            )

            from utq.vllm import UTQEmbeddingMethod

            self.assertTrue(method_has_implemented_embedding(UTQEmbeddingMethod))
            cfg_native_emb = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1})
            cfg_native_emb.maybe_update_config(str(utq_dir))
            fake_emb_layer = types.SimpleNamespace(tp_size=1, prefix="model.embed_tokens")
            # Dispatch via isinstance mock on VocabParallelEmbedding
            with mock.patch("vllm.model_executor.layers.vocab_parallel_embedding.VocabParallelEmbedding", type(fake_emb_layer)):
                qm_native = cfg_native_emb.get_quant_method(fake_emb_layer, "model.embed_tokens")
            self.assertIsInstance(qm_native, UTQEmbeddingMethod)
            mapper_native = cfg_native_emb.get_checkpoint_weight_mapper()
            out_native = dict(mapper_native.apply(fake_stream))
            self.assertNotIn("model.language_model.embed_tokens.weight", out_native)
            self.assertIn("model.language_model.norm.weight", out_native)

            # Verify UTQ_VLLM_MATERIALIZE_EMBEDDING=1 opts back into UnquantizedEmbeddingMethod + materialization
            cfg_mat_emb = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1})
            cfg_mat_emb.maybe_update_config(str(utq_dir))
            with (
                mock.patch.dict(os.environ, {"UTQ_VLLM_MATERIALIZE_EMBEDDING": "1"}),
                mock.patch("vllm.model_executor.layers.vocab_parallel_embedding.VocabParallelEmbedding", type(fake_emb_layer)),
            ):
                qm_mat = cfg_mat_emb.get_quant_method(fake_emb_layer, "model.embed_tokens")
            self.assertIsInstance(qm_mat, UnquantizedEmbeddingMethod)

            # Verify VocabParallelEmbedding(64, 128) with quant_config=None, prefix="" (Qwen3.5/Llama pattern)
            # automatically binds UTQEmbeddingMethod and allocates ZERO .weight parameter!
            cfg_hook = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1})
            cfg_hook.maybe_update_config(str(utq_dir))
            fake_vcfg = types.SimpleNamespace(quant_config=cfg_hook)
            with mock.patch("vllm.config.get_current_vllm_config_or_none", return_value=fake_vcfg):
                vemb = VocabParallelEmbedding(64, 128, disable_tp=True)
            self.assertIsInstance(vemb.quant_method, UTQEmbeddingMethod)
            self.assertFalse(hasattr(vemb, "weight"))

            # Non-empty unquantized prefix MUST NOT fall back to shape-matching embed_tokens!
            from utq.vllm import _resolve_utq_embed_entry

            self.assertIsNone(_resolve_utq_embed_entry(cfg_hook, "model.aux_embed", 64, 128))
            self.assertIsNotNone(_resolve_utq_embed_entry(cfg_hook, "", 64, 128))

            # Fail-safe hook: missing/broken vllm.config.get_current_vllm_config_or_none MUST fall through cleanly!
            with mock.patch(
                "vllm.config.get_current_vllm_config_or_none",
                side_effect=AttributeError("older vLLM missing get_current_vllm_config_or_none"),
            ):
                vemb_compat = VocabParallelEmbedding(64, 128, disable_tp=True)
            self.assertIsInstance(vemb_compat.quant_method, UnquantizedEmbeddingMethod)
            self.assertTrue(hasattr(vemb_compat, "weight"))

            # Tied embeddings (tied_weights=True or tie_word_embeddings=True without separate lm_head) MUST
            # automatically fall back to materialized embeddings so BOTH Llama-style ParallelLMHead.tie_weights
            # AND Qwen-style `lm_head = embed_tokens` work cleanly!
            from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

            cfg_tied = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1})
            cfg_tied.maybe_update_config(str(utq_dir))
            cfg_tied.tensors.pop("lm_head", None)
            cfg_tied.tensors["model.language_model.embed_tokens"] = dict(
                cfg_tied.tensors["model.language_model.embed_tokens"],
                tied_weights=True,
            )
            fake_vcfg_tied = types.SimpleNamespace(quant_config=cfg_tied)
            with mock.patch("vllm.config.get_current_vllm_config_or_none", return_value=fake_vcfg_tied):
                vemb_tied = VocabParallelEmbedding(64, 128, disable_tp=True, params_dtype=torch.bfloat16)
                lm_head_tied = ParallelLMHead(
                    64,
                    128,
                    quant_config=cfg_tied,
                    prefix="lm_head",
                    disable_tp=True,
                    params_dtype=torch.bfloat16,
                )
            self.assertIsInstance(vemb_tied.quant_method, UnquantizedEmbeddingMethod)
            self.assertIsInstance(lm_head_tied.quant_method, UnquantizedEmbeddingMethod)
            # Llama-style tie_weights(embed_tokens) shares .weight tensor cleanly
            lm_head_tied = lm_head_tied.tie_weights(vemb_tied)
            self.assertIs(lm_head_tied.weight, vemb_tied.weight)
            # Qwen-style `lm_head = embed_tokens` works with UnquantizedEmbeddingMethod.apply + embedding
            qwen_lm_head = vemb_tied
            self.assertTrue(hasattr(qwen_lm_head, "weight"))
            # Weight mapper yields materialized embed_tokens.weight for tied checkpoints!
            tied_stream = [
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.trellis", torch.zeros(1)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.scales", torch.zeros(1)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.signs", torch.zeros(1)),
                ("model.language_model.embed_tokens.trellis", torch.zeros(1)),
                ("model.language_model.embed_tokens.scales", torch.zeros(1)),
                ("model.language_model.embed_tokens.signs", torch.zeros(1)),
                ("model.language_model.layers.0.linear_attn.in_proj_a.weight", torch.ones(16, 128, dtype=torch.bfloat16)),
                ("model.language_model.layers.0.linear_attn.in_proj_b.weight", torch.ones(16, 128, dtype=torch.bfloat16)),
                ("model.language_model.norm.weight", torch.ones(128, dtype=torch.bfloat16)),
            ]
            tied_out = dict(cfg_tied.get_checkpoint_weight_mapper().apply(tied_stream))
            self.assertIn("model.language_model.embed_tokens.weight", tied_out)

            # Also verify hf_config tie_word_embeddings=True (even if tied_weights metadata omitted) falls back!
            cfg_hf_tied = UTQConfig.from_config({"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1})
            cfg_hf_tied.maybe_update_config(
                str(utq_dir), hf_config=types.SimpleNamespace(tie_word_embeddings=True)
            )
            cfg_hf_tied.tensors.pop("lm_head", None)
            with mock.patch(
                "vllm.config.get_current_vllm_config_or_none",
                return_value=types.SimpleNamespace(quant_config=cfg_hf_tied),
            ):
                vemb_hf_tied = VocabParallelEmbedding(64, 128, disable_tp=True, params_dtype=torch.bfloat16)
            self.assertIsInstance(vemb_hf_tied.quant_method, UnquantizedEmbeddingMethod)

            # Reject row partitions narrower than a Hadamard block.
            lm = UTQLinearMethod(
                cfg,
                "model.layers.0.linear_attn.out_proj",
                [("model.language_model.layers.0.linear_attn.out_proj", cfg.tensors["model.language_model.layers.0.linear_attn.out_proj"])],
            )
            with self.assertRaises(NotImplementedError):
                lm.create_weights(
                    types.SimpleNamespace(tp_size=2, prefix="model.layers.0.linear_attn.out_proj"),
                    64,
                    [128],
                    128,
                    128,
                    torch.bfloat16,
                )
            self.assertIsNotNone(UnquantizedLinearMethod)


@unittest.skipUnless(
    HAS_VLLM and HAS_CUDA and bool(os.environ.get("UTQ_VLLM_TEST_MODEL_DIR")),
    "Live GPU vLLM smoke test requires vllm + CUDA + UTQ_VLLM_TEST_MODEL_DIR env var",
)
class TestUtqVllmLiveGpuSmoke(unittest.TestCase):
    def test_vllm_offline_llm_generation_smoke(self) -> None:
        from vllm import LLM, SamplingParams

        from utq.vllm import register

        register()
        model_dir = os.environ["UTQ_VLLM_TEST_MODEL_DIR"]
        gpu_util = float(os.environ.get("UTQ_VLLM_TEST_GPU_UTIL", "0.35"))
        llm = LLM(
            model=model_dir,
            quantization="utq",
            tensor_parallel_size=1,
            max_model_len=1024,
            max_num_seqs=64,
            gpu_memory_utilization=gpu_util,
        )
        outs = llm.generate(
            ["The capital of France is"],
            SamplingParams(temperature=0.0, max_tokens=16),
        )
        self.assertTrue(len(outs) == 1 and len(outs[0].outputs[0].text.strip()) > 0)


if __name__ == "__main__":
    unittest.main()
