# SPDX-License-Identifier: Apache-2.0
"""CPU parity for streamed and sequential calibration."""
import json
import pathlib
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import torch
    from torch import nn
except ImportError as exc:
    raise unittest.SkipTest("requires torch") from exc

from utq.calibrate.hessians import LmHeadHessianAccumulator
from utq.calibrate.stream import stream_calibrate_layers
from utq.pipeline import sequential_runner as seq
from utq.sequential.aux_embed import capture_lm_head_from_final_stream


class Mixer(nn.Module):
    def forward(self, x):
        return (x[..., :4] + 0.25 * x[..., 4:],)


class Decoder(nn.Module):
    def __init__(self, mixer, norm):
        super().__init__()
        self.model = nn.Module()
        width = 8 if mixer else 4
        self.model.embed_tokens = nn.Embedding(11, width)
        self.model.layers = nn.ModuleList([nn.Linear(width, width)])
        if mixer:
            self.model.hyper_connection_mixer = Mixer()
        self.norm_name = norm
        if norm:
            self.model.add_module(norm, nn.LayerNorm(4))
        self.lm_head = nn.Linear(4, 11)

    def forward(self, input_ids, use_cache=False):
        x = self.model.embed_tokens(input_ids)
        x = self.model.layers[0](x)
        self.clean = x
        if hasattr(self.model, "hyper_connection_mixer"):
            x = self.model.hyper_connection_mixer(x)[0]
        if self.norm_name:
            x = getattr(self.model, self.norm_name)(x)
        return self.lm_head(x)


class HeadCaptureTests(unittest.TestCase):
    def test_head_inputs_and_fisher(self):
        for mixer, norm in ((True, None), (False, "final_layernorm"), (True, "final_layer_norm"), (True, "norm")):
            with self.subTest(mixer=mixer, norm=norm), torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(81)
                model = Decoder(mixer, norm).eval()
                doc = torch.arange(263).reshape(1, -1) % 11
                inputs = []
                model.lm_head.register_forward_pre_hook(lambda _, args: inputs.append(args[0].reshape(-1, 4)))
                probs = model(doc).softmax(-1)
                expected = inputs.pop()
                fisher = (probs * (1 - probs)).mean((0, 1))
                for streamed in (True, False):
                    inputs.clear()
                    acc = LmHeadHessianAccumulator("lm_head", capture_fisher=True)
                    kw = dict(model=model, layer_pfx="model.layers", device=torch.device("cpu"),
                              lm_head_mod=model.lm_head, lm_head_acc=acc)
                    if streamed:
                        stream_calibrate_layers(
                            **kw, layers_mod=model.model.layers, capture_layer_ids=[], layers_per_wave=1,
                            use_moe_on_layer={}, moe_specs={}, moe_act_mode=0, moe_swiglu_limit=0.0,
                            moe_linear_beta=0.0, cal_docs=[doc], on_wave_captured=self.fail,
                        )
                    else:
                        capture_lm_head_from_final_stream(**kw, final_clean_tensors=[model.clean])
                    torch.testing.assert_close(torch.cat(inputs), expected, rtol=0, atol=0)
                    got, tokens, vocab = acc.finalize_fisher()
                    self.assertEqual((tokens, vocab), (263, 11))
                    torch.testing.assert_close(got.float(), fisher, atol=1e-7, rtol=1e-6)
                    torch.testing.assert_close(acc.finalize()[0].float(), expected.T @ expected / 263)


class SequentialWiringTests(unittest.TestCase):
    def test_precaptured_and_inline_alpha(self):
        cfg = SimpleNamespace(mode="sequential", shrink_alpha=200, seed=42, damp=0.001,
                              block_ldl=8, chunk_experts=2, warm_steps=64)
        for name, alpha in (("linear_attn.in_proj_qkv", 0.15), ("self_attn.q_proj", 0.25)):
            prefix = f"model.layers.0.{name}"
            module = nn.Linear(4, 4)
            target = SimpleNamespace(prefix=prefix, weight=module.weight, module=module, full_prefix=prefix,
                                     rel_name=name, hessian_key="input", sign_group="in")
            inputs = {"input": [torch.eye(4)]}
            with patch.object(seq, "encode_weight_qep", return_value=(SimpleNamespace(Wq_orig=None), {})) as spy:
                seq.encode_pipeline_target(
                    enc=None, tgt=target, H=torch.eye(4), h_dict={"input_cross": torch.eye(4)},
                    su_f32=None, t_rx2=4, t_cid=1, shared_H=True, cfg=cfg,
                )
                seq._encode_dense_group(
                    enc=None, enc_dev=torch.device("cpu"), lid=0, linears=(target,), c_in=inputs, q_in=inputs,
                    resolve_pair=lambda _: (4, 1), hp=seq.QepHyperparams(), cfg=cfg, deterministic=False, seed=42,
                    su_cache={}, acc=Mock(), refit_list=[], timings={"accum": 0.0, "viterbi": 0.0},
                )
                self.assertEqual(spy.call_count, 2)
                for call in spy.call_args_list:
                    kwargs = call.kwargs
                    self.assertEqual(kwargs["hyperparams"].effective_alpha(is_gdn=kwargs["is_gdn"]), alpha)

    def test_refit_diagnostics(self):
        for metrics, rate in (([], 0.0), ([{"scale_beta_reject_rate": 0.6}, {}], 0.3)):
            diag = seq.build_layer_diagnostics(layer_idx=0, is_moe=False, refit_list=metrics, m_acc=None,
                                               elapsed_s=0, stream_bytes_cpu=0, peak_rss_gib=0)
            self.assertEqual(diag.to_dict()["scale_beta_reject_rate"], rate)
            self.assertEqual(diag.scale_beta_clip_rate, 0.0)

    def test_direct_runner_moe_and_metadata(self):
        from test_utq_sequential import _MockUtqEncoder
        from utq._core.paths import read_safetensors_header
        from utq.calibrate.data import CalibrationConfig
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.ModuleList([nn.Module(), nn.Module()])
        for expert in layer.mlp.experts:
            for name in ("gate_proj", "up_proj", "down_proj"):
                expert.add_module(name, nn.Linear(128, 128, bias=False))
        model = SimpleNamespace(layers=[layer], config=SimpleNamespace(model_type="qwen3_moe"))
        clean = SimpleNamespace(hidden_2d=torch.randn(4, 128), top_k_idx=torch.tensor([[0], [1], [1], [0]]),
                                top_k_weights=torch.full((4, 1), 0.5))
        student = SimpleNamespace(hidden_2d=clean.hidden_2d + 0.1, top_k_idx=clean.top_k_idx.flip(0).clone(),
                                  top_k_weights=torch.full((4, 1), 0.8))
        hp = seq.QepHyperparams(pool_moe_c=True, weight_by_routing=True)

        def run_layer(**kw):
            kw["on_layer"](SimpleNamespace(layer_idx=0, layer_mod=layer, layer_pfx="layers.0",
                                           stream_bytes_cpu=lambda: 0))

        def subblocks(ctx, targets, **kw):
            kw["on_mlp_in"]({}, {}, [clean], [student])
            kw["on_mlp_out"]({}, {}, [clean], [student])
            return {}

        encode = seq.encode_weight_qep

        def encode_with_metrics(**kw):
            result, stats = encode(**kw)
            stats["scale_beta_reject_rate"] = 0.75 if kw["role"] == "down" else 0.0
            return result, stats

        with tempfile.TemporaryDirectory() as td, ExitStack() as patches:
            root = pathlib.Path(td)
            base, out = root / "model", root / "out"
            base.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3_moe","num_hidden_layers":1}')
            write_aligned_safetensors_streaming(
                base / "model.safetensors", [TensorWriteSpec("embed_tokens.weight", "BF16", [1, 128], bytes(256))]
            )
            corpus = root / "cal.jsonl"
            corpus.write_text('{"text":"Calibration sample."}\n')
            cfg = CalibrationConfig(model_dir=base, out_dirs={"2.0": out}, cal_path=corpus, cal_docs=1, cal_len=4,
                                    scope="experts", exclude_proj=("self_attn.k_proj",), require_license=False,
                                    finalize=False, no_tui=True)
            tok = SimpleNamespace(encode=lambda *a, **kw: list(range(8)))
            patch_in = patches.enter_context
            patch_in(patch("utq.calibrate.data._validate_calibrate_config", return_value=("cpu", 0)))
            patch_in(patch("utq.calibrate.data._load_hf_model", return_value=(tok, model)))
            patch_in(patch.object(seq, "_open_seq_encoder", return_value=(_MockUtqEncoder(), "mock", "CPU")))
            patch_in(patch.object(seq, "QepHyperparams", return_value=hp))
            patch_in(patch.object(seq, "run_dual_stream_layers", side_effect=run_layer))
            patch_in(patch.object(seq, "run_ordered_layer_subblocks", side_effect=subblocks))
            patch_in(patch.object(seq, "encode_weight_qep", side_effect=encode_with_metrics))
            warn = patch_in(patch.object(seq, "maybe_warn_low_expert_hits", wraps=seq.maybe_warn_low_expert_hits))
            norm = patch_in(patch.object(seq, "normalize_and_shrink_gram_and_cross",
                                         wraps=seq.normalize_and_shrink_gram_and_cross))
            down = patch_in(patch.object(seq.MoeDualGramAccumulator, "accumulate_down_docs", autospec=True,
                                         side_effect=seq.MoeDualGramAccumulator.accumulate_down_docs))
            seq.run_sequential_calibration(cfg, json_mode=True)
            warn.assert_called_once()
            self.assertEqual(warn.call_args.args[1], 128)
            self.assertFalse(warn.call_args.kwargs["already_warned"])
            self.assertEqual([c.kwargs["shrink_c_to_pool"] for c in norm.call_args_list], [True, False])
            down.assert_called_once()
            acc, docs = down.call_args.args[:2]
            self.assertTrue(acc.weight_by_routing)
            self.assertIs(warn.call_args.args[0], acc.hits)
            self.assertEqual(len(docs[0]), 4)
            expected = (clean.hidden_2d, student.hidden_2d, student.top_k_idx, student.top_k_weights)
            for actual, original in zip(docs[0], expected):
                self.assertIs(actual, original)
            header, _, _ = read_safetensors_header(out / "model-utq-L000.safetensors")
            meta = header["__metadata__"]
            self.assertEqual(meta["quant_mode"], "sequential")
            self.assertEqual(json.loads(meta["exclude_proj"]), ["linear_attn.out_proj", "self_attn.k_proj"])
            trajectory = json.loads((out / "trajectory_manifest.json").read_text())
            self.assertEqual(trajectory["layer_diagnostics"][0]["scale_beta_reject_rate"], 0.25)
