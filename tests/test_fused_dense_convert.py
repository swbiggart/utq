# SPDX-License-Identifier: Apache-2.0
"""Local CPU Phi-3 with grouped-query attention, independent of checkpoint downloads."""
from __future__ import annotations

import unittest

from utq.calibrate.discovery import _iter_layer_linear_groups, _iter_layer_non_moe_linear_groups

SHAPES = {"self_attn.qkv_proj": (256, 128), "self_attn.o_proj": (128, 128),
          "mlp.gate_up_proj": (768, 128), "mlp.down_proj": (128, 384)}


def tiny_phi():
    try:
        import torch
        from transformers import Phi3Config, Phi3ForCausalLM
    except ImportError as exc:
        raise unittest.SkipTest(str(exc)) from exc
    cfg = Phi3Config(vocab_size=64, hidden_size=128, intermediate_size=384, num_hidden_layers=1,
                     num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return Phi3ForCausalLM(cfg).cpu().eval(), torch.tensor([[1, 32, 4, 9]])


class PhiForward(unittest.TestCase):
    def test_executed_shapes(self):
        model, tokens = tiny_phi()
        layer = model.model.layers[0]
        seen = {}
        for name, mod in layer.named_modules():
            if name in SHAPES:
                def record(module, args, out, key=name):
                    seen[key] = (out.shape[-1], args[0].shape[-1])
                mod.register_forward_hook(record)
        model(input_ids=tokens, use_cache=False)
        self.assertEqual(seen, SHAPES)
        for enum in (_iter_layer_linear_groups, _iter_layer_non_moe_linear_groups):
            groups = enum(layer, "model.layers.0")
            self.assertEqual({n.removeprefix("model.layers.0."): tuple(m.weight.shape)
                              for n, _, _, m in groups}, SHAPES)
            self.assertEqual([r[1:3] for r in groups], [
                ("self_attn.qkv", "attn_in"), ("self_attn.o_proj", "attn_out"),
                ("mlp.gate_up", "mlp_in"), ("mlp.down", "mlp_dn"),
            ])

    def test_real_capture_and_binding(self):
        model, tokens = tiny_phi()
        import torch
        from utq._core.discovery import discover_targets
        from utq.calibrate.coverage import validate_bindings
        from utq.calibrate.hooks import capture_wave_hessians

        layer = model.model.layers[0]
        inputs = {}
        for name in SHAPES:
            def record(module, args, out, key=name):
                inputs[key] = args[0].detach().flatten(0, 1)
            layer.get_submodule(name).register_forward_hook(record)
        grams, *_, groups = capture_wave_hessians(
            model=model, layers_mod=[layer], layer_pfx="model.layers", wave=[0], use_moe_on_layer={0: False},
            moe_specs={}, moe_act_mode=0, moe_swiglu_limit=0, moe_linear_beta=0, cal_docs=[tokens],
            device=torch.device("cpu"),
        )
        for name, hkey in zip(SHAPES, ("self_attn.qkv", "self_attn.o_proj", "mlp.gate_up", "mlp.down")):
            x = inputs[name]
            torch.testing.assert_close(grams[0, hkey], (x.T @ x).double() / 4, rtol=0, atol=0)
        records = {k: ("F32", list(v.shape)) for k, v in model.state_dict().items()}
        expected = discover_targets(records)[1]
        validate_bindings(expected, [layer], [0], "model.layers", {}, groups)
        for shape in ([257, 128], [256, 127]):
            records["model.layers.0.self_attn.qkv_proj.weight"] = ("F32", shape)
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                validate_bindings(discover_targets(records)[1], [layer], [0], "model.layers", {}, groups)

    def test_signs_and_bias(self):
        from utq._core.model_specs import is_replaced_by_utq
        from utq.sequential.config import resolve_sign_group_tag

        for name, pipeline, calibrate in (("self_attn.qkv_proj", "qkv", "attn_in"),
                                          ("mlp.gate_up_proj", "gu", "mlp_in")):
            self.assertEqual(resolve_sign_group_tag(name), pipeline)
            self.assertEqual(resolve_sign_group_tag(name, "calibrate"), calibrate)
            self.assertEqual(resolve_sign_group_tag(name, "preserve"), "")
            self.assertTrue(is_replaced_by_utq(name + ".weight", {name}))
            self.assertFalse(is_replaced_by_utq(name + ".bias", {name}))

    def test_cli_routes(self):
        import pathlib
        import tempfile
        from test_target_coverage import headers, source
        from utq._cli_util import CliUsageError
        from utq.cli import build_parser
        from utq.cli.cmd_convert import _validate_and_plan

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            model = root / "model"
            model.mkdir()
            source(model / "model.safetensors", headers(SHAPES))
            corpus = root / "cal.jsonl"
            corpus.write_text('{"text":"hello"}\n')
            argv = ["convert", str(model), "-o", str(root / "out"), "-b", "4", "--dry-run"]
            for flags, why in [
                (["--preset", "max", "--mode", "sequential"], "sequential"),
                (["--pv-tune", "--pv-corpus", str(corpus)], "PV-Tuning"),
                (["--antithetic-mlp"], "antithetic"),
                (["--exclude-proj", "mlp.up_proj"], "whole fused"),
            ]:
                with self.subTest(flags=flags), self.assertRaisesRegex(CliUsageError, why):
                    _validate_and_plan(build_parser().parse_args(argv + flags))
            self.assertEqual(_validate_and_plan(build_parser().parse_args(argv))["mode"], "standard")
            self.assertFalse((root / "out").exists())
