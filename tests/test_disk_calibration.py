# SPDX-License-Identifier: Apache-2.0
"""Offline physical-layer streaming, loop schedule and side-state parity."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from utq.calibrate import CalibrationConfig
from utq.calibrate import disk, runner
from utq.calibrate.disk import disk_calibrate_layers, load_disk_skeleton
from utq.calibrate.discovery import _discover_layer_moe_spec
from utq.calibrate.hooks import finalize_dense_wave_hessians, register_wave_hessian_hooks
from utq.calibrate.stream import stream_calibrate_layers


def _decoder():
    import torch
    from torch import nn

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(3, 24, 16) / 8)
            self.down_proj = nn.Parameter(torch.randn(3, 16, 12) / 8)

        def forward(self, x, ids):
            y = torch.zeros_like(x)
            for i in range(3):
                mask = (ids == i).any(-1)
                g, u = (x[mask] @ self.gate_up_proj[i].T).chunk(2, dim=-1)
                y[mask] = torch.nn.functional.silu(g) * u @ self.down_proj[i].T
            return y

    class Block(nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.kind = "shared" if idx % 2 else "full"
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(16, 16, bias=False)
            self.self_attn.indexer = nn.Module()
            self.self_attn.indexer.k_norm = nn.LayerNorm(16)
            self.mlp = nn.Module()
            self.mlp.experts = Experts()

        def forward(self, hidden_states, mask, *, side, topk):
            x = hidden_states[0]
            if self.kind == "full":
                keys = self.self_attn.indexer.k_norm(x.float())
                score = (x.float() @ keys.T).masked_fill(~mask, -torch.inf)
                side = score.topk(topk, dim=-1).indices
            elif side is None or side.size(1) != topk:
                raise ValueError("missing indexer state")
            context = (x[side] * mask.gather(1, side).unsqueeze(-1)).sum(1)
            h = x + self.self_attn.o_proj(context / topk)
            picked = h[:, :3].argmax(-1, keepdim=True)
            h = h + self.mlp.experts(h, picked)
            return h.unsqueeze(0), {"indices": side}

    class Decoder(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.embed_tokens = nn.Embedding(64, 16)
            self.layers = nn.ModuleList([Block(i) for i in range(6)])
            self.loop_damp_gates = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
            self.states = []

        def forward(self, input_ids, use_cache):
            cfg = self.config
            h = self.embed_tokens(input_ids)
            side = None
            positions = torch.arange(h.size(1))
            diff = positions[:, None] - positions[None, :]
            seed = None
            for visit, lid in enumerate([0, 1, 2, 3, 2, 3, 4, 5]):
                if visit == 2:
                    seed = h
                if visit in (2, 4):
                    h = h * self.loop_damp_gates[0](h).sigmoid() + seed
                if visit in (4, 6):
                    h = h.lerp(seed, self.loop_damp_gates[1](h).sigmoid())
                inner = 2 <= visit < 6
                mask = (diff >= 0) & (diff < (cfg.loop_swa_window if inner else h.size(1)))
                k = cfg.index_topk * (2 if inner else 1)
                h, state = self.layers[lid](h, mask, side=side, topk=k)
                side = state["indices"]
            self.states.append(h.clone())
            return h

    return Decoder


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "requires CPU torch and safetensors")
class DiskTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cfg = CalibrationConfig(root, stream_from_disk=True, activation_dir=root / "scratch",
                                     hessians_only=True, save_hessians_dir=root / "out", device="cpu")
        self.config = SimpleNamespace(model_type="glm_loop", loop_prelude_layers=2, loop_layers=2,
                                      loop_cycles=2, loop_coda_layers=2, loop_swa_window=7, index_topk=3)
        cls = _decoder()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(356)
            self.direct = cls(self.config).bfloat16().eval()
            for block in self.direct.layers:
                norm = block.self_attn.indexer.k_norm.float()
                norm.weight.data.uniform_(0.5, 1.5)
            self.docs = [torch.randint(64, (1, length)) for length in (19, 17, 23)]
        tensors = self.direct.state_dict()
        for i in range(2):
            for attr in ("weight", "bias"):
                tensors[f"loop_region_gate_1_{i}.{attr}"] = tensors.pop(f"loop_damp_gates.{i}.{attr}")
        # A split checkpoint and a stacked checkpoint must bind the same live expert layout.
        prefix = "layers.2.mlp.experts"
        for i, pair in enumerate(tensors.pop(prefix + ".gate_up_proj")):
            for name, part in zip(("gate_proj", "up_proj"), pair.chunk(2)):
                tensors[f"{prefix}.{i}.{name}.weight"] = part.clone()
        for i, down in enumerate(tensors.pop(prefix + ".down_proj")):
            tensors[f"{prefix}.{i}.down_proj.weight"] = down.clone()
        filenames = ["part-0.safetensors", "part-1.safetensors"]
        mapping = {k: filenames[i % 2] for i, k in enumerate(tensors)}
        for name in filenames:
            save_file({k: v for k, v in tensors.items() if mapping[k] == name}, root / name)
        (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))
        previous = sys.modules.get("transformers")
        sys.modules["transformers"] = SimpleNamespace(AutoTokenizer=Mock())
        if previous is None:
            self.addCleanup(sys.modules.pop, "transformers")
        else:
            self.addCleanup(sys.modules.__setitem__, "transformers", previous)
        with (
            patch("utq.calibrate.disk._load_hf_config_with_fallback", return_value=(self.config, False)),
            patch("utq.calibrate.disk._resolve_hf_model_class", return_value=cls),
        ):
            _, self.skeleton = load_disk_skeleton(self.cfg)
        self.assertTrue(all(t.is_meta for t in self.skeleton.parameters()))

    def options(self, decoder):
        specs = {i: _discover_layer_moe_spec(block, f"layers.{i}") for i, block in enumerate(decoder.layers)}
        return dict(use_moe_on_layer=dict.fromkeys(specs, True), use_dense_on_layer=dict.fromkeys(specs, True),
                    moe_specs=specs, moe_act_mode=0, moe_swiglu_limit=0.0, moe_linear_beta=0.0)

    def stream(self, callback):
        import torch

        disk_calibrate_layers(cfg=self.cfg, model=self.skeleton, capture_layer_ids=list(range(6)), cal_docs=self.docs,
                              device=torch.device("cpu"), on_wave_captured=callback, **self.options(self.skeleton))

    def test_nested_gate_aliases_and_strict_precision(self):
        import torch
        from torch import nn
        from safetensors.torch import save_file

        root = self.cfg.model_dir / "nested"
        root.mkdir()
        model = nn.Module()
        model.model = nn.Module()
        text = model.model.language_model = nn.Module()
        model._keep_in_fp32_modules_strict = ["root_scale"]
        text._keep_in_fp32_modules_strict = ["text_scale"]
        text.loop_damp_gates = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
        text.layers = nn.ModuleList([nn.Module()])
        block = text.layers[0]
        block.mlp = nn.Module()
        block.mlp.gate = nn.Linear(16, 3, bias=False)
        block.mlp.gate.register_buffer("e_score_correction_bias", torch.zeros(3))
        block.register_buffer("root_scale", torch.ones(1))
        block.text_scale = nn.Parameter(torch.ones(1))
        tensors = {k.replace("model.language_model.loop_damp_gates.", "loop_region_gate_1_"): v
                   for k, v in model.state_dict().items()}
        save_file(tensors, root / "model.safetensors")
        model.bfloat16()
        weights = disk._Weights(root, model, "model.language_model.layers", "cpu")
        with weights.bind(), weights.bind(0):
            for i, gate in enumerate(text.loop_damp_gates):
                for attr in ("weight", "bias"):
                    expected = tensors[f"loop_region_gate_1_{i}.{attr}"].bfloat16()
                    self.assertTrue(torch.equal(getattr(gate, attr), expected))
            self.assertEqual(block.mlp.gate.weight.dtype, torch.bfloat16)
            for value in (block.mlp.gate.e_score_correction_bias, block.root_scale, block.text_scale):
                self.assertEqual(value.dtype, torch.float32)
        text._keep_in_fp32_modules_strict.append("mlp.gate.weight")
        weights = disk._Weights(root, model, "model.language_model.layers", "cpu")
        with weights.bind(), weights.bind(0):
            self.assertEqual(block.mlp.gate.weight.dtype, torch.float32)

    def test_exact_loop_parity(self):
        import torch

        handles, grams, counts, gu, dn, hits, _ = register_wave_hessian_hooks(
            layers_mod=self.direct.layers, layer_pfx="layers", wave=list(range(6)), **self.options(self.direct),
        )
        with torch.no_grad():
            for doc in self.docs:
                self.direct(doc, use_cache=False)
        for handle in handles:
            handle.remove()
        dense = finalize_dense_wave_hessians(grams, counts)
        seen = []

        def check(wave, actual_dense, actual_gu, actual_dn, actual_hits, _):
            lid, = wave
            seen.append(lid)
            self.assertLess(self.config.index_topk, min(doc.size(1) for doc in self.docs))
            norm = self.skeleton.layers[lid].self_attn.indexer.k_norm
            self.assertEqual(norm.weight.dtype, torch.float32)
            self.assertTrue(torch.equal(norm.weight, self.direct.layers[lid].self_attn.indexer.k_norm.weight))
            self.assertEqual([i for i, block in enumerate(self.skeleton.layers)
                              if not next(block.parameters()).is_meta], [lid])
            self.assertEqual(set(actual_dense), {k for k in dense if k[0] == lid})
            for key, gram in actual_dense.items():
                self.assertEqual(gram.dtype, torch.float64)
                self.assertTrue(torch.equal(gram, dense[key]))
            for ref, actual in ((gu, actual_gu), (dn, actual_dn), (hits, actual_hits)):
                self.assertEqual(actual[lid].dtype, torch.float64)
                self.assertTrue(torch.equal(ref[lid], actual[lid]), lid)
            self.assertEqual(hits[lid].sum().item(), 59 * (2 if lid in (2, 3) else 1))
            self.assertTrue(any(self.cfg.activation_dir.rglob("*.bin")))

        self.stream(check)
        self.assertEqual(seen, list(range(6)))
        self.assertEqual(len(self.skeleton.states), 3)
        for ref, actual in zip(self.direct.states, self.skeleton.states):
            self.assertTrue(torch.equal(ref, actual))
        self.assertTrue(all(t.is_meta for t in self.skeleton.parameters()))
        self.assertEqual(list(self.cfg.activation_dir.iterdir()), [])

    def test_loop_requires_activation_directory(self):
        self.cfg.activation_dir = None
        with self.assertRaisesRegex(ValueError, "--activation-dir"):
            self.stream(self.fail)

    def test_tape_preflight_and_allocation_failure(self):
        self.config.hidden_size = 2048
        first = sum(doc.numel() * (16 * 2 + self.config.index_topk * 8) for doc in self.docs)
        required = (64 << 30) + int(1.25 * first * 8)
        with patch.object(disk.shutil, "disk_usage", return_value=SimpleNamespace(free=required - 1)):
            with self.assertRaisesRegex(ValueError, f"need {required} bytes"):
                self.stream(self.fail)
        self.assertEqual(list(self.cfg.activation_dir.iterdir()), [])
        with patch.object(disk.os, "posix_fallocate", create=True, side_effect=OSError(28, "disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.stream(self.fail)
        self.assertEqual(list(self.cfg.activation_dir.iterdir()), [])
        self.assertTrue(all(t.is_meta for t in self.skeleton.parameters()))

    def test_partial_capture_stops_at_last_requested_visit(self):
        self.cfg.layers = [2]
        self.cfg.scope = "experts"
        self.cfg.cal_path = self.cfg.model_dir / "docs.txt"
        self.cfg.cal_path.write_text("sample")
        with (
            patch("utq.calibrate.coverage.calibration_targets", return_value=None),
            patch.object(runner, "load_disk_skeleton", return_value=(None, self.skeleton)),
            patch.object(runner, "load_mixed_calibration_tokens", return_value=self.docs),
            patch("utq.calibrate.hessians.discover_lm_head", return_value=("lm_head", Mock(), "ok")),
            patch.object(disk, "_run_step", wraps=disk._run_step) as replay,
        ):
            info = runner.run_calibration(self.cfg)
        self.assertEqual(info["lm_head_hessian"]["reason"], "partial_layers_subset")
        self.assertEqual([c.args[3] for c in replay.call_args_list], list(range(5)))
        self.assertEqual(info["layers"], [2])
        self.assertFalse(self.skeleton.states)

    def test_cap_and_exception_cleanup(self):
        self.cfg.activation_cap_gib = 1e-9
        with self.assertRaisesRegex(ValueError, "--activation-cap-gib"):
            self.stream(self.fail)
        self.assertEqual(list(self.cfg.activation_dir.iterdir()), [])
        self.assertTrue(all(t.is_meta for t in self.skeleton.parameters()))
        self.assertFalse(any(m._forward_hooks for m in self.skeleton.modules()))

    def test_legacy_refuses_loop(self):
        with self.assertRaisesRegex(ValueError, "glm_loop.*--stream-from-disk"):
            stream_calibrate_layers(model=self.direct, layers_mod=self.direct.layers, layer_pfx="layers",
                                    capture_layer_ids=[0], layers_per_wave=1, cal_docs=[], device="cpu",
                                    lm_head_acc=None, on_wave_captured=self.fail, **self.options(self.direct))
