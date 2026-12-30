# SPDX-License-Identifier: Apache-2.0
"""CPU-only expert measurement and default planning regressions."""

from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from utq.cli import build_parser
from utq.cli.common import _resolve_preset
from utq.index import _defaults
from utq.pack import decode_f16_b64, decode_u32_b64, encode_u32_b64
from utq.pipeline import runner
from utq.pipeline.config import QuantizeConfig


class PlanningTests(unittest.TestCase):
    def test_options(self):
        parser = build_parser()
        args = parser.parse_args(["index", "plan"])
        self.assertEqual((args.max_k, args.rare_prior, args.traffic_power), (3, 0.1, 0.7))
        self.assertEqual(_defaults.normalized_weights(args.role_weights), [0.28, 0.32, 0.4])
        self.assertEqual(_defaults.protected_count(args.protect_early_layers, 32), 5)
        self.assertEqual(_defaults.protected_count("auto", 2), 1)
        for command in (["index", "plan"], ["mix"]):
            args = parser.parse_args(
                [
                    *command,
                    "--max-k",
                    "1",
                    "--rare-prior",
                    "0",
                    "--traffic-power",
                    "0",
                    "--role-weights",
                    "1,1,2",
                    "--protect-early-layers",
                    "0",
                ]
            )
            kw = _defaults.planner_options(args)
            self.assertEqual((kw["max_k"], kw["rare_prior"], kw["traffic_power"]), (1, 0, 0))
            self.assertEqual(_defaults.protected_count(kw["protect_early_layers"], 48), 0)
            self.assertEqual(_defaults.normalized_weights(kw["role_weights"]), [0.25, 0.25, 0.5])
        self.assertEqual(_resolve_preset("balanced", None, None), (8, 128))
        self.assertEqual(_resolve_preset("balanced", 1, 17), (1, 17))
        for raw in ("0,1,2", "1,1", "1,nan,3"):
            with self.assertRaises(ValueError):
                _defaults.parse_weights(raw)

    def test_traffic(self):
        index = {
            "source_stats": {"t": {"0": {"projections": {"up_proj": {"expert_hits_u32_b64": encode_u32_b64([9, 1])}}}}}
        }

        def shares(profile=None, power=0.5):
            return _defaults.layer_traffic(index, {"0": 2}, ["t"], {"general": 1}, profile, 0.1, power)["0"]

        self.assertAlmostEqual(shares()[0], 0.725)
        self.assertEqual(shares(power=0), [0.5, 0.5])
        explicit = shares({"layers": {"0": dict(num_experts=2, routing_weight_sq_sum_f64=[0, 1])}})
        self.assertAlmostEqual(explicit[0], 0.05)
        self.assertAlmostEqual(explicit[1], 0.95)
        index["source_stats"]["t"]["0"]["projections"]["up_proj"].clear()
        self.assertEqual(shares(), [0.5, 0.5])


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "requires CPU torch"
)
class MeasurementTests(unittest.TestCase):
    def test_ratios_against_unrotated_bf16_weights(self):
        import torch
        from utq.encode.math_ops import quantize_weight_utq

        class Encoder:
            torch_device = "cpu"

            def pack_su_device(self, su):
                return torch.zeros(su.numel() // 32, dtype=torch.int32)

            def quantize_device_ldlq(self, w, _l, _shared, _lut, _cb, rx2, **kwargs):
                e, n, k = w.shape
                words = torch.zeros(e, n // 32, k // 8, 4 * rx2, dtype=torch.int32)
                return w.round(), words, 1, 0

        rng = torch.Generator().manual_seed(31)
        w = torch.randn(3, 32, 128, generator=rng).to(torch.bfloat16)
        h = torch.randn(3, 128, 128, generator=rng).double()
        h = h @ h.mT + torch.eye(128)
        signs = torch.ones(128)
        signs[::3] = -1
        for shared in (True, False):
            gram = h[0] if shared else h
            result = quantize_weight_utq(
                Encoder(), w, gram, signs, 6, shared_H=shared, chunk_experts=2, return_wq=True
            )
            diff = w.double() - result.Wq_orig.double()
            num = ((diff @ gram) * diff).sum(dim=(-2, -1))
            den = ((w.double() @ gram) * w.double()).sum(dim=(-2, -1))
            for value, expected in zip(result.expert_h_err, (num / den).tolist()):
                self.assertAlmostEqual(value, expected, places=6)

    def test_source_measurement_resume_and_partial_runs(self):
        import torch
        from safetensors.torch import save_file

        class Encoder:
            torch_device = "cpu"

            def pack_su_device(self, su):
                return torch.zeros(su.numel() // 32, dtype=torch.int32)

            def quantize_device_ldlq(self, w, _l, _shared, _lut, _cb, rx2, **kwargs):
                e, n, k = w.shape
                words = torch.zeros(e, n // 32, k // 8, 4 * rx2, dtype=torch.int32)
                return torch.zeros_like(w), words, 1, 0

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out, h = root / "model", root / "quant", root / "h"
            src.mkdir()
            h.mkdir()
            (src / "config.json").write_text(
                json.dumps(
                    dict(
                        model_type="mixtral",
                        num_hidden_layers=2,
                        hidden_size=128,
                        num_local_experts=3,
                        intermediate_size=128,
                    )
                )
            )
            tensors = {}
            for lid in range(2):
                for role in ("gate_proj", "up_proj", "down_proj"):
                    for e in range(3):
                        tensors[f"model.layers.{lid}.mlp.experts.{e}.{role}.weight"] = torch.ones(
                            128, 128, dtype=torch.bfloat16
                        )
                gram = torch.eye(128, dtype=torch.float64).repeat(3, 1, 1)
                torch.save(
                    dict(gate_up=gram, down=gram, hits=torch.tensor([10.0, 20.0, 30.0])), h / f"layer_{lid:03d}.pt"
                )
            save_file(tensors, src / "model.safetensors")
            cfg = QuantizeConfig(
                src,
                out,
                scope="experts",
                chunk_experts=2,
                require_license=False,
                finalize=False,
                hessian_dir=h,
                layers=[0],
                shard_pool_dir=root / "pool",
            )
            with (
                mock.patch.object(runner, "_resolve_quantize_backend", return_value=("metal", [0])),
                mock.patch.object(runner, "ensure_libutq_metal_enc", return_value=(None, None)),
                mock.patch.object(runner, "UtqMetalEncoder", side_effect=lambda **kw: nullcontext(Encoder())),
            ):
                runner.quantize_model_builtin(cfg)
                path = out / "utq_stats.json"
                self.assertEqual(set(json.loads(path.read_text())["layers"]), {"0"})
                cfg.layers = [1]
                runner.quantize_model_builtin(cfg)
                data = path.read_bytes()
                from utq.index.builder import _inspect_local_source

                stats = json.loads(data)
                self.assertEqual(_inspect_local_source(out)["stats_embedded"], stats)
                self.assertEqual(stats["metric_source"], "encoder_measurement")
                self.assertEqual(set(stats["layers"]), {"0", "1"})
                for layer in stats["layers"].values():
                    self.assertEqual(len(layer["projections"]), 3)
                    for proj in layer["projections"].values():
                        self.assertEqual(decode_u32_b64(proj["expert_hits_u32_b64"]), [10, 20, 30])
                        self.assertEqual(decode_f16_b64(proj["h_err_f16_b64"]), [1.0, 1.0, 1.0])
                path.unlink()
                cfg.layers = None
                result = runner.quantize_model_builtin(cfg)
                self.assertEqual(result["skipped_resumed_layers"], [0, 1])
                self.assertEqual(path.read_bytes(), data)
                (out / "model-utq-L000.safetensors").unlink()
                result = runner.quantize_model_builtin(cfg)
                self.assertEqual(result["reused_pool_layers"], [0])
                self.assertEqual(path.read_bytes(), data)
                offline = json.dumps({"metric_source": "offline_eval", "layers": {}}).encode()
                path.write_bytes(offline)
                runner.quantize_model_builtin(cfg)
                self.assertEqual(path.read_bytes(), offline)
                for corrupt in (b"", b"{", b"[]"):
                    path.write_bytes(corrupt)
                    runner.quantize_model_builtin(cfg)
                    self.assertEqual(json.loads(path.read_bytes())["metric_source"], "encoder_measurement")
