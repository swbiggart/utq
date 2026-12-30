# SPDX-License-Identifier: Apache-2.0
"""Offline checks for expert statistics, memory placement and multi-tier encoding."""
from __future__ import annotations

from contextlib import nullcontext, redirect_stdout
import hashlib
import io
import shutil
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from utq._core.shard import ShardProvenance
from utq.calibrate import CalibrationConfig, hooks, quant, runner
from utq.cli import main
from utq.index.stats import compute_source_stats
from utq.calibrate.discovery import _discover_layer_moe_spec
from utq.calibrate.quant import quantize_moe_wave_layer
from utq.encode import math_ops
from utq.index import _defaults
from utq.pack import decode_f16_b64, decode_u32_b64, default_codebook_for_bpw_x2, encode_u32_b64

TORCH = importlib.util.find_spec("torch") is not None


class SensitivityTests(unittest.TestCase):
    def test_nested_memory_limits_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            cgroup = proc / "cgroup"
            child = cgroup / "job"
            child.mkdir(parents=True)
            (proc / "self").mkdir()
            (proc / "self/cgroup").write_text("0::/job\n")
            self.assertEqual(quant._available_ram_bytes(proc, cgroup), 0)
            (proc / "meminfo").write_text("MemAvailable: 123 kB\n")
            (child / "memory.max").write_text("max")
            self.assertEqual(quant._available_ram_bytes(proc, cgroup), 123 * 1024)
            for group, maximum in ((cgroup, 8000), (child, 7000)):
                (group / "memory.max").write_text(str(maximum))
                (group / "memory.current").write_text("6000")
                (group / "memory.stat").write_text("file_mapped 100\nfile 500\n")
            self.assertEqual(quant._available_ram_bytes(proc, cgroup), 1500)
            (child / "memory.max").write_text("max")
            self.assertEqual(quant._available_ram_bytes(proc, cgroup), 2500)

    def test_extraction_reserve(self):
        spec = SimpleNamespace(num_experts=256, hidden_dim=6144, intermediate_dim=2048)
        # The 72 GiB gate/up and 8 GiB down accumulators are resident when admission runs.
        with patch.object(quant, "_available_ram_bytes", return_value=(156 - 72 - 8) << 30):
            self.assertFalse(quant._can_cache_rotation(spec, 6144, 6144))
            self.assertTrue(quant._can_cache_rotation(spec, 2048, 2048))
        # Gate/up needs 36 GiB lower + 36 GiB extraction peak + 32 GiB reserve = 104 GiB.
        with patch.object(quant, "_available_ram_bytes", return_value=(104 << 30) - 1):
            self.assertFalse(quant._can_cache_rotation(spec, 6144, 6144))
        with patch.object(quant, "_available_ram_bytes", return_value=104 << 30):
            self.assertTrue(quant._can_cache_rotation(spec, 6144, 6144))
        spec = SimpleNamespace(num_experts=512, hidden_dim=8192, intermediate_dim=4096)
        with patch.object(quant, "_available_ram_bytes", return_value=156 << 30):
            self.assertFalse(quant._can_cache_rotation(spec, 8192, 8192))

    def test_traffic_guard_and_blending(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sens.json"
            projection = {"expert_hits_u32_b64": encode_u32_b64([9, 1])}
            index = {"source_stats": {"a": {"0": {"projections": {"gate_proj": projection}}}}}

            def shares(row, power=0, amount=1, included=True, profile=None):
                path.write_text(json.dumps({"includes_traffic": included, "layers": {"0": row}}))
                return _defaults.layer_traffic(index, {"0": 2}, ["a"], {"general": 1}, profile, 0, power,
                                               sensitivity_file=path, sensitivity_blend=amount)["0"]

            self.assertEqual(shares([1, 3]), [0.25, 0.75])
            self.assertEqual(shares([1, 3], amount=0.5), [0.375, 0.625])
            self.assertAlmostEqual(shares([1, 3], power=1, included=False)[0], 0.45)
            with self.assertRaisesRegex(ValueError, "--traffic-power 0"):
                shares([1, 3], power=0.7)
            with self.assertRaisesRegex(ValueError, "--traffic-power 0"):
                shares([1, 3], profile={})
            for row in ([1], [True, 1], [1, -1], [0, 0], [2, float("nan")]):
                with self.assertRaises(ValueError):
                    shares(row)
            with self.assertRaisesRegex(ValueError, "--sensitivity-blend"):
                shares([1, 2], amount=1.01)


class _Encoder:
    torch_device = "cpu"

    def pack_su_device(self, su):
        import torch

        bits = (su > 0).to(torch.int64).view(-1, 32)
        return (bits << torch.arange(32)).sum(1).int()

    def quantize_device_ldlq(self, w, lower, shared, lut, cb, precision, **kwargs):
        import torch

        assert not shared
        e, n, k = w.shape
        # Exercise the actual per-expert feedback, scale refit, error reductions and writer.
        rounded = ((w + 0.01 * torch.bmm(w, lower)) * precision).round() / precision
        words = torch.empty(e, n // 32, k // 8, 4 * precision, dtype=torch.int32)
        for i in range(e):
            digest = hashlib.sha256(lower[i].contiguous().numpy().tobytes() + rounded[i].numpy().tobytes())
            words[i].fill_(int.from_bytes(digest.digest()[:4], "little", signed=True))
        return rounded, words, e, 0


def _encode(root, tiers):
    import torch

    rng = torch.Generator().manual_seed(137)
    experts = SimpleNamespace(gate_up_proj=torch.randn(5, 256, 256, generator=rng).bfloat16(),
                              down_proj=torch.randn(5, 256, 128, generator=rng).bfloat16())
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=experts))
    spec = _discover_layer_moe_spec(layer, "model.language_model.layers.0")
    dirs = {str(tier): root / str(tier) for tier in tiers}
    for directory in dirs.values():
        directory.mkdir(parents=True)
    cfg = CalibrationConfig(root, out_dirs=dirs, chunk_experts=2, scope="experts", finalize=False)
    hits = torch.tensor([0, 99, 32, 256, 513], dtype=torch.float64)

    def gram(width):
        x = torch.randn(5, width, width, generator=rng).double()
        x[0].zero_()
        return x @ x.mT

    def provenance(key, lid, mode):
        bpw = int(float(key) * 2)
        return ShardProvenance(bpw, default_codebook_for_bpw_x2(bpw), None, None, cfg.block_ldl, True, "cal",
                               cfg.seed, cfg.damp, cfg.warm_steps, "Qwen4", "b" * 16, cfg.scope,
                               "hf_calibrate", "185d710a87e2", cfg.shrink_alpha, hessian_mode=mode)

    quantize_moe_wave_layer(
        cfg=cfg, enc=_Encoder(), lid=0, mspec=spec, h_gu_raw=gram(256), h_dn_raw=gram(128), hits_l=hits,
        device=torch.device("cpu"), plan_objs=dict.fromkeys(dirs), proj_ov_maps={key: {} for key in dirs},
        make_prov=provenance, layer_results={key: {} for key in dirs},
    )
    return {key: hashlib.sha256((d / "model-utq-L000.safetensors").read_bytes()).hexdigest()
            for key, d in dirs.items()}


@unittest.skipUnless(TORCH, "requires CPU torch")
class ExpertTests(unittest.TestCase):
    def test_fixed_reduction_and_chunked_storage(self):
        import torch

        rng = torch.Generator().manual_seed(89)
        hits = torch.arange(37).double()
        for deterministic in (False, True):
            for dtype in (torch.float32, torch.float64):
                x = torch.randn(37, 39, 39, dtype=dtype, generator=rng)
                raw = x @ x.mT
                raw[0].zero_()
                before = raw.clone()
                pool = raw.double().sum(0) / hits.sum().item()
                for alpha in (0.0, 37.7):
                    h = (raw.double() + alpha * pool) / (hits + alpha).clamp_min(1).view(-1, 1, 1)
                    expected = 0.5 * (h + h.mT)
                    if alpha == 0:
                        expected[0] = torch.eye(39).double()
                    for size in (1, 7, 37):
                        actual = math_ops.compute_heff_shrinkage(raw, hits, alpha, chunk_experts=size,
                                                                  deterministic=deterministic)
                        self.assertTrue(torch.equal(expected.view(torch.int64), actual.view(torch.int64)))
                        self.assertTrue(torch.equal(before, raw))
                    owned = raw.double().clone()
                    result = math_ops.compute_heff_shrinkage(owned, hits, alpha, inplace=True)
                    self.assertEqual(owned.data_ptr(), result.data_ptr())
                    self.assertTrue(torch.equal(result, expected))

    @unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("numpy"),
                         "requires safetensors and numpy")
    def test_shared_factors_and_source_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiers = (2.5, 4.0, 5.0)
            expected = {}
            encode = math_ops.quantize_weight_utq

            def capture(**kwargs):
                result = encode(**kwargs)
                expected.setdefault(kwargs["rate_x2"], []).append(result.expert_h_err)
                return result

            with (
                patch.object(quant, "_available_ram_bytes", return_value=128 << 30),
                patch.object(math_ops, "quantize_weight_utq", side_effect=capture),
                patch.object(math_ops, "rotate_hessian_su_h128", wraps=math_ops.rotate_hessian_su_h128) as rotate,
                patch.object(math_ops, "compute_ldlq_factor_fp64", wraps=math_ops.compute_ldlq_factor_fp64) as factor,
            ):
                shared = _encode(root / "shared", tiers)
                self.assertEqual((rotate.call_count, factor.call_count), (6, 6))
            # Only down fits. Gate and up factor each chunk separately at every tier.
            with (
                patch.object(quant, "_available_ram_bytes", return_value=(32 << 30) + 3 * 4 * 5 * 256 * 128 + 5 * 128**2 * 4),
                patch.object(math_ops, "expert_factors", wraps=math_ops.expert_factors) as chunks,
            ):
                self.assertEqual(_encode(root / "mixed", tiers), shared)
                self.assertEqual(chunks.call_count, 3 + 2 * 3 * len(tiers))
            for tier in tiers:
                key = str(tier)
                uncached = _encode(root / "single", [tier])
                self.assertEqual(shared[key], uncached[key])
                data = (root / "shared" / key / "utq_stats.json").read_bytes()
                self.assertEqual(data, (root / "single" / key / "utq_stats.json").read_bytes())
                stats = json.loads(data)
                self.assertEqual(stats["ref_mode"], "source")
                projs = stats["layers"]["0"]["projections"]
                self.assertEqual(set(projs), {"gate_proj", "up_proj", "down_proj"})
                for name, errors in zip(("gate_proj", "up_proj", "down_proj"), expected[int(tier * 2)]):
                    proj = projs[name]
                    self.assertEqual(proj["H_err"], errors)
                    self.assertEqual(proj["moe_hits"], [0, 99, 32, 256, 513])
                    self.assertEqual(decode_u32_b64(proj["expert_hits_u32_b64"]), proj["moe_hits"])
                    for exact, packed in zip(proj["H_err"], decode_f16_b64(proj["h_err_f16_b64"])):
                        self.assertGreater(exact, 0)
                        self.assertAlmostEqual(exact, packed, delta=exact * 0.001)
            self.assertFalse(list(root.rglob("*.pt")))

    @unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("numpy"),
                         "requires safetensors and numpy")
    def test_index_stats_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _encode(root, [3])
            source = root / "3"
            path = source / "utq_stats.json"
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "--overwrite"):
                compute_source_stats(source)
            self.assertEqual(path.read_bytes(), original)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["index", "stats", str(source), "--overwrite", "--json"]), 0)
            self.assertEqual(json.loads(path.read_bytes())["metric_source"], "scale_energy_proxy")
            path.write_bytes(b"{truncated")
            with self.assertRaisesRegex(ValueError, "--overwrite"):
                compute_source_stats(source)
            self.assertEqual(path.read_bytes(), b"{truncated")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["index", "stats", str(source), "--overwrite", "--json"]), 0)
            self.assertEqual(json.loads(path.read_bytes())["metric_source"], "scale_energy_proxy")

    @unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("numpy"),
                         "requires safetensors and numpy")
    def test_calibration_pool_and_resume_without_hessians(self):
        import torch

        rng = torch.Generator().manual_seed(278)
        layers = []
        for _ in range(2):
            experts = SimpleNamespace(gate_up_proj=torch.randn(3, 256, 128, generator=rng).bfloat16(),
                                      down_proj=torch.randn(3, 128, 128, generator=rng).bfloat16())
            layers.append(SimpleNamespace(mlp=SimpleNamespace(experts=experts)))
        model = SimpleNamespace(model=SimpleNamespace(layers=layers), config=SimpleNamespace())

        def capture(*, target_layers, on_wave, **kwargs):
            for lid in target_layers:
                gram = torch.eye(128).double().repeat(3, 1, 1)
                hits = torch.tensor([1, 3, lid + 2]).double()
                on_wave([lid], {}, {lid: gram}, {lid: gram.clone()}, {lid: hits}, {})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            corpus = root / "text"
            corpus.write_text("sample")
            cfg = CalibrationConfig(source, cal_path=corpus, cal_docs=1, cal_len=8, scope="experts",
                                    out_dirs={k: root / k for k in ("3", "4")}, shard_pool_dir=root / "pool",
                                    save_hessians_dir=root / "grams", require_license=False, finalize=False)
            with (
                patch.object(runner, "_validate_calibrate_config", return_value=("cpu", 0)),
                patch.object(runner, "_load_hf_model", return_value=(None, model)),
                patch.object(runner, "load_mixed_calibration_tokens", return_value=[torch.arange(8).view(1, -1)]),
                patch.object(runner, "ensure_libutq_enc", return_value=None),
                patch.object(runner, "UtqCudaEncoder", return_value=nullcontext(_Encoder())),
                patch.object(runner, "_run_calibration_waves", side_effect=capture) as waves,
            ):
                runner.run_calibration(cfg)
                self.assertTrue(list(cfg.save_hessians_dir.glob("*.pt")))
                shutil.rmtree(cfg.save_hessians_dir)
                cfg.save_hessians_dir = None
                expected = {k: (d / "utq_stats.json").read_bytes() for k, d in cfg.out_dirs.items()}
                shutil.rmtree(root / "3")
                (root / "4/utq_stats.json").unlink()
                result = runner.run_calibration(cfg)
                self.assertEqual(result["3"]["reused_pool_layers"], [0, 1])
                self.assertEqual(result["4"]["skipped_resumed_layers"], [0, 1])
                for key, directory in cfg.out_dirs.items():
                    path = directory / "utq_stats.json"
                    self.assertEqual(path.read_bytes(), expected[key])
                    self.assertEqual(set(json.loads(path.read_bytes())["layers"]), {"0", "1"})
                    path.unlink()
                cfg.shard_pool_dir = None
                result = runner.run_calibration(cfg)
                self.assertEqual(result["3"]["skipped_resumed_layers"], [0, 1])
                self.assertEqual(waves.call_count, 1)
                self.assertFalse(list(root.rglob("*.pt")))

                # A valid record from a different tier has the wrong shard digest.
                name = "model-utq-L000.stats.json"
                shutil.copyfile(root / "4" / name, root / "3" / name)
                (root / "3/utq_stats.json").unlink()
                result = runner.run_calibration(cfg)
                self.assertEqual(waves.call_args.kwargs["target_layers"], [0])
                self.assertEqual(result["3"]["encoded_layers"], 1)
                self.assertEqual(result["4"]["encoded_layers"], 0)
                self.assertEqual((root / "3/utq_stats.json").read_bytes(), expected["3"])

            index, plan = root / "index.json", root / "recipe.json"
            with (
                patch("utq.cli.cmd_index_ops._resolve_hf_token", return_value=None),
                patch("utq.cli.cmd_index._resolve_hf_token", return_value=None),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main(["index", "build", "--source", str(root / "3"), "--source", str(root / "4"),
                                       "--base-model", "example/decoder", "-o", str(index)]), 0)
                self.assertEqual(main(["index", "plan", "--index", str(index), "--target-bytes", "1000000",
                                       "--tie-mode", "gud", "-o", str(plan)]), 0)
            self.assertTrue(plan.is_file())

    def test_padded_rotation_fallback(self):
        import torch

        cfg = CalibrationConfig(Path("."), out_dirs={"3": Path("a"), "4": Path("b")})
        spec = SimpleNamespace(num_experts=2, hidden_dim=129, intermediate_dim=128)
        required = (32 << 30) + 3 * 4 * 2 * 129 * 128 + 2 * 256**2 * 12
        for free in (required - 1, required):
            gu, dn = (torch.eye(n, dtype=torch.float64).repeat(2, 1, 1) for n in (129, 128))
            with patch.object(quant, "_available_ram_bytes", return_value=free):
                gate, up, down = quant._moe_groups(cfg, 0, spec, gu, dn, torch.ones(2).double(), torch.device("cpu"))
            self.assertIs(gate, up)
            self.assertIsNotNone(down[-1])
            self.assertEqual(gate[-1] is None, free < required)
            self.assertEqual(gate[-2] is None, free >= required)

    def test_borrow_reserve_and_transfer(self):
        import torch

        owner, peer = torch.device("cuda:2"), torch.device("cuda:5")
        layer = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=owner)]))
        spec = SimpleNamespace(num_experts=3, hidden_dim=16, intermediate_dim=8)
        need = 8 * 3 * (16**2 + 8**2 + 1)
        free = {}
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "mem_get_info", side_effect=[(need + 99, 0), (need + 100, 0)]) as info,
        ):
            def select():
                return hooks._select_moe_accum_device(layer, spec, free, gpus=[5, 2], reserve_bytes=100)

            self.assertEqual(select(), peer)
            self.assertEqual(select(), torch.device("cpu"))
            self.assertEqual([c.args[0] for c in info.call_args_list], [2, 5])
            self.assertEqual(free[5], 100)

        copies = []

        class Tensor:
            def __init__(self, value, device):
                self.value, self.device = value, device

            def to(self, device=None, dtype=None):
                if device is not None and device != self.device:
                    copies.append((tuple(self.value.shape), device))
                return Tensor(self.value.to(dtype=dtype), device or self.device)

            def float(self):
                return self.to(dtype=torch.float32)

            @property
            def T(self):
                return Tensor(self.value.T, self.device)

            def add_(self, other):
                self.value.add_(other.value)

        def mm(a, b):
            self.assertEqual((a.device, b.device), (peer, peer))
            return Tensor(a.value @ b.value, peer)

        x = torch.arange(48).view(3, 16).bfloat16()
        target = Tensor(torch.zeros(16, 16).double(), peer)
        with patch.object(torch, "matmul", side_effect=mm):
            hooks._accumulate_gram(target, Tensor(x, owner))
        self.assertTrue(torch.equal(target.value, (x.float().T @ x.float()).double()))
        self.assertEqual(copies, [((3, 16), peer)])

        # Exercise a real buffered hook with CUDA placement emulated on CPU.
        class Experts(torch.nn.Module):
            def forward(self, values, ids):
                return values

        experts = Experts()
        experts.gate_up_proj = torch.ones(3, 16, 16)
        experts.down_proj = torch.ones(3, 16, 8)
        block = SimpleNamespace(mlp=SimpleNamespace(experts=experts), parameters=layer.parameters)
        stacked = _discover_layer_moe_spec(block, "layers.0")
        flushes = []
        zeros, matmul, add = torch.zeros, torch.matmul, hooks._accumulate_gram

        def allocate(shape, *, dtype, device):
            if len(shape) == 1:
                return zeros(shape, dtype=dtype, device=device)
            self.assertEqual(device, peer)
            return [Tensor(zeros(shape[1:], dtype=dtype), peer) for _ in range(shape[0])]

        def dispatch(a, b):
            return mm(a, b) if isinstance(a, Tensor) else matmul(a, b)

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "mem_get_info", side_effect=[(need, 0), (need + (6 << 30), 0)]),
            patch.object(torch, "zeros", side_effect=allocate),
        ):
            handles, _, _, gu, dn, hits, _ = hooks.register_wave_hessian_hooks(
                layers_mod=[block], layer_pfx="layers", wave=[0], use_moe_on_layer={0: True}, moe_specs={0: stacked},
                moe_act_mode=0, moe_swiglu_limit=0.0, moe_linear_beta=0.0, gpus=[2, 5], moe_flush_docs=3,
                moe_flush_callbacks=flushes,
            )
        for handle in handles:
            self.addCleanup(handle.remove)
        ids = torch.tensor([[1], [1], [1]])
        copies.clear()
        with (
            patch.object(torch, "matmul", side_effect=dispatch),
            patch.object(hooks, "_accumulate_gram", side_effect=lambda dest, src: add(dest, Tensor(src, owner))),
        ):
            experts(x, ids)
            experts(x, ids)
            self.assertEqual(copies, [])
            flushes[0]()
        self.assertEqual(copies, [((6, 16), peer), ((6, 8), peer)])
        self.assertEqual(hits[0].tolist(), [0, 6, 0])
        self.assertTrue(torch.equal(gu[0][1].value, 2 * target.value))
        self.assertGreater(dn[0][1].value.sum(), 0)
