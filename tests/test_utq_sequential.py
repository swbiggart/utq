# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v0.2.1 sequential aux-sim, embed/lm_head capture, determinism, and multi-GPU runner."""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

HAS_TORCH = importlib.util.find_spec("torch") is not None

from utq.calibrate.data import CalibrationConfig, _validate_calibrate_config  # noqa: E402
from utq.calibrate.hybrid import (  # noqa: E402
    TargetRateSpec,
    parse_calibrate_target_spec,
    resolve_target_extra_rates,
    validate_sequential_target_overrides,
)
from utq.sequential import config as seq_config_mod  # noqa: E402
from utq.sequential.aux_embed import run_sequential_aux_embed_head  # noqa: E402
from utq.sequential.config import SequentialConfig, resolve_aux_sim_flag  # noqa: E402
from utq.sequential.progress import deterministic_execution  # noqa: E402


class _MockUtqEncoder:
    """Minimal CPU encoder stub matching `UtqCudaEncoder` / `UtqMetalEncoder` interface."""

    torch_device = "cpu"
    device_id = 0

    def __init__(self, so_path: pathlib.Path | None = None) -> None:
        self.so_path = so_path

    def __enter__(self) -> "_MockUtqEncoder":
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def quantize_device_ldlq(
        self, d_W: Any, d_L: Any | None, shared_L: bool, d_lut_pos: Any,
        cb_id: int, rate_x2: int, warm_steps: int = 64, collect_stats: bool = True,
        row_swt: Any | None = None, deterministic: bool = False,
    ) -> tuple[Any, Any, int, int]:
        import torch

        del d_L, shared_L, d_lut_pos, cb_id, warm_steps, collect_stats, row_swt, deterministic
        E, N, K = int(d_W.shape[0]), int(d_W.shape[1]), int(d_W.shape[2])
        words = torch.zeros((E, N // 32, K // 8, 4 * int(rate_x2)), dtype=torch.int32)
        return d_W.clone(), words, int(E * (N // 32) * (K // 8)), 0

    def pack_su_device(self, d_su_f32: Any) -> Any:
        import torch

        return torch.zeros([*d_su_f32.shape[:-1], int(d_su_f32.shape[-1]) // 32], dtype=torch.int32)


class TestUtqV021Sequential(unittest.TestCase):
    def test_resolve_aux_sim_flag_and_config_defaults(self) -> None:
        self.assertIn("resolve_aux_sim_flag", seq_config_mod.__all__)
        self.assertTrue(SequentialConfig().apply_int8_aux_in_student)
        self.assertFalse(SequentialConfig(apply_int8_aux_in_student=False).apply_int8_aux_in_student)
        self.assertTrue(CalibrationConfig(model_dir=pathlib.Path("demo")).apply_int8_aux_in_student)

        self.assertTrue(resolve_aux_sim_flag("auto", "int8_gs64"))
        self.assertTrue(resolve_aux_sim_flag("AUTO", " INT8_GS64 "))
        self.assertFalse(resolve_aux_sim_flag("auto", "none"))
        self.assertFalse(resolve_aux_sim_flag("auto", "bf16"))
        self.assertTrue(resolve_aux_sim_flag("int8", "none"))
        self.assertTrue(resolve_aux_sim_flag("int8", "bf16"))
        self.assertFalse(resolve_aux_sim_flag("none", "int8_gs64"))
        for bad in ("invalid", "", "auto_int8", 123):
            with self.assertRaises(ValueError):
                resolve_aux_sim_flag(bad, "int8_gs64")  # type: ignore[arg-type]

    def test_validate_sequential_target_overrides_and_calibrate_config(self) -> None:
        base_dir, out_dir = pathlib.Path("model"), pathlib.Path("out")

        # parse_calibrate_target_spec stays 3-tuple; resolve_target_extra_rates supports :embed= and :lm_head=.
        self.assertEqual(parse_calibrate_target_spec("2.0:dense=4.0:lm_head=5.0"), ("2.0", 8, 10))
        tr = resolve_target_extra_rates("2.0:embed=4.0:lm_head=5.0")
        self.assertEqual((tr.base_spec, tr.embed_rx2, tr.lm_head_rx2), ("2.0", 8, 10))

        cfg_ok = CalibrationConfig(
            model_dir=base_dir, out_dirs={"2.0:embed=4.0:lm_head=5.0": out_dir},
            embed_rate="4.0", lm_head_rate="5.0", capture_lm_head_fisher=True,
        )
        self.assertEqual(_validate_calibrate_config(cfg_ok), ("auto", 0))
        cfg_lm_mod = CalibrationConfig(
            model_dir=base_dir, out_dirs={"2.0:lm_head=5.0": out_dir}, capture_lm_head_fisher=True,
        )
        self.assertEqual(_validate_calibrate_config(cfg_lm_mod), ("auto", 0))

        # Sequential target validation allows embed, lm_head, :embed=, :lm_head=, fisher, and hessian capture.
        cfg_ok_hess = SimpleNamespace(
            dense_hessian_dir=None, capture_lm_head_fisher=True, capture_lm_head_hessian=True,
        )
        validate_sequential_target_overrides(cfg_ok_hess, "all", {"2.0:embed=4.0:lm_head=5.0": tr}, True)  # type: ignore[arg-type]

        # Still rejects --dense-hessian-dir, experts/auto-on-MoE + dense override, and projection-plan + dense.
        cfg_dh = CalibrationConfig(
            model_dir=base_dir, out_dirs={"2.0": out_dir}, dense_hessian_dir=pathlib.Path("h_dense"),
        )
        with self.assertRaisesRegex(ValueError, "dense-hessian-dir"):
            validate_sequential_target_overrides(cfg_dh, "all", {"2.0": TargetRateSpec("2.0")}, False)

        tr_dense = TargetRateSpec("2.0", dense_rx2=8, dense_cid=2)
        with self.assertRaisesRegex(ValueError, "--scope all or --scope dense"):
            validate_sequential_target_overrides(cfg_ok, "experts", {"2.0": tr_dense}, True)
        with self.assertRaisesRegex(ValueError, "--scope all or --scope dense"):
            validate_sequential_target_overrides(cfg_ok, "auto", {"2.0": tr_dense}, True)
        with self.assertRaisesRegex(ValueError, "projection-granularity"):
            validate_sequential_target_overrides(
                cfg_ok, "all",
                {"plan:p.json:dense=4.0": TargetRateSpec("plan:p.json", dense_rx2=8, dense_cid=2)},
                True, preloaded_plans={"plan:p.json:dense=4.0": {"granularity": "projection"}},
            )

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_deterministic_execution_cublas_workspace_config_save_restore(self) -> None:
        key = "CUBLAS_WORKSPACE_CONFIG"
        had_orig, orig_val = key in os.environ, os.environ.get(key)
        try:
            os.environ.pop(key, None)
            with deterministic_execution(False, seed=11):
                self.assertNotIn(key, os.environ)
            with deterministic_execution(True, seed=11):
                self.assertEqual(os.environ.get(key), ":4096:8")
            self.assertNotIn(key, os.environ)

            with self.assertRaises(RuntimeError):
                with deterministic_execution(True, seed=11):
                    self.assertEqual(os.environ.get(key), ":4096:8")
                    raise RuntimeError("boom")
            self.assertNotIn(key, os.environ)

            os.environ[key] = ""
            with deterministic_execution(True, seed=11):
                self.assertEqual(os.environ.get(key), ":4096:8")
            self.assertEqual(os.environ.get(key), "")

            os.environ[key] = ":16:8"
            with deterministic_execution(True, seed=11):
                self.assertEqual(os.environ.get(key), ":4096:8")
            self.assertEqual(os.environ.get(key), ":16:8")
        finally:
            if had_orig:
                os.environ[key] = orig_val or ""
            else:
                os.environ.pop(key, None)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_dual_stream_apply_int8_aux_false_skips_int8_and_records_metadata(self) -> None:
        import torch
        import torch.nn as nn
        from utq.sequential.dual_stream import (
            replay_dual_stream_with_weights,
            run_dual_stream_layers,
            run_ordered_layer_subblocks,
        )
        from utq.sequential.hooks import discover_sequential_layer_targets

        class _GdnLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear_attn = nn.Module()
                self.linear_attn.in_proj_qkv = nn.Linear(128, 128, bias=False)
                self.linear_attn.out_proj = nn.Linear(128, 128, bias=False)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                return hidden_states + 0.05 * self.linear_attn.out_proj(self.linear_attn.in_proj_qkv(hidden_states))

        class _GdnModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(16, 128)
                self.model.layers = nn.ModuleList([_GdnLayer()])

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                del use_cache
                h = self.model.embed_tokens(input_ids)
                for lyr in self.model.layers:
                    h = lyr(h)
                return h

        torch.manual_seed(3)
        model = _GdnModel().eval()
        docs = [torch.tensor([[1, 2, 3, 4]], dtype=torch.long)]

        cfg_false = SequentialConfig(apply_int8_aux_in_student=False)
        res_false = run_dual_stream_layers(
            model=model, layers_mod=model.model.layers, layer_pfx="model.layers",
            cal_docs=docs, device=torch.device("cpu"), config=cfg_false,
            on_layer=lambda ctx: run_ordered_layer_subblocks(
                ctx, discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx), config=cfg_false,
            ),
        )
        self.assertFalse(res_false[0]["apply_int8_aux_in_student"])
        self.assertEqual(res_false[0]["staged_keys"], [])

        cfg_true = SequentialConfig(apply_int8_aux_in_student=True)
        res_true = run_dual_stream_layers(
            model=model, layers_mod=model.model.layers, layer_pfx="model.layers",
            cal_docs=docs, device=torch.device("cpu"), config=cfg_true,
            on_layer=lambda ctx: run_ordered_layer_subblocks(
                ctx, discover_sequential_layer_targets(ctx.layer_mod, ctx.layer_pfx), config=cfg_true,
            ),
        )
        self.assertTrue(res_true[0]["apply_int8_aux_in_student"])
        self.assertIn("linear_attn.out_proj.weight", res_true[0]["staged_keys"])

        rep_false = replay_dual_stream_with_weights(
            model=model, layers_mod=model.model.layers, layer_pfx="model.layers",
            cal_docs=docs, device=torch.device("cpu"), student_weights_by_layer={}, config=cfg_false,
        )
        self.assertFalse(rep_false[0]["apply_int8_aux_in_student"])
        self.assertEqual(rep_false[0]["swapped_params"], [])

        raw_res = run_dual_stream_layers(
            model=model, layers_mod=model.model.layers, layer_pfx="model.layers",
            cal_docs=docs, device=torch.device("cpu"), config=cfg_false,
            on_layer=lambda ctx: {"layer_idx": ctx.layer_idx},
        )
        self.assertFalse(raw_res[0]["apply_int8_aux_in_student"])

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_aux_embed_helper_capture_and_quantize_dispatch(self) -> None:
        import torch
        import torch.nn as nn

        class _UntiedLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(32, 128)
                self.lm_head = nn.Linear(128, 32, bias=False)

            def get_input_embeddings(self) -> nn.Module:
                return self.model.embed_tokens

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
                del use_cache
                return SimpleNamespace(logits=self.lm_head(self.model.embed_tokens(input_ids)))

        torch.manual_seed(7)
        model = _UntiedLM().eval()
        docs = [torch.tensor([[1, 2, 3, 4]], dtype=torch.long)]

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            odir, hdir = root / "out", root / "hess"
            odir.mkdir()

            cfg_noop = CalibrationConfig(model_dir=root / "m", out_dirs={"2.0": odir})
            self.assertEqual(
                run_sequential_aux_embed_head(
                    cfg=cfg_noop, model=model, cal_docs=docs, device=torch.device("cpu"),
                    target_rate_specs={"2.0": TargetRateSpec("2.0")}, primary_gid=0,
                    enc=None, enc_dev_kind="cuda", model_fp="fp", enc_tag="tag",
                ),
                {},
            )

            cfg_lm = CalibrationConfig(
                model_dir=root / "m", out_dirs={"2.0": odir}, embed_rate="4.0",
                lm_head_rate="5.0", save_hessians_dir=hdir, capture_lm_head_fisher=True,
            )
            tr_both = TargetRateSpec("2.0", embed_rx2=8, embed_cid=2, lm_head_rx2=10, lm_head_cid=2)
            fake_so = root / "libutq_enc.so"
            enc_stub = _MockUtqEncoder(so_path=fake_so)
            seen_q: list[dict[str, Any]] = []

            with mock.patch(
                "utq.calibrate.hybrid.quantize_calibrated_lm_heads",
                side_effect=lambda **kw: seen_q.append(kw) or {"2.0": {"lm_head": {"bpw_x2": 10}}},
            ):
                out = run_sequential_aux_embed_head(
                    cfg=cfg_lm, model=model, cal_docs=docs, device=torch.device("cpu"),
                    target_rate_specs={"2.0": tr_both}, primary_gid=0,
                    enc=enc_stub, enc_dev_kind="cuda", model_fp="fp1234", enc_tag="tag_seq",
                )
            self.assertIn("2.0", out)
            self.assertEqual(len(seen_q), 1)
            self.assertEqual(seen_q[0]["lm_head_acc"].n_tokens, 4)
            self.assertEqual(seen_q[0]["so_path"], fake_so)
            self.assertEqual(seen_q[0]["enc_tag"], "tag_seq")
            self.assertEqual(seen_q[0]["backend"], "cuda")
            self.assertIs(seen_q[0]["encoder"], enc_stub)
            self.assertTrue((hdir / "hessian_lm_head.pt").is_file())
            self.assertTrue((hdir / "lm_head_fisher.pt").is_file())

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_run_sequential_calibration_end_to_end_with_embed_lm_head_and_aux_sim_false(self) -> None:
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming
        from utq.pipeline import run_sequential_calibration

        tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: list(range(1, 9)))

        class _DenseLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = nn.Module()
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    self.self_attn.add_module(name, nn.Linear(128, 128, bias=False))
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(128, 128, bias=False)
                self.mlp.up_proj = nn.Linear(128, 128, bias=False)
                self.mlp.down_proj = nn.Linear(128, 128, bias=False)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                a = self.self_attn
                h = hidden_states + 0.05 * a.o_proj(sum(p(hidden_states) for p in (a.q_proj, a.k_proj, a.v_proj)))
                return h + 0.05 * self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))

        class _TinyCausalUntied(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(
                    model_type="llama", num_hidden_layers=1, hidden_size=128, tie_word_embeddings=False,
                )
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(32, 128)
                self.model.layers = nn.ModuleList([_DenseLayer()])
                self.lm_head = nn.Linear(128, 32, bias=False)

            def get_input_embeddings(self) -> nn.Module:
                return self.model.embed_tokens

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
                del use_cache
                h = self.model.embed_tokens(input_ids)
                for lay in self.model.layers:
                    h = lay(h)
                return SimpleNamespace(logits=self.lm_head(h))

        torch.manual_seed(17)
        tiny_model = _TinyCausalUntied().eval()

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir, odir = root / "model", root / "out"
            mdir.mkdir()
            (mdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "num_hidden_layers": 1, "hidden_size": 128, "tie_word_embeddings": False}),
                encoding="utf-8",
            )
            (mdir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            specs = [
                TensorWriteSpec(name, "F32", list(p.shape), np.ascontiguousarray(p.detach().cpu().float().numpy()))
                for name, p in tiny_model.named_parameters()
            ]
            write_aligned_safetensors_streaming(mdir / "model.safetensors", specs)
            cal_p = root / "cal.jsonl"
            cal_p.write_text(json.dumps({"text": "Synthetic calibration sequence for aux embed head."}) + "\n", encoding="utf-8")

            cfg = CalibrationConfig(
                model_dir=mdir, cal_path=cal_p, out_dirs={"2.0": odir},
                device="cpu", hessians_only=False, cal_docs=1, cal_len=4,
                scope="dense", embed_rate="4.0", lm_head_rate="5.0", exclude_proj=("self_attn.k_proj",),
                apply_int8_aux_in_student=False, finalize=True, require_license=True, no_tui=True,
            )
            with (
                mock.patch("utq.calibrate.data._validate_calibrate_config", return_value=("cuda", 0)),
                mock.patch("utq.calibrate.data._load_hf_model", return_value=(tok, tiny_model)),
                mock.patch("utq.pipeline.sequential_runner._open_seq_encoder", return_value=(_MockUtqEncoder(), "mocktag", "CPU")),
                mock.patch("utq.pipeline.sequential_runner.get_encoder_source_tag", return_value="mocktag"),
            ):
                res = run_sequential_calibration(cfg, deterministic=True, seed=7, json_mode=True)

            self.assertIn("2.0", res)
            for name in ("L000", "embed", "lm_head"):
                self.assertTrue((odir / f"model-utq-{name}.safetensors").is_file())
            utq_cfg = json.loads((odir / "utq_config.json").read_text(encoding="utf-8"))
            meta = utq_cfg["encoder_metadata"]
            self.assertEqual(meta["quant_mode"], "sequential")
            self.assertEqual(json.loads(meta["exclude_proj"]), ["linear_attn.out_proj", "self_attn.k_proj"])
            self.assertNotIn("model.layers.0.self_attn.k_proj", utq_cfg["tensors"])
            self.assertFalse(utq_cfg["apply_int8_aux_in_student"])
            self.assertTrue({"embed", "lm_head"} <= utq_cfg["embed_lm_head"].keys())
            self.assertEqual(meta["encoder_tag"], "mocktag")

            cfg_pool = CalibrationConfig(
                model_dir=mdir, cal_path=cal_p, out_dirs={"2.0": root / "out_pool"},
                shard_pool_dir=root / "pool", device="cpu", hessians_only=False,
                cal_docs=1, cal_len=4, finalize=False, require_license=False, no_tui=True,
            )
            with (
                mock.patch("utq.calibrate.data._validate_calibrate_config", return_value=("cuda", 0)),
                self.assertRaisesRegex(ValueError, "legacy non-sequential shard pool"),
            ):
                run_sequential_calibration(cfg_pool, deterministic=True, seed=7, json_mode=True)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_runner_multi_gpu_deterministic_keeps_all_gpus_and_sorts_results(self) -> None:
        import torch
        from utq.encode.math_ops import QuantizedTensorResult
        from utq.pipeline.config import QuantizeConfig
        from utq.pipeline.runner import quantize_model_builtin

        class _FakeAdapter:
            name = "fake"
            index = None

            def layer_indices(self) -> list[int]:
                return [0, 1, 2]

            def iter_quant_targets(self, lid: int):
                yield SimpleNamespace(
                    prefix=f"model.layers.{lid}.self_attn.q_proj",
                    weight=torch.zeros((32, 128), dtype=torch.float32),
                    hessian_key="self_attn.qkv", sign_group="qkv",
                    shared_hessian=True, rate_x2=None, cb_id=None,
                )

        class _FakeGpuEnc:
            torch_device = "cpu"

            def __init__(self, device_id: int = 0, n_slots: int = 0, so_path: Any = None) -> None:
                del n_slots, so_path
                self.device_id = device_id

            def __enter__(self) -> "_FakeGpuEnc":
                return self

            def __exit__(self, *_a: Any) -> bool:
                return False

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "m"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps({"num_hidden_layers": 3}), encoding="utf-8")
            (mdir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

            for is_det, sub_name in ((True, "out_det"), (False, "out_nondet")):
                seen_gpus: set[int] = set()
                seen_seeds: dict[int, int | None] = {}
                captured_override: list[list[int]] = []
                lock = threading.Lock()
                barrier = threading.Barrier(2, timeout=5.0)

                def _fake_encode(**kw: Any) -> tuple[QuantizedTensorResult, None]:
                    lid = int(kw["tgt"].prefix.split(".")[2])
                    with lock:
                        seen_gpus.add(int(kw["enc"].device_id))
                        seen_seeds[lid] = kw.get("seed")
                    if lid in (0, 1):
                        try:
                            barrier.wait()
                        except threading.BrokenBarrierError:
                            pass
                    time.sleep(0.03 * (2 - lid))
                    qres = QuantizedTensorResult(
                        trellis_i32=torch.zeros((1, 16, 16), dtype=torch.int32),
                        s_row_eff_f32=torch.ones((32,), dtype=torch.float32),
                        su_i32=torch.zeros((4,), dtype=torch.int32),
                        rate_x2=4, cb_id=0, orig_shape=(32, 128), padded_shape=(32, 128),
                        snr_db=20.0, h_err_pct=0.5, tb_closed=16, tb_fallback=0,
                    )
                    return qres, None

                def _fake_finalize(_odir: Any, **kw: Any) -> dict[str, Any]:
                    captured_override.append(list(kw["layer_results_override"].keys()))
                    return {"ok": True, "layers": list(kw["layer_results_override"].keys())}

                cfg = QuantizeConfig(
                    model_dir=mdir, out_dir=root / sub_name, bpw_spec="2.0", gpus=[0, 1],
                    allow_no_hessian=True, deterministic=is_det, seed=1234,
                    finalize=True, require_license=False, no_tui=True,
                )
                with (
                    mock.patch("utq.pipeline.runner.get_adapter", return_value=_FakeAdapter()),
                    mock.patch("utq.pipeline.runner._resolve_quantize_backend", return_value=("cuda", [0, 1])),
                    mock.patch("utq.pipeline.runner._validate_cuda_gpu_set"),
                    mock.patch("utq.pipeline.runner.ensure_libutq_enc", return_value=root / "lib.so"),
                    mock.patch("utq.pipeline.runner.UtqCudaEncoder", side_effect=_FakeGpuEnc),
                    mock.patch("utq.pipeline.runner.encode_pipeline_target", side_effect=_fake_encode),
                    mock.patch("utq.pipeline.runner.finalize_utq_dir", side_effect=_fake_finalize),
                    mock.patch("utq.pipeline.runner.verify_utq_safetensors"),
                    mock.patch("utq.pipeline.runner.checkpoint_fingerprint", return_value="0" * 16),
                    mock.patch("utq.pipeline.runner.layer_weight_content_fingerprint", return_value="1" * 16),
                    mock.patch("utq.pipeline.runner.get_encoder_source_tag", return_value="mocktag"),
                    mock.patch("torch.cuda.set_device"),
                    mock.patch("torch.cuda.is_available", return_value=False),
                ):
                    res = quantize_model_builtin(cfg)

                self.assertEqual(seen_gpus, {0, 1})
                self.assertEqual(captured_override, [[0, 1, 2]])
                self.assertEqual(res["layers"], [0, 1, 2])
                for lid in (0, 1, 2):
                    expected_seed = (1234 ^ ((lid + 1) * 0x9E3779B1)) & 0xFFFFFFFF if is_det else 1234
                    self.assertEqual(seen_seeds[lid], expected_seed)

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_capture_lm_head_from_final_stream_matches_full_forward(self) -> None:
        import torch
        import torch.nn as nn
        from utq.calibrate.hessians import LmHeadHessianAccumulator
        from utq.calibrate.hybrid import capture_lm_head_only
        from utq.sequential.aux_embed import capture_lm_head_from_final_stream

        torch.manual_seed(7)

        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(16, 16, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + torch.tanh(self.proj(x))

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(32, 16)
                self.model.layers = nn.ModuleList([_Block()])
                self.model.norm = nn.LayerNorm(16)
                self.lm_head = nn.Linear(16, 32, bias=False)

            def get_input_embeddings(self) -> nn.Module:
                return self.model.embed_tokens

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
                h = self.model.layers[0](self.model.embed_tokens(input_ids))
                return type("Out", (), {"logits": self.lm_head(self.model.norm(h))})()

        m = _TinyModel().eval()
        docs = [torch.randint(0, 32, (1, 8)), torch.randint(0, 32, (1, 8))]
        final_clean = [m.model.layers[0](m.model.embed_tokens(d)).detach() for d in docs]

        acc_ref = LmHeadHessianAccumulator("lm_head", capture_fisher=True)
        capture_lm_head_only(model=m, cal_docs=docs, device=torch.device("cpu"), lm_head_mod=m.lm_head, lm_head_acc=acc_ref)

        acc_fast = LmHeadHessianAccumulator("lm_head", capture_fisher=True)
        capture_lm_head_from_final_stream(
            model=m, final_clean_tensors=final_clean, device=torch.device("cpu"), lm_head_mod=m.lm_head, lm_head_acc=acc_fast
        )

        h_ref, n_ref, d_ref = acc_ref.finalize()
        h_fast, n_fast, d_fast = acc_fast.finalize()
        self.assertEqual((n_ref, d_ref), (n_fast, d_fast))
        torch.testing.assert_close(h_fast, h_ref, rtol=1e-6, atol=1e-6)
        f_ref, _, _ = acc_ref.finalize_fisher()
        f_fast, _, _ = acc_fast.finalize_fisher()
        torch.testing.assert_close(f_fast, f_ref, rtol=1e-6, atol=1e-6)

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_capture_lm_head_from_final_stream_qwen4_hyper_connection_mixer(self) -> None:
        import torch
        import torch.nn as nn
        from utq.calibrate.hessians import LmHeadHessianAccumulator
        from utq.calibrate.hybrid import capture_lm_head_only
        from utq.sequential.aux_embed import capture_lm_head_from_final_stream

        torch.manual_seed(11)

        class _HCMixer(nn.Module):
            def __init__(self, hidden: int, hc_count: int) -> None:
                super().__init__()
                self.proj = nn.Linear(hidden * hc_count, hidden, bias=False)
                self.hc_norm = nn.LayerNorm(hidden)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.hc_norm(self.proj(x))

        class _WideLayer(nn.Module):
            def __init__(self, width: int) -> None:
                super().__init__()
                self.lin = nn.Linear(width, width, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.1 * torch.tanh(self.lin(x))

        class _TinyQwen4VLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                lm = nn.Module()
                lm.embed_tokens = nn.Embedding(24, 16)
                lm.layers = nn.ModuleList([_WideLayer(64)])
                lm.hyper_connection_mixer = _HCMixer(16, 4)
                self.model.language_model = lm
                self.lm_head = nn.Linear(16, 24, bias=False)

            def get_input_embeddings(self) -> nn.Module:
                return self.model.language_model.embed_tokens

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
                h = self.model.language_model.embed_tokens(input_ids).repeat(1, 1, 4)
                h = self.model.language_model.layers[0](h)
                h = self.model.language_model.hyper_connection_mixer(h)
                return type("Out", (), {"logits": self.lm_head(h)})()

        m = _TinyQwen4VLM().eval()
        docs = [torch.randint(0, 24, (1, 6)), torch.randint(0, 24, (1, 6))]
        final_clean = [m.model.language_model.layers[0](m.model.language_model.embed_tokens(d).repeat(1, 1, 4)).detach() for d in docs]

        acc_ref = LmHeadHessianAccumulator("lm_head", capture_fisher=True)
        capture_lm_head_only(model=m, cal_docs=docs, device=torch.device("cpu"), lm_head_mod=m.lm_head, lm_head_acc=acc_ref)

        acc_fast = LmHeadHessianAccumulator("lm_head", capture_fisher=True)
        capture_lm_head_from_final_stream(
            model=m, final_clean_tensors=final_clean, device=torch.device("cpu"),
            lm_head_mod=m.lm_head, lm_head_acc=acc_fast, layer_pfx="model.language_model.layers",
        )

        h_ref, n_ref, d_ref = acc_ref.finalize()
        h_fast, n_fast, d_fast = acc_fast.finalize()
        self.assertEqual((n_ref, d_ref), (n_fast, d_fast))
        torch.testing.assert_close(h_fast, h_ref, rtol=1e-6, atol=1e-6)
        f_ref, _, _ = acc_ref.finalize_fisher()
        f_fast, _, _ = acc_fast.finalize_fisher()
        torch.testing.assert_close(f_fast, f_ref, rtol=1e-6, atol=1e-6)

        delattr(m.model.language_model, "hyper_connection_mixer")
        with self.assertRaises(ValueError):
            capture_lm_head_from_final_stream(
                model=m, final_clean_tensors=final_clean, device=torch.device("cpu"),
                lm_head_mod=m.lm_head, lm_head_acc=acc_fast, layer_pfx="model.language_model.layers",
            )

    def test_resolve_dense_bpw_pin_fails_fast_when_no_dense_projs(self) -> None:
        from utq.allocate.dense_pin import resolve_dense_bpw_pin

        moe_only = type("P", (), {"kind": "moe"})()
        with self.assertRaisesRegex(ValueError, "--scope all"):
            resolve_dense_bpw_pin(
                scope="auto", granularity="layer", dense_bpw="5.0",
                layer_ids=[0], layer_projections={0: [moe_only]},
            )

    def test_convert_validate_and_plan_excludes_linear_attn_out_proj_only_in_sequential(self) -> None:
        from utq.cli import build_parser
        from utq.cli.cmd_convert import _validate_and_plan

        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "model_bf16"
            mdir.mkdir()
            (mdir / "config.json").write_text("{}", encoding="utf-8")
            odir = root / "out"
            fake_plan = {
                "schema_version": "utq.plan.v1",
                "model_dir_name": mdir.name,
                "scope": "all",
                "granularity": "projection",
                "layers": {},
                "avg_quant_bpw": 4.0,
                "estimated_resident_gib": 1.0,
            }
            for mode, extra_args, exp_plan_excl, exp_ctx_excl in (
                ("sequential", [], ("linear_attn.out_proj",), ()),
                ("sequential", ["--exclude-proj", "self_attn.o_proj"], ("self_attn.o_proj", "linear_attn.out_proj"), ("self_attn.o_proj",)),
                ("standard", [], None, ()),
                ("standard", ["--exclude-proj", "self_attn.o_proj"], ("self_attn.o_proj",), ("self_attn.o_proj",)),
            ):
                args = parser.parse_args([
                    "convert", str(mdir), "-o", str(odir), "--target-gib", "16.0",
                    "--mode", mode, *extra_args,
                ])
                with mock.patch("utq.cli.cmd_convert.plan_allocation", return_value=fake_plan) as mock_plan:
                    ctx = _validate_and_plan(args)
                self.assertEqual(mock_plan.call_args.kwargs["exclude_proj"], exp_plan_excl)
                self.assertEqual(ctx["exclude_proj"], exp_ctx_excl)

    def test_dense_bpw_pure_dense_uses_projection_and_plan_clears_dense_rate(self) -> None:
        from utq.allocate.dense_pin import resolve_dense_bpw_pin
        from utq.cli import build_parser
        from utq.cli.cmd_convert import _validate_and_plan

        dense_only = type("P", (), {"kind": "dense", "trellis_bytes": lambda self, r: 100, "srow_bytes": lambda self: 8})()
        eff_g, d_rx2, _ = resolve_dense_bpw_pin(
            scope="all", granularity="layer", dense_bpw="4.0",
            layer_ids=[0], layer_projections={0: [dense_only]},
        )
        self.assertEqual(eff_g, "projection")
        self.assertEqual(d_rx2, 8)

        parser = build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "m"
            mdir.mkdir()
            (mdir / "config.json").write_text("{}", encoding="utf-8")
            from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming
            write_aligned_safetensors_streaming(mdir / "model.safetensors", [
                TensorWriteSpec("model.layers.0.self_attn.o_proj.weight", "BF16", [128, 128], bytes(32768))
            ])
            pp = root / "p.json"
            pp.write_text(json.dumps({
                "schema_version": "utq.plan.v1", "model_dir_name": "m", "scope": "all",
                "granularity": "layer", "layers": {"0": {"bpw_x2": 8, "bpw": 4.0, "codebook_id": 2, "bytes": 25104}},
                "convert_params": {"dense_bpw": "4.0", "max_docs": 16},
            }), encoding="utf-8")
            args = parser.parse_args(["convert", str(mdir), "-o", str(root / "o"), "--plan", str(pp), "--max-docs", "32"])
            args._raw_argv = ["convert", str(mdir), "-o", str(root / "o"), "--plan", str(pp), "--max-docs", "32"]
            ctx = _validate_and_plan(args)
            self.assertEqual(ctx["max_docs"], 32)
            self.assertIsNone(ctx["eff_dense_rate"])

    def test_v021_qep_safety_defaults_cap_k_gate_and_telemetry(self) -> None:
        from utq.pipeline.sequential_runner import build_layer_provenance_hfp
        from utq.sequential.config import QepHyperparams
        from utq.sequential.progress import build_layer_diagnostics

        hp = QepHyperparams()
        self.assertEqual((hp.alpha, hp.alpha_gdn, hp.lambda_rel, hp.pool_moe_c, hp.max_step_rel), (0.25, 0.15, 0.05, False, 0.15))
        for bad in (0.0, -0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                QepHyperparams(max_step_rel=bad)  # type: ignore[arg-type]
        cfg_stub = type("C", (), {"antithetic_mlp": False, "mode": "sequential", "shrink_alpha": 200.0, "damp": 1e-3, "deterministic": False})()
        hfp_a = build_layer_provenance_hfp("cal:x", cfg_stub, is_moe=True)
        cfg_stub.damp = 0.05
        self.assertEqual(hfp_a, build_layer_provenance_hfp("cal:x", cfg_stub, is_moe=True))

        m_acc = type("A", (), {
            "hits": type("H", (), {"numel": lambda self: 2, "min": lambda self: type("V", (), {"item": lambda self: 5.0})(), "mean": lambda self: type("V", (), {"item": lambda self: 12.5})(), "__le__": lambda self, x: type("M", (), {"sum": lambda self: type("V", (), {"item": lambda self: 0})()})()})(),
            "accum_device": "cpu",
            "routing_summary": lambda self: {"routing_flip_rate": 0.25, "slot_disagreement_rate": 0.25, "token_route_change_rate": 0.5, "top8_overlap_mean": 0.75, "routing_weight_l1_drift": 0.1, "missing_teacher_mass": 0.05},
        })()
        diag = build_layer_diagnostics(
            layer_idx=3, is_moe=True,
            refit_list=[{"qep_step_rel_norm": 0.04, "qep_step_rel_max": 0.15, "c_over_h_norm": 0.3, "scale_beta_clip_rate": 0.1, "scale_beta_min": 0.8, "scale_beta_max": 1.2}],
            m_acc=m_acc, elapsed_s=1.5, stream_bytes_cpu=128, peak_rss_gib=2.0,
        )
        self.assertAlmostEqual(diag.qep_step_rel_norm, 0.04)
        self.assertAlmostEqual(diag.qep_step_rel_max, 0.15)
        self.assertAlmostEqual(diag.c_over_h_norm, 0.3)
        self.assertAlmostEqual(diag.min_expert_hits, 5.0)
        self.assertAlmostEqual(diag.mean_expert_hits, 12.5)
        self.assertAlmostEqual(diag.routing_flip_rate, 0.25)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_v021_qep_per_expert_cap_k_gate_and_cross_gram_mse_guard(self) -> None:
        import torch
        from utq.encode.math_ops import make_rademacher_su
        from utq.sequential.config import QepHyperparams
        from utq.sequential.engine import encode_weight_qep
        from utq.sequential.qep_math import compute_qep_target

        torch.manual_seed(42)
        w = torch.randn(2, 8, 128, dtype=torch.float32)
        h = torch.eye(128, dtype=torch.float64).unsqueeze(0).expand(2, -1, -1).clone()
        c = torch.zeros_like(h)
        c[0] = torch.eye(128, dtype=torch.float64) * 5.0
        c[1] = torch.eye(128, dtype=torch.float64) * 0.02
        w_cap, s_rel, _ch, ds = compute_qep_target(
            w, h, c, alpha=1.0, lambda_rel=0.05, max_step_rel=0.15, out_dtype=torch.float64, return_damping_stats=True,
        )
        e0 = float((w_cap[0] - w[0].double()).norm() / w[0].double().norm())
        e1 = float((w_cap[1] - w[1].double()).norm() / w[1].double().norm())
        self.assertLessEqual(e0, 0.15 + 1e-6)
        self.assertLess(e1, 0.03)
        self.assertLessEqual(float(ds["qep_step_rel_max"]), 0.15 + 1e-6)
        self.assertGreater(s_rel, 0.0)

        hits = torch.tensor([128.0, 128.0], dtype=torch.float64)
        w_k, _, _ = compute_qep_target(w, h, c, alpha=1.0, lambda_rel=0.05, hits=hits, n0=200.0, scale_n0_with_k=True, out_dtype=torch.float64)
        w_u, _, _ = compute_qep_target(w, h, c, alpha=1.0, lambda_rel=0.05, hits=hits, n0=0.0, out_dtype=torch.float64)
        ratio = float((w_k[1] - w[1].double()).norm() / (w_u[1] - w[1].double()).norm())
        self.assertAlmostEqual(ratio, 1.0 / 9.0, places=5)

        h_ill = torch.diag(torch.tensor([1e4] + [1.0] * 127, dtype=torch.float64))
        w_d = torch.ones(4, 128, dtype=torch.float32) * 0.5
        su = make_rademacher_su(128, seed=7, device=torch.device("cpu"))
        class _Enc:
            torch_device = torch.device("cpu")
            def quantize_weight(self, **_kw: object) -> None: ...
        with mock.patch("utq.sequential.engine.math_ops.quantize_weight_utq") as mq, mock.patch(
            "utq.sequential.engine.compute_cross_gram_scale_beta", return_value=(torch.ones(4), 0.0, 1.0, 1.0, 0.0)
        ) as m_beta:
            mq.return_value = type("QR", (), {"Wq_orig": w_d.clone(), "s_row_eff_f32": torch.ones(4), "orig_shape": [4, 128], "snr_db": 0.0, "h_err_pct": 0.0})()
            _q, met = encode_weight_qep(_Enc(), w_d, h_ill, torch.zeros_like(h_ill), su, rate_x2=8, cb_id=2, hyperparams=QepHyperparams(alpha=0.0, scale_refit_mode="cross_gram"))
            self.assertEqual(m_beta.call_args.kwargs["max_mse_ratio"], 1.5)
            self.assertIn("qep_step_rel_max", met)


if __name__ == "__main__":
    unittest.main()
