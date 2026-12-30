#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for HF MoE binder, Metal signs, inspect union, stats coverage, MLX backend, compat_fp, and warnings."""
from __future__ import annotations

import argparse
import array
import contextlib
import http.server
import inspect
import io
import json
import os
import pathlib
import socketserver
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq import cli  # noqa: E402
from utq._core.compat import shard_compat_fingerprint  # noqa: E402
from utq._core.cuda_binders import (  # noqa: E402
    default_moe_prefill_mode,
    default_moe_prefill_threshold,
    swap_hf_moe_modules,
)
from utq.allocate.mix_planner import plan_source_mix  # noqa: E402
from utq.card import render_model_card, summarize_utq_dir  # noqa: E402
from utq.index import (  # noqa: E402
    build_utq_index, compute_source_stats, mix_from_recipe, publish_recipe_to_hf, verify_utq_index,
)
from utq.index._sanitize import _sanitize_recipe_for_hf  # noqa: E402
from utq.index.publish import _render_published_overlay_card  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER, UTQ_FEATURE_PER_EXPERT, UTQ_MUL_CONST, TensorWriteSpec,
    canonical_json_sha256, encode_f16_b64, finalize_utq_dir, validate_index_doc,
    verify_utq_dir, write_aligned_safetensors_streaming,
)


def _u32(vals: list[int]) -> bytes:
    a = array.array("I", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _f32(vals: list[float]) -> bytes:
    a = array.array("f", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        rc = cli.main(argv)
    return rc, buf_out.getvalue(), buf_err.getvalue()


def _write_moe_layer_shard(
    path: pathlib.Path,
    *,
    layer_idx: int,
    bpw_x2: int,
    codebook_id: int,
    model_fp: str = "a" * 64,
    wfp: str = "b" * 64,
    seed: str = "0x12345678",
    num_experts: int = 2,
    extra_dense_name: str | None = None,
) -> None:
    root = f"model.layers.{layer_idx}.mlp.experts"
    e_dim, n_rt, n_cb, nw = num_experts, 1, 16, 4 * bpw_x2
    tw = _u32([0x11223344] * (e_dim * n_rt * n_cb * nw))
    sr = _f32([0.25] * (e_dim * 32))
    su = _u32([0xAAAAAAAA] * 4)
    g, u, d = f"{root}.gate_proj", f"{root}.up_proj", f"{root}.down_proj"
    specs = [
        TensorWriteSpec(f"{g}.trellis", "U32", [e_dim, n_rt, n_cb, nw], tw),
        TensorWriteSpec(f"{g}.scales", "F32", [e_dim, 32], sr),
        TensorWriteSpec(f"{g}.signs", "U32", [4], su),
        TensorWriteSpec(f"{u}.trellis", "U32", [e_dim, n_rt, n_cb, nw], tw),
        TensorWriteSpec(f"{u}.scales", "F32", [e_dim, 32], sr),
        TensorWriteSpec(f"{d}.trellis", "U32", [e_dim, n_rt, n_cb, nw], tw),
        TensorWriteSpec(f"{d}.scales", "F32", [e_dim, 32], sr),
        TensorWriteSpec(f"{d}.signs", "U32", [4], su),
    ]
    rmap = {g: bpw_x2, u: bpw_x2, d: bpw_x2}
    cmap = {g: codebook_id, u: codebook_id, d: codebook_id}
    kmap = {g: "moe", u: "moe", d: "moe"}
    if extra_dense_name:
        dpfx = f"model.layers.{layer_idx}.{extra_dense_name}"
        specs.extend([
            TensorWriteSpec(f"{dpfx}.trellis", "U32", [n_rt, n_cb, nw], _u32([0x22334455] * (n_rt * n_cb * nw))),
            TensorWriteSpec(f"{dpfx}.scales", "F32", [32], _f32([0.5] * 32)),
            TensorWriteSpec(f"{dpfx}.signs", "U32", [4], su),
        ])
        rmap[dpfx], cmap[dpfx], kmap[dpfx] = bpw_x2, codebook_id, "dense"
    write_aligned_safetensors_streaming(
        path,
        specs,
        metadata={
            "schema_version": "utq.v1",
            "format": "utq.v1",
            "format_version": "1",
            "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER,
            "bpw_x2": str(bpw_x2),
            "codebook_id": str(codebook_id),
            "bpw_x2_map_json": json.dumps(rmap),
            "codebook_map_json": json.dumps(cmap),
            "signs_alias_json": json.dumps({u: f"{g}.signs"}),
            "signs_dtype": "packed_1bit_u32",
            "scale_factor": "128.0",
            "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"]),
            "kind_map_json": json.dumps(kmap),
            "model_fingerprint": model_fp,
            "weight_content_fp": wfp,
            "seed": seed,
            "layer_idx": str(layer_idx),
        },
    )


class TestHFMoEBinderAndEnv(unittest.TestCase):
    def test_swap_hf_moe_modules_binds_real_utq_moe_signature_and_env(self) -> None:
        try:
            import torch as _torch  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("torch not installed")
        from utq.hf.moe import UTQMoE

        real_sig = inspect.signature(UTQMoE.from_cuda_shard)
        self.assertIn("bpw_x2", real_sig.parameters)
        self.assertIn("codebook_id", real_sig.parameters)
        self.assertNotIn("rate_x2", real_sig.parameters)
        self.assertNotIn("cb_id", real_sig.parameters)

        captured_calls: list[dict[str, object]] = []

        class _CheckingMoE:
            def __init__(self, **kw: object) -> None:
                self.num_experts = 2
                self.hidden_dim = 128
                self.intermediate_dim = 128
                self.prefill_threshold = kw["prefill_threshold"]
                self.prefill_mode = kw["prefill_mode"]

            @classmethod
            def from_cuda_shard(cls, *args: object, **kwargs: object) -> "_CheckingMoE":
                # Validate against the REAL UTQMoE.from_cuda_shard signature!
                bound = real_sig.bind(*args, **kwargs)
                bound.apply_defaults()
                captured_calls.append(dict(bound.arguments))
                eff_t = (
                    default_moe_prefill_threshold()
                    if bound.arguments["prefill_threshold"] is None
                    else int(bound.arguments["prefill_threshold"])
                )
                eff_m = (
                    default_moe_prefill_mode()
                    if bound.arguments["prefill_mode"] is None
                    else int(bound.arguments["prefill_mode"])
                )
                return cls(prefill_threshold=eff_t, prefill_mode=eff_m)

        class _FakeModuleList(list):
            pass

        fake_nn = types.SimpleNamespace(ModuleList=_FakeModuleList)
        fake_torch = types.ModuleType("torch")
        fake_torch.nn = fake_nn  # type: ignore[attr-defined]
        fake_torch.device = lambda s: s  # type: ignore[attr-defined]
        fake_torch.empty = lambda *a, **k: None  # type: ignore[attr-defined]
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]

        def _get_sub(root: object, path: str) -> object | None:
            cur = root
            for part in path.split("."):
                cur = getattr(cur, part, None)
                if cur is None:
                    return None
            return cur

        def _set_sub(root: object, path: str, val: object) -> None:
            parts = path.split(".")
            setattr(_get_sub(root, ".".join(parts[:-1])), parts[-1], val)

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_nn}):
            with mock.patch.dict(
                os.environ, {"UTQ_MOE_PREFILL_THRESHOLD": "16", "UTQ_MOE_PREFILL_MODE": "int8"}, clear=False
            ):
                with tempfile.TemporaryDirectory() as td:
                    mdir = pathlib.Path(td)
                    (mdir / "L0.safetensors").write_bytes(b"")
                    target_blk = types.SimpleNamespace(num_experts=2, hidden_dim=128, intermediate_dim=128)
                    mlp = types.SimpleNamespace(experts=target_blk)
                    model = types.SimpleNamespace(model=types.SimpleNamespace(layers=types.SimpleNamespace(**{"0": types.SimpleNamespace(mlp=mlp)})))
                    moe_groups = {
                        "model.layers.0.mlp.experts": {
                            "gate_proj": ("model.layers.0.mlp.experts.gate_proj", {"shard": "L0.safetensors", "orig_shape": [2, 128, 128]}),
                            "up_proj": ("model.layers.0.mlp.experts.up_proj", {"shard": "L0.safetensors", "orig_shape": [2, 128, 128]}),
                            "down_proj": ("model.layers.0.mlp.experts.down_proj", {"shard": "L0.safetensors", "orig_shape": [2, 128, 128]}),
                        }
                    }
                    swap_hf_moe_modules(
                        model,
                        mdir,
                        cuda_rt=object(),
                        moe_groups=moe_groups,
                        moe_layer_indices={"model.layers.0.mlp.experts": 0},
                        map_name=lambda s: s,
                        get_submodule=_get_sub,
                        set_submodule=_set_sub,
                        moe_cls=_CheckingMoE,
                        resolve_activation_fn=lambda _p, _i: (0, 0.0, 0.0),
                    )
                    self.assertEqual(mlp.experts.prefill_threshold, 16)
                    self.assertEqual(mlp.experts.prefill_mode, 1)

                # Explicit overrides must win over environment variables on real UTQMoE.__init__!
                class _StubRt:
                    device_id = 0

                    def load_moe_shard(self, **kw: object) -> tuple[int, int, int]:
                        self.last_kw = kw
                        return (2, 128, 128)

                rt = _StubRt()
                mod_env = UTQMoE.from_cuda_shard(rt, 0, "dummy.safetensors")  # type: ignore[arg-type]
                self.assertEqual(mod_env.prefill_threshold, 16)
                self.assertEqual(mod_env.prefill_mode, 1)

                mod_ov = UTQMoE.from_cuda_shard(
                    rt, 0, "dummy.safetensors", prefill_threshold=4, prefill_mode=2  # type: ignore[arg-type]
                )
                self.assertEqual(mod_ov.prefill_threshold, 4)
                self.assertEqual(mod_ov.prefill_mode, 2)


class TestInspectMixedRectFlat(unittest.TestCase):
    def test_inspect_unions_rectangular_and_flat_bpw_and_codebooks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "mixed_rect_flat.safetensors"
            root = "model.layers.0.mlp.experts"
            g, u, d = f"{root}.gate_proj", f"{root}.up_proj", f"{root}.down_proj"
            # Rectangular gate/up at 3.0 bpw (bpw_x2=6, cb=0); flat down at experts [5, 8] (2.5, 4.0 bpw), cbs [0, 2]
            tw_rect = _u32([0x12345678] * (2 * 1 * 16 * 24))
            w_e0 = 1 * 16 * 4 * 5
            w_e1 = 1 * 16 * 4 * 8
            tf_down = _u32([0x01020304] * (w_e0 + w_e1))
            sr = _f32([0.125] * (2 * 32))
            su = _u32([0x55555555] * 4)
            write_aligned_safetensors_streaming(
                sp,
                [
                    TensorWriteSpec(f"{g}.trellis", "U32", [2, 1, 16, 24], tw_rect),
                    TensorWriteSpec(f"{g}.scales", "F32", [2, 32], sr),
                    TensorWriteSpec(f"{g}.signs", "U32", [4], su),
                    TensorWriteSpec(f"{u}.trellis", "U32", [2, 1, 16, 24], tw_rect),
                    TensorWriteSpec(f"{u}.scales", "F32", [2, 32], sr),
                    TensorWriteSpec(f"{d}.trellis_flat", "U32", [w_e0 + w_e1], tf_down),
                    TensorWriteSpec(f"{d}.scales", "F32", [2, 32], sr),
                    TensorWriteSpec(f"{d}.signs", "U32", [4], su),
                    TensorWriteSpec(f"{d}.expert_bpw_x2", "U8", [2], bytes([5, 8])),
                    TensorWriteSpec(f"{d}.expert_codebook_id", "U8", [2], bytes([0, 2])),
                ],
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs", UTQ_FEATURE_PER_EXPERT]),
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "bpw_x2_map_json": json.dumps({g: 6, u: 6}),
                    "codebook_map_json": json.dumps({g: 0, u: 0}),
                    "signs_alias_json": json.dumps({u: f"{g}.signs"}),
                },
            )
            rc_h, out_h, err_h = _run_cli(["inspect", str(sp)])
            self.assertEqual(rc_h, 0, err_h)
            self.assertIn("per-expert (2.5-4.0 bpw)", out_h)
            self.assertIn("gauss128_i8", out_h)
            self.assertIn("gauss1024_i8", out_h)

            rc_j, out_j, err_j = _run_cli(["inspect", str(sp), "--json"])
            self.assertEqual(rc_j, 0, err_j)
            payload = json.loads(out_j)
            self.assertEqual(payload["bpw_x2_set"], [5, 6, 8])
            self.assertEqual(payload["codebook_id_set"], [0, 2])
            self.assertTrue(payload["has_per_expert"])
            self.assertEqual(payload["bitrate"], "per-expert (2.5-4.0 bpw)")


class TestPartialStatsHonesty(unittest.TestCase):
    def _base_index(self) -> dict[str, object]:
        return {
            "schema_version": "utq.index.v1",
            "base_model": "org/TestMoE",
            "compat_fingerprint": "a" * 64,
            "author": "local",
            "sources": [
                {
                    "key": "r4_cb0",
                    "source_kind": "local",
                    "local_dir": "/tmp/src4",
                    "bpw_x2": 4,
                    "codebook_id": 0,
                    "metric_source": "weight_error",
                    "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 100000}},
                },
                {
                    "key": "r6_cb0",
                    "source_kind": "local",
                    "local_dir": "/tmp/src6",
                    "bpw_x2": 6,
                    "codebook_id": 0,
                    "metric_source": "weight_error",
                    "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 150000}},
                },
            ],
            "stats_metric_source": "weight_error",
        }

    def test_analytic_loss_quarters_per_extra_bit(self) -> None:
        from utq.allocate import mix_planner
        for granularity in ("layer", "projection"):
            solver = mix_planner._greedy_upgrade_knapsack
            with mock.patch.object(mix_planner, "_greedy_upgrade_knapsack", wraps=solver) as solve:
                plan_source_mix(self._base_index(), target_gib=1.0, granularity=granularity)
                for unit in solve.call_args.args[0]:
                    self.assertEqual(unit["loss"][0], 4 * unit["loss"][1])

    def test_empty_or_missing_layer_source_stats_rejected_by_schema(self) -> None:
        doc_empty = self._base_index()
        doc_empty["source_stats"] = {"r4_cb0": {}, "r6_cb0": {}}
        with self.assertRaisesRegex(ValueError, "non-empty"):
            validate_index_doc(doc_empty)

        doc_missing_layer = self._base_index()
        doc_missing_layer["source_stats"] = {
            "r4_cb0": {
                "99": {
                    "projections": {
                        "gate_proj": {"num_experts": 2, "trellis_bytes_per_expert": 512, "h_err_f16_b64": encode_f16_b64([0.1, 0.2])}
                    }
                }
            }
        }
        with self.assertRaisesRegex(ValueError, "missing layer stats"):
            validate_index_doc(doc_missing_layer)

    def test_partial_source_coverage_falls_back_honestly_and_rejects_expert(self) -> None:
        doc = self._base_index()
        # Only one of two sources has valid stats -> layer/projection must label analytic_fallback; expert must fail!
        doc["source_stats"] = {
            "r4_cb0": {
                "0": {
                    "projections": {
                        "gate_proj": {"num_experts": 2, "trellis_bytes_per_expert": 512, "h_err_f16_b64": encode_f16_b64([0.1, 0.2])},
                        "up_proj": {"num_experts": 2, "trellis_bytes_per_expert": 512, "h_err_f16_b64": encode_f16_b64([0.1, 0.2])},
                        "down_proj": {"num_experts": 2, "trellis_bytes_per_expert": 512, "h_err_f16_b64": encode_f16_b64([0.1, 0.2])},
                    }
                }
            }
        }
        validate_index_doc(doc)
        rec_layer = plan_source_mix(doc, target_gib=1.0, granularity="layer")
        self.assertEqual(rec_layer["metric_source"], "analytic_fallback")
        rec_proj = plan_source_mix(doc, target_gib=1.0, granularity="projection")
        self.assertEqual(rec_proj["metric_source"], "analytic_fallback")
        with self.assertRaisesRegex(ValueError, "complete per-expert source stats"):
            plan_source_mix(doc, target_gib=1.0, granularity="expert")


class TestMLXServerBackendPropagation(unittest.TestCase):
    def _make_args(self, model_dir: pathlib.Path, backend: str) -> argparse.Namespace:
        return argparse.Namespace(
            model=str(model_dir),
            model_pos=None,
            base_dir=None,
            allow_unverified_base=False,
            revision=None,
            host="127.0.0.1",
            port=8080,
            allowed_origins=None,
            trust_remote_code=False,
            materialize_embedding=False,
            log_level="INFO",
            chat_template="",
            use_default_chat_template=False,
            temperature=0.0,
            top_p=1.0,
            max_tokens=16,
            chat_template_args="{}",
            decode_concurrency=1,
            prompt_concurrency=1,
            prefill_step_size=64,
            prompt_cache_size=1,
            backend=backend,
        )

    def test_mlx_serve_backend_forced_lm_forced_vlm_and_auto(self) -> None:
        from utq.mlx import server as srv_mod

        with tempfile.TemporaryDirectory() as td:
            vlm_dir = pathlib.Path(td) / "vlm_ckpt"
            vlm_dir.mkdir()
            (vlm_dir / "config.json").write_text(
                json.dumps({"model_type": "qwen3_vl", "vision_config": {"depth": 1}}), encoding="utf-8"
            )
            (vlm_dir / "utq_config.json").write_text("{}", encoding="utf-8")

            text_dir = pathlib.Path(td) / "text_ckpt"
            text_dir.mkdir()
            (text_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}), encoding="utf-8")
            (text_dir / "utq_config.json").write_text("{}", encoding="utf-8")

            load_calls: list[dict[str, object]] = []
            vlm_calls: list[str] = []

            class _FakeProvider:
                def __init__(self, cli_args: object) -> None:
                    self.cli_args = cli_args
                    self.pipeline_group = None
                    self.tensor_group = None
                    self.is_distributed = False
                    self._tokenizer_config = {}

                def reset(self) -> None:
                    pass

            def _fake_run(_host: str, _port: int, provider: object) -> None:
                provider._load(provider.cli_args.model)  # type: ignore[attr-defined]

            fake_mx = types.SimpleNamespace(clear_cache=lambda: None)

            def _fake_load(mdir, **kw):
                load_calls.append({"mdir": str(mdir), **kw})
                return (object(), types.SimpleNamespace(chat_template="x", default_chat_template="x"), {})
            fake_pkg = types.SimpleNamespace(
                _require_mlx=lambda: (fake_mx, object()),
                load=_fake_load,
                load_mlx_model=_fake_load,
            )
            fake_mlx_server = types.ModuleType("mlx_lm.server")
            fake_mlx_server.ModelProvider = _FakeProvider  # type: ignore[attr-defined]
            fake_mlx_server.run = _fake_run  # type: ignore[attr-defined]
            fake_mlx_cache = types.ModuleType("mlx_lm.models.cache")
            fake_mlx_cache.make_prompt_cache = lambda _m: []  # type: ignore[attr-defined]
            fake_mlx_proc = types.ModuleType("mlx_lm.processors")
            fake_mlx_proc.load_processor = lambda _m, _c: None  # type: ignore[attr-defined]
            def _fake_get_classes(cfg: dict[str, object]) -> tuple[object, object]:
                if cfg.get("model_type") == "qwen3_moe":
                    return (object(), object())
                raise ValueError("not an mlx_lm model")

            fake_mlx_utils = types.ModuleType("mlx_lm.utils")
            fake_mlx_utils.maybe_set_recommended_wired_limit = lambda: None  # type: ignore[attr-defined]
            fake_mlx_utils._get_classes = _fake_get_classes  # type: ignore[attr-defined]
            fake_mlx_lm = types.ModuleType("mlx_lm")
            fake_mlx_lm.server = fake_mlx_server  # type: ignore[attr-defined]

            fake_mods = {
                "mlx_lm": fake_mlx_lm,
                "mlx_lm.server": fake_mlx_server,
                "mlx_lm.models": types.ModuleType("mlx_lm.models"),
                "mlx_lm.models.cache": fake_mlx_cache,
                "mlx_lm.processors": fake_mlx_proc,
                "mlx_lm.utils": fake_mlx_utils,
            }

            with (
                mock.patch.dict(sys.modules, fake_mods),
                mock.patch.object(srv_mod, "_pkg", return_value=fake_pkg),
                mock.patch(
                    "utq.mlx.vlm.importlib.util.find_spec",
                    side_effect=lambda name: object() if name == "mlx_vlm" else None,
                ),
                mock.patch.object(srv_mod, "run_mlx_vlm_server", side_effect=lambda _a, *, model_ref, port: vlm_calls.append(model_ref) or 0),
            ):
                # 1. Forced mlx_lm on VLM checkpoint must pass backend="mlx_lm" into load_mlx_model!
                rc1 = srv_mod._cmd_mlx_serve(self._make_args(vlm_dir, "mlx_lm"))
                self.assertEqual(rc1, 0)
                self.assertEqual(len(load_calls), 1)
                self.assertEqual(load_calls[0]["backend"], "mlx_lm")
                self.assertEqual(vlm_calls, [])

                # 2. Forced mlx_vlm on text checkpoint routes to VLM server!
                rc2 = srv_mod._cmd_mlx_serve(self._make_args(text_dir, "mlx_vlm"))
                self.assertEqual(rc2, 0)
                self.assertEqual(len(vlm_calls), 1)

                # 3. Auto on VLM routes to VLM server; auto on text routes to mlx_lm with explicit backend="mlx_lm"
                rc3 = srv_mod._cmd_mlx_serve(self._make_args(vlm_dir, "auto"))
                self.assertEqual(rc3, 0)
                self.assertEqual(len(vlm_calls), 2)

                rc4 = srv_mod._cmd_mlx_serve(self._make_args(text_dir, "auto"))
                self.assertEqual(rc4, 0)
                self.assertEqual(len(load_calls), 2)
                self.assertEqual(load_calls[1]["backend"], "mlx_lm")


class TestCompatFingerprintAndWarningsAndZeroFlags(unittest.TestCase):
    def test_canonical_compat_fingerprint_persisted_and_tamper_checked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td) / "ckpt"
            d.mkdir()
            sp0 = d / "model-utq-L000.safetensors"
            sp1 = d / "model-utq-L001.safetensors"
            _write_moe_layer_shard(sp0, layer_idx=0, bpw_x2=6, codebook_id=0, wfp="1" * 64)
            _write_moe_layer_shard(sp1, layer_idx=1, bpw_x2=6, codebook_id=0, wfp="2" * 64)
            (d / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            finalize_utq_dir(d, base_revision="sha256:0123456789abcdef", extra_config={"base_manifest_sha256": "c" * 64})
            ucfg = json.loads((d / "utq_config.json").read_text(encoding="utf-8"))
            expected_fp = shard_compat_fingerprint(sp0)
            self.assertEqual(ucfg.get("compat_fingerprint"), expected_fp)

            summ = summarize_utq_dir(d)
            self.assertEqual(summ["compat_fingerprint"], expected_fp)
            md = render_model_card(summ, repo_id="org/Model-UTQ")
            self.assertIn(f"utq_compat_id:{expected_fp}", md)

            # Tampering utq_config.json compat_fingerprint must fail closed in verify_utq_dir, summarize, and build_utq_index!
            ucfg["compat_fingerprint"] = "f" * 64
            (d / "utq_config.json").write_text(json.dumps(ucfg, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                verify_utq_dir(d, verify_hashes=True)
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                summarize_utq_dir(d)
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                build_utq_index([d], out_path=pathlib.Path(td) / "idx.json", base_model="org/Model")

    def test_colocated_dense_projections_preserve_moe_compat_fingerprint_and_reject_spoofed_hf_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d = root / "hybrid_ckpt"
            d.mkdir()
            sp0 = d / "model-utq-L000.safetensors"
            sp1 = d / "model-utq-L001.safetensors"
            _write_moe_layer_shard(sp0, layer_idx=0, bpw_x2=6, codebook_id=0, wfp="1" * 64, extra_dense_name="linear_attn.in_proj")
            _write_moe_layer_shard(sp1, layer_idx=1, bpw_x2=6, codebook_id=0, wfp="2" * 64, extra_dense_name="self_attn.q_proj")
            (d / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            finalize_utq_dir(d, base_revision="sha256:0123456789abcdef", extra_config={"base_manifest_sha256": "c" * 64})
            self.assertEqual(shard_compat_fingerprint(sp0), shard_compat_fingerprint(sp1))
            verify_utq_dir(d, verify_hashes=True, strict_utq=True)

            # Offline spoofed HF-only index must be rejected by BOTH build_utq_index AND verify_utq_index(verify_remote=True)!
            class _RangeHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:
                    return

                def do_GET(self) -> None:
                    data = (d / pathlib.Path(self.path).name).read_bytes()
                    total = len(data)
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        s_s, e_s = rng[6:].split("-", 1)
                        s, e = int(s_s), min(int(e_s), total - 1) if e_s else total - 1
                        chunk = data[s : e + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {s}-{e}/{total}")
                    else:
                        chunk = data
                        self.send_response(200)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)

            srv = socketserver.TCPServer(("127.0.0.1", 0), _RangeHandler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                resolver = lambda _r, _rev, fn: f"http://127.0.0.1:{port}/{fn}"  # noqa: E731
                spoof_fp = "e" * 64
                fake_hf = {
                    "source_kind": "hf", "repo_id": "alice/spoof", "revision": "1" * 40, "author": "alice",
                    "bpw_x2": 6, "codebook_id": 0, "compat_fingerprint": spoof_fp, "encoder_metadata": {},
                    "base_model": "org/TestMoE", "base_manifest_sha256": None, "base_revision": None,
                    "shards": {"0": {"filename": sp0.name, "size_bytes": sp0.stat().st_size}},
                    "shard_metas": None, "stats_embedded": None,
                }
                with mock.patch("utq.index.builder._inspect_hf_source", return_value=fake_hf):
                    with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                        build_utq_index(["alice/spoof"], out_path=root / "spoof_idx.json", url_resolver=resolver)

                spoof_doc = {
                    "schema_version": "utq.index.v1", "base_model": "org/TestMoE", "compat_fingerprint": spoof_fp,
                    "author": "alice", "cross_author": False,
                    "sources": [{
                        "key": "r6_cb0", "source_kind": "hf", "author": "alice", "repo_id": "alice/spoof",
                        "revision": "1" * 40, "bpw_x2": 6, "codebook_id": 0,
                        "shards": {"0": {"filename": sp0.name, "size_bytes": sp0.stat().st_size}},
                    }],
                }
                spoof_doc["index_sha256"] = canonical_json_sha256(spoof_doc)
                spoof_p = root / "spoof_verify.json"
                spoof_p.write_text(json.dumps(spoof_doc) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                    verify_utq_index(spoof_p, verify_remote=True, url_resolver=resolver)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_incomplete_stats_geometry_rejected_for_expert_and_analytic_fallback_for_layer_projection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            sa, sb = root / "sa", root / "sb"
            sa.mkdir()
            sb.mkdir()
            _write_moe_layer_shard(sa / "model-utq-L000.safetensors", layer_idx=0, bpw_x2=4, codebook_id=0, num_experts=2)
            _write_moe_layer_shard(sb / "model-utq-L000.safetensors", layer_idx=0, bpw_x2=6, codebook_id=0, num_experts=2)
            compute_source_stats(sa, base_model="org/TestMoE")
            compute_source_stats(sb, base_model="org/TestMoE")
            for sd in (sa, sb):
                st = json.loads((sd / "utq_stats.json").read_text(encoding="utf-8"))
                st["metric_source"] = "weight_error"
                (sd / "utq_stats.json").write_text(json.dumps(st) + "\n", encoding="utf-8")

            idx_p = root / "idx.json"
            idx_doc = build_utq_index([sa, sb], out_path=idx_p, base_model="org/TestMoE", base_manifest_sha256="d" * 64)
            # 1) Truncated utq_stats.json on disk (1 of 3 projections) rejected by build_utq_index!
            st_trunc = json.loads((sa / "utq_stats.json").read_text(encoding="utf-8"))
            st_trunc["layers"]["0"]["projections"] = {"gate_proj": st_trunc["layers"]["0"]["projections"]["gate_proj"]}
            (sa / "utq_stats.json").write_text(json.dumps(st_trunc) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "projections"):
                build_utq_index([sa, sb], out_path=root / "bad_idx.json", base_model="org/TestMoE")

            # 2) Truncated 1-of-3 projections OR 1-of-2 num_experts in index doc -> expert raises, layer/proj analytic_fallback!
            for mode in ("drop_proj", "trunc_experts", "drop_proj_no_shard_meta"):
                doc = json.loads(json.dumps(idx_doc))
                doc.pop("index_sha256", None)
                if mode == "drop_proj_no_shard_meta":
                    for s in doc["sources"]:
                        s["shards"]["0"].pop("projection_roles", None)
                        s["shards"]["0"].pop("num_experts", None)
                for sk in doc["source_stats"]:
                    projs = doc["source_stats"][sk]["0"]["projections"]
                    if mode in ("drop_proj", "drop_proj_no_shard_meta"):
                        doc["source_stats"][sk]["0"]["projections"] = {"gate_proj": projs["gate_proj"]}
                    else:
                        for pinfo in projs.values():
                            pinfo["num_experts"] = 1
                            pinfo["h_err_f16_b64"] = encode_f16_b64([0.1])
                            pinfo["snr_db_f16_b64"] = encode_f16_b64([20.0])
                            pinfo["norm2_f16_b64"] = encode_f16_b64([1.0])
                with self.assertRaisesRegex(ValueError, "complete per-expert source stats"):
                    plan_source_mix(doc, target_gib=1.0, granularity="expert")
                for gran in ("layer", "projection"):
                    rec = plan_source_mix(doc, target_gib=1.0, granularity=gran)
                    self.assertEqual(rec["metric_source"], "analytic_fallback", f"mode={mode} gran={gran}")

    def test_budget_component_warnings_surface_in_all_modes_and_kv_zero_rejected_with_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src_a = root / "src_a"
            src_b = root / "src_b"
            src_a.mkdir()
            src_b.mkdir()
            _write_moe_layer_shard(src_a / "model-utq-L000.safetensors", layer_idx=0, bpw_x2=4, codebook_id=0)
            _write_moe_layer_shard(src_b / "model-utq-L000.safetensors", layer_idx=0, bpw_x2=6, codebook_id=0)

            idx_p = root / "utq_index.json"
            build_utq_index(
                [src_a, src_b],
                out_path=idx_p,
                base_model="org/TestMoE",
                base_manifest_sha256="d" * 64,
                base_components={
                    "dense": {
                        "default_variant": "bf16",
                        "variants": {
                            "bf16": {"resident_gib": 0.2},
                            "utq_3.0": {"resident_gib": 0.05},
                        },
                    }
                },
            )
            idx_doc = json.loads(idx_p.read_text(encoding="utf-8"))
            recipe = plan_source_mix(idx_doc, target_gib=1.0, components={"dense": "utq_3.0"})
            self.assertTrue(recipe.get("warnings"))
            self.assertIn("dense='utq_3.0'", recipe["warnings"][0])

            # mix_from_recipe dry_run + real must both carry warnings
            dry_mix = mix_from_recipe(recipe, root / "out_dry", dry_run=True)
            self.assertEqual(dry_mix.get("warnings"), recipe["warnings"])
            real_mix = mix_from_recipe(recipe, root / "out_real", finalize=False)
            self.assertEqual(real_mix.get("warnings"), recipe["warnings"])

            # publish_recipe_to_hf dry_run + sanitized utq_recipe.json + published README.md must all carry warnings!
            dry_pub = publish_recipe_to_hf(recipe, "user/mixed-test", dry_run=True)
            self.assertEqual(dry_pub.get("warnings"), recipe["warnings"])
            clean_pub = _sanitize_recipe_for_hf(recipe, base_manifest_sha="d" * 64)
            self.assertEqual(clean_pub.get("warnings"), recipe["warnings"])
            card_md = _render_published_overlay_card("user/mixed-test", clean_pub).decode("utf-8")
            self.assertIn("Warnings / Component Budget Notice", card_md)
            self.assertIn("dense='utq_3.0'", card_md)

            # CLI `utq plan --index` text & JSON must surface warnings
            rec_p = root / "recipe.json"
            rc_p, out_p, err_p = _run_cli(
                ["plan", "--index", str(idx_p), "--target-gib", "1.0", "--budget-component", "dense=utq_3.0", "-o", str(rec_p)]
            )
            self.assertEqual(rc_p, 0, err_p)
            self.assertIn("dense='utq_3.0'", err_p)

            rc_pj, out_pj, err_pj = _run_cli(
                ["plan", "--index", str(idx_p), "--target-gib", "1.0", "--budget-component", "dense=utq_3.0", "--json"]
            )
            self.assertEqual(rc_pj, 0, err_pj)
            self.assertTrue(json.loads(out_pj).get("warnings"))
            self.assertIn("dense='utq_3.0'", err_pj)

            # CLI `utq mix --recipe` dry-run and 1-shot `--json` must surface warnings
            rc_m1, out_m1, err_m1 = _run_cli(["mix", "--recipe", str(rec_p), "-o", str(root / "m1"), "--dry-run"])
            self.assertEqual(rc_m1, 0, err_m1)
            self.assertTrue(json.loads(out_m1).get("warnings"))
            self.assertIn("dense='utq_3.0'", err_m1)

            rc_m2, out_m2, err_m2 = _run_cli(
                ["mix", "--index", str(idx_p), "--target-gib", "1.0", "--budget-component", "dense=utq_3.0", "-o", str(root / "m2"), "--dry-run", "--json"]
            )
            self.assertEqual(rc_m2, 0, err_m2)
            self.assertTrue(json.loads(out_m2)["mix"].get("warnings"))
            self.assertIn("dense='utq_3.0'", err_m2)

            # Zero-valued numeric planning flags must be rejected when combined with --recipe!
            rc_z, _, err_z = _run_cli(["mix", "--recipe", str(rec_p), "--kv-gib", "0", "-o", str(root / "mz"), "--dry-run"])
            self.assertEqual(rc_z, 2)
            self.assertIn("--kv-gib", err_z)

    def test_compact_eval_json_sets_eval_summary_without_conflicting_schema(self) -> None:
        from utq.eval import cli as eval_cli

        fake_report = {
            "schema": "utq.eval_report.v1",
            "schema_version": "utq.eval_report.v1",
            "summary": {"mean_kl": 0.012},
            "doc_stats": [{"id": 0, "kl": 0.012}],
        }
        args = argparse.Namespace(
            model="dummy",
            model_pos=None,
            base_dir=None,
            allow_unverified_base=False,
            revision=None,
            output_json=None,
            output_md=None,
            track="all",
            teacher=None,
            teacher_revision=None,
            teacher_cache=None,
            wikitext=None,
            panel=None,
            label="utq",
            device="cpu",
            teacher_device="cpu",
            max_sequence_length=128,
            wikitext_len=128,
            max_docs=1,
            thinking="off",
            add_bos=False,
            allow_fallback_chat_template=False,
            confident_threshold=0.9,
            bootstrap=10,
            seed=0,
            no_fp32_lm_head=False,
            allow_materialized=False,
            trust_remote_code=False,
            json=True,
        )
        buf = io.StringIO()
        with (
            mock.patch.object(eval_cli.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(eval_cli, "evaluate_utq_checkpoint", return_value=fake_report),
            contextlib.redirect_stdout(buf),
        ):
            rc = eval_cli._cmd_eval(args)
        self.assertEqual(rc, 0)
        compact = json.loads(buf.getvalue())
        self.assertEqual(compact["schema_version"], "utq.eval_summary.v1")
        self.assertNotIn("schema", compact)
        self.assertTrue(compact["doc_stats_omitted"])
        self.assertNotIn("doc_stats", compact)


if __name__ == "__main__":
    unittest.main()
