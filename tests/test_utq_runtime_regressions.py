# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for UTQ pipeline, HF loader/quantizer, and MLX embedding guards."""
from __future__ import annotations

import array
import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq.hf import loader as hf_loader  # noqa: E402
from utq.hf import quantizer as hf_quantizer  # noqa: E402
from utq.hf import skeleton as hf_skeleton  # noqa: E402
from utq.mlx import embedding as mlx_embedding  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    default_codebook_for_bpw_x2,
    inspect_utq_safetensors,
    write_aligned_safetensors_streaming,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


class _FakeMetaCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> bool:
        return False


class _FakeMlxDtype:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"FakeDtype({self.name})"


class _FakeMlxArray:
    def __init__(
        self, values: list[int], shape: tuple[int, ...], dtype: _FakeMlxDtype, sync_counter: list[int]
    ) -> None:
        self._values = list(values)
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self._sync_counter = sync_counter

    def reshape(self, *shape: int) -> _FakeMlxArray:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if shape == (-1,):
            return _FakeMlxArray(self._values, (len(self._values),), self.dtype, self._sync_counter)
        return _FakeMlxArray(self._values, tuple(shape), self.dtype, self._sync_counter)

    def astype(self, dtype: _FakeMlxDtype) -> _FakeMlxArray:
        return _FakeMlxArray(self._values, self.shape, dtype, self._sync_counter)

    def __lt__(self, other: int) -> _FakeMlxArray:
        return _FakeMlxArray([int(v < other) for v in self._values], self.shape, self.dtype, self._sync_counter)

    def __ge__(self, other: int) -> _FakeMlxArray:
        return _FakeMlxArray([int(v >= other) for v in self._values], self.shape, self.dtype, self._sync_counter)

    def __or__(self, other: _FakeMlxArray) -> _FakeMlxArray:
        vals = [int(bool(a) or bool(b)) for a, b in zip(self._values, other._values)]
        return _FakeMlxArray(vals, self.shape, self.dtype, self._sync_counter)

    def __and__(self, other: _FakeMlxArray) -> _FakeMlxArray:
        vals = [int(bool(a) and bool(b)) for a, b in zip(self._values, other._values)]
        return _FakeMlxArray(vals, self.shape, self.dtype, self._sync_counter)

    def item(self) -> Any:
        self._sync_counter[0] += 1
        return bool(self._values[0]) if self._values else False


class _FakeMlxModule:
    def __init__(self, sync_counter: list[int]) -> None:
        self._sync_counter = sync_counter
        self.float32 = _FakeMlxDtype("float32")
        self.float16 = _FakeMlxDtype("float16")
        self.bfloat16 = _FakeMlxDtype("bfloat16")
        self.int8 = _FakeMlxDtype("int8")
        self.int16 = _FakeMlxDtype("int16")
        self.int32 = _FakeMlxDtype("int32")
        self.int64 = _FakeMlxDtype("int64")
        self.uint8 = _FakeMlxDtype("uint8")
        self.uint16 = _FakeMlxDtype("uint16")
        self.uint32 = _FakeMlxDtype("uint32")
        self.uint64 = _FakeMlxDtype("uint64")

    def any(self, arr: _FakeMlxArray) -> _FakeMlxArray:
        return _FakeMlxArray([int(any(arr._values))], (), self.int32, self._sync_counter)

    def array(self, val: Any, dtype: _FakeMlxDtype | None = None) -> _FakeMlxArray:
        dt = dtype if dtype is not None else self.int32
        if isinstance(val, list):
            return _FakeMlxArray([int(v) for v in val], (len(val),), dt, self._sync_counter)
        return _FakeMlxArray([int(val)], (), dt, self._sync_counter)

    def zeros(self, shape: tuple[int, ...], dtype: _FakeMlxDtype | None = None) -> _FakeMlxArray:
        return _FakeMlxArray([], shape, dtype or self.bfloat16, self._sync_counter)

    def where(self, cond: _FakeMlxArray, a: _FakeMlxArray, b: _FakeMlxArray) -> _FakeMlxArray:
        bval = b._values[0] if len(b._values) == 1 else 0
        vals = [av if cv else bval for cv, av in zip(cond._values, a._values)]
        return _FakeMlxArray(vals, a.shape, a.dtype, self._sync_counter)


@unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "requires torch and safetensors")
class TestQuantizePipelineCodebookResolution(unittest.TestCase):
    """Regression tests for `QuantizeConfig.codebook_id` in `utq.pipeline.runner`."""

    def _build_tiny_dense_model(self, model_dir: pathlib.Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
        (model_dir / "config.json").write_text(
            json.dumps({
                "model_type": "llama",
                "hidden_size": 128,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
            }) + "\n",
            encoding="utf-8",
        )
        q_raw = array.array("f", [0.01] * (32 * 128)).tobytes()
        g_raw = array.array("f", [0.02] * (64 * 128)).tobytes()
        write_aligned_safetensors_streaming(
            model_dir / "model.safetensors",
            [
                TensorWriteSpec("model.layers.0.self_attn.o_proj.weight", "F32", (32, 128), q_raw),
                TensorWriteSpec("model.layers.0.mlp.down_proj.weight", "F32", (64, 128), g_raw),
            ],
            metadata={"format": "pt"},
        )

    def _run_mocked_quantize(
        self,
        model_dir: pathlib.Path,
        out_dir: pathlib.Path,
        *,
        bpw_spec: str = "3.5",
        codebook_id: int | None = None,
        plan_path: pathlib.Path | None = None,
        scope: str = "auto",
        dense_rate: str | None = None,
    ) -> tuple[list[tuple[int, int]], dict[str, Any]]:
        import torch
        from utq.encode.math_ops import QuantizedTensorResult
        from utq.pipeline import QuantizeConfig, quantize_model
        from utq.pipeline import runner as runner_mod

        calls: list[tuple[int, int]] = []

        class _DummyEnc:
            torch_device = "cpu"

            def __init__(self, **_kw: Any) -> None:
                pass

            def __enter__(self) -> _DummyEnc:
                return self

            def __exit__(self, *_args: Any) -> bool:
                return False

        def _fake_quantize_weight_utq(
            *,
            W: Any,
            su_f32: Any,
            rate_x2: int,
            cb_id: int,
            **_kw: Any,
        ) -> QuantizedTensorResult:
            calls.append((int(rate_x2), int(cb_id)))
            orig_n, orig_k = int(W.shape[0]), int(W.shape[1])
            pad_n = ((orig_n + 31) // 32) * 32
            pad_k = ((orig_k + 127) // 128) * 128
            trellis = torch.zeros((pad_n // 32, pad_k // 8, 4 * int(rate_x2)), dtype=torch.int32)
            scales = torch.ones((pad_n,), dtype=torch.float32)
            signs = torch.zeros((pad_k // 32,), dtype=torch.int32)
            return QuantizedTensorResult(
                trellis_i32=trellis,
                s_row_eff_f32=scales,
                su_i32=signs,
                orig_shape=(orig_n, orig_k),
                padded_shape=(pad_n, pad_k),
                rate_x2=int(rate_x2),
                cb_id=int(cb_id),
                snr_db=25.0,
                h_err_pct=0.5,
                tb_closed=1,
                tb_fallback=0,
                Wq_orig=None,
            )

        cfg = QuantizeConfig(
            model_dir=model_dir,
            out_dir=out_dir,
            bpw_spec=bpw_spec,
            codebook_id=codebook_id,
            plan_path=plan_path,
            scope=scope,
            dense_rate=dense_rate,
            allow_no_hessian=True,
            resume=False,
            finalize=False,
        )
        with (
            mock.patch.object(runner_mod, "_resolve_quantize_backend", return_value=("metal", [0])),
            mock.patch.object(
                runner_mod,
                "ensure_libutq_metal_enc",
                return_value=(pathlib.Path("/tmp/fake.dylib"), pathlib.Path("/tmp/fake.metallib")),
            ),
            mock.patch.object(runner_mod, "UtqMetalEncoder", _DummyEnc),
            mock.patch.object(runner_mod, "quantize_weight_utq", side_effect=_fake_quantize_weight_utq),
        ):
            quantize_model(cfg)
        meta = inspect_utq_safetensors(out_dir / "model-utq-L000.safetensors")["metadata"]
        return calls, meta

    def test_proj_overrides_plan_uses_codebook_id_none_and_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "tiny_dense"
            self._build_tiny_dense_model(mdir)

            q_pfx = "model.layers.0.self_attn.o_proj"
            g_pfx = "model.layers.0.mlp.down_proj"

            plan_default = {
                "schema_version": "utq.plan.v1",
                "model_dir_name": mdir.name,
                "scope": "all",
                "granularity": "projection",
                "layers": {
                    "0": {
                        "bpw_x2": 8,
                        "codebook_id": 2,
                        "projections": {
                            q_pfx: {"bpw_x2": 10, "codebook_id": 2},
                            g_pfx: {"bpw_x2": 8, "codebook_id": 2},
                        },
                    }
                },
            }
            plan_p = root / "plan.json"
            plan_p.write_text(json.dumps(plan_default), encoding="utf-8")

            calls_none, meta_none = self._run_mocked_quantize(
                mdir, root / "out_plan_none", plan_path=plan_p, codebook_id=None
            )
            self.assertEqual(sorted(calls_none), [(8, 2), (10, 2)])
            self.assertEqual(json.loads(meta_none["codebook_map_json"]), {q_pfx: 2, g_pfx: 2})
            self.assertEqual(json.loads(meta_none["bpw_x2_map_json"]), {q_pfx: 10, g_pfx: 8})

            calls_cb2, meta_cb2 = self._run_mocked_quantize(
                mdir, root / "out_plan_cb2", plan_path=plan_p, codebook_id=2
            )
            self.assertEqual(sorted(calls_cb2), [(8, 2), (10, 2)])
            self.assertEqual(json.loads(meta_cb2["codebook_map_json"]), {q_pfx: 2, g_pfx: 2})

    def test_scope_all_dense_bpw_exp_pr_uses_codebook_id_none_and_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "tiny_dense"
            self._build_tiny_dense_model(mdir)

            q_pfx = "model.layers.0.self_attn.o_proj"
            g_pfx = "model.layers.0.mlp.down_proj"

            calls_none, meta_none = self._run_mocked_quantize(
                mdir,
                root / "out_exp_none",
                bpw_spec="4.0",
                scope="all",
                dense_rate="3.0",
                codebook_id=None,
            )
            exp_cid_6 = default_codebook_for_bpw_x2(6)
            self.assertEqual(calls_none, [(6, exp_cid_6), (6, exp_cid_6)])
            self.assertEqual(json.loads(meta_none["bpw_x2_map_json"]), {q_pfx: 6, g_pfx: 6})
            self.assertEqual(json.loads(meta_none["codebook_map_json"]), {q_pfx: exp_cid_6, g_pfx: exp_cid_6})

            calls_cb2, meta_cb2 = self._run_mocked_quantize(
                mdir,
                root / "out_exp_cb2",
                bpw_spec="4.5",
                scope="all",
                dense_rate="4.0",
                codebook_id=2,
            )
            self.assertEqual(calls_cb2, [(8, 2), (8, 2)])
            self.assertEqual(json.loads(meta_cb2["bpw_x2_map_json"]), {q_pfx: 8, g_pfx: 8})
            self.assertEqual(json.loads(meta_cb2["codebook_map_json"]), {q_pfx: 2, g_pfx: 2})


class TestHfLoadTrustRemoteCodeForwarding(unittest.TestCase):
    """Regression tests for `trust_remote_code` forwarding into `_build_empty_skeleton`."""

    def test_build_empty_skeleton_forwards_trust_remote_code_to_all_from_config_paths(self) -> None:
        calls: list[tuple[str, Any, bool]] = []

        class _FakeAutoCausalLM:
            @staticmethod
            def from_config(cfg: Any, trust_remote_code: bool = False) -> dict[str, Any]:
                calls.append(("causal", cfg, trust_remote_code))
                if getattr(cfg, "_reject_outer", False):
                    raise ValueError("composite config requires text_config")
                return {"kind": "causal", "trc": trust_remote_code}

        class _FakeAutoImageText:
            @staticmethod
            def from_config(cfg: Any, trust_remote_code: bool = False) -> dict[str, Any]:
                calls.append(("img_text", cfg, trust_remote_code))
                return {"kind": "img_text", "trc": trust_remote_code}

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoModelForCausalLM = _FakeAutoCausalLM  # type: ignore[attr-defined]
        fake_tf.AutoModelForImageTextToText = _FakeAutoImageText  # type: ignore[attr-defined]

        with (
            mock.patch.dict(sys.modules, {"transformers": fake_tf}),
            mock.patch.object(hf_skeleton, "_empty_weights_ctx", _FakeMetaCtx),
        ):
            cfg_causal = types.SimpleNamespace(architectures=["RemoteCustomForCausalLM"])
            out_def = hf_skeleton._build_empty_skeleton(cfg_causal, prefer_causal_lm=True)
            out_true = hf_skeleton._build_empty_skeleton(cfg_causal, prefer_causal_lm=True, trust_remote_code=True)
            self.assertEqual(out_def, {"kind": "causal", "trc": False})
            self.assertEqual(out_true, {"kind": "causal", "trc": True})

            inner_txt = types.SimpleNamespace(architectures=["InnerCausalLM"])
            cfg_comp = types.SimpleNamespace(
                architectures=["RemoteVlmForConditionalGeneration"],
                _reject_outer=True,
                get_text_config=lambda: inner_txt,
            )
            out_comp = hf_skeleton._build_empty_skeleton(cfg_comp, prefer_causal_lm=True, trust_remote_code=True)
            self.assertEqual(out_comp, {"kind": "causal", "trc": True})

            cfg_vlm = types.SimpleNamespace(architectures=["RemoteVlmForConditionalGeneration"])
            out_vlm_def = hf_skeleton._build_empty_skeleton(cfg_vlm, prefer_causal_lm=False)
            out_vlm_true = hf_skeleton._build_empty_skeleton(cfg_vlm, prefer_causal_lm=False, trust_remote_code=True)
            self.assertEqual(out_vlm_def, {"kind": "img_text", "trc": False})
            self.assertEqual(out_vlm_true, {"kind": "img_text", "trc": True})

        self.assertEqual(
            [(kind, trc) for kind, _, trc in calls],
            [
                ("causal", False),
                ("causal", True),
                ("causal", True),
                ("causal", True),
                ("img_text", False),
                ("img_text", True),
            ],
        )

    def test_hf_load_forwards_trust_remote_code_into_build_empty_skeleton(self) -> None:
        recorded: list[bool] = []

        class _SentinelStop(RuntimeError):
            pass

        def _spy_build_skeleton(
            _cfg: Any,
            prefer_causal_lm: bool = False,
            trust_remote_code: bool = False,
            local_files_only: bool = False,
            text_only: bool | None = None,
        ) -> Any:
            del prefer_causal_lm, text_only
            recorded.append((bool(trust_remote_code), bool(local_files_only)))
            raise _SentinelStop("captured")

        fake_torch = types.ModuleType("torch")
        fake_torch.device = lambda d: types.SimpleNamespace(type="cpu", index=None)  # type: ignore[attr-defined]
        fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
        fake_torch.float32 = "float32"  # type: ignore[attr-defined]
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        fake_torch_nn = types.ModuleType("torch.nn")
        fake_torch_nn.Module = object  # type: ignore[attr-defined]
        fake_torch.nn = fake_torch_nn  # type: ignore[attr-defined]

        fake_st = types.ModuleType("safetensors")
        fake_st.safe_open = mock.MagicMock()  # type: ignore[attr-defined]

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=mock.MagicMock())  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td)
            (mdir / "utq_config.json").write_text(
                json.dumps({"format": "utq.v1", "packaging_mode": "complete", "tensors": {}}),
                encoding="utf-8",
            )
            (mdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {}}),
                encoding="utf-8",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "torch": fake_torch,
                        "torch.nn": fake_torch_nn,
                        "safetensors": fake_st,
                        "transformers": fake_tf,
                    },
                ),
                mock.patch.object(hf_loader, "verify_utq_dir", return_value={"packaging_mode": "complete"}),
                mock.patch.object(
                    hf_loader,
                    "_load_hf_config",
                    return_value=types.SimpleNamespace(architectures=["RemoteCustomForCausalLM"]),
                ),
                mock.patch.object(hf_loader, "_build_empty_skeleton", side_effect=_spy_build_skeleton),
            ):
                for trc, lfo in ((False, False), (True, True)):
                    with self.assertRaises(_SentinelStop):
                        hf_loader.load(mdir, device="cpu", trust_remote_code=trc, local_files_only=lfo)

        self.assertEqual(recorded, [(False, False), (True, True)])


class TestHfQuantizerMoePrefillThreshold(unittest.TestCase):
    """Regression test asserting `UTQHfQuantizer` passes `prefill_threshold` to `swap_hf_moe_modules`."""

    def test_quantizer_forwards_prefill_threshold_to_swap_hf_moe_modules(self) -> None:
        captured_thresholds: list[int | None] = []

        def _spy_swap_moe(*_args: Any, **kwargs: Any) -> None:
            captured_thresholds.append(kwargs.get("prefill_threshold"))

        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td)
            shard_name = "model-utq-L000.safetensors"
            (mdir / shard_name).write_bytes(b"stub")
            utq_cfg = {
                "format": UTQ_FORMAT_VERSION,
                "min_reader_version": 1,
                "packaging_mode": "complete",
                "mul_const": UTQ_MUL_CONST,
                "bit_order": UTQ_BIT_ORDER,
                "tensors": {
                    "model.layers.0.mlp.experts.gate_proj": {
                        "kind": "moe",
                        "shard": shard_name,
                        "bpw_x2": 7,
                        "codebook_id": 2,
                        "orig_shape": [2, 32, 128],
                    },
                    "model.layers.0.mlp.experts.up_proj": {
                        "kind": "moe",
                        "shard": shard_name,
                        "bpw_x2": 7,
                        "codebook_id": 2,
                        "orig_shape": [2, 32, 128],
                    },
                    "model.layers.0.mlp.experts.down_proj": {
                        "kind": "moe",
                        "shard": shard_name,
                        "bpw_x2": 7,
                        "codebook_id": 2,
                        "orig_shape": [2, 128, 32],
                    },
                },
            }

            class _FakeDev:
                def __init__(self, typ: str, idx: int = 0) -> None:
                    self.type = typ
                    self.index = idx

            fake_torch = types.ModuleType("torch")
            fake_torch.dtype = str  # type: ignore[attr-defined]
            fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
            fake_torch.device = lambda typ, idx=0: _FakeDev(typ, idx)  # type: ignore[attr-defined]
            fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda _d: (8, 9),
            )
            fake_torch_nn = types.ModuleType("torch.nn")
            fake_torch.nn = fake_torch_nn  # type: ignore[attr-defined]

            fake_hf_mod = types.SimpleNamespace(
                UTQEmbedding=object,
                UTQLinear=object,
                UTQMoE=object,
                UtqCudaRuntime=lambda **_kw: object(),
                _get_submodule=lambda _m, _p: None,
                _set_submodule=lambda _m, _p, _v: None,
                _group_moe_triplets=hf_skeleton._group_moe_triplets,
                _parse_unique_moe_layer_indices=hf_skeleton._parse_unique_moe_layer_indices,
                _resolve_skeleton_submodule=hf_skeleton._resolve_skeleton_submodule,
                _patch_modulelist_moe_parent=hf_skeleton._patch_modulelist_moe_parent,
            )

            class _BaseCfg:
                def __init__(self, **kw: Any) -> None:
                    for k, v in kw.items():
                        setattr(self, k, v)

            class _BaseQuant:
                def __init__(self, quantization_config: Any, **_kw: Any) -> None:
                    self.quantization_config = quantization_config

            cfg_cls = hf_quantizer._make_config_class(_BaseCfg, has_transformers=False)
            quant_cls = hf_quantizer._make_quantizer_class(_BaseQuant, has_transformers=False)

            model = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path=str(mdir), dtype="bfloat16"))
            qcfg = cfg_cls(model_dir=str(mdir), prefill_threshold=24)
            quant = quant_cls(qcfg)

            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_torch_nn}),
                mock.patch("importlib.import_module", return_value=fake_hf_mod),
                mock.patch.object(
                    hf_quantizer,
                    "validate_utq_checkpoint_dir",
                    return_value=({"packaging_mode": "complete"}, utq_cfg),
                ),
                mock.patch.object(hf_quantizer, "swap_hf_moe_modules", side_effect=_spy_swap_moe),
            ):
                quant._process_model_before_weight_loading(model, device_map={"": "cuda:0"})

        self.assertEqual(captured_thresholds, [24])


class TestMlxEmbeddingPrefillBoundsThreshold(unittest.TestCase):
    """Regression tests verifying `strict_bounds='prefill'` skips host sync for `t_tot <= 16`."""

    def _invoke_embedding(
        self, token_vals: list[int], *, strict_bounds: bool | str, orig_v: int = 16
    ) -> int:
        sync_counter = [0]
        fake_mx = _FakeMlxModule(sync_counter)
        fake_pkg = types.SimpleNamespace(_require_mlx=lambda: (fake_mx, object()))

        trellis = _FakeMlxArray([], (1, 16, 32), fake_mx.uint32, sync_counter)
        s_row = _FakeMlxArray([], (32,), fake_mx.float32, sync_counter)
        s_u = _FakeMlxArray([], (4,), fake_mx.uint32, sync_counter)
        tids = _FakeMlxArray(token_vals, (1, len(token_vals)), fake_mx.int32, sync_counter)

        def _fake_kernel(**kw: Any) -> list[_FakeMlxArray]:
            out_shape = kw["output_shapes"][0]
            return [_FakeMlxArray([], out_shape, kw["output_dtypes"][0], sync_counter)]

        with (
            mock.patch.object(mlx_embedding, "_pkg", return_value=fake_pkg),
            mock.patch.object(mlx_embedding, "_resolve_trellis_layout", return_value="v1"),
            mock.patch.object(mlx_embedding, "_get_kernels", return_value={"embed": _fake_kernel}),
            mock.patch.object(mlx_embedding, "_get_lut_f16", return_value="lut"),
        ):
            mlx_embedding.utq_mlx_embedding(
                tids,
                trellis,
                s_row,
                s_u,
                codebook_id=2,
                orig_shape=(orig_v, 128),
                out_dtype=fake_mx.bfloat16,
                strict_bounds=strict_bounds,
            )
        return sync_counter[0]

    def test_prefill_mode_skips_sync_for_decode_and_mtp_verify_batches(self) -> None:
        # Decode (t=1) and MTP verify batches (t=2..16) must never call .item() even with OOB ids.
        for t_tot in (1, 2, 8, 16):
            syncs = self._invoke_embedding([0] * (t_tot - 1) + [999], strict_bounds="prefill", orig_v=16)
            self.assertEqual(syncs, 0, f"Unexpected GPU->CPU host sync for strict_bounds='prefill' at t_tot={t_tot}")

        # True prefill (t > 16) still performs host check and raises IndexError on OOB.
        with self.assertRaises(IndexError):
            self._invoke_embedding([0] * 16 + [999], strict_bounds="prefill", orig_v=16)

        # In-bounds prefill (t=17) runs exactly one host check and succeeds.
        syncs_ok = self._invoke_embedding([0] * 17, strict_bounds="prefill", orig_v=16)
        self.assertEqual(syncs_ok, 1)

        # strict_bounds=True still enforces host bounds at t=1; strict_bounds=False never syncs.
        with self.assertRaises(IndexError):
            self._invoke_embedding([999], strict_bounds=True, orig_v=16)
        self.assertEqual(self._invoke_embedding([999] * 32, strict_bounds=False, orig_v=16), 0)


class TestOfflineAutoMapAndConfigFromDictValidation(unittest.TestCase):
    """Regression tests for offline auto_map safety, trusted auto_map precedence, and from_dict threshold checks."""

    def test_offline_auto_map_blocks_cross_repo_and_nonlocal_and_honors_trusted_override(self) -> None:
        called: list[tuple[str, bool]] = []

        class _AutoCausal:
            @staticmethod
            def from_config(cfg: Any, **kw: Any) -> str:
                called.append(("causal", bool(kw.get("trust_remote_code", False))))
                return "custom_causal"

        class _AutoIT:
            @staticmethod
            def from_config(cfg: Any, **kw: Any) -> str:
                called.append(("it", bool(kw.get("trust_remote_code", False))))
                return "custom_it"

        class _BuiltinArch:
            def __init__(self, cfg: Any) -> None:
                called.append(("builtin", False))

        fake_tf = types.SimpleNamespace(
            AutoModelForCausalLM=_AutoCausal,
            AutoModelForImageTextToText=_AutoIT,
            LlamaForCausalLM=_BuiltinArch,
        )

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"transformers": fake_tf}):
            with mock.patch.object(hf_skeleton, "_empty_weights_ctx", return_value=mock.MagicMock()):
                # 1. Cross-repo auto_map must fail closed in offline mode before touching from_config.
                cfg_xrepo = types.SimpleNamespace(
                    architectures=["CustomForCausalLM"],
                    auto_map={"AutoModelForCausalLM": "other-org/repo--modeling.CustomForCausalLM"},
                    _name_or_path=td,
                )
                with self.assertRaisesRegex(ValueError, "cross-repository auto_map"):
                    hf_skeleton._build_empty_skeleton(
                        cfg_xrepo, prefer_causal_lm=True, trust_remote_code=True, local_files_only=True
                    )
                self.assertEqual(called, [])

                # 2. Non-local _name_or_path with auto_map must fail closed in offline mode.
                cfg_remote = types.SimpleNamespace(
                    architectures=["CustomForCausalLM"],
                    auto_map={"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"},
                    _name_or_path="org/remote-model",
                )
                with self.assertRaisesRegex(ValueError, "non-local _name_or_path"):
                    hf_skeleton._build_empty_skeleton(
                        cfg_remote, prefer_causal_lm=True, trust_remote_code=True, local_files_only=True
                    )
                self.assertEqual(called, [])

                # 2b. Non-local _name_or_path on text_config fallback must also fail closed in offline mode.
                txt_remote = types.SimpleNamespace(
                    auto_map={"AutoModelForCausalLM": "modeling_txt.TxtForCausalLM"},
                    _name_or_path="org/remote-text",
                )
                cfg_txt_remote = types.SimpleNamespace(
                    architectures=["CustomForCausalLM"],
                    _name_or_path=td,
                    get_text_config=lambda: txt_remote,
                )
                with self.assertRaisesRegex(ValueError, "non-local _name_or_path"):
                    hf_skeleton._build_empty_skeleton(
                        cfg_txt_remote, prefer_causal_lm=True, trust_remote_code=True, local_files_only=True
                    )
                self.assertEqual(called, [])

                # 3. Trusted local auto_map takes precedence over a matching built-in architecture.
                cfg_local = types.SimpleNamespace(
                    architectures=["LlamaForCausalLM"],
                    auto_map={"AutoModelForCausalLM": "modeling_custom.LlamaForCausalLM"},
                    _name_or_path=td,
                )
                out = hf_skeleton._build_empty_skeleton(
                    cfg_local, prefer_causal_lm=False, trust_remote_code=True, local_files_only=True
                )
                self.assertEqual(out, "custom_causal")
                self.assertEqual(called, [("causal", True)])

    def test_from_dict_rejects_invalid_prefill_threshold_kwargs(self) -> None:
        from utq.hf import UTQQuantizationConfig

        cfg_cls = UTQQuantizationConfig
        for bad in (True, False, 1.5, "abc"):
            with self.assertRaises((TypeError, ValueError), msg=f"Should reject prefill_threshold={bad!r}"):
                cfg_cls.from_dict({}, prefill_threshold=bad)
        ok = cfg_cls.from_dict({}, prefill_threshold=32)
        self.assertEqual(ok.prefill_threshold, 32)


if __name__ == "__main__":
    unittest.main()
