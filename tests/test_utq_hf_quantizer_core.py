# SPDX-License-Identifier: Apache-2.0
"""UTQ Hugging Face quantizer core tests."""
from __future__ import annotations

import copy
import json
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

from test_utq_hf_quantizer import (
    UTQ_PY,
    _MockEmbedding,
    _MockExperts,
    _MockLinear,
    _MockModule,
    _MockNorm,
    _MockParam,
    _MockTensor,
    _MockTiedModel,
    _build_synthetic_utq_checkpoint,
    _make_mock_torch_and_utq_hf,
    _make_mock_transformers,
)


class TestUtqHfQuantizerCore(unittest.TestCase):
    """Pure-stdlib + mocked tests running with ZERO third-party packages required."""

    def test_lazy_import_zero_eager_third_party_deps(self) -> None:
        code = (
            "import sys, utq, utq.hf; "
            "forbidden = ('torch', 'transformers', 'vllm', 'mlx', 'numpy', "
            "'safetensors', 'huggingface_hub', 'accelerate'); "
            "leaked = [m for m in forbidden if m in sys.modules]; "
            "assert not leaked, f'Eagerly imported: {leaked}'; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": UTQ_PY},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_register_missing_or_old_transformers_fails_closed(self) -> None:
        import utq.hf as hfq

        # 1. Missing transformers -> ImportError with `pip install "utq[hf]"` hint
        with mock.patch.dict(
            sys.modules,
            {
                "transformers": None,
                "transformers.quantizers": None,
                "transformers.quantizers.auto": None,
            },
        ):
            with self.assertRaises(ImportError) as ctx:
                hfq.register()
            self.assertIn('pip install "utq[hf]"', str(ctx.exception))

        # 2. transformers < 5.0 (e.g. 4.49.0) -> ImportError enforcing transformers>=5.0.0!
        tf4_mods, _, _ = _make_mock_transformers(version="4.49.0")
        with mock.patch.dict(sys.modules, tf4_mods):
            with self.assertRaises(ImportError) as ctx4:
                hfq.register()
            self.assertIn("transformers>=5.0.0", str(ctx4.exception))
            self.assertIn("4.49.0", str(ctx4.exception))

            q_v4 = hfq.UTQHfQuantizer(hfq.UTQQuantizationConfig(), pre_quantized=True)
            with self.assertRaises(ImportError) as ctx4_env:
                q_v4.validate_environment()
            self.assertIn("transformers>=5.0.0", str(ctx4_env.exception))

    def test_config_security_from_dict_rejects_untrusted_paths_and_enforces_complete_cuda_only(self) -> None:
        import utq.hf as hfq

        cfg_cls = hfq.UTQQuantizationConfig
        cfg = cfg_cls(
            format="utq.v1",
            min_reader_version=1,
            packaging_mode="complete",
            prefill_threshold=32,
            capture_safe_embeddings=True,
            modules_to_not_convert=["lm_head"],
            moe_act_mode="situ_glu",
            moe_swiglu_limit=7.0,
            moe_linear_beta=0.1,
        )
        self.assertEqual(cfg.quant_method, "utq")
        d = cfg.to_dict()
        self.assertEqual(d["quant_method"], "utq")
        self.assertEqual(d["format"], "utq.v1")
        self.assertEqual(d["min_reader_version"], 1)
        self.assertEqual(d["packaging_mode"], "complete")
        self.assertEqual(d["prefill_threshold"], 32)
        self.assertEqual(d["moe_act_mode"], 3)

        # JSON + dict + pickle round-trip + equality
        parsed_json = json.loads(cfg.to_json_string())
        cfg2, unused = cfg_cls.from_dict(parsed_json, return_unused_kwargs=True, extra_unknown="x")
        self.assertEqual(cfg2, cfg)
        self.assertEqual(unused, {"extra_unknown": "x"})
        cfg3 = pickle.loads(pickle.dumps(cfg))
        self.assertEqual(cfg3, cfg)
        self.assertNotEqual(cfg, cfg_cls(prefill_threshold=64))

        # Security: untrusted config.json keys MUST be rejected in `from_dict`!
        for bad_payload in (
            {"quant_method": "utq", "runtime_lib": "/tmp/evil.so"},
            {"quant_method": "utq", "model_dir": "evil/repo"},
            {"quant_method": "utq", "base_dir": "/tmp/base"},
            {"quant_method": "utq", "runtime_lib": "/tmp/evil.so", "model_dir": "evil/repo"},
            {"quant_method": "utq", "cache_dir": "/tmp/cache"},
            {"quant_method": "utq", "token": "hf_leaked"},
            {"quant_method": "utq", "revision": "malicious-rev"},
            {"quant_method": "utq", "local_files_only": False},
        ):
            with self.assertRaises(ValueError, msg=f"from_dict failed to reject {bad_payload}"):
                cfg_cls.from_dict(bad_payload)

        # Also reject untrusted path keys passed via from_dict kwargs
        with self.assertRaises(ValueError):
            cfg_cls.from_dict({"quant_method": "utq"}, runtime_lib="/tmp/evil.so")

        # Direct Python construction accepts trusted caller options and NEVER leaks them into to_dict()!
        caller_cfg = cfg_cls(
            runtime_lib="/trusted/libutq.so",
            model_dir="/trusted/ckpt",
            revision="rev-42",
            cache_dir="/trusted/cache",
            token="hf_secret",
            local_files_only=True,
        )
        safe_dict = caller_cfg.to_dict()
        for k in ("runtime_lib", "model_dir", "cache_dir", "token", "revision", "local_files_only"):
            self.assertNotIn(k, safe_dict)
        load_attrs = caller_cfg.get_loading_attributes()
        self.assertEqual(load_attrs["runtime_lib"], "/trusted/libutq.so")
        self.assertEqual(load_attrs["revision"], "rev-42")
        self.assertEqual(load_attrs["cache_dir"], "/trusted/cache")
        self.assertEqual(load_attrs["token"], "hf_secret")
        self.assertTrue(load_attrs["local_files_only"])

        # Regression: Materialized / dequantize modes MUST fail closed with guidance to `utq.hf.load(...)`!
        for bad_kw in ({"materialize": True}, {"materialize_embedding": True}, {"dequantize": True}):
            with self.assertRaises(NotImplementedError) as ctx_m:
                cfg_cls(**bad_kw)
            self.assertIn("utq.hf.load", str(ctx_m.exception))

        # Regression: Overlay packaging_mode MUST fail closed directing to `utq finalize --base-dir`!
        with self.assertRaises(ValueError) as ctx_ov:
            cfg_cls(packaging_mode="overlay")
        self.assertIn("--base-dir", str(ctx_ov.exception))

        # Fail closed on bad quant_method, format, min_reader_version, packaging_mode, required_features
        with self.assertRaises(ValueError):
            cfg_cls(quant_method="awq")
        with self.assertRaises(ValueError):
            cfg_cls(format="utq.v2")
        for bad_ver in (0, 2, 99, True):
            with self.assertRaises(ValueError):
                cfg_cls(min_reader_version=bad_ver)
        with self.assertRaises(ValueError):
            cfg_cls(packaging_mode="partial")
        with self.assertRaises(ValueError):
            cfg_cls(required_features=["lsb_ring", "future_unknown_feat"])

        # pre_quantized=False MUST fail closed (`requires_calibration=True`)
        with self.assertRaises(ValueError):
            hfq.UTQHfQuantizer(cfg, pre_quantized=False)

    def test_validate_utq_checkpoint_dir_complete_and_fail_closed_overlay(self) -> None:
        from utq.hf import validate_utq_checkpoint_dir

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            complete_dir, _ = _build_synthetic_utq_checkpoint(root / "c_case", overlay=False)
            ver, utq_cfg = validate_utq_checkpoint_dir(complete_dir)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["packaging_mode"], "complete")
            self.assertEqual(utq_cfg["min_reader_version"], 1)

            # Tampering min_reader_version -> fail closed!
            cfg_p = complete_dir / "utq_config.json"
            orig_txt = cfg_p.read_text(encoding="utf-8")
            bad = json.loads(orig_txt)
            bad["min_reader_version"] = 2
            cfg_p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_utq_checkpoint_dir(complete_dir)
            cfg_p.write_text(orig_txt, encoding="utf-8")

            # Overlay checkpoint -> MUST fail closed cleanly!
            ov_dir, _ = _build_synthetic_utq_checkpoint(root / "o_case", overlay=True)
            with self.assertRaises(ValueError) as ctx_ov:
                validate_utq_checkpoint_dir(ov_dir)
            self.assertIn("--base-dir", str(ctx_ov.exception))

    def test_hub_resolution_forwards_revision_cache_dir_token_and_offline(self) -> None:
        import utq.hf as hfq

        with tempfile.TemporaryDirectory() as td:
            snap_dir = pathlib.Path(td) / "hub_snap"
            snap_dir.mkdir()
            (snap_dir / "utq_config.json").write_text("{}\n", encoding="utf-8")
            calls: list[dict[str, Any]] = []

            fake_hub = types.ModuleType("huggingface_hub")

            def _fake_snapshot(**kw: Any) -> str:
                calls.append(dict(kw))
                return str(snap_dir)

            fake_hub.snapshot_download = _fake_snapshot  # type: ignore[attr-defined]
            qcfg = hfq.UTQQuantizationConfig(
                revision="sha-deadbeef",
                cache_dir="/tmp/hf-cache-test",
                token="hf_tok",
                local_files_only=True,
            )
            fake_model = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path="org/model-utq"))
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                got = hfq._resolve_checkpoint_dir_for_model(qcfg, fake_model)
            self.assertEqual(got, snap_dir)
            self.assertEqual(
                calls,
                [
                    {
                        "repo_id": "org/model-utq",
                        "revision": "sha-deadbeef",
                        "local_files_only": True,
                        "cache_dir": "/tmp/hf-cache-test",
                        "token": "hf_tok",
                    }
                ],
            )

            # When `checkpoint_files` points to a local HF snapshot directory lacking `utq_config.json`,
            # MUST fail closed without falling back to `snapshot_download` on `main`!
            snap_no_cfg = pathlib.Path(td) / "hub" / "snapshots" / "abc123"
            snap_no_cfg.mkdir(parents=True)
            shard_f = snap_no_cfg / "model-utq-L000.safetensors"
            shard_f.write_bytes(b"")
            calls.clear()
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                with self.assertRaises(FileNotFoundError) as ctx_snap:
                    hfq._resolve_checkpoint_dir_for_model(
                        hfq.UTQQuantizationConfig(),
                        fake_model,
                        checkpoint_files=[str(shard_f)],
                    )
            self.assertIn("utq_config.json", str(ctx_snap.exception))
            self.assertEqual(calls, [], "Must not silently call snapshot_download when checkpoint_files is set")

    def test_attention_output_projection(self) -> None:
        import utq.hf as hfq

        tf5_mods, _, _ = _make_mock_transformers(version="5.25.1")
        torch, hf = _make_mock_torch_and_utq_hf()
        nn = torch.nn
        patched = {**tf5_mods, "torch": torch, "torch.nn": nn, "utq.hf": hf}
        with mock.patch.dict(sys.modules, patched), tempfile.TemporaryDirectory() as td:
            cfg_cls, quant_cls = hfq.register()
            root, _ = _build_synthetic_utq_checkpoint(
                pathlib.Path(td), with_embed=False, with_bias=False, dense_prefix="model.layers.0.self_attn.out_proj",
            )
            special = nn.modules.linear.NonDynamicallyQuantizableLinear
            for parent, projection in ((nn.MultiheadAttention, special), (nn.MultiheadAttention, nn.Linear),
                                       (nn.Module, special), (nn.Module, nn.Linear)):
                with self.subTest(parent=parent, projection=projection):
                    model = nn.Module()
                    model.config = types.SimpleNamespace(_name_or_path=str(root), dtype="bfloat16")
                    model.model = nn.Module()
                    model.model.layers = nn.Module()
                    layer = nn.Module()
                    setattr(model.model.layers, "0", layer)
                    layer.self_attn = parent()
                    original = layer.self_attn.out_proj = projection(128, 64)
                    quantizer = quant_cls(cfg_cls(), pre_quantized=True)
                    if parent is nn.Module and projection is nn.Linear:
                        quantizer.preprocess_model(model, device_map={"": "cuda:0"})
                        self.assertIsInstance(layer.self_attn.out_proj, hf.UTQLinear)
                    else:
                        with self.assertRaisesRegex(ValueError, "MultiheadAttention.*out_proj.weight"):
                            quantizer.preprocess_model(model, device_map={"": "cuda:0"})
                        self.assertIs(layer.self_attn.out_proj, original)
                        self.assertEqual(quantizer._cuda_runtime.loaded_dense, [])
            hfq.unregister()

    def test_mocked_transformers_v5_native_cuda_flow_device_guards_and_class_tied_keys_intact(self) -> None:
        import utq.hf as hfq

        tf5_mods, auto_q_cfg_map, auto_q_map = _make_mock_transformers(version="5.25.1")
        fake_torch, fake_utq_hf = _make_mock_torch_and_utq_hf(cuda_available=True)
        patched = {**tf5_mods, "torch": fake_torch, "torch.nn": fake_torch.nn, "utq.hf": fake_utq_hf}

        with mock.patch.dict(sys.modules, patched), tempfile.TemporaryDirectory() as td:
            # 1. Idempotent registration via both `register()` and `register()`
            c1, q1 = hfq.register()
            c2, q2 = hfq.register()
            self.assertIs(c1, c2)
            self.assertIs(q1, q2)
            self.assertIs(auto_q_cfg_map["utq"], c1)
            self.assertIs(auto_q_map["utq"], q1)
            self.assertIn(c1, tf5_mods["transformers.quantizers.auto"].LOADING_ATTRIBUTES_CONFIG_TYPES)

            # 2. Device map guards: reject CPU, MPS, `"auto"`, `"balanced"`, and multi-GPU dicts!
            q_guard = auto_q_map["utq"](auto_q_cfg_map["utq"](), pre_quantized=True)
            for bad_dm in (
                "cpu",
                "mps",
                "auto",
                "balanced",
                "balanced_low_0",
                "sequential",
                {"": "cpu"},
                {"": "mps"},
                {"model.layers.0": "cuda:0", "model.layers.1": "cuda:1"},
            ):
                with self.assertRaises(NotImplementedError, msg=f"Failed to reject device_map={bad_dm!r}"):
                    q_guard.update_device_map(bad_dm)
                with self.assertRaises(NotImplementedError, msg=f"validate_environment failed to reject {bad_dm!r}"):
                    q_guard.validate_environment(device_map=bad_dm)

            # Single CUDA device (None -> cuda:0, or explicit single GPU) succeeds!
            self.assertEqual(q_guard.update_device_map(None), {"": "cuda:0"})
            self.assertEqual(q_guard.update_device_map({"": "cuda:0"}), {"": "cuda:0"})
            self.assertEqual(q_guard.update_dtype(None), "bfloat16")

            # 3. Synthetic `from_pretrained` flow on a class with CLASS-LEVEL `_tied_weights_keys`
            utq_dir, _ = _build_synthetic_utq_checkpoint(
                pathlib.Path(td) / "dense_tied",
                overlay=False,
                with_moe=False,
                with_embed=True,
                tied_embed=True,
                with_bias=True,
            )
            stamped = json.loads((utq_dir / "config.json").read_text(encoding="utf-8"))["quantization_config"]
            qcfg = auto_q_cfg_map["utq"].from_dict(stamped)
            quantizer = auto_q_map["utq"](qcfg, pre_quantized=True)
            quantizer.validate_environment(device_map={"": "cuda:0"})

            self.assertEqual(_MockTiedModel._tied_weights_keys, {"lm_head.weight": "model.embed_tokens.weight"})
            model = _MockTiedModel()
            model.config = types.SimpleNamespace(
                _name_or_path=str(utq_dir),
                tie_word_embeddings=True,
                dtype="bfloat16",
            )
            model.all_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
            model.model = _MockModule()
            model.model.embed_tokens = _MockEmbedding(64, 128)
            layer0 = _MockModule()
            layer0.self_attn = _MockModule()
            layer0.self_attn.q_proj = _MockLinear(128, 64, bias=True)
            model.model.layers = types.SimpleNamespace()
            setattr(model.model.layers, "0", layer0)
            model.model.layers._modules = {"0": layer0}  # type: ignore[attr-defined]
            model.model.layers.named_parameters = lambda: [(f"0.{k}", v) for k, v in layer0.named_parameters()]  # type: ignore[attr-defined]
            model.model.layers.named_buffers = lambda: [(f"0.{k}", v) for k, v in layer0.named_buffers()]  # type: ignore[attr-defined]
            model.model._modules["layers"] = model.model.layers
            model.model.norm = _MockNorm(128)
            model.lm_head = _MockLinear(128, 64, bias=False)

            invalid = copy.deepcopy(model)
            target = getattr(invalid.model.layers, "0").self_attn
            target.q_proj = _MockEmbedding(64, 128)
            with self.assertRaisesRegex(ValueError, "dense.*nn.Embedding"):
                auto_q_map["utq"](qcfg, pre_quantized=True).preprocess_model(invalid, device_map={"": "cuda:0"})
            self.assertIsInstance(target.q_proj, _MockEmbedding)

            quantizer.preprocess_model(model, device_map={"": "cuda:0"})
            self.assertIsInstance(layer0.self_attn.q_proj, fake_utq_hf.UTQLinear)
            self.assertIsNone(layer0.self_attn.q_proj.weight)
            self.assertIsNotNone(layer0.self_attn.q_proj.bias)
            self.assertIsInstance(model.model.embed_tokens, fake_utq_hf.UTQEmbedding)
            self.assertIsInstance(model.lm_head, fake_utq_hf.UTQLinear)
            self.assertEqual(model.lm_head._proj_handle, model.model.embed_tokens._proj_handle)

            # Regression check: instance tied maps pruned, CLASS-LEVEL `_tied_weights_keys` UNTOUCHED!
            self.assertEqual(model.all_tied_weights_keys, {})
            self.assertEqual(model._tied_weights_keys, {})
            self.assertEqual(
                _MockTiedModel._tied_weights_keys,
                {"lm_head.weight": "model.embed_tokens.weight"},
            )
            # Subsequent non-UTQ model instance still sees intact class-level `_tied_weights_keys`!
            self.assertEqual(
                _MockTiedModel()._tied_weights_keys,
                {"lm_head.weight": "model.embed_tokens.weight"},
            )

            # Uninitialized meta passthrough MUST fail closed in postprocess_model!
            with self.assertRaises(RuntimeError):
                quantizer.postprocess_model(model)

            # Load passthrough norm + bias onto cuda:0 -> postprocess succeeds!
            model.model.norm.weight = _MockParam(_MockTensor((128,), dtype="bfloat16", device="cuda:0"))
            layer0.self_attn.q_proj.bias = _MockParam(_MockTensor((64,), dtype="bfloat16", device="cuda:0"))
            quantizer.postprocess_model(model)
            self.assertIsNotNone(model._utq_cuda_runtime)
            self.assertEqual(model._utq_packaging_mode, "complete")

            # _dequantize() fails closed directing to utq.hf.load
            with self.assertRaises(NotImplementedError):
                quantizer._dequantize(model)

            # 4. MoE checkpoint derives `act_mode` & params from model.config (not hardcoded 0!)
            moe_dir, _ = _build_synthetic_utq_checkpoint(
                pathlib.Path(td) / "moe_case", overlay=False, with_moe=True, with_embed=False
            )
            moe_model = _MockModule()
            moe_model.config = types.SimpleNamespace(
                _name_or_path=str(moe_dir),
                model_type="kimi_k3",
                hidden_act="situ_glu",
                situ_beta=7.0,
                situ_linear_beta=0.1,
                dtype="bfloat16",
            )
            moe_model.model = _MockModule()
            m_layer0 = _MockModule()
            m_layer0.mlp = _MockModule()
            m_layer0.mlp.experts = _MockExperts(2, 128, 32)
            moe_model.model.layers = types.SimpleNamespace()
            setattr(moe_model.model.layers, "0", m_layer0)
            moe_model.model.layers._modules = {"0": m_layer0}  # type: ignore[attr-defined]
            moe_model.model.layers.named_parameters = lambda: [(f"0.{k}", v) for k, v in m_layer0.named_parameters()]  # type: ignore[attr-defined]
            moe_model.model.layers.named_buffers = lambda: [(f"0.{k}", v) for k, v in m_layer0.named_buffers()]  # type: ignore[attr-defined]
            moe_model.model._modules["layers"] = moe_model.model.layers

            moe_q = auto_q_map["utq"](auto_q_cfg_map["utq"](), pre_quantized=True)
            moe_q.preprocess_model(moe_model, device_map={"": "cuda:0"})
            self.assertIsInstance(m_layer0.mlp.experts, fake_utq_hf.UTQMoE)
            self.assertEqual(moe_model._utq_cuda_runtime.loaded_moe, [(0, 3, 7.0, 0.1)])

            # Also check clamped SwiGLU (act_mode=1), GPT-OSS (act_mode=2), and standard SwiGLU (act_mode=0)
            ds_m = types.SimpleNamespace(
                config=types.SimpleNamespace(model_type="deepseek_v4_moe", hidden_act="silu", swiglu_limit=7.0)
            )
            self.assertEqual(hfq._derive_moe_activation_params(qcfg, ds_m, {}, {}), (1, 7.0, 0.0))
            clamped_m = types.SimpleNamespace(
                config=types.SimpleNamespace(model_type="custom_moe", hidden_act="silu", swiglu_limit=6.0)
            )
            self.assertEqual(hfq._derive_moe_activation_params(qcfg, clamped_m, {}, {}), (1, 6.0, 0.0))
            oss_m = types.SimpleNamespace(config=types.SimpleNamespace(model_type="gpt_oss", swiglu_limit=7.0))
            self.assertEqual(hfq._derive_moe_activation_params(qcfg, oss_m, {}, {}), (2, 7.0, 0.0))
            oai_m = types.SimpleNamespace(config=types.SimpleNamespace(model_type="custom_moe", hidden_act="swigluoai"))
            self.assertEqual(hfq._derive_moe_activation_params(qcfg, oai_m, {}, {}), (2, 7.0, 0.0))
            std_m = types.SimpleNamespace(config=types.SimpleNamespace(model_type="qwen3_moe", hidden_act="silu"))
            self.assertEqual(hfq._derive_moe_activation_params(qcfg, std_m, {}, {}), (0, 0.0, 0.0))

            # 5. Missing CUDA / failing CUDA runtime MUST fail closed (NO CPU/materialized fallback!)
            fake_torch_nocuda, fake_hf_fail = _make_mock_torch_and_utq_hf(cuda_available=False)
            with mock.patch.dict(sys.modules, {"torch": fake_torch_nocuda, "utq.hf": fake_hf_fail}):
                with self.assertRaises(NotImplementedError):
                    quantizer.validate_environment()
                with self.assertRaises(NotImplementedError):
                    quantizer.preprocess_model(model, device_map=None)

            _, fake_hf_rt_err = _make_mock_torch_and_utq_hf(cuda_available=True, cuda_rt_fails=True)
            with mock.patch.dict(sys.modules, {"utq.hf": fake_hf_rt_err}):
                with self.assertRaises(RuntimeError) as ctx_rt:
                    quantizer.preprocess_model(model, device_map={"": "cuda:0"})
                self.assertIn("utq.hf.load", str(ctx_rt.exception))

            self.assertTrue(hfq.unregister())
            self.assertNotIn("utq", auto_q_cfg_map)
            self.assertNotIn("utq", auto_q_map)


if __name__ == "__main__":
    unittest.main()
