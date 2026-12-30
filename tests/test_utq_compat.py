# SPDX-License-Identifier: Apache-2.0
"""Compatibility-hardening regression tests for vLLM plugin drifts, CUDA/Metal guards, and platform checks."""
from __future__ import annotations

import contextlib
import importlib.abc
import inspect
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any, Iterator
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _native  # noqa: E402
from utq.encode import metal as metal_enc  # noqa: E402
from utq._core import cuda_binders, cuda_ops, enc_common  # noqa: E402
from utq.hf.helpers import _resolve_single_cuda_device_from_map  # noqa: E402
from utq.pipeline.config import _resolve_quantize_backend, _validate_cuda_gpu_set  # noqa: E402


class _RaisingFinder(importlib.abc.MetaPathFinder):
    """Meta-path finder that raises a given exception when importing matching module prefixes."""

    def __init__(self, prefix: str, exc: BaseException) -> None:
        self._prefix = prefix
        self._exc = exc

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == self._prefix or fullname.startswith(self._prefix + "."):
            raise self._exc
        return None


@contextlib.contextmanager
def _stub_vllm_env(
    *,
    include_custom_map: bool = True,
    include_linear_base: bool = True,
    include_get_all_weights: bool = True,
    uninspectable_embed_init: bool = False,
    fused_moe_runtime_error: bool = False,
    quant_methods_list: Any = None,
    current_vllm_config: Any = None,
    get_all_weights_fn: Any = None,
) -> Iterator[dict[str, Any]]:
    """Install a self-contained stub `vllm.*` tree into `sys.modules` and restore plugin state on exit."""
    import utq.vllm as vp

    saved_registered, saved_classes_built = vp._REGISTERED, vp._CLASSES_BUILT
    cls_names = ("UTQConfig", "UTQLinearMethod", "UTQEmbeddingMethod", "UTQMoEMethod")
    saved_classes = {k: vp.__dict__[k] for k in cls_names if k in vp.__dict__}
    vp._REGISTERED = vp._CLASSES_BUILT = False
    for k in cls_names:
        vp.__dict__.pop(k, None)

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []  # type: ignore[attr-defined]
    vllm_cfg = types.ModuleType("vllm.config")
    state_box: dict[str, Any] = {"vcfg": current_vllm_config}
    vllm_cfg.get_current_vllm_config_or_none = lambda: state_box["vcfg"]  # type: ignore[attr-defined]
    me_pkg = types.ModuleType("vllm.model_executor")
    me_pkg.__path__ = []  # type: ignore[attr-defined]
    layers_pkg = types.ModuleType("vllm.model_executor.layers")
    layers_pkg.__path__ = []  # type: ignore[attr-defined]
    quant_pkg = types.ModuleType("vllm.model_executor.layers.quantization")
    quant_pkg.__path__ = []  # type: ignore[attr-defined]
    registered_map: dict[str, type] = {}
    q_methods = [] if quant_methods_list is None else quant_methods_list

    def _register_quantization_config(name: str) -> Any:
        def _dec(cls: type) -> type:
            registered_map[name] = cls
            return cls
        return _dec

    quant_pkg.register_quantization_config = _register_quantization_config  # type: ignore[attr-defined]
    quant_pkg.QUANTIZATION_METHODS = q_methods  # type: ignore[attr-defined]
    quant_pkg.get_quantization_config = lambda name: registered_map[name]  # type: ignore[attr-defined]
    if include_custom_map:
        quant_pkg._CUSTOMIZED_METHOD_TO_QUANT_CONFIG = registered_map  # type: ignore[attr-defined]

    base_cfg_mod = types.ModuleType("vllm.model_executor.layers.quantization.base_config")
    class _QuantizationConfig:
        def __init__(self) -> None:
            self.packed_modules_mapping: dict[str, Any] = {}
    class _QuantizeMethodBase:
        pass
    base_cfg_mod.QuantizationConfig = _QuantizationConfig  # type: ignore[attr-defined]
    base_cfg_mod.QuantizeMethodBase = _QuantizeMethodBase  # type: ignore[attr-defined]

    linear_mod = types.ModuleType("vllm.model_executor.layers.linear")
    class _LinearMethodBase(_QuantizeMethodBase):
        pass
    if include_linear_base:
        linear_mod.LinearMethodBase = _LinearMethodBase  # type: ignore[attr-defined]

    embed_mod = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    class _VocabParallelEmbedding:
        def __init__(
            self, num_embeddings: int, embedding_dim: int, *,
            quant_config: Any = None, quant_method: Any = None, prefix: str = "",
        ) -> None:
            self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
            self.quant_config, self.quant_method, self.prefix = quant_config, quant_method, prefix
    class _ParallelLMHead(_VocabParallelEmbedding):
        pass
    if uninspectable_embed_init:
        _VocabParallelEmbedding.__init__ = object.__init__  # type: ignore[method-assign]
    embed_mod.VocabParallelEmbedding = _VocabParallelEmbedding  # type: ignore[attr-defined]
    embed_mod.ParallelLMHead = _ParallelLMHead  # type: ignore[attr-defined]

    loader_pkg = types.ModuleType("vllm.model_executor.model_loader")
    loader_pkg.__path__ = []  # type: ignore[attr-defined]
    default_loader_mod = types.ModuleType("vllm.model_executor.model_loader.default_loader")
    class _DefaultModelLoader:
        pass
    orig_get_all = None
    if include_get_all_weights:
        orig_get_all = (
            get_all_weights_fn
            if get_all_weights_fn is not None
            else (lambda self, *args, **kwargs: iter([("w", (args, kwargs))]))
        )
        _DefaultModelLoader.get_all_weights = orig_get_all  # type: ignore[attr-defined]
    default_loader_mod.DefaultModelLoader = _DefaultModelLoader  # type: ignore[attr-defined]

    stub_mods: dict[str, Any] = {
        "vllm": vllm_pkg, "vllm.config": vllm_cfg, "vllm.model_executor": me_pkg,
        "vllm.model_executor.layers": layers_pkg, "vllm.model_executor.layers.quantization": quant_pkg,
        "vllm.model_executor.layers.quantization.base_config": base_cfg_mod,
        "vllm.model_executor.layers.linear": linear_mod,
        "vllm.model_executor.layers.vocab_parallel_embedding": embed_mod,
        "vllm.model_executor.model_loader": loader_pkg,
        "vllm.model_executor.model_loader.default_loader": default_loader_mod,
    }

    finder = (
        _RaisingFinder("vllm.model_executor.layers.fused_moe", RuntimeError("simulated fused_moe ABI error"))
        if fused_moe_runtime_error
        else None
    )

    saved_vllm_mods = {k: sys.modules.get(k) for k in list(sys.modules) if k == "vllm" or k.startswith("vllm.")}
    for k in list(saved_vllm_mods):
        sys.modules.pop(k, None)
    sys.modules.update(stub_mods)
    if finder is not None:
        sys.meta_path.insert(0, finder)
    try:
        yield {
            "registered_map": registered_map, "quant_methods": q_methods,
            "VocabParallelEmbedding": _VocabParallelEmbedding, "orig_embed_init": _VocabParallelEmbedding.__init__,
            "DefaultModelLoader": _DefaultModelLoader, "orig_get_all_weights": orig_get_all, "state_box": state_box,
        }
    finally:
        if finder is not None and finder in sys.meta_path:
            sys.meta_path.remove(finder)
        for k in list(sys.modules):
            if k == "vllm" or k.startswith("vllm."):
                sys.modules.pop(k, None)
        for k, v in saved_vllm_mods.items():
            if v is not None:
                sys.modules[k] = v
        vp._REGISTERED = saved_registered
        vp._CLASSES_BUILT = saved_classes_built
        for k in ("UTQConfig", "UTQLinearMethod", "UTQEmbeddingMethod", "UTQMoEMethod"):
            if k in saved_classes:
                vp.__dict__[k] = saved_classes[k]
            else:
                vp.__dict__.pop(k, None)


class TestVllmPluginCompatHardening(unittest.TestCase):
    def test_register_plugin_defers_global_hooks_until_utq_config_constructed(self) -> None:
        import utq.vllm as vp

        with _stub_vllm_env() as env:
            cfg_cls = vp.register_plugin()
            self.assertIsNotNone(cfg_cls)
            assert cfg_cls is not None
            self.assertIs(env["registered_map"].get("utq"), cfg_cls)
            self.assertIn("utq", env["quant_methods"])
            # Zero global monkey-patches at plugin discovery time!
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])
            self.assertIs(env["DefaultModelLoader"].get_all_weights, env["orig_get_all_weights"])

            # Constructing UTQConfig activates the deferred runtime hooks.
            _ = cfg_cls()
            self.assertIsNot(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])
            self.assertTrue(getattr(env["VocabParallelEmbedding"].__init__, "_utq_embed_hooked", False))
            self.assertIsNot(env["DefaultModelLoader"].get_all_weights, env["orig_get_all_weights"])
            self.assertTrue(getattr(env["DefaultModelLoader"].get_all_weights, "_utq_overlay_hooked", False))

    def test_non_utq_get_all_weights_returns_exact_iterator_object_and_eager_errors(self) -> None:
        import utq.vllm as vp

        sentinel_iter = iter([("layer.weight", 42)])
        raise_flag = {"boom": False}

        def _fake_get_all(loader_self: Any, model: Any, *args: Any, **kwargs: Any) -> Any:
            del loader_self, model, args, kwargs
            if raise_flag["boom"]:
                raise ValueError("eager-loader-error")
            return sentinel_iter

        with _stub_vllm_env(get_all_weights_fn=_fake_get_all) as env:
            cfg_cls = vp.register_plugin()
            assert cfg_cls is not None
            _ = cfg_cls()  # Install deferred hooks

            # Non-UTQ config active: wrapper MUST return the exact original iterator object (`is`)
            env["state_box"]["vcfg"] = types.SimpleNamespace(quant_config=object())
            loader = env["DefaultModelLoader"]()
            got = loader.get_all_weights("dummy-model")
            self.assertIs(got, sentinel_iter)

            # Eager exception inside orig_get_all_weights MUST raise immediately on call (not deferred generator)
            raise_flag["boom"] = True
            with self.assertRaisesRegex(ValueError, "eager-loader-error"):
                loader.get_all_weights("dummy-model")

    def test_drift_a_missing_private_customized_map_succeeds_via_public_decorator(self) -> None:
        import utq.vllm as vp

        with _stub_vllm_env(include_custom_map=False) as env:
            cfg_cls = vp.register_plugin()
            self.assertIsNotNone(cfg_cls)
            assert cfg_cls is not None
            self.assertIs(env["registered_map"].get("utq"), cfg_cls)
            self.assertIn("utq", env["quant_methods"])
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])
            self.assertIs(env["DefaultModelLoader"].get_all_weights, env["orig_get_all_weights"])
            # Repeat call is idempotent without private dict
            self.assertIs(vp.register_plugin(), cfg_cls)

    def test_drift_b_moved_linear_method_base_non_fatal_zero_mutations(self) -> None:
        import utq.vllm as vp

        with _stub_vllm_env(include_linear_base=False) as env:
            with self.assertLogs("utq.vllm.hooks", level="WARNING") as cm:
                res = vp.register_plugin()
            self.assertIsNone(res)
            self.assertTrue(any("LinearMethodBase" in ln for ln in cm.output))
            self.assertEqual(env["registered_map"], {})
            self.assertEqual(env["quant_methods"], [])
            self.assertFalse(vp._REGISTERED)
            self.assertFalse(vp._CLASSES_BUILT)
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])
            self.assertIs(env["DefaultModelLoader"].get_all_weights, env["orig_get_all_weights"])
            # Strict register() surfaces ImportError cleanly
            with self.assertRaises(ImportError):
                vp.register()

    def test_drift_c_missing_default_model_loader_get_all_weights(self) -> None:
        import utq.vllm as vp

        with _stub_vllm_env(include_get_all_weights=False) as env:
            cfg_cls = vp.register_plugin()
            self.assertIsNotNone(cfg_cls)
            assert cfg_cls is not None
            self.assertFalse(hasattr(env["DefaultModelLoader"], "get_all_weights"))

            with self.assertLogs("utq.vllm.hooks", level="WARNING") as cm:
                _ = cfg_cls()
            self.assertTrue(any("get_all_weights" in ln for ln in cm.output))
            self.assertFalse(hasattr(env["DefaultModelLoader"], "get_all_weights"))

    def test_drift_d_uninspectable_vocab_parallel_embedding_init(self) -> None:
        import utq.vllm as vp

        with _stub_vllm_env(uninspectable_embed_init=True) as env:
            cfg_cls = vp.register_plugin()
            self.assertIsNotNone(cfg_cls)
            assert cfg_cls is not None
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])

            with (
                mock.patch.object(inspect, "signature", side_effect=ValueError("uninspectable builtin")),
                self.assertLogs("utq.vllm.hooks", level="WARNING") as cm,
            ):
                _ = cfg_cls()
            self.assertTrue(any("VocabParallelEmbedding" in ln for ln in cm.output))
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])

    def test_drift_e_runtime_error_from_fused_moe_import_zero_mutations(self) -> None:
        import utq.vllm as vp

        with _stub_vllm_env(fused_moe_runtime_error=True) as env:
            with self.assertLogs("utq.vllm.hooks", level="WARNING") as cm:
                res = vp.register_plugin()
            self.assertIsNone(res)
            self.assertTrue(any("fused_moe ABI error" in ln for ln in cm.output))
            self.assertEqual(env["registered_map"], {})
            self.assertEqual(env["quant_methods"], [])
            self.assertFalse(vp._REGISTERED)
            self.assertFalse(vp._CLASSES_BUILT)
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])
            self.assertIs(env["DefaultModelLoader"].get_all_weights, env["orig_get_all_weights"])

    def test_transactional_rollback_when_quant_methods_append_fails(self) -> None:
        import utq.vllm as vp

        class _ExplodingList(list):
            def append(self, _item: Any) -> None:
                raise RuntimeError("immutable methods list")

        with _stub_vllm_env(quant_methods_list=_ExplodingList()) as env:
            with self.assertLogs("utq.vllm.hooks", level="WARNING"):
                res = vp.register_plugin()
            self.assertIsNone(res)
            self.assertNotIn("utq", env["registered_map"])
            self.assertEqual(list(env["quant_methods"]), [])
            self.assertFalse(vp._REGISTERED)
            self.assertFalse(vp._CLASSES_BUILT)

        # Decorator that mutates QUANTIZATION_METHODS & _CUSTOMIZED_METHOD_TO_QUANT_CONFIG before raising rolls back
        with _stub_vllm_env(quant_methods_list=["fp8"]) as env:
            qmod = sys.modules["vllm.model_executor.layers.quantization"]

            def _mutating_then_failing(name: str) -> Any:
                def _dec(cls: type) -> type:
                    env["registered_map"][name] = cls
                    env["quant_methods"].append(name)
                    raise RuntimeError("post-mutation decorator failure")
                return _dec

            qmod.register_quantization_config = _mutating_then_failing  # type: ignore[attr-defined]
            with self.assertRaisesRegex(RuntimeError, "post-mutation"):
                vp.register()
            self.assertNotIn("utq", env["registered_map"])
            self.assertEqual(env["quant_methods"], ["fp8"])
            self.assertFalse(vp._REGISTERED)

        # Failure installing second runtime hook rolls back VocabParallelEmbedding.__init__ so zero hooks leak
        with _stub_vllm_env() as env:
            class _FrozenMeta(type):
                def __setattr__(cls, attr: str, val: Any) -> None:
                    if attr == "get_all_weights":
                        raise TypeError("frozen DefaultModelLoader")
                    super().__setattr__(attr, val)

            class _FrozenLoader(metaclass=_FrozenMeta):
                def get_all_weights(self, *_a: Any, **_kw: Any) -> Any:
                    return iter([])

            loader_mod = sys.modules["vllm.model_executor.model_loader.default_loader"]
            loader_mod.DefaultModelLoader = _FrozenLoader  # type: ignore[attr-defined]
            cfg_cls = vp.register()
            with self.assertRaisesRegex(TypeError, "frozen DefaultModelLoader"):
                vp.hooks._ensure_utq_runtime_hooks(cfg_cls)
            _ = cfg_cls()
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])
            self.assertFalse(getattr(env["VocabParallelEmbedding"].__init__, "_utq_embed_hooked", False))
            self.assertFalse(getattr(_FrozenLoader.get_all_weights, "_utq_overlay_hooked", False))

    def test_failed_register_preserves_prebuilt_classes_and_mutating_hook_setter_rolls_back(self) -> None:
        import utq.vllm as vp

        # 1. Prebuilt fallback classes keep exact identity & pickling when subsequent vLLM register() fails
        with _stub_vllm_env(quant_methods_list=["fp8"]) as env:
            with mock.patch.dict(sys.modules, {"vllm": None, "vllm.model_executor.layers.linear": None}):
                old_classes = {n: getattr(vp, n) for n in vp.hooks._PLUGIN_CLASS_NAMES}
            self.assertTrue(vp._CLASSES_BUILT)
            pickle.dumps(old_classes["UTQConfig"])
            qmod = sys.modules["vllm.model_executor.layers.quantization"]

            def _mutate_and_fail(name: str) -> Any:
                def _dec(cls: type) -> type:
                    env["registered_map"][name] = cls
                    env["quant_methods"].append(name)
                    raise RuntimeError("injected-reg-fail")
                return _dec

            qmod.register_quantization_config = _mutate_and_fail  # type: ignore[attr-defined]
            with self.assertRaisesRegex(RuntimeError, "injected-reg-fail"):
                vp.register()
            for n, orig_cls in old_classes.items():
                self.assertIs(vp.__dict__.get(n), orig_cls, f"class binding {n} changed on failed register")
            self.assertTrue(vp._CLASSES_BUILT)
            self.assertFalse(vp._REGISTERED)
            self.assertEqual(pickle.loads(pickle.dumps(old_classes["UTQConfig"])), old_classes["UTQConfig"])

        # 2. Second-hook setter that mutates DefaultModelLoader.get_all_weights BEFORE raising rolls back BOTH hooks
        with _stub_vllm_env() as env:
            class _MutatingThenRaisingMeta(type):
                def __setattr__(cls, attr: str, val: Any) -> None:
                    if attr == "get_all_weights" and getattr(val, "_utq_overlay_hooked", False):
                        super().__setattr__(attr, val)
                        raise RuntimeError("mutated-then-raised")
                    super().__setattr__(attr, val)

            class _MutatingLoader(metaclass=_MutatingThenRaisingMeta):
                def get_all_weights(self, *_a: Any, **_kw: Any) -> Any:
                    return iter([])

            orig_loader_fn = _MutatingLoader.get_all_weights
            loader_mod = sys.modules["vllm.model_executor.model_loader.default_loader"]
            loader_mod.DefaultModelLoader = _MutatingLoader  # type: ignore[attr-defined]
            cfg_cls = vp.register()
            with self.assertRaisesRegex(RuntimeError, "mutated-then-raised"):
                vp.hooks._ensure_utq_runtime_hooks(cfg_cls)
            self.assertIs(env["VocabParallelEmbedding"].__init__, env["orig_embed_init"])
            self.assertIs(_MutatingLoader.get_all_weights, orig_loader_fn)

    def test_override_quantization_method_varargs_and_posix_overlay_paths(self) -> None:
        with _stub_vllm_env():
            import utq.vllm as vp

            cfg_cls = vp.register_plugin()
            assert cfg_cls is not None
            self.assertIsNone(cfg_cls.override_quantization_method())
            self.assertIsNone(cfg_cls.override_quantization_method({"quant_method": "fp8"}, None))
            self.assertIsNone(cfg_cls.override_quantization_method({"quant_method": "awq"}, "awq", None, "extra", kw=1))
            self.assertEqual(cfg_cls.override_quantization_method({"quant_method": "fp8"}, "utq"), "utq")
            self.assertEqual(
                cfg_cls.override_quantization_method({"quant_method": "fp8"}, user_quant="UTQ", future_arg=True),
                "utq",
            )
        cfg_src = (UTQ_PY / "utq" / "vllm" / "config.py").read_text(encoding="utf-8")
        self.assertIn(".relative_to(base_dir_exp).as_posix()", cfg_src)


class TestNativeLocatorAndCudaCompat(unittest.TestCase):
    def test_utq_root_rejects_arbitrary_ancestor_dir_on_target_install(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Simulate `pip install --target <root>/target`: pkg is <root>/target/utq, parents[1] is <root>
            fake_pkg = root / "target" / "utq"
            fake_pkg.mkdir(parents=True)
            rogue_so = root / "kernels" / "cuda" / "libutq_cuda_runtime.so"
            rogue_so.parent.mkdir(parents=True)
            rogue_so.write_bytes(b"\x7fELF")

            with (
                mock.patch.object(_native, "_pkg_dir", return_value=fake_pkg),
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_SRC_DIR": ""}, clear=False),
            ):
                self.assertIsNone(_native._utq_root())
                with self.assertRaises(FileNotFoundError):
                    _native.resolve_cuda_runtime(auto_build=False)

    def test_bundled_cuda_sms_skip_uncovered_and_reject_below_sm80(self) -> None:
        self.assertEqual(_native._BUNDLED_CUDA_SMS, frozenset({80, 86, 89, 90, 100, 103, 120, 121}))
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            wheel_dir = root / "wheel_libs"
            wheel_dir.mkdir()
            (wheel_dir / "libutq_cuda_runtime.so").write_bytes(b"\x7fELF")
            cache_dir = root / "cache"

            # 1. Explicit < sm_80 fails immediately with supported-SM message
            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CUDA_ARCH": "sm_75"}, clear=False),
            ):
                with self.assertRaisesRegex(RuntimeError, r">= 8\.0"):
                    _native.resolve_cuda_runtime(auto_build=False)

            # 2. Loaded torch reporting sm_75 fails immediately
            fake_torch_75 = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d: (7, 5))
            )
            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CUDA_ARCH": ""}, clear=False),
                mock.patch.dict(sys.modules, {"torch": fake_torch_75}),
            ):
                with self.assertRaisesRegex(RuntimeError, r">= 8\.0"):
                    _native.resolve_cuda_runtime(auto_build=False)

            # 3. Uncovered arch (sm_130) with auto_build=False skips bundled wheel and gives actionable error
            sm130_env = {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CUDA_ARCH": "sm_130", "UTQ_CACHE_DIR": str(cache_dir)}
            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.dict(os.environ, sm130_env, clear=False),
            ):
                with self.assertRaisesRegex(FileNotFoundError, r"UTQ_CUDA_RUNTIME_LIB"):
                    _native.resolve_cuda_runtime(auto_build=False)

            # 4. Uncovered arch (sm_130) with auto_build=True skips bundled wheel and builds from source with timeout
            seen: list[tuple[list[str], Any]] = []

            def _fake_nvcc(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
                seen.append((list(cmd), kw.get("timeout")))
                pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF130")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.object(_native, "_libs_dir", return_value=wheel_dir),
                mock.patch.object(_native, "find_nvcc", return_value=("/fake/nvcc", [], [])),
                mock.patch.object(_native.subprocess, "run", side_effect=_fake_nvcc),
                mock.patch.dict(os.environ, sm130_env, clear=False),
            ):
                art = _native.resolve_cuda_runtime(auto_build=True)
                self.assertEqual(art.source, "built")
                self.assertIn("-arch=sm_130", seen[0][0])
                self.assertEqual(seen[0][1], 600)

    def test_detect_cuda_arch_torch_and_cuda_visible_devices(self) -> None:
        # 1. Loaded torch short-circuits nvidia-smi
        fake_torch_90 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d: (9, 0))
        )
        with (
            mock.patch.dict(os.environ, {"UTQ_CUDA_ARCH": ""}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch_90}),
            mock.patch.object(_native.subprocess, "run") as m_run,
        ):
            self.assertEqual(_native.detect_cuda_arch(0), "sm_90a")
            m_run.assert_not_called()

        # 2. Without torch: empty or -1 CUDA_VISIBLE_DEVICES fails cleanly
        fake_torch_off = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        for bad_cvd in ("", "   ", "-1", "NoDevFiles"):
            with (
                mock.patch.dict(os.environ, {"UTQ_CUDA_ARCH": "", "CUDA_VISIBLE_DEVICES": bad_cvd}, clear=False),
                mock.patch.dict(sys.modules, {"torch": fake_torch_off}),
            ):
                with self.assertRaises(RuntimeError):
                    _native.detect_cuda_arch(0)

        # 3. Logical device_id maps to physical GPU ID/UUID in nvidia-smi --id=...
        captured_ids: list[str] = []

        def _fake_smi(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            captured_ids.append(cmd[1])
            return subprocess.CompletedProcess(cmd, 0, stdout="8.9\n", stderr="")

        with (
            mock.patch.dict(os.environ, {"UTQ_CUDA_ARCH": "", "CUDA_VISIBLE_DEVICES": "2,GPU-abc-9"}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch_off}),
            mock.patch.object(_native.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(_native.subprocess, "run", side_effect=_fake_smi),
        ):
            self.assertEqual(_native.detect_cuda_arch(0), "sm_89")
            self.assertEqual(_native.detect_cuda_arch(1), "sm_89")
            self.assertEqual(captured_ids, ["--id=2", "--id=GPU-abc-9"])
            with self.assertRaises(RuntimeError):
                _native.detect_cuda_arch(2)

    def test_cuda_jit_cache_key_includes_machine_nvcc_and_win32_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            empty_wheel = root / "empty"
            empty_wheel.mkdir()
            cache_dir = root / "cache"

            def _fake_build(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.object(_native, "_libs_dir", return_value=empty_wheel),
                mock.patch.object(_native, "find_nvcc", return_value=("/fake/nvcc", [], [])),
                mock.patch.object(_native.subprocess, "run", side_effect=_fake_build),
                mock.patch.dict(os.environ, {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CACHE_DIR": str(cache_dir)}, clear=False),
            ):
                names = set()
                for mach, ver in (("x86_64", "12.9.86"), ("aarch64", "12.9.86"), ("x86_64", "13.0.1")):
                    with (
                        mock.patch.object(_native.platform, "machine", return_value=mach),
                        mock.patch.object(_native, "nvcc_version_tag", return_value=ver),
                    ):
                        names.add(_native.resolve_cuda_runtime(auto_build=True, arch="sm_89").path.name)
                self.assertEqual(len(names), 3)

            # Native Windows guard
            win_env = {"UTQ_CUDA_RUNTIME_LIB": "", "UTQ_CACHE_DIR": str(root / "win_cache")}
            with (
                mock.patch.object(_native, "_libs_dir", return_value=empty_wheel),
                mock.patch.object(_native.sys, "platform", "win32"),
                mock.patch.dict(os.environ, win_env, clear=False),
            ):
                with self.assertRaisesRegex(RuntimeError, "WSL2"):
                    _native.resolve_cuda_runtime(auto_build=True, arch="sm_89")


class TestEncoderPipelineAndHfCompatGuards(unittest.TestCase):
    def test_enc_common_drops_werror_sets_timeout_and_win32_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cache_dir = root / "cache"
            cmds: list[tuple[list[str], Any]] = []

            def _fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
                cmds.append((list(cmd), kw.get("timeout")))
                if "-o" in cmd:
                    pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(b"BIN")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                mock.patch.dict(os.environ, {"UTQ_CUDA_ENCODER_LIB": "", "UTQ_CACHE_DIR": str(cache_dir)}, clear=False),
                mock.patch.object(enc_common.subprocess, "run", side_effect=_fake_run),
            ):
                enc_common.ensure_libutq_enc(
                    arch="sm_89", pkg_dir=UTQ_PY / "utq", utq_root=UTQ_ROOT, nvcc_finder=lambda: ("/fake/nvcc", [], [])
                )
            self.assertEqual(len(cmds), 1)
            self.assertFalse(any("-Werror" in tok for tok in cmds[0][0]))
            self.assertEqual(cmds[0][1], 600)

            # Metal shader & dylib JIT flags also drop -Werror and pass timeout=600
            m_cmds: list[tuple[list[str], Any]] = []

            def _fake_metal_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
                m_cmds.append((list(cmd), kw.get("timeout")))
                if "-o" in cmd:
                    pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(b"MTLB")
                return subprocess.CompletedProcess(cmd, 0, stdout="Apple clang 17\n", stderr="")

            fake_pkg = root / "fake_pkg"
            fake_pkg.mkdir()
            m_env = {"UTQ_METAL_ENC_LIB": "", "UTQ_METAL_ENC_METALLIB": "", "UTQ_CACHE_DIR": str(root / "mcache")}
            with (
                mock.patch.dict(os.environ, m_env, clear=False),
                mock.patch.object(enc_common.subprocess, "run", side_effect=_fake_metal_run),
                mock.patch.object(enc_common, "_tool_ver_tag", return_value="deadbeef"),
            ):
                enc_common.ensure_libutq_metal_enc(
                    pkg_dir=fake_pkg,
                    utq_root=UTQ_ROOT,
                    apple_silicon_checker=lambda: True,
                    clangxx_finder=lambda: "/fake/clang++",
                    xcrun_checker=lambda: True,
                )
            self.assertEqual(len(m_cmds), 3)
            for cmd, timeout in m_cmds:
                self.assertFalse(any("-Werror" in tok for tok in cmd), f"-Werror leaked in JIT cmd: {cmd}")
                self.assertEqual(timeout, 600)

            # Native Windows guard in enc_common
            with (
                mock.patch.dict(os.environ, {"UTQ_CUDA_ENCODER_LIB": ""}, clear=False),
                mock.patch.object(enc_common.sys, "platform", "win32"),
            ):
                with self.assertRaisesRegex(RuntimeError, "WSL2"):
                    enc_common.ensure_libutq_enc(
                        arch="sm_89",
                        pkg_dir=UTQ_PY / "utq",
                        utq_root=UTQ_ROOT,
                        nvcc_finder=lambda: ("/fake/nvcc", [], []),
                    )

    def test_metal_encoder_availability_rejects_macos14_and_missing_clt(self) -> None:
        # macOS 14 Sonoma rejected even on darwin/arm64
        with (
            mock.patch.object(enc_common.sys, "platform", "darwin"),
            mock.patch.object(enc_common.platform, "machine", return_value="arm64"),
            mock.patch.object(_native.platform, "mac_ver", return_value=("14.6.1", ("", "", ""), "arm64")),
        ):
            self.assertFalse(enc_common.is_apple_silicon_macos())
            self.assertFalse(metal_enc.is_metal_encoder_available())

        # macOS 15+ arm64 without bundled dylib and without real Xcode CLT (stub /usr/bin/clang++) -> False
        with tempfile.TemporaryDirectory() as td:
            fake_pkg = pathlib.Path(td) / "utq"
            fake_pkg.mkdir()
            cp_missing = subprocess.CompletedProcess(["xcode-select", "-p"], 2, stdout="", stderr="not installed")
            with (
                mock.patch.object(enc_common.sys, "platform", "darwin"),
                mock.patch.object(enc_common.platform, "machine", return_value="arm64"),
                mock.patch.object(_native.platform, "mac_ver", return_value=("15.4", ("", "", ""), "arm64")),
                mock.patch.object(metal_enc, "_pkg_dir", return_value=fake_pkg),
                mock.patch.dict(os.environ, {"UTQ_METAL_ENC_LIB": ""}, clear=False),
                mock.patch.object(enc_common.shutil, "which", return_value="/usr/bin/xcode-select"),
                mock.patch.object(enc_common.subprocess, "run", return_value=cp_missing),
            ):
                self.assertTrue(enc_common.is_apple_silicon_macos())
                self.assertFalse(enc_common.has_xcode_clt())
                self.assertFalse(metal_enc.is_metal_encoder_available())

            clt_dir = pathlib.Path(td) / "CommandLineTools"
            clt_dir.mkdir()
            cp_ok = subprocess.CompletedProcess(["xcode-select", "-p"], 0, stdout=f"{clt_dir}\n", stderr="")
            with (
                mock.patch.object(enc_common.shutil, "which", return_value="/usr/bin/xcode-select"),
                mock.patch.object(enc_common.subprocess, "run", return_value=cp_ok),
            ):
                self.assertTrue(enc_common.has_xcode_clt())

    def test_pipeline_auto_backend_and_heterogeneous_gpu_guards(self) -> None:
        fake_cuda_off = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
        )
        with mock.patch("utq.pipeline.is_apple_silicon_macos", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "No supported GPU backend"):
                _resolve_quantize_backend("auto", None, fake_cuda_off)

        # Heterogeneous GPUs (sm_89 + sm_120) rejected cleanly before single-SM build
        fake_torch_het = types.SimpleNamespace(
            cuda=types.SimpleNamespace(get_device_capability=lambda idx: (8, 9) if idx == 0 else (12, 0))
        )
        with self.assertRaisesRegex(RuntimeError, "Heterogeneous CUDA GPUs"):
            _validate_cuda_gpu_set([0, 1], fake_torch_het)

        # Homogeneous >= sm_80 passes; below sm_80 rejected
        t89 = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_capability=lambda _: (8, 9)))
        t75 = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_capability=lambda _: (7, 5)))
        _validate_cuda_gpu_set([0, 1], t89)
        with self.assertRaisesRegex(RuntimeError, r">= 8\.0"):
            _validate_cuda_gpu_set([0], t75)

    def test_hf_and_hf_quantizer_reject_below_sm80(self) -> None:
        class _Dev:
            def __init__(self, typ: str, idx: int | None = None) -> None:
                self.type, self.index = typ, idx

        def _make_torch(cap: tuple[int, int]) -> types.SimpleNamespace:
            return types.SimpleNamespace(
                device=_Dev,
                cuda=types.SimpleNamespace(
                    is_available=lambda: True, current_device=lambda: 0, get_device_capability=lambda _: cap
                ),
            )

        fake_75, fake_80 = _make_torch((7, 5)), _make_torch((8, 0))
        with self.assertRaisesRegex(RuntimeError, r">= 8\.0"):
            cuda_binders.require_cuda_compute_capability(fake_75, 0, context="utq.hf.load")
        with self.assertRaisesRegex(RuntimeError, r">= 8\.0"):
            _resolve_single_cuda_device_from_map({"": "cuda:0"}, fake_75)
        self.assertEqual(cuda_binders.require_cuda_compute_capability(fake_80, 0), (8, 0))
        dev = _resolve_single_cuda_device_from_map({"": "cuda:0"}, fake_80)
        self.assertEqual((dev.type, dev.index), ("cuda", 0))

    def test_cuda_ops_prefers_public_register_fake_with_fallback(self) -> None:
        impls = {
            f"{name}{suf}": (lambda *_a, **_kw: None)
            for name in ("dense_forward_bf16", "dense_fused_forward_bf16", "embed_lookup_bf16", "moe_forward_bf16")
            for suf in ("", "_fake")
        }
        public_calls: list[str] = []
        private_calls: list[str] = []

        class _FakeLib:
            def __init__(self, ns: str, mode: str) -> None:
                self.ns, self.mode = ns, mode
            def define(self, _schema: str) -> None: ...
            def impl(self, _name: str, _fn: Any, _key: str) -> None: ...
            def _register_fake(self, name: str, _fn: Any) -> None:
                private_calls.append(name)

        fake_pub = types.ModuleType("torch")
        fake_pub.library = types.SimpleNamespace(  # type: ignore[attr-defined]
            Library=_FakeLib, register_fake=lambda qn, _fn, lib=None: public_calls.append(qn)
        )
        with mock.patch.dict(sys.modules, {"torch": fake_pub}):
            cuda_ops.register_utq_torch_ops("utq_pub_test", impls)
        self.assertEqual((len(public_calls), private_calls), (4, []))

        fake_priv = types.ModuleType("torch")
        fake_priv.library = types.SimpleNamespace(Library=_FakeLib)  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"torch": fake_priv}):
            cuda_ops.register_utq_torch_ops("utq_priv_test", impls)
        self.assertEqual(len(private_calls), 4)

    def test_native_visibility_sm100_ptx_and_packaging_markers(self) -> None:
        pyproj = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(
            "\"mlx-lm>=0.32.2; sys_platform == 'darwin' and platform_machine == 'arm64' and python_version >= '3.11'\"",
            pyproj,
        )
        self.assertIn('utq = "utq.vllm:register_plugin"', pyproj)

        hdr = (UTQ_ROOT / "kernels" / "cuda" / "utq_cuda_runtime.h").read_text(encoding="utf-8")
        self.assertIn('__attribute__((visibility("default")))', hdr)
        self.assertIn("UTQ_API UtqCudaCtx* utq_cuda_init", hdr)

        cu = (UTQ_ROOT / "kernels" / "cuda" / "utq_cuda_runtime.cu").read_text(encoding="utf-8")
        self.assertIn("prop.major < 8", cu)
        self.assertIn("cudaFuncGetAttributes", cu)

        mm = (UTQ_ROOT / "kernels" / "metal" / "utq_metal_runtime.mm").read_text(encoding="utf-8")
        self.assertIn("utq_metal32.metallib", mm)

        bsh = (UTQ_ROOT / "scripts" / "build_wheels.sh").read_text(encoding="utf-8")
        self.assertIn("-gencode=arch=compute_100,code=sm_100", bsh)
        self.assertIn("-gencode=arch=compute_80,code=compute_80", bsh)
        self.assertIn("-fvisibility=hidden", bsh)
        self.assertIn("strip --strip-unneeded", bsh)

        lsh = (UTQ_ROOT / "scripts" / "lint.sh").read_text(encoding="utf-8")
        self.assertIn("-gencode=arch=compute_100,code=sm_100", lsh)


if __name__ == "__main__":
    unittest.main()
