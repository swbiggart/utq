# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Hugging Face `transformers >= 5.0` `AutoHfQuantizer` plugin (`utq.hf`).

Runs cleanly under pure Python 3.9 stdlib (zero `torch`/`transformers` installed) AND runs live
`transformers 5.x` integration tests whenever `transformers >= 5.0` is installed.
"""
from __future__ import annotations

import array
import importlib.util
import json
import pathlib
import sys
import types
import unittest
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

try:
    HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
except Exception:
    HAS_TRANSFORMERS = False


def _build_synthetic_utq_checkpoint(
    root: pathlib.Path,
    *,
    overlay: bool = False,
    with_moe: bool = False,
    with_embed: bool = True,
    tied_embed: bool = False,
    with_bias: bool = True,
    dense_prefix: str = "model.layers.0.self_attn.q_proj",
) -> tuple[pathlib.Path, pathlib.Path]:
    from utq.pack import (
        UTQ_BIT_ORDER,
        UTQ_MUL_CONST,
        TensorWriteSpec,
        finalize_utq_dir,
        write_aligned_safetensors_streaming,
    )

    base_dir = root / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (base_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 128,
                "num_hidden_layers": 1,
                "vocab_size": 64,
                "tie_word_embeddings": tied_embed,
            }
        ),
        encoding="utf-8",
    )

    base_specs = [
        TensorWriteSpec(f"{dense_prefix}.weight", "BF16", [64, 128], b"\x00" * (64 * 128 * 2)),
        TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
    ]
    if with_bias:
        base_specs.append(TensorWriteSpec(f"{dense_prefix}.bias", "BF16", [64], b"\x00" * (64 * 2)))
    write_aligned_safetensors_streaming(base_dir / "model.safetensors", base_specs)

    utq_dir = root / ("utq_overlay" if overlay else "utq_complete")
    utq_dir.mkdir(parents=True, exist_ok=True)
    su_128 = array.array("I", [0x55AA55AA] * 4).tobytes()

    if with_moe:
        epfx = "model.layers.0.mlp.experts"
        tw_m = array.array("I", [0x11223344] * (2 * 1 * 16 * 20)).tobytes()
        sr_m = array.array("f", [0.1] * (2 * 32)).tobytes()
        write_aligned_safetensors_streaming(
            utq_dir / "model-utq-L000.safetensors",
            [
                TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", [2, 1, 16, 20], tw_m),
                TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", [2, 32], sr_m),
                TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", [4], su_128),
                TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", [2, 1, 16, 20], tw_m),
                TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", [2, 32], sr_m),
                TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", [2, 1, 16, 20], tw_m),
                TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", [2, 32], sr_m),
                TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", [4], su_128),
            ],
            metadata={
                "format": "utq.v1",
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "layer_idx": "0",
                "codebook_id": "0",
                "bpw_x2": "5",
                "signs_alias_json": json.dumps({f"{epfx}.up_proj": f"{epfx}.gate_proj.signs"}),
            },
        )
    else:
        tw = array.array("I", [0x11223344] * (2 * 16 * 36)).tobytes()
        sr = array.array("f", [0.1] * 64).tobytes()
        write_aligned_safetensors_streaming(
            utq_dir / "model-utq-L000.safetensors",
            [
                TensorWriteSpec(f"{dense_prefix}.trellis", "U32", [2, 16, 36], tw),
                TensorWriteSpec(f"{dense_prefix}.scales", "F32", [64], sr),
                TensorWriteSpec(f"{dense_prefix}.signs", "U32", [4], su_128),
            ],
            metadata={
                "format": "utq.v1",
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "layer_idx": "0",
                "codebook_id": "2",
                "bpw_x2": "9",
                "orig_shapes_json": json.dumps({dense_prefix: [64, 128]}),
            },
        )

    if with_embed and not with_moe:
        tw_e = array.array("I", [0x22334455] * (2 * 16 * 32)).tobytes()
        sr_e = array.array("f", [0.1] * 64).tobytes()
        emb_specs = [
            TensorWriteSpec("model.embed_tokens.trellis", "U32", [2, 16, 32], tw_e),
            TensorWriteSpec("model.embed_tokens.scales", "F32", [64], sr_e),
            TensorWriteSpec("model.embed_tokens.signs", "U32", [4], su_128),
        ]
        meta_e: dict[str, str] = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER,
            "codebook_id": "2",
            "bpw_x2": "8",
            "kind_map_json": json.dumps({"model.embed_tokens": "embedding"}),
            "orig_shapes_json": json.dumps({"model.embed_tokens": [64, 128]}),
        }
        if tied_embed:
            meta_e["tied_weights_json"] = json.dumps({"model.embed_tokens": True})
        else:
            tw_h = array.array("I", [0x33445566] * (2 * 16 * 32)).tobytes()
            emb_specs.extend(
                [
                    TensorWriteSpec("lm_head.trellis", "U32", [2, 16, 32], tw_h),
                    TensorWriteSpec("lm_head.scales", "F32", [64], sr_e),
                    TensorWriteSpec("lm_head.signs", "U32", [4], su_128),
                ]
            )
            meta_e["kind_map_json"] = json.dumps({"model.embed_tokens": "embedding", "lm_head": "dense"})
            meta_e["orig_shapes_json"] = json.dumps({"model.embed_tokens": [64, 128], "lm_head": [64, 128]})
        write_aligned_safetensors_streaming(utq_dir / "model-utq-embed.safetensors", emb_specs, metadata=meta_e)

    if overlay:
        finalize_utq_dir(utq_dir, model_dir=base_dir, base_revision="rev-test-001", require_license=False)
    else:
        finalize_utq_dir(utq_dir, complete_from=base_dir, require_license=True)

    return utq_dir, base_dir


class _MockDevice:
    def __init__(self, spec: Any = "cpu", index: int | None = None) -> None:
        if isinstance(spec, _MockDevice):
            self.type = spec.type
            self.index = spec.index
        elif isinstance(spec, str):
            if ":" in spec:
                t, idx = spec.split(":", 1)
                self.type = t
                self.index = int(idx)
            else:
                self.type = spec
                self.index = index
        else:
            self.type = "cpu"
            self.index = None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _MockDevice) and self.type == other.type and self.index == other.index


class _MockTensor:
    def __init__(self, shape: tuple[int, ...], *, dtype: str = "float32", device: Any = "cpu") -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device if isinstance(device, _MockDevice) else _MockDevice(device)
        self.data = self

    def to(self, *, device: Any = None, dtype: Any = None) -> "_MockTensor":
        return _MockTensor(
            self.shape,
            dtype=dtype if dtype is not None else self.dtype,
            device=device if device is not None else self.device,
        )

    def element_size(self) -> int:
        return 2 if self.dtype in ("bfloat16", "float16") else 4


class _MockModule:
    def __init__(self) -> None:
        self._modules: dict[str, Any] = {}
        self._parameters: dict[str, Any] = {}
        self._buffers: dict[str, Any] = {}

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("_modules", "_parameters", "_buffers"):
            if isinstance(value, _MockModule):
                self._modules[name] = value
            elif isinstance(value, _MockParam):
                self._parameters[name] = value
        object.__setattr__(self, name, value)

    def register_buffer(self, name: str, tensor: Any, persistent: bool = True) -> None:
        del persistent
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def named_parameters(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for k, v in self._parameters.items():
            if v is not None:
                out.append((k, v))
        for mn, m in self._modules.items():
            if hasattr(m, "named_parameters"):
                for k, v in m.named_parameters():
                    out.append((f"{mn}.{k}", v))
        return out

    def named_buffers(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for k, v in self._buffers.items():
            if v is not None:
                out.append((k, v))
        for mn, m in self._modules.items():
            if hasattr(m, "named_buffers"):
                for k, v in m.named_buffers():
                    out.append((f"{mn}.{k}", v))
        return out


class _MockParam(_MockTensor):
    def __init__(self, data: _MockTensor, requires_grad: bool = False) -> None:
        super().__init__(data.shape, dtype=data.dtype, device=data.device)
        self.requires_grad = requires_grad


class _MockLinear(_MockModule):
    def __init__(self, in_features: int, out_features: int, *, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = _MockParam(_MockTensor((out_features, in_features), device="meta"))
        self.bias = _MockParam(_MockTensor((out_features,), device="meta")) if bias else None


class _MockEmbedding(_MockModule):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int | None = None) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.weight = _MockParam(_MockTensor((num_embeddings, embedding_dim), device="meta"))


class _MockExperts(_MockModule):
    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_proj = _MockParam(_MockTensor((num_experts, intermediate_dim, hidden_dim), device="meta"))


class _MockNorm(_MockModule):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = _MockParam(_MockTensor((dim,), device="meta"))


class _MockTiedModel(_MockModule):
    """Simulates a `PreTrainedModel` subclass with a class-level `_tied_weights_keys` dict."""

    _tied_weights_keys: dict[str, str] = {"lm_head.weight": "model.embed_tokens.weight"}


def _make_mock_transformers(*, version: str = "5.25.1") -> tuple[dict[str, Any], dict[str, type], dict[str, type]]:
    auto_q_cfg_map: dict[str, type] = {}
    auto_q_map: dict[str, type] = {}

    class _MockMixin:
        quant_method: str = ""

    class _MockHfQuantizer:
        requires_calibration = False

        def __init__(self, quantization_config: Any, **kwargs: Any) -> None:
            self.quantization_config = quantization_config
            self.pre_quantized = kwargs.pop("pre_quantized", True)
            if not self.pre_quantized and self.requires_calibration:
                raise ValueError("requires pre_quantized=True")

        def preprocess_model(self, model: Any, dtype: Any = None, **kwargs: Any) -> Any:
            model.is_quantized = True
            model.quantization_method = self.quantization_config.quant_method
            return self._process_model_before_weight_loading(model, **kwargs)

        def postprocess_model(self, model: Any, **kwargs: Any) -> Any:
            model.config.quantization_config = self.quantization_config
            return self._process_model_after_weight_loading(model, **kwargs)

    def _reg_cfg(method: str):
        def _dec(cls: type) -> type:
            if method in auto_q_cfg_map:
                raise ValueError(f"already registered {method}")
            auto_q_cfg_map[method] = cls
            return cls

        return _dec

    def _reg_q(method: str):
        def _dec(cls: type) -> type:
            if method in auto_q_map:
                raise ValueError(f"already registered {method}")
            auto_q_map[method] = cls
            return cls

        return _dec

    fake_tf = types.ModuleType("transformers")
    fake_tf.__version__ = version  # type: ignore[attr-defined]
    fake_tf_q = types.ModuleType("transformers.quantizers")
    fake_tf_q_base = types.ModuleType("transformers.quantizers.base")
    fake_tf_q_base.HfQuantizer = _MockHfQuantizer  # type: ignore[attr-defined]
    fake_tf_q_auto = types.ModuleType("transformers.quantizers.auto")
    fake_tf_q_auto.AUTO_QUANTIZATION_CONFIG_MAPPING = auto_q_cfg_map  # type: ignore[attr-defined]
    fake_tf_q_auto.AUTO_QUANTIZER_MAPPING = auto_q_map  # type: ignore[attr-defined]
    fake_tf_q_auto.LOADING_ATTRIBUTES_CONFIG_TYPES = ()  # type: ignore[attr-defined]
    fake_tf_q_auto.register_quantization_config = _reg_cfg  # type: ignore[attr-defined]
    fake_tf_q_auto.register_quantizer = _reg_q  # type: ignore[attr-defined]
    fake_tf_u = types.ModuleType("transformers.utils")
    fake_tf_u_qc = types.ModuleType("transformers.utils.quantization_config")
    fake_tf_u_qc.QuantizationConfigMixin = _MockMixin  # type: ignore[attr-defined]
    fake_tf.quantizers = fake_tf_q  # type: ignore[attr-defined]
    fake_tf_q.base = fake_tf_q_base  # type: ignore[attr-defined]
    fake_tf_q.auto = fake_tf_q_auto  # type: ignore[attr-defined]
    fake_tf.utils = fake_tf_u  # type: ignore[attr-defined]
    fake_tf_u.quantization_config = fake_tf_u_qc  # type: ignore[attr-defined]

    mods = {
        "transformers": fake_tf,
        "transformers.quantizers": fake_tf_q,
        "transformers.quantizers.base": fake_tf_q_base,
        "transformers.quantizers.auto": fake_tf_q_auto,
        "transformers.utils": fake_tf_u,
        "transformers.utils.quantization_config": fake_tf_u_qc,
    }
    return mods, auto_q_cfg_map, auto_q_map


def _make_mock_torch_and_utq_hf(
    *,
    cuda_available: bool = True,
    cuda_rt_fails: bool = False,
) -> tuple[types.ModuleType, types.ModuleType]:
    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = _MockModule  # type: ignore[attr-defined]
    fake_nn.Parameter = _MockParam  # type: ignore[attr-defined]
    fake_nn.Linear = _MockLinear  # type: ignore[attr-defined]
    fake_nn.MultiheadAttention = type("MultiheadAttention", (_MockModule,), {})  # type: ignore[attr-defined]
    special = type("NonDynamicallyQuantizableLinear", (_MockLinear,), {})
    fake_nn.modules = types.SimpleNamespace(  # type: ignore[attr-defined]
        linear=types.SimpleNamespace(NonDynamicallyQuantizableLinear=special)
    )
    fake_nn.Embedding = _MockEmbedding  # type: ignore[attr-defined]
    fake_torch.nn = fake_nn  # type: ignore[attr-defined]
    fake_torch.dtype = str  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.device = _MockDevice  # type: ignore[attr-defined]
    fake_torch.empty = lambda shape, dtype="float32", device="cpu": _MockTensor(shape, dtype=dtype, device=device)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: cuda_available,
        current_device=lambda: 0,
    )

    fake_hf = types.ModuleType("utq.hf")

    class _StubCudaRt:
        has_roofline_dense_api = True
        has_embed_lookup_api = True

        def __init__(self, device_id: int = 0, so_path: Any = None, auto_build: bool = True) -> None:
            if cuda_rt_fails:
                raise RuntimeError("simulated missing libutq_cuda_runtime.so")
            self.device_id = device_id
            self.so_path = so_path
            self.auto_build = auto_build
            self.loaded_dense: list[str] = []
            self.loaded_moe: list[tuple[int, int, float, float]] = []
            self._next_h = 10

        def ensure_dequant_workspace(self, min_elems: int = 0) -> None:
            del min_elems

    class _StubUTQLinear(_MockModule):
        def __init__(self, in_features: int, out_features: int, **kw: Any) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.padded_in = int(kw.get("padded_in") or in_features)
            self.padded_out = int(kw.get("padded_out") or out_features)
            self.rate_x2 = int(kw.get("bpw_x2", 0))
            self.codebook_id = int(kw.get("codebook_id", 0))
            self._runtime = kw.get("runtime")
            self._proj_handle = int(kw.get("proj_handle", -1))
            self.weight = kw.get("weight")
            self.bias = kw.get("bias")

        @classmethod
        def from_cuda_shard(cls, runtime: Any, shard_path: Any, prefix: str, **kw: Any) -> "_StubUTQLinear":
            del shard_path
            h = runtime._next_h
            runtime._next_h += 1
            runtime.loaded_dense.append(prefix)
            osh = kw.get("orig_shape") or [64, 128]
            return cls(
                in_features=osh[1],
                out_features=osh[0],
                padded_in=128,
                padded_out=64,
                runtime=runtime,
                proj_handle=h,
                rate_x2=kw.get("bpw_x2", 9),
                codebook_id=kw.get("cb_id", 2),
            )

    class _StubUTQEmbedding(_MockModule):
        def __init__(self, *args: Any, **kw: Any) -> None:
            super().__init__()
            del args
            osh = kw.get("orig_shape") or [64, 128]
            self.num_embeddings = int(osh[0])
            self.embedding_dim = int(osh[1])
            self.padded_v = 64
            self.padded_d = 128
            self.rate_x2 = int(kw.get("bpw_x2", 8))
            self.codebook_id = int(kw.get("cb_id", 2))
            self.padding_idx = kw.get("padding_idx")
            self._runtime = kw.get("runtime")
            self._proj_handle = int(kw.get("proj_handle", -1))
            self.weight = None

        @classmethod
        def from_cuda_shard(cls, runtime: Any, shard_path: Any, prefix: str, **kw: Any) -> "_StubUTQEmbedding":
            del shard_path
            h = runtime._next_h
            runtime._next_h += 1
            runtime.loaded_dense.append(prefix)
            return cls(runtime=runtime, proj_handle=h, **kw)

    class _StubUTQMoE(_MockModule):
        def __init__(self, layer_idx: int, num_experts: int, hidden_dim: int, intermediate_dim: int, **kw: Any) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.num_experts = num_experts
            self.hidden_dim = hidden_dim
            self.intermediate_dim = intermediate_dim
            self.act_mode = int(kw.get("act_mode", 0))
            self.swiglu_limit = float(kw.get("swiglu_limit", 0.0))
            self.linear_beta = float(kw.get("linear_beta", 0.0))
            self._runtime = kw.get("runtime")

        @classmethod
        def from_cuda_shard(cls, runtime: Any, layer_idx: int, shard_path: Any, **kw: Any) -> "_StubUTQMoE":
            del shard_path
            if runtime is None:
                raise RuntimeError("UTQMoE requires native CUDA runtime")
            am = int(kw.get("act_mode", 0))
            lim = float(kw.get("swiglu_limit", 0.0))
            beta = float(kw.get("linear_beta", 0.0))
            runtime.loaded_moe.append((layer_idx, am, lim, beta))
            return cls(
                layer_idx=layer_idx,
                num_experts=2,
                hidden_dim=kw.get("orig_hidden") or 128,
                intermediate_dim=kw.get("orig_intermediate") or 32,
                act_mode=am,
                swiglu_limit=lim,
                linear_beta=beta,
                runtime=runtime,
            )

    def _get_sub(root: Any, dotted: str) -> Any | None:
        cur = root
        for seg in dotted.split("."):
            if not hasattr(cur, seg):
                return None
            cur = getattr(cur, seg)
        return cur

    def _set_sub(root: Any, dotted: str, mod: Any) -> None:
        parts = dotted.split(".")
        parent = root
        for seg in parts[:-1]:
            parent = getattr(parent, seg)
        setattr(parent, parts[-1], mod)

    def _group_moe(tensors_cfg: dict[str, dict[str, Any]]):
        moe_g: dict[str, dict[str, tuple[str, dict[str, Any]]]] = {}
        non_m: list[tuple[str, dict[str, Any]]] = []
        for pfx, tinfo in tensors_cfg.items():
            if tinfo["kind"] == "moe":
                parent, leaf = pfx.rsplit(".", 1)
                moe_g.setdefault(parent, {})[leaf] = (pfx, tinfo)
            else:
                non_m.append((pfx, tinfo))
        return moe_g, non_m

    def _parse_moe_idx(moe_groups: dict[str, Any]) -> dict[str, int]:
        return {k: 0 for k in moe_groups}

    def _mat_meta_bufs(model: Any, device: Any) -> None:
        for _, m in getattr(model, "_modules", {}).items():
            if hasattr(m, "_buffers"):
                for bn, b in list(m._buffers.items()):
                    if b is not None and b.device.type == "meta" and bn == "inv_freq":
                        m._buffers[bn] = b.to(device=device)

    fake_hf.UTQLinear = _StubUTQLinear  # type: ignore[attr-defined]
    fake_hf.UTQEmbedding = _StubUTQEmbedding  # type: ignore[attr-defined]
    fake_hf.UTQMoE = _StubUTQMoE  # type: ignore[attr-defined]
    fake_hf.UtqCudaRuntime = _StubCudaRt  # type: ignore[attr-defined]
    fake_hf._get_submodule = _get_sub  # type: ignore[attr-defined]
    fake_hf._set_submodule = _set_sub  # type: ignore[attr-defined]
    fake_hf._group_moe_triplets = _group_moe  # type: ignore[attr-defined]
    fake_hf._parse_unique_moe_layer_indices = _parse_moe_idx  # type: ignore[attr-defined]
    fake_hf._materialize_meta_buffers = _mat_meta_bufs  # type: ignore[attr-defined]
    return fake_torch, fake_hf


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed; skipping live AutoHfQuantizer tests")
class TestUtqHfQuantizerLiveTransformers(unittest.TestCase):
    """Live registration & AutoHfQuantizer dispatch tests against installed `transformers >= 5.0`."""

    def tearDown(self) -> None:
        from utq.hf import unregister

        unregister()

    def test_live_transformers_v5_registration_security_and_fail_closed_unregistered(self) -> None:
        import transformers  # type: ignore[import-not-found]
        from transformers.quantizers import (  # type: ignore[import-not-found]
            AutoHfQuantizer,
            AutoQuantizationConfig,
            HfQuantizer,
        )
        from transformers.quantizers.auto import (  # type: ignore[import-not-found]
            AUTO_QUANTIZATION_CONFIG_MAPPING,
            AUTO_QUANTIZER_MAPPING,
        )
        from transformers.utils.quantization_config import (  # type: ignore[import-not-found]
            QuantizationConfigMixin,
        )

        from utq.hf import (
            MIN_TRANSFORMERS_MAJOR,
            UTQHfQuantizer,
            UTQQuantizationConfig,
            _parse_transformers_major,
            register,
            unregister,
        )

        major = _parse_transformers_major(getattr(transformers, "__version__", None))
        if major is None or major < MIN_TRANSFORMERS_MAJOR:
            self.skipTest(f"Installed transformers {transformers.__version__!r} < 5.0.0")

        stamped_complete = {
            "quant_method": "utq",
            "format": "utq.v1",
            "min_reader_version": 1,
            "packaging_mode": "complete",
        }

        # Before registration, transformers 5.x does not recognize `utq`: `AutoQuantizationConfig.from_dict`
        # raises ValueError, while `supports_quant_method` returns False (so `from_pretrained` logs a warning,
        # skips quantization, and randomly initializes missing weights unless `register()` is called first).
        unregister()
        self.assertFalse(AutoHfQuantizer.supports_quant_method(stamped_complete))
        with self.assertRaises(ValueError):
            AutoQuantizationConfig.from_dict(stamped_complete)

        # Idempotent registration into real transformers 5.x Auto mappings
        cfg_cls, quant_cls = register()
        cfg_cls2, quant_cls2 = register()
        self.assertIs(cfg_cls, cfg_cls2)
        self.assertIs(quant_cls, quant_cls2)
        self.assertIs(cfg_cls, UTQQuantizationConfig)
        self.assertIs(quant_cls, UTQHfQuantizer)
        self.assertTrue(issubclass(cfg_cls, QuantizationConfigMixin))
        self.assertTrue(issubclass(quant_cls, HfQuantizer))
        self.assertIs(AUTO_QUANTIZATION_CONFIG_MAPPING["utq"], cfg_cls)
        self.assertIs(AUTO_QUANTIZER_MAPPING["utq"], quant_cls)

        # AutoQuantizationConfig & AutoHfQuantizer dispatch natively
        self.assertTrue(AutoHfQuantizer.supports_quant_method(stamped_complete))
        qcfg = AutoQuantizationConfig.from_dict(stamped_complete)
        self.assertIsInstance(qcfg, cfg_cls)
        self.assertEqual(qcfg.quant_method, "utq")
        self.assertEqual(qcfg.min_reader_version, 1)

        quantizer = AutoHfQuantizer.from_config(stamped_complete, pre_quantized=True)
        self.assertIsInstance(quantizer, quant_cls)
        self.assertFalse(quantizer.is_trainable)
        self.assertFalse(quantizer.is_serializable())

        # Security live check: AutoQuantizationConfig.from_dict MUST reject malicious runtime_lib / model_dir!
        with self.assertRaises(ValueError):
            AutoQuantizationConfig.from_dict(
                {
                    "quant_method": "utq",
                    "format": "utq.v1",
                    "min_reader_version": 1,
                    "packaging_mode": "complete",
                    "runtime_lib": "/tmp/evil.so",
                    "model_dir": "evil/repo",
                }
            )

        # `merge_quantization_configs` propagates trusted Python caller loading attrs (NOT checkpoint JSON!)
        user_cfg = cfg_cls(prefill_threshold=16, revision="pin-sha", runtime_lib="/trusted/libutq.so")
        merged = AutoHfQuantizer.merge_quantization_configs(stamped_complete, user_cfg)
        self.assertIsInstance(merged, cfg_cls)
        self.assertEqual(merged.prefill_threshold, 16)
        self.assertEqual(merged.revision, "pin-sha")
        self.assertEqual(merged.runtime_lib, "/trusted/libutq.so")

        # Overlay & unsupported min_reader_version MUST fail closed through AutoQuantizationConfig!
        with self.assertRaises(ValueError):
            AutoQuantizationConfig.from_dict(dict(stamped_complete, min_reader_version=2))
        with self.assertRaises(ValueError):
            AutoQuantizationConfig.from_dict(dict(stamped_complete, packaging_mode="overlay"))


class TestUTQUnexpectedKeyFilter(unittest.TestCase):
    def test_ignores_only_loaded_utq_keys_without_mutating_class(self) -> None:
        import re

        from utq.hf import _ignore_loaded_utq_unexpected_keys

        class DummyModel:
            _keys_to_ignore_on_load_unexpected = {r"^existing\.ignore$"}

        m = DummyModel()
        _ignore_loaded_utq_unexpected_keys(
            m,
            loaded_prefixes={"model.layers.0.mlp.gate_proj", "model.embed_tokens"},
            extra_keys={"model.layers.0.mlp.shared_s_u"},
        )
        # Class-level set MUST stay untouched!
        self.assertEqual(DummyModel._keys_to_ignore_on_load_unexpected, {r"^existing\.ignore$"})
        self.assertIsNot(m._keys_to_ignore_on_load_unexpected, DummyModel._keys_to_ignore_on_load_unexpected)
        self.assertIn(r"^existing\.ignore$", m._keys_to_ignore_on_load_unexpected)

        rx = re.compile("|".join(rf"({p})" for p in m._keys_to_ignore_on_load_unexpected))
        for k in (
            "existing.ignore",
            "model.layers.0.mlp.gate_proj.trellis",
            "model.layers.0.mlp.gate_proj.scales",
            "model.layers.0.mlp.gate_proj.signs",
            "model.embed_tokens.trellis",
            "model.layers.0.mlp.shared_s_u",
        ):
            self.assertIsNotNone(rx.search(k), f"Expected UTQ key {k!r} to be ignored")
        # Truly unexpected keys (including unloaded .trellis keys) MUST NOT be ignored!
        for k in (
            "bogus.weight",
            "model.layers.1.mlp.gate_proj.trellis",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.gate_proj.trellis.extra",
        ):
            self.assertIsNone(rx.search(k), f"Unexpected key {k!r} must remain visible")


if __name__ == "__main__":
    unittest.main()
