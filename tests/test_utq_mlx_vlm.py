# SPDX-License-Identifier: Apache-2.0
"""Regression tests for `utq.mlx` VLM (`mlx-vlm`) adapter, Qwen4 PLE, DeepSeek-V4.1 Engram & `mlx-lm` hardening."""
from __future__ import annotations

import array
import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

_UTQ_PY = str(pathlib.Path(__file__).resolve().parents[1] / "python")
if _UTQ_PY not in sys.path:
    sys.path.insert(0, _UTQ_PY)

from utq.mlx import MLX_VLM_PREFERRED_MODEL_TYPES, load  # noqa: E402
from utq.mlx.vlm import should_use_mlx_vlm  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)


class _FakeArr:
    def __init__(self, shape: tuple[int, ...], *, tag: str = "") -> None:
        self.shape = tuple(int(d) for d in shape)
        self.ndim = len(self.shape)
        self.dtype = "bf16"
        self.tag = tag


class _FakeModule:
    def __init__(self) -> None:
        self._mods: dict[str, object] = {}

    def __contains__(self, key: str) -> bool:
        return key in self.__dict__

    def parameters(self) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in self.__dict__.items():
            if k.startswith("_") or k in ("config", "model_path"):
                continue
            if isinstance(v, _FakeModule):
                sub = v.parameters()
                if sub:
                    out[k] = sub
            elif isinstance(v, list):
                items = [x.parameters() if isinstance(x, _FakeModule) else x for x in v]
                if any(items):
                    out[k] = items
            elif isinstance(v, _FakeArr):
                out[k] = v
        return out

    def load_weights(self, items: list[tuple[str, object]], strict: bool = False) -> None:
        del strict
        self._loaded_weights = dict(items)

    def eval(self) -> None:
        self._eval_called = True


class _FakeSwitchProj(_FakeModule):
    def __init__(self, shape: tuple[int, int, int]) -> None:
        super().__init__()
        self.weight = _FakeArr(shape)


class _FakeSwitchGLU(_FakeModule):
    def __init__(self, n_exp: int = 2, inter_dim: int = 128, hid_dim: int = 128) -> None:
        super().__init__()
        self.gate_proj = _FakeSwitchProj((n_exp, inter_dim, hid_dim))
        self.up_proj = _FakeSwitchProj((n_exp, inter_dim, hid_dim))
        self.down_proj = _FakeSwitchProj((n_exp, hid_dim, inter_dim))


class _FakeUTQSwitchGLU(_FakeModule):
    def __init__(self, g_tw, g_sr, g_su, g_cb, u_tw, u_sr, u_su, u_cb, d_tw, d_sr, d_su, d_cb, **kw: object) -> None:
        super().__init__()
        del g_cb, u_cb, d_cb, kw
        self.gate_trellis, self.gate_s_row, self.gate_s_u = g_tw, g_sr, g_su
        self.up_trellis, self.up_s_row, self.up_s_u = u_tw, u_sr, u_su
        self.down_trellis, self.down_s_row, self.down_s_u = d_tw, d_sr, d_su
        self.num_experts = int(g_tw.shape[0])
        self.hidden_dims = int(g_tw.shape[1]) * 32
        self.input_dims = int(g_tw.shape[2]) * 8
        self.output_dims = int(d_tw.shape[1]) * 32


def _fake_tree_flatten(tree: object, prefix: str = "") -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            npfx = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_fake_tree_flatten(v, npfx))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            npfx = f"{prefix}.{i}" if prefix else str(i)
            out.extend(_fake_tree_flatten(v, npfx))
    else:
        out.append((prefix, tree))
    return out


def _build_fake_mlx_modules(evaluated: list[object]) -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.bfloat16 = "bf16"
    fake_mx.float16 = "f16"
    fake_mx.float32 = "f32"
    fake_mx.zeros = lambda sh, dtype=None: _FakeArr(sh)
    fake_mx.clear_cache = lambda: None

    def _eval(*args: object) -> None:
        for a in args:
            for _, leaf in _fake_tree_flatten(a):
                evaluated.append(leaf)

    fake_mx.eval = _eval

    def _load(path_str: str) -> dict[str, _FakeArr]:
        from utq._core.paths import read_safetensors_header

        hdr, _, _ = read_safetensors_header(pathlib.Path(path_str))
        return {k: _FakeArr(tuple(v["shape"]), tag=k) for k, v in hdr.items() if k != "__metadata__"}

    fake_mx.load = _load

    fake_nn = types.ModuleType("mlx.nn")
    fake_nn.Module = _FakeModule
    fake_nn.Linear = type("Linear", (_FakeModule,), {})
    fake_nn.Embedding = type("Embedding", (_FakeModule,), {})

    fake_utils = types.ModuleType("mlx.utils")
    fake_utils.tree_flatten = _fake_tree_flatten
    fake_utils.tree_map = lambda fn, x, **kw: x

    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx
    fake_mlx.nn = fake_nn
    fake_mlx.utils = fake_utils
    return fake_mlx, fake_mx, fake_nn


def _write_utq_moe_shard(
    out_path: pathlib.Path,
    *,
    experts_prefix: str,
    leaves: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj"),
    n_exp: int = 2,
    inter_dim: int = 128,
    hid_dim: int = 128,
    rate_x2: int = 6,
) -> None:
    g, u, d = leaves
    nw = rate_x2 * 4
    n_gu_u32 = n_exp * (inter_dim // 32) * (hid_dim // 8) * nw
    n_dn_u32 = n_exp * (hid_dim // 32) * (inter_dim // 8) * nw
    specs = [
        TensorWriteSpec(f"{experts_prefix}.{g}.trellis", "U32", [n_exp, inter_dim // 32, hid_dim // 8, nw], b"\x00" * (n_gu_u32 * 4)),
        TensorWriteSpec(f"{experts_prefix}.{g}.scales", "F32", [n_exp, inter_dim], array.array("f", [1.0] * (n_exp * inter_dim)).tobytes()),
        TensorWriteSpec(f"{experts_prefix}.{g}.signs", "U32", [hid_dim // 32], b"\x00" * ((hid_dim // 32) * 4)),
        TensorWriteSpec(f"{experts_prefix}.{u}.trellis", "U32", [n_exp, inter_dim // 32, hid_dim // 8, nw], b"\x00" * (n_gu_u32 * 4)),
        TensorWriteSpec(f"{experts_prefix}.{u}.scales", "F32", [n_exp, inter_dim], array.array("f", [1.0] * (n_exp * inter_dim)).tobytes()),
        TensorWriteSpec(f"{experts_prefix}.{d}.trellis", "U32", [n_exp, hid_dim // 32, inter_dim // 8, nw], b"\x00" * (n_dn_u32 * 4)),
        TensorWriteSpec(f"{experts_prefix}.{d}.scales", "F32", [n_exp, hid_dim], array.array("f", [1.0] * (n_exp * hid_dim)).tobytes()),
        TensorWriteSpec(f"{experts_prefix}.{d}.signs", "U32", [inter_dim // 32], b"\x00" * ((inter_dim // 32) * 4)),
    ]
    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": str(UTQ_FORMAT_VERSION),
        "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "codebook_id": "0",
        "bpw_x2": str(rate_x2),
        "layer_idx": "0",
        "scope": "experts",
        "signs_alias_json": json.dumps({f"{experts_prefix}.{u}": f"{experts_prefix}.{g}.signs"}),
        "kind_map_json": json.dumps({f"{experts_prefix}.{g}": "moe", f"{experts_prefix}.{u}": "moe", f"{experts_prefix}.{d}": "moe"}),
    }
    write_aligned_safetensors_streaming(out_path, specs, metadata=meta)


class TestMlxVlmRoutingAndAdapters(unittest.TestCase):
    def test_auto_routing_qwen4_and_deepseek_v41_and_missing_dep_message(self) -> None:
        for mt in ("qwen4_moe", "qwen4_exp", "deepseek_v41", "deepseek_v4"):
            self.assertIn(mt, MLX_VLM_PREFERRED_MODEL_TYPES)
            self.assertTrue(should_use_mlx_vlm({"model_type": mt}, backend="auto"))
            self.assertFalse(should_use_mlx_vlm({"model_type": mt}, backend="mlx_lm"))
        self.assertTrue(should_use_mlx_vlm({"model_type": "llama"}, backend="mlx_vlm"))
        with self.assertRaises(ValueError):
            should_use_mlx_vlm({"model_type": "llama"}, backend="invalid")

    def test_qwen4_complete_mlx_vlm_zero_ram_ple_offload_and_lm_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td) / "base"
            out = pathlib.Path(td) / "out"
            base.mkdir()
            out.mkdir()
            (base / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4MoeForConditionalGeneration"],
                        "model_type": "qwen4_moe",
                        "text_config": {"num_hidden_layers": 1, "num_experts": 2, "hidden_size": 128, "moe_intermediate_size": 128, "ple_layer_ids": [1]},
                        "vision_config": {"depth": 1},
                    }
                ),
                encoding="utf-8",
            )
            write_aligned_safetensors_streaming(
                base / "model.safetensors",
                [
                    TensorWriteSpec("model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16", [2, 256, 128], b"\x00" * (2 * 256 * 128 * 2)),
                    TensorWriteSpec("model.language_model.layers.0.mlp.experts.down_proj", "BF16", [2, 128, 128], b"\x00" * (2 * 128 * 128 * 2)),
                    TensorWriteSpec("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", [16, 128], b"\x00" * (16 * 128 * 2)),
                    TensorWriteSpec("model.visual.blocks.0.attn.qkv.weight", "BF16", [32, 32], b"\x00" * (32 * 32 * 2)),
                    TensorWriteSpec("mtp.layers.0.mlp.gate.weight", "BF16", [2, 128], b"\x00" * (2 * 128 * 2)),
                ],
            )
            _write_utq_moe_shard(out / "model-utq-L000.safetensors", experts_prefix="model.language_model.layers.0.mlp.experts")
            finalize_utq_dir(out, complete_from=base)

            events: list[str] = []
            evaluated: list[object] = []
            fake_mlx, fake_mx, fake_nn = _build_fake_mlx_modules(evaluated)

            class _FakeOffloadedPLE(_FakeModule):
                def __init__(self, src_w: object) -> None:
                    super().__init__()
                    object.__setattr__(self, "_src_w", src_w)

                def restore_parameters(self) -> None:
                    self.weight = self._src_w
                    events.append("ple_restored")

            class _FakeQwen4Model(_FakeModule):
                def __init__(self, cfg: types.SimpleNamespace) -> None:
                    super().__init__()
                    self.config = cfg
                    self.vision_tower = _FakeModule()
                    self.vision_tower.qkv = _FakeModule()
                    self.vision_tower.qkv.weight = _FakeArr((32, 32))
                    self.language_model = _FakeModule()
                    self.language_model.model = _FakeModule()
                    l0 = _FakeModule()
                    l0.mlp = _FakeModule()
                    l0.mlp.switch_mlp = _FakeSwitchGLU(2, 128, 128)
                    l0.ple = _FakeModule()
                    l0.ple.ngram = _FakeModule()
                    l0.ple.ngram.weight = _FakeArr((16, 128))
                    self.language_model.model.layers = [l0]
                    self._model_path = None
                    self._attached_proc = None

                @property
                def model_path(self) -> object:
                    return self._model_path

                @model_path.setter
                def model_path(self, val: object) -> None:
                    self._model_path = val
                    events.append(f"model_path_set:{pathlib.Path(str(val)).name}")
                    self.language_model.model.layers[0].ple.ngram.restore_parameters()

                def attach_processor(self, proc: object) -> None:
                    self._attached_proc = proc
                    events.append("processor_attached")

                def sanitize(self, weights: dict[str, _FakeArr]) -> dict[str, _FakeArr]:
                    assert self.config.model_path == str(out), "model_config.model_path must be pinned BEFORE sanitize()"
                    events.append("sanitize")
                    sanitized: dict[str, _FakeArr] = {}
                    for k, v in weights.items():
                        if k.startswith("mtp."):
                            continue
                        if ".ngram_embedding.shard_0.weight" in k:
                            # Offload PLE table BEFORE mx.eval()!
                            self.language_model.model.layers[0].ple.ngram = _FakeOffloadedPLE(v)
                            events.append("ple_offloaded")
                            continue
                        if k == "model.visual.blocks.0.attn.qkv.weight":
                            sanitized["vision_tower.qkv.weight"] = v
                    return sanitized

            class _FakeCfg:
                @classmethod
                def from_dict(cls, d: dict[str, object]) -> types.SimpleNamespace:
                    return types.SimpleNamespace(model_path=None, eos_token_id=1, vision_config=d.get("vision_config"), text_config=d.get("text_config"))

            fake_arch = types.SimpleNamespace(Model=_FakeQwen4Model, ModelConfig=_FakeCfg)
            fake_vlm_utils = types.ModuleType("mlx_vlm.utils")
            fake_vlm_utils.get_model_and_args = lambda config, model_path=None, trust_remote_code=False: (fake_arch, None)
            fake_vlm_utils.sanitize_weights = lambda mod, w, cfg=None: mod.sanitize(w) if hasattr(mod, "sanitize") else w
            fake_vlm_utils.load_image_processor = lambda p, **kw: "IMG_PROC"
            fake_vlm_utils.load_processor = lambda p, add_detokenizer=True, eos_token_ids=None, **kw: types.SimpleNamespace(image_processor=None)
            fake_vlm = types.ModuleType("mlx_vlm")
            fake_vlm.utils = fake_vlm_utils

            lm_transcoded: list[str] = []

            def _fake_transcode(tw: _FakeArr) -> _FakeArr:
                lm_transcoded.append(tw.tag)
                return tw

            with (
                mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mx, "mlx.nn": fake_nn, "mlx.utils": fake_mlx.utils, "mlx_vlm": fake_vlm, "mlx_vlm.utils": fake_vlm_utils}),
                mock.patch("utq.mlx._require_mlx", return_value=(fake_mx, fake_nn)),
                mock.patch("utq.mlx.loader._get_utq_mlx_switch_glu_cls", return_value=_FakeUTQSwitchGLU),
                mock.patch("utq.mlx.loader._get_default_mlx_layout", return_value="lane_major"),
                mock.patch("utq.mlx.loader.transcode_to_lane_major", side_effect=_fake_transcode),
            ):
                model, proc = load(out)

            # Verify zero-RAM PLE mmap ordering: sanitize -> ple_offloaded -> model_path_set -> ple_restored
            self.assertEqual(events, ["sanitize", "ple_offloaded", f"model_path_set:{out.name}", "ple_restored", "processor_attached"])
            self.assertEqual(proc.image_processor, "IMG_PROC")
            self.assertIsInstance(model.language_model.model.layers[0].mlp.switch_mlp, _FakeUTQSwitchGLU)
            self.assertEqual(len(lm_transcoded), 3)
            # PLE shard MUST NOT have been eagerly passed to mx.eval()!
            self.assertFalse(any(getattr(a, "tag", "").endswith("shard_0.weight") for a in evaluated))

    @unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "numpy not installed")
    def test_deepseek_v41_overlay_mlx_vlm_zero_ram_engram_offload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td) / "ds_base"
            out = pathlib.Path(td) / "ds_utq"
            base.mkdir()
            out.mkdir()
            (base / "LICENSE").write_text("MIT\n", encoding="utf-8")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "config.json").write_text(
                json.dumps({"model_type": "deepseek_v41", "num_hidden_layers": 1, "n_routed_experts": 2, "hidden_size": 128}),
                encoding="utf-8",
            )
            write_aligned_safetensors_streaming(
                base / "model.safetensors",
                [
                    TensorWriteSpec("layers.0.ffn.experts.0.w1.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2)),
                    TensorWriteSpec("layers.0.ffn.experts.0.w3.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2)),
                    TensorWriteSpec("layers.0.ffn.experts.0.w2.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2)),
                    TensorWriteSpec("layers.0.ffn.experts.1.w1.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2)),
                    TensorWriteSpec("layers.0.ffn.experts.1.w3.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2)),
                    TensorWriteSpec("layers.0.ffn.experts.1.w2.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2)),
                    TensorWriteSpec("layers.0.engram.embed.weight", "BF16", [64, 128], b"\x00" * (64 * 128 * 2)),
                    TensorWriteSpec("embed.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
                ],
            )
            _write_utq_moe_shard(out / "model-utq-L000.safetensors", experts_prefix="layers.0.ffn.experts", leaves=("w1", "w3", "w2"))
            finalize_utq_dir(out, model_dir=base, require_license=False)

            evaluated: list[object] = []
            fake_mlx, fake_mx, fake_nn = _build_fake_mlx_modules(evaluated)
            engram_offloaded: list[str] = []

            class _FakeDS41Model(_FakeModule):
                def __init__(self, cfg: types.SimpleNamespace) -> None:
                    super().__init__()
                    self.config = cfg
                    self.language_model = _FakeModule()
                    self.language_model.embed_tokens = _FakeModule()
                    self.language_model.embed_tokens.weight = _FakeArr((32, 128))
                    l0 = _FakeModule()
                    l0.ffn = _FakeModule()
                    l0.ffn.switch_mlp = _FakeSwitchGLU(2, 128, 128)
                    l0.engram = _FakeModule()
                    l0.engram.embed = _FakeModule()
                    l0.engram.embed.weight = _FakeArr((64, 128))
                    self.language_model.layers = [l0]
                    self._model_path = None

                @property
                def model_path(self) -> object:
                    return self._model_path

                @model_path.setter
                def model_path(self, val: object) -> None:
                    self._model_path = val
                    engram_offloaded.append(f"post_eval:{pathlib.Path(str(val)).name}")

                def sanitize(self, weights: dict[str, _FakeArr]) -> dict[str, _FakeArr]:
                    assert self.config.model_path == str(base), "overlay model_config.model_path must point to overlay.base_dir!"
                    out_w: dict[str, _FakeArr] = {}
                    for k, v in weights.items():
                        if k == "layers.0.engram.embed.weight":
                            self.language_model.layers[0].engram.embed = _FakeModule()  # hides weight until post_eval
                            engram_offloaded.append("offloaded")
                            continue
                        if k == "embed.weight":
                            out_w["language_model.embed_tokens.weight"] = v
                    return out_w

            class _FakeCfg:
                @classmethod
                def from_dict(cls, d: dict[str, object]) -> types.SimpleNamespace:
                    return types.SimpleNamespace(model_path=None, eos_token_id=1)

            fake_arch = types.SimpleNamespace(Model=_FakeDS41Model, ModelConfig=_FakeCfg)
            fake_vlm_utils = types.ModuleType("mlx_vlm.utils")
            fake_vlm_utils.get_model_and_args = lambda config, model_path=None, trust_remote_code=False: (fake_arch, None)
            fake_vlm_utils.sanitize_weights = lambda mod, w, cfg=None: mod.sanitize(w) if hasattr(mod, "sanitize") else w
            fake_vlm_utils.load_image_processor = lambda p, **kw: None
            fake_vlm_utils.load_processor = lambda p, add_detokenizer=True, eos_token_ids=None, **kw: "DS_PROC"
            fake_vlm = types.ModuleType("mlx_vlm")
            fake_vlm.utils = fake_vlm_utils

            with (
                mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mx, "mlx.nn": fake_nn, "mlx.utils": fake_mlx.utils, "mlx_vlm": fake_vlm, "mlx_vlm.utils": fake_vlm_utils}),
                mock.patch("utq.mlx._require_mlx", return_value=(fake_mx, fake_nn)),
                mock.patch("utq.mlx.loader._get_utq_mlx_switch_glu_cls", return_value=_FakeUTQSwitchGLU),
                mock.patch("utq.mlx.loader._get_default_mlx_layout", return_value="canonical"),
            ):
                model, proc = load(out, base_dir=base, backend="mlx_vlm")

            self.assertEqual(proc, "DS_PROC")
            self.assertEqual(engram_offloaded, ["offloaded", f"post_eval:{base.name}"])
            self.assertIsInstance(model.language_model.layers[0].ffn.switch_mlp, _FakeUTQSwitchGLU)
            self.assertFalse(any(getattr(a, "tag", "") == "layers.0.engram.embed.weight" for a in evaluated))

    def test_mlx_lm_drops_unstripped_visual_mtp_and_guards_qwen3_vl_moe_lm_head(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td) / "base"
            out = pathlib.Path(td) / "out"
            base.mkdir()
            out.mkdir()
            (base / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "config.json").write_text(json.dumps({"model_type": "qwen3_vl_moe", "num_hidden_layers": 1}), encoding="utf-8")
            write_aligned_safetensors_streaming(
                base / "model.safetensors",
                [
                    TensorWriteSpec("lm_head.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x00" * (128 * 2)),
                    TensorWriteSpec("model.visual.patch.weight", "BF16", [16, 16], b"\x00" * (16 * 16 * 2)),
                    TensorWriteSpec("mtp.layers.0.norm.weight", "BF16", [128], b"\x00" * (128 * 2)),
                ],
            )
            # Quantize lm_head into a UTQ shard
            nw = 24
            write_aligned_safetensors_streaming(
                out / "model-utq-lm_head.safetensors",
                [
                    TensorWriteSpec("lm_head.trellis", "U32", [1, 16, nw], b"\x00" * (1 * 16 * nw * 4)),
                    TensorWriteSpec("lm_head.scales", "F32", [32], array.array("f", [1.0] * 32).tobytes()),
                    TensorWriteSpec("lm_head.signs", "U32", [4], b"\x00" * (4 * 4)),
                ],
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "format_version": str(UTQ_FORMAT_VERSION),
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "codebook_id": "0",
                    "bpw_x2": "6",
                    "kind_map_json": json.dumps({"lm_head": "dense"}),
                },
            )
            finalize_utq_dir(out, complete_from=base)

            evaluated: list[object] = []
            fake_mlx, fake_mx, fake_nn = _build_fake_mlx_modules(evaluated)

            class _FakeUTQLin(_FakeModule):
                def __init__(self, tw, sr, su, **kw: object) -> None:
                    super().__init__()
                    del kw
                    self.trellis, self.s_row, self.s_u = tw, sr, su
                    self.out_features = 32
                    self.in_features = 128

            class _FakeTextOnlyModel(_FakeModule):
                def __init__(self, _args: object) -> None:
                    super().__init__()
                    self.model = _FakeModule()
                    self.model.norm = _FakeModule()
                    self.model.norm.weight = _FakeArr((128,))
                    self.lm_head = _FakeModule()
                    self.lm_head.weight = _FakeArr((32, 128))

                def sanitize(self, weights: dict[str, _FakeArr]) -> dict[str, _FakeArr]:
                    # Mimic qwen3_vl_moe unconditionally indexing weights["lm_head.weight"]
                    _ = weights["lm_head.weight"]
                    return dict(weights)

            fake_lm_utils = types.ModuleType("mlx_lm.utils")
            fake_lm_utils._get_classes = lambda cfg: (_FakeTextOnlyModel, types.SimpleNamespace(from_dict=lambda d: d))
            fake_lm_utils.load_tokenizer = lambda *a, **kw: "TOK"
            fake_lm = types.ModuleType("mlx_lm")
            fake_lm.utils = fake_lm_utils

            with (
                mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mx, "mlx.nn": fake_nn, "mlx.utils": fake_mlx.utils, "mlx_lm": fake_lm, "mlx_lm.utils": fake_lm_utils}),
                mock.patch("utq.mlx._require_mlx", return_value=(fake_mx, fake_nn)),
                mock.patch("utq.mlx.loader._get_utq_mlx_linear_cls", return_value=_FakeUTQLin),
            ):
                model, tok = load(out, backend="mlx_lm")
            self.assertEqual(tok, "TOK")
            self.assertIsInstance(model.lm_head, _FakeUTQLin)

    def test_load_mlx_vlm_processor_recovers_missing_detokenizer_and_stopping_criteria(self) -> None:
        from utq.mlx.vlm import load_mlx_vlm_processor

        class _FakeTokWithoutVocab:
            def decode(self, ids: list[int]) -> str:
                return f"tok:{ids}"

        class _FakeProc:
            def __init__(self) -> None:
                self.tokenizer = _FakeTokWithoutVocab()

        class _FakeNaiveDetok:
            def __init__(self, tok: object) -> None:
                self.tok = tok

        class _FakeStopCriteria:
            def __init__(self, eos_ids: object, tok: object, additional_eos_token_ids: object = ()) -> None:
                self.eos_ids = eos_ids
                self.tok = tok
                self.additional = additional_eos_token_ids

        fake_tok_utils = types.ModuleType("mlx_vlm.tokenizer_utils")
        fake_tok_utils.NaiveStreamingDetokenizer = _FakeNaiveDetok
        fake_vlm_utils = types.ModuleType("mlx_vlm.utils")
        fake_vlm_utils.load_image_processor = lambda *_a, **_kw: None
        fake_vlm_utils.load_processor = lambda *_a, **_kw: _FakeProc()
        fake_vlm_utils.StoppingCriteria = _FakeStopCriteria
        fake_vlm = types.ModuleType("mlx_vlm")
        fake_vlm.utils = fake_vlm_utils
        fake_vlm.tokenizer_utils = fake_tok_utils

        attached: list[object] = []
        fake_model = types.SimpleNamespace(
            config=types.SimpleNamespace(text_config=types.SimpleNamespace(eos_token_id=[248044, 248046])),
            attach_processor=lambda p: attached.append(p),
        )
        with mock.patch.dict(
            sys.modules,
            {"mlx_vlm": fake_vlm, "mlx_vlm.utils": fake_vlm_utils, "mlx_vlm.tokenizer_utils": fake_tok_utils},
        ):
            proc = load_mlx_vlm_processor(pathlib.Path("/tmp"), fake_model, {}, trust_remote_code=True)

        self.assertIsInstance(proc.detokenizer, _FakeNaiveDetok)
        self.assertIsInstance(proc.tokenizer.stopping_criteria, _FakeStopCriteria)
        self.assertEqual(proc.tokenizer.stopping_criteria.eos_ids, [248044, 248046])
        self.assertEqual(attached, [proc])

    def test_utq_mlx_switch_glu_hides_activation_attr_for_batch_invariant_verifier(self) -> None:
        from utq.mlx import moe as moe_mod

        evaluated: list[object] = []
        fake_mlx, fake_mx, fake_nn = _build_fake_mlx_modules(evaluated)
        fake_mx.uint32 = "uint32"
        fake_mx.float32 = "float32"

        class _Arr(_FakeArr):
            def __init__(self, shape: tuple[int, ...], dtype: str = "uint32") -> None:
                super().__init__(shape)
                self.dtype = dtype

            def astype(self, dt: str) -> "_Arr":
                return _Arr(self.shape, dt)

        with (
            mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mx, "mlx.nn": fake_nn}),
            mock.patch("utq.mlx._require_mlx", return_value=(fake_mx, fake_nn)),
            mock.patch.object(moe_mod, "_UTQ_MLX_SWITCH_GLU_CLS", None),
            mock.patch.object(moe_mod, "_prepare_module_trellis", side_effect=lambda _mx, t, _r, _l: (t, "lane_major")),
            mock.patch.object(moe_mod, "_validate_moe_proj", side_effect=[
                (2, 1, 24, 6, 0, 16, 128, 16, 128, False),
                (2, 1, 24, 6, 0, 16, 128, 16, 128, False),
                (2, 8, 3, 6, 0, 128, 16, 128, 16, False),
            ]),
        ):
            cls = moe_mod._get_utq_mlx_switch_glu_cls()
            su = _Arr((2, 4), "uint32")
            mod = cls(
                _Arr((2, 1, 24)), _Arr((2, 16), "float32"), su, 0,
                _Arr((2, 1, 24)), _Arr((2, 16), "float32"), su, 0,
                _Arr((2, 8, 3)), _Arr((2, 128), "float32"), _Arr((2, 1), "uint32"), 0,
                activation=lambda u, g: u * g,
            )
            self.assertFalse(hasattr(mod, "activation"))
            self.assertTrue(callable(mod._custom_activation))

    def test_run_mlx_vlm_server_supports_modular_mlx_vlm_085_package(self) -> None:
        import os

        from utq.mlx.vlm import run_mlx_vlm_server

        with tempfile.TemporaryDirectory() as td:
            ckpt = pathlib.Path(td) / "utq_ckpt"
            ckpt.mkdir()
            (ckpt / "utq_config.json").write_text("{}", encoding="utf-8")

            orig_gen_load = mock.MagicMock(return_value=("ORIG_M", "ORIG_P"))
            utq_calls: list[dict[str, object]] = []
            cfg_refreshes: list[dict[str, str]] = []

            async def _async_fastapi_endpoint(_request: object) -> dict[str, bool]:
                return {"ok": True}

            fake_srv = types.ModuleType("mlx_vlm.server")
            fake_srv.app = "FAKE_APP"  # type: ignore[attr-defined]
            fake_srv.update_runtime_settings = _async_fastapi_endpoint  # type: ignore[attr-defined]
            fake_gen = types.ModuleType("mlx_vlm.server.generation")
            fake_gen.load = orig_gen_load  # type: ignore[attr-defined]
            fake_rt = types.ModuleType("mlx_vlm.server.runtime")
            fake_rt.runtime = types.SimpleNamespace(config=None)  # type: ignore[attr-defined]
            fake_rc = types.ModuleType("mlx_vlm.server.runtime_config")

            class _FakeRC:
                @classmethod
                def from_env(cls) -> dict[str, str]:
                    snap = {
                        "trust": os.environ.get("MLX_TRUST_REMOTE_CODE", ""),
                        "preload": os.environ.get("MLX_VLM_PRELOAD_MODEL", ""),
                        "prefill": os.environ.get("PREFILL_STEP_SIZE", ""),
                    }
                    cfg_refreshes.append(snap)
                    return snap

            fake_rc.RuntimeConfig = _FakeRC  # type: ignore[attr-defined]
            fake_vlm_utils = types.ModuleType("mlx_vlm.utils")
            fake_vlm = types.ModuleType("mlx_vlm")
            fake_vlm.utils = fake_vlm_utils  # type: ignore[attr-defined]
            fake_vlm.server = fake_srv  # type: ignore[attr-defined]
            fake_uvicorn = types.ModuleType("uvicorn")

            def _fake_uvicorn_run(app: object, **kw: object) -> None:
                self.assertEqual(app, "FAKE_APP")
                res = fake_gen.load(str(ckpt), trust_remote_code=True)
                self.assertEqual(res, ("UTQ_M", "UTQ_P"))

            fake_uvicorn.run = _fake_uvicorn_run  # type: ignore[attr-defined]
            fake_pkg = types.SimpleNamespace(
                load=lambda mdir, **kw: utq_calls.append({"mdir": str(mdir), **kw}) or ("UTQ_M", "UTQ_P")
            )
            args = types.SimpleNamespace(
                allowed_origins=None,
                chat_template="",
                use_default_chat_template=False,
                chat_template_args="{}",
                base_dir=None,
                allow_unverified_base=False,
                revision=None,
                materialize_embedding=False,
                trust_remote_code=True,
                prefill_step_size=512,
                host="127.0.0.1",
                log_level="INFO",
            )
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "mlx_vlm": fake_vlm,
                        "mlx_vlm.utils": fake_vlm_utils,
                        "mlx_vlm.server": fake_srv,
                        "mlx_vlm.server.generation": fake_gen,
                        "mlx_vlm.server.runtime": fake_rt,
                        "mlx_vlm.server.runtime_config": fake_rc,
                        "uvicorn": fake_uvicorn,
                    },
                ),
                mock.patch("utq.mlx._vlm_server._pkg", return_value=fake_pkg),
            ):
                rc = run_mlx_vlm_server(args, model_ref=str(ckpt), port=18088)
            self.assertEqual(rc, 0)
            self.assertEqual(len(utq_calls), 1)
            self.assertEqual(utq_calls[0]["backend"], "mlx_vlm")
            self.assertIs(fake_gen.load, orig_gen_load)
            self.assertEqual(cfg_refreshes[0]["trust"], "false")
            self.assertEqual(cfg_refreshes[0]["preload"], str(ckpt))
            self.assertEqual(cfg_refreshes[0]["prefill"], "512")

    def test_vlm_config_and_ple_manifest_containment_and_server_finally_restore(self) -> None:
        from utq.cli.common import _format_missing_dep_error
        from utq.mlx.vlm import load_mlx_vlm_skeleton, read_mlx_raw_config, run_mlx_vlm_server

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            outside = root / "outside"
            outside.mkdir()
            secret_cfg = outside / "secret_config.json"
            secret_cfg.write_text('{"model_type":"qwen4_moe"}\n', encoding="utf-8")
            secret_manifest = outside / "secret_manifest.json"
            secret_manifest.write_text("{}\n", encoding="utf-8")

            mdir = root / "model_dir"
            mdir.mkdir()
            (mdir / "config.json").symlink_to(secret_cfg)
            with self.assertRaisesRegex(ValueError, "escapes"):
                read_mlx_raw_config(mdir, None)

            # Base directory escaping symlink config.json MUST also fail closed (no silent fallback)
            base_dir = root / "base_dir"
            base_dir.mkdir()
            (base_dir / "config.json").symlink_to(secret_cfg)
            mdir_clean = root / "clean_dir"
            mdir_clean.mkdir()
            (mdir_clean / "config.json").write_text('{"model_type":"qwen4_moe"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                read_mlx_raw_config(mdir_clean, base_dir)

            # ple_storage.manifest containment: reject absolute outside path, `..`, and escaping symlink
            fake_vlm_utils = types.ModuleType("mlx_vlm.utils")
            fake_vlm = types.ModuleType("mlx_vlm")
            fake_vlm.utils = fake_vlm_utils  # type: ignore[attr-defined]
            (mdir_clean / "bad_manifest_link.json").symlink_to(secret_manifest)
            with mock.patch.dict(sys.modules, {"mlx_vlm": fake_vlm, "mlx_vlm.utils": fake_vlm_utils}):
                for bad_m in (str(secret_manifest), "../outside/secret_manifest.json", "bad_manifest_link.json"):
                    with self.assertRaises(ValueError):
                        load_mlx_vlm_skeleton(
                            mdir_clean,
                            None,
                            {"model_type": "qwen4_moe", "text_config": {"ple_storage": {"manifest": bad_m}}},
                        )

            # run_mlx_vlm_server MUST restore DEFAULT_MODEL_PATH, load, and runtime.config on exception!
            orig_gen_load = mock.MagicMock(return_value=("ORIG_M", "ORIG_P"))
            orig_rt_cfg = {"orig": True}
            fake_srv = types.ModuleType("mlx_vlm.server")
            fake_srv.app = "FAKE_APP"  # type: ignore[attr-defined]
            fake_srv.DEFAULT_MODEL_PATH = "ORIG_SRV_MODEL"  # type: ignore[attr-defined]
            fake_gen = types.ModuleType("mlx_vlm.server.generation")
            fake_gen.load = orig_gen_load  # type: ignore[attr-defined]
            fake_gen.DEFAULT_MODEL_PATH = "ORIG_GEN_MODEL"  # type: ignore[attr-defined]
            fake_rt = types.ModuleType("mlx_vlm.server.runtime")
            fake_rt.runtime = types.SimpleNamespace(config=orig_rt_cfg)  # type: ignore[attr-defined]
            fake_rc = types.ModuleType("mlx_vlm.server.runtime_config")
            fake_rc.RuntimeConfig = types.SimpleNamespace(from_env=lambda: {"mutated": True})  # type: ignore[attr-defined]
            fake_vlm.server = fake_srv  # type: ignore[attr-defined]
            fake_uvicorn = types.ModuleType("uvicorn")
            fake_uvicorn.run = mock.MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[attr-defined]
            args = types.SimpleNamespace(
                allowed_origins=None,
                chat_template="",
                use_default_chat_template=False,
                chat_template_args="{}",
                base_dir=None,
                allow_unverified_base=False,
                revision=None,
                materialize_embedding=False,
                trust_remote_code=False,
                prefill_step_size=512,
                host="127.0.0.1",
                log_level="INFO",
            )
            sys_mods = {
                "mlx_vlm": fake_vlm,
                "mlx_vlm.utils": fake_vlm_utils,
                "mlx_vlm.server": fake_srv,
                "mlx_vlm.server.generation": fake_gen,
                "mlx_vlm.server.runtime": fake_rt,
                "mlx_vlm.server.runtime_config": fake_rc,
                "uvicorn": fake_uvicorn,
            }
            with mock.patch.dict(sys.modules, sys_mods):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    run_mlx_vlm_server(args, model_ref=str(mdir_clean), port=18089)
            self.assertIs(fake_gen.load, orig_gen_load)
            self.assertEqual(fake_srv.DEFAULT_MODEL_PATH, "ORIG_SRV_MODEL")
            self.assertEqual(fake_gen.DEFAULT_MODEL_PATH, "ORIG_GEN_MODEL")
            self.assertIs(fake_rt.runtime.config, orig_rt_cfg)

            # Originally-absent runtime.config must be deleted on exit
            delattr(fake_rt.runtime, "config")
            with mock.patch.dict(sys.modules, sys_mods):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    run_mlx_vlm_server(args, model_ref=str(mdir_clean), port=18089)
            self.assertFalse(hasattr(fake_rt.runtime, "config"))

            # CLI missing-dep hints for mlx_vlm and mlx
            vlm_msg = _format_missing_dep_error("mlx serve", ModuleNotFoundError("no mlx_vlm", name="mlx_vlm"))
            self.assertIn('pip install "utq[mlx,vlm]"', vlm_msg)
            self.assertIn("Python 3.11+", vlm_msg)
            mlx_msg = _format_missing_dep_error("mlx", ModuleNotFoundError("no mlx", name="mlx"))
            self.assertIn('pip install "utq[mlx]"', mlx_msg)
            self.assertIn("utq[mlx,vlm]", mlx_msg)
            self.assertIn("Python 3.11+", mlx_msg)


if __name__ == "__main__":
    unittest.main()
