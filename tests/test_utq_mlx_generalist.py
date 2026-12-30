# SPDX-License-Identifier: Apache-2.0
"""Stock MLX projection layouts, strict checkpoint completeness, and oMLX dispatch."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from utq import mlx as plugin
from utq.mlx import omlx
from utq.mlx.fused import fused_destination, validate_fusions
from utq.mlx.module_paths import is_visual_prefix
from utq.mlx.skeleton import _group_moe_triplets, _resolve_mlx_module_path, _resolve_vlm_model_class


class TestGeneralistContracts(unittest.TestCase):
    def test_wrapper_aliases(self):
        wrappers = ("", "model.", "language_model.", "model.language_model.", "language_model.model.")
        for leaf in ("lm_head", "embed_tokens"):
            for wrapper in wrappers:
                dest = wrapper + leaf
                model = {leaf: object()}
                for part in reversed(wrapper.rstrip(".").split(".")):
                    if part:
                        model = {part: model}
                for source in wrappers:
                    self.assertEqual(_resolve_mlx_module_path(model, source + leaf), dest)

    def test_gate_is_attention_only(self):
        for src, dst in (("gate_proj", "output_gate_proj"), ("output_gate_proj", "gate_proj")):
            for parent in ("self_attn", "mlp", "shared_expert", "not_self_attn"):
                model = {"model": {"layers": [{parent: {dst: object()}}]}}
                key = f"model.language_model.layers.0.{parent}.{src}"
                want = f"model.layers.0.self_attn.{dst}" if parent == "self_attn" else None
                self.assertEqual(_resolve_mlx_module_path(model, key), want)

    def test_visual_prefixes(self):
        for prefix in ("vision_encoder", "vision_adapter", "vision_projection", "perception_emb_norm"):
            for wrapper in ("model.", ""):
                self.assertTrue(is_visual_prefix(wrapper + prefix))
                self.assertTrue(is_visual_prefix(wrapper + prefix + ".weight"))
                self.assertFalse(is_visual_prefix(wrapper + prefix + "_other.weight"))
        for source in ("vision_encoder", "vision_tower", "model.vision_tower"):
            for target in ("vision_encoder", "vision_tower", "model.vision_tower"):
                node = {"proj": object()}
                for part in reversed(target.split(".")):
                    node = {part: node}
                self.assertEqual(_resolve_mlx_module_path(node, source + ".proj"), target + ".proj")

    def test_two_matrix_vs_malformed_experts(self):
        def group(*leaves):
            return _group_moe_triplets({f"mlp.experts.{name}": {"kind": "moe"} for name in leaves})

        for pair in (("w1", "w2"), ("up_proj", "down_proj")):
            with self.assertRaisesRegex(NotImplementedError, "2-matrix.*3-matrix.*--scope dense"):
                group(*pair)
        for bad in (("w1",), ("gate_proj", "up_proj"), ("w1", "w3"), ("w1", "up_proj", "w2")):
            with self.assertRaises(ValueError):
                group(*bad)

    def test_partial_and_conflicting_fusions(self):
        for src, dst in (("gate", "gate_up"), ("k", "qkv"), ("g_a", "fbg_a"), ("q_a", "qkv_a")):
            with self.assertRaisesRegex(NotImplementedError, "--exclude-proj.*--scope experts"):
                validate_fusions({src + "_proj": dst + "_proj"}, set())
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            validate_fusions({"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}, {"gate_up_proj"})

    def test_legacy_builtins_only(self):
        seen = []

        def resolve(config, model_path=None):
            seen.append(model_path)
            return SimpleNamespace(__name__="mlx_vlm.models." + config["model_type"]), None

        utils = SimpleNamespace(get_model_and_args=resolve)
        for kind in ("glm5_next", "muse_glimmer", "qwen3_vl_moe"):
            _resolve_vlm_model_class(utils, {"model_type": kind}, Path("."), False)
        for cfg in ({"model_type": "glm5_next", "model_file": "x.py"}, {"model_type": "x.y"}):
            with self.assertRaises(ValueError):
                _resolve_vlm_model_class(utils, cfg, Path("."), True)
        self.assertEqual(seen, [None] * 3)

    def test_stock_omlx_dispatch(self):
        def original(model_name, *, is_vlm):
            raise AssertionError("unexpected upstream dispatch")

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(plugin, "load") as load,
            mock.patch.object(omlx, "_install") as install,
            mock.patch.object(omlx._LOG, "warning") as warn,
            mock.patch.object(omlx, "_matches", return_value=True),
            mock.patch.object(omlx, "env_bool", return_value=True),
        ):
            root = Path(tmp)
            (root / "utq_config.json").write_text("{}")
            for version in ("0.8.5", "0.8.7", "0.8.8", "0.8.9"):
                dispatch = omlx._adapter(version, original)
                for kind in ("qwen3", "glm5_next", "muse_glimmer", "qwen3_vl_moe", None):
                    vlm = kind != "qwen3"
                    (root / "config.json").write_text(json.dumps({"model_type": kind}))
                    load.return_value = (SimpleNamespace(model_type=kind), object())
                    self.assertIs(dispatch(model_name=root, is_vlm=vlm), load.return_value)
                    self.assertEqual(load.call_args.kwargs["backend"], "mlx_vlm" if vlm else "mlx_lm")
                    install.assert_not_called()
                    warn.assert_not_called()
            for kind in ("qwen4_exp", "qwen4_moe"):
                model = SimpleNamespace(config={"model_type": kind})
                load.return_value = (model, object())
                omlx._adapter("0.8.8", original)(root, is_vlm=True)
                install.assert_called_once_with(model)
                install.reset_mock()

    def test_visual_fused_destination_rejected(self):
        model = {
            "model": {"layers": [{"self_attn": {"qkv_proj": object()}}]},
            "vision_tower": {"layers": [{"attn": {"qkv_proj": object()}}]},
            "vision_encoder": {"layers": [{"attn": {"qkv_proj": object()}}]},
        }
        self.assertEqual(
            fused_destination(model, "model.layers.0.self_attn.q_proj"),
            "model.layers.0.self_attn.qkv_proj",
        )
        for prefix in (
            "vision_tower.layers.0.attn.q_proj",
            "vision_encoder.layers.0.attn.k_proj",
            "model.vision_tower.layers.0.attn.v_proj",
        ):
            self.assertIsNone(fused_destination(model, prefix))

    def test_ds41_unverified_omlx_warns(self):
        def original(model_name, *, is_vlm):
            raise AssertionError("unexpected upstream dispatch")

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(omlx._LOG, "warning") as warn,
            mock.patch.object(omlx, "env_bool", return_value=True),
            mock.patch("utq.mlx.omlx_ds41.is_ds41_checkpoint", return_value=True),
            mock.patch("utq.mlx.omlx_ds41.load_omlx_deepseek_v41", return_value=("m", "p")) as load_ds41,
        ):
            root = Path(tmp)
            (root / "utq_config.json").write_text("{}")
            self.assertEqual(omlx._adapter("0.8.6", original)(root, is_vlm=True), ("m", "p"))
            load_ds41.assert_called_once()
            self.assertFalse(load_ds41.call_args.kwargs["fused"])
            warn.assert_called_once()
            self.assertIn("UTQ oMLX fusion disabled", warn.call_args.args[0])


def _config(kind):
    text = dict(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        max_position_embeddings=256,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        num_experts=2,
        num_experts_per_tok=1,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        moe_intermediate_size=128,
        n_shared_experts=1,
        n_routed_experts=2,
        routed_scaling_factor=1.0,
        first_k_dense_replace=0,
        n_group=1,
        topk_group=1,
        kv_lora_rank=128,
        q_lora_rank=64,
        qk_rope_head_dim=32,
        qk_nope_head_dim=32,
        v_head_dim=64,
    )
    if kind not in ("muse_glimmer", "glm5_next"):
        return dict(model_type=kind, dtype="float32", **text)
    vision = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        depth=1,
        num_heads=2,
        patch_size=2,
        image_size=8,
        pos_emb_height=4,
        pos_emb_width=4,
        projection_intermediate_size=64,
        out_hidden_size=128,
    )
    if kind == "glm5_next":
        text.update(
            num_hidden_layers=2,
            first_k_dense_replace=1,
            qk_rope_head_dim=0,
            linear_num_heads=2,
            linear_head_dim=64,
            layer_types=["linear_attention", "full_attention"],
            indexer_types=["shared", "shared"],
            attention_bias=True,
        )
    return dict(
        model_type=kind,
        text_config=text,
        vision_config=vision,
        out_hidden_size=128,
        projector_hidden_size=128,
        dtype="float32",
    )


def _write_packed(path, shapes):
    import mlx.core as mx
    from utq.pack import UTQ_BIT_ORDER, UTQ_FORMAT_VERSION, UTQ_MUL_CONST

    arrays, kinds = {}, {}
    for i, (prefix, shape) in enumerate(shapes.items()):
        *batch, n, k = shape
        n, k = (n + 31) // 32 * 32, (k + 127) // 128 * 128
        kinds[prefix] = "moe" if batch else "embedding" if prefix.endswith("embed_tokens") else "dense"
        arrays[prefix + ".trellis"] = mx.random.randint(0, 2**30, shape=(*batch, n // 32, k // 8, 24), dtype=mx.uint32)
        arrays[prefix + ".scales"] = mx.full((*batch, n), 0.02 * (i + 1))
        arrays[prefix + ".signs"] = mx.random.randint(0, 2**30, shape=(k // 32,), dtype=mx.uint32)
    metadata = dict(
        format="utq.v1",
        format_version=str(UTQ_FORMAT_VERSION),
        min_reader_version="1",
        mul_const=f"0x{UTQ_MUL_CONST:08X}",
        bit_order=UTQ_BIT_ORDER,
        codebook_map_json=json.dumps(dict.fromkeys(shapes, 0)),
        bpw_x2_map_json=json.dumps(dict.fromkeys(shapes, 6)),
        orig_shapes_json=json.dumps(shapes),
        kind_map_json=json.dumps(kinds),
    )
    mx.save_safetensors(str(path), arrays, metadata=metadata)


def _checkpoint(root, cfg, passthrough, shapes):
    import mlx.core as mx
    from utq.pack import finalize_utq_dir

    base, out = root / "base", root / "packed"
    base.mkdir()
    out.mkdir()
    (base / "config.json").write_text(json.dumps(cfg))
    (base / "LICENSE").write_text("Apache-2.0\n")
    (base / "tokenizer.json").write_text("{}")
    mx.save_safetensors(str(base / "model.safetensors"), passthrough)
    # Interleave the projections in reverse order, so groups straddle shard boundaries.
    items = list(reversed(list(shapes.items())))
    for i in range(min(2, len(items))):
        _write_packed(out / f"model-utq-{i}.safetensors", dict(items[i::2]))
    finalize_utq_dir(out, complete_from=base, allow_partial=True)
    return out


@unittest.skipUnless(
    platform.machine() == "arm64"
    and sys.platform == "darwin"
    and all(importlib.util.find_spec(m) for m in ("mlx", "mlx_lm", "mlx_vlm")),
    "Requires Apple Silicon, MLX, mlx-lm and mlx-vlm",
)
class TestTinyStockMLX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx

        if not mx.metal.is_available():
            raise unittest.SkipTest("Metal unavailable")
        # Keep optional PyTorch out of the tokenizer imports in this MLX-only suite.
        hide_torch = "torch" not in sys.modules
        if hide_torch:
            sys.modules["torch"] = None
        try:
            importlib.import_module("mlx_lm.utils")
            importlib.import_module("mlx_vlm.utils")
        finally:
            if hide_torch:
                del sys.modules["torch"]
        # Earlier stdlib mock tests can cache classes closed over a fake mlx.core.
        for module, attr in (
            ("linear", "_UTQ_MLX_LINEAR_CLS"),
            ("linear", "_ORIG_UTQ_LINEAR_CALL"),
            ("embedding", "_UTQ_MLX_EMBEDDING_CLS"),
            ("moe", "_UTQ_MLX_SWITCH_GLU_CLS"),
        ):
            patch = mock.patch(f"utq.mlx.{module}.{attr}", None)
            patch.start()
            cls.addClassCleanup(patch.stop)
        cls.mx = mx

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tokenizer = mock.patch("utq.mlx.loader._load_tokenizer_or_processor", return_value="tokenizer")
        tokenizer.start()
        self.addCleanup(tokenizer.stop)

    def fixture(self, kind):
        from mlx.utils import tree_flatten
        from utq.mlx._loader_helpers import _load_model_skeleton
        from utq.mlx.vlm import load_mlx_vlm_skeleton

        cfg = _config(kind)
        if "vision_config" in cfg:
            model = load_mlx_vlm_skeleton(self.root, None, cfg)[0]
        else:
            model = _load_model_skeleton(self.root, None, None, False, config=cfg)[0]
        return cfg, dict(tree_flatten(model.parameters())), {}

    @staticmethod
    def pack(weights, shapes, path, source=None):
        shapes[source or path] = weights.pop(path + ".weight").shape

    def experts(self, weights, shapes, layer):
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            self.pack(weights, shapes, layer + ".mlp.switch_mlp." + leaf, layer + ".mlp.experts." + leaf)

    def test_direct_qwen3_and_intact_phi3(self):
        for kind, attn, mlp in (("qwen3", "q_proj", "gate_proj"), ("phi3", "qkv_proj", "gate_up_proj")):
            with self.subTest(kind=kind):
                cfg, weights, shapes = self.fixture(kind)
                for path in ("self_attn." + attn, "mlp." + mlp):
                    self.pack(weights, shapes, "model.layers.0." + path)
                root = self.root / kind
                root.mkdir()
                model, _ = plugin.load(_checkpoint(root, cfg, weights, shapes))
                layer = model.model.layers[0]
                self.assertIsInstance(getattr(layer.self_attn, attn), plugin.UTQMLXLinear)
                self.assertIsInstance(getattr(layer.mlp, mlp), plugin.UTQMLXLinear)
                self.assertEqual(model(self.mx.array([[1]])).shape, (1, 1, 64))

    def test_qwen3_moe(self):
        cfg, weights, shapes = self.fixture("qwen3_moe")
        self.experts(weights, shapes, "model.layers.0")
        model, _ = plugin.load(_checkpoint(self.root, cfg, weights, shapes))
        self.assertIsInstance(model.model.layers[0].mlp.switch_mlp, plugin.UTQMLXSwitchGLU)

    def test_partial_phi3_projection_fails_before_sanitize(self):
        cfg, weights, shapes = self.fixture("phi3")
        shapes["model.layers.0.self_attn.q_proj"] = (128, 128)
        with self.assertRaisesRegex(NotImplementedError, "qkv_proj.*--exclude-proj.*--scope experts"):
            plugin.load(_checkpoint(self.root, cfg, weights, shapes))

    def test_fused_dimensions_and_bias(self):
        mx = self.mx
        part = SimpleNamespace(in_features=128, out_features=32)
        for shape in ((64, 127), (65, 128)):
            with self.assertRaisesRegex(ValueError, "shapes"):
                plugin.UTQMLXFusedLinear([part, part], shape)
        with self.assertRaisesRegex(ValueError, "bias"):
            plugin.UTQMLXFusedLinear([part, part], (64, 128), mx.zeros((63,)))

    def test_shared_text_and_vision_checkpoint(self):
        mx = self.mx
        cfg, weights, shapes = self.fixture("muse_glimmer")
        self.pack(weights, shapes, "language_model.model.embed_tokens", "model.language_model.embed_tokens")
        self.pack(weights, shapes, "language_model.lm_head", "model.lm_head")
        self.pack(
            weights,
            shapes,
            "language_model.model.layers.0.self_attn.gate_proj",
            "model.language_model.layers.0.self_attn.output_gate_proj",
        )
        self.pack(weights, shapes, "vision_projection", "model.vision_projection")
        self.pack(weights, shapes, "vision_tower.layers.0.mlp.fc1", "vision_encoder.layers.0.mlp.fc1")
        weights = {"model." + k if is_visual_prefix(k) else k: v for k, v in weights.items()}
        out = _checkpoint(self.root, cfg, weights, shapes)
        if importlib.util.find_spec("omlx") is not None:
            import omlx as stock
            from omlx.utils.model_loading import maybe_load_custom_quantization

            with mock.patch.object(omlx, "_install") as install, mock.patch.object(omlx._LOG, "warning") as warn:
                dispatch = omlx._adapter(stock.__version__, maybe_load_custom_quantization)
                text, _ = dispatch(str(out), is_vlm=False)
                vlm, _ = dispatch(str(out), is_vlm=True)
                install.assert_not_called()
                warn.assert_not_called()
        else:
            text, _ = plugin.load(out, backend="mlx_lm")
            vlm, _ = plugin.load(out, backend="mlx_vlm")
        self.assertIsInstance(vlm.vision_projection, plugin.UTQMLXLinear)
        self.assertIsInstance(vlm.vision_tower.layers[0].mlp.fc1, plugin.UTQMLXLinear)
        self.assertFalse(hasattr(text, "vision_projection"))
        ids = mx.array([[1, 3]])
        language = vlm.language_model
        for lm in (language, text):
            self.assertIsInstance(lm.model.embed_tokens, plugin.UTQMLXEmbedding)
            self.assertIsInstance(lm.lm_head, plugin.UTQMLXLinear)
            self.assertIsInstance(lm.model.layers[0].self_attn.gate_proj, plugin.UTQMLXLinear)
        embeds = text.model.embed_tokens(ids)
        self.assertTrue(mx.array_equal(embeds, language.model.embed_tokens(ids)).item())
        expected = mx.fast.rms_norm(embeds, None, text.model.embed_eps)
        self.assertTrue(mx.array_equal(language.model.embed_norm(embeds), expected).item())
        with mock.patch.object(mx.fast, "rms_norm", wraps=mx.fast.rms_norm) as rms:
            text.model(ids)
            self.assertIsNone(rms.call_args_list[0].args[1])
            self.assertTrue(mx.array_equal(rms.call_args_list[0].args[0], embeds).item())
        self.assertTrue(mx.array_equal(vlm.get_input_embeddings(ids).inputs_embeds, expected).item())

    def test_unresolved_visual_projection_only_skipped_for_text(self):
        cfg, weights, shapes = self.fixture("muse_glimmer")
        self.pack(weights, shapes, "language_model.lm_head")
        shapes["model.vision_adapter.missing"] = (128, 128)
        out = _checkpoint(self.root, cfg, weights, shapes)
        plugin.load(out, backend="mlx_lm")
        with self.assertRaisesRegex(KeyError, "vision_adapter.missing"):
            plugin.load(out, backend="mlx_vlm")

    def test_unexpected_visual_passthrough(self):
        cfg, weights, shapes = self.fixture("muse_glimmer")
        self.pack(weights, shapes, "language_model.lm_head")
        weights["model.perception_emb_norm.weight"] = self.mx.ones((128,))
        out = _checkpoint(self.root, cfg, weights, shapes)
        plugin.load(out, backend="mlx_lm")
        with self.assertRaisesRegex(ValueError, "Unexpected passthrough.*perception_emb_norm"):
            plugin.load(out, backend="mlx_vlm")

    def mla_fixture(self, kind, packed):
        cfg, weights, shapes = self.fixture(kind)
        layer = "language_model.model.layers.1" if kind == "glm5_next" else "model.layers.0"
        self.experts(weights, shapes, layer)
        prefix = layer + ".self_attn."
        weights.pop(prefix + "embed_q.weight")
        weights.pop(prefix + "unembed_out.weight")
        source = prefix.replace("language_model.model.", "model.language_model.") + "kv_b_proj"
        if packed:
            shapes[source] = (192, 128)
        else:
            weights[source + ".weight"] = self.mx.arange(192 * 128, dtype=self.mx.float32).reshape(192, 128)
        return cfg, weights, shapes, source

    def load_mla(self, root, cfg, weights, shapes, source):
        mx = self.mx
        out = _checkpoint(root, cfg, weights, shapes)
        packed = source in shapes
        if packed:
            info = json.loads((out / "utq_config.json").read_text())["tensors"][source]
            data = mx.load(str(out / info["shard"]))
            expected = plugin.dequantize_utq_mlx(
                data[source + ".trellis"],
                data[source + ".scales"],
                data[source + ".signs"],
                codebook_id=0,
                orig_shape=(192, 128),
            )
        else:
            expected = weights[source + ".weight"]
        with mock.patch.object(plugin, "dequantize_utq_mlx", wraps=plugin.dequantize_utq_mlx) as dequant:
            backend = "mlx_vlm" if cfg["model_type"] == "glm5_next" else "mlx_lm"
            model, _ = plugin.load(out, backend=backend)
            self.assertEqual(dequant.call_count, int(packed))
        layers = getattr(model, "language_model", model).model.layers
        self.assertIsInstance(layers[-1].mlp.switch_mlp, plugin.UTQMLXSwitchGLU)
        attn = layers[-1].self_attn
        expected = expected.reshape(2, 96, 128)
        self.assertTrue(mx.array_equal(attn.embed_q.weight, expected[:, :32].swapaxes(1, 2)).item())
        self.assertTrue(mx.array_equal(attn.unembed_out.weight, expected[:, 32:]).item())
        return layers

    def test_mla_and_experts_only(self):
        for kind in ("mistral4", "deepseek_v3", "glm5_next"):
            for packed in (False, True):
                with self.subTest(kind=kind, packed=packed):
                    root = self.root / f"{kind}-{packed}"
                    root.mkdir()
                    self.load_mla(root, *self.mla_fixture(kind, packed))

    def test_mla_rejects_wrong_shape(self):
        cfg, weights, shapes, source = self.mla_fixture("mistral4", True)
        shapes[source] = (191, 128)
        with self.assertRaisesRegex(ValueError, "kv_b_proj shape"):
            plugin.load(_checkpoint(self.root, cfg, weights, shapes))

    def test_glm5_split_fusions_and_decode_blocks(self):
        from mlx_vlm.models.glm5_next.language import DECODE_BLOCK_SIZE, linear

        mx = self.mx
        cfg, weights, shapes, source = self.mla_fixture("glm5_next", True)
        groups = {
            "0.mlp.gate_up_proj": (("gate_proj", 128), ("up_proj", 128)),
            "0.self_attn.qkv_proj": (("q_proj", 128), ("k_proj", 128), ("v_proj", 128)),
            "0.self_attn.fbg_a_proj": (("f_a_proj", 64), ("b_proj", 2), ("g_a_proj", 64)),
            "1.self_attn.qkv_a_proj": (("q_a_proj", 64), ("kv_a_proj_with_mqa", 128)),
            "1.mlp.shared_experts.gate_up_proj": (("gate_proj", 128), ("up_proj", 128)),
        }
        for key, parts in groups.items():
            path = "language_model.model.layers." + key
            weights.pop(path + ".weight")
            parent = path.rsplit(".", 1)[0]
            for leaf, size in parts:
                prefix = parent + "." + leaf
                shapes[prefix.replace("language_model.model.", "model.language_model.")] = (size, 128)
                if key.endswith("fbg_a_proj"):
                    weights[prefix + ".bias"] = mx.full((size,), float(size))
        with mock.patch("utq.mlx.loader._install_ultra_qwen4_decode_stride") as qwen:
            layers = self.load_mla(self.root, cfg, weights, shapes, source)
            qwen.assert_not_called()
        for key, parts in groups.items():
            mod = plugin._get_mlx_submodule(layers, key)
            self.assertIsInstance(mod, plugin.UTQMLXFusedLinear)
            self.assertEqual([part.out_features for part in mod.parts], [size for _, size in parts])
            self.assertTrue(all(isinstance(p, plugin.UTQMLXLinear) for p in mod.parts))
            self.assertFalse(mod.training)
            for tokens in (1, 2, DECODE_BLOCK_SIZE, DECODE_BLOCK_SIZE + 1):
                x = mx.ones((1, tokens, 128))

                def reference(row):
                    y = mx.concatenate([part(row) for part in mod.parts], axis=-1)
                    return y + mod.bias if "bias" in mod else y

                want = (
                    mx.concatenate([reference(x[:, i : i + 1]) for i in range(tokens)], axis=1)
                    if 1 < tokens <= DECODE_BLOCK_SIZE
                    else reference(x)
                )
                self.assertTrue(mx.array_equal(linear(mod, x), want).item(), (key, tokens))
        self.assertEqual(layers[0].self_attn.fbg_a_proj.bias.tolist(), [64.0] * 64 + [2.0] * 2 + [64.0] * 64)
        self.assertTrue(
            mx.array_equal(
                layers[1].self_attn.qkv_a_proj.bias, weights["language_model.model.layers.1.self_attn.qkv_a_proj.bias"]
            ).item()
        )

    def test_mla_vlm_passthrough_preserves_sanitizer(self):
        mx = self.mx
        for kind in ("deepseek_v3", "deepseek_v32", "glm4_moe_lite"):
            with self.subTest(kind=kind):
                root = self.root / f"{kind}-vlm-pt"
                root.mkdir()
                cfg, weights, shapes, source = self.mla_fixture(kind, False)
                out = _checkpoint(root, cfg, weights, shapes)
                model, _ = plugin.load(out, backend="mlx_vlm")
                attn = getattr(model, "language_model", model).model.layers[-1].self_attn
                expected = weights[source + ".weight"].reshape(2, 96, 128)
                self.assertTrue(mx.array_equal(attn.embed_q.weight, expected[:, :32].swapaxes(1, 2)).item())
                self.assertTrue(mx.array_equal(attn.unembed_out.weight, expected[:, 32:]).item())

    def test_mla_post_sanitize_wrapper_alias_fallback(self):
        mx = self.mx
        root = self.root / "ds3-post-absorb"
        root.mkdir()
        cfg, weights, shapes, source = self.mla_fixture("deepseek_v3", False)
        aliased = "model.language_model.layers.0.self_attn.kv_b_proj.weight"
        raw_kv_b = weights.pop(source + ".weight")
        weights[aliased] = raw_kv_b
        out = _checkpoint(root, cfg, weights, shapes)
        with mock.patch(
            "utq.mlx._loader_helpers.sanitize_mlx_vlm_weights", side_effect=lambda _m, _c, _cfg, w: dict(w)
        ):
            model, _ = plugin.load(out, backend="mlx_vlm")
        attn = getattr(model, "language_model", model).model.layers[-1].self_attn
        expected = raw_kv_b.reshape(2, 96, 128)
        self.assertTrue(mx.array_equal(attn.embed_q.weight, expected[:, :32].swapaxes(1, 2)).item())
        self.assertTrue(mx.array_equal(attn.unembed_out.weight, expected[:, 32:]).item())

    def test_fused_linear_tp_not_implemented(self):
        import mlx.nn as nn
        import mlx.nn.layers.distributed as mlx_dist
        from utq.mlx.tp import shard_utq_mlx_model

        part = SimpleNamespace(in_features=128, out_features=32)
        fused = plugin.UTQMLXFusedLinear([part, part], (64, 128))

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = fused

            def shard(self, group):
                self.proj = mlx_dist.shard_linear(self.proj, "all-to-sharded", group=group)

        group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        with self.assertRaisesRegex(NotImplementedError, "UTQMLXFusedLinear"):
            shard_utq_mlx_model(_Model(), group)
