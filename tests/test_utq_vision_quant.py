# SPDX-License-Identifier: Apache-2.0
"""CPU fixtures for vision planning, packaging, loading and text evaluation."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from utq.card import render_model_card, summarize_utq_dir
from utq.encode.cuda import get_encoder_source_tag
from utq.eval.ppl import compare_reports
from utq.eval.report import render_comparison_markdown, render_eval_markdown, render_eval_summary
from utq.eval.scoring import build_evaluation_identity, verify_loaded_utq_modules
from utq.pack import (
    TensorWriteSpec, finalize_utq_dir, read_safetensors_header, verify_utq_dir, write_aligned_safetensors_streaming,
)
from utq.vision import (
    VISION_SHARD_NAME, detect_vision_quantization, discover_vision_linear_targets, parse_vision_bpw,
    prune_stale_vision_shard, quantize_vision_tower, validate_vision_plan,
)
from utq.vision.cli_hooks import preflight_finalize_vision
from utq.vision.detect import shard_vision
from utq.vision.runner import verify_vision_source

if __package__:
    from .test_utq_eval import _make_synthetic_report
    from .test_utq_head_embed import _fake_quantize_matrix, _run_cli_inproc, _write_layer0_shard
    from .test_utq_hybrid_core import _FakeQRes
else:
    from test_utq_eval import _make_synthetic_report
    from test_utq_head_embed import _fake_quantize_matrix, _run_cli_inproc, _write_layer0_shard
    from test_utq_hybrid_core import _FakeQRes


TEXT = "model.layers.0.self_attn.o_proj"
VISUAL = "model.visual."
QUERY = VISUAL + "attn.q_proj"
OUTPUT = VISUAL + "proj"
HAS_ML = all(importlib.util.find_spec(k) for k in ("torch", "numpy", "safetensors"))
HAS_HF = HAS_ML and importlib.util.find_spec("transformers") is not None


def source(root, *, visual=True, fill=0, layers=1, extra=None):
    root.mkdir(exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "architectures": ["TinyForConditionalGeneration"], "num_hidden_layers": layers,
        "model_type": "tiny", "hidden_size": 128, "tie_word_embeddings": False,
    }))
    (root / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n")
    (root / "tokenizer.json").write_text("{}")
    weights = {f"model.layers.{i}.self_attn.o_proj.weight": ("BF16", [32, 128]) for i in range(layers)}
    weights.update(extra or {})
    if visual:
        weights.update({
            QUERY + ".weight": ("F16", [33, 65]),
            QUERY + ".bias": ("F16", [33]),
            OUTPUT + ".weight": ("F32", [32, 128]),
            VISUAL + "norm.weight": ("F32", [128]),
            VISUAL + "patch_embed.weight": ("BF16", [8, 3, 2, 2]),
            VISUAL + "pos_embed.weight": ("BF16", [16, 128]),
        })
    specs = []
    for name, (dtype, shape) in weights.items():
        size = math.prod(shape) * (4 if dtype == "F32" else 2)
        data = bytes([fill if name == QUERY + ".weight" else 1]) * size
        specs.append(TensorWriteSpec(name, dtype, shape, data))
    write_aligned_safetensors_streaming(root / "model.safetensors", specs)


def read_bytes(path, key):
    header, start, _ = read_safetensors_header(path)
    lo, hi = header[key]["data_offsets"]
    return path.read_bytes()[start + lo:start + hi]


@contextmanager
def cpu_encoders():
    """Exercise the regular decoder, auxiliary and vision runners with synthetic CPU results."""
    from utq.embed_head import quantize_embed_and_lm_head
    from utq.pipeline import runner

    def encode(**kw):
        return _FakeQRes(list(kw["tgt"].weight.shape), kw["t_rx2"], kw["t_cid"]), None

    def auxiliary(**kw):
        for name in ("so_path", "metal_dylib", "metal_shader"):
            kw.pop(name, None)
        return quantize_embed_and_lm_head(**kw, _quantize_fn=_fake_quantize_matrix)

    def vision(**kw):
        return quantize_vision_tower(**kw, _quantize_fn=_fake_quantize_matrix)

    with mock.patch.object(runner, "_resolve_quantize_backend", return_value=("metal", [0])), \
            mock.patch("utq.pipeline.config._resolve_quantize_backend", return_value=("metal", [0])), \
            mock.patch.object(runner, "ensure_libutq_metal_enc", return_value=(None, None)), \
            mock.patch.object(runner, "UtqMetalEncoder") as encoder, \
            mock.patch.object(runner, "encode_pipeline_target", encode), \
            mock.patch("utq.embed_head.quantize_embed_and_lm_head", auxiliary), \
            mock.patch("utq.vision.cli_hooks.quantize_vision_tower", vision):
        encoder.return_value.__enter__.return_value.torch_device = "cpu"
        yield


class VisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.out = self.root / "out"
        source(self.base)

    def cli(self, *argv, ok=True):
        rc, out, err = _run_cli_inproc(list(map(str, argv)))
        self.assertEqual(rc == 0, ok, (rc, out, err))
        return out if ok else err + out

    def encode(self, bpw=4, **kwargs):
        return quantize_vision_tower(model_dir=self.base, out_dir=self.out, vision_bpw=bpw,
                                     _quantize_fn=_fake_quantize_matrix, **kwargs)

    def decoder(self, dest):
        dest.mkdir(exist_ok=True)
        _write_layer0_shard(dest, model_dir=self.base, layer_pfx=TEXT, encoder_tag=get_encoder_source_tag())

    def package(self, mode="complete"):
        self.decoder(self.out)
        self.encode()
        args = {"complete_from" if mode == "complete" else "model_dir": self.base}
        result = finalize_utq_dir(self.out, require_license=True, **args)
        self.assertEqual(result["packaging_mode"], mode)
        self.assertTrue(verify_utq_dir(self.out, strict_utq=True, strict_align=True, verify_hashes=True)["ok"])
        return json.loads((self.out / "utq_config.json").read_text())

    def test_header_only_and_precision(self):
        for i in range(2, 17):
            self.assertEqual(parse_vision_bpw(str(i / 2)), i)
        for bad in (True, False, "nan", "inf", 0, 8.5, 2.3, "1.50000001", ""):
            with self.assertRaisesRegex(ValueError, "--vision-bpw"):
                parse_vision_bpw(bad)
        with self.assertRaisesRegex(ValueError, "codebook"):
            validate_vision_plan(self.base, "4.5", cb_id=0)
        with mock.patch("utq.vision.plan.tensor_weight_content_fingerprint", side_effect=AssertionError):
            plan = validate_vision_plan(self.base, 4)
            self.assertEqual([t.prefix for t in plan.targets], [QUERY, OUTPUT])
            self.assertEqual(plan.codebook_id, 2)
            source(self.base, fill=2)
            self.assertEqual(validate_vision_plan(self.base, 4), plan)
        script = """import sys
sys.path.insert(0, 'python')
from utq.vision.plan import validate_vision_plan
assert len(validate_vision_plan(sys.argv[1], '3').targets) == 2
assert not set(sys.modules).intersection({'torch', 'numpy', 'safetensors'})
"""
        subprocess.run([sys.executable, "-S", "-B", "-c", script, str(self.base)], check=True,
                       cwd=Path(__file__).resolve().parents[1])

    def test_exclusions_and_dtypes(self):
        rejected = (
            "tile_embedding", "token_type_embeddings", "attn.rel_pos_bias", "patch_embed", "Position_Embedding",
            "norm", "pos_embed", "cls_token", "ln_1", "query_tokens", "latents", "LOGIT_SCALE", "temperature",
            "pos_embeds.0", "embeddings.1", "norms.0", "gate.0", "router.0.1",
            "gate", "Router", "lookup", "rel_pos_table", "class_embedding", "mlp.norm1", "pre_norm",
        )
        projections = (
            "gate_proj", "gate_up_proj", "up_proj", "down_proj", "q_proj", "v_proj", "k_proj", "o_proj", "qkv",
            "proj", "fc1", "fc2", "linear_fc1", "linear_fc2", "mlp.0", "mlp.2",
            "patch_embed.proj", "post_LayerNorm.linear",
        )
        phi = "model.vision_embed_tokens.img_processor.vision_model.encoder.layers.0.self_attn.q_proj"
        weights = {VISUAL + k + ".weight": ("BF16", [32, 128]) for k in rejected + projections}
        weights[phi + ".weight"] = ("BF16", [32, 128])
        for prefix in ("model.layers", "model.language_model.layers", "language_model.model.layers", "layers"):
            weights[prefix + ".0.visual.proj.weight"] = ("F16", [32, 128])
        weights.update({
            VISUAL + "tiny.weight": ("BF16", [1, 1]), VISUAL + "wide.weight": ("F16", [1, 128]),
            VISUAL + "narrow.weight": ("F16", [128, 31]), VISUAL + "conv.weight": ("F16", [32, 32, 32]),
            VISUAL + "int.weight": ("I8", [32, 128]), VISUAL + "empty.weight": ("F16", [0, 32]),
        })
        specs = [TensorWriteSpec(key, dtype, shape, bytes(math.prod(shape) * (1 if dtype == "I8" else 2)))
                 for key, (dtype, shape) in weights.items()]
        write_aligned_safetensors_streaming(self.base / "model.safetensors", specs)
        targets = discover_vision_linear_targets(self.base)
        self.assertEqual({t.prefix for t in targets}, {VISUAL + name for name in projections} | {phi})

    def test_attention_output_discovery(self):
        pooled = "vision_model.head.attention"
        block = VISUAL + "resblocks.0.attn"
        linear = VISUAL + "self_attn"
        keys = (
            pooled + ".in_proj_weight", pooled + ".out_proj.weight",
            block + ".q_proj_weight", block + ".out_proj.weight",
            linear + ".q_proj.weight", linear + ".out_proj.weight",
        )
        source(self.base, visual=False, extra={k: ("F16", [128, 128]) for k in keys})
        self.assertEqual({t.key for t in discover_vision_linear_targets(self.base)},
                         {linear + ".q_proj.weight", linear + ".out_proj.weight"})

    def test_inspect_visual_name_inside_text_layer(self):
        key = "model.layers.0.visual.proj.weight"
        source(self.base, visual=False, extra={key: ("BF16", [32, 128])})
        self.decoder(self.out)
        finalize_utq_dir(self.out, complete_from=self.base)
        self.assertNotIn("Vision:", self.cli("inspect", self.out))
        info = json.loads(self.cli("inspect", self.out, "--json"))
        self.assertEqual(info["active_bytes_breakdown"]["dense_bf16_bytes"], 32 * 128 * 2)

    def test_visual_name_inside_text_layer(self):
        prefix = "model.layers.0.visual.proj"
        source(self.base, extra={prefix + ".weight": ("BF16", [32, 128])})
        self.out.mkdir()
        _write_layer0_shard(self.out, model_dir=self.base, layer_pfx=prefix, encoder_tag=get_encoder_source_tag())
        shard = self.out / "model-utq-L000.safetensors"
        vision, has_visual = shard_vision(shard, read_safetensors_header(shard)[0]["__metadata__"])
        self.assertFalse(has_visual)
        self.assertFalse(vision["vision_quantized"])
        preflight_finalize_vision(self.out, self.base, complete=True, exclude_prefixes=[VISUAL])
        finalize_utq_dir(self.out, complete_from=self.base, expected_prefixes={0: [prefix]})
        self.assertEqual(detect_vision_quantization(self.out)["eval_scope"], "text_only")
        summary = summarize_utq_dir(self.out)
        self.assertEqual(summary["n_text_quantized_tensors"], 1)
        self.assertEqual(summary["avg_quant_bpw"], 3.5)

    def test_preflight(self):
        for command in ("convert", "quantize"):
            source(self.base)
            args = [command, self.base, "-o", self.out, "-b", "3", "--allow-rtn-fallback"]
            if command == "convert":
                args += ["--dry-run"]
                info = json.loads(self.cli(*args, "--vision-bpw", "4.5", "--exclude-prefix", "mtp.", "--json"))
                self.assertEqual(info["vision_tensor_count"], 2)
                self.assertEqual(info["vision_bpw"], 4.5)
                self.assertFalse(info["preflight"]["hard_check_reliable"])
            self.assertIn("--vision-bpw", self.cli(*args, "--vision-bpw", "1.1", ok=False))
            self.assertIn("--exclude-prefix", self.cli(*args, "--vision-bpw", 4, "--exclude-prefix", VISUAL, ok=False))
            source(self.base, visual=False)
            self.assertIn("no eligible 2D visual linear weights", self.cli(*args, "--vision-bpw", 4, ok=False))
            self.assertFalse(self.out.exists())

    def test_convert_rejects_visual_exclusions_before_encoding(self):
        block = VISUAL + "blocks.0."
        source(self.base, extra={block + "proj.weight": ("F16", [32, 128])})
        args = ["convert", self.base, "-o", self.out, "-b", "3", "--vision-bpw", 4, "--allow-rtn-fallback"]
        for prefix in (block, VISUAL + "norm.", VISUAL + "patch_embed.", QUERY + ".bias"):
            with self.subTest(prefix=prefix):
                error = self.cli(*args, "--exclude-prefix", "mtp.", "--exclude-prefix", prefix, ok=False)
                self.assertIn("--exclude-prefix omits tensors from the output checkpoint", error)
                self.assertIn("--vision-bpw", error)
                self.assertFalse(self.out.exists())

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_convert_preserves_visual_weights_with_unrelated_exclusion(self):
        block = VISUAL + "blocks.0.proj"
        source(self.base, extra={block + ".weight": ("F16", [32, 128]), "mtp.proj.weight": ("BF16", [32, 128])})
        with cpu_encoders():
            self.cli("convert", self.base, "-o", self.out, "-b", "3", "--vision-bpw", 4, "--device", "cuda:0",
                     "--allow-rtn-fallback", "--exclude-prefix", "mtp.", "--json")
        cfg = json.loads((self.out / "utq_config.json").read_text())
        self.assertEqual(set(cfg["tensors"]), {TEXT, QUERY, OUTPUT, block})
        index = json.loads((self.out / "model.safetensors.index.json").read_text())["weight_map"]
        self.assertNotIn("mtp.proj.weight", index)
        for key in ("norm.weight", "patch_embed.weight", "pos_embed.weight", "attn.q_proj.bias"):
            name = VISUAL + key
            self.assertEqual(read_bytes(self.out / index[name], name),
                             read_bytes(self.base / "model.safetensors", name))
        self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_failed_quantize_preserves_finalized_checkpoint(self):
        self.package()
        before = {p: p.read_bytes() for p in self.out.iterdir() if p.is_file()}
        args = ["quantize", self.base, "-o", self.out, "-b", "3", "--json"]
        with mock.patch("utq.vision.cli_hooks.run_vision") as encode:
            for flags in ([], ["--vision-bpw", 3], ["--hessian-dir", self.root / "missing"]):
                self.assertIn("Hessian", self.cli(*args, *flags, ok=False))
                encode.assert_not_called()
                self.assertEqual({p: p.read_bytes() for p in self.out.iterdir() if p.is_file()}, before)
                self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

        def fail(cfg):
            self.assertFalse((cfg.out_dir / VISION_SHARD_NAME).exists())
            self.assertFalse(list(cfg.out_dir.glob("model-utq-passthrough*.safetensors")))
            raise ValueError("decoder failed")

        with mock.patch("utq.pipeline.quantize_model", side_effect=fail):
            self.assertIn("decoder failed", self.cli(*args, "--allow-rtn-fallback", ok=False))
        self.assertEqual({p: p.read_bytes() for p in self.out.iterdir() if p.is_file()}, before)
        self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_decoder_failure_restores_replaced_vision_weights(self):
        self.package()
        old = (self.out / VISION_SHARD_NAME).read_bytes()

        def fail(cfg):
            self.assertNotEqual(old, (cfg.out_dir / VISION_SHARD_NAME).read_bytes())
            raise ValueError("decoder failed")

        with cpu_encoders(), mock.patch("utq.pipeline.quantize_model", side_effect=fail):
            error = self.cli("quantize", self.base, "-o", self.out, "-b", 3, "--vision-bpw", 3,
                             "--allow-rtn-fallback", ok=False)
        self.assertIn("decoder failed", error)
        self.assertEqual(old, (self.out / VISION_SHARD_NAME).read_bytes())
        self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_sibling_runs_and_full_prune(self):
        source(self.base, layers=3)
        args = ["quantize", self.base, "-o", self.out, "-b", "3", "--allow-rtn-fallback", "--json"]
        shard = self.out / VISION_SHARD_NAME
        with cpu_encoders():
            self.cli(*args, "--layers", 0, "--no-finalize", "--vision-bpw", 4)
            original = shard.read_bytes()
            self.cli(*args, "--layers", "1-2", "--no-finalize")
            self.assertEqual(shard.read_bytes(), original)
            self.assertFalse((self.out / "utq_config.json").exists())
            self.cli(*args, "--no-finalize")
            self.assertEqual(shard.read_bytes(), original)
            self.cli(*args, "--layers", "0-2")
            self.assertEqual(shard.read_bytes(), original)
            self.assertTrue(detect_vision_quantization(self.out)["vision_quantized"])
            self.cli(*args)
        self.assertFalse(shard.exists())
        self.assertFalse(detect_vision_quantization(self.out)["vision_quantized"])
        self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_vision_finalization_prunes_unrequested_auxiliary_shards(self):
        source(self.base, extra={k: ("BF16", [64, 128]) for k in ("model.embed_tokens.weight", "lm_head.weight")})
        args = ["quantize", self.base, "-o", self.out, "-b", "3", "--allow-rtn-fallback", "--vision-bpw", 4, "--json"]
        aux = [self.out / f"model-utq-{name}.safetensors" for name in ("embed", "lm_head")]
        with cpu_encoders():
            self.cli(*args, "--embed-bpw", 4, "--lm-head-bpw", 5)
            self.assertTrue(all(p.exists() for p in aux))
            result = json.loads(self.cli(*args, "--layers", 0))
        self.assertTrue(result["vision"]["resumed"])
        self.assertFalse(any(p.exists() for p in aux))
        self.assertEqual(set(json.loads((self.out / "utq_config.json").read_text())["tensors"]), {TEXT, QUERY, OUTPUT})
        self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_vision_finalization_keeps_decoder_metadata(self):
        args = ["quantize", self.base, "-b", "3", "--allow-rtn-fallback", "--json"]
        plain = self.root / "plain"
        with cpu_encoders():
            self.cli(*args, "-o", plain)
            self.cli(*args, "-o", self.out, "--vision-bpw", 4)
        config, visual = (json.loads((root / "utq_config.json").read_text()) for root in (plain, self.out))
        self.assertTrue(config["copied_metadata"])
        self.assertEqual(config["copied_metadata"], visual["copied_metadata"])
        layer, with_vision = (json.loads((root / "utq_quant_summary.json").read_text())["layers"]["0"]
                              for root in (plain, self.out))
        self.assertEqual(set(layer), set(with_vision))
        for key in ("gpu", "hessian_fingerprint", "hessian_mode", "signs_alias", "tb_fallback_pct"):
            self.assertEqual(layer[key], with_vision[key])
        self.assertGreaterEqual(with_vision["elapsed_s"], 0)
        self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_quantize_plan_inherits_vision_bpw_and_allows_override(self):
        dest = self.root / "converted"
        args = ["quantize", self.base, "-o", self.out, "--plan", dest / "utq_plan.json",
                "--allow-rtn-fallback", "--json"]
        with cpu_encoders():
            self.cli("convert", self.base, "-o", dest, "-b", "3", "--device", "cuda:0", "--vision-bpw", 4,
                     "--allow-rtn-fallback", "--json")
            for flags, bpw in (([], 4), (["--vision-bpw", 3], 3)):
                result = json.loads(self.cli(*args, *flags))
                self.assertEqual(result["vision"]["bpw_x2"], bpw * 2)
                self.assertEqual(detect_vision_quantization(self.out)["vision_avg_bpw"], bpw)

    def test_complete_and_overlay(self):
        for mode in ("overlay", "complete"):
            with self.subTest(mode=mode):
                self.out = self.root / mode
                cfg = self.package(mode)
                vision = detect_vision_quantization(self.out)
                self.assertEqual(vision["vision_shards"], [VISION_SHARD_NAME])
                self.assertEqual(vision["vision_params"], 33 * 65 + 32 * 128)
                self.assertEqual(vision["vision_avg_bpw"], 4.0)
                self.assertEqual(vision["vision_bpw_x2_set"], [8])
                self.assertEqual(set(cfg["tensors"]), {TEXT, QUERY, OUTPUT})
                hdr, start, _ = read_safetensors_header(self.out / VISION_SHARD_NAME)
                self.assertEqual(start % 16384, 0)
                meta = hdr["__metadata__"]
                self.assertEqual(meta["utq_role"], "vision")
                self.assertEqual(meta["hessian_mode"], "identity")
                self.assertNotIn("weight_content_fp", meta)
                self.assertEqual(len(meta["vision_weights_sha256"]), 64)
                self.assertTrue(self.encode()["resumed"])
                if mode == "complete":
                    index = json.loads((self.out / "model.safetensors.index.json").read_text())["weight_map"]
                    self.assertNotIn(QUERY + ".weight", index)
                    for key in ("norm.weight", "patch_embed.weight", "pos_embed.weight", "attn.q_proj.bias"):
                        name = VISUAL + key
                        self.assertEqual(read_bytes(self.out / index[name], name),
                                         read_bytes(self.base / "model.safetensors", name))
                    removed = prune_stale_vision_shard(self.out)
                    self.assertIn(VISION_SHARD_NAME, removed)
                    self.assertIn(index[VISUAL + "norm.weight"], removed)
                    self.assertTrue((self.out / "model-utq-L000.safetensors").exists())
                    self.assertEqual(prune_stale_vision_shard(self.out), [])

    def test_finalize_visual_exclusions(self):
        source(self.base, extra={"mtp.proj.weight": ("BF16", [32, 128])})
        self.decoder(self.out)
        self.encode()
        args = ["finalize", self.out, "--base-dir", self.base]
        for prefix in (VISUAL, VISUAL + "norm.", QUERY + ".bias"):
            with self.subTest(prefix=prefix):
                extra = [] if prefix == VISUAL else ["--exclude-prefix", "mtp."]
                error = self.cli(*args, *extra, "--exclude-prefix", prefix, ok=False)
                self.assertIn("--exclude-prefix cannot omit visual weights", error)
                self.assertFalse((self.out / "utq_config.json").exists())
        self.cli(*args, "--exclude-prefix", "mtp.")
        index = json.loads((self.out / "model.safetensors.index.json").read_text())["weight_map"]
        self.assertNotIn("mtp.proj.weight", index)
        self.assertIn(QUERY + ".bias", index)
        self.assertIn(QUERY + ".trellis", index)
        self.assertTrue(verify_utq_dir(self.out, verify_hashes=True)["ok"])

        plain = self.root / "plain"
        self.decoder(plain)
        self.cli("finalize", plain, "--base-dir", self.base, "--exclude-prefix", VISUAL)
        index = json.loads((plain / "model.safetensors.index.json").read_text())["weight_map"]
        self.assertFalse(any(k.startswith(VISUAL) for k in index))
        self.assertIn("mtp.proj.weight", index)
        self.assertTrue(verify_utq_dir(plain, verify_hashes=True)["ok"])

    def test_finalize_finds_vision_in_renamed_shard(self):
        self.decoder(self.out)
        self.encode()
        (self.out / VISION_SHARD_NAME).rename(self.out / "other.safetensors")
        error = self.cli("finalize", self.out, "--base-dir", self.base, "--exclude-prefix", VISUAL, ok=False)
        self.assertIn("--exclude-prefix cannot omit visual weights", error)

    def test_finalize_overlay_preserves_visual_sources(self):
        self.decoder(self.out)
        self.encode()
        self.cli("finalize", self.out, "--base-dir", self.base, "--mode", "overlay", "--exclude-prefix", VISUAL)
        self.assertEqual(verify_utq_dir(self.out, verify_hashes=True)["packaging_mode"], "overlay")

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_partial_quantize_rechecks_preserved_vision_before_encoding(self):
        self.package()
        before = {p.name: p.read_bytes() for p in self.out.iterdir() if p.is_file()}
        source(self.base, fill=3)
        with mock.patch("utq.pipeline.quantize_model") as decoder:
            error = self.cli("quantize", self.base, "-o", self.out, "-b", 3, "--layers", 0,
                             "--allow-rtn-fallback", ok=False)
            self.assertIn("inconsistent vision shard provenance", error)
            decoder.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir() if p.is_file()}, before)

    def test_resume_and_pre_finalize_content_guard(self):
        first = self.encode()
        self.assertFalse(first["resumed"])
        self.assertTrue(self.encode()["resumed"])
        source(self.base, fill=3)
        with self.assertRaisesRegex(ValueError, "provenance"):
            verify_vision_source(self.out, self.base)
        self.assertIn("provenance", self.cli("finalize", self.out, "--base-dir", self.base, ok=False))
        changed = self.encode()
        self.assertFalse(changed["resumed"])
        self.assertNotEqual(first["vision_weights_sha256"], changed["vision_weights_sha256"])
        self.assertFalse(self.encode(3)["resumed"])
        self.assertFalse(self.encode(3, seed=2)["resumed"])
        self.assertFalse(self.encode(3, seed=2, encoder_tag="changed")["resumed"])
        self.assertFalse(self.encode(3, seed=2, encoder_tag="changed", model_fingerprint="other")["resumed"])
        self.assertFalse(self.encode(3, exclude_prefixes=[QUERY])["resumed"])
        self.assertTrue(self.encode(3, exclude_prefixes=[QUERY])["resumed"])
        (self.out / VISION_SHARD_NAME).write_bytes(b"broken")
        self.assertFalse(self.encode(3, exclude_prefixes=[QUERY])["resumed"])

    def test_card_inspect_doctor(self):
        self.package()
        summary = summarize_utq_dir(self.out)
        vision = detect_vision_quantization(self.out)
        self.assertEqual(summary["vision_quantization"], vision)
        self.assertEqual(summary["n_text_quantized_tensors"], 1)
        self.assertEqual(summary["n_vision_quantized_tensors"], 2)
        self.assertEqual(summary["avg_quant_bpw"], 3.5)
        card = render_model_card(summary, repo_id="example/tiny")
        self.assertIn("Vision Quantization", card)
        self.assertIn("Text-only KL/PPL", card)
        for command, path in (("inspect", self.out), ("inspect", self.out / VISION_SHARD_NAME), ("doctor", self.out)):
            opts = ["--mac-ram-gib", "48"] if command == "doctor" else []
            result = json.loads(self.cli(command, path, *opts, "--json"))
            self.assertEqual(result.get("model_profile", result)["vision_quantization"], vision)
            self.assertIn("Vision encoder quantized", self.cli(command, path, *opts))

    def test_text_only_and_unquantized_vision_labels(self):
        for visual in (True, False):
            source(self.base, visual=visual, extra={"model.norm.weight": ("BF16", [128])})
            dest = self.root / str(visual)
            self.decoder(dest)
            finalize_utq_dir(dest, complete_from=self.base)
            for command, path, flags in (("inspect", dest, []), ("doctor", dest, ["--mac-ram-gib", 48]),
                                         ("inspect", self.base / "model.safetensors", [])):
                with self.subTest(visual=visual, command=command, path=path):
                    self.assertEqual("No quantized vision tensors" in self.cli(command, path, *flags), visual)
            self.assertNotIn("No quantized vision tensors", self.cli("inspect", dest / "model-utq-L000.safetensors"))

    def test_nullable_vision_metadata_and_tensor_labels(self):
        report = self.report(4)
        report["vision_quantization"] = None
        for render in (render_eval_markdown, render_eval_summary):
            self.assertIn("1 tensor, 4.00 bpw", render(report))
            self.assertNotIn("1 tensors", render(report))
        result = compare_reports(report, self.report(4), n_bootstrap=5)
        self.assertFalse(result["vision_quantization"]["mismatch"])
        result["vision_quantization"] = None
        self.assertNotIn("Vision encoder quantized", render_comparison_markdown(result))
        self.package()
        summary = summarize_utq_dir(self.out)
        self.assertIn("1 quantized tensor (", render_model_card(summary, repo_id="example/tiny"))
        summary["vision_quantization"] = None
        self.assertNotIn("Vision Quantization", render_model_card(summary, repo_id="example/tiny"))

    def report(self, bpw):
        cfg = {"tensors": {QUERY: {"orig_shape": [33, 65], "bpw_x2": bpw * 2}}} if bpw else {}
        identity = build_evaluation_identity(
            utq_cfg=cfg, active_ple_dtype="none", teacher="teacher", teacher_revision=None,
            cached_manifests={"panel": {"lm_head": {"weight_fp32_sha256": "1" * 64}}},
            track_reports={"panel": {"panel_sha256": "a" * 64}}, utq_config_sha256=None, cuda_runtime_sha256=None,
            engine_kind="utq_hf_materialized", fp32_lm_head=True, enable_thinking=False, add_bos=None,
        )
        report = _make_synthetic_report(str(bpw), [(str(i), "code", 12, 0.01, 0.02, 10, 5, 1) for i in range(12)])
        report.update(evaluation_identity=identity, vision_quantization=identity["vision_quantization"],
                      eval_scope=identity["eval_scope"])
        return report

    def test_identity_and_compare(self):
        a, b, c = self.report(4), self.report(None), self.report(3)
        self.assertNotEqual(a["evaluation_identity"]["identity_sha256"], b["evaluation_identity"]["identity_sha256"])
        self.assertEqual(a["eval_scope"], "text_only_vision_untested")
        self.assertEqual(b["eval_scope"], "text_only")
        for render in (render_eval_summary, render_eval_markdown):
            self.assertIn("text-only evaluation", render(a))
            self.assertIn("4.00 bpw", render(a))
            self.assertNotIn("vision encoder", render(b))
        for other in (b, c):
            with self.assertRaisesRegex(ValueError, "--allow-vision-mismatch"):
                compare_reports(a, other, n_bootstrap=5)
            result = compare_reports(a, other, allow_vision_mismatch=True, n_bootstrap=5)
            self.assertTrue(result["vision_quantization"]["mismatch"])
            self.assertIn("footprints", render_comparison_markdown(result))
            compare_reports(a, other, allow_teacher_mismatch=True, n_bootstrap=5)
        self.assertFalse(compare_reports(a, a, n_bootstrap=5)["vision_quantization"]["mismatch"])
        paths = [self.root / "a.json", self.root / "b.json"]
        for path, report in zip(paths, [a, b]):
            path.write_text(json.dumps(report))
        result = json.loads(self.cli("compare", *paths, "--allow-vision-mismatch", "--bootstrap", 5, "--json"))
        self.assertTrue(result["vision_quantization"]["mismatch"])
        b["evaluation_identity"]["teacher"] = "different"
        with self.assertRaisesRegex(ValueError, "identity_sha256"):
            compare_reports(a, b, allow_vision_mismatch=True, n_bootstrap=5)

    @unittest.skipUnless(HAS_HF, "requires torch, transformers, numpy and safetensors")
    def test_hf_skeletons(self):
        import torch.nn as nn

        from utq.hf import UTQLinear, load

        cfg = self.package()
        for text_only, embedding in ((False, False), (True, False), (False, True)):
            model = nn.Module()
            model.model = nn.Module()
            model.model.layers = nn.ModuleList([nn.Module()])
            model.model.layers[0].self_attn = nn.Module()
            model.model.layers[0].self_attn.o_proj = nn.Linear(128, 32, bias=False)
            if not text_only:
                visual = model.model.visual = nn.Module()
                visual.attn = nn.Module()
                visual.attn.q_proj = nn.Linear(65, 33)
                visual.proj = nn.Embedding(32, 128) if embedding else nn.Linear(128, 32, bias=False)
                visual.norm = nn.LayerNorm(128, bias=False)
                visual.patch_embed = nn.Conv2d(3, 8, 2, bias=False)
                visual.pos_embed = nn.Embedding(16, 128)
            with mock.patch("utq.hf.loader._build_empty_skeleton", return_value=model), \
                    mock.patch("utq.hf.loader._load_hf_config", return_value=SimpleNamespace()):
                if embedding:
                    with self.assertRaisesRegex(ValueError, "dense.*nn.Embedding"):
                        load(self.out, device="cpu", text_only=False, return_tokenizer=False)
                    self.assertIsInstance(visual.proj, nn.Embedding)
                    continue
                loaded = load(self.out, device="cpu", text_only=text_only, return_tokenizer=False)
            self.assertIsInstance(loaded.model.layers[0].self_attn.o_proj, UTQLinear)
            if not text_only:
                self.assertIsInstance(loaded.model.visual.attn.q_proj, UTQLinear)
                self.assertIsInstance(loaded.model.visual.proj, UTQLinear)
            self.assertEqual(verify_loaded_utq_modules(loaded, cfg)["utq_linear_modules"], 1 if text_only else 3)

    @unittest.skipUnless(HAS_HF, "requires torch, transformers, numpy and safetensors")
    def test_hf_attention_output_projection(self):
        import torch.nn as nn

        from utq.hf import UTQLinear, load

        key = VISUAL + "self_attn.out_proj.weight"
        source(self.base, visual=False, extra={key: ("F32", [128, 128]), "model.norm.weight": ("F32", [128])})
        self.package()
        for case in ("mha", "mha_with_linear", "special_linear", "linear"):
            model = nn.Module()
            model.model = nn.Module()
            model.model.norm = nn.LayerNorm(128, bias=False)
            model.model.layers = nn.ModuleList([nn.Module()])
            model.model.layers[0].self_attn = nn.Module()
            model.model.layers[0].self_attn.o_proj = nn.Linear(128, 32, bias=False)
            model.model.visual = nn.Module()
            attn = nn.MultiheadAttention(128, 4, bias=False) if case.startswith("mha") else nn.Module()
            model.model.visual.self_attn = attn
            if case == "special_linear":
                attn.out_proj = nn.modules.linear.NonDynamicallyQuantizableLinear(128, 128, bias=False)
            elif case != "mha":
                attn.out_proj = nn.Linear(128, 128, bias=False)
            original = attn.out_proj
            with self.subTest(case=case), mock.patch("utq.hf.loader._build_empty_skeleton", return_value=model), \
                    mock.patch("utq.hf.loader._load_hf_config", return_value=SimpleNamespace()):
                if case == "linear":
                    load(self.out, device="cpu", text_only=False, return_tokenizer=False)
                    self.assertIsInstance(attn.out_proj, UTQLinear)
                else:
                    with self.assertRaisesRegex(ValueError, "MultiheadAttention.*out_proj.weight"):
                        load(self.out, device="cpu", text_only=False, return_tokenizer=False)
                    self.assertIs(attn.out_proj, original)

    def test_vllm_completeness(self):
        from utq.vllm.compat import _record_utq_layer_loaded_impl, _UTQLoadState

        tensors = self.package()["tensors"]
        for prefixes in ([TEXT], [TEXT, QUERY, OUTPUT], [TEXT, QUERY]):
            state = _UTQLoadState(expected_utq_layers=1, stream_completed=True)
            cfg = SimpleNamespace(tensors=tensors, _state=lambda: state)
            specs = [(k, tensors[k]) for k in prefixes]
            if len(prefixes) == 2:
                with self.assertRaisesRegex(ValueError, "never loaded"):
                    _record_utq_layer_loaded_impl(cfg, specs)
            else:
                _record_utq_layer_loaded_impl(cfg, specs)
                self.assertTrue(state.completeness_verified)

    @unittest.skipUnless(HAS_HF, "requires optional conversion dependencies")
    def test_convert_routes_quantize_and_replay(self):
        def decoder(cfg):
            self.assertFalse(cfg.finalize)
            if hasattr(cfg, "out_dir"):
                self.decoder(cfg.out_dir)
            elif not cfg.hessians_only:
                self.decoder(next(iter(cfg.out_dirs.values())))
            return {"encoded_layers": 1, "backend": "cuda", "gpus": [0]}

        def vision(**kwargs):
            return quantize_vision_tower(**kwargs, _quantize_fn=_fake_quantize_matrix)

        corpus = self.root / "cal.txt"
        corpus.write_text("Example.\n")
        with mock.patch("utq.pipeline.quantize_model", side_effect=decoder), \
                mock.patch("utq.calibrate.run_calibration", side_effect=decoder), \
                mock.patch("utq.vision.cli_hooks.quantize_vision_tower", side_effect=vision):
            for route, flags in [
                ("inline", ["--corpus", corpus]),
                ("two_step", ["--corpus", corpus, "--save-hessians-dir", self.root / "hess"]),
                ("pre_captured", ["--allow-rtn-fallback"]),
            ]:
                with self.subTest(route=route):
                    dest = self.root / route
                    args = ["convert", self.base, "-o", dest, "-b", "3.5", "--device", "cuda:0", "--json"]
                    result = json.loads(self.cli(*args, *flags, "--vision-bpw", 4))
                    self.assertTrue((dest / VISION_SHARD_NAME).exists())
                    self.assertTrue(detect_vision_quantization(dest)["vision_quantized"])
                    self.assertEqual(result["route"], route)
                    plan = json.loads((dest / "utq_plan.json").read_text())
                    self.assertEqual(float(plan["convert_params"]["vision_bpw"]), 4)
                    self.assertEqual(set(plan["layers"]), {"0"})
            plan_path = self.root / "pre_captured" / "utq_plan.json"
            from utq.cli.toml_config import write_plan_file

            toml = self.root / "plan.toml"
            write_plan_file(toml, json.loads(plan_path.read_text()))
            for opt, path in (("--plan", plan_path), ("--config", toml)):
                preview = self.cli("convert", self.base, "-o", self.out, opt, path,
                                   "--dry-run", "--allow-rtn-fallback", "--json")
                self.assertEqual(json.loads(preview)["vision_bpw"], 4)
            self.cli("convert", self.base, "-o", self.root / "inline", "-b", "3.5",
                     "--device", "cuda:0", "--allow-rtn-fallback", "--json")
            self.assertFalse((self.root / "inline" / VISION_SHARD_NAME).exists())
            self.assertFalse(detect_vision_quantization(self.root / "inline")["vision_quantized"])

    @unittest.skipUnless(HAS_ML, "requires torch and safetensors")
    def test_real_weight_and_sign_inputs(self):
        import torch

        from utq._core.shard import derive_aux_su_seed
        from utq.encode.math_ops import make_rademacher_su

        seen = []

        def quantize(enc, weight, hessian, signs, **kw):
            prefix = (QUERY, OUTPUT)[len(seen)]
            seen.append(prefix)
            self.assertIsNone(hessian)
            self.assertEqual(weight.dtype, torch.float32)
            expected = make_rademacher_su(128, derive_aux_su_seed(7, prefix), device="cpu")
            self.assertTrue(torch.equal(signs, expected))
            return _fake_quantize_matrix({"orig_shape": weight.shape, "bpw_x2": kw["rate_x2"],
                                          "codebook_id": kw["cb_id"]}, enc)

        with mock.patch("utq.embed_head.quantize.quantize_aux_matrix", side_effect=quantize):
            quantize_vision_tower(model_dir=self.base, out_dir=self.out, vision_bpw=3, seed=7,
                                  encoder=SimpleNamespace(torch_device="cpu"))
        self.assertEqual(seen, [QUERY, OUTPUT])

    @unittest.skipUnless(HAS_HF, "requires optional evaluation dependencies")
    def test_harness_binds_vision_to_identity(self):
        import torch.nn as nn

        from utq.eval import harness

        self.package()
        track = dict(self.report(4), by_domain={}, by_position_bucket={})
        with mock.patch("utq.hf.load", return_value=nn.Module()), \
                mock.patch.object(harness, "_read_contained_teacher_manifest", return_value={"track": "panel"}), \
                mock.patch.object(harness, "validate_teacher_cache_manifest"), \
                mock.patch.object(harness, "_score_student_against_cache", return_value=track), \
                mock.patch.object(harness, "verify_loaded_utq_modules", return_value={
                    "utq_linear_modules": 1, "utq_moe_modules": 0, "utq_embedding_modules": 0,
                    "tied_lm_head_linear": False, "manifest_tensors_by_kind": {"dense": 1},
                }):
            report = harness.evaluate_utq_checkpoint(model_spec=str(self.out), teacher_cache_dir=self.root,
                                                     device="cpu", fp32_lm_head=False)
        for data in (report, report["evaluation_identity"]):
            self.assertEqual(data["eval_scope"], "text_only_vision_untested")
            self.assertEqual(data["vision_quantization"], detect_vision_quantization(self.out))
