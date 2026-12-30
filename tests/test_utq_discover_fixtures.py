# SPDX-License-Identifier: Apache-2.0
"""Synthetic checkpoint fixtures with explicit golden classifications."""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from utq import cli  # noqa: E402
from utq._core.discovery import discover_targets  # noqa: E402
from utq.discover import (  # noqa: E402
    DISCOVERY_REPORT_SCHEMA, DiscoveryReportError, build_discovery_report, compute_checkpoint_fingerprint,
    discover_tensors,
)

ATTN, DENSE, MOE = "attention", "mlp_dense", "moe_experts"
ROUTER, CONTROL, TIED = "router_or_gate", "control_gate_or_ssm", "tied_embedding"
LOW, SCALE, NORM = "low_rank_factor", "scale_companion", "non_matrix_or_norm"
AUX = "auxiliary_embedding_or_head"
H = (4096, 4096)


def projections(module, names, role, shape=H):
    return {f"{module}.{leaf}.weight": (shape, role) for leaf in names.split()}


def experts(parent="mlp.experts", names="gate_proj up_proj down_proj", ids=(0, 1)):
    rows = {}
    for expert in ids:
        for leaf in names.split():
            shape = (4096, 1024) if leaf in {"w2", "down_proj", "fc2"} else (1024, 4096)
            rows[f"{parent}.{expert}.{leaf}.weight"] = shape, MOE
    return rows


def stacked():
    return {
        "mlp.experts.gate_up_proj": ((8, 2048, 4096), MOE),
        "mlp.experts.down_proj": ((8, 4096, 1024), MOE),
    }


QKV = projections("self_attn", "q_proj k_proj v_proj o_proj", ATTN)
MLP = projections("mlp", "gate_proj up_proj down_proj", DENSE)
GDN = projections("linear_attn", "in_proj_qkv in_proj_z out_proj", ATTN)
MLA = {
    **projections("self_attn", "q_b_proj kv_b_proj o_proj", ATTN),
    "self_attn.q_a_proj.weight": ((1536, 4096), LOW),
    "self_attn.kv_a_proj_with_mqa.weight": ((576, 4096), LOW),
}
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
VOCAB = (128256, 4096)
PER, STACK, TWO = "3matrix_per_expert", "3matrix_stacked", "2matrix_per_expert"


def fixture(label, rows, *, prefix="model.layers", extra=None, cfg=None, params=None, layout=None, error=None):
    golden = {f"{prefix}.0.{key}": value for key, value in rows.items()}
    golden.update(extra or {})
    return label, prefix, golden, cfg or {}, params, layout, error


FIXTURES = [
    fixture("Llama-3 8B", {**QKV, **MLP}, extra={EMBED: (VOCAB, AUX), HEAD: (VOCAB, AUX)},
            cfg={"tie_word_embeddings": False}),
    fixture("Llama-3 1B", QKV, extra={EMBED: (VOCAB, TIED)}, cfg={"tie_word_embeddings": True}),
    fixture("Qwen3 32B", {**QKV, **MLP, "self_attn.q_norm.weight": ((128,), NORM),
                          "self_attn.k_norm.weight": ((128,), NORM)}),
    fixture("Qwen3 MoE", {**experts(), "mlp.gate.weight": ((2, 4096), ROUTER)}, layout=PER),
    fixture("Qwen3.5", {**GDN, **stacked(), "linear_attn.in_proj_a.weight": ((64, 4096), CONTROL),
                        "linear_attn.in_proj_b.weight": ((64, 4096), CONTROL),
                        "linear_attn.A_log": ((64,), CONTROL), "linear_attn.dt_bias": ((64,), CONTROL),
                        "linear_attn.conv1d.weight": ((4096, 1, 4), CONTROL)}, layout=STACK),
    fixture("Qwen4", {**GDN, **stacked(), "mlp.shared_expert_gate.weight": ((1, 4096), ROUTER),
                      **projections("mlp.shared_expert", "gate_proj up_proj down_proj", DENSE),
                      "ple_proj.weight": (H, "auxiliary_ple")}, prefix="model.language_model.layers", layout=STACK,
            extra={"visual.blocks.0.attn.qkv.weight": (H, "auxiliary_vision"),
                   "mtp.layers.0.mlp.down_proj.weight": (H, "auxiliary_mtp")}),
    fixture("Mixtral", {**experts("block_sparse_moe.experts", "w1 w2 w3"),
                        "block_sparse_moe.gate.weight": ((2, 4096), ROUTER)}, layout=PER),
    fixture("DeepSeek-V3", {**MLA, **experts(), "mlp.gate.e_score_correction_bias": ((2,), ROUTER),
                            "self_attn.q_b_proj.weight": (H, ATTN, "F8_E4M3"),
                            "self_attn.q_b_proj.weight_scale_inv": ((32, 32), SCALE, "F32")},
            cfg={"q_lora_rank": 1536, "kv_lora_rank": 512}, layout=PER),
    fixture("GLM-5.3-Flash", {**MLA, "self_attn.kv_a_proj.weight": (H, LOW), **experts()}, layout=PER),
    fixture("Phi-3", {**projections("self_attn", "qkv_proj o_proj", ATTN),
                      **projections("mlp", "gate_up_proj down_proj", DENSE)}),
    fixture("Gemma-2", MLP, extra={EMBED: (VOCAB, TIED)}),
    fixture("Gemma-3 VLM", QKV, prefix="language_model.model.layers",
            extra={"vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight": (H, "auxiliary_vision")}),
    fixture("NemoChonk", experts("mlp.experts", "up_proj down_proj"), layout=TWO),
    fixture("Mistral-5 consolidated", {**experts("experts", "w1 w2"), "attention.wq.weight": (H, ATTN)},
            prefix="layers", params={"n_layers": 1, "moe": {"num_experts": 2}}, layout=TWO),
    fixture("GPT-OSS", {**stacked(), "mlp.router.weight": ((8, 4096), ROUTER)}, layout=STACK),
    fixture("GPT-2", {**projections("attn", "c_attn c_proj", ATTN), **projections("mlp", "c_fc c_proj", DENSE)},
            prefix="transformer.h", extra={"transformer.wte.weight": (VOCAB, TIED)}),
    fixture("GPT-NeoX", {**projections("attention", "query_key_value dense", ATTN),
                         **projections("mlp", "dense_h_to_4h dense_4h_to_h", DENSE)}, prefix="gpt_neox.layers"),
    fixture("Falcon MQA", {**projections("self_attention", "query_key_value dense", ATTN),
                           **projections("mlp", "dense_h_to_4h dense_4h_to_h", DENSE)}, prefix="transformer.h"),
    fixture("OPT", {**QKV, "fc1.weight": ((16384, 4096), DENSE), "fc2.weight": ((4096, 16384), DENSE)},
            prefix="model.decoder.layers"),
    fixture("Mamba/Jamba", {**projections("mamba", "in_proj out_proj", ATTN),
                             "mamba.dt_proj.weight": (H, CONTROL), "mamba.x_proj.weight": (H, CONTROL),
                             "mamba.conv1d.weight": ((4096, 1, 4), CONTROL), "mamba.A_log": ((4096, 16), CONTROL)},
            prefix="backbone.layers", extra={"backbone.layers.1.self_attn.q_proj.weight": (H, ATTN)}),
    fixture("DeepSeek Engram", {**QKV, "engram.embed.weight": (VOCAB, "auxiliary_engram")}),
    fixture("Llama LoRA", {**QKV, "self_attn.q_proj.lora_A.default.weight": ((256, 4096), LOW),
                           "self_attn.q_proj.lora_B.weight": ((4096, 256), LOW)}),
    fixture("SVD factors", {"mlp.bottleneck_u.weight": (H, LOW), "mlp.bottleneck_v.weight": (H, LOW),
                            "mlp.up_proj.weight": ((128, 4096), LOW)}),
    fixture("small GQA", projections("self_attn", "k_proj v_proj", ATTN, (128, 2048)),
            cfg={"text_config": {"num_key_value_heads": 2, "head_dim": 64}}),
    fixture("unrecognized custom matrix", {"custom.q_proj.weight": (H, "unrecognized_module")}, prefix="model.blocks"),
    fixture("unaligned matrix", {"self_attn.q_proj.weight": ((4097, 4096), "unaligned_dimensions")}),
    fixture("packed 4-bit", {"mlp.up_proj.weight_packed": ((4096, 2048), DENSE, "U8"),
                             "mlp.up_proj.weight_scale": ((4096, 128), SCALE),
                             "mlp.down_proj.weight": ((4096, 2048), DENSE, "I8"),
                             "mlp.down_proj.weight_scale_inv": ((4096, 128), SCALE)}),
    fixture("custom Python", {"self_attn.W_pack.weight": (H, ATTN)}, prefix="thinker.model.layers",
            cfg={"auto_map": {"AutoConfig": "config.Custom"}, "text_config": {"auto_map": {"AutoModel": "net.Net"}}}),
    fixture("dual backbone", QKV, extra={"transformer.h.0.attn.c_attn.weight": (H, ATTN)}, error="Ambiguous"),
    fixture("gapped experts", experts(ids=(0, 2)), error="non-contiguous"),
    fixture("both tied", QKV, extra={EMBED: (VOCAB, TIED), HEAD: (VOCAB, TIED)},
            cfg={"tie_word_embeddings": False, "text_config": {"tie_word_embeddings": True}}),
    fixture("multimodal", QKV, extra={"audio_tower.layers.0.fc1.weight": (H, "auxiliary_audio"),
                                       "visual.blocks.0.fc1.weight": (H, "auxiliary_vision")}),
]


def write_fixture(root, golden, config, params):
    header = {}
    offset = 0
    for name in reversed(list(golden)):
        shape, _, *spec = golden[name]
        dtype = spec[0] if spec else "BF16"
        size = math.prod(shape) * {"BF16": 2, "F32": 4}.get(dtype, 1)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    stem = "consolidated" if params else "model"
    (root / f"{stem}.safetensors").write_bytes(len(blob).to_bytes(8, "little") + blob)
    meta = "params.json" if params else "config.json"
    (root / meta).write_text(json.dumps(params or config), encoding="utf-8")
    if "auto_map" in config:
        (root / "config.py").write_text("raise AssertionError()", encoding="utf-8")
        (root / "net.py").write_text("raise AssertionError()", encoding="utf-8")
    return offset


class TestDiscoveryFixtures(unittest.TestCase):
    def test_32_golden_checkpoints(self):
        self.assertEqual(len(FIXTURES), 32)
        for label, prefix, golden, config, params, layout, error in FIXTURES:
            with self.subTest(model=label), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                total = write_fixture(root, golden, config, params)
                if error:
                    with self.assertRaisesRegex(DiscoveryReportError, error):
                        build_discovery_report(root, scope="all")
                    continue
                report = build_discovery_report(root, scope="all")
                self.assertEqual(report["schema_version"], DISCOVERY_REPORT_SCHEMA)
                self.assertEqual(report["checkpoint_fingerprint_sha256"], compute_checkpoint_fingerprint(root))
                self.assertEqual(report["backbone"]["layer_prefix"], prefix)
                self.assertEqual(report["backbone"]["moe_layout"], layout)
                self.assertEqual(report["backbone"]["tied_embeddings"], any(v[1] == TIED for v in golden.values()))
                if params:
                    self.assertEqual(report["backbone"]["config_num_hidden_layers"], 1)
                if "auto_map" in config:
                    self.assertTrue(report["remote_code"]["required"])
                    self.assertEqual(len(report["remote_code"]["auto_map"]), 2)
                    self.assertEqual(len(report["remote_code"]["python_files"]), 2)
                for buckets in report["summary"].values():
                    self.assertEqual(sum(row["bytes"] for row in buckets.values()), total)
                    self.assertEqual(sum(row["count"] for row in buckets.values()), len(golden))
                self.assertEqual([row["name"] for row in report["tensors"]], sorted(golden))
                for row in report["tensors"]:
                    shape, expected, *spec = golden[row["name"]]
                    self.assertEqual(row["shape"], list(shape))
                    self.assertEqual(row["dtype"], spec[0] if spec else "BF16")
                    if row["dtype"] in {"U8", "I8"}:
                        self.assertEqual(row["logical_nk"], [4096, 4096])
                    if expected in (ATTN, DENSE, MOE):
                        self.assertEqual((row["decision"], row["role"]), ("quantize", expected), row)
                    else:
                        action = "passthrough" if expected in (SCALE, NORM) else "deny"
                        self.assertEqual((row["decision"], row["reason"]), (action, expected), row)

    def test_scopes_by_layer(self):
        headers = {f"novel.trunk.{layer}.mlp.gate_proj.weight": ("BF16", H, 512) for layer in range(2)}
        headers.update({f"novel.trunk.1.{key}": ("BF16", shape, 512) for key, (shape, _) in stacked().items()})
        for scope, counts in {"auto": (1, 2), "experts": (0, 2), "dense": (2, 0), "all": (2, 2)}.items():
            report = discover_tensors(headers, scope=scope)
            self.assertEqual(report["backbone"]["layer_ids"], [0, 1])
            roles = [t["role"] for t in report["tensors"] if t["decision"] == "quantize"]
            self.assertEqual((roles.count(DENSE), roles.count(MOE)), counts)
            for row in report["tensors"]:
                if row["decision"] == "deny":
                    self.assertEqual(row["reason"], "out_of_scope")

    def test_shared_expert_scope_matches_encoder(self):
        for module in ("mlp.shared_expert", "mlp.shared_experts"):
            shared = projections(module, "gate_proj up_proj down_proj", DENSE)
            headers = {
                f"model.layers.{layer}.{key}": ("BF16", shape, math.prod(shape) * 2)
                for layer, rows in enumerate((shared, {**shared, **stacked()}))
                for key, (shape, _) in rows.items()
            }
            for scope in ("auto", "experts", "dense", "all"):
                with self.subTest(module=module, scope=scope):
                    _, _, consumed = discover_targets(headers, scope=scope)
                    rows = discover_tensors(headers, scope=scope)["tensors"]
                    self.assertEqual({r["name"] for r in rows if r["decision"] == "quantize"}, consumed)

    def test_canonical_ids_only(self):
        for name in ("layers.00.mlp.up_proj.weight", "layers.00.mlp.experts.1.up_proj.weight",
                     "layers.0.mlp.experts.01.down_proj.weight", "layers.0.mlp.experts.١.up_proj.weight",
                     "layers.0.mlp.up_proj.weight\n", "layers.0.mlp.experts.0.up_proj.weight\n"):
            with self.subTest(name=name):
                row = discover_tensors({name: ("BF16", H, 512)})["tensors"][0]
                self.assertEqual(row["decision"], "deny")

    def test_implicit_tying_and_text_encoder(self):
        headers = {k: ("BF16", H, 512) for k in (EMBED, HEAD, "encoder.layers.0.mlp.up_proj.weight")}
        report = discover_tensors(headers)
        self.assertTrue(report["tied_embeddings"])
        self.assertEqual([r["reason"] for r in report["tensors"]], ["verified_projection", TIED, TIED])
        self.assertFalse(discover_tensors(headers, {"tie_word_embeddings": False})["tied_embeddings"])

    def test_corrupt_expert_geometry(self):
        for rows, key, bad_shape in [
            (stacked(), "mlp.experts.down_proj", (8, 4096, 2048)),
            (stacked(), "mlp.experts.gate_up_proj", (7, 2048, 4096)),
            (stacked(), "mlp.experts.down_proj", (4096, 1024)),
            (experts(), "mlp.experts.1.up_proj.weight", (4096, 1024)),
            (experts(), "mlp.experts.1.down_proj.weight", None),
        ]:
            headers = {f"layers.0.{k}": ("BF16", v[0], 1) for k, v in rows.items()}
            if bad_shape:
                headers[f"layers.0.{key}"] = ("BF16", bad_shape, 1)
            else:
                del headers[f"layers.0.{key}"]
            with self.subTest(key=key), self.assertRaises(DiscoveryReportError):
                discover_tensors(headers)

    def test_split_stacked_experts(self):
        headers = {
            f"layers.0.mlp.experts.{leaf}.weight": ("BF16", shape, 1024)
            for leaf, shape in (("gate_proj", (2, 512, 1024)), ("up_proj", (2, 512, 1024)),
                                ("down_proj", (2, 1024, 512)))
        }
        self.assertEqual(discover_tensors(headers)["backbone"]["moe_layout"], STACK)
        self.assertTrue(all(row["decision"] == "quantize" for row in discover_tensors(headers)["tensors"]))
        headers["layers.0.mlp.experts.up_proj.weight"] = ("BF16", (3, 512, 1024), 1024)
        with self.assertRaises(DiscoveryReportError):
            discover_tensors(headers)

    def test_explicit_low_rank_and_auxiliary_names(self):
        for leaf in ("lora_a", "lora_b", "lora_magnitude", "ia3_scale_vector", "adapter", "adapter_down",
                     "adapter_up", "low_rank", "bottleneck_u", "bottleneck_v"):
            row = discover_tensors({f"layers.0.{leaf}.weight": ("BF16", H, 1)})["tensors"][0]
            self.assertEqual(row["reason"], LOW)
        rows = discover_tensors({
            "model.layers.0.mlp.up_proj.weight": ("BF16", H, 1),
            "nextn_predict.layers.0.mlp.up_proj.weight": ("BF16", H, 1),
            "image_encoder.blocks.0.mlp.up_proj.weight": ("BF16", H, 1),
            "tok_embeddings.weight": ("BF16", H, 1),
        }, {"tie_word_embeddings": False})["tensors"]
        self.assertEqual([r["reason"] for r in rows], ["auxiliary_vision", "verified_projection", "auxiliary_mtp", AUX])

    def test_deny_controls_and_unsupported(self):
        for leaf in ("mlp.gate", "ffn.gate", "moe.gate", "feed_forward.gate", "router.proj", "gate_router",
                     "shared_expert_gate", "shared_experts_gate", "experts_gate"):
            row = discover_tensors({f"layers.0.{leaf}.weight": ("BF16", H, 1)})["tensors"][0]
            self.assertEqual(row["reason"], ROUTER)
        for dtype, shape, reason in [
            ("F64", H, "unsupported_rank_or_dtype"), ("BF16", (2, 3, 4, 5), "unsupported_rank_or_dtype"),
            ("U8", H, "unsupported_rank_or_dtype"), ("F32", (), NORM),
        ]:
            row = discover_tensors({"layers.0.mlp.up_proj.weight": (dtype, shape, 1)})["tensors"][0]
            self.assertEqual(row["reason"], reason)

    def test_cli_reads_only_length_and_header(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            size = write_fixture(root, {"layers.0.fc1.weight": ((512, 1024), DENSE)}, {}, None)
            path = root / "model.safetensors"
            with path.open("ab") as stream:
                stream.write(b"x" * size)
            data = path.read_bytes()
            limit = 8 + int.from_bytes(data[:8], "little")
            self.assertEqual(len(data) - limit, 1 << 20)
            original = open
            reads = []

            class HeaderStream(io.BytesIO):
                def read(self, n=-1):
                    if n < 0 or self.tell() + n > limit:
                        raise AssertionError("Read crossed the safetensors header")
                    reads.append(n)
                    return super().read(n)

            def audit(file, *args, **kwargs):
                if Path(file) == path.resolve():
                    return HeaderStream(data)
                return original(file, *args, **kwargs)

            out = io.StringIO()
            with mock.patch("builtins.open", side_effect=audit), mock.patch("io.open", side_effect=audit), \
                    contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["discover", folder, "--json"]), 0)
            self.assertEqual(reads, [8, limit - 8])
            self.assertEqual(json.loads(out.getvalue())["tensors"][0]["decision"], "quantize")
