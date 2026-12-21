# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the out-of-tree vLLM quantization plugin (`utq.vllm`).

Covers:
  1. Zero-dep lazy import invariant (`import utq` and `import utq.vllm` never pull `vllm`).
  2. Unfused & fused projection resolution (QKV, gate_up, Qwen3.5 GDN `in_proj_qkvz` & `in_proj_ba`,
     `lm_head`, `model.language_model.*` prefix normalization, and fail-closed partial quantization).
  3. `UTQConfig` lifecycle (`from_config` 4-key stamp -> `maybe_update_config` full `utq_config.json` load,
     pickle round-trip for spawned vLLM workers, fail-closed `TP > 1`, fail-closed `overlay` / `moe`).
  4. Explicit passthrough + embedding + unquantized-linear + UTQ-dense completeness guards.
  5. vLLM integration tests (`register()`, `get_quantization_config("utq")`, `WeightsMapper` drop/materialize,
     `get_quant_method` dispatch, custom op fake-tensor propagation, strict `is_prefill in {0, 1}` never `2`)
     guarded cleanly via `unittest.skipUnless`.
"""
from __future__ import annotations

import array
import json
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile
import types
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

try:
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None
    HAS_TORCH = False
    HAS_CUDA = False

try:
    import importlib.util

    HAS_VLLM = importlib.util.find_spec("vllm") is not None
except Exception:
    HAS_VLLM = False


def _build_synthetic_complete_dense_dir(
    root: pathlib.Path,
    *,
    with_embed: bool = True,
    with_moe: bool = False,
) -> pathlib.Path:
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
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "language_model_only": False,
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": 128,
                    "num_hidden_layers": 1,
                    "tie_word_embeddings": False,
                },
            }
        ),
        encoding="utf-8",
    )

    # Passthrough weights: norm + GDN in_proj_a/b (unquantized!)
    write_aligned_safetensors_streaming(
        base_dir / "model.safetensors",
        [
            TensorWriteSpec(
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "BF16",
                [64, 128],
                b"\x00" * (64 * 128 * 2),
            ),
            TensorWriteSpec(
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
                "BF16",
                [32, 128],
                b"\x00" * (32 * 128 * 2),
            ),
            TensorWriteSpec(
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
                "BF16",
                [16, 128],
                b"\x3f" * (16 * 128 * 2),
            ),
            TensorWriteSpec(
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                "BF16",
                [16, 128],
                b"\x3f" * (16 * 128 * 2),
            ),
            TensorWriteSpec(
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                "BF16",
                [128, 128],
                b"\x00" * (128 * 128 * 2),
            ),
            TensorWriteSpec(
                "model.language_model.norm.weight",
                "BF16",
                [128],
                b"\x3f" * (128 * 2),
            ),
        ],
    )

    utq_dir = root / "utq_complete"
    utq_dir.mkdir(parents=True, exist_ok=True)
    su_128 = array.array("I", [0x55AA55AA] * 4).tobytes()
    specs: list[TensorWriteSpec] = []
    aliases: dict[str, str] = {}

    if with_moe:
        epfx = "model.language_model.layers.0.mlp.experts"
        tw_m = array.array("I", [0x11223344] * (2 * 1 * 16 * 20)).tobytes()
        sr_m = array.array("f", [0.1] * (2 * 32)).tobytes()
        specs.extend(
            [
                TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", [2, 1, 16, 20], tw_m),
                TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", [2, 32], sr_m),
                TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", [4], su_128),
                TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", [2, 1, 16, 20], tw_m),
                TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", [2, 32], sr_m),
                TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", [2, 1, 16, 20], tw_m),
                TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", [2, 32], sr_m),
                TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", [4], su_128),
            ]
        )
        aliases[f"{epfx}.up_proj"] = f"{epfx}.gate_proj.signs"
        meta = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER,
            "layer_idx": "0",
            "codebook_id": "0",
            "bpw_x2": "5",
            "signs_alias_json": json.dumps(aliases),
        }
    else:
        for pfx, n_rows, alias in (
            ("model.language_model.layers.0.linear_attn.in_proj_qkv", 64, None),
            (
                "model.language_model.layers.0.linear_attn.in_proj_z",
                32,
                "model.language_model.layers.0.linear_attn.in_proj_qkv.signs",
            ),
            ("model.language_model.layers.0.linear_attn.out_proj", 128, None),
        ):
            n_rt = n_rows // 32
            tw = array.array("I", [0x11223344] * (n_rt * 16 * 36)).tobytes()
            sr = array.array("f", [0.1] * n_rows).tobytes()
            specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [n_rt, 16, 36], tw))
            specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [n_rows], sr))
            if alias is None:
                specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", [4], su_128))
            else:
                aliases[pfx] = alias
        meta = {
            "format": "utq.v1",
            "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER,
            "layer_idx": "0",
            "codebook_id": "2",
            "bpw_x2": "9",
            "signs_alias_json": json.dumps(aliases),
        }

    write_aligned_safetensors_streaming(utq_dir / "model-utq-L000.safetensors", specs, metadata=meta)

    if with_embed and not with_moe:
        epfx = "model.language_model.embed_tokens"
        tw_e = array.array("I", [0x22334455] * (2 * 16 * 32)).tobytes()
        sr_e = array.array("f", [0.1] * 64).tobytes()
        tw_h = array.array("I", [0x33445566] * (2 * 16 * 48)).tobytes()
        sr_h = array.array("f", [0.1] * 64).tobytes()
        write_aligned_safetensors_streaming(
            utq_dir / "model-utq-embed.safetensors",
            [
                TensorWriteSpec(f"{epfx}.trellis", "U32", [2, 16, 32], tw_e),
                TensorWriteSpec(f"{epfx}.scales", "F32", [64], sr_e),
                TensorWriteSpec(f"{epfx}.signs", "U32", [4], su_128),
                TensorWriteSpec("lm_head.trellis", "U32", [2, 16, 48], tw_h),
                TensorWriteSpec("lm_head.scales", "F32", [64], sr_h),
                TensorWriteSpec("lm_head.signs", "U32", [4], su_128),
            ],
            metadata={
                "format": "utq.v1",
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "codebook_id": "2",
                "bpw_x2_map_json": json.dumps({epfx: 8, "lm_head": 12}),
                "kind_map_json": json.dumps({epfx: "embedding", "lm_head": "dense"}),
                "orig_shapes_json": json.dumps({epfx: [64, 128], "lm_head": [64, 128]}),
            },
        )

    finalize_utq_dir(utq_dir, complete_from=base_dir, require_license=True)
    return utq_dir


class TestUtqVllmPluginCore(unittest.TestCase):
    """Stdlib-safe tests verifying lazy imports, prefix mapping, config lifecycle, and fail-closed guards."""

    def test_lazy_import_keeps_utq_zero_dep(self) -> None:
        code = (
            "import sys, utq, utq.vllm; "
            "assert 'vllm' not in sys.modules, 'vllm eagerly imported!'; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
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

    def test_resolve_utq_linear_specs_unfused_and_fused_qwen35(self) -> None:
        from utq.vllm import resolve_utq_linear_specs

        def dense(s: str) -> dict[str, object]:
            return {"kind": "dense", "shard": s, "bpw_x2": 9, "codebook_id": 2}
        tensors = {
            # Qwen3.5 GDN layer 0 (in_proj_qkv + in_proj_z UTQ; in_proj_b/a passthrough!)
            "model.language_model.layers.0.linear_attn.in_proj_qkv": dense("L0.safetensors"),
            "model.language_model.layers.0.linear_attn.in_proj_z": dense("L0.safetensors"),
            "model.language_model.layers.0.linear_attn.out_proj": dense("L0.safetensors"),
            "model.language_model.layers.0.mlp.gate_proj": dense("L0.safetensors"),
            "model.language_model.layers.0.mlp.up_proj": dense("L0.safetensors"),
            "model.language_model.layers.0.mlp.down_proj": dense("L0.safetensors"),
            # Qwen3.5 full-attn layer 3
            "model.language_model.layers.3.self_attn.q_proj": dense("L3.safetensors"),
            "model.language_model.layers.3.self_attn.k_proj": dense("L3.safetensors"),
            "model.language_model.layers.3.self_attn.v_proj": dense("L3.safetensors"),
            "model.language_model.layers.3.self_attn.o_proj": dense("L3.safetensors"),
            # Quantized in_proj_ba on layer 4
            "model.language_model.layers.4.linear_attn.in_proj_b": dense("L4.safetensors"),
            "model.language_model.layers.4.linear_attn.in_proj_a": dense("L4.safetensors"),
            # LM head
            "lm_head": dense("embed.safetensors"),
        }

        # Fused Qwen3.5 GDN in_proj_qkvz under both CausalLM (`model.layers.*`) and VLM (`model.language_model.model.layers.*`)
        for pfx in (
            "model.layers.0.linear_attn.in_proj_qkvz",
            "model.language_model.model.layers.0.linear_attn.in_proj_qkvz",
        ):
            res = resolve_utq_linear_specs(pfx, tensors)
            self.assertIsNotNone(res)
            self.assertEqual(
                [p for p, _ in res],
                [
                    "model.language_model.layers.0.linear_attn.in_proj_qkv",
                    "model.language_model.layers.0.linear_attn.in_proj_z",
                ],
            )

        # Passthrough in_proj_ba -> None (dispatched to UnquantizedLinearMethod)
        self.assertIsNone(resolve_utq_linear_specs("model.layers.0.linear_attn.in_proj_ba", tensors))

        # Quantized in_proj_ba -> ordered [in_proj_b, in_proj_a]
        ba_res = resolve_utq_linear_specs("model.layers.4.linear_attn.in_proj_ba", tensors)
        self.assertEqual(
            [p for p, _ in ba_res],
            [
                "model.language_model.layers.4.linear_attn.in_proj_b",
                "model.language_model.layers.4.linear_attn.in_proj_a",
            ],
        )

        # Fused QKV & gate_up
        qkv_res = resolve_utq_linear_specs("model.layers.3.self_attn.qkv_proj", tensors)
        self.assertEqual(
            [p for p, _ in qkv_res],
            [
                "model.language_model.layers.3.self_attn.q_proj",
                "model.language_model.layers.3.self_attn.k_proj",
                "model.language_model.layers.3.self_attn.v_proj",
            ],
        )
        gu_res = resolve_utq_linear_specs("model.layers.0.mlp.gate_up_proj", tensors)
        self.assertEqual(
            [p for p, _ in gu_res],
            [
                "model.language_model.layers.0.mlp.gate_proj",
                "model.language_model.layers.0.mlp.up_proj",
            ],
        )

        # Unfused projections & lm_head
        self.assertEqual(
            [p for p, _ in resolve_utq_linear_specs("model.layers.0.linear_attn.out_proj", tensors)],
            ["model.language_model.layers.0.linear_attn.out_proj"],
        )
        self.assertEqual(
            [p for p, _ in resolve_utq_linear_specs("model.language_model.lm_head", tensors)],
            ["lm_head"],
        )

        # Partial fused quantization MUST fail closed!
        partial = dict(tensors)
        partial.pop("model.language_model.layers.3.self_attn.v_proj")
        with self.assertRaises(NotImplementedError):
            resolve_utq_linear_specs("model.layers.3.self_attn.qkv_proj", partial)

    def test_utq_config_lifecycle_pickle_and_fail_closed_guards(self) -> None:
        from utq.vllm import UTQConfig, _enforce_tp1

        # Fail closed on TP > 1
        with self.assertRaises(NotImplementedError):
            _enforce_tp1(types.SimpleNamespace(tp_size=2, prefix="model.layers.0.mlp.down_proj"))

        # Fail closed on unsupported packaging_mode in from_config
        with self.assertRaises(ValueError):
            UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "unknown"}
            )
        # Overlay mode is accepted by from_config (validated fail-closed in maybe_update_config)
        cfg_ov = UTQConfig.from_config(
            {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
        )
        self.assertEqual(cfg_ov.packaging_mode, "overlay")

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            utq_dir = _build_synthetic_complete_dense_dir(root, with_embed=True, with_moe=False)
            stamped = json.loads((utq_dir / "config.json").read_text(encoding="utf-8"))["quantization_config"]
            self.assertEqual(
                stamped,
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "complete"},
            )

            # 1. Construct from 4-key config.json stamp -> hydrate full tensors in maybe_update_config
            cfg = UTQConfig.from_config(stamped)
            self.assertEqual(cfg.tensors, {})
            cfg.maybe_update_config(str(utq_dir))
            self.assertEqual(cfg.model_dir, str(utq_dir))
            self.assertIn("model.language_model.layers.0.linear_attn.in_proj_qkv", cfg.tensors)
            self.assertIn("model.language_model.layers.0.linear_attn.in_proj_a.weight", cfg.passthrough_tensors)

            # 2. Must pickle cleanly for vLLM's spawned engine/worker processes
            blob = pickle.dumps(cfg)
            cfg2 = pickle.loads(blob)
            self.assertEqual(cfg2.model_dir, str(utq_dir))
            self.assertEqual(cfg2.tensors, cfg.tensors)
            self.assertEqual(cfg2.passthrough_tensors, cfg.passthrough_tensors)
            self.assertIsNone(cfg2._load_state)

            # 3. Completeness guards MUST fail closed when a passthrough tensor or unquantized linear weight is missing
            st = cfg2._state()
            st.unquantized_linear_prefixes.add("model.layers.0.linear_attn.in_proj_ba")
            st.materialized_embeddings.add("model.language_model.embed_tokens")
            # Missing model.language_model.norm.weight -> fail closed!
            st.seen_passthrough_keys = {
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            }
            with self.assertRaises(ValueError):
                cfg2._verify_passthrough_completeness()

            # Add norm, now add an uninitialized vision linear -> fail closed!
            st.seen_passthrough_keys.add("model.language_model.norm.weight")
            cfg2._verify_passthrough_completeness()
            st.unquantized_linear_prefixes.add("visual.blocks.0.attn.qkv")
            with self.assertRaises(ValueError):
                cfg2._verify_passthrough_completeness()

            # 4. Complete MoE checkpoint loads cleanly, hydrates activation settings, pickles, and validates triplets!
            moe_dir = _build_synthetic_complete_dense_dir(root / "moe_case", with_embed=False, with_moe=True)
            cfg_m = UTQConfig.from_config(stamped)
            cfg_m.maybe_update_config(
                str(moe_dir),
                hf_config=types.SimpleNamespace(text_config=types.SimpleNamespace(swiglu_limit=10.0)),
            )
            self.assertEqual(cfg_m.moe_act_mode, 1)
            self.assertAlmostEqual(cfg_m.moe_swiglu_limit, 10.0)
            self.assertIn("model.language_model.layers.0.mlp.experts.gate_proj", cfg_m.tensors)
            cfg_m2 = pickle.loads(pickle.dumps(cfg_m))
            self.assertEqual(cfg_m2.moe_act_mode, 1)
            self.assertAlmostEqual(cfg_m2.moe_swiglu_limit, 10.0)
            self.assertEqual(cfg_m2.tensors, cfg_m.tensors)

            # Incomplete MoE triplet in utq_config.json MUST fail closed!
            ucfg_p = moe_dir / "utq_config.json"
            ucfg_orig = ucfg_p.read_text(encoding="utf-8")
            ucfg_bad = json.loads(ucfg_orig)
            ucfg_bad["tensors"].pop("model.language_model.layers.0.mlp.experts.down_proj")
            ucfg_p.write_text(json.dumps(ucfg_bad), encoding="utf-8")
            try:
                cfg_bad = UTQConfig.from_config(stamped)
                with self.assertRaises(ValueError):
                    cfg_bad.maybe_update_config(str(moe_dir))
            finally:
                ucfg_p.write_text(ucfg_orig, encoding="utf-8")

    def test_resolve_utq_moe_triplet_act_mode_and_completeness(self) -> None:
        from utq.pack import detect_moe_activation
        from utq.vllm import (
            UTQConfig,
            _normalize_vllm_moe_activation,
            _passthrough_weight_candidates,
            _validate_moe_triplets,
            resolve_utq_moe_triplet,
        )

        def moe(s: str) -> dict[str, object]:
            return {"kind": "moe", "shard": s, "bpw_x2": 5, "codebook_id": 0}

        # 1. All 5 naming conventions: Qwen3MoE, Qwen3_5MoE/Qwen4, Mixtral, DeepSeekV3/V4.1, Glm4MoE/Glm5Next
        tensors_qwen3 = {
            "model.layers.0.mlp.experts.gate_proj": moe("L0.safetensors"),
            "model.layers.0.mlp.experts.up_proj": moe("L0.safetensors"),
            "model.layers.0.mlp.experts.down_proj": moe("L0.safetensors"),
        }
        hit_q3 = resolve_utq_moe_triplet("model.layers.0.mlp.experts", tensors_qwen3)
        self.assertIsNotNone(hit_q3)
        self.assertEqual(
            [p for p, _ in hit_q3],
            [
                "model.layers.0.mlp.experts.gate_proj",
                "model.layers.0.mlp.experts.up_proj",
                "model.layers.0.mlp.experts.down_proj",
            ],
        )

        tensors_qwen4 = {
            "model.language_model.layers.3.mlp.experts.gate_proj": moe("L3.safetensors"),
            "model.language_model.layers.3.mlp.experts.up_proj": moe("L3.safetensors"),
            "model.language_model.layers.3.mlp.experts.down_proj": moe("L3.safetensors"),
        }
        for q_pfx in (
            "model.layers.3.mlp.experts",
            "model.language_model.model.layers.3.mlp.experts",
            "model.layers.3.mlp",
            "language_model.model.layers.3.mlp.experts",
        ):
            hit = resolve_utq_moe_triplet(q_pfx, tensors_qwen4)
            self.assertIsNotNone(hit, f"Failed to resolve {q_pfx!r}")
            self.assertEqual(hit[0][0], "model.language_model.layers.3.mlp.experts.gate_proj")

        tensors_mixtral = {
            "model.layers.1.block_sparse_moe.experts.w1": moe("L1.safetensors"),
            "model.layers.1.block_sparse_moe.experts.w3": moe("L1.safetensors"),
            "model.layers.1.block_sparse_moe.experts.w2": moe("L1.safetensors"),
        }
        for m_pfx in ("model.layers.1.block_sparse_moe.experts", "model.layers.1.block_sparse_moe"):
            hit_m = resolve_utq_moe_triplet(m_pfx, tensors_mixtral)
            self.assertIsNotNone(hit_m)
            self.assertEqual(
                [p for p, _ in hit_m],
                [
                    "model.layers.1.block_sparse_moe.experts.w1",
                    "model.layers.1.block_sparse_moe.experts.w3",
                    "model.layers.1.block_sparse_moe.experts.w2",
                ],
            )

        tensors_ds41 = {
            "layers.2.ffn.experts.w1": moe("L2.safetensors"),
            "layers.2.ffn.experts.w3": moe("L2.safetensors"),
            "layers.2.ffn.experts.w2": moe("L2.safetensors"),
        }
        for d_pfx in ("layers.2.ffn.experts", "model.layers.2.mlp.experts", "model.layers.2.ffn.experts"):
            hit_d = resolve_utq_moe_triplet(d_pfx, tensors_ds41)
            self.assertIsNotNone(hit_d, f"Failed to resolve {d_pfx!r}")
            self.assertEqual(hit_d[2][0], "layers.2.ffn.experts.w2")

        # Unmatched layer returns None (passthrough FusedMoE)
        self.assertIsNone(resolve_utq_moe_triplet("model.layers.99.mlp.experts", tensors_qwen4))

        # Partial triplet, multi-shard triplet, and duplicate layer index MUST fail closed!
        partial_moe = dict(tensors_qwen3)
        partial_moe.pop("model.layers.0.mlp.experts.down_proj")
        with self.assertRaises(ValueError):
            resolve_utq_moe_triplet("model.layers.0.mlp.experts", partial_moe)
        with self.assertRaises(ValueError):
            _validate_moe_triplets(partial_moe)

        split_shard = dict(tensors_qwen3)
        split_shard["model.layers.0.mlp.experts.down_proj"] = moe("L0_other.safetensors")
        with self.assertRaises(ValueError):
            resolve_utq_moe_triplet("model.layers.0.mlp.experts", split_shard)
        with self.assertRaises(ValueError):
            _validate_moe_triplets(split_shard)

        dup_layer = {
            **tensors_qwen3,
            "layers.0.ffn.experts.w1": moe("L0_b.safetensors"),
            "layers.0.ffn.experts.w3": moe("L0_b.safetensors"),
            "layers.0.ffn.experts.w2": moe("L0_b.safetensors"),
        }
        with self.assertRaises(ValueError):
            _validate_moe_triplets(dup_layer)

        # 2. Activation auto-detection across act_mode 0..3 & vLLM normalization
        self.assertEqual(detect_moe_activation(), (0, 0.0, 0.0))
        self.assertEqual(
            detect_moe_activation(hf_config=types.SimpleNamespace(text_config=types.SimpleNamespace(swiglu_limit=10.0))),
            (1, 10.0, 0.0),
        )
        self.assertEqual(
            detect_moe_activation(hf_config=types.SimpleNamespace(model_type="gpt_oss", swiglu_limit=7.0)),
            (2, 7.0, 0.0),
        )
        self.assertEqual(
            detect_moe_activation(hf_config=types.SimpleNamespace(hidden_act="situ", situ_linear_beta=0.25)),
            (3, 1.0, 0.25),
        )
        self.assertEqual(_normalize_vllm_moe_activation("silu", 1), 1)
        self.assertEqual(_normalize_vllm_moe_activation("swigluoai", 0), 2)
        self.assertEqual(_normalize_vllm_moe_activation(types.SimpleNamespace(value="silu"), 0), 0)
        with self.assertRaises(NotImplementedError):
            _normalize_vllm_moe_activation("gelu", 0)
        with self.assertRaises(NotImplementedError):
            _normalize_vllm_moe_activation("relu", 0)

        # 3. Synthetic padding placeholders ('_input_mix_padding') & packed_modules_mapping overrides
        cands_mix = _passthrough_weight_candidates(
            "model.layers.0.input_mix_weight_down_block_inject",
            packed_modules_mapping={
                "input_mix_weight_down_block_inject": [
                    "input_mix_weight_down",
                    "block_inject_weight",
                    "_input_mix_padding",
                ]
            },
        )
        self.assertEqual(len(cands_mix), 2)
        cands_d41 = _passthrough_weight_candidates(
            "model.layers.0.mlp.shared_expert.gate_up_proj",
            packed_modules_mapping={"gate_up_proj": ["w1", "w3"]},
        )
        self.assertTrue(any("w1.weight" in c for c in cands_d41[0]))
        self.assertTrue(any("w3.weight" in c for c in cands_d41[1]))

        # 4. MoE completeness guard catches unloaded kind="moe" triplets!
        cfg_comp = UTQConfig(
            tensors={
                **tensors_qwen3,
                "model.layers.1.mlp.experts.gate_proj": moe("L1.safetensors"),
                "model.layers.1.mlp.experts.up_proj": moe("L1.safetensors"),
                "model.layers.1.mlp.experts.down_proj": moe("L1.safetensors"),
            }
        )
        st = cfg_comp._state()
        st.expected_utq_layers = 1
        st.stream_completed = True
        with self.assertRaises(ValueError):
            cfg_comp._record_utq_layer_loaded(list(tensors_qwen3.items()))


if __name__ == "__main__":
    unittest.main()
