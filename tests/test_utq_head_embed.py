#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for UTQ `--embed-bpw` / `--lm-head-bpw` / `--lm-head-hessian` and C ABI discovery."""
from __future__ import annotations

import array
import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)

from utq import cli, embed_head as head_embed, pipeline  # noqa: E402
from utq._core.shard import layer_weight_content_fingerprint  # noqa: E402
from utq.encode.cuda import get_encoder_source_tag  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    checkpoint_fingerprint, finalize_utq_dir, read_safetensors_header,
    verify_utq_dir,
    write_aligned_safetensors_streaming,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _has_cuda() -> bool:
    if not HAS_TORCH:
        return False
    import torch

    return bool(torch.cuda.is_available())


HAS_CUDA = _has_cuda()


def _run_cli_inproc(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


def _write_mock_hessian(path: pathlib.Path, dim: int = 128, scale: float = 1.0) -> None:
    """Write a valid SPD `.pt` Hessian when torch is installed, else deterministic bytes."""
    if HAS_TORCH:
        import torch

        torch.save({"H": torch.eye(dim, dtype=torch.float32) * float(scale), "n_tokens": 512}, path)
    else:
        path.write_bytes(f"mock-hessian-dim={dim}-scale={scale}".encode("utf-8"))


@dataclass
class _SyntheticQRes:
    trellis_i32: bytes
    s_row_eff_f32: bytes
    su_i32: bytes
    orig_shape: list[int]
    padded_shape: list[int]
    rate_x2: int
    cb_id: int
    snr_db: float = 28.5
    h_err_pct: float = 0.012
    tb_closed: int = 32
    tb_fallback: int = 0


def _fake_quantize_matrix(item: dict[str, Any], _enc: Any) -> _SyntheticQRes:
    orig_v, orig_d = item["orig_shape"]
    pad_n = ((orig_v + 31) // 32) * 32
    pad_k = ((orig_d + 127) // 128) * 128
    rx2 = int(item["bpw_x2"])
    cid = int(item["codebook_id"])
    tw = array.array("I", [0x13572468] * ((pad_n // 32) * (pad_k // 8) * (4 * rx2))).tobytes()
    sr = array.array("f", [0.125 if r < orig_v else 0.0 for r in range(pad_n)]).tobytes()
    su = array.array("I", [0xA5A55A5A] * (pad_k // 32)).tobytes()
    return _SyntheticQRes(
        trellis_i32=tw,
        s_row_eff_f32=sr,
        su_i32=su,
        orig_shape=[orig_v, orig_d],
        padded_shape=[pad_n, pad_k],
        rate_x2=rx2,
        cb_id=cid,
    )


def _make_base_checkpoint(
    base_dir: pathlib.Path,
    *,
    vocab: int = 50,
    hidden: int = 128,
    vlm_prefix: bool = True,
    tie_word_embeddings: bool | None = False,
    include_lm_head: bool = True,
    lm_head_key: str = "lm_head.weight",
) -> tuple[str, str]:
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    cfg: dict[str, Any] = {
        "architectures": ["DemoForCausalLM"],
        "model_type": "demo",
        "num_hidden_layers": 1,
        "hidden_size": hidden,
        "vocab_size": vocab,
    }
    if tie_word_embeddings is not None:
        cfg["tie_word_embeddings"] = tie_word_embeddings
    (base_dir / "config.json").write_text(json.dumps(cfg) + "\n", encoding="utf-8")

    embed_pfx = "model.language_model.embed_tokens" if vlm_prefix else "model.embed_tokens"
    layer_pfx = "model.language_model.layers.0.self_attn.o_proj" if vlm_prefix else "model.layers.0.self_attn.o_proj"
    norm_key = "model.language_model.norm.weight" if vlm_prefix else "model.norm.weight"

    specs = [
        TensorWriteSpec(f"{embed_pfx}.weight", "BF16", [vocab, hidden], b"\x00" * (vocab * hidden * 2)),
        TensorWriteSpec(f"{layer_pfx}.weight", "BF16", [32, hidden], b"\x00" * (32 * hidden * 2)),
        TensorWriteSpec(norm_key, "BF16", [hidden], b"\x3f" * (hidden * 2)),
    ]
    if include_lm_head:
        specs.append(TensorWriteSpec(lm_head_key, "BF16", [vocab, hidden], b"\x01" * (vocab * hidden * 2)))
    write_aligned_safetensors_streaming(base_dir / "model.safetensors", specs)
    return embed_pfx, layer_pfx


def _write_layer0_shard(
    out_dir: pathlib.Path,
    *,
    layer_pfx: str,
    model_dir: pathlib.Path,
    encoder_tag: str,
    rate_x2: int = 7,
    cb_id: int = 0,
    scope: str = "auto",
    adapter: str = "hf_generic",
    used_hessian: bool = True,
    hessian_fingerprint: str = "none",
    shrink_alpha: str = "50",
) -> None:
    n_rows, k_cols = 32, 128
    tw = array.array("I", [0x11223344] * ((n_rows // 32) * (k_cols // 8) * (4 * rate_x2))).tobytes()
    sr = array.array("f", [0.1] * n_rows).tobytes()
    su = array.array("I", [0x55AA55AA] * (k_cols // 32)).tobytes()
    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "layer_idx": "0",
        "bpw_x2": str(rate_x2),
        "codebook_id": str(cb_id),
        "bpw_x2_map_json": json.dumps({layer_pfx: rate_x2}, separators=(",", ":")),
        "codebook_map_json": json.dumps({layer_pfx: cb_id}, separators=(",", ":")),
        "targets_json": json.dumps([{
            "prefix": layer_pfx, "orig_shape": [n_rows, k_cols], "padded_shape": [n_rows, k_cols],
            "bpw_x2": rate_x2, "codebook_id": cb_id, "used_hessian": used_hessian,
        }]),
        "model_dir_name": model_dir.name,
        "model_fingerprint": checkpoint_fingerprint(model_dir),
        "weight_content_fp": layer_weight_content_fingerprint(model_dir, 0),
        "scope": scope,
        "quant_mode": "standard",
        "exclude_proj": "[]",
        "adapter": adapter,
        "block_ldl": "8",
        "damp": "0.001",
        "shrink_alpha": shrink_alpha,
        "warm_steps": "128",
        "seed": "0x55545131",
        "used_hessian": "true" if used_hessian else "false",
        "hessian_fingerprint": hessian_fingerprint,
        "encoder_tag": encoder_tag,
    }
    write_aligned_safetensors_streaming(
        out_dir / "model-utq-L000.safetensors",
        [
            TensorWriteSpec(f"{layer_pfx}.trellis", "U32", [1, 16, 4 * rate_x2], tw),
            TensorWriteSpec(f"{layer_pfx}.scales", "F32", [n_rows], sr),
            TensorWriteSpec(f"{layer_pfx}.signs", "U32", [4], su),
        ],
        metadata=meta,
    )


class TestHeadEmbedParsingAndDiscovery(unittest.TestCase):
    def test_rate_parsing_and_codebook_selection(self) -> None:
        for raw, exp_rx2, exp_cb in (
            ("1.0", 2, 0),
            ("1.5", 3, 0),
            ("2.0", 4, 0),
            ("3.0", 6, 0),
            ("3.5", 7, 0),
            ("4.0", 8, 2),
            ("4", 8, 2),
            (5.0, 10, 2),
            ("6.00", 12, 2),
        ):
            rx2 = head_embed.parse_embed_head_bpw(raw, "--embed-bpw")
            self.assertEqual(rx2, exp_rx2)
            self.assertEqual(head_embed.resolve_embed_head_codebook(rx2, None), exp_cb)

        self.assertEqual(head_embed.resolve_embed_head_codebook(8, 1), 1)
        self.assertEqual(head_embed.resolve_embed_head_codebook(10, 2), 2)

        for bad in ("", "  ", "0.5", "2.25", "8.5", "nan", "inf", "-inf", "abc", True, False):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                head_embed.parse_embed_head_bpw(bad, "--embed-bpw")

        for rx2, cid in ((2, 1), (2, 2), (7, 2), (6, 2), (5, 1), (8, 0), (12, 0)):
            with self.assertRaises(ValueError):
                head_embed.resolve_embed_head_codebook(rx2, cid)

    def test_embed_and_lm_head_discovery_including_absent_tied_default(self) -> None:
        self.assertEqual(
            head_embed.discover_embed_weight_key(["model.embed_tokens.weight", "model.layers.0.mlp.down_proj.weight"]),
            ("model.embed_tokens.weight", "model.embed_tokens"),
        )
        self.assertEqual(
            head_embed.discover_embed_weight_key(
                ["model.visual.patch_embed.weight", "model.language_model.embed_tokens.weight"]
            ),
            ("model.language_model.embed_tokens.weight", "model.language_model.embed_tokens"),
        )
        self.assertEqual(
            head_embed.discover_lm_head_weight_key(["lm_head.weight", "model.embed_tokens.weight"]),
            ("lm_head.weight", "lm_head"),
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 1. Explicit tie_word_embeddings=true + absent lm_head.weight -> actionable ValueError
            tied_root = root / "tied_root"
            _make_base_checkpoint(tied_root, tie_word_embeddings=True, include_lm_head=False)
            with self.assertRaises(ValueError) as ctx:
                head_embed.validate_embed_head_plan(model_dir=tied_root, lm_head_rate="5.0", allow_no_hessian=True)
            self.assertIn("tie_word_embeddings=true", str(ctx.exception))
            self.assertIn("--embed-bpw", str(ctx.exception))

            # 2. Nested text_config.tie_word_embeddings=true -> actionable ValueError
            tied_nested = root / "tied_nested"
            _make_base_checkpoint(tied_nested, tie_word_embeddings=False, include_lm_head=False)
            (tied_nested / "config.json").write_text(
                json.dumps({"model_type": "vlm", "text_config": {"tie_word_embeddings": True}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx2:
                head_embed.discover_lm_head_weight_key(["model.language_model.embed_tokens.weight"], tied_nested)
            self.assertIn("tie_word_embeddings=true", str(ctx2.exception))

            # 3. Absent tie_word_embeddings (HF default=True, e.g. Gemma) + absent lm_head.weight
            #    MUST emit explicit tied-embedding ValueError (NOT generic KeyError)!
            absent_tied = root / "absent_tied"
            embed_pfx_at, layer_pfx_at = _make_base_checkpoint(
                absent_tied, vlm_prefix=False, tie_word_embeddings=None, include_lm_head=False
            )
            self.assertIsNone(head_embed.read_tie_word_embeddings_setting(absent_tied))
            self.assertTrue(head_embed.read_tie_word_embeddings(absent_tied, has_separate_lm_head=False))
            with self.assertRaises(ValueError) as ctx_abs:
                head_embed.validate_embed_head_plan(model_dir=absent_tied, lm_head_rate="5.0", allow_no_hessian=True)
            self.assertIn("omits tie_word_embeddings", str(ctx_abs.exception))
            self.assertIn("--embed-bpw", str(ctx_abs.exception))

            # Finalize with --embed-bpw on absent-key tied checkpoint -> tied_weights=True in BOTH overlay & complete!
            out_at = root / "out_absent_tied"
            out_at.mkdir()
            _write_layer0_shard(out_at, layer_pfx=layer_pfx_at, model_dir=absent_tied, encoder_tag="enc_at")
            head_embed.quantize_embed_and_lm_head(
                model_dir=absent_tied,
                out_dir=out_at,
                embed_rate="4.0",
                encoder_tag="enc_at",
                _quantize_fn=_fake_quantize_matrix,
            )
            finalize_utq_dir(out_at, model_dir=absent_tied, require_license=True)
            cfg_at_ov = json.loads((out_at / "utq_config.json").read_text(encoding="utf-8"))
            self.assertTrue(cfg_at_ov["tensors"][embed_pfx_at]["tied_weights"])
            self.assertIn("tied_weights", cfg_at_ov["required_features"])

            finalize_utq_dir(out_at, complete_from=absent_tied, require_license=True)
            cfg_at_comp = json.loads((out_at / "utq_config.json").read_text(encoding="utf-8"))
            self.assertTrue(cfg_at_comp["tensors"][embed_pfx_at]["tied_weights"])
            self.assertIn("tied_weights", cfg_at_comp["required_features"])

            # 4. Absent tie_word_embeddings + distinct lm_head.weight present -> untied!
            absent_untied = root / "absent_untied"
            embed_pfx_au, layer_pfx_au = _make_base_checkpoint(
                absent_untied, vlm_prefix=False, tie_word_embeddings=None, include_lm_head=True
            )
            self.assertFalse(head_embed.read_tie_word_embeddings(absent_untied, has_separate_lm_head=True))
            plan_au = head_embed.validate_embed_head_plan(
                model_dir=absent_untied, lm_head_rate="5.0", allow_no_hessian=True
            )
            self.assertEqual(plan_au.lm_head_prefix, "lm_head")

            out_au = root / "out_absent_untied"
            out_au.mkdir()
            _write_layer0_shard(out_au, layer_pfx=layer_pfx_au, model_dir=absent_untied, encoder_tag="enc_au")
            head_embed.quantize_embed_and_lm_head(
                model_dir=absent_untied,
                out_dir=out_au,
                embed_rate="4.0",
                encoder_tag="enc_au",
                _quantize_fn=_fake_quantize_matrix,
            )
            # Even in OVERLAY mode (where unquantized lm_head.weight stays in base dir), must NOT mark tied!
            finalize_utq_dir(out_au, model_dir=absent_untied, require_license=True)
            cfg_au_ov = json.loads((out_au / "utq_config.json").read_text(encoding="utf-8"))
            self.assertFalse(cfg_au_ov["tensors"][embed_pfx_au]["tied_weights"])
            self.assertNotIn("tied_weights", cfg_au_ov["required_features"])

            finalize_utq_dir(out_au, complete_from=absent_untied, require_license=True)
            cfg_au_comp = json.loads((out_au / "utq_config.json").read_text(encoding="utf-8"))
            self.assertFalse(cfg_au_comp["tensors"][embed_pfx_au]["tied_weights"])
            self.assertNotIn("tied_weights", cfg_au_comp["required_features"])

            # 5. Tied edge case: tie_word_embeddings=true + separately quantized model.lm_head -> tied_weights=False!
            tied_with_model_head = root / "tied_with_model_head"
            embed_pfx_mh, layer_pfx_mh = _make_base_checkpoint(
                tied_with_model_head,
                vlm_prefix=False,
                tie_word_embeddings=True,
                include_lm_head=True,
                lm_head_key="model.lm_head.weight",
            )
            out_mh = root / "out_model_head"
            out_mh.mkdir()
            _write_layer0_shard(out_mh, layer_pfx=layer_pfx_mh, model_dir=tied_with_model_head, encoder_tag="enc_mh")
            head_embed.quantize_embed_and_lm_head(
                model_dir=tied_with_model_head,
                out_dir=out_mh,
                embed_rate="4.0",
                lm_head_rate="5.0",
                allow_no_hessian=True,
                encoder_tag="enc_mh",
                _quantize_fn=_fake_quantize_matrix,
            )
            finalize_utq_dir(out_mh, complete_from=tied_with_model_head, require_license=True)
            cfg_mh = json.loads((out_mh / "utq_config.json").read_text(encoding="utf-8"))
            self.assertIn("model.lm_head", cfg_mh["tensors"])
            self.assertFalse(cfg_mh["tensors"][embed_pfx_mh]["tied_weights"])
            self.assertNotIn("tied_weights", cfg_mh["required_features"])

            # 6. Explicit tie_word_embeddings=false + missing lm_head.weight -> KeyError
            untied_missing = root / "untied_missing"
            _make_base_checkpoint(untied_missing, tie_word_embeddings=False, include_lm_head=False)
            with self.assertRaises(KeyError):
                head_embed.discover_lm_head_weight_key(["model.embed_tokens.weight"], untied_missing)

    def test_lm_head_hessian_resolution_full_sha256_and_upfront_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base"
            _make_base_checkpoint(base_dir)
            hdir = root / "hessians"
            hdir.mkdir()

            with self.assertRaises(ValueError) as ctx:
                head_embed.validate_embed_head_plan(
                    model_dir=base_dir, lm_head_rate="5.0", hessian_dir=hdir, allow_no_hessian=False
                )
            self.assertIn("hessian_lm_head*.pt", str(ctx.exception))
            self.assertIn("--allow-rtn-fallback", str(ctx.exception))

            plan_emb = head_embed.validate_embed_head_plan(
                model_dir=base_dir, embed_rate="4.0", hessian_dir=hdir, allow_no_hessian=False
            )
            self.assertEqual(plan_emb.embed_rate_x2, 8)
            self.assertEqual(plan_emb.embed_cb_id, 2)

            # Auto-discovers hessian_lm_head_cal512.pt inside --hessian-dir + full 64-hex SHA-256
            h512 = hdir / "hessian_lm_head_cal512.pt"
            _write_mock_hessian(h512, dim=128, scale=1.0)
            plan_auto = head_embed.validate_embed_head_plan(
                model_dir=base_dir, lm_head_rate="6.0", hessian_dir=hdir, allow_no_hessian=False
            )
            self.assertEqual(plan_auto.lm_head_hessian_path, h512)
            self.assertEqual(len(plan_auto.lm_head_hessian_fp), 64)
            self.assertEqual(plan_auto.lm_head_hessian_fp, hashlib.sha256(h512.read_bytes()).hexdigest())

            # Full-file SHA-256 detects interior byte edits outside 64 KiB sample windows!
            big_h = root / "big_hessian.pt"
            payload = bytearray(b"A" * (300 * 1024))
            big_h.write_bytes(payload)
            fp1 = head_embed.lm_head_hessian_fingerprint(big_h)
            payload[100 * 1024] = ord("B")  # strictly between head (0..64K) and mid (150K..214K)!
            big_h.write_bytes(payload)
            fp2 = head_embed.lm_head_hessian_fingerprint(big_h)
            self.assertNotEqual(fp1, fp2)

            # Verify validate_embed_head_plan(..., validate_hessian_contents=True) calls load_lm_head_hessian upfront!
            with mock.patch.object(
                head_embed, "load_lm_head_hessian", side_effect=ValueError("asymmetric Hessian")
            ) as m_load:
                with self.assertRaises(ValueError) as ctx_v:
                    head_embed.validate_embed_head_plan(
                        model_dir=base_dir,
                        lm_head_rate="6.0",
                        lm_head_hessian=h512,
                        validate_hessian_contents=True,
                    )
                self.assertIn("asymmetric Hessian", str(ctx_v.exception))
                m_load.assert_called_once_with(h512, expected_dim=128)

            # Multiple hessian_lm_head*.pt fails closed on ambiguity
            h128 = hdir / "hessian_lm_head_cal128.pt"
            _write_mock_hessian(h128, dim=128, scale=2.0)
            with self.assertRaises(ValueError) as ctx_amb:
                head_embed.validate_embed_head_plan(
                    model_dir=base_dir, lm_head_rate="6.0", hessian_dir=hdir, allow_no_hessian=False
                )
            self.assertIn("Multiple lm_head Hessian files", str(ctx_amb.exception))

            # Explicit --lm-head-hessian resolves ambiguity
            plan_exp = head_embed.validate_embed_head_plan(
                model_dir=base_dir,
                lm_head_rate="6.0",
                lm_head_hessian=h512,
                hessian_dir=hdir,
                allow_no_hessian=False,
            )
            self.assertEqual(plan_exp.lm_head_hessian_path, h512)

            # Nonexistent explicit --lm-head-hessian fails closed (never falls back!)
            with self.assertRaises(FileNotFoundError):
                head_embed.validate_embed_head_plan(
                    model_dir=base_dir,
                    lm_head_rate="6.0",
                    lm_head_hessian=root / "does_not_exist.pt",
                    hessian_dir=hdir,
                    allow_no_hessian=True,
                )

            with self.assertRaises(ValueError):
                head_embed.validate_embed_head_plan(model_dir=base_dir, lm_head_hessian=h512)


class TestHeadEmbedQuantizeFinalizeAndVerify(unittest.TestCase):
    def test_end_to_end_shards_resume_row_chunk_provenance_finalize_and_verify(self) -> None:
        # head_embed.py MUST be hashed into get_encoder_source_tag()!
        enc_src_tag = get_encoder_source_tag()
        self.assertEqual(len(enc_src_tag), 12)
        cuda_enc_src = (UTQ_ROOT / "python" / "utq" / "encode" / "cuda.py").read_text(encoding="utf-8")
        self.assertIn('"embed_head"', cuda_enc_src)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "demo_vlm"
            out_dir = root / "demo_utq"
            hdir = root / "hessians"
            out_dir.mkdir()
            hdir.mkdir()

            embed_pfx, layer_pfx = _make_base_checkpoint(
                base_dir, vocab=50, hidden=128, vlm_prefix=True, tie_word_embeddings=False, include_lm_head=True
            )
            _write_layer0_shard(out_dir, layer_pfx=layer_pfx, model_dir=base_dir, encoder_tag=enc_src_tag)

            h_file = hdir / "hessian_lm_head_cal512.pt"
            _write_mock_hessian(h_file, dim=128, scale=1.0)

            calls: list[str] = []

            def _counting_quant(item: dict[str, Any], enc: Any) -> _SyntheticQRes:
                calls.append(item["key"])
                return _fake_quantize_matrix(item, enc)

            # 1. Initial encode of embed_tokens @ 4.0 bpw (cb=2) and lm_head @ 5.0 bpw (cb=2)
            res1 = head_embed.quantize_embed_and_lm_head(
                model_dir=base_dir,
                out_dir=out_dir,
                embed_rate="4.0",
                lm_head_rate="5.0",
                hessian_dir=hdir,
                resume=True,
                allow_no_hessian=False,
                encoder_tag=enc_src_tag,
                row_chunk=16384,
                _quantize_fn=_counting_quant,
            )
            self.assertEqual(calls, ["embed", "lm_head"])
            self.assertFalse(res1["embed"]["resumed"])
            self.assertFalse(res1["lm_head"]["resumed"])
            self.assertEqual(res1["embed"]["shard"], "model-utq-embed.safetensors")
            self.assertEqual(res1["lm_head"]["shard"], "model-utq-lm_head.safetensors")
            self.assertEqual(res1["embed"]["bpw_x2"], 8)
            self.assertEqual(res1["embed"]["codebook_id"], 2)
            self.assertEqual(res1["lm_head"]["bpw_x2"], 10)
            self.assertEqual(res1["lm_head"]["codebook_id"], 2)

            emb_hdr, emb_ds, _ = read_safetensors_header(out_dir / "model-utq-embed.safetensors")
            self.assertEqual(emb_ds % 16384, 0)
            self.assertEqual(json.loads(emb_hdr["__metadata__"]["kind_map_json"]), {embed_pfx: "embedding"})
            self.assertEqual(json.loads(emb_hdr["__metadata__"]["orig_shapes_json"]), {embed_pfx: [50, 128]})
            self.assertEqual(emb_hdr["__metadata__"]["aux_row_chunk"], "16384")

            lm_hdr, lm_ds, _ = read_safetensors_header(out_dir / "model-utq-lm_head.safetensors")
            self.assertEqual(lm_ds % 16384, 0)
            self.assertEqual(json.loads(lm_hdr["__metadata__"]["kind_map_json"]), {"lm_head": "dense"})
            self.assertEqual(json.loads(lm_hdr["__metadata__"]["orig_shapes_json"]), {"lm_head": [50, 128]})
            self.assertEqual(lm_hdr["__metadata__"]["aux_row_chunk"], "16384")

            # 2. Resume with identical inputs -> 0 new encodings
            calls.clear()
            res2 = head_embed.quantize_embed_and_lm_head(
                model_dir=base_dir,
                out_dir=out_dir,
                embed_rate="4.0",
                lm_head_rate="5.0",
                hessian_dir=hdir,
                resume=True,
                allow_no_hessian=False,
                encoder_tag=enc_src_tag,
                row_chunk=16384,
                _quantize_fn=_counting_quant,
            )
            self.assertEqual(calls, [])
            self.assertTrue(res2["embed"]["resumed"])
            self.assertTrue(res2["lm_head"]["resumed"])

            # 3. Changing row_chunk invalidates resume on BOTH shards!
            res_rc = head_embed.quantize_embed_and_lm_head(
                model_dir=base_dir,
                out_dir=out_dir,
                embed_rate="4.0",
                lm_head_rate="5.0",
                hessian_dir=hdir,
                resume=True,
                allow_no_hessian=False,
                encoder_tag=enc_src_tag,
                row_chunk=32,
                _quantize_fn=_counting_quant,
            )
            self.assertEqual(calls, ["embed", "lm_head"])
            self.assertFalse(res_rc["embed"]["resumed"])
            self.assertFalse(res_rc["lm_head"]["resumed"])

            # 4. Mutate lm_head Hessian -> only lm_head re-encodes, embed still resumes!
            calls.clear()
            _write_mock_hessian(h_file, dim=128, scale=2.5)
            res3 = head_embed.quantize_embed_and_lm_head(
                model_dir=base_dir,
                out_dir=out_dir,
                embed_rate="4.0",
                lm_head_rate="5.0",
                hessian_dir=hdir,
                resume=True,
                allow_no_hessian=False,
                encoder_tag=enc_src_tag,
                row_chunk=32,
                _quantize_fn=_counting_quant,
            )
            self.assertEqual(calls, ["lm_head"])
            self.assertTrue(res3["embed"]["resumed"])
            self.assertFalse(res3["lm_head"]["resumed"])

            # 5. Finalize complete checkpoint with plan + verify passthrough exclusion + CLI verify
            plan_obj = {
                "schema_version": "utq.plan.v1",
                "model_dir_name": base_dir.name,
                "granularity": "layer",
                "layers": {"0": {"bpw_x2": 7, "cb_id": 0}},
            }
            fin = finalize_utq_dir(out_dir, complete_from=base_dir, plan=plan_obj, require_license=True)
            self.assertEqual(fin["packaging_mode"], "complete")
            self.assertEqual(fin["n_utq_shards"], 3)
            self.assertEqual(fin["n_passthrough_shards"], 1)
            self.assertEqual(fin["n_tensors"], 3)
            self.assertEqual(fin["n_passthrough_tensors"], 1)

            pt_hdr, _, _ = read_safetensors_header(out_dir / "model-utq-passthrough.safetensors")
            pt_keys = [k for k in pt_hdr if k != "__metadata__"]
            self.assertEqual(pt_keys, ["model.language_model.norm.weight"])

            utq_cfg = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertIn("embedding", utq_cfg["required_features"])
            self.assertEqual(utq_cfg["tensors"][embed_pfx]["kind"], "embedding")
            self.assertEqual(utq_cfg["tensors"][embed_pfx]["orig_shape"], [50, 128])
            self.assertEqual(utq_cfg["tensors"][embed_pfx]["shard"], "model-utq-embed.safetensors")
            self.assertEqual(utq_cfg["tensors"]["lm_head"]["kind"], "dense")
            self.assertEqual(utq_cfg["tensors"]["lm_head"]["orig_shape"], [50, 128])
            self.assertEqual(utq_cfg["tensors"]["lm_head"]["shard"], "model-utq-lm_head.safetensors")

            v_lib = verify_utq_dir(out_dir, strict_utq=True, strict_align=True, verify_hashes=True)
            self.assertTrue(v_lib["ok"])

            rc_v, out_v, err_v = _run_cli_inproc(["verify", str(out_dir), "--strict-align", "--check-sha256", "--json"])
            self.assertEqual(rc_v, 0, err_v)
            v_cli = json.loads(out_v)
            self.assertTrue(v_cli["ok"])
            self.assertTrue(v_cli["sha256_checked"])
            self.assertEqual(v_cli["n_utq_shards"], 3)

            rc_ie, out_ie, err_ie = _run_cli_inproc(["inspect", str(out_dir / "model-utq-embed.safetensors")])
            self.assertEqual(rc_ie, 0, err_ie)
            self.assertIn("4.0 bpw", out_ie)
            self.assertIn("gauss1024_i8", out_ie)
            self.assertIn("16 KiB", out_ie)

            rc_ih, out_ih, err_ih = _run_cli_inproc(["inspect", str(out_dir / "model-utq-lm_head.safetensors")])
            self.assertEqual(rc_ih, 0, err_ih)
            self.assertIn("5.0 bpw", out_ih)
            self.assertIn("gauss1024_i8", out_ih)

    def test_quantize_model_wiring_and_stale_aux_shard_pruning_on_rerun(self) -> None:
        """`quantize_model` wires embed/lm_head cleanly and prunes stale aux shards on rerun."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "demo_model"
            out_dir = root / "out_dir"
            out_dir.mkdir()
            embed_pfx, layer_pfx = _make_base_checkpoint(
                base_dir, vocab=50, hidden=128, vlm_prefix=False, tie_word_embeddings=False, include_lm_head=True
            )
            enc_tag = get_encoder_source_tag()
            # Pre-seed layer 0 so layer worker pool resumes cleanly without needing CUDA
            _write_layer0_shard(
                out_dir,
                layer_pfx=layer_pfx,
                model_dir=base_dir,
                encoder_tag=enc_tag,
                rate_x2=7,
                cb_id=0,
                scope="auto",
                adapter="hf_generic",
                used_hessian=False,
                hessian_fingerprint="none",
            )

            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(device_count=lambda: 1),
            )

            orig_q_aux = head_embed.quantize_embed_and_lm_head

            def _mock_q_aux(**kwargs: Any) -> dict[str, Any]:
                return orig_q_aux(**kwargs, _quantize_fn=_fake_quantize_matrix)

            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch}),
                mock.patch.object(head_embed, "quantize_embed_and_lm_head", side_effect=_mock_q_aux),
            ):
                # Run 1: with --embed-bpw 4.0 and --lm-head-bpw 5.0
                cfg1 = pipeline.QuantizeConfig(
                    model_dir=base_dir,
                    out_dir=out_dir,
                    bpw_spec="3.5",
                    gpus=[0],
                    allow_no_hessian=True,
                    embed_rate="4.0",
                    lm_head_rate="5.0",
                )
                s1 = pipeline.quantize_model(cfg1)
                self.assertEqual(s1["n_utq_shards"], 3)
                self.assertTrue((out_dir / "model-utq-embed.safetensors").is_file())
                self.assertTrue((out_dir / "model-utq-lm_head.safetensors").is_file())
                c1 = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
                self.assertIn(embed_pfx, c1["tensors"])
                self.assertIn("lm_head", c1["tensors"])

                # Run 2: keep --embed-bpw 4.0, OMIT --lm-head-bpw -> stale lm_head MUST be pruned!
                cfg2 = pipeline.QuantizeConfig(
                    model_dir=base_dir,
                    out_dir=out_dir,
                    bpw_spec="3.5",
                    gpus=[0],
                    allow_no_hessian=True,
                    embed_rate="4.0",
                    lm_head_rate=None,
                )
                s2 = pipeline.quantize_model(cfg2)
                self.assertEqual(s2["n_utq_shards"], 2)
                self.assertTrue((out_dir / "model-utq-embed.safetensors").is_file())
                self.assertFalse((out_dir / "model-utq-lm_head.safetensors").exists())
                c2 = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
                self.assertIn(embed_pfx, c2["tensors"])
                self.assertNotIn("lm_head", c2["tensors"])

                # Multi-process sharded no-finalize run with --layers [0] MUST preserve sibling embed shard!
                cfg_shard = pipeline.QuantizeConfig(
                    model_dir=base_dir,
                    out_dir=out_dir,
                    bpw_spec="3.5",
                    gpus=[0],
                    layers=[0],
                    allow_no_hessian=True,
                    finalize=False,
                    resume=True,
                )
                pipeline.quantize_model(cfg_shard)
                self.assertTrue((out_dir / "model-utq-embed.safetensors").is_file())

                # Run 3: rerun WITHOUT any aux flags -> stale embed shard MUST be pruned before finalize!
                cfg3 = pipeline.QuantizeConfig(
                    model_dir=base_dir,
                    out_dir=out_dir,
                    bpw_spec="3.5",
                    gpus=[0],
                    allow_no_hessian=True,
                    embed_rate=None,
                    lm_head_rate=None,
                )
                s3 = pipeline.quantize_model(cfg3)
                self.assertEqual(s3["n_utq_shards"], 1)
                self.assertFalse((out_dir / "model-utq-embed.safetensors").exists())
                self.assertFalse((out_dir / "model-utq-lm_head.safetensors").exists())
                c3 = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
                self.assertEqual(list(c3["tensors"].keys()), [layer_pfx])
                idx3 = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
                self.assertNotIn("model-utq-embed.safetensors", idx3["weight_map"].values())
                self.assertNotIn("model-utq-lm_head.safetensors", idx3["weight_map"].values())


class TestHeadEmbedCliAndDocsSync(unittest.TestCase):
    def test_quantize_cli_flags_validation_and_wiring(self) -> None:
        parser = cli.build_parser()
        ns = parser.parse_args([
            "quantize", "./m", "-o", "./out", "-b", "3.5",
            "--embed-bpw", "4.0",
            "--lm-head-bpw", "5.0",
            "--lm-head-hessian", "./h/hessian_lm_head_cal512.pt",
        ])
        self.assertEqual(ns.embed_bpw, "4.0")
        self.assertEqual(ns.lm_head_bpw, "5.0")
        self.assertEqual(ns.lm_head_hessian, "./h/hessian_lm_head_cal512.pt")

        for bad_argv in (
            ["quantize", "./m", "-o", "./out", "-b", "3.5", "--embed-bpw", "2.25"],
            ["quantize", "./m", "-o", "./out", "-b", "3.5", "--embed-bpw", "8.5"],
            ["quantize", "./m", "-o", "./out", "-b", "3.5", "--lm-head-bpw", "nan"],
            ["quantize", "./m", "-o", "./out", "-b", "3.5", "--lm-head-hessian", "h.pt"],
            ["quantize", "./m", "-o", "./out", "-b", "3.5", "--lm-head-bpw", "5.0", "--lm-head-hessian", "  "],
            ["quantize", "./m", "-o", "./out", "-b", "3.0", "--codebook-id", "0", "--embed-bpw", "4.0"],
            ["quantize", "./m", "-o", "./out", "-b", "4.5", "--codebook-id", "2", "--lm-head-bpw", "3.0"],
        ):
            rc, out, err = _run_cli_inproc([*bad_argv, "--json"])
            self.assertEqual(rc, 2, f"Expected exit 2 for {bad_argv}, got rc={rc} out={out} err={err}")
            self.assertEqual(err, "")
            payload = json.loads(out)
            self.assertFalse(payload["ok"])
            self.assertNotIn("Traceback", payload["error"])

    def test_cli_md_documents_new_quantize_flags(self) -> None:
        cli_md = (UTQ_ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
        for token in (
            "--embed-bpw",
            "--lm-head-bpw",
            "--lm-head-hessian",
            "lm_head.pt",
            "lm_head_hessian.pt",
            "H_lm_head",
        ):
            self.assertIn(token, cli_md, f"docs/cli.md missing documentation for {token!r}")
        parser = cli.build_parser()
        sub_actions = [a for a in parser._actions if isinstance(a, cli.argparse._SubParsersAction)]
        q_parser = sub_actions[0].choices["quantize"]
        for act in q_parser._actions:
            if act.help is cli.argparse.SUPPRESS:
                continue
            for opt in act.option_strings:
                if opt.startswith("--") and opt not in ("--help", "--debug"):
                    self.assertIn(opt, cli_md, f"Visible flag {opt} on `utq quantize` missing from docs/cli.md")


if __name__ == "__main__":
    unittest.main()
