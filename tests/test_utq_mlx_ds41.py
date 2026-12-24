# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for DeepSeek-V4.1 Apple Silicon MLX & oMLX 0.8.7/0.8.8 support (no GPU/network)."""
from __future__ import annotations

from contextlib import ExitStack
import json
import pathlib
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest(f"numpy not installed: {exc}") from exc

from utq.pack.writer import TensorWriteSpec, write_aligned_safetensors_streaming
from utq.mlx import deepseek_v41, ds41_engram, dual_rate, omlx, omlx_ds41, omlx_ds41_hooks
from utq_mlx_fixtures import HAS_MLX


class TestDS41PrefixAndMapping(unittest.TestCase):
    def test_translate_dense_prefixes_vlm_and_omlx(self) -> None:
        cases = (
            ("L0.attn.wq_a", True, "language_model.layers.0.attn.wq_a"),
            ("L0.attn.wkv", False, "language_model.layers.0.attn.wkv"),
            ("L39.attn.wo_b", True, "language_model.layers.39.attn.wo_b"),
            ("L0.moe.shared.0.w1", True, "language_model.layers.0.ffn.shared_experts.gate_proj"),
            ("L0.moe.shared.0.w2", True, "language_model.layers.0.ffn.shared_experts.down_proj"),
            ("L0.moe.shared.0.w3", True, "language_model.layers.0.ffn.shared_experts.up_proj"),
            ("L0.moe.shared.0.w1", False, "language_model.layers.0.ffn.shared_experts.w1"),
            ("L0.moe.shared.0.w2", False, "language_model.layers.0.ffn.shared_experts.w2"),
            ("L0.moe.shared.0.w3", False, "language_model.layers.0.ffn.shared_experts.w3"),
            ("L1.engram.wkv", False, "language_model.layers.1.engram.wkv"),
            ("L14.engram.wkv", True, "language_model.layers.14.engram.wkv"),
            ("L40.attn.wq_a", False, "language_model.mtp.0.attn.wq_a"),
            ("L42.moe.shared.0.w3", False, "language_model.mtp.2.ffn.shared_experts.w3"),
            ("layers.40.ffn.shared_experts.w1", True, "language_model.mtp.0.ffn.shared_experts.gate_proj"),
            ("layers.40.ffn.shared_experts.w1", False, "language_model.mtp.0.ffn.shared_experts.w1"),
            ("dspark.main_proj", False, "language_model.mtp.0.main_proj"),
            ("head", False, "language_model.head"),
            ("lm_head", True, "language_model.head"),
        )
        for pfx, vlm_style, expected in cases:
            with self.subTest(pfx=pfx, vlm_style=vlm_style):
                self.assertEqual(
                    deepseek_v41.translate_ds41_dense_prefix(pfx, n_layers=40, vlm_style=vlm_style),
                    expected,
                )

    def test_woa_group_and_mtp_detection(self) -> None:
        self.assertEqual(deepseek_v41.parse_woa_group_prefix("L0.attn.wo_a.0"), ("layers.0.attn.wo_a", 0))
        self.assertEqual(deepseek_v41.parse_woa_group_prefix("L39.attn.wo_a.7"), ("layers.39.attn.wo_a", 7))
        self.assertEqual(deepseek_v41.parse_woa_group_prefix("L40.attn.wo_a.3"), ("mtp.0.attn.wo_a", 3))
        self.assertEqual(deepseek_v41.parse_woa_group_prefix("L42.attn.wo_a.5"), ("mtp.2.attn.wo_a", 5))
        self.assertEqual(
            deepseek_v41.parse_woa_group_prefix("language_model.layers.4.attn.wo_a.2"),
            ("layers.4.attn.wo_a", 2),
        )
        self.assertEqual(deepseek_v41.parse_woa_group_prefix("layers.40.attn.wo_a.0"), ("mtp.0.attn.wo_a", 0))
        self.assertEqual(
            deepseek_v41.parse_woa_group_prefix("language_model.layers.41.attn.wo_a.7"), ("mtp.1.attn.wo_a", 7)
        )
        self.assertIsNone(deepseek_v41.parse_woa_group_prefix("L0.attn.wo_b"))

        self.assertTrue(deepseek_v41.is_ds41_mtp_prefix("L40.attn.wq_a"))
        self.assertTrue(deepseek_v41.is_ds41_mtp_prefix("layers.41.ffn.experts.w1"))
        self.assertTrue(deepseek_v41.is_ds41_mtp_prefix("language_model.layers.41.attn.wo_a.7"))
        self.assertTrue(deepseek_v41.is_ds41_mtp_prefix("dspark.main_proj"))
        self.assertTrue(deepseek_v41.is_ds41_mtp_prefix("mtp.0.ffn.experts"))
        self.assertFalse(deepseek_v41.is_ds41_mtp_prefix("L39.attn.wq_a"))
        self.assertFalse(deepseek_v41.is_ds41_mtp_prefix("layers.39.ffn.experts.w1"))
        self.assertFalse(deepseek_v41.is_ds41_mtp_prefix("language_model.layers.39.attn.wo_a.7"))

        self.assertEqual(omlx_ds41._ds41_moe_path("layers.0.ffn.experts", 40), "language_model.layers.0.ffn.experts")
        self.assertEqual(omlx_ds41._ds41_moe_path("layers.40.ffn.experts", 40), "language_model.mtp.0.ffn.experts")
        self.assertEqual(omlx_ds41._ds41_moe_path("mtp.2.ffn.experts", 40), "language_model.mtp.2.ffn.experts")

        # Mixed triplet detection must honor both manifest per_expert and .trellis_flat in weight_map.
        roles = {"gate": "p.w1", "up": "p.w3", "down": "p.w2"}
        uni_cfg = {"p.w1": {}, "p.w3": {}, "p.w2": {}}
        self.assertFalse(omlx_ds41._is_moe_triplet_per_expert(roles, uni_cfg, {"p.w1.trellis": "s"}))
        self.assertTrue(
            omlx_ds41._is_moe_triplet_per_expert(roles, uni_cfg, {"p.w1.trellis": "s", "p.w2.trellis_flat": "s"})
        )
        self.assertTrue(
            omlx_ds41._is_moe_triplet_per_expert(roles, {**uni_cfg, "p.w3": {"per_expert": True}}, {})
        )

    def test_is_base_key_owned(self) -> None:
        conv = types.SimpleNamespace(mapped=lambda k: k if k.startswith("vision.") else f"language_model.{k}")
        owned = {"language_model.layers.0.ffn.experts", "language_model.layers.0.attn.wq_a", "language_model.head"}
        self.assertTrue(omlx_ds41._is_base_key_owned("layers.0.ffn.experts.17.w1.weight", owned, conv))
        self.assertTrue(omlx_ds41._is_base_key_owned("layers.0.ffn.experts.17.w2.scale", owned, conv))
        self.assertTrue(omlx_ds41._is_base_key_owned("layers.0.attn.wq_a.weight", owned, conv))
        self.assertTrue(omlx_ds41._is_base_key_owned("layers.0.attn.wq_a.scale", owned, conv))
        self.assertTrue(omlx_ds41._is_base_key_owned("head.weight", owned, conv))
        self.assertFalse(omlx_ds41._is_base_key_owned("layers.0.attn.wq_b.weight", owned, conv))
        self.assertFalse(omlx_ds41._is_base_key_owned("layers.0.ffn.gate.weight", owned, conv))
        self.assertFalse(omlx_ds41._is_base_key_owned("vision.blocks.0.norm1.weight", owned, conv))


class TestDS41EngramSelectiveRead(unittest.TestCase):
    def test_selective_reader_skips_engram_table(self) -> None:
        class _FakeArr:
            def __init__(self, data: np.ndarray, dtype: str) -> None:
                self.data = data
                self.shape = data.shape
                self.dtype = dtype

            def view(self, dt: str, stream: object = None) -> _FakeArr:
                return _FakeArr(self.data, dt)

            def astype(self, dt: str) -> _FakeArr:
                return _FakeArr(self.data, dt)

        fake_mx = types.SimpleNamespace(
            bfloat16="bf16", float16="f16", float32="f32",
            uint32="u32", int32="i32", int64="i64", uint8="u8", int8="i8", cpu="cpu",
            array=lambda a: _FakeArr(np.asarray(a), str(np.asarray(a).dtype)),
        )
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "model-00047-of-00048.safetensors"
            write_aligned_safetensors_streaming(
                sp,
                [
                    TensorWriteSpec("layers.1.engram.embed.weight", "F8_E4M3", [8, 64], b"\x11" * (8 * 64)),
                    TensorWriteSpec("layers.1.engram.embed.scale", "F8_E8M0", [8, 2], b"\x7f" * (8 * 2)),
                    TensorWriteSpec("layers.1.engram.q_weight", "BF16", [4, 8], b"\x00\x3f" * (4 * 8)),
                    TensorWriteSpec("layers.1.engram.wkv.weight", "F8_E4M3", [32, 32], b"\x22" * (32 * 32)),
                ],
            )
            loaded = ds41_engram.load_safetensors_selected_mlx(
                fake_mx,
                sp,
                exclude_keys={"layers.1.engram.embed.weight", "layers.1.engram.embed.scale"},
            )
            self.assertEqual(sorted(loaded.keys()), ["layers.1.engram.q_weight", "layers.1.engram.wkv.weight"])
            self.assertEqual(loaded["layers.1.engram.q_weight"].dtype, "bf16")
            self.assertEqual(loaded["layers.1.engram.q_weight"].shape, (4, 8))
            self.assertEqual(loaded["layers.1.engram.wkv.weight"].dtype, "u8")
            self.assertEqual(loaded["layers.1.engram.wkv.weight"].shape, (32, 32))


class TestDS41OmlxDispatchAndHooks(unittest.TestCase):
    def test_is_ds41_checkpoint_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self.assertFalse(omlx_ds41.is_ds41_checkpoint(root))
            (root / "utq_config.json").write_text("{}", encoding="utf-8")
            self.assertFalse(omlx_ds41.is_ds41_checkpoint(root))
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}), encoding="utf-8")
            self.assertFalse(omlx_ds41.is_ds41_checkpoint(root))
            (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}), encoding="utf-8")
            self.assertTrue(omlx_ds41.is_ds41_checkpoint(root))

            # Overlay directory with bundled base_weights/config.json
            ov = pathlib.Path(td) / "ov"
            (ov / "base_weights").mkdir(parents=True)
            (ov / "utq_config.json").write_text("{}", encoding="utf-8")
            (ov / "base_weights" / "config.json").write_text(
                json.dumps({"model_type": "deepseek_v41"}), encoding="utf-8"
            )
            self.assertTrue(omlx_ds41.is_ds41_checkpoint(ov))

    def test_omlx_adapter_routes_ds41_on_087_and_088_with_pin_fallback(self) -> None:
        import hashlib
        import inspect

        def fake_loader(model_name: str, *, is_vlm: bool):
            return ("orig", model_name, is_vlm)

        digest = hashlib.sha256(inspect.getsource(fake_loader).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "utq_config.json").write_text("{}", encoding="utf-8")
            (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}), encoding="utf-8")

            for ver in ("0.8.7", "0.8.8"):
                with (
                    mock.patch.object(omlx, "_LOADER", digest),
                    mock.patch.object(omlx, "env_bool", return_value=True),
                    mock.patch.object(omlx_ds41, "load_omlx_deepseek_v41", return_value=("ds41_m", "ds41_p")) as m_ld,
                ):
                    dispatch = omlx._adapter(ver, fake_loader)
                    self.assertEqual(dispatch(root, is_vlm=True), ("ds41_m", "ds41_p"))
                    m_ld.assert_called_once_with(root, version=ver, fused=True, hooks=None)

            # Pin drift falls back cleanly to fused=False.
            with (
                mock.patch.object(omlx, "_LOADER", digest),
                mock.patch.object(omlx, "env_bool", return_value=True),
                mock.patch.object(
                    omlx_ds41,
                    "load_omlx_deepseek_v41",
                    side_effect=[omlx._PinError("drift"), ("ds41_unfused", "ds41_p")],
                ) as m_ld,
                self.assertLogs(omlx._LOG, "WARNING"),
            ):
                dispatch = omlx._adapter("0.8.8", fake_loader)
                self.assertEqual(dispatch(root, is_vlm=True), ("ds41_unfused", "ds41_p"))
                self.assertEqual(m_ld.call_count, 2)
                self.assertEqual(m_ld.call_args_list[0].kwargs["fused"], True)
                self.assertEqual(m_ld.call_args_list[1].kwargs["fused"], False)

    def test_ds41_hooks_are_scoped_idempotent_and_restorable(self) -> None:
        class _FakeLin:
            def __init__(self, out_f: int, in_f: int) -> None:
                self.out_features, self.in_features = out_f, in_f

            def __call__(self, x):
                return ("utq_lin", x)

        class _FakeGrp:
            pass

        class _FakeSw:
            pass

        class _FakePE:
            pass

        def orig_proj(x, w):
            return ("orig_proj", x, w)

        class _FakeMoE:
            def __call__(self, x, image_mask, sequence_start=False, *, routing=None):
                return ("orig_moe", x)

        def orig_woa(att):
            return ("orig_woa", att)

        def orig_sup(blk, c):
            return False

        def orig_noop(*a, **kw):
            return ("orig", a, kw)

        head_mod = types.SimpleNamespace(project_logits=orig_proj)
        lang_mod = types.SimpleNamespace(project_logits=orig_proj, MoE=_FakeMoE)
        dspark_mod = types.SimpleNamespace(project_logits=orig_proj)
        mtp_mod = types.SimpleNamespace(project_logits=orig_proj)
        fused_mod = types.SimpleNamespace(
            _woa_mxfp8=orig_woa, supported=orig_sup, decode_block=orig_noop, decode_attention=orig_noop,
            _qa_kv_nb=orig_noop, _q_nb=orig_noop, _out_nb=orig_noop, _ffn_nb=orig_noop,
            draft_block_nb=orig_noop, _fused_projection=lambda _p: False,
        )
        mods = {
            "head": head_mod, "language": lang_mod, "dspark": dspark_mod, "mtp": mtp_mod,
            "decode_fused": fused_mod, "decode_moe": types.SimpleNamespace(),
            "decode_nax": types.SimpleNamespace(), "quantization": types.SimpleNamespace(),
        }
        fake_mx = types.SimpleNamespace(float32="f32", bfloat16="bf16")

        class _F32Out:
            def __init__(self, v, dtype="bf16"):
                self.v = v
                self.dtype = dtype

            def astype(self, dt):
                return _F32Out((self.v, dt), dtype=dt)

        class _FakeHeadProj:
            out_features = 128
            in_features = 64

            def __call__(self, x):
                return ("proj_dtype", x.dtype, x.v)

        sentinel = omlx_ds41_hooks._UTQHeadWeightSentinel(_FakeHeadProj())
        fake_x = _F32Out("x", dtype="bf16")

        with (
            mock.patch.object(omlx_ds41_hooks, "_get_utq_mlx_linear_cls", return_value=_FakeLin),
            mock.patch.object(omlx_ds41_hooks, "_get_utq_mlx_grouped_linear_cls", return_value=_FakeGrp),
            mock.patch.object(omlx_ds41_hooks, "_get_utq_mlx_switch_glu_cls", return_value=_FakeSw),
            mock.patch.object(omlx_ds41_hooks, "_get_utq_mlx_per_expert_switch_glu_cls", return_value=_FakePE),
        ):
            with ExitStack() as hooks:
                omlx_ds41_hooks._install_ds41_hooks(fake_mx, mods, fused=True, hooks=hooks)
                wrapped_proj = head_mod.project_logits
                # Idempotent second install does not double-wrap.
                omlx_ds41_hooks._install_ds41_hooks(fake_mx, mods, fused=True, hooks=hooks)
                self.assertIs(head_mod.project_logits, wrapped_proj)
                self.assertIs(lang_mod.project_logits, wrapped_proj)
                self.assertIs(dspark_mod.project_logits, wrapped_proj)
                self.assertIs(mtp_mod.project_logits, wrapped_proj)
                # Non-UTQ weight delegates untouched.
                self.assertEqual(head_mod.project_logits("x", "raw_w"), ("orig_proj", "x", "raw_w"))
                # UTQ sentinel casts input to FP32 BEFORE calling proj (no BF16 rounding of logits).
                self.assertEqual(head_mod.project_logits(fake_x, sentinel), ("proj_dtype", "f32", ("x", "f32")))
                # UTQ grouped wo_a returns None in _woa_mxfp8; non-UTQ delegates.
                self.assertIsNone(fused_mod._woa_mxfp8(types.SimpleNamespace(wo_a=_FakeGrp())))
                other_att = types.SimpleNamespace(wo_a=object())
                self.assertEqual(fused_mod._woa_mxfp8(other_att), ("orig_woa", other_att))
                # Instance-scoped fusion gate: fused=False UTQ block returns False even with fused hooks active.
                blk_unfused = types.SimpleNamespace(
                    _utq_ds41_fused=False,
                    attn=types.SimpleNamespace(wo_a=_FakeGrp()),
                    ffn=types.SimpleNamespace(experts=_FakePE()),
                )
                self.assertFalse(fused_mod.supported(blk_unfused, types.SimpleNamespace()))
            # ExitStack restores EVERY hooked attribute cleanly.
            self.assertIs(head_mod.project_logits, orig_proj)
            self.assertIs(lang_mod.project_logits, orig_proj)
            self.assertIs(dspark_mod.project_logits, orig_proj)
            self.assertIs(mtp_mod.project_logits, orig_proj)
            self.assertIs(fused_mod._woa_mxfp8, orig_woa)
            self.assertIs(fused_mod.supported, orig_sup)
            self.assertIs(fused_mod.decode_block, orig_noop)
            self.assertIs(fused_mod.draft_block_nb, orig_noop)

    def test_core_pin_error_falls_back_to_stock_mlx_and_partial_hook_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td) / "ds41_utq"
            mdir.mkdir()
            (mdir / "utq_config.json").write_text("{}", encoding="utf-8")
            (mdir / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}), encoding="utf-8")

            def _orig(model_name, *, is_vlm):
                return ("orig", model_name, is_vlm)

            core_err = omlx._PinError("drifted language module")
            core_err.core = True  # type: ignore[attr-defined]
            calls = []

            def _fake_load_ds41(name, *, version, fused, hooks=None):
                calls.append(fused)
                raise core_err

            with (
                mock.patch.object(omlx, "_check"),
                mock.patch.object(omlx_ds41, "load_omlx_deepseek_v41", side_effect=_fake_load_ds41),
                mock.patch("utq.mlx.load", return_value=("stock_mlx", "proc")) as m_stock,
                mock.patch.object(omlx, "_install", return_value=None),
            ):
                adapter = omlx._adapter("0.8.8", _orig)
                res = adapter(mdir, is_vlm=True)
                self.assertEqual(res, ("stock_mlx", "proc"))
                self.assertEqual(calls, [True])  # Did NOT retry broken native loader on core drift.
                m_stock.assert_called_once()

        # Partial hook installation error rolls back already-patched attributes.
        def orig_proj(x, w):
            return (x, w)

        head_mod = types.SimpleNamespace(project_logits=orig_proj)
        lang_mod = types.SimpleNamespace(project_logits=orig_proj, MoE=type("MoE", (), {"__call__": lambda s: None}))
        bad_fused = types.SimpleNamespace()  # missing _woa_mxfp8 triggers AttributeError mid-install
        mods = {
            "head": head_mod, "language": lang_mod,
            "dspark": types.SimpleNamespace(project_logits=orig_proj),
            "mtp": types.SimpleNamespace(project_logits=orig_proj),
            "decode_fused": bad_fused, "decode_moe": types.SimpleNamespace(),
            "decode_nax": types.SimpleNamespace(), "quantization": types.SimpleNamespace(),
        }
        with (
            mock.patch.object(omlx_ds41_hooks, "_get_utq_mlx_linear_cls", return_value=type("L", (), {})),
            mock.patch.object(omlx_ds41_hooks, "_get_utq_mlx_grouped_linear_cls", return_value=type("G", (), {})),
            mock.patch.object(omlx_ds41_hooks, "_get_utq_mlx_switch_glu_cls", return_value=type("S", (), {})),
            mock.patch.object(
                omlx_ds41_hooks, "_get_utq_mlx_per_expert_switch_glu_cls", return_value=type("P", (), {})
            ),
        ):
            with self.assertRaises(AttributeError):
                omlx_ds41_hooks._install_ds41_hooks(types.SimpleNamespace(float32="f32"), mods, fused=True, hooks=None)
            self.assertIs(head_mod.project_logits, orig_proj)
            self.assertIs(lang_mod.project_logits, orig_proj)
            # Unfused retry (fused=False) must NOT access decode_fused._woa_mxfp8 when decode_fused drifted.
            orig_sup = lambda blk, c: True  # noqa: E731
            drifted_fused = types.SimpleNamespace(supported=orig_sup)
            rb = omlx_ds41_hooks._install_ds41_hooks(
                types.SimpleNamespace(float32="f32"), {**mods, "decode_fused": drifted_fused}, fused=False, hooks=None
            )
            rb()
            self.assertIs(drifted_fused.supported, orig_sup)
            # Missing decode_fused.supported MUST fail closed with core _PinError (and roll back hooks).
            with self.assertRaises(omlx._PinError) as ctx:
                omlx_ds41_hooks._install_ds41_hooks(
                    types.SimpleNamespace(float32="f32"), {**mods, "decode_fused": types.SimpleNamespace()},
                    fused=False, hooks=None,
                )
            self.assertTrue(getattr(ctx.exception, "core", False))
            self.assertIs(head_mod.project_logits, orig_proj)

    def test_engram_validator_and_selective_reader_reject_malformed_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "bad_engram.safetensors"
            w = np.arange(32 * 64, dtype=np.uint8).reshape(32, 64)
            write_aligned_safetensors_streaming(
                sp, [TensorWriteSpec("layers.1.engram.embed.weight", "F8_E4M3", [32, 64], w.tobytes())],
            )
            from utq._core.paths import read_safetensors_header

            hdr, poff, _ = read_safetensors_header(sp)
            # 1. Unscaled F8_E4M3 MUST fail closed (never treated as raw uint8 integers!).
            with self.assertRaisesRegex(ValueError, "Unscaled DS4.1 Engram"):
                ds41_engram.validate_engram_descriptors(sp, hdr["layers.1.engram.embed.weight"], poff, None, None, 0)
            # 2. Negative / OOB payload offsets MUST fail closed.
            bad_neg = {"dtype": "BF16", "shape": [4, 8], "data_offsets": [-64, 0]}
            with self.assertRaisesRegex(ValueError, "Out-of-bounds"):
                ds41_engram.validate_engram_descriptors(sp, bad_neg, poff, None, None, 0)
            bad_oob = {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 9999999]}
            with self.assertRaisesRegex(ValueError, "Out-of-bounds"):
                ds41_engram.validate_engram_descriptors(sp, bad_oob, poff, None, None, 0)
            # 3. Affine biases on a different shard MUST fail closed when require_same_bias_shard=True.
            sp2 = pathlib.Path(td) / "other.safetensors"
            sp2.write_bytes(sp.read_bytes())
            u32_w = {"dtype": "U32", "shape": [4, 8], "data_offsets": [0, 128]}
            f16_s = {"dtype": "F16", "shape": [4, 2], "data_offsets": [0, 16]}
            with self.assertRaisesRegex(ValueError, "must share scales shard"):
                ds41_engram.validate_engram_descriptors(
                    sp, u32_w, poff, sp, f16_s, poff,
                    bias_file=sp2, bias_info=f16_s, bias_payload_off=poff,
                    expected_dims=64, require_same_bias_shard=True,
                )
            # 4. Native oMLX mode rejects U8/I8 weights, U8 scales, mxfp4, and mismatched affine config.
            u8_w = {"dtype": "U8", "shape": [4, 64], "data_offsets": [0, 256]}
            u8_s = {"dtype": "U8", "shape": [4, 2], "data_offsets": [0, 8]}
            fp8_w = {"dtype": "F8_E4M3", "shape": [4, 64], "data_offsets": [0, 256]}
            fp4_s = {"dtype": "F8_E8M0", "shape": [4, 4], "data_offsets": [0, 16]}
            for wi, si in ((u8_w, fp4_s), (fp8_w, u8_s), (fp8_w, fp4_s)):
                with self.assertRaisesRegex(ValueError, "Native oMLX DiskEngramEmbedding rejects"):
                    ds41_engram.validate_engram_descriptors(sp, wi, poff, sp, si, poff, omlx_native=True)
            with self.assertRaisesRegex(ValueError, "!= config"):
                ds41_engram.validate_engram_descriptors(
                    sp, u32_w, poff, sp, f16_s, poff, bias_file=sp, bias_info=f16_s, bias_payload_off=poff,
                    expected_dims=64, omlx_native=True, expected_affine_bits=8, expected_affine_group_size=32,
                )
            # 5. Mixed shard with unscaled F8_E4M3 Engram MUST fail closed in prepare_mlx_engram_offload.
            mix_sp = pathlib.Path(td) / "mixed_engram.safetensors"
            write_aligned_safetensors_streaming(
                mix_sp,
                [
                    TensorWriteSpec("layers.1.engram.embed.weight", "F8_E4M3", [32, 64], w.tobytes()),
                    TensorWriteSpec("layers.0.norm.weight", "F32", [16], np.ones(16, dtype=np.float32).tobytes()),
                ],
            )
            fake_eng = types.SimpleNamespace(embed=types.SimpleNamespace(weight=np.zeros((32, 64))))
            fake_model = types.SimpleNamespace(
                language_model=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(), types.SimpleNamespace(engram=fake_eng)]
                )
            )
            with mock.patch.object(
                ds41_engram, "_get_offloaded_utq_engram_cls",
                return_value=lambda *a, **kw: ds41_engram.validate_engram_descriptors(*a[:6], **{
                    k: kw[k] for k in ("bias_file", "bias_info", "bias_payload_off", "expected_dims") if k in kw
                }),
            ):
                with self.assertRaisesRegex(ValueError, "Unscaled DS4.1 Engram"):
                    ds41_engram.prepare_mlx_engram_offload(fake_model, [mix_sp])

    def test_setup_dual_rate_skips_ineligible_per_expert_modules(self) -> None:
        class _FakePE:
            _dual_rate = None
            _try_dual_rate = False

        pe_ineligible = _FakePE()
        blk = types.SimpleNamespace()
        model = types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[blk], mtp=[]))
        log = mock.MagicMock()
        with mock.patch.object(dual_rate, "DualRate", side_effect=ValueError("ineligible 128-expert MTP geometry")):
            n_dual = omlx_ds41_hooks._setup_ds41_dual_rate(
                model, [pe_ineligible], _FakePE, fused=True, want_dual=True, log=log,
            )
        self.assertEqual(n_dual, 0)
        self.assertIsNone(pe_ineligible._dual_rate)
        self.assertFalse(pe_ineligible._try_dual_rate)
        self.assertTrue(getattr(blk, "_utq_ds41_fused", False))
        log.warning.assert_called_once()


class TestDS41DualBankAndGroupedLinear(unittest.TestCase):
    def test_ds41_dual_bank_route_table_3_triplets(self) -> None:
        # Exact mix-2.50-2x6000 L000 3-triplet split: 153 (3,3,3), 130 (3,3,6), 101 (6,6,6).
        class _B(dict):
            _layout = "lane_major"
            _all_reduce_group = _custom_activation = prefill_threshold = None
            strict_bounds = exact_fp32 = False
            min_slots_per_expert = 2.0
            act_mode = 1
            swiglu_limit = 10.0
            linear_beta = 0.0
            gate_s_u = up_s_u = object()
            down_s_u = object()
            _geom_sig = ()

            def _current_geom_sig(self):
                return ()

        b_spec = [((0, 3), (0, 3), 153), ((0, 3), (0, 6), 130), ((0, 6), (0, 6), 101)]
        buckets = []
        experts_lists = []
        cur = 0
        for (gc, gr), (dc, dr), cnt in b_spec:
            b = _B()
            b.gate_codebook_id = b.up_codebook_id = gc
            b.gate_rate_x2 = b.up_rate_x2 = gr
            b.down_codebook_id, b.down_rate_x2 = dc, dr
            gu = (72, gr, gc, 2304, 5120, 0)
            dn = (160, dr, dc, 5120, 2304, 0)
            b._validated_geom = (cnt, 5120, 2304, 5120, *gu, *gu, *dn, 1, 0x41200000, 0)
            buckets.append(b)
            experts_lists.append(list(range(cur, cur + cnt)))
            cur += cnt
        routes_gu = [i if i < 283 else ((1 << 16) | (i - 283)) for i in range(384)]
        routes_dn = [i if i < 153 else ((1 << 16) | (i - 153)) for i in range(384)]
        banks = {
            "gu_pair": ((0, 3), (0, 6)), "dn_pair": ((0, 3), (0, 6)),
            "routes_gu": routes_gu, "routes_dn": routes_dn,
        }
        sw = types.SimpleNamespace(
            buckets=buckets, strict_bounds=False, _all_reduce_group=None, _dual_banks=banks,
            num_experts=384, input_dims=5120, hidden_dims=2304, output_dims=5120,
            _bucket_experts=experts_lists,
        )
        r_gu, r_dn, gp, dp = dual_rate._route_table(sw)
        self.assertEqual(gp, (0, 3, 0, 6))
        self.assertEqual(dp, (0, 3, 0, 6))
        self.assertEqual(r_gu, routes_gu)
        self.assertEqual(r_dn, routes_dn)
        self.assertNotEqual(r_gu, r_dn)

    @unittest.skipUnless(HAS_MLX, "requires UTQ_RUN_METAL_GPU_TESTS=1 and MLX Metal")
    def test_grouped_woa_exact_rows_and_f32_head_live_mlx(self) -> None:
        import mlx.core as mx
        from utq.mlx.linear import _get_utq_mlx_linear_cls

        lin_cls = _get_utq_mlx_linear_cls()
        grp_cls = deepseek_v41._get_utq_mlx_grouped_linear_cls()
        f32_head_cls = deepseek_v41._get_utq_mlx_f32_head_cls()

        # Construct 8 groups matching DS4.1 wo_a geometry (R=1024, K=4096 -> Ultra SK boundary at rows=9!).
        g_cnt, r_out, k_in, rx2, cid = 8, 1024, 4096, 8, 2
        groups = []
        rng = mx.random.key(7)
        for i in range(g_cnt):
            k1, k2, k3, rng = mx.random.split(rng, 4)
            tw = mx.random.randint(0, 1 << 30, (r_out // 32, k_in // 8, 4 * rx2), dtype=mx.uint32, key=k1)
            sr = mx.random.uniform(0.01, 0.05, (r_out,), dtype=mx.float32, key=k2)
            su = mx.random.randint(0, 1 << 30, (k_in // 32,), dtype=mx.uint32, key=k3)
            lin = lin_cls(tw, sr, su, codebook_id=cid, orig_shape=(r_out, k_in))
            lin._exact_rows = True
            groups.append(lin)
        woa = grp_cls(groups, groups_axis=2)
        x16 = mx.random.normal((16, g_cnt * k_in), dtype=mx.bfloat16, key=rng)
        mx.eval(x16)
        ref_rows = [woa(x16[r : r + 1]) for r in range(16)]
        ref_all = mx.concatenate(ref_rows, axis=0)
        mx.eval(ref_all)
        for rows in (2, 5, 9, 16):
            got = woa(x16[:rows])
            mx.eval(got)
            self.assertTrue(
                bool(mx.array_equal(got, ref_all[:rows]).item()),
                f"UTQMLXGroupedLinear exact_rows=True disagreed with singleton at rows={rows}",
            )

        # UTQMLXFloat32Head must emit true unrounded FP32 logits (not rounded through BF16).
        head = f32_head_cls(groups[0])
        xh = mx.random.normal((1, 1, k_in), dtype=mx.bfloat16, key=rng)
        y_f32 = head(xh)
        mx.eval(y_f32)
        self.assertEqual(y_f32.dtype, mx.float32)
        # True FP32 values have non-zero lower mantissa bits (not all equal to BF16 round-trip).
        self.assertFalse(bool(mx.array_equal(y_f32, y_f32.astype(mx.bfloat16).astype(mx.float32)).item()))

    @unittest.skipUnless(HAS_MLX, "requires UTQ_RUN_METAL_GPU_TESTS=1 and MLX Metal")
    def test_dual_bank_storage_and_forced_bm_parity_live_mlx(self) -> None:
        import mlx.core as mx
        from utq._core.env import temporary_env
        from utq.mlx.per_expert import _get_utq_mlx_per_expert_switch_glu_cls

        pe_cls = _get_utq_mlx_per_expert_switch_glu_cls()
        # Real 3-triplet ragged construction: 10 (3,3,3) + 8 (3,3,6) + 6 (6,6,6) = 24 experts.
        num_e, h, inter = 24, 256, 256
        gu_rates = [3] * 18 + [6] * 6
        dn_rates = [3] * 10 + [6] * 14
        rng = mx.random.key(19)

        def _make_ragged(rates: list[int], out_d: int, in_d: int, s_u: Any) -> dict[str, Any]:
            nonlocal rng
            n_rt, n_cb = out_d // 32, in_d // 8
            chunks = []
            for r in rates:
                k, rng = mx.random.split(rng)
                chunks.append(mx.random.randint(0, 1 << 30, (n_rt * n_cb * 4 * r,), dtype=mx.uint32, key=k))
            k2, rng = mx.random.split(rng)
            return {
                "per_expert": True,
                "trellis_flat": mx.concatenate(chunks, axis=0),
                "expert_bpw_x2": mx.array(rates, dtype=mx.uint8),
                "expert_codebook_id": mx.zeros((num_e,), dtype=mx.uint8),
                "s_row": mx.random.uniform(0.01, 0.05, (num_e, out_d), dtype=mx.float32, key=k2),
                "s_u": s_u,
                "orig_shape": (num_e, out_d, in_d),
            }

        k_gu, k_dn, rng = mx.random.split(rng, 3)
        su_gu = mx.random.randint(0, 1 << 30, (h // 32,), dtype=mx.uint32, key=k_gu)
        su_dn = mx.random.randint(0, 1 << 30, (inter // 32,), dtype=mx.uint32, key=k_dn)
        with mock.patch.dict(dual_rate._SUPPORTED_GEOMS, {(num_e, h, inter): 6}):
            sw = pe_cls(
                _make_ragged(gu_rates, inter, h, su_gu),
                _make_ragged(gu_rates, inter, h, su_gu),
                _make_ragged(dn_rates, h, inter, su_dn),
                act_mode=1, swiglu_limit=10.0, layout="lane_major",
            )
            banks = getattr(sw, "_dual_banks", None)
            self.assertIsNotNone(banks)
            self.assertEqual(len(sw.buckets), 3)
            self.assertNotEqual(banks["routes_gu"], banks["routes_dn"])

            # 1. Forced BM=16 (UTQ_MLX_NAX_MOE=0) + DECODE signed/unsigned sentinels.
            with temporary_env({"UTQ_MLX_NAX_MOE": "0"}):
                plan_16 = dual_rate.DualRate(sw)
                plan_16.minimum = 16
                plan_16.verify(sw)
                # Explicit decode signed (-1) & unsigned (num_e) sentinel check.
                xd = mx.random.normal((2, 1, h), dtype=mx.bfloat16, key=rng)
                ids_s = mx.array([[[0, 11, 20, -1, 5, -1]], [[2, 15, 23, 8, -1, 19]]], dtype=mx.int32)
                ids_u = mx.array([[[0, 11, 20, num_e, 5, num_e]], [[2, 15, 23, 8, num_e, 19]]], dtype=mx.uint32)
                for ids in (ids_s, ids_u):
                    ref = sw._call_buckets(xd, ids)
                    got = plan_16.run(sw, xd, ids)
                    mx.eval(ref, got)
                    self.assertTrue(bool(mx.array_equal(ref, got).item()))
                # Forced BM=16 prefill (rows=16).
                xp = mx.random.normal((1, 16, h), dtype=mx.bfloat16, key=rng)
                ip = mx.random.randint(0, num_e, (1, 16, 6), dtype=mx.uint32, key=rng)
                ref_16, got_16 = sw._call_buckets(xp, ip), plan_16.run(sw, xp, ip)
                mx.eval(ref_16, got_16)
                self.assertTrue(bool(mx.array_equal(ref_16, got_16).item()))

            # 2. Forced NAX BM=32 and BM=64 when NAX is active on this GPU.
            if dual_rate._nax_moe_enabled(mx):
                plan_nax = dual_rate.DualRate(sw)
                plan_nax.minimum = 16
                for wide_min, rows in ((64, 16), (16, 32)):
                    plan_nax.wide_min = wide_min
                    xp = mx.random.normal((1, rows, h), dtype=mx.bfloat16, key=rng)
                    ip = mx.random.randint(0, num_e, (1, rows, 6), dtype=mx.uint32, key=rng)
                    ref, got = sw._call_buckets(xp, ip), plan_nax.run(sw, xp, ip)
                    mx.eval(ref, got)
                    self.assertLessEqual(float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)))), 0.1)

            # 3. exact_rows=True pins singleton Split-K across K=1 bucket AND K=2 fallback buckets (0-ULP).
            x12 = mx.random.normal((1, 12, h), dtype=mx.bfloat16, key=rng)
            i12 = mx.random.randint(0, num_e, (1, 12, 6), dtype=mx.uint32, key=rng)
            sw._dual_rate = None
            sw._try_dual_rate = False
            ref_pe = mx.concatenate([sw(x12[:, r : r + 1], i12[:, r : r + 1], exact_rows=True) for r in range(12)], 1)
            got_pe = sw(x12, i12, exact_rows=True)
            mx.eval(ref_pe, got_pe)
            self.assertTrue(bool(mx.array_equal(ref_pe, got_pe).item()))
            b0 = sw.buckets[0]
            ib0 = mx.random.randint(0, b0.num_experts, (1, 12, 6), dtype=mx.uint32, key=rng)
            ref_k1 = mx.concatenate([b0(x12[:, r : r + 1], ib0[:, r : r + 1], exact_rows=True) for r in range(12)], 1)
            got_k1 = b0(x12, ib0, exact_rows=True)
            mx.eval(ref_k1, got_k1)
            self.assertTrue(bool(mx.array_equal(ref_k1, got_k1).item()))

    @unittest.skipUnless(HAS_MLX, "requires UTQ_RUN_METAL_GPU_TESTS=1 and MLX Metal")
    def test_moe_fp32_accumulation_cancellation_live_mlx(self) -> None:
        import mlx.core as mx
        from utq.mlx.moe import _get_utq_mlx_switch_glu_cls

        sw_cls = _get_utq_mlx_switch_glu_cls()

        class _StubSwitch(sw_cls):
            def __init__(self) -> None:
                pass

            def __call__(self, x: Any, inds: Any) -> Any:
                # Two experts whose weighted FP32 sum is 1000.25 (BF16 would round 1000.25 -> 1000.0!).
                return mx.array([[[1000.0], [0.25]]], dtype=mx.bfloat16)

        class DeepseekV41MoE:
            def __init__(self) -> None:
                self.switch_mlp = _StubSwitch()
                self.gate = lambda x, _im=None: (mx.array([[0, 1]], dtype=mx.uint32), mx.array([[1.0, 1.0]]))
                self.shared_experts = lambda x: mx.array([[-1000.0]], dtype=mx.bfloat16)

        ffn = DeepseekV41MoE()
        model = types.SimpleNamespace(
            model_type="deepseek_v41",
            language_model=types.SimpleNamespace(layers=[types.SimpleNamespace(ffn=ffn)]),
        )
        deepseek_v41.patch_ds41_vlm_utq_modules(model)
        y = ffn(mx.zeros((1, 1), dtype=mx.bfloat16))
        mx.eval(y)
        self.assertEqual(y.dtype, mx.bfloat16)
        self.assertAlmostEqual(float(y.item()), 0.25, places=3)

    def test_non_ds41_layers_40_plus_preserved(self) -> None:
        import test_utq_mlx_vlm as vlm_t
        from utq.mlx.loader import load_mlx_model

        evaluated: list[object] = []
        fake_mlx, fake_mx, fake_nn = vlm_t._build_fake_mlx_modules(evaluated)
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td)
            sname = "model-00001-of-00001.safetensors"
            epfx = "model.layers.40.mlp.experts"
            vlm_t._write_utq_moe_shard(out / sname, experts_prefix=epfx)
            tensors_cfg = {
                f"{epfx}.{leaf}": {
                    "kind": "moe", "shard": sname, "codebook_id": 0, "bpw_x2": 6, "orig_shape": [2, 128, 128],
                    **({"signs_alias": f"{epfx}.gate_proj.signs"} if leaf == "up_proj" else {}),
                }
                for leaf in ("gate_proj", "up_proj", "down_proj")
            }
            wmap = {
                f"{epfx}.{leaf}.{suf}": sname
                for leaf in ("gate_proj", "up_proj", "down_proj")
                for suf in (("trellis", "scales") if leaf == "up_proj" else ("trellis", "scales", "signs"))
            }
            (out / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            (out / "utq_config.json").write_text(json.dumps({
                "schema_version": "utq.v1", "packaging_mode": "complete",
                "passthrough_shards": [], "tensors": tensors_cfg,
            }), encoding="utf-8")
            (out / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
            )

            class _Fake41LayerLlama(vlm_t._FakeModule):
                def __init__(self, _args):
                    super().__init__()
                    self.model = vlm_t._FakeModule()
                    self.model.layers = []
                    for i in range(41):
                        ly = vlm_t._FakeModule()
                        if i == 40:
                            ly.mlp = vlm_t._FakeModule()
                            ly.mlp.switch_mlp = vlm_t._FakeSwitchGLU(2, 128, 128)
                        self.model.layers.append(ly)

            fake_lm_utils = types.ModuleType("mlx_lm.utils")
            fake_lm_utils._get_classes = lambda cfg: (_Fake41LayerLlama, types.SimpleNamespace(from_dict=lambda d: d))
            fake_lm_utils.load_tokenizer = lambda *a, **kw: "TOK"
            fake_lm = types.ModuleType("mlx_lm")
            fake_lm.utils = fake_lm_utils

            with (
                mock.patch.dict(sys.modules, {
                    "mlx": fake_mlx, "mlx.core": fake_mx, "mlx.nn": fake_nn,
                    "mlx.utils": fake_mlx.utils, "mlx_lm": fake_lm, "mlx_lm.utils": fake_lm_utils,
                }),
                mock.patch("utq.mlx._require_mlx", return_value=(fake_mx, fake_nn)),
                mock.patch("utq.mlx.loader.verify_utq_dir", return_value={"packaging_mode": "complete"}),
                mock.patch("utq.mlx.loader._get_utq_mlx_linear_cls", return_value=type("_FakeUTQLinear", (), {})),
                mock.patch("utq.mlx.loader._get_utq_mlx_switch_glu_cls", return_value=vlm_t._FakeUTQSwitchGLU),
                mock.patch("utq.mlx.loader._get_default_mlx_layout", return_value="lane_major"),
                mock.patch("utq.mlx.loader.transcode_to_lane_major", side_effect=lambda tw: tw),
            ):
                loaded, _ = load_mlx_model(out, backend="mlx_lm")
            self.assertIsInstance(loaded.model.layers[40].mlp.switch_mlp, vlm_t._FakeUTQSwitchGLU)


if __name__ == "__main__":
    unittest.main()
