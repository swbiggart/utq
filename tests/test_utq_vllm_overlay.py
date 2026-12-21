# SPDX-License-Identifier: Apache-2.0
"""UTQ vLLM overlay tests."""
from __future__ import annotations

import array
import json
import os
import pathlib
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock

from test_utq_vllm import (
    UTQ_ROOT,
)


class TestUtqVllmOverlay(unittest.TestCase):
    def test_tp2_hadamard128_slicing_exactness_stdlib(self) -> None:
        import math
        import random

        from utq.vllm import _validate_moe_tp_alignment

        ref_dir = str(UTQ_ROOT / "reference")
        if ref_dir not in sys.path:
            sys.path.insert(0, ref_dir)
        import utq_decode_ref as uref  # type: ignore[import-not-found]

        luts = uref.load_canonical_luts()
        rng = random.Random(20261216)

        # Synthetic MoE layer: E=2, H=128, I=256 (I % (128 * 2) == 0), rate_x2=5 (nwords=20), cb_id=0
        e_cnt, h_dim, i_dim, rx2, cid = 2, 128, 256, 5, 0
        nwords = 4 * rx2
        n_rt_gu, n_cb_gu = i_dim // 32, h_dim // 8  # 8, 16
        n_rt_dn, n_cb_dn = h_dim // 32, i_dim // 8  # 4, 32

        def _rand_u32(n: int) -> list[int]:
            return [rng.getrandbits(32) for _ in range(n)]

        def _rand_f32(n: int) -> list[float]:
            return [0.05 + 0.08 * rng.random() for _ in range(n)]

        def _pack_u32(vals: list[int]) -> bytes:
            arr = array.array("I", vals)
            if sys.byteorder != "little":
                arr.byteswap()
            return arr.tobytes()

        def _pack_f32(vals: list[float]) -> bytes:
            arr = array.array("f", vals)
            if sys.byteorder != "little":
                arr.byteswap()
            return arr.tobytes()

        tw_g = _rand_u32(e_cnt * n_rt_gu * n_cb_gu * nwords)
        sr_g = _rand_f32(e_cnt * i_dim)
        su_gu = _rand_u32(h_dim // 32)
        tw_u = _rand_u32(e_cnt * n_rt_gu * n_cb_gu * nwords)
        sr_u = _rand_f32(e_cnt * i_dim)
        tw_d = _rand_u32(e_cnt * n_rt_dn * n_cb_dn * nwords)
        sr_d = _rand_f32(e_cnt * h_dim)
        su_d = _rand_u32(i_dim // 32)

        def _silu(v: float) -> float:
            return v / (1.0 + math.exp(-v))

        x_vec = [rng.gauss(0.0, 1.0) for _ in range(h_dim)]
        e_idx = 1

        # Full (TP=1) expert e_idx forward via normative FP64 reference
        e_gu_tw_stride = n_rt_gu * n_cb_gu * nwords
        e_dn_tw_stride = n_rt_dn * n_cb_dn * nwords
        g_full = uref.ref_matvec_f64(
            _pack_u32(tw_g[e_idx * e_gu_tw_stride : (e_idx + 1) * e_gu_tw_stride]),
            [n_rt_gu, n_cb_gu, nwords],
            _pack_f32(sr_g[e_idx * i_dim : (e_idx + 1) * i_dim]),
            _pack_u32(su_gu),
            [h_dim // 32],
            cid,
            x_vec,
            luts=luts,
            use_numpy=False,
        )
        u_full = uref.ref_matvec_f64(
            _pack_u32(tw_u[e_idx * e_gu_tw_stride : (e_idx + 1) * e_gu_tw_stride]),
            [n_rt_gu, n_cb_gu, nwords],
            _pack_f32(sr_u[e_idx * i_dim : (e_idx + 1) * i_dim]),
            _pack_u32(su_gu),
            [h_dim // 32],
            cid,
            x_vec,
            luts=luts,
            use_numpy=False,
        )
        act_full = [_silu(gv) * uv for gv, uv in zip(g_full, u_full)]
        y_full = uref.ref_matvec_f64(
            _pack_u32(tw_d[e_idx * e_dn_tw_stride : (e_idx + 1) * e_dn_tw_stride]),
            [n_rt_dn, n_cb_dn, nwords],
            _pack_f32(sr_d[e_idx * h_dim : (e_idx + 1) * h_dim]),
            _pack_u32(su_d),
            [i_dim // 32],
            cid,
            act_full,
            luts=luts,
            use_numpy=False,
        )

        # TP=2 zero-requantization slices: rank 0 and rank 1
        y_parts: list[list[float]] = []
        i_half = i_dim // 2
        n_rt_half = n_rt_gu // 2
        n_cb_half = n_cb_dn // 2
        su_half = i_half // 32
        for rank in (0, 1):
            rt0 = rank * n_rt_half
            i0 = rank * i_half
            cb0 = rank * n_cb_half
            su0 = rank * su_half

            g_tw_r = tw_g[
                e_idx * e_gu_tw_stride + rt0 * n_cb_gu * nwords : e_idx * e_gu_tw_stride
                + (rt0 + n_rt_half) * n_cb_gu * nwords
            ]
            u_tw_r = tw_u[
                e_idx * e_gu_tw_stride + rt0 * n_cb_gu * nwords : e_idx * e_gu_tw_stride
                + (rt0 + n_rt_half) * n_cb_gu * nwords
            ]
            g_r = uref.ref_matvec_f64(
                _pack_u32(g_tw_r),
                [n_rt_half, n_cb_gu, nwords],
                _pack_f32(sr_g[e_idx * i_dim + i0 : e_idx * i_dim + i0 + i_half]),
                _pack_u32(su_gu),
                [h_dim // 32],
                cid,
                x_vec,
                luts=luts,
                use_numpy=False,
            )
            u_r = uref.ref_matvec_f64(
                _pack_u32(u_tw_r),
                [n_rt_half, n_cb_gu, nwords],
                _pack_f32(sr_u[e_idx * i_dim + i0 : e_idx * i_dim + i0 + i_half]),
                _pack_u32(su_gu),
                [h_dim // 32],
                cid,
                x_vec,
                luts=luts,
                use_numpy=False,
            )
            act_r = [_silu(gv) * uv for gv, uv in zip(g_r, u_r)]

            d_tw_r: list[int] = []
            for rt_i in range(n_rt_dn):
                row_base = e_idx * e_dn_tw_stride + rt_i * n_cb_dn * nwords
                d_tw_r.extend(tw_d[row_base + cb0 * nwords : row_base + (cb0 + n_cb_half) * nwords])
            y_r = uref.ref_matvec_f64(
                _pack_u32(d_tw_r),
                [n_rt_dn, n_cb_half, nwords],
                _pack_f32(sr_d[e_idx * h_dim : (e_idx + 1) * h_dim]),
                _pack_u32(su_d[su0 : su0 + su_half]),
                [su_half],
                cid,
                act_r,
                luts=luts,
                use_numpy=False,
            )
            y_parts.append(y_r)

        max_err = max(abs((a + b) - f) for a, b, f in zip(y_parts[0], y_parts[1], y_full))
        self.assertLess(max_err, 1e-11, f"TP=2 zero-requant sum mismatch vs full: max_err={max_err}")

        # Divisibility guard: I % (128 * tp_world) == 0 required
        def _moe_t(i_sz: int, orig_i: int | None = None) -> dict[str, dict[str, object]]:
            def _mk(sh: list[int], osh: list[int] | None) -> dict[str, object]:
                d: dict[str, object] = {"kind": "moe", "shard": "L0.safetensors", "shape": sh}
                if osh is not None:
                    d["orig_shape"] = osh
                return d

            oi = i_sz if orig_i is None else orig_i
            return {
                "model.layers.0.mlp.experts.gate_proj": _mk([2, i_sz, 128], [2, oi, 128] if orig_i is not None else None),
                "model.layers.0.mlp.experts.up_proj": _mk([2, i_sz, 128], [2, oi, 128] if orig_i is not None else None),
                "model.layers.0.mlp.experts.down_proj": _mk([2, 128, i_sz], [2, 128, oi] if orig_i is not None else None),
            }

        _validate_moe_tp_alignment(_moe_t(256), 2)
        _validate_moe_tp_alignment(_moe_t(2048), 2)
        _validate_moe_tp_alignment(_moe_t(2304), 2)
        with self.assertRaises(ValueError):
            _validate_moe_tp_alignment(_moe_t(192), 2)
        with self.assertRaises(ValueError):
            _validate_moe_tp_alignment(_moe_t(2048), 3)
        with self.assertRaises(ValueError):
            _validate_moe_tp_alignment(_moe_t(256, orig_i=200), 2)

    def test_overlay_base_weights_routing_and_fail_closed_stdlib(self) -> None:
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            base_manifest_sha256,
            detect_moe_activation,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )
        from utq.vllm import UTQConfig

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ov_dir = root / "utq_overlay_moe"
            ov_dir.mkdir()
            (ov_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            epfx = "model.language_model.layers.0.mlp.experts"
            su_128 = array.array("I", [0x55AA55AA] * 4).tobytes()
            su_256 = array.array("I", [0xAA55AA55] * 8).tobytes()
            tw_gu = array.array("I", [0x11223344] * (2 * 8 * 16 * 20)).tobytes()
            sr_gu = array.array("f", [0.1] * (2 * 256)).tobytes()
            tw_dn = array.array("I", [0x11223344] * (2 * 4 * 32 * 20)).tobytes()
            sr_dn = array.array("f", [0.1] * (2 * 128)).tobytes()
            write_aligned_safetensors_streaming(
                ov_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", [2, 8, 16, 20], tw_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", [2, 256], sr_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", [4], su_128),
                    TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", [2, 8, 16, 20], tw_gu),
                    TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", [2, 256], sr_gu),
                    TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", [2, 4, 32, 20], tw_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", [2, 128], sr_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", [8], su_256),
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
            finalize_utq_dir(
                ov_dir,
                base_revision="rev-test-1234",
                extra_config={"base_manifest_sha256": "a" * 64},
                require_license=False,
            )

            # 1. Bare overlay WITHOUT base_weights/ or explicit base path MUST fail closed!
            cfg_bare = UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
            )
            with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False):
                with self.assertRaises(ValueError):
                    cfg_bare.maybe_update_config(str(ov_dir))

            # 2. Populate bundled base_weights/ with FP8 quantization_config + non_expert_index.json
            bne = ov_dir / "base_weights"
            bne.mkdir()
            bne_cfg_json = json.dumps(
                {
                    "architectures": ["Glm5NextForConditionalGeneration"],
                    "text_config": {"hidden_size": 128, "moe_intermediate_size": 256, "swiglu_limit": 10.0},
                    "quantization_config": {
                        "quant_method": "fp8",
                        "activation_scheme": "dynamic",
                        "fmt": "e4m3",
                        "weight_block_size": [128, 128],
                        "modules_to_not_convert": ["lm_head"],
                    },
                }
            )
            (bne / "config.json").write_text(bne_cfg_json, encoding="utf-8")
            write_aligned_safetensors_streaming(
                bne / "non_expert-00001-of-00001.safetensors",
                [
                    TensorWriteSpec("model.language_model.layers.0.self_attn.o_proj.weight", "BF16", [128, 128], b"\x00" * (128 * 128 * 2)),
                    TensorWriteSpec("model.language_model.layers.0.mlp.gate.weight", "BF16", [2, 128], b"\x00" * (2 * 128 * 2)),
                    TensorWriteSpec("model.language_model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
                    TensorWriteSpec(f"{epfx}.gate_up_proj.weight", "BF16", [2, 512, 128], b"\x00" * (2 * 512 * 128 * 2)),
                ],
            )
            (bne / "non_expert_index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": {
                            "model.language_model.layers.0.self_attn.o_proj.weight": "non_expert-00001-of-00001.safetensors",
                            "model.language_model.layers.0.mlp.gate.weight": "non_expert-00001-of-00001.safetensors",
                            "model.language_model.norm.weight": "non_expert-00001-of-00001.safetensors",
                            f"{epfx}.gate_up_proj.weight": "non_expert-00001-of-00001.safetensors",
                        },
                    }
                ),
                encoding="utf-8",
            )

            # 2a. Regression: Mismatched base_manifest_sha256 ("a"*64) MUST fail closed by default!
            cfg_mismatch = UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
            )
            with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False):
                with self.assertRaises(ValueError):
                    cfg_mismatch.maybe_update_config(str(ov_dir))

            # Explicit UTQ_ALLOW_UNVERIFIED_BASE=1 overrides mismatch cleanly
            cfg_unverified = UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
            )
            with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": "1"}, clear=False):
                cfg_unverified.maybe_update_config(str(ov_dir))
            self.assertEqual(cfg_unverified.base_model_dir, str(bne))

            # Stamp REAL base_weights_manifest_sha256 pin (distinct from full-repo base_manifest_sha256!)
            bne_sha = base_manifest_sha256(bne)
            ucfg_p = ov_dir / "utq_config.json"
            ucfg_raw = json.loads(ucfg_p.read_text(encoding="utf-8"))
            ucfg_raw["base_weights_manifest_sha256"] = bne_sha
            ucfg_p.write_text(json.dumps(ucfg_raw, indent=2) + "\n", encoding="utf-8")

            # Hydrate at TP=2 under strict default verification -> succeeds cleanly!
            cfg_tp2 = UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
            )
            with (
                mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False),
                mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(0, 2)),
            ):
                cfg_tp2.maybe_update_config(str(ov_dir))
            self.assertEqual(cfg_tp2.base_model_dir, str(bne))
            self.assertEqual(cfg_tp2.base_safetensors_files, ["non_expert-00001-of-00001.safetensors"])
            self.assertEqual(cfg_tp2.base_quant_config_dict["quant_method"], "fp8")
            self.assertEqual(cfg_tp2.moe_act_mode, 1)
            self.assertAlmostEqual(cfg_tp2.moe_swiglu_limit, 10.0)
            # Replaced expert tensor MUST be excluded from expected passthrough_tensors
            self.assertNotIn(f"{epfx}.gate_up_proj.weight", cfg_tp2.passthrough_tensors)
            self.assertIn("model.language_model.norm.weight", cfg_tp2.passthrough_tensors)

            # Tampering base_weights/config.json MUST fail closed!
            (bne / "config.json").write_text(bne_cfg_json + " ", encoding="utf-8")
            try:
                cfg_tampered = UTQConfig.from_config(
                    {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
                )
                with mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False):
                    with self.assertRaises(ValueError):
                        cfg_tampered.maybe_update_config(str(ov_dir))
            finally:
                (bne / "config.json").write_text(bne_cfg_json, encoding="utf-8")

            # Must pickle cleanly across spawned TP workers
            cfg_unpickled = pickle.loads(pickle.dumps(cfg_tp2))
            self.assertEqual(cfg_unpickled.base_model_dir, str(bne))
            self.assertEqual(cfg_unpickled.base_quant_config_dict, cfg_tp2.base_quant_config_dict)
            self.assertIsNone(cfg_unpickled._base_quant_config_cache)

            # Security: Untrusted checkpoint utq_config.json containing base_model_dir/base_dir
            # MUST be rejected and NEVER steer base loading or override UTQ_BASE_MODEL_DIR!
            with self.assertRaises(ValueError):
                UTQConfig.from_config(
                    {
                        "quant_method": "utq",
                        "format": "utq.v1",
                        "min_reader_version": 1,
                        "packaging_mode": "overlay",
                        "base_model_dir": "/outside",
                    }
                )
            with self.assertRaises(ValueError):
                UTQConfig.from_config(
                    {
                        "quant_method": "utq",
                        "format": "utq.v1",
                        "min_reader_version": 1,
                        "packaging_mode": "overlay",
                        "base_dir": "/outside",
                    }
                )
            ucfg_orig_txt = ucfg_p.read_text(encoding="utf-8")
            try:
                evil_cfg = dict(ucfg_raw, base_model_dir="/outside")
                ucfg_p.write_text(json.dumps(evil_cfg, indent=2) + "\n", encoding="utf-8")
                cfg_evil = UTQConfig.from_config(
                    {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
                )
                with mock.patch.dict(
                    os.environ, {"UTQ_BASE_MODEL_DIR": str(bne), "UTQ_ALLOW_UNVERIFIED_BASE": "1"}, clear=False
                ):
                    with self.assertRaises(ValueError):
                        cfg_evil.maybe_update_config(str(ov_dir))
            finally:
                ucfg_p.write_text(ucfg_orig_txt, encoding="utf-8")

            # Path traversal in non_expert_index.json MUST fail closed!
            idx_orig = (bne / "non_expert_index.json").read_text(encoding="utf-8")
            (bne / "non_expert_index.json").write_text(
                json.dumps({"weight_map": {"x.weight": "../escape.safetensors"}}),
                encoding="utf-8",
            )
            try:
                cfg_bad_idx = UTQConfig.from_config(
                    {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
                )
                with self.assertRaises(ValueError):
                    cfg_bad_idx.maybe_update_config(str(ov_dir))
            finally:
                (bne / "non_expert_index.json").write_text(idx_orig, encoding="utf-8")

            # Regression: Simulated HF Hub snapshot cache with symlinked blobs inside snapshots/<rev>/base_weights/
            hub_repo = root / "hub_cache" / "models--org--demo-overlay"
            hub_blobs = hub_repo / "blobs"
            hub_snap = hub_repo / "snapshots" / "rev123456"
            hub_bne = hub_snap / "base_weights"
            hub_blobs.mkdir(parents=True)
            hub_bne.mkdir(parents=True)
            utq_blob = hub_blobs / ("1" * 64)
            bne_blob = hub_blobs / ("2" * 64)
            utq_blob.write_bytes((ov_dir / "model-utq-L000.safetensors").read_bytes())
            bne_blob.write_bytes((bne / "non_expert-00001-of-00001.safetensors").read_bytes())
            os.symlink(f"../../blobs/{utq_blob.name}", hub_snap / "model-utq-L000.safetensors")
            os.symlink(f"../../../blobs/{bne_blob.name}", hub_bne / "non_expert-00001-of-00001.safetensors")
            (hub_bne / "config.json").write_text(bne_cfg_json, encoding="utf-8")
            (hub_bne / "non_expert_index.json").write_text(idx_orig, encoding="utf-8")
            for fn in ("model.safetensors.index.json", "utq_manifest.json", "LICENSE"):
                if (ov_dir / fn).is_file():
                    (hub_snap / fn).write_bytes((ov_dir / fn).read_bytes())
            hub_ucfg = dict(ucfg_raw, base_weights_manifest_sha256=base_manifest_sha256(hub_bne))
            (hub_snap / "utq_config.json").write_text(json.dumps(hub_ucfg, indent=2) + "\n", encoding="utf-8")

            cfg_hub = UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "overlay"}
            )
            with (
                mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False),
                mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(0, 2)),
            ):
                cfg_hub.maybe_update_config(str(hub_snap))
            self.assertEqual(cfg_hub.base_model_dir, str(hub_bne))
            self.assertEqual(cfg_hub.base_safetensors_files, ["non_expert-00001-of-00001.safetensors"])

            # Verify override_quantization_method + from_config(base_fp8_dict) handshake
            fp8_dict = {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
            }
            self.assertEqual(UTQConfig.override_quantization_method(fp8_dict, "utq"), "utq")
            self.assertIsNone(UTQConfig.override_quantization_method(fp8_dict, None))
            self.assertIsNone(UTQConfig.override_quantization_method(fp8_dict, "fp8"))
            cfg_from_fp8 = UTQConfig.from_config(fp8_dict)
            self.assertEqual(cfg_from_fp8.base_quant_config_dict["quant_method"], "fp8")
            with (
                mock.patch.dict(os.environ, {"UTQ_BASE_MODEL_DIR": "", "UTQ_ALLOW_UNVERIFIED_BASE": ""}, clear=False),
                mock.patch("utq.vllm._get_tp_rank_and_size", return_value=(1, 2)),
            ):
                cfg_from_fp8.maybe_update_config(str(ov_dir))
            self.assertEqual(cfg_from_fp8.packaging_mode, "overlay")
            self.assertEqual(cfg_from_fp8.base_model_dir, str(bne))

            # Verify _enforce_ep1 permits TP=2 without EP, but rejects active EP
            from utq.vllm import _enforce_ep1

            layer_tp2_no_ep = types.SimpleNamespace(
                tp_size=2, ep_size=1, moe_config=types.SimpleNamespace(tp_size=2, ep_size=1), expert_map=None
            )
            _enforce_ep1(layer_tp2_no_ep)
            layer_ep2 = types.SimpleNamespace(
                tp_size=1, ep_size=2, moe_config=types.SimpleNamespace(tp_size=1, ep_size=2), expert_map=None
            )
            with self.assertRaises(NotImplementedError):
                _enforce_ep1(layer_ep2)

            # Regression: act_mode=2 (swigluoai) without swiglu_limit defaults to 7.0 (never 0.0!)
            self.assertEqual(detect_moe_activation(utq_cfg={"act_mode": 2}), (2, 7.0, 0.0))

            # Regression: _utq_get_all_weights uses *args, **kwargs wrapper & base mapper errors surface cleanly
            class _BoomBaseQuant:
                def get_checkpoint_weight_mapper(self):
                    raise RuntimeError("boom-base-mapper")

            fake_utils = types.ModuleType("vllm.model_executor.models.utils")

            class _FakeWM:
                def __init__(self, **_kw):
                    pass

                def __or__(self, other):
                    return other

            fake_utils.WeightsMapper = _FakeWM  # type: ignore[attr-defined]
            cfg_boom = UTQConfig.from_config(
                {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1, "packaging_mode": "complete"}
            )
            cfg_boom._base_quant_config_cache = _BoomBaseQuant()
            cfg_boom.base_quant_config_dict = {"quant_method": "fp8"}
            with (
                mock.patch.dict(sys.modules, {"vllm.model_executor.models.utils": fake_utils}),
                self.assertLogs("utq.vllm", level="WARNING") as log_cm,
            ):
                with self.assertRaisesRegex(RuntimeError, "boom-base-mapper"):
                    cfg_boom.get_checkpoint_weight_mapper()
            self.assertTrue(any("_BoomBaseQuant" in msg for msg in log_cm.output))


if __name__ == "__main__":
    unittest.main()
