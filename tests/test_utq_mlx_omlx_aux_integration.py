# SPDX-License-Identifier: Apache-2.0
"""Integration tests for MLX/oMLX NF4 PLE fusion, mmap skeleton init, HC promotion, and NAX guards."""
from __future__ import annotations

import json
import os
import pathlib
import struct
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_utq_mlx_aux_quant import HAS_MLX


def _write_st(path: pathlib.Path, entries: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, object] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in entries.items():
        off = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, len(body)]}
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


class TestUtqMlxOmlxAuxIntegration(unittest.TestCase):
    def test_instantiate_vlm_skeleton_temporarily_disables_omlx_mmap_for_nf4(self) -> None:
        from utq.mlx.ple_nf4 import instantiate_vlm_skeleton_for_ple

        seen: list[str] = []
        fake_lang = types.ModuleType("fake_omlx_qwen4.language")
        fake_lang._PLE_RUNTIME_MODE = "mmap"

        def _make_model(cfg):
            seen.append(fake_lang._PLE_RUNTIME_MODE)
            if cfg == "boom":
                raise RuntimeError("boom")
            return "ok"

        fake_arch = types.ModuleType("fake_omlx_qwen4.qwen4_exp")
        fake_arch.__package__ = "fake_omlx_qwen4"
        fake_arch.Model = _make_model
        fake_arch.Model.__module__ = "fake_omlx_qwen4.qwen4_exp"

        sys.modules["fake_omlx_qwen4.language"] = fake_lang
        try:
            with tempfile.TemporaryDirectory() as tdn:
                out = instantiate_vlm_skeleton_for_ple(
                    fake_arch, "cfg", {"text_config": {"ple_embedding_dtype": "nf4_gs64"}}, pathlib.Path(tdn),
                )
                self.assertEqual(out, "ok")
                self.assertEqual(seen, ["memory"])
                self.assertEqual(fake_lang._PLE_RUNTIME_MODE, "mmap")
                with self.assertRaises(RuntimeError):
                    instantiate_vlm_skeleton_for_ple(
                        fake_arch, "boom", {"text_config": {"ple_embedding_dtype": "nf4_gs64"}}, pathlib.Path(tdn),
                    )
                self.assertEqual(fake_lang._PLE_RUNTIME_MODE, "mmap")
                out_fp8 = instantiate_vlm_skeleton_for_ple(
                    fake_arch, "cfg", {"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}}, pathlib.Path(tdn),
                )
                self.assertEqual(out_fp8, "ok")
                self.assertEqual(seen[-1], "mmap")
                fake_arch2 = types.ModuleType("fake_omlx_qwen4.qwen4_exp")
                fake_arch2.__package__ = "fake_omlx_qwen4"
                fake_arch2.Model = lambda _cfg: seen.append(fake_lang._PLE_RUNTIME_MODE) or "ok2"
                fake_arch2.Model.__module__ = "builtins"
                self.assertEqual(
                    instantiate_vlm_skeleton_for_ple(
                        fake_arch2, "cfg", {"text_config": {"ple_embedding_dtype": "nf4_gs64"}}, pathlib.Path(tdn),
                    ),
                    "ok2",
                )
                self.assertEqual(seen[-1], "memory")
                self.assertEqual(fake_lang._PLE_RUNTIME_MODE, "mmap")
        finally:
            sys.modules.pop("fake_omlx_qwen4.language", None)

    def test_dual_rate_verify_rejects_nonzero_sentinel_and_sparse_fault(self) -> None:
        if not HAS_MLX:
            self.skipTest("Opt-in live Metal GPU test")
        import mlx.core as mx

        import utq.mlx.dual_rate as dr

        sw = SimpleNamespace(
            _bucket_experts=[list(range(128)), list(range(128, 256))],
            buckets=[SimpleNamespace(num_experts=128), SimpleNamespace(num_experts=128)],
        )

        def _ref(_x, ids):
            zeros = mx.zeros((*ids.shape, 2048), dtype=mx.bfloat16)
            vals = mx.full((*ids.shape, 2048), 500.0, dtype=mx.bfloat16)
            return mx.where((ids >= 256)[..., None], zeros, vals)

        def _bad_sentinel(_sw, x, ids):
            if x.shape[1] < 256:
                return _ref(x, ids)
            ones = mx.full((*ids.shape, 2048), 1.0, dtype=mx.bfloat16)
            return mx.where((ids >= 256)[..., None], ones, _ref(x, ids))

        sw._call_buckets = _ref
        plan = dr.DualRate.__new__(dr.DualRate)
        plan.mx = mx
        plan.num_e, plan.h, plan.top_k = 256, 2048, 8
        plan.minimum, plan.wide_min = 32, 256
        plan.run = _bad_sentinel
        with patch.object(dr, "_nax_moe_enabled", return_value=True):
            with self.assertRaisesRegex(ValueError, "sentinel"):
                plan.verify(sw)

        def _bad_sparse(_sw, x, ids):
            out = _ref(x, ids)
            if x.shape[1] < 256:
                return out
            mask = mx.arange(out.size).reshape(out.shape) == 0
            return mx.where(mask, out + mx.array(16.0, dtype=mx.bfloat16), out)

        plan.run = _bad_sparse
        with patch.object(dr, "_nax_moe_enabled", return_value=True):
            with self.assertRaisesRegex(ValueError, "disagrees"):
                plan.verify(sw)

    def test_promote_omlx_int8_hc_atomic_and_fused_resident_ple(self) -> None:
        if not HAS_MLX:
            self.skipTest("Opt-in live Metal GPU test")
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np

        from utq.index.aux_repack import quantize_int8_gs64_np, quantize_nf4_gs64_np
        from utq.mlx import OffloadedNF4NGramEmbedding, ResidentNF4NGramEmbedding, UTQMLXInt8Linear
        from utq.mlx.aux_bind import promote_omlx_int8_hc
        from utq.mlx.ple_nf4 import prepare_mlx_nf4_ple

        rng = np.random.default_rng(19)

        def _i8(n: int, k: int):
            q, s, qsh, ssh = quantize_int8_gs64_np(rng.standard_normal((n, k)).astype(np.float32))
            return UTQMLXInt8Linear(
                mx.array(np.frombuffer(q, dtype=np.int8).copy().reshape(qsh)),
                mx.array(np.frombuffer(s, dtype=np.float16).copy().reshape(ssh)),
            )

        class _HC(nn.Module):
            def __init__(self, with_inject: bool = True, mixed: bool = False) -> None:
                super().__init__()
                self.hc_count = 4
                self.hc_norm = SimpleNamespace(weight=mx.ones((256,), dtype=mx.bfloat16))
                self.input_mix_weight_down = _i8(64, 256)
                self.input_mix_weight_up = nn.Linear(64, 256, bias=False) if mixed else _i8(256, 64)
                if with_inject:
                    self.block_inject_weight = _i8(4, 256)

        hc, mixer, mixed = _HC(True), _HC(False), _HC(True, mixed=True)
        orig_down, orig_up, orig_inj = hc.input_mix_weight_down, hc.input_mix_weight_up, hc.block_inject_weight
        orig_mix_down = mixer.input_mix_weight_down
        lm = SimpleNamespace(
            layers=[SimpleNamespace(attn_hyper_connection=hc, mlp_hyper_connection=mixed)],
            hyper_connection_mixer=mixer,
        )
        real_ql = nn.QuantizedLinear
        calls = [0]

        def _flaky_ql(*a, **kw):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError("injected staging failure")
            return real_ql(*a, **kw)

        with patch.object(nn, "QuantizedLinear", side_effect=_flaky_ql):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                promote_omlx_int8_hc(lm, mx, nn)
        self.assertIs(hc.input_mix_weight_down, orig_down)
        self.assertIs(hc.input_mix_weight_up, orig_up)
        self.assertIs(hc.block_inject_weight, orig_inj)
        self.assertIs(mixer.input_mix_weight_down, orig_mix_down)

        swaps = promote_omlx_int8_hc(lm, mx, nn)
        self.assertEqual(len(swaps), 5)
        self.assertIsInstance(mixed.input_mix_weight_down, UTQMLXInt8Linear)
        for mod, k_in in (
            (hc.input_mix_weight_down, 256),
            (hc.input_mix_weight_up, 64),
            (hc.block_inject_weight, 256),
            (mixer.input_mix_weight_down, 256),
            (mixer.input_mix_weight_up, 64),
        ):
            self.assertIsInstance(mod, nn.QuantizedLinear)
            x4 = mx.array(rng.standard_normal((1, 4, k_in)).astype(np.float32)).astype(mx.bfloat16)
            y4, y1 = mod(x4), mod(x4[:, :1])
            mx.eval(y4, y1)
            ok = mx.allclose(y4[:, :1].astype(mx.float32), y1.astype(mx.float32), atol=1e-2, rtol=1e-2)
            self.assertTrue(bool(ok.item()))

        with tempfile.TemporaryDirectory() as tdn:
            td = pathlib.Path(tdn)
            pfx = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
            entries: dict[str, tuple[str, list[int], bytes]] = {}
            p_list, s_list = [], []
            for si, nr in enumerate((50, 47)):
                w_f = rng.standard_normal((nr, 128)).astype(np.float32)
                p, s, psh, ssh = quantize_nf4_gs64_np(w_f)
                entries[f"{pfx}.shard_{si}.weight"] = ("U8", list(psh), p)
                entries[f"{pfx}.shard_{si}.weight_scale"] = ("F16", list(ssh), s)
                p_list.append(np.frombuffer(p, dtype=np.uint8).copy().reshape(psh))
                s_list.append(np.frombuffer(s, dtype=np.float16).copy().reshape(ssh))
            sf = td / "ple.safetensors"
            _write_st(sf, entries)
            exp_mod = ResidentNF4NGramEmbedding(
                mx.array(np.concatenate(p_list, axis=0)),
                mx.array(np.concatenate(s_list, axis=0)),
                out_dtype=mx.bfloat16,
            )

            def _mk_skel(offsets):
                ng = SimpleNamespace(
                    shards=[SimpleNamespace(weight=mx.zeros((50, 128))), SimpleNamespace(weight=mx.zeros((47, 128)))],
                    shard_offsets=offsets,
                    weight_scale=mx.ones((1,), dtype=mx.bfloat16),
                )
                ple = SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=ng))
                return SimpleNamespace(layers=[SimpleNamespace(ple=ple)])

            with patch.dict(os.environ, {"UTQ_MLX_RESIDENT_PLE": "auto"}):
                m_ok = _mk_skel((0, 50, 97))
                _, _, st_ok = prepare_mlx_nf4_ple(m_ok, [sf], out_dtype=mx.bfloat16)
                self.assertTrue(st_ok["resident"])
                ng_ok = m_ok.layers[0].ple.ple_embedding.ngram_embedding
                self.assertIsInstance(ng_ok.fused, ResidentNF4NGramEmbedding)
                self.assertIsInstance(ng_ok.shards[0], OffloadedNF4NGramEmbedding)
                b_idx = mx.array([0, 49, 50, 96], dtype=mx.int32)
                self.assertTrue(bool(mx.array_equal(ng_ok.fused(b_idx), exp_mod(b_idx)).item()))
                m_bad = _mk_skel((0, 48, 97))
                prepare_mlx_nf4_ple(m_bad, [sf], out_dtype=mx.bfloat16)
                ng_bad = m_bad.layers[0].ple.ple_embedding.ngram_embedding
                self.assertFalse(hasattr(ng_bad, "fused"))
                self.assertIsInstance(ng_bad.shards[0], ResidentNF4NGramEmbedding)
                m_oom = _mk_skel((0, 50, 97))

                def _oom_cls(*_a, **_k):
                    raise MemoryError("oom")

                with patch("utq.mlx.ple_nf4._get_resident_nf4_ngram_embedding_cls", return_value=_oom_cls):
                    _, _, st_oom = prepare_mlx_nf4_ple(m_oom, [sf], out_dtype=mx.bfloat16)
                self.assertFalse(st_oom["resident"])
                ng_oom = m_oom.layers[0].ple.ple_embedding.ngram_embedding
                self.assertFalse(hasattr(ng_oom, "fused"))
                self.assertIsInstance(ng_oom.shards[0], OffloadedNF4NGramEmbedding)
                m_nows = _mk_skel((0, 50, 97))
                no_ws_info = {"memory_size": 128 * 1024**3, "max_recommended_working_set_size": 0}
                with patch.object(mx, "device_info", return_value=no_ws_info):
                    _, _, st_nows = prepare_mlx_nf4_ple(m_nows, [sf], out_dtype=mx.bfloat16)
                self.assertTrue(st_nows["resident"])
                ng_nows = m_nows.layers[0].ple.ple_embedding.ngram_embedding
                self.assertFalse(hasattr(ng_nows, "fused"))
                self.assertIsInstance(ng_nows.shards[0], ResidentNF4NGramEmbedding)

    def test_prepare_mlx_ple_offload_skips_disk_backed_fp8_and_bf16_shards_keeps_scale(self) -> None:
        from utq.mlx.ple_fp8 import _skip_disk_backed_ple_shards, prepare_mlx_ple_offload

        prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        k0 = f"{prefix}.shard_0.weight"
        k1 = f"{prefix}.shard_1.weight"
        k_bf16 = f"{prefix}.shard_2.weight"
        k_u8 = f"{prefix}.shard_3.weight"
        k_scale = f"{prefix}.weight_scale"
        with tempfile.TemporaryDirectory() as tdn:
            root = pathlib.Path(tdn)
            mixed = root / "mixed.safetensors"
            pure_fp8 = root / "pure_fp8.safetensors"
            pure_bf16 = root / "pure_bf16.safetensors"
            pure_u8 = root / "pure_u8.safetensors"
            _write_st(mixed, {k_scale: ("BF16", [1], b"\x00\x3c"), k0: ("F8_E4M3", [2, 2], b"\x00" * 4)})
            _write_st(pure_fp8, {k1: ("F8_E4M3", [2, 2], b"\x00" * 4)})
            _write_st(pure_bf16, {k_bf16: ("BF16", [2, 2], b"\x00" * 8)})
            _write_st(pure_u8, {k_u8: ("U8", [2, 2], b"\x00" * 4)})

            disk_ng = SimpleNamespace(_tensor_readers={k0: object(), k1: object(), k_bf16: object(), k_u8: object()})
            disk_model = SimpleNamespace(
                layers=[SimpleNamespace(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=disk_ng)))]
            )
            skip_files, skip_keys = prepare_mlx_ple_offload(
                disk_model, [mixed, pure_fp8, pure_bf16, pure_u8]
            )
            self.assertEqual(skip_files, {pure_fp8, pure_bf16})
            self.assertEqual(skip_keys, {k0, k1, k_bf16})
            self.assertNotIn(k_scale, skip_keys)
            self.assertNotIn(k_u8, skip_keys)
            self.assertNotIn(mixed, skip_files)
            self.assertNotIn(pure_u8, skip_files)

            std_ng = SimpleNamespace(shards=[object()], _tensor_readers={k0: object(), k1: object()})
            std_model = SimpleNamespace(
                layers=[SimpleNamespace(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=std_ng)))]
            )
            self.assertEqual(_skip_disk_backed_ple_shards(std_model, [mixed, pure_fp8]), (set(), set()))


if __name__ == "__main__":
    unittest.main()
