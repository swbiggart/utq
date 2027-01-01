# SPDX-License-Identifier: Apache-2.0
"""PyTorch/HF loader tests for additive `int8_gs64`, `nf4_ple_gs64`, and `nf4_mtp_gs64` passthrough weights."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import unittest

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))


@unittest.skipUnless(
    all(importlib.util.find_spec(m) is not None for m in ("torch", "numpy", "safetensors")),
    "requires torch, numpy, and safetensors",
)
class TestUtqHfAuxQuant(unittest.TestCase):
    def test_int8_ple_load_and_rejections(self) -> None:
        import numpy as np
        import torch
        from utq.hf.loader import _load_passthrough_weights
        from utq.index.aux_repack import dequantize_int8_gs64_np
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

        prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
        rng = np.random.default_rng(41)
        weight = rng.integers(-127, 128, size=(6, 128), dtype=np.int8)
        scales = rng.random((6, 2)).astype("<f2")
        expected = torch.from_numpy(dequantize_int8_gs64_np(weight, scales))
        for sharded in (True, False):
            with self.subTest(sharded=sharded), tempfile.TemporaryDirectory() as tmp:
                model = torch.nn.Embedding(6, 128)
                keys, groups = {}, {}
                for i, rows in enumerate((slice(0, 2), slice(2, 6)) if sharded else (slice(None),)):
                    path = pathlib.Path(tmp) / f"part{i}.safetensors"
                    key = prefix + (f".shard_{i}" if sharded else "") + ".weight"
                    q, s = weight[rows], scales[rows]
                    write_aligned_safetensors_streaming(path, [
                        TensorWriteSpec(key, "I8", list(q.shape), q.tobytes()),
                        TensorWriteSpec(key + "_scale", "F16", list(s.shape), s.tobytes()),
                    ])
                    if sharded:
                        groups.setdefault(prefix, []).append((i, key, path))
                    else:
                        keys[key] = path
                    keys[key + "_scale"] = path

                def load(declared, overlay):
                    _load_passthrough_weights(
                        model, keys, groups, dev=torch.device("cpu"), out_dtype=torch.float32,
                        map_name=lambda key: key.removeprefix(prefix + "."), is_text_only_model=True,
                        has_overlay=overlay, has_int8_ple=declared,
                    )

                with self.assertRaisesRegex(ValueError, "Undeclared I8 PLE"):
                    load(False, False)
                with self.assertRaisesRegex(ValueError, "overlay"):
                    load(True, True)
                load(True, False)
                self.assertTrue(torch.equal(model.weight, expected))

    def test_dequant_parity_and_passthrough_loading(self) -> None:
        import numpy as np
        import torch
        import torch.nn as nn
        from utq.hf.aux_quant import _dequantize_int8_gs64_tensor, _dequantize_nf4_gs64_tensor
        from utq.hf.loader import _load_passthrough_weights
        from utq.index.aux_repack import (
            dequantize_int8_gs64_np,
            dequantize_nf4_gs64_np,
            quantize_int8_gs64_np,
            quantize_nf4_gs64_np,
        )
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

        rng = np.random.default_rng(77)
        w_lin = rng.normal(0.0, 0.2, size=(16, 128)).astype(np.float32)
        w_ple0 = rng.normal(0.0, 0.3, size=(12, 128)).astype(np.float32)
        w_ple1 = rng.normal(0.0, 0.3, size=(12, 128)).astype(np.float32)
        w_mtp3d = rng.normal(0.0, 0.15, size=(2, 16, 128)).astype(np.float32)

        q_b, qs_b, q_sh, qs_sh = quantize_int8_gs64_np(w_lin)
        p0_b, p0s_b, p0_sh, p0s_sh = quantize_nf4_gs64_np(w_ple0)
        p1_b, p1s_b, p1_sh, p1s_sh = quantize_nf4_gs64_np(w_ple1)
        m_b, ms_b, m_sh, ms_sh = quantize_nf4_gs64_np(w_mtp3d)

        ref_lin = dequantize_int8_gs64_np(np.frombuffer(q_b, np.int8).reshape(q_sh), np.frombuffer(qs_b, "<f2").reshape(qs_sh))
        got_lin = _dequantize_int8_gs64_tensor(
            torch.from_numpy(np.frombuffer(q_b, np.int8).reshape(q_sh).copy()),
            torch.from_numpy(np.frombuffer(qs_b, "<f2").reshape(qs_sh).copy()),
            out_dtype=torch.float32,
        ).numpy()
        self.assertTrue(np.allclose(ref_lin, got_lin, atol=1e-6))

        ref_mtp = dequantize_nf4_gs64_np(np.frombuffer(m_b, np.uint8).reshape(m_sh), np.frombuffer(ms_b, "<f2").reshape(ms_sh))
        got_mtp = _dequantize_nf4_gs64_tensor(
            torch.from_numpy(np.frombuffer(m_b, np.uint8).reshape(m_sh).copy()),
            torch.from_numpy(np.frombuffer(ms_b, "<f2").reshape(ms_sh).copy()),
            out_dtype=torch.float32,
        ).numpy()
        self.assertTrue(np.allclose(ref_mtp, got_mtp, atol=1e-6))

        class _DummyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(128, 16, bias=False)
                self.ple = nn.Embedding(24, 128)
                self.mtp_exp = nn.Parameter(torch.empty((2, 16, 128), dtype=torch.float32))
                self.raw_u8 = nn.Parameter(torch.empty((4,), dtype=torch.uint8), requires_grad=False)

        def _bs(b: bytes):
            return lambda fh: (fh.write(b), len(b))[1]

        ple_prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
        with tempfile.TemporaryDirectory() as tmp:
            sp = pathlib.Path(tmp) / "pt.safetensors"
            write_aligned_safetensors_streaming(
                sp,
                [
                    TensorWriteSpec("lin.weight", "I8", q_sh, _bs(q_b)),
                    TensorWriteSpec("lin.weight_scale", "F16", qs_sh, _bs(qs_b)),
                    TensorWriteSpec(f"{ple_prefix}.shard_0.weight", "U8", p0_sh, _bs(p0_b)),
                    TensorWriteSpec(f"{ple_prefix}.shard_0.weight_scale", "F16", p0s_sh, _bs(p0s_b)),
                    TensorWriteSpec(f"{ple_prefix}.shard_1.weight", "U8", p1_sh, _bs(p1_b)),
                    TensorWriteSpec(f"{ple_prefix}.shard_1.weight_scale", "F16", p1s_sh, _bs(p1s_b)),
                    TensorWriteSpec("mtp.exp", "U8", m_sh, _bs(m_b)),
                    TensorWriteSpec("mtp.exp.weight_scale", "F16", ms_sh, _bs(ms_b)),
                    TensorWriteSpec("raw_u8", "U8", [4], _bs(bytes([1, 2, 3, 4]))),
                ],
            )
            m = _DummyModel()
            pt_map = {
                "lin.weight": sp,
                "lin.weight_scale": sp,
                f"{ple_prefix}.shard_0.weight_scale": sp,
                f"{ple_prefix}.shard_1.weight_scale": sp,
                "mtp.exp": sp,
                "mtp.exp.weight_scale": sp,
                "raw_u8": sp,
            }
            sh_groups = {
                ple_prefix: [(0, f"{ple_prefix}.shard_0.weight", sp), (1, f"{ple_prefix}.shard_1.weight", sp)]
            }

            def _map(s: str) -> str:
                if s == f"{ple_prefix}.weight":
                    return "ple.weight"
                if s == "mtp.exp":
                    return "mtp_exp"
                return s

            _load_passthrough_weights(
                m,
                pt_map,
                sh_groups,
                dev=torch.device("cpu"),
                out_dtype=torch.float32,
                map_name=_map,
                is_text_only_model=True,
                has_overlay=False,
                int8_gs64_keys={"lin.weight"},
                nf4_mtp_gs64_keys={"mtp.exp"},
                has_nf4_ple=True,
            )
            self.assertTrue(np.allclose(m.lin.weight.detach().numpy(), ref_lin, atol=1e-6))
            ref_ple = np.concatenate(
                [
                    dequantize_nf4_gs64_np(np.frombuffer(p0_b, np.uint8).reshape(p0_sh), np.frombuffer(p0s_b, "<f2").reshape(p0s_sh)),
                    dequantize_nf4_gs64_np(np.frombuffer(p1_b, np.uint8).reshape(p1_sh), np.frombuffer(p1s_b, "<f2").reshape(p1s_sh)),
                ],
                axis=0,
            )
            self.assertTrue(np.allclose(m.ple.weight.detach().numpy(), ref_ple, atol=1e-6))
            self.assertTrue(np.allclose(m.mtp_exp.detach().numpy(), ref_mtp, atol=1e-6))
            self.assertEqual(m.raw_u8.detach().tolist(), [1, 2, 3, 4])

            # Negative: non-F16 scale must fail closed
            with self.assertRaises(ValueError):
                _dequantize_int8_gs64_tensor(
                    torch.from_numpy(np.frombuffer(q_b, np.int8).reshape(q_sh).copy()),
                    torch.from_numpy(np.frombuffer(qs_b, "<f2").reshape(qs_sh).copy()).float(),
                    out_dtype=torch.float32,
                )
            with self.assertRaises(ValueError):
                _dequantize_nf4_gs64_tensor(
                    torch.from_numpy(np.frombuffer(m_b, np.uint8).reshape(m_sh).copy()),
                    torch.from_numpy(np.frombuffer(ms_b, "<f2").reshape(ms_sh).copy()).float(),
                    out_dtype=torch.float32,
                )


if __name__ == "__main__":
    unittest.main()
