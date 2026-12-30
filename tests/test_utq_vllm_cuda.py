# SPDX-License-Identifier: Apache-2.0
"""UTQ vLLM CUDA tests."""
from __future__ import annotations

import ctypes
import json
import math
import os
import pathlib
import random
import struct
import sys
import tempfile
import unittest
from contextlib import closing
from unittest.mock import patch

from test_utq_vllm import (
    HAS_CUDA,
    HAS_TORCH,
    UTQ_ROOT,
    torch,
)

# Decode execution modes from utq_cuda_runtime.h.
UTQ_EXEC_DECODE = 0
UTQ_CUDA_MOE_DECODE_EXACT = 3


def _write_moe128_shard(path: pathlib.Path, rates: tuple[int, ...], *, extra_cb1: bool = False) -> None:
    from utq.pack import UTQ_BIT_ORDER, UTQ_MUL_CONST, TensorWriteSpec, write_aligned_safetensors_streaming

    prefix = "model.layers.0.mlp.experts"
    experts, hidden, intermediate = 8 + int(extra_cb1), 2048, 512
    specs = []
    metadata = {
        "format": "utq.v1", "min_reader_version": "1", "bit_order": UTQ_BIT_ORDER,
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "signs_alias_json": json.dumps({f"{prefix}.up_proj": f"{prefix}.gate_proj.signs"}),
    }
    if len(rates) == 1:
        metadata.update(bpw_x2=str(rates[0]), codebook_id="0" if rates[0] < 8 else "2")
    else:
        metadata["required_features_json"] = json.dumps(
            ["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"]
        )
    for proj in ("gate", "up", "down"):
        key = f"{prefix}.{proj}_proj"
        n, k = (hidden, intermediate) if proj == "down" else (intermediate, hidden)
        if len(rates) == 1:
            shape = [experts, n // 32, k // 8, 4 * rates[0]]
            field = "trellis"
        else:
            codes = bytes(0 if r < 8 else 2 for r in rates)
            # The unrouted ninth expert uses codebook 1 at 4 bpw (bpw_x2=8).
            table = rates + (8,) if extra_cb1 else rates
            if extra_cb1:
                codes += bytes([1])
            specs.append(TensorWriteSpec(f"{key}.expert_bpw_x2", "U8", [experts], bytes(table)))
            specs.append(TensorWriteSpec(f"{key}.expert_codebook_id", "U8", [experts], codes))
            shape = [n * k // 64 * sum(table)]
            field = "trellis_flat"
        # Independent streams keep every routed byte identical when appending an expert.
        rng = random.Random(key)
        words = math.prod(shape)
        specs.append(TensorWriteSpec(f"{key}.{field}", "U32", shape, rng.randbytes(words * 4)))
        scale_rng = random.Random(key + ".scales")
        scales = struct.pack(f"<{experts * n}f", *(scale_rng.uniform(0.02, 0.05) for _ in range(experts * n)))
        specs.append(TensorWriteSpec(f"{key}.scales", "F32", [experts, n], scales))
        if proj != "up":
            signs = random.Random(key + ".signs").randbytes(k // 8)
            specs.append(TensorWriteSpec(f"{key}.signs", "U32", [k // 32], signs))
    write_aligned_safetensors_streaming(path, specs, metadata=metadata)


class TestMoe128Shards(unittest.TestCase):
    def test_per_expert_tables_and_routed_payloads(self) -> None:
        from utq.index._local_reuse import read_local_projection_layouts
        from utq.pack import verify_utq_safetensors

        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "experts.safetensors"
            for rates in ((6,) * 8, (8,) * 8, (7, 8) * 4):
                _write_moe128_shard(path, rates)
                verify_utq_safetensors(path, strict_utq=True)
                _, _, layouts, _ = read_local_projection_layouts(path, "0")
                self.assertEqual(len(layouts), 3)
                for layout in layouts.values():
                    self.assertTrue(layout.is_flat)
                    self.assertEqual(layout.rates, rates)
                    self.assertEqual(layout.codebooks, tuple(0 if r < 8 else 2 for r in rates))
            other = pathlib.Path(td) / "extra.safetensors"
            _write_moe128_shard(other, (7, 8) * 4, extra_cb1=True)
            verify_utq_safetensors(other, strict_utq=True)
            _, _, extended, _ = read_local_projection_layouts(other, "0")
            with path.open("rb") as a, other.open("rb") as b:
                for key, base in layouts.items():
                    extra = extended[key]
                    self.assertEqual(extra.rates, base.rates + (8,))
                    self.assertEqual(extra.codebooks, base.codebooks + (1,))
                    self.assertEqual(extra.signs_bytes, base.signs_bytes)
                    for field, size in (
                        ("trellis_base", base.trellis_offsets[-1]), ("scales_base", 8 * base.n_dim * 4),
                    ):
                        a.seek(getattr(base, field))
                        b.seek(getattr(extra, field))
                        self.assertEqual(a.read(size), b.read(size))


@unittest.skipUnless(HAS_TORCH and HAS_CUDA, "CUDA GPU required for live UTQ roofline kernel & graph parity tests")
class TestUtqVllmCudaRooflineParity(unittest.TestCase):
    """Live CUDA GPU exact parity & CUDA Graph capture tests across decode/prefill/fused/padded shapes."""

    def test_fused_decode_prefill_parity_all_m_rates_codebooks_and_cuda_graph(self) -> None:
        from utq.hf import UtqCudaRuntime
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            write_aligned_safetensors_streaming,
        )
        from utq.vllm import (
            _CUDA_RUNTIMES,
            ensure_utq_fused_custom_op,
        )

        ref_dir = str(UTQ_ROOT / "reference")
        if ref_dir not in sys.path:
            sys.path.insert(0, ref_dir)
        import utq_decode_ref as uref  # type: ignore[import-not-found]

        luts = uref.load_canonical_luts()
        g = torch.Generator().manual_seed(202612)
        rt = UtqCudaRuntime(device_id=0, auto_build=True)
        self.assertTrue(rt.has_roofline_dense_api, "Expected roofline dense C ABI in libutq_cuda_runtime.so")
        rt.ensure_dequant_workspace(min_elems=64 * 512)
        fused_op = ensure_utq_fused_custom_op()

        valid_pairs = [(0, r) for r in range(2, 8)] + [(cb, r) for cb in (1, 2) for r in range(8, 17)]

        with tempfile.TemporaryDirectory() as td:
            shard_p = pathlib.Path(td) / "roofline_parity.safetensors"
            specs: list[TensorWriteSpec] = []
            cb_map: dict[str, int] = {}
            rate_map: dict[str, int] = {}
            orig_shapes: dict[str, list[int]] = {}
            su_aliases: dict[str, str] = {}
            ref_data: dict[str, tuple[bytes, list[int], bytes, bytes, list[int], int, list[int]]] = {}

            def _u32_bytes(t: torch.Tensor) -> bytes:
                return t.detach().cpu().contiguous().numpy().astype("<u4").tobytes()

            def _f32_bytes(t: torch.Tensor) -> bytes:
                return t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()

            def _add_proj(
                pfx: str,
                orig_n: int,
                orig_k: int,
                cb_id: int,
                rate_x2: int,
                su_tensor: torch.Tensor,
                su_alias_key: str | None = None,
            ) -> None:
                pad_n = ((orig_n + 31) // 32) * 32
                pad_k = ((orig_k + 127) // 128) * 128
                tw = torch.randint(
                    -(2**31), 2**31 - 1, (pad_n // 32, pad_k // 8, 4 * rate_x2), generator=g, dtype=torch.int32
                )
                sr = 0.05 + 0.08 * torch.rand((pad_n,), generator=g, dtype=torch.float32)
                if orig_n < pad_n:
                    sr[orig_n:] = 0.0
                specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), _u32_bytes(tw)))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), _f32_bytes(sr)))
                if su_alias_key is None:
                    specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", list(su_tensor.shape), _u32_bytes(su_tensor)))
                else:
                    su_aliases[pfx] = su_alias_key
                cb_map[pfx] = cb_id
                rate_map[pfx] = rate_x2
                orig_shapes[pfx] = [orig_n, orig_k]
                ref_data[pfx] = (
                    _u32_bytes(tw),
                    list(tw.shape),
                    _f32_bytes(sr),
                    _u32_bytes(su_tensor),
                    list(su_tensor.shape),
                    cb_id,
                    [orig_n, orig_k],
                )

            # A. Non-aligned fused sibling pair sharing s_u (orig_k=190 -> pad_k=256, orig_n=45 + 64)
            su_256 = torch.randint(-(2**31), 2**31 - 1, (256 // 32,), generator=g, dtype=torch.int32)
            su_256_b = torch.randint(-(2**31), 2**31 - 1, (256 // 32,), generator=g, dtype=torch.int32)
            _add_proj("fused.a", 45, 190, 2, 9, su_256)
            _add_proj("fused.b", 64, 190, 2, 9, su_256, su_alias_key="fused.a.signs")
            _add_proj("fused.c_diff_rate", 32, 190, 0, 5, su_256, su_alias_key="fused.a.signs")
            _add_proj("fused.d_diff_su", 32, 190, 2, 9, su_256_b)

            # B. All 24 valid (cb_id, rate_x2) pairs at aligned (N=128, K=256)
            for cb_id, rate_x2 in valid_pairs:
                _add_proj(f"pair.cb{cb_id}.r{rate_x2}", 128, 256, cb_id, rate_x2, su_256)

            write_aligned_safetensors_streaming(
                shard_p,
                specs,
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "required_features_json": json.dumps(
                        ["lsb_ring", "packed_1bit_u32_signs", "rate_1p0", "rate_high"]
                    ),
                    "codebook_map_json": json.dumps(cb_map),
                    "bpw_x2_map_json": json.dumps(rate_map),
                    "orig_shapes_json": json.dumps(orig_shapes),
                    "signs_alias_json": json.dumps(su_aliases),
                },
            )

            handles: dict[str, int] = {}
            for pfx in ref_data:
                h, _ = rt.load_dense_proj(shard_p, pfx, rate_x2=rate_map[pfx], cb_id=cb_map[pfx])
                handles[pfx] = h

            # Verify exact s_u deduplication
            self.assertTrue(rt.dense_same_su(handles["fused.a"], handles["fused.b"]))
            self.assertTrue(rt.dense_same_su(handles["fused.a"], handles["fused.c_diff_rate"]))
            self.assertFalse(rt.dense_same_su(handles["fused.a"], handles["fused.d_diff_su"]))

            prev_rt = _CUDA_RUNTIMES.get(0)
            _CUDA_RUNTIMES[0] = rt
            try:
                # 1. Sweep M across decode + batched decode + prefill boundaries for fused 4-proj (shared/mixed/distinct)!
                f_handles = [
                    handles["fused.a"],
                    handles["fused.b"],
                    handles["fused.c_diff_rate"],
                    handles["fused.d_diff_su"],
                ]
                f_cols = [0, 45, 109, 141]
                f_pads = [64, 64, 32, 32]
                f_origs = [45, 64, 32, 32]
                f_sugs = [0, 0, 0, 1]
                exp_out = 184  # includes 11 tail pad cols [173..184)

                for m_tok in (1, 2, 3, 4, 7, 8, 16, 31, 32, 33, 48, 64, 128, 256, 512, 1024):
                    x_bf16 = torch.randn((m_tok, 190), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    y_got = fused_op(x_bf16, 0, f_handles, f_cols, f_pads, f_origs, f_sugs, 256, exp_out, 48, 4)
                    self.assertEqual(tuple(y_got.shape), (m_tok, exp_out))
                    self.assertEqual(y_got.dtype, torch.bfloat16)
                    self.assertEqual(float(y_got[:, 173:].abs().max().item()), 0.0)

                    # Spot-check first, middle, last rows against exact FP64 utq_decode_ref
                    check_rows = sorted({0, m_tok // 2, m_tok - 1})
                    x_cpu = x_bf16.float().cpu()
                    y_cpu = y_got.float().cpu()
                    for r_idx in check_rows:
                        row_x = x_cpu[r_idx].tolist()
                        for pfx, c0, on in zip(
                            ("fused.a", "fused.b", "fused.c_diff_rate", "fused.d_diff_su"), f_cols, f_origs
                        ):
                            tw_b, tw_sh, sr_b, su_b, su_sh, cid, osh = ref_data[pfx]
                            ref_y = uref.ref_matvec_f64(
                                tw_b, tw_sh, sr_b, su_b, su_sh, cid, row_x, orig_shape=osh, luts=luts, use_numpy=False
                            )
                            got_t = y_cpu[r_idx, c0 : c0 + on]
                            ref_t = torch.tensor(ref_y, dtype=torch.float32)
                            rel = float((got_t - ref_t).norm() / ref_t.norm().clamp(min=1e-6))
                            self.assertLess(rel, 1.5e-2, f"M={m_tok} row={r_idx} proj={pfx} rel={rel}")

                def check_graph(static_x, args, label):
                    # Warm up on a different stream from capture and replay.
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        y_eager = fused_op(static_x, 0, *args)
                    torch.cuda.current_stream().wait_stream(s)

                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        static_y = fused_op(static_x, 0, *args)
                    cg.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(static_y, y_eager), f"CUDAGraph {label} mismatch vs eager!")
                    y_first = static_y.clone()
                    cg.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(static_y, y_first), f"CUDAGraph {label} replay drift")

                # 2. All 24 valid (cb_id, rate_x2) pairs in both decode (M=8) and prefill (M=64)
                for cb_id, rate_x2 in valid_pairs:
                    pfx = f"pair.cb{cb_id}.r{rate_x2}"
                    tw_b, tw_sh, sr_b, su_b, su_sh, cid, osh = ref_data[pfx]
                    args = ([handles[pfx]], [0], [128], [128], [0], 256, 128, 48, 4)
                    for m_tok in (1, 8, 64):
                        x_bf16 = torch.randn((m_tok, 256), generator=g, dtype=torch.float32).to(
                            device="cuda:0", dtype=torch.bfloat16
                        )
                        y_got = fused_op(x_bf16, 0, *args)
                        row_x = x_bf16[0].float().cpu().tolist()
                        ref_y = uref.ref_matvec_f64(
                            tw_b, tw_sh, sr_b, su_b, su_sh, cid, row_x, orig_shape=osh, luts=luts, use_numpy=False
                        )
                        ref_t = torch.tensor(ref_y, dtype=torch.float32)
                        rel = float((y_got[0].float().cpu() - ref_t).norm() / ref_t.norm().clamp(min=1e-6))
                        self.assertLess(rel, 1.5e-2, f"pair=({cb_id},{rate_x2}) M={m_tok} rel={rel}")
                        check_graph(x_bf16, args, f"{pfx} M={m_tok}")

                # 3. Real CUDA Graph capture + 0-ULP replay across BOTH decode (M=1,4,8,16) and prefill (M=64)!
                for m_graph in (1, 4, 8, 16, 64):
                    static_x = torch.randn((m_graph, 190), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    args = (f_handles, f_cols, f_pads, f_origs, f_sugs, 256, exp_out, 48, 4)
                    check_graph(static_x, args, f"fused M={m_graph}")
            finally:
                if prev_rt is None:
                    _CUDA_RUNTIMES.pop(0, None)
                else:
                    _CUDA_RUNTIMES[0] = prev_rt
                rt.close()

    def test_native_cuda_embed_lookup_parity_oob_and_cuda_graph(self) -> None:
        from utq.decode import dequantize_utq_tensor
        from utq.hf import UtqCudaRuntime
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            write_aligned_safetensors_streaming,
        )
        from utq.vllm import (
            _CUDA_RUNTIMES,
            ensure_utq_embed_custom_op,
        )

        g = torch.Generator().manual_seed(202613)
        rt = UtqCudaRuntime(device_id=0, auto_build=True)
        self.assertTrue(rt.has_embed_lookup_api, "Expected utq_cuda_embed_lookup_bf16 in libutq_cuda_runtime.so")
        embed_op = ensure_utq_embed_custom_op()

        orig_v, pad_v, orig_d, pad_d = 77, 96, 190, 256
        cases = [(0, 5), (1, 8), (2, 9)]

        def _u32_bytes(t: torch.Tensor) -> bytes:
            return t.detach().cpu().contiguous().numpy().astype("<u4").tobytes()

        def _f32_bytes(t: torch.Tensor) -> bytes:
            return t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()

        with tempfile.TemporaryDirectory() as td:
            shard_p = pathlib.Path(td) / "embed_parity.safetensors"
            specs: list[TensorWriteSpec] = []
            cb_map: dict[str, int] = {}
            rate_map: dict[str, int] = {}
            orig_shapes: dict[str, list[int]] = {}
            ref_tables: dict[str, torch.Tensor] = {}

            for cid, rx2 in cases:
                pfx = f"emb.cb{cid}.r{rx2}"
                tw = torch.randint(-(2**31), 2**31 - 1, (pad_v // 32, pad_d // 8, 4 * rx2), generator=g, dtype=torch.int32)
                sr = 0.05 + 0.08 * torch.rand((pad_v,), generator=g, dtype=torch.float32)
                sr[orig_v:] = 0.0
                su = torch.randint(-(2**31), 2**31 - 1, (pad_d // 32,), generator=g, dtype=torch.int32)
                specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), _u32_bytes(tw)))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), _f32_bytes(sr)))
                specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", list(su.shape), _u32_bytes(su)))
                cb_map[pfx] = cid
                rate_map[pfx] = rx2
                orig_shapes[pfx] = [orig_v, orig_d]
                ref_tables[pfx] = dequantize_utq_tensor(
                    tw, sr, su, cb_id=cid, orig_shape=[orig_v, orig_d], device="cpu", out_dtype=torch.float32
                )

            write_aligned_safetensors_streaming(
                shard_p,
                specs,
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "codebook_map_json": json.dumps(cb_map),
                    "bpw_x2_map_json": json.dumps(rate_map),
                    "orig_shapes_json": json.dumps(orig_shapes),
                },
            )

            prev_rt = _CUDA_RUNTIMES.get(0)
            _CUDA_RUNTIMES[0] = rt
            try:
                valid_ids = [0, 1, 15, 31, 32, 63, 64, 76]
                oob_ids = [-1, -(1 << 33), orig_v, pad_v - 1, pad_v, 999999, (1 << 33), (1 << 33) + 5]
                for cid, rx2 in cases:
                    pfx = f"emb.cb{cid}.r{rx2}"
                    h, dims = rt.load_dense_proj(shard_p, pfx, rate_x2=rx2, cb_id=cid)
                    self.assertEqual(dims, (pad_v, pad_d, orig_v, orig_d))

                    ids_i64 = torch.tensor(valid_ids, dtype=torch.int64, device="cuda:0")
                    ids_i32 = torch.tensor(valid_ids, dtype=torch.int32, device="cuda:0")
                    out64 = embed_op(ids_i64, 0, h, orig_v, orig_d, 0)
                    out32 = embed_op(ids_i32, 0, h, orig_v, orig_d, 0)
                    self.assertTrue(torch.equal(out64, out32))
                    ref_rows = ref_tables[pfx][valid_ids]
                    rel = float((out64.float().cpu() - ref_rows).norm() / ref_rows.norm().clamp(min=1e-6))
                    self.assertLess(rel, 5e-3, f"embed ({cid},{rx2}) rel={rel}")

                    # OOB IDs must return NaN cleanly without OOB memory faults
                    out_oob = embed_op(torch.tensor(oob_ids, dtype=torch.int64, device="cuda:0"), 0, h, orig_v, orig_d, 0)
                    self.assertTrue(bool(torch.isnan(out_oob).all().item()))

                # Real CUDA Graph capture + replay (2D shape with valid + OOB IDs!)
                h0, _ = rt.load_dense_proj(shard_p, "emb.cb2.r9", rate_x2=9, cb_id=2)
                static_ids = torch.tensor([[0, 31, 64, 76], [1, 15, 32, -1]], dtype=torch.int64, device="cuda:0")
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    eager_out = embed_op(static_ids, 0, h0, orig_v, orig_d, 0)
                torch.cuda.current_stream().wait_stream(s)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    graph_out = embed_op(static_ids, 0, h0, orig_v, orig_d, 0)
                cg.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(graph_out[0], eager_out[0]))
                self.assertTrue(torch.equal(graph_out[1, :3], eager_out[1, :3]))
                self.assertTrue(bool(torch.isnan(graph_out[1, 3]).all().item()))
            finally:
                if prev_rt is None:
                    _CUDA_RUNTIMES.pop(0, None)
                else:
                    _CUDA_RUNTIMES[0] = prev_rt
                rt.close()

    def test_moe128_exact_decode(self) -> None:
        """Compare each single-token BF16 launch with general decode before output rounding."""
        from utq.hf import UtqCudaRuntime

        experts, hidden, intermediate, topk = 8, 2048, 512, 8
        stream = torch.cuda.current_stream(0).cuda_stream
        gen = torch.Generator().manual_seed(2048512)
        x = torch.randn((8, hidden), generator=gen).to("cuda:0", torch.bfloat16)
        weights = torch.rand((8, topk), generator=gen, dtype=torch.float32).to("cuda:0")
        ids = torch.stack([torch.randperm(experts, generator=gen) for _ in range(8)]).to("cuda:0", torch.int32)
        ids[1, 0], ids[1, 4], ids[2, :] = experts, -1, -1

        def forward(rt: UtqCudaRuntime, start: int, count: int, mode: int) -> torch.Tensor:
            y = torch.full((count, hidden), float("nan"), device="cuda:0", dtype=torch.float32)
            rt.moe_forward_dev_bf16(
                stream, 0, x[start:].data_ptr(), ids[start:].data_ptr(), weights[start:].data_ptr(),
                count, topk, mode, 0, 0.0, 0.0, y.data_ptr(),
            )
            return y

        cases = [(r,) for r in range(5, 11)] + [
            (6,) * 8, (8,) * 8, (7, 8) * 4, (2, 3, 4, 5, 6, 7, 5, 7), (8, 9, 10, 11, 12, 9, 8, 10),
        ]
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ):
            os.environ.pop("UTQ_CUDA_DECODE_SPLIT_K", None)
            for rates in cases:
                with self.subTest(rates=rates), closing(UtqCudaRuntime(device_id=0)) as rt:
                    path = pathlib.Path(td) / "decode.safetensors"
                    _write_moe128_shard(path, rates)
                    self.assertEqual(rt.load_moe_shard(0, path), (experts, hidden, intermediate))
                    single = torch.cat([forward(rt, i, 1, UTQ_EXEC_DECODE) for i in range(8)])
                    self.assertTrue(torch.isfinite(single).all().item())
                    self.assertGreater(single[0].abs().max().item(), 0.0)
                    self.assertEqual(single[2].abs().max().item(), 0.0)
                    for m in range(1, 9):
                        batch = forward(rt, 0, m, UTQ_CUDA_MOE_DECODE_EXACT)
                        self.assertTrue(torch.equal(batch.view(torch.int32), single[:m].view(torch.int32)), f"M={m}")

    def test_moe_mask5_matches_mask7(self) -> None:
        """Compare specialized and general dispatch with identical routed experts."""
        from utq._core.cuda_fp8 import UTQ_CUDA_MOE_PREFILL_BF16, UTQ_CUDA_MOE_PREFILL_FP8, UTQ_CUDA_MOE_PREFILL_INT8
        from utq.hf import UtqCudaRuntime

        hidden, topk, tokens = 2048, 8, 64
        stream = torch.cuda.current_stream(0).cuda_stream
        gen = torch.Generator().manual_seed(578)
        x = torch.randn((tokens, hidden), generator=gen).to("cuda:0", torch.bfloat16)
        ids = torch.stack([torch.randperm(topk, generator=gen) for _ in range(tokens)]).to("cuda:0", torch.int32)
        weights = torch.rand((tokens, topk), generator=gen).to("cuda:0", torch.float32)
        ptrs = (stream, 0, x.data_ptr(), ids.data_ptr(), weights.data_ptr())

        def run(path, experts, m, mode, dequant):
            with closing(UtqCudaRuntime(device_id=0)) as rt:
                self.assertEqual(rt.load_moe_shard(0, path), (experts, hidden, 512))
                dtype = torch.bfloat16 if dequant else torch.float32
                y = torch.full((m, hidden), float("nan"), device="cuda:0", dtype=dtype)
                if dequant:
                    # Only the BF16 I/O entry point enables grouped MoE dequantization.
                    count = rt._lib.utq_cuda_moe_cublas_proj_count
                    count.argtypes, count.restype = [ctypes.c_void_p], ctypes.c_uint64
                    before = count(rt._ctx)
                    rt.moe_forward_dev_bf16_io(*ptrs, m, topk, mode, 0, 0.0, 0.0, hidden, y.data_ptr())
                    self.assertEqual(count(rt._ctx) - before, 3, "Expected grouped gate, up and down projections")
                else:
                    rt.moe_forward_dev_bf16(*ptrs, m, topk, mode, 0, 0.0, 0.0, y.data_ptr())
                self.assertTrue(torch.isfinite(y).all().item())
                self.assertGreater(y.abs().max().item(), 0.0)
                return y.view(torch.int16 if dequant else torch.int32)

        cases = [
            ("exact", 1, UTQ_CUDA_MOE_DECODE_EXACT), ("exact", 4, UTQ_CUDA_MOE_DECODE_EXACT),
            ("split-k", 1, UTQ_EXEC_DECODE), ("bf16", tokens, UTQ_CUDA_MOE_PREFILL_BF16),
            ("int8", tokens, UTQ_CUDA_MOE_PREFILL_INT8), ("fp8", tokens, UTQ_CUDA_MOE_PREFILL_FP8),
            ("dequant", tokens, UTQ_CUDA_MOE_PREFILL_BF16),
        ]
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, UTQ_CUDA_MOE_PREFILL_CUBLAS="1"):
            for var in ("UTQ_VLLM_DETERMINISTIC_BATCH", "VLLM_BATCH_INVARIANT", "UTQ_CUDA_PRE_CHUNK_SLOTS"):
                os.environ.pop(var, None)
            mask5, mask7 = pathlib.Path(td) / "mask5.safetensors", pathlib.Path(td) / "mask7.safetensors"
            _write_moe128_shard(mask5, (7, 8) * 4)
            _write_moe128_shard(mask7, (7, 8) * 4, extra_cb1=True)
            bf16_output = None
            for name, m, mode in cases:
                with self.subTest(path=name, m=m):
                    if name == "fp8" and torch.cuda.get_device_capability(0) < (8, 9):
                        self.skipTest("FP8 MMA requires SM89 or newer")
                    os.environ.pop("UTQ_CUDA_DECODE_SPLIT_K", None)
                    if name == "split-k":
                        os.environ["UTQ_CUDA_DECODE_SPLIT_K"] = "2"
                    actual = run(mask5, 8, m, mode, name == "dequant")
                    expected = run(mask7, 9, m, mode, name == "dequant")
                    self.assertTrue(torch.equal(actual, expected), "Mask 5 and mask 7 differ")
                    if name == "bf16":
                        bf16_output = actual
                    if name == "fp8" and bf16_output is not None:
                        self.assertFalse(torch.equal(actual, bf16_output), "FP8 runtime fell back to BF16")

    def test_native_cuda_moe_forward_parity_and_cuda_graph(self) -> None:
        import torch.nn.functional as F

        from utq.decode import dequantize_utq_tensor
        from utq.hf import UtqCudaRuntime
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            write_aligned_safetensors_streaming,
        )
        from utq.vllm import _CUDA_RUNTIMES, ensure_utq_moe_custom_op

        g = torch.Generator().manual_seed(202614)
        e_cnt, h_dim, i_dim, rx2, cid = 4, 128, 128, 5, 0
        tw_g = torch.randint(-(2**31), 2**31 - 1, (e_cnt, i_dim // 32, h_dim // 8, 4 * rx2), generator=g, dtype=torch.int32)
        sr_g = 0.05 + 0.08 * torch.rand((e_cnt, i_dim), generator=g, dtype=torch.float32)
        su_g = torch.randint(-(2**31), 2**31 - 1, (h_dim // 32,), generator=g, dtype=torch.int32)
        tw_u = torch.randint(-(2**31), 2**31 - 1, (e_cnt, i_dim // 32, h_dim // 8, 4 * rx2), generator=g, dtype=torch.int32)
        sr_u = 0.05 + 0.08 * torch.rand((e_cnt, i_dim), generator=g, dtype=torch.float32)
        tw_d = torch.randint(-(2**31), 2**31 - 1, (e_cnt, h_dim // 32, i_dim // 8, 4 * rx2), generator=g, dtype=torch.int32)
        sr_d = 0.05 + 0.08 * torch.rand((e_cnt, h_dim), generator=g, dtype=torch.float32)
        su_d = torch.randint(-(2**31), 2**31 - 1, (i_dim // 32,), generator=g, dtype=torch.int32)

        def _u32_bytes(t: torch.Tensor) -> bytes:
            return t.detach().cpu().contiguous().numpy().astype("<u4").tobytes()

        def _f32_bytes(t: torch.Tensor) -> bytes:
            return t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()

        w_g_ref = dequantize_utq_tensor(tw_g, sr_g, su_g, cb_id=cid, device="cpu", out_dtype=torch.float32)
        w_u_ref = dequantize_utq_tensor(tw_u, sr_u, su_g, cb_id=cid, device="cpu", out_dtype=torch.float32)
        w_d_ref = dequantize_utq_tensor(tw_d, sr_d, su_d, cb_id=cid, device="cpu", out_dtype=torch.float32)

        def _ref_moe(x_cpu: torch.Tensor, ids_cpu: torch.Tensor, wts_cpu: torch.Tensor, act_mode: int, slim: float) -> torch.Tensor:
            out = torch.zeros_like(x_cpu)
            for t_i in range(x_cpu.shape[0]):
                xt = x_cpu[t_i]
                for k_i in range(ids_cpu.shape[1]):
                    eid = int(ids_cpu[t_i, k_i].item())
                    wt = float(wts_cpu[t_i, k_i].item())
                    gv = w_g_ref[eid] @ xt
                    uv = w_u_ref[eid] @ xt
                    if act_mode == 1 and slim > 0.0:
                        gv = gv.clamp(max=slim)
                        uv = uv.clamp(min=-slim, max=slim)
                    act = F.silu(gv) * uv
                    out[t_i] += wt * (w_d_ref[eid] @ act)
            return out

        epfx = "model.layers.0.mlp.experts"
        with tempfile.TemporaryDirectory() as td:
            shard_p = pathlib.Path(td) / "moe_parity.safetensors"
            write_aligned_safetensors_streaming(
                shard_p,
                [
                    TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", list(tw_g.shape), _u32_bytes(tw_g)),
                    TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", list(sr_g.shape), _f32_bytes(sr_g)),
                    TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", list(su_g.shape), _u32_bytes(su_g)),
                    TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", list(tw_u.shape), _u32_bytes(tw_u)),
                    TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", list(sr_u.shape), _f32_bytes(sr_u)),
                    TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", list(tw_d.shape), _u32_bytes(tw_d)),
                    TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", list(sr_d.shape), _f32_bytes(sr_d)),
                    TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", list(su_d.shape), _u32_bytes(su_d)),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": str(cid),
                    "bpw_x2": str(rx2),
                    "signs_alias_json": json.dumps({f"{epfx}.up_proj": f"{epfx}.gate_proj.signs"}),
                },
            )

            rt = UtqCudaRuntime(device_id=0, auto_build=True)
            moe_op = ensure_utq_moe_custom_op()
            prev_rt = _CUDA_RUNTIMES.get(0)
            _CUDA_RUNTIMES[0] = rt
            try:
                dims = rt.load_moe_shard(0, shard_p, rate_x2=0, cb_id=0xFFFFFFFF)
                self.assertEqual(dims, (e_cnt, h_dim, i_dim))

                for m_tok, pre_mode, act_mode, slim in (
                    (1, 2, 0, 0.0),
                    (4, 2, 1, 2.0),
                    (8, 2, 0, 0.0),
                    (16, 1, 1, 2.0),
                ):
                    x_bf16 = torch.randn((m_tok, h_dim), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    ids = torch.randint(0, e_cnt, (m_tok, 2), generator=g, dtype=torch.int32).to("cuda:0")
                    wts = torch.softmax(torch.randn((m_tok, 2), generator=g, dtype=torch.float32), dim=-1).to("cuda:0")
                    y_got = moe_op(x_bf16, ids, wts, 0, 0, e_cnt, h_dim, h_dim, act_mode, slim, 0.0, 8, pre_mode)
                    y_ref = _ref_moe(x_bf16.float().cpu(), ids.cpu(), wts.cpu(), act_mode, slim)
                    tol = 5e-2 if (m_tok >= 8 and pre_mode == 1) else 2e-2
                    rel = float((y_got.float().cpu() - y_ref).norm() / y_ref.norm().clamp(min=1e-6))
                    self.assertLess(rel, tol, f"MoE M={m_tok} pmode={pre_mode} act={act_mode} rel={rel}")

                # Verify masked padding tokens (topk_ids == -1) produce exact zeros with zero illegal memory access!
                x_pad = torch.randn((16, h_dim), generator=g, dtype=torch.float32).to(
                    device="cuda:0", dtype=torch.bfloat16
                )
                ids_pad = torch.full((16, 2), -1, dtype=torch.int32, device="cuda:0")
                wts_pad = torch.ones((16, 2), dtype=torch.float32, device="cuda:0")
                y_pad = moe_op(x_pad, ids_pad, wts_pad, 0, 0, e_cnt, h_dim, h_dim, 0, 0.0, 0.0, 8, 2)
                self.assertEqual(float(y_pad.abs().max().item()), 0.0)

                # Capture BF16 decode and prefill, including the clamped activation.
                for m_graph, mode, limit in ((1, 1, 10.0), (2, 0, 0.0), (12, 1, 2.0)):
                    sx = torch.randn((m_graph, h_dim), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    if limit == 10.0:
                        sx.mul_(64.0)
                    sids = torch.randint(0, e_cnt, (m_graph, 2), generator=g, dtype=torch.int32).to("cuda:0")
                    swts = torch.softmax(torch.randn((m_graph, 2), generator=g, dtype=torch.float32), dim=-1).to("cuda:0")
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        eager_y = moe_op(sx, sids, swts, 0, 0, e_cnt, h_dim, h_dim, mode, limit, 0.0, 8, 2)
                    torch.cuda.current_stream().wait_stream(s)
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        graph_y = moe_op(sx, sids, swts, 0, 0, e_cnt, h_dim, h_dim, mode, limit, 0.0, 8, 2)
                    cg.replay()
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_stats()["allocation.all.allocated"]
                    cg.replay()
                    torch.cuda.synchronize()
                    self.assertEqual(torch.cuda.memory_stats()["allocation.all.allocated"], before)
                    self.assertTrue(torch.equal(graph_y, eager_y), f"MoE CUDAGraph M={m_graph} mismatch vs eager!")
            finally:
                if prev_rt is None:
                    _CUDA_RUNTIMES.pop(0, None)
                else:
                    _CUDA_RUNTIMES[0] = prev_rt
                rt.close()

    def test_native_cuda_moe_tp2_exact_allreduce_parity(self) -> None:
        from utq.hf import UtqCudaRuntime
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            write_aligned_safetensors_streaming,
        )
        from utq.vllm import _CUDA_RUNTIMES, ensure_utq_moe_custom_op

        g = torch.Generator().manual_seed(202616)
        e_cnt, h_dim, i_dim, rx2, cid = 4, 128, 256, 5, 0  # I=256 % (128 * 2) == 0
        tw_g = torch.randint(-(2**31), 2**31 - 1, (e_cnt, i_dim // 32, h_dim // 8, 4 * rx2), generator=g, dtype=torch.int32)
        sr_g = 0.05 + 0.08 * torch.rand((e_cnt, i_dim), generator=g, dtype=torch.float32)
        su_g = torch.randint(-(2**31), 2**31 - 1, (h_dim // 32,), generator=g, dtype=torch.int32)
        tw_u = torch.randint(-(2**31), 2**31 - 1, (e_cnt, i_dim // 32, h_dim // 8, 4 * rx2), generator=g, dtype=torch.int32)
        sr_u = 0.05 + 0.08 * torch.rand((e_cnt, i_dim), generator=g, dtype=torch.float32)
        tw_d = torch.randint(-(2**31), 2**31 - 1, (e_cnt, h_dim // 32, i_dim // 8, 4 * rx2), generator=g, dtype=torch.int32)
        sr_d = 0.05 + 0.08 * torch.rand((e_cnt, h_dim), generator=g, dtype=torch.float32)
        su_d = torch.randint(-(2**31), 2**31 - 1, (i_dim // 32,), generator=g, dtype=torch.int32)

        def _u32_bytes(t: torch.Tensor) -> bytes:
            return t.detach().cpu().contiguous().numpy().astype("<u4").tobytes()

        def _f32_bytes(t: torch.Tensor) -> bytes:
            return t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()

        epfx = "model.layers.0.mlp.experts"
        with tempfile.TemporaryDirectory() as td:
            shard_p = pathlib.Path(td) / "moe_tp2_parity.safetensors"
            write_aligned_safetensors_streaming(
                shard_p,
                [
                    TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", list(tw_g.shape), _u32_bytes(tw_g)),
                    TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", list(sr_g.shape), _f32_bytes(sr_g)),
                    TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", list(su_g.shape), _u32_bytes(su_g)),
                    TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", list(tw_u.shape), _u32_bytes(tw_u)),
                    TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", list(sr_u.shape), _f32_bytes(sr_u)),
                    TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", list(tw_d.shape), _u32_bytes(tw_d)),
                    TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", list(sr_d.shape), _f32_bytes(sr_d)),
                    TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", list(su_d.shape), _u32_bytes(su_d)),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": str(cid),
                    "bpw_x2": str(rx2),
                    "signs_alias_json": json.dumps({f"{epfx}.up_proj": f"{epfx}.gate_proj.signs"}),
                },
            )

            rt_full = UtqCudaRuntime(device_id=0, auto_build=True)
            self.assertTrue(rt_full.has_moe_tp_api, "Expected utq_cuda_load_moe_shard_tp in libutq_cuda_runtime.so")
            rt_r0 = UtqCudaRuntime(device_id=0, auto_build=True)
            rt_r1 = UtqCudaRuntime(device_id=0, auto_build=True)
            moe_op = ensure_utq_moe_custom_op()
            prev_rt = _CUDA_RUNTIMES.get(0)
            try:
                self.assertEqual(rt_full.load_moe_shard(0, shard_p), (e_cnt, h_dim, i_dim))
                with self.assertRaisesRegex(RuntimeError, r"TP MoE slice requires I % .*128.*tp_world"):
                    rt_r0.load_moe_shard_tp(0, shard_p, tp_rank=0, tp_world=3)
                self.assertEqual(rt_r0.load_moe_shard_tp(0, shard_p, tp_rank=0, tp_world=2), (e_cnt, h_dim, i_dim // 2))
                self.assertEqual(rt_r1.load_moe_shard_tp(0, shard_p, tp_rank=1, tp_world=2), (e_cnt, h_dim, i_dim // 2))

                for m_tok, act_mode, slim in (
                    (1, 0, 0.0), (4, 1, 2.0), (8, 0, 0.0), (16, 1, 2.0), (1, 1, 10.0),
                ):
                    x_bf16 = torch.randn((m_tok, h_dim), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    ids = torch.randint(0, e_cnt, (m_tok, 2), generator=g, dtype=torch.int32).to("cuda:0")
                    wts = torch.softmax(torch.randn((m_tok, 2), generator=g, dtype=torch.float32), dim=-1).to("cuda:0")

                    if slim == 10.0:
                        x_bf16.mul_(64.0)
                    _CUDA_RUNTIMES[0] = rt_full
                    y_full = moe_op(x_bf16, ids, wts, 0, 0, e_cnt, h_dim, h_dim, act_mode, slim, 0.0, 8, 2).float()
                    _CUDA_RUNTIMES[0] = rt_r0
                    y_r0 = moe_op(x_bf16, ids, wts, 0, 0, e_cnt, h_dim, h_dim, act_mode, slim, 0.0, 8, 2).float()
                    _CUDA_RUNTIMES[0] = rt_r1
                    y_r1 = moe_op(x_bf16, ids, wts, 0, 0, e_cnt, h_dim, h_dim, act_mode, slim, 0.0, 8, 2).float()

                    y_sum = y_r0 + y_r1
                    rel = float((y_sum - y_full).norm() / y_full.norm().clamp(min=1e-6))
                    self.assertLess(rel, 5e-3, f"CUDA TP=2 all-reduce mismatch M={m_tok} act={act_mode} rel={rel}")
            finally:
                if prev_rt is None:
                    _CUDA_RUNTIMES.pop(0, None)
                else:
                    _CUDA_RUNTIMES[0] = prev_rt
                rt_r1.close()
                rt_r0.close()
                rt_full.close()


if __name__ == "__main__":
    unittest.main()
