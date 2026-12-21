# SPDX-License-Identifier: Apache-2.0
"""UTQ vLLM CUDA tests."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

from test_utq_vllm import (
    HAS_CUDA,
    HAS_TORCH,
    UTQ_ROOT,
    torch,
)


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

        # Test all 15 valid (cb_id, rate_x2) pairs across aligned & non-aligned shapes, shared & distinct s_u!
        valid_pairs = [
            *[(0, r) for r in (3, 4, 5, 6, 7)],
            *[(1, r) for r in (8, 9, 10, 11, 12)],
            *[(2, r) for r in (8, 9, 10, 11, 12)],
        ]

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

            # B. All 15 valid (cb_id, rate_x2) pairs at aligned (N=128, K=256)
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

                # 2. All 15 valid (cb_id, rate_x2) pairs in both decode (M=8) and prefill (M=64)
                for cb_id, rate_x2 in valid_pairs:
                    pfx = f"pair.cb{cb_id}.r{rate_x2}"
                    tw_b, tw_sh, sr_b, su_b, su_sh, cid, osh = ref_data[pfx]
                    for m_tok in (1, 8, 64):
                        x_bf16 = torch.randn((m_tok, 256), generator=g, dtype=torch.float32).to(
                            device="cuda:0", dtype=torch.bfloat16
                        )
                        y_got = fused_op(x_bf16, 0, [handles[pfx]], [0], [128], [128], [0], 256, 128, 48, 4)
                        row_x = x_bf16[0].float().cpu().tolist()
                        ref_y = uref.ref_matvec_f64(
                            tw_b, tw_sh, sr_b, su_b, su_sh, cid, row_x, orig_shape=osh, luts=luts, use_numpy=False
                        )
                        ref_t = torch.tensor(ref_y, dtype=torch.float32)
                        rel = float((y_got[0].float().cpu() - ref_t).norm() / ref_t.norm().clamp(min=1e-6))
                        self.assertLess(rel, 1.5e-2, f"pair=({cb_id},{rate_x2}) M={m_tok} rel={rel}")

                # 3. Real CUDA Graph capture + 0-ULP replay across BOTH decode (M=1,4,8,16) and prefill (M=64)!
                for m_graph in (1, 4, 8, 16, 64):
                    static_x = torch.randn((m_graph, 190), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    # Warmup once on side stream before capture
                    s = torch.cuda.Stream()
                    with torch.cuda.stream(s):
                        y_eager = fused_op(static_x, 0, f_handles, f_cols, f_pads, f_origs, f_sugs, 256, exp_out, 48, 4)
                    torch.cuda.current_stream().wait_stream(s)

                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        static_y = fused_op(static_x, 0, f_handles, f_cols, f_pads, f_origs, f_sugs, 256, exp_out, 48, 4)
                    cg.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(static_y, y_eager), f"CUDAGraph M={m_graph} mismatch vs eager!")
                    y_first = static_y.clone()
                    cg.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(static_y, y_first), f"CUDAGraph M={m_graph} non-deterministic replay!")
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

                # Real CUDA Graph capture + bit-exact replay across decode (M=2) and prefill (M=12)!
                for m_graph in (2, 12):
                    sx = torch.randn((m_graph, h_dim), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    sids = torch.randint(0, e_cnt, (m_graph, 2), generator=g, dtype=torch.int32).to("cuda:0")
                    swts = torch.softmax(torch.randn((m_graph, 2), generator=g, dtype=torch.float32), dim=-1).to("cuda:0")
                    s = torch.cuda.Stream()
                    with torch.cuda.stream(s):
                        eager_y = moe_op(sx, sids, swts, 0, 0, e_cnt, h_dim, h_dim, 0, 0.0, 0.0, 8, 2)
                    torch.cuda.current_stream().wait_stream(s)
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        graph_y = moe_op(sx, sids, swts, 0, 0, e_cnt, h_dim, h_dim, 0, 0.0, 0.0, 8, 2)
                    cg.replay()
                    torch.cuda.synchronize()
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
                self.assertEqual(rt_r0.load_moe_shard_tp(0, shard_p, tp_rank=0, tp_world=2), (e_cnt, h_dim, i_dim // 2))
                self.assertEqual(rt_r1.load_moe_shard_tp(0, shard_p, tp_rank=1, tp_world=2), (e_cnt, h_dim, i_dim // 2))

                for m_tok, act_mode, slim in ((1, 0, 0.0), (4, 1, 2.0), (8, 0, 0.0), (16, 1, 2.0)):
                    x_bf16 = torch.randn((m_tok, h_dim), generator=g, dtype=torch.float32).to(
                        device="cuda:0", dtype=torch.bfloat16
                    )
                    ids = torch.randint(0, e_cnt, (m_tok, 2), generator=g, dtype=torch.int32).to("cuda:0")
                    wts = torch.softmax(torch.randn((m_tok, 2), generator=g, dtype=torch.float32), dim=-1).to("cuda:0")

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
