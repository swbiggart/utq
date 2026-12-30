# SPDX-License-Identifier: Apache-2.0
"""UTQ Python streaming tests."""
from __future__ import annotations

import array
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from test_utq_python import (
    UTQ_PY,
    _make_synthetic_moe_headers,
)
from utq.pack import (
    TensorWriteSpec,
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_MUL_CONST,
    default_codebook_for_bpw_x2,
    finalize_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.allocate import bpw_to_bpw_x2, plan_allocation_from_headers
from utq._core.overlay import checkpoint_fingerprint


class TestUtqStreaming(unittest.TestCase):
    def test_cli_dump_lut_hashes_plan_and_finalize(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "utq", "codebooks"],
            env={"PYTHONPATH": UTQ_PY},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("aa6c06926a77149c7b67b85133a65713c8d2236701877be30701b06b589a43e9", proc.stdout)

        # End-to-end CLI `utq plan` on a minimal valid 2-layer safetensors checkpoint
        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td) / "tiny_moe"
            mdir.mkdir()
            E, N, K = 4, 64, 128
            gu_raw = b"\x00" * (E * 2 * N * K * 2)
            dn_raw = b"\x00" * (E * K * N * 2)
            specs = [
                TensorWriteSpec("model.layers.0.mlp.experts.gate_up_proj", "BF16", [E, 2 * N, K], gu_raw),
                TensorWriteSpec("model.layers.0.mlp.experts.down_proj", "BF16", [E, K, N], dn_raw),
                TensorWriteSpec("model.layers.1.mlp.experts.gate_up_proj", "BF16", [E, 2 * N, K], gu_raw),
                TensorWriteSpec("model.layers.1.mlp.experts.down_proj", "BF16", [E, K, N], dn_raw),
            ]
            write_aligned_safetensors_streaming(mdir / "model.safetensors", specs)
            plan_out = pathlib.Path(td) / "tiny_plan.json"
            p_plan = subprocess.run(
                [
                    sys.executable, "-m", "utq", "plan",
                    "--model-dir", str(mdir),
                    "--target-bpw", "2.5",
                    "--min-bpw", "2.0",
                    "--max-bpw", "3.5",
                    "--output", str(plan_out),
                    "--json",
                ],
                env={"PYTHONPATH": UTQ_PY},
                capture_output=True,
                text=True,
                check=True,
            )
            plan_data = json.loads(p_plan.stdout)
            self.assertEqual(plan_data["schema_version"], "utq.plan.v1")
            self.assertAlmostEqual(plan_data["avg_quant_bpw"], 2.5, places=3)
            self.assertTrue(plan_out.is_file())

    def test_cli_finalize_adapter_sensitivity_regressions(self) -> None:
        from utq.adapters.hf_generic import HfGenericAdapter
        from utq.cli import _parse_layer_spec

        # 1. --layers range parsing shared across quantize / calibrate / finalize
        self.assertEqual(_parse_layer_spec("0-3,19,24-25"), [0, 1, 2, 3, 19, 24, 25])

        # 2. finalize_utq_dir: allows mixed hessian_mode, rejects interior gaps, rejects stale missing provenance
        with tempfile.TemporaryDirectory() as td:
            odir = pathlib.Path(td) / "fin"
            odir.mkdir()
            E, N, K, rx2 = 2, 32, 128, 5
            nw = 4 * rx2
            gp = "model.layers.0.mlp.experts.gate_proj"
            specs = [
                TensorWriteSpec(f"{gp}.trellis", "U32", [E, N // 32, K // 8, nw], array.array("I", [0] * (E * (N // 32) * (K // 8) * nw)).tobytes()),
                TensorWriteSpec(f"{gp}.scales", "F32", [E, N], array.array("f", [0.1] * (E * N)).tobytes()),
                TensorWriteSpec(f"{gp}.signs", "U32", [K // 32], array.array("I", [0] * (K // 32)).tobytes()),
            ]
            base_m = {
                "format": "utq.v1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "bpw_x2": "5",
                "codebook_id": "0",
                "model_fingerprint": "mfp_1",
                "scope": "experts",
                "encoder_tag": "enc_1",
                "bpw_x2_map_json": json.dumps({gp: 5}),
                "codebook_map_json": json.dumps({gp: 0}),
            }
            # Mixed hessian_mode across layers (L0 pooled, L1 per_expert) MUST succeed!
            write_aligned_safetensors_streaming(odir / "model-utq-L000.safetensors", specs, metadata=dict(base_m, layer_idx="0", hessian_mode="pooled"))
            write_aligned_safetensors_streaming(odir / "model-utq-L001.safetensors", specs, metadata=dict(base_m, layer_idx="1", hessian_mode="per_expert"))
            res = finalize_utq_dir(odir, require_license=False)
            self.assertEqual(res["n_shards"], 2)
            ucfg = json.loads((odir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(ucfg["layers"]["0"]["hessian_mode"], "pooled")
            self.assertEqual(ucfg["layers"]["1"]["hessian_mode"], "per_expert")

            # Interior gap (L0, L1, L3 — missing L2) MUST fail closed without --allow-partial!
            write_aligned_safetensors_streaming(odir / "model-utq-L003.safetensors", specs, metadata=dict(base_m, layer_idx="3", hessian_mode="per_expert"))
            with self.assertRaises(ValueError):
                finalize_utq_dir(odir, require_license=False)
            # Explicit allow_partial=True overrides gap check
            res_part = finalize_utq_dir(odir, require_license=False, allow_partial=True)
            self.assertEqual(res_part["n_shards"], 3)
            (odir / "model-utq-L003.safetensors").unlink()

            # Stale shard missing model_fingerprint alongside current shards MUST fail closed!
            stale_m = {k: v for k, v in base_m.items() if k != "model_fingerprint"}
            write_aligned_safetensors_streaming(odir / "model-utq-L002.safetensors", specs, metadata=dict(stale_m, layer_idx="2"))
            with self.assertRaises(ValueError):
                finalize_utq_dir(odir, require_license=False)

        # 3. HfGenericAdapter(scope="experts").layer_indices() skips dense prefix layers cleanly!
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            idx = {
                "weight_map": {
                    "language_model.model.layers.0.mlp.gate_proj.weight": "s0.safetensors",
                    "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed": "s1.safetensors",
                    "language_model.model.layers.2.block_sparse_moe.experts.0.w1.weight_packed": "s2.safetensors",
                }
            }
            (d / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
            self.assertEqual(HfGenericAdapter(d, scope="experts").layer_indices(), [1, 2])
            self.assertEqual(HfGenericAdapter(d, scope="auto").layer_indices(), [0, 1, 2])

        # 4. Sensitivity dict with source="uniform" + explicit values is NOT discarded, and mixed-sign JSONL fails closed!
        hdrs = _make_synthetic_moe_headers(n_layers=4, E=16, H=256, inter_dim=128, extra_fixed_bytes=0)
        p_exp = plan_allocation_from_headers(
            hdrs,
            "m4",
            target_bpw=2.5,
            min_bpw=2.0,
            max_bpw=3.5,
            sensitivity={"source": "uniform", "layers": {"0": 0.001, "1": 0.001, "2": 0.001, "3": 0.500}},
        )
        self.assertGreater(p_exp["layers"]["3"]["bpw_x2"], p_exp["layers"]["0"]["bpw_x2"])

        with tempfile.TemporaryDirectory() as td:
            jp = pathlib.Path(td) / "mixed_sign.jsonl"
            jp.write_text(
                "\n".join([
                    json.dumps({"layer": 0, "dkl": 0.01}),
                    json.dumps({"layer": 1, "dkl": 0.02}),
                    json.dumps({"layer": 2, "dkl": -0.01}),
                    json.dumps({"layer": 3, "dkl": -0.02}),
                ]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                plan_allocation_from_headers(hdrs, "m4", target_bpw=2.5, sensitivity=jp)

    def test_polish_source_tag_presets_plan_render_and_chunked_decode(self) -> None:
        from utq._cli_util import render_plan
        from utq.cli import _resolve_preset
        from utq.encode.cuda import get_encoder_source_tag

        # 1. Source tag hashes all existing provenance files without raising
        tag = get_encoder_source_tag()
        self.assertEqual(len(tag), 12)
        self.assertEqual(tag, get_encoder_source_tag())

        # 2. Presets resolve deterministically and allow explicit overrides
        self.assertEqual(_resolve_preset("fast", None, None), (1, 32))
        self.assertEqual(_resolve_preset("balanced", None, None), (8, 128))
        self.assertEqual(_resolve_preset("quality", None, None), (8, 128))
        self.assertEqual(_resolve_preset("fast", 8, 96), (8, 96))

        # 3. Option B plan renderer renders single-target and multi-target cleanly (rich ANSI-16 + plain)
        hdrs = _make_synthetic_moe_headers(n_layers=6, E=16, H=256, inter_dim=128, extra_fixed_bytes=16 * 1024 * 1024)
        p_single = plan_allocation_from_headers(hdrs, "demo-moe", target_bpw=2.75, min_bpw=2.5, max_bpw=3.5)
        txt_plain = render_plan(p_single, color=False, width=92)
        txt_ansi = render_plan(p_single, color=True, width=92)
        self.assertIn("demo-moe", txt_plain)
        self.assertNotIn("\x1b[", txt_plain)
        self.assertIn("\x1b[", txt_ansi)
        self.assertNotIn("\x1b[38;2;", txt_ansi)  # standard 16 ANSI colors only!

        from utq.allocate import plan_multi_target_from_headers
        p_multi = plan_multi_target_from_headers(hdrs, "demo-moe", [2.5, 3.0], mode="target_bpw")
        txt_multi = render_plan(p_multi, color=False, width=92)
        self.assertIn("Shard pool:", txt_multi)
        self.assertIn("Target", txt_multi)
        self.assertNotIn("\x1b[", txt_multi)

        # 4. Chunked MoE decode is bit-exact identical to unchunked decode (both 1D shared and 2D per-expert s_u)
        try:
            import torch
            from utq.decode import dequantize_utq_tensor
        except ImportError:
            return
        g = torch.Generator().manual_seed(77)
        E, n_rt, n_cb, nwords = 7, 2, 16, 20  # 2.5bpw, N=64, K=128
        tw = torch.randint(0, 1 << 31, (E, n_rt, n_cb, nwords), generator=g, dtype=torch.int64).to(torch.uint32)
        sr = (torch.rand((E, n_rt * 32), generator=g) + 0.1).to(torch.float16)
        su1 = torch.randint(0, 1 << 31, (n_cb * 8 // 32,), generator=g, dtype=torch.int64).to(torch.uint32)
        su2 = torch.randint(0, 1 << 31, (E, n_cb * 8 // 32), generator=g, dtype=torch.int64).to(torch.uint32)
        for su in (su1, su2):
            ref = dequantize_utq_tensor(tw, sr, su, cb_id=0, orig_shape=[7, 60, 128], device="cpu", out_dtype=torch.bfloat16, chunk_experts=0)
            chk = dequantize_utq_tensor(tw, sr, su, cb_id=0, orig_shape=[7, 60, 128], device="cpu", out_dtype=torch.bfloat16, chunk_experts=3)
            self.assertEqual(tuple(ref.shape), (7, 60, 128))
            self.assertEqual(float((ref.float() - chk.float()).abs().max().item()), 0.0)

    def test_streaming_expert_chunks_exact_and_bounded_ram(self) -> None:
        import gc
        import weakref
        from utq.adapters.base import StreamingExpertWeight
        from utq.adapters.hf_generic import HfGenericAdapter

        # 1. Pure-stdlib O(header) verification: iter_quant_targets NEVER reads weight payloads
        #    and yields StreamingExpertWeight across all 4 MoE layouts (including MXFP4 x2 K).
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # Pattern 1: Stacked Qwen4
            d1 = root / "p1"
            d1.mkdir()
            E1, N1, K1 = 6, 32, 128
            write_aligned_safetensors_streaming(
                d1 / "model.safetensors",
                [
                    TensorWriteSpec("model.layers.0.mlp.experts.gate_up_proj", "BF16", [E1, 2 * N1, K1], b"\x00" * (E1 * 2 * N1 * K1 * 2)),
                    TensorWriteSpec("model.layers.0.mlp.experts.down_proj", "BF16", [E1, K1, N1], b"\x00" * (E1 * K1 * N1 * 2)),
                ],
            )
            ad1 = HfGenericAdapter(d1, scope="experts")
            tgts1 = list(ad1.iter_quant_targets(0))
            self.assertEqual([t.prefix for t in tgts1], [
                "model.layers.0.mlp.experts.gate_proj",
                "model.layers.0.mlp.experts.up_proj",
                "model.layers.0.mlp.experts.down_proj",
            ])
            self.assertTrue(all(isinstance(t.weight, StreamingExpertWeight) for t in tgts1))
            self.assertEqual([t.weight.shape for t in tgts1], [(E1, N1, K1), (E1, N1, K1), (E1, K1, N1)])

            # Pattern 3: DeepSeek-V4.1 per-expert (`layers.0.ffn.experts.{e}.{w1,w3,w2}.weight`)
            d3 = root / "p3"
            d3.mkdir()
            E3, N3, K3 = 10, 32, 128
            specs3 = []
            for e in range(E3):
                for proj, (r, c) in (("w1", (N3, K3)), ("w3", (N3, K3)), ("w2", (K3, N3))):
                    specs3.append(TensorWriteSpec(f"layers.0.ffn.experts.{e}.{proj}.weight", "BF16", [r, c], b"\x00" * (r * c * 2)))
            write_aligned_safetensors_streaming(d3 / "model.safetensors", specs3)
            ad3 = HfGenericAdapter(d3, scope="experts")
            tgts3 = list(ad3.iter_quant_targets(0))
            self.assertEqual([t.prefix for t in tgts3], [
                "layers.0.ffn.experts.w1",
                "layers.0.ffn.experts.w3",
                "layers.0.ffn.experts.w2",
            ])
            self.assertTrue(all(isinstance(t.weight, StreamingExpertWeight) for t in tgts3))
            self.assertEqual([t.weight.shape for t in tgts3], [(E3, N3, K3), (E3, N3, K3), (E3, K3, N3)])

            # Pattern 4: Kimi-K3.1 MXFP4 (`weight_packed` U8 [N, K//2] -> dequant shape [E, N, K])
            d4 = root / "p4"
            d4.mkdir()
            E4, N4, K4 = 4, 32, 128
            specs4 = []
            for e in range(E4):
                for proj in ("w1", "w3", "w2"):
                    specs4.append(TensorWriteSpec(f"language_model.model.layers.0.block_sparse_moe.experts.{e}.{proj}.weight_packed", "U8", [N4, K4 // 2], b"\x00" * (N4 * (K4 // 2))))
                    specs4.append(TensorWriteSpec(f"language_model.model.layers.0.block_sparse_moe.experts.{e}.{proj}.weight_scale", "U8", [N4, K4 // 32], b"\x7f" * (N4 * (K4 // 32))))
            write_aligned_safetensors_streaming(d4 / "model.safetensors", specs4)
            ad4 = HfGenericAdapter(d4, scope="experts")
            tgts4 = list(ad4.iter_quant_targets(0))
            self.assertTrue(all(isinstance(t.weight, StreamingExpertWeight) for t in tgts4))
            self.assertEqual([t.weight.shape for t in tgts4], [(E4, N4, K4)] * 3)

        # 2. Full PyTorch + safetensors exactness & bounded-RAM verification
        try:
            import torch
            from safetensors.torch import save_file  # type: ignore[import-not-found]
            from utq.encode.math_ops import make_rademacher_su, quantize_weight_utq
        except ImportError:
            return

        class _DeterministicCpuMockEncoder:
            """Deterministic per-expert CPU mock matching UtqCudaEncoder's exact interface."""
            device_id = 0
            torch_device = "cpu"

            def quantize_device_ldlq(
                self, d_W, d_L, shared_L, d_lut_pos, cb_id, rate_x2, warm_steps=64, collect_stats=True
            ):
                E_c, N_c, K_c = d_W.shape
                nwords = 4 * rate_x2
                # Deterministic function of each individual expert slice (invariant to chunking!)
                wq = torch.round(d_W * 16.0) / 16.0
                # Pack deterministic uint32 checksum words per tile purely from wq[e, rt, cb]
                tiles = wq.reshape(E_c, N_c // 32, 32, K_c // 8, 8).permute(0, 1, 3, 2, 4).reshape(E_c, N_c // 32, K_c // 8, 256)
                qbits = (tiles * 16.0).to(torch.int64) & 0xFFFF
                words = torch.zeros((E_c, N_c // 32, K_c // 8, nwords), dtype=torch.int32)
                for w_i in range(nwords):
                    # Fold 8 elements per word deterministically
                    acc = (qbits[..., (w_i * 7) % 256] ^ (qbits[..., (w_i * 13 + 5) % 256] << 16)) & 0x7FFFFFFF
                    words[..., w_i] = acc.to(torch.int32)
                n_tiles = E_c * (N_c // 32) * (K_c // 8)
                return wq, words, n_tiles, 0

            def pack_su_device(self, d_su_f32):
                bits = (d_su_f32 < 0.0).to(torch.int64).reshape(-1, 32)
                shifts = torch.arange(32, dtype=torch.int64)
                packed = (bits << shifts).sum(dim=-1)
                return packed.to(torch.int32)

        enc = _DeterministicCpuMockEncoder()
        g = torch.Generator().manual_seed(2026)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 2a. DeepSeek-V4.1 per-expert layout (E=18, N=64, K=128, chunk_experts=4):
            #     Compare streaming chunked quantization vs monolithic torch.stack + track live chunk memory!
            E_ds, N_ds, K_ds = 18, 64, 128
            chunk_e = 4
            d_ds = root / "ds41_stream"
            d_ds.mkdir()
            tensors_ds: dict[str, torch.Tensor] = {}
            monolithic_ds: dict[str, torch.Tensor] = {}
            for proj, (r, c) in (("w1", (N_ds, K_ds)), ("w3", (N_ds, K_ds)), ("w2", (K_ds, N_ds))):
                per_e = []
                for e in range(E_ds):
                    t_bf16 = (torch.randn((r, c), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16)
                    tensors_ds[f"layers.0.ffn.experts.{e}.{proj}.weight"] = t_bf16
                    per_e.append(t_bf16.to(torch.float32))
                monolithic_ds[f"layers.0.ffn.experts.{proj}"] = torch.stack(per_e, dim=0)
            save_file(tensors_ds, str(d_ds / "model.safetensors"))

            ad_ds = HfGenericAdapter(d_ds, scope="experts")
            live_chunks: list[tuple[weakref.ref, int]] = []
            max_live_experts = 0
            max_single_chunk_experts = 0
            orig_load_chunk = StreamingExpertWeight.load_chunk

            def _tracked_load_chunk(self_w, e0: int, e1: int, device: str = "cpu"):
                nonlocal max_live_experts, max_single_chunk_experts
                chunk = orig_load_chunk(self_w, e0, e1, device=device)
                gc.collect()
                live_chunks[:] = [(r, n) for (r, n) in live_chunks if r() is not None]
                live_chunks.append((weakref.ref(chunk), int(chunk.shape[0])))
                cur_live = sum(n for _, n in live_chunks)
                max_live_experts = max(max_live_experts, cur_live)
                max_single_chunk_experts = max(max_single_chunk_experts, int(chunk.shape[0]))
                return chunk

            StreamingExpertWeight.load_chunk = _tracked_load_chunk  # type: ignore[method-assign]
            try:
                for tgt in ad_ds.iter_quant_targets(0):
                    self.assertIsInstance(tgt.weight, StreamingExpertWeight)
                    pad_K = ((tgt.weight.shape[-1] + 127) // 128) * 128
                    su = make_rademacher_su(pad_K, 0x12345678, device="cpu")
                    q_stream = quantize_weight_utq(
                        enc=enc, W=tgt.weight, H=None, su_f32=su, rate_x2=5, cb_id=0,
                        shared_H=True, chunk_experts=chunk_e, return_wq=False,
                    )
                    q_mono = quantize_weight_utq(
                        enc=enc, W=monolithic_ds[tgt.prefix], H=None, su_f32=su, rate_x2=5, cb_id=0,
                        shared_H=True, chunk_experts=E_ds, return_wq=False,
                    )
                    # Bit-identical encoded trellis words, s_row, s_u, and stats!
                    self.assertTrue(torch.equal(q_stream.trellis_i32, q_mono.trellis_i32))
                    self.assertTrue(torch.equal(q_stream.s_row_eff_f32, q_mono.s_row_eff_f32))
                    self.assertTrue(torch.equal(q_stream.su_i32, q_mono.su_i32))
                    self.assertEqual(q_stream.orig_shape, q_mono.orig_shape)
                    self.assertEqual(q_stream.padded_shape, q_mono.padded_shape)
                    self.assertEqual(q_stream.tb_closed, q_mono.tb_closed)
                    self.assertEqual(q_stream.tb_fallback, q_mono.tb_fallback)
                    self.assertAlmostEqual(q_stream.snr_db, q_mono.snr_db, places=6)
                    del tgt, q_stream, q_mono
            finally:
                StreamingExpertWeight.load_chunk = orig_load_chunk  # type: ignore[method-assign]

            # Peak live expert tensors across ALL 3 projections MUST stay bounded to 1 chunk (<= chunk_e, never E or 2*E!)
            self.assertEqual(max_single_chunk_experts, chunk_e)
            self.assertLessEqual(max_live_experts, chunk_e)

            # 2b. Stacked Qwen4 layout (both BF16 and FP8 block-scaled) streaming slice == monolithic stack
            for fmt in ("bf16", "fp8"):
                d_q = root / f"qwen4_{fmt}"
                d_q.mkdir()
                E_q, I_q, H_q = 10, 32, 128
                gu_f = torch.randn((E_q, 2 * I_q, H_q), generator=g, dtype=torch.float32) * 0.5
                dn_f = torch.randn((E_q, H_q, I_q), generator=g, dtype=torch.float32) * 0.5
                if fmt == "bf16":
                    save_file(
                        {
                            "model.layers.0.mlp.experts.gate_up_proj": gu_f.to(torch.bfloat16),
                            "model.layers.0.mlp.experts.down_proj": dn_f.to(torch.bfloat16),
                        },
                        str(d_q / "model.safetensors"),
                    )
                else:
                    gu_sc = 0.2 + torch.rand((E_q, 1, 1), generator=g, dtype=torch.float32)
                    dn_sc = 0.2 + torch.rand((E_q, 1, 1), generator=g, dtype=torch.float32)
                    save_file(
                        {
                            "model.layers.0.mlp.experts.gate_up_proj": gu_f.clamp(-200, 200).to(torch.float8_e4m3fn),
                            "model.layers.0.mlp.experts.gate_up_proj_scale_inv": gu_sc,
                            "model.layers.0.mlp.experts.down_proj": dn_f.clamp(-200, 200).to(torch.float8_e4m3fn),
                            "model.layers.0.mlp.experts.down_proj_scale_inv": dn_sc,
                        },
                        str(d_q / "model.safetensors"),
                    )
                ad_q = HfGenericAdapter(d_q, scope="experts")
                gu_full = ad_q.index.load_dequant_f32("model.layers.0.mlp.experts.gate_up_proj")
                dn_full = ad_q.index.load_dequant_f32("model.layers.0.mlp.experts.down_proj")
                refs_q = {
                    "model.layers.0.mlp.experts.gate_proj": gu_full[:, :I_q, :].contiguous(),
                    "model.layers.0.mlp.experts.up_proj": gu_full[:, I_q:, :].contiguous(),
                    "model.layers.0.mlp.experts.down_proj": dn_full.contiguous(),
                }
                for tgt in ad_q.iter_quant_targets(0):
                    self.assertIsInstance(tgt.weight, StreamingExpertWeight)
                    # Verify chunked materialize matches monolithic full load bit-for-bit!
                    chunks = [tgt.weight.load_chunk(e0, min(e0 + 3, E_q)) for e0 in range(0, E_q, 3)]
                    rebuilt = torch.cat(chunks, dim=0)
                    self.assertTrue(torch.equal(rebuilt, refs_q[tgt.prefix]), f"Stacked {fmt} drift on {tgt.prefix}")

    def test_rate_x2_3_pack_verify_allocate_and_decode(self) -> None:
        from utq._cli_util import render_plan
        from utq.pack import DEFAULT_CB_SCALE, valid_bpw_codebook

        # 1. Codebook & rate validation for rate_x2=3 (1.50 bpw, cb=0 only)
        self.assertEqual(bpw_to_bpw_x2("1.5"), 3)
        self.assertEqual(bpw_to_bpw_x2("1.50"), 3)
        self.assertEqual(bpw_to_bpw_x2(1.5), 3)
        self.assertEqual(default_codebook_for_bpw_x2(3), 0)
        self.assertTrue(valid_bpw_codebook(3, 0))
        self.assertFalse(valid_bpw_codebook(3, 1))
        self.assertFalse(valid_bpw_codebook(3, 2))
        self.assertIn(3, DEFAULT_CB_SCALE)

        # 2. Pack, verify, finalize at rate_x2=3 (nwords=12) + reject invalid cb_id!=0
        with tempfile.TemporaryDirectory() as td:
            odir = pathlib.Path(td) / "out_1p5"
            odir.mkdir()
            p = odir / "model-utq-L000.safetensors"
            E, N, K, rx2 = 4, 64, 128, 3
            nw = 4 * rx2
            self.assertEqual(nw, 12)
            tw = array.array("I", [0x13572468] * (E * (N // 32) * (K // 8) * nw)).tobytes()
            sr = array.array("f", [0.1] * (E * N)).tobytes()
            su = array.array("I", [0x5A5A5A5A] * (K // 32)).tobytes()
            gp = "model.layers.0.mlp.experts.gate_proj"
            specs = [
                TensorWriteSpec(f"{gp}.trellis", "U32", [E, N // 32, K // 8, nw], tw),
                TensorWriteSpec(f"{gp}.scales", "F32", [E, N], sr),
                TensorWriteSpec(f"{gp}.signs", "U32", [K // 32], su),
            ]
            meta = {
                "format": "utq.v1",
                "format_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "layer_idx": "0",
                "bpw_x2": "3",
                "codebook_id": "0",
                "bpw_x2_map_json": json.dumps({gp: 3}),
                "codebook_map_json": json.dumps({gp: 0}),
            }
            ds = write_aligned_safetensors_streaming(p, specs, metadata=meta)
            self.assertEqual(ds % UTQ_ALIGN, 0)
            vres = verify_utq_safetensors(p)
            self.assertTrue(vres["ok"])
            summary = finalize_utq_dir(odir, expected_layers=[0], require_license=False)
            self.assertEqual(summary["layers"]["0"]["bpw_x2"], 3)
            self.assertEqual(summary["layers"]["0"]["codebook_id"], 0)

            # cb_id=2 with rate_x2=3 MUST fail closed!
            p_bad = pathlib.Path(td) / "bad_1p5_cb2.safetensors"
            bad_meta = dict(meta, codebook_id="2", codebook_map_json=json.dumps({gp: 2}))
            write_aligned_safetensors_streaming(p_bad, specs, metadata=bad_meta)
            with self.assertRaises(ValueError):
                verify_utq_safetensors(p_bad)

        # 3. Allocator + Option B renderer with min_bpw=1.5 and target_bpw=1.75 (mix of 1.5b & 2.0b)
        hdrs = _make_synthetic_moe_headers(n_layers=6, E=16, H=256, inter_dim=128, extra_fixed_bytes=0)
        sens = {"source": "kl-loo", "gamma": 0.53, "layers": {str(i): 0.01 * (i + 1) for i in range(6)}}
        plan_1p5 = plan_allocation_from_headers(
            hdrs, "moe6_1p5", target_bpw=1.75, min_bpw=1.5, max_bpw=3.0, sensitivity=sens
        )
        self.assertAlmostEqual(plan_1p5["avg_quant_bpw"], 1.75, places=3)
        rx2_vals = [plan_1p5["layers"][str(i)]["bpw_x2"] for i in range(6)]
        self.assertIn(3, rx2_vals)
        self.assertTrue(all(plan_1p5["layers"][str(i)]["codebook_id"] == 0 for i in range(6)))
        txt = render_plan(plan_1p5, color=False, width=92)
        self.assertIn("1.5b", txt)

        # 4. Torch decode roundtrip at rate_x2=3 (if torch is available)
        try:
            import torch
            from utq.decode import dequantize_utq_tensor
        except ImportError:
            return
        g = torch.Generator().manual_seed(150)
        tw3 = torch.randint(0, 1 << 31, (2, 2, 16, 12), generator=g, dtype=torch.int64).to(torch.uint32)
        sr3 = torch.rand((2, 64), generator=g, dtype=torch.float32) + 0.1
        su3 = torch.randint(0, 1 << 31, (4,), generator=g, dtype=torch.int64).to(torch.uint32)
        w3 = dequantize_utq_tensor(tw3, sr3, su3, cb_id=0, device="cpu")
        self.assertEqual(tuple(w3.shape), (2, 64, 128))
        self.assertTrue(torch.isfinite(w3).all())

    def test_complete_vs_overlay_embedding_and_full_dir_verify(self) -> None:
        from utq.pack import UTQ_MIN_READER_VERSION, verify_utq_dir

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base_model"
            base_dir.mkdir()
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "config.json").write_text(
                json.dumps({"num_hidden_layers": 1, "hidden_size": 128, "tie_word_embeddings": True}),
                encoding="utf-8",
            )
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            # Base safetensors containing quantized linear + quantized embed + unquantized norm + excluded mtp
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [
                    TensorWriteSpec("model.embed_tokens.weight", "BF16", [50, 128], b"\x00" * (50 * 128 * 2)),
                    TensorWriteSpec("model.layers.0.mlp.gate_proj.weight", "BF16", [64, 128], b"\x00" * (64 * 128 * 2)),
                    TensorWriteSpec("model.layers.0.input_layernorm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
                    TensorWriteSpec("mtp.layers.0.weight", "BF16", [16], b"\x00" * 32),
                ],
            )

            out_dir = root / "utq_complete"
            out_dir.mkdir()
            # Layer 0 shard (dense)
            gp = "model.layers.0.mlp.gate_proj"
            tw_l0 = array.array("I", [0x11223344] * (2 * 16 * 36)).tobytes()
            sr_l0 = array.array("f", [0.1] * 64).tobytes()
            su_l0 = array.array("I", [0x55AA55AA] * 4).tobytes()
            write_aligned_safetensors_streaming(
                out_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{gp}.trellis", "U32", [2, 16, 36], tw_l0),
                    TensorWriteSpec(f"{gp}.scales", "F32", [64], sr_l0),
                    TensorWriteSpec(f"{gp}.signs", "U32", [4], su_l0),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "bpw_x2": "9",
                    "codebook_id": "2",
                    "model_dir_name": "tiny",
                    "model_fingerprint": checkpoint_fingerprint(base_dir),
                    "scope": "dense",
                    "block_ldl": "8",
                    "encoder_tag": "enc_001",
                },
            )
            # Auxiliary embedding shard (kind="embedding", orig_shape=[50, 128], different scope!)
            ep = "model.embed_tokens"
            tw_e = array.array("I", [0x22334455] * (2 * 16 * 32)).tobytes()
            sr_e = array.array("f", [0.1 if i < 50 else 0.0 for i in range(64)]).tobytes()
            su_e = array.array("I", [0xAA55AA55] * 4).tobytes()
            write_aligned_safetensors_streaming(
                out_dir / "model-utq-embed.safetensors",
                [
                    TensorWriteSpec(f"{ep}.trellis", "U32", [2, 16, 32], tw_e),
                    TensorWriteSpec(f"{ep}.scales", "F32", [64], sr_e),
                    TensorWriteSpec(f"{ep}.signs", "U32", [4], su_e),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "bpw_x2": "8",
                    "codebook_id": "2",
                    "model_dir_name": "tiny",
                    "model_fingerprint": checkpoint_fingerprint(base_dir),
                    "scope": "embed_only",
                    "encoder_tag": "enc_001",
                    "kind_map_json": json.dumps({ep: "embedding"}),
                    "orig_shapes_json": json.dumps({ep: [50, 128]}),
                },
            )

            # 1. Finalize as overlay first (verify packaging_mode='overlay' and utq_quantized_shards_only=True)
            s_ov = finalize_utq_dir(out_dir, model_dir=base_dir, require_license=True)
            self.assertEqual(s_ov["packaging_mode"], "overlay")
            cfg_ov = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_ov["min_reader_version"], UTQ_MIN_READER_VERSION)
            self.assertEqual(cfg_ov["tensors"][ep]["kind"], "embedding")
            self.assertTrue(cfg_ov["tensors"][ep]["tied_weights"])
            self.assertEqual(cfg_ov["tensors"][ep]["orig_shape"], [50, 128])
            idx_ov = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertTrue(idx_ov["metadata"]["utq_quantized_shards_only"])
            v_ov = verify_utq_dir(out_dir, verify_hashes=True)
            self.assertEqual(v_ov["packaging_mode"], "overlay")

            # 2. Finalize as complete via CLI (--base-dir + --exclude-prefix mtp.)
            p_fin = subprocess.run(
                [
                    sys.executable, "-m", "utq", "finalize",
                    str(out_dir),
                    "--base-dir", str(base_dir),
                    "--base-revision", "rev-test-123",
                    "--exclude-prefix", "mtp.",
                    "--json",
                ],
                env={"PYTHONPATH": UTQ_PY},
                capture_output=True,
                text=True,
                check=True,
            )
            fin_data = json.loads(p_fin.stdout)
            self.assertEqual(fin_data["packaging_mode"], "complete")
            self.assertEqual(fin_data["n_passthrough_shards"], 1)
            self.assertEqual(fin_data["n_passthrough_tensors"], 2)  # input_layernorm + model.norm (mtp excluded!)
            cfg_c = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_c["base_revision"], "rev-test-123")
            self.assertEqual(len(cfg_c["base_manifest_sha256"]), 64)
            self.assertEqual(cfg_c["passthrough_tensors"], ["model.layers.0.input_layernorm.weight", "model.norm.weight"])
            idx_c = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertFalse(idx_c["metadata"]["utq_quantized_shards_only"])
            self.assertIn("model.norm.weight", idx_c["weight_map"])
            self.assertNotIn("mtp.layers.0.weight", idx_c["weight_map"])

            # 3. Full-directory CLI `utq verify <dir> --check-sha256 --strict-align --json` PASS!
            p_ver = subprocess.run(
                [
                    sys.executable, "-m", "utq", "verify", str(out_dir),
                    "--strict-align", "--check-sha256", "--json",
                ],
                env={"PYTHONPATH": UTQ_PY},
                capture_output=True,
                text=True,
                check=True,
            )
            ver_data = json.loads(p_ver.stdout)
            self.assertTrue(ver_data["ok"])
            self.assertEqual(ver_data["packaging_mode"], "complete")
            self.assertEqual(ver_data["n_passthrough_tensors"], 2)

            # 4. Fail-closed checks on full-dir verify: min_reader_version=99, unknown feature, missing config.json
            cfg_bad_v = dict(cfg_c, min_reader_version=99)
            (out_dir / "utq_config.json").write_text(json.dumps(cfg_bad_v), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_utq_dir(out_dir)

            cfg_bad_f = dict(cfg_c, required_features=["lsb_ring", "unknown_feat_x"])
            (out_dir / "utq_config.json").write_text(json.dumps(cfg_bad_f), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_utq_dir(out_dir)

            (out_dir / "utq_config.json").write_text(json.dumps(cfg_c), encoding="utf-8")
            (out_dir / "config.json").unlink()
            with self.assertRaises(ValueError):
                verify_utq_dir(out_dir)


if __name__ == "__main__":
    unittest.main()
