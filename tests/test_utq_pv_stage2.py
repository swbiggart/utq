# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage-2 E2E KL: exact full-vocab logZ, compressed-resident E2E KL, embed/lm_head writeback."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import tempfile
from typing import Any
import unittest

try:
    import numpy as np
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise unittest.SkipTest(f"numpy/torch not installed: {exc}") from exc

from utq._core.compat import compute_dir_compat_fingerprint
from utq._core.paths import read_safetensors_header, write_json_atomic
from utq.pack import (
    CB_SPECS,
    UTQ_ALIGN,
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    UTQ_SCALE_FACTOR,
    TensorWriteSpec,
    default_codebook_for_bpw_x2,
    verify_lut_hashes,
    verify_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.pv_tuning.config import PVTuningConfig, Stage2Config
from utq.pv_tuning.runner import LoadedPVRuntime, run_pv_pipeline
from utq.pv_tuning.shard_write import sha256_file
from utq.pv_tuning.stage2_e2e_kl import (
    CachedTopKLogits,
    NonFiniteTrainingError,
    cache_teacher_topk_logits,
    compute_cached_topk_kl_loss,
    run_stage2_e2e_kl,
)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class _DenseLayer(nn.Module):
    def __init__(self, h_dim: int = 128) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(h_dim)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(h_dim, h_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(h_dim, h_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hn = self.input_layernorm(hidden_states)
        return hidden_states + 0.25 * self.self_attn.o_proj(self.self_attn.q_proj(hn))


class _DenseModel(nn.Module):
    def __init__(self, vocab: int = 32, h_dim: int = 128) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, h_dim)
        self.model.layers = nn.ModuleList([_DenseLayer(h_dim)])
        self.model.norm = _RMSNorm(h_dim)
        self.lm_head = nn.Linear(h_dim, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(self.model.norm(h))


def _build_dense_utq_checkpoint(ckpt_dir: pathlib.Path, *, h_dim: int = 128, vocab: int = 32) -> pathlib.Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cid = default_codebook_for_bpw_x2(8)
    wmap, shas, tensors_cfg, layers_cfg, headers = {}, {}, {}, {}, []
    total_size = 0

    def _emit_shard(sname: str, entries: list[tuple[str, int, int]], lid: int | None = None) -> None:
        nonlocal total_size
        sp = ckpt_dir / sname
        specs, kind_m, rate_m, cb_m = [], {}, {}, {}
        for idx, (pfx, n_d, k_d) in enumerate(entries):
            n_rt, n_cb, nw = n_d // 32, k_d // 8, 32
            specs.extend([
                TensorWriteSpec(f"{pfx}.trellis", "U32", [n_rt, n_cb, nw], bytes([0x17 + idx]) * (n_rt * n_cb * nw * 4)),
                TensorWriteSpec(f"{pfx}.scales", "F32", [n_d], np.full((n_d,), 0.25, dtype=np.float32)),
                TensorWriteSpec(f"{pfx}.signs", "U32", [k_d // 32], np.full((k_d // 32,), 0x55555555, dtype=np.uint32)),
            ])
            kind_m[pfx], rate_m[pfx], cb_m[pfx] = "dense", 8, cid
        meta = {
            "schema_version": "utq.v1", "format": "utq.v1",
            "format_version": str(UTQ_FORMAT_VERSION), "min_reader_version": str(UTQ_MIN_READER_VERSION),
            "required_features_json": '["lsb_ring","packed_1bit_u32_signs"]',
            "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER, "scale_factor": str(UTQ_SCALE_FACTOR),
            "model_dir_name": "synth-s2", "model_fingerprint": "mfp-s2", "weight_content_fp": f"wfp-{sname}",
            "seed": "0x0", "encoder_tag": "synth", "scope": "all",
            "kind_map_json": json.dumps(kind_m, separators=(",", ":")),
            "bpw_x2_map_json": json.dumps(rate_m, separators=(",", ":")),
            "codebook_map_json": json.dumps(cb_m, separators=(",", ":")),
        }
        if lid is not None:
            meta["layer_idx"] = str(lid)
        write_aligned_safetensors_streaming(sp, specs, metadata=meta, align=UTQ_ALIGN)
        verify_utq_safetensors(sp, strict_utq=True, strict_align=True)
        hdr, _, fsize = read_safetensors_header(sp)
        sha = sha256_file(sp)
        shas[sname] = sha
        total_size += fsize
        headers.append((sname, hdr))
        for k in hdr:
            if k != "__metadata__":
                wmap[k] = sname
        for pfx, n_d, k_d in entries:
            tensors_cfg[pfx] = {"kind": "dense", "shape": [n_d, k_d], "bpw_x2": 8, "codebook_id": cid, "shard": sname}
        if lid is not None:
            layers_cfg[str(lid)] = {"shard": sname, "mixed_projection_bpw": False, "bpw_x2": 8, "codebook_id": cid, "sha256": sha, "file_bytes": fsize}

    _emit_shard(
        "model-utq-L000.safetensors",
        [("model.layers.0.self_attn.q_proj", h_dim, h_dim), ("model.layers.0.self_attn.o_proj", h_dim, h_dim)],
        lid=0,
    )
    _emit_shard("model-utq-embed.safetensors", [("model.embed_tokens", vocab, h_dim)])
    _emit_shard("model-utq-lm_head.safetensors", [("lm_head", vocab, h_dim)])

    pt_name = "model-passthrough-00001-of-00001.safetensors"
    pt_p = ckpt_dir / pt_name
    pt_tensors = ["model.layers.0.input_layernorm.weight", "model.norm.weight"]
    write_aligned_safetensors_streaming(
        pt_p,
        [TensorWriteSpec(tn, "F32", [h_dim], np.ones((h_dim,), dtype=np.float32)) for tn in pt_tensors],
        metadata={"schema_version": "utq.v1", "passthrough": "true"},
        align=UTQ_ALIGN,
    )
    shas[pt_name] = sha256_file(pt_p)
    total_size += int(pt_p.stat().st_size)
    for tn in pt_tensors:
        wmap[tn] = pt_name

    write_json_atomic(ckpt_dir / "config.json", {"model_type": "llama", "hidden_size": h_dim, "vocab_size": vocab, "quantization_config": {"quant_method": "utq", "required_features": ["lsb_ring", "packed_1bit_u32_signs"]}})
    write_json_atomic(ckpt_dir / "tokenizer_config.json", {"tokenizer_class": "PreTrainedTokenizerFast"})
    (ckpt_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    write_json_atomic(
        ckpt_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": total_size, "packaging_mode": "complete", "utq_quantized_shards_only": False}, "weight_map": wmap},
    )
    lut_hashes = verify_lut_hashes()
    write_json_atomic(
        ckpt_dir / "utq_config.json",
        {
            "schema_version": "utq.v1", "min_reader_version": UTQ_MIN_READER_VERSION, "packaging_mode": "complete",
            "is_complete": True, "required_features": ["lsb_ring", "packed_1bit_u32_signs"],
            "format": "utq.v1", "format_version": UTQ_FORMAT_VERSION, "bit_order": UTQ_BIT_ORDER,
            "mul_const": f"0x{UTQ_MUL_CONST:08X}", "tile_shape": "32x8", "tail_bite": True,
            "hadamard_block": 128, "rot_out": False, "signs_dtype": "packed_1bit_u32",
            "scale_factor": UTQ_SCALE_FACTOR, "codebooks": {str(k): CB_SPECS[k][0] for k in sorted(CB_SPECS)},
            "codebook_lut_sha256": {str(k): lut_hashes[k] for k in sorted(lut_hashes)},
            "base_revision": "sha256:0123456789abcdef", "base_manifest_sha256": "a" * 64,
            "compat_fingerprint": compute_dir_compat_fingerprint(headers, ctx=str(ckpt_dir)),
            "passthrough_shards": [pt_name], "passthrough_tensors": pt_tensors,
            "tensors": tensors_cfg, "layers": layers_cfg, "shard_sha256": shas,
        },
    )
    verify_utq_dir(ckpt_dir, strict_utq=True, strict_align=True, verify_hashes=True)
    return ckpt_dir


class TestUtqPvStage2(unittest.TestCase):
    def test_exact_full_vocab_logz_penalizes_leaked_tail_mass(self) -> None:
        # Teacher puts mass on tokens 0, 1; student boosts off-topK token 15 -> full-vocab logZ MUST increase KL!
        cached = CachedTopKLogits(
            top_vals_fp16=torch.tensor([[[4.0, 2.0]]], dtype=torch.float16),
            top_idx_int32=torch.tensor([[[0, 1]]], dtype=torch.int32),
            vocab_size=16,
            top_k=2,
        )
        s_clean = torch.full((1, 1, 16), -8.0, dtype=torch.float32)
        s_clean[0, 0, 0] = 4.0
        s_clean[0, 0, 1] = 2.0
        s_leaked = s_clean.clone()
        s_leaked[0, 0, 15] = 6.0  # massive probability mass leaked outside top-K!

        kl_clean = float(compute_cached_topk_kl_loss(s_clean, cached).item())
        kl_leaked = float(compute_cached_topk_kl_loss(s_leaked, cached).item())
        self.assertLess(kl_clean, 1e-3)
        self.assertGreater(kl_leaked, kl_clean + 1.5)

        s_nan = s_clean.clone()
        s_nan[0, 0, 0] = float("nan")
        with self.assertRaises(NonFiniteTrainingError):
            compute_cached_topk_kl_loss(s_nan, cached)

    def test_compressed_resident_stage2_reduces_kl_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _build_dense_utq_checkpoint(pathlib.Path(td) / "ckpt")
            torch.manual_seed(61)
            teacher = _DenseModel(vocab=32, h_dim=128).eval()
            student1 = copy.deepcopy(teacher)
            student2 = copy.deepcopy(teacher)
            train_b = [torch.randint(0, 32, (1, 5)) for _ in range(4)]
            val_b = [torch.randint(0, 32, (1, 5)) for _ in range(2)]
            c_tr = cache_teacher_topk_logits(teacher, train_b, top_k=16, device="cpu")
            c_va = cache_teacher_topk_logits(teacher, val_b, top_k=16, device="cpu")

            cfg = Stage2Config(
                lr=5e-2, steps=6, micro_batch_size=2, eval_every=2,
                compressed_resident=True, offload_frozen_layers=True, deterministic=True, seed=123,
            )
            r1 = run_stage2_e2e_kl(
                student_model=student1, train_batches=train_b, val_batches=val_b,
                cached_train_topk=c_tr, cached_val_topk=c_va, config=cfg, device="cpu",
                compressed_checkpoint_dir=ckpt,
            )
            r2 = run_stage2_e2e_kl(
                student_model=student2, train_batches=train_b, val_batches=val_b,
                cached_train_topk=c_tr, cached_val_topk=c_va, config=cfg, device="cpu",
                compressed_checkpoint_dir=ckpt,
            )
            self.assertTrue(r1.compressed_resident_active)
            self.assertTrue(r1.improved)
            self.assertLess(r1.best_val_kl, r1.initial_val_kl)
            self.assertAlmostEqual(r1.best_val_kl, r2.best_val_kl, places=6)

    def test_stage2_embed_and_lm_head_scale_writeback_passes_strict_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = _build_dense_utq_checkpoint(root / "src_utq")
            orig_cfg = json.loads((ckpt / "utq_config.json").read_text(encoding="utf-8"))

            torch.manual_seed(73)
            teacher = _DenseModel(vocab=32, h_dim=128).eval()
            cal_docs = [torch.randint(0, 32, (1, 5)) for _ in range(4)]

            def _loader(*_a, **_kw) -> LoadedPVRuntime:
                m = copy.deepcopy(teacher)
                return LoadedPVRuntime(model=m, layers_mod=m.model.layers, layer_pfx="model.layers", cal_docs=cal_docs, corp_sha="b" * 64)

            out_dir = root / "out_utq"
            res = run_pv_pipeline(
                mode="stage2", checkpoint=ckpt, base_model=root / "base", corpus=root / "c.jsonl",
                out_dir=out_dir,
                config=PVTuningConfig(
                    stage2=Stage2Config(
                        lr=5e-2, steps=4, micro_batch_size=2, eval_every=1,
                        top_k_logits=16, optimize_embed_head_scales=True, offload_frozen_layers=True,
                    ),
                    device="cpu",
                ),
                cal_docs=4, cal_len=5, runtime_loader=_loader, no_tui=True, quiet=True,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["verified"])
            verify_utq_dir(out_dir, strict_utq=True, strict_align=True, verify_hashes=True)
            new_cfg = json.loads((out_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertNotEqual(
                new_cfg["shard_sha256"]["model-utq-lm_head.safetensors"],
                orig_cfg["shard_sha256"]["model-utq-lm_head.safetensors"],
            )
            self.assertNotEqual(
                new_cfg["shard_sha256"]["model-utq-embed.safetensors"],
                orig_cfg["shard_sha256"]["model-utq-embed.safetensors"],
            )

    def test_stability_defaults_split_lr_warmup_anchor_and_skip_stage1(self) -> None:
        s2_def = Stage2Config()
        self.assertFalse(s2_def.optimize_router)
        self.assertAlmostEqual(s2_def.lr, 5e-5)
        self.assertAlmostEqual(s2_def.aux_lr, 1e-5)
        self.assertAlmostEqual(s2_def.router_lr, 1e-6)
        self.assertAlmostEqual(s2_def.warmup_fraction, 0.10)
        self.assertAlmostEqual(s2_def.min_lr_ratio, 0.10)
        self.assertAlmostEqual(s2_def.anchor_weight, 1e-4)
        self.assertEqual(s2_def.micro_batch_size, 4)
        self.assertEqual(s2_def.grad_accum_steps, 4)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = _build_dense_utq_checkpoint(root / "src_utq")
            torch.manual_seed(83)
            teacher = _DenseModel(vocab=32, h_dim=128).eval()
            cal_docs = [torch.randint(0, 32, (1, 5)) for _ in range(4)]

            def _loader(*_a, **_kw) -> LoadedPVRuntime:
                m = copy.deepcopy(teacher)
                return LoadedPVRuntime(model=m, layers_mod=m.model.layers, layer_pfx="model.layers", cal_docs=cal_docs, corp_sha="c" * 64)

            out_dir = root / "out_skip_s1"
            res = run_pv_pipeline(
                mode="run", checkpoint=ckpt, base_model=root / "base", corpus=root / "c.jsonl",
                out_dir=out_dir,
                config=PVTuningConfig(
                    skip_stage1=True,
                    stage2=Stage2Config(
                        lr=5e-2, aux_lr=1e-2, router_lr=1e-6, warmup_fraction=0.25, min_lr_ratio=0.10,
                        anchor_weight=1e-4, steps=4, micro_batch_size=2, grad_accum_steps=2,
                        eval_every=1, top_k_logits=16, offload_frozen_layers=True,
                    ),
                    device="cpu",
                ),
                cal_docs=4, cal_len=5, runtime_loader=_loader, no_tui=True, quiet=True,
            )
            self.assertTrue(res["ok"])
            self.assertIsNone(res["stage1"])
            self.assertIsNotNone(res["stage2"])
            manifest = json.loads((out_dir / "pv_tuning_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["mode"], "stage2")
            self.assertEqual(manifest["requested_mode"], "run")

    def test_mixed_length_micro_batch_and_val_kl_nonfinite_restore(self) -> None:
        torch.manual_seed(91)
        teacher = _DenseModel(vocab=32, h_dim=128).eval()
        student = copy.deepcopy(teacher)
        with torch.no_grad():
            student.model.layers[0].self_attn.q_proj.weight.add_(0.08 * torch.randn_like(student.model.layers[0].self_attn.q_proj.weight))
        # Mixed sequence lengths [100, 80, 120, 64] with micro_batch_size=4
        tr_batches = [torch.randint(0, 32, (1, ln)) for ln in (100, 80, 120, 64)]
        va_batches = [torch.randint(0, 32, (1, ln)) for ln in (40, 24)]
        tr_topk = cache_teacher_topk_logits(teacher, tr_batches, top_k=8, device="cpu", micro_batch_size=4)
        va_topk = cache_teacher_topk_logits(teacher, va_batches, top_k=8, device="cpu", micro_batch_size=2)
        res = run_stage2_e2e_kl(
            student_model=student,
            train_batches=tr_batches,
            val_batches=va_batches,
            cached_train_topk=tr_topk,
            cached_val_topk=va_topk,
            config=Stage2Config(lr=5e-2, steps=3, micro_batch_size=4, grad_accum_steps=1, eval_every=1, top_k_logits=8),
            device="cpu",
        )
        self.assertEqual(res.steps_completed, 3)
        self.assertLessEqual(res.best_val_kl, res.initial_val_kl)

        # Non-finite validation KL at periodic eval restores best_state before propagating
        student2 = copy.deepcopy(teacher)
        orig_w = student2.model.layers[0].self_attn.q_proj.weight.detach().clone()
        va_bad = [va_batches[0]]
        # Trigger NaN only on step 1 validation (initial val passes cleanly).
        call_n = {"n": 0}
        def _t_logits(_i: int, batch: torch.Tensor, is_val: bool) -> torch.Tensor:
            with torch.no_grad():
                out = teacher(batch)
            if is_val:
                call_n["n"] += 1
                if call_n["n"] >= 2:
                    return torch.full_like(out, float("nan"))
            return out

        with self.assertRaises(NonFiniteTrainingError):
            run_stage2_e2e_kl(
                student_model=student2,
                train_batches=tr_batches[:2],
                val_batches=va_bad,
                teacher_logits_fn=_t_logits,
                config=Stage2Config(lr=5e-2, steps=2, micro_batch_size=2, grad_accum_steps=1, eval_every=1, top_k_logits=8),
                device="cpu",
                leave_parametrized_baked=True,
            )
        self.assertTrue(torch.allclose(student2.model.layers[0].self_attn.q_proj.weight, orig_w, atol=1e-6))

    def test_teacher_logits_cache_hit_miss_and_key_mismatch(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = _build_dense_utq_checkpoint(root / "src_utq")
            base_dir = root / "base"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
            (base_dir / "model.safetensors").write_bytes(b"fake_teacher_weights_v1")
            cache_p = root / "teacher_topk.pt"
            torch.manual_seed(89)
            teacher = _DenseModel(vocab=32, h_dim=128).eval()
            cal_docs = [torch.randint(0, 32, (1, 5)) for _ in range(4)]

            def _loader(*_a, **_kw) -> LoadedPVRuntime:
                m = copy.deepcopy(teacher)
                return LoadedPVRuntime(model=m, layers_mod=m.model.layers, layer_pfx="model.layers", cal_docs=cal_docs, corp_sha="c" * 64)

            cfg = PVTuningConfig(
                stage2=Stage2Config(lr=1e-2, steps=1, micro_batch_size=2, eval_every=1, top_k_logits=8, offload_frozen_layers=False, compressed_resident=False),
                skip_stage1=True, device="cpu", seed=7,
            )
            # 1) Miss -> computes & writes cache atomically
            run_pv_pipeline(
                mode="run", checkpoint=ckpt, base_model=root / "base", corpus=root / "c.jsonl",
                out_dir=root / "out1", config=cfg, cal_docs=4, cal_len=5,
                runtime_loader=_loader, teacher_logits_cache=cache_p, no_tui=True, quiet=True,
            )
            self.assertTrue(cache_p.is_file())
            # 2) Hit -> skips cache_teacher_topk_logits completely
            with mock.patch("utq.pv_tuning.runner.cache_teacher_topk_logits", side_effect=AssertionError("should hit cache")):
                run_pv_pipeline(
                    mode="run", checkpoint=ckpt, base_model=root / "base", corpus=root / "c.jsonl",
                    out_dir=root / "out2", config=cfg, cal_docs=4, cal_len=5,
                    runtime_loader=_loader, teacher_logits_cache=cache_p, no_tui=True, quiet=True,
                )
            # 3) Mismatched key -> rejected without overwrite=True; recomputes & refreshes with overwrite=True
            from utq.pv_tuning.shard_write import PVGuardError

            bad = torch.load(str(cache_p), map_location="cpu", weights_only=True)
            bad["cache_key"] = "0" * 64
            torch.save(bad, str(cache_p))
            with self.assertRaises(PVGuardError):
                run_pv_pipeline(
                    mode="run", checkpoint=ckpt, base_model=root / "base", corpus=root / "c.jsonl",
                    out_dir=root / "out3", config=cfg, cal_docs=4, cal_len=5,
                    runtime_loader=_loader, teacher_logits_cache=cache_p, no_tui=True, quiet=True,
                )
            with mock.patch("utq.pv_tuning.runner.cache_teacher_topk_logits", wraps=__import__("utq.pv_tuning.stage2_e2e_kl", fromlist=["cache_teacher_topk_logits"]).cache_teacher_topk_logits) as spy:
                run_pv_pipeline(
                    mode="run", checkpoint=ckpt, base_model=root / "base", corpus=root / "c.jsonl",
                    out_dir=root / "out3", config=cfg, cal_docs=4, cal_len=5, overwrite=True,
                    runtime_loader=_loader, teacher_logits_cache=cache_p, no_tui=True, quiet=True,
                )
                self.assertEqual(spy.call_count, 1)

    def test_layer_major_cache_teacher_topk_logits_single_load_per_layer(self) -> None:
        from utq.pv_tuning._manifest_io import install_utq_weights_into_student_model

        torch.manual_seed(123)
        ref_teacher = _DenseModel(vocab=32, h_dim=128).eval()
        meta_teacher = copy.deepcopy(ref_teacher).eval()
        saved_states = [copy.deepcopy(layer.state_dict()) for layer in meta_teacher.model.layers]
        for layer in meta_teacher.model.layers:
            for pn, p in list(layer.named_parameters(recurse=True)):
                parts = pn.split(".")
                parent = layer
                for pt in parts[:-1]:
                    parent = getattr(parent, pt)
                parent._parameters[parts[-1]] = torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False)

        mat_counts: dict[int, int] = {}
        evict_counts: dict[int, int] = {}

        class _SpyLazyLoader:
            def materialize_layer(self, lid: int, lmod: Any, *, device: Any = "cpu") -> int:
                mat_counts[lid] = mat_counts.get(lid, 0) + 1
                sd = saved_states[lid]
                for pn, t in sd.items():
                    parts = pn.split(".")
                    parent = lmod
                    for pt in parts[:-1]:
                        parent = getattr(parent, pt)
                    parent._parameters[parts[-1]] = torch.nn.Parameter(t.clone().to(device=device), requires_grad=False)
                return 1

            def evict_layer(self, lid: int, lmod: Any) -> None:
                evict_counts[lid] = evict_counts.get(lid, 0) + 1
                for sub in lmod.modules():
                    for pn, p in list(sub._parameters.items()):
                        if p is not None and p.device.type != "meta":
                            sub._parameters[pn] = torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False)

        orig_layer_ids = [id(layer) for layer in meta_teacher.model.layers]
        for use_dict in (False, True):
            mat_counts.clear()
            evict_counts.clear()
            batches = [
                ({"input_ids": torch.randint(0, 32, (1, 5))} if use_dict else torch.randint(0, 32, (1, 5)))
                for _ in range(6)
            ]
            got = cache_teacher_topk_logits(meta_teacher, batches, top_k=8, device="cpu", lazy_loader=_SpyLazyLoader(), micro_batch_size=2)
            self.assertEqual(mat_counts, {i: 1 for i in range(len(orig_layer_ids))})
            self.assertEqual(evict_counts, {i: 1 for i in range(len(orig_layer_ids))})
            self.assertEqual([id(layer) for layer in meta_teacher.model.layers], orig_layer_ids)
            with torch.no_grad():
                for b, entry in zip(batches, got):
                    inp = b["input_ids"] if isinstance(b, dict) else b
                    ref_lg = ref_teacher(input_ids=inp).float()
                    rv, ri = torch.topk(ref_lg, k=8, dim=-1)
                    self.assertLessEqual(float((entry.top_vals_fp16 - rv.to(torch.float16)).abs().max().item()), 1e-3)
                    self.assertTrue(torch.equal(entry.top_idx_int32, ri.to(torch.int32)))

        with tempfile.TemporaryDirectory() as td:
            ckpt = _build_dense_utq_checkpoint(pathlib.Path(td) / "src_utq")
            student = copy.deepcopy(meta_teacher)
            spy2 = _SpyLazyLoader()
            install_utq_weights_into_student_model(student, ckpt, device="cpu", lazy_loader=spy2)
            self.assertTrue(all(p.device.type == "cpu" for p in student.parameters()))

    def test_cache_guards_weight_map_symlink_and_fallback(self) -> None:
        from unittest import mock

        from utq.pv_tuning._lazy_teacher import _discover_ple_ngram_shards
        from utq.pv_tuning.runner import (
            _estimate_logits_cache_bytes,
            _load_cached_teacher_topk,
            _save_cached_teacher_topk,
            _teacher_logits_cache_key,
            build_pv_plan,
        )
        from utq.pv_tuning.shard_write import PVGuardError, copy_non_layer_checkpoint_files
        from utq.pv_tuning.stage2_runtime import cache_teacher_topk_logits
        from utq.pv_tuning.config import PVTuningConfig

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Logits cache size cap arithmetic
            est = _estimate_logits_cache_bytes([torch.zeros((32, 1024), dtype=torch.long)], 151936)
            self.assertGreater(est, 25 * (1 << 30))

            # Cache key tracks shard content/size and refuses silent mismatch overwrite
            mdir = root / "model"
            mdir.mkdir()
            (mdir / "model.safetensors").write_bytes(b"aaaa")
            k1 = _teacher_logits_cache_key(mdir, "c" * 64, 4, 8, 42, 64, 2)
            (mdir / "model.safetensors").write_bytes(b"bbbbbbbb")
            k2 = _teacher_logits_cache_key(mdir, "c" * 64, 4, 8, 42, 64, 2)
            self.assertNotEqual(k1, k2)
            cp = root / "tcache.pt"
            _save_cached_teacher_topk(cp, k1, [])
            with self.assertRaises(PVGuardError):
                _load_cached_teacher_topk(cp, k2, 0, overwrite=False)
            self.assertIsNone(_load_cached_teacher_topk(cp, k2, 0, overwrite=True))

            # Cache path inside out_dir rejected up front
            out_dir = root / "out_pv"
            with self.assertRaises(PVGuardError):
                build_pv_plan(
                    subcommand="stage2", checkpoint=root / "ckpt", base_model=mdir, corpus=root / "corp.jsonl",
                    out_dir=out_dir, config=PVTuningConfig(), cal_docs=4, cal_len=8,
                    teacher_logits_cache=out_dir / "cache.pt",
                )

            # weight_map path traversal rejected
            bad_m = root / "bad_model"
            bad_m.mkdir()
            (bad_m / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.ngram_embedding.shard_0.weight": "../outside/evil.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                _discover_ple_ngram_shards(bad_m)

            # Symlinked ple-donor-* links real target inode rather than symlink
            src_c, dst_c, real_dir = root / "src_c", root / "dst_c", root / "real_dir"
            src_c.mkdir()
            real_dir.mkdir()
            target_f = real_dir / "ple-donor-00000.safetensors"
            target_f.write_bytes(b"donor-bytes")
            (src_c / "ple-donor-00000.safetensors").symlink_to(target_f)
            (src_c / "utq_stats.json").write_text('{"metric_source": "encoder_measurement"}', encoding="utf-8")
            copy_non_layer_checkpoint_files(src_c, dst_c)
            dst_f = dst_c / "ple-donor-00000.safetensors"
            self.assertTrue(dst_f.is_file() and not dst_f.is_symlink())
            self.assertEqual(dst_f.read_bytes(), b"donor-bytes")
            self.assertFalse((dst_c / "utq_stats.json").exists())

        # Generic RuntimeError in layer-major capture is NOT swallowed
        tiny = _DenseModel(vocab=16, h_dim=128).eval()
        with mock.patch("utq.pv_tuning.stage2_runtime._run_layer_major_topk_cache", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                cache_teacher_topk_logits(tiny, [torch.randint(0, 16, (1, 4))], top_k=4, device="cpu", lazy_loader=object())

    def test_layer_major_interlayer_guard_cache_guards_and_lazy_edges(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from utq.pv_tuning._lazy_teacher import install_fast_grouped_moe_forward, load_bf16_model_lazy
        from utq.pv_tuning.config import PVTuningConfig, Stage2Config
        from utq.pv_tuning.runner import _load_cached_teacher_topk, _save_cached_teacher_topk, _teacher_logits_cache_key, run_pv_pipeline
        from utq.pv_tuning.shard_write import PVGuardError
        from utq.pv_tuning.stage2_runtime import CachedTopKLogits, cache_teacher_topk_logits

        # Interlayer transformation between decoder blocks falls back to exact ordinary forward.
        class _Mul2(nn.Module):
            def forward(self, h: torch.Tensor) -> torch.Tensor:
                return h * 2.0

        class _InterlayerModel(nn.Module):
            def __init__(self, model_type: str | None = None) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_Mul2(), _Mul2()])
                if model_type is not None:
                    self.config = SimpleNamespace(model_type=model_type)

            def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                del use_cache
                return self.layers[1](self.layers[0](x) + torch.tensor([1.0, 0.0], dtype=x.dtype))

        x_in = torch.tensor([[[0.0, 0.25]]], dtype=torch.float32)
        for mt in (None, "custom_interlayer"):
            im = _InterlayerModel(model_type=mt).eval()
            ref_lg = im(x_in)
            got_c = cache_teacher_topk_logits(im, [x_in], top_k=2, device="cpu", lazy_loader=object())
            self.assertEqual(int(got_c[0].top_idx_int32[0, 0, 0].item()), int(ref_lg.argmax(dim=-1).item()))
            self.assertAlmostEqual(float(got_c[0].top_vals_fp16[0, 0, 0].item()), 2.0, places=3)

        # Warm cache enforces logical size cap before load; vocab/batch/commit keys; corrupted tensor rejected.
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "model"
            mdir.mkdir()
            (mdir / "model.safetensors").write_bytes(b"weights-v1")
            (mdir / "vocab.json").write_text('{"a": 1, "b": 2}', encoding="utf-8")
            b1 = [torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long) for _ in range(4)]
            b2 = [torch.tensor([[1, 2, 3, 4, 6]], dtype=torch.long) for _ in range(4)]
            k_v1 = _teacher_logits_cache_key(mdir, "c" * 64, 4, 5, 42, 8, 2, batches=b1)
            self.assertNotEqual(k_v1, _teacher_logits_cache_key(mdir, "c" * 64, 4, 5, 42, 8, 2, batches=b2))
            (mdir / "vocab.json").write_text('{"a": 2, "b": 1}', encoding="utf-8")
            self.assertNotEqual(k_v1, _teacher_logits_cache_key(mdir, "c" * 64, 4, 5, 42, 8, 2, batches=b1))
            r1 = SimpleNamespace(_commit_hash="abc111", name_or_path="org/m", config=None, named_parameters=lambda: ())
            r2 = SimpleNamespace(_commit_hash="def222", name_or_path="org/m", config=None, named_parameters=lambda: ())
            self.assertNotEqual(
                _teacher_logits_cache_key("org/m", "c" * 64, 4, 5, 42, 8, 2, teacher_model=r1),
                _teacher_logits_cache_key("org/m", "c" * 64, 4, 5, 42, 8, 2, teacher_model=r2),
            )
            cfile = root / "warm.pt"
            items = [CachedTopKLogits(torch.zeros((1, 5, 8), dtype=torch.float16), torch.zeros((1, 5, 8), dtype=torch.int32), 16, 8) for _ in range(4)]
            _save_cached_teacher_topk(cfile, k_v1, items)
            with self.assertRaises(PVGuardError):
                _load_cached_teacher_topk(cfile, k_v1, 4, overwrite=False, expected_top_k=4)
            self.assertIsNone(_load_cached_teacher_topk(cfile, k_v1, 4, overwrite=True, expected_top_k=4))
            ckpt = _build_dense_utq_checkpoint(root / "src_utq")
            corp = root / "corp.jsonl"
            corp.write_text('{"text": "cache cap check"}\n', encoding="utf-8")
            rt = LoadedPVRuntime(model=_DenseModel(vocab=16, h_dim=128).eval(), layers_mod=None, layer_pfx="model.layers", cal_docs=b1, corp_sha="c" * 64)
            rt = LoadedPVRuntime(model=rt.model, layers_mod=rt.model.model.layers, layer_pfx="model.layers", cal_docs=b1, corp_sha="c" * 64)
            cfg = PVTuningConfig(stage2=Stage2Config(steps=1, top_k_logits=8, micro_batch_size=1), device="cpu")
            with mock.patch("utq.pv_tuning.runner._MAX_TEACHER_LOGITS_CACHE_BYTES", 959):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    run_pv_pipeline(
                        mode="stage2", checkpoint=ckpt, base_model=mdir, corpus=corp, out_dir=root / "out_cap",
                        config=cfg, cal_docs=4, cal_len=5, teacher_logits_cache=cfile, no_tui=True, quiet=True,
                        runtime_loader=lambda *_a, **_k: rt,
                    )

            # Tied embeddings restore lm_head.weight from materialized embed_tokens without meta error.
            from safetensors.torch import save_file

            tdir = root / "tied_bf16"
            tdir.mkdir()
            (tdir / "config.json").write_text(json.dumps({"model_type": "llama", "tie_word_embeddings": True}), encoding="utf-8")
            save_file({"model.embed_tokens.weight": torch.ones((16, 8), dtype=torch.bfloat16), "model.layers.0.w": torch.ones((8, 8), dtype=torch.bfloat16)}, str(tdir / "model.safetensors"))

            class _TiedSkeleton(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = nn.Module()
                    self.model.embed_tokens = nn.Embedding(16, 8, device="meta", dtype=torch.bfloat16)
                    self.model.layers = nn.ModuleList([nn.Module()])
                    self.model.layers[0].register_parameter("w", nn.Parameter(torch.empty((8, 8), device="meta", dtype=torch.bfloat16)))
                    self.lm_head = nn.Linear(8, 16, bias=False, device="meta", dtype=torch.bfloat16)

                def get_input_embeddings(self):
                    return self.model.embed_tokens

                def get_output_embeddings(self):
                    return self.lm_head

            import types

            fake_tf = types.ModuleType("transformers")
            fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_k: object())  # type: ignore[attr-defined]
            with (
                mock.patch.dict(sys.modules, {"transformers": fake_tf}),
                mock.patch("utq.pv_tuning._lazy_teacher._load_hf_config_with_fallback", return_value=(SimpleNamespace(model_type="llama", architectures=[], tie_word_embeddings=True), False)),
                mock.patch("utq.pv_tuning._lazy_teacher._build_empty_skeleton", return_value=_TiedSkeleton()),
            ):
                _tok, lmodel, _ple = load_bf16_model_lazy(tdir, device="cpu", lazy_layers=True)
            self.assertIs(lmodel.lm_head.weight, lmodel.model.embed_tokens.weight)
            self.assertEqual(lmodel.lm_head.weight.device.type, "cpu")

        # Generic 3D MoE module with incompatible forward signature is NOT patched.
        class _ForeignMoe(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_experts = 2
                self.act_fn = torch.relu
                self.gate_up_proj = nn.Parameter(torch.zeros((2, 8, 4)))
                self.down_proj = nn.Parameter(torch.zeros((2, 4, 4)))

            def forward(self, hidden_states: torch.Tensor, expert_indices: torch.Tensor, expert_weights: torch.Tensor) -> torch.Tensor:
                del expert_indices, expert_weights
                return hidden_states

        fm = _ForeignMoe()
        orig_fwd = fm.forward
        self.assertEqual(install_fast_grouped_moe_forward(fm), 0)
        self.assertIs(fm.forward.__func__, orig_fwd.__func__)

        # Named Qwen3_5MoeExperts with incompatible signature must also be skipped (P2 #1).
        class Qwen3_5MoeExperts(_ForeignMoe):
            pass

        q_bad = Qwen3_5MoeExperts()
        q_orig = q_bad.forward
        self.assertEqual(install_fast_grouped_moe_forward(q_bad), 0)
        self.assertIs(q_bad.forward.__func__, q_orig.__func__)

        # Teacher cache key: nested indexed shard, pytorch_model.bin, and unpinned remote -> None (P1 #5).
        with tempfile.TemporaryDirectory() as td2:
            d2 = pathlib.Path(td2)
            (d2 / "sub").mkdir()
            (d2 / "sub" / "s1.safetensors").write_bytes(b"aaaa")
            (d2 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "sub/s1.safetensors"}}), encoding="utf-8")
            k1 = _teacher_logits_cache_key(d2, "c" * 64, 1, 4, 0, 8, 1)
            (d2 / "sub" / "s1.safetensors").write_bytes(b"bbbb")
            k2 = _teacher_logits_cache_key(d2, "c" * 64, 1, 4, 0, 8, 1)
            self.assertIsNotNone(k1)
            self.assertNotEqual(k1, k2)
            d3 = d2 / "bin_model"
            d3.mkdir()
            (d3 / "pytorch_model.bin").write_bytes(b"1111")
            kb1 = _teacher_logits_cache_key(d3, "c" * 64, 1, 4, 0, 8, 1)
            (d3 / "pytorch_model.bin").write_bytes(b"2222")
            kb2 = _teacher_logits_cache_key(d3, "c" * 64, 1, 4, 0, 8, 1)
            self.assertIsNotNone(kb1)
            self.assertNotEqual(kb1, kb2)
            self.assertIsNone(_teacher_logits_cache_key("org/unpinned-remote", "c" * 64, 1, 4, 0, 8, 1, teacher_model=SimpleNamespace(config=SimpleNamespace(model_type="llama"))))

        # Layer-major capture: auxiliary tensor kwargs, repeated layer call, and inference_mode (P1 #2).
        class _AuxLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(8, 8, bias=False)

            def forward(self, h: torch.Tensor, **kw: Any) -> tuple[torch.Tensor]:
                out = self.lin(h)
                return (out + kw["aux"],) if "aux" in kw else (out,)

        class _AuxOrRepeatModel(nn.Module):
            def __init__(self, mode: str) -> None:
                super().__init__()
                self.mode = mode
                self.model = nn.Module()
                self.model.embed = nn.Embedding(16, 8)
                self.model.layers = nn.ModuleList([_AuxLayer(), _AuxLayer()])
                self.lm_head = nn.Linear(8, 16, bias=False)

            def forward(self, input_ids: torch.Tensor, **_: Any) -> Any:
                h = self.model.embed(input_ids)
                if self.mode == "aux":
                    h0 = self.model.layers[0](h)[0]
                    h1 = self.model.layers[1](h0, aux=h)[0]
                else:
                    h0 = self.model.layers[0](h)[0]
                    h0 = self.model.layers[0](h0)[0]
                    h1 = self.model.layers[1](h0)[0]
                return type("Out", (), {"logits": self.lm_head(h1)})()

        x_ids = torch.randint(0, 16, (1, 4))
        for mname in ("aux", "repeat"):
            am = _AuxOrRepeatModel(mname).eval()
            ref_top = torch.topk(am(x_ids).logits, 4, dim=-1).indices
            got_m = cache_teacher_topk_logits(am, [x_ids], top_k=4, device="cpu", lazy_loader=object())
            self.assertTrue(torch.equal(got_m[0].top_idx_int32, ref_top.to(torch.int32)))

        dm_inf = _DenseModel(vocab=16, h_dim=128).eval()
        x_inf = torch.randint(0, 16, (1, 4))
        with torch.inference_mode():
            got_inf = cache_teacher_topk_logits(dm_inf, [x_inf], top_k=4, device="cpu", lazy_loader=object())
        self.assertEqual(tuple(got_inf[0].top_idx_int32.shape), (1, 4, 4))


if __name__ == "__main__":
    unittest.main()
