# SPDX-License-Identifier: Apache-2.0
"""Regression tests covering UTQ 0.2.0 release-audit findings."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(UTQ_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(UTQ_ROOT / "python"))

from utq._core.encode_tui import EncodeProgressTUI, StageSpec  # noqa: E402
from utq.allocate.vram_budget import compute_vram_budget, finalize_memory_budget  # noqa: E402
from utq.calibrate.data import CalibrationConfig  # noqa: E402
from utq.calibrate.hybrid import TargetRateSpec, quantize_calibrated_lm_heads  # noqa: E402
from utq.cli import main as cli_main  # noqa: E402
from utq.pv_tuning._corpus_io import load_texts_from_path  # noqa: E402
from utq.pv_tuning._teacher_cache import (  # noqa: E402
    _discover_local_weight_shards,
    _fingerprint_weight_file,
)


class TestUtq020AuditRegressions(unittest.TestCase):
    def test_vram_budget_tp_kv_replication_and_unknown_and_boundaries(self) -> None:
        # 1. MQA with 1 KV head on TP=4 replicates KV across all 4 ranks (8 GiB total, not 2 GiB)
        mqa_cfg = {
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 1,
            "head_dim": 128,
        }
        mb_mqa = compute_vram_budget(
            24.0, config=mqa_cfg, max_model_len=131072, tensor_parallel_size=4,
            kv_cache_dtype="bf16", gpu_memory_utilization=0.90, reserve_gib=1.0,
        )
        self.assertEqual(mb_mqa["kv_cache_bytes"], 8 * (1 << 30))
        self.assertAlmostEqual(mb_mqa["safe_weight_budget_bytes"] / (1 << 30), 74.4, places=1)

        # 2. MLA on TP=4 replicates latent cache across all 4 ranks (18 GiB total, not 4.5 GiB)
        mla_cfg = {
            "num_hidden_layers": 32,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
        }
        mb_mla = compute_vram_budget(
            24.0, config=mla_cfg, max_model_len=131072, tensor_parallel_size=4,
            kv_cache_dtype="bf16", gpu_memory_utilization=0.90, reserve_gib=1.0,
        )
        self.assertEqual(mb_mla["kv_cache_bytes"], 18 * (1 << 30))

        # 3. Unknown geometry MUST fail closed instead of budgeting 0 KV
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config=None, max_model_len=131072)
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config={"num_hidden_layers": "32"}, max_model_len=8192)

        # 4. Sliding window boundary: max_window_layers == num_hidden_layers -> all 32 full attention (16 GiB)
        sw_cfg = {
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "use_sliding_window": True,
            "sliding_window": 4096,
            "max_window_layers": 32,
        }
        mb_sw = compute_vram_budget(
            48.0, config=sw_cfg, max_model_len=131072, kv_cache_dtype="bf16", reserve_gib=1.0,
        )
        self.assertEqual(mb_sw["kv_cache_bytes"], 16 * (1 << 30))

        # 5. Nemotron-H hybrid_override_pattern counts ONLY '*' as full attention, NOT '-' or 'E'
        pat = "M-E-M-E-M-E-M-*-" * 3 + "M-E-*"  # 52 chars, 4 '*' full-attn layers
        nem_cfg = {
            "num_hidden_layers": len(pat),
            "hidden_size": 4096,
            "hybrid_override_pattern": pat,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        }
        mb_nem = compute_vram_budget(
            48.0, config=nem_cfg, max_model_len=131072, kv_cache_dtype="fp8", reserve_gib=1.0,
        )
        # 4 full-attn layers * 2 * 8 * 128 * 131072 * 1B = 1.0 GiB (NOT 7+ GiB)
        self.assertLess(mb_nem["kv_cache_bytes"] / (1 << 30), 1.5)

        # 6. Jamba attn_layer_period / attn_layer_offset
        jamba_cfg = {
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "attn_layer_period": 8,
            "attn_layer_offset": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        }
        mb_jamba = compute_vram_budget(
            48.0, config=jamba_cfg, max_model_len=131072, kv_cache_dtype="fp8", reserve_gib=1.0,
        )
        self.assertLess(mb_jamba["kv_cache_bytes"] / (1 << 30), 1.5)

        # 7. Negative allocated_weight_bytes rejected
        with self.assertRaises(ValueError):
            finalize_memory_budget(mb_jamba, -1)

    def test_orphaned_budget_flags_and_tp_zero_rejected(self) -> None:
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", buf_out), mock.patch("sys.stderr", buf_err):
            rc = cli_main(["plan", "./nonexistent", "--target-gib", "16", "--max-model-len", "32768", "--json"])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(buf_out.getvalue())["code"], "ERR_INVALID_ARGS")

        buf_out2, buf_err2 = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", buf_out2), mock.patch("sys.stderr", buf_err2):
            rc2 = cli_main(["plan", "./nonexistent", "--device-memory-gib", "24", "-tp", "0", "--json"])
        self.assertEqual(rc2, 2)

    def test_corpus_io_nested_text_and_docs_and_empty_split_ref(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            p_mix = root / "mixed.json"
            p_mix.write_text(
                json.dumps({"splits": {"xood": [{"text": "visible", "docs": ["also-in-training"]}]}}),
                encoding="utf-8",
            )
            texts = load_texts_from_path(p_mix, strict_records=True)
            self.assertIn("visible", texts)
            self.assertIn("also-in-training", texts)

            p_empty = root / "empty.jsonl"
            p_empty.write_text("", encoding="utf-8")
            p_good = root / "good.jsonl"
            p_good.write_text(json.dumps({"text": "ok doc"}) + "\n", encoding="utf-8")
            p_wrap = root / "wrap.json"
            p_wrap.write_text(
                json.dumps({"splits": {"a": {"path": "good.jsonl"}, "b": {"path": "empty.jsonl"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_texts_from_path(p_wrap, strict_records=True)

    def test_snapshot_jsonl_uses_link_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            blob = root / "blob"
            blob.write_text('{"text":"first"}\n{"text":"second"}\n', encoding="utf-8")
            link = blob.with_name("corpus.jsonl")
            link.symlink_to(blob)
            self.assertEqual(load_texts_from_path(link, strict_records=True), ["first", "second"])
            real_jl = root / "real.jsonl"
            real_jl.write_text('{"text":"third"}\n{"text":"fourth"}\n', encoding="utf-8")
            extless_link = root / "noext_link"
            extless_link.symlink_to(real_jl)
            self.assertEqual(load_texts_from_path(extless_link, strict_records=True), ["third", "fourth"])
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"splits": {"s": {"path": "corpus.jsonl"}}}), encoding="utf-8")
            self.assertEqual(load_texts_from_path(manifest, strict_records=True), ["first", "second"])

    def test_teacher_cache_full_digest_and_malformed_index_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            shard = root / "model.safetensors"
            shard.write_bytes(b"A" * 4096)
            shards1, ok1 = _discover_local_weight_shards(root)
            self.assertTrue(ok1)
            fp1 = _fingerprint_weight_file(shards1[0][1], shards1[0][0])
            # Mutate middle bytes while preserving exact file size and mtime
            st = shard.stat()
            shard.write_bytes(b"A" * 2000 + b"B" * 96 + b"A" * 2000)
            os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
            fp2 = _fingerprint_weight_file(shard, "model.safetensors")
            self.assertNotEqual(fp1, fp2)

            # Malformed index JSON fails closed (ok=False)
            (root / "model.safetensors.index.json").write_text("{bad json", encoding="utf-8")
            _, ok3 = _discover_local_weight_shards(root)
            self.assertFalse(ok3)

    def test_mixed_aux_targets_and_stale_pruning_on_removal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            out_a, out_b = root / "a", root / "b"
            out_a.mkdir()
            out_b.mkdir()
            # Pre-seed stale aux shard when all aux flags are removed
            stale = out_a / "model-utq-embed.safetensors"
            stale.write_bytes(b"stale")
            cfg = CalibrationConfig(
                model_dir=root, cal_path=None, out_dirs={"2.0": out_a, "3.0:lm_head=5.0": out_b},
                embed_rate=None, lm_head_rate=None, finalize=True,
            )
            quantize_calibrated_lm_heads(
                cfg=cfg,
                target_rate_specs={
                    "2.0": TargetRateSpec("2.0"),
                    "3.0:lm_head=5.0": TargetRateSpec("3.0"),
                },
                lm_head_acc=None, primary_gid=0, so_path=None, model_fp="fp", enc_tag="tag",
            )
            self.assertFalse(stale.exists())

            # Mixed target: embed-only target MUST NOT receive lm_head_hessian
            cfg_mix = CalibrationConfig(
                model_dir=root, cal_path=None, out_dirs={"2.0": out_a, "3.0:lm_head=5.0": out_b},
                embed_rate="4.0", lm_head_hessian=root / "h.pt", finalize=True,
            )
            seen: list[dict[str, object]] = []
            with mock.patch(
                "utq.embed_head.quantize_embed_and_lm_head",
                side_effect=lambda **kw: seen.append(kw) or {"ok": True},
            ):
                quantize_calibrated_lm_heads(
                    cfg=cfg_mix,
                    target_rate_specs={
                        "2.0": TargetRateSpec("2.0", embed_rx2=8, embed_cid=2),
                        "3.0:lm_head=5.0": TargetRateSpec(
                            "3.0", embed_rx2=8, embed_cid=2, lm_head_rx2=10, lm_head_cid=2
                        ),
                    },
                    lm_head_acc=None, primary_gid=0, so_path=None, model_fp="fp", enc_tag="tag",
                )
            self.assertEqual(len(seen), 2)
            self.assertIsNone(seen[0]["lm_head_hessian"])
            self.assertEqual(seen[1]["lm_head_hessian"], root / "h.pt")

    def test_progress_jsonl_nan_sanitization_and_run_done(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "prog.jsonl"
            with EncodeProgressTUI(
                title="demo", stages=[StageSpec("s1", "Stage 1", total=1)],
                no_tui=True, quiet=True, progress_jsonl=p,
            ) as tui:
                tui.start_stage("s1", total=1)
                tui.layer_done(0, snr_db=float("nan"), h_err_pct=float("inf"), timings={"viterbi": float("nan")})
                tui.finish_stage("s1", ok=True)
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0]["event"], "run_start")
            self.assertEqual(rows[-1]["event"], "run_done")
            self.assertTrue(rows[-1]["ok"])
            ld = next(r for r in rows if r["event"] == "layer_done")
            self.assertIsNone(ld["snr_db"])
            self.assertIsNone(ld["h_err_pct"])
            self.assertIsNone(ld["timings"]["viterbi"])

    def test_subprocess_closed_pipe_exits_zero(self) -> None:
        env = dict(os.environ, PYTHONPATH=str(UTQ_ROOT / "python"))
        for args in (["codebooks"], ["--agent-guide"], ["completion", "zsh"]):
            with subprocess.Popen(
                [sys.executable, "-m", "utq", *args],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            ) as proc:
                assert proc.stdout is not None and proc.stderr is not None
                proc.stdout.close()
                err = proc.stderr.read().decode("utf-8", errors="replace")
                rc = proc.wait(timeout=15)
            self.assertEqual(rc, 0, f"{args} exited {rc} with stderr={err!r}")
            self.assertNotIn("BrokenPipeError", err)

    def test_layer_major_aux_hidden_state_dependency_falls_back(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch unavailable")

        from utq.pv_tuning.stage2_runtime import cache_teacher_topk_logits

        class _Layer(nn.Module):
            def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
                out = hidden_states * 1.1
                if attention_mask is not None:
                    out = out + attention_mask
                return out

        class _DepModel(nn.Module):
            def __init__(self, dynamic: bool) -> None:
                super().__init__()
                self.dynamic = dynamic
                self.embed = nn.Embedding(16, 8)
                self.layers = nn.ModuleList([_Layer(), _Layer()])
                self.lm_head = nn.Linear(8, 16, bias=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed(input_ids)
                static_mask = torch.zeros(h.shape[0], h.shape[1], 1, dtype=h.dtype, device=h.device)
                h0 = self.layers[0](h, attention_mask=static_mask)
                mask1 = (h0.mean(dim=-1, keepdim=True) * 2.0) if self.dynamic else static_mask
                h1 = self.layers[1](h0, attention_mask=mask1)
                return self.lm_head(h1)

        class _DummyLoader:
            def materialize_layer(self, _lid: int, _lmod: object) -> None:
                pass

            def evict_layer(self, _lid: int, _lmod: object) -> None:
                pass

        torch.manual_seed(0)
        batch = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

        # 1. Dynamic hidden-dependent mask MUST trigger aux-invariance fallback and match exact top-1
        m_dep = _DepModel(dynamic=True).eval()
        with torch.no_grad():
            ref_dep = m_dep(batch).argmax(dim=-1)
        err_dep = io.StringIO()
        with mock.patch("sys.stderr", err_dep):
            cached_dep = cache_teacher_topk_logits(m_dep, [batch], top_k=4, device="cpu", lazy_loader=_DummyLoader())
        self.assertIn("Hidden-state-dependent auxiliary argument", err_dep.getvalue())
        self.assertTrue(torch.equal(cached_dep[0].top_idx_int32[..., 0].long(), ref_dep))

        # 2. Positive control: static input-independent mask stays on fast layer-major path with no fallback
        m_ok = _DepModel(dynamic=False).eval()
        with torch.no_grad():
            ref_ok = m_ok(batch).argmax(dim=-1)
        err_ok = io.StringIO()
        with mock.patch("sys.stderr", err_ok):
            cached_ok = cache_teacher_topk_logits(m_ok, [batch], top_k=4, device="cpu", lazy_loader=_DummyLoader())
        self.assertNotIn("layer-major fallback", err_ok.getvalue())
        self.assertTrue(torch.equal(cached_ok[0].top_idx_int32[..., 0].long(), ref_ok))

    def test_layer_major_threshold_mask_and_nan_sanitized_skip_fall_back(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch unavailable")

        from utq.pv_tuning.stage2_runtime import cache_teacher_topk_logits

        class _Layer(nn.Module):
            def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
                out = hidden_states * 1.1 + 0.5
                return out + attention_mask if attention_mask is not None else out

        class _ThreshModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(16, 8)
                self.layers = nn.ModuleList([_Layer(), _Layer()])
                self.lm_head = nn.Linear(8, 16, bias=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed(input_ids)
                h0 = self.layers[0](h)
                # Fires only within a narrow finite band matching real layer-0 output mean
                m = h0.mean()
                flag = ((m > 0.1) & (m < 0.9)).to(h0.dtype)
                mask = torch.full_like(h0, 5.0) * flag
                h1 = self.layers[1](h0, attention_mask=mask)
                return self.lm_head(h1)

        class _NanSkipModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(16, 8)
                self.layers = nn.ModuleList([_Layer(), _Layer()])
                self.lm_head = nn.Linear(8, 16, bias=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed(input_ids)
                h0 = self.layers[0](h)
                h1 = self.layers[1](h0)
                return self.lm_head(h1 + torch.nan_to_num(h0, nan=0.0) * 0.5)

        class _DummyLoader:
            def materialize_layer(self, _lid: int, _lmod: object) -> None:
                pass

            def evict_layer(self, _lid: int, _lmod: object) -> None:
                pass

        torch.manual_seed(3)
        batch = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        for cls in (_ThreshModel, _NanSkipModel):
            m = cls().eval()
            with torch.no_grad():
                ref = m(batch).argmax(dim=-1)
            err = io.StringIO()
            with mock.patch("sys.stderr", err):
                cached = cache_teacher_topk_logits(m, [batch], top_k=4, device="cpu", lazy_loader=_DummyLoader())
            self.assertIn("layer-major fallback", err.getvalue(), msg=cls.__name__)
            self.assertTrue(torch.equal(cached[0].top_idx_int32[..., 0].long(), ref), msg=cls.__name__)

    def test_vram_budget_and_planner_edge_regressions(self) -> None:
        from utq.allocate.mix_planner import plan_source_mix
        from utq.index._joint_donors import AuxDonorSpec, DenseDonorSpec, assemble_joint_recipe

        # 1. Query-head TP divisibility (GQA & MLA)
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config={"num_hidden_layers": 8, "hidden_size": 3840, "num_attention_heads": 30,
                                              "num_key_value_heads": 4, "head_dim": 128}, tensor_parallel_size=4)
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config={"num_hidden_layers": 8, "hidden_size": 1024, "num_attention_heads": 30,
                                              "kv_lora_rank": 512, "qk_rope_head_dim": 64}, tensor_parallel_size=4)
        # 2. Missing head_dim/hidden_size and MLA qk_rope_head_dim fail closed
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config={"num_hidden_layers": 8, "num_attention_heads": 8})
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config={"num_hidden_layers": 8, "hidden_size": 1024, "kv_lora_rank": 512})
        # 3. Short/malformed hybrid_override_pattern & non-int max_window_layers fail closed
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config={"num_hidden_layers": 8, "hidden_size": 1024, "num_attention_heads": 8,
                                              "head_dim": 128, "hybrid_override_pattern": "*M"})
        with self.assertRaises(ValueError):
            compute_vram_budget(24.0, config={"num_hidden_layers": 8, "hidden_size": 1024, "num_attention_heads": 8,
                                              "head_dim": 128, "sliding_window": 512, "use_sliding_window": True,
                                              "max_window_layers": "bad"})
        # 4. Grammar: singular orphan uses "requires"
        with self.assertRaisesRegex(ValueError, "requires --device-memory-gib"):
            import types

            from utq.allocate.vram_budget import validate_vram_budget_cli_flags
            ns = types.SimpleNamespace(device_memory_gib=None, max_model_len=4096, tensor_parallel_size=None,
                                       kv_cache_dtype=None, gpu_memory_utilization=None, reserve_gib=None)
            validate_vram_budget_cli_flags(ns)
        # 5. Greedy mix_planner accounts for exact resident_bytes (1 GiB base component)
        fp = "a" * 64
        gib = 1 << 30
        idx_doc = {
            "schema_version": "utq.index.v1",
            "base_model": "org/test-moe",
            "compat_fingerprint": fp,
            "base_components": {
                "base_non_routed": {
                    "default_variant": "v1",
                    "variants": {"v1": {"resident_gib": 1.0, "resident_bytes": gib}},
                }
            },
            "sources": [{
                "key": "r4_cb0", "source_kind": "hf", "repo_id": "org/s4", "author": "org", "revision": "0" * 40,
                "bpw_x2": 4, "codebook_id": 0,
                "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 278528}},
            }],
            "source_stats": {
                "r4_cb0": {
                    "0": {"shard": "model-utq-L000.safetensors", "shard_bytes": 278528, "projections": {
                        r: {"prefix": f"l0.{r}", "num_experts": 2, "shape": [2, 32, 32], "bpw_x2": 4,
                            "codebook_id": 0, "trellis_bytes_per_expert": 1024, "h_err_f16_b64": "AABAAQ=="}
                        for r in ("gate_proj", "up_proj", "down_proj")
                    }}
                }
            },
        }
        rec = plan_source_mix(idx_doc, target_gib=20.0, granularity="layer", kv_gib=16.0, fixed_overhead_gib=1.0)
        self.assertGreaterEqual(rec["estimated_total_bytes"], gib)
        self.assertAlmostEqual(rec["estimated_resident_gib"], 18.0, places=2)
        # 6. Joint recipe with embed-only donor stays routed_shards_only
        jrec = assemble_joint_recipe(
            index_doc=idx_doc | {"base_components": {}}, authors={"org"}, common_layers=["0"],
            sources=idx_doc["sources"], source_keys=["r4_cb0"], bpw_x2s=[4], cb_ids=[0],
            roles_by_layer={"0": ("gate_proj", "up_proj", "down_proj")}, e_by_layer={"0": 2},
            step_bytes_lr={"0": (256, 256, 256)}, param_per_er={"0": (1024.0, 1024.0, 1024.0)},
            layer_unit_mults=[[2, 2, 1, 1]], layer_unit_losses=[[[0.1], [0.1], [0.1], [0.1]]],
            resolved_dense=[DenseDonorSpec("d", 4, 0, {"0": 0}, None, {})], has_explicit_dense=False,
            best_base_rx2=4, chosen_jm=[(0, 0)], best_meta=[[[(0, (0,), None, 0)]]],
            chosen_e=AuxDonorSpec("e4", 4, 0, 1024, 0.01, "/tmp/e", "0" * 64), chosen_h=None,
            selected_components={}, comp_bytes=0, fixed_non_routed_bytes=0, kv_gib=0.0, fixed_overhead_gib=0.0,
            req_target_bytes=gib, req_target_gib=1.0, tie_mode="gu", max_k=2, max_rates=None, rare_prior=0.0,
            imputed_curves=0, marginals=[1.0, 1.0, 1.0], metric_source="hessian_weighted_error",
            domain_blend={"general": 1.0}, include_ragged_u8_overhead=False, allow_local=True, cand_done=1,
        )
        self.assertEqual(jrec["budget_scope"], "routed_shards_only")

    def test_pv_gate_corpus_cache_cli_card_stats_regressions(self) -> None:
        from utq._core.term import open_safe_progress_handle, sanitize_json_value
        from utq.card.render import _validate_collection_url, _validate_x_handle
        from utq.index.stats import compute_source_stats
        from utq.pv_tuning.config import PVGateConfig
        from utq.pv_tuning.gate import evaluate_pv_gate

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Three distinct wrapper hashes sharing one resolved_panel_sha256 -> REJECT
            shared_res = "f" * 64
            c_sha = "e" * 64
            w_shas = {"xood": "1" * 64, "fast_core": "2" * 64, "wt2": "3" * 64}
            c_man = {
                "zero_overlap": True, "corpus_sha256": c_sha,
                "post_write_audit": {"passed": True, "violations_count": 0},
                "eval_splits": {
                    k: {"doc_count": 10, "sha256": ws, "resolved_panel_sha256": shared_res}
                    for k, ws in w_shas.items()
                },
            }
            cand_man = {
                "schema_version": "utq.pv_tuning.v1", "mode": "run", "corpus_sha256": c_sha,
                "pv_engine_source_hash": "a" * 16, "emitted_layer_shas": {"0": "b" * 64},
            }
            b_ev = {k: {"panel_sha256": ws, "summary": {"mean_kl": 0.2}} for k, ws in w_shas.items()}
            c_ev = {k: {"panel_sha256": ws, "summary": {"mean_kl": 0.1}} for k, ws in w_shas.items()}
            rep = evaluate_pv_gate(
                corpus_manifest=c_man, candidate_manifest=cand_man,
                baseline_evals=b_ev, candidate_evals=c_ev, config=PVGateConfig(),
            )
            self.assertEqual(rep.decision, "REJECT")
            # 2. Mixed JSONL extracts nested docs; benign data/source_path metadata allowed
            jl = root / "mixed.jsonl"
            jl.write_text(json.dumps({"text": "visible", "docs": ["hidden-overlap"]}) + "\n", encoding="utf-8")
            self.assertEqual(load_texts_from_path(jl, strict_records=True), ["visible", "hidden-overlap"])
            benign = root / "benign.json"
            benign.write_text(json.dumps([{"text": "ok", "data": {"id": 1}, "source_path": "label"}]), encoding="utf-8")
            self.assertEqual(load_texts_from_path(benign, strict_records=True), ["ok"])
            # 3. Null/blank weight_map entry fails closed in teacher cache discovery
            bad_m = root / "bad_model"
            bad_m.mkdir()
            (bad_m / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "s0.safetensors", "b": None}}), encoding="utf-8"
            )
            self.assertEqual(_discover_local_weight_shards(bad_m), ([], False))
            # 4. Card URL traversal and double-@ handle rejected
            with self.assertRaises(ValueError):
                _validate_collection_url("https://huggingface.co/collections/../models")
            with self.assertRaises(ValueError):
                _validate_x_handle("@@test")
            # 5. Tuple NaN sanitization and FIFO non-blocking reject
            self.assertEqual(sanitize_json_value((1.0, float("nan"))), [1.0, None])
            if hasattr(os, "mkfifo"):
                fifo = root / "pipe.jsonl"
                os.mkfifo(str(fifo))
                with self.assertRaises(ValueError):
                    open_safe_progress_handle(fifo)
            # 6. CLI: plan --targets w/ -tp 0 rejected; search validates early without Hub; tune run collision
            self.assertEqual(cli_main(["plan", str(root), "--targets", "16,24", "-tp", "0"]), 2)
            with mock.patch("utq.cli.cmd_index_ops.search_utq_models", side_effect=AssertionError("Hub hit")):
                self.assertEqual(cli_main(["search", "--max-model-len", "1024", "--json"]), 2)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "utq_config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                cli_main(["tune", "run", str(ckpt), "--base-model", str(root), "--corpus", str(jl),
                          "-o", str(root / "out"), "--progress-jsonl", str(ckpt / "utq_config.json")]), 2
            )
            # 7. Backend BrokenPipeError in method named write with stdout -> /dev/null exits 1
            dn = open(os.devnull, "w", encoding="utf-8")
            try:
                def _boom(_args: object) -> int:
                    def write() -> None:
                        raise BrokenPipeError("backend pipe")
                    write()
                    return 0
                with mock.patch("sys.stdout", dn), mock.patch("utq.cli._emit_cli_error"), \
                        mock.patch("utq.cli.build_parser") as bp:
                    ns = mock.MagicMock(cmd="codebooks", json=False, debug=False, quiet=False, color="auto", func=_boom)
                    bp.return_value.parse_args.return_value = ns
                    self.assertEqual(cli_main(["codebooks"]), 1)
            finally:
                dn.close()
            # 8. Closed stdout: JSON error exits 2 cleanly; non-zero rc preserved
            env = dict(os.environ, PYTHONPATH=str(UTQ_ROOT / "python"))
            with subprocess.Popen(
                [sys.executable, "-m", "utq", "search", "--max-model-len", "5", "--json"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            ) as proc:
                assert proc.stdout is not None and proc.stderr is not None
                proc.stdout.close()
                err_txt = proc.stderr.read().decode("utf-8", errors="replace")
                rc = proc.wait(timeout=15)
            self.assertEqual(rc, 2, f"stderr={err_txt!r}")
            self.assertNotIn("BrokenPipeError", err_txt)
            # 9. stats.py records 'cpu' when MPS falls back to CPU
            sdir, rdir = root / "s", root / "r"
            sdir.mkdir()
            rdir.mkdir()
            with mock.patch("utq.index._helpers._list_utq_candidate_shards", return_value=[sdir / "m.safetensors"]), \
                    mock.patch("utq.index.stats.verify_utq_safetensors"), \
                    mock.patch("utq.index.stats.read_safetensors_header", return_value=(
                        {"__metadata__": {"codebook_id": "0"},
                         "l0.gate_proj.trellis": {"shape": [1, 1, 1, 16]}}, 0, 100
                    )), \
                    mock.patch("utq.index.stats.shard_compat_fingerprint", return_value="a" * 64), \
                    mock.patch("utq.index.stats._resolve_stats_device", return_value="mps"), \
                    mock.patch("utq.index.stats._compute_diff_metrics_torch",
                               side_effect=lambda *a, **kw: (kw["device_used_out"].append("cpu"),
                                                             ([0.1], [20.0], [1.0]))[1]):
                (sdir / "m.safetensors").write_bytes(b"x")
                (rdir / "m.safetensors").write_bytes(b"x")
                sdoc = compute_source_stats(sdir, high_ref_dir=rdir, device="mps", out_path=root / "st.json")
            self.assertEqual(sdoc["device"], "cpu")
            # 10. Non-zero exit code preserved when stdout pipe closes before flush
            with mock.patch("utq.cli.build_parser") as bp, \
                    mock.patch("sys.stdout.flush", side_effect=BrokenPipeError("pipe")), \
                    mock.patch("utq.cli._silence_broken_stdout"):
                bp.return_value.parse_args.return_value = mock.MagicMock(
                    cmd="codebooks", json=False, debug=False, quiet=False, color="auto", func=lambda _a: 3
                )
                self.assertEqual(cli_main(["codebooks"]), 3)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
    def test_layer_major_wave_verify_later_chunk_and_budget_fallback(self) -> None:
        import types

        import torch
        import torch.nn as nn

        from utq.pv_tuning.stage2_runtime import cache_teacher_topk_logits

        # Layer-major wave verification catches later-chunk threshold mask & over-budget single chunk
        class _LateMaskModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(model_type="deepseek_v2")
                self.embed = nn.Embedding(32, 16)
                with torch.no_grad():
                    self.embed.weight[:20].fill_(0.1)
                    self.embed.weight[20:].fill_(10.0)
                self.layers = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(8)])
                with torch.no_grad():
                    for lyr in self.layers:
                        lyr.weight.copy_(torch.eye(16))
                self.lm_head = nn.Linear(16, 32, bias=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed(input_ids)
                saved = None
                for i, lyr in enumerate(self.layers):
                    h = lyr(h)
                    if i == 2:
                        saved = h
                assert saved is not None
                if (saved > 5.0).any():
                    h = h + saved * 3.0
                return self.lm_head(h)

        class _NoopLoader:
            def materialize_layer(self, _lid: int, _lmod: object) -> None:
                pass

            def evict_layer(self, _lid: int, _lmod: object) -> None:
                pass

        torch.manual_seed(7)
        lm = _LateMaskModel().eval()
        batches = [
            torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            torch.tensor([[5, 6, 7, 8]], dtype=torch.long),
            torch.tensor([[20, 21, 22, 23]], dtype=torch.long),
        ]
        with torch.no_grad():
            refs = [lm(b).argmax(dim=-1) for b in batches]
        for budget in (1 * 4 * 16 * 4 * 7, 1):
            err = io.StringIO()
            with mock.patch("utq.pv_tuning.stage2_runtime._layer_major_verify_budget_bytes", return_value=budget), \
                    mock.patch("sys.stderr", err):
                got = cache_teacher_topk_logits(lm, batches, top_k=4, device="cpu", lazy_loader=_NoopLoader())
            self.assertIn("layer-major fallback", err.getvalue(), msg=f"budget={budget}")
            for bi, ref in enumerate(refs):
                self.assertTrue(torch.equal(got[bi].top_idx_int32[..., 0].long(), ref), msg=f"b={bi},bud={budget}")

    def test_greedy_exact_cap_sigterm_none_and_collection_url_guards(self) -> None:
        import signal

        from utq.allocate.mix_planner import plan_source_mix
        from utq.card.render import _validate_collection_url
        from utq.cli import _scoped_sigterm_cursor_restore

        # Greedy planner enforces exact resident_bytes cap & includes reserves in estimated_total_bytes
        gib = 1 << 30
        base_doc = {
            "schema_version": "utq.index.v1",
            "base_model": "org/test-moe",
            "compat_fingerprint": "a" * 64,
            "base_components": {
                "base_non_routed": {
                    "default_variant": "v1",
                    "variants": {"v1": {"resident_gib": 1.0, "resident_bytes": gib + 32768}},
                }
            },
            "sources": [{
                "key": "r4_cb0", "source_kind": "hf", "repo_id": "org/s4", "author": "org", "revision": "0" * 40,
                "bpw_x2": 4, "codebook_id": 0,
                "shards": {"0": {"filename": "model-utq-L000.safetensors", "size_bytes": 278528}},
            }],
            "source_stats": {
                "r4_cb0": {
                    "0": {"shard": "model-utq-L000.safetensors", "shard_bytes": 278528, "projections": {
                        r: {"prefix": f"l0.{r}", "num_experts": 2, "shape": [2, 32, 32], "bpw_x2": 4,
                            "codebook_id": 0, "trellis_bytes_per_expert": 1024, "h_err_f16_b64": "AABAAQ=="}
                        for r in ("gate_proj", "up_proj", "down_proj")
                    }}
                }
            },
        }
        with self.assertRaises(ValueError):
            plan_source_mix(base_doc, target_gib=1074020352 / float(gib), granularity="layer")
        base_doc["base_components"]["base_non_routed"]["variants"]["v1"]["resident_bytes"] = gib
        rec = plan_source_mix(base_doc, target_gib=20.0, granularity="layer", kv_gib=16.0, fixed_overhead_gib=1.0)
        self.assertEqual(rec["estimated_total_bytes"], 278528 + 18 * gib)

        # 3. _scoped_sigterm_cursor_restore handles prev is None without TypeError
        sig_calls: list[object] = []
        with mock.patch("utq.cli.signal.getsignal", return_value=None), \
                mock.patch("utq.cli.signal.signal", side_effect=lambda _s, h: sig_calls.append(h)):
            with _scoped_sigterm_cursor_restore():
                pass
        self.assertEqual(sig_calls[-1], signal.SIG_DFL)

        # 4. Collection URL rejects trailing empty '?' or '#'
        for bad_url in (
            "https://huggingface.co/collections/owner/slug?",
            "https://huggingface.co/collections/owner/slug#",
        ):
            with self.assertRaises(ValueError):
                _validate_collection_url(bad_url)

        # 5. Progress collision check runs before creating --output directory
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "utq_config.json").write_text("{}", encoding="utf-8")
            corpus = root / "c.jsonl"
            corpus.write_text('{"text":"hi"}\n', encoding="utf-8")
            missing_out = root / "never_created"
            rc = cli_main([
                "tune", "run", str(ckpt), "--base-model", str(root), "--corpus", str(corpus),
                "-o", str(missing_out), "--progress-jsonl", str(missing_out / "p.jsonl"),
            ])
            self.assertEqual(rc, 2)
            self.assertFalse(missing_out.exists())


if __name__ == "__main__":
    unittest.main()
