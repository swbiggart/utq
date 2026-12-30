# SPDX-License-Identifier: Apache-2.0
"""Unit tests for multi-domain chat calibration, lm_head softmax Fisher, antithetic MLP, and allocator upgrades."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import cli  # noqa: E402
from utq.allocate import (  # noqa: E402
    EMPIRICAL_DISTORTION_CURVE,
    load_sensitivity,
    plan_allocation_from_headers,
    resolve_distortion_curve,
)
from utq.calibrate.data import (  # noqa: E402
    CalibrationConfig,
    _extract_jsonl_text,
    build_calibration_provenance,
    load_mixed_calibration_tokens,
)
from utq.embed_head.plan import (  # noqa: E402
    resolve_lm_head_fisher_path,
    validate_embed_head_plan,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _MockTokenizer:
    chat_template = "dummy"

    def apply_chat_template(
        self, msgs: list[dict[str, Any]], *, tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        assert not tokenize and not add_generation_prompt
        return " ".join(f"<|{m['role']}|> {m['content']} <|end|>" for m in msgs)

    def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [(sum(ord(c) for c in tok) % 97) + 1 for tok in txt.split()]


def _make_dense_headers(
    n_layers: int = 8,
    d: int = 5120,
    inter: int = 17408,
    vocab: int = 248320,
) -> dict[str, tuple[str, list[int], int]]:
    hdrs: dict[str, tuple[str, list[int], int]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, d], vocab * d * 2),
        "lm_head.weight": ("BF16", [vocab, d], vocab * d * 2),
        "model.norm.weight": ("BF16", [d], d * 2),
    }
    for lid in range(n_layers):
        p = f"model.layers.{lid}"
        for sub, sh in (
            ("self_attn.q_proj", [d, d]),
            ("self_attn.k_proj", [d // 4, d]),
            ("self_attn.v_proj", [d // 4, d]),
            ("self_attn.o_proj", [d, d]),
            ("mlp.gate_proj", [inter, d]),
            ("mlp.up_proj", [inter, d]),
            ("mlp.down_proj", [d, inter]),
        ):
            hdrs[f"{p}.{sub}.weight"] = ("BF16", sh, sh[0] * sh[1] * 2)
    return hdrs


class TestCalibrateAllocExtStdlib(unittest.TestCase):
    def test_chat_template_extraction_and_fallback(self) -> None:
        tok = _MockTokenizer()
        msg_obj = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
        self.assertEqual(_extract_jsonl_text(msg_obj, tok, "off"), "")
        rendered = _extract_jsonl_text(msg_obj, tok, "auto")
        self.assertIn("<|user|> hi <|end|>", rendered)
        self.assertIn("<|assistant|> hello <|end|>", rendered)

        plain_tok = types.SimpleNamespace(encode=tok.encode)
        fallback = _extract_jsonl_text(msg_obj, plain_tok, "auto")
        self.assertIn("user: hi", fallback)
        self.assertIn("assistant: hello", fallback)

    def test_calibration_provenance_backcompat_and_mix_separation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_calext_prov_") as td:
            root = pathlib.Path(td)
            p1 = root / "gen.jsonl"
            p2 = root / "chat.jsonl"
            p1.write_text('{"text":"a"}\n', encoding="utf-8")
            p2.write_text('{"messages":[{"role":"user","content":"b"}]}\n', encoding="utf-8")

            cfg_single = CalibrationConfig(model_dir=root, cal_path=p1, cal_docs=4, cal_len=128)
            n1, s1, h1, m1 = build_calibration_provenance(cfg_single, 4)
            self.assertEqual(n1, "gen.jsonl")
            self.assertEqual(m1, [])
            self.assertEqual(h1, f"wave:{s1}:4x128:shuf=42")
            self.assertFalse(cfg_single.capture_lm_head_fisher)

            cfg_tpl = CalibrationConfig(model_dir=root, cal_path=p1, cal_docs=4, cal_len=128, chat_template="auto")
            _, _, h_tpl, _ = build_calibration_provenance(cfg_tpl, 4)
            self.assertNotEqual(h_tpl, h1)
            self.assertTrue(h_tpl.endswith(":tpl=auto"))

            cfg_mix = CalibrationConfig(
                model_dir=root, cal_path=p1, mix_cal_paths=[p2], cal_docs=4, cal_len=128, chat_template="auto"
            )
            nm, sm, hm, mm = build_calibration_provenance(cfg_mix, 4)
            self.assertEqual(nm, "gen.jsonl+chat.jsonl")
            self.assertEqual(len(mm), 2)
            self.assertNotEqual(sm, s1)
            self.assertNotEqual(hm, h1)

    def test_empirical_rate_curve_strict_convexity_and_custom_validation(self) -> None:
        from utq.index._joint_donors import EMPIRICAL_CURVE_1_6

        curve = resolve_distortion_curve("empirical")
        self.assertEqual(curve, EMPIRICAL_CURVE_1_6)
        self.assertEqual([curve[r] for r in range(13, 17)], [0.0052, 0.0035, 0.00335, 0.00334])
        self.assertEqual(curve, EMPIRICAL_DISTORTION_CURVE)
        gains = [curve[r] - curve[r + 1] for r in range(2, 16)]
        self.assertTrue(all(g > 0.0 for g in gains))
        self.assertTrue(all(a > b for a, b in zip(gains, gains[1:])), f"Not strictly convex: {gains}")
        with self.assertRaises(ValueError):
            resolve_distortion_curve("bogus")
        # Incomplete custom curve must be rejected.
        with self.assertRaises(ValueError):
            resolve_distortion_curve("power", custom_curve={3: 4.0, 4: 2.0, 5: 1.0})
        # Non-convex custom curve must be rejected.
        non_convex = dict(EMPIRICAL_DISTORTION_CURVE)
        non_convex[4] = 4.4  # step 3->4 (0.2) < step 4->5 (3.4)
        with self.assertRaises(ValueError):
            resolve_distortion_curve("power", custom_curve=non_convex)

    def test_multi_domain_sensitivity_combine_max_mean_and_shared_key_norm(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_calext_sens_") as td:
            root = pathlib.Path(td)
            s_a = root / "track_a.json"
            s_b = root / "chat_b.json"
            # Domain A has 10x smaller raw scale than Domain B; normalization prevents B from drowning A.
            s_a.write_text(json.dumps({"layers": {"0": 0.03, "1": 0.01}}), encoding="utf-8")
            s_b.write_text(json.dumps({"layers": {"0": 0.10, "1": 0.30}}), encoding="utf-8")

            src_max, _, l_max, _ = load_sensitivity(f"{s_a},{s_b}", combine="max")
            self.assertIn("multi(max):", src_max)
            self.assertAlmostEqual(l_max[0], 1.5, places=6)
            self.assertAlmostEqual(l_max[1], 1.5, places=6)

            src_mean, _, l_mean, _ = load_sensitivity(f"{s_a},{s_b}", combine="mean")
            self.assertIn("multi(mean):", src_mean)
            self.assertAlmostEqual(l_mean[0], 1.0, places=6)
            self.assertAlmostEqual(l_mean[1], 1.0, places=6)

            # Heterogeneous extra key in domain B should not distort shared-key normalization.
            s_c = root / "extra_c.json"
            s_c.write_text(json.dumps({"layers": {"0": 0.10, "1": 0.30, "2": 100.0}}), encoding="utf-8")
            _, _, l_het, _ = load_sensitivity(f"{s_a},{s_c}", combine="mean")
            self.assertAlmostEqual(l_het[0], 1.0, places=6)
            self.assertAlmostEqual(l_het[1], 1.0, places=6)
            self.assertAlmostEqual(l_het[2], 500.0, places=5)

    def test_plan_aux_rate_reinvestment_and_empirical_curve(self) -> None:
        hdrs = _make_dense_headers(n_layers=8, d=5120, inter=17408, vocab=248320)
        sens = {"layers": {str(i): (2.5 if i in (0, 7) else 1.0) for i in range(8)}}

        p_5b = plan_allocation_from_headers(
            hdrs, "demo-27b", target_gib=3.1, min_bpw=2.0, max_bpw=6.0,
            sensitivity=sens, embed_bpw=4.0, lm_head_bpw=5.0, distortion_curve="empirical",
        )
        p_3b = plan_allocation_from_headers(
            hdrs, "demo-27b", target_gib=3.1, min_bpw=2.0, max_bpw=6.0,
            sensitivity=sens, embed_bpw=4.0, lm_head_bpw=3.0, distortion_curve="empirical",
        )
        self.assertEqual(p_3b["distortion_curve"], "empirical")
        saved_lm = p_3b["aux_quant_adjustments"]["lm_head"]["saved_bytes"]
        saved_5b = p_5b["aux_quant_adjustments"]["lm_head"]["saved_bytes"]
        freed_delta = saved_lm - saved_5b
        self.assertGreater(freed_delta, 300 * 1024 * 1024)
        self.assertGreater(p_3b["avg_quant_bpw"], p_5b["avg_quant_bpw"])

        with self.assertRaises(ValueError):
            plan_allocation_from_headers(
                hdrs, "demo-27b", target_bpw=3.0, gamma=0.53, distortion_curve="empirical"
            )

    def test_lm_head_fisher_path_resolution_meta_crosscheck_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_calext_fisher_") as td:
            root = pathlib.Path(td)
            hdir = root / "hessians"
            hdir.mkdir()
            h_file = hdir / "hessian_lm_head.pt"
            f_file = hdir / "lm_head_fisher.pt"
            h_file.write_bytes(b"hessian-payload")
            f_file.write_bytes(b"fisher-payload")

            # Without hessian_meta.json, standalone Fisher file is auto-discovered.
            self.assertEqual(resolve_lm_head_fisher_path(None, hdir, h_file), f_file)
            self.assertIsNone(resolve_lm_head_fisher_path(None, hdir, h_file, disable_fisher=True))
            with self.assertRaises(ValueError):
                resolve_lm_head_fisher_path(f_file, hdir, h_file, disable_fisher=True)

            # With hessian_meta.json omitting fisher_file, stray lm_head_fisher.pt MUST be ignored.
            meta_p = hdir / "hessian_meta.json"
            meta_p.write_text(json.dumps({"lm_head_hessian": {"captured": True, "file": "hessian_lm_head.pt"}}), encoding="utf-8")
            self.assertIsNone(resolve_lm_head_fisher_path(None, hdir, h_file))

            # With hessian_meta.json naming fisher_file, auto-discovery succeeds and isolates provenance.
            meta_p.write_text(json.dumps({"lm_head_hessian": {"captured": True, "file": "hessian_lm_head.pt", "fisher_file": "lm_head_fisher.pt"}}), encoding="utf-8")
            self.assertEqual(resolve_lm_head_fisher_path(None, hdir, h_file), f_file)

            fake_idx = types.SimpleNamespace(keys=lambda: {"lm_head.weight"}, dequant_shape=lambda _k: (128, 256))
            plan_with = validate_embed_head_plan(model_dir=root, lm_head_rate="3.0", hessian_dir=hdir, index=fake_idx, validate_hessian_contents=False)
            plan_without = validate_embed_head_plan(model_dir=root, lm_head_rate="3.0", hessian_dir=hdir, no_lm_head_fisher=True, index=fake_idx, validate_hessian_contents=False)
            self.assertEqual((plan_with.lm_head_fisher_path, plan_without.lm_head_fisher_path), (f_file, None))
            self.assertIn("+fisher:", plan_with.lm_head_hessian_fp)
            self.assertNotIn("+fisher:", plan_without.lm_head_hessian_fp)
            self.assertNotEqual(plan_with.lm_head_hessian_fp, plan_without.lm_head_hessian_fp)

    def test_cli_parsers_expose_extended_calibration_and_allocator_flags(self) -> None:
        parser = cli.build_parser()
        ns_cal = parser.parse_args([
            "calibrate", "./m", "--corpus", "a.jsonl", "--mix-corpus", "b.jsonl",
            "--chat-template", "auto", "--hessians-only", "--save-hessians-dir", "./h",
            "--capture-lm-head-fisher", "--antithetic-mlp",
        ])
        self.assertEqual(ns_cal.mix_corpus, ["b.jsonl"])
        self.assertEqual(ns_cal.chat_template, "auto")
        self.assertTrue(ns_cal.capture_lm_head_fisher)
        self.assertTrue(ns_cal.antithetic_mlp)

        ns_cal_def = parser.parse_args([
            "calibrate", "./m", "--corpus", "a.jsonl", "--hessians-only", "--save-hessians-dir", "./h",
        ])
        self.assertFalse(ns_cal_def.capture_lm_head_fisher)

        ns_cal_mix = parser.parse_args([
            "calibrate", "./m", "--dataset", "mix", "--mix-weights", "0.34,0.33,0.33",
            "--max-docs", "512", "--hessians-only", "--capture-lm-head-fisher", "--save-hessians-dir", "./h",
        ])
        self.assertEqual(ns_cal_mix.dataset, "mix")
        self.assertEqual(ns_cal_mix.mix_weights, "0.34,0.33,0.33")
        self.assertIsNone(ns_cal_mix.corpus)
        self.assertTrue(ns_cal_mix.capture_lm_head_fisher)

        ns_q = parser.parse_args([
            "quantize", "./m", "-o", "./out", "-b", "3.0", "--lm-head-bpw", "3.0",
            "--lm-head-fisher", "./f.pt", "--antithetic-mlp",
        ])
        self.assertEqual(ns_q.lm_head_fisher, "./f.pt")
        self.assertTrue(ns_q.antithetic_mlp)

        ns_p = parser.parse_args([
            "plan", "./m", "--target-gib", "11.0", "--embed-bpw", "4.0", "--lm-head-bpw", "3.0",
            "--distortion-curve", "empirical", "--sensitivity", "a.json,b.json", "--sensitivity-combine", "mean",
        ])
        self.assertEqual(ns_p.embed_bpw, "4.0")
        self.assertEqual(ns_p.lm_head_bpw, "3.0")
        self.assertEqual(ns_p.distortion_curve, "empirical")
        self.assertEqual(ns_p.sensitivity_combine, "mean")

    def test_chat_template_missing_warns_once_on_fallback(self) -> None:
        import contextlib
        import io
        import types

        from utq.calibrate.data import _render_chat_messages

        buf = io.StringIO()
        warned = [False]
        tok_no_tpl = types.SimpleNamespace(chat_template=None)
        with contextlib.redirect_stderr(buf):
            out1 = _render_chat_messages([{"role": "user", "content": "hi"}], tok_no_tpl, warned=warned)
            out2 = _render_chat_messages([{"role": "user", "content": "again"}], tok_no_tpl, warned=warned)
        self.assertEqual(out1, "user: hi")
        self.assertEqual(out2, "user: again")
        self.assertEqual(buf.getvalue().count("no chat_template"), 1)

    def test_plan_aux_rates_inherited_and_packed_u8_budget_exact(self) -> None:
        from utq.allocate import extract_plan_aux_bpw, plan_allocation_from_headers
        from utq.pipeline.config import QuantizeConfig
        from utq.pipeline.runner import quantize_model

        # Packed U8 lm_head [V=4096, K_packed=1024] + scale companion => logical [4096, 2048].
        headers: dict[str, tuple[str, list[int], int]] = {
            "model.embed_tokens.weight": ("BF16", [4096, 2048], 4096 * 2048 * 2),
            "lm_head.weight": ("U8", [4096, 1024], 4096 * 1024),
            "lm_head.weight_scale": ("U8", [4096, 64], 4096 * 64),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [2048, 2048], 2048 * 2048 * 2),
            "model.layers.0.self_attn.k_proj.weight": ("BF16", [2048, 2048], 2048 * 2048 * 2),
            "model.layers.0.self_attn.v_proj.weight": ("BF16", [2048, 2048], 2048 * 2048 * 2),
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [2048, 2048], 2048 * 2048 * 2),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [4096, 2048], 4096 * 2048 * 2),
            "model.layers.0.mlp.up_proj.weight": ("BF16", [4096, 2048], 4096 * 2048 * 2),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [2048, 4096], 2048 * 4096 * 2),
        }
        plan_packed = plan_allocation_from_headers(headers, "m", target_bpw=3.0, lm_head_bpw=3.0)
        lm_adj = plan_packed["aux_quant_adjustments"]["lm_head"]
        self.assertEqual(lm_adj["shape"], [4096, 2048])
        self.assertEqual(lm_adj["orig_bytes"], 4096 * 1024 + 4096 * 64)
        # Logical [4096, 2048] at 3.0 bpw must match an equivalent BF16 [4096, 2048] utq_bytes.
        headers_bf16 = dict(headers)
        headers_bf16["lm_head.weight"] = ("BF16", [4096, 2048], 4096 * 2048 * 2)
        del headers_bf16["lm_head.weight_scale"]
        plan_bf16 = plan_allocation_from_headers(headers_bf16, "m", target_bpw=3.0, lm_head_bpw=3.0)
        self.assertEqual(lm_adj["utq_bytes"], plan_bf16["aux_quant_adjustments"]["lm_head"]["utq_bytes"])

        # Plan aux rates are extracted, inherited in quantize_model, and mismatches rejected.
        plan_both = plan_allocation_from_headers(headers_bf16, "m", target_bpw=3.0, embed_bpw=4.0, lm_head_bpw=3.0)
        self.assertEqual(extract_plan_aux_bpw(plan_both), (4.0, 3.0))

        with tempfile.TemporaryDirectory(prefix="utq_plan_aux_") as td:
            root = pathlib.Path(td)
            plan_p = root / "plan.json"
            plan_p.write_text(json.dumps(plan_both), encoding="utf-8")
            mdir = root / "m"
            mdir.mkdir()
            source = mock.patch("utq._core.target_coverage.source_headers", return_value=headers_bf16)
            source.start()
            self.addCleanup(source.stop)
            captured: dict[str, Any] = {}

            def _stop_after_validate(**kw: Any) -> Any:
                captured.update(kw)
                raise RuntimeError("stop-test")

            fake_torch = unittest.mock.MagicMock()
            cfg_inherit = QuantizeConfig(
                model_dir=mdir, out_dir=root / "out", plan_path=plan_p, allow_no_hessian=True
            )
            with (
                unittest.mock.patch.dict(sys.modules, {"torch": fake_torch}),
                unittest.mock.patch("utq.embed_head.validate_embed_head_plan", side_effect=_stop_after_validate),
            ):
                with self.assertRaisesRegex(RuntimeError, "stop-test"):
                    quantize_model(cfg_inherit)
            self.assertEqual(captured["embed_rate"], 4.0)
            self.assertEqual(captured["lm_head_rate"], 3.0)

            cfg_conflict = QuantizeConfig(
                model_dir=mdir, out_dir=root / "out2", plan_path=plan_p, embed_rate="5.0", allow_no_hessian=True
            )
            with unittest.mock.patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaisesRegex(ValueError, "conflicts with planned bpw"):
                    quantize_model(cfg_conflict)

    def test_fisher_discovery_bound_to_hessian_dir_and_strict_meta_and_token_provenance(self) -> None:
        from utq.calibrate.data import CalibrationConfig, build_calibration_provenance
        from utq.embed_head.plan import resolve_lm_head_fisher_path

        with tempfile.TemporaryDirectory(prefix="utq_fisher_meta_") as td:
            root = pathlib.Path(td)
            dir_a, dir_b, dir_bad = root / "dir_a", root / "dir_b", root / "dir_bad"
            for d in (dir_a, dir_b, dir_bad):
                d.mkdir()
            (dir_a / "lm_head_fisher.pt").write_bytes(b"fisher-a")
            h_b = dir_b / "hessian_lm_head.pt"
            h_b.write_bytes(b"hess-b")
            # Explicit Hessian in dir_b must NOT pick dir_a's Fisher.
            self.assertIsNone(resolve_lm_head_fisher_path(None, dir_a, h_b))

            # Malformed / incomplete / mismatched hessian_meta.json fails closed.
            (dir_bad / "lm_head_fisher.pt").write_bytes(b"stale-sidecar")
            h_bad = dir_bad / "hessian_lm_head.pt"
            h_bad.write_bytes(b"h")
            (dir_bad / "hessian_meta.json").write_text("{broken json", encoding="utf-8")
            self.assertIsNone(resolve_lm_head_fisher_path(None, dir_bad, h_bad))
            bad_meta = {"lm_head_hessian": {"captured": True, "file": "other.pt", "fisher_file": "lm_head_fisher.pt"}}
            (dir_bad / "hessian_meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            self.assertIsNone(resolve_lm_head_fisher_path(None, dir_bad, h_bad))
            str_false_meta = {"lm_head_hessian": {"captured": True, "file": "hessian_lm_head.pt", "fisher_captured": "false", "fisher_file": "lm_head_fisher.pt"}}
            (dir_bad / "hessian_meta.json").write_text(json.dumps(str_false_meta), encoding="utf-8")
            self.assertIsNone(resolve_lm_head_fisher_path(None, dir_bad, h_bad))

            # Escaping symlinks in no-meta fallback paths (lm_head_fisher*.pt & fisher_lm_head.pt) fail closed.
            for fname in ("lm_head_fisher.pt", "fisher_lm_head.pt"):
                dir_sym = root / f"dir_sym_{fname.replace('.', '_')}"
                dir_sym.mkdir()
                h_sym = dir_sym / "hessian_lm_head.pt"
                h_sym.write_bytes(b"h-sym")
                (dir_sym / fname).symlink_to(dir_a / "lm_head_fisher.pt")
                self.assertIsNone(resolve_lm_head_fisher_path(None, dir_sym, h_sym))

            # Chat provenance distinguishes different effective ordered token sequences.
            cal_p = root / "chat.jsonl"
            cal_p.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n", encoding="utf-8")
            cfg = CalibrationConfig(model_dir=root, cal_path=cal_p, out_dirs={}, chat_template="auto")
            _, sha1, hfp1, _ = build_calibration_provenance(cfg, 1, cal_docs=[[1, 2, 3, 4]])
            _, sha2, hfp2, _ = build_calibration_provenance(cfg, 1, cal_docs=[[99, 2, 3, 4]])
            self.assertNotEqual(sha1, sha2)
            self.assertNotEqual(hfp1, hfp2)

    def test_three_way_hmix_preset_weights_oasst1_and_overlap_check(self) -> None:
        from utq.calibrate import presets as hp
        from utq.calibrate.data import resolve_calibration_paths

        self.assertEqual(
            [s["dataset_id"] for s in hp.MIX_SOURCES],
            ["HuggingFaceFW/fineweb-edu", "allenai/c4", "OpenAssistant/oasst1"],
        )
        for src in hp.MIX_SOURCES:
            self.assertNotIn(src["dataset_id"], hp.MIX_EXCLUDED_EVAL_FAMILIES)

        self.assertEqual(hp.allocate_corpus_quotas(512, 3), [171, 171, 170])
        q_w = hp.allocate_corpus_quotas(512, 3, weights=[0.5, 0.25, 0.25])
        self.assertEqual((sum(q_w), q_w[1] == q_w[2], q_w[0] > q_w[1]), (512, True, True))
        with self.assertRaises(ValueError):
            hp.parse_mix_weights("0.5,0.5", n_corpora=3)
        with self.assertRaises(ValueError):
            hp.parse_mix_weights("0.5,-0.1,0.6", n_corpora=3)

        tree = {
            "prompt": {
                "role": "prompter", "lang": "en", "deleted": False,
                "text": "Explain Fourier transforms clearly with an intuitive example " * 4,
                "replies": [
                    {"role": "assistant", "lang": "en", "deleted": False, "rank": 1, "text": "Low rank answer " * 10},
                    {
                        "role": "assistant", "lang": "en", "deleted": False, "rank": 0,
                        "text": "A Fourier transform decomposes a signal into sinusoidal frequency components. " * 4,
                        "replies": [{"role": "prompter", "lang": "es", "deleted": False, "rank": 0, "text": "Hola"}],
                    },
                ],
            }
        }
        msgs = hp.extract_oasst1_messages(tree)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertIn("Fourier transform decomposes", msgs[1]["content"])

        with tempfile.TemporaryDirectory(prefix="utq_hmix_ov_") as td:
            root = pathlib.Path(td)
            p_eval, p_clean, p_dirty = root / "eval.txt", root / "clean.jsonl", root / "dirty.jsonl"
            shared = "the quick brown fox jumps over the lazy dog near the quiet river bank"
            p_eval.write_text(shared + " in summer\n", encoding="utf-8")
            p_clean.write_text(json.dumps({"text": "completely disjoint educational physics derivation"}) + "\n", encoding="utf-8")
            p_dirty.write_text(json.dumps({"text": f"prefix {shared} suffix"}) + "\n", encoding="utf-8")
            self.assertEqual(hp.find_ngram_overlaps([p_clean], [p_eval], n=13)["overlapping_cal_docs"], 0)
            self.assertEqual(hp.find_ngram_overlaps([p_dirty], [p_eval], n=13)["overlapping_cal_docs"], 1)

            fake_paths = [root / "edu.jsonl", root / "c4.jsonl", root / "chat.jsonl"]
            for fp in fake_paths:
                fp.write_text('{"text":"x"}\n', encoding="utf-8")
            cfg_eq = CalibrationConfig(model_dir=root, dataset="mix", cal_docs=9)
            cfg_wt = CalibrationConfig(model_dir=root, dataset="mix", mix_weights=[0.5, 0.25, 0.25], cal_docs=9)
            with mock.patch("utq.calibrate.presets.materialize_mix_preset", return_value=(fake_paths, root / "m.json")):
                r_paths, r_w = resolve_calibration_paths(cfg_wt)
            self.assertEqual(r_paths, fake_paths)
            self.assertIsNotNone(r_w)
            _, sha_eq, hfp_eq, _ = build_calibration_provenance(cfg_eq, 9, resolved_paths=fake_paths)
            _, sha_wt, hfp_wt, meta_wt = build_calibration_provenance(cfg_wt, 9, resolved_paths=fake_paths)
            self.assertNotEqual(sha_eq, sha_wt)
            self.assertNotEqual(hfp_eq, hfp_wt)
            self.assertAlmostEqual(meta_wt[0]["weight"], 0.5, places=6)

    def test_hmix_pinned_sources_strict_cache_verify_gzip_and_mix_chat_template(self) -> None:
        import gzip
        import io
        import re

        from utq.calibrate import presets as hp
        from utq.calibrate.data import resolve_calibration_paths

        for src in hp.MIX_SOURCES:
            self.assertRegex(src["revision"], re.compile(r"^[0-9a-f]{40}$"))
            self.assertNotIn("datasets-server", src["source_file"])
        self.assertEqual(hp.MIX_SOURCES[0]["source_file"], "sample/10BT/000_00000.parquet")

        m1, m2 = gzip.compress(b'{"text":"a"}\n{"text":"b"}\n'), gzip.compress(b'{"text":"c"}\n')
        with mock.patch("urllib.request.urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(m1 + m2)):
            self.assertEqual([r["text"] for r in hp._iter_gzip_jsonl("https://example.invalid/m.gz")], ["a", "b", "c"])
        with mock.patch("urllib.request.urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(m1[:-4])):
            with self.assertRaises((EOFError, OSError)):
                list(hp._iter_gzip_jsonl("https://example.invalid/t.gz"))
        # Quota-ending gzip fetch MUST drain and verify CRC32/ISIZE before returning or committing cache.
        c4_raw = (json.dumps({"text": "z" * 240}) + "\n").encode("utf-8") * 64
        c4_trunc = gzip.compress(c4_raw)[:-8]
        c4_badcrc = gzip.compress(c4_raw, compresslevel=0).replace(b"zzzz", b"Xzzz", 1)
        with mock.patch("urllib.request.urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(c4_trunc)):
            with self.assertRaises(EOFError):
                hp._fetch_c4_rows(64)
        with tempfile.TemporaryDirectory(prefix="utq_hmix_badcrc_") as td_bad:
            bdir = pathlib.Path(td_bad)
            with (
                mock.patch.object(hp, "_fetch_fineweb_edu_rows", return_value=[{"text": "x" * 250}] * 64),
                mock.patch.object(hp, "_fetch_oasst1_rows", return_value=[{"messages": [{"role": "user", "content": "x" * 250}]}] * 64),
                mock.patch("urllib.request.urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(c4_badcrc)),
            ):
                with self.assertRaises(gzip.BadGzipFile):
                    hp.materialize_mix_preset(docs_per_corpus=64, cache_dir=bdir)
            self.assertFalse((bdir / "mix_prose_c4_64.jsonl").exists())
            self.assertFalse((bdir / "mix_manifest_64.json").exists())

        cnt = {"edu": 0, "prose": 0, "chat": 0}
        def _mk(k: str) -> Any:
            def _fn(n: int) -> list[dict[str, Any]]:
                cnt[k] += 1
                if k == "chat":
                    return [{"messages": [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(n)]
                return [{"text": f"{k}-{i}"} for i in range(n)]
            return _fn

        with tempfile.TemporaryDirectory(prefix="utq_hmix_cache_") as td:
            cdir = pathlib.Path(td)
            with (
                mock.patch.object(hp, "_fetch_fineweb_edu_rows", side_effect=_mk("edu")),
                mock.patch.object(hp, "_fetch_c4_rows", side_effect=_mk("prose")),
                mock.patch.object(hp, "_fetch_oasst1_rows", side_effect=_mk("chat")),
            ):
                paths, mpath = hp.materialize_mix_preset(docs_per_corpus=64, cache_dir=cdir)
                self.assertEqual((cnt, json.loads(mpath.read_text())["zero_eval_overlap"]), ({"edu": 1, "prose": 1, "chat": 1}, None))
                hp.materialize_mix_preset(docs_per_corpus=64, cache_dir=cdir)
                self.assertEqual(cnt, {"edu": 1, "prose": 1, "chat": 1})
                # Tampered manifest claiming unmeasured zero_eval_overlap=True MUST be rejected (no cache hit).
                man_t = json.loads(mpath.read_text())
                man_t["zero_eval_overlap"] = True
                mpath.write_text(json.dumps(man_t), encoding="utf-8")
                self.assertEqual(hp._load_verified_mix_entries(mpath, paths, 64), {})
                hp.materialize_mix_preset(docs_per_corpus=64, cache_dir=cdir)
                self.assertIsNone(json.loads(mpath.read_text())["zero_eval_overlap"])
                self.assertEqual(cnt, {"edu": 2, "prose": 2, "chat": 2})
                paths[1].write_text(paths[1].read_text().replace("prose-0", "TAMPER"), encoding="utf-8")
                hp.materialize_mix_preset(docs_per_corpus=64, cache_dir=cdir)
                self.assertEqual(cnt, {"edu": 2, "prose": 3, "chat": 2})
                self.assertNotIn("TAMPER", paths[1].read_text())
                mpath.unlink()
                paths[0].write_text('{"text":"stale"}\n' * 64, encoding="utf-8")
                hp.materialize_mix_preset(docs_per_corpus=64, cache_dir=cdir)
                self.assertEqual((cnt, "stale" in paths[0].read_text()), ({"edu": 3, "prose": 4, "chat": 3}, False))
                man2 = json.loads(mpath.read_text())
                man2["corpora"][0]["revision"] = "0" * 40
                mpath.write_text(json.dumps(man2), encoding="utf-8")
                hp.materialize_mix_preset(docs_per_corpus=64, cache_dir=cdir)
                self.assertEqual(cnt, {"edu": 4, "prose": 4, "chat": 3})

        self.assertEqual(CalibrationConfig(model_dir=pathlib.Path("."), dataset="mix", cal_docs=9).chat_template, "auto")
        self.assertEqual(CalibrationConfig(model_dir=pathlib.Path("."), cal_path=pathlib.Path("c.jsonl")).chat_template, "off")
        cfg_off = CalibrationConfig(model_dir=pathlib.Path("."), dataset="mix", chat_template="off", cal_docs=9)
        with mock.patch("utq.calibrate.presets.materialize_mix_preset") as m_mat:
            with self.assertRaisesRegex(ValueError, "chat_template='off'"):
                resolve_calibration_paths(cfg_off)
            m_mat.assert_not_called()
        with mock.patch("utq.calibrate.presets.materialize_mix_preset") as m_cli:
            self.assertEqual(cli.main(["calibrate", "./m", "--dataset", "mix", "--chat-template", "off", "--hessians-only", "--save-hessians-dir", "./h"]), 2)
            m_cli.assert_not_called()


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestCalibrateAllocExtTorch(unittest.TestCase):
    def test_load_mixed_calibration_tokens_interleaves_balanced_chat_and_text(self) -> None:
        tok = _MockTokenizer()
        with tempfile.TemporaryDirectory(prefix="utq_calext_mix_") as td:
            root = pathlib.Path(td)
            p_gen = root / "gen.jsonl"
            p_chat = root / "chat.jsonl"
            gen_line = json.dumps({"text": " ".join(f"word{i}" for i in range(80))})
            chat_line = json.dumps({
                "messages": [
                    {"role": "user", "content": " ".join(f"ask{i}" for i in range(40))},
                    {"role": "assistant", "content": " ".join(f"ans{i}" for i in range(40))},
                ]
            })
            p_gen.write_text("\n".join([gen_line] * 4) + "\n", encoding="utf-8")
            p_chat.write_text("\n".join([chat_line] * 4) + "\n", encoding="utf-8")

            docs = load_mixed_calibration_tokens(
                [p_gen, p_chat], tok, n_docs=4, seq_len=32, shuffle_seed=7, chat_template="auto"
            )
            self.assertEqual(len(docs), 4)
            for d in docs:
                self.assertEqual(tuple(d.shape), (1, 32))
            self.assertTrue((docs[0] == docs[2]).all())
            self.assertTrue((docs[1] == docs[3]).all())
            self.assertFalse((docs[0] == docs[1]).all())

    def test_lm_head_fisher_chunked_exactness_stream_parity_and_stale_cleanup(self) -> None:
        import torch

        from utq.calibrate import CalibrationConfig, LmHeadHessianAccumulator, run_calibration
        from utq.embed_head.plan import load_lm_head_fisher

        torch.manual_seed(11)
        x = torch.randn(2, 19, 16)
        logits = torch.randn(2, 19, 64) * 2.0

        acc = LmHeadHessianAccumulator("lm_head", capture_fisher=True)
        acc.update(x)
        acc.update_logits(logits, chunk_tokens=7)
        f_got, n_tok, v_dim = acc.finalize_fisher()  # type: ignore[misc]
        self.assertEqual((n_tok, v_dim), (38, 64))

        p_ref = torch.softmax(logits.reshape(-1, 64).float(), dim=-1)
        f_ref = (p_ref * (1.0 - p_ref)).sum(dim=0, dtype=torch.float64) / 38.0
        self.assertLess(float((f_got - f_ref).abs().max().item()), 1e-6)

        # Build a tiny self-contained torch LM to verify eager vs --stream-layers parity and stale cleanup.
        class _TinyBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.q_proj = torch.nn.Linear(16, 16, bias=False)
                self.self_attn.k_proj = torch.nn.Linear(16, 16, bias=False)
                self.self_attn.v_proj = torch.nn.Linear(16, 16, bias=False)
                self.self_attn.o_proj = torch.nn.Linear(16, 16, bias=False)
                self.mlp = torch.nn.Module()
                self.mlp.gate_proj = torch.nn.Linear(16, 32, bias=False)
                self.mlp.up_proj = torch.nn.Linear(16, 32, bias=False)
                self.mlp.down_proj = torch.nn.Linear(32, 16, bias=False)

            def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
                q = self.self_attn.q_proj(hidden_states)
                k = self.self_attn.k_proj(hidden_states)
                v = self.self_attn.v_proj(hidden_states)
                h = hidden_states + self.self_attn.o_proj((q + k + v) * 0.25)
                m = torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
                return (h + self.mlp.down_proj(m),)

        class _TinyLm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(tie_word_embeddings=False, hidden_size=16)
                self.model = torch.nn.Module()
                self.model.embed_tokens = torch.nn.Embedding(64, 16)
                self.model.layers = torch.nn.ModuleList([_TinyBlock(), _TinyBlock()])
                self.model.norm = torch.nn.LayerNorm(16)
                self.lm_head = torch.nn.Linear(16, 64, bias=False)

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
                h = self.model.embed_tokens(input_ids)
                for layer in self.model.layers:
                    h = layer(h)[0]
                return types.SimpleNamespace(logits=self.lm_head(self.model.norm(h)))

        with tempfile.TemporaryDirectory(prefix="utq_calext_stream_") as td:
            root = pathlib.Path(td)
            mdir = root / "tiny"
            mdir.mkdir()
            (mdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "hidden_size": 16, "tie_word_embeddings": False}), encoding="utf-8"
            )
            cal_p = root / "cal.jsonl"
            cal_p.write_text(
                "\n".join(json.dumps({"text": " ".join(f"tok{i + d}" for i in range(80))}) for d in range(2)) + "\n",
                encoding="utf-8",
            )
            tok = types.SimpleNamespace(
                encode=lambda txt, add_special_tokens=False: [sum(ord(c) for c in w) % 64 for w in txt.split()]
            )
            torch.manual_seed(17)
            m_e = _TinyLm()
            m_s = _TinyLm()
            m_s.load_state_dict(m_e.state_dict())

            h_e, h_s = root / "h_e", root / "h_s"
            for st, mdl, od in ((False, m_e, h_e), (True, m_s, h_s)):
                cfg = CalibrationConfig(
                    model_dir=mdir, cal_path=cal_p, out_dirs={}, cal_docs=2, cal_len=16,
                    layers_per_wave=1, save_hessians_dir=od, hessians_only=True,
                    stream_layers=st, capture_lm_head_fisher=True, device="cpu",
                )
                with mock.patch("utq.calibrate.runner._load_hf_model", return_value=(tok, mdl)):
                    summ = run_calibration(cfg)
                self.assertEqual(summ["lm_head_hessian"]["fisher_file"], "lm_head_fisher.pt")
                self.assertIn("lm_head_fisher.pt", (od / "MANIFEST.sha256").read_text(encoding="utf-8"))

            fe = load_lm_head_fisher(h_e / "lm_head_fisher.pt", expected_vocab=64)
            fs = load_lm_head_fisher(h_s / "lm_head_fisher.pt", expected_vocab=64)
            self.assertLess(float((fe - fs).abs().max().item()), 1e-6)

            # Re-running into h_e WITHOUT capture_lm_head_fisher MUST unlink stale lm_head_fisher.pt.
            cfg_no_f = CalibrationConfig(
                model_dir=mdir, cal_path=cal_p, out_dirs={}, cal_docs=2, cal_len=16,
                layers_per_wave=1, save_hessians_dir=h_e, hessians_only=True,
                capture_lm_head_fisher=False, device="cpu",
            )
            with mock.patch("utq.calibrate.runner._load_hf_model", return_value=(tok, m_e)):
                summ2 = run_calibration(cfg_no_f)
            self.assertNotIn("fisher_file", summ2["lm_head_hessian"])
            self.assertFalse((h_e / "lm_head_fisher.pt").exists())
            self.assertNotIn("lm_head_fisher.pt", (h_e / "MANIFEST.sha256").read_text(encoding="utf-8"))

    def test_apply_antithetic_dense_targets_fail_closed_guards_and_invariance(self) -> None:
        import torch
        import torch.nn.functional as F

        from utq.adapters.base import QuantTarget
        from utq.pipeline.config import _apply_antithetic_dense_targets

        torch.manual_seed(77)
        hidden, inter = 128, 64
        wg = torch.randn(inter, hidden)
        wu = torch.randn(inter, hidden)
        wd = torch.randn(hidden, inter)
        a_mat = torch.randn(inter, inter)
        hd = (a_mat.T @ a_mat).to(torch.float64) + 1e-2 * torch.eye(inter, dtype=torch.float64)
        tgts = [
            QuantTarget("model.layers.0.mlp.gate_proj", wg, "mlp.gate_up", True, "mlp_in"),
            QuantTarget("model.layers.0.mlp.up_proj", wu, "mlp.gate_up", True, "mlp_in"),
            QuantTarget("model.layers.0.mlp.down_proj", wd, "mlp.down", True, "mlp_dn"),
        ]
        base_keys = {
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        }
        # Fail closed when adapter index keys are unavailable (None).
        t_none, swt_none, _ = _apply_antithetic_dense_targets(tgts, {"mlp.down": hd}, None)
        self.assertEqual(swt_none, {})
        self.assertIs(t_none, tgts)

        # Fail closed on gate/up bias.
        t_bias, swt_bias, _ = _apply_antithetic_dense_targets(
            tgts, {"mlp.down": hd}, base_keys | {"model.layers.0.mlp.gate_proj.bias"}
        )
        self.assertEqual(swt_bias, {})
        self.assertIs(t_bias, tgts)

        # Fail closed on extra per-channel tensors under .mlp. (including gate/down companions).
        for extra_k in (
            "model.layers.0.mlp.norm.weight",
            "model.layers.0.mlp.gate_proj.channel_gain",
            "model.layers.0.mlp.down_proj.input_scale",
        ):
            t_extra, swt_extra, _ = _apply_antithetic_dense_targets(tgts, {"mlp.down": hd}, base_keys | {extra_k})
            self.assertEqual(swt_extra, {}, msg=extra_k)
            self.assertIs(t_extra, tgts, msg=extra_k)

        # Fail closed when H_down exists with mismatched shape.
        bad_hd = torch.eye(inter + 8, dtype=torch.float64)
        t_badh, swt_badh, _ = _apply_antithetic_dense_targets(tgts, {"mlp.down": bad_hd}, base_keys)
        self.assertEqual(swt_badh, {})
        self.assertIs(t_badh, tgts)

        # Bias-free MLP permutes identically and produces unit-space row_swt for gate & up.
        t_new, swt_map, h_new = _apply_antithetic_dense_targets(tgts, {"mlp.down": hd}, base_keys)
        self.assertEqual(sorted(swt_map.keys()), ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"])
        x = torch.randn(4, hidden, dtype=torch.float64)
        y_ref = (F.silu(x @ wg.double().T) * (x @ wu.double().T)) @ wd.double().T
        y_new = (
            F.silu(x @ t_new[0].weight.double().T) * (x @ t_new[1].weight.double().T)
        ) @ t_new[2].weight.double().T
        self.assertLess(float((y_ref - y_new).abs().max().item()), 1e-11)
        self.assertAlmostEqual(float(h_new["mlp.down"].trace().item()), float(hd.trace().item()), places=6)

    def test_calibrate_antithetic_guard_checks_mlp_params(self) -> None:
        import types

        import torch

        from utq.calibrate.quant import _prepare_antithetic_dense_mlp

        lin_g = torch.nn.Linear(8, 16, bias=False)
        lin_u = torch.nn.Linear(8, 16, bias=False)
        lin_d = torch.nn.Linear(16, 8, bias=False)
        l_specs = [
            ("model.layers.0.mlp.gate_proj", "mlp.gate_up", "mlp_in", lin_g),
            ("model.layers.0.mlp.up_proj", "mlp.gate_up", "mlp_in", lin_u),
            ("model.layers.0.mlp.down_proj", "mlp.down", "mlp_dn", lin_d),
        ]
        # Omitted layer_mod -> fail closed.
        self.assertEqual(_prepare_antithetic_dense_mlp(l_specs, None), ({}, {}, None))

        class _MlpWithExtra(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj, self.up_proj, self.down_proj = lin_g, lin_u, lin_d
                self.mid_scale = torch.nn.Parameter(torch.ones(16))

        layer_extra = types.SimpleNamespace(mlp=_MlpWithExtra())
        self.assertEqual(_prepare_antithetic_dense_mlp(l_specs, None, layer_mod=layer_extra), ({}, {}, None))

        class _CleanMlp(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj, self.up_proj, self.down_proj = lin_g, lin_u, lin_d

        layer_clean = types.SimpleNamespace(mlp=_CleanMlp())
        ov_w, ov_swt, _ = _prepare_antithetic_dense_mlp(l_specs, None, layer_mod=layer_clean)
        self.assertEqual(
            sorted(ov_w.keys()),
            ["model.layers.0.mlp.down_proj", "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"],
        )
        self.assertEqual(
            sorted(ov_swt.keys()),
            ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"],
        )


if __name__ == "__main__":
    unittest.main()
