# SPDX-License-Identifier: Apache-2.0
"""UTQ CLI plan tests."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import tempfile
import unittest

from test_utq_cli import (
    _make_plan_checkpoint,
    _run_cli_inproc,
    _write_synthetic_shard,
)


class TestUtqOptionBPlanVisuals(unittest.TestCase):
    """Option B visual bar + sparkline on `utq plan`, ANSI-16 only, plain fallback, and zero tui/--tui."""

    @staticmethod
    def _strip_ansi(text: str) -> str:
        return re.sub(r"\x1b\[[0-9;]*m", "", text)

    @staticmethod
    def _synthetic_plan(
        layer_rates_x2: list[int],
        *,
        mixed_layers: dict[int, tuple[int, int]] | None = None,
        recommendation: str = "mixed_recommended",
        kl_cut: float = 14.2,
    ) -> dict[str, object]:
        mixed_map = mixed_layers or {}
        layers: dict[str, object] = {}
        for lid, rx2 in enumerate(layer_rates_x2):
            if lid in mixed_map:
                lo, hi = mixed_map[lid]
                layers[str(lid)] = {
                    "bpw_x2": lo,
                    "bpw": lo / 2.0,
                    "cb_id": 0 if lo <= 7 else 2,
                    "mixed_projections": True,
                    "bytes": 128 * 1024 * 1024,
                    "projections": {
                        f"model.layers.{lid}.self_attn.q_proj": {"bpw_x2": lo, "bpw": lo / 2.0, "cb_id": 0},
                        f"model.layers.{lid}.mlp.down_proj": {"bpw_x2": hi, "bpw": hi / 2.0, "cb_id": 2},
                    },
                }
            else:
                layers[str(lid)] = {
                    "bpw_x2": rx2,
                    "bpw": rx2 / 2.0,
                    "cb_id": 0 if rx2 <= 7 else 2,
                    "bytes": 128 * 1024 * 1024,
                }
        avg_bpw = sum(layer_rates_x2) / (2.0 * max(1, len(layer_rates_x2)))
        return {
            "schema_version": "utq.plan.v1",
            "model_dir_name": "Demo-27B",
            "granularity": "projection" if mixed_map else "layer",
            "requires_per_proj_runtime": bool(mixed_map),
            "target_gib": 11.0,
            "target_bpw": None,
            "avg_quant_bpw": round(avg_bpw, 4),
            "predicted_kl_reduction_vs_uniform_pct": kl_cut,
            "recommendation": recommendation,
            "rate_spec": "per-projection" if mixed_map else "0-15:3.0,16-47:3.5,48-63:4.0",
            "budget_breakdown_bytes": {
                "fixed_resident_bytes": int(0.6 * (1024 ** 3)),
                "quantized_bytes": int(9.5 * (1024 ** 3)),
                "kv_reserve_bytes": int(0.75 * (1024 ** 3)),
                "offloaded_bytes": int(1.2 * (1024 ** 3)),
                "total_resident_bytes": int(10.85 * (1024 ** 3)),
            },
            "layers": layers,
        }

    def test_tui_module_deleted_and_tui_flag_rejected(self) -> None:
        self.assertIsNone(importlib.util.find_spec("utq.tui"))
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            shard = root / "s.safetensors"
            _write_synthetic_shard(shard)
            rc_ins, _, err_ins = _run_cli_inproc(["inspect", str(shard), "--tui"])
            self.assertEqual(rc_ins, 2)
            self.assertIn("unrecognized arguments: --tui", err_ins)

            mdir = root / "m"
            _make_plan_checkpoint(mdir, n_layers=2)
            rc_pl, _, err_pl = _run_cli_inproc(["plan", str(mdir), "--target-bpw", "2.5", "--tui"])
            self.assertEqual(rc_pl, 2)
            self.assertIn("unrecognized arguments: --tui", err_pl)

    def test_option_b_visuals_ansi16_uniform_omission_mixed_proj_and_wrapping(self) -> None:
        from utq._cli_util import render_plan

        # 1. Mixed-rate 64-layer plan (rich TTY): bar + sparkline + ruler + legend + ANSI-16 ONLY (no RGB!)
        rates_64 = [6 if i % 4 else 8 if i % 8 == 0 else 7 for i in range(64)]
        p64 = self._synthetic_plan(rates_64)
        out_rich = render_plan(p64, saved_path="plan.json", color=True, width=92)
        self.assertIn("\x1b[", out_rich)
        self.assertNotIn("\x1b[38;2;", out_rich)  # zero 24-bit RGB!
        plain_view = self._strip_ansi(out_rich)
        self.assertIn("█", plain_view)
        self.assertIn("▃", plain_view)
        self.assertIn("▆", plain_view)
        self.assertIn("Layers (64)", plain_view)
        self.assertIn("0               16              32              48            63", plain_view)
        self.assertIn("3.0b", plain_view)
        self.assertIn("3.5b", plain_view)
        self.assertIn("4.0b", plain_view)
        self.assertIn("plan.json", plain_view)

        # 2. Uniform plan (rich TTY): memory bar present, sparkline OMITTED!
        p_unif = self._synthetic_plan([6] * 32, recommendation="uniform_sufficient", kl_cut=0.0)
        out_unif = self._strip_ansi(render_plan(p_unif, color=True, width=92))
        self.assertIn("█", out_unif)  # memory bar still rendered
        self.assertNotIn("Layers (32)", out_unif)
        self.assertNotIn("▃", out_unif)
        self.assertNotIn("▆", out_unif)

        # 3. Mixed-projection layers marked distinctly with ◈ (never silently collapsed to lowest rate!)
        p_mixproj = self._synthetic_plan([6] * 8, mixed_layers={0: (6, 8), 7: (6, 9)})
        out_mp = self._strip_ansi(render_plan(p_mixproj, color=True, width=92))
        self.assertIn("◈", out_mp)
        self.assertIn("◈ mixed (2)", out_mp)
        self.assertIn("3.0b (6)", out_mp)

        # 4. >64 layers (80 layers) wraps cleanly into chunks of 64 with matching rulers (0..63 and 64..79)
        rates_80 = [6 if i < 40 else 7 for i in range(80)]
        p80 = self._synthetic_plan(rates_80)
        out_80 = self._strip_ansi(render_plan(p80, color=True, width=92))
        self.assertIn("Layers (80)", out_80)
        self.assertIn("63", out_80)
        self.assertIn("64", out_80)
        self.assertIn("79", out_80)

        # 5. Plain-text fallback on color=False AND on narrow terminals (<72 cols): zero ANSI, zero Unicode bars!
        for out_fb in (
            render_plan(p64, saved_path="plan.json", color=False, width=92),
            render_plan(p64, saved_path="plan.json", color=True, width=60),
        ):
            self.assertNotIn("\x1b[", out_fb)
            for glyph in ("█", "░", "▃", "▆", "◈", "■", "●"):
                self.assertNotIn(glyph, out_fb)
            self.assertIn("Demo-27B", out_fb)
            self.assertIn("Mixed precision recommended.", out_fb)
            self.assertIn("Saved:      plan.json", out_fb)

        # 6. Multi-target rich output uses ANSI-16 only and renders pool bar + table
        p_multi = {
            "model_dir_name": "Demo-27B",
            "targets": ["11 GiB", "14 GiB"],
            "shard_pool_summary": {
                "unique_shards_to_encode": 90,
                "total_layer_shards_across_targets": 128,
                "reused_shards": 38,
                "encode_savings_pct": 29.7,
            },
            "plans": {
                "11 GiB": p64,
                "14 GiB": p_unif,
            },
        }
        mt_rich = render_plan(p_multi, color=True, width=92)
        self.assertIn("\x1b[", mt_rich)
        self.assertNotIn("\x1b[38;2;", mt_rich)
        mt_stripped = self._strip_ansi(mt_rich)
        self.assertIn("90/128 unique shards", mt_stripped)
        self.assertIn("● mixed", mt_stripped)
        self.assertIn("○ uniform", mt_stripped)
        self.assertIn("█", mt_stripped)

        mt_narrow = render_plan(p_multi, color=True, width=64)
        self.assertNotIn("\x1b[", mt_narrow)
        self.assertNotIn("█", mt_narrow)
        self.assertIn("Shard pool:", mt_narrow)

    def test_error_boundary_json_parse_regex_allocator_and_thinking_guards(self) -> None:
        from utq import eval as utq_eval

        # 1. Missing required argument with --json emits valid JSON on stdout and exits 2
        rc_p, out_p, err_p = _run_cli_inproc(["verify", "--json"])
        self.assertEqual(rc_p, 2)
        self.assertEqual(err_p, "")
        parsed_p = json.loads(out_p)
        self.assertFalse(parsed_p["ok"])
        self.assertIn("error", parsed_p)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = root / "tiny_moe"
            _make_plan_checkpoint(mdir, n_layers=4)

            # 2. Malformed --offload-pattern regex with --json -> exit 2 JSON, zero traceback
            rc_rx, out_rx, err_rx = _run_cli_inproc([
                "plan", str(mdir), "--target-bpw", "3.0", "--offload-pattern", "(", "--json",
            ])
            self.assertEqual(rc_rx, 2)
            self.assertEqual(err_rx, "")
            self.assertNotIn("Traceback", out_rx)
            self.assertFalse(json.loads(out_rx)["ok"])

            # 3. Duplicate --targets rejected cleanly (never silently double-counted)
            rc_dup, out_dup, _ = _run_cli_inproc([
                "plan", str(mdir), "--targets", "3.0,3.0", "--targets-mode", "bpw", "--json",
            ])
            self.assertEqual(rc_dup, 1)
            j_dup = json.loads(out_dup)
            self.assertFalse(j_dup["ok"])
            self.assertIn("Duplicate", j_dup["error"])

            # 4. Negative / NaN --min-predicted-gain and non-finite --target-bpw rejected cleanly
            for bad_args in (
                ["plan", str(mdir), "--target-bpw", "3.0", "--min-predicted-gain", "-5", "--json"],
                ["plan", str(mdir), "--target-bpw", "3.0", "--min-predicted-gain", "nan", "--json"],
                ["plan", str(mdir), "--target-bpw", "inf", "--json"],
            ):
                rc_b, out_b, err_b = _run_cli_inproc(bad_args)
                self.assertIn(rc_b, (1, 2), f"Unexpected rc={rc_b} for {bad_args}")
                self.assertEqual(err_b, "")
                self.assertFalse(json.loads(out_b)["ok"])

            # 5. Explicit enable_thinking on a tokenizer that doesn't accept it MUST fail closed (ValueError)
            class _PlainTok:
                def apply_chat_template(self, messages: object, tokenize: bool = True, add_generation_prompt: bool = True) -> list[int]:
                    return [1, 2, 3]

            # Omitted (None) succeeds
            self.assertEqual(
                utq_eval._apply_chat_template_ids(
                    _PlainTok(), [{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=None
                ),
                [1, 2, 3],
            )
            # Explicit False or True fails closed
            with self.assertRaises(ValueError):
                utq_eval._apply_chat_template_ids(
                    _PlainTok(), [{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=False
                )
            with self.assertRaises(ValueError):
                utq_eval._apply_chat_template_ids(
                    _PlainTok(), [{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=True
                )


if __name__ == "__main__":
    unittest.main()
