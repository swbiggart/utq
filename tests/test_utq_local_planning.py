# SPDX-License-Identifier: Apache-2.0
"""Offline CLI, sidecar pinning, dry-run accounting, flat-carrier overhead, and `--minimize-diff` tests."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
UTQ_TESTS = str(UTQ_ROOT / "tests")
for _p in (UTQ_PY, UTQ_TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _local_ckpt_fixture import ROLES, UNIT_BYTES, build_synthetic_ecosystem  # noqa: E402
from utq._core.paths import write_json_atomic  # noqa: E402
from utq.cli import main as cli_main  # noqa: E402
from utq.index import mix_from_recipe, plan_exact_per_expert_mix  # noqa: E402
from utq.index._exact_budget import resolve_dense_carrier_overheads  # noqa: E402
from utq.index._local_reuse import load_expert_hash_sidecar  # noqa: E402
from utq.pack import encode_f16_b64, verify_utq_dir  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        rc = cli_main(argv)
    return rc, buf_out.getvalue(), buf_err.getvalue()


class TestLocalCheckpointPlanningAndCLI(unittest.TestCase):
    def test_cli_conflict_rejections_return_exit_2_with_json_envelope(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_cli_conf_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root)
            idx = str(eco["index_path"])
            loc = str(eco["local_dir"])
            out = str(root / "out")

            base = ["mix", "--index", idx, "--target-gib", "1"]
            rec_bad = ["mix", "--recipe", str(root / "fake.json"), "--local-checkpoint", loc]
            bad_invocations = [
                base + ["--local-checkpoint", loc, "--dense-carrier", loc, "-o", out, "--json"],
                base + ["--local-checkpoint", loc, "--base-dir", loc, "-o", out, "--json"],
                base + ["--local-checkpoint", loc, "--to-hf", "tester/repo", "--json"],
                base + ["--local-checkpoint", loc, "--no-finalize", "-o", out, "--json"],
                base + ["--minimize-diff", "-o", out, "--json"],
                base + ["--expert-hashes", str(eco["sidecar_path"]), "-o", out, "--json"],
                base + ["--local-checkpoint", loc, "--granularity", "layer", "--minimize-diff", "-o", out, "--json"],
                rec_bad + ["--minimize-diff", "-o", out, "--json"],
            ]
            for argv in bad_invocations:
                rc, stdout, _ = _run_cli(argv)
                self.assertEqual(rc, 2, f"Expected exit 2 for {argv}, got {rc}: {stdout}")
                env = json.loads(stdout)
                self.assertFalse(env["ok"])
                self.assertIn("error", env)

    def test_cli_one_shot_dry_run_sidecar_pinning_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_cli_1shot_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=True)
            out_dir = root / "out_1shot"
            sz_l0 = (eco["local_dir"] / "model-utq-L000.safetensors").stat().st_size
            target_b = 2 * sz_l0 + 18 * UNIT_BYTES

            # 1. Dry-run propagates expert_hashes_sha256 into recipe & writes nothing
            rc_dry, out_dry, _ = _run_cli([
                "mix", "--index", str(eco["index_path"]),
                "--local-checkpoint", str(eco["local_dir"]),
                "--expert-hashes", str(eco["sidecar_path"]),
                "--target-bytes", str(target_b), "--tie-mode", "gud", "--max-k", "2",
                "-o", str(out_dir), "--dry-run", "--json",
            ])
            self.assertEqual(rc_dry, 0, out_dry)
            self.assertFalse(out_dir.exists())
            dry_doc = json.loads(out_dry)
            self.assertEqual(dry_doc["plan"]["expert_hashes_sha256"], eco["sidecar_sha"])
            self.assertEqual(dry_doc["mix"]["packaging_mode"], "complete")

            # 2. Execution matches dry-run accounting
            rc_exec, out_exec, _ = _run_cli([
                "mix", "--index", str(eco["index_path"]),
                "--local-checkpoint", str(eco["local_dir"]),
                "--expert-hashes", str(eco["sidecar_path"]),
                "--target-bytes", str(target_b), "--tie-mode", "gud", "--max-k", "2",
                "-o", str(out_dir), "--json",
            ])
            self.assertEqual(rc_exec, 0, out_exec)
            exec_doc = json.loads(out_exec)
            for k in (
                "local_shared_bytes", "local_dense_bytes", "local_expert_bytes",
                "local_reused_bytes", "planned_remote_delta_bytes",
                "reused_experts", "changed_experts", "unproven_experts",
            ):
                self.assertEqual(dry_doc["mix"][k], exec_doc["mix"][k], f"Mismatch on {k}")
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

            # 3. Modified sidecar fails closed at CLI (pinned SHA mismatch!)
            tampered_sc = root / "tampered.bin"
            raw_sc = bytearray(eco["sidecar_path"].read_bytes())
            raw_sc[-1] ^= 0xFF
            tampered_sc.write_bytes(bytes(raw_sc))
            rc_bad, out_bad, _ = _run_cli([
                "mix", "--index", str(eco["index_path"]),
                "--local-checkpoint", str(eco["local_dir"]),
                "--expert-hashes", str(tampered_sc),
                "--target-bytes", str(target_b), "-o", str(root / "o_bad"), "--dry-run", "--json",
            ])
            self.assertNotEqual(rc_bad, 0)
            self.assertIn("SHA-256 mismatch", out_bad)

            # 4. Unpinned index (missing expert_hashes_sha256) refuses --expert-hashes at CLI!
            idx_unpin = {k: v for k, v in eco["index_doc"].items() if k != "expert_hashes_sha256"}
            idx_unpin_p = root / "unpinned_index.json"
            write_json_atomic(idx_unpin_p, idx_unpin)
            rc_unpin, out_unpin, _ = _run_cli([
                "mix", "--index", str(idx_unpin_p),
                "--local-checkpoint", str(eco["local_dir"]),
                "--expert-hashes", str(eco["sidecar_path"]),
                "--target-bytes", str(target_b), "-o", str(root / "o_unpin"), "--dry-run", "--json",
            ])
            self.assertNotEqual(rc_unpin, 0)
            self.assertIn("unpinned", out_unpin)

            # 5. Layer-granularity --local-checkpoint --expert-hashes propagates expert_hashes_sha256 cleanly!
            rc_lay, out_lay, _ = _run_cli([
                "mix", "--index", str(eco["index_path"]),
                "--local-checkpoint", str(eco["local_dir"]),
                "--expert-hashes", str(eco["sidecar_path"]),
                "--granularity", "layer", "--target-gib", "1",
                "-o", str(root / "o_lay"), "--dry-run", "--json",
            ])
            self.assertEqual(rc_lay, 0, out_lay)
            lay_doc = json.loads(out_lay)
            self.assertEqual(lay_doc["plan"]["expert_hashes_sha256"], eco["sidecar_sha"])

            # 6. Non-hex 64-char expert_hashes_sha256 rejected!
            idx_badhex = dict(eco["index_doc"], expert_hashes_sha256="z" * 64)
            with self.assertRaisesRegex(ValueError, "64-hex"):
                plan_exact_per_expert_mix(
                    idx_badhex, target_bytes=target_b, local_checkpoint_dir=eco["local_dir"],
                    expert_hashes_path=eco["sidecar_path"],
                )

    def test_minimize_diff_bounded_loss_zero_loss_and_negative_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_plan_mdiff_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 2), (8, 2), (4, 0), (4, 0)] for r in ROLES},
                1: {r: [(8, 2), (8, 2), (4, 0), (4, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(
                root / "two_tier", tiers=[(4, 0), (8, 2)], local_pairs=local_pairs, with_dense=False
            )
            idx_doc = json.loads(json.dumps(eco["index_doc"]))
            for sk, slays in idx_doc["source_stats"].items():
                rx2 = int(next(s["bpw_x2"] for s in idx_doc["sources"] if s["key"] == sk))
                for ldata in slays.values():
                    for pdata in ldata["projections"].values():
                        base_err = 1.0 / (rx2 * rx2)
                        pdata["h_err_f16_b64"] = encode_f16_b64([base_err * (1.0 + 0.002 * e) for e in range(4)])

            eh = load_expert_hash_sidecar(eco["sidecar_path"], expected_sha256=eco["sidecar_sha"])
            sz_l0 = (eco["local_dir"] / "model-utq-L000.safetensors").stat().st_size
            target_b = 2 * sz_l0 + 256

            for tie_mode in ("gu", "gud"):
                for max_k in (1, 2, 3):
                    rec_base = plan_exact_per_expert_mix(
                        idx_doc, target_bytes=target_b, tie_mode=tie_mode, max_k=max_k,
                        protect_early_layers=0, role_weights=dict.fromkeys(ROLES, 1.0),
                        local_checkpoint_dir=eco["local_dir"], minimize_diff=False,
                        expert_hashes_path=eco["sidecar_path"],
                    )
                    self.assertNotIn("minimize_diff", rec_base)

                    rec_md = plan_exact_per_expert_mix(
                        idx_doc, target_bytes=target_b, tie_mode=tie_mode, max_k=max_k,
                        protect_early_layers=0, role_weights=dict.fromkeys(ROLES, 1.0),
                        local_checkpoint_dir=eco["local_dir"], minimize_diff=True,
                        expert_hashes_path=eco["sidecar_path"],
                    )
                    md = rec_md["minimize_diff"]
                    self.assertTrue(md["enabled"])
                    self.assertLessEqual(md["loss_overhead_frac"], 0.005)
                    self.assertLessEqual(md["selected_delta_bytes"], md["base_delta_bytes"])
                    if max_k >= 2:
                        self.assertTrue(md["accepted"])
                        self.assertGreater(md["saved_delta_bytes"], 0)
                        self.assertEqual(md["selected_delta_bytes"], 0)

            # Negative guard: steeper gradient (> 0.5% loss) must refuse pass-2.
            idx_steep = json.loads(json.dumps(idx_doc))
            for sk, slays in idx_steep["source_stats"].items():
                rx2 = int(next(s["bpw_x2"] for s in idx_steep["sources"] if s["key"] == sk))
                for ldata in slays.values():
                    for pdata in ldata["projections"].values():
                        base_err = 1.0 / (rx2 * rx2)
                        pdata["h_err_f16_b64"] = encode_f16_b64([base_err * (1.0 + 0.5 * e) for e in range(4)])
            rec_s_base = plan_exact_per_expert_mix(
                idx_steep, target_bytes=target_b, tie_mode="gud", max_k=2,
                local_checkpoint_dir=eco["local_dir"], minimize_diff=False,
                expert_hashes_path=eco["sidecar_path"],
            )
            rec_s_md = plan_exact_per_expert_mix(
                idx_steep, target_bytes=target_b, tie_mode="gud", max_k=2,
                local_checkpoint_dir=eco["local_dir"], minimize_diff=True,
                expert_hashes_path=eco["sidecar_path"],
            )
            self.assertFalse(rec_s_md["minimize_diff"]["accepted"])
            self.assertEqual(rec_s_md["layers"], rec_s_base["layers"])

            # Direct zero-baseline-loss unit check on run_minimize_diff_pass:
            # exact 0.0 ceiling accepts a 0.0-loss delta reduction and rejects even a 1e-13 loss increase.
            from utq.index._local_base import inspect_local_checkpoint
            from utq.index._reuse_bias import run_minimize_diff_pass

            linfo = inspect_local_checkpoint(
                eco["local_dir"], expected_compat_fp=eco["compat_fp"],
                expected_overlay_base_sha=eco["ov_base_sha"], expected_layers={"0", "1"},
            )
            zero_losses = [[[0.0, 0.0] for _ in range(4)] for _ in range(2)]
            tiny_pos_losses = [[[0.0, 1e-13] for _ in range(4)] for _ in range(2)]
            base_tiers = [[0, 0, 1, 1], [0, 0, 1, 1]]  # opposite of local ([1,1,0,0])
            local_tiers = [[1, 1, 0, 0], [1, 1, 0, 0]]
            common_kw = dict(
                local_info=linfo, common_layers=["0", "1"], roles_by_layer={"0": ROLES, "1": ROLES},
                e_by_layer={"0": 4, "1": 4}, step_bytes_lr={"0": (UNIT_BYTES,) * 3, "1": (UNIT_BYTES,) * 3},
                scale_bytes_lr={"0": (512,) * 3, "1": (512,) * 3}, bpw_x2s=[4, 8], codebook_ids=[0, 2],
                sources_map={s["key"]: s for s in idx_doc["sources"]}, tie_mode="gud",
                base_unit_tiers=base_tiers, base_extra_bs=[0, 0],
                solve_fn=lambda _bl: (local_tiers, [0, 0]), expert_hashes=eh,
            )
            _, _, md_zero_ok = run_minimize_diff_pass(base_unit_losses=zero_losses, **common_kw)
            self.assertTrue(md_zero_ok["accepted"])
            self.assertEqual(md_zero_ok["loss_overhead_frac"], 0.0)
            self.assertEqual(md_zero_ok["selected_delta_bytes"], 0)

            # With base_loss == 0.0 (all on tier 0) and candidate having 1e-13 > 0.0 loss, must REFUSE!
            _, _, md_zero_refuse = run_minimize_diff_pass(
                base_unit_losses=tiny_pos_losses,
                **{**common_kw, "base_unit_tiers": [[0, 0, 0, 0], [0, 0, 0, 0]]},
            )
            self.assertFalse(md_zero_refuse["accepted"])

    def test_flat_layout_overhead_subtracts_trellis_flat_and_u8_tables(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_plan_flatov_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 2), (6, 0), (4, 0), (4, 0)] for r in ROLES},
                1: {r: [(6, 0), (6, 0), (4, 0), (4, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=True)
            eco_unif = build_synthetic_ecosystem(root / "u", with_dense=True)
            sources = eco["index_doc"]["sources"]
            skeys = [s["key"] for s in sources]
            roles_map = {"0": ROLES, "1": ROLES}

            ov_flat = resolve_dense_carrier_overheads(
                eco["local_dir"], ["0", "1"], sources, eco["index_doc"]["source_stats"], skeys, roles_map
            )
            ov_unif = resolve_dense_carrier_overheads(
                eco_unif["local_dir"], ["0", "1"], eco_unif["index_doc"]["sources"],
                eco_unif["index_doc"]["source_stats"], skeys, roles_map
            )
            assert ov_flat is not None and ov_unif is not None
            self.assertLess(abs(ov_flat["0"] - ov_unif["0"]), 32768)

    def test_local_checkpoint_plan_and_dry_run_suppress_overlay_component_warnings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_plan_nowarn_") as td:
            eco = build_synthetic_ecosystem(pathlib.Path(td), with_dense=True)
            idx_doc = dict(eco["index_doc"])
            idx_doc["base_components"] = {
                "ple": {
                    "default_variant": "nf4",
                    "variants": {"nf4": {"dtype": "nf4_gs64", "resident_bytes": 0, "resident_gib": 0.0}},
                },
                "mtp": {
                    "default_variant": "nf4",
                    "variants": {"nf4": {"dtype": "nf4_gs64", "resident_bytes": 1024, "resident_gib": 0.0001}},
                },
            }
            rec = plan_exact_per_expert_mix(
                idx_doc, target_bytes=200_000, tie_mode="gud", max_k=2, local_checkpoint_dir=eco["local_dir"]
            )
            self.assertNotIn("warnings", rec)
            dry = mix_from_recipe(rec, pathlib.Path(td) / "out", local_checkpoint_dir=eco["local_dir"], dry_run=True)
            self.assertNotIn("warnings", dry)

            # CLI `utq index plan --local-checkpoint` must not regenerate suppressed overlay warnings.
            idx_p = pathlib.Path(td) / "idx_nowarn.json"
            write_json_atomic(idx_p, idx_doc)
            rc, out_s, err_s = _run_cli([
                "index", "plan", "--index", str(idx_p),
                "--target-bytes", "200000", "--tie-mode", "gud", "--max-k", "2",
                "--local-checkpoint", str(eco["local_dir"]), "--json",
            ])
            self.assertEqual(rc, 0, err_s)
            self.assertNotIn("not materialized by overlay assembly", err_s)
            self.assertNotIn("warnings", json.loads(out_s))

            # Complete local mix packaged utq_recipe.json must also omit overlay-assembly warnings.
            out_dir = pathlib.Path(td) / "complete_out"
            mix_res = mix_from_recipe(rec, out_dir, local_checkpoint_dir=eco["local_dir"])
            self.assertTrue(mix_res["ok"])
            self.assertNotIn("warnings", mix_res)
            pkg_rec = json.loads((out_dir / "utq_recipe.json").read_text(encoding="utf-8"))
            self.assertNotIn("warnings", pkg_rec)


if __name__ == "__main__":
    unittest.main()
