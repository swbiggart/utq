# SPDX-License-Identifier: Apache-2.0
"""Regression tests for joint Lagrangian aux-pair selection and encoder-tag equivalence."""
from __future__ import annotations

import itertools
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))

from tests.test_utq_joint_mix import EMPIRICAL_CURVE_1_6, _mk_index  # noqa: E402
from utq._core.enc_common import cuda_encoder_source_tag, metal_encoder_source_tag  # noqa: E402
from utq._core.env import temporary_env  # noqa: E402
from utq.index._exact_lagrangian import solve_lagrangian_items, solve_lagrangian_joint_aux  # noqa: E402
from utq.index._joint_solver import AuxDonorSpec, DenseDonorSpec, plan_joint_mix  # noqa: E402
from utq.pack.constants import UTQ_EQUIVALENT_ENCODER_TAG_GROUPS, encoder_tags_equivalent  # noqa: E402


def _eval_loss(
    losses: list[list[list[float]]],
    dense_items: list[list[tuple[int, float]]],
    aux_item: list[tuple[int, float]],
    ts: list[list[int]],
    picks: list[int],
    aux_idx: int,
) -> float:
    return (
        aux_item[aux_idx][1]
        + sum(item[p][1] for item, p in zip(dense_items, picks))
        + sum(row[t] for rows, ts_l in zip(losses, ts) for row, t in zip(rows, ts_l))
    )


class JointLagrangianTests(unittest.TestCase):
    def test_joint_aux_never_loses_to_single_fixed_aux_pair(self) -> None:
        n_layers, experts, unit = 6, 32, 65536
        rates = [2, 3, 4, 5, 6, 8, 10, 12]
        mults = [[2] * experts + [1] * experts for _ in range(n_layers)]
        losses = [
            [
                [(1.0 + 0.35 * (e / max(1, experts - 1)) + 0.08 * lid) * EMPIRICAL_CURVE_1_6[r] for r in rates]
                for e in range(2 * experts)
            ]
            for lid in range(n_layers)
        ]
        dense_items = [[(0, 6.0), (120 * unit, 2.0), (260 * unit, 0.0)] for _ in range(n_layers)]
        aux_pairs = [
            (0, 13.0), (80 * unit, 8.8), (140 * unit, 6.0),
            (220 * unit, 3.8), (290 * unit, 1.8), (370 * unit, 0.0),
        ]
        subsets = list(itertools.combinations(range(len(rates)), 2))
        seen_aux: set[int] = set()
        for cap_units in (1500, 3800, 4100, 4400, 4800, 5200, 5600, 6000):
            cap = cap_units * unit
            ts_j, picks_j, aux_j = solve_lagrangian_joint_aux(
                losses, mults, unit, rates, subsets, cap, "gu", True, dense_items, aux_pairs,
            )
            seen_aux.add(aux_j)
            loss_j = _eval_loss(losses, dense_items, aux_pairs, ts_j, picks_j, aux_j)
            for idx_a, aux_pair in enumerate(aux_pairs):
                try:
                    ts_1, picks_1 = solve_lagrangian_items(
                        losses, mults, unit, rates, None, subsets, cap, "gu", True, [*dense_items, [aux_pair]],
                    )
                except ValueError:
                    continue
                loss_1 = _eval_loss(losses, dense_items, [aux_pair], ts_1, picks_1[:-1], picks_1[-1])
                self.assertLessEqual(
                    loss_j, loss_1 + 1e-9,
                    f"cap={cap}: joint aux ({aux_j}) lost to fixed ({idx_a}): {loss_j} > {loss_1}",
                )
        self.assertGreaterEqual(len(seen_aux), 3, f"expected >= 3 aux transitions, got {sorted(seen_aux)}")

    def test_joint_aux_over_24_pairs_window(self) -> None:
        n_layers, experts, unit = 4, 16, 65536
        rates = [2, 4, 6, 8, 12]
        mults = [[2] * experts + [1] * experts for _ in range(n_layers)]
        losses = [
            [
                [(1.0 + 0.3 * (e / max(1, experts - 1)) + 0.1 * lid) * EMPIRICAL_CURVE_1_6[r] for r in rates]
                for e in range(2 * experts)
            ]
            for lid in range(n_layers)
        ]
        dense_items = [[(0, 4.0), (80 * unit, 1.5), (160 * unit, 0.0)] for _ in range(n_layers)]
        aux_pairs = [(i * 40 * unit, 27.0 * (1.0 - i / 27.0) ** 1.35) for i in range(28)]
        subsets = list(itertools.combinations(range(len(rates)), 2))
        seen_aux: set[int] = set()
        for cap_units in (1200, 1700, 2100, 2500, 2900, 3400):
            cap = cap_units * unit
            ts_j, picks_j, aux_j = solve_lagrangian_joint_aux(
                losses, mults, unit, rates, subsets, cap, "gu", True, dense_items, aux_pairs,
            )
            ts_j2, picks_j2, aux_j2 = solve_lagrangian_joint_aux(
                losses, mults, unit, rates, subsets, cap, "gu", True, dense_items, aux_pairs,
            )
            self.assertEqual((ts_j, picks_j, aux_j), (ts_j2, picks_j2, aux_j2))
            used = aux_pairs[aux_j][0] + sum(it[p][0] for it, p in zip(dense_items, picks_j))
            for ms, ts_l in zip(mults, ts_j):
                used += sum(m * (rates[t] - rates[0]) * unit for m, t in zip(ms, ts_l))
                if len(set(ts_l[:experts])) > 1:
                    used += 4 * experts
                if len(set(ts_l[experts:])) > 1:
                    used += 2 * experts
            self.assertLessEqual(used, cap)
            seen_aux.add(aux_j)
            loss_j = _eval_loss(losses, dense_items, aux_pairs, ts_j, picks_j, aux_j)
            ts_a, picks_a = solve_lagrangian_items(
                losses, mults, unit, rates, None, subsets, cap, "gu", True, [*dense_items, aux_pairs],
            )
            loss_a = _eval_loss(losses, dense_items, aux_pairs, ts_a, picks_a[:-1], picks_a[-1])
            self.assertLessEqual(loss_j, loss_a + 1e-9)
        self.assertGreaterEqual(len(seen_aux), 3, f"expected >= 3 aux transitions, got {sorted(seen_aux)}")

    def test_joint_aux_large_transition_window(self) -> None:
        n_layers, experts, unit = 40, 256, 65536
        tiers = [(r, 0 if r < 8 else 2) for r in range(2, 15)]
        idx = _mk_index(
            n_layers, experts, tiers,
            lambda _lid, e, _ri, rx2, _cb: (1.0 + e / 256.0) * EMPIRICAL_CURVE_1_6[rx2],
            unit=unit,
        )
        idx["required_features"] = ["rate_high"]
        dense = [
            DenseDonorSpec(f"dense-{r}", r, 2, {str(i): unit * (31 * r + r % 3) for i in range(n_layers)})
            for r in (9, 10, 11, 12, 14)
        ]
        embed = [AuxDonorSpec(f"e-{r}", r, 2, r * 4096 * unit, (14 - r) * 8.0) for r in (8, 10, 12)]
        lm_head = [AuxDonorSpec(f"h-{r}", r, 2, r * 4096 * unit, (14 - r) * 9.0) for r in (8, 10, 12)]
        rec12 = plan_joint_mix(
            idx, target_bytes=12 << 30, dense_donors=dense, embed_donors=embed, lm_head_donors=lm_head,
            tie_mode="gu", max_k=2,
        )
        rec16 = plan_joint_mix(
            idx, target_bytes=16 << 30, dense_donors=dense, embed_donors=embed, lm_head_donors=lm_head,
            tie_mode="gu", max_k=2,
        )
        rec16b = plan_joint_mix(
            idx, target_bytes=16 << 30, dense_donors=dense, embed_donors=embed, lm_head_donors=lm_head,
            tie_mode="gu", max_k=2,
        )
        for cap_gib, rec in ((12, rec12), (16, rec16)):
            self.assertEqual(rec["planner"], "joint_lagrangian")
            self.assertLessEqual(rec["joint_plan"]["total_bytes"], cap_gib << 30)
        self.assertEqual(rec16["recipe_sha256"], rec16b["recipe_sha256"])

    def test_bb31ea092f72_registered_and_active_tags_unchanged(self) -> None:
        self.assertTrue(
            encoder_tags_equivalent(
                ["c05597651ee3", "bb31ea092f72", "512dc5aeecf7", "8f44b5c7dd38", "0753d504fa62", "b54f96f3f3b6"]
            )
        )
        self.assertFalse(encoder_tags_equivalent(["bb31ea092f72", "metal_049401700e1c"]))
        cuda_grp = [g for g in UTQ_EQUIVALENT_ENCODER_TAG_GROUPS if "b54f96f3f3b6" in g]
        self.assertEqual(len(cuda_grp), 1)
        self.assertIn("bb31ea092f72", cuda_grp[0])
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        pkg_dir = repo_root / "python" / "utq"
        with temporary_env({"UTQ_SCALE_REFIT": "1"}):
            c_tag = cuda_encoder_source_tag(pkg_dir, repo_root)
            m_tag = metal_encoder_source_tag(pkg_dir, repo_root)
        self.assertEqual((c_tag, m_tag), ("b54f96f3f3b6", "metal_049401700e1c"))


if __name__ == "__main__":
    unittest.main()
