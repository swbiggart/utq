# SPDX-License-Identifier: Apache-2.0
"""Fail-closed provenance and opt-in `--allow-cross-hessian` tests."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import tempfile
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(UTQ_ROOT / "python"), str(UTQ_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _local_ckpt_fixture import ROLES, build_synthetic_ecosystem, sha256_file  # noqa: E402
from utq._core.compat import shard_compat_fingerprint_from_header  # noqa: E402
from utq._core.paths import read_safetensors_header  # noqa: E402
from utq.cli import build_parser  # noqa: E402
from utq.index import mix_from_recipe  # noqa: E402
from utq.index._helpers import _mixed_hessian_fingerprint, _verify_source_provenance_symmetric  # noqa: E402
from utq.index._local_reuse import (  # noqa: E402
    verify_local_layer_declared_sources,
    verify_local_layer_provenance,
    verify_participating_sources_provenance,
)
from utq.index._tune_inputs import TuneConfig  # noqa: E402
from utq.pack import TensorWriteSpec, encode_u8_b64, write_aligned_safetensors_streaming  # noqa: E402


def _rewrite_source_shard(
    src_dir: pathlib.Path,
    src_entry: dict[str, object],
    lkey: str,
    *,
    meta_updates: dict[str, str | None] | None = None,
    flip_tensor: str | None = None,
) -> tuple[dict[str, object], int]:
    shards = src_entry["shards"]  # type: ignore[index]
    fn = shards[lkey]["filename"]
    sp = src_dir / fn
    hdr, dstart, _ = read_safetensors_header(sp)
    meta = dict(hdr.get("__metadata__", {}) or {})
    for k, v in (meta_updates or {}).items():
        if v is None:
            meta.pop(k, None)
        else:
            meta[k] = v
    specs = []
    flipped = False
    with sp.open("rb") as f:
        for k, v in sorted(hdr.items()):
            if k == "__metadata__":
                continue
            o0, o1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            f.seek(dstart + o0)
            data = bytearray(f.read(o1 - o0))
            if k == flip_tensor and data:
                data[0] ^= 0xFF
                flipped = True
            specs.append(TensorWriteSpec(k, str(v["dtype"]), list(v["shape"]), bytes(data)))
    assert (flip_tensor is None) or flipped, f"flip_tensor {flip_tensor!r} not found in {sp.name}"
    write_aligned_safetensors_streaming(sp, specs, metadata=meta)
    shards[lkey]["size_bytes"] = sp.stat().st_size
    shards[lkey]["sha256"] = sha256_file(sp)
    hdr_new, dstart_new, _ = read_safetensors_header(sp)
    return hdr_new, dstart_new


def _rewrite_local_shard(
    local_dir: pathlib.Path,
    filename: str,
    *,
    meta_updates: dict[str, str | None],
) -> str:
    sp = local_dir / filename
    hdr, dstart, _ = read_safetensors_header(sp)
    meta = dict(hdr.get("__metadata__", {}) or {})
    for k, v in meta_updates.items():
        if v is None:
            meta.pop(k, None)
        else:
            meta[k] = v
    specs = []
    with sp.open("rb") as f:
        for k, v in sorted(hdr.items()):
            if k == "__metadata__":
                continue
            o0, o1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            f.seek(dstart + o0)
            specs.append(TensorWriteSpec(k, str(v["dtype"]), list(v["shape"]), f.read(o1 - o0)))
    write_aligned_safetensors_streaming(sp, specs, metadata=meta)
    new_sha = sha256_file(sp)
    cfg_path = local_dir / "utq_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["shard_sha256"][filename] = new_sha
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return new_sha


def _recipe_from_eco(eco: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "utq.recipe.v1",
        "base_model": "org/SyntheticMoE",
        "base_manifest_sha256": eco["ov_base_sha"],
        "compat_fingerprint": eco["compat_fp"],
        "author": "tester",
        "granularity": "expert",
        "sources": {s["key"]: copy.deepcopy(s) for s in eco["index_doc"]["sources"]},  # type: ignore[index]
        "layers": {
            "0": {
                "mode": "per_expert",
                "num_experts": 4,
                "projections": {
                    r: {
                        "expert_bpw_x2_b64": encode_u8_b64([8, 6, 6, 6]),
                        "expert_codebook_id_b64": encode_u8_b64([2, 0, 0, 0]),
                    }
                    for r in ROLES
                },
            },
            "1": {"mode": "whole_layer", "source": "r6_cb0"},
        },
    }


def _hdr_with_meta(**meta: str) -> dict[str, object]:
    base = {
        "model_dir_name": "SyntheticMoE",
        "model_fingerprint": "f" * 16,
        "weight_content_fp": "1" * 16,
        "seed": "0",
        "layer_idx": "0",
        "scope": "all",
        "block_ldl": "8",
        "damp": "0.01",
        "shrink_alpha": "0.0",
        "warm_steps": "64",
        "used_hessian": "true",
        "cal_docs": "16",
        "cal_len": "128",
        "cal_file_sha256": "c" * 64,
        "cal_shuffle_seed": "0",
        "encoder_tag": "512dc5aeecf7",
        "hessian_fingerprint": "a" * 16,
    }
    base.update(meta)
    return {
        "__metadata__": base,
        "model.layers.0.mlp.gate_proj.trellis": {"dtype": "I32", "shape": [4, 1, 1, 24], "data_offsets": [0, 384]},
        "model.layers.0.mlp.gate_proj.scales": {"dtype": "F32", "shape": [4, 32], "data_offsets": [384, 896]},
        "model.layers.0.mlp.gate_proj.signs": {"dtype": "U32", "shape": [1], "data_offsets": [896, 900]},
    }


class CrossHessianTests(unittest.TestCase):
    def test_symmetric_helper_default_fails_and_opt_in_requires_used_hessian(self) -> None:
        h_a = _hdr_with_meta(hessian_fingerprint="aaaa1111bbbb2222", encoder_tag="c05597651ee3")
        h_b = _hdr_with_meta(hessian_fingerprint="cccc3333dddd4444", encoder_tag="bb31ea092f72")
        fp = shard_compat_fingerprint_from_header(h_a, ctx="test")
        hdrs = {"a": (h_a, 0), "b": (h_b, 0)}

        with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
            _verify_source_provenance_symmetric("0", ["a", "b"], hdrs, fp)

        out_ab = _verify_source_provenance_symmetric("0", ["a", "b"], hdrs, fp, allow_cross_hessian=True)
        out_ba = _verify_source_provenance_symmetric("0", ["b", "a"], hdrs, fp, allow_cross_hessian=True)
        expected = _mixed_hessian_fingerprint(["aaaa1111bbbb2222", "cccc3333dddd4444"])
        self.assertTrue(expected.startswith("mixed:") and len(expected) == 22)
        self.assertEqual(out_ab["hessian_fingerprint"], expected)
        self.assertEqual(out_ba["hessian_fingerprint"], expected)
        self.assertEqual(out_ab["encoder_tag"], "bb31ea092f72")

        # Presence asymmetry must still fail closed even with opt-in.
        h_missing = _hdr_with_meta()
        h_missing["__metadata__"].pop("hessian_fingerprint")  # type: ignore[union-attr]
        with self.assertRaisesRegex(ValueError, "missing from source"):
            _verify_source_provenance_symmetric(
                "0", ["a", "b"], {"a": (h_a, 0), "b": (h_missing, 0)}, fp, allow_cross_hessian=True,
            )

        # used_hessian != exact lowercase "true" must fail closed.
        for bad_uh in ("false", "", "True", "TRUE", " true ", "1"):
            h_bad = _hdr_with_meta(hessian_fingerprint="cccc3333dddd4444", used_hessian=bad_uh)
            with self.assertRaisesRegex(ValueError, "used_hessian"):
                _verify_source_provenance_symmetric(
                    "0", ["a", "b"], {"a": (h_a, 0), "b": (h_bad, 0)}, fp, allow_cross_hessian=True,
                )

        # Other provenance fields stay strictly fail-closed.
        for field, bad_val in (
            ("weight_content_fp", "9" * 16),
            ("cal_file_sha256", "d" * 64),
            ("encoder_tag", "metal_8af6e58e81e5"),
        ):
            h_bad = _hdr_with_meta(hessian_fingerprint="cccc3333dddd4444", **{field: bad_val})
            with self.assertRaises(ValueError):
                _verify_source_provenance_symmetric(
                    "0", ["a", "b"], {"a": (h_a, 0), "b": (h_bad, 0)}, fp, allow_cross_hessian=True,
                )

    def test_participating_and_local_provenance_helpers(self) -> None:
        h_a = _hdr_with_meta(hessian_fingerprint="1111111111111111")
        h_b = _hdr_with_meta(hessian_fingerprint="2222222222222222")
        fp = shard_compat_fingerprint_from_header(h_a, ctx="test")
        sources = {
            "a": {"shards": {"0": {"weight_content_fp": "1" * 16, "hessian_fingerprint": "1111111111111111"}}},
            "b": {"shards": {"0": {"weight_content_fp": "1" * 16, "hessian_fingerprint": "2222222222222222"}}},
        }
        hdrs = {"a": (h_a, 0), "b": (h_b, 0)}
        with self.assertRaisesRegex(ValueError, "conflicting hessian_fingerprint"):
            verify_participating_sources_provenance("0", ["a", "b"], sources, hdrs)

        agreed = verify_participating_sources_provenance("0", ["a", "b"], sources, hdrs, allow_cross_hessian=True)
        self.assertEqual(
            agreed["hessian_fingerprint"],
            _mixed_hessian_fingerprint(["1111111111111111", "2222222222222222"]),
        )

        # Same-source header vs declared mismatch stays fail-closed even with opt-in.
        bad_sources = copy.deepcopy(sources)
        bad_sources["a"]["shards"]["0"]["hessian_fingerprint"] = "9999999999999999"
        with self.assertRaisesRegex(ValueError, "!= declared"):
            verify_participating_sources_provenance("0", ["a", "b"], bad_sources, hdrs, allow_cross_hessian=True)

        # Declared-only and local-vs-source helpers.
        lp = pathlib.Path("/nonexistent/local.safetensors")
        with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
            verify_local_layer_declared_sources(lp, h_a, "0", sources, fp)
        verify_local_layer_declared_sources(lp, h_a, "0", sources, fp, allow_cross_hessian=True)

        with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
            verify_local_layer_provenance(lp, h_a, "0", fp, hdrs)
        verify_local_layer_provenance(lp, h_a, "0", fp, hdrs, allow_cross_hessian=True)

        h_false = _hdr_with_meta(hessian_fingerprint="2222222222222222", used_hessian="false")
        with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
            verify_local_layer_provenance(
                lp, h_a, "0", fp, {"a": (h_a, 0), "b": (h_false, 0)}, allow_cross_hessian=True,
            )

    def test_mix_from_recipe_end_to_end_and_sign_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root)
            rec = _recipe_from_eco(eco)
            src_a = rec["sources"]["r6_cb0"]  # type: ignore[index]
            src_b = rec["sources"]["r8_cb2"]  # type: ignore[index]
            hfp_a, hfp_b = "aaaa000011112222", "bbbb333344445555"
            _rewrite_source_shard(
                pathlib.Path(src_a["local_dir"]), src_a, "0",
                meta_updates={"hessian_fingerprint": hfp_a, "used_hessian": "true", "encoder_tag": "c05597651ee3"},
            )
            _rewrite_source_shard(
                pathlib.Path(src_a["local_dir"]), src_a, "1",
                meta_updates={"used_hessian": "true", "encoder_tag": "c05597651ee3"},
            )
            _rewrite_source_shard(
                pathlib.Path(src_b["local_dir"]), src_b, "0",
                meta_updates={"hessian_fingerprint": hfp_b, "used_hessian": "true", "encoder_tag": "bb31ea092f72"},
            )
            for s, enc_tag in ((src_a, "c05597651ee3"), (src_b, "bb31ea092f72")):
                s["shards"]["0"].pop("hessian_fingerprint", None)
                s["shards"]["0"]["encoder_tag"] = enc_tag
            src_a["shards"]["1"]["encoder_tag"] = "c05597651ee3"

            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(rec, root / "out_default", finalize=False, no_tui=True, quiet=True)

            out_ok = root / "out_ok"
            res = mix_from_recipe(
                rec, out_ok, finalize=False, no_tui=True, quiet=True, allow_cross_hessian=True,
            )
            self.assertTrue(res["ok"])
            hdr_out, _, _ = read_safetensors_header(out_ok / src_a["shards"]["0"]["filename"])
            self.assertEqual(
                hdr_out["__metadata__"]["hessian_fingerprint"],
                _mixed_hessian_fingerprint([hfp_a, hfp_b]),
            )

            # Default-mode resume must refuse opt-in state and mixed: shards independently.
            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(rec, out_ok, finalize=False, no_tui=True, quiet=True)
            state_path = out_ok / "utq_mix_state.json"
            state_doc = json.loads(state_path.read_text(encoding="utf-8"))
            for by_layer in state_doc.values():
                if isinstance(by_layer, dict) and isinstance(by_layer.get("0"), dict):
                    self.assertTrue(by_layer["0"].pop("allow_cross_hessian", False))
            state_path.write_text(json.dumps(state_doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(rec, out_ok, finalize=False, no_tui=True, quiet=True)
            res_resume = mix_from_recipe(
                rec, out_ok, finalize=False, no_tui=True, quiet=True, allow_cross_hessian=True,
            )
            self.assertEqual(res_resume["skipped_verified"], 2)

            # Sign mismatch must still fail closed even when allow_cross_hessian=True.
            rec_sign = copy.deepcopy(rec)
            src_b2 = rec_sign["sources"]["r8_cb2"]  # type: ignore[index]
            _rewrite_source_shard(
                pathlib.Path(src_b2["local_dir"]), src_b2, "0",
                flip_tensor="model.layers.0.mlp.experts.gate_proj.signs",
            )
            with self.assertRaisesRegex(ValueError, "sign"):
                mix_from_recipe(
                    rec_sign, root / "out_bad_signs", finalize=False, no_tui=True, quiet=True,
                    allow_cross_hessian=True,
                )

    def test_legacy_local_shard_used_hessian_false_rejects_mixed_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pairs = {0: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES}}
            eco = build_synthetic_ecosystem(root, local_pairs=pairs)
            local_dir = pathlib.Path(eco["local_dir"])
            l0_fn = "model-utq-L000.safetensors"
            _rewrite_local_shard(
                local_dir, l0_fn,
                meta_updates={
                    "hessian_fingerprint": None,
                    "used_hessian": "false",
                    "mix_recipe_sha256": "a" * 64,
                    "targets_json": None,
                    "hessian_mode": None,
                },
            )
            l1_sha = _rewrite_local_shard(
                local_dir, "model-utq-L001.safetensors",
                meta_updates={"used_hessian": "false"},
            )
            rec = _recipe_from_eco(eco)
            rec["layers"]["1"] = {"mode": "whole_layer", "source": "r4_cb0"}  # type: ignore[index]
            rec["expert_hashes_sha256"] = eco["sidecar_sha"]
            src_r4 = rec["sources"]["r4_cb0"]  # type: ignore[index]
            _rewrite_source_shard(
                pathlib.Path(src_r4["local_dir"]), src_r4, "1",
                meta_updates={"used_hessian": "false"},
            )
            self.assertEqual(src_r4["shards"]["1"]["sha256"], l1_sha)
            rec["sources"]["r6_cb0"]["shards"]["0"]["hessian_fingerprint"] = "aaaa000011112222"  # type: ignore[index]
            rec["sources"]["r8_cb2"]["shards"]["0"]["hessian_fingerprint"] = "bbbb333344445555"  # type: ignore[index]
            with self.assertRaisesRegex(ValueError, "mixed hessian_fingerprint requires used_hessian"):
                mix_from_recipe(
                    rec, root / "out_p21",
                    local_checkpoint_dir=local_dir,
                    expert_hashes_path=eco["sidecar_path"],
                    finalize=True, no_tui=True, quiet=True, allow_cross_hessian=True,
                )

    def test_stale_local_mixed_label_overridden_by_agreed_sources(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pairs = {0: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES}}
            eco = build_synthetic_ecosystem(root, local_pairs=pairs)
            local_dir = pathlib.Path(eco["local_dir"])
            _rewrite_local_shard(
                local_dir, "model-utq-L000.safetensors",
                meta_updates={"hessian_fingerprint": "mixed:deadbeef12345678", "used_hessian": "true"},
            )
            l1_sha = _rewrite_local_shard(
                local_dir, "model-utq-L001.safetensors",
                meta_updates={"hessian_fingerprint": "aaaa000011112222", "used_hessian": "true"},
            )
            rec = _recipe_from_eco(eco)
            rec["layers"]["1"] = {"mode": "whole_layer", "source": "r4_cb0"}  # type: ignore[index]
            rec["expert_hashes_sha256"] = eco["sidecar_sha"]
            src_r4 = rec["sources"]["r4_cb0"]  # type: ignore[index]
            src_a = rec["sources"]["r6_cb0"]  # type: ignore[index]
            src_b = rec["sources"]["r8_cb2"]  # type: ignore[index]
            _rewrite_source_shard(
                pathlib.Path(src_r4["local_dir"]), src_r4, "1",
                meta_updates={"hessian_fingerprint": "aaaa000011112222", "used_hessian": "true"},
            )
            self.assertEqual(src_r4["shards"]["1"]["sha256"], l1_sha)
            src_a["shards"]["0"]["hessian_fingerprint"] = "aaaa000011112222"
            src_b["shards"]["0"]["hessian_fingerprint"] = "aaaa000011112222"
            out_dir = root / "out_p33"
            res = mix_from_recipe(
                rec, out_dir,
                local_checkpoint_dir=local_dir,
                expert_hashes_path=eco["sidecar_path"],
                finalize=True, no_tui=True, quiet=True, allow_cross_hessian=True,
            )
            self.assertTrue(res["ok"])
            hdr_out, _, _ = read_safetensors_header(out_dir / "model-utq-L000.safetensors")
            self.assertEqual(hdr_out["__metadata__"]["hessian_fingerprint"], "aaaa000011112222")

    def test_cli_flags_and_tune_config_default(self) -> None:
        parser = build_parser()
        a_recipe = parser.parse_args(["mix", "--recipe", "r.json", "-o", "out", "--allow-cross-hessian"])
        self.assertTrue(a_recipe.allow_cross_hessian)
        a_idx = parser.parse_args(
            ["mix", "--index", "i.json", "--target-gib", "12", "-o", "out", "--allow-cross-hessian"]
        )
        self.assertTrue(a_idx.allow_cross_hessian)
        a_tune = parser.parse_args([
            "index", "tune", "--index", "i.json", "--base-dir", "b", "--xval", "x.jsonl",
            "--target-gib", "12", "--hard-vram-cap-gib", "12", "--dry-run", "--allow-cross-hessian",
        ])
        self.assertTrue(a_tune.allow_cross_hessian)
        cfg = TuneConfig(
            base_dir=pathlib.Path("b"), xval=pathlib.Path("x.jsonl"), target_gib=12.0, hard_vram_cap_gib=12.0,
        )
        self.assertFalse(cfg.allow_cross_hessian)


if __name__ == "__main__":
    unittest.main()
