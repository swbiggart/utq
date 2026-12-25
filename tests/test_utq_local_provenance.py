# SPDX-License-Identifier: Apache-2.0
"""Fail-closed provenance, identity, sidecar tamper, TOCTOU, and strict HTTP 206 tests."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
UTQ_TESTS = str(UTQ_ROOT / "tests")
for _p in (UTQ_PY, UTQ_TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _local_ckpt_fixture import (  # noqa: E402
    ROLES,
    RangeTestServer,
    build_synthetic_ecosystem,
    sha256_file,
)
from utq._core.paths import read_safetensors_header, write_json_atomic  # noqa: E402
from utq.index import mix_from_recipe  # noqa: E402
from utq.index._local_reuse import load_expert_hash_sidecar  # noqa: E402
from utq.pack import TensorWriteSpec, encode_u8_b64, verify_utq_dir, write_aligned_safetensors_streaming  # noqa: E402


def _k2_recipe(eco: dict[str, object], *, include_sidecar_sha: bool = True) -> dict[str, object]:
    rec: dict[str, object] = {
        "schema_version": "utq.recipe.v1",
        "base_model": "org/SyntheticMoE",
        "base_manifest_sha256": eco["ov_base_sha"],
        "compat_fingerprint": eco["compat_fp"],
        "author": "tester",
        "granularity": "expert",
        "sources": {s["key"]: s for s in eco["index_doc"]["sources"]},  # type: ignore[index]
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
    if include_sidecar_sha:
        rec["expert_hashes_sha256"] = eco["sidecar_sha"]
    return rec


def _rewrite_shard_meta(
    local_dir: pathlib.Path,
    shard_name: str,
    *,
    meta_updates: dict[str, str | None] | None = None,
    flip_tensor_byte: str | None = None,
) -> None:
    sp = local_dir / shard_name
    hdr, dstart, _ = read_safetensors_header(sp)
    meta = dict(hdr.get("__metadata__", {}))
    for k, v in (meta_updates or {}).items():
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
            data = bytearray(f.read(o1 - o0))
            if k == flip_tensor_byte and data:
                data[0] ^= 0xFF
            specs.append(TensorWriteSpec(k, str(v["dtype"]), list(v["shape"]), bytes(data)))
    write_aligned_safetensors_streaming(sp, specs, metadata=meta)
    cfg = json.loads((local_dir / "utq_config.json").read_text())
    new_sha = sha256_file(sp)
    cfg["shard_sha256"][shard_name] = new_sha
    lid = str(int(shard_name.split("L")[-1].split(".")[0]))
    if lid in cfg.get("layers", {}):
        cfg["layers"][lid]["sha256"] = new_sha
    write_json_atomic(local_dir / "utq_config.json", cfg)


class TestLocalCheckpointProvenance(unittest.TestCase):
    def test_absent_sidecar_fails_closed_on_mixed_local_shards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_prov_noside_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 2), (8, 2), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=True, source_kind="hf")
            recipe = _k2_recipe(eco)
            out_dir = root / "out_noside"
            with RangeTestServer(eco["src_dirs"]) as srv:
                res = mix_from_recipe(
                    recipe, out_dir,
                    local_checkpoint_dir=eco["local_dir"],
                    url_resolver=srv.url_resolver,
                    _api=srv.make_mock_api(),
                )
            self.assertEqual(res["reused_experts"], 0)
            self.assertGreater(res["unproven_experts"], 0)
            self.assertGreater(res["local_shared_bytes"], 0)
            self.assertGreater(res["local_dense_bytes"], 0)
            # Confirm hessian_fingerprint was preserved through reconstruction!
            out_hdr, _, _ = read_safetensors_header(out_dir / "model-utq-L000.safetensors")
            self.assertEqual(out_hdr["__metadata__"].get("hessian_fingerprint"), "h" * 16)
            verify_utq_dir(out_dir, strict_align=True, verify_hashes=True)

    def test_wrong_missing_or_conflicting_base_compat_and_nested_config_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_prov_badid_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root)
            rec = _k2_recipe(eco)

            # 1. Wrong compat_fingerprint
            with self.assertRaisesRegex(ValueError, "compat_fingerprint"):
                mix_from_recipe(
                    dict(rec, compat_fingerprint="b" * 64), root / "o1", local_checkpoint_dir=eco["local_dir"]
                )

            # 2. Wrong base_manifest_sha256
            with self.assertRaisesRegex(ValueError, "base_manifest_sha256"):
                mix_from_recipe(
                    dict(rec, base_manifest_sha256="c" * 64), root / "o2", local_checkpoint_dir=eco["local_dir"]
                )

            # 3. Missing base_manifest_sha256 (must fail closed, never skip check!)
            rec_no_base = {k: v for k, v in rec.items() if k != "base_manifest_sha256"}
            with self.assertRaisesRegex(ValueError, "base_manifest_sha256"):
                mix_from_recipe(rec_no_base, root / "o3", local_checkpoint_dir=eco["local_dir"])

            # 4. Conflicting explicit base_manifest_sha256 override vs recipe
            with self.assertRaisesRegex(ValueError, "(?i)disagrees|mismatch|conflict"):
                mix_from_recipe(
                    rec, root / "o4", local_checkpoint_dir=eco["local_dir"], base_manifest_sha256="d" * 64
                )

            # 5. Nested config.json checks: num_experts, hidden_size, moe_intermediate_size, num_hidden_layers
            cfg_p = eco["local_dir"] / "config.json"
            orig_cfg = json.loads(cfg_p.read_text())
            for field, bad_val, err_pat in (
                ("num_experts", 8, "num_experts"),
                ("num_experts", True, "num_experts"),
                ("hidden_size", 127, "hidden_size"),
                ("hidden_size", 256, "hidden_size"),
                ("moe_intermediate_size", 127, "moe_intermediate_size"),
                ("num_hidden_layers", 1, "num_hidden_layers"),
            ):
                bad_cfg = json.loads(json.dumps(orig_cfg))
                bad_cfg["text_config"][field] = bad_val
                write_json_atomic(cfg_p, bad_cfg)
                with self.assertRaisesRegex(ValueError, err_pat):
                    mix_from_recipe(rec, root / f"oc_{field}", local_checkpoint_dir=eco["local_dir"])
            write_json_atomic(cfg_p, orig_cfg)

    def test_scale_byte_mutation_rejected_by_sidecar_and_fetched_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_prov_scale_") as td:
            root = pathlib.Path(td)
            local_pairs = {
                0: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(6, 0), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }
            eco = build_synthetic_ecosystem(root, local_pairs=local_pairs, with_dense=False)
            l0_p = eco["local_dir"] / "model-utq-L000.safetensors"
            hdr, dstart, _ = read_safetensors_header(l0_p)
            sc_key = "model.layers.0.mlp.experts.gate_proj.scales"
            raw = bytearray(l0_p.read_bytes())
            raw[dstart + int(hdr[sc_key]["data_offsets"][0])] ^= 0x01
            l0_p.write_bytes(bytes(raw))
            cfg = json.loads((eco["local_dir"] / "utq_config.json").read_text())
            new_sha = sha256_file(l0_p)
            cfg["shard_sha256"][l0_p.name] = new_sha
            cfg["layers"]["0"]["sha256"] = new_sha
            write_json_atomic(eco["local_dir"] / "utq_config.json", cfg)

            res = mix_from_recipe(
                _k2_recipe(eco), root / "out_mut",
                local_checkpoint_dir=eco["local_dir"],
                expert_hashes_path=eco["sidecar_path"],
            )
            self.assertEqual(res["unproven_experts"], 1)
            self.assertEqual(res["reused_experts"], 23)
            verify_utq_dir(root / "out_mut", strict_align=True, verify_hashes=True)

    def test_mismatched_encoder_tag_hessian_and_signs_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_prov_meta_") as td:
            root = pathlib.Path(td)
            # 1. Mismatched encoder_tag
            eco1 = build_synthetic_ecosystem(root / "enc", with_dense=False)
            _rewrite_shard_meta(
                eco1["local_dir"], "model-utq-L000.safetensors", meta_updates={"encoder_tag": "deadbeef1234"}
            )
            with self.assertRaisesRegex(ValueError, "encoder_tag|inconsistent"):
                mix_from_recipe(_k2_recipe(eco1), root / "out_enc", local_checkpoint_dir=eco1["local_dir"])

            # 2. Mismatched AND asymmetric missing hessian_fingerprint
            eco2 = build_synthetic_ecosystem(root / "hfp", with_dense=False)
            _rewrite_shard_meta(
                eco2["local_dir"], "model-utq-L000.safetensors", meta_updates={"hessian_fingerprint": None}
            )
            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(_k2_recipe(eco2), root / "out_hfp", local_checkpoint_dir=eco2["local_dir"])

            # 3. Mutated signs tensor rejected
            eco3 = build_synthetic_ecosystem(root / "signs", with_dense=False)
            _rewrite_shard_meta(
                eco3["local_dir"], "model-utq-L000.safetensors",
                flip_tensor_byte="model.layers.0.mlp.experts.gate_proj.signs",
            )
            with self.assertRaisesRegex(ValueError, "signs mismatch"):
                mix_from_recipe(_k2_recipe(eco3), root / "out_signs", local_checkpoint_dir=eco3["local_dir"])

            # 4. Legacy index omitting declared encoder_tag/hessian_fingerprint on 0-fetch layer
            # STILL checks source header and rejects changed provenance!
            local_pairs = {
                0: {r: [(8, 2), (6, 0), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(6, 0), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }
            eco4 = build_synthetic_ecosystem(root / "legacy0", local_pairs=local_pairs, with_dense=True)
            _rewrite_shard_meta(
                eco4["local_dir"], "model-utq-L000.safetensors", meta_updates={"hessian_fingerprint": "f" * 16}
            )
            _rewrite_shard_meta(
                eco4["local_dir"], "model-utq-L001.safetensors", meta_updates={"hessian_fingerprint": "f" * 16}
            )
            rec_legacy = _k2_recipe(eco4)
            for s in rec_legacy["sources"].values():  # type: ignore[union-attr]
                for sh in s["shards"].values():
                    sh["encoder_tag"] = "   "
                    sh["hessian_fingerprint"] = "  \t "
            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(
                    rec_legacy, root / "out_leg",
                    local_checkpoint_dir=eco4["local_dir"],
                    expert_hashes_path=eco4["sidecar_path"],
                )

            # 5. Partial-reuse layer: r6_cb0 fetches changed e1 while r8_cb2 is exclusively reused locally
            # with whitespace-only declared provenance -> must STILL probe r8_cb2 header and reject mismatch!
            part_local = {
                0: {r: [(8, 2), (8, 2), (6, 0), (6, 0)] for r in ROLES},
                1: {r: [(6, 0), (6, 0), (6, 0), (6, 0)] for r in ROLES},
            }
            eco5 = build_synthetic_ecosystem(root / "part5", local_pairs=part_local, with_dense=True)
            r8_sp = eco5["src_dirs"]["r8_cb2"] / "model-utq-L000.safetensors"
            old_r8_sha = sha256_file(r8_sp)
            r8_hdr, r8_dstart, _ = read_safetensors_header(r8_sp)
            r8_meta = dict(r8_hdr.get("__metadata__", {}))
            r8_meta["hessian_fingerprint"] = "e" * 16
            r8_specs = []
            with r8_sp.open("rb") as f:
                for k, v in sorted(r8_hdr.items()):
                    if k == "__metadata__":
                        continue
                    o0, o1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
                    f.seek(r8_dstart + o0)
                    r8_specs.append(TensorWriteSpec(k, str(v["dtype"]), list(v["shape"]), f.read(o1 - o0)))
            write_aligned_safetensors_streaming(r8_sp, r8_specs, metadata=r8_meta)
            new_r8_sha = sha256_file(r8_sp)
            # Rekey sidecar from old_r8_sha -> new_r8_sha so e0 in r8_cb2 is genuinely exclusively reused!
            from utq.index._local_base import inspect_local_checkpoint
            from utq.index._local_reuse import build_local_layer_read_plan, encode_expert_hash_sidecar

            old_tbl = load_expert_hash_sidecar(eco5["sidecar_path"])
            rekeyed_recs = [
                (new_r8_sha if s == old_r8_sha else s, p, e, r, c, d)
                for (s, p, e, r, c), d in old_tbl.items()
            ]
            rekeyed_sc = root / "part5_rekeyed.bin"
            rekeyed_sc.write_bytes(encode_expert_hash_sidecar(rekeyed_recs))
            rec_part = _k2_recipe(eco5)
            rec_part["expert_hashes_sha256"] = sha256_file(rekeyed_sc)
            r8_sh = rec_part["sources"]["r8_cb2"]["shards"]["0"]  # type: ignore[index]
            r8_sh["sha256"] = new_r8_sha
            r8_sh["size_bytes"] = r8_sp.stat().st_size
            r8_sh["hessian_fingerprint"] = "   "

            # Prove r8_cb2 is NOT in remote_by_dk (exclusively reused locally; only r6_cb0 fetched)!
            linfo5 = inspect_local_checkpoint(
                eco5["local_dir"], expected_compat_fp=eco5["compat_fp"],
                expected_overlay_base_sha=eco5["ov_base_sha"], expected_layers={"0", "1"},
            )
            role_to_pfx5 = {r: f"model.layers.0.mlp.experts.{r}" for r in ROLES}
            plan5 = build_local_layer_read_plan(
                linfo5, "0", rec_part["layers"]["0"], rec_part["sources"],  # type: ignore[index]
                expected_compat_fp=eco5["compat_fp"], role_to_pfx=role_to_pfx5,
                expert_hashes=load_expert_hash_sidecar(rekeyed_sc),
            )
            remote_dks5 = {dk for pp in plan5.projections.values() for dk in pp.remote_by_dk}
            self.assertEqual(remote_dks5, {"r6_cb0"})
            with self.assertRaisesRegex(ValueError, "hessian_fingerprint"):
                mix_from_recipe(
                    rec_part, root / "out_part5",
                    local_checkpoint_dir=eco5["local_dir"],
                    expert_hashes_path=rekeyed_sc,
                )

    def test_toctou_local_shard_mutation_during_assembly_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_prov_toctou_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, with_dense=False)
            l0_p = eco["local_dir"] / "model-utq-L000.safetensors"
            from utq.index._mix_shard import _read_local_slices as orig_read

            def _tamper_on_read(*args: object, **kwargs: object) -> object:
                res = orig_read(*args, **kwargs)  # type: ignore[arg-type]
                if kwargs.get("lkey") == "0":
                    raw = bytearray(l0_p.read_bytes())
                    raw[-1] ^= 0xAA
                    l0_p.write_bytes(bytes(raw))
                return res

            with mock.patch("utq.index._mix_shard._read_local_slices", side_effect=_tamper_on_read):
                with self.assertRaisesRegex(ValueError, "changed during assembly|digest mismatch"):
                    mix_from_recipe(_k2_recipe(eco), root / "out_toctou", local_checkpoint_dir=eco["local_dir"])

    def test_unpinned_corrupt_truncated_or_wrong_sha_sidecar_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_prov_side_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root)
            raw = eco["sidecar_path"].read_bytes()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_expert_hash_sidecar(raw, expected_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "magic"):
                load_expert_hash_sidecar(b"BADMAGIC" + raw[8:])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                load_expert_hash_sidecar(raw[:-5])
            with self.assertRaisesRegex(ValueError, "Trailing"):
                load_expert_hash_sidecar(raw + b"\x00")
            # Unpinned recipe (missing expert_hashes_sha256) refuses --expert-hashes!
            with self.assertRaisesRegex(ValueError, "unpinned"):
                mix_from_recipe(
                    _k2_recipe(eco, include_sidecar_sha=False), root / "out_unpin",
                    local_checkpoint_dir=eco["local_dir"], expert_hashes_path=eco["sidecar_path"],
                )

    def test_http_200_rejected_in_strict_partial_delta_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="utq_prov_200_") as td:
            root = pathlib.Path(td)
            eco = build_synthetic_ecosystem(root, source_kind="hf")
            with RangeTestServer(eco["src_dirs"], force_http_200=True) as srv:
                with self.assertRaisesRegex((OSError, ValueError), "HTTP 200"):
                    mix_from_recipe(
                        _k2_recipe(eco), root / "out_200",
                        local_checkpoint_dir=eco["local_dir"],
                        url_resolver=srv.url_resolver,
                        _api=srv.make_mock_api(),
                    )


if __name__ == "__main__":
    unittest.main()
