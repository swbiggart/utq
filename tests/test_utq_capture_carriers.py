# SPDX-License-Identifier: Apache-2.0
"""CPU checks for dense carriers and bounded calibration capture."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from utq.calibrate import CalibrationConfig, hessians, runner
from utq.calibrate.discovery import _iter_layer_linear_groups
from utq.cli import build_parser
from utq._core.compat import shard_compat_fingerprint_from_header
from utq.index._carrier import _check_carrier_compatibility
from utq.index._exact_budget import compute_layer_shard_overheads, resolve_dense_carrier_overheads
from utq.sequential.progress import deterministic_execution


class CarrierTests(unittest.TestCase):
    def test_carrier_geometry(self):
        meta = dict(
            scope="dense",
            layer_idx="2",
            model_fingerprint="a",
            weight_content_fp="weights",
            encoder_tag="enc",
            seed="4",
            dtype="BF16",
            layout="canonical",
        )
        dense = {
            "__metadata__": meta,
            "d.trellis": {"shape": [2, 2, 16], "dtype": "U32"},
            "d.scales": {"shape": [64], "dtype": "F32"},
        }
        donor = {
            "__metadata__": dict(meta, scope="experts"),
            "e.trellis": {"shape": [8, 2, 2, 16], "dtype": "U32"},
            "e.scales": {"shape": [8, 64], "dtype": "F32"},
        }
        self.assertNotEqual(shard_compat_fingerprint_from_header(dense), shard_compat_fingerprint_from_header(donor))
        _check_carrier_compatibility(dense, donor, "carrier", "2")
        for shard, key in ((dense, "d.trellis"), (donor, "e.scales")):
            with patch.dict(shard[key], dtype="I8"), self.assertRaisesRegex(ValueError, "tensor dtype"):
                _check_carrier_compatibility(dense, donor, "carrier", "2")
        both = {**donor, **dense, "__metadata__": dict(meta, scope="all")}
        _check_carrier_compatibility(both, donor, "carrier", "2")
        # Legacy scope='all' carriers may pair with an experts donor from another encoder_tag.
        _check_carrier_compatibility(
            {**both, "__metadata__": dict(meta, scope="all", encoder_tag="other_enc")}, donor, "carrier", "2"
        )
        for key in (
            "seed",
            "model_fingerprint",
            "base_weights_fingerprint",
            "encoder_tag",
            "weight_content_fp",
            "layer_idx",
            "layout",
            "dtype",
            "bit_order",
            "scope",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _check_carrier_compatibility(
                    {**dense, "__metadata__": dict(meta, **{key: "123"})}, donor, "carrier", "2"
                )
        with self.assertRaises(ValueError):
            _check_carrier_compatibility(dict(both, **{"e.scales": {"shape": [8, 16]}}), donor, "carrier", "2")
        with self.assertRaises(ValueError):
            _check_carrier_compatibility({**both, "__metadata__": meta}, donor, "carrier", "2")

    def test_carrier_budget(self):
        import json
        from _local_ckpt_fixture import K_DIM, N_CB, N_DIM, N_RT, ROLES, UNIT_BYTES, build_synthetic_ecosystem
        from utq.index import mix_from_recipe, plan_exact_per_expert_mix
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "carrier.safetensors"
            size = 18 << 20
            with path.open("wb") as f:
                f.truncate(size)
            # Stats-fallback path for a remote donor (shared gate/up signs + down signs + scales + 16384B pad).
            sources = [
                {
                    "source_kind": "remote",
                    "shards": {"2": {"filename": path.name, "gu_signs_shared": True}},
                }
            ] * 2
            stats = {
                "s0": {
                    "layers": {
                        "2": {
                            "projections": {
                                r: {"shape": [64, 128, 128]} for r in ROLES
                            }
                        }
                    }
                }
            }
            hdr = {"d.trellis": dict(shape=[32, 16, 16], data_offsets=[0, 1024])}
            with patch("utq.index._exact_budget.read_safetensors_header", return_value=(hdr, 0, 0)):
                ov_dense = resolve_dense_carrier_overheads(
                    root, ["2"], sources, stats, ["s0"], {"2": ROLES}
                )
            expected_meta = (3 * 64 * 128 * 4) + (2 * 64 * (128 // 32) * 4) + 16384
            self.assertEqual(ov_dense, {"2": size + expected_meta})
            # When routed 4D tensors are already present, subtract them without adding donor meta.
            routed = 123456
            hdr["e.trellis"] = dict(shape=[2, 32, 16, 16], data_offsets=[1024, 1024 + routed])
            with patch("utq.index._exact_budget.read_safetensors_header", return_value=(hdr, 0, 0)):
                ov_all = resolve_dense_carrier_overheads(
                    root, ["2"], sources, stats, ["s0"], {"2": ROLES}
                )
            self.assertEqual(ov_all, {"2": size - routed})
            _, base, extra = compute_layer_shard_overheads(
                sources=sources,
                common_layers=["2"],
                e_by_layer={"2": 64},
                step_bytes_lr={"2": (1, 2, 3)},
                bpw_x2s=[4, 6],
                roles_by_layer={"2": ROLES},
                layer_projs_fn=None,
                source_keys=["s0"],
                moe_only_overhead=False,
                carrier_ov_by_layer=ov_all,
            )
            self.assertEqual(base, ov_all)
            self.assertEqual(extra, {"2": [0, 0]})

            # Real plan-then-build check with a scope='dense' carrier paired with scope='experts' donors (E=64, rows=128).
            eco = build_synthetic_ecosystem(root / "eco", n_layers=2, n_experts=64)
            carrier_dir = root / "dense_carrier"
            carrier_dir.mkdir()
            src0_dir = Path(eco["index_doc"]["sources"][0]["local_dir"])
            for lid in range(2):
                fn = f"model-utq-L{lid:03d}.safetensors"
                from utq._core.paths import read_safetensors_header

                dhdr, _, _ = read_safetensors_header(src0_dir / fn)
                dmeta = dict(dhdr["__metadata__"])
                dpfx = f"model.layers.{lid}.self_attn.q_proj"
                dmeta.update(
                    scope="dense",
                    bpw_x2="4",
                    codebook_id="0",
                    bpw_x2_map_json=json.dumps({dpfx: 4}, separators=(",", ":")),
                    codebook_map_json=json.dumps({dpfx: 0}, separators=(",", ":")),
                    signs_alias_json="{}",
                    orig_shapes_json=json.dumps({dpfx: [N_DIM, K_DIM]}, separators=(",", ":")),
                )
                dspecs = [
                    TensorWriteSpec(f"{dpfx}.trellis", "U32", [N_RT, N_CB, 16], bytes(UNIT_BYTES * 4)),
                    TensorWriteSpec(f"{dpfx}.scales", "F32", [N_DIM], bytes(N_DIM * 4)),
                    TensorWriteSpec(f"{dpfx}.signs", "U32", [K_DIM // 32], bytes((K_DIM // 32) * 4)),
                ]
                write_aligned_safetensors_streaming(carrier_dir / fn, dspecs, metadata=dmeta)
            # Pick a tight mid-spread budget (bytes) so the planner must pack close to the cap.
            ov_local = resolve_dense_carrier_overheads(
                carrier_dir,
                ["0", "1"],
                eco["index_doc"]["sources"],
                eco["index_doc"]["source_stats"],
                [s["key"] for s in eco["index_doc"]["sources"]],
                {"0": ROLES, "1": ROLES},
            )
            assert ov_local is not None
            target_bytes = sum(ov_local.values()) + (2 * 3 * 64 * UNIT_BYTES * 6)
            recipe = plan_exact_per_expert_mix(
                eco["index_doc"],
                target_bytes=target_bytes,
                dense_carrier_dir=carrier_dir,
                max_k=2,
            )
            out_dir = root / "mixed_out"
            mix_from_recipe(
                recipe,
                out_dir,
                dense_carrier_dir=carrier_dir,
                finalize=False,
            )
            actual_bytes = sum((out_dir / f"model-utq-L{lid:03d}.safetensors").stat().st_size for lid in range(2))
            self.assertLessEqual(actual_bytes, target_bytes)

            # 34 dense projections crossing a 16 KiB header boundary still fit within target_bytes.
            c30_dir = root / "dense_carrier_30"
            c30_dir.mkdir()
            for lid in range(2):
                fn = f"model-utq-L{lid:03d}.safetensors"
                from utq._core.paths import read_safetensors_header

                dhdr, _, _ = read_safetensors_header(src0_dir / fn)
                dmeta = dict(dhdr["__metadata__"])
                rmap, cmap, omap, dspecs = {}, {}, {}, []
                for pi in range(34):
                    dpfx = f"model.layers.{lid}.self_attn.proj_{pi:02d}"
                    rmap[dpfx], cmap[dpfx], omap[dpfx] = 4, 0, [N_DIM, K_DIM]
                    dspecs.extend([
                        TensorWriteSpec(f"{dpfx}.trellis", "U32", [N_RT, N_CB, 16], bytes(UNIT_BYTES * 4)),
                        TensorWriteSpec(f"{dpfx}.scales", "F32", [N_DIM], bytes(N_DIM * 4)),
                        TensorWriteSpec(f"{dpfx}.signs", "U32", [K_DIM // 32], bytes((K_DIM // 32) * 4)),
                    ])
                dmeta.update(
                    scope="dense", bpw_x2="4", codebook_id="0",
                    bpw_x2_map_json=json.dumps(rmap, separators=(",", ":")),
                    codebook_map_json=json.dumps(cmap, separators=(",", ":")),
                    signs_alias_json="{}",
                    orig_shapes_json=json.dumps(omap, separators=(",", ":")),
                )
                write_aligned_safetensors_streaming(c30_dir / fn, dspecs, metadata=dmeta)
            ov_30 = resolve_dense_carrier_overheads(
                c30_dir, ["0", "1"], eco["index_doc"]["sources"], eco["index_doc"]["source_stats"],
                [s["key"] for s in eco["index_doc"]["sources"]], {"0": ROLES, "1": ROLES},
            )
            assert ov_30 is not None
            tgt_30 = sum(ov_30.values()) + (2 * 3 * 64 * UNIT_BYTES * 6)
            rec_30 = plan_exact_per_expert_mix(eco["index_doc"], target_bytes=tgt_30, dense_carrier_dir=c30_dir, max_k=2)
            out_30 = root / "mixed_out_30"
            mix_from_recipe(rec_30, out_30, dense_carrier_dir=c30_dir, finalize=False)
            self.assertLessEqual(
                sum((out_30 / f"model-utq-L{lid:03d}.safetensors").stat().st_size for lid in range(2)), tgt_30
            )

            # Mixed sign ownership: sources[0] shared, sources[1] non-shared -> takes max across sources.
            nonshared_dir = root / "donor_nonshared"
            nonshared_dir.mkdir()
            fn0 = "model-utq-L000.safetensors"
            from utq._core.paths import read_safetensors_header

            dh0, _, _ = read_safetensors_header(src0_dir / fn0)
            dm0 = dict(dh0["__metadata__"], signs_alias_json="{}")
            ns_specs = []
            for role in ROLES:
                rpfx = f"model.layers.0.mlp.experts.{role}"
                ns_specs.extend([
                    TensorWriteSpec(f"{rpfx}.trellis", "U32", [64, N_RT, N_CB, 16], bytes(64 * UNIT_BYTES * 4)),
                    TensorWriteSpec(f"{rpfx}.scales", "F32", [64, N_DIM], bytes(64 * N_DIM * 4)),
                    TensorWriteSpec(f"{rpfx}.signs", "U32", [64, K_DIM // 32], bytes(64 * (K_DIM // 32) * 4)),
                ])
            write_aligned_safetensors_streaming(nonshared_dir / fn0, ns_specs, metadata=dm0)
            mix_srcs = [
                eco["index_doc"]["sources"][0],
                {"source_kind": "local", "local_dir": str(nonshared_dir), "shards": {"0": {"filename": fn0}}},
            ]
            ov_mix = resolve_dense_carrier_overheads(carrier_dir, ["0"], mix_srcs, {}, [], {})
            c0_size = (carrier_dir / fn0).stat().st_size
            expected_ns = (3 * 64 * N_DIM * 4) + (3 * 64 * (K_DIM // 32) * 4) + 16384
            self.assertEqual(ov_mix, {"0": c0_size + expected_ns})

    def test_remix_without_scale_factor_matches_encoder_shards(self):
        import json
        from _local_ckpt_fixture import K_DIM, N_CB, N_DIM, N_RT, UNIT_BYTES, build_synthetic_ecosystem
        from utq._core.paths import read_safetensors_header
        from utq.index import mix_from_recipe, plan_exact_per_expert_mix
        from utq.pack import TensorWriteSpec, write_aligned_safetensors_streaming

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eco = build_synthetic_ecosystem(root / "eco", n_layers=2, n_experts=8)
            # Strip scale_factor from source shards to match real encoder output.
            for src in eco["index_doc"]["sources"]:
                sdir = Path(src["local_dir"])
                for lid in range(2):
                    sp = sdir / f"model-utq-L{lid:03d}.safetensors"
                    hdr, dstart, _ = read_safetensors_header(sp)
                    meta = dict(hdr["__metadata__"])
                    meta.pop("scale_factor", None)
                    with sp.open("rb") as fh:
                        specs = []
                        for k, v in hdr.items():
                            if k == "__metadata__":
                                continue
                            fh.seek(dstart + v["data_offsets"][0])
                            specs.append(TensorWriteSpec(k, v["dtype"], v["shape"], fh.read(v["data_offsets"][1] - v["data_offsets"][0])))
                    write_aligned_safetensors_streaming(sp, specs, metadata=meta)
                    import hashlib
                    src["shards"][str(lid)]["sha256"] = hashlib.sha256(sp.read_bytes()).hexdigest()
            # Encoder-style scope='all' carrier without scale_factor.
            cdir = root / "enc_carrier"
            cdir.mkdir()
            src0_dir = Path(eco["index_doc"]["sources"][0]["local_dir"])
            for lid in range(2):
                sp = src0_dir / f"model-utq-L{lid:03d}.safetensors"
                hdr, dstart, _ = read_safetensors_header(sp)
                meta = dict(hdr["__metadata__"], scope="all")
                dpfx = f"model.layers.{lid}.self_attn.q_proj"
                rmap = json.loads(meta["bpw_x2_map_json"])
                cmap = json.loads(meta["codebook_map_json"])
                rmap[dpfx], cmap[dpfx] = 4, 0
                meta.update(bpw_x2_map_json=json.dumps(rmap, separators=(",", ":")), codebook_map_json=json.dumps(cmap, separators=(",", ":")))
                with sp.open("rb") as fh:
                    specs = [
                        TensorWriteSpec(k, v["dtype"], v["shape"], (fh.seek(dstart + v["data_offsets"][0]), fh.read(v["data_offsets"][1] - v["data_offsets"][0]))[1])
                        for k, v in hdr.items() if k != "__metadata__"
                    ]
                specs.extend([
                    TensorWriteSpec(f"{dpfx}.trellis", "U32", [N_RT, N_CB, 16], bytes(UNIT_BYTES * 4)),
                    TensorWriteSpec(f"{dpfx}.scales", "F32", [N_DIM], bytes(N_DIM * 4)),
                    TensorWriteSpec(f"{dpfx}.signs", "U32", [K_DIM // 32], bytes((K_DIM // 32) * 4)),
                ])
                write_aligned_safetensors_streaming(cdir / sp.name, specs, metadata=meta)
            rec1 = plan_exact_per_expert_mix(eco["index_doc"], target_gib=1.0, dense_carrier_dir=cdir, max_k=2)
            out1 = root / "mix1"
            mix_from_recipe(rec1, out1, dense_carrier_dir=cdir, finalize=False)
            # Re-mix using first mix output (which writes scale_factor="128.0") as --dense-carrier.
            rec2 = plan_exact_per_expert_mix(eco["index_doc"], target_gib=1.0, dense_carrier_dir=out1, max_k=2)
            mix_from_recipe(rec2, root / "mix2", dense_carrier_dir=out1, finalize=False)
            # Explicit mismatched scale_factor must still fail closed.
            bad_c = {"__metadata__": {"scale_factor": "128.0", "scope": "all", "layer_idx": "0", "model_fingerprint": "a", "encoder_tag": "e", "seed": "1", "dtype": "BF16", "layout": "c"}}
            bad_d = {"__metadata__": {"scale_factor": "64.0", "scope": "experts", "layer_idx": "0", "model_fingerprint": "a", "encoder_tag": "e", "seed": "1", "dtype": "BF16", "layout": "c"}}
            with self.assertRaisesRegex(ValueError, "scale_factor"):
                _check_carrier_compatibility(bad_c, bad_d, "carrier", "0")

    def test_dense_exclusion(self):
        proj = SimpleNamespace(weight=object())
        layer = SimpleNamespace(
            mlp=SimpleNamespace(experts=[object()], shared_expert=SimpleNamespace(down_proj=proj)),
            linear_attn=SimpleNamespace(in_proj_qkv=proj, out_proj=proj),
        )
        groups = _iter_layer_linear_groups(layer, "L", allow_moe=True, exclude_proj=("linear_attn.out_proj",))
        self.assertEqual({g[0] for g in groups}, {"L.linear_attn.in_proj_qkv", "L.mlp.shared_expert.down_proj"})

    def test_stage_one_layer_at_a_time(self):
        log = []

        class Acc:
            def __init__(self, i):
                self.lid = i

            def cpu(self):
                log.append(("stage", self.lid))
                return self

        def save(_dir, lid, *args, **kw):
            log.append(("save", lid))

        with patch.object(hessians, "save_moe_layer_hessian", save):
            hessians.persist_wave_hessians_only(
                Path("."),
                [0, 1],
                use_moe_on_layer={0: True, 1: True},
                moe_specs={i: SimpleNamespace(experts_pfx="e") for i in range(2)},
                H_cpu={},
                wave_linears={},
                **{name: {i: Acc(i) for i in range(2)} for name in ("moe_H_gu", "moe_H_dn", "moe_hits")},
            )
        self.assertEqual(log, [("stage", 0)] * 3 + [("save", 0)] + [("stage", 1)] * 3 + [("save", 1)])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU torch")
class CaptureTests(unittest.TestCase):
    def test_wave_forward_counts_and_hook_cleanup(self):
        import torch

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.o_proj = torch.nn.Linear(3, 3)
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return self.self_attn.o_proj(x)

        layers = [Block() for _ in range(3)]
        head = torch.nn.Identity()

        def model(input_ids, use_cache):
            x = input_ids
            for layer in layers:
                x = layer(x)
            return head(x)

        acc = hessians.LmHeadHessianAccumulator("head")
        waves = []
        with patch.object(runner, "capture_wave_hessians", wraps=runner.capture_wave_hessians) as capture:
            runner._run_calibration_waves(
                cfg=CalibrationConfig(Path("."), layers_per_wave=2, hessians_only=True),
                model=model,
                layers_mod=layers,
                layer_pfx="model.layers",
                target_layers=[0, 1, 2],
                use_moe_on_layer=dict.fromkeys(range(3), False),
                moe_specs={},
                moe_act_mode=0,
                moe_swiglu_limit=0,
                moe_linear_beta=0,
                cal_docs=[torch.ones(2, 3)] * 2,
                device=torch.device("cpu"),
                lm_mod=head,
                lm_head_acc=acc,
                on_wave=lambda wave, *_: waves.append(wave),
            )
        self.assertEqual(waves, [[0, 1], [2]])
        self.assertEqual([call.kwargs["lm_head_mod"] for call in capture.call_args_list], [None, head])
        self.assertTrue(all(not c.kwargs["stage_moe_to_cpu"] for c in capture.call_args_list))
        self.assertEqual([layer.calls for layer in layers], [4, 4, 2])
        self.assertEqual(acc.finalize()[1], 4)
        self.assertFalse(any(layer._forward_hooks for layer in layers))
        self.assertFalse(head._forward_hooks)

    def test_strict_algorithms(self):
        import torch

        args = build_parser().parse_args(
            [
                "calibrate",
                "m",
                "--dataset",
                "diverse",
                "--deterministic",
                "--hessians-only",
                "--save-hessians-dir",
                "h",
                "--gpus",
                "0,1,2",
            ]
        )
        self.assertTrue(args.deterministic)
        before = torch.are_deterministic_algorithms_enabled()
        draws = []
        for _ in range(2):
            with deterministic_execution(args.deterministic, seed=3):
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
                self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
                self.assertTrue(torch.backends.cudnn.deterministic)
                self.assertFalse(torch.backends.cudnn.benchmark)
                draws.append((random.random(), torch.rand(1).item()))
        self.assertEqual(draws[0], draws[1])
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), before)

    def test_run_calibration_enforces_determinism(self):
        import torch

        seen = {}

        def _fake_body(cfg):
            seen["det"] = torch.are_deterministic_algorithms_enabled()
            seen["warn"] = torch.is_deterministic_algorithms_warn_only_enabled()
            seen["cublas"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            return {"ok": True}

        cfg = CalibrationConfig(model_dir=Path("m"), deterministic=True, seed=7)
        with patch.object(runner, "_run_calibration_body", side_effect=_fake_body):
            self.assertEqual(runner.run_calibration(cfg), {"ok": True})
        self.assertEqual(seen, {"det": True, "warn": False, "cublas": ":4096:8"})
