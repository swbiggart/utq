# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for additive `1.0 bpw` (`rate_x2=2`, `cb=0`, feature `"rate_1p0"`)."""
from __future__ import annotations

import array
import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
UTQ_REF = str(UTQ_ROOT / "reference")
if UTQ_PY not in sys.path:
    sys.path.insert(0, UTQ_PY)
if UTQ_REF not in sys.path:
    sys.path.insert(0, UTQ_REF)

import utq_decode_ref  # noqa: E402
from utq._cli_util import CliUsageError  # noqa: E402
from utq.allocate import AllocUnit, ProjectionSpec, bpw_to_bpw_x2  # noqa: E402
from utq.cli.common import _strip_target_rate_modifiers, _validate_rate_spec_syntax  # noqa: E402
from utq.pack import (  # noqa: E402
    DEFAULT_CB_SCALE,
    UTQ_BIT_ORDER,
    UTQ_FEATURE_PER_EXPERT,
    UTQ_FEATURE_RATE_1P0,
    UTQ_KNOWN_FEATURES,
    UTQ_MIN_READER_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    default_codebook_for_bpw_x2,
    finalize_utq_dir,
    valid_bpw_codebook,
    verify_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)
from utq.pack.per_expert import pack_per_expert_moe_shard  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def _pack_branches_1p0(branches: list[int]) -> bytes:
    """Pack 256 1-bit branches LSB-first into 8 little-endian U32 words."""
    assert len(branches) == 256
    words = [0] * 8
    for i, b in enumerate(branches):
        if b & 1:
            words[i >> 5] |= 1 << (i & 31)
    return struct.pack("<8I", *words)


def _write_moe_source_shard(
    path: pathlib.Path,
    *,
    rate_x2: int,
    cb_id: int,
    e_dim: int = 4,
    n_dim: int = 32,
    k_dim: int = 128,
    fill_word: int = 0x13572468,
    req_feats: list[str] | None = None,
) -> None:
    nw = 4 * rate_x2
    n_rt, n_cb = n_dim // 32, k_dim // 8
    g_pfx = "model.layers.0.mlp.experts.gate_proj"
    u_pfx = "model.layers.0.mlp.experts.up_proj"
    d_pfx = "model.layers.0.mlp.experts.down_proj"
    su_gu = struct.pack(f"<{k_dim // 32}I", *[0x5A5A5A5A] * (k_dim // 32))
    su_dn = struct.pack(f"<{n_dim // 32}I", *[0xA5A5A5A5] * (n_dim // 32))
    # Use K=128 for down_proj as well (I=128, H=128) so K % 128 == 0 on all 3 projections.
    assert n_dim % 128 == 0 or (n_dim == 128 and k_dim == 128)
    specs: list[TensorWriteSpec] = []
    for idx, pfx in enumerate((g_pfx, u_pfx, d_pfx)):
        tw_vals = [((fill_word + idx * 0x10101 + i * 17) & 0xFFFFFFFF) for i in range(e_dim * n_rt * n_cb * nw)]
        sr_vals = [0.08 + 0.01 * (i % 7) for i in range(e_dim * n_dim)]
        specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [e_dim, n_rt, n_cb, nw], struct.pack(f"<{len(tw_vals)}I", *tw_vals)))
        specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [e_dim, n_dim], struct.pack(f"<{len(sr_vals)}f", *sr_vals)))
        if pfx == g_pfx:
            specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", [k_dim // 32], su_gu))
        elif pfx == d_pfx:
            specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", [n_dim // 32], su_dn))
    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": str(UTQ_MIN_READER_VERSION),
        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
        "bit_order": UTQ_BIT_ORDER,
        "bpw_x2": str(rate_x2),
        "codebook_id": str(cb_id),
        "bpw_x2_map_json": json.dumps({g_pfx: rate_x2, u_pfx: rate_x2, d_pfx: rate_x2}),
        "codebook_map_json": json.dumps({g_pfx: cb_id, u_pfx: cb_id, d_pfx: cb_id}),
        "signs_alias_json": json.dumps({u_pfx: f"{g_pfx}.signs"}),
        "kind_map_json": json.dumps({g_pfx: "moe", u_pfx: "moe", d_pfx: "moe"}),
        "model_fingerprint": "0123456789abcdef",
        "weight_content_fp": "fedcba9876543210",
        "layer_idx": "0",
        "seed": "1431589169",
    }
    if req_feats is not None:
        meta["required_features_json"] = json.dumps(req_feats)
    write_aligned_safetensors_streaming(path, specs, metadata=meta)


class TestUtqRate1p0(unittest.TestCase):
    def test_constants_codebook_and_cli_parsing(self) -> None:
        self.assertEqual(UTQ_FEATURE_RATE_1P0, "rate_1p0")
        self.assertIn(UTQ_FEATURE_RATE_1P0, UTQ_KNOWN_FEATURES)
        self.assertIn(UTQ_FEATURE_RATE_1P0, utq_decode_ref.UTQ_KNOWN_FEATURES)
        self.assertAlmostEqual(DEFAULT_CB_SCALE[2], 0.90, places=6)

        self.assertEqual(default_codebook_for_bpw_x2(2), 0)
        self.assertTrue(valid_bpw_codebook(2, 0))
        self.assertFalse(valid_bpw_codebook(2, 1))
        self.assertFalse(valid_bpw_codebook(2, 2))
        self.assertFalse(valid_bpw_codebook(1, 0))
        self.assertFalse(valid_bpw_codebook(0, 0))
        self.assertFalse(valid_bpw_codebook(17, 2))

        self.assertTrue(utq_decode_ref.valid_rate_cb(2, 0))
        self.assertFalse(utq_decode_ref.valid_rate_cb(2, 1))
        self.assertFalse(utq_decode_ref.valid_rate_cb(2, 2))
        self.assertFalse(utq_decode_ref.valid_rate_cb(1, 0))
        self.assertFalse(utq_decode_ref.valid_rate_cb(17, 2))

        with self.assertRaises(ValueError):
            default_codebook_for_bpw_x2(1)
        with self.assertRaises(ValueError):
            default_codebook_for_bpw_x2(17)

        # Allocate & CLI bpw parsers accept 1.0 bpw and reject < 1.0 or > 8.0
        from utq._core.shard import parse_bpw_map

        for raw in ("1", "1.0", "1.00", 1, 1.0):
            self.assertEqual(bpw_to_bpw_x2(raw), 2)
        self.assertEqual(parse_bpw_map("1.0", [0, 1]), {0: 2, 1: 2})
        self.assertEqual(parse_bpw_map("0-1:1.0,2:3.0", [0, 1, 2]), {0: 2, 1: 2, 2: 6})
        for bad in ("0.5", 0.5, "0", "8.5", 8.5):
            with self.assertRaises(ValueError):
                bpw_to_bpw_x2(bad)
        with self.assertRaises(ValueError):
            parse_bpw_map("0.5", [0, 1])

        _validate_rate_spec_syntax("1.0")
        _validate_rate_spec_syntax("0-3:1.0,4-7:2.5")
        base_k, mods = _strip_target_rate_modifiers("1.0:dense=2.0:lm_head=4.0")
        self.assertEqual(base_k, "1.0")
        self.assertEqual(mods, {"dense": 4, "lm_head": 8})
        with self.assertRaises(CliUsageError):
            _validate_rate_spec_syntax("0.5")
        with self.assertRaises(CliUsageError):
            _validate_rate_spec_syntax("0-1:0.5")

        # Geometry byte accounting at rate_x2=2 (nwords=8 -> 32 B/tile)
        ps = ProjectionSpec(0, "p", "gate_proj", "moe", E=4, N=64, K=128, su_group="gu")
        self.assertEqual(ps.trellis_bytes(2), 4 * 2 * 16 * 8 * 4)
        au = AllocUnit("L0", 0, [ps], base_overhead_bytes=ps.srow_bytes() + ps.su_bytes(), sensitivity=1.0, rx2=2)
        self.assertEqual(au.total_bytes(), au.base_overhead_bytes + ps.trellis_bytes(2))

    def test_ring_wraparound_and_ref_decode_exact(self) -> None:
        luts = utq_decode_ref.load_canonical_luts()
        lut0 = luts[0]
        # Deterministic 256-bit branch sequence across 16 tiles (32x128)
        n_rt, n_cb = 1, 16
        all_tw = bytearray()
        expected_q = array.array("b", [0]) * (32 * 128)
        rng = 0x13579BDF
        for cb in range(n_cb):
            branches = []
            for _ in range(256):
                rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
                branches.append((rng >> 16) & 1)
            tw_tile = _pack_branches_1p0(branches)
            all_tw.extend(tw_tile)
            last_w = struct.unpack_from("<I", tw_tile, 7 * 4)[0]
            cur = (last_w >> 16) & 0xFFFF
            for i in range(256):
                cur = ((cur >> 1) | (branches[i] << 15)) & 0xFFFF
                h = ((cur * UTQ_MUL_CONST) & 0xFFFFFFFF) >> 25
                lane, q = i >> 3, i & 7
                expected_q[lane * 128 + cb * 8 + q] = lut0[h]
            # Tail-biting closure check
            self.assertEqual(cur, (last_w >> 16) & 0xFFFF)

        sr_b = struct.pack("<32f", *[0.125 + 0.01 * r for r in range(32)])
        q_std, w_std = utq_decode_ref.decode_codes_and_wrot_bytes(
            bytes(all_tw), [n_rt, n_cb, 8], sr_b, 0, luts=luts, use_numpy=False
        )
        self.assertEqual(q_std, expected_q.tobytes())
        if utq_decode_ref._np is not None:
            q_np, w_np = utq_decode_ref.decode_codes_and_wrot_bytes(
                bytes(all_tw), [n_rt, n_cb, 8], sr_b, 0, luts=luts, use_numpy=True
            )
            self.assertEqual(q_np, q_std)
            self.assertEqual(w_np, w_std)

        # Invalid (rate_x2=2, cb_id!=0) rejected by reference decoder
        for bad_cb in (1, 2):
            with self.assertRaises(ValueError):
                utq_decode_ref.decode_codes_and_wrot_bytes(
                    bytes(all_tw), [n_rt, n_cb, 8], sr_b, bad_cb, luts=luts, use_numpy=False
                )

        # Torch decoder cross-check when installed
        if HAS_TORCH:
            import torch
            from utq.decode import dequantize_utq_tensor

            tw_t = torch.frombuffer(bytearray(all_tw), dtype=torch.uint32).reshape(n_rt, n_cb, 8)
            sr_t = torch.frombuffer(bytearray(sr_b), dtype=torch.float32).reshape(32)
            su_b = struct.pack("<4I", 0x12345678, 0x9ABCDEF0, 0x0F0F0F0F, 0xA5A5A5A5)
            su_t = torch.frombuffer(bytearray(su_b), dtype=torch.uint32).reshape(4)
            w_pt = dequantize_utq_tensor(tw_t, sr_t, su_t, cb_id=0, device="cpu")
            x_list = [((i % 11) - 5) * 0.1 for i in range(128)]
            y_ref = utq_decode_ref.ref_matvec_f64(
                bytes(all_tw), [n_rt, n_cb, 8], sr_b, su_b, [4], 0, x_list, luts=luts, use_numpy=False
            )
            y_pt = (w_pt @ torch.tensor(x_list, dtype=torch.float32)).tolist()
            for g, e in zip(y_pt, y_ref):
                self.assertAlmostEqual(g, e, delta=1e-4 + 1e-4 * abs(e))
            for bad_cb in (1, 2):
                with self.assertRaises(ValueError):
                    dequantize_utq_tensor(tw_t, sr_t, su_t, cb_id=bad_cb, device="cpu")

    def test_feature_emission_only_when_rate_1p0_used(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # A. 1.0 bpw directory -> emits "rate_1p0" in utq_config.json (and config.json in complete mode)
            d1 = root / "dir_1p0"
            d1.mkdir()
            _write_moe_source_shard(
                d1 / "model-utq-L000.safetensors",
                rate_x2=2,
                cb_id=0,
                n_dim=128,
                k_dim=128,
                req_feats=["lsb_ring", "packed_1bit_u32_signs", UTQ_FEATURE_RATE_1P0],
            )
            finalize_utq_dir(
                d1,
                expected_layers=[0],
                require_license=False,
                base_revision="sha256:0123456789abcdef",
                extra_config={"base_manifest_sha256": "0" * 64},
            )
            cfg1 = json.loads((d1 / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg1["min_reader_version"], 1)
            self.assertIn(UTQ_FEATURE_RATE_1P0, cfg1["required_features"])
            verify_utq_dir(d1, strict_utq=True)

            # B. 1.5 bpw directory -> MUST NOT emit "rate_1p0" (100% utq 0.1.x compat!)
            d15 = root / "dir_1p5"
            d15.mkdir()
            _write_moe_source_shard(
                d15 / "model-utq-L000.safetensors",
                rate_x2=3,
                cb_id=0,
                n_dim=128,
                k_dim=128,
            )
            finalize_utq_dir(
                d15,
                expected_layers=[0],
                require_license=False,
                base_revision="sha256:0123456789abcdef",
                extra_config={"base_manifest_sha256": "0" * 64},
            )
            cfg15 = json.loads((d15 / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg15["min_reader_version"], 1)
            self.assertNotIn(UTQ_FEATURE_RATE_1P0, cfg15["required_features"])
            verify_utq_dir(d15, strict_utq=True)

            # C. Complete-mode config.json quantization_config emits "rate_1p0" ONLY for rate_x2=2
            base_dir = root / "base_model"
            base_dir.mkdir()
            (base_dir / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1}), encoding="utf-8")
            (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [TensorWriteSpec("model.norm.weight", "F32", [16], struct.pack("<16f", *[1.0] * 16))],
            )
            for rx2 in (2, 3, 12, 13, 14, 15, 16):
                tag, expect_feat = f"complete_{rx2}", rx2 == 2
                features = [UTQ_FEATURE_RATE_1P0] if expect_feat else (["rate_high"] if rx2 >= 13 else [])
                cdir = root / tag
                cdir.mkdir()
                _write_moe_source_shard(
                    cdir / "model-utq-L000.safetensors",
                    rate_x2=rx2,
                    cb_id=default_codebook_for_bpw_x2(rx2),
                    n_dim=128,
                    k_dim=128,
                    req_feats=features,
                )
                # Clear synthetic provenance keys that don't match the minimal synthetic base checkpoint
                from utq.pack import read_safetensors_header

                hdr, dstart, _ = read_safetensors_header(cdir / "model-utq-L000.safetensors")
                meta = {k: v for k, v in hdr["__metadata__"].items() if k not in ("model_fingerprint", "weight_content_fp")}
                raw_payload = (cdir / "model-utq-L000.safetensors").read_bytes()[dstart:]
                specs = [
                    TensorWriteSpec(
                        k,
                        info["dtype"],
                        info["shape"],
                        raw_payload[info["data_offsets"][0] : info["data_offsets"][1]],
                    )
                    for k, info in hdr.items()
                    if k != "__metadata__"
                ]
                write_aligned_safetensors_streaming(cdir / "model-utq-L000.safetensors", specs, metadata=meta)
                finalize_utq_dir(cdir, expected_layers=[0], complete_from=base_dir, require_license=True)
                verify_utq_dir(cdir, strict_utq=True)
                qcfg = json.loads((cdir / "config.json").read_text(encoding="utf-8"))["quantization_config"]
                ucfg = json.loads((cdir / "utq_config.json").read_text(encoding="utf-8"))
                for filename, config in (("utq_config.json", ucfg), ("config.json", qcfg)):
                    self.assertEqual("rate_high" in config.get("required_features", []), rx2 >= 13)
                    path = cdir / filename
                    original = path.read_bytes()
                    config = dict(config)
                    config["required_features"] = [] if rx2 >= 13 else ["rate_high"]
                    payload = json.loads(original)
                    if filename == "config.json":
                        payload["quantization_config"] = config
                    else:
                        payload = config
                    path.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, "rate_high"):
                        verify_utq_dir(cdir)
                    path.write_bytes(original)
                if expect_feat:
                    self.assertIn(UTQ_FEATURE_RATE_1P0, qcfg.get("required_features", []))
                    self.assertIn(UTQ_FEATURE_RATE_1P0, ucfg["required_features"])
                else:
                    self.assertNotIn(UTQ_FEATURE_RATE_1P0, qcfg.get("required_features", []))
                    self.assertNotIn(UTQ_FEATURE_RATE_1P0, ucfg["required_features"])

    def test_per_expert_packing_with_rate_1p0_and_feature_gating(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            s2 = root / "src_r2.safetensors"
            s4 = root / "src_r4.safetensors"
            _write_moe_source_shard(s2, rate_x2=2, cb_id=0, e_dim=4, n_dim=128, k_dim=128, fill_word=0x11223344)
            _write_moe_source_shard(s4, rate_x2=4, cb_id=0, e_dim=4, n_dim=128, k_dim=128, fill_word=0x55667788)

            # Mixed per-expert shard using rate_x2=2 on experts 0,2 and rate_x2=4 on experts 1,3
            mix_dir = root / "mix_with_1p0"
            mix_dir.mkdir()
            mix_shard = mix_dir / "model-utq-L000.safetensors"
            res = pack_per_expert_moe_shard({2: s2, 4: s4}, [2, 4, 2, 4], mix_shard)
            self.assertEqual(res["avg_bpw"], 1.5)
            v = verify_utq_safetensors(mix_shard, strict_utq=True, strict_align=True)
            req = json.loads(v["metadata"]["required_features_json"])
            self.assertIn(UTQ_FEATURE_PER_EXPERT, req)
            self.assertIn(UTQ_FEATURE_RATE_1P0, req)

            finalize_utq_dir(
                mix_dir,
                expected_layers=[0],
                require_license=False,
                base_revision="sha256:0123456789abcdef",
                extra_config={"base_manifest_sha256": "0" * 64},
            )
            cfg_mix = json.loads((mix_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertIn(UTQ_FEATURE_PER_EXPERT, cfg_mix["required_features"])
            self.assertIn(UTQ_FEATURE_RATE_1P0, cfg_mix["required_features"])
            verify_utq_dir(mix_dir, strict_utq=True)

            # If source_shards includes 2 but NO expert actually selects 2 -> MUST NOT emit "rate_1p0"
            no1_shard = root / "mix_no_1p0.safetensors"
            pack_per_expert_moe_shard({2: s2, 4: s4}, [4, 4, 4, 4], no1_shard)
            v_no1 = verify_utq_safetensors(no1_shard, strict_utq=True, strict_align=True)
            req_no1 = json.loads(v_no1["metadata"]["required_features_json"])
            self.assertNotIn(UTQ_FEATURE_RATE_1P0, req_no1)
            self.assertNotIn(UTQ_FEATURE_PER_EXPERT, req_no1)

            if HAS_TORCH and HAS_SAFETENSORS:
                import torch
                from utq.decode import load_utq_shard_dequant

                w_s2 = load_utq_shard_dequant(s2, device="cpu")
                w_s4 = load_utq_shard_dequant(s4, device="cpu")
                w_mix = load_utq_shard_dequant(mix_shard, device="cpu")
                for pfx in w_mix:
                    self.assertTrue(torch.equal(w_mix[pfx][0], w_s2[pfx][0]))
                    self.assertTrue(torch.equal(w_mix[pfx][1], w_s4[pfx][1]))
                    self.assertTrue(torch.equal(w_mix[pfx][2], w_s2[pfx][2]))
                    self.assertTrue(torch.equal(w_mix[pfx][3], w_s4[pfx][3]))

    def test_reject_invalid_rate_1p0_codebooks_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for label, rx2, cid in (
                ("r2_cb1", 2, 1),
                ("r2_cb2", 2, 2),
                ("r1_cb0", 1, 0),
                ("r13_cb2", 13, 2),
            ):
                p = root / f"bad_{label}.safetensors"
                nw = 4 * rx2
                write_aligned_safetensors_streaming(
                    p,
                    [
                        TensorWriteSpec("proj.trellis", "U32", [1, 16, nw], b"\x11" * (16 * nw * 4)),
                        TensorWriteSpec("proj.scales", "F32", [32], struct.pack("<32f", *[0.1] * 32)),
                        TensorWriteSpec("proj.signs", "U32", [4], b"\x55" * 16),
                    ],
                    metadata={
                        "schema_version": "utq.v1",
                        "format": "utq.v1",
                        "format_version": "1",
                        "min_reader_version": "1",
                        "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                        "bit_order": UTQ_BIT_ORDER,
                        "bpw_x2": str(rx2),
                        "codebook_id": str(cid),
                    },
                )
                with self.assertRaises(ValueError, msg=f"verify_utq_safetensors failed to reject {label}"):
                    verify_utq_safetensors(p, strict_utq=True)
                with self.assertRaises(ValueError, msg=f"utq_decode_ref failed to reject {label}"):
                    utq_decode_ref.validate_and_load_shard(p)

    def test_conformance_manifest_includes_1p0_positive_and_negative_vectors(self) -> None:
        manifest = json.loads((UTQ_ROOT / "conformance" / "vectors" / "v1" / "manifest.json").read_text(encoding="utf-8"))
        pos_ids = {item["id"] for item in manifest["positive"]}
        neg_ids = {item["id"] for item in manifest["negative"]}
        self.assertIn("pair_cb0_r02", pos_ids)
        self.assertIn("neg_bpw_x2_1", neg_ids)
        self.assertIn("neg_invalid_pair_r2_cb1", neg_ids)
        self.assertIn("neg_invalid_pair_r2_cb2", neg_ids)
        self.assertNotIn("neg_bpw_x2_2", neg_ids)

    def test_equivalent_encoder_tag_group_fail_closed(self) -> None:
        from utq._core.compat import shard_compat_fingerprint_from_header
        from utq.index._helpers import _verify_source_provenance_symmetric
        from utq.pack import (
            canonical_equivalent_encoder_tag,
            check_cross_shard_metadata_consistency,
            encoder_tags_equivalent,
        )

        self.assertTrue(encoder_tags_equivalent(["180aba4c4653", "209d0f568086"]))
        self.assertEqual(canonical_equivalent_encoder_tag(["180aba4c4653", "209d0f568086"]), "209d0f568086")
        self.assertFalse(encoder_tags_equivalent(["180aba4c4653", "forged_tag"]))
        self.assertFalse(encoder_tags_equivalent(["209d0f568086", ""]))
        with self.assertRaises(ValueError):
            canonical_equivalent_encoder_tag(["180aba4c4653", "forged_tag"])
        with self.assertRaises(ValueError):
            canonical_equivalent_encoder_tag(["209d0f568086", ""])

        self.assertEqual(
            check_cross_shard_metadata_consistency(
                [("s1", {"encoder_tag": "180aba4c4653"}), ("s2", {"encoder_tag": "209d0f568086"})],
                ("encoder_tag",),
            ),
            [],
        )
        self.assertTrue(
            check_cross_shard_metadata_consistency(
                [("s1", {"encoder_tag": "180aba4c4653"}), ("s2", {"encoder_tag": "forged_tag"})],
                ("encoder_tag",),
            )
        )

        def _hdr(enc_tag: str) -> tuple[dict, int]:
            return (
                {
                    "__metadata__": {
                        "model_fingerprint": "f" * 64,
                        "weight_content_fp": "a" * 64,
                        "seed": "0x55545131",
                        "layer_idx": "0",
                        "encoder_tag": enc_tag,
                        "scope": "experts",
                    },
                    "model.layers.0.mlp.experts.gate_proj.trellis": {"dtype": "U32", "shape": [1, 1, 1, 8], "data_offsets": [0, 32]},
                },
                0,
            )

        h_old, h_new, h_bad = _hdr("180aba4c4653"), _hdr("209d0f568086"), _hdr("forged_tag")
        fp = shard_compat_fingerprint_from_header(h_old[0], ctx="test")
        shared = _verify_source_provenance_symmetric("0", ["r2_cb0", "r3_cb0"], {"r2_cb0": h_new, "r3_cb0": h_old}, fp)
        self.assertEqual(shared["encoder_tag"], "209d0f568086")
        with self.assertRaisesRegex(ValueError, "encoder_tag"):
            _verify_source_provenance_symmetric("0", ["r2_cb0", "r3_cb0"], {"r2_cb0": h_bad, "r3_cb0": h_old}, fp)

        from utq.pack.finalize_checks import _enforce_shard_metadata_consistency

        inferred = _enforce_shard_metadata_consistency([
            ("model-utq-L000.safetensors", {"encoder_tag": "209d0f568086"}, 0),
            ("model-utq-embed.safetensors", {"encoder_tag": "180aba4c4653"}, None),
        ])
        self.assertEqual(inferred["encoder_tag"], "209d0f568086")
        for bad_tag in ("forged_tag", ""):
            with self.assertRaisesRegex(ValueError, "encoder_tag"):
                _enforce_shard_metadata_consistency([
                    ("model-utq-L000.safetensors", {"encoder_tag": "209d0f568086"}, 0),
                    ("model-utq-embed.safetensors", {"encoder_tag": bad_tag}, None),
                ])

    def test_native_runtimes_allowlist_rate_1p0(self) -> None:
        cuda_src = (UTQ_ROOT / "kernels" / "cuda" / "utq_cuda_runtime.cu").read_text(encoding="utf-8")
        metal_src = (UTQ_ROOT / "kernels" / "metal" / "utq_metal_runtime.mm").read_text(encoding="utf-8")
        self.assertIn('item.str != "rate_1p0"', cuda_src)
        self.assertIn('[fs isEqualToString:@"rate_1p0"]', metal_src)

    def test_equivalent_encoder_tag_registry_is_non_circular(self) -> None:
        from utq._core.enc_common import (
            collect_encoder_provenance_files,
            cuda_encoder_source_tag,
            metal_encoder_source_tag,
        )
        from utq._core.env import temporary_env
        from utq.pack.constants import UTQ_EQUIVALENT_ENCODER_TAG_GROUPS, encoder_tags_equivalent

        pkg_dir = UTQ_ROOT / "python" / "utq"
        reg_path = (pkg_dir / "pack" / "equivalent_encoder_tags.json").resolve()
        for backend in ("cuda", "metal"):
            prov = {p.resolve() for p in collect_encoder_provenance_files(pkg_dir, backend=backend)}
            self.assertNotIn(reg_path, prov)
        with temporary_env({"UTQ_SCALE_REFIT": "1"}):
            c_tag = cuda_encoder_source_tag(pkg_dir, UTQ_ROOT)
            m_tag = metal_encoder_source_tag(pkg_dir, UTQ_ROOT)
        groups = UTQ_EQUIVALENT_ENCODER_TAG_GROUPS
        self.assertEqual((c_tag, m_tag), ("b54f96f3f3b6", "metal_049401700e1c"))
        self.assertEqual(len(groups), 3)
        for group, prior, previous, last, release, current in (
            (groups[1], "06690f57d415", "3b6aa7e69e72", "ed55de902003", "7ee658cfb9d0", c_tag),
            (groups[2], "metal_9c4152df5267", "metal_70f617b78418", "metal_8aac8fe2d36d", "metal_e7fff7fd1eb8", m_tag),
        ):
            self.assertNotIn(current, groups[0])
            self.assertEqual(group[:4], (prior, previous, last, release))
            self.assertEqual(group[-1], current)
        self.assertEqual(groups[1][4:-1], (
            "185d710a87e2", "c05597651ee3", "757f9a13464d", "d412b4dafd5c",
            "766eb8b1dd8c", "c57f348b3c70", "137edd42b440", "bb31ea092f72", "512dc5aeecf7",
            "93b2ca11d8d0", "b37ec0302f67", "8f44b5c7dd38", "0753d504fa62",
        ))
        self.assertEqual(groups[2][4:-1], (
            "metal_5f0a3ee9b97a", "metal_ac3c37db3f10", "metal_f69b13c16f0c", "metal_0ba69d858c6a", "metal_c4473a6e1f7e",
            "metal_8af6e58e81e5", "metal_ee00ca491ad5", "metal_66813f69d43f", "metal_a70e41eb30a1",
        ))
        self.assertFalse(encoder_tags_equivalent([c_tag, m_tag]))

    def test_empirical_1p0_custom_curve_and_per_backend_canonical_tag(self) -> None:
        from utq.allocate.planner import plan_allocation_from_headers
        from utq.allocate.sensitivity import EMPIRICAL_DISTORTION_CURVE, resolve_distortion_curve
        from utq.pack.constants import canonical_equivalent_encoder_tag

        self.assertIn(2, EMPIRICAL_DISTORTION_CURVE)
        self.assertEqual(EMPIRICAL_DISTORTION_CURVE[2], 10.5000)
        legacy_curve = {r: v for r, v in EMPIRICAL_DISTORTION_CURVE.items() if 3 <= r <= 12}
        self.assertEqual(set(resolve_distortion_curve(custom_curve=legacy_curve, min_rx2=3).keys()), set(range(3, 13)))
        with self.assertRaisesRegex(ValueError, "missing: \\[2\\]"):
            resolve_distortion_curve(custom_curve=legacy_curve, min_rx2=2)

        hdrs = {
            "model.layers.0.mlp.gate_up_proj.weight": ("BF16", [128, 256], 128 * 256 * 2),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [256, 128], 256 * 128 * 2),
        }
        plan = plan_allocation_from_headers(
            hdrs, "synth", target_bpw=1.5, min_bpw=1.0, max_bpw=4.0, distortion_curve="empirical", scope="dense"
        )
        self.assertEqual(plan["schema_version"], "utq.plan.v1")
        self.assertEqual(canonical_equivalent_encoder_tag(["692bc2f7981b", "metal_552a6ed66e88"]), "692bc2f7981b")
        self.assertEqual(canonical_equivalent_encoder_tag(["9a943af0416e", "metal_86db15daf1e8"]), "metal_86db15daf1e8")


if __name__ == "__main__":
    unittest.main()
