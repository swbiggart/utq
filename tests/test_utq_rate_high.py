# SPDX-License-Identifier: Apache-2.0
"""Feature gates and byte-preserving mixing across the original and high precision tiers."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from test_utq_joint_mix import _write_utq_layer_shard
from test_utq_rate_1p0 import _write_moe_source_shard, utq_decode_ref
from utq._core.paths import read_safetensors_header
from utq.encode.cuda import get_encoder_source_tag
from utq.index import build_utq_index, compute_source_stats, mix_from_recipe, plan_exact_per_expert_mix
from utq.pack import (
    UTQ_FEATURE_RATE_HIGH, default_codebook_for_bpw_x2, valid_bpw_codebook, validate_index_doc,
    verify_utq_dir, verify_utq_safetensors,
)


class HighPrecisionTests(unittest.TestCase):
    def test_generated_vectors_match_scalar_decoder(self):
        from conformance.generate_vectors import generate_all

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vectors = generate_all(root, rate_high=True)
            for row in vectors["positive"][16:24]:
                path = root / row["shard"]
                verify_utq_safetensors(path)
                hdr, raw = utq_decode_ref.validate_and_load_shard(path)
                cb = int(row["id"].split("_")[1][-1])
                args = raw["proj.trellis"], hdr["proj.trellis"]["shape"], raw["proj.scales"], cb
                decode = utq_decode_ref.decode_codes_and_wrot_bytes
                self.assertEqual(decode(*args, use_numpy=False), decode(*args))

    def test_shard_bounds_and_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model-utq-L000.safetensors"
            for r in range(12, 18):
                for high in (False, True):
                    _write_moe_source_shard(p, rate_x2=r, cb_id=2, n_dim=128,
                                            req_feats=[UTQ_FEATURE_RATE_HIGH] if high else [])
                    for verify in (verify_utq_safetensors, utq_decode_ref.validate_and_load_shard):
                        with self.subTest(r=r, high=high, reader=verify.__name__):
                            if r > 16 or high != (r >= 13):
                                with self.assertRaises(ValueError):
                                    verify(p)
                            else:
                                verify(p)
                if r <= 16:
                    self.assertEqual(default_codebook_for_bpw_x2(r), 2)
                    self.assertEqual([valid_bpw_codebook(r, c) for c in range(3)], [False, True, True])

    def test_index_mix_preserves_wheel_and_source_expert_bytes(self):
        for low, high in ((3, 13), (6, 14), (9, 15), (12, 16)):
            with self.subTest(high=high), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dirs = [root / "low", root / "high"]
                name = "model-utq-L000.safetensors"
                for d, r, tag in zip(dirs, (low, high), ("c05597651ee3", get_encoder_source_tag())):
                    d.mkdir()
                    _write_utq_layer_shard(d / name, layer_id=0, moe_rx2=r, moe_cb=default_codebook_for_bpw_x2(r),
                                           encoder_tag=tag)
                    compute_source_stats(d, base_model="org/Test")
                index = build_utq_index(dirs, out_path=root / "index.json", base_model="org/Test")
                self.assertEqual(index["required_features"], ["rate_high"])
                with self.assertRaisesRegex(ValueError, "rate_high"):
                    validate_index_doc(dict(index, required_features=[], index_sha256=None))
                sizes = [s["shards"]["0"]["size_bytes"] for s in index["sources"]]
                recipe = plan_exact_per_expert_mix(index, target_bytes=sum(sizes) // 2 + 64, tie_mode="gud", max_k=2)
                out = root / "out"
                mix_from_recipe(recipe, out, finalize=True, base_manifest_sha256="1" * 64, no_tui=True, quiet=True)
                verify_utq_dir(out, verify_hashes=True)
                hdr, start, _ = read_safetensors_header(out / name)
                self.assertEqual(hdr["__metadata__"]["encoder_tag"], get_encoder_source_tag())
                payload = (out / name).read_bytes()[start:]
                prefix = "model.layers.0.mlp.experts.gate_proj."
                rates = payload[slice(*hdr[prefix + "expert_bpw_x2"]["data_offsets"])]
                self.assertEqual(sorted(rates), [low, high])
                data = payload[slice(*hdr[prefix + "trellis_flat"]["data_offsets"])]
                self.assertEqual(data, b"".join(bytes([r]) * (16 * 4 * r * 4) for r in rates))
                cfg = out / "utq_config.json"
                doc = json.loads(cfg.read_text())
                doc["required_features"].remove("rate_high")
                cfg.write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "rate_high"):
                    verify_utq_dir(out)
