# SPDX-License-Identifier: Apache-2.0
"""FP8 PLE promotion guards, bounded row staging, and optional exact Metal checks."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from utq.mlx import ple_resident_fp8 as resident  # noqa: E402


class _Module(dict):
    def update(self, *args, **kwargs):
        raise AssertionError("Module.update only replaces existing parameters")

    def __getattr__(self, key):
        if key not in self:
            raise AttributeError(key)
        return self[key]


class Qwen4ExpNGramEmbedding(_Module):
    __module__ = resident._LANGUAGE

    def __call__(self, ids):
        return self.ngram_embedding(ids + self.offset)


class ShardedEmbedding(_Module):
    __module__ = resident._LANGUAGE

    def __call__(self, ids):
        raise IndexError("checked direct lookup")


class _Shard(SimpleNamespace):
    pass


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
class TestResidentFP8(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        self.raw = np.arange(88, dtype=np.uint8).reshape(11, 8)
        scale = np.array(.125, dtype=np.float32)
        shards = [
            _Shard(_scale=scale, _rows=a, num_embeddings=len(a), dims=8)
            for a in np.split(self.raw, (3, 5))
        ]
        self.table = ShardedEmbedding(
            shards=shards, dims=8, shard_offsets=(0, 3, 5, 11), shard_sizes=(3, 2, 6)
        )
        self.embedding = Qwen4ExpNGramEmbedding(ngram_embedding=self.table, offset=0)
        self.ple = SimpleNamespace(ple_embedding=self.embedding)
        self.model = SimpleNamespace(layers=[SimpleNamespace(ple=self.ple)])
        self.mx = SimpleNamespace(
            uint32=np.uint32, uint8=np.uint8, int64=np.int64, bfloat16="bf16",
            float32=np.float32, float16=np.float16, array=np.array, eval=lambda _: None,
            get_active_memory=lambda: 77, device_info=lambda: {"memory_size": 1 << 36},
        )

    def test_blocks_cover_uneven_shards_and_tail(self):
        blocks = resident._upload(self.mx, self.table, 4)
        self.assertEqual([block.shape for block in blocks], [(4, 2), (4, 2), (3, 2)])
        self.np.testing.assert_array_equal(self.np.concatenate(blocks).view("u1"), self.raw)

    def test_shared_scalar_and_offset_guards(self):
        def layout():
            return resident._layout(self.embedding, self.mx, _Shard)

        self.assertEqual(layout(), (88, (1 << 30) // 8))
        old = self.table.shards[1]._scale
        self.table.shards[1]._scale = old.copy()
        self.assertIsNone(layout())
        for scale in [self.np.array([1.0], dtype="f4"), self.np.array(2, dtype="i4")]:
            for shard in self.table.shards:
                shard._scale = scale
            self.assertIsNone(layout())
        for shard in self.table.shards:
            shard._scale = old
        self.table["shard_offsets"] = (0, 3, 6, 11)
        self.assertIsNone(layout())

    def test_parent_bypasses_host_lookup_only_for_internal_hashes(self):
        parent = resident._resident(self.embedding, lambda ids: ids * 2)
        parent["offset"] = 6
        self.assertEqual(parent(4), 20)
        self.assertIs(parent.ngram_embedding, self.table)
        with self.assertRaises(IndexError):
            parent.ngram_embedding(-1)
        self.assertEqual(self.embedding.offset, 0)

    def test_opt_in_and_guard_before_upload(self):
        with (
            mock.patch.dict(sys.modules, {"mlx_vlm": SimpleNamespace(__version__="0.8.5")}),
            mock.patch.object(resident, "_pkg", return_value=SimpleNamespace(_require_mlx=lambda: (self.mx, None))),
            mock.patch.object(resident, "_get_offloaded_fp8_ngram_embedding_cls", return_value=_Shard),
            mock.patch.object(resident, "resident_ple_mode") as mode,
            mock.patch.object(resident, "want_resident_ple") as guard,
            mock.patch.object(resident, "_make_gather") as gather,
        ):
            def install():
                return resident.install_resident_fp8_ple(self.model, extra_required_bytes=321)

            for mode.return_value in ["0", "auto"]:
                self.assertEqual(install(), 0)
            guard.assert_not_called()
            mode.return_value = "1"
            guard.side_effect = MemoryError("swap")
            with self.assertRaises(MemoryError):
                install()
            guard.assert_called_once_with(
                "1", 176, {"memory_size": 1 << 36}, 77, extra_required_bytes=321
            )
            gather.assert_not_called()
            self.assertIs(self.ple.ple_embedding, self.embedding)
            self.assertFalse(getattr(self.model, "_utq_fp8_ple_resident", False))
            guard.side_effect = None
            guard.return_value = True
            self.assertEqual(install(), 1)
            self.assertTrue(getattr(self.model, "_utq_fp8_ple_resident", False))
            self.assertEqual(install(), 0)
            gather.assert_called_once_with(self.mx, self.table, (1 << 30) // 8)


@unittest.skipUnless(os.getenv("UTQ_RUN_METAL_GPU_TESTS") == "1", "opt-in live Metal")
class TestResidentFP8Metal(unittest.TestCase):
    def test_exact_across_shards_blocks_and_scale_dtypes(self):
        import mlx.core as mx
        import numpy as np
        from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding as CheckedTable
        from utq.mlx import OffloadedFP8NGramEmbedding

        # All finite FP8 codes, including signed zero, and repeated/permuted ids.
        codes = np.array([v for v in range(256) if v not in (127, 255)], dtype=np.uint8)
        raw = np.resize(codes, (79, 128))
        ids = mx.array([*range(79), 78, 0, 33, 27, 5], dtype=mx.int64).reshape(1, 7, 12)
        tensor = {"shape": list(raw.shape), "data_offsets": [0, raw.size], "dtype": "F8_E4M3"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.bin"
            path.write_bytes(raw.tobytes())
            for dtype in (mx.bfloat16, mx.float16, mx.float32):
                table = CheckedTable(79, 128, 7)
                scale = mx.array(.005126953125, dtype=dtype)
                table.shards = [
                    OffloadedFP8NGramEmbedding(path, tensor, 0, scale, row_offset=off, num_rows=n)
                    for off, n in zip(table.shard_offsets, table.shard_sizes)
                ]
                gather = resident._make_gather(mx, table, 4)
                for idx in (ids, ids[:, -1:], ids[:, :0]):
                    want, got = table(idx), gather(idx)
                    self.assertEqual(want.dtype, got.dtype)
                    self.assertEqual(want.shape, got.shape)
                    if want.size:
                        self.assertTrue(mx.array_equal(want.view(mx.uint8), got.view(mx.uint8)).item())


if __name__ == "__main__":
    unittest.main()
