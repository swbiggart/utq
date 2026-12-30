# SPDX-License-Identifier: Apache-2.0
"""Rank-local dense projections, scratch ownership and vocabulary padding."""
from __future__ import annotations

import array
import ctypes
import importlib.util
import inspect
import json
import os
import pathlib
import random
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from utq._core.cuda_fp8 import UtqDenseSliceSpec
from utq.vllm import UtqCudaRuntime, _get_tp_rank_and_size
from utq.vllm.embedding import _materialize_embedding_chunked
from utq.vllm.methods import _load_projection, _make_int8_method, _make_vllm_method_classes
from utq.vllm.tp_slice import DenseSlice, plan_embedding_tp_slice, plan_linear_tp_slices

try:
    import torch
except ImportError:
    torch = None

Linear, Embedding = _make_vllm_method_classes(object, object)


def info(n=128, k=256, **extra):
    return dict(shape=[n, k], shard="packed.safetensors", bpw_x2=8, codebook_id=2, **extra)


def linear(widths, parts, *, rank=1, world=2, k=256, local_k=256, replicas=1, out=None, head=False):
    specs = [(str(i), info(n, k)) for i, n in enumerate(widths)]
    return plan_linear_tp_slices(
        SimpleNamespace(num_kv_head_replicas=replicas), specs, tp_rank=rank, tp_world=world,
        input_size=k, input_size_per_partition=local_k, output_partition_sizes=parts,
        output_size=sum(widths) if out is None else out, is_lm_head=head,
    )


def vocab(layer, *, rank=1, n=160, part=96, head=False):
    kwargs = dict(tp_rank=rank, tp_world=2, input_size=256, input_size_per_partition=256,
                  output_partition_sizes=[part], output_size=part * 2)
    spec = info((n + 31) // 32 * 32, orig_shape=[n, 256])
    if head:
        return plan_linear_tp_slices(layer, [("lm_head", spec)], is_lm_head=True, **kwargs)[0]
    return plan_embedding_tp_slice(layer, spec, **kwargs)


class TestDenseSlices(unittest.TestCase):
    def test_replicated_and_single_rank(self):
        full = [DenseSlice(0, 0, 0, 0, n, 256) for n in (128, 64)]
        for world in (1, 2):
            self.assertEqual(linear([128, 64], [192], rank=0, world=world), full)

    def test_null_original_shape_uses_padded_shape(self):
        slices = plan_linear_tp_slices(
            SimpleNamespace(), [("p", info(orig_shape=None))], tp_rank=1, tp_world=2,
            input_size=256, input_size_per_partition=256, output_size=128, output_partition_sizes=[64],
        )
        self.assertEqual(slices, [DenseSlice(64, 64, 0, 0, 64, 256)])

    def test_disabled_tp_ignores_global_rank(self):
        dist = SimpleNamespace(get_tensor_model_parallel_rank=lambda: 1, get_tensor_model_parallel_world_size=lambda: 2)
        with mock.patch.dict("sys.modules", {"vllm.distributed": dist}):
            self.assertEqual(_get_tp_rank_and_size(), (1, 2))
            self.assertEqual(_get_tp_rank_and_size(SimpleNamespace(tp_size=1)), (0, 1))
            self.assertEqual(_get_tp_rank_and_size(SimpleNamespace(moe_config=SimpleNamespace(tp_size=1))), (0, 1))
            with self.assertRaisesRegex(ValueError, "Invalid tensor-parallel"):
                _get_tp_rank_and_size(SimpleNamespace(tp_size=1, tp_rank=1))

    def test_column_merged_and_qkv(self):
        for widths in ([128], [128, 192], [128, 64, 64]):
            parts = [n // 2 for n in widths]
            for rank in (0, 1):
                self.assertEqual(linear(widths, parts, rank=rank),
                                 [DenseSlice(rank * n, n, 0, 0, n, 256) for n in parts])

    def test_replicated_kv(self):
        for rank in range(4):
            kv = DenseSlice(rank // 2 * 32, 32, 0, 0, 32, 256)
            for output in (384, 512):
                self.assertEqual(
                    linear([256, 64, 64], [64, 32, 32], rank=rank, world=4, replicas=2, out=output),
                    [DenseSlice(rank * 64, 64, 0, 0, 64, 256), kv, kv],
                )

    def test_fully_replicated_kv_uses_unsliced_bounds(self):
        kv = DenseSlice(0, 0, 0, 0, 32, 256)
        for rank in (0, 1):
            slices = linear([128, 32, 32], [64, 32, 32], rank=rank, world=2, replicas=2)
            self.assertEqual(slices, [DenseSlice(rank * 64, 64, 0, 0, 64, 256), kv, kv])

    def test_row(self):
        self.assertEqual(linear([128], [128], local_k=128), [DenseSlice(0, 0, 128, 128, 128, 128)])

    def test_vocabulary(self):
        indices = SimpleNamespace(org_vocab_start_index=96, org_vocab_end_index=192)
        for head in (True, False):
            for layer in (SimpleNamespace(), SimpleNamespace(shard_indices=indices)):
                self.assertEqual(vocab(layer, head=head), DenseSlice(96, 64, 0, 0, 64, 256))
                self.assertEqual(vocab(layer, head=head, n=151), DenseSlice(96, 64, 0, 0, 55, 256))
            explicit = SimpleNamespace(org_vocab_start_index=64, org_vocab_end_index=160)
            self.assertEqual(vocab(SimpleNamespace(shard_indices=explicit), head=head),
                             DenseSlice(64, 96, 0, 0, 96, 256))
            with self.assertRaises(NotImplementedError):
                vocab(SimpleNamespace(num_added_embeddings=1), head=head)

    def test_reject_vocabulary_gaps_and_empty_or_unaligned_ranges(self):
        for lo, hi in ((-1, 160), (32, 160), (97, 160), (96, 96), (96, 128), (192, 193)):
            indices = SimpleNamespace(org_vocab_start_index=lo, org_vocab_end_index=hi)
            with self.subTest(lo=lo, hi=hi), self.assertRaises(ValueError):
                vocab(SimpleNamespace(shard_indices=indices))
        for kwargs in (dict(n=96), dict(part=80), dict(n=193), dict(rank=2)):
            with self.assertRaises(ValueError):
                vocab(SimpleNamespace(), **kwargs)

    def test_invalid_partitions(self):
        for widths, parts, kwargs in (
            ([128], [64], dict(local_k=128)), ([128], [128], dict(k=128, local_k=64)),
            ([128], [128], dict(local_k=128, world=4)), ([96], [48], {}), ([32], [16], {}),
            ([64, 64], [64], {}), ([128], [32], {}), ([128], [64], dict(world=1, rank=0)),
            ([128], [64], dict(rank=-1)), ([128], [64], dict(world=0)), ([128], [0], {}),
            ([128, 64, 64], [64, 32, 32], dict(replicas=3)), ([128, 64], [64, 32], dict(head=True)),
            ([64, 64], [128], dict(local_k=128)), ([], [], {}),
        ):
            with self.subTest(widths=widths, parts=parts, kwargs=kwargs), self.assertRaises(
                (ValueError, NotImplementedError)
            ):
                linear(widths, parts, **kwargs)

    def test_reject_padded_split_axis(self):
        for pn, pk, part_k, part_n in ((160, 256, 256, 64), (128, 384, 128, 128)):
            with self.assertRaises(ValueError):
                plan_linear_tp_slices(
                    SimpleNamespace(), [("p", info(pn, pk, orig_shape=[128, 256]))], tp_rank=0, tp_world=2,
                    input_size=256, input_size_per_partition=part_k, output_size=128, output_partition_sizes=[part_n],
                )

    @unittest.skipUnless(torch is not None, "requires torch")
    def test_int8_stays_unsharded(self):
        method = _make_int8_method(object)()
        for k, n in ((128, 128), (256, 64)):
            with self.assertRaisesRegex(ValueError, "unsharded"):
                method.create_weights(SimpleNamespace(), k, [n], 256, 128, torch.bfloat16)


def runtime(*, modern=True, vocab_handles=()):
    def dims(ctx, handle, *ptrs):
        for ptr, size in zip(ptrs, (64, 256, 55 if handle in vocab_handles else 64, 256)):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32))[0] = size
        return 0

    lib = SimpleNamespace(
        utq_cuda_init=mock.Mock(return_value=1), utq_cuda_destroy=mock.Mock(),
        utq_cuda_dense_dims=mock.Mock(side_effect=dims), utq_cuda_load_dense_bundle_slices=mock.Mock(),
        utq_cuda_load_dense_proj_lane=mock.Mock(return_value=4), utq_cuda_dense_linear_dev=mock.Mock(),
        utq_cuda_has_disjoint_shared_scratch=mock.Mock(return_value=1), utq_cuda_event_query_relaxed=mock.Mock(),
        utq_cuda_dense_same_su=mock.Mock(return_value=1), utq_cuda_moe_forward_dev_bf16_io=mock.Mock(),
        utq_cuda_prep_dense_bf16=mock.Mock(), utq_cuda_dequant_dense_bf16=mock.Mock(),
        utq_cuda_dense_multi_decode_dev_bf16=mock.Mock(),
    )
    if modern:
        lib.utq_cuda_load_dense_proj_slice_lane = mock.Mock(side_effect=range(20))
    with mock.patch("utq._core.cuda_ops.locate_cuda_runtime_compat"), mock.patch(
        "utq._core.cuda_ops._load_runtime_cdll", return_value=lib,
    ):
        return UtqCudaRuntime()


class TestDenseLoader(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict("sys.modules", torch=SimpleNamespace(cuda=SimpleNamespace()))
        patch.start()
        self.addCleanup(patch.stop)

    def test_legacy_lane_and_bundle(self):
        rt = runtime(modern=False)
        self.addCleanup(rt.close)
        lib = rt._lib

        def load(ctx, path, ptr, count, out, err, size):
            spec = ctypes.cast(ptr, ctypes.POINTER(UtqDenseSliceSpec))[0]
            self.assertEqual(count, 1)
            self.assertEqual((spec.proj_name, spec.row_lo, spec.row_len, spec.col_lo, spec.col_len),
                             (b"p", 64, 64, 0, 0))
            out[0] = lib.utq_cuda_load_dense_bundle_slices.call_count
            return 1

        lib.utq_cuda_load_dense_bundle_slices.side_effect = load
        for handle, fp8 in ((1, False), (2, True)):
            result = rt.load_dense_proj_slice("file", "p", row_lo=64, row_len=64, fp8=fp8)
            self.assertEqual(result, (handle, (64, 256, 64, 256)))
            self.assertEqual(rt.has_dense_fp8_ready([handle]), fp8)
        with self.assertRaisesRegex(RuntimeError, "slice_lane"):
            rt.load_dense_proj_slice("file", "p", shared=True, col_len=128)
        lib.utq_cuda_load_dense_proj_lane.assert_not_called()
        rt.load_dense_proj_slice("file", "p", shared=True, fp8=True)
        self.assertEqual(lib.utq_cuda_load_dense_proj_lane.call_args.args[5:7], (1, 1))
        self.assertEqual(rt.dense_lane([4]).lane, "shared")
        self.assertTrue(rt.has_dense_fp8_ready([4]))

    def test_legacy_missing_handle_and_error_codes(self):
        rt = runtime(modern=False)
        self.addCleanup(rt.close)
        for rc, handle, drc in ((0, 3, 0), (1, -1, 0), (1, 3, -1)):
            def load(ctx, path, ptr, count, out, err, size):
                out[0] = handle
                return rc
            rt._lib.utq_cuda_load_dense_bundle_slices.side_effect = load
            rt._lib.utq_cuda_dense_dims.side_effect = None
            rt._lib.utq_cuda_dense_dims.return_value = drc
            with self.assertRaises(RuntimeError):
                rt.load_dense_proj_slice("file", "p", row_len=64)
            self.assertFalse(rt._fp8_dense_handles)

    def test_rank_lane_and_prefill_cache(self):
        rt = runtime()
        self.addCleanup(rt.close)
        state = SimpleNamespace(loaded_handles_by_key={})
        fn = rt._lib.utq_cuda_load_dense_proj_slice_lane
        self.assertEqual(len(fn.argtypes), 13)
        for rank, shared, fp8, expected in (
            (0, False, False, 0), (1, False, False, 1), (1, True, False, 2), (1, True, True, 3), (1, True, False, 2)
        ):
            sl = linear([128], [64], rank=rank)[0]
            h, *_ = _load_projection(rt, state, 0, pathlib.Path("file"), "p", info(), sl, shared=shared, fp8=fp8)
            self.assertEqual(h, expected)
            self.assertEqual(rt.dense_lane([h]).lane, "shared" if shared else "main")
            self.assertEqual(rt.has_dense_fp8_ready([h]), fp8)
        self.assertEqual(fn.call_count, 4)
        self.assertEqual(fn.call_args.args[2:11], (b"p", 8, 2, 64, 64, 0, 0, 1, 1))
        with self.assertRaisesRegex(ValueError, "loaded dimensions"):
            _load_projection(rt, state, 0, pathlib.Path("file"), "p", info(), linear([128], [128], local_k=128)[0])
        self.assertEqual(len(state.loaded_handles_by_key), 4)

    def test_invalid_bounds_do_not_wrap(self):
        rt = runtime()
        self.addCleanup(rt.close)
        for bound in (-1, 1 << 32):
            with self.assertRaises(ValueError):
                rt.load_dense_proj_slice("file", "p", row_lo=bound)
        rt._lib.utq_cuda_load_dense_proj_slice_lane.assert_not_called()


def checkpoint(root):
    from utq.pack import UTQ_BIT_ORDER, UTQ_MUL_CONST, TensorWriteSpec, write_aligned_safetensors_streaming

    rng = random.Random(42)
    shapes = {"gate": [128, 256], "up": [128, 256], "embed": [160, 256], "lm_head": [160, 256]}
    specs = []
    signs = rng.randbytes(32)
    for name, (n, k) in shapes.items():
        specs.extend([
            TensorWriteSpec(f"{name}.trellis", "U32", [n // 32, k // 8, 32], rng.randbytes(n * k // 2)),
            TensorWriteSpec(f"{name}.scales", "F32", [n], array.array("f", [0.125] * n).tobytes()),
            TensorWriteSpec(f"{name}.signs", "U32", [k // 32], signs),
        ])
    orig_shapes = {**shapes, "embed": [151, 256], "lm_head": [151, 256]}
    write_aligned_safetensors_streaming(root / "packed.safetensors", specs, metadata={
        "format": "utq.v1", "min_reader_version": "1", "bit_order": UTQ_BIT_ORDER,
        "mul_const": f"0x{UTQ_MUL_CONST:08X}", "codebook_id": "2", "bpw_x2": "8",
        "orig_shapes_json": json.dumps(orig_shapes),
    })
    state = SimpleNamespace(loaded_handles_by_key={})
    return SimpleNamespace(
        model_dir=root, _state=lambda: state, _record_utq_layer_loaded=mock.Mock(),
        prefill_threshold=64, legacy_prefill_threshold=4, dense_prefill_mode=1,
    )


def load_layer(cfg, names, rank, world, *, shared=False, row=False):
    layer = torch.nn.Module()
    layer.tp_rank, layer.tp_size = rank, world
    vocab_info = info(160, orig_shape=[151, 256])
    if names == ["embed"]:
        method = Embedding(cfg, "embed", "embed", vocab_info)
    else:
        specs = [(name, vocab_info if name == "lm_head" else info()) for name in names]
        prefix = "mlp.shared_expert.gate_up" if shared else names[0]
        method = Linear(cfg, prefix, specs, is_lm_head=names == ["lm_head"])
    if names[0] in ("embed", "lm_head"):
        total = 192
        parts = [total // world]
        layer.shard_indices = SimpleNamespace(org_vocab_start_index=rank * parts[0],
                                               org_vocab_end_index=min(151, (rank + 1) * parts[0]))
    else:
        total = 128 * len(names)
        parts = [128 if row else 128 // world] * len(names)
    method.create_weights(layer, 256 // world if row else 256, parts, 256, total, torch.bfloat16)
    method.process_weights_after_loading(layer)
    return method, layer


@unittest.skipUnless(torch is not None, "requires torch")
class TestMethodLoading(unittest.TestCase):
    def test_rank_local_handles_and_fused_offsets(self):
        rt = runtime(vocab_handles=(2, 3))
        self.addCleanup(rt.close)
        rt._has_embed_lookup = True
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("utq.vllm._get_cuda_runtime", return_value=rt),
            mock.patch("utq.vllm.methods.resolve_cuda_device_id", return_value=0),
            mock.patch("utq.vllm.ensure_utq_custom_op"),
            mock.patch("utq.vllm.ensure_utq_fused_custom_op"),
            mock.patch("utq.vllm.ensure_utq_embed_custom_op"),
            mock.patch("utq.vllm.workspace.is_cuda_stream_capturing", return_value=False),
            mock.patch.object(rt, "ensure_dequant_workspace"),
        ):
            cfg = checkpoint(pathlib.Path(td))
            cfg.dense_prefill_mode = 4
            _, merged = load_layer(cfg, ["gate", "up"], 1, 2, shared=True)
            self.assertEqual(merged._utq_col_offsets, [0, 64])
            self.assertEqual(merged._utq_orig_outs, [64, 64])
            self.assertEqual(rt.dense_lane(merged._utq_handle_ids).lane, "shared")
            self.assertTrue(rt.has_dense_fp8_ready(merged._utq_handle_ids))
            _, embed = load_layer(cfg, ["embed"], 1, 2)
            _, head = load_layer(cfg, ["lm_head"], 1, 2)
            self.assertEqual((embed._utq_orig_v, embed._utq_expected_out), (55, 96))
            self.assertEqual((head._utq_orig_outs, head._utq_expected_out), ([55], 96))
            calls = rt._lib.utq_cuda_load_dense_proj_slice_lane.call_args_list
            self.assertEqual([call.args[5:11] for call in calls], [
                (64, 64, 0, 0, 1, 1), (64, 64, 0, 0, 1, 1), (96, 64, 0, 0, 0, 0), (96, 64, 0, 0, 0, 1),
            ])


@unittest.skipUnless(torch is not None and importlib.util.find_spec("safetensors"), "requires torch and safetensors")
class TestEmbeddingFallback(unittest.TestCase):
    def test_only_local_tiles_are_materialized(self):
        from utq.decode import dequantize_utq_tensor

        device = torch.device
        with tempfile.TemporaryDirectory() as td, mock.patch.object(torch.cuda, "is_available", return_value=False):
            cfg = checkpoint(pathlib.Path(td))
            path = cfg.model_dir / "packed.safetensors"
            full = _materialize_embedding_chunked(path, "embed", info(160), out_dtype=torch.bfloat16)
            with (
                mock.patch("utq.vllm._get_cuda_runtime", return_value=SimpleNamespace(has_embed_lookup_api=False)),
                mock.patch("utq.vllm.methods.resolve_cuda_device_id", return_value=0),
                mock.patch("utq.vllm.ensure_utq_custom_op"),
                mock.patch("utq.decode.dequantize_utq_tensor", wraps=dequantize_utq_tensor) as decode,
                mock.patch.object(torch, "device", side_effect=lambda kind, *args: device("cpu")),
            ):
                parts = []
                for rank in (0, 1):
                    method, layer = load_layer(cfg, ["embed"], rank, 2)
                    self.assertEqual(layer._utq_embed_slice.orig_n, 96 if rank == 0 else 55)
                    parts.append(method.embedding(layer, torch.arange(96)))
            self.assertEqual([call.args[0].shape[0] for call in decode.call_args_list], [3, 2])
            self.assertTrue(torch.equal(torch.cat(parts)[:151], full))
            self.assertEqual(parts[1][55:].count_nonzero().item(), 0)
            tail = _materialize_embedding_chunked(
                path, "embed", info(160), out_dtype=torch.bfloat16, row_lo=96, row_count=55, expected_out=96,
                chunk_tiles=1,
            )
            self.assertTrue(torch.equal(tail[:55], full[96:151]))
            self.assertEqual(tail[55:].count_nonzero().item(), 0)


@unittest.skipUnless(torch is not None and importlib.util.find_spec("vllm"), "requires torch and vllm")
class TestRealVllmLayerClasses(unittest.TestCase):
    """Exercise vLLM's partitioning and method dispatch without loading weights or starting NCCL."""

    @contextmanager
    def partition(self, rank, world, kv_heads=4):
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state

        from utq.vllm import UTQConfig

        widths = {
            "out_proj": 128, "down_proj": 128, "gate_proj": 128, "up_proj": 192,
            "q_proj": 256, "k_proj": kv_heads * 32, "v_proj": kv_heads * 32,
        }
        tensors = {name: info(n, kind="dense") for name, n in widths.items()}
        tensors["embed_tokens"] = info(160, kind="embedding", orig_shape=[151, 256])
        tensors["lm_head"] = info(160, kind="dense", orig_shape=[151, 256])
        config = VllmConfig()
        config.quant_config = UTQConfig(tensors=tensors)
        # Both the layer modules' imported TP helpers and UTQ's distributed
        # fallback consult this group, including versions without layer.tp_rank.
        group = SimpleNamespace(rank_in_group=rank, world_size=world)
        with (
            mock.patch.object(parallel_state, "_TP", group),
            mock.patch.dict(os.environ, {"UTQ_VLLM_MATERIALIZE_EMBEDDING": "0"}),
            set_current_vllm_config(config),
        ):
            self.assertEqual(_get_tp_rank_and_size(), (rank, world))
            yield dict(quant_config=config.quant_config, params_dtype=torch.bfloat16)

    def test_column_merged_and_row(self):
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear,
        )

        for rank in (0, 1):
            with self.subTest(rank=rank), self.partition(rank, 2) as kwargs:
                column = ColumnParallelLinear(256, 128, prefix="out_proj", bias=False, **kwargs)
                merged = MergedColumnParallelLinear(256, [128, 192], prefix="gate_up_proj", bias=False, **kwargs)
                for layer in (column, merged):
                    self.assertEqual((getattr(layer, "tp_rank", rank), layer.tp_size), (rank, 2))
                    self.assertEqual(layer._utq_slices, [
                        DenseSlice(rank * n, n, 0, 0, n, layer.input_size_per_partition)
                        for n in layer.output_partition_sizes
                    ])
                row = RowParallelLinear(256, 128, prefix="down_proj", bias=False, **kwargs)
                self.assertEqual((row.tp_rank, row.tp_size), (rank, 2))
                k = row.input_size_per_partition
                n = row.output_partition_sizes[0]
                self.assertEqual(row._utq_slices, [DenseSlice(0, 0, row.tp_rank * k, k, n, k)])

    def test_qkv(self):
        from vllm.model_executor.layers.linear import QKVParallelLinear

        for heads, world in ((4, 2), (2, 4), (1, 2)):
            for rank in range(world):
                with self.subTest(heads=heads, world=world, rank=rank), self.partition(rank, world, heads) as kwargs:
                    layer = QKVParallelLinear(
                        256, 32, 8, total_num_kv_heads=heads, prefix="qkv_proj", bias=False, **kwargs,
                    )
                    self.assertEqual((getattr(layer, "tp_rank", rank), layer.tp_size), (rank, world))
                    copies = layer.num_kv_head_replicas
                    self.assertEqual(copies, max(1, world // heads))
                    q, k, v = layer.output_partition_sizes
                    kv_rank = rank // copies
                    self.assertEqual(layer._utq_slices, [
                        DenseSlice(rank * q, q, 0, 0, q, 256),
                        DenseSlice(kv_rank * k, 0 if copies == world else k, 0, 0, k, 256),
                        DenseSlice(kv_rank * v, 0 if copies == world else v, 0, 0, v, 256),
                    ])

    def test_embedding_and_lm_head(self):
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

        for rank in (0, 1):
            with self.subTest(rank=rank), self.partition(rank, 2) as kwargs:
                kwargs.update(org_num_embeddings=151, padding_size=64)
                embed = VocabParallelEmbedding(151, 256, prefix="embed_tokens", **kwargs)
                head = ParallelLMHead(151, 256, prefix="lm_head", **kwargs)
                for layer, sl in ((embed, embed._utq_embed_slice), (head, head._utq_slices[0])):
                    self.assertEqual((getattr(layer, "tp_rank", rank), layer.tp_size), (rank, 2))
                    indices = layer.shard_indices
                    start = indices.org_vocab_start_index
                    count = indices.org_vocab_end_index - start
                    self.assertEqual((start, count), (0, 96) if rank == 0 else (96, 55))
                    self.assertEqual(sl, DenseSlice(start, (count + 31) // 32 * 32, 0, 0, count, layer.embedding_dim))
                    self.assertEqual(layer._utq_expected_out, layer.num_embeddings_per_partition)

    def test_embedding_with_tp_disabled_on_rank_one(self):
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if "disable_tp" not in inspect.signature(VocabParallelEmbedding.__init__).parameters:
            self.skipTest("This vLLM version lacks VocabParallelEmbedding(disable_tp=...)")
        with self.partition(1, 2) as kwargs:
            layer = VocabParallelEmbedding(151, 256, prefix="embed_tokens", disable_tp=True, **kwargs)
            self.assertEqual(layer.tp_size, 1)
            self.assertEqual(_get_tp_rank_and_size(layer), (0, 1))
            self.assertEqual(layer._utq_embed_slice, DenseSlice(0, 0, 0, 0, 151, 256))


FP8_ENV = {
    "UTQ_DENSE_PREFILL_MODE": "fp8", "UTQ_CUDA_DENSE_FP8": "1",
    "UTQ_VLLM_DETERMINISTIC_BATCH": "0", "VLLM_BATCH_INVARIANT": "0",
}


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
class TestCudaDenseTP(unittest.TestCase):
    """Run each logical rank on the same device and reconstruct the vLLM collective."""

    def setUp(self):
        import utq.vllm as plugin

        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.cfg = checkpoint(pathlib.Path(td.name))
        device = torch.cuda.current_device()
        self.rt = UtqCudaRuntime(device)
        self.addCleanup(self.rt.close)
        patch = mock.patch.dict(plugin._CUDA_RUNTIMES, {device: self.rt})
        patch.start()
        self.addCleanup(patch.stop)
        self.assertTrue(hasattr(self.rt._lib, "utq_cuda_load_dense_proj_slice_lane"))
        self.x = torch.randn((128, 256), generator=torch.Generator().manual_seed(17)).bfloat16().cuda()

    def columns(self, names, shared, x):
        def run(rank, world):
            method, layer = load_layer(self.cfg, names, rank, world, shared=shared)
            self.assertEqual(self.rt.dense_lane(layer._utq_handle_ids).lane, "shared" if shared else "main")
            if self.cfg.dense_prefill_mode == 4:
                self.assertTrue(self.rt.has_dense_fp8_ready(layer._utq_handle_ids))
            return method.apply(layer, x)

        full = run(0, 1)
        partial = [run(rank, 2).chunk(len(names), dim=1) for rank in (0, 1)]
        gathered = torch.cat([torch.cat(pair, dim=1) for pair in zip(*partial)], dim=1)
        self.assertTrue(full.count_nonzero().item())
        self.assertTrue(torch.equal(gathered, full))

    @mock.patch.dict(os.environ, {"UTQ_DENSE_PREFILL_MODE": "bf16"})
    def test_column_and_merged_column(self):
        for x in (self.x[:1], self.x):
            self.columns(["gate"], False, x)
            self.columns(["gate", "up"], True, x)

    @mock.patch.dict(os.environ, FP8_ENV)
    def test_fp8_column_and_shared_merged_column(self):
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("FP8 prefill requires SM89+")
        self.cfg.dense_prefill_mode = 4
        with mock.patch.object(self.rt, "dense_linear_dev", wraps=self.rt.dense_linear_dev) as call:
            self.columns(["gate"], False, self.x)
            self.columns(["gate", "up"], True, self.x)
        self.assertEqual(call.call_count, 9)
        self.assertTrue(all(args.args[-1] == 4 for args in call.call_args_list))
        self.assertFalse(self.rt._dense_fp8_blocked_streams)

    def row_outputs(self, x):
        """Pair native BF16-input, FP32-output references with the vLLM results."""
        def run(rank, world, x):
            method, layer = load_layer(self.cfg, ["gate"], rank, world, row=True)
            y = torch.empty((x.size(0), 128), dtype=torch.float32, device=x.device)
            self.rt.dense_forward_dev_bf16(
                torch.cuda.current_stream().cuda_stream, layer._utq_handle_ids[0],
                x.data_ptr(), x.size(0), int(x.size(0) >= self.cfg.prefill_threshold), y.data_ptr(),
            )
            return y, method.apply(layer, x).float()

        full, rounded = run(0, 1, x)
        a, ra = run(0, 2, x[:, :128].contiguous())
        b, rb = run(1, 2, x[:, 128:].contiguous())
        # Two separate dot products change FP32 reduction order.
        torch.testing.assert_close(a + b, full, rtol=2e-6, atol=2e-5)
        self.assertGreater(full.norm().item(), 0)
        return full, rounded, ra, rb

    @mock.patch.dict(os.environ, {"UTQ_DENSE_PREFILL_MODE": "bf16"})
    def test_row_parallel(self):
        for x in (self.x[:4], self.x):
            with self.subTest(rows=x.size(0)), mock.patch.object(
                self.rt, "dequant_dense_bf16", wraps=self.rt.dequant_dense_bf16,
            ) as strip:
                full, rounded, ra, rb = self.row_outputs(x)
                self.assertEqual(strip.call_count, 3 if x.size(0) >= self.cfg.prefill_threshold else 0)
                # BF16 rounds each partial and the full output independently, even under cancellation.
                bound = (ra.abs() + rb.abs() + rounded.abs()) / 255 + 2e-5
                self.assertTrue(((ra + rb - rounded).abs() <= bound).all().item())
                self.assertLess(((ra + rb - full).norm() / full.norm()).item(), 0.005)

    @mock.patch.dict(os.environ, FP8_ENV)
    def test_fp8_row_parallel(self):
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("FP8 prefill requires SM89+")
        self.cfg.dense_prefill_mode = 4
        with mock.patch.object(self.rt, "dense_linear_dev", wraps=self.rt.dense_linear_dev) as call:
            full, rounded, ra, rb = self.row_outputs(self.x)
        self.assertEqual([c.args[-1] for c in call.call_args_list], [4, 4, 4])
        self.assertFalse(self.rt._dense_fp8_blocked_streams)
        # FP8 activation scales depend on the local input width. Bound relative L2
        # error against the BF16 reference as well as between the two layouts.
        for delta in (rounded - full, ra + rb - full, ra + rb - rounded):
            self.assertLess((delta.norm() / full.norm()).item(), 0.10)

    def test_embedding_and_output_head(self):
        def lookup(rank, world, ids):
            method, layer = load_layer(self.cfg, ["embed"], rank, world)
            if rank == 1:
                self.assertEqual(layer._utq_orig_v, 55)
            return method.embedding(layer, ids)

        ids = torch.arange(192, device="cuda")
        tail = lookup(1, 2, ids[96:] - 96)
        local = torch.cat([lookup(0, 2, ids[:96]), tail])
        self.assertTrue(torch.equal(local[:151], lookup(0, 1, ids[:151])))
        self.assertTrue(torch.isnan(tail[55:]).all().item())
        valid = ids[96:] < 151
        masked = torch.where(valid, ids[96:] - 96, 0)
        masked_tail = lookup(1, 2, masked).masked_fill(~valid.unsqueeze(-1), 0)
        self.assertTrue(torch.equal(masked_tail[:55], tail[:55]))
        self.assertEqual(masked_tail[55:].count_nonzero().item(), 0)

        def logits(rank, world):
            method, layer = load_layer(self.cfg, ["lm_head"], rank, world)
            if rank == 1:
                self.assertEqual(layer._utq_orig_outs, [55])
            return method.apply(layer, self.x[:2])

        gathered = torch.cat([logits(rank, 2) for rank in (0, 1)], dim=1)
        self.assertEqual(tuple(gathered.shape), (2, 192))
        self.assertTrue(torch.equal(gathered[:, :151], logits(0, 1)[:, :151]))
        self.assertEqual(gathered[:, 151:].count_nonzero().item(), 0)
