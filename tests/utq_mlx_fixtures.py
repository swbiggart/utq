# SPDX-License-Identifier: Apache-2.0
"""Unit & L1/L2 Conformance Tests for `utq.mlx` (Apple Silicon MLX / `mlx-lm`).

Skips cleanly via `unittest.skipUnless` when `mlx` or Apple Silicon Metal is absent.
Optional live full-model test reads its checkpoint path exclusively from the
`UTQ_MLX_TEST_MODEL_DIR` environment variable.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
import sys
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(UTQ_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(UTQ_ROOT / "python"))
if str(UTQ_ROOT / "reference") not in sys.path:
    sys.path.insert(0, str(UTQ_ROOT / "reference"))


def _has_mlx_metal() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def _has_mlx_lm() -> bool:
    return _has_mlx_metal() and importlib.util.find_spec("mlx_lm") is not None


RUN_LIVE_METAL = os.environ.get("UTQ_RUN_METAL_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")
HAS_MLX = RUN_LIVE_METAL and _has_mlx_metal()
HAS_MLX_LM = RUN_LIVE_METAL and _has_mlx_lm()
VEC_ROOT = UTQ_ROOT / "conformance" / "vectors" / "v1"


def _assert_close_list(
    got: list[float],
    exp: list[float],
    rtol: float,
    atol: float,
    label: str,
) -> None:
    if len(got) != len(exp):
        raise AssertionError(f"{label}: length mismatch {len(got)} != {len(exp)}")
    for i, (g, e) in enumerate(zip(got, exp)):
        if not math.isfinite(g) or abs(g - e) > atol + rtol * abs(e):
            raise AssertionError(f"{label}[{i}]: got={g!r} exp={e!r} (rtol={rtol}, atol={atol})")


def _rel_rms(got: list[float], exp: list[float]) -> float:
    num = sum((g - e) ** 2 for g, e in zip(got, exp))
    den = sum(e * e for e in exp)
    if den == 0.0:
        return math.sqrt(num)
    return math.sqrt(num / den)


def _bf16_round_np(arr: Any) -> Any:
    """Exact IEEE-754 RNE float32 -> bfloat16 -> float32 rounding (matches utq_v1.h)."""
    import numpy as np

    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = ((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (u32 & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)) << np.uint32(16)
    nan_out = ((u32 >> np.uint32(16)) | np.uint32(0x0040)) << np.uint32(16)
    return np.where(is_nan, nan_out, rounded).astype(np.uint32).view(np.float32)


def _ref_moe_act_f64(g: Any, u: Any, act_mode: int, limit: float = 0.0, linear_beta: float = 0.0) -> Any:
    """Reference FP64/BF16-rounded MoE activation matching `include/utq_v1.h:utq_swiglu_act`."""
    import numpy as np

    if act_mode == 0:
        gf = np.asarray(g, dtype=np.float64)
        uf = np.asarray(u, dtype=np.float64)
        return (gf / (1.0 + np.exp(-gf))) * uf
    gv = _bf16_round_np(g).astype(np.float64)
    uv = _bf16_round_np(u).astype(np.float64)
    if act_mode == 3:
        beta = limit if limit > 0.0 else 1.0
        g_act = (beta * np.tanh(gv / beta)) / (1.0 + np.exp(-gv))
        u_act = (linear_beta * np.tanh(uv / linear_beta)) if linear_beta > 0.0 else uv
        return _bf16_round_np(g_act * u_act).astype(np.float64)
    if act_mode == 2:
        gc = np.minimum(gv, limit)
        uc = np.clip(uv, -limit, limit)
        sg = _bf16_round_np(1.0 / (1.0 + np.exp(-_bf16_round_np(gc * 1.702).astype(np.float64)))).astype(np.float64)
        glu = _bf16_round_np(gc * sg).astype(np.float64)
        return _bf16_round_np(_bf16_round_np(uc + 1.0).astype(np.float64) * glu).astype(np.float64)
    if act_mode == 1 and limit > 0.0:
        gv = np.minimum(gv, limit)
        uv = np.clip(uv, -limit, limit)
    return _bf16_round_np((gv / (1.0 + np.exp(-gv))) * uv).astype(np.float64)


def _decode_moe_ref_f64(
    tw_np: Any,
    sr_np: Any,
    su_np: Any,
    cid: int,
    orig_shape: tuple[int, int, int],
    luts: dict[int, list[int]],
) -> Any:
    """Decode a 4D MoE UTQ tensor strictly via `utq_decode_ref` to FP64 `[E, orig_N, orig_K]`."""
    import numpy as np
    import utq_decode_ref as ref

    e_dim, n_rt, n_cb, nw = tw_np.shape
    pad_n, pad_k = n_rt * 32, n_cb * 8
    orig_e, orig_n, orig_k = orig_shape
    assert orig_e == e_dim
    _, w_rot_b = ref.decode_codes_and_wrot_bytes(
        tw_np.astype("<u4").tobytes(),
        [e_dim, n_rt, n_cb, nw],
        sr_np.astype("<f4").tobytes(),
        cid,
        luts=luts,
    )
    w_rot = np.frombuffer(w_rot_b, dtype="<f4").reshape(e_dim, pad_n, pad_k).astype(np.float64)
    su_signs_list = ref.unpack_su_signs(su_np.astype("<u4").tobytes(), list(su_np.shape))
    w_out = np.empty((e_dim, orig_n, orig_k), dtype=np.float64)
    for e in range(e_dim):
        su_e = np.asarray(su_signs_list[e] if len(su_signs_list) > 1 else su_signs_list[0], dtype=np.float64)
        for r in range(orig_n):
            row = np.asarray(ref.fwht128_blocks_f64(w_rot[e, r].tolist()), dtype=np.float64) * su_e
            w_out[e, r] = row[:orig_k]
    return w_out


def _ref_switch_glu_f64(
    x_np: Any,
    idx_np: Any,
    wg_f64: Any,
    wu_f64: Any,
    wd_f64: Any,
    *,
    act_mode: int = 0,
    limit: float = 0.0,
    linear_beta: float = 0.0,
    bg_f64: Any = None,
    bu_f64: Any = None,
    bd_f64: Any = None,
) -> Any:
    import numpy as np

    lead = x_np.shape[:-1]
    orig_h = x_np.shape[-1]
    top_k = idx_np.shape[-1]
    x2d = x_np.reshape(-1, orig_h).astype(np.float64)
    i2d = idx_np.reshape(-1, top_k)
    m_tot = x2d.shape[0]
    orig_h_out = wd_f64.shape[1]
    out = np.empty((m_tot, top_k, orig_h_out), dtype=np.float64)
    for m in range(m_tot):
        for k in range(top_k):
            e = int(i2d[m, k])
            gv = x2d[m] @ wg_f64[e].T
            uv = x2d[m] @ wu_f64[e].T
            if bg_f64 is not None:
                gv = gv + bg_f64[e]
            if bu_f64 is not None:
                uv = uv + bu_f64[e]
            hv = _ref_moe_act_f64(gv, uv, act_mode, limit, linear_beta)
            yv = hv @ wd_f64[e].T
            if bd_f64 is not None:
                yv = yv + bd_f64[e]
            out[m, k] = yv
    return out.reshape(*lead, top_k, orig_h_out)


class _FakeDistGroup:
    """Minimal duck-typed `mx.distributed.Group` for single-host TP=2 / TP=N unit tests."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank = int(rank)
        self._size = int(size)

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _SimulatedCollective:
    """Lockstep multi-rank `all_sum` / `all_gather` simulator for concurrent TP model forward tests."""

    def __init__(self, size: int) -> None:
        import threading

        self.size = int(size)
        self._lock = threading.Lock()
        self._eval_lock = threading.Lock()
        self._barrier = threading.Barrier(self.size)
        self._slots: list[Any] = [None] * self.size

    def _exchange(self, x: Any, group: Any) -> list[Any]:
        import mlx.core as mx
        import numpy as np

        rank = int(group.rank())
        with self._eval_lock:
            mx.eval(x)
            arr_np = np.array(x.astype(mx.float32), copy=True)
            dtype = x.dtype
        with self._lock:
            self._slots[rank] = (arr_np, dtype)
        self._barrier.wait()
        with self._lock:
            snap = list(self._slots)
        self._barrier.wait()
        return snap

    def all_sum(self, x: Any, group: Any = None, stream: Any = None) -> Any:
        import mlx.core as mx

        if group is None or int(group.size()) <= 1:
            return x
        snap = self._exchange(x, group)
        dt = snap[0][1]
        acc = snap[0][0].copy()
        for arr_np, _ in snap[1:]:
            acc += arr_np
        with self._eval_lock:
            return mx.array(acc).astype(dt)

    def all_gather(self, x: Any, group: Any = None, stream: Any = None) -> Any:
        import mlx.core as mx
        import numpy as np

        if group is None or int(group.size()) <= 1:
            return x
        snap = self._exchange(x, group)
        dt = snap[0][1]
        cat = np.concatenate([arr_np for arr_np, _ in snap], axis=0)
        with self._eval_lock:
            return mx.array(cat).astype(dt)


class _RandomWeights:
    """Comprehensive parity tests for fused C=1 decode, prefill, sibling fusion, and UTQMLXEmbedding."""

    def _make_random_utq_np(
        self, pad_n: int, pad_k: int, rate_x2: int, seed: int
    ) -> tuple[Any, Any, Any]:
        import numpy as np

        rng = np.random.default_rng(seed)
        tw = rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rate_x2), dtype=np.uint32)
        sr = (0.04 + 0.08 * rng.random(pad_n)).astype(np.float32)
        su = rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32)
        return tw, sr, su


class _ShardFixtures:
    """End-to-end `shard_utq_mlx_model` (TP=2) and `packaging_mode='overlay'` (`base_weights/`) tests."""

    def _build_qwen3_moe_tp_ckpt(
        self,
        root: pathlib.Path,
        *,
        complete: bool = True,
        utq_experts_only: bool = False,
    ) -> tuple[pathlib.Path, pathlib.Path]:
        """Build a TP=2-aligned (`H=256, I=256, heads=4, kv=2, head_dim=64`) tiny `qwen3_moe` checkpoint."""
        import numpy as np
        from safetensors.numpy import save_file
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_FORMAT_VERSION,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            finalize_utq_dir,
            write_aligned_safetensors_streaming,
        )

        base_dir = root / "base"
        out_dir = root / "utq"
        base_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)

        H, I, E, top_k, V = 256, 256, 8, 2, 64  # noqa: E741
        num_layers = 2
        cfg = {
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "dtype": "bfloat16",
            "hidden_size": H,
            "num_hidden_layers": num_layers,
            "intermediate_size": 256,
            "moe_intermediate_size": I,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_experts": E,
            "num_experts_per_tok": top_k,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "rms_norm_eps": 1e-6,
            "vocab_size": V,
            "rope_theta": 10000.0,
            "tie_word_embeddings": False,
            "max_position_embeddings": 512,
            "norm_topk_prob": True,
        }
        (base_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
        vocab = {f"tok{i}": i for i in range(V)}
        vocab["<|endoftext|>"] = 0
        tok_json = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {
                    "id": 0,
                    "content": "<|endoftext|>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
            ],
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<|endoftext|>"},
        }
        (base_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
        (base_dir / "tokenizer_config.json").write_text(
            json.dumps({"eos_token": "<|endoftext|>", "tokenizer_class": "PreTrainedTokenizerFast"}),
            encoding="utf-8",
        )

        rng = np.random.default_rng(202612)

        def _pack_shard(
            dense_in: list[tuple[str, int, int, int, int, str | None]],
            moe_in: list[tuple[str, int, int, int, int, int, str | None]],
        ) -> tuple[list[TensorWriteSpec], dict[str, str]]:
            specs: list[TensorWriteSpec] = []
            cb_map: dict[str, int] = {}
            rate_map: dict[str, int] = {}
            su_aliases: dict[str, str] = {}
            orig_shapes: dict[str, list[int]] = {}
            kind_map: dict[str, str] = {}
            for pfx, n, k, rx2, cid, alias in dense_in:
                pad_n = ((n + 31) // 32) * 32
                pad_k = ((k + 127) // 128) * 128
                tw = rng.integers(0, 2**32, size=(pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32)
                sr = (0.02 + 0.02 * rng.random(pad_n)).astype(np.float32)
                specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), tw.tobytes()))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), sr.tobytes()))
                if alias is None:
                    su = rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32)
                    specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", list(su.shape), su.tobytes()))
                else:
                    su_aliases[pfx] = alias
                cb_map[pfx] = cid
                rate_map[pfx] = rx2
                orig_shapes[pfx] = [n, k]
                kind_map[pfx] = "embedding" if pfx.endswith("embed_tokens") else "dense"
            for pfx, e_cnt, n, k, rx2, cid, alias in moe_in:
                pad_n = ((n + 31) // 32) * 32
                pad_k = ((k + 127) // 128) * 128
                tw = rng.integers(0, 2**32, size=(e_cnt, pad_n // 32, pad_k // 8, 4 * rx2), dtype=np.uint32)
                sr = (0.02 + 0.02 * rng.random((e_cnt, pad_n))).astype(np.float32)
                specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", list(tw.shape), tw.tobytes()))
                specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", list(sr.shape), sr.tobytes()))
                if alias is None:
                    su = rng.integers(0, 2**32, size=(pad_k // 32,), dtype=np.uint32)
                    specs.append(TensorWriteSpec(f"{pfx}.signs", "U32", list(su.shape), su.tobytes()))
                else:
                    su_aliases[pfx] = alias
                cb_map[pfx] = cid
                rate_map[pfx] = rx2
                orig_shapes[pfx] = [e_cnt, n, k]
                kind_map[pfx] = "moe"
            meta = {
                "format": "utq.v1",
                "format_version": str(UTQ_FORMAT_VERSION),
                "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                "bit_order": UTQ_BIT_ORDER,
                "codebook_map_json": json.dumps(cb_map, separators=(",", ":")),
                "bpw_x2_map_json": json.dumps(rate_map, separators=(",", ":")),
                "orig_shapes_json": json.dumps(orig_shapes, separators=(",", ":")),
                "kind_map_json": json.dumps(kind_map, separators=(",", ":")),
            }
            if su_aliases:
                meta["signs_alias_json"] = json.dumps(su_aliases, separators=(",", ":"))
            return specs, meta

        base_tensors: dict[str, np.ndarray] = {
            "model.norm.weight": np.ones((H,), dtype=np.float32),
            "model.embed_tokens.weight": (rng.standard_normal((V, H)) * 0.1).astype(np.float32),
            "lm_head.weight": (rng.standard_normal((V, H)) * 0.05).astype(np.float32),
        }
        if not utq_experts_only:
            eh_specs, eh_meta = _pack_shard(
                [("model.embed_tokens", V, H, 8, 2, None), ("lm_head", V, H, 8, 2, None)],
                [],
            )
            write_aligned_safetensors_streaming(out_dir / "model-utq-embed_head.safetensors", eh_specs, eh_meta)

        for li in range(num_layers):
            lp = f"model.layers.{li}"
            base_tensors[f"{lp}.input_layernorm.weight"] = np.ones((H,), dtype=np.float32)
            base_tensors[f"{lp}.post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float32)
            base_tensors[f"{lp}.self_attn.q_norm.weight"] = np.ones((64,), dtype=np.float32)
            base_tensors[f"{lp}.self_attn.k_norm.weight"] = np.ones((64,), dtype=np.float32)
            base_tensors[f"{lp}.mlp.gate.weight"] = (rng.standard_normal((E, H)) * 0.1).astype(np.float32)
            for ei in range(E):
                base_tensors[f"{lp}.mlp.experts.{ei}.gate_proj.weight"] = np.zeros((I, H), dtype=np.float32)
                base_tensors[f"{lp}.mlp.experts.{ei}.up_proj.weight"] = np.zeros((I, H), dtype=np.float32)
                base_tensors[f"{lp}.mlp.experts.{ei}.down_proj.weight"] = np.zeros((H, I), dtype=np.float32)

            if utq_experts_only:
                base_tensors[f"{lp}.self_attn.q_proj.weight"] = (rng.standard_normal((256, H)) * 0.05).astype(np.float32)
                base_tensors[f"{lp}.self_attn.k_proj.weight"] = (rng.standard_normal((128, H)) * 0.05).astype(np.float32)
                base_tensors[f"{lp}.self_attn.v_proj.weight"] = (rng.standard_normal((128, H)) * 0.05).astype(np.float32)
                base_tensors[f"{lp}.self_attn.o_proj.weight"] = (rng.standard_normal((H, 256)) * 0.05).astype(np.float32)
                dense_projs: list[tuple[str, int, int, int, int, str | None]] = []
            else:
                dense_projs = [
                    (f"{lp}.self_attn.q_proj", 256, H, 8, 2, None),
                    (f"{lp}.self_attn.k_proj", 128, H, 8, 2, f"{lp}.self_attn.q_proj.signs"),
                    (f"{lp}.self_attn.v_proj", 128, H, 8, 2, f"{lp}.self_attn.q_proj.signs"),
                    (f"{lp}.self_attn.o_proj", H, 256, 8, 2, None),
                ]
            moe_projs = [
                (f"{lp}.mlp.experts.gate_proj", E, I, H, 7, 0, None),
                (f"{lp}.mlp.experts.up_proj", E, I, H, 7, 0, f"{lp}.mlp.experts.gate_proj.signs"),
                (f"{lp}.mlp.experts.down_proj", E, H, I, 7, 0, None),
            ]
            lspecs, lmeta = _pack_shard(dense_projs, moe_projs)
            write_aligned_safetensors_streaming(out_dir / f"model-utq-L{li:03d}.safetensors", lspecs, lmeta)

        save_file(base_tensors, str(base_dir / "model.safetensors"))
        if complete:
            finalize_utq_dir(out_dir, complete_from=base_dir, expected_layers=list(range(num_layers)))
        else:
            finalize_utq_dir(out_dir, model_dir=base_dir, expected_layers=list(range(num_layers)))
        return out_dir, base_dir

    def _run_two_rank_forward(self, model_r0: Any, model_r1: Any, tokens_list: list[list[int]]) -> tuple[list[Any], list[Any]]:
        import threading
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        from unittest import mock

        coll = _SimulatedCollective(2)
        results: dict[int, list[Any]] = {}
        errors: list[BaseException] = []

        def _worker(rank: int, model: Any) -> None:
            try:
                cache = make_prompt_cache(model)
                outs = []
                for toks in tokens_list:
                    y = model(mx.array([toks], dtype=mx.int32), cache=cache)
                    with coll._eval_lock:
                        mx.eval(y)
                    outs.append(y)
                results[rank] = outs
            except BaseException as exc:
                errors.append(exc)

        with (
            mock.patch.object(mx.distributed, "all_sum", side_effect=coll.all_sum),
            mock.patch.object(mx.distributed, "all_gather", side_effect=coll.all_gather),
        ):
            t0 = threading.Thread(target=_worker, args=(0, model_r0))
            t1 = threading.Thread(target=_worker, args=(1, model_r1))
            t0.start()
            t1.start()
            t0.join()
            t1.join()

        if errors:
            raise errors[0]
        return results[0], results[1]
