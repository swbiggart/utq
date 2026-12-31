# SPDX-License-Identifier: Apache-2.0
"""MultiRate shader compilation and opt-in tests on Apple Silicon."""
from __future__ import annotations

import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_utq_multirate_dispatch import _has_xcrun_metal, _make_ragged_proj
from utq._core.env import temporary_env
from utq._native_mlx import load_mlx_shader
from utq.mlx import multi_rate as mr
from utq.mlx.kernels import _has_nax_metal4
from utq_mlx_fixtures import HAS_MLX

PAIRS = ((0, 5), (0, 6), (0, 7), (2, 8), (2, 9))


def _kernel(name, specs, bindings, section):
    args = []
    for i, raw in enumerate(specs.split(",")):
        parts = raw.split()
        space, typ, var = parts if len(parts) == 3 else ("device", parts[0], parts[1])
        args.append(f"const {space} {typ}* {var} [[buffer({i})]]")
    args.append(f"device bfloat* out [[buffer({len(args)})]]")
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    for n in ("thread_index_in_threadgroup", "simdgroup_index_in_threadgroup", "thread_index_in_simdgroup"):
        args.append(f"uint {n} [[{n}]]")
    constants = ", ".join(f"{k}={v}" for k, v in bindings)
    return (
        f"kernel void {name}({', '.join(args)}) {{\n"
        f"using OutT = bfloat; constexpr int {constants};\n"
        + load_mlx_shader(section) + "\n}\n"
    )


@unittest.skipUnless(_has_xcrun_metal(), "requires Xcode Metal compiler")
class TestMultiRateCompile(unittest.TestCase):
    def _compile(self, code, nax=False):
        header = "_UTQ_MLX_LM_NAX_HEADER" if nax else "_UTQ_MLX_LM_HEADER"
        src = "\n".join(("#include <metal_stdlib>", "using namespace metal;", load_mlx_shader(header),
                         load_mlx_shader("_UTQ_MLX_MULTI_RATE_HEADER"), code))
        std, min_version = ("metal4.0", "26.0") if nax else ("metal3.2", "15.0")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mr.metal"
            path.write_text(src, encoding="utf-8")
            res = subprocess.run([
                "xcrun", "-sdk", "macosx", "metal", f"-std={std}", f"-mmacosx-version-min={min_version}",
                "-O3", "-Wall", "-Wextra", "-Wno-unused-const-variable", "-Werror",
                "-c", str(path), "-o", str(path.with_suffix(".air")),
            ], capture_output=True, text=True)
            if nax and "invalid value 'metal4.0'" in res.stderr:
                self.skipTest("Metal 4 SDK unavailable")
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_prefill(self):
        specs = (
            "half x,float x_scale,uint tok_order,uint order,uint tiles,uint wg_flat,uint wu_flat,"
            "ulong g_word_off,ulong u_word_off,uchar e_rate_cb,float gs_row,float us_row,"
            "float g_bias,float u_bias,half lut_all,uint params"
        )
        for nax in (False, True):
            section = "_UTQ_MLX_NAX_MULTI_PRE_SRC" if nax else "_UTQ_MLX_MULTI_PRE_SRC"
            code = ""
            for pairs in (PAIRS[:2], PAIRS, PAIRS + ((0, 2), (1, 8), (2, 16))):
                for gu in (0, 1):
                    bindings = [
                        *mr._slot_tpl(pairs), ("GU", gu), ("USE_TOK_ORDER", gu), ("OUT_SCATTER", 1 - gu),
                        ("HAS_BIAS", 1), ("ACT_MODE", 0), ("ACT_LIM_U32", 0), ("ACT_BETA_U32", 0),
                    ]
                    code += _kernel(f"pre_{len(pairs)}_{gu}", specs, bindings, section)
            with self.subTest(nax=nax):
                self._compile(code, nax)

    def test_group_decode(self):
        specs = (
            "bfloat x,uint groups,uint eids,uint s_u,uint wg_flat,uint wu_flat,ulong g_word_off,"
            "ulong u_word_off,uchar e_rate_cb,float gs_row,float us_row,float g_bias,float u_bias,"
            "half lut_all,uint params"
        )
        slots_src = load_mlx_shader("_UTQ_MLX_MULTI_GROUP_SLOTS_SRC")
        code = (
            f"kernel void group_slots_dev(const device uint* eids [[buffer(0)]], const device uint* params [[buffer(1)]], "
            f"device uint* groups [[buffer(2)]], uint3 thread_position_in_grid [[thread_position_in_grid]], "
            f"uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {{\n{slots_src}\n}}\n"
            f"kernel void group_slots_const(const constant uint* eids [[buffer(0)]], const constant uint* params [[buffer(1)]], "
            f"device uint* groups [[buffer(2)]], uint3 thread_position_in_grid [[thread_position_in_grid]], "
            f"uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]) {{\n{slots_src}\n}}\n"
            + load_mlx_shader("_UTQ_MLX_MULTI_GROUP_HEADER")
        )
        for gu in (0, 1):
            for half in (0, 1):
                pairs = PAIRS if half else (*PAIRS, (0, 2), (1, 13), (2, 16))
                splits = [8 if r < 9 else 4 for _, r in pairs]
                bindings = [
                    *mr._slot_tpl(pairs, splits), ("GU", gu), ("ACC_HALF", half),
                    ("SU_PER_E", 1), ("X_PER_SLOT", 1 - gu), ("HAS_BIAS", 1), ("ACT_MODE", 0),
                    ("ACT_LIM_U32", 0), ("ACT_BETA_U32", 0),
                ]
                code += _kernel(f"group_{gu}_{half}", specs, bindings, "_UTQ_MLX_MULTI_GROUP_SRC")
        # MLX emits constant address space for buffers with < 8 elements (e.g., 4-word shared s_u).
        const_specs = (
            "constant bfloat x,uint groups,constant uint eids,constant uint s_u,uint wg_flat,uint wu_flat,"
            "ulong g_word_off,ulong u_word_off,uchar e_rate_cb,float gs_row,float us_row,"
            "constant float g_bias,constant float u_bias,half lut_all,uint params"
        )
        for gu, su_per_e, act_mode in ((0, 0, 1), (1, 1, 2)):
            pairs = PAIRS[:3]
            splits = [8] * len(pairs)
            bindings = [
                *mr._slot_tpl(pairs, splits), ("GU", gu), ("ACC_HALF", 0),
                ("SU_PER_E", su_per_e), ("X_PER_SLOT", 1 - gu), ("HAS_BIAS", 1),
                ("ACT_MODE", act_mode), ("ACT_LIM_U32", 0), ("ACT_BETA_U32", 0),
            ]
            code += _kernel(f"group_const_{gu}_{su_per_e}_{act_mode}", const_specs, bindings, "_UTQ_MLX_MULTI_GROUP_SRC")
        self._compile(code)


def _switch(mx, *, per_expert=False, threshold=2, h=256, inter=128):
    from utq.mlx import UTQMLXPerExpertSwitchGLU

    pairs = list(PAIRS) + [PAIRS[1], PAIRS[3], PAIRS[0]]
    e = len(pairs)
    keys = iter(mx.random.split(mx.random.key(311), 8))

    def signs(k):
        shape = (e, k // 32) if per_expert else (k // 32,)
        return mx.random.randint(0, 1 << 30, shape, dtype=mx.uint32, key=next(keys))

    shared = signs(h)
    return UTQMLXPerExpertSwitchGLU(
        _make_ragged_proj(pairs, inter, h, shared, next(keys)),
        _make_ragged_proj(pairs, inter, h, shared, next(keys)),
        _make_ragged_proj(pairs, h, inter, signs(inter), next(keys)),
        gate_bias=mx.random.normal((e, inter), key=next(keys)) * 0.02,
        up_bias=mx.random.normal((e, inter), key=next(keys)) * 0.02,
        down_bias=mx.random.normal((e, h), key=next(keys)) * 0.02,
        layout="lane_major", prefill_threshold=threshold, min_slots_per_expert=1.0,
    )


@unittest.skipUnless(HAS_MLX, "requires opt-in MLX Metal")
class TestMultiRatePrefill(unittest.TestCase):
    def _case(self, mx, per_expert, *, rows=256, top_k=4):
        sw = _switch(mx, per_expert=per_expert)
        plan = mr.MultiRate(sw)
        self.assertEqual(plan.gate["pairs"], PAIRS)
        self.assertTrue(plan.can_fuse_gu)
        # Seven sparse tiles plus full tiles and a partial tail, in non-expert order.
        slots = rows * top_k
        lead = (1, 2, 3, 8, 9, 17, 32)
        ids = [e for e, count in enumerate((*lead, slots - sum(lead) - 3)) for _ in range(count)]
        ids += [-1, 8, 99]
        random.Random(14).shuffle(ids)
        ids = mx.array(ids, dtype=mx.int32).reshape(1, rows, top_k)
        x = mx.random.normal((1, rows, 256), dtype=mx.bfloat16, key=mx.random.key(516))
        return sw, plan, x, ids

    def _check(self, mx, ids, out, ref):
        self.assertTrue(mx.all(mx.isfinite(out)).item())
        mask = ((ids < 0) | (ids >= 8))[..., None]
        self.assertFalse(mx.any(mx.where(mask, out != 0, False)).item())
        delta = out.astype(mx.float32) - ref.astype(mx.float32)
        self.assertLess(mx.mean(delta * delta).item(), 0.005**2 * mx.mean(ref.astype(mx.float32) ** 2).item())
        # Keep single-row experts visible even when the largest expert dominates the batch.
        for e in range(8):
            active = (ids == e)[..., None]
            error = mx.sum(mx.where(active, delta * delta, 0)).item()
            norm = mx.sum(mx.where(active, ref.astype(mx.float32) ** 2, 0)).item()
            self.assertLess(error, 0.01**2 * norm, e)

    def test_sparse_tiles_and_overrides(self):
        import mlx.core as mx

        sw, plan, x, ids = self._case(mx, False, rows=512, top_k=8)
        baseline = mr._get_mr_kernels()
        for flags in ({"UTQ_MLX_NAX_MOE": "0"}, {"UTQ_MLX_NAX_MOE": "1", "UTQ_MLX_DISABLE_NAX": "1"}):
            pre = mock.Mock(wraps=baseline["pre"])
            with temporary_env(flags), mock.patch.object(mr, "_get_mr_kernels", return_value={"pre": pre}):
                out = plan.run(sw, x, ids)
                ref = sw._call_buckets(x, ids)
                self.assertEqual(pre.call_count, 2)
                self._check(mx, ids, out, ref)

    def test_nax_prefill(self):
        import mlx.core as mx

        if not _has_nax_metal4(mx):
            self.skipTest("requires Metal 4 NAX")
        # Below the 4096-slot crossover stays on MSL 3.2 even when NAX is enabled.
        sw_small, plan_small, x_small, ids_small = self._case(mx, False, rows=256, top_k=4)
        msl = mock.Mock(wraps=mr._get_mr_kernels()["pre"])
        with temporary_env({"UTQ_MLX_NAX_MOE": "1"}), mock.patch.object(
            mr, "_get_mr_kernels", return_value={"pre": msl}
        ):
            plan_small.run(sw_small, x_small, ids_small)
            self.assertEqual(msl.call_count, 2)
        for per_expert in (False, True):
            sw, plan, x, ids = self._case(mx, per_expert, rows=512, top_k=8)
            with temporary_env({"UTQ_MLX_NAX_MOE": "0"}):
                ref = plan.run(sw, x, ids)
            pre = mock.Mock(wraps=mr._multi_prefill_kernel(True))
            with temporary_env({"UTQ_MLX_NAX_MOE": "1"}), mock.patch.object(
                mr, "_multi_prefill_kernel", return_value=pre
            ):
                out = plan.run(sw, x, ids)
                self.assertEqual(pre.call_count, 2)
                self._check(mx, ids, out, ref)

    def test_wide_sentinels(self):
        import mlx.core as mx

        sw = _switch(mx, threshold=16)
        plan = mr.MultiRate(sw)
        x = mx.ones((2, 256), dtype=mx.bfloat16)
        for dtype, invalid in ((mx.int64, -(1 << 32)), (mx.uint64, 1 << 32)):
            ids = mx.array([[0, invalid], [invalid, 0]], dtype=dtype)
            out = plan.run(sw, x, ids)
            self.assertTrue(mx.all(out[0, 1] == 0).item())
            self.assertTrue(mx.all(out[1, 0] == 0).item())
            self.assertTrue(mx.any(out[0, 0] != 0).item())


@unittest.skipUnless(HAS_MLX, "requires opt-in MLX Metal")
class TestMultiRateGroupDecode(unittest.TestCase):
    def test_repeated_slots(self):
        import mlx.core as mx
        from utq.mlx import multi_rate_decode as dec

        counts = (1, 2, 3, 4, 5, 8, 2, 4)
        slots = [e for e, count in enumerate(counts) for _ in range(count)] + [-1, 8, 32]
        random.Random(111).shuffle(slots)
        ids = mx.array(slots, dtype=mx.int32).reshape(1, 8, 4)
        for dtype, per_expert in ((mx.bfloat16, True), (mx.float16, False), (mx.float32, False)):
            with self.subTest(dtype=dtype):
                sw = _switch(mx, per_expert=per_expert, threshold=64, h=1024, inter=256)
                plan = mr.MultiRate(sw)
                x = mx.random.normal((1, 8, 1024), dtype=dtype, key=mx.random.key(615))
                base = mr._get_mr_kernels()
                down = mock.Mock(wraps=base["dec_proj"])
                with temporary_env({"UTQ_MLX_MOE_GROUP_DECODE": "0"}), mock.patch.object(
                    mr, "_get_mr_kernels", return_value={**base, "dec_proj": down}
                ):
                    ref = plan.run(sw, x, ids)
                    down.assert_called_once()
                    ref_hidden = down.call_args.kwargs["inputs"][0]

                kernel = mock.Mock(wraps=dec._group_kernel())
                with temporary_env({"UTQ_MLX_MOE_GROUP_DECODE": "1"}), mock.patch.object(
                    dec, "_group_kernel", return_value=kernel
                ):
                    out = plan.run(sw, x, ids)
                self.assertEqual(kernel.call_count, 2)
                gu, dn = [call.kwargs for call in kernel.call_args_list]
                self.assertEqual(dict(gu["template"])["GU"], 1)
                self.assertEqual(dict(dn["template"])["X_PER_SLOT"], 1)
                groups, eids = gu["inputs"][1:3]
                self.assertIs(groups, dn["inputs"][1])
                self.assertIs(eids, dn["inputs"][2])
                invalid_id = 0xFFFFFFFF
                raw_ids = eids.tolist()
                seen = [0] * len(raw_ids)
                for i, row in enumerate(groups.tolist()):
                    if seen[i]:
                        self.assertEqual(row, [invalid_id] * 4)
                        continue
                    self.assertEqual(row[0], i)
                    nxt = i
                    for slot in row:
                        while nxt < len(raw_ids) and raw_ids[nxt] != raw_ids[i]:
                            nxt += 1
                        want_slot = nxt if nxt < len(raw_ids) else invalid_id
                        self.assertEqual(slot, want_slot)
                        if slot != invalid_id:
                            seen[slot] += 1
                        nxt = nxt + 1 if raw_ids[i] < 8 else len(raw_ids)
                self.assertEqual(seen, [1] * len(raw_ids))
                hidden = dn["inputs"][0]
                for got, want in ((hidden, ref_hidden), (out, ref)):
                    self.assertTrue(mx.all(mx.isfinite(got)).item())
                    self.assertTrue(mx.array_equal(got, want).item())
                    invalid = ((ids < 0) | (ids >= 8)).reshape(-1, 1)
                    self.assertFalse(mx.any(mx.where(invalid, got.reshape(32, -1) != 0, False)).item())


    def test_decode_boundaries_and_default(self):
        import mlx.core as mx

        sw = _switch(mx, threshold=33)
        plan = mr.MultiRate(sw)
        x = mx.random.normal((33, 256), dtype=mx.bfloat16, key=mx.random.key(514))
        ids = (mx.arange(33 * 8, dtype=mx.uint32) % 8).reshape(33, 8)
        with mock.patch.dict(os.environ), mock.patch.object(
            mr, "run_grouped_decode", wraps=mr.run_grouped_decode
        ) as grouped:
            os.environ.pop("UTQ_MLX_MOE_GROUP_DECODE", None)
            for rows in (1, 2, 4, 8, 16, 32, 33):
                with self.subTest(rows=rows):
                    grouped.reset_mock()
                    out = plan.run(sw, x[:rows], ids[:rows])
                    self.assertEqual(grouped.call_count, int(2 <= rows <= 32))
                    with temporary_env({"UTQ_MLX_MOE_GROUP_DECODE": "0"}):
                        ref = plan.run(sw, x[:rows], ids[:rows])
                    self.assertTrue(mx.array_equal(out, ref).item())


@unittest.skipUnless(HAS_MLX, "requires opt-in MLX Metal")
class TestMultiRatePlans(unittest.TestCase):
    def test_parallel_tiles_match_serial_with_sentinels(self):
        import mlx.core as mx

        if not _has_nax_metal4(mx):
            self.skipTest("requires Metal 4 NAX")
        plan = object.__new__(mr.MultiRate)
        plan.mx = mx
        serial = mr._get_kernels()["moe_build_tiles"]
        for experts in (4, 64, 256, 384, 512, 600):
            plan.num_e = experts
            plan._pcache = mr._ParamsCache()
            for length in (512, 2048, 4096):
                slots = length * 8
                ids = mx.random.randint(0, experts, (slots - 3,), key=mx.random.key(length + experts))
                ids = mx.concatenate([ids, mx.array([-1, experts, experts + 5])])
                ids = mx.sort(mx.where((ids < 0) | (ids >= experts), experts, ids).astype(mx.uint32))
                for bm in (32, 64):
                    capacity = min(slots, experts + 1 + slots // bm)
                    with self.subTest(experts=experts, length=length, bm=bm), mock.patch.object(
                        mr, "_nax_dual_tile_kernel", wraps=mr._nax_dual_tile_kernel
                    ) as parallel:
                        actual = plan._build_tiles(ids, slots, bm, capacity)
                        self.assertEqual(parallel.call_count, int(bm == 64 and experts <= 512))
                        expected, count = serial(
                            inputs=[ids, mx.array([slots, bm, capacity, 0], dtype=mx.uint32)],
                            grid=(1, 1, 1), threadgroup=(1, 1, 1),
                            output_shapes=[(capacity, 4), (1,)], output_dtypes=[mx.uint32, mx.uint32],
                        )
                        self.assertTrue(mx.array_equal(actual, expected).item())
                        self.assertEqual(actual[int(count.item()) - 1].tolist(), [experts, slots - 3, 3, 0])

    def test_snapshot_rejects_changed_bindings_and_geometry(self):
        import mlx.core as mx

        sw = _switch(mx)
        plan = mr.MultiRate(sw)
        sub = sw.buckets[-1]
        self.assertTrue(plan.matches(sw))
        for role in ("gate", "up", "down"):
            for field in ("trellis", "s_row", "s_u", "bias"):
                key = f"{role}_{field}"
                original = sub[key]
                sub[key] = mx.zeros_like(original)
                self.assertFalse(plan.matches(sw), key)
                sub[key] = original
            bank = sw._multi_banks[role]
            for key in ("w_flat", "s_u", "s_row", "word_off", "rate_cb"):
                original = bank[key]
                bank[key] = mx.zeros_like(original)
                self.assertFalse(plan.matches(sw), key)
                bank[key] = original
        for obj in (sw, sub):
            for key, value in (("strict_bounds", True), ("_all_reduce_group", object())):
                original = getattr(obj, key)
                setattr(obj, key, value)
                self.assertFalse(plan.matches(sw), key)
                setattr(obj, key, original)
        for key in ("act_mode", "gate_codebook_id", "down_padded_in", "swiglu_limit"):
            original = getattr(sub, key)
            setattr(sub, key, original + 1)
            self.assertFalse(plan.matches(sw), key)
            setattr(sub, key, original)
        self.assertTrue(plan.matches(sw))
        bias = sw.pop("gate_bias")
        self.assertFalse(plan.matches(sw))
        unbiased = mr.MultiRate(sw)
        sw["gate_bias"] = bias
        self.assertFalse(unbiased.matches(sw))
        self.assertTrue(plan.matches(sw))
        sw["gate_bias"] = mx.zeros_like(bias)
        self.assertFalse(plan.matches(sw))
        sw["gate_bias"] = bias
        sw.buckets.reverse()
        self.assertFalse(plan.matches(sw))

    def test_deferred_host_keeps_lazy_switch_dispatch(self):
        import mlx.core as mx
        from utq.mlx._state import _STANDALONE_FAST_PATHS

        token = _STANDALONE_FAST_PATHS.set(False)
        try:
            sw = _switch(mx)
        finally:
            _STANDALONE_FAST_PATHS.reset(token)
        x = mx.ones((1, 1, 256), dtype=mx.bfloat16)
        ids = mx.arange(8, dtype=mx.uint32).reshape(1, 1, 8)
        self.assertTrue(mx.array_equal(sw(x, ids), sw._call_buckets(x, ids)).item())
        self.assertIsInstance(sw._multi_rate, mr.MultiRate)

    def test_static_launch_reuse_and_compiled_verify(self):
        import mlx.core as mx

        sw = _switch(mx, threshold=32)
        plan = mr.MultiRate(sw)
        ids = (mx.arange(64, dtype=mx.uint32) % 8).reshape(1, 8, 8)
        x = mx.random.normal((1, 8, 256), dtype=mx.bfloat16, key=mx.random.key(23))

        @mx.compile
        def trace(inp, indices):
            return plan.run(sw, inp, indices, exact_rows=True)

        with mock.patch.object(mr, "_slot_tpl", wraps=mr._slot_tpl) as slots:
            mx.eval(trace(x[:, :1], ids[:, :1]))
            self.assertEqual(slots.call_count, 2)
            rows = mx.concatenate([plan.run(sw, x[:, i:i + 1], ids[:, i:i + 1]) for i in range(8)], axis=1)
            self.assertEqual(slots.call_count, 2)
        for m in range(1, 9):
            self.assertTrue(mx.array_equal(trace(x[:, :m], ids[:, :m]), rows[:, :m]).item(), m)
        with temporary_env({"UTQ_MLX_MOE_GROUP_DECODE": "0"}):
            for dtype in (mx.float16, mx.float32, mx.bfloat16):
                inp, indices = x[:, :2].astype(dtype), ids[:, :2, :4]
                self.assertTrue(mx.array_equal(plan.run(sw, inp, indices), sw._call_buckets(inp, indices)).item())

    def test_compiled_route_preserves_verifier_rounding(self):
        import mlx.core as mx
        import mlx.nn as nn
        from utq.mlx import UTQMLXLinear
        from utq.mlx.omlx_route import ExactSharedExpertPlan, verifier_topk

        try:
            from mlx_vlm.models.activations import swiglu
            from omlx.patches import qwen35_moe_router as router
        except ImportError:
            self.skipTest("requires mlx-vlm and oMLX")

        sw = _switch(mx, threshold=32)
        plan = mr.MultiRate(sw)
        block = nn.Module()
        block.shared_expert = nn.Module()
        block.shared_expert_gate = nn.Linear(256, 1, bias=False)
        block.shared_expert_gate.set_dtype(mx.bfloat16)
        sh = block.shared_expert
        for role, n, k in (("gate", 128, 256), ("up", 128, 256), ("down", 256, 128)):
            words = mx.random.randint(0, 1 << 30, (n // 32, k // 8, 24), dtype=mx.uint32, key=mx.random.key(n))
            signs = sw.buckets[0][role + "_s_u"]
            sh[role + "_proj"] = UTQMLXLinear(words, mx.full((n,), 0.03), signs, 0, layout="lane_major")
        shared = ExactSharedExpertPlan(block, UTQMLXLinear, nn.Linear)
        x = mx.random.normal((1, 8, 256), dtype=mx.bfloat16, key=mx.random.key(97))
        logits = mx.random.normal((1, 8, 8), dtype=mx.bfloat16, key=mx.random.key(43))

        @mx.compile
        def trace(inp, gates, *weights):
            indices, scores = verifier_topk(mx, gates, 8)
            routed = plan.run(sw, inp, indices, exact_rows=True)
            return shared.run(inp, routed, scores, weights)

        def reference(inp, gates):
            probs = mx.softmax(gates, axis=-1, precise=True)
            ids = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:]
            scores = mx.take_along_axis(probs, ids, axis=-1)
            scores = scores / scores.sum(axis=-1, keepdims=True)
            routed = sw._call_buckets(inp, ids)
            expert = sh.down_proj(swiglu(sh.gate_proj(inp), sh.up_proj(inp)))
            return (routed * scores[..., None]).sum(axis=-2) + mx.sigmoid(block.shared_expert_gate(inp)) * expert

        ref = mx.concatenate([reference(x[:, i:i + 1], logits[:, i:i + 1]) for i in range(8)], axis=1)
        with mock.patch.object(router, "fused_moe_combine", wraps=router.fused_moe_combine) as combine:
            for width in range(1, 9):
                out = trace(x[:, :width], logits[:, :width], *shared.live_weights(block))
                self.assertTrue(mx.array_equal(out, ref[:, :width]).item(), width)
            self.assertTrue(combine.called)
