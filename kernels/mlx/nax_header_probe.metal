// SPDX-License-Identifier: Apache-2.0
// Apple Silicon M5+ Metal 4 NAX header extensions and runtime capability probe (MSL 4.0+).
// Attribution (Apache-2.0): Selected Metal 4 NAX kernel design patterns below
// are inspired by / adapted from TurboNAX (https://github.com/davidtai/turbonax,
// Copyright (c) 2026 David Tai, Apache License 2.0) — specifically:
//   - Cooperative-tensor validity mask (`is_valid_element` / capacity-overflow
//     `NaN` guard, cf. TurboNAX `src/mpp.metal`),
//   - 1-simdgroup Split-K W8A16 `bfloat x int8 -> float` NAX schedule for small-M
//     (`2 <= M <= 32`) with zero activation-quantization loss (cf. TurboNAX
//     `src/w8a8/hint8_w8a16_hw.metal` and `hint8_nax_narrow.metal`),
//   - Per-block `B128F/RF` (`g=128` activation block scales, per-row weight
//     scales) `int8 x int8 -> int32` NAX GEMM with `relaxed=false`, 2D tile
//     swizzle, zero-spill single-accumulator `CAP=64` scheduling, and full-tile
//     `dT.store` vs edge-tile element stores (cf. TurboNAX `src/w8a8/w8a8_fold.metal`
//     and `src/kernels/gemm.metal`).
// See `utq/THIRD_PARTY_NOTICES.md` and `utq/NOTICE` for full attribution.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_HEADER_EXT ===
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constant constexpr float UTQ_I8_SC_INV = 1.0f / (127.0f * 128.0f);

// Bit-level IEEE-754 NaN/Inf classification (immune to Metal -ffast-math optimizations)
inline bool utq_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}
inline bool utq_is_inf_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

template <int CAP>
struct UtqFullMask {
    static constant constexpr ulong value = (1ul << uint(CAP)) - 1ul;
};
template <>
struct UtqFullMask<64> {
    static constant constexpr ulong value = ~0ul;
};

template <int CAP, typename C>
inline ulong utq_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "CAP <= 64");
    const int cap = int(c.get_capacity());
    over = over || (cap > CAP);
    ulong m = 0ul;
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) {
        if (int(i) < cap && c.is_valid_element(i)) {
            m |= (1ul << uint(i));
        }
    }
    return m;
}

template <uint LUT_SZ, uint NTHREADS>
inline void utq_load_lut_i8_tg(const device int8_t* lut_i8, threadgroup int8_t* s_lut, uint tid) {
    constexpr uint NV4 = LUT_SZ >> 2;
    const device char4* src4 = reinterpret_cast<const device char4*>(lut_i8);
    threadgroup char4*  dst4 = reinterpret_cast<threadgroup char4*>(s_lut);
    for (uint i = tid; i < NV4; i += NTHREADS) {
        dst4[i] = src4[i];
    }
}

template <uint LUT_SZ, uint NTHREADS>
inline void utq_load_lut_i8_tg(const constant int8_t* lut_i8, threadgroup int8_t* s_lut, uint tid) {
    constexpr uint NV4 = LUT_SZ >> 2;
    const constant char4* src4 = reinterpret_cast<const constant char4*>(lut_i8);
    threadgroup char4*    dst4 = reinterpret_cast<threadgroup char4*>(s_lut);
    for (uint i = tid; i < NV4; i += NTHREADS) {
        dst4[i] = src4[i];
    }
}
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_HEADER_EXT ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_PROBE_HEADER ===
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_PROBE_HEADER ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_PROBE_SRC ===
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tAf(
        const_cast<device bfloat*>(a_bf16), dextents<int32_t, 2>(32, 16), array<int32_t, 2>({1, 32}));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tAi(
        const_cast<device int8_t*>(a_i8), dextents<int32_t, 2>(32, 16), array<int32_t, 2>({1, 32}));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device int8_t*>(b_i8), dextents<int32_t, 2>(32, 16), array<int32_t, 2>({1, 32}));
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op_f;
    matmul2d<desc, execution_simdgroup> op_i;
    auto sf = tAf.slice<32, 16>(0, 0);
    auto si = tAi.slice<32, 16>(0, 0);
    auto sb = tB.slice<32, 16>(0, 0);
    auto cf = op_f.get_destination_cooperative_tensor<decltype(sf), decltype(sb), float>();
    auto ci = op_i.get_destination_cooperative_tensor<decltype(si), decltype(sb), int32_t>();
    op_f.run(sf, sb, cf);
    op_i.run(si, sb, ci);
    const int cap_f = int(cf.get_capacity());
    for (int i = 0; i < cap_f; ++i) {
        if (cf.is_valid_element(i)) {
            const auto idx = cf.get_multidimensional_index(i);
            out_f[idx[1] * 16 + idx[0]] = cf[i];
        }
    }
    const int cap_i = int(ci.get_capacity());
    for (int i = 0; i < cap_i; ++i) {
        if (ci.is_valid_element(i)) {
            const auto idx = ci.get_multidimensional_index(i);
            out_i[idx[1] * 16 + idx[0]] = ci[i];
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_PROBE_SRC ===
