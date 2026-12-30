// SPDX-License-Identifier: Apache-2.0
//
// Provenance (Apache-2.0 §4(b)): High-level TILE_32x8 block-8 LDLQ trellis
// architecture is informed by TensorFold (https://github.com/ashhart/TensorFold,
// Apache-2.0). Implemented cleanly for utq.v1 little-endian LSB-first circular
// ring bitstream, right-shift coalesced Viterbi DP, 0x6B859E4Du integer hash,
// and analytical Gaussian signed int8 codebooks (gauss128_i8 / gauss512_i8 / gauss1024_i8).
// See utq/NOTICE.
//
// utq.v1 — Production NVIDIA CUDA L=16 Right-Shift WVA + Block-8 LDLQ Encoder
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include "utq_v1.h"

using namespace utq;

namespace {

static constexpr int TRELLIS_S = 65536;
// Reduced-state lazy-emission scratch bounds:
//  - scratch_cost: used by rate_x2 == 2 (buf_a = 128 KB + buf_b = 128 KB in L2 = 65536 floats/slot)
//                  and rate_x2 in {3, 4} (buf_a = 64 KB SMEM, buf_b = 64 KB L2)
//  - scratch_bp:   every rate_x2 in 2..16 needs <= 128 * 16384 = 2 MB/slot
//                  (rate_x2 == 2 packs two 2-bit drop_pairs per byte at index hi)
static constexpr size_t COST_SLOT_FLOATS = 65536u;
static constexpr size_t BP_SLOT_BYTES    = 128u * 16384u;

#define UTQ_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[utq_trellis_enc] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

template <uint32_t CB_ID>
__device__ __forceinline__ float eval_cb_signed(uint32_t s, const float* __restrict__ s_lut_signed) {
    constexpr uint32_t SHIFT = (CB_ID == CB_GAUSS128_I8) ? 25u : ((CB_ID == CB_GAUSS512_I8) ? 23u : 22u);
    return s_lut_signed[(s * MUL_CONST) >> SHIFT];
}

// Self-inverse 4-float (16-byte / LDS.128) 32-bank XOR swizzle:
// Maps float4 group index `g = idx >> 2` -> `g ^ ((g >> SH4) & 7u)` while keeping
// the low 2 bits (`idx & 3`) contiguous for conflict-free float4 loads (LDS.128)
// and conflict-free float stores (STS.32). Exact identity for all q < (1 << SH4):
//   swz4_grp<SH4>(g_base | q) == swz4_grp<SH4>(g_base) ^ q
template <int SH4>
__device__ __forceinline__ uint32_t swz4_grp(uint32_t g) {
    return g ^ ((g >> SH4) & 7u);
}

template <int SH4>
__device__ __forceinline__ uint32_t swz4_flt(uint32_t idx) {
    return (swz4_grp<SH4>(idx >> 2) << 2) | (idx & 3u);
}

// Precompute `s_d[h] = (s_lut_signed[h] - w) * swt` across all FULL entries (bit-identical FP32 when swt==1.0f!)
// Eliminates 65,536 FSUBs per Viterbi step with zero extra CTA barriers via double-buffering.
template <int FULL, int BLOCK_THREADS>
__device__ __forceinline__ void fill_sd_table(
    float w,
    float swt,
    const float* __restrict__ s_lut_signed,
    float* __restrict__ s_d
) {
    for (int h = static_cast<int>(threadIdx.x); h < FULL; h += BLOCK_THREADS) {
        s_d[h] = __fmul_rn(s_lut_signed[h] - w, swt);
    }
}

// Enable zero-extra-barrier double-buffered s_d whenever it preserves target CTAs/SM & 0 spills!
template <uint32_t CB_ID, uint32_t RATE_X2>
__host__ __device__ static constexpr bool use_sd_for_config() {
    if constexpr (CB_ID == CB_GAUSS128_I8) return true; // 1-2 KB total static smem; compile-time constant base!
    if constexpr (RATE_X2 >= 9u) return true;         // 8..24 KB dyn + 14 KB static <= 38 KB -> 2 CTAs/SM!
    return false;
}

// ============================================================================
// Path A: 100% SMEM-Resident Lazy-Emission 1-Step Viterbi with LDS.128 float4
//         (RATE_X2 in 9..16, 4.5..8.0 bpw)
//
// Zero global cost-buffer traffic! Ping-pong `s_best_even[M0]` / `s_best_odd[M1]`
// lives 100% in shared memory (8 KB at 6.0b .. 24 KB at 4.5b), enabling 2 CTAs/SM
// at 512 threads (67% occupancy, <= 48 KB/CTA with double-buffered s_d!) or
// 1024-thread wide CTAs when total_tiles <= SM count.
// ============================================================================
template <uint32_t CB_ID, int K_PREV, int K_CUR, bool WRITE_BP, bool SUB_M1, bool USE_SD, int BLOCK_THREADS>
__device__ __forceinline__ void viterbi_lazy_step_smem4(
    float w_prev,
    float swt_prev,
    float m1,
    const float* __restrict__ s_lut_or_d,
    const float* __restrict__ s_best_prev,
    float* __restrict__ s_best_cur,
    uint8_t* __restrict__ bp_row
) {
    constexpr uint32_t SHIFT     = (CB_ID == CB_GAUSS128_I8) ? 25u : ((CB_ID == CB_GAUSS512_I8) ? 23u : 22u);
    constexpr int      B_CUR     = 1 << K_CUR;
    constexpr int      NQ        = B_CUR >> 2;
    constexpr int      M_CUR     = TRELLIS_S >> K_CUR;
    constexpr uint32_t MASK_PREV = static_cast<uint32_t>((TRELLIS_S >> K_PREV) - 1);
    constexpr int      SH4_READ  = (K_CUR >= 6) ? K_CUR - 2 : 3;
    constexpr int      SH4_WRITE = (K_PREV >= 6) ? K_PREV - 2 : 3;
    static_assert(K_CUR >= 4 && K_CUR <= 8, "smem4 supports K_CUR in 4..8");

    const float4* __restrict__ prev4 = reinterpret_cast<const float4*>(s_best_prev);
    const int tid = static_cast<int>(threadIdx.x);

    auto eval_d = [&](uint32_t h_sh) __attribute__((always_inline)) -> float {
        const float v = s_lut_or_d[h_sh];
        if constexpr (USE_SD) {
            (void)swt_prev;
            return v;
        } else {
            return __fmul_rn(v - w_prev, swt_prev);
        }
    };

    for (int lo = tid; lo < M_CUR; lo += BLOCK_THREADS) {
        const uint32_t s_base = static_cast<uint32_t>(lo) << K_CUR;
        const uint32_t h_base = s_base * MUL_CONST;
        const uint32_t g_base = (s_base & MASK_PREV) >> 2;
        const uint32_t g_swz0 = swz4_grp<SH4_READ>(g_base);

        float best;
        uint32_t best_drop = 0u;
        {
            const float4 pv = prev4[g_swz0];
            const float d0 = eval_d(h_base >> SHIFT);
            const float d1 = eval_d((h_base + MUL_CONST) >> SHIFT);
            const float d2 = eval_d((h_base + 2u * MUL_CONST) >> SHIFT);
            const float d3 = eval_d((h_base + 3u * MUL_CONST) >> SHIFT);
            float c0 = fmaf(d0, d0, pv.x);
            float c1 = fmaf(d1, d1, pv.y);
            float c2 = fmaf(d2, d2, pv.z);
            float c3 = fmaf(d3, d3, pv.w);
            if constexpr (SUB_M1) { c0 -= m1; c1 -= m1; c2 -= m1; c3 -= m1; }
            best = c0;
            if constexpr (WRITE_BP) {
                if (c1 < best) { best = c1; best_drop = 1u; }
                if (c2 < best) { best = c2; best_drop = 2u; }
                if (c3 < best) { best = c3; best_drop = 3u; }
            } else {
                best = fminf(fminf(best, c1), fminf(c2, c3));
            }
        }

        #pragma unroll 1
        for (int q = 1; q < NQ; ++q) {
            const float4 pv = prev4[g_swz0 ^ static_cast<uint32_t>(q)];
            const uint32_t base_d = static_cast<uint32_t>(q << 2);
            const uint32_t hq = h_base + base_d * MUL_CONST;
            const float d0 = eval_d(hq >> SHIFT);
            const float d1 = eval_d((hq + MUL_CONST) >> SHIFT);
            const float d2 = eval_d((hq + 2u * MUL_CONST) >> SHIFT);
            const float d3 = eval_d((hq + 3u * MUL_CONST) >> SHIFT);
            float c0 = fmaf(d0, d0, pv.x);
            float c1 = fmaf(d1, d1, pv.y);
            float c2 = fmaf(d2, d2, pv.z);
            float c3 = fmaf(d3, d3, pv.w);
            if constexpr (SUB_M1) { c0 -= m1; c1 -= m1; c2 -= m1; c3 -= m1; }
            if constexpr (WRITE_BP) {
                if (c0 < best) { best = c0; best_drop = base_d; }
                if (c1 < best) { best = c1; best_drop = base_d + 1u; }
                if (c2 < best) { best = c2; best_drop = base_d + 2u; }
                if (c3 < best) { best = c3; best_drop = base_d + 3u; }
            } else {
                best = fminf(fminf(best, c0), fminf(c1, fminf(c2, c3)));
            }
        }

        s_best_cur[swz4_flt<SH4_WRITE>(static_cast<uint32_t>(lo))] = best;
        if constexpr (WRITE_BP) {
            __stcg(bp_row + lo, static_cast<uint8_t>(best_drop));
        }
    }
}

template <uint32_t RATE_X2>
__device__ __forceinline__ size_t compact_bp_step_offset(int step) {
    constexpr size_t M_EVEN = static_cast<size_t>(TRELLIS_S >> (RATE_X2 >> 1));
    constexpr size_t M_ODD  = static_cast<size_t>(TRELLIS_S >> ((RATE_X2 + 1u) >> 1));
    return static_cast<size_t>(step >> 1) * (M_EVEN + M_ODD) + ((step & 1) ? M_EVEN : 0u);
}

// Optimal odd bijection stride on `hi` to eliminate s_lut bank conflicts for cb=0 paired rates!
template <uint32_t CB_ID, int K_PAIR>
__host__ __device__ static constexpr uint32_t paired_hi_stride() {
    if constexpr (CB_ID == CB_GAUSS128_I8 && K_PAIR == 5) return 5u; // 0.000 conf Stage 1 & 2, r128=1!
    return 1u;
}

// ============================================================================
// Path B: Fused 2-Step Lazy-Emission Viterbi with LDS.128 / float4 Loads
//         (RATE_X2 in 2, 3, 4, 5, 6, 7, 8 — 1.0..4.0 bpw!)
//   - RATE_X2 == 8 (4.0 bpw, M1 = 4096, M_PAIR = 256): 32 KB SMEM (256t, 2 CTAs/SM)
//   - RATE_X2 == 7 (3.5 bpw, M1 = 4096, M_PAIR = 512): 32 KB SMEM (512t, 2 CTAs/SM, 0 spills!)
//   - RATE_X2 in {5, 6} (2.5, 3.0 bpw, M1 = 8192): 64 KB SMEM (1024t, 1 CTA/SM)
//   - RATE_X2 in {3, 4} (1.5, 2.0 bpw, M1 = 16384): Hybrid 64 KB SMEM + 64 KB L2!
//   - RATE_X2 == 2 (1.0 bpw, M1 = 32768, M_PAIR = 16384): 0 dyn SMEM, 128+128 KB L2 ping-pong!
// ============================================================================
template <uint32_t CB_ID, int K0, int K1, bool WRITE_BP, bool SUB_M1, bool READ_SMEM, bool WRITE_SMEM, bool USE_SD, int BLOCK_THREADS>
__device__ __forceinline__ void viterbi_lazy_pair_dev(
    float w_prev_odd,
    float w_even,
    float swt_prev,
    float swt_even,
    float m1,
    const float* __restrict__ s_tab_prev,
    const float* __restrict__ s_tab_even,
    const float* __restrict__ best_odd_prev,
    float* __restrict__ best_odd_next,
    uint8_t* __restrict__ bp_pair_row
) {
    constexpr uint32_t SHIFT   = (CB_ID == CB_GAUSS128_I8) ? 25u : ((CB_ID == CB_GAUSS512_I8) ? 23u : 22u);
    constexpr int      K_PAIR  = K0 + K1;
    constexpr int      B0      = 1 << K0;
    constexpr int      B1      = 1 << K1;
    constexpr int      M_PAIR  = TRELLIS_S >> K_PAIR;
    constexpr uint32_t MASK_M1 = static_cast<uint32_t>((TRELLIS_S >> K1) - 1);
    constexpr int      SH4     = (K_PAIR <= 5) ? 3 : (K_PAIR - 2); // 3 (rx2=2..5), 4 (6), 5 (7), 6 (8)
    constexpr uint32_t HI_ST   = paired_hi_stride<CB_ID, K_PAIR>();
    static_assert(K0 >= 1 && K0 <= 4 && K1 >= 1 && K1 <= 4 && K_PAIR >= 2 && K_PAIR <= 8, "lazy pair supports RATE_X2 in 2..8");
    static_assert(B1 * K0 <= 64, "de_packed fits in uint32_t or uint64_t");

    using PackT = typename std::conditional<(B1 * K0 <= 32), uint32_t, uint64_t>::type;
    const float4* __restrict__ prev4 = reinterpret_cast<const float4*>(best_odd_prev);
    const int tid = static_cast<int>(threadIdx.x);

    auto eval_prev = [&](uint32_t h_sh) __attribute__((always_inline)) -> float {
        const float v = s_tab_prev[h_sh];
        if constexpr (USE_SD) { (void)swt_prev; return v; }
        else return __fmul_rn(v - w_prev_odd, swt_prev);
    };
    auto eval_even = [&](uint32_t h_sh) __attribute__((always_inline)) -> float {
        const float v = s_tab_even[h_sh];
        if constexpr (USE_SD) { (void)swt_even; return v; }
        else return __fmul_rn(v - w_even, swt_even);
    };

    for (int hi_raw = tid; hi_raw < M_PAIR; hi_raw += BLOCK_THREADS) {
        const uint32_t hi = (HI_ST == 1u)
            ? static_cast<uint32_t>(hi_raw)
            : ((static_cast<uint32_t>(hi_raw) * HI_ST) & static_cast<uint32_t>(M_PAIR - 1));
        const uint32_t s0_base = hi << K_PAIR;
        const uint32_t h0_base = s0_base * MUL_CONST;
        const uint32_t g_base  = (s0_base & MASK_M1) >> 2;
        const uint32_t g_swz0  = READ_SMEM ? swz4_grp<SH4>(g_base) : g_base;

        float c_mid[B1];
        PackT de_packed = static_cast<PackT>(0);

        if constexpr (K0 == 1) {
            #pragma unroll
            for (int p = 0; p < (B1 >> 1); ++p) {
                const uint32_t gidx = READ_SMEM ? (g_swz0 ^ static_cast<uint32_t>(p)) : (g_base + static_cast<uint32_t>(p));
                const float4 pv = prev4[gidx];
                const int d0 = 2 * p;
                const int d1 = d0 + 1;
                const uint32_t dr0 = static_cast<uint32_t>(d0 << 1);
                const float f0 = eval_prev((h0_base + dr0 * MUL_CONST) >> SHIFT);
                const float f1 = eval_prev((h0_base + (dr0 + 1u) * MUL_CONST) >> SHIFT);
                const float f2 = eval_prev((h0_base + (dr0 + 2u) * MUL_CONST) >> SHIFT);
                const float f3 = eval_prev((h0_base + (dr0 + 3u) * MUL_CONST) >> SHIFT);
                float c0 = fmaf(f0, f0, pv.x);
                float c1 = fmaf(f1, f1, pv.y);
                float c2 = fmaf(f2, f2, pv.z);
                float c3 = fmaf(f3, f3, pv.w);
                if constexpr (SUB_M1) { c0 -= m1; c1 -= m1; c2 -= m1; c3 -= m1; }
                if (c1 < c0) {
                    c_mid[d0] = c1;
                    if constexpr (WRITE_BP) de_packed |= (static_cast<PackT>(1) << d0);
                } else {
                    c_mid[d0] = c0;
                }
                if (c3 < c2) {
                    c_mid[d1] = c3;
                    if constexpr (WRITE_BP) de_packed |= (static_cast<PackT>(1) << d1);
                } else {
                    c_mid[d1] = c2;
                }
            }
        } else if constexpr (K0 == 2) {
            #pragma unroll
            for (int d_odd = 0; d_odd < B1; ++d_odd) {
                const uint32_t gidx = READ_SMEM ? (g_swz0 ^ static_cast<uint32_t>(d_odd)) : (g_base + static_cast<uint32_t>(d_odd));
                const float4 pv = prev4[gidx];
                const uint32_t h0 = h0_base + static_cast<uint32_t>(d_odd << 2) * MUL_CONST;
                const float f0 = eval_prev(h0 >> SHIFT);
                float best = fmaf(f0, f0, pv.x);
                if constexpr (SUB_M1) best -= m1;
                uint32_t bd = 0u;
                {
                    const float f1 = eval_prev((h0 + MUL_CONST) >> SHIFT);
                    float c1 = fmaf(f1, f1, pv.y);
                    if constexpr (SUB_M1) c1 -= m1;
                    if constexpr (WRITE_BP) { if (c1 < best) { best = c1; bd = 1u; } } else { best = fminf(best, c1); }
                }
                {
                    const float f2 = eval_prev((h0 + 2u * MUL_CONST) >> SHIFT);
                    float c2 = fmaf(f2, f2, pv.z);
                    if constexpr (SUB_M1) c2 -= m1;
                    if constexpr (WRITE_BP) { if (c2 < best) { best = c2; bd = 2u; } } else { best = fminf(best, c2); }
                }
                {
                    const float f3 = eval_prev((h0 + 3u * MUL_CONST) >> SHIFT);
                    float c3 = fmaf(f3, f3, pv.w);
                    if constexpr (SUB_M1) c3 -= m1;
                    if constexpr (WRITE_BP) { if (c3 < best) { best = c3; bd = 3u; } } else { best = fminf(best, c3); }
                }
                c_mid[d_odd] = best;
                if constexpr (WRITE_BP) de_packed |= (static_cast<PackT>(bd) << (d_odd * K0));
            }
        } else if constexpr (K0 == 3) {
            // K0 == 3 (B0 == 8; rx2=6, 7): 8-wide ILP for B1==8 (rx2=6, 1024t) and 4+4 split
            // for B1==16 (rx2=7, 512t) achieve 0 B spills across all 5 arches at peak speed!
            #pragma unroll
            for (int d_odd = 0; d_odd < B1; ++d_odd) {
                const uint32_t q0   = static_cast<uint32_t>(d_odd << 1);
                const uint32_t h_d0 = h0_base + static_cast<uint32_t>(d_odd << 3) * MUL_CONST;
                const float4 pva = prev4[g_swz0 ^ q0];
                const float4 pvb = prev4[g_swz0 ^ (q0 + 1u)];
                if constexpr (B1 == 8) {
                    const float f0 = eval_prev(h_d0 >> SHIFT);
                    const float f1 = eval_prev((h_d0 + MUL_CONST) >> SHIFT);
                    const float f2 = eval_prev((h_d0 + 2u * MUL_CONST) >> SHIFT);
                    const float f3 = eval_prev((h_d0 + 3u * MUL_CONST) >> SHIFT);
                    const float f4 = eval_prev((h_d0 + 4u * MUL_CONST) >> SHIFT);
                    const float f5 = eval_prev((h_d0 + 5u * MUL_CONST) >> SHIFT);
                    const float f6 = eval_prev((h_d0 + 6u * MUL_CONST) >> SHIFT);
                    const float f7 = eval_prev((h_d0 + 7u * MUL_CONST) >> SHIFT);
                    float c0 = fmaf(f0, f0, pva.x);
                    float c1 = fmaf(f1, f1, pva.y);
                    float c2 = fmaf(f2, f2, pva.z);
                    float c3 = fmaf(f3, f3, pva.w);
                    float c4 = fmaf(f4, f4, pvb.x);
                    float c5 = fmaf(f5, f5, pvb.y);
                    float c6 = fmaf(f6, f6, pvb.z);
                    float c7 = fmaf(f7, f7, pvb.w);
                    if constexpr (SUB_M1) {
                        c0 -= m1; c1 -= m1; c2 -= m1; c3 -= m1;
                        c4 -= m1; c5 -= m1; c6 -= m1; c7 -= m1;
                    }
                    float best = c0;
                    uint32_t bd = 0u;
                    if constexpr (WRITE_BP) {
                        if (c1 < best) { best = c1; bd = 1u; }
                        if (c2 < best) { best = c2; bd = 2u; }
                        if (c3 < best) { best = c3; bd = 3u; }
                        if (c4 < best) { best = c4; bd = 4u; }
                        if (c5 < best) { best = c5; bd = 5u; }
                        if (c6 < best) { best = c6; bd = 6u; }
                        if (c7 < best) { best = c7; bd = 7u; }
                        de_packed |= (static_cast<PackT>(bd) << (d_odd * K0));
                    } else {
                        float m_a = fminf(fminf(c0, c1), fminf(c2, c3));
                        float m_b = fminf(fminf(c4, c5), fminf(c6, c7));
                        best = fminf(m_a, m_b);
                    }
                    c_mid[d_odd] = best;
                } else {
                    const float f0 = eval_prev(h_d0 >> SHIFT);
                    const float f1 = eval_prev((h_d0 + MUL_CONST) >> SHIFT);
                    const float f2 = eval_prev((h_d0 + 2u * MUL_CONST) >> SHIFT);
                    const float f3 = eval_prev((h_d0 + 3u * MUL_CONST) >> SHIFT);
                    float c0 = fmaf(f0, f0, pva.x);
                    float c1 = fmaf(f1, f1, pva.y);
                    float c2 = fmaf(f2, f2, pva.z);
                    float c3 = fmaf(f3, f3, pva.w);
                    if constexpr (SUB_M1) { c0 -= m1; c1 -= m1; c2 -= m1; c3 -= m1; }
                    float best = c0;
                    uint32_t bd = 0u;
                    if constexpr (WRITE_BP) {
                        if (c1 < best) { best = c1; bd = 1u; }
                        if (c2 < best) { best = c2; bd = 2u; }
                        if (c3 < best) { best = c3; bd = 3u; }
                    } else {
                        best = fminf(fminf(best, c1), fminf(c2, c3));
                    }
                    const float f4 = eval_prev((h_d0 + 4u * MUL_CONST) >> SHIFT);
                    const float f5 = eval_prev((h_d0 + 5u * MUL_CONST) >> SHIFT);
                    const float f6 = eval_prev((h_d0 + 6u * MUL_CONST) >> SHIFT);
                    const float f7 = eval_prev((h_d0 + 7u * MUL_CONST) >> SHIFT);
                    float c4 = fmaf(f4, f4, pvb.x);
                    float c5 = fmaf(f5, f5, pvb.y);
                    float c6 = fmaf(f6, f6, pvb.z);
                    float c7 = fmaf(f7, f7, pvb.w);
                    if constexpr (SUB_M1) { c4 -= m1; c5 -= m1; c6 -= m1; c7 -= m1; }
                    if constexpr (WRITE_BP) {
                        if (c4 < best) { best = c4; bd = 4u; }
                        if (c5 < best) { best = c5; bd = 5u; }
                        if (c6 < best) { best = c6; bd = 6u; }
                        if (c7 < best) { best = c7; bd = 7u; }
                        de_packed |= (static_cast<PackT>(bd) << (d_odd * K0));
                    } else {
                        best = fminf(best, fminf(fminf(c4, c5), fminf(c6, c7)));
                    }
                    c_mid[d_odd] = best;
                }
            }
        } else {
            // K0 == 4 (B0 == 16; rx2=8): 4 float4s per d_odd, rolled q loop -> 0 B spills at 256t!
            #pragma unroll
            for (int d_odd = 0; d_odd < B1; ++d_odd) {
                const uint32_t q_base = static_cast<uint32_t>(d_odd << 2);
                const uint32_t h_d0   = h0_base + static_cast<uint32_t>(d_odd << 4) * MUL_CONST;
                float best;
                uint32_t bd = 0u;
                {
                    const float4 pv = prev4[g_swz0 ^ q_base];
                    const float f0 = eval_prev(h_d0 >> SHIFT);
                    const float f1 = eval_prev((h_d0 + MUL_CONST) >> SHIFT);
                    const float f2 = eval_prev((h_d0 + 2u * MUL_CONST) >> SHIFT);
                    const float f3 = eval_prev((h_d0 + 3u * MUL_CONST) >> SHIFT);
                    float c0 = fmaf(f0, f0, pv.x);
                    float c1 = fmaf(f1, f1, pv.y);
                    float c2 = fmaf(f2, f2, pv.z);
                    float c3 = fmaf(f3, f3, pv.w);
                    if constexpr (SUB_M1) { c0 -= m1; c1 -= m1; c2 -= m1; c3 -= m1; }
                    best = c0;
                    if constexpr (WRITE_BP) {
                        if (c1 < best) { best = c1; bd = 1u; }
                        if (c2 < best) { best = c2; bd = 2u; }
                        if (c3 < best) { best = c3; bd = 3u; }
                    } else {
                        best = fminf(fminf(best, c1), fminf(c2, c3));
                    }
                }
                #pragma unroll 1
                for (int q = 1; q < 4; ++q) {
                    const float4 pv = prev4[g_swz0 ^ (q_base + static_cast<uint32_t>(q))];
                    const uint32_t base_d = static_cast<uint32_t>(q << 2);
                    const uint32_t hq = h_d0 + base_d * MUL_CONST;
                    const float f0 = eval_prev(hq >> SHIFT);
                    const float f1 = eval_prev((hq + MUL_CONST) >> SHIFT);
                    const float f2 = eval_prev((hq + 2u * MUL_CONST) >> SHIFT);
                    const float f3 = eval_prev((hq + 3u * MUL_CONST) >> SHIFT);
                    float c0 = fmaf(f0, f0, pv.x);
                    float c1 = fmaf(f1, f1, pv.y);
                    float c2 = fmaf(f2, f2, pv.z);
                    float c3 = fmaf(f3, f3, pv.w);
                    if constexpr (SUB_M1) { c0 -= m1; c1 -= m1; c2 -= m1; c3 -= m1; }
                    if constexpr (WRITE_BP) {
                        if (c0 < best) { best = c0; bd = base_d; }
                        if (c1 < best) { best = c1; bd = base_d + 1u; }
                        if (c2 < best) { best = c2; bd = base_d + 2u; }
                        if (c3 < best) { best = c3; bd = base_d + 3u; }
                    } else {
                        best = fminf(fminf(best, c0), fminf(c1, fminf(c2, c3)));
                    }
                }
                c_mid[d_odd] = best;
                if constexpr (WRITE_BP) de_packed |= (static_cast<PackT>(bd) << (d_odd * K0));
            }
        }

        // Stage 2: emit w_even and reduce over d_odd = 0..B1-1 -> store best_odd_next[lo1]
        uint8_t packed_dp = 0u;
        (void)packed_dp;
        #pragma unroll 1
        for (int b_e = 0; b_e < B0; ++b_e) {
            const uint32_t s1_base = (static_cast<uint32_t>(b_e) << (16 - K0)) | (hi << K1);
            const uint32_t h1_base = s1_base * MUL_CONST;
            float    best1   = 0.0f;
            uint32_t best_do = 0u;
            #pragma unroll
            for (int d_odd = 0; d_odd < B1; ++d_odd) {
                const float de = eval_even((h1_base + static_cast<uint32_t>(d_odd) * MUL_CONST) >> SHIFT);
                const float c1 = fmaf(de, de, c_mid[d_odd]);
                if constexpr (WRITE_BP) {
                    if (d_odd == 0 || c1 < best1) {
                        best1   = c1;
                        best_do = static_cast<uint32_t>(d_odd);
                    }
                } else {
                    best1 = (d_odd == 0) ? c1 : fminf(best1, c1);
                }
            }
            const uint32_t lo1 = (static_cast<uint32_t>(b_e) << (16 - K_PAIR)) | hi;
            if constexpr (WRITE_SMEM) {
                best_odd_next[swz4_flt<SH4>(lo1)] = best1;
            } else {
                best_odd_next[lo1] = best1;
            }
            if constexpr (WRITE_BP) {
                const uint32_t best_de = static_cast<uint32_t>((de_packed >> (best_do * K0)) & static_cast<PackT>(B0 - 1));
                const uint8_t drop_pair = static_cast<uint8_t>((best_do << K0) | best_de);
                if constexpr (K_PAIR == 2) {
                    if (b_e == 0) {
                        packed_dp = drop_pair;
                    } else {
                        __stcg(bp_pair_row + hi, static_cast<uint8_t>(packed_dp | (drop_pair << 2u)));
                    }
                } else {
                    __stcg(bp_pair_row + lo1, drop_pair);
                }
            }
        }
    }
}

template <uint32_t CB_ID, int K0, int K1, bool WRITE_SMEM, int BLOCK_THREADS>
__device__ __forceinline__ void viterbi_lazy_pair_init_even(
    float w_even,
    float swt_even,
    const float* __restrict__ s_lut_signed,
    float* __restrict__ best_odd_out
) {
    constexpr uint32_t SHIFT  = (CB_ID == CB_GAUSS128_I8) ? 25u : ((CB_ID == CB_GAUSS512_I8) ? 23u : 22u);
    constexpr int      K_PAIR = K0 + K1;
    constexpr int      SH4    = (K_PAIR <= 5) ? 3 : (K_PAIR - 2);
    constexpr int      B1     = 1 << K1;
    constexpr int      M1     = TRELLIS_S >> K1;
    const int tid = static_cast<int>(threadIdx.x);
    for (int lo1 = tid; lo1 < M1; lo1 += BLOCK_THREADS) {
        const uint32_t h1_base = (static_cast<uint32_t>(lo1) << K1) * MUL_CONST;
        float d0 = __fmul_rn(s_lut_signed[h1_base >> SHIFT] - w_even, swt_even);
        float best = fmaf(d0, d0, 0.0f);
        #pragma unroll
        for (int d_odd = 1; d_odd < B1; ++d_odd) {
            const float d = __fmul_rn(s_lut_signed[(h1_base + static_cast<uint32_t>(d_odd) * MUL_CONST) >> SHIFT] - w_even, swt_even);
            best = fminf(best, fmaf(d, d, 0.0f));
        }
        if constexpr (WRITE_SMEM) {
            best_odd_out[swz4_flt<SH4>(static_cast<uint32_t>(lo1))] = best;
        } else {
            best_odd_out[lo1] = best;
        }
    }
}

template <uint32_t CB_ID, int K0, int K1, bool WRITE_SMEM, int BLOCK_THREADS>
__device__ __forceinline__ void viterbi_lazy_pair_fallback_first(
    int seed,
    float w0,
    float swt0,
    const float* __restrict__ s_lut_signed,
    float* __restrict__ best_odd_out,
    uint8_t* __restrict__ bp_pair_row0
) {
    constexpr uint32_t SHIFT  = (CB_ID == CB_GAUSS128_I8) ? 25u : ((CB_ID == CB_GAUSS512_I8) ? 23u : 22u);
    constexpr int      K_PAIR = K0 + K1;
    constexpr int      SH4    = (K_PAIR <= 5) ? 3 : (K_PAIR - 2);
    constexpr int      B0     = 1 << K0;
    constexpr int      B1     = 1 << K1;
    constexpr int      M_PAIR = TRELLIS_S >> K_PAIR;

    const uint32_t u_seed     = static_cast<uint32_t>(seed);
    const uint32_t seed_hi    = u_seed >> K_PAIR;
    const uint32_t seed_dodd  = (u_seed >> K0) & static_cast<uint32_t>(B1 - 1);
    const uint32_t seed_deven = u_seed & static_cast<uint32_t>(B0 - 1);

    const int tid = static_cast<int>(threadIdx.x);
    for (int hi = tid; hi < M_PAIR; hi += BLOCK_THREADS) {
        const bool hi_hit = (static_cast<uint32_t>(hi) == seed_hi);
        uint8_t packed_dp = 0u;
        (void)packed_dp;
        #pragma unroll 1
        for (int b_e = 0; b_e < B0; ++b_e) {
            const uint32_t s1_base = static_cast<uint32_t>((b_e << (16 - K0)) | (hi << K1));
            const uint32_t h1_base = s1_base * MUL_CONST;
            float    best1   = 0.0f;
            uint32_t best_do = 0u;
            #pragma unroll
            for (int d_odd = 0; d_odd < B1; ++d_odd) {
                const float c_prev = (hi_hit && static_cast<uint32_t>(d_odd) == seed_dodd) ? 0.0f : 1e30f;
                const float de = __fmul_rn(s_lut_signed[(h1_base + static_cast<uint32_t>(d_odd) * MUL_CONST) >> SHIFT] - w0, swt0);
                const float c1 = fmaf(de, de, c_prev);
                if (d_odd == 0 || c1 < best1) {
                    best1   = c1;
                    best_do = static_cast<uint32_t>(d_odd);
                }
            }
            const uint32_t lo1 = static_cast<uint32_t>((b_e << (16 - K_PAIR)) | hi);
            if constexpr (WRITE_SMEM) {
                best_odd_out[swz4_flt<SH4>(lo1)] = best1;
            } else {
                best_odd_out[lo1] = best1;
            }
            const uint32_t best_de = (hi_hit && best_do == seed_dodd) ? seed_deven : 0u;
            const uint8_t dp = static_cast<uint8_t>((best_do << K0) | best_de);
            if constexpr (K_PAIR == 2) {
                if (b_e == 0) {
                    packed_dp = dp;
                } else {
                    __stcg(bp_pair_row0 + hi, static_cast<uint8_t>(packed_dp | (dp << 2u)));
                }
            } else {
                __stcg(bp_pair_row0 + lo1, dp);
            }
        }
    }
}

template <uint32_t RATE_X2>
__device__ __forceinline__ uint16_t backtrack_dev(
    uint16_t end_state,
    const uint8_t* __restrict__ bp_slot,
    uint8_t* __restrict__ s_branches
) {
    constexpr uint32_t k_even = RATE_X2 >> 1;
    constexpr uint32_t k_odd  = (RATE_X2 + 1u) >> 1;
    if constexpr (RATE_X2 <= 8u) {
        constexpr uint32_t lo1_shift   = 16u - k_odd;
        constexpr uint32_t lo1_mask    = (1u << lo1_shift) - 1u;
        constexpr uint32_t hi_shift    = 16u - RATE_X2;
        constexpr uint32_t hi_mask     = (1u << hi_shift) - 1u;
        constexpr size_t   pair_stride = (RATE_X2 == 2u)
            ? static_cast<size_t>(TRELLIS_S >> 2)
            : static_cast<size_t>(TRELLIS_S >> k_odd);
        uint32_t s = end_state;
        for (int p = static_cast<int>(TILE_ELEMS / 2u) - 1; p >= 0; --p) {
            const uint32_t b_o       = s >> lo1_shift;
            const uint32_t lo1       = s & lo1_mask;
            const uint32_t b_e       = lo1 >> hi_shift;
            const uint32_t hi        = lo1 & hi_mask;
            const uint32_t drop_pair = (RATE_X2 == 2u)
                ? ((static_cast<uint32_t>(bp_slot[static_cast<size_t>(p) * pair_stride + hi]) >> (b_e << 1u)) & 3u)
                : static_cast<uint32_t>(bp_slot[static_cast<size_t>(p) * pair_stride + lo1]);
            s_branches[2 * p + 1] = static_cast<uint8_t>(b_o);
            s_branches[2 * p]     = static_cast<uint8_t>(b_e);
            s = (hi << RATE_X2) | drop_pair;
        }
        return static_cast<uint16_t>(s);
    } else {
        uint32_t s = end_state;
        for (int i = static_cast<int>(TILE_ELEMS) - 1; i >= 0; --i) {
            const uint32_t k = ((i & 1) == 0) ? k_even : k_odd;
            const uint32_t b = s >> (16u - k);
            const uint32_t lo = s & ((1u << (16u - k)) - 1u);
            const uint32_t drop = bp_slot[compact_bp_step_offset<RATE_X2>(i) + lo];
            s_branches[i] = static_cast<uint8_t>(b);
            s = (lo << k) | drop;
        }
        return static_cast<uint16_t>(s);
    }
}

template <uint32_t RATE_X2>
static constexpr size_t dynamic_smem_bytes_for_rate() {
    constexpr int k_even = static_cast<int>(RATE_X2 >> 1);
    constexpr int k_odd  = static_cast<int>((RATE_X2 + 1u) >> 1);
    if constexpr (RATE_X2 == 2u) {
        // Pure L2 ping-pong (128 KB + 128 KB in scratch_cost -> 0 dyn SMEM, fits sm_86/sm_89!)
        return 0u;
    } else if constexpr (RATE_X2 <= 4u) {
        // Hybrid: buf_a = 16384 floats (64 KB) in SMEM, buf_b = 16384 floats (64 KB) in L2!
        return static_cast<size_t>(TRELLIS_S >> k_odd) * sizeof(float);
    } else if constexpr (RATE_X2 <= 8u) {
        // Ping-pong s_best_odd[2][M_odd]: 64 KB (rx2=5,6), 32 KB (rx2=7,8)
        return 2u * static_cast<size_t>(TRELLIS_S >> k_odd) * sizeof(float);
    } else {
        // Ping-pong s_best_even[M_even] + s_best_odd[M_odd]: 24 KB (rx2=9) .. 8 KB (rx2=12)
        return (static_cast<size_t>(TRELLIS_S >> k_even) + static_cast<size_t>(TRELLIS_S >> k_odd)) * sizeof(float);
    }
}

template <uint32_t CB_ID, uint32_t RATE_X2, int BLOCK_THREADS, int MIN_BLOCKS>
__global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS) utq_viterbi_colblock_kernel(
    const float* __restrict__ W_cur,    // [E, N, K]
    float* __restrict__ Wq_out,         // [E, N, K]
    uint32_t* __restrict__ words_out,   // [E, N/32, K/8, 4*RATE_X2]
    float* __restrict__ scratch_cost,   // [N_SLOTS, COST_SLOT_FLOATS] (buf_a+buf_b for RATE_X2==2; buf_b for 3..4)
    uint8_t* __restrict__ scratch_bp,   // [N_SLOTS, BP_SLOT_BYTES]
    const float* __restrict__ d_lut,    // [HALF] positive magnitudes scaled by (cb_scale / rms)
    const float* __restrict__ d_row_swt,// optional [E, N] positive sqrt-row weights (nullptr => uniform 1.0f)
    int E, int N, int K,
    int cb,
    int warm_steps,
    int* __restrict__ d_stats,          // [0]=tb_closed, [1]=tb_fallback
    int* __restrict__ d_tile_counter    // optional dynamic atomic work queue for this cb
) {
    constexpr int HALF = (CB_ID == CB_GAUSS128_I8) ? 64 : ((CB_ID == CB_GAUSS512_I8) ? 256 : 512);
    constexpr int FULL = HALF * 2;
    constexpr uint32_t nwords = 4u * RATE_X2;
    constexpr int k_even = static_cast<int>(RATE_X2 >> 1);
    constexpr int k_odd  = static_cast<int>((RATE_X2 + 1u) >> 1);
    constexpr int M_EVEN = TRELLIS_S >> k_even;
    constexpr int M_ODD  = TRELLIS_S >> k_odd;
    static_assert(RATE_X2 <= 16u, "branch must fit in one byte");
    static_assert(RATE_X2 < 9u || (TILE_ELEMS / 2u) * (M_EVEN + M_ODD) <= BP_SLOT_BYTES);
    constexpr int N_WARPS = BLOCK_THREADS >> 5;
    constexpr bool USE_SD = use_sd_for_config<CB_ID, RATE_X2>();
    constexpr int SD_ELEMS = USE_SD ? ((RATE_X2 <= 8u) ? (4 * FULL) : (2 * FULL)) : 1;

    extern __shared__ __align__(16) float s_dyn[];
    __shared__ float    s_lut_signed[FULL];
    __shared__ float    s_d_buf[SD_ELEMS];
    __shared__ float    s_target[TILE_ELEMS];
    __shared__ float    s_swt[TILE_ROWS];
    __shared__ uint8_t  s_branches[TILE_ELEMS];
    __shared__ uint32_t s_tw_ring[RATE_X2 <= 12u ? 66 : nwords + 3u];
    __shared__ float    s_red_val[N_WARPS];
    __shared__ int      s_red_idx[N_WARPS];
    __shared__ int      s_ctrl[3];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < HALF; i += BLOCK_THREADS) {
        const float v = d_lut[i];
        s_lut_signed[i]        = v;
        s_lut_signed[i + HALF] = -v;
    }
    __syncthreads();

    const int slot = static_cast<int>(blockIdx.x);
    uint8_t* bp_slot = scratch_bp + static_cast<size_t>(slot) * BP_SLOT_BYTES;

    const int n_rt = N / static_cast<int>(TILE_ROWS);
    const int n_cb = K / static_cast<int>(TILE_COLS);
    const int total_tiles = E * n_rt;
    const bool use_dyn_q = (d_tile_counter != nullptr && total_tiles > static_cast<int>(gridDim.x));

    int local_closed = 0;
    int local_fallback = 0;
    int static_next = slot;

    while (true) {
        int tile_idx;
        if (use_dyn_q) {
            if (tid == 0) s_ctrl[2] = atomicAdd(d_tile_counter, 1);
            __syncthreads();
            tile_idx = s_ctrl[2];
        } else {
            tile_idx = static_next;
            static_next += static_cast<int>(gridDim.x);
        }
        if (tile_idx >= total_tiles) break;

        const int e  = tile_idx / n_rt;
        const int rt = tile_idx % n_rt;
        const int r0 = rt * static_cast<int>(TILE_ROWS);
        const int c0 = cb * static_cast<int>(TILE_COLS);
        const size_t e_base = static_cast<size_t>(e) * static_cast<size_t>(N) * static_cast<size_t>(K);

        if (tid < static_cast<int>(TILE_ELEMS)) {
            const int lr = tid >> 3;
            const int lc = tid & 7;
            s_target[tid] = W_cur[e_base + static_cast<size_t>(r0 + lr) * K + (c0 + lc)];
        }
        if (tid < static_cast<int>(TILE_ROWS)) {
            s_swt[tid] = (d_row_swt != nullptr)
                ? d_row_swt[static_cast<size_t>(e) * static_cast<size_t>(N) + (r0 + tid)]
                : 1.0f;
        }
        __syncthreads();

        if constexpr (RATE_X2 >= 9u) {
            // ================================================================
            // Path A: 100% SMEM-Resident Lazy-Emission 1-Step with LDS.128 + s_d
            // ================================================================
            float* s_best_even = s_dyn;
            float* s_best_odd  = s_dyn + M_EVEN;
            constexpr uint32_t MASK_ODD   = static_cast<uint32_t>(M_ODD - 1);
            constexpr int      SH4_ODD_R  = (k_even >= 6) ? k_even - 2 : 3;
            constexpr int      SH4_EVEN_W = (k_odd >= 6) ? k_odd - 2 : 3;

            const int start_step = static_cast<int>(TILE_ELEMS) - warm_steps;
            if ((start_step & 1) == 0) {
                for (int lo = tid; lo < M_EVEN; lo += BLOCK_THREADS) s_best_even[lo] = 0.0f;
            } else {
                for (int lo = tid; lo < M_ODD; lo += BLOCK_THREADS) s_best_odd[lo] = 0.0f;
            }
            if constexpr (USE_SD) {
                if (start_step + 1 < static_cast<int>(TILE_ELEMS)) {
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[start_step], s_swt[start_step >> 3], s_lut_signed, s_d_buf + (start_step & 1) * FULL);
                }
            }
            __syncthreads();

            for (int i = start_step + 1; i < static_cast<int>(TILE_ELEMS); ++i) {
                const float w_prev = s_target[i - 1];
                const float swt_prev = s_swt[(i - 1) >> 3];
                const float* tab = USE_SD ? (s_d_buf + ((i - 1) & 1) * FULL) : s_lut_signed;
                if ((i & 1) != 0) {
                    viterbi_lazy_step_smem4<CB_ID, k_even, k_odd, false, false, USE_SD, BLOCK_THREADS>(
                        w_prev, swt_prev, 0.0f, tab, s_best_even, s_best_odd, nullptr);
                } else {
                    viterbi_lazy_step_smem4<CB_ID, k_odd, k_even, false, false, USE_SD, BLOCK_THREADS>(
                        w_prev, swt_prev, 0.0f, tab, s_best_odd, s_best_even, nullptr);
                }
                if constexpr (USE_SD) {
                    if (i + 1 < static_cast<int>(TILE_ELEMS)) {
                        fill_sd_table<FULL, BLOCK_THREADS>(s_target[i], s_swt[i >> 3], s_lut_signed, s_d_buf + (i & 1) * FULL);
                    }
                }
                __syncthreads();
            }

            const float w_last = s_target[TILE_ELEMS - 1u];
            const float swt_last = s_swt[TILE_ROWS - 1u];
            if constexpr (USE_SD) {
                fill_sd_table<FULL, BLOCK_THREADS>(w_last, swt_last, s_lut_signed, s_d_buf + FULL);
            }
            float my_min = 1e30f;
            for (int s = tid; s < TRELLIS_S; s += BLOCK_THREADS) {
                const uint32_t us = static_cast<uint32_t>(s);
                const float d = __fmul_rn(eval_cb_signed<CB_ID>(us, s_lut_signed) - w_last, swt_last);
                my_min = fminf(my_min, fmaf(d, d, s_best_odd[swz4_flt<SH4_ODD_R>(us & MASK_ODD)]));
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) my_min = fminf(my_min, __shfl_xor_sync(0xFFFFFFFFu, my_min, d));
            if (lane == 0) s_red_val[warp] = my_min;
            __syncthreads();
            if (tid == 0) {
                float m = s_red_val[0];
                for (int w = 1; w < N_WARPS; ++w) m = fminf(m, s_red_val[w]);
                s_red_val[0] = m;
            }
            __syncthreads();
            const float m1 = s_red_val[0];

            viterbi_lazy_step_smem4<CB_ID, k_odd, k_even, true, true, USE_SD, BLOCK_THREADS>(
                w_last, swt_last, m1, USE_SD ? (s_d_buf + FULL) : s_lut_signed, s_best_odd, s_best_even,
                bp_slot + compact_bp_step_offset<RATE_X2>(0));
            if constexpr (USE_SD) {
                fill_sd_table<FULL, BLOCK_THREADS>(s_target[0], s_swt[0], s_lut_signed, s_d_buf);
            }
            __syncthreads();

            for (int i = 1; i < static_cast<int>(TILE_ELEMS); ++i) {
                const float w_prev = s_target[i - 1];
                const float swt_prev = s_swt[(i - 1) >> 3];
                const float* tab = USE_SD ? (s_d_buf + ((i - 1) & 1) * FULL) : s_lut_signed;
                uint8_t* bp_row = bp_slot + compact_bp_step_offset<RATE_X2>(i);
                if ((i & 1) != 0) {
                    viterbi_lazy_step_smem4<CB_ID, k_even, k_odd, true, false, USE_SD, BLOCK_THREADS>(
                        w_prev, swt_prev, 0.0f, tab, s_best_even, s_best_odd, bp_row);
                } else {
                    viterbi_lazy_step_smem4<CB_ID, k_odd, k_even, true, false, USE_SD, BLOCK_THREADS>(
                        w_prev, swt_prev, 0.0f, tab, s_best_odd, s_best_even, bp_row);
                }
                if constexpr (USE_SD) {
                    if (i + 1 < static_cast<int>(TILE_ELEMS)) {
                        fill_sd_table<FULL, BLOCK_THREADS>(s_target[i], s_swt[i >> 3], s_lut_signed, s_d_buf + (i & 1) * FULL);
                    }
                }
                __syncthreads();
            }

            float best_c = 1e30f;
            int best_s = 0;
            for (int s = tid; s < TRELLIS_S; s += BLOCK_THREADS) {
                const uint32_t us = static_cast<uint32_t>(s);
                const float d = __fmul_rn(eval_cb_signed<CB_ID>(us, s_lut_signed) - w_last, swt_last);
                const float c = fmaf(d, d, s_best_odd[swz4_flt<SH4_ODD_R>(us & MASK_ODD)]);
                if (c < best_c || (c == best_c && s < best_s)) { best_c = c; best_s = s; }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, d);
                const int   os = __shfl_xor_sync(0xFFFFFFFFu, best_s, d);
                if (oc < best_c || (oc == best_c && os < best_s)) { best_c = oc; best_s = os; }
            }
            if (lane == 0) { s_red_val[warp] = best_c; s_red_idx[warp] = best_s; }
            __syncthreads();

            if (tid == 0) {
                float bc = s_red_val[0]; int bs = s_red_idx[0];
                for (int w = 1; w < N_WARPS; ++w) {
                    if (s_red_val[w] < bc || (s_red_val[w] == bc && s_red_idx[w] < bs)) {
                        bc = s_red_val[w]; bs = s_red_idx[w];
                    }
                }
                const uint16_t s_start = backtrack_dev<RATE_X2>(static_cast<uint16_t>(bs), bp_slot, s_branches);
                if (s_start == static_cast<uint16_t>(bs)) {
                    s_ctrl[0] = 0;
                    ++local_closed;
                    pack_branches_lsb(s_branches, RATE_X2, s_tw_ring + 1u);
                } else {
                    const uint16_t s_try = backtrack_dev<RATE_X2>(s_start, bp_slot, s_branches);
                    if (s_try == s_start) {
                        s_ctrl[0] = 0;
                        ++local_closed;
                        pack_branches_lsb(s_branches, RATE_X2, s_tw_ring + 1u);
                    } else {
                        s_ctrl[0] = 1;
                        s_ctrl[1] = static_cast<int>(s_start);
                        ++local_fallback;
                    }
                }
            }
            __syncthreads();

            if (s_ctrl[0] != 0) {
                const uint32_t u_seed    = static_cast<uint32_t>(s_ctrl[1]);
                const uint32_t seed_lo   = u_seed >> k_even;
                const uint8_t  seed_drop = static_cast<uint8_t>(u_seed & static_cast<uint32_t>((1 << k_even) - 1));
                uint8_t* bp_row0 = bp_slot + compact_bp_step_offset<RATE_X2>(0);
                for (int lo = tid; lo < M_EVEN; lo += BLOCK_THREADS) {
                    const bool hit = (static_cast<uint32_t>(lo) == seed_lo);
                    s_best_even[swz4_flt<SH4_EVEN_W>(static_cast<uint32_t>(lo))] = hit ? 0.0f : 1e30f;
                    __stcg(bp_row0 + lo, hit ? seed_drop : uint8_t(0));
                }
                if constexpr (USE_SD) {
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[0], s_swt[0], s_lut_signed, s_d_buf);
                }
                __syncthreads();

                for (int i = 1; i < static_cast<int>(TILE_ELEMS); ++i) {
                    const float w_prev = s_target[i - 1];
                    const float swt_prev = s_swt[(i - 1) >> 3];
                    const float* tab = USE_SD ? (s_d_buf + ((i - 1) & 1) * FULL) : s_lut_signed;
                    uint8_t* bp_row = bp_slot + compact_bp_step_offset<RATE_X2>(i);
                    if ((i & 1) != 0) {
                        viterbi_lazy_step_smem4<CB_ID, k_even, k_odd, true, false, USE_SD, BLOCK_THREADS>(
                            w_prev, swt_prev, 0.0f, tab, s_best_even, s_best_odd, bp_row);
                    } else {
                        viterbi_lazy_step_smem4<CB_ID, k_odd, k_even, true, false, USE_SD, BLOCK_THREADS>(
                            w_prev, swt_prev, 0.0f, tab, s_best_odd, s_best_even, bp_row);
                    }
                    if constexpr (USE_SD) {
                        if (i + 1 < static_cast<int>(TILE_ELEMS)) {
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[i], s_swt[i >> 3], s_lut_signed, s_d_buf + (i & 1) * FULL);
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    backtrack_dev<RATE_X2>(static_cast<uint16_t>(u_seed), bp_slot, s_branches);
                    pack_branches_lsb(s_branches, RATE_X2, s_tw_ring + 1u);
                }
                __syncthreads();
            }
        } else {
            // ================================================================
            // Path B: Fused 2-Step Lazy-Emission with LDS.128 / float4 + s_d
            //   - RATE_X2 in {7, 8}: 2 * 16 KB = 32 KB SMEM (2 CTAs/SM!)
            //   - RATE_X2 in {5, 6}: 2 * 32 KB = 64 KB SMEM (1 CTA/SM)
            //   - RATE_X2 in {3, 4}: Hybrid 64 KB SMEM (buf_a) + 64 KB L2 (buf_b)!
            //   - RATE_X2 == 2:      0 dyn SMEM, 128 KB (buf_a) + 128 KB (buf_b) L2!
            // ================================================================
            constexpr bool     BUF_A_SMEM           = (RATE_X2 >= 3u);
            constexpr bool     BUF_B_SMEM           = (RATE_X2 >= 5u);
            constexpr bool     SPLIT_SD_PATH        = (USE_SD && (RATE_X2 == 6u || RATE_X2 == 7u));
            constexpr bool     SPLIT_SD_INLINE_FILL = (SPLIT_SD_PATH && (RATE_X2 == 6u));
            constexpr int      K_PAIR               = k_even + k_odd;
            constexpr int      SH4           = (K_PAIR <= 5) ? 3 : (K_PAIR - 2);
            constexpr size_t   PAIR_STRIDE   = (RATE_X2 == 2u) ? static_cast<size_t>(TRELLIS_S >> 2) : static_cast<size_t>(M_ODD);
            constexpr uint32_t MASK_ODD      = static_cast<uint32_t>(M_ODD - 1);

            float* buf_a = BUF_A_SMEM
                ? s_dyn
                : (scratch_cost + static_cast<size_t>(slot) * COST_SLOT_FLOATS);
            float* buf_b = BUF_B_SMEM
                ? (s_dyn + M_ODD)
                : (scratch_cost + static_cast<size_t>(slot) * COST_SLOT_FLOATS + (BUF_A_SMEM ? 0u : static_cast<size_t>(M_ODD)));
            int cur_is_a = 1; // 1 -> cur=buf_a, sd=s_d_buf+0; 0 -> cur=buf_b, sd=s_d_buf+2*FULL

            const int start_step = static_cast<int>(TILE_ELEMS) - warm_steps;
            int i0;
            if ((start_step & 1) != 0) {
                for (int lo = tid; lo < M_ODD; lo += BLOCK_THREADS) buf_a[lo] = 0.0f;
                i0 = start_step + 1;
            } else {
                viterbi_lazy_pair_init_even<CB_ID, k_even, k_odd, BUF_A_SMEM, BLOCK_THREADS>(
                    s_target[start_step], s_swt[start_step >> 3], s_lut_signed, buf_a);
                i0 = start_step + 2;
            }
            if constexpr (USE_SD) {
                if (i0 < static_cast<int>(TILE_ELEMS)) {
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 - 1], s_swt[(i0 - 1) >> 3], s_lut_signed, s_d_buf);
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0], s_swt[i0 >> 3], s_lut_signed, s_d_buf + FULL);
                }
            }
            __syncthreads();

            for (; i0 < static_cast<int>(TILE_ELEMS); i0 += 2) {
                const float sp = USE_SD ? 0.0f : s_swt[(i0 - 1) >> 3];
                const float se = USE_SD ? 0.0f : s_swt[i0 >> 3];
                if constexpr (SPLIT_SD_PATH) {
                    if (cur_is_a) {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, false, false, true, true, USE_SD, BLOCK_THREADS>(
                            s_target[i0 - 1], s_target[i0], sp, se, 0.0f, s_d_buf, s_d_buf + FULL, buf_a, buf_b, nullptr);
                        if constexpr (SPLIT_SD_INLINE_FILL) {
                            if (i0 + 2 < static_cast<int>(TILE_ELEMS)) {
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 1], s_swt[(i0 + 1) >> 3], s_lut_signed, s_d_buf + 2 * FULL);
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 2], s_swt[(i0 + 2) >> 3], s_lut_signed, s_d_buf + 3 * FULL);
                            }
                        }
                    } else {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, false, false, true, true, USE_SD, BLOCK_THREADS>(
                            s_target[i0 - 1], s_target[i0], sp, se, 0.0f, s_d_buf + 2 * FULL, s_d_buf + 3 * FULL, buf_b, buf_a, nullptr);
                        if constexpr (SPLIT_SD_INLINE_FILL) {
                            if (i0 + 2 < static_cast<int>(TILE_ELEMS)) {
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 1], s_swt[(i0 + 1) >> 3], s_lut_signed, s_d_buf);
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 2], s_swt[(i0 + 2) >> 3], s_lut_signed, s_d_buf + FULL);
                            }
                        }
                    }
                    if constexpr (!SPLIT_SD_INLINE_FILL) {
                        if (i0 + 2 < static_cast<int>(TILE_ELEMS)) {
                            float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 1], s_swt[(i0 + 1) >> 3], s_lut_signed, sd_nxt);
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 2], s_swt[(i0 + 2) >> 3], s_lut_signed, sd_nxt + FULL);
                        }
                    }
                } else {
                    const float* sd_p = USE_SD ? (cur_is_a ? s_d_buf : (s_d_buf + 2 * FULL)) : s_lut_signed;
                    const float* sd_e = USE_SD ? (sd_p + FULL) : s_lut_signed;
                    if constexpr (BUF_A_SMEM && BUF_B_SMEM) {
                        float* cur_odd  = cur_is_a ? buf_a : buf_b;
                        float* next_odd = cur_is_a ? buf_b : buf_a;
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, false, false, true, true, USE_SD, BLOCK_THREADS>(
                            s_target[i0 - 1], s_target[i0], sp, se, 0.0f, sd_p, sd_e, cur_odd, next_odd, nullptr);
                    } else if constexpr (!BUF_A_SMEM && !BUF_B_SMEM) {
                        float* cur_odd  = cur_is_a ? buf_a : buf_b;
                        float* next_odd = cur_is_a ? buf_b : buf_a;
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, false, false, false, false, USE_SD, BLOCK_THREADS>(
                            s_target[i0 - 1], s_target[i0], sp, se, 0.0f, sd_p, sd_e, cur_odd, next_odd, nullptr);
                    } else if (cur_is_a) {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, false, false, true, false, USE_SD, BLOCK_THREADS>(
                            s_target[i0 - 1], s_target[i0], sp, se, 0.0f, sd_p, sd_e, buf_a, buf_b, nullptr);
                    } else {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, false, false, false, true, USE_SD, BLOCK_THREADS>(
                            s_target[i0 - 1], s_target[i0], sp, se, 0.0f, sd_p, sd_e, buf_b, buf_a, nullptr);
                    }
                    if constexpr (USE_SD) {
                        if (i0 + 2 < static_cast<int>(TILE_ELEMS)) {
                            float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 1], s_swt[(i0 + 1) >> 3], s_lut_signed, sd_nxt);
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[i0 + 2], s_swt[(i0 + 2) >> 3], s_lut_signed, sd_nxt + FULL);
                        }
                    }
                }
                __syncthreads();
                cur_is_a ^= 1;
            }

            const float w_last = s_target[TILE_ELEMS - 1u];
            if constexpr (USE_SD) {
                float* sd_p0 = cur_is_a ? s_d_buf : (s_d_buf + 2 * FULL);
                fill_sd_table<FULL, BLOCK_THREADS>(w_last, s_swt[TILE_ROWS - 1u], s_lut_signed, sd_p0);
                fill_sd_table<FULL, BLOCK_THREADS>(s_target[0], s_swt[0], s_lut_signed, sd_p0 + FULL);
            }
            const float* cur_odd_l1 = cur_is_a ? buf_a : buf_b;
            const bool cur_swz_l1   = BUF_B_SMEM || (BUF_A_SMEM && (cur_is_a != 0));
            float my_min = 1e30f;
            {
                const float swt_l1 = s_swt[TILE_ROWS - 1u];
                for (int s = tid; s < TRELLIS_S; s += BLOCK_THREADS) {
                    const uint32_t us = static_cast<uint32_t>(s);
                    const float d = __fmul_rn(eval_cb_signed<CB_ID>(us, s_lut_signed) - w_last, swt_l1);
                    const uint32_t idx = cur_swz_l1 ? swz4_flt<SH4>(us & MASK_ODD) : (us & MASK_ODD);
                    my_min = fminf(my_min, fmaf(d, d, cur_odd_l1[idx]));
                }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) my_min = fminf(my_min, __shfl_xor_sync(0xFFFFFFFFu, my_min, d));
            if (lane == 0) s_red_val[warp] = my_min;
            __syncthreads();
            if (tid == 0) {
                float m = s_red_val[0];
                for (int w = 1; w < N_WARPS; ++w) m = fminf(m, s_red_val[w]);
                s_red_val[0] = m;
            }
            __syncthreads();
            const float m1 = s_red_val[0];

            // Lap 2 pair 0 (SUB_M1 = true); keeps cur_is_a <-> s_d_buf lockstep!
            if constexpr (SPLIT_SD_PATH) {
                if (cur_is_a) {
                    viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, true, true, true, USE_SD, BLOCK_THREADS>(
                        w_last, s_target[0], 0.0f, 0.0f, m1, s_d_buf, s_d_buf + FULL, buf_a, buf_b, bp_slot);
                    if constexpr (SPLIT_SD_INLINE_FILL) {
                        fill_sd_table<FULL, BLOCK_THREADS>(s_target[1], s_swt[0], s_lut_signed, s_d_buf + 2 * FULL);
                        fill_sd_table<FULL, BLOCK_THREADS>(s_target[2], s_swt[0], s_lut_signed, s_d_buf + 3 * FULL);
                    }
                } else {
                    viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, true, true, true, USE_SD, BLOCK_THREADS>(
                        w_last, s_target[0], 0.0f, 0.0f, m1, s_d_buf + 2 * FULL, s_d_buf + 3 * FULL, buf_b, buf_a, bp_slot);
                    if constexpr (SPLIT_SD_INLINE_FILL) {
                        fill_sd_table<FULL, BLOCK_THREADS>(s_target[1], s_swt[0], s_lut_signed, s_d_buf);
                        fill_sd_table<FULL, BLOCK_THREADS>(s_target[2], s_swt[0], s_lut_signed, s_d_buf + FULL);
                    }
                }
                if constexpr (!SPLIT_SD_INLINE_FILL) {
                    float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[1], s_swt[0], s_lut_signed, sd_nxt);
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[2], s_swt[0], s_lut_signed, sd_nxt + FULL);
                }
            } else {
                const float* sd_p = USE_SD ? (cur_is_a ? s_d_buf : (s_d_buf + 2 * FULL)) : s_lut_signed;
                const float* sd_e = USE_SD ? (sd_p + FULL) : s_lut_signed;
                const float sp0 = USE_SD ? 0.0f : s_swt[TILE_ROWS - 1u];
                const float se0 = USE_SD ? 0.0f : s_swt[0];
                if constexpr (BUF_A_SMEM && BUF_B_SMEM) {
                    float* cur_odd  = cur_is_a ? buf_a : buf_b;
                    float* next_odd = cur_is_a ? buf_b : buf_a;
                    viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, true, true, true, USE_SD, BLOCK_THREADS>(
                        w_last, s_target[0], sp0, se0, m1, sd_p, sd_e, cur_odd, next_odd, bp_slot);
                } else if constexpr (!BUF_A_SMEM && !BUF_B_SMEM) {
                    float* cur_odd  = cur_is_a ? buf_a : buf_b;
                    float* next_odd = cur_is_a ? buf_b : buf_a;
                    viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, true, false, false, USE_SD, BLOCK_THREADS>(
                        w_last, s_target[0], sp0, se0, m1, sd_p, sd_e, cur_odd, next_odd, bp_slot);
                } else if (cur_is_a) {
                    viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, true, true, false, USE_SD, BLOCK_THREADS>(
                        w_last, s_target[0], sp0, se0, m1, sd_p, sd_e, buf_a, buf_b, bp_slot);
                } else {
                    viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, true, false, true, USE_SD, BLOCK_THREADS>(
                        w_last, s_target[0], sp0, se0, m1, sd_p, sd_e, buf_b, buf_a, bp_slot);
                }
                if constexpr (USE_SD) {
                    float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[1], s_swt[0], s_lut_signed, sd_nxt);
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[2], s_swt[0], s_lut_signed, sd_nxt + FULL);
                }
            }
            __syncthreads();
            cur_is_a ^= 1;

            for (int p = 1; p < static_cast<int>(TILE_ELEMS / 2u); ++p) {
                const int st0 = 2 * p;
                const float sp = USE_SD ? 0.0f : s_swt[(st0 - 1) >> 3];
                const float se = USE_SD ? 0.0f : s_swt[st0 >> 3];
                uint8_t* bp_row = bp_slot + static_cast<size_t>(p) * PAIR_STRIDE;
                if constexpr (SPLIT_SD_PATH) {
                    if (cur_is_a) {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, true, USE_SD, BLOCK_THREADS>(
                            s_target[st0 - 1], s_target[st0], sp, se, 0.0f, s_d_buf, s_d_buf + FULL, buf_a, buf_b, bp_row);
                        if constexpr (SPLIT_SD_INLINE_FILL) {
                            if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, s_d_buf + 2 * FULL);
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, s_d_buf + 3 * FULL);
                            }
                        }
                    } else {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, true, USE_SD, BLOCK_THREADS>(
                            s_target[st0 - 1], s_target[st0], sp, se, 0.0f, s_d_buf + 2 * FULL, s_d_buf + 3 * FULL, buf_b, buf_a, bp_row);
                        if constexpr (SPLIT_SD_INLINE_FILL) {
                            if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, s_d_buf);
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, s_d_buf + FULL);
                            }
                        }
                    }
                    if constexpr (!SPLIT_SD_INLINE_FILL) {
                        if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                            float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, sd_nxt);
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, sd_nxt + FULL);
                        }
                    }
                } else {
                    const float* sd_p = USE_SD ? (cur_is_a ? s_d_buf : (s_d_buf + 2 * FULL)) : s_lut_signed;
                    const float* sd_e = USE_SD ? (sd_p + FULL) : s_lut_signed;
                    if constexpr (BUF_A_SMEM && BUF_B_SMEM) {
                        float* cur_odd  = cur_is_a ? buf_a : buf_b;
                        float* next_odd = cur_is_a ? buf_b : buf_a;
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, true, USE_SD, BLOCK_THREADS>(
                            s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, cur_odd, next_odd, bp_row);
                    } else if constexpr (!BUF_A_SMEM && !BUF_B_SMEM) {
                        float* cur_odd  = cur_is_a ? buf_a : buf_b;
                        float* next_odd = cur_is_a ? buf_b : buf_a;
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, false, false, USE_SD, BLOCK_THREADS>(
                            s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, cur_odd, next_odd, bp_row);
                    } else if (cur_is_a) {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, false, USE_SD, BLOCK_THREADS>(
                            s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, buf_a, buf_b, bp_row);
                    } else {
                        viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, false, true, USE_SD, BLOCK_THREADS>(
                            s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, buf_b, buf_a, bp_row);
                    }
                    if constexpr (USE_SD) {
                        if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                            float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, sd_nxt);
                            fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, sd_nxt + FULL);
                        }
                    }
                }
                __syncthreads();
                cur_is_a ^= 1;
            }

            const float* cur_odd_l2 = cur_is_a ? buf_a : buf_b;
            const bool cur_swz_l2   = BUF_B_SMEM || (BUF_A_SMEM && (cur_is_a != 0));
            float best_c = 1e30f;
            int best_s = 0;
            {
                const float swt_l2 = s_swt[TILE_ROWS - 1u];
                for (int s = tid; s < TRELLIS_S; s += BLOCK_THREADS) {
                    const uint32_t us = static_cast<uint32_t>(s);
                    const float d = __fmul_rn(eval_cb_signed<CB_ID>(us, s_lut_signed) - w_last, swt_l2);
                    const uint32_t idx = cur_swz_l2 ? swz4_flt<SH4>(us & MASK_ODD) : (us & MASK_ODD);
                    const float c = fmaf(d, d, cur_odd_l2[idx]);
                    if (c < best_c || (c == best_c && s < best_s)) { best_c = c; best_s = s; }
                }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, d);
                const int   os = __shfl_xor_sync(0xFFFFFFFFu, best_s, d);
                if (oc < best_c || (oc == best_c && os < best_s)) { best_c = oc; best_s = os; }
            }
            if (lane == 0) { s_red_val[warp] = best_c; s_red_idx[warp] = best_s; }
            __syncthreads();

            if (tid == 0) {
                float bc = s_red_val[0]; int bs = s_red_idx[0];
                for (int w = 1; w < N_WARPS; ++w) {
                    if (s_red_val[w] < bc || (s_red_val[w] == bc && s_red_idx[w] < bs)) {
                        bc = s_red_val[w]; bs = s_red_idx[w];
                    }
                }
                const uint16_t s_start = backtrack_dev<RATE_X2>(static_cast<uint16_t>(bs), bp_slot, s_branches);
                if (s_start == static_cast<uint16_t>(bs)) {
                    s_ctrl[0] = 0;
                    ++local_closed;
                    pack_branches_lsb(s_branches, RATE_X2, s_tw_ring + 1u);
                } else {
                    const uint16_t s_try = backtrack_dev<RATE_X2>(s_start, bp_slot, s_branches);
                    if (s_try == s_start) {
                        s_ctrl[0] = 0;
                        ++local_closed;
                        pack_branches_lsb(s_branches, RATE_X2, s_tw_ring + 1u);
                    } else {
                        s_ctrl[0] = 1;
                        s_ctrl[1] = static_cast<int>(s_start);
                        ++local_fallback;
                    }
                }
            }
            __syncthreads();

            if (s_ctrl[0] != 0) {
                const int seed = s_ctrl[1];
                cur_is_a = 1;
                viterbi_lazy_pair_fallback_first<CB_ID, k_even, k_odd, BUF_A_SMEM, BLOCK_THREADS>(
                    seed, s_target[0], s_swt[0], s_lut_signed, buf_a, bp_slot);
                if constexpr (USE_SD) {
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[1], s_swt[0], s_lut_signed, s_d_buf);
                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[2], s_swt[0], s_lut_signed, s_d_buf + FULL);
                }
                __syncthreads();
                for (int p = 1; p < static_cast<int>(TILE_ELEMS / 2u); ++p) {
                    const int st0 = 2 * p;
                    const float sp = USE_SD ? 0.0f : s_swt[(st0 - 1) >> 3];
                    const float se = USE_SD ? 0.0f : s_swt[st0 >> 3];
                    uint8_t* bp_row = bp_slot + static_cast<size_t>(p) * PAIR_STRIDE;
                    if constexpr (SPLIT_SD_PATH) {
                        if (cur_is_a) {
                            viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, true, USE_SD, BLOCK_THREADS>(
                                s_target[st0 - 1], s_target[st0], sp, se, 0.0f, s_d_buf, s_d_buf + FULL, buf_a, buf_b, bp_row);
                            if constexpr (SPLIT_SD_INLINE_FILL) {
                                if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, s_d_buf + 2 * FULL);
                                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, s_d_buf + 3 * FULL);
                                }
                            }
                        } else {
                            viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, true, USE_SD, BLOCK_THREADS>(
                                s_target[st0 - 1], s_target[st0], sp, se, 0.0f, s_d_buf + 2 * FULL, s_d_buf + 3 * FULL, buf_b, buf_a, bp_row);
                            if constexpr (SPLIT_SD_INLINE_FILL) {
                                if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, s_d_buf);
                                    fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, s_d_buf + FULL);
                                }
                            }
                        }
                        if constexpr (!SPLIT_SD_INLINE_FILL) {
                            if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                                float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, sd_nxt);
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, sd_nxt + FULL);
                            }
                        }
                    } else {
                        const float* sd_p = USE_SD ? (cur_is_a ? s_d_buf : (s_d_buf + 2 * FULL)) : s_lut_signed;
                        const float* sd_e = USE_SD ? (sd_p + FULL) : s_lut_signed;
                        if constexpr (BUF_A_SMEM && BUF_B_SMEM) {
                            float* cur_odd  = cur_is_a ? buf_a : buf_b;
                            float* next_odd = cur_is_a ? buf_b : buf_a;
                            viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, true, USE_SD, BLOCK_THREADS>(
                                s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, cur_odd, next_odd, bp_row);
                        } else if constexpr (!BUF_A_SMEM && !BUF_B_SMEM) {
                            float* cur_odd  = cur_is_a ? buf_a : buf_b;
                            float* next_odd = cur_is_a ? buf_b : buf_a;
                            viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, false, false, USE_SD, BLOCK_THREADS>(
                                s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, cur_odd, next_odd, bp_row);
                        } else if (cur_is_a) {
                            viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, true, false, USE_SD, BLOCK_THREADS>(
                                s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, buf_a, buf_b, bp_row);
                        } else {
                            viterbi_lazy_pair_dev<CB_ID, k_even, k_odd, true, false, false, true, USE_SD, BLOCK_THREADS>(
                                s_target[st0 - 1], s_target[st0], sp, se, 0.0f, sd_p, sd_e, buf_b, buf_a, bp_row);
                        }
                        if constexpr (USE_SD) {
                            if (p + 1 < static_cast<int>(TILE_ELEMS / 2u)) {
                                float* sd_nxt = cur_is_a ? (s_d_buf + 2 * FULL) : s_d_buf;
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 1], s_swt[(st0 + 1) >> 3], s_lut_signed, sd_nxt);
                                fill_sd_table<FULL, BLOCK_THREADS>(s_target[st0 + 2], s_swt[(st0 + 2) >> 3], s_lut_signed, sd_nxt + FULL);
                            }
                        }
                    }
                    __syncthreads();
                    cur_is_a ^= 1;
                }
                if (tid == 0) {
                    backtrack_dev<RATE_X2>(static_cast<uint16_t>(seed), bp_slot, s_branches);
                    pack_branches_lsb(s_branches, RATE_X2, s_tw_ring + 1u);
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            s_tw_ring[0] = s_tw_ring[nwords];
            s_tw_ring[nwords + 1u] = 0u;
            s_tw_ring[nwords + 2u] = 0u;
        }
        __syncthreads();

        uint32_t* dst_w = words_out + ((static_cast<size_t>(e) * n_rt + rt) * n_cb + cb) * nwords;
        if (tid < static_cast<int>(nwords)) {
            dst_w[tid] = s_tw_ring[tid + 1u];
        }
        if (tid < 32) {
            uint32_t st8[8];
            lane_states_ring<RATE_X2>(s_tw_ring, static_cast<uint32_t>(tid), st8);
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                Wq_out[e_base + static_cast<size_t>(r0 + tid) * K + (c0 + q)] = eval_cb_signed<CB_ID>(st8[q], s_lut_signed);
            }
        }
        __syncthreads();
    }

    if (tid == 0 && d_stats != nullptr) {
        if (local_closed > 0) atomicAdd(&d_stats[0], local_closed);
        if (local_fallback > 0) atomicAdd(&d_stats[1], local_fallback);
    }
}

// Vectorized float4 + 4-row-tiled block-8 LDLQ update (100% bit-exact c=0..7 fmaf order!)
__global__ void __launch_bounds__(256) utq_ldlq_update_kernel(
    const float* __restrict__ W_init,
    const float* __restrict__ Wq,
    float* __restrict__ W_cur,
    const float* __restrict__ L_ldlq,
    int E, int N, int K,
    int cb, int shared_L
) {
    __shared__ float s_err[32][8];

    const int e      = static_cast<int>(blockIdx.z);
    const int r_base = static_cast<int>(blockIdx.y) * 32;
    const int tx     = static_cast<int>(threadIdx.x);
    const int ty     = static_cast<int>(threadIdx.y);
    const int tid    = (ty << 5) + tx;
    const int c_end  = cb * static_cast<int>(TILE_COLS);
    const int j4     = static_cast<int>(blockIdx.x) * 32 + tx;

    if (e >= E || r_base >= N) return;

    {
        const int rr = tid >> 3;
        const int cc = tid & 7;
        const size_t roff = (static_cast<size_t>(e) * N + (r_base + rr)) * K + (c_end + cc);
        s_err[rr][cc] = W_init[roff] - Wq[roff];
    }
    __syncthreads();

    const int c_end4 = c_end >> 2;
    if (j4 >= c_end4) return;

    const int K4 = K >> 2;
    const size_t L_off4 = shared_L ? 0u : (static_cast<size_t>(e) * static_cast<size_t>(K) * K4);
    const float4* __restrict__ L4 = reinterpret_cast<const float4*>(L_ldlq) + L_off4;
    float4* __restrict__ W_cur4   = reinterpret_cast<float4*>(W_cur);

    float4 Lv[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        Lv[c] = L4[static_cast<size_t>(c_end + c) * K4 + j4];
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int rr = ty + (k << 3);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float err = s_err[rr][c];
            acc.x = fmaf(err, Lv[c].x, acc.x);
            acc.y = fmaf(err, Lv[c].y, acc.y);
            acc.z = fmaf(err, Lv[c].z, acc.z);
            acc.w = fmaf(err, Lv[c].w, acc.w);
        }
        const size_t dst_idx = (static_cast<size_t>(e) * N + (r_base + rr)) * K4 + j4;
        float4 cur = W_cur4[dst_idx];
        cur.x += acc.x;
        cur.y += acc.y;
        cur.z += acc.z;
        cur.w += acc.w;
        W_cur4[dst_idx] = cur;
    }
}

__global__ void __launch_bounds__(256) utq_pack_su_f32_kernel(
    const float* __restrict__ su_f32,
    uint32_t* __restrict__ out_u32,
    int total_words
) {
    const int wi = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (wi >= total_words) return;
    const float* src = su_f32 + static_cast<size_t>(wi) * 32u;
    uint32_t mask = 0u;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        if (src[b] < 0.0f) mask |= (1u << b);
    }
    out_u32[wi] = mask;
}

template <uint32_t CB_ID, uint32_t RATE_X2>
static int configure_kernel_smem(bool use_wide_cta) {
    constexpr size_t dyn_smem = dynamic_smem_bytes_for_rate<RATE_X2>();
    (void)use_wide_cta;
    if constexpr (dyn_smem > 32768u) {
        if constexpr (RATE_X2 <= 4u) {
            constexpr int BT = (CB_ID == CB_GAUSS128_I8) ? 1024 : 512;
            UTQ_CUDA_CHECK(cudaFuncSetAttribute(
                utq_viterbi_colblock_kernel<CB_ID, RATE_X2, BT, 1>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dyn_smem)));
        } else if constexpr (RATE_X2 == 5u) {
            constexpr int BT = 512;
            UTQ_CUDA_CHECK(cudaFuncSetAttribute(
                utq_viterbi_colblock_kernel<CB_ID, RATE_X2, BT, 1>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dyn_smem)));
        } else if constexpr (RATE_X2 == 6u) {
            UTQ_CUDA_CHECK(cudaFuncSetAttribute(
                utq_viterbi_colblock_kernel<CB_ID, RATE_X2, 1024, 1>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dyn_smem)));
        }
    }
    return 0;
}

template <uint32_t CB_ID>
static int configure_rate_smem(int rate_x2, bool use_wide_cta) {
    switch (rate_x2) {
        case 2:
            if constexpr (CB_ID == CB_GAUSS128_I8) return configure_kernel_smem<CB_ID, 2u>(use_wide_cta);
            return -2;
        case 3:
            if constexpr (CB_ID == CB_GAUSS128_I8) return configure_kernel_smem<CB_ID, 3u>(use_wide_cta);
            return -2;
        case 4:  return configure_kernel_smem<CB_ID, 4u>(use_wide_cta);
        case 5:  return configure_kernel_smem<CB_ID, 5u>(use_wide_cta);
        case 6:  return configure_kernel_smem<CB_ID, 6u>(use_wide_cta);
        case 7:  return configure_kernel_smem<CB_ID, 7u>(use_wide_cta);
        case 8:  return configure_kernel_smem<CB_ID, 8u>(use_wide_cta);
        case 9:  return configure_kernel_smem<CB_ID, 9u>(use_wide_cta);
        case 10: return configure_kernel_smem<CB_ID, 10u>(use_wide_cta);
        case 11: return configure_kernel_smem<CB_ID, 11u>(use_wide_cta);
        case 12: return configure_kernel_smem<CB_ID, 12u>(use_wide_cta);
        case 13: return configure_kernel_smem<CB_ID, 13u>(use_wide_cta);
        case 14: return configure_kernel_smem<CB_ID, 14u>(use_wide_cta);
        case 15: return configure_kernel_smem<CB_ID, 15u>(use_wide_cta);
        case 16: return configure_kernel_smem<CB_ID, 16u>(use_wide_cta);
        default: return -2;
    }
}

template <uint32_t CB_ID, uint32_t RATE_X2>
static inline void launch_rate_kernel(
    int n_slots, bool use_wide_cta,
    const float* d_W_cur, float* d_Wq, uint32_t* d_words,
    float* d_cost, uint8_t* d_bp, const float* d_lut, const float* d_row_swt,
    int E, int N, int K, int cb, int warm_steps, int* d_stats, int* d_tile_counter,
    cudaStream_t stream
) {
    constexpr size_t dyn_smem = dynamic_smem_bytes_for_rate<RATE_X2>();
    if constexpr (RATE_X2 == 2u) {
        (void)use_wide_cta;
        // 512t (<=128 regs/thread) keeps 0 B spills across sm_80/86/89/90/100/120a with 0 dyn SMEM.
        constexpr int BT = 512;
        utq_viterbi_colblock_kernel<CB_ID, RATE_X2, BT, 1><<<n_slots, BT, dyn_smem, stream>>>(
            d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
    } else if constexpr (RATE_X2 <= 4u) {
        (void)use_wide_cta;
        constexpr int BT = (CB_ID == CB_GAUSS128_I8) ? 1024 : 512;
        utq_viterbi_colblock_kernel<CB_ID, RATE_X2, BT, 1><<<n_slots, BT, dyn_smem, stream>>>(
            d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
    } else if constexpr (RATE_X2 == 5u) {
        (void)use_wide_cta;
        // 512t (<=128 regs/thread) keeps 0 B spills across sm_80/86/89/90/100/120a for all codebooks.
        constexpr int BT = 512;
        utq_viterbi_colblock_kernel<CB_ID, RATE_X2, BT, 1><<<n_slots, BT, dyn_smem, stream>>>(
            d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
    } else if constexpr (RATE_X2 == 6u) {
        (void)use_wide_cta;
        utq_viterbi_colblock_kernel<CB_ID, RATE_X2, 1024, 1><<<n_slots, 1024, dyn_smem, stream>>>(
            d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
    } else if constexpr (RATE_X2 == 7u) {
        (void)use_wide_cta;
        // M_PAIR == 512: 256t (<=255 regs/thread) keeps 0 B spills across sm_80/86/89/90/100/120a for all codebooks.
        constexpr int BT = 256;
        utq_viterbi_colblock_kernel<CB_ID, RATE_X2, BT, 1><<<n_slots, BT, dyn_smem, stream>>>(
            d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
    } else if constexpr (RATE_X2 == 8u) {
        (void)use_wide_cta;
        utq_viterbi_colblock_kernel<CB_ID, RATE_X2, 256, 2><<<n_slots, 256, dyn_smem, stream>>>(
            d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
    } else {
        // RATE_X2 in 9..16: 1024t when total_tiles <= SMs; 512t (2 CTAs/SM) otherwise!
        if (use_wide_cta) {
            utq_viterbi_colblock_kernel<CB_ID, RATE_X2, 1024, 1><<<n_slots, 1024, dyn_smem, stream>>>(
                d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
        } else {
            utq_viterbi_colblock_kernel<CB_ID, RATE_X2, 512, 2><<<n_slots, 512, dyn_smem, stream>>>(
                d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter);
        }
    }
}

template <uint32_t CB_ID>
static int dispatch_rate(
    int rate_x2, int n_slots, bool use_wide_cta,
    const float* d_W_cur, float* d_Wq, uint32_t* d_words,
    float* d_cost, uint8_t* d_bp, const float* d_lut, const float* d_row_swt,
    int E, int N, int K, int cb, int warm_steps, int* d_stats, int* d_tile_counter,
    cudaStream_t stream
) {
    switch (rate_x2) {
        case 2:
            if constexpr (CB_ID == CB_GAUSS128_I8) {
                launch_rate_kernel<CB_ID, 2u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream);
                return 0;
            }
            return -2;
        case 3:
            if constexpr (CB_ID == CB_GAUSS128_I8) {
                launch_rate_kernel<CB_ID, 3u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream);
                return 0;
            }
            return -2;
        case 4:  launch_rate_kernel<CB_ID, 4u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 5:  launch_rate_kernel<CB_ID, 5u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 6:  launch_rate_kernel<CB_ID, 6u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 7:  launch_rate_kernel<CB_ID, 7u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 8:  launch_rate_kernel<CB_ID, 8u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 9:  launch_rate_kernel<CB_ID, 9u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 10: launch_rate_kernel<CB_ID, 10u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 11: launch_rate_kernel<CB_ID, 11u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 12: launch_rate_kernel<CB_ID, 12u>(n_slots, use_wide_cta, d_W_cur, d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, d_stats, d_tile_counter, stream); return 0;
        case 13: launch_rate_kernel<CB_ID, 13u>(n_slots, use_wide_cta, d_W_cur,
                      d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps,
                      d_stats, d_tile_counter, stream); return 0;
        case 14: launch_rate_kernel<CB_ID, 14u>(n_slots, use_wide_cta, d_W_cur,
                      d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps,
                      d_stats, d_tile_counter, stream); return 0;
        case 15: launch_rate_kernel<CB_ID, 15u>(n_slots, use_wide_cta, d_W_cur,
                      d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps,
                      d_stats, d_tile_counter, stream); return 0;
        case 16: launch_rate_kernel<CB_ID, 16u>(n_slots, use_wide_cta, d_W_cur,
                      d_Wq, d_words, d_cost, d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps,
                      d_stats, d_tile_counter, stream); return 0;
        default: return -2;
    }
}

struct EncContext {
    int      device_id    = -1;
    int      n_slots      = 0;
    int      sm_count     = 0;
    float*   d_cost       = nullptr;
    uint8_t* d_bp         = nullptr;
    int*     d_stats      = nullptr;
    int*     d_cb_ctr     = nullptr;
    int      cap_cb_ctr   = 0;
    float*   d_w_scratch  = nullptr;
    size_t   cap_w_elems  = 0;
};

static EncContext g_ctx;

static int resolve_n_slots(int device_id, int requested_n_slots) {
    if (const char* env_s = getenv("UTQ_ENCODER_SLOTS")) {
        if (env_s[0] != '\0') {
            char* endp = nullptr;
            long v = strtol(env_s, &endp, 10);
            if (endp == env_s || *endp != '\0' || v <= 0 || v > 4096) {
                fprintf(stderr, "[utq_trellis_enc] Invalid UTQ_ENCODER_SLOTS='%s' (expected integer in 1..4096)\n", env_s);
                return -1;
            }
            return static_cast<int>(v);
        }
    }
    if (requested_n_slots < 0 || requested_n_slots > 4096) {
        fprintf(stderr, "[utq_trellis_enc] Invalid n_slots=%d (expected 0=auto or 1..4096)\n", requested_n_slots);
        return -1;
    }
    if (requested_n_slots > 0) return requested_n_slots;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id) == cudaSuccess && sms > 0) {
        int auto_slots = 2 * sms;
        if (auto_slots < 32)  auto_slots = 32;
        if (auto_slots > 512) auto_slots = 512;
        return auto_slots;
    }
    return 128;
}

static int alloc_enc_ctx(EncContext* ctx, int device_id, int n_slots) {
    UTQ_CUDA_CHECK(cudaSetDevice(device_id));
    n_slots = resolve_n_slots(device_id, n_slots);
    if (n_slots <= 0) return -3;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id) != cudaSuccess || sms <= 0) {
        sms = 64;
    }
    ctx->device_id = device_id;
    ctx->n_slots   = n_slots;
    ctx->sm_count  = sms;
    UTQ_CUDA_CHECK(cudaMalloc(&ctx->d_cost,  static_cast<size_t>(n_slots) * COST_SLOT_FLOATS * sizeof(float)));
    UTQ_CUDA_CHECK(cudaMalloc(&ctx->d_bp,    static_cast<size_t>(n_slots) * BP_SLOT_BYTES * sizeof(uint8_t)));
    UTQ_CUDA_CHECK(cudaMalloc(&ctx->d_stats, 2u * sizeof(int)));
    return 0;
}

static void free_enc_ctx(EncContext* ctx) {
    if (!ctx) return;
    if (ctx->device_id >= 0) cudaSetDevice(ctx->device_id);
    if (ctx->d_cost)      { cudaFree(ctx->d_cost);      ctx->d_cost = nullptr; }
    if (ctx->d_bp)        { cudaFree(ctx->d_bp);        ctx->d_bp = nullptr; }
    if (ctx->d_stats)     { cudaFree(ctx->d_stats);     ctx->d_stats = nullptr; }
    if (ctx->d_cb_ctr)    { cudaFree(ctx->d_cb_ctr);    ctx->d_cb_ctr = nullptr; }
    if (ctx->d_w_scratch) { cudaFree(ctx->d_w_scratch); ctx->d_w_scratch = nullptr; }
    ctx->cap_cb_ctr  = 0;
    ctx->cap_w_elems = 0;
    ctx->n_slots     = 0;
    ctx->sm_count    = 0;
}

struct ScopedCudaDevice {
    int prev_dev = -1;
    explicit ScopedCudaDevice(int target_dev) {
        if (cudaGetDevice(&prev_dev) != cudaSuccess) prev_dev = -1;
        if (target_dev >= 0 && prev_dev != target_dev) cudaSetDevice(target_dev);
    }
    ~ScopedCudaDevice() {
        if (prev_dev >= 0) cudaSetDevice(prev_dev);
    }
};

static int ensure_w_scratch(EncContext* ctx, size_t need_elems, cudaStream_t stream) {
    if (need_elems <= ctx->cap_w_elems && ctx->d_w_scratch != nullptr) return 0;
    if (ctx->d_w_scratch) {
        UTQ_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(ctx->d_w_scratch);
        ctx->d_w_scratch = nullptr;
        ctx->cap_w_elems = 0;
    }
    UTQ_CUDA_CHECK(cudaMalloc(&ctx->d_w_scratch, need_elems * sizeof(float)));
    ctx->cap_w_elems = need_elems;
    return 0;
}

static int ensure_cb_ctr(EncContext* ctx, int need_cb, cudaStream_t stream) {
    if (need_cb <= ctx->cap_cb_ctr && ctx->d_cb_ctr != nullptr) return 0;
    if (ctx->d_cb_ctr) {
        UTQ_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(ctx->d_cb_ctr);
        ctx->d_cb_ctr = nullptr;
        ctx->cap_cb_ctr = 0;
    }
    UTQ_CUDA_CHECK(cudaMalloc(&ctx->d_cb_ctr, static_cast<size_t>(need_cb) * sizeof(int)));
    ctx->cap_cb_ctr = need_cb;
    return 0;
}

static int run_device_ldlq_impl(
    EncContext* ctx,
    const float* d_W_init,
    const float* d_L_ldlq,
    int shared_L,
    const float* d_lut,
    const float* d_row_swt,
    int cb_id,
    int E, int N, int K,
    int rate_x2,
    int warm_steps,
    float* d_Wq_out,
    uint32_t* d_words_out,
    int* out_tb_closed,
    int* out_tb_fallback,
    cudaStream_t stream
) {
    if (!ctx || !ctx->d_cost || !d_W_init || !d_lut || !d_Wq_out || !d_words_out) return -1;
    if (E <= 0 || N <= 0 || K <= 0) return -3;
    if ((N % static_cast<int>(TILE_ROWS)) != 0 || (K % static_cast<int>(HADAMARD_BLOCK)) != 0) return -3;
    if (cb_id < 0 || cb_id > 2 || rate_x2 < 2 || rate_x2 > 16 ||
        (rate_x2 >= 13 && cb_id == 0) || (rate_x2 <= 3 && cb_id != static_cast<int>(CB_GAUSS128_I8))) return -2;
    if (d_L_ldlq != nullptr) {
        if (((reinterpret_cast<uintptr_t>(d_L_ldlq) | reinterpret_cast<uintptr_t>(d_W_init) |
              reinterpret_cast<uintptr_t>(d_Wq_out)) & 15u) != 0u) {
            fprintf(stderr, "[utq_trellis_enc] LDLQ device pointers (d_W_init, d_Wq_out, d_L_ldlq) must be 16-byte aligned\n");
            return -3;
        }
    }
    if (warm_steps <= 0 || warm_steps > static_cast<int>(TILE_ELEMS)) warm_steps = static_cast<int>(TILE_ELEMS);

    ScopedCudaDevice dev_guard(ctx->device_id);
    const int n_rt = N / static_cast<int>(TILE_ROWS);
    const int n_cb = K / static_cast<int>(TILE_COLS);
    const int total_tiles = E * n_rt;
    const size_t total_w_elems = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K);

    const bool use_wide_cta = (total_tiles <= ctx->sm_count);

    {
        int smem_rc = 0;
        if (cb_id == static_cast<int>(CB_GAUSS128_I8)) {
            smem_rc = configure_rate_smem<CB_GAUSS128_I8>(rate_x2, use_wide_cta);
        } else if (cb_id == static_cast<int>(CB_GAUSS512_I8)) {
            smem_rc = configure_rate_smem<CB_GAUSS512_I8>(rate_x2, use_wide_cta);
        } else {
            smem_rc = configure_rate_smem<CB_GAUSS1024_I8>(rate_x2, use_wide_cta);
        }
        if (smem_rc != 0) return smem_rc;
    }

    const float* d_w_cur_ro = d_W_init;
    float* d_w_cur_rw = nullptr;
    if (d_L_ldlq != nullptr) {
        if (ensure_w_scratch(ctx, total_w_elems, stream) != 0) return -1;
        UTQ_CUDA_CHECK(cudaMemcpyAsync(ctx->d_w_scratch, d_W_init, total_w_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        d_w_cur_ro = ctx->d_w_scratch;
        d_w_cur_rw = ctx->d_w_scratch;
    }

    const bool want_stats = (out_tb_closed != nullptr || out_tb_fallback != nullptr);
    int* stats_ptr = want_stats ? ctx->d_stats : nullptr;
    if (want_stats) {
        UTQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_stats, 0, 2u * sizeof(int), stream));
    }

    // 1 CTA/SM for 1-block/SM rates (3..7); 2 CTAs/SM for 2-block/SM rates (8..16)
    const int max_conc = (rate_x2 <= 7) ? ctx->sm_count : (2 * ctx->sm_count);
    int active_slots = ctx->n_slots;
    if (active_slots > max_conc) active_slots = max_conc;
    if (active_slots > total_tiles) active_slots = total_tiles;
    if (active_slots < 1) active_slots = 1;

    int* d_cb_ctr = nullptr;
    if (total_tiles > active_slots) {
        if (ensure_cb_ctr(ctx, n_cb, stream) != 0) return -1;
        UTQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_cb_ctr, 0, static_cast<size_t>(n_cb) * sizeof(int), stream));
        d_cb_ctr = ctx->d_cb_ctr;
    }

    for (int cb = n_cb - 1; cb >= 0; --cb) {
        int* ctr_ptr = d_cb_ctr ? (d_cb_ctr + cb) : nullptr;
        int rc = 0;
        if (cb_id == static_cast<int>(CB_GAUSS128_I8)) {
            rc = dispatch_rate<CB_GAUSS128_I8>(rate_x2, active_slots, use_wide_cta, d_w_cur_ro, d_Wq_out, d_words_out,
                ctx->d_cost, ctx->d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, stats_ptr, ctr_ptr, stream);
        } else if (cb_id == static_cast<int>(CB_GAUSS512_I8)) {
            rc = dispatch_rate<CB_GAUSS512_I8>(rate_x2, active_slots, use_wide_cta, d_w_cur_ro, d_Wq_out, d_words_out,
                ctx->d_cost, ctx->d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, stats_ptr, ctr_ptr, stream);
        } else {
            rc = dispatch_rate<CB_GAUSS1024_I8>(rate_x2, active_slots, use_wide_cta, d_w_cur_ro, d_Wq_out, d_words_out,
                ctx->d_cost, ctx->d_bp, d_lut, d_row_swt, E, N, K, cb, warm_steps, stats_ptr, ctr_ptr, stream);
        }
        if (rc != 0) return rc;
        if (d_L_ldlq != nullptr && cb > 0) {
            const int c_end4 = (cb * static_cast<int>(TILE_COLS)) >> 2;
            dim3 block(32, 8, 1);
            dim3 grid((c_end4 + 31) / 32, N / 32, E);
            utq_ldlq_update_kernel<<<grid, block, 0, stream>>>(d_W_init, d_Wq_out, d_w_cur_rw, d_L_ldlq, E, N, K, cb, shared_L);
        }
    }

    UTQ_CUDA_CHECK(cudaGetLastError());
    if (want_stats) {
        int stats[2] = {0, 0};
        UTQ_CUDA_CHECK(cudaMemcpyAsync(stats, ctx->d_stats, 2u * sizeof(int), cudaMemcpyDeviceToHost, stream));
        UTQ_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (out_tb_closed)   *out_tb_closed = stats[0];
        if (out_tb_fallback) *out_tb_fallback = stats[1];
    }
    return 0;
}

} // namespace

// ============================================================================
// Production Per-GPU Handle & Zero-Copy Device-Pointer C ABI (multi-GPU safe!)
// ============================================================================
extern "C" int utq_enc_create_handle(int device_id, int n_slots, void** out_handle) {
    if (!out_handle) return -1;
    EncContext* ctx = new EncContext();
    int rc = alloc_enc_ctx(ctx, device_id, n_slots);
    if (rc != 0) {
        free_enc_ctx(ctx);
        delete ctx;
        *out_handle = nullptr;
        return rc;
    }
    *out_handle = ctx;
    return 0;
}

extern "C" void utq_enc_destroy_handle(void* handle) {
    if (!handle) return;
    EncContext* ctx = static_cast<EncContext*>(handle);
    free_enc_ctx(ctx);
    delete ctx;
}

extern "C" int utq_enc_quantize_device_ldlq_weighted(
    void* handle,
    const float* d_W_init,
    const float* d_L_ldlq,
    int shared_L,
    const float* d_lut,
    const float* d_row_swt,
    int cb_id,
    int E, int N, int K,
    int rate_x2,
    int warm_steps,
    float* d_Wq_out,
    uint32_t* d_words_out,
    int* out_tb_closed,
    int* out_tb_fallback,
    void* cuda_stream
) {
    EncContext* ctx = static_cast<EncContext*>(handle);
    return run_device_ldlq_impl(
        ctx, d_W_init, d_L_ldlq, shared_L, d_lut, d_row_swt, cb_id, E, N, K, rate_x2, warm_steps,
        d_Wq_out, d_words_out, out_tb_closed, out_tb_fallback,
        reinterpret_cast<cudaStream_t>(cuda_stream));
}

extern "C" int utq_enc_quantize_device_ldlq(
    void* handle,
    const float* d_W_init,
    const float* d_L_ldlq,
    int shared_L,
    const float* d_lut,
    int cb_id,
    int E, int N, int K,
    int rate_x2,
    int warm_steps,
    float* d_Wq_out,
    uint32_t* d_words_out,
    int* out_tb_closed,
    int* out_tb_fallback,
    void* cuda_stream
) {
    return utq_enc_quantize_device_ldlq_weighted(
        handle, d_W_init, d_L_ldlq, shared_L, d_lut, nullptr, cb_id, E, N, K, rate_x2, warm_steps,
        d_Wq_out, d_words_out, out_tb_closed, out_tb_fallback, cuda_stream);
}

extern "C" int utq_pack_su_f32_to_u32_device(
    int device_id,
    const float* d_su_f32,
    uint32_t* d_out_u32,
    int n_rows,
    int K,
    void* cuda_stream
) {
    if (!d_su_f32 || !d_out_u32 || n_rows <= 0 || K <= 0 || (K % 32) != 0) return -3;
    ScopedCudaDevice dev_guard(device_id);
    const int total_words = n_rows * (K / 32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    utq_pack_su_f32_kernel<<<(total_words + 255) / 256, 256, 0, stream>>>(d_su_f32, d_out_u32, total_words);
    UTQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

// ============================================================================
// Legacy Single-Context Host-Pointer Convenience C ABI
// ============================================================================
extern "C" int utq_enc_init(int device_id, int n_slots) {
    n_slots = resolve_n_slots(device_id, n_slots);
    if (n_slots <= 0) return -3;
    if (g_ctx.d_cost != nullptr && g_ctx.device_id == device_id && g_ctx.n_slots == n_slots) {
        UTQ_CUDA_CHECK(cudaSetDevice(device_id));
        return 0;
    }
    free_enc_ctx(&g_ctx);
    return alloc_enc_ctx(&g_ctx, device_id, n_slots);
}

extern "C" void utq_enc_destroy() {
    free_enc_ctx(&g_ctx);
}

extern "C" int utq_enc_quantize_batch_ldlq(
    const float* h_W_init,
    const float* h_L_ldlq,
    int shared_L,
    const float* h_lut,
    int cb_id,
    int E, int N, int K,
    int rate_x2,
    int warm_steps,
    float* h_Wq_out,
    uint32_t* h_words_out,
    int* out_tb_closed,
    int* out_tb_fallback
) {
    if (g_ctx.d_cost == nullptr) {
        if (utq_enc_init(0, 0) != 0) return -1;
    }
    if ((N % static_cast<int>(TILE_ROWS)) != 0 || (K % static_cast<int>(HADAMARD_BLOCK)) != 0) return -3;
    if (cb_id < 0 || cb_id > 2 || rate_x2 < 2 || rate_x2 > 16 ||
        (rate_x2 >= 13 && cb_id == 0) || (rate_x2 <= 3 && cb_id != static_cast<int>(CB_GAUSS128_I8))) return -2;

    const int n_rt = N / static_cast<int>(TILE_ROWS);
    const int n_cb = K / static_cast<int>(TILE_COLS);
    const uint32_t nwords = 4u * static_cast<uint32_t>(rate_x2);

    const size_t w_elems_per_e = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t l_elems_per_e = static_cast<size_t>(K) * static_cast<size_t>(K);
    const size_t words_per_e   = static_cast<size_t>(n_rt) * static_cast<size_t>(n_cb) * nwords;

    const size_t lut_elems = static_cast<size_t>(codebook_half_size(static_cast<uint32_t>(cb_id)));
    float* d_lut = nullptr;
    UTQ_CUDA_CHECK(cudaMalloc(&d_lut, lut_elems * sizeof(float)));
    UTQ_CUDA_CHECK(cudaMemcpy(d_lut, h_lut, lut_elems * sizeof(float), cudaMemcpyHostToDevice));

    const size_t bytes_per_e = 3u * w_elems_per_e * sizeof(float) +
                               ((h_L_ldlq && !shared_L) ? l_elems_per_e * sizeof(float) : 0u) +
                               words_per_e * sizeof(uint32_t);
    int chunk_E = static_cast<int>((12ull << 30) / (bytes_per_e ? bytes_per_e : 1u));
    if (chunk_E < 1) chunk_E = 1;
    if (chunk_E > E) chunk_E = E;

    float *d_W_init = nullptr, *d_Wq = nullptr, *d_L = nullptr;
    uint32_t *d_words = nullptr;
    UTQ_CUDA_CHECK(cudaMalloc(&d_W_init, static_cast<size_t>(chunk_E) * w_elems_per_e * sizeof(float)));
    UTQ_CUDA_CHECK(cudaMalloc(&d_Wq,     static_cast<size_t>(chunk_E) * w_elems_per_e * sizeof(float)));
    UTQ_CUDA_CHECK(cudaMalloc(&d_words,  static_cast<size_t>(chunk_E) * words_per_e * sizeof(uint32_t)));
    if (h_L_ldlq) {
        const size_t l_alloc_e = shared_L ? 1u : static_cast<size_t>(chunk_E);
        UTQ_CUDA_CHECK(cudaMalloc(&d_L, l_alloc_e * l_elems_per_e * sizeof(float)));
        if (shared_L) {
            UTQ_CUDA_CHECK(cudaMemcpy(d_L, h_L_ldlq, l_elems_per_e * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    int tot_closed = 0, tot_fallback = 0;
    for (int e0 = 0; e0 < E; e0 += chunk_E) {
        const int ec = (e0 + chunk_E <= E) ? chunk_E : (E - e0);
        const size_t w_bytes = static_cast<size_t>(ec) * w_elems_per_e * sizeof(float);
        UTQ_CUDA_CHECK(cudaMemcpy(d_W_init, h_W_init + static_cast<size_t>(e0) * w_elems_per_e, w_bytes, cudaMemcpyHostToDevice));
        if (h_L_ldlq && !shared_L) {
            const size_t l_bytes = static_cast<size_t>(ec) * l_elems_per_e * sizeof(float);
            UTQ_CUDA_CHECK(cudaMemcpy(d_L, h_L_ldlq + static_cast<size_t>(e0) * l_elems_per_e, l_bytes, cudaMemcpyHostToDevice));
        }
        int c0 = 0, f0 = 0;
        int rc = run_device_ldlq_impl(
            &g_ctx, d_W_init, d_L, shared_L, d_lut, nullptr, cb_id, ec, N, K, rate_x2, warm_steps,
            d_Wq, d_words, &c0, &f0, nullptr);
        if (rc != 0) {
            cudaFree(d_lut); cudaFree(d_W_init); cudaFree(d_Wq); cudaFree(d_words);
            if (d_L) cudaFree(d_L);
            return rc;
        }
        tot_closed += c0;
        tot_fallback += f0;
        UTQ_CUDA_CHECK(cudaMemcpy(h_Wq_out + static_cast<size_t>(e0) * w_elems_per_e, d_Wq, w_bytes, cudaMemcpyDeviceToHost));
        UTQ_CUDA_CHECK(cudaMemcpy(h_words_out + static_cast<size_t>(e0) * words_per_e, d_words,
                                  static_cast<size_t>(ec) * words_per_e * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }

    if (out_tb_closed)   *out_tb_closed = tot_closed;
    if (out_tb_fallback) *out_tb_fallback = tot_fallback;

    cudaFree(d_lut); cudaFree(d_W_init); cudaFree(d_Wq); cudaFree(d_words);
    if (d_L) cudaFree(d_L);
    return 0;
}

#ifdef UTQ_ENC_MAIN
#include <chrono>
#include <vector>

int main() {
    if (utq_enc_init(0, 0) != 0) return 1;
    std::vector<float> W(512 * 2048), Wq(512 * 2048);
    uint64_t rng = 0x123456789ABCDEF0ull;
    auto urand = [&]() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return double(rng * 0x2545F4914F6CDD1Dull) / double(~0ull);
    };
    for (size_t i = 0; i < W.size(); i += 2) {
        double u1 = fmax(urand(), 1e-12), u2 = urand();
        double r = sqrt(-2.0 * log(u1));
        W[i]   = static_cast<float>(r * cos(6.283185307179586 * u2));
        W[i+1] = static_cast<float>(r * sin(6.283185307179586 * u2));
    }
    struct Case { int cb; int rx2; float sc; };
    Case cases[] = {{0, 2, 0.90f}, {0, 3, 0.96f}, {0, 4, 1.00f}, {0, 5, 1.04f}, {0, 6, 1.08f}, {1, 8, 1.10f}, {2, 10, 1.16f}, {2, 12, 1.22f}};
    for (auto& c : cases) {
        std::vector<int8_t> signed_lut(codebook_full_size(static_cast<uint32_t>(c.cb)));
        double rms = build_canonical_lut(static_cast<uint32_t>(c.cb), signed_lut.data());
        uint32_t half = codebook_half_size(static_cast<uint32_t>(c.cb));
        std::vector<float> lut_f(half);
        for (uint32_t j = 0; j < half; ++j) lut_f[j] = static_cast<float>(signed_lut[j] * (c.sc / rms));
        std::vector<uint32_t> words((512u / 32u) * (2048u / 8u) * (4u * c.rx2));
        int closed = 0, fb = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        int rc = utq_enc_quantize_batch_ldlq(W.data(), nullptr, 0, lut_f.data(), c.cb, 1, 512, 2048, c.rx2, 256, Wq.data(), words.data(), &closed, &fb);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double sse = 0.0, ssw = 0.0;
        for (size_t i = 0; i < W.size(); ++i) { double d = W[i] - Wq[i]; sse += d * d; ssw += double(W[i]) * W[i]; }
        const uint32_t shift = codebook_shift(static_cast<uint32_t>(c.cb));
        const uint32_t nwords = 4u * c.rx2;
        double max_rt_err = 0.0;
        for (uint32_t rt = 0; rt < 16u; ++rt) {
            for (uint32_t cb_i = 0; cb_i < 256u; ++cb_i) {
                const uint32_t* tw = words.data() + (rt * 256u + cb_i) * nwords;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t st[8];
                    lane_states_rt(tw, static_cast<uint32_t>(c.rx2), lane, st);
                    for (uint32_t q = 0; q < 8u; ++q) {
                        int8_t qi = signed_lut[(st[q] * MUL_CONST) >> shift];
                        float w_dec = static_cast<float>(qi) * static_cast<float>(c.sc / rms);
                        float w_gpu = Wq[(rt * 32u + lane) * 2048u + cb_i * 8u + q];
                        max_rt_err = fmax(max_rt_err, fabs(double(w_dec) - double(w_gpu)));
                    }
                }
            }
        }
        printf("utq_enc LSB cb=%d @ %.1fb: rc=%d SNR=%.2f dB closed=%d/%d fb=%d rt_err=%.2e time=%.1f ms\n",
               c.cb, 0.5 * c.rx2, rc, 10.0 * log10(ssw / sse), closed, closed + fb, fb, max_rt_err, ms);
        if (rc != 0 || max_rt_err > 1e-5) return 2;
    }
    utq_enc_destroy();
    return 0;
}
#endif
