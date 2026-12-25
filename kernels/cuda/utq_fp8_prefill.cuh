// SPDX-License-Identifier: Apache-2.0
// Roofline sm_89+/sm_120/sm_121 BM=64 BN=128 FP8 E4M3 mma.m16n8k32 UTQ v1 MoE Prefill
// Decodes directly from utq::UtqLmHalf<RATE_X2> lane-major packed layout (zero extra SMEM for trellis words!)
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef UTQ_CUDA_MOE_PREFILL_FP8
#define UTQ_CUDA_MOE_PREFILL_FP8 4u
#endif

// Build exact FP8 E4M3 LUT from signed-i8 codebook (m_i8 / 128.0f -> E4M3)
static inline void utq_build_lut_e4m3_from_i8(uint8_t* dst, const int8_t* src_i8, uint32_t sz) {
    for (uint32_t i = 0; i < sz; ++i) {
        __nv_fp8_e4m3 f8(float(src_i8[i]) * (1.0f / 128.0f));
        dst[i] = f8.__x;
    }
}

// Fast per-row (after s_u + H128) FP8 E4M3 quantization:
// Pass 1: rotate BF16 (or F32) -> BF16 X_rot (existing utq_prep_bf16_* kernels)
// Pass 2: 256-thread/row absmax -> scale = absmax / 448.0f -> E4M3 + scale
static __global__ void __launch_bounds__(256) utq_bf16_rot_to_e4m3_row_kernel(
    const __nv_bfloat16* __restrict__ X_rot,  // [M_tot, K]
    uint8_t*             __restrict__ X_e4m3, // [M_tot, K]
    float*               __restrict__ X_sc,   // [M_tot]
    int K, int M_tot
) {
    const int row = blockIdx.x;
    if (row >= M_tot) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = X_rot + static_cast<size_t>(row) * K;
    uint8_t* xo = X_e4m3 + static_cast<size_t>(row) * K;

    float amax = 0.0f;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        uint2 raw = *reinterpret_cast<const uint2*>(xr + c);
        float v0 = __bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu));
        float v1 = __bfloat162float(__ushort_as_bfloat16(raw.x >> 16));
        float v2 = __bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu));
        float v3 = __bfloat162float(__ushort_as_bfloat16(raw.y >> 16));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid < 8) {
        float v = s_max[tid];
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFu, v, mask));
        if (tid == 0) {
            float sc = (v > 1e-12f) ? (v / 448.0f) : 1.0f;
            s_max[0] = sc;
            X_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = (s_max[0] > 0.0f) ? (1.0f / s_max[0]) : 0.0f;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        uint2 raw = *reinterpret_cast<const uint2*>(xr + c);
        float v0 = __bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu)) * inv_sc;
        float v1 = __bfloat162float(__ushort_as_bfloat16(raw.x >> 16)) * inv_sc;
        float v2 = __bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu)) * inv_sc;
        float v3 = __bfloat162float(__ushort_as_bfloat16(raw.y >> 16)) * inv_sc;
        uint32_t p = (uint32_t)__nv_fp8_e4m3(v0).__x
                   | ((uint32_t)__nv_fp8_e4m3(v1).__x << 8)
                   | ((uint32_t)__nv_fp8_e4m3(v2).__x << 16)
                   | ((uint32_t)__nv_fp8_e4m3(v3).__x << 24);
        *reinterpret_cast<uint32_t*>(xo + c) = p;
    }
}

__device__ __forceinline__ void utq_fp8_cp_async16(void* smem, const void* gmem) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem));
}
__device__ __forceinline__ void utq_fp8_cp_async16_z(void* smem, const void* gmem, int src_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void utq_fp8_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void utq_fp8_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

static constexpr size_t UTQ_FP8_PREP_MAX_DYN_SMEM = 49152u - 4096u;

static __global__ void utq_fp8_probe_arch_kernel(int* out_has_fp8_mma) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    *out_has_fp8_mma = 1;
#else
    *out_has_fp8_mma = 0;
#endif
}

__device__ __forceinline__ void utq_fp8_mma16832(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void utq_fp8_ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void utq_fp8_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

template <uint32_t RATE_X2, uint32_t CB_ID, int NSA = 4>
__global__ __launch_bounds__(128, 3)
void utq_prefill_fp8_bm64_kernel(
    const uint32_t* __restrict__ words_all,      // lane-major utq::UtqLmHalf packed [E, n_rt, K/64, GRP_STRIDE] or flat
    const float*    __restrict__ s_row_all,      // [E, N]
    const uint8_t*  __restrict__ x_e4m3,         // [total_slots, K]
    const float*    __restrict__ x_scale,        // [total_slots]
    const uint4*    __restrict__ d_tiles,        // [max_tiles] {e, m0, mlen, _}
    uint32_t                     max_tiles,
    float*          __restrict__ y_out_f32,      // [total_slots, N]
    const uint8_t*  __restrict__ g_lut_e4m3,     // [LUT_SZ]
    int N, int K,
    const uint8_t*  __restrict__ expert_rate_cb, // nullptr if uniform; else [E] ((cb<<4)|rate_x2)
    const uint64_t* __restrict__ expert_word_off,// nullptr if uniform; else [E]
    const uint8_t*  __restrict__ g_lut_e4m3_1 = nullptr,
    const uint8_t*  __restrict__ g_lut_e4m3_2 = nullptr
) {
    constexpr uint32_t EFF_MASK = (RATE_X2 == 0u) ? ((CB_ID == 0u) ? 7u : CB_ID) : (1u << CB_ID);
    constexpr uint32_t LUT_CAP  = (EFF_MASK & 4u) ? 1024u : ((EFF_MASK & 2u) ? 512u : 128u);

    const uint32_t t_idx = blockIdx.y;
    if (t_idx >= max_tiles) return;
    const uint4 tile = d_tiles[t_idx];
    const uint32_t e = tile.x;
    const int m0 = static_cast<int>(tile.y);
    const int mlen = static_cast<int>(tile.z);
    if (mlen <= 0) return;

    uint32_t active_cb = CB_ID;
    uint32_t active_r  = RATE_X2;
    if constexpr (RATE_X2 == 0u) {
        if (!expert_rate_cb) return;
        const uint8_t tag = expert_rate_cb[e];
        active_cb = static_cast<uint32_t>(tag >> 4);
        active_r  = static_cast<uint32_t>(tag & 0xFu);
        if (active_cb > 2u || ((EFF_MASK & (1u << active_cb)) == 0u) || active_r < 2u || active_r > 12u) return;
    } else {
        (void)g_lut_e4m3_1;
        (void)g_lut_e4m3_2;
        constexpr uint8_t MY_TAG = static_cast<uint8_t>((CB_ID << 4) | RATE_X2);
        if (expert_rate_cb && expert_rate_cb[e] != MY_TAG) return;
    }

    const int n_blk = blockIdx.x;
    const int n_rt = N >> 5;
    const int rt0 = n_blk * 4;
    if (rt0 >= n_rt) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const bool rt_valid = (rt0 + warp) < n_rt;

    __shared__ uint32_t s_lut[LUT_CAP];
    __shared__ alignas(128) uint8_t s_X[NSA][64][48];
    __shared__ alignas(128) uint8_t s_W[4][32][48];
    __shared__ float s_xsc[64];

    if constexpr (RATE_X2 == 0u) {
        const uint32_t lut_sz = (EFF_MASK == 1u) ? 128u
            : ((EFF_MASK == 2u) ? 512u
            : ((EFF_MASK == 4u) ? 1024u
            : ((active_cb == 0u) ? 128u : ((active_cb == 1u) ? 512u : 1024u))));
        const uint8_t* lut_src = (EFF_MASK == 1u) ? g_lut_e4m3
            : ((EFF_MASK == 2u) ? g_lut_e4m3_1
            : ((EFF_MASK == 4u) ? g_lut_e4m3_2
            : ((active_cb == 0u) ? g_lut_e4m3 : ((active_cb == 1u) ? g_lut_e4m3_1 : g_lut_e4m3_2))));
        for (uint32_t i = static_cast<uint32_t>(tid); i < lut_sz; i += 128u) {
            s_lut[i] = static_cast<uint32_t>(lut_src[i]);
        }
    } else {
        for (uint32_t i = static_cast<uint32_t>(tid); i < LUT_CAP; i += 128u) {
            s_lut[i] = static_cast<uint32_t>(g_lut_e4m3[i]);
        }
    }
    if (tid < 64) s_xsc[tid] = (tid < mlen) ? x_scale[m0 + tid] : 0.0f;

    const uint32_t shift = (EFF_MASK == 1u) ? 25u
        : ((EFF_MASK == 2u) ? 23u
        : ((EFF_MASK == 4u) ? 22u
        : ((active_cb == 0u) ? 25u : ((active_cb == 1u) ? 23u : 22u))));

    const size_t n_grp     = static_cast<size_t>(K >> 6);
    const size_t stride_rt = n_grp * (32ull * static_cast<size_t>(RATE_X2 ? RATE_X2 : active_r));
    const size_t exp_base  = expert_word_off
        ? static_cast<size_t>(expert_word_off[e])
        : static_cast<size_t>(e) * static_cast<size_t>(n_rt) * stride_rt;
    const uint32_t* w_base = words_all + exp_base + static_cast<size_t>(rt0 + warp) * stride_rt;

    const int row_x = tid >> 1;
    const int col_x16 = (tid & 1) << 4;
    const int x_ok_bytes = (row_x < mlen) ? 16 : 0;

    auto issue_x_stage = [&](int ks, int st) {
        utq_fp8_cp_async16_z(&s_X[st][row_x][col_x16],
                             x_e4m3 + static_cast<size_t>(m0 + (row_x < mlen ? row_x : 0)) * K + ks * 32 + col_x16,
                             x_ok_bytes);
        utq_fp8_cp_commit();
    };

    float acc[2][8][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

    const int n_ks = K >> 5;
    const int active_mi = (mlen + 7) >> 3;
    __syncthreads();
    // NSA=4 ring with P=2 in-flight stages: (ks + 2) % 4 never aliases ks % 4 OR (ks - 1) % 4 -> 1 barrier/iter!
    if (0 < n_ks) issue_x_stage(0, 0);
    if (1 < n_ks) issue_x_stage(1, 1);

    const int ld_a_row0 = static_cast<int>(lane & 15u);
    const int ld_a_col  = static_cast<int>((lane >> 4) * 16u);
    const int ld_b_row  = static_cast<int>(lane & 7u);
    const int ld_b_col  = static_cast<int>(((lane >> 3) & 1u) * 16u);

    auto store_cb = [&](int cbi, const uint32_t (&st)[8]) {
        const uint32_t pack0 = s_lut[(st[0] * utq::MUL_CONST) >> shift]
                             | (s_lut[(st[1] * utq::MUL_CONST) >> shift] << 8)
                             | (s_lut[(st[2] * utq::MUL_CONST) >> shift] << 16)
                             | (s_lut[(st[3] * utq::MUL_CONST) >> shift] << 24);
        const uint32_t pack1 = s_lut[(st[4] * utq::MUL_CONST) >> shift]
                             | (s_lut[(st[5] * utq::MUL_CONST) >> shift] << 8)
                             | (s_lut[(st[6] * utq::MUL_CONST) >> shift] << 16)
                             | (s_lut[(st[7] * utq::MUL_CONST) >> shift] << 24);
        *reinterpret_cast<uint2*>(&s_W[warp][lane][cbi * 8]) = make_uint2(pack0, pack1);
    };

    auto run_mma_stage = [&](int cur) {
        uint32_t af0[4], af1[4];
        utq_fp8_ldmatrix_x4(af0, &s_W[warp][ld_a_row0][ld_a_col]);
        utq_fp8_ldmatrix_x4(af1, &s_W[warp][16 + ld_a_row0][ld_a_col]);

        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < active_mi) {
                uint32_t b0_r, b1_r;
                utq_fp8_ldmatrix_x2(b0_r, b1_r, &s_X[cur][mi * 8 + ld_b_row][ld_b_col]);
                utq_fp8_mma16832(acc[0][mi], af0, b0_r, b1_r);
                utq_fp8_mma16832(acc[1][mi], af1, b0_r, b1_r);
            }
        }
    };

    if constexpr (RATE_X2 != 0u) {
        // Preload ks=0 trellis half directly into registers via coalesced __ldg
        utq::UtqLmHalf<RATE_X2> hd_cur = (rt_valid && n_ks > 0)
            ? utq::UtqLmHalf<RATE_X2>::load(w_base, 0, lane)
            : utq::UtqLmHalf<RATE_X2>::zero();

        for (int ks = 0; ks < n_ks; ++ks) {
            if (ks + 2 < n_ks) issue_x_stage(ks + 2, (ks + 2) & 3);
            else utq_fp8_cp_commit();
            utq_fp8_cp_wait<2>();
            __syncthreads();

            const int cur = ks & 3;
            const uint32_t half = static_cast<uint32_t>(ks) & 1u;

            // Prefetch next ks trellis half while unpacking current + running MMA
            utq::UtqLmHalf<RATE_X2> hd_next = (rt_valid && (ks + 1) < n_ks)
                ? utq::UtqLmHalf<RATE_X2>::load(w_base, ks + 1, lane)
                : utq::UtqLmHalf<RATE_X2>::zero();

            uint32_t st[8];
            hd_cur.template unpack<0u>(half, lane, st); store_cb(0, st);
            hd_cur.template unpack<1u>(half, lane, st); store_cb(1, st);
            hd_cur.template unpack<2u>(half, lane, st); store_cb(2, st);
            hd_cur.template unpack<3u>(half, lane, st); store_cb(3, st);
            __syncwarp();

            run_mma_stage(cur);
            hd_cur = hd_next;
        }
    } else {
        for (int ks = 0; ks < n_ks; ++ks) {
            if (ks + 2 < n_ks) issue_x_stage(ks + 2, (ks + 2) & 3);
            else utq_fp8_cp_commit();
            utq_fp8_cp_wait<2>();
            __syncthreads();

            const int cur = ks & 3;
            const uint32_t half = static_cast<uint32_t>(ks) & 1u;
            auto decode_fp8_ks = [&](auto rate_tag) {
                constexpr uint32_t P_R = decltype(rate_tag)::value;
                const auto hd = rt_valid
                    ? utq::UtqLmHalf<P_R>::load(w_base, ks, lane)
                    : utq::UtqLmHalf<P_R>::zero();
                uint32_t st[8];
                hd.template unpack<0u>(half, lane, st); store_cb(0, st);
                hd.template unpack<1u>(half, lane, st); store_cb(1, st);
                hd.template unpack<2u>(half, lane, st); store_cb(2, st);
                hd.template unpack<3u>(half, lane, st); store_cb(3, st);
            };
            utq::utq_route_rate<EFF_MASK>(active_r, decode_fp8_ks);
            __syncwarp();

            run_mma_stage(cur);
        }
    }

    if (!rt_valid) return;
    const int r0 = static_cast<int>(lane >> 2);
    const int c0 = static_cast<int>((lane & 3u) * 2u);
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n_row0 = (rt0 + warp) * 32 + ni * 16 + r0;
        int n_row1 = n_row0 + 8;
        float sr0 = s_row_all[static_cast<size_t>(e) * N + n_row0];
        float sr1 = s_row_all[static_cast<size_t>(e) * N + n_row1];
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int m_c0 = mi * 8 + c0;
            int m_c1 = m_c0 + 1;
            if (m_c0 < mlen) {
                float sc0 = s_xsc[m_c0];
                y_out_f32[static_cast<size_t>(m0 + m_c0) * N + n_row0] = acc[ni][mi][0] * sr0 * sc0;
                y_out_f32[static_cast<size_t>(m0 + m_c0) * N + n_row1] = acc[ni][mi][2] * sr1 * sc0;
            }
            if (m_c1 < mlen) {
                float sc1 = s_xsc[m_c1];
                y_out_f32[static_cast<size_t>(m0 + m_c1) * N + n_row0] = acc[ni][mi][1] * sr0 * sc1;
                y_out_f32[static_cast<size_t>(m0 + m_c1) * N + n_row1] = acc[ni][mi][3] * sr1 * sc1;
            }
        }
    }
}

// Fused single-pass zero-intermediate-DRAM: BF16 [M_src, x_ld] -> (optional gather) -> s_u -> H128 -> per-row E4M3 + scale
// Dynamic SMEM: K * sizeof(__nv_bfloat16) (10 KB for K=5120, 16 KB for K=8192, 30 KB for K=15360)
static __global__ void __launch_bounds__(256) utq_prep_e4m3_from_bf16_su_kernel(
    const uint16_t* __restrict__ X_bf16,
    uint32_t                     x_ld,
    const uint32_t* __restrict__ su_all,
    const uint32_t* __restrict__ expert_ids,
    uint8_t*        __restrict__ X_e4m3,
    float*          __restrict__ X_sc,
    int K, int M_tot, int su_shared,
    const uint32_t* __restrict__ src_tok = nullptr,
    uint32_t E = 0u
) {
    extern __shared__ __nv_bfloat16 s_rot[];
    const int row = blockIdx.x;
    if (row >= M_tot) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = K >> 7;

    uint32_t e = (expert_ids && !su_shared) ? expert_ids[row] : 0u;
    if (E > 0u && e >= E) e = 0u;
    const uint32_t* su_e = su_all + static_cast<size_t>(e) * (K >> 5);
    const uint32_t in_row = src_tok ? src_tok[row] : static_cast<uint32_t>(row);
    const uint16_t* x_row = X_bf16 + static_cast<size_t>(in_row) * x_ld;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(x_row) & 7u) == 0u);

    float amax = 0.0f;
    __nv_bfloat162* s_rot2 = reinterpret_cast<__nv_bfloat162*>(s_rot);
    for (int blk = warp; blk < n_blk; blk += 8) {
        const size_t col0 = static_cast<size_t>(blk) * 128u + static_cast<size_t>(lane) * 4u;
        float4 v;
        if (aligned8) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_row + col0));
            v.x = __uint_as_float(raw.x << 16);
            v.y = __uint_as_float(raw.x & 0xFFFF0000u);
            v.z = __uint_as_float(raw.y << 16);
            v.w = __uint_as_float(raw.y & 0xFFFF0000u);
        } else {
            v.x = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 0u)) << 16);
            v.y = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 1u)) << 16);
            v.z = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 2u)) << 16);
            v.w = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 3u)) << 16);
        }
        utq::utq_apply_su4(v, su_e, blk, lane);
        utq::utq_fwht128_warp(v, lane);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const size_t o2 = col0 >> 1;
        s_rot2[o2 + 0u] = __floats2bfloat162_rn(v.x, v.y);
        s_rot2[o2 + 1u] = __floats2bfloat162_rn(v.z, v.w);
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (tid < 8) {
        float v = s_max[tid];
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFu, v, mask));
        if (tid == 0) {
            float sc = (v > 1e-12f) ? (v / 448.0f) : 1.0f;
            s_max[0] = sc;
            X_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = (s_max[0] > 0.0f) ? (1.0f / s_max[0]) : 0.0f;
    uint8_t* xo = X_e4m3 + static_cast<size_t>(row) * K;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        uint2 raw = *reinterpret_cast<const uint2*>(s_rot + c);
        float v0 = __bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu)) * inv_sc;
        float v1 = __bfloat162float(__ushort_as_bfloat16(raw.x >> 16)) * inv_sc;
        float v2 = __bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu)) * inv_sc;
        float v3 = __bfloat162float(__ushort_as_bfloat16(raw.y >> 16)) * inv_sc;
        uint32_t p = (uint32_t)__nv_fp8_e4m3(v0).__x
                   | ((uint32_t)__nv_fp8_e4m3(v1).__x << 8)
                   | ((uint32_t)__nv_fp8_e4m3(v2).__x << 16)
                   | ((uint32_t)__nv_fp8_e4m3(v3).__x << 24);
        *reinterpret_cast<uint32_t*>(xo + c) = p;
    }
}

// Fused single-pass zero-intermediate-DRAM: F32 [M_tot, K] -> s_u -> H128 -> per-row E4M3 + scale
static __global__ void __launch_bounds__(256) utq_prep_e4m3_from_f32_su_kernel(
    const float4*   __restrict__ X_f32,
    const uint32_t* __restrict__ su_all,
    const uint32_t* __restrict__ expert_ids,
    uint8_t*        __restrict__ X_e4m3,
    float*          __restrict__ X_sc,
    int K, int M_tot, int su_shared,
    uint32_t E = 0u
) {
    extern __shared__ __nv_bfloat16 s_rot[];
    const int row = blockIdx.x;
    if (row >= M_tot) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = K >> 7;

    uint32_t e = (expert_ids && !su_shared) ? expert_ids[row] : 0u;
    if (E > 0u && e >= E) e = 0u;
    const uint32_t* su_e = su_all + static_cast<size_t>(e) * (K >> 5);
    const float4* x_row4 = X_f32 + static_cast<size_t>(row) * (K >> 2);

    float amax = 0.0f;
    __nv_bfloat162* s_rot2 = reinterpret_cast<__nv_bfloat162*>(s_rot);
    for (int blk = warp; blk < n_blk; blk += 8) {
        const size_t col0 = static_cast<size_t>(blk) * 128u + static_cast<size_t>(lane) * 4u;
        float4 v = __ldg(x_row4 + (col0 >> 2));
        utq::utq_apply_su4(v, su_e, blk, lane);
        utq::utq_fwht128_warp(v, lane);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const size_t o2 = col0 >> 1;
        s_rot2[o2 + 0u] = __floats2bfloat162_rn(v.x, v.y);
        s_rot2[o2 + 1u] = __floats2bfloat162_rn(v.z, v.w);
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (tid < 8) {
        float v = s_max[tid];
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFu, v, mask));
        if (tid == 0) {
            float sc = (v > 1e-12f) ? (v / 448.0f) : 1.0f;
            s_max[0] = sc;
            X_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = (s_max[0] > 0.0f) ? (1.0f / s_max[0]) : 0.0f;
    uint8_t* xo = X_e4m3 + static_cast<size_t>(row) * K;
    for (int c = tid * 4; c < K; c += 256 * 4) {
        uint2 raw = *reinterpret_cast<const uint2*>(s_rot + c);
        float v0 = __bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu)) * inv_sc;
        float v1 = __bfloat162float(__ushort_as_bfloat16(raw.x >> 16)) * inv_sc;
        float v2 = __bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu)) * inv_sc;
        float v3 = __bfloat162float(__ushort_as_bfloat16(raw.y >> 16)) * inv_sc;
        uint32_t p = (uint32_t)__nv_fp8_e4m3(v0).__x
                   | ((uint32_t)__nv_fp8_e4m3(v1).__x << 8)
                   | ((uint32_t)__nv_fp8_e4m3(v2).__x << 16)
                   | ((uint32_t)__nv_fp8_e4m3(v3).__x << 24);
        *reinterpret_cast<uint32_t*>(xo + c) = p;
    }
}

// Strided BF16 -> s_u -> H128 -> contiguous BF16 [M, K] (supports x_ld >= K for strided views)
static __global__ void __launch_bounds__(128) utq_prep_bf16_strided_su_kernel(
    const uint16_t* __restrict__ X_bf16,
    uint32_t                     x_ld,
    const uint32_t* __restrict__ su_bits,
    __nv_bfloat16*  __restrict__ X_rot_bf16,
    int K, int M_tot
) {
    const int blk  = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 4 + warp;
    if (row >= M_tot) return;
    const uint16_t* x_row = X_bf16 + static_cast<size_t>(row) * x_ld;
    const size_t col0 = static_cast<size_t>(blk) * 128u + static_cast<size_t>(lane) * 4u;
    float4 v;
    if ((reinterpret_cast<uintptr_t>(x_row) & 7u) == 0u) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_row + col0));
        v.x = __uint_as_float(raw.x << 16);
        v.y = __uint_as_float(raw.x & 0xFFFF0000u);
        v.z = __uint_as_float(raw.y << 16);
        v.w = __uint_as_float(raw.y & 0xFFFF0000u);
    } else {
        v.x = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 0u)) << 16);
        v.y = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 1u)) << 16);
        v.z = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 2u)) << 16);
        v.w = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 3u)) << 16);
    }
    utq::utq_apply_su4(v, su_bits, blk, lane);
    utq::utq_fwht128_warp(v, lane);
    const size_t idx4 = (static_cast<size_t>(row) * K + col0) >> 2;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(X_rot_bf16) + idx4 * 2u;
    out2[0] = __floats2bfloat162_rn(v.x, v.y);
    out2[1] = __floats2bfloat162_rn(v.z, v.w);
}

// Fill BM=64 FP8 dense tiles: {e=0, m0=t*64, mlen=min(64, n_tokens - m0), 0}
static __global__ void __launch_bounds__(256) utq_fill_dense_fp8_tiles_kernel(
    uint4* __restrict__ tiles, uint32_t n_tokens, uint32_t n_tiles
) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tiles) return;
    const uint32_t m0  = t * 64u;
    const uint32_t cnt = (n_tokens - m0 < 64u) ? (n_tokens - m0) : 64u;
    tiles[t] = make_uint4(0u, m0, cnt, 0u);
}

// Coalesced epilogue: scatter [M, N_src] F32 -> d_y[r * y_ld + y_col + c] as F32 or BF16 (c < orig_n)
static __global__ void __launch_bounds__(256) utq_store_dense_out_kernel(
    const float* __restrict__ src_f32,
    uint32_t                  src_n,
    void*        __restrict__ dst,
    uint32_t                  y_ld,
    uint32_t                  y_col,
    uint32_t                  y_is_f32,
    uint32_t                  m,
    uint32_t                  orig_n
) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (r >= m || c >= orig_n) return;
    const float v = src_f32[static_cast<size_t>(r) * src_n + c];
    const size_t dst_idx = static_cast<size_t>(r) * y_ld + y_col + c;
    if (y_is_f32) {
        static_cast<float*>(dst)[dst_idx] = v;
    } else {
        static_cast<__nv_bfloat16*>(dst)[dst_idx] = __float2bfloat16_rn(v);
    }
}
