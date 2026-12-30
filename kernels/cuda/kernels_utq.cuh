// SPDX-License-Identifier: Apache-2.0
//
// Provenance (Apache-2.0 §4(b)): TILE_32x8 block geometry and 4-elem/lane
// warp FWHT-128 butterfly are adapted from TensorFold
// (https://github.com/ashhart/TensorFold, Apache-2.0), rewritten cleanly for
// frozen utq.v1 (LSB-first circular ring, 0x6B859E4Du hash, analytical signed
// int8 codebooks, deterministic 2-pass Split-K BF16 decode, and sm_86/sm_89/
// sm_120/sm_121 bank-conflict-free Tensor Core prefill). See utq/NOTICE.
//
// utq.v1 — Production NVIDIA CUDA (sm_80/86/89/90/120) Kernels
// Unified MoE + Dense Linear, exact same on-disk 16 KB-aligned safetensors bytes as Metal 4!
//   - Codebooks: cb=0 (gauss128_i8, 128B/256B), cb=1 (gauss512_i8, 512B/1KB), cb=2 (gauss1024_i8, 1KB/2KB)
//   - Rates: rate_x2 = 2..16 (1.0..8.0 bpw), pure 32-bit warp-shuffle + SHF.R LSB-ring unpack
//   - Phase-keyed (keyed strictly on explicit `is_prefill`, NOT row count!):
//       * Decode / Spec-Verify: deterministic 4-warp pipelined Split-K GEMV (`W = m_i8 * 2^-7`, `X_rot` in BF16!)
//       * Prefill (BF16 TC): zero-drift `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (exact BF16 LUT!)
//       * Prefill (INT8 TC): decode-once `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`g=128` i8 act)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#if defined(__has_include)
#  if __has_include("utq_v1.h")
#    include "utq_v1.h"
#  else
#    include "../../include/utq_v1.h"
#  endif
#else
#  include "utq_v1.h"
#endif

namespace utq {

static constexpr int UTQ_DECODE_THREADS = 128; // 4 warps cooperating along K per 32-row tile

struct UtqExpertTile {
    uint32_t expert;  // expert id (0 for dense)
    uint32_t m_start; // starting row in X_rot_bf16 / Q_i8 / S_blk128 / Y_f32
    uint32_t m_cnt;   // valid rows in tile (1..32)
    uint32_t pad;
};

static constexpr float UTQ_I8_SC_INV = 1.0f / (127.0f * 128.0f); // folds 2^-7 into x_scale!

// ============================================================================
// ============================================================================
// Universal 8-Tile Group Lane-Major Coalesced Layout (0-ULP Bit-Exact utq.v1!)
//   - Exact 1.000x byte count: 8 tiles * (4*R) u32 = R coalesced 128B planes [R][32].
//   - Zero wire break: transcoded in-place on GPU at load time by utq_transcode_v1_to_lm_kernel.
//   - 4-tile half-group loader (`UtqLmHalf<RATE_X2>`): 1..8 coalesced __ldg registers.
// ============================================================================
template <uint32_t SH>
__device__ __forceinline__ uint32_t utq_ext16(uint32_t lo32, uint64_t hi32) {
    if constexpr (SH + 16u <= 32u) {
        (void)hi32;
        return (lo32 >> SH) & 0xFFFFu;
    } else if constexpr (SH >= 32u) {
        (void)lo32;
        return (hi32 >> (SH - 32u)) & 0xFFFFu;
    } else {
        return __funnelshift_r(lo32, hi32, SH) & 0xFFFFu;
    }
}
template <uint32_t RATE_X2>
__global__ void __launch_bounds__(128) utq_transcode_v1_to_lm_kernel(
    uint32_t* __restrict__ words_all,
    uint64_t n_groups_tot
) {
    constexpr uint32_t nwords     = 4u * RATE_X2;
    constexpr uint32_t B          = 4u * RATE_X2;
    constexpr uint64_t BMASK      = ~0ull >> (64u - B);
    constexpr uint32_t GRP_STRIDE = 32u * RATE_X2;

    const uint32_t warp_in_blk = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t lane        = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint64_t grid_warps  = static_cast<uint64_t>(gridDim.x) * 4ull;
    const uint32_t bit0        = lane * B;
    const uint32_t w0          = bit0 >> 5;
    const uint32_t sh          = bit0 & 31u;

    for (uint64_t grp = static_cast<uint64_t>(blockIdx.x) * 4ull + warp_in_blk;
         grp < n_groups_tot;
         grp += grid_warps) {
        uint32_t* g_ptr = words_all + grp * static_cast<uint64_t>(GRP_STRIDE);

        uint64_t own[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t* tw = g_ptr + t * nwords;
            const uint32_t v0 = tw[w0];
            const uint32_t v1 = (w0 + 1u < nwords) ? tw[w0 + 1u] : 0u;
            const uint32_t v2 = (w0 + 2u < nwords) ? tw[w0 + 2u] : 0u;
            uint64_t bits = (static_cast<uint64_t>(v0) | (static_cast<uint64_t>(v1) << 32u)) >> sh;
            if (sh > 0u && sh + B > 64u) {
                bits |= static_cast<uint64_t>(v2) << (64u - sh);
            }
            own[t] = bits & BMASK;
        }

        uint32_t out_w[RATE_X2];
        if constexpr (RATE_X2 <= 8u) {
            #pragma unroll
            for (uint32_t p = 0u; p < RATE_X2; ++p) out_w[p] = 0u;
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t bp = t * B;
                const uint32_t wi = bp >> 5;
                const uint32_t bs = bp & 31u;
                const uint32_t v  = static_cast<uint32_t>(own[t]);
                out_w[wi] |= (v << bs);
                if (bs + B > 32u) out_w[wi + 1u] |= (v >> (32u - bs));
            }
        } else {
            constexpr uint32_t S     = 4u * (RATE_X2 - 8u);
            constexpr uint32_t SMASK = ~0u >> (32u - S);
            #pragma unroll
            for (uint32_t p = 8u; p < RATE_X2; ++p) out_w[p] = 0u;
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                out_w[t] = static_cast<uint32_t>(own[t] >> S);
                const uint32_t pre = static_cast<uint32_t>(own[t]) & SMASK;
                const uint32_t bp  = t * S;
                const uint32_t wi  = 8u + (bp >> 5);
                const uint32_t bs  = bp & 31u;
                out_w[wi] |= (pre << bs);
                if (bs + S > 32u) out_w[wi + 1u] |= (pre >> (32u - bs));
            }
        }

        __syncwarp();
        #pragma unroll
        for (uint32_t p = 0u; p < RATE_X2; ++p) {
            g_ptr[p * 32u + lane] = out_w[p];
        }
    }
}

template <uint32_t RATE_X2>
struct UtqLmHalf {
    static constexpr uint32_t B          = 4u * RATE_X2;
    static constexpr uint32_t k_even     = RATE_X2 >> 1;
    static constexpr uint32_t k_odd      = (RATE_X2 + 1u) >> 1;
    static constexpr uint32_t P          = 16u - k_even;
    static constexpr uint32_t GRP_STRIDE = 32u * RATE_X2;
    static constexpr bool     HIGH       = (RATE_X2 >= 9u);
    static constexpr uint32_t W_HALF     = (RATE_X2 + 1u) >> 1;
    static constexpr uint32_t W1_START   = RATE_X2 >> 1;
    static constexpr uint32_t S          = HIGH ? (4u * (RATE_X2 - 8u)) : 4u;
    static constexpr uint32_t S_WORDS    = HIGH ? (RATE_X2 - 8u) : 1u;
    static constexpr uint32_t PRE_HALF   = (S_WORDS + 1u) >> 1;
    static constexpr uint32_t PRE1_START = S_WORDS >> 1;
    static constexpr uint32_t N_REGS     = HIGH ? (4u + PRE_HALF) : W_HALF;

    uint32_t v[N_REGS];

    __device__ __forceinline__ static UtqLmHalf<RATE_X2> zero() {
        UtqLmHalf<RATE_X2> z;
        #pragma unroll
        for (uint32_t i = 0u; i < N_REGS; ++i) z.v[i] = 0u;
        return z;
    }

    __device__ __forceinline__ static UtqLmHalf<RATE_X2> load(
        const uint32_t* __restrict__ w_base, int h_idx, uint32_t lane
    ) {
        UtqLmHalf<RATE_X2> out;
        const uint32_t grp  = static_cast<uint32_t>(h_idx) >> 1;
        const uint32_t half = static_cast<uint32_t>(h_idx) & 1u;
        const uint32_t* gp  = w_base + static_cast<size_t>(grp) * GRP_STRIDE + lane;
        if constexpr (!HIGH) {
            const uint32_t p0 = half ? W1_START : 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < W_HALF; ++p) {
                out.v[p] = __ldg(gp + (p0 + p) * 32u);
            }
        } else {
            const uint32_t s0 = half ? 4u : 0u;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                out.v[t] = __ldg(gp + (s0 + t) * 32u);
            }
            const uint32_t p0 = 8u + (half ? PRE1_START : 0u);
            #pragma unroll
            for (uint32_t p = 0u; p < PRE_HALF; ++p) {
                out.v[4u + p] = __ldg(gp + (p0 + p) * 32u);
            }
        }
        return out;
    }

    template <uint32_t BITS, uint32_t T_ABS, uint32_t BASE_W>
    __device__ __forceinline__ static uint32_t extract_rel(const uint32_t* arr) {
        constexpr uint32_t bp   = T_ABS * BITS;
        constexpr uint32_t wi   = (bp >> 5) - BASE_W;
        constexpr uint32_t sh   = bp & 31u;
        constexpr uint32_t mask = (BITS == 32u) ? 0xFFFFFFFFu : ((1u << BITS) - 1u);
        if constexpr (sh == 0u) {
            return arr[wi] & mask;
        } else if constexpr (sh + BITS <= 32u) {
            return (arr[wi] >> sh) & mask;
        } else {
            return __funnelshift_r(arr[wi], arr[wi + 1u], sh) & mask;
        }
    }

    template <uint32_t LT>
    __device__ __forceinline__ void unpack_lo_hi(uint32_t half, uint32_t lane, uint32_t& lo32, uint64_t& hi32) const {
        const int src_m1 = static_cast<int>((lane + 31u) & 31u);
        if constexpr (!HIGH) {
            uint32_t own;
            if constexpr ((RATE_X2 & 1u) == 0u) {
                (void)half;
                own = extract_rel<B, LT, 0u>(v);
            } else {
                own = (half == 0u) ? extract_rel<B, LT, 0u>(v) : extract_rel<B, 4u + LT, W1_START>(v);
            }
            uint32_t prev;
            if constexpr (RATE_X2 == 2u) {
                const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, own, src_m1);
                const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, own, static_cast<int>((lane + 30u) & 31u));
                prev = (p2 >> 1u) | (p1 << 7u);
            } else if constexpr (RATE_X2 == 3u) {
                const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, own, src_m1);
                const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, own, static_cast<int>((lane + 30u) & 31u));
                prev = (p2 >> 9u) | (p1 << 3u);
            } else {
                const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, own, src_m1);
                prev = p1 >> (B - P);
            }
            lo32 = prev | (own << P);
            if constexpr (P + B > 32u) {
                hi32 = own >> (32u - P);
            } else {
                hi32 = 0u;
            }
        } else {
            constexpr uint32_t PS = P + S;
            const uint32_t hi   = v[LT];
            const uint32_t prev = __shfl_sync(0xFFFFFFFFu, hi, src_m1) >> (32u - P);
            uint32_t pre;
            if constexpr ((RATE_X2 & 1u) == 0u) {
                (void)half;
                pre = extract_rel<S, LT, 0u>(v + 4u);
            } else {
                pre = (half == 0u) ? extract_rel<S, LT, 0u>(v + 4u) : extract_rel<S, 4u + LT, PRE1_START>(v + 4u);
            }
            lo32 = prev | (pre << P) | uint32_t(uint64_t(hi) << PS);
            hi32 = (uint64_t(pre) | (uint64_t(hi) << S)) >> (32u - P);
        }
    }

    template <uint32_t LT>
    __device__ __forceinline__ void unpack(uint32_t half, uint32_t lane, uint32_t (&s)[8]) const {
        // At four bits a lane owns the entire current word. Keep it live: the
        // last five fields do not need a second alignment of the 64-bit window.
        if constexpr (RATE_X2 == 8u) {
            const uint32_t own = v[LT];
            const uint32_t prev = __shfl_sync(0xffffffffu, own, (lane + 31u) & 31u);
            const uint32_t lo = __funnelshift_r(prev, own, 20u);
            s[0] = lo & 0xffffu;
            s[3] = own & 0xffffu;
            // The top two bytes of s[3] are known zero, so PRMT also zero extends.
            s[1] = __byte_perm(prev, s[3], 0x6643);
            s[2] = __byte_perm(lo, 0u, 0x4421);
            s[4] = (own >> 4) & 0xffffu;
            s[5] = __byte_perm(own, 0u, 0x4421);
            s[6] = (own >> 12) & 0xffffu;
            s[7] = own >> 16;
        } else if constexpr (HIGH && RATE_X2 <= 12u) {
            const uint32_t own = v[LT];
            const uint32_t prev = __shfl_sync(0xffffffffu, own, (lane + 31u) & 31u);
            const uint32_t pre = half == 0u ? extract_rel<S, LT, 0u>(v + 4u)
                                            : extract_rel<S, 4u + LT, PRE1_START>(v + 4u);
            // First window includes P bits from the previous lane. The middle
            // window starts at the first prefix bit. The last is the raw suffix.
            const uint32_t mid = pre | (own << S);
            const uint32_t lo = __funnelshift_r(prev, mid, 32u - P);
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t pos = (j >> 1) * RATE_X2 + (j & 1u) * k_odd;
                const uint32_t word = pos >= P + S ? own : (pos >= P ? mid : lo);
                const uint32_t shift = pos >= P + S ? pos - P - S : (pos >= P ? pos - P : pos);
                s[j] = shift == 8u ? __byte_perm(word, 0u, 0x4421) : (word >> shift) & 0xffffu;
            }
        } else {
            uint32_t lo32; uint64_t hi32;
            unpack_lo_hi<LT>(half, lane, lo32, hi32);
            s[0] = utq_ext16<0u>(lo32, hi32);
            s[1] = utq_ext16<k_odd>(lo32, hi32);
            s[2] = utq_ext16<RATE_X2>(lo32, hi32);
            s[3] = utq_ext16<RATE_X2 + k_odd>(lo32, hi32);
            s[4] = utq_ext16<2u * RATE_X2>(lo32, hi32);
            s[5] = utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32);
            s[6] = utq_ext16<3u * RATE_X2>(lo32, hi32);
            s[7] = utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32);
        }
    }
};

// Zero-carryover per-tile coalesced lane-major loader (used in register-tight B_TOK=2 / B_MMA=32 loops).
template <uint32_t RATE_X2>
__device__ __forceinline__ void utq_lm_tile_lo_hi(
    const uint32_t* __restrict__ w_base, int cb_idx, uint32_t lane,
    uint32_t& lo32, uint64_t& hi32
) {
    constexpr uint32_t B          = 4u * RATE_X2;
    constexpr uint32_t k_even     = RATE_X2 >> 1;
    constexpr uint32_t P          = 16u - k_even;
    constexpr uint32_t GRP_STRIDE = 32u * RATE_X2;
    const uint32_t grp = static_cast<uint32_t>(cb_idx) >> 3;
    const uint32_t t   = static_cast<uint32_t>(cb_idx) & 7u;
    const uint32_t* gp = w_base + static_cast<size_t>(grp) * GRP_STRIDE + lane;
    const int src_m1   = static_cast<int>((lane + 31u) & 31u);

    if constexpr (RATE_X2 <= 8u) {
        constexpr uint32_t BMASK = (B == 32u) ? 0xFFFFFFFFu : ((1u << B) - 1u);
        const uint32_t bp  = t * B;
        const uint32_t wi  = bp >> 5;
        const uint32_t sh  = bp & 31u;
        const uint32_t w0  = __ldg(gp + wi * 32u);
        uint32_t own;
        if (sh == 0u) {
            own = w0 & BMASK;
        } else if (sh + B <= 32u) {
            own = (w0 >> sh) & BMASK;
        } else {
            const uint32_t w1 = __ldg(gp + (wi + 1u) * 32u);
            own = __funnelshift_r(w0, w1, sh) & BMASK;
        }
        uint32_t prev;
        if constexpr (RATE_X2 == 2u) {
            const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, own, src_m1);
            const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, own, static_cast<int>((lane + 30u) & 31u));
            prev = (p2 >> 1u) | (p1 << 7u);
        } else if constexpr (RATE_X2 == 3u) {
            const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, own, src_m1);
            const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, own, static_cast<int>((lane + 30u) & 31u));
            prev = (p2 >> 9u) | (p1 << 3u);
        } else {
            const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, own, src_m1);
            prev = p1 >> (B - P);
        }
        lo32 = prev | (own << P);
        if constexpr (P + B > 32u) {
            hi32 = own >> (32u - P);
        } else {
            hi32 = 0u;
        }
    } else {
        constexpr uint32_t S     = 4u * (RATE_X2 - 8u);
        constexpr uint32_t SMASK = ~0u >> (32u - S);
        constexpr uint32_t PS    = P + S;
        const uint32_t hi   = __ldg(gp + t * 32u);
        const uint32_t prev = __shfl_sync(0xFFFFFFFFu, hi, src_m1) >> (32u - P);
        const uint32_t bp   = t * S;
        const uint32_t wi   = 8u + (bp >> 5);
        const uint32_t sh   = bp & 31u;
        const uint32_t w0   = __ldg(gp + wi * 32u);
        uint32_t pre;
        if (sh == 0u) {
            pre = w0 & SMASK;
        } else if (sh + S <= 32u) {
            pre = (w0 >> sh) & SMASK;
        } else {
            const uint32_t w1 = __ldg(gp + (wi + 1u) * 32u);
            pre = __funnelshift_r(w0, w1, sh) & SMASK;
        }
        lo32 = prev | (pre << P) | uint32_t(uint64_t(hi) << PS);
        hi32 = (uint64_t(pre) | (uint64_t(hi) << S)) >> (32u - P);
    }
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void utq_lm_tile_unpack(
    const uint32_t* __restrict__ w_base, int cb_idx, uint32_t lane, uint32_t (&s)[8]
) {
    constexpr uint32_t k_odd = (RATE_X2 + 1u) >> 1;
    uint32_t lo32; uint64_t hi32;
    utq_lm_tile_lo_hi<RATE_X2>(w_base, cb_idx, lane, lo32, hi32);
    s[0] = utq_ext16<0u>(lo32, hi32);
    s[1] = utq_ext16<k_odd>(lo32, hi32);
    s[2] = utq_ext16<RATE_X2>(lo32, hi32);
    s[3] = utq_ext16<RATE_X2 + k_odd>(lo32, hi32);
    s[4] = utq_ext16<2u * RATE_X2>(lo32, hi32);
    s[5] = utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32);
    s[6] = utq_ext16<3u * RATE_X2>(lo32, hi32);
    s[7] = utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32);
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void utq_lm_row_lo_hi(
    const uint32_t* __restrict__ gp, uint32_t t, uint32_t local_r, uint32_t& lo32, uint64_t& hi32
) {
    constexpr uint32_t B      = 4u * RATE_X2;
    constexpr uint32_t k_even = RATE_X2 >> 1;
    constexpr uint32_t P      = 16u - k_even;
    const uint32_t r_m1       = (local_r + 31u) & 31u;
    if constexpr (RATE_X2 <= 8u) {
        constexpr uint32_t BMASK = (B == 32u) ? 0xFFFFFFFFu : ((1u << B) - 1u);
        const uint32_t bp = t * B;
        const uint32_t wi = bp >> 5;
        const uint32_t sh = bp & 31u;
        auto read_own = [&](uint32_t row) -> uint32_t {
            const uint32_t a = __ldg(gp + wi * 32u + row);
            const uint32_t b = (sh + B > 32u) ? __ldg(gp + (wi + 1u) * 32u + row) : 0u;
            return __funnelshift_r(a, b, sh) & BMASK;
        };
        const uint32_t own = read_own(local_r);
        uint32_t prev;
        if constexpr (RATE_X2 == 2u) {
            prev = (read_own((local_r + 30u) & 31u) >> 1u) | (read_own(r_m1) << 7u);
        } else if constexpr (RATE_X2 == 3u) {
            prev = (read_own((local_r + 30u) & 31u) >> 9u) | (read_own(r_m1) << 3u);
        } else {
            prev = read_own(r_m1) >> (B - P);
        }
        lo32 = prev | (own << P);
        if constexpr (P + B > 32u) {
            hi32 = own >> (32u - P);
        } else {
            hi32 = 0u;
        }
    } else {
        constexpr uint32_t S     = 4u * (RATE_X2 - 8u);
        constexpr uint32_t PS    = P + S;
        constexpr uint32_t SMASK = ~0u >> (32u - S);
        const uint32_t hi   = __ldg(gp + t * 32u + local_r);
        const uint32_t prev = __ldg(gp + t * 32u + r_m1) >> (32u - P);
        const uint32_t bp   = t * S;
        const uint32_t wi   = 8u + (bp >> 5);
        const uint32_t sh   = bp & 31u;
        const uint32_t a    = __ldg(gp + wi * 32u + local_r);
        const uint32_t b    = (sh + S > 32u) ? __ldg(gp + (wi + 1u) * 32u + local_r) : 0u;
        const uint32_t pre  = __funnelshift_r(a, b, sh) & SMASK;
        lo32 = prev | (pre << P) | uint32_t(uint64_t(hi) << PS);
        hi32 = (uint64_t(pre) | (uint64_t(hi) << S)) >> (32u - P);
    }
}

// ============================================================================
// 1. FUSED 1-BIT s_u + ORTHONORMAL SYLVESTER FWHT-128 ACTIVATION PREP
// ============================================================================
__device__ __forceinline__ void utq_fwht128_warp(float4& v, int lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        const float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        const float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        const bool lo = (lane & d) == 0;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = (a0 + a1) * HAD128_INV;
    v.y = (b0 + b1) * HAD128_INV;
    v.z = (a0 - a1) * HAD128_INV;
    v.w = (b0 - b1) * HAD128_INV;
}

__device__ __forceinline__ void utq_apply_su4(float4& v, const uint32_t* __restrict__ su_e, int blk128, int lane) {
    const uint32_t su_w = su_e[(blk128 << 2) + (lane >> 3)];
    const uint32_t sb   = (su_w >> ((lane & 7) << 2)) & 0xFu;
    if (sb & 1u) v.x = -v.x;
    if (sb & 2u) v.y = -v.y;
    if (sb & 4u) v.z = -v.z;
    if (sb & 8u) v.w = -v.w;
}

// Decode / Verify Prep: FP32 -> (1-bit s_u) -> H128 -> BF16 (zero FP16 overflow!)
static __global__ void __launch_bounds__(128) utq_prep_bf16_su_kernel(
    const float4*   __restrict__ X_f32,
    const uint32_t* __restrict__ su_all,     // [K/32] if su_shared else [E, K/32]
    const uint32_t* __restrict__ expert_ids, // [M_tot] (ignored if nullptr or su_shared)
    __nv_bfloat16*  __restrict__ X_rot_bf16, // [M_tot, K]
    int K, int M_tot, int su_shared, uint32_t E = 0u
) {
    const int blk  = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 4 + warp;
    if (row >= M_tot) return;
    uint32_t e = (expert_ids && !su_shared) ? expert_ids[row] : 0u;
    if (E > 0u && e >= E) e = 0u;
    const uint32_t* su_e = su_all + static_cast<size_t>(e) * (K >> 5);
    const size_t idx4 = (static_cast<size_t>(row) * K + blk * 128) / 4 + lane;
    float4 v = X_f32[idx4];
    utq_apply_su4(v, su_e, blk, lane);
    utq_fwht128_warp(v, lane);
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(X_rot_bf16) + idx4 * 2;
    out2[0] = __floats2bfloat162_rn(v.x, v.y);
    out2[1] = __floats2bfloat162_rn(v.z, v.w);
}

// Zero-copy BF16 -> (1-bit s_u) -> H128 -> BF16 Prep (no intermediate F32 staging!)
// Uses vectorized 8B uint2 loads when 8-byte aligned and safe 2B scalar loads otherwise.
// When `src_tok != nullptr`, fuses indexed MoE token gather directly (`X_bf16[src_tok[row]]`),
// eliminating the intermediate FP32 `d_x_slots` gather pass and 256 MiB DRAM traffic.
static __global__ void __launch_bounds__(128) utq_prep_bf16_from_bf16_su_kernel(
    const uint16_t* __restrict__ X_bf16,     // [M_src, K] BF16 (2B or 8B aligned)
    const uint32_t* __restrict__ su_all,     // [K/32] if su_shared else [E, K/32]
    const uint32_t* __restrict__ expert_ids, // [M_tot] (ignored if nullptr or su_shared)
    __nv_bfloat16*  __restrict__ X_rot_bf16, // [M_tot, K]
    int K, int M_tot, int su_shared,
    const uint32_t* __restrict__ src_tok = nullptr, // optional [M_tot] token gather map
    uint32_t E = 0u, uint32_t slots_per_token = 1u
) {
    const int blk  = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 4 + warp;
    if (row >= M_tot) return;
    uint32_t e = (expert_ids && !su_shared) ? expert_ids[row] : 0u;
    if (E > 0u && e >= E) e = 0u;
    const uint32_t* su_e = su_all + static_cast<size_t>(e) * (K >> 5);
    // Decode slots are in token order. Grouped prefill supplies an explicit gather map.
    const uint32_t in_row = src_tok ? src_tok[row] :
        (slots_per_token > 1u ? static_cast<uint32_t>(row) / slots_per_token : static_cast<uint32_t>(row));
    const uint16_t* x_row = X_bf16 + static_cast<size_t>(in_row) * K;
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
    utq_apply_su4(v, su_e, blk, lane);
    utq_fwht128_warp(v, lane);
    const size_t idx4 = (static_cast<size_t>(row) * K + blk * 128) / 4 + lane;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(X_rot_bf16) + idx4 * 2;
    out2[0] = __floats2bfloat162_rn(v.x, v.y);
    out2[1] = __floats2bfloat162_rn(v.z, v.w);
}

// Device-only dense tile builder (eliminates host vector staging & H2D copy for dense prefill)
static __global__ void __launch_bounds__(256) utq_fill_dense_tiles_kernel(
    UtqExpertTile* __restrict__ tiles, uint32_t n_tokens, uint32_t n_tiles
) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tiles) return;
    const uint32_t m0  = t * 32u;
    const uint32_t cnt = (n_tokens - m0 < 32u) ? (n_tokens - m0) : 32u;
    tiles[t] = UtqExpertTile{0u, m0, cnt, 0u};
}

// Prefill Prep: FP32 -> (1-bit s_u) -> H128 -> symmetric INT8 (g=128) + S_blk128 (with 2^-7 folded!)
static __global__ void __launch_bounds__(128) utq_prep_i8_su_kernel(
    const float4*   __restrict__ X_f32,
    const uint32_t* __restrict__ su_all,
    const uint32_t* __restrict__ expert_ids,
    char4*          __restrict__ Q_i8,
    float*          __restrict__ S_blk128,
    int K, int M_tot, int su_shared
) {
    const int blk  = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * 4 + warp;
    if (row >= M_tot) return;
    const uint32_t e = (expert_ids && !su_shared) ? expert_ids[row] : 0u;
    const uint32_t* su_e = su_all + static_cast<size_t>(e) * (K >> 5);
    const size_t idx4 = (static_cast<size_t>(row) * K + blk * 128) / 4 + lane;
    float4 v = X_f32[idx4];
    utq_apply_su4(v, su_e, blk, lane);
    utq_fwht128_warp(v, lane);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float sc  = (amax > 0.0f) ? (amax * UTQ_I8_SC_INV) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto q8 = [&](float x) -> signed char {
        float r = rintf(x * inv);
        r = fminf(127.0f, fmaxf(-127.0f, r));
        return static_cast<signed char>(static_cast<int>(r));
    };
    Q_i8[idx4] = make_char4(q8(v.x), q8(v.y), q8(v.z), q8(v.w));
    if (lane == 0) S_blk128[static_cast<size_t>(row) * (K >> 7) + blk] = sc;
}

// ============================================================================
// 2. DETERMINISTIC 4-WARP PIPELINED SPLIT-K DECODE GEMV (MoE & Dense, ZERO atomicAdd!)
//    Grid: (N/32, n_groups, split_k), Block: 128 threads (4 warps cooperating along K!)
//    - 4x higher warp occupancy + software-pipelined __ldg ring prefetch + float32 s_lut
//    - Deterministic contiguous-quarter warp split + fixed warp 0..3 reduction order
//    - split_k == 1: writes scaled Y_f32 directly
//    - split_k >  1: writes partial[sk, g, b, row] -> reduced by utq_splitk_reduce_kernel
// ============================================================================
template <typename T>
__device__ __forceinline__ T& utq_decode_shared() {
    __shared__ alignas(16) T storage;
    return storage;
}

// A single CTA owns a routed slot and sees a uniform tag. Dispatch before
// unpacking, so all active buckets use the same specialized arithmetic as solo decode.
// Specializing on CB_MASK (1=cb0, 2=cb1, 4=cb2, 5=cb0+cb2, 0/7=all) keeps mixes
// compact and 0-spill across sm_80..sm_120a. Invalid slots take an active specialization's
// existing zero-fill path.
template <uint32_t CB_MASK = 7u, typename Fn>
__device__ __forceinline__ void utq_route_pair(
    uint32_t expert, uint32_t count, const uint8_t* tags, Fn run, uint8_t uniform_tag = 0u
) {
    constexpr uint32_t EFF_MASK = (CB_MASK == 0u) ? 7u : CB_MASK;
    constexpr uint8_t FALLBACK_TAG = (EFF_MASK & 1u) ? 0x03u : ((EFF_MASK & 2u) ? 0x28u : 0x48u);
    const uint8_t tag = (expert < count) ? (tags ? tags[expert] : uniform_tag) : FALLBACK_TAG;
    switch (tag) {
        case 0x02: if constexpr ((EFF_MASK & 1u) != 0u) { run(std::integral_constant<uint32_t, 0x02>{}); } return;
        case 0x03: if constexpr ((EFF_MASK & 1u) != 0u) { run(std::integral_constant<uint32_t, 0x03>{}); } return;
        case 0x04: if constexpr ((EFF_MASK & 1u) != 0u) { run(std::integral_constant<uint32_t, 0x04>{}); } return;
        case 0x05: if constexpr ((EFF_MASK & 1u) != 0u) { run(std::integral_constant<uint32_t, 0x05>{}); } return;
        case 0x06: if constexpr ((EFF_MASK & 1u) != 0u) { run(std::integral_constant<uint32_t, 0x06>{}); } return;
        case 0x07: if constexpr ((EFF_MASK & 1u) != 0u) { run(std::integral_constant<uint32_t, 0x07>{}); } return;
        case 0x28: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x28>{}); } return;
        case 0x29: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x29>{}); } return;
        case 0x2a: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x2a>{}); } return;
        case 0x2b: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x2b>{}); } return;
        case 0x2c: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x2c>{}); } return;
        case 0x2d: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x2d>{}); } return;
        case 0x2e: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x2e>{}); } return;
        case 0x2f: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x2f>{}); } return;
        case 0x30: if constexpr ((EFF_MASK & 2u) != 0u) { run(std::integral_constant<uint32_t, 0x30>{}); } return;
        case 0x48: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x48>{}); } return;
        case 0x49: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x49>{}); } return;
        case 0x4a: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x4a>{}); } return;
        case 0x4b: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x4b>{}); } return;
        case 0x4c: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x4c>{}); } return;
        case 0x4d: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x4d>{}); } return;
        case 0x4e: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x4e>{}); } return;
        case 0x4f: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x4f>{}); } return;
        case 0x50: if constexpr ((EFF_MASK & 4u) != 0u) { run(std::integral_constant<uint32_t, 0x50>{}); } return;
        default: return;
    }
}

// Pick the active table, size or shift once per CTA. The mask is known at
// compile time, so a cb0+cb2 projection has no cb1 selection or lookup.
template <uint32_t MASK, typename T>
__device__ __forceinline__ T utq_select_lut(uint32_t cb, T cb0, T cb1, T cb2) {
    if constexpr (MASK == 1u) return cb0;
    if constexpr (MASK == 2u) return cb1;
    if constexpr (MASK == 4u) return cb2;
    if constexpr (MASK == 5u) return cb == 0u ? cb0 : cb2;
    return cb == 0u ? cb0 : (cb == 1u ? cb1 : cb2);
}

// CTA-uniform rate-only router for prefill/dequant kernels where codebook shift/LUT is
// resolved once outside the K-loop (6 cases for cb0, 9 for cb1/cb2, 15 for all codebooks).
template <uint32_t CB_MASK = 7u, typename Fn>
__device__ __forceinline__ void utq_route_rate(uint32_t rate_x2, Fn run) {
    constexpr uint32_t EFF_MASK = (CB_MASK == 0u) ? 7u : CB_MASK;
    constexpr bool HAS_LOW  = ((EFF_MASK & 1u) != 0u);
    constexpr bool HAS_HIGH = ((EFF_MASK & 6u) != 0u);
    switch (rate_x2) {
        case  2u: if constexpr (HAS_LOW)  { run(std::integral_constant<uint32_t,  2u>{}); } return;
        case  3u: if constexpr (HAS_LOW)  { run(std::integral_constant<uint32_t,  3u>{}); } return;
        case  4u: if constexpr (HAS_LOW)  { run(std::integral_constant<uint32_t,  4u>{}); } return;
        case  5u: if constexpr (HAS_LOW)  { run(std::integral_constant<uint32_t,  5u>{}); } return;
        case  6u: if constexpr (HAS_LOW)  { run(std::integral_constant<uint32_t,  6u>{}); } return;
        case  7u: if constexpr (HAS_LOW)  { run(std::integral_constant<uint32_t,  7u>{}); } return;
        case  8u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t,  8u>{}); } return;
        case  9u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t,  9u>{}); } return;
        case 10u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t, 10u>{}); } return;
        case 11u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t, 11u>{}); } return;
        case 12u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t, 12u>{}); } return;
        case 13u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t, 13u>{}); } return;
        case 14u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t, 14u>{}); } return;
        case 15u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t, 15u>{}); } return;
        case 16u: if constexpr (HAS_HIGH) { run(std::integral_constant<uint32_t, 16u>{}); } return;
        default: return;
    }
}

template <uint32_t CB_ID, uint32_t RATE_X2, int B_TOK,
          uint32_t LUT_CAP = ((CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 512u : 1024u))>
__device__ __forceinline__ void utq_decode_sk_cta(
    const uint32_t*      __restrict__ words_all,        // [E, N/32, K/8, 4*RATE_X2] or flat per-expert
    const float*         __restrict__ s_row_all,        // [E, N] (already folded s_row_eff!)
    const __nv_bfloat16* __restrict__ X_rot_bf16,       // [n_groups, B_actual, K]
    const uint32_t*      __restrict__ expert_ids,       // [n_groups] (nullptr if dense/identity)
    float*               __restrict__ Y_out_or_partial, // [n_groups, B_actual, N] or [split_k, n_groups, B_actual, N]
    const uint16_t*      __restrict__ d_lut_f16,        // [LUT_SZ] signed exact (m_i8 * 2^-7) in FP16
    int N, int K, int n_groups, int B_actual, int split_k, uint32_t E = 0u,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    uint32_t             write_oob_zero = 1u
) {
    constexpr uint32_t LUT_SZ = (CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 512u : 1024u);
    constexpr uint32_t SHIFT  = (CB_ID == 0u) ? 25u  : ((CB_ID == 1u) ? 23u  : 22u);

    const int rt   = blockIdx.x;
    const int g    = blockIdx.y;
    const int sk   = blockIdx.z;
    const int n_rt = N >> 5;
    if (rt >= n_rt || g >= n_groups || B_actual <= 0) return;

    auto& s_lut = utq_decode_shared<float[LUT_CAP]>();
    auto& s_warp_acc = utq_decode_shared<float[4][B_TOK][32]>();

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t e = expert_ids ? expert_ids[g] : static_cast<uint32_t>(g);
    if (E > 0u && e >= E) {
        if (warp == 0u && write_oob_zero != 0u) {
            const int row = rt * 32 + static_cast<int>(lane);
            const size_t plane_stride = static_cast<size_t>(n_groups) * B_actual * N;
            const size_t sk_off = (split_k > 1) ? (static_cast<size_t>(sk) * plane_stride) : 0ull;
            #pragma unroll
            for (int b = 0; b < B_TOK; ++b) {
                if (b < B_actual) {
                    Y_out_or_partial[sk_off + (static_cast<size_t>(g) * B_actual + b) * N + row] = 0.0f;
                }
            }
        }
        return;
    }
    constexpr uint8_t WANT_TAG = static_cast<uint8_t>((CB_ID << 5) | RATE_X2);
    if (expert_rate_cb && expert_rate_cb[e] != WANT_TAG) return;

    #pragma unroll
    for (uint32_t i = tid; i < LUT_SZ; i += 128u) {
        const uint16_t raw = __ldg(d_lut_f16 + i);
        s_lut[i] = __half2float(*reinterpret_cast<const __half*>(&raw));
    }
    __syncthreads();

    const int n_cb     = K >> 3;
    const int sk_tot   = (split_k > 1) ? split_k : 1;
    const int cb_per   = (n_cb + sk_tot - 1) / sk_tot;
    const int cb0      = sk * cb_per;
    const int cb1      = (cb0 + cb_per < n_cb) ? (cb0 + cb_per) : n_cb;

    const int cb_cnt   = (cb1 > cb0) ? (cb1 - cb0) : 0;
    const int cb_per_w = (cb_cnt + 3) >> 2;
    const int w_cb0    = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1    = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float acc[B_TOK];
    #pragma unroll
    for (int b = 0; b < B_TOK; ++b) acc[b] = 0.0f;

    if (w_cb0 < w_cb1) {
        const size_t n_grp       = static_cast<size_t>(K >> 6);
        const size_t stride_rt   = n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;
        const size_t e_base      = expert_word_off
            ? static_cast<size_t>(expert_word_off[e])
            : static_cast<size_t>(e) * static_cast<size_t>(n_rt) * stride_rt;
        const uint32_t* w_base   = words_all + e_base + static_cast<size_t>(rt) * stride_rt;
        const __nv_bfloat16* x_g = X_rot_bf16 + static_cast<size_t>(g) * B_actual * K;

        auto accum_subtile = [&](int cb_idx, const uint32_t (&st)[8]) {
            float w[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                w[q] = s_lut[(st[q] * MUL_CONST) >> SHIFT];
            }
            const int k0 = cb_idx << 3;
            const __nv_bfloat16* x_row = x_g + k0;
            #pragma unroll
            for (int b = 0; b < B_TOK; ++b) {
                const uint4 xpack = __ldg(reinterpret_cast<const uint4*>(x_row));
                const float d0 = fmaf(w[0], __uint_as_float(xpack.x << 16),         w[4] * __uint_as_float(xpack.z << 16));
                const float d1 = fmaf(w[1], __uint_as_float(xpack.x & 0xFFFF0000u), w[5] * __uint_as_float(xpack.z & 0xFFFF0000u));
                const float d2 = fmaf(w[2], __uint_as_float(xpack.y << 16),         w[6] * __uint_as_float(xpack.w << 16));
                const float d3 = fmaf(w[3], __uint_as_float(xpack.y & 0xFFFF0000u), w[7] * __uint_as_float(xpack.w & 0xFFFF0000u));
                acc[b] += (d0 + d1) + (d2 + d3);
                if constexpr (B_TOK > 1) {
                    x_row += (b + 1 < B_actual) ? K : 0;
                }
            }
        };

        if constexpr (B_TOK == 1) {
            auto accum_half = [&](int h_idx, const UtqLmHalf<RATE_X2>& hd) {
                const uint32_t half = static_cast<uint32_t>(h_idx) & 1u;
                const int cb_base   = h_idx << 2;
                uint32_t st[8];
                if (cb_base >= w_cb0 && cb_base + 4 <= w_cb1) {
                    hd.template unpack<0u>(half, lane, st); accum_subtile(cb_base + 0, st);
                    hd.template unpack<1u>(half, lane, st); accum_subtile(cb_base + 1, st);
                    hd.template unpack<2u>(half, lane, st); accum_subtile(cb_base + 2, st);
                    hd.template unpack<3u>(half, lane, st); accum_subtile(cb_base + 3, st);
                } else {
                    if (cb_base + 0 >= w_cb0 && cb_base + 0 < w_cb1) { hd.template unpack<0u>(half, lane, st); accum_subtile(cb_base + 0, st); }
                    if (cb_base + 1 >= w_cb0 && cb_base + 1 < w_cb1) { hd.template unpack<1u>(half, lane, st); accum_subtile(cb_base + 1, st); }
                    if (cb_base + 2 >= w_cb0 && cb_base + 2 < w_cb1) { hd.template unpack<2u>(half, lane, st); accum_subtile(cb_base + 2, st); }
                    if (cb_base + 3 >= w_cb0 && cb_base + 3 < w_cb1) { hd.template unpack<3u>(half, lane, st); accum_subtile(cb_base + 3, st); }
                }
            };

            const int w_h0 = w_cb0 >> 2;
            const int w_h1 = (w_cb1 + 3) >> 2;
            auto cur = UtqLmHalf<RATE_X2>::load(w_base, w_h0, lane);
            for (int h = w_h0; h < w_h1; ++h) {
                UtqLmHalf<RATE_X2> nxt = UtqLmHalf<RATE_X2>::zero();
                if (h + 1 < w_h1) {
                    nxt = UtqLmHalf<RATE_X2>::load(w_base, h + 1, lane);
                }
                accum_half(h, cur);
                cur = nxt;
            }
        } else {
            #pragma unroll 1
            for (int cb = w_cb0; cb < w_cb1; ++cb) {
                uint32_t st[8];
                utq_lm_tile_unpack<RATE_X2>(w_base, cb, lane, st);
                accum_subtile(cb, st);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < B_TOK; ++b) {
        if (b < B_actual) {
            s_warp_acc[warp][b][lane] = acc[b];
        }
    }
    __syncthreads();

    if (warp == 0u) {
        const int row = rt * 32 + static_cast<int>(lane);
        const size_t plane_stride = static_cast<size_t>(n_groups) * B_actual * N;
        if (sk_tot == 1) {
            const uint32_t e_ep = expert_ids ? expert_ids[g] : static_cast<uint32_t>(g);
            const float sc = s_row_all[static_cast<size_t>(e_ep) * N + row];
            #pragma unroll
            for (int b = 0; b < B_TOK; ++b) {
                if (b < B_actual) {
                    const float sum = ((s_warp_acc[0][b][lane] + s_warp_acc[1][b][lane]) +
                                        s_warp_acc[2][b][lane]) + s_warp_acc[3][b][lane];
                    Y_out_or_partial[(static_cast<size_t>(g) * B_actual + b) * N + row] = sum * sc;
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < B_TOK; ++b) {
                if (b < B_actual) {
                    const float sum = ((s_warp_acc[0][b][lane] + s_warp_acc[1][b][lane]) +
                                        s_warp_acc[2][b][lane]) + s_warp_acc[3][b][lane];
                    const size_t idx = static_cast<size_t>(sk) * plane_stride +
                                       (static_cast<size_t>(g) * B_actual + b) * N + row;
                    Y_out_or_partial[idx] = sum;
                }
            }
        }
    }
}

template <uint32_t CB_ID, uint32_t RATE_X2, int B_TOK>
__global__ void __launch_bounds__(128, (B_TOK >= 8 || RATE_X2 == 0) ? 6 : 8) utq_decode_sk_kernel(
    const uint32_t*      __restrict__ words_all,        // [E, N/32, K/8, 4*RATE_X2] or flat per-expert
    const float*         __restrict__ s_row_all,        // [E, N] (already folded s_row_eff!)
    const __nv_bfloat16* __restrict__ X_rot_bf16,       // [n_groups, B_actual, K]
    const uint32_t*      __restrict__ expert_ids,       // [n_groups] (nullptr if dense/identity)
    float*               __restrict__ Y_out_or_partial, // [n_groups, B_actual, N] or [split_k, n_groups, B_actual, N]
    const uint16_t*      __restrict__ d_lut_f16,        // [LUT_SZ] signed exact (m_i8 * 2^-7) in FP16
    int N, int K, int n_groups, int B_actual, int split_k, uint32_t E = 0u,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    uint32_t             write_oob_zero = 1u,
    const uint16_t* lut1 = nullptr, const uint16_t* lut2 = nullptr
) {
    constexpr uint32_t EFF_MASK = (RATE_X2 == 0u) ? ((CB_ID == 0u) ? 7u : CB_ID) : (1u << CB_ID);
    constexpr uint32_t LUT_CAP  = (EFF_MASK & 4u) ? 1024u : ((EFF_MASK & 2u) ? 512u : 128u);
    auto run = [&](auto pair) {
        constexpr uint32_t tag = decltype(pair)::value;
        constexpr uint32_t cb = tag >> 5;
        const auto* lut = (RATE_X2 != 0 || cb == 0) ? d_lut_f16 : (cb == 1 ? lut1 : lut2);
        utq_decode_sk_cta<cb, tag & 31u, B_TOK, LUT_CAP>(
            words_all, s_row_all, X_rot_bf16, expert_ids, Y_out_or_partial, lut,
            N, K, n_groups, B_actual, split_k, E, expert_rate_cb, expert_word_off, write_oob_zero);
    };
    if constexpr (RATE_X2 == 0) {
        utq_route_pair<EFF_MASK>(expert_ids[blockIdx.y], E, expert_rate_cb, run);
    } else {
        run(std::integral_constant<uint32_t, (CB_ID << 5) | RATE_X2>{});
    }
}

// Deterministic Pass-2 Split-K reduction in fixed sk = 0..split_k-1 order + s_row_eff scale
static __global__ void __launch_bounds__(256) utq_splitk_reduce_kernel(
    const float*    __restrict__ partial,    // [split_k, n_groups, B_actual, N]
    const float*    __restrict__ s_row_all,  // [E, N]
    const uint32_t* __restrict__ expert_ids, // [n_groups] (or nullptr for dense)
    float*          __restrict__ Y_out,      // [n_groups, B_actual, N]
    int N, int n_groups, int B_actual, int split_k, uint32_t E = 0u
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int b   = blockIdx.y;
    const int g   = blockIdx.z;
    if (row >= N || b >= B_actual || g >= n_groups) return;
    const uint32_t e = expert_ids ? expert_ids[g] : static_cast<uint32_t>(g);
    const size_t base_idx = (static_cast<size_t>(g) * B_actual + b) * N + row;
    if (E > 0u && e >= E) {
        Y_out[base_idx] = 0.0f;
        return;
    }
    const size_t plane_stride = static_cast<size_t>(n_groups) * B_actual * N;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sum += partial[static_cast<size_t>(sk) * plane_stride + base_idx];
    }
    Y_out[base_idx] = sum * s_row_all[static_cast<size_t>(e) * N + row];
}

// ============================================================================
// 3a. ZERO-DRIFT BF16 TENSOR CORE PREFILL (sm_80 / sm_86 / sm_89 / sm_120 / sm_121)
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, 32x32x128 tile, 4 warps
//     Reuses X_rot_bf16 + exact BF16 LUT (`m_i8 * 2^-7` is 100% bit-exact in BF16!)
//     Zero INT8 activation quantization error + 0-way bank-conflict LD_BF16=136!
// ============================================================================
template <uint32_t CB_ID, uint32_t RATE_X2>
__global__ void __launch_bounds__(128, 6) utq_prefill_bf16_tc_kernel(
    const uint32_t*      __restrict__ words_all,
    const float*         __restrict__ s_row_all,  // already folded s_row_eff
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [M_tot, K]
    const UtqExpertTile* __restrict__ tiles,
    float*               __restrict__ Y_f32,      // [M_tot, N]
    const uint16_t*      __restrict__ d_lut_bf16, // [LUT_SZ] signed exact (m_i8 * 2^-7) in BF16
    int N, int K,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    const uint16_t*      __restrict__ d_lut_bf16_1 = nullptr,
    const uint16_t*      __restrict__ d_lut_bf16_2 = nullptr
) {
    constexpr uint32_t EFF_MASK = (RATE_X2 == 0u) ? ((CB_ID == 0u) ? 7u : CB_ID) : (1u << CB_ID);
    constexpr uint32_t LUT_CAP  = (EFF_MASK & 4u) ? 1024u : ((EFF_MASK & 2u) ? 512u : 128u);
    constexpr int      LD_BF16  = 136; // 272B (16B-aligned), 68 banks == 4 mod 32 -> 0-way conflict
    constexpr int      MAX_SUB  = 2;   // up to 64 tokens/tile -> 2x weight-decode reuse, 0B extra SMEM, 0B spill, 0-ULP

    __shared__ alignas(16) uint16_t s_A[32][LD_BF16];
    __shared__ alignas(16) uint16_t s_W[32][LD_BF16];
    __shared__ alignas(16) uint16_t s_lut[LUT_CAP];

    const UtqExpertTile et = tiles[blockIdx.y];
    if (et.m_cnt == 0u) return;

    uint32_t active_cb = CB_ID;
    uint32_t active_r  = RATE_X2;
    if constexpr (RATE_X2 == 0u) {
        if (!expert_rate_cb) return;
        const uint8_t tag = expert_rate_cb[et.expert];
        active_cb = static_cast<uint32_t>(tag >> 5);
        active_r  = static_cast<uint32_t>(tag & 31u);
        if (active_cb > 2u || ((EFF_MASK & (1u << active_cb)) == 0u) || active_r < 2u || active_r > 16u) return;
    } else {
        (void)d_lut_bf16_1;
        (void)d_lut_bf16_2;
        constexpr uint8_t WANT_TAG = static_cast<uint8_t>((CB_ID << 5) | RATE_X2);
        if (expert_rate_cb && expert_rate_cb[et.expert] != WANT_TAG) return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tg   = lane & 3;

    if constexpr (RATE_X2 == 0u) {
        const uint32_t lut_sz = utq_select_lut<EFF_MASK>(active_cb, 128u, 512u, 1024u);
        const uint16_t* lut_src = utq_select_lut<EFF_MASK>(active_cb, d_lut_bf16, d_lut_bf16_1, d_lut_bf16_2);
        for (uint32_t i = static_cast<uint32_t>(tid); i < lut_sz; i += 128u) {
            s_lut[i] = __ldg(lut_src + i);
        }
    } else {
        for (uint32_t i = static_cast<uint32_t>(tid); i < LUT_CAP; i += 128u) {
            s_lut[i] = __ldg(d_lut_bf16 + i);
        }
    }
    __syncthreads();

    const uint32_t shift = utq_select_lut<EFF_MASK>(active_cb, 25u, 23u, 22u);

    const int rt       = blockIdx.x;
    const int n_rt     = N >> 5;
    const size_t n_grp = static_cast<size_t>(K >> 6);
    const int n_b128   = K >> 7;
    const size_t stride_rt = n_grp * (32ull * static_cast<size_t>(RATE_X2 ? RATE_X2 : active_r));
    const size_t e_base    = expert_word_off
        ? static_cast<size_t>(expert_word_off[et.expert])
        : static_cast<size_t>(et.expert) * static_cast<size_t>(n_rt) * stride_rt;
    const uint32_t* w_base = words_all + e_base + static_cast<size_t>(rt) * stride_rt;

    const int wm    = warp >> 1;
    const int wn    = warp & 1;
    const int m_tot = static_cast<int>(et.m_cnt);
    const int n_sub = (m_tot + 31) >> 5; // 1..2

    float acc[MAX_SUB][2][4];
    #pragma unroll
    for (int ms = 0; ms < MAX_SUB; ++ms) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[ms][j][0] = 0.0f;
            acc[ms][j][1] = 0.0f;
            acc[ms][j][2] = 0.0f;
            acc[ms][j][3] = 0.0f;
        }
    }

    auto load_sub_a = [&](int blk, int m_base) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx16 = tid + p * 128;
            const int mr    = idx16 >> 4;
            const int mc    = (idx16 & 15) << 3;
            if (m_base + mr < m_tot) {
                *reinterpret_cast<uint4*>(&s_A[mr][mc]) =
                    __ldg(reinterpret_cast<const uint4*>(
                        X_rot_bf16 + static_cast<size_t>(et.m_start + m_base + mr) * K + blk * 128 + mc));
            } else {
                *reinterpret_cast<uint4*>(&s_A[mr][mc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto mma_sub = [&](int m_base, float (&dst)[2][4]) {
        // Only skip warp-local MMA. All warps still stage weights and reach the CTA barriers.
        if (wm == 1 && m_base + 16 >= m_tot) return;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const int mr0 = wm * 16 + g;
            const int mr1 = mr0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[mr0][ks + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[mr1][ks + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[mr0][ks + 8 + tg * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[mr1][ks + 8 + tg * 2]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int nr = wn * 16 + j * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[nr][ks + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[nr][ks + 8 + tg * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(dst[j][0]), "+f"(dst[j][1]), "+f"(dst[j][2]), "+f"(dst[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
    };

    for (int blk = 0; blk < n_b128; ++blk) {
        // 1. Load subtile 0 activations AND decode weights ONCE into s_W[32][136] BF16
        load_sub_a(blk, 0);

        const int h_idx = blk * 4 + warp;
        const uint32_t half = static_cast<uint32_t>(warp & 1);
        auto store_bf16_tile = [&](int k8, const uint32_t (&st)[8]) {
            const uint32_t p0 = static_cast<uint32_t>(s_lut[(st[0] * MUL_CONST) >> shift]) |
                                (static_cast<uint32_t>(s_lut[(st[1] * MUL_CONST) >> shift]) << 16);
            const uint32_t p1 = static_cast<uint32_t>(s_lut[(st[2] * MUL_CONST) >> shift]) |
                                (static_cast<uint32_t>(s_lut[(st[3] * MUL_CONST) >> shift]) << 16);
            const uint32_t p2 = static_cast<uint32_t>(s_lut[(st[4] * MUL_CONST) >> shift]) |
                                (static_cast<uint32_t>(s_lut[(st[5] * MUL_CONST) >> shift]) << 16);
            const uint32_t p3 = static_cast<uint32_t>(s_lut[(st[6] * MUL_CONST) >> shift]) |
                                (static_cast<uint32_t>(s_lut[(st[7] * MUL_CONST) >> shift]) << 16);
            *reinterpret_cast<uint4*>(&s_W[lane][k8 * 8]) = make_uint4(p0, p1, p2, p3);
        };
        auto decode_w_blk = [&](auto rate_tag) {
            constexpr uint32_t P_R = decltype(rate_tag)::value;
            const auto hd = UtqLmHalf<P_R>::load(w_base, h_idx, static_cast<uint32_t>(lane));
            uint32_t st[8];
            hd.template unpack<0u>(half, static_cast<uint32_t>(lane), st); store_bf16_tile(warp * 4 + 0, st);
            hd.template unpack<1u>(half, static_cast<uint32_t>(lane), st); store_bf16_tile(warp * 4 + 1, st);
            hd.template unpack<2u>(half, static_cast<uint32_t>(lane), st); store_bf16_tile(warp * 4 + 2, st);
            hd.template unpack<3u>(half, static_cast<uint32_t>(lane), st); store_bf16_tile(warp * 4 + 3, st);
        };
        if constexpr (RATE_X2 == 0u) {
            utq_route_rate<EFF_MASK>(active_r, decode_w_blk);
        } else {
            decode_w_blk(std::integral_constant<uint32_t, RATE_X2>{});
        }
        __syncthreads();

        // 2. Subtile 0 MMA against s_W
        mma_sub(0, acc[0]);
        __syncthreads();

        // 3. Subtiles 1..n_sub-1 reuse the already-decoded s_W[32][136] in SMEM without extra weight reads or LUT lookups.
        #pragma unroll
        for (int ms = 1; ms < MAX_SUB; ++ms) {
            if (ms < n_sub) {
                load_sub_a(blk, ms * 32);
                __syncthreads();
                mma_sub(ms * 32, acc[ms]);
                __syncthreads();
            }
        }
    }

    const int mr0 = wm * 16 + g;
    const int mr1 = mr0 + 8;
    const float* sr_e = s_row_all + static_cast<size_t>(et.expert) * N + rt * 32;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int nc0 = wn * 16 + j * 8 + tg * 2;
        const float sc0 = sr_e[nc0];
        const float sc1 = sr_e[nc0 + 1];
        #pragma unroll
        for (int ms = 0; ms < MAX_SUB; ++ms) {
            if (ms < n_sub) {
                const int m_base = ms * 32;
                if (m_base + mr0 < m_tot) {
                    Y_f32[static_cast<size_t>(et.m_start + m_base + mr0) * N + rt * 32 + nc0]     = acc[ms][j][0] * sc0;
                    Y_f32[static_cast<size_t>(et.m_start + m_base + mr0) * N + rt * 32 + nc0 + 1] = acc[ms][j][1] * sc1;
                }
                if (m_base + mr1 < m_tot) {
                    Y_f32[static_cast<size_t>(et.m_start + m_base + mr1) * N + rt * 32 + nc0]     = acc[ms][j][2] * sc0;
                    Y_f32[static_cast<size_t>(et.m_start + m_base + mr1) * N + rt * 32 + nc0 + 1] = acc[ms][j][3] * sc1;
                }
            }
        }
    }
}

// ============================================================================
// 3b. INT8 TENSOR CORE PREFILL (sm_80 / sm_86 / sm_89 / sm_120 / sm_121)
//     `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, 32x32x128 tile, 4 warps
//     Bank-conflict-free LD=144 shared staging + hoisted warp-shuffle unpack!
// ============================================================================
template <uint32_t CB_ID, uint32_t RATE_X2>
__global__ void __launch_bounds__(128, 6) utq_prefill_i8_tc_kernel(
    const uint32_t*      __restrict__ words_all,
    const float*         __restrict__ s_row_all, // already folded s_row_eff!
    const int8_t*        __restrict__ Q_i8,      // [M_tot, K]
    const float*         __restrict__ S_blk128,  // [M_tot, K/128] (already has 2^-7 folded!)
    const UtqExpertTile* __restrict__ tiles,
    float*               __restrict__ Y_f32,     // [M_tot, N]
    const int8_t*        __restrict__ d_lut_i8,  // [LUT_SZ] signed exact int8_t
    int N, int K,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    const int8_t*        __restrict__ d_lut_i8_1 = nullptr,
    const int8_t*        __restrict__ d_lut_i8_2 = nullptr
) {
    constexpr uint32_t EFF_MASK = (RATE_X2 == 0u) ? ((CB_ID == 0u) ? 7u : CB_ID) : (1u << CB_ID);
    constexpr uint32_t LUT_CAP  = (EFF_MASK & 4u) ? 1024u : ((EFF_MASK & 2u) ? 512u : 128u);
    constexpr int LD            = 144; // 16-byte aligned, eliminates 8-way shared bank conflicts!

    __shared__ alignas(16) int8_t s_A[32][LD];
    __shared__ alignas(16) int8_t s_W[32][LD];
    __shared__ alignas(16) int8_t s_lut[LUT_CAP];
    __shared__ alignas(16) float  s_as[32];

    const UtqExpertTile et = tiles[blockIdx.y];
    if (et.m_cnt == 0u) return;

    uint32_t active_cb = CB_ID;
    uint32_t active_r  = RATE_X2;
    if constexpr (RATE_X2 == 0u) {
        if (!expert_rate_cb) return;
        const uint8_t tag = expert_rate_cb[et.expert];
        active_cb = static_cast<uint32_t>(tag >> 5);
        active_r  = static_cast<uint32_t>(tag & 31u);
        if (active_cb > 2u || ((EFF_MASK & (1u << active_cb)) == 0u) || active_r < 2u || active_r > 16u) return;
    } else {
        (void)d_lut_i8_1;
        (void)d_lut_i8_2;
        constexpr uint8_t WANT_TAG = static_cast<uint8_t>((CB_ID << 5) | RATE_X2);
        if (expert_rate_cb && expert_rate_cb[et.expert] != WANT_TAG) return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tg   = lane & 3;

    if constexpr (RATE_X2 == 0u) {
        const uint32_t lut_sz = utq_select_lut<EFF_MASK>(active_cb, 128u, 512u, 1024u);
        const int8_t* lut_src = utq_select_lut<EFF_MASK>(active_cb, d_lut_i8, d_lut_i8_1, d_lut_i8_2);
        for (uint32_t i = static_cast<uint32_t>(tid); i < lut_sz; i += 128u) s_lut[i] = __ldg(lut_src + i);
    } else {
        for (uint32_t i = static_cast<uint32_t>(tid); i < LUT_CAP; i += 128u) s_lut[i] = __ldg(d_lut_i8 + i);
    }
    __syncthreads();

    const uint32_t shift = utq_select_lut<EFF_MASK>(active_cb, 25u, 23u, 22u);

    const int rt       = blockIdx.x;
    const int n_rt     = N >> 5;
    const size_t n_grp = static_cast<size_t>(K >> 6);
    const int n_b128   = K >> 7;
    const size_t stride_rt = n_grp * (32ull * static_cast<size_t>(RATE_X2 ? RATE_X2 : active_r));
    const size_t e_base    = expert_word_off
        ? static_cast<size_t>(expert_word_off[et.expert])
        : static_cast<size_t>(et.expert) * static_cast<size_t>(n_rt) * stride_rt;
    const uint32_t* w_base = words_all + e_base + static_cast<size_t>(rt) * stride_rt;

    const int wm = warp >> 1;
    const int wn = warp & 1;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int blk = 0; blk < n_b128; ++blk) {
        if (tid < 32) {
            s_as[tid] = (tid < static_cast<int>(et.m_cnt))
                ? S_blk128[static_cast<size_t>(et.m_start + tid) * n_b128 + blk] : 0.0f;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = tid + p * 128;
            const int mr   = idx4 >> 3;
            const int mc   = (idx4 & 7) << 4;
            if (mr < static_cast<int>(et.m_cnt)) {
                *reinterpret_cast<uint4*>(&s_A[mr][mc]) =
                    __ldg(reinterpret_cast<const uint4*>(
                        Q_i8 + static_cast<size_t>(et.m_start + mr) * K + blk * 128 + mc));
            } else {
                *reinterpret_cast<uint4*>(&s_A[mr][mc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // Coalesced lane-major decode of 16 TILE_32x8 tiles (4 half-groups, 1 per warp) -> s_W[32][128]
        const int h_idx = blk * 4 + warp;
        const uint32_t half = static_cast<uint32_t>(warp & 1);
        auto store_i8_tile = [&](int k8, const uint32_t (&st)[8]) {
            const uint32_t b0 =
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[0] * MUL_CONST) >> shift]))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[1] * MUL_CONST) >> shift])) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[2] * MUL_CONST) >> shift])) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[3] * MUL_CONST) >> shift])) << 24);
            const uint32_t b1 =
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[4] * MUL_CONST) >> shift]))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[5] * MUL_CONST) >> shift])) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[6] * MUL_CONST) >> shift])) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(s_lut[(st[7] * MUL_CONST) >> shift])) << 24);
            *reinterpret_cast<uint2*>(&s_W[lane][k8 * 8]) = make_uint2(b0, b1);
        };
        auto decode_w_blk = [&](auto rate_tag) {
            constexpr uint32_t P_R = decltype(rate_tag)::value;
            const auto hd = UtqLmHalf<P_R>::load(w_base, h_idx, static_cast<uint32_t>(lane));
            uint32_t st[8];
            hd.template unpack<0u>(half, static_cast<uint32_t>(lane), st); store_i8_tile(warp * 4 + 0, st);
            hd.template unpack<1u>(half, static_cast<uint32_t>(lane), st); store_i8_tile(warp * 4 + 1, st);
            hd.template unpack<2u>(half, static_cast<uint32_t>(lane), st); store_i8_tile(warp * 4 + 2, st);
            hd.template unpack<3u>(half, static_cast<uint32_t>(lane), st); store_i8_tile(warp * 4 + 3, st);
        };
        if constexpr (RATE_X2 == 0u) {
            utq_route_rate<EFF_MASK>(active_r, decode_w_blk);
        } else {
            decode_w_blk(std::integral_constant<uint32_t, RATE_X2>{});
        }
        __syncthreads();

        int32_t part[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            const int mr0 = wm * 16 + g;
            const int mr1 = mr0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[mr0][ks + tg * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[mr1][ks + tg * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[mr0][ks + 16 + tg * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[mr1][ks + 16 + tg * 4]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int nr = wn * 16 + j * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[nr][ks + tg * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[nr][ks + 16 + tg * 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(part[j][0]), "+r"(part[j][1]), "+r"(part[j][2]), "+r"(part[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        const float sa0 = s_as[wm * 16 + g];
        const float sa1 = s_as[wm * 16 + g + 8];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[j][0] = fmaf(static_cast<float>(part[j][0]), sa0, acc[j][0]);
            acc[j][1] = fmaf(static_cast<float>(part[j][1]), sa0, acc[j][1]);
            acc[j][2] = fmaf(static_cast<float>(part[j][2]), sa1, acc[j][2]);
            acc[j][3] = fmaf(static_cast<float>(part[j][3]), sa1, acc[j][3]);
        }
        __syncthreads();
    }

    const int mr0 = wm * 16 + g;
    const int mr1 = mr0 + 8;
    const float* sr_e = s_row_all + static_cast<size_t>(et.expert) * N + rt * 32;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int nc0 = wn * 16 + j * 8 + tg * 2;
        const float sc0 = sr_e[nc0];
        const float sc1 = sr_e[nc0 + 1];
        if (mr0 < static_cast<int>(et.m_cnt)) {
            Y_f32[static_cast<size_t>(et.m_start + mr0) * N + rt * 32 + nc0]     = acc[j][0] * sc0;
            Y_f32[static_cast<size_t>(et.m_start + mr0) * N + rt * 32 + nc0 + 1] = acc[j][1] * sc1;
        }
        if (mr1 < static_cast<int>(et.m_cnt)) {
            Y_f32[static_cast<size_t>(et.m_start + mr1) * N + rt * 32 + nc0]     = acc[j][2] * sc0;
            Y_f32[static_cast<size_t>(et.m_start + mr1) * N + rt * 32 + nc0 + 1] = acc[j][3] * sc1;
        }
    }
}

// ============================================================================
// 4. MODEL-ACCURATE SwiGLU / SiTU-GLU + DETERMINISTIC MoE GLUE KERNELS
//    (act_mode = 0, 1, 2, 3 — matches Metal 4 & CPU bit-for-bit!)
// ============================================================================
static __global__ void __launch_bounds__(256) utq_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    uint32_t n, uint32_t act_mode, float limit, float linear_beta = 0.0f
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = utq_swiglu_act(gate[idx], up[idx], act_mode, limit, linear_beta);
}

// Keep four FP32 activations per lane through the down projection's sign and
// Hadamard transform. Only the rotated vector is rounded and written to memory.
static __global__ void __launch_bounds__(128) utq_swiglu_bf16_prep_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ gate_srow, const float* __restrict__ up_srow,
    const uint32_t* __restrict__ grp_eid, const uint32_t* __restrict__ down_su,
    __nv_bfloat16* __restrict__ rotated, uint32_t slots, uint32_t I, uint32_t E,
    uint32_t su_shared, uint32_t act_mode, float limit, float linear_beta
) {
    const uint32_t slot = blockIdx.y * 4u + (threadIdx.x >> 5);
    if (slot >= slots) return;
    const int lane = threadIdx.x & 31;
    const uint32_t col = blockIdx.x * 128u + lane * 4u;
    const size_t idx = static_cast<size_t>(slot) * I + col;
    const uint32_t e = grp_eid[slot];
    float4 v = make_float4(0, 0, 0, 0);
    if (e < E) {
        const size_t sr = static_cast<size_t>(e) * I + col;
        const float4 gs = *reinterpret_cast<const float4*>(gate_srow + sr);
        const float4 us = *reinterpret_cast<const float4*>(up_srow + sr);
        const uint2 g = *reinterpret_cast<const uint2*>(gate + idx);
        const uint2 u = *reinterpret_cast<const uint2*>(up + idx);
        auto act = [&](uint32_t gv, uint32_t uv, float sg, float su) {
            return utq_swiglu_act(__uint_as_float(gv << 16) * sg, __uint_as_float(uv << 16) * su,
                                  act_mode, limit, linear_beta);
        };
        v.x = act(g.x, u.x, gs.x, us.x);
        v.y = act(g.x >> 16, u.x >> 16, gs.y, us.y);
        v.z = act(g.y, u.y, gs.z, us.z);
        v.w = act(g.y >> 16, u.y >> 16, gs.w, us.w);
    }
    const uint32_t sign_row = (su_shared || e >= E) ? 0u : e;
    utq_apply_su4(v, down_su + static_cast<size_t>(sign_row) * (I >> 5), blockIdx.x, lane);
    utq_fwht128_warp(v, lane);
    auto* dst = reinterpret_cast<__nv_bfloat162*>(rotated + idx);
    dst[0] = __floats2bfloat162_rn(v.x, v.y);
    dst[1] = __floats2bfloat162_rn(v.z, v.w);
}

// Expand [M, H] input (F32 or BF16) into [slots, H] F32 (contiguous or grouped via dst_tok_map)
static __global__ void __launch_bounds__(256) utq_gather_x_f32_kernel(
    const float*    __restrict__ x_in,       // [M, H]
    const uint32_t* __restrict__ src_tok,    // [slots] token index (nullptr -> slot / topk)
    float*          __restrict__ x_slots,    // [slots, H]
    uint32_t slots, uint32_t topk, uint32_t H
) {
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t slot = blockIdx.y;
    if (col >= H || slot >= slots) return;
    const uint32_t tok = src_tok ? src_tok[slot] : (slot / topk);
    x_slots[static_cast<size_t>(slot) * H + col] = x_in[static_cast<size_t>(tok) * H + col];
}

static __global__ void __launch_bounds__(256) utq_gather_x_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ x_in,    // [M, H]
    const uint32_t*      __restrict__ src_tok, // [slots] token index (nullptr -> slot / topk)
    float*               __restrict__ x_slots, // [slots, H]
    uint32_t slots, uint32_t topk, uint32_t H
) {
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t slot = blockIdx.y;
    if (col >= H || slot >= slots) return;
    const uint32_t tok = src_tok ? src_tok[slot] : (slot / topk);
    x_slots[static_cast<size_t>(slot) * H + col] = __bfloat162float(x_in[static_cast<size_t>(tok) * H + col]);
}

// Exact tight upper bound on (1 << tile_m_shift)-row expert tiles for `slots` routed pairs across `E` experts.
__host__ __device__ __forceinline__ uint32_t utq_max_expert_tiles(uint32_t slots, uint32_t E, uint32_t tile_m_shift = 5u) {
    const uint32_t k = (slots < E) ? slots : E;
    return k + ((slots - k) >> tile_m_shift);
}

// For large batches, distribute the two slot scans across the GPU. Only the
// exclusive prefix and the small expert tile list need a single block.
static __global__ void utq_count_experts_kernel(
    const uint32_t* __restrict__ ids, uint32_t slots, uint32_t E, uint32_t* __restrict__ counts
) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < slots && ids[s] < E) atomicAdd(counts + ids[s], 1u);
}

static __global__ void utq_scatter_experts_kernel(
    const uint32_t* __restrict__ ids, uint32_t slots, uint32_t topk, uint32_t E,
    uint32_t* __restrict__ cursor, uint32_t* __restrict__ src_tok,
    uint32_t* __restrict__ grouped, uint32_t* __restrict__ slot_map
) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= slots) return;
    const uint32_t e = ids[s];
    if (e >= E) {
        slot_map[s] = 0xFFFFFFFFu;
        return;
    }
    const uint32_t dst = atomicAdd(cursor + e, 1u);
    src_tok[dst] = s / topk;
    grouped[dst] = e;
    slot_map[s] = dst;
}

template <bool PARALLEL_SLOTS = false>
static __global__ void __launch_bounds__(256) utq_build_expert_tiles_kernel(
    const uint32_t* __restrict__ d_eids,         // [slots]
    uint32_t                     slots,
    uint32_t                     topk,
    uint32_t                     E,
    uint32_t                     max_tiles,
    uint32_t*       __restrict__ d_counts,       // [E]
    uint32_t*       __restrict__ d_offsets,      // [E]
    uint32_t*       __restrict__ d_tile_offsets, // [E]
    uint32_t*       __restrict__ d_write_pos,    // [E]
    UtqExpertTile*  __restrict__ d_tiles,        // [max_tiles]
    uint32_t*       __restrict__ d_src_tok,      // [slots]
    uint32_t*       __restrict__ d_grp_eid,      // [slots]
    uint32_t*       __restrict__ d_slot_map,     // [slots]
    uint32_t                     tile_m_shift = 5u
) {
    const uint32_t tile_m      = 1u << tile_m_shift;
    const uint32_t tile_m_mask = tile_m - 1u;
    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_row_w[8];
    __shared__ uint32_t s_tile_w[8];

    if constexpr (!PARALLEL_SLOTS) {
        for (uint32_t e = tid; e < E; e += 256u) d_counts[e] = 0u;
        __syncthreads();
        for (uint32_t s = tid; s < slots; s += 256u) {
            const uint32_t e = d_eids[s];
            if (e < E) atomicAdd(&d_counts[e], 1u);
        }
        __syncthreads();
    }

    uint32_t row_carry  = 0u;
    uint32_t tile_carry = 0u;
    for (uint32_t base = 0u; base < E; base += 256u) {
        const uint32_t e  = base + tid;
        const uint32_t c  = (e < E) ? d_counts[e] : 0u;
        const uint32_t nt = (c + tile_m_mask) >> tile_m_shift;

        uint32_t ir = c;
        uint32_t it = nt;
        #pragma unroll
        for (uint32_t d = 1u; d <= 16u; d <<= 1) {
            const uint32_t pr = __shfl_up_sync(0xFFFFFFFFu, ir, d);
            const uint32_t pt = __shfl_up_sync(0xFFFFFFFFu, it, d);
            if (lane >= d) {
                ir += pr;
                it += pt;
            }
        }
        if (lane == 31u) {
            s_row_w[warp]  = ir;
            s_tile_w[warp] = it;
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t wr = (lane < 8u) ? s_row_w[lane] : 0u;
            uint32_t wt = (lane < 8u) ? s_tile_w[lane] : 0u;
            #pragma unroll
            for (uint32_t d = 1u; d <= 4u; d <<= 1) {
                const uint32_t pwr = __shfl_up_sync(0xFFFFFFFFu, wr, d);
                const uint32_t pwt = __shfl_up_sync(0xFFFFFFFFu, wt, d);
                if (lane >= d) {
                    wr += pwr;
                    wt += pwt;
                }
            }
            if (lane < 8u) {
                s_row_w[lane]  = wr;
                s_tile_w[lane] = wt;
            }
        }
        __syncthreads();

        const uint32_t wb_r = (warp > 0u) ? s_row_w[warp - 1u] : 0u;
        const uint32_t wb_t = (warp > 0u) ? s_tile_w[warp - 1u] : 0u;
        if (e < E) {
            const uint32_t off_r = row_carry + wb_r + ir - c;
            const uint32_t off_t = tile_carry + wb_t + it - nt;
            d_offsets[e]      = off_r;
            d_tile_offsets[e] = off_t;
            d_write_pos[e]    = off_r;
        }
        row_carry  += s_row_w[7];
        tile_carry += s_tile_w[7];
        __syncthreads();
    }

    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t cnt = d_counts[e];
        if (cnt == 0u) continue;
        const uint32_t base_row  = d_offsets[e];
        const uint32_t base_tile = d_tile_offsets[e];
        const uint32_t nt        = (cnt + tile_m_mask) >> tile_m_shift;
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t m_off = t * tile_m;
            const uint32_t m_cnt = (cnt - m_off < tile_m) ? (cnt - m_off) : tile_m;
            d_tiles[base_tile + t] = UtqExpertTile{e, base_row + m_off, m_cnt, 0u};
        }
    }
    for (uint32_t t = tile_carry + tid; t < max_tiles; t += 256u) {
        d_tiles[t] = UtqExpertTile{0u, 0u, 0u, 0u};
    }
    for (uint32_t r = row_carry + tid; r < slots; r += 256u) {
        d_src_tok[r] = 0u;
        d_grp_eid[r] = 0u;
    }
    if constexpr (PARALLEL_SLOTS) return;
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += 256u) {
        const uint32_t e = d_eids[s];
        if (e < E) {
            const uint32_t dst = atomicAdd(&d_write_pos[e], 1u);
            d_src_tok[dst] = s / topk;
            d_grp_eid[dst] = e;
            d_slot_map[s]  = dst;
        } else {
            d_slot_map[s]  = 0xFFFFFFFFu;
        }
    }
}

// Deterministic fixed-order k=0..topk-1 weighted MoE reduce (matches Metal utq_moe_reduce_f32!)
static __global__ void __launch_bounds__(256) utq_moe_reduce_kernel(
    const float*    __restrict__ slot_out,   // [M * topk, H] (contiguous or grouped)
    const float*    __restrict__ weights,    // [M * topk] (original token order)
    const uint32_t* __restrict__ slot_map,   // [M * topk] -> grouped row (nullptr if contiguous)
    float*          __restrict__ y_out,      // [M, H]
    uint32_t M, uint32_t topk, uint32_t H,
    const uint32_t* __restrict__ expert_ids = nullptr,
    uint32_t E = 0u
) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (col >= H || tok >= M) return;
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(tok) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const size_t orig_slot = base + k;
        if (expert_ids && E > 0u && expert_ids[orig_slot] >= E) continue;
        const uint32_t mapped  = slot_map ? slot_map[orig_slot] : static_cast<uint32_t>(orig_slot);
        if (mapped == 0xFFFFFFFFu) continue;
        acc = fmaf(slot_out[static_cast<size_t>(mapped) * H + col], weights[orig_slot], acc);
    }
    y_out[static_cast<size_t>(tok) * H + col] = acc;
}

// Direct-BF16 deterministic MoE reduce with orig_H crop and in-kernel OOB expert_id guard (0-ULP vs f32->bf16).
static __global__ void __launch_bounds__(256) utq_moe_reduce_bf16_kernel(
    const float*    __restrict__ slot_out,   // [M * topk, H] (contiguous or grouped)
    const float*    __restrict__ weights,    // [M * topk] (original token order)
    const uint32_t* __restrict__ expert_ids, // [M * topk] (skip slot if eid >= E; nullptr to disable)
    const uint32_t* __restrict__ slot_map,   // [M * topk] -> grouped row (nullptr if contiguous)
    uint16_t*       __restrict__ y_bf16,     // [M, orig_H]
    uint32_t M, uint32_t topk, uint32_t H, uint32_t orig_H, uint32_t E
) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (col >= orig_H || tok >= M) return;
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(tok) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const size_t orig_slot = base + k;
        if (expert_ids && E > 0u && expert_ids[orig_slot] >= E) continue;
        const uint32_t mapped  = slot_map ? slot_map[orig_slot] : static_cast<uint32_t>(orig_slot);
        if (mapped == 0xFFFFFFFFu) continue;
        acc = fmaf(slot_out[static_cast<size_t>(mapped) * H + col], weights[orig_slot], acc);
    }
    const __nv_bfloat16 b = __float2bfloat16_rn(acc);
    uint16_t bits;
    memcpy(&bits, &b, sizeof(bits));
    y_bf16[static_cast<size_t>(tok) * orig_H + col] = bits;
}

static __global__ void __launch_bounds__(256) utq_moe_reduce_bf16_in_f32_kernel(
    const __nv_bfloat16* __restrict__ slot_out,   // [M * topk, H] BF16 unscaled (grouped)
    const float*         __restrict__ down_srow,  // [E, H] folded s_row_eff
    const uint32_t*      __restrict__ expert_ids, // [M * topk] (original token order)
    const float*         __restrict__ weights,    // [M * topk] (original token order)
    const uint32_t*      __restrict__ slot_map,   // [M * topk] -> grouped row
    float*               __restrict__ y_out,      // [M, H]
    uint32_t M, uint32_t topk, uint32_t H, uint32_t E
) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (col >= H || tok >= M) return;
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(tok) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const size_t orig_slot = base + k;
        const uint32_t e = expert_ids[orig_slot];
        if (e >= E) continue;
        const uint32_t mapped = slot_map ? slot_map[orig_slot] : static_cast<uint32_t>(orig_slot);
        if (mapped == 0xFFFFFFFFu) continue;
        const float val = __bfloat162float(slot_out[static_cast<size_t>(mapped) * H + col]) *
                          __ldg(down_srow + static_cast<size_t>(e) * H + col);
        acc = fmaf(val, weights[orig_slot], acc);
    }
    y_out[static_cast<size_t>(tok) * H + col] = acc;
}

// Four adjacent outputs share one set of routing metadata. Accumulate each
// column in the original order, including the FP32 scale multiply before FMA.
static __global__ void utq_moe_reduce_bf16_top8_kernel(
    const __nv_bfloat16* __restrict__ slot_out, const float* __restrict__ down_srow,
    const uint32_t* __restrict__ ids, const float* __restrict__ weights,
    const uint32_t* __restrict__ slot_map, uint16_t* __restrict__ y,
    uint32_t H, uint32_t orig_H, uint32_t E
) {
    const uint32_t col = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (col >= orig_H) return;
    const uint32_t tok = blockIdx.y;
    float4 a = make_float4(0, 0, 0, 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t s = tok * 8u + i;
        const uint32_t e = ids[s], row = slot_map[s];
        if (e >= E || row == 0xFFFFFFFFu) continue;
        const uint2 v = *reinterpret_cast<const uint2*>(slot_out + static_cast<size_t>(row) * H + col);
        const float4 f = *reinterpret_cast<const float4*>(down_srow + static_cast<size_t>(e) * H + col);
        const float w = weights[s];
        a.x = fmaf(__uint_as_float(v.x << 16) * f.x, w, a.x);
        a.y = fmaf(__uint_as_float(v.x & 0xFFFF0000u) * f.y, w, a.y);
        a.z = fmaf(__uint_as_float(v.y << 16) * f.z, w, a.z);
        a.w = fmaf(__uint_as_float(v.y & 0xFFFF0000u) * f.w, w, a.w);
    }
    auto* dst = reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(tok) * orig_H + col);
    dst[0] = __floats2bfloat162_rn(a.x, a.y);
    dst[1] = __floats2bfloat162_rn(a.z, a.w);
}

static __global__ void __launch_bounds__(256) utq_moe_reduce_bf16_in_bf16_kernel(
    const __nv_bfloat16* __restrict__ slot_out,   // [M * topk, H] BF16 unscaled (grouped)
    const float*         __restrict__ down_srow,  // [E, H] folded s_row_eff
    const uint32_t*      __restrict__ expert_ids, // [M * topk] (original token order)
    const float*         __restrict__ weights,    // [M * topk] (original token order)
    const uint32_t*      __restrict__ slot_map,   // [M * topk] -> grouped row
    uint16_t*            __restrict__ y_bf16,     // [M, orig_H]
    uint32_t M, uint32_t topk, uint32_t H, uint32_t orig_H, uint32_t E
) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (col >= orig_H || tok >= M) return;
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(tok) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const size_t orig_slot = base + k;
        const uint32_t e = expert_ids[orig_slot];
        if (e >= E) continue;
        const uint32_t mapped = slot_map ? slot_map[orig_slot] : static_cast<uint32_t>(orig_slot);
        if (mapped == 0xFFFFFFFFu) continue;
        const float val = __bfloat162float(slot_out[static_cast<size_t>(mapped) * H + col]) *
                          __ldg(down_srow + static_cast<size_t>(e) * H + col);
        acc = fmaf(val, weights[orig_slot], acc);
    }
    const __nv_bfloat16 b = __float2bfloat16_rn(acc);
    uint16_t bits;
    memcpy(&bits, &b, sizeof(bits));
    y_bf16[static_cast<size_t>(tok) * orig_H + col] = bits;
}

// ============================================================================
// 5. ROOFLINE DENSE KERNELS (sm_80 / sm_86 / sm_89 / sm_90 / sm_120)
//    - Shared signed-byte lookup with a compact option for short-lived tables
//    - Lane-major 4-tile half-group loader (`UtqLmHalf`: 0-shfl coalesced __ldg!)
//    - 1D-flattened zero-pad FWHT-128 activation prep (100% warp util at M=1)
//    - Coalesced uint4 BF16 weight dequant kernel for external Tensor Core GEMM (prefill)
//    - Fused multi-projection batched (B_TOK in {1,2,4,8,16}) direct-BF16 decode kernel
// ============================================================================
// The runtime supplies both signed halves of each canonical table. Reading
// the signed byte directly removes the per-weight magnitude mask and sign merge.
template <uint32_t CB_ID, bool COMPACT = false>
struct UtqLutSmem {
    static constexpr uint32_t SHIFT = CB_ID == 0u ? 25u : (CB_ID == 1u ? 23u : 22u);
    static constexpr bool RESTORE_SIGN = COMPACT && CB_ID != 0u;
    static constexpr uint32_t BYTES = 1u << (32u - SHIFT - RESTORE_SIGN);
    static constexpr uint32_t NVEC = BYTES / 16u;
    using ElemT = typename std::conditional<RESTORE_SIGN, uint8_t, int8_t>::type;
    alignas(16) ElemT data[BYTES];

    __device__ __forceinline__ void load(const int8_t* __restrict__ d_lut_i8, uint32_t tid) {
        if (tid < NVEC) {
            reinterpret_cast<uint4*>(data)[tid] = __ldg(reinterpret_cast<const uint4*>(d_lut_i8) + tid);
        }
    }

    __device__ __forceinline__ float lookup_i8_f32(uint32_t st16) const {
        const uint32_t h = st16 * MUL_CONST;
        if constexpr (RESTORE_SIGN) {
            const float mag = static_cast<float>(data[(h >> SHIFT) & (BYTES - 1u)]);
            return __uint_as_float(__float_as_uint(mag) | (h & 0x80000000u));
        }
        return static_cast<float>(data[h >> SHIFT]);
    }
};

// Compact BF16 SMEM LUT for Tensor Core batched decode (256B on cb=0, half-table + sign on cb=1/2).
// Exact 2^-7 scaling is already folded in d_lut_bf16 (zero I2F, zero LUT_UNIT_SCALE epilogue multiply).
template <uint32_t CB_ID>
struct UtqLutBf16Smem {
    static constexpr uint32_t ENTRIES = (CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 256u : 512u);
    static constexpr uint32_t NVEC    = (ENTRIES * 2u) / 16u;

    alignas(16) uint16_t data[ENTRIES];

    __device__ __forceinline__ void load(const uint16_t* __restrict__ d_lut_bf16, uint32_t tid) {
        if (tid < NVEC) {
            reinterpret_cast<uint4*>(data)[tid] = __ldg(reinterpret_cast<const uint4*>(d_lut_bf16) + tid);
        }
    }

    __device__ __forceinline__ uint16_t lookup_bf16(uint32_t st16) const {
        const uint32_t h = st16 * MUL_CONST;
        if constexpr (CB_ID == 0u) {
            return data[h >> 25u];
        } else if constexpr (CB_ID == 1u) {
            return static_cast<uint16_t>(data[(h >> 23u) & 255u] | ((h >> 16u) & 0x8000u));
        } else {
            return static_cast<uint16_t>(data[(h >> 22u) & 511u] | ((h >> 16u) & 0x8000u));
        }
    }
};

// 1D-flattened dense BF16 -> (zero-pad orig_k..pad_k) -> (1-bit s_u) -> H128 -> BF16 prep.
// 100% warp utilization even for M=1 (4 consecutive 128-col blocks per CTA).
static __global__ void __launch_bounds__(128) utq_prep_dense_bf16_kernel(
    const uint16_t* __restrict__ X_bf16,     // [M, orig_k]
    const uint32_t* __restrict__ su_bits,    // [pad_k / 32]
    __nv_bfloat16*  __restrict__ X_rot_bf16, // [M, pad_k]
    uint32_t orig_k, uint32_t pad_k, uint32_t n_tokens
) {
    const uint32_t n_b128      = pad_k >> 7;
    const uint32_t total_warps = n_tokens * n_b128;
    const uint32_t global_warp = static_cast<uint32_t>(blockIdx.x) * 4u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    if (global_warp >= total_warps) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t row  = global_warp / n_b128;
    const uint32_t blk  = global_warp - row * n_b128;
    const uint32_t col0 = (blk << 7) + (lane << 2);

    float4 v;
    const uint16_t* x_row = X_bf16 + static_cast<size_t>(row) * orig_k;
    if (orig_k == pad_k || col0 + 4u <= orig_k) {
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
    } else {
        v.x = (col0 + 0u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 0u)) << 16) : 0.0f;
        v.y = (col0 + 1u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 1u)) << 16) : 0.0f;
        v.z = (col0 + 2u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 2u)) << 16) : 0.0f;
        v.w = (col0 + 3u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 3u)) << 16) : 0.0f;
    }

    utq_apply_su4(v, su_bits, static_cast<int>(blk), static_cast<int>(lane));
    utq_fwht128_warp(v, static_cast<int>(lane));

    const size_t out_idx4 = (static_cast<size_t>(row) * pad_k + col0) >> 2;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(X_rot_bf16) + out_idx4 * 2u;
    out2[0] = __floats2bfloat162_rn(v.x, v.y);
    out2[1] = __floats2bfloat162_rn(v.z, v.w);
}

// High-bandwidth pure-dequant-to-BF16 kernel for Tensor Core prefill (cuBLAS / torch.mm).
// Grid: dim3(K / 128, (row_count + 31) / 32), Block: 128 threads (4 warps).
// Decodes 32x128 tile into bank-conflict-free SMEM then writes 100% coalesced uint4 (128B) rows!
template <uint32_t CB_ID, uint32_t RATE_X2>
__global__ void __launch_bounds__(128) utq_dequant_dense_bf16_kernel(
    const uint32_t* __restrict__ words_all,     // [N/32, K/8, 4*RATE_X2]
    const float*    __restrict__ s_row_or_null, // [N] if apply_srow else nullptr
    const int8_t*   __restrict__ d_lut_i8,      // canonical signed int8 LUT
    uint16_t*       __restrict__ W_bf16,        // [row_count, K] contiguous row-major BF16
    uint32_t rt_start, uint32_t row_count, uint32_t K
) {
    constexpr int      LD_BF16 = 136; // 272B (16B-aligned, 0-way SMEM bank conflict!)

    // The 32 x 128 strip has little reuse to amortize a full KiB of table setup.
    __shared__ UtqLutSmem<CB_ID, (CB_ID == 2u && RATE_X2 <= 10u)> s_lut;
    __shared__ alignas(16) uint16_t s_W[32][LD_BF16];

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t blk  = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rt_l = static_cast<uint32_t>(blockIdx.y);
    const uint32_t rt   = rt_start + rt_l;

    s_lut.load(d_lut_i8, tid);

    const uint32_t global_row = rt * 32u + lane;
    const float sc_eff = (s_row_or_null ? __ldg(s_row_or_null + global_row) : 1.0f) * LUT_UNIT_SCALE;

    const size_t n_grp = static_cast<size_t>(K >> 6);
    const uint32_t* w_base = words_all + static_cast<size_t>(rt) * n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;
    const auto hd = UtqLmHalf<RATE_X2>::load(w_base, static_cast<int>(blk * 4u + warp), lane);
    const uint32_t half = warp & 1u;

    // Issue the independent scale and packed-weight loads before waiting for the LUT.
    __syncthreads();
    auto store_dq_tile = [&](uint32_t k8, const uint32_t (&st)[8]) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[0]) * sc_eff,
                                                        s_lut.lookup_i8_f32(st[1]) * sc_eff);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[2]) * sc_eff,
                                                        s_lut.lookup_i8_f32(st[3]) * sc_eff);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[4]) * sc_eff,
                                                        s_lut.lookup_i8_f32(st[5]) * sc_eff);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s_lut.lookup_i8_f32(st[6]) * sc_eff,
                                                        s_lut.lookup_i8_f32(st[7]) * sc_eff);
        uint32_t p0, p1, p2, p3;
        memcpy(&p0, &b0, 4);
        memcpy(&p1, &b1, 4);
        memcpy(&p2, &b2, 4);
        memcpy(&p3, &b3, 4);
        *reinterpret_cast<uint4*>(&s_W[lane][k8 * 8u]) = make_uint4(p0, p1, p2, p3);
    };
    uint32_t st[8];
    hd.template unpack<0u>(half, lane, st); store_dq_tile(warp * 4u + 0u, st);
    hd.template unpack<1u>(half, lane, st); store_dq_tile(warp * 4u + 1u, st);
    hd.template unpack<2u>(half, lane, st); store_dq_tile(warp * 4u + 2u, st);
    hd.template unpack<3u>(half, lane, st); store_dq_tile(warp * 4u + 3u, st);
    __syncthreads();

    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t idx16   = tid + p * 128u;
        const uint32_t lr      = idx16 >> 4;
        const uint32_t lc      = (idx16 & 15u) << 3;
        const uint32_t out_row = rt_l * 32u + lr;
        if (out_row < row_count) {
            *reinterpret_cast<uint4*>(W_bf16 + static_cast<size_t>(out_row) * K + blk * 128u + lc) =
                *reinterpret_cast<const uint4*>(&s_W[lr][lc]);
        }
    }
}

// High-bandwidth dense dequant-to-FP8-E4M3 kernel for cuBLASLt FP8 Tensor Core prefill.
// Grid: dim3(K / 128, (row_count + 31) / 32), Block: 128 threads (4 warps).
// Emits unscaled canonical E4M3 weights (m_i8 / 128.0f); per-row s_row * per-token x_sc applied in epilogue.
template <uint32_t CB_ID, uint32_t RATE_X2>
__global__ void __launch_bounds__(128) utq_dequant_dense_e4m3_kernel(
    const uint32_t* __restrict__ words_all,   // [N/32, K/8, 4*RATE_X2]
    const uint8_t*  __restrict__ d_lut_e4m3,  // [LUT_SZ] canonical E4M3 LUT (m_i8 / 128.0f)
    uint8_t*        __restrict__ W_e4m3,      // [row_count, K] contiguous row-major FP8 E4M3
    uint32_t rt_start, uint32_t row_count, uint32_t K
) {
    constexpr uint32_t SHIFT  = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint32_t LUT_SZ = (CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 512u : 1024u);
    constexpr int      LD_U8  = 144; // 144B (16B-aligned, 9x16 -> 0-way SMEM bank conflict)

    __shared__ uint32_t s_lut[LUT_SZ];
    __shared__ alignas(16) uint8_t s_W[32][LD_U8];

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t blk  = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rt_l = static_cast<uint32_t>(blockIdx.y);
    const uint32_t rt   = rt_start + rt_l;

    for (uint32_t i = tid; i < LUT_SZ; i += 128u) {
        s_lut[i] = static_cast<uint32_t>(d_lut_e4m3[i]);
    }
    __syncthreads();

    const size_t n_grp = static_cast<size_t>(K >> 6);
    const uint32_t* w_base = words_all + static_cast<size_t>(rt) * n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;
    const auto hd = UtqLmHalf<RATE_X2>::load(w_base, static_cast<int>(blk * 4u + warp), lane);
    const uint32_t half = warp & 1u;

    auto store_dq_tile = [&](uint32_t k8, const uint32_t (&st)[8]) {
        const uint32_t p0 = s_lut[(st[0] * MUL_CONST) >> SHIFT]
                          | (s_lut[(st[1] * MUL_CONST) >> SHIFT] << 8)
                          | (s_lut[(st[2] * MUL_CONST) >> SHIFT] << 16)
                          | (s_lut[(st[3] * MUL_CONST) >> SHIFT] << 24);
        const uint32_t p1 = s_lut[(st[4] * MUL_CONST) >> SHIFT]
                          | (s_lut[(st[5] * MUL_CONST) >> SHIFT] << 8)
                          | (s_lut[(st[6] * MUL_CONST) >> SHIFT] << 16)
                          | (s_lut[(st[7] * MUL_CONST) >> SHIFT] << 24);
        *reinterpret_cast<uint2*>(&s_W[lane][k8 * 8u]) = make_uint2(p0, p1);
    };
    uint32_t st[8];
    hd.template unpack<0u>(half, lane, st); store_dq_tile(warp * 4u + 0u, st);
    hd.template unpack<1u>(half, lane, st); store_dq_tile(warp * 4u + 1u, st);
    hd.template unpack<2u>(half, lane, st); store_dq_tile(warp * 4u + 2u, st);
    hd.template unpack<3u>(half, lane, st); store_dq_tile(warp * 4u + 3u, st);
    __syncthreads();

    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t idx16   = tid + p * 128u;      // 0..255 (256 x 16B = 4096B = 32 x 128)
        const uint32_t lr      = idx16 >> 3;          // 0..31
        const uint32_t lc      = (idx16 & 7u) << 4;   // 0, 16, ..., 112
        const uint32_t out_row = rt_l * 32u + lr;
        if (out_row < row_count) {
            *reinterpret_cast<uint4*>(W_e4m3 + static_cast<size_t>(out_row) * K + blk * 128u + lc) =
                *reinterpret_cast<const uint4*>(&s_W[lr][lc]);
        }
    }
}

// High-bandwidth chunked MoE dequant-to-BF16 kernel for cuBLAS Grouped Batched GEMM long prefill.
// Grid: dim3(K / 128, N / 32, n_chunk_experts), Block: 128 threads (4 warps).
// Emits EXACT unscaled BF16 codebook values (`m_i8 * 2^-7`, 0-ULP vs utq_prefill_bf16_tc_kernel),
// while FP32 `s_row_eff` scaling is applied cleanly in SwiGLU / MoE reduce with zero extra passes.
template <uint32_t CB_ID, uint32_t RATE_X2>
__global__ void __launch_bounds__(128) utq_dequant_moe_bf16_kernel(
    const uint32_t* __restrict__ words_all,       // [E, N/32, K/64, GRP_STRIDE] or trellis_flat
    const uint16_t* __restrict__ d_lut_bf16,      // [LUT_SZ] signed exact (m_i8 * 2^-7) in BF16
    const uint32_t* __restrict__ chunk_eids,      // [n_chunk_experts] active expert IDs
    uint16_t*       __restrict__ W_bf16,          // [n_chunk_experts, N, K] row-major BF16
    uint32_t N, uint32_t K,
    const uint8_t*  __restrict__ expert_rate_cb = nullptr,
    const uint64_t* __restrict__ expert_word_off = nullptr,
    const uint16_t* __restrict__ d_lut_bf16_1 = nullptr,
    const uint16_t* __restrict__ d_lut_bf16_2 = nullptr
) {
    constexpr uint32_t EFF_MASK = (RATE_X2 == 0u) ? ((CB_ID == 0u) ? 7u : CB_ID) : (1u << CB_ID);
    constexpr uint32_t LUT_CAP  = (EFF_MASK & 4u) ? 1024u : ((EFF_MASK & 2u) ? 512u : 128u);
    constexpr int      LD_BF16  = 136; // 272B (16B-aligned, 0-way SMEM bank conflict!)

    const uint32_t c_idx = static_cast<uint32_t>(blockIdx.z);
    const uint32_t e     = chunk_eids[c_idx];

    uint32_t active_cb = CB_ID;
    uint32_t active_r  = RATE_X2;
    if constexpr (RATE_X2 == 0u) {
        if (!expert_rate_cb) return;
        const uint8_t tag = expert_rate_cb[e];
        active_cb = static_cast<uint32_t>(tag >> 5);
        active_r  = static_cast<uint32_t>(tag & 31u);
        if (active_cb > 2u || ((EFF_MASK & (1u << active_cb)) == 0u) || active_r < 2u || active_r > 16u) return;
    } else {
        (void)d_lut_bf16_1;
        (void)d_lut_bf16_2;
        constexpr uint8_t WANT_TAG = static_cast<uint8_t>((CB_ID << 5) | RATE_X2);
        if (expert_rate_cb && expert_rate_cb[e] != WANT_TAG) return;
    }

    __shared__ alignas(16) uint16_t s_lut[LUT_CAP];
    __shared__ alignas(16) uint16_t s_W[32][LD_BF16];

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t blk  = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rt   = static_cast<uint32_t>(blockIdx.y);

    if constexpr (RATE_X2 == 0u) {
        const uint32_t lut_sz = utq_select_lut<EFF_MASK>(active_cb, 128u, 512u, 1024u);
        const uint16_t* lut_src = utq_select_lut<EFF_MASK>(active_cb, d_lut_bf16, d_lut_bf16_1, d_lut_bf16_2);
        if (tid < lut_sz / 8u) {
            reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint4*>(lut_src) + tid);
        }
    } else if (tid < LUT_CAP / 8u) {
        reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint4*>(d_lut_bf16) + tid);
    }
    __syncthreads();

    const uint32_t shift = utq_select_lut<EFF_MASK>(active_cb, 25u, 23u, 22u);

    const size_t n_grp     = static_cast<size_t>(K >> 6);
    const size_t stride_rt = n_grp * (32ull * static_cast<size_t>(RATE_X2 ? RATE_X2 : active_r));
    const size_t e_base    = expert_word_off
        ? static_cast<size_t>(expert_word_off[e])
        : static_cast<size_t>(e) * static_cast<size_t>(N >> 5) * stride_rt;
    const uint32_t* w_base = words_all + e_base + static_cast<size_t>(rt) * stride_rt;
    const uint32_t half = warp & 1u;

    auto store_dq_tile = [&](uint32_t k8, const uint32_t (&st)[8]) {
        const uint32_t p0 = static_cast<uint32_t>(s_lut[(st[0] * MUL_CONST) >> shift]) |
                            (static_cast<uint32_t>(s_lut[(st[1] * MUL_CONST) >> shift]) << 16);
        const uint32_t p1 = static_cast<uint32_t>(s_lut[(st[2] * MUL_CONST) >> shift]) |
                            (static_cast<uint32_t>(s_lut[(st[3] * MUL_CONST) >> shift]) << 16);
        const uint32_t p2 = static_cast<uint32_t>(s_lut[(st[4] * MUL_CONST) >> shift]) |
                            (static_cast<uint32_t>(s_lut[(st[5] * MUL_CONST) >> shift]) << 16);
        const uint32_t p3 = static_cast<uint32_t>(s_lut[(st[6] * MUL_CONST) >> shift]) |
                            (static_cast<uint32_t>(s_lut[(st[7] * MUL_CONST) >> shift]) << 16);
        *reinterpret_cast<uint4*>(&s_W[lane][k8 * 8u]) = make_uint4(p0, p1, p2, p3);
    };
    auto decode_w_blk = [&](auto rate_tag) {
        constexpr uint32_t P_R = decltype(rate_tag)::value;
        const auto hd = UtqLmHalf<P_R>::load(w_base, static_cast<int>(blk * 4u + warp), lane);
        uint32_t st[8];
        hd.template unpack<0u>(half, lane, st); store_dq_tile(warp * 4u + 0u, st);
        hd.template unpack<1u>(half, lane, st); store_dq_tile(warp * 4u + 1u, st);
        hd.template unpack<2u>(half, lane, st); store_dq_tile(warp * 4u + 2u, st);
        hd.template unpack<3u>(half, lane, st); store_dq_tile(warp * 4u + 3u, st);
    };
    if constexpr (RATE_X2 == 0u) {
        utq_route_rate<EFF_MASK>(active_r, decode_w_blk);
    } else {
        decode_w_blk(std::integral_constant<uint32_t, RATE_X2>{});
    }
    __syncthreads();

    uint16_t* dst_e = W_bf16 + static_cast<size_t>(c_idx) * static_cast<size_t>(N) * K;
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t idx16 = tid + p * 128u;
        const uint32_t lr    = idx16 >> 4;
        const uint32_t lc    = (idx16 & 15u) << 3;
        *reinterpret_cast<uint4*>(dst_e + static_cast<size_t>(rt * 32u + lr) * K + blk * 128u + lc) =
            *reinterpret_cast<const uint4*>(&s_W[lr][lc]);
    }
}

// Descriptor for up to 4 fused sibling dense projections sharing (K, s_u, cb_id, rate_x2).
struct UtqFusedDenseDesc {
    static constexpr uint32_t MAX_PROJS = 4u;
    const uint32_t* words[MAX_PROJS];
    const float*    s_row[MAX_PROJS];
    uint32_t        rt_end[MAX_PROJS];
    uint32_t        col_off[MAX_PROJS];
    uint32_t        orig_n[MAX_PROJS];
    uint32_t        num_projs;
    uint32_t        total_n_rt;
    uint32_t        K;
    uint32_t        out_stride;
};

// Compile-time constant-index resolvers keep UtqFusedDenseDesc 100% in cmem[0] (0B stack frame!).
__device__ __forceinline__ void utq_resolve_fused_words(
    const UtqFusedDenseDesc& desc, uint32_t g_rt,
    const uint32_t*& out_words, uint32_t& out_local_rt
) {
    out_words    = desc.words[0];
    out_local_rt = g_rt;
    if (desc.num_projs > 1u && g_rt >= desc.rt_end[0]) {
        out_words    = desc.words[1];
        out_local_rt = g_rt - desc.rt_end[0];
    }
    if (desc.num_projs > 2u && g_rt >= desc.rt_end[1]) {
        out_words    = desc.words[2];
        out_local_rt = g_rt - desc.rt_end[1];
    }
    if (desc.num_projs > 3u && g_rt >= desc.rt_end[2]) {
        out_words    = desc.words[3];
        out_local_rt = g_rt - desc.rt_end[2];
    }
}

__device__ __forceinline__ void utq_resolve_fused_epilogue(
    const UtqFusedDenseDesc& desc, uint32_t g_rt,
    const float*& out_srow, uint32_t& out_col_off, uint32_t& out_orig_n, uint32_t& out_local_rt
) {
    out_srow     = desc.s_row[0];
    out_col_off  = desc.col_off[0];
    out_orig_n   = desc.orig_n[0];
    out_local_rt = g_rt;
    if (desc.num_projs > 1u && g_rt >= desc.rt_end[0]) {
        out_srow     = desc.s_row[1];
        out_col_off  = desc.col_off[1];
        out_orig_n   = desc.orig_n[1];
        out_local_rt = g_rt - desc.rt_end[0];
    }
    if (desc.num_projs > 2u && g_rt >= desc.rt_end[1]) {
        out_srow     = desc.s_row[2];
        out_col_off  = desc.col_off[2];
        out_orig_n   = desc.orig_n[2];
        out_local_rt = g_rt - desc.rt_end[1];
    }
    if (desc.num_projs > 3u && g_rt >= desc.rt_end[2]) {
        out_srow     = desc.s_row[3];
        out_col_off  = desc.col_off[3];
        out_orig_n   = desc.orig_n[3];
        out_local_rt = g_rt - desc.rt_end[2];
    }
}

// In-CTA cooperative BF16 -> s_u -> FWHT-128 -> BF16 prep into shared memory `s_xrot`.
// 0-ULP bit-identical to `utq_prep_dense_bf16_kernel`, eliminates separate prep kernel launch!
template <int NWARPS>
__device__ __forceinline__ void utq_prep_dense_smem_bf16(
    const uint16_t* __restrict__ X_raw_bf16, // [b_actual, orig_k]
    const uint32_t* __restrict__ su_bits,    // [pad_k / 32]
    __nv_bfloat16*  __restrict__ s_xrot,     // [b_actual, pad_k] in SMEM
    uint32_t orig_k, uint32_t pad_k, uint32_t b_actual,
    uint32_t warp, uint32_t lane, uint32_t first_block = 0u, uint32_t end_block = 0u
) {
    const uint32_t n_b128      = pad_k >> 7;
    const uint32_t total_warps = end_block ? end_block : b_actual * n_b128;
    for (uint32_t gw = first_block + warp; gw < total_warps; gw += static_cast<uint32_t>(NWARPS)) {
        const uint32_t row  = b_actual == 1u ? 0u : gw / n_b128;
        const uint32_t blk  = gw - row * n_b128;
        const uint32_t col0 = (blk << 7) + (lane << 2);
        const uint16_t* x_row = X_raw_bf16 + static_cast<size_t>(row) * orig_k;
        float4 v;
        if (orig_k == pad_k || col0 + 4u <= orig_k) {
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
        } else {
            v.x = (col0 + 0u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 0u)) << 16) : 0.0f;
            v.y = (col0 + 1u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 1u)) << 16) : 0.0f;
            v.z = (col0 + 2u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 2u)) << 16) : 0.0f;
            v.w = (col0 + 3u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 3u)) << 16) : 0.0f;
        }
        utq_apply_su4(v, su_bits, static_cast<int>(blk), static_cast<int>(lane));
        utq_fwht128_warp(v, static_cast<int>(lane));
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(s_xrot) + ((row * pad_k + col0) >> 1);
        out2[0] = __floats2bfloat162_rn(v.x, v.y);
        out2[1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

// In-CTA cooperative FP32 -> s_u -> FWHT-128 -> BF16 prep for one MoE slot into SMEM `s_xrot`.
template <int NWARPS>
__device__ __forceinline__ void utq_prep_f32_row_smem_bf16(
    const float*    __restrict__ x_row,   // [K] FP32 (16B aligned)
    const uint32_t* __restrict__ su_bits, // [K / 32]
    __nv_bfloat16*  __restrict__ s_xrot,  // [K] BF16 in SMEM
    uint32_t K, uint32_t warp, uint32_t lane
) {
    const uint32_t n_b128 = K >> 7;
    const float4* x4      = reinterpret_cast<const float4*>(x_row);
    for (uint32_t blk = warp; blk < n_b128; blk += static_cast<uint32_t>(NWARPS)) {
        const uint32_t idx4 = (blk << 5) + lane;
        float4 v = __ldg(x4 + idx4);
        utq_apply_su4(v, su_bits, static_cast<int>(blk), static_cast<int>(lane));
        utq_fwht128_warp(v, static_cast<int>(lane));
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(s_xrot) + (idx4 << 1);
        out2[0] = __floats2bfloat162_rn(v.x, v.y);
        out2[1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

// On SM 12.x, give the two-row single-token path enough registers to keep
// both packed words and the unpacked lookups live across independent FMAs.
// Retain the existing launch bounds for other targets and smaller codebooks.
template <uint32_t RATE_X2>
static constexpr int utq_decode_min_blocks =
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
    RATE_X2 >= 8u ? 3 : 4;
#else
    4;
#endif

// Roofline Fused Dense Decode Kernel (B_TOK in {1, 2, 4, 8}, 8 warps/CTA, RPT=2 row-tiles = 64 rows/CTA).
// - Reuses X_rot LDG.128/LDS.128 + BF16->FP32 unpack across 2 independent row-tiles (2x activation reuse + 2x MLP!)
// - B_TOK == 1 supports optional in-CTA BF16->s_u->FWHT128 prep in dynamically sized SMEM.
// - B_TOK in {2, 4, 8} preserves exact 0-ULP summation order to B_TOK == 1 with uint4 LDG.128 + double-buffered weights.
// - split_k == 1: single-pass direct BF16 strided write with orig_n crop (zero partial traffic!)
// - split_k >  1: deterministic FP32 partial write -> utq_dense_splitk_reduce_bf16_kernel
template <uint32_t CB_ID, uint32_t RATE_X2, int B_TOK, bool FUSE_PREP = false>
__global__ void __launch_bounds__(256, (B_TOK >= 8 ? 2 : B_TOK >= 4 ? 3 :
                                        B_TOK == 1 ? utq_decode_min_blocks<RATE_X2> : 4))
utq_dense_decode_bf16_kernel(
    UtqFusedDenseDesc                 desc,
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [B_actual, K] (unused if FUSE_PREP)
    float*               __restrict__ d_part,     // [split_k, B_actual, total_N] (unused if split_k == 1)
    uint16_t*            __restrict__ Y_bf16,     // [B_actual, out_stride] (unused if split_k > 1)
    const int8_t*        __restrict__ d_lut_i8,
    int B_actual, int split_k,
    const uint16_t*      __restrict__ X_raw_bf16 = nullptr,
    const uint32_t*      __restrict__ su_bits    = nullptr,
    uint32_t                          orig_k     = 0u
) {
    static_assert(B_TOK == 1 || B_TOK == 2 || B_TOK == 4 || B_TOK == 8, "utq_dense_decode_bf16_kernel targets B_TOK in {1, 2, 4, 8}");
    static_assert(!FUSE_PREP || B_TOK == 1, "FUSE_PREP is only supported for B_TOK == 1");
    constexpr int      NWARPS        = 8;

    const uint32_t g_rt0 = static_cast<uint32_t>(blockIdx.x) * 2u;
    const uint32_t sk    = static_cast<uint32_t>(blockIdx.z);
    if (g_rt0 >= desc.total_n_rt) return;
    const uint32_t g_rt1  = g_rt0 + 1u;
    const bool     has_r1 = (g_rt1 < desc.total_n_rt);

    __shared__ UtqLutSmem<CB_ID> s_lut;
    // Keep the reduction separate so warps can publish results without a reuse barrier.
    extern __shared__ uint4 xrot_vec[];
    __shared__ alignas(16) float s_warp_acc[NWARPS][2][B_TOK][32];

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t K       = desc.K;
    const int      n_cb    = static_cast<int>(K >> 3);
    const int      sk_tot  = (split_k > 1) ? split_k : 1;
    const int      cb_per  = (n_cb + sk_tot - 1) / sk_tot;
    const int      cb0     = static_cast<int>(sk) * cb_per;
    const int      cb1     = (cb0 + cb_per < n_cb) ? (cb0 + cb_per) : n_cb;

    s_lut.load(d_lut_i8, tid);
    if constexpr (FUSE_PREP) {
        // Each split needs only the FWHT-128 blocks intersecting its 8-column tiles.
        // Non-aligned splits both transform the boundary block in full.
        utq_prep_dense_smem_bf16<NWARPS>(
            X_raw_bf16, su_bits, reinterpret_cast<__nv_bfloat16*>(xrot_vec), orig_k, K, 1u,
            warp, lane, uint32_t(cb0) >> 4, (uint32_t(cb1) + 15u) >> 4);
    }
    __syncthreads();

    const uint32_t* proj_words0 = nullptr;
    const uint32_t* proj_words1 = nullptr;
    uint32_t local_rt0 = 0u, local_rt1 = 0u;
    utq_resolve_fused_words(desc, g_rt0, proj_words0, local_rt0);
    utq_resolve_fused_words(desc, has_r1 ? g_rt1 : g_rt0, proj_words1, local_rt1);

    const int cb_cnt   = (cb1 > cb0) ? (cb1 - cb0) : 0;
    const int cb_per_w = (cb_cnt + NWARPS - 1) / NWARPS;
    const int w_cb0    = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1    = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float acc0[2];
    float acc1[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    if (w_cb0 < w_cb1) {
        const int    w_h0       = w_cb0 >> 2;
        const int    w_h1       = (w_cb1 + 3) >> 2;
        const size_t n_grp      = static_cast<size_t>(K >> 6);
        const uint32_t* w_base0 = proj_words0 + static_cast<size_t>(local_rt0) * n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;
        const uint32_t* w_base1 = proj_words1 + static_cast<size_t>(local_rt1) * n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;

        auto accum_subtile = [&](int cb_idx, const uint32_t (&st0)[8], const uint32_t (&st1)[8]) {
            const size_t k0 = static_cast<size_t>(cb_idx) << 3;
            if constexpr (B_TOK == 1) {
                uint4 xp;
                if constexpr (FUSE_PREP) {
                    xp = xrot_vec[cb_idx];
                } else {
                    xp = __ldg(reinterpret_cast<const uint4*>(X_rot_bf16 + k0));
                }
                const float x0 = __uint_as_float(xp.x << 16);
                const float x1 = __uint_as_float(xp.x & 0xFFFF0000u);
                const float x2 = __uint_as_float(xp.y << 16);
                const float x3 = __uint_as_float(xp.y & 0xFFFF0000u);
                const float x4 = __uint_as_float(xp.z << 16);
                const float x5 = __uint_as_float(xp.z & 0xFFFF0000u);
                const float x6 = __uint_as_float(xp.w << 16);
                const float x7 = __uint_as_float(xp.w & 0xFFFF0000u);

                acc0[0] = fmaf(s_lut.lookup_i8_f32(st0[0]), x0, acc0[0]);
                acc1[0] = fmaf(s_lut.lookup_i8_f32(st0[1]), x1, acc1[0]);
                acc0[0] = fmaf(s_lut.lookup_i8_f32(st0[2]), x2, acc0[0]);
                acc1[0] = fmaf(s_lut.lookup_i8_f32(st0[3]), x3, acc1[0]);
                acc0[0] = fmaf(s_lut.lookup_i8_f32(st0[4]), x4, acc0[0]);
                acc1[0] = fmaf(s_lut.lookup_i8_f32(st0[5]), x5, acc1[0]);
                acc0[0] = fmaf(s_lut.lookup_i8_f32(st0[6]), x6, acc0[0]);
                acc1[0] = fmaf(s_lut.lookup_i8_f32(st0[7]), x7, acc1[0]);

                acc0[1] = fmaf(s_lut.lookup_i8_f32(st1[0]), x0, acc0[1]);
                acc1[1] = fmaf(s_lut.lookup_i8_f32(st1[1]), x1, acc1[1]);
                acc0[1] = fmaf(s_lut.lookup_i8_f32(st1[2]), x2, acc0[1]);
                acc1[1] = fmaf(s_lut.lookup_i8_f32(st1[3]), x3, acc1[1]);
                acc0[1] = fmaf(s_lut.lookup_i8_f32(st1[4]), x4, acc0[1]);
                acc1[1] = fmaf(s_lut.lookup_i8_f32(st1[5]), x5, acc1[1]);
                acc0[1] = fmaf(s_lut.lookup_i8_f32(st1[6]), x6, acc0[1]);
                acc1[1] = fmaf(s_lut.lookup_i8_f32(st1[7]), x7, acc1[1]);
            }
        };

        auto accum_half_pair = [&](int h_idx,
                                   const UtqLmHalf<RATE_X2>& hd0,
                                   const UtqLmHalf<RATE_X2>& hd1) {
            const uint32_t half = static_cast<uint32_t>(h_idx) & 1u;
            const int cb_base   = h_idx << 2;
            uint32_t st0[8], st1[8];
            if (cb_base >= w_cb0 && cb_base + 4 <= w_cb1) {
                hd0.template unpack<0u>(half, lane, st0); hd1.template unpack<0u>(half, lane, st1); accum_subtile(cb_base + 0, st0, st1);
                hd0.template unpack<1u>(half, lane, st0); hd1.template unpack<1u>(half, lane, st1); accum_subtile(cb_base + 1, st0, st1);
                hd0.template unpack<2u>(half, lane, st0); hd1.template unpack<2u>(half, lane, st1); accum_subtile(cb_base + 2, st0, st1);
                hd0.template unpack<3u>(half, lane, st0); hd1.template unpack<3u>(half, lane, st1); accum_subtile(cb_base + 3, st0, st1);
            } else {
                if (cb_base + 0 >= w_cb0 && cb_base + 0 < w_cb1) { hd0.template unpack<0u>(half, lane, st0); hd1.template unpack<0u>(half, lane, st1); accum_subtile(cb_base + 0, st0, st1); }
                if (cb_base + 1 >= w_cb0 && cb_base + 1 < w_cb1) { hd0.template unpack<1u>(half, lane, st0); hd1.template unpack<1u>(half, lane, st1); accum_subtile(cb_base + 1, st0, st1); }
                if (cb_base + 2 >= w_cb0 && cb_base + 2 < w_cb1) { hd0.template unpack<2u>(half, lane, st0); hd1.template unpack<2u>(half, lane, st1); accum_subtile(cb_base + 2, st0, st1); }
                if (cb_base + 3 >= w_cb0 && cb_base + 3 < w_cb1) { hd0.template unpack<3u>(half, lane, st0); hd1.template unpack<3u>(half, lane, st1); accum_subtile(cb_base + 3, st0, st1); }
            }
        };

        if constexpr (B_TOK == 1 && RATE_X2 <= 10u) {
            // Double-buffered 4-tile half-group pipeline across BOTH row-tiles (8 tiles in flight, 0B spills!)
            // Note: UtqLmHalf<10> has N_REGS == 5 (identical to RATE_X2 == 9).
            auto cur0 = UtqLmHalf<RATE_X2>::load(w_base0, w_h0, lane);
            auto cur1 = UtqLmHalf<RATE_X2>::load(w_base1, w_h0, lane);
            for (int h = w_h0; h < w_h1; ++h) {
                UtqLmHalf<RATE_X2> nxt0 = UtqLmHalf<RATE_X2>::zero();
                UtqLmHalf<RATE_X2> nxt1 = UtqLmHalf<RATE_X2>::zero();
                if (h + 1 < w_h1) {
                    nxt0 = UtqLmHalf<RATE_X2>::load(w_base0, h + 1, lane);
                    nxt1 = UtqLmHalf<RATE_X2>::load(w_base1, h + 1, lane);
                }
                accum_half_pair(h, cur0, cur1);
                cur0 = nxt0;
                cur1 = nxt1;
            }
        } else if constexpr (B_TOK == 1) {
            // The additional prefix words at 5.5 and 6 bpw favor single buffering.
            for (int h = w_h0; h < w_h1; ++h) {
                const auto cur0 = UtqLmHalf<RATE_X2>::load(w_base0, h, lane);
                const auto cur1 = UtqLmHalf<RATE_X2>::load(w_base1, h, lane);
                accum_half_pair(h, cur0, cur1);
            }
        } else {
            // B_TOK in {2, 4, 8}: non-unrolled r=0,1 outer pass with exact dual even/odd accumulators,
            // uint4 (LDG.128) vectorized activation loads, and double-buffered UtqLmHalf prefetch
            // -> 0-ULP bit-identical summation order to B_TOK == 1 and 0B spills across sm_80..sm_120a!
            constexpr uint32_t k_odd = (RATE_X2 + 1u) >> 1;
            #pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                const uint32_t* w_b = (r == 0) ? w_base0 : w_base1;
                float a_ev[B_TOK];
                float a_od[B_TOK];
                #pragma unroll
                for (int b = 0; b < B_TOK; ++b) {
                    a_ev[b] = 0.0f;
                    a_od[b] = 0.0f;
                }
                auto dot_tile = [&](int cb_idx, uint32_t lo32, uint64_t hi32) {
                    const float w0 = s_lut.lookup_i8_f32(utq_ext16<0u>(lo32, hi32));
                    const float w1 = s_lut.lookup_i8_f32(utq_ext16<k_odd>(lo32, hi32));
                    const float w2 = s_lut.lookup_i8_f32(utq_ext16<RATE_X2>(lo32, hi32));
                    const float w3 = s_lut.lookup_i8_f32(utq_ext16<RATE_X2 + k_odd>(lo32, hi32));
                    const float w4 = s_lut.lookup_i8_f32(utq_ext16<2u * RATE_X2>(lo32, hi32));
                    const float w5 = s_lut.lookup_i8_f32(utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32));
                    const float w6 = s_lut.lookup_i8_f32(utq_ext16<3u * RATE_X2>(lo32, hi32));
                    const float w7 = s_lut.lookup_i8_f32(utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32));
                    const size_t k0 = static_cast<size_t>(cb_idx) << 3;
                    #pragma unroll
                    for (int b = 0; b < B_TOK; ++b) {
                        if (b < B_actual) {
                            const uint4 xp = __ldg(reinterpret_cast<const uint4*>(
                                X_rot_bf16 + static_cast<size_t>(b) * K + k0));
                            a_ev[b] = fmaf(w0, __uint_as_float(xp.x << 16),         a_ev[b]);
                            a_od[b] = fmaf(w1, __uint_as_float(xp.x & 0xFFFF0000u), a_od[b]);
                            a_ev[b] = fmaf(w2, __uint_as_float(xp.y << 16),         a_ev[b]);
                            a_od[b] = fmaf(w3, __uint_as_float(xp.y & 0xFFFF0000u), a_od[b]);
                            a_ev[b] = fmaf(w4, __uint_as_float(xp.z << 16),         a_ev[b]);
                            a_od[b] = fmaf(w5, __uint_as_float(xp.z & 0xFFFF0000u), a_od[b]);
                            a_ev[b] = fmaf(w6, __uint_as_float(xp.w << 16),         a_ev[b]);
                            a_od[b] = fmaf(w7, __uint_as_float(xp.w & 0xFFFF0000u), a_od[b]);
                        }
                    }
                };
                auto accum_half = [&](int h_idx, const UtqLmHalf<RATE_X2>& hd) {
                    const uint32_t half = static_cast<uint32_t>(h_idx) & 1u;
                    const int cb_base   = h_idx << 2;
                    uint32_t lo32; uint64_t hi32;
                    if (cb_base >= w_cb0 && cb_base + 4 <= w_cb1) {
                        hd.template unpack_lo_hi<0u>(half, lane, lo32, hi32); dot_tile(cb_base + 0, lo32, hi32);
                        hd.template unpack_lo_hi<1u>(half, lane, lo32, hi32); dot_tile(cb_base + 1, lo32, hi32);
                        hd.template unpack_lo_hi<2u>(half, lane, lo32, hi32); dot_tile(cb_base + 2, lo32, hi32);
                        hd.template unpack_lo_hi<3u>(half, lane, lo32, hi32); dot_tile(cb_base + 3, lo32, hi32);
                    } else {
                        if (cb_base + 0 >= w_cb0 && cb_base + 0 < w_cb1) { hd.template unpack_lo_hi<0u>(half, lane, lo32, hi32); dot_tile(cb_base + 0, lo32, hi32); }
                        if (cb_base + 1 >= w_cb0 && cb_base + 1 < w_cb1) { hd.template unpack_lo_hi<1u>(half, lane, lo32, hi32); dot_tile(cb_base + 1, lo32, hi32); }
                        if (cb_base + 2 >= w_cb0 && cb_base + 2 < w_cb1) { hd.template unpack_lo_hi<2u>(half, lane, lo32, hi32); dot_tile(cb_base + 2, lo32, hi32); }
                        if (cb_base + 3 >= w_cb0 && cb_base + 3 < w_cb1) { hd.template unpack_lo_hi<3u>(half, lane, lo32, hi32); dot_tile(cb_base + 3, lo32, hi32); }
                    }
                };
                // Single-buffer 5.0 bpw at B_TOK == 8 to stay within the 128-reg launch-bounds cap (0B spills on sm_120/sm_121).
                if constexpr (RATE_X2 <= (B_TOK >= 8 ? 9u : 10u)) {
                    auto cur = UtqLmHalf<RATE_X2>::load(w_b, w_h0, lane);
                    for (int h = w_h0; h < w_h1; ++h) {
                        UtqLmHalf<RATE_X2> nxt = UtqLmHalf<RATE_X2>::zero();
                        if (h + 1 < w_h1) nxt = UtqLmHalf<RATE_X2>::load(w_b, h + 1, lane);
                        accum_half(h, cur);
                        cur = nxt;
                    }
                } else {
                    for (int h = w_h0; h < w_h1; ++h) {
                        const auto cur = UtqLmHalf<RATE_X2>::load(w_b, h, lane);
                        accum_half(h, cur);
                    }
                }
                #pragma unroll
                for (int b = 0; b < B_TOK; ++b) {
                    if (b < B_actual) s_warp_acc[warp][r][b][lane] = a_ev[b] + a_od[b];
                }
            }
        }
    } else if constexpr (B_TOK > 1) {
        #pragma unroll
        for (int b = 0; b < B_TOK; ++b) {
            if (b < B_actual) {
                s_warp_acc[warp][0][b][lane] = 0.0f;
                s_warp_acc[warp][1][b][lane] = 0.0f;
            }
        }
    }

    if constexpr (B_TOK == 1) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (0 < B_actual) {
                s_warp_acc[warp][r][0][lane] = acc0[r] + acc1[r];
            }
        }
    }
    __syncthreads();

    if (warp < 2u) {
        const uint32_t r    = warp;
        const uint32_t g_rt = g_rt0 + r;
        if (g_rt < desc.total_n_rt) {
            if (sk_tot == 1) {
                const float* proj_srow = nullptr;
                uint32_t proj_col = 0u, proj_orign = 0u, ep_local_rt = 0u;
                utq_resolve_fused_epilogue(desc, g_rt, proj_srow, proj_col, proj_orign, ep_local_rt);
                const uint32_t local_row = ep_local_rt * 32u + lane;
                if (local_row < proj_orign) {
                    const float sc = __ldg(proj_srow + local_row);
                    const uint32_t out_col = proj_col + local_row;
                    #pragma unroll
                    for (int b = 0; b < B_TOK; ++b) {
                        if (b < B_actual) {
                            const float s0 = (s_warp_acc[0][r][b][lane] + s_warp_acc[1][r][b][lane]) +
                                             (s_warp_acc[2][r][b][lane] + s_warp_acc[3][r][b][lane]);
                            const float s1 = (s_warp_acc[4][r][b][lane] + s_warp_acc[5][r][b][lane]) +
                                             (s_warp_acc[6][r][b][lane] + s_warp_acc[7][r][b][lane]);
                            const __nv_bfloat16 bv = __float2bfloat16_rn(((s0 + s1) * LUT_UNIT_SCALE) * sc);
                            uint16_t raw_b;
                            memcpy(&raw_b, &bv, 2);
                            Y_bf16[static_cast<size_t>(b) * desc.out_stride + out_col] = raw_b;
                        }
                    }
                }
            } else {
                const uint32_t total_N = desc.total_n_rt * 32u;
                const uint32_t g_row   = g_rt * 32u + lane;
                const size_t plane_stride = static_cast<size_t>(B_actual) * total_N;
                #pragma unroll
                for (int b = 0; b < B_TOK; ++b) {
                    if (b < B_actual) {
                        const float s0 = (s_warp_acc[0][r][b][lane] + s_warp_acc[1][r][b][lane]) +
                                         (s_warp_acc[2][r][b][lane] + s_warp_acc[3][r][b][lane]);
                        const float s1 = (s_warp_acc[4][r][b][lane] + s_warp_acc[5][r][b][lane]) +
                                         (s_warp_acc[6][r][b][lane] + s_warp_acc[7][r][b][lane]);
                        d_part[static_cast<size_t>(sk) * plane_stride +
                               static_cast<size_t>(b) * total_N + g_row] = s0 + s1;
                    }
                }
            }
        }
    }
}

// Roofline Transposed Split-K BF16 Tensor Core Batched Decode Kernel (B_MMA in {8, 16, 32}).
// - Computes Y^T = W * X^T via mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   (W 32x16 as A, X_rot 16xB_MMA as B -> 0% padding at M=8/16/32, W NEVER written to DRAM!)
// - Zero __syncthreads() in K-loop: 0-way bank-conflict per-warp s_w[4][32][12] (6 KB unioned with s_acc)
// - Exact d_lut_bf16 (2^-7 baked in, zero I2F, BF16 Tensor Core rounding within SPEC L2 2e-2 of decode)
template <uint32_t CB_ID, uint32_t RATE_X2, int B_MMA, bool FUSE_PREP = false>
__global__ void __launch_bounds__(128, (B_MMA == 32) ? 5 : 6) utq_dense_tc_decode_bf16_kernel(
    UtqFusedDenseDesc                 desc,
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [B_actual, K] (unused if FUSE_PREP)
    float*               __restrict__ d_part,     // [split_k, B_actual, total_N] (unused if split_k == 1)
    uint16_t*            __restrict__ Y_bf16,     // [B_actual, out_stride] (unused if split_k > 1)
    const uint16_t*      __restrict__ d_lut_bf16,
    int B_actual, int split_k,
    const uint16_t*      __restrict__ X_raw_bf16 = nullptr,
    const uint32_t*      __restrict__ su_bits    = nullptr,
    uint32_t                          orig_k     = 0u
) {
    static_assert(B_MMA == 8 || B_MMA == 16 || B_MMA == 32, "B_MMA must be 8, 16, or 32");
    static_assert(!FUSE_PREP || B_MMA == 8, "FUSE_PREP is only supported for B_MMA == 8");
    constexpr int      NB            = B_MMA / 8;
    constexpr uint32_t SMEM_XROT_CAP = FUSE_PREP ? 2048u : 1u; // 4KB only when FUSE_PREP, 0 overhead otherwise!

    const uint32_t g_rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sk   = static_cast<uint32_t>(blockIdx.z);
    if (g_rt >= desc.total_n_rt) return;

    __shared__ UtqLutBf16Smem<CB_ID> s_lut;
    __shared__ alignas(16) __nv_bfloat16 s_xrot[SMEM_XROT_CAP];
    __shared__ union {
        alignas(16) uint32_t s_w[4][32][12];   // 6144B, 0-way conflict for STS.128 & LDS.32
        alignas(16) float    s_acc[4][8][32];  // 4096B reused per 8-token slice at epilogue
    } smem;

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t tg   = lane & 3u;

    s_lut.load(d_lut_bf16, tid);
    if constexpr (FUSE_PREP) {
        utq_prep_dense_smem_bf16<4>(
            X_raw_bf16, su_bits, s_xrot, orig_k, desc.K, static_cast<uint32_t>(B_actual), warp, lane);
    }
    __syncthreads();

    const uint32_t* proj_words = nullptr;
    uint32_t local_rt = 0u;
    utq_resolve_fused_words(desc, g_rt, proj_words, local_rt);

    const uint32_t K       = desc.K;
    const int      n_k16   = static_cast<int>(K >> 4);
    const int      sk_tot  = (split_k > 1) ? split_k : 1;
    const int      k16_per = (n_k16 + sk_tot - 1) / sk_tot;
    const int      k0      = static_cast<int>(sk) * k16_per;
    const int      k1      = (k0 + k16_per < n_k16) ? (k0 + k16_per) : n_k16;

    const int k_cnt   = (k1 > k0) ? (k1 - k0) : 0;
    const int per_w   = (k_cnt + 3) >> 2;
    const int w_k0    = k0 + static_cast<int>(warp) * per_w;
    const int w_k1    = (w_k0 + per_w < k1) ? (w_k0 + per_w) : k1;

    float acc[2][NB][4];
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        #pragma unroll
        for (int bh = 0; bh < NB; ++bh) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[rh][bh][c] = 0.0f;
        }
    }

    if (w_k0 < w_k1) {
        const int    w_h0      = w_k0 >> 1;
        const int    w_h1      = (w_k1 + 1) >> 1;
        const size_t n_grp     = static_cast<size_t>(K >> 6);
        const uint32_t* w_base = proj_words + static_cast<size_t>(local_rt) * n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;

        auto dec_u4 = [&](uint32_t lo32, uint64_t hi32) -> uint4 {
            constexpr uint32_t k_odd = (RATE_X2 + 1u) >> 1;
            const uint32_t p0 = static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<0u>(lo32, hi32))) |
                                (static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<k_odd>(lo32, hi32))) << 16);
            const uint32_t p1 = static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<RATE_X2>(lo32, hi32))) |
                                (static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<RATE_X2 + k_odd>(lo32, hi32))) << 16);
            const uint32_t p2 = static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<2u * RATE_X2>(lo32, hi32))) |
                                (static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32))) << 16);
            const uint32_t p3 = static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<3u * RATE_X2>(lo32, hi32))) |
                                (static_cast<uint32_t>(s_lut.lookup_bf16(utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32))) << 16);
            return make_uint4(p0, p1, p2, p3);
        };

        auto step_k16 = [&](int k16, uint32_t lo0, uint64_t hi0, uint32_t lo1, uint64_t hi1) {
            *reinterpret_cast<uint4*>(&smem.s_w[warp][lane][0]) = dec_u4(lo0, hi0);
            *reinterpret_cast<uint4*>(&smem.s_w[warp][lane][4]) = dec_u4(lo1, hi1);
            __syncwarp();

            const size_t k_off = static_cast<size_t>(k16) * 16u;
            if constexpr (B_MMA <= 16) {
                const uint32_t a0_0 = smem.s_w[warp][g][tg];
                const uint32_t a1_0 = smem.s_w[warp][g + 8u][tg];
                const uint32_t a2_0 = smem.s_w[warp][g][4u + tg];
                const uint32_t a3_0 = smem.s_w[warp][g + 8u][4u + tg];
                const uint32_t a0_1 = smem.s_w[warp][16u + g][tg];
                const uint32_t a1_1 = smem.s_w[warp][24u + g][tg];
                const uint32_t a2_1 = smem.s_w[warp][16u + g][4u + tg];
                const uint32_t a3_1 = smem.s_w[warp][24u + g][4u + tg];
                #pragma unroll
                for (int bh = 0; bh < NB; ++bh) {
                    const int tok = bh * 8 + static_cast<int>(g);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok < B_actual) {
                        const size_t x_off = static_cast<size_t>(tok) * K + k_off;
                        if constexpr (FUSE_PREP) {
                            const uint32_t* xp = reinterpret_cast<const uint32_t*>(s_xrot + x_off);
                            b0 = xp[tg];
                            b1 = xp[4u + tg];
                        } else {
                            const uint32_t* xp = reinterpret_cast<const uint32_t*>(X_rot_bf16 + x_off);
                            b0 = __ldg(xp + tg);
                            b1 = __ldg(xp + 4u + tg);
                        }
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0][bh][0]), "+f"(acc[0][bh][1]), "+f"(acc[0][bh][2]), "+f"(acc[0][bh][3])
                        : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0), "r"(b0), "r"(b1)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[1][bh][0]), "+f"(acc[1][bh][1]), "+f"(acc[1][bh][2]), "+f"(acc[1][bh][3])
                        : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1), "r"(b0), "r"(b1)
                    );
                }
            } else {
                // B_MMA == 32: process one 16-row half at a time to keep live A regs at 4 (0B spills across sm_80..sm_120!)
                #pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const uint32_t rb = static_cast<uint32_t>(rh) * 16u + g;
                    const uint32_t a0 = smem.s_w[warp][rb][tg];
                    const uint32_t a1 = smem.s_w[warp][rb + 8u][tg];
                    const uint32_t a2 = smem.s_w[warp][rb][4u + tg];
                    const uint32_t a3 = smem.s_w[warp][rb + 8u][4u + tg];
                    #pragma unroll
                    for (int bh = 0; bh < NB; ++bh) {
                        const int tok = bh * 8 + static_cast<int>(g);
                        uint32_t b0 = 0u, b1 = 0u;
                        if (tok < B_actual) {
                            const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                                X_rot_bf16 + static_cast<size_t>(tok) * K + k_off);
                            b0 = __ldg(xp + tg);
                            b1 = __ldg(xp + 4u + tg);
                        }
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[rh][bh][0]), "+f"(acc[rh][bh][1]), "+f"(acc[rh][bh][2]), "+f"(acc[rh][bh][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                }
            }
            __syncwarp();
        };

        auto step_half = [&](int h_idx, const UtqLmHalf<RATE_X2>& hd) {
            const uint32_t half = static_cast<uint32_t>(h_idx) & 1u;
            const int k16_base  = h_idx << 1;
            uint32_t lo0, lo1; uint64_t hi0, hi1;
            if (k16_base >= w_k0 && k16_base + 2 <= w_k1) {
                hd.template unpack_lo_hi<0u>(half, lane, lo0, hi0);
                hd.template unpack_lo_hi<1u>(half, lane, lo1, hi1);
                step_k16(k16_base, lo0, hi0, lo1, hi1);
                hd.template unpack_lo_hi<2u>(half, lane, lo0, hi0);
                hd.template unpack_lo_hi<3u>(half, lane, lo1, hi1);
                step_k16(k16_base + 1, lo0, hi0, lo1, hi1);
            } else {
                if (k16_base >= w_k0 && k16_base < w_k1) {
                    hd.template unpack_lo_hi<0u>(half, lane, lo0, hi0);
                    hd.template unpack_lo_hi<1u>(half, lane, lo1, hi1);
                    step_k16(k16_base, lo0, hi0, lo1, hi1);
                }
                if (k16_base + 1 >= w_k0 && k16_base + 1 < w_k1) {
                    hd.template unpack_lo_hi<2u>(half, lane, lo0, hi0);
                    hd.template unpack_lo_hi<3u>(half, lane, lo1, hi1);
                    step_k16(k16_base + 1, lo0, hi0, lo1, hi1);
                }
            }
        };

        if constexpr (B_MMA <= 16) {
            auto cur = UtqLmHalf<RATE_X2>::load(w_base, w_h0, lane);
            for (int h = w_h0; h < w_h1; ++h) {
                UtqLmHalf<RATE_X2> nxt = UtqLmHalf<RATE_X2>::zero();
                if (h + 1 < w_h1) nxt = UtqLmHalf<RATE_X2>::load(w_base, h + 1, lane);
                step_half(h, cur);
                cur = nxt;
            }
        } else {
            // B_MMA == 32: zero-carryover coalesced per-tile lane-major loads keep <= 96 regs (0B spills across sm_80..sm_120!)
            for (int k16 = w_k0; k16 < w_k1; ++k16) {
                uint32_t lo0, lo1; uint64_t hi0, hi1;
                utq_lm_tile_lo_hi<RATE_X2>(w_base, k16 * 2,     lane, lo0, hi0);
                utq_lm_tile_lo_hi<RATE_X2>(w_base, k16 * 2 + 1, lane, lo1, hi1);
                step_k16(k16, lo0, hi0, lo1, hi1);
            }
        }
    }

    const float* proj_srow = nullptr;
    uint32_t proj_col = 0u, proj_orign = 0u, ep_local_rt = 0u;
    float sc = 0.0f;
    uint32_t local_row = 0u;
    if (warp == 0u && sk_tot == 1) {
        utq_resolve_fused_epilogue(desc, g_rt, proj_srow, proj_col, proj_orign, ep_local_rt);
        local_row = ep_local_rt * 32u + lane;
        if (local_row < proj_orign) {
            sc = __ldg(proj_srow + local_row);
        }
    }
    const uint32_t total_N      = desc.total_n_rt * 32u;
    const uint32_t g_row        = g_rt * 32u + lane;
    const size_t   plane_stride = static_cast<size_t>(B_actual) * total_N;

    #pragma unroll
    for (int bh = 0; bh < NB; ++bh) {
        __syncthreads();
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const uint32_t r0 = rh * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const uint32_t b0 = tg * 2u;
            const uint32_t b1 = b0 + 1u;
            smem.s_acc[warp][b0][r0] = acc[rh][bh][0];
            smem.s_acc[warp][b1][r0] = acc[rh][bh][1];
            smem.s_acc[warp][b0][r1] = acc[rh][bh][2];
            smem.s_acc[warp][b1][r1] = acc[rh][bh][3];
        }
        __syncthreads();
        if (warp == 0u) {
            if (sk_tot == 1) {
                if (local_row < proj_orign) {
                    const uint32_t out_col = proj_col + local_row;
                    #pragma unroll
                    for (int bl = 0; bl < 8; ++bl) {
                        const int b = bh * 8 + bl;
                        if (b < B_actual) {
                            const float sum = ((smem.s_acc[0][bl][lane] + smem.s_acc[1][bl][lane]) +
                                                smem.s_acc[2][bl][lane]) + smem.s_acc[3][bl][lane];
                            const __nv_bfloat16 bv = __float2bfloat16_rn(sum * sc);
                            uint16_t raw_b;
                            memcpy(&raw_b, &bv, 2);
                            Y_bf16[static_cast<size_t>(b) * desc.out_stride + out_col] = raw_b;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int bl = 0; bl < 8; ++bl) {
                    const int b = bh * 8 + bl;
                    if (b < B_actual) {
                        const float sum = ((smem.s_acc[0][bl][lane] + smem.s_acc[1][bl][lane]) +
                                            smem.s_acc[2][bl][lane]) + smem.s_acc[3][bl][lane];
                        d_part[static_cast<size_t>(sk) * plane_stride +
                               static_cast<size_t>(b) * total_N + g_row] = sum;
                    }
                }
            }
        }
    }
}

// A fixed number of 32-column halves per warp. Stage the same rounded BF16 values
// as the general kernel and keep the even and odd FMA chains separate.
template <uint32_t R, int NH, uint32_t CB>
__device__ __forceinline__ void utq_accum_fixed(
    const uint32_t* __restrict__ src, const UtqLutSmem<CB>& lut, uint32_t lane,
    const uint4* __restrict__ rot, float& even, float& odd
) {
    UtqLmHalf<R> halves[NH];
    #pragma unroll
    for (int j = 0; j < NH; ++j) halves[j] = UtqLmHalf<R>::load(src, j, lane);
    #pragma unroll
    for (int h = 0; h < NH; ++h) {
        const auto hd = halves[h];
        auto dot = [&](auto tile) {
            constexpr unsigned T = decltype(tile)::value;
            uint32_t s[8];
            hd.template unpack<T>(h & 1u, lane, s);
            const uint4 xp = rot[h * 4 + T];
            const uint32_t x[] = {xp.x, xp.y, xp.z, xp.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                even = fmaf(lut.lookup_i8_f32(s[2 * i]), __uint_as_float(x[i] << 16), even);
                odd = fmaf(lut.lookup_i8_f32(s[2 * i + 1]), __uint_as_float(x[i] & 0xffff0000u), odd);
            }
        };
        dot(std::integral_constant<uint32_t, 0>{});
        dot(std::integral_constant<uint32_t, 1>{});
        dot(std::integral_constant<uint32_t, 2>{});
        dot(std::integral_constant<uint32_t, 3>{});
    }
}

template <uint32_t R, int NH = 4, int STEP = NH, uint32_t CB>
__device__ __forceinline__ float utq_dot_fixed(
    const uint32_t* __restrict__ words, const UtqLutSmem<CB>& lut, uint32_t blk, uint32_t lane,
    const uint4* __restrict__ rot
) {
    // Both halves share a packed group, including at odd rates. Advance by
    // whole groups so the overlapping word is never counted twice.
    static_assert(STEP % 2 == 0 && NH % STEP == 0);
    constexpr unsigned stride = UtqLmHalf<R>::GRP_STRIDE;
    const auto* src = words + blk * (NH / 2) * stride;
    float even = 0.f, odd = 0.f;
    #pragma unroll 1
    for (int h = 0; h < NH; h += STEP) {
        utq_accum_fixed<R, STEP>(src + (h / 2) * stride, lut, lane, rot + h * 4, even, odd);
    }
    return even + odd;
}

// K_TILE is the number of input columns for this CTA. A 1024-column tile
// writes a split partial. Unsliced projections finish in the first warp.
template <int K_TILE>
__global__ void __launch_bounds__(256) utq_dense_fixed_kernel(
    UtqFusedDenseDesc desc, const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ signs, float* __restrict__ partial,
    const int8_t* __restrict__ table, uint16_t* __restrict__ output
) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned rt = blockIdx.x, split = blockIdx.z;
    const unsigned blk = split * 8 + warp;
    __shared__ UtqLutSmem<2> lut;
    __shared__ uint4 rotated[K_TILE / 8];
    __shared__ float acc[8][32];
    const uint32_t* words;
    uint32_t tile;
    utq_resolve_fused_words(desc, rt, words, tile);
    const uint32_t* src = words + static_cast<size_t>(tile) * desc.K * 5;
    lut.load(table, threadIdx.x);
    auto* rot = reinterpret_cast<__nv_bfloat16*>(rotated);
    if constexpr (K_TILE == 1024) {
        utq_prep_dense_smem_bf16<1>(x + blk * 128, signs + blk * 4, rot + warp * 128, 128, 128, 1, 0, lane);
    } else {
        utq_prep_dense_smem_bf16<8>(x, signs, rot, K_TILE, K_TILE, 1, warp, lane);
    }
    __syncthreads();
    acc[warp][lane] = utq_dot_fixed<10, K_TILE / 256>(src, lut, blk, lane, rotated + warp * (K_TILE / 64));
    __syncthreads();
    if (warp == 0) {
        float sum = (acc[0][lane] + acc[1][lane]) + (acc[2][lane] + acc[3][lane]);
        sum += (acc[4][lane] + acc[5][lane]) + (acc[6][lane] + acc[7][lane]);
        if constexpr (K_TILE == 1024) {
            partial[(static_cast<size_t>(split) * desc.total_n_rt + rt) * 32 + lane] = sum;
        } else {
            const float* scales;
            uint32_t col, n, local;
            utq_resolve_fused_epilogue(desc, rt, scales, col, n, local);
            const uint32_t row = local * 32 + lane;
            if (row < n) {
                const float y = (sum * LUT_UNIT_SCALE) * __ldg(scales + row);
                output[col + row] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
            }
        }
    }
}

// One routed token, eight slots. The gate and up projections each have two
// K splits in separate planes. Down uses one. Preserve the left-to-right
// warp sum of the expert kernels, which differs from the dense reduction.
// R=0 shares one CTA-uniform router for all per-expert cb0/cb2 mixes.
// Keep at least 24 warps resident on Ampere and 16 on newer devices.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ <= 860
static constexpr int utq_moe128_min_warps = 24;
#else
static constexpr int utq_moe128_min_warps = 16;
#endif
template <bool DOWN, uint32_t R = 8u>
__global__ void __launch_bounds__(DOWN ? 128 : 256, utq_moe128_min_warps / (DOWN ? 4 : 8))
utq_moe128_kernel(
    const uint32_t* __restrict__ w, const uint32_t* __restrict__ up, const float* __restrict__ scales,
    const uint32_t* __restrict__ ids, unsigned experts, const uint16_t* __restrict__ x,
    const float* __restrict__ act, const uint32_t* __restrict__ signs, const int8_t* __restrict__ table,
    float* __restrict__ result, const uint8_t* __restrict__ expert_rate_cb = nullptr,
    const uint64_t* __restrict__ expert_word_off = nullptr, const int8_t* __restrict__ lut2 = nullptr,
    uint32_t write_oob_zero = 1u
) {
    constexpr unsigned NW = DOWN ? 4 : 8;
    constexpr unsigned N = DOWN ? 2048 : 512;
    constexpr unsigned K = DOWN ? 512 : 2048;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned rt = blockIdx.x, slot = blockIdx.y, z = blockIdx.z;
    const unsigned row = rt * 32 + lane;
    const unsigned e = ids[slot], dst = (z * 8 + slot) * N + row;
    if (e >= experts) {
        if (warp == 0 && write_oob_zero) result[dst] = 0.f;
        return;
    }
    const unsigned blk = (z & 1u) * NW + warp;
    __shared__ uint4 rotated[NW][16];
    __shared__ float acc[NW][32];
    auto* rot = reinterpret_cast<__nv_bfloat16*>(rotated[warp]);
    if constexpr (DOWN)
        utq_prep_f32_row_smem_bf16<1>(act + slot * K + blk * 128, signs + blk * 4, rot, 128, 0, lane);
    else
        utq_prep_dense_smem_bf16<1>(x + blk * 128, signs + blk * 4, rot, 128, 128, 1, 0, lane);
    const auto* weights = (!DOWN && z >= 2) ? up : w;
    auto run = [&](auto pair) {
        constexpr unsigned tag = decltype(pair)::value;
        constexpr unsigned cb = tag >> 5, rate = tag & 31u;
        constexpr size_t stride_rt = (K / 64) * UtqLmHalf<rate>::GRP_STRIDE;
        const size_t base = R == 0u ? size_t(expert_word_off[e]) : size_t(e) * (N / 32) * stride_rt;
        const auto* src = weights + base + rt * stride_rt;
        auto& lut = utq_decode_shared<UtqLutSmem<cb>>();
        lut.load((R == 0u && cb == 2u) ? lut2 : table, threadIdx.x);
        __syncthreads();
        // Keep the common boundary fully unrolled. Other mixed rates reuse
        // one group of instructions without rounding the running sums.
        constexpr int step = (R != 0u || rate == 7u || rate == 8u) ? 4 : 2;
        acc[warp][lane] = utq_dot_fixed<rate, 4, step>(src, lut, blk, lane, rotated[warp]);
    };
    if constexpr (R == 0u) {
        utq_route_pair<5u>(e, experts, expert_rate_cb, run);
    } else {
        constexpr unsigned tag = R < 8u ? R : (0x40u | R);
        run(std::integral_constant<uint32_t, tag>{});
    }
    __syncthreads();
    if (warp == 0) {
        float sum = DOWN ? acc[0][lane] : 0.0f;
        #pragma unroll
        for (unsigned i = DOWN ? 1 : 0; i < NW; ++i) sum += acc[i][lane];
        if constexpr (DOWN) sum *= __ldg(scales + size_t(e) * N + row) * LUT_UNIT_SCALE;
        result[dst] = sum;
    }
}

// One block per 64 columns. Skip invalid slots before reading their values.
static __global__ void utq_reduce8_kernel(
    const float* __restrict__ slots, const float* __restrict__ weights, const uint32_t* __restrict__ ids,
    uint16_t* __restrict__ out, unsigned experts
) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        if (ids[i] < experts) sum = fmaf(slots[i * 2048 + col], weights[i], sum);
    }
    out[col] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
}


// Deterministic Pass-2 Split-K reduction writing directly to strided BF16 output with orig_n crop.
static __global__ void __launch_bounds__(256) utq_dense_splitk_reduce_bf16_kernel(
    UtqFusedDenseDesc         desc,
    const float* __restrict__ d_part, // [split_k, B_actual, total_N]
    uint16_t*    __restrict__ Y_bf16, // [B_actual, out_stride]
    int B_actual, int split_k, float lut_scale = LUT_UNIT_SCALE
) {
    const uint32_t total_N = desc.total_n_rt * 32u;
    const uint32_t g_row   = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
                             static_cast<uint32_t>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (g_row >= total_N || b >= B_actual) return;

    const uint32_t g_rt = g_row >> 5;
    const uint32_t lane = g_row & 31u;
    const float* proj_srow = nullptr;
    uint32_t proj_col = 0u, proj_orign = 0u, local_rt = 0u;
    utq_resolve_fused_epilogue(desc, g_rt, proj_srow, proj_col, proj_orign, local_rt);

    const uint32_t local_row = local_rt * 32u + lane;
    if (local_row >= proj_orign) return;

    const size_t plane_stride = static_cast<size_t>(B_actual) * total_N;
    const size_t base_idx     = static_cast<size_t>(b) * total_N + g_row;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sum += d_part[static_cast<size_t>(sk) * plane_stride + base_idx];
    }
    const float sc = __ldg(proj_srow + local_row);
    const __nv_bfloat16 bv = __float2bfloat16_rn((sum * lut_scale) * sc);
    uint16_t raw_b;
    memcpy(&raw_b, &bv, 2);
    Y_bf16[static_cast<size_t>(b) * desc.out_stride + proj_col + local_row] = raw_b;
}

// ============================================================================
// 8. NATIVE CUDA-GRAPH CAPTURE-SAFE UTQ EMBEDDING LOOKUP (-> BF16 [M, orig_k])
//    - Decodes ONLY the requested token row `uid & 31` directly into BF16.
//    - Zero torch.unique, zero dynamic allocation, zero host synchronization.
//    - Strict warp-uniform GPU bounds guard: `raw_id < 0 || raw_id >= orig_v`
//      writes canonical BF16 qNaN (0x7FC0) and never reads out of bounds.
//    - Each warp (32 lanes) owns one 128-element Hadamard block of one token:
//      lane `lane` owns elements `blk*128 + lane*4 + {0..3}` matching
//      `utq_fwht128_warp` and `utq_apply_su4` with zero SMEM transpose.
// ============================================================================
template <uint32_t CB_ID, uint32_t RATE_X2>
__global__ void __launch_bounds__(128) utq_embed_lookup_bf16_kernel(
    const uint32_t* __restrict__ words_all, // [pad_v/32, pad_k/8, 4*RATE_X2]
    const float*    __restrict__ s_row_all, // [pad_v]
    const uint32_t* __restrict__ su_bits,   // [pad_k/32]
    const int8_t*   __restrict__ d_lut_i8,  // canonical signed int8 LUT
    const void*     __restrict__ d_ids,     // [n_tokens] int32_t or int64_t
    uint16_t*       __restrict__ out_bf16,  // [n_tokens, orig_k]
    uint32_t orig_v, uint32_t pad_k, uint32_t orig_k,
    uint32_t n_tokens, uint32_t id_is_i64
) {
    constexpr uint32_t k_odd  = (RATE_X2 + 1u) >> 1;

    __shared__ UtqLutSmem<CB_ID, true> s_lut;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    s_lut.load(d_lut_i8, tid);
    __syncthreads();

    const uint32_t n_b128      = pad_k >> 7;
    const uint32_t total_warps = n_tokens * n_b128;
    const uint32_t global_warp = static_cast<uint32_t>(blockIdx.x) * 4u + (tid >> 5);
    if (global_warp >= total_warps) return;

    const uint32_t lane = tid & 31u;
    const uint32_t tok  = global_warp / n_b128;
    const uint32_t blk  = global_warp - tok * n_b128;
    const uint32_t col0 = (blk << 7) + (lane << 2);

    const int64_t raw_id = id_is_i64
        ? __ldg(reinterpret_cast<const int64_t*>(d_ids) + tok)
        : static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(d_ids) + tok));

    uint16_t* dst_row = out_bf16 + static_cast<size_t>(tok) * orig_k;
    if (raw_id < 0 || raw_id >= static_cast<int64_t>(orig_v)) {
        constexpr uint16_t BF16_QNAN = 0x7FC0u;
        if (col0 + 4u <= orig_k && (reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u) {
            constexpr uint32_t QNAN2 = (static_cast<uint32_t>(BF16_QNAN) << 16) | BF16_QNAN;
            *reinterpret_cast<uint2*>(dst_row + col0) = make_uint2(QNAN2, QNAN2);
        } else {
            if (col0 + 0u < orig_k) dst_row[col0 + 0u] = BF16_QNAN;
            if (col0 + 1u < orig_k) dst_row[col0 + 1u] = BF16_QNAN;
            if (col0 + 2u < orig_k) dst_row[col0 + 2u] = BF16_QNAN;
            if (col0 + 3u < orig_k) dst_row[col0 + 3u] = BF16_QNAN;
        }
        return;
    }

    const uint32_t uid     = static_cast<uint32_t>(raw_id);
    const uint32_t rt      = uid >> 5;
    const uint32_t local_r = uid & 31u;
    const uint32_t n_grp   = pad_k >> 6;
    const uint32_t c_in_b  = lane >> 1; // 0..15 (8-col tile within this 128-col block)
    const uint32_t half_c  = lane & 1u; // 0 => weights 0..3, 1 => weights 4..7
    const uint32_t grp     = (blk << 1) + (c_in_b >> 3);
    const uint32_t t       = c_in_b & 7u;

    const uint32_t* gp = words_all + (static_cast<size_t>(rt) * n_grp + grp) * UtqLmHalf<RATE_X2>::GRP_STRIDE;
    uint32_t lo32; uint64_t hi32;
    utq_lm_row_lo_hi<RATE_X2>(gp, t, local_r, lo32, hi32);

    uint32_t s0, s1, s2, s3;
    if (half_c == 0u) {
        s0 = utq_ext16<0u>(lo32, hi32);
        s1 = utq_ext16<k_odd>(lo32, hi32);
        s2 = utq_ext16<RATE_X2>(lo32, hi32);
        s3 = utq_ext16<RATE_X2 + k_odd>(lo32, hi32);
    } else {
        s0 = utq_ext16<2u * RATE_X2>(lo32, hi32);
        s1 = utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32);
        s2 = utq_ext16<3u * RATE_X2>(lo32, hi32);
        s3 = utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32);
    }

    const float sc = __ldg(s_row_all + uid) * LUT_UNIT_SCALE;
    float4 v;
    v.x = s_lut.lookup_i8_f32(s0) * sc;
    v.y = s_lut.lookup_i8_f32(s1) * sc;
    v.z = s_lut.lookup_i8_f32(s2) * sc;
    v.w = s_lut.lookup_i8_f32(s3) * sc;

    // Embedding inverse transform: W_orig = (W_rot @ H128) * s_u
    utq_fwht128_warp(v, static_cast<int>(lane));
    utq_apply_su4(v, su_bits, static_cast<int>(blk), static_cast<int>(lane));

    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint32_t u0, u1;
    memcpy(&u0, &b01, 4);
    memcpy(&u1, &b23, 4);
    if (col0 + 4u <= orig_k && (reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst_row + col0) = make_uint2(u0, u1);
    } else {
        if (col0 + 0u < orig_k) dst_row[col0 + 0u] = static_cast<uint16_t>(u0 & 0xFFFFu);
        if (col0 + 1u < orig_k) dst_row[col0 + 1u] = static_cast<uint16_t>(u0 >> 16);
        if (col0 + 2u < orig_k) dst_row[col0 + 2u] = static_cast<uint16_t>(u1 & 0xFFFFu);
        if (col0 + 3u < orig_k) dst_row[col0 + 3u] = static_cast<uint16_t>(u1 >> 16);
    }
}

// ============================================================================
// 5b. CANONICAL TRELLIS -> UNROTATED BF16 DEQUANT (for compressed-resident training)
//     W_orig = (W_rot @ H128) * s_u * s_row, reading canonical [pad_n/32, pad_k/8, 4*RATE_X2]
//     zero-copy with exact `utq::lane_states_ring` bit semantics (zero shift >= 32, zero OOB).
// ============================================================================
template <uint32_t CB_ID, uint32_t RATE_X2>
__global__ void __launch_bounds__(128) utq_dequant_canonical_bf16_kernel(
    const uint32_t* __restrict__ words_all, // [pad_n/32, pad_k/8, 4*RATE_X2]
    const float*    __restrict__ s_row_all, // [pad_n]
    const uint32_t* __restrict__ su_bits,   // [pad_k/32]
    const int8_t*   __restrict__ d_lut_i8,  // canonical signed int8 LUT
    uint16_t*       __restrict__ out_bf16,  // [orig_n, orig_k]
    uint32_t pad_n, uint32_t pad_k, uint32_t orig_n, uint32_t orig_k
) {
    (void)pad_n;
    constexpr uint32_t nwords = 4u * RATE_X2;
    constexpr uint32_t k_even = RATE_X2 >> 1;
    constexpr uint32_t k_odd  = (RATE_X2 + 1u) >> 1;
    constexpr bool TWO_WORD = (RATE_X2 <= 6u);

    __shared__ UtqLutSmem<CB_ID, true> s_lut;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    s_lut.load(d_lut_i8, tid);
    __syncthreads();

    const uint32_t n_b128      = pad_k >> 7;
    const uint64_t total_warps = static_cast<uint64_t>(orig_n) * static_cast<uint64_t>(n_b128);
    const uint64_t global_warp = static_cast<uint64_t>(blockIdx.x) * 4ull + (tid >> 5);
    if (global_warp >= total_warps) return;

    const uint32_t lane    = tid & 31u;
    const uint32_t row     = static_cast<uint32_t>(global_warp / n_b128);
    const uint32_t blk     = static_cast<uint32_t>(global_warp - static_cast<uint64_t>(row) * n_b128);
    const uint32_t col0    = (blk << 7) + (lane << 2);
    const uint32_t c_in_b  = lane >> 1;
    const uint32_t half_c  = lane & 1u;
    const uint32_t cb      = (blk << 4) + c_in_b;
    const uint32_t rt      = row >> 5;
    const uint32_t local_r = row & 31u;

    const uint32_t* tw = words_all + (static_cast<size_t>(rt) * (pad_k >> 3) + cb) * nwords;
    auto ring_w = [&](uint32_t idx) -> uint32_t {
        if (idx == 0u) return __ldg(tw + (nwords - 1u));
        return (idx <= nwords) ? __ldg(tw + (idx - 1u)) : 0u;
    };

    // Decode a four-state half at a time so even an 8 bpw lane fits the window.
    const uint32_t b0 = 16u + 4u * local_r * RATE_X2 + k_even + 2u * half_c * RATE_X2;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0   = ring_w(widx);
    const uint32_t t1   = ring_w(widx + 1u);
    uint64_t bits;
    if constexpr (TWO_WORD) {
        const uint64_t lo64 = (static_cast<uint64_t>(t1) << 32) | static_cast<uint64_t>(t0);
        bits = lo64 >> off;
    } else {
        const uint32_t t2 = ring_w(widx + 2u);
        const uint32_t lo = __funnelshift_r(t0, t1, off);
        const uint32_t hi = __funnelshift_r(t1, t2, off);
        bits = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }

    const uint32_t s0 = uint32_t(bits) & 0xffffu;
    const uint32_t s1 = uint32_t(bits >> k_odd) & 0xffffu;
    const uint32_t s2 = uint32_t(bits >> RATE_X2) & 0xffffu;
    const uint32_t s3 = uint32_t(bits >> (RATE_X2 + k_odd)) & 0xffffu;

    const float sc = __ldg(s_row_all + row) * LUT_UNIT_SCALE;
    float4 v;
    v.x = s_lut.lookup_i8_f32(s0) * sc;
    v.y = s_lut.lookup_i8_f32(s1) * sc;
    v.z = s_lut.lookup_i8_f32(s2) * sc;
    v.w = s_lut.lookup_i8_f32(s3) * sc;

    utq_fwht128_warp(v, static_cast<int>(lane));
    utq_apply_su4(v, su_bits, static_cast<int>(blk), static_cast<int>(lane));

    uint16_t* dst_row = out_bf16 + static_cast<size_t>(row) * orig_k;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint32_t u0, u1;
    memcpy(&u0, &b01, 4);
    memcpy(&u1, &b23, 4);
    if (col0 + 4u <= orig_k && (reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst_row + col0) = make_uint2(u0, u1);
    } else {
        if (col0 + 0u < orig_k) dst_row[col0 + 0u] = static_cast<uint16_t>(u0 & 0xFFFFu);
        if (col0 + 1u < orig_k) dst_row[col0 + 1u] = static_cast<uint16_t>(u0 >> 16);
        if (col0 + 2u < orig_k) dst_row[col0 + 2u] = static_cast<uint16_t>(u1 & 0xFFFFu);
        if (col0 + 3u < orig_k) dst_row[col0 + 3u] = static_cast<uint16_t>(u1 >> 16);
    }
}

// ============================================================================
// 6. ROOFLINE FUSED MoE DECODE KERNELS (0-ULP deterministic, 0B spills)
//    - `utq_moe_decode_gu_swiglu_kernel`: fuses gate + up + SwiGLU epilogue into
//      1 launch (8 warps/CTA, signed UtqLutSmem, 2x X_rot reuse, shared-token
//      X_rot indexing, in-kernel OOB expert_id guard, adaptive Split-K).
//    - `utq_moe_decode_down_kernel`: 4-warp RPT=2 (64 rows/CTA) down_proj decode
//      with UtqLutSmem, 2x d_drot reuse, in-kernel OOB guard, adaptive Split-K.
// ============================================================================
// Storage is shared across mutually exclusive codebook specializations.
template <int NWARPS, int CAP>
union UtqMoeScratch {
    alignas(16) __nv_bfloat16 s_xrot[CAP];
    alignas(16) float s_warp_acc[NWARPS][2][32];
};

template <uint32_t CB_ID, uint32_t RATE_X2, bool FUSE_PREP = false>
__device__ __forceinline__ void utq_moe_decode_gu_swiglu_cta(
    const uint32_t*      __restrict__ words_gate, // [E, I/32, H/8, ...] or flat per-expert
    const float*         __restrict__ srow_gate,  // [E, I]
    const uint32_t*      __restrict__ words_up,   // [E, I/32, H/8, ...] or flat per-expert
    const float*         __restrict__ srow_up,    // [E, I]
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [n_tok, H] if x_div>1 else [n_slots, H]
    const uint32_t*      __restrict__ expert_ids, // [n_slots]
    float*               __restrict__ d_part,     // [2, split_k, n_slots, I] (unused if split_k==1)
    float*               __restrict__ d_act,      // [n_slots, I] (unused if split_k>1)
    const int8_t*        __restrict__ d_lut_i8,
    int I, int H, int E, int n_slots, int x_div, int split_k,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    const uint16_t*      __restrict__ X_raw_bf16 = nullptr,
    const uint32_t*      __restrict__ su_bits    = nullptr,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    uint32_t             write_oob_zero = 1u
) {
    constexpr int NWARPS = 8;
    constexpr uint32_t SMEM_XROT_CAP = FUSE_PREP ? 4096u : 1u;
    const int rt   = blockIdx.x;
    const int g    = blockIdx.y;
    const int sk   = blockIdx.z;
    const int n_rt = I >> 5;
    if (rt >= n_rt || g >= n_slots) return;

    auto& s_lut = utq_decode_shared<UtqLutSmem<CB_ID>>();
    auto& smem = utq_decode_shared<UtqMoeScratch<NWARPS, SMEM_XROT_CAP>>();

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t e = expert_ids[g];
    if (e >= static_cast<uint32_t>(E)) {
        if (warp == 0u && write_oob_zero != 0u) {
            const int row = rt * 32 + static_cast<int>(lane);
            if (split_k <= 1) {
                d_act[static_cast<size_t>(g) * I + row] = 0.0f;
            } else {
                const size_t plane = static_cast<size_t>(n_slots) * I;
                const size_t off   = static_cast<size_t>(sk) * plane + static_cast<size_t>(g) * I + row;
                d_part[off] = 0.0f;
                d_part[static_cast<size_t>(split_k) * plane + off] = 0.0f;
            }
        }
        return;
    }
    constexpr uint8_t WANT_TAG = static_cast<uint8_t>((CB_ID << 5) | RATE_X2);
    if (expert_rate_cb && expert_rate_cb[e] != WANT_TAG) return;

    s_lut.load(d_lut_i8, tid);
    if constexpr (FUSE_PREP) {
        const int x_row = (x_div > 1) ? (g / x_div) : g;
        utq_prep_dense_smem_bf16<NWARPS>(
            X_raw_bf16 + static_cast<size_t>(x_row) * H, su_bits, smem.s_xrot,
            static_cast<uint32_t>(H), static_cast<uint32_t>(H), 1u, warp, lane);
    }
    __syncthreads();

    const int n_cb     = H >> 3;
    const int sk_tot   = (split_k > 1) ? split_k : 1;
    const int cb_per   = (n_cb + sk_tot - 1) / sk_tot;
    const int cb0      = sk * cb_per;
    const int cb1      = (cb0 + cb_per < n_cb) ? (cb0 + cb_per) : n_cb;

    const int cb_cnt   = (cb1 > cb0) ? (cb1 - cb0) : 0;
    const int cb_per_w = (cb_cnt + NWARPS - 1) / NWARPS;
    const int w_cb0    = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1    = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (w_cb0 < w_cb1) {
        const size_t n_grp      = static_cast<size_t>(H >> 6);
        const size_t stride_rt  = n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;
        const size_t e_base     = expert_word_off
            ? static_cast<size_t>(expert_word_off[e])
            : static_cast<size_t>(e) * static_cast<size_t>(n_rt) * stride_rt;
        const size_t rt_off     = e_base + static_cast<size_t>(rt) * stride_rt;
        const uint32_t* wg_base = words_gate + rt_off;
        const uint32_t* wu_base = words_up   + rt_off;
        const int x_row         = (x_div > 1) ? (g / x_div) : g;
        const __nv_bfloat16* x_g = X_rot_bf16 + static_cast<size_t>(x_row) * H;

        auto accum_half_pair = [&](int h_idx,
                                   const UtqLmHalf<RATE_X2>& hg,
                                   const UtqLmHalf<RATE_X2>& hu) {
            const uint32_t half = static_cast<uint32_t>(h_idx) & 1u;
            const int cb_base   = h_idx << 2;
            if constexpr (FUSE_PREP) {
                auto accum_subtile = [&](auto tile) {
                    constexpr uint32_t LT = decltype(tile)::value;
                    const int cb_idx = cb_base + static_cast<int>(LT);
                    const size_t k0 = static_cast<size_t>(cb_idx) << 3;
                    const uint4 xp = *reinterpret_cast<const uint4*>(smem.s_xrot + k0);
                    const float x0 = __uint_as_float(xp.x << 16);
                    const float x1 = __uint_as_float(xp.x & 0xFFFF0000u);
                    const float x2 = __uint_as_float(xp.y << 16);
                    const float x3 = __uint_as_float(xp.y & 0xFFFF0000u);
                    const float x4 = __uint_as_float(xp.z << 16);
                    const float x5 = __uint_as_float(xp.z & 0xFFFF0000u);
                    const float x6 = __uint_as_float(xp.w << 16);
                    const float x7 = __uint_as_float(xp.w & 0xFFFF0000u);

                    // Reuse activations and keep only one projection's unpacked states live.
                    uint32_t st[8];
                    hg.template unpack<LT>(half, lane, st);
                    g0 = fmaf(s_lut.lookup_i8_f32(st[0]), x0, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(st[1]), x1, g1);
                    g0 = fmaf(s_lut.lookup_i8_f32(st[2]), x2, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(st[3]), x3, g1);
                    g0 = fmaf(s_lut.lookup_i8_f32(st[4]), x4, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(st[5]), x5, g1);
                    g0 = fmaf(s_lut.lookup_i8_f32(st[6]), x6, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(st[7]), x7, g1);

                    hu.template unpack<LT>(half, lane, st);
                    u0 = fmaf(s_lut.lookup_i8_f32(st[0]), x0, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(st[1]), x1, u1);
                    u0 = fmaf(s_lut.lookup_i8_f32(st[2]), x2, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(st[3]), x3, u1);
                    u0 = fmaf(s_lut.lookup_i8_f32(st[4]), x4, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(st[5]), x5, u1);
                    u0 = fmaf(s_lut.lookup_i8_f32(st[6]), x6, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(st[7]), x7, u1);
                };
                if (cb_base >= w_cb0 && cb_base + 4 <= w_cb1) {
                    accum_subtile(std::integral_constant<uint32_t, 0u>{});
                    accum_subtile(std::integral_constant<uint32_t, 1u>{});
                    accum_subtile(std::integral_constant<uint32_t, 2u>{});
                    accum_subtile(std::integral_constant<uint32_t, 3u>{});
                } else {
                    if (cb_base + 0 >= w_cb0 && cb_base + 0 < w_cb1)
                        accum_subtile(std::integral_constant<uint32_t, 0u>{});
                    if (cb_base + 1 >= w_cb0 && cb_base + 1 < w_cb1)
                        accum_subtile(std::integral_constant<uint32_t, 1u>{});
                    if (cb_base + 2 >= w_cb0 && cb_base + 2 < w_cb1)
                        accum_subtile(std::integral_constant<uint32_t, 2u>{});
                    if (cb_base + 3 >= w_cb0 && cb_base + 3 < w_cb1)
                        accum_subtile(std::integral_constant<uint32_t, 3u>{});
                }
            } else {
                auto accum_subtile = [&](int cb_idx, const uint32_t (&sg)[8], const uint32_t (&su)[8]) {
                    const size_t k0 = static_cast<size_t>(cb_idx) << 3;
                    const uint4 xp = __ldg(reinterpret_cast<const uint4*>(x_g + k0));
                    const float x0 = __uint_as_float(xp.x << 16);
                    const float x1 = __uint_as_float(xp.x & 0xFFFF0000u);
                    const float x2 = __uint_as_float(xp.y << 16);
                    const float x3 = __uint_as_float(xp.y & 0xFFFF0000u);
                    const float x4 = __uint_as_float(xp.z << 16);
                    const float x5 = __uint_as_float(xp.z & 0xFFFF0000u);
                    const float x6 = __uint_as_float(xp.w << 16);
                    const float x7 = __uint_as_float(xp.w & 0xFFFF0000u);

                    g0 = fmaf(s_lut.lookup_i8_f32(sg[0]), x0, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(sg[1]), x1, g1);
                    g0 = fmaf(s_lut.lookup_i8_f32(sg[2]), x2, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(sg[3]), x3, g1);
                    g0 = fmaf(s_lut.lookup_i8_f32(sg[4]), x4, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(sg[5]), x5, g1);
                    g0 = fmaf(s_lut.lookup_i8_f32(sg[6]), x6, g0);
                    g1 = fmaf(s_lut.lookup_i8_f32(sg[7]), x7, g1);

                    u0 = fmaf(s_lut.lookup_i8_f32(su[0]), x0, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(su[1]), x1, u1);
                    u0 = fmaf(s_lut.lookup_i8_f32(su[2]), x2, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(su[3]), x3, u1);
                    u0 = fmaf(s_lut.lookup_i8_f32(su[4]), x4, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(su[5]), x5, u1);
                    u0 = fmaf(s_lut.lookup_i8_f32(su[6]), x6, u0);
                    u1 = fmaf(s_lut.lookup_i8_f32(su[7]), x7, u1);
                };
                uint32_t sg[8], su[8];
                if (cb_base >= w_cb0 && cb_base + 4 <= w_cb1) {
                    hg.template unpack<0u>(half, lane, sg); hu.template unpack<0u>(half, lane, su);
                    accum_subtile(cb_base + 0, sg, su);
                    hg.template unpack<1u>(half, lane, sg); hu.template unpack<1u>(half, lane, su);
                    accum_subtile(cb_base + 1, sg, su);
                    hg.template unpack<2u>(half, lane, sg); hu.template unpack<2u>(half, lane, su);
                    accum_subtile(cb_base + 2, sg, su);
                    hg.template unpack<3u>(half, lane, sg); hu.template unpack<3u>(half, lane, su);
                    accum_subtile(cb_base + 3, sg, su);
                } else {
                    if (cb_base + 0 >= w_cb0 && cb_base + 0 < w_cb1) {
                        hg.template unpack<0u>(half, lane, sg); hu.template unpack<0u>(half, lane, su);
                        accum_subtile(cb_base + 0, sg, su);
                    }
                    if (cb_base + 1 >= w_cb0 && cb_base + 1 < w_cb1) {
                        hg.template unpack<1u>(half, lane, sg); hu.template unpack<1u>(half, lane, su);
                        accum_subtile(cb_base + 1, sg, su);
                    }
                    if (cb_base + 2 >= w_cb0 && cb_base + 2 < w_cb1) {
                        hg.template unpack<2u>(half, lane, sg); hu.template unpack<2u>(half, lane, su);
                        accum_subtile(cb_base + 2, sg, su);
                    }
                    if (cb_base + 3 >= w_cb0 && cb_base + 3 < w_cb1) {
                        hg.template unpack<3u>(half, lane, sg); hu.template unpack<3u>(half, lane, su);
                        accum_subtile(cb_base + 3, sg, su);
                    }
                }
            }
        };

        const int w_h0 = w_cb0 >> 2;
        const int w_h1 = (w_cb1 + 3) >> 2;
        if constexpr (RATE_X2 <= 10u) {
            auto cur_g = UtqLmHalf<RATE_X2>::load(wg_base, w_h0, lane);
            auto cur_u = UtqLmHalf<RATE_X2>::load(wu_base, w_h0, lane);
            for (int h = w_h0; h < w_h1; ++h) {
                UtqLmHalf<RATE_X2> nxt_g = UtqLmHalf<RATE_X2>::zero();
                UtqLmHalf<RATE_X2> nxt_u = UtqLmHalf<RATE_X2>::zero();
                if (h + 1 < w_h1) {
                    nxt_g = UtqLmHalf<RATE_X2>::load(wg_base, h + 1, lane);
                    nxt_u = UtqLmHalf<RATE_X2>::load(wu_base, h + 1, lane);
                }
                accum_half_pair(h, cur_g, cur_u);
                cur_g = nxt_g;
                cur_u = nxt_u;
            }
        } else {
            for (int h = w_h0; h < w_h1; ++h) {
                const auto cur_g = UtqLmHalf<RATE_X2>::load(wg_base, h, lane);
                const auto cur_u = UtqLmHalf<RATE_X2>::load(wu_base, h, lane);
                accum_half_pair(h, cur_g, cur_u);
            }
        }
    }

    if constexpr (FUSE_PREP) __syncthreads();
    smem.s_warp_acc[warp][0][lane] = g0 + g1;
    smem.s_warp_acc[warp][1][lane] = u0 + u1;
    __syncthreads();

    if (warp == 0u) {
        const int row = rt * 32 + static_cast<int>(lane);
        float gs = 0.0f, us = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            gs += smem.s_warp_acc[w][0][lane];
            us += smem.s_warp_acc[w][1][lane];
        }
        if (sk_tot == 1) {
            const float gv = gs * (__ldg(srow_gate + static_cast<size_t>(e) * I + row) * LUT_UNIT_SCALE);
            const float uv = us * (__ldg(srow_up   + static_cast<size_t>(e) * I + row) * LUT_UNIT_SCALE);
            d_act[static_cast<size_t>(g) * I + row] = utq_swiglu_act(gv, uv, act_mode, swiglu_limit, linear_beta);
        } else {
            const size_t plane = static_cast<size_t>(n_slots) * I;
            const size_t off   = static_cast<size_t>(sk) * plane + static_cast<size_t>(g) * I + row;
            d_part[off] = gs;
            d_part[static_cast<size_t>(sk_tot) * plane + off] = us;
        }
    }
}

template <uint32_t CB_ID, uint32_t RATE_X2, bool FUSE_PREP = false>
__global__ void __launch_bounds__(256, RATE_X2 == 0 ? (FUSE_PREP ? 2 : 3) : utq_decode_min_blocks<RATE_X2>)
utq_moe_decode_gu_swiglu_kernel(
    const uint32_t*      __restrict__ words_gate, // [E, I/32, H/8, ...] or flat per-expert
    const float*         __restrict__ srow_gate,  // [E, I]
    const uint32_t*      __restrict__ words_up,   // [E, I/32, H/8, ...] or flat per-expert
    const float*         __restrict__ srow_up,    // [E, I]
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [n_tok, H] if x_div>1 else [n_slots, H]
    const uint32_t*      __restrict__ expert_ids, // [n_slots]
    float*               __restrict__ d_part,     // [2, split_k, n_slots, I] (unused if split_k==1)
    float*               __restrict__ d_act,      // [n_slots, I] (unused if split_k>1)
    const int8_t*        __restrict__ d_lut_i8,
    int I, int H, int E, int n_slots, int x_div, int split_k,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    const uint16_t*      __restrict__ X_raw_bf16 = nullptr,
    const uint32_t*      __restrict__ su_bits    = nullptr,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    uint32_t             write_oob_zero = 1u,
    const int8_t* lut1 = nullptr, const int8_t* lut2 = nullptr
) {
    auto run = [&](auto pair) {
        constexpr uint32_t tag = decltype(pair)::value;
        constexpr uint32_t cb = tag >> 5;
        const auto* lut = (RATE_X2 != 0 || cb == 0) ? d_lut_i8 : (cb == 1 ? lut1 : lut2);
        utq_moe_decode_gu_swiglu_cta<cb, tag & 31u, FUSE_PREP>(
            words_gate, srow_gate, words_up, srow_up, X_rot_bf16, expert_ids, d_part, d_act, lut,
            I, H, E, n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta, X_raw_bf16, su_bits,
            expert_rate_cb, expert_word_off, write_oob_zero);
    };
    if constexpr (RATE_X2 == 0) {
        utq_route_pair<CB_ID>(expert_ids[blockIdx.y], E, expert_rate_cb, run);
    } else {
        run(std::integral_constant<uint32_t, (CB_ID << 5) | RATE_X2>{});
    }
}

static __global__ void __launch_bounds__(256) utq_moe_splitk_swiglu_reduce_kernel(
    const float*    __restrict__ d_part,     // [2, split_k, n_slots, I]
    const float*    __restrict__ srow_gate,  // [E, I]
    const float*    __restrict__ srow_up,    // [E, I]
    const uint32_t* __restrict__ expert_ids, // [n_slots]
    float*          __restrict__ d_act,      // [n_slots, I]
    int I, int E, int n_slots, int split_k,
    uint32_t act_mode, float swiglu_limit, float linear_beta
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int g   = blockIdx.y;
    if (row >= I || g >= n_slots) return;
    const uint32_t e = expert_ids[g];
    if (e >= static_cast<uint32_t>(E)) {
        d_act[static_cast<size_t>(g) * I + row] = 0.0f;
        return;
    }
    const size_t plane   = static_cast<size_t>(n_slots) * I;
    const size_t up_base = static_cast<size_t>(split_k) * plane;
    const size_t base    = static_cast<size_t>(g) * I + row;
    float gs = 0.0f, us = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        gs += d_part[static_cast<size_t>(sk) * plane + base];
        us += d_part[up_base + static_cast<size_t>(sk) * plane + base];
    }
    const float gv = gs * (__ldg(srow_gate + static_cast<size_t>(e) * I + row) * LUT_UNIT_SCALE);
    const float uv = us * (__ldg(srow_up   + static_cast<size_t>(e) * I + row) * LUT_UNIT_SCALE);
    d_act[base] = utq_swiglu_act(gv, uv, act_mode, swiglu_limit, linear_beta);
}

// 4-warp RPT=2 (64 output rows/CTA) MoE down_proj decode with UtqLutSmem and 2x activation reuse.
template <uint32_t CB_ID, uint32_t RATE_X2, bool FUSE_PREP = false>
__device__ __forceinline__ void utq_moe_decode_down_cta(
    const uint32_t*      __restrict__ words_all,  // [E, H/32, I/8, ...] or flat per-expert
    const float*         __restrict__ s_row_all,  // [E, H]
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [n_slots, I]
    const uint32_t*      __restrict__ expert_ids, // [n_slots]
    float*               __restrict__ d_part,     // [split_k, n_slots, H] (unused if split_k==1)
    float*               __restrict__ d_sout,     // [n_slots, H] (unused if split_k>1)
    const int8_t*        __restrict__ d_lut_i8,
    int H, int I, int E, int n_slots, int split_k,
    const float*         __restrict__ d_act_f32 = nullptr,
    const uint32_t*      __restrict__ su_down   = nullptr,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    uint32_t             write_oob_zero = 1u
) {
    constexpr int NWARPS = 4;
    constexpr uint32_t SMEM_XROT_CAP = FUSE_PREP ? 2048u : 1u;
    const int n_rt  = H >> 5;
    const int rt0   = blockIdx.x * 2;
    const int g     = blockIdx.y;
    const int sk    = blockIdx.z;
    if (rt0 >= n_rt || g >= n_slots) return;
    const int rt1    = rt0 + 1;
    const bool has_r1 = (rt1 < n_rt);

    auto& s_lut = utq_decode_shared<UtqLutSmem<CB_ID>>();
    auto& smem = utq_decode_shared<UtqMoeScratch<NWARPS, SMEM_XROT_CAP>>();

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t e = expert_ids[g];
    if (e >= static_cast<uint32_t>(E)) {
        if (warp == 0u && write_oob_zero != 0u) {
            const int r0 = rt0 * 32 + static_cast<int>(lane);
            const int r1 = rt1 * 32 + static_cast<int>(lane);
            if (split_k <= 1) {
                d_sout[static_cast<size_t>(g) * H + r0] = 0.0f;
                if (has_r1) d_sout[static_cast<size_t>(g) * H + r1] = 0.0f;
            } else {
                const size_t plane = static_cast<size_t>(n_slots) * H;
                const size_t base  = static_cast<size_t>(sk) * plane + static_cast<size_t>(g) * H;
                d_part[base + r0] = 0.0f;
                if (has_r1) d_part[base + r1] = 0.0f;
            }
        }
        return;
    }
    constexpr uint8_t WANT_TAG = static_cast<uint8_t>((CB_ID << 5) | RATE_X2);
    if (expert_rate_cb && expert_rate_cb[e] != WANT_TAG) return;

    s_lut.load(d_lut_i8, tid);
    if constexpr (FUSE_PREP) {
        utq_prep_f32_row_smem_bf16<NWARPS>(
            d_act_f32 + static_cast<size_t>(g) * I, su_down, smem.s_xrot,
            static_cast<uint32_t>(I), warp, lane);
    }
    __syncthreads();

    const int n_cb     = I >> 3;
    const int sk_tot   = (split_k > 1) ? split_k : 1;
    const int cb_per   = (n_cb + sk_tot - 1) / sk_tot;
    const int cb0      = sk * cb_per;
    const int cb1      = (cb0 + cb_per < n_cb) ? (cb0 + cb_per) : n_cb;

    const int cb_cnt   = (cb1 > cb0) ? (cb1 - cb0) : 0;
    const int cb_per_w = (cb_cnt + NWARPS - 1) / NWARPS;
    const int w_cb0    = cb0 + static_cast<int>(warp) * cb_per_w;
    const int w_cb1    = (w_cb0 + cb_per_w < cb1) ? (w_cb0 + cb_per_w) : cb1;

    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    if (w_cb0 < w_cb1) {
        const size_t n_grp      = static_cast<size_t>(I >> 6);
        const size_t stride_rt  = n_grp * UtqLmHalf<RATE_X2>::GRP_STRIDE;
        const size_t e_base     = expert_word_off
            ? static_cast<size_t>(expert_word_off[e])
            : static_cast<size_t>(e) * static_cast<size_t>(n_rt) * stride_rt;
        const uint32_t* w_base0 = words_all + e_base + static_cast<size_t>(rt0) * stride_rt;
        const uint32_t* w_base1 = words_all + e_base + static_cast<size_t>(has_r1 ? rt1 : rt0) * stride_rt;
        const __nv_bfloat16* x_g = X_rot_bf16 + static_cast<size_t>(g) * I;

        auto accum_subtile = [&](int cb_idx, const uint32_t (&st0)[8], const uint32_t (&st1)[8]) {
            const size_t k0 = static_cast<size_t>(cb_idx) << 3;
            uint4 xp;
            if constexpr (FUSE_PREP) {
                xp = *reinterpret_cast<const uint4*>(smem.s_xrot + k0);
            } else {
                xp = __ldg(reinterpret_cast<const uint4*>(x_g + k0));
            }
            const float x0 = __uint_as_float(xp.x << 16);
            const float x1 = __uint_as_float(xp.x & 0xFFFF0000u);
            const float x2 = __uint_as_float(xp.y << 16);
            const float x3 = __uint_as_float(xp.y & 0xFFFF0000u);
            const float x4 = __uint_as_float(xp.z << 16);
            const float x5 = __uint_as_float(xp.z & 0xFFFF0000u);
            const float x6 = __uint_as_float(xp.w << 16);
            const float x7 = __uint_as_float(xp.w & 0xFFFF0000u);

            a0 = fmaf(s_lut.lookup_i8_f32(st0[0]), x0, a0);
            a1 = fmaf(s_lut.lookup_i8_f32(st0[1]), x1, a1);
            a0 = fmaf(s_lut.lookup_i8_f32(st0[2]), x2, a0);
            a1 = fmaf(s_lut.lookup_i8_f32(st0[3]), x3, a1);
            a0 = fmaf(s_lut.lookup_i8_f32(st0[4]), x4, a0);
            a1 = fmaf(s_lut.lookup_i8_f32(st0[5]), x5, a1);
            a0 = fmaf(s_lut.lookup_i8_f32(st0[6]), x6, a0);
            a1 = fmaf(s_lut.lookup_i8_f32(st0[7]), x7, a1);

            b0 = fmaf(s_lut.lookup_i8_f32(st1[0]), x0, b0);
            b1 = fmaf(s_lut.lookup_i8_f32(st1[1]), x1, b1);
            b0 = fmaf(s_lut.lookup_i8_f32(st1[2]), x2, b0);
            b1 = fmaf(s_lut.lookup_i8_f32(st1[3]), x3, b1);
            b0 = fmaf(s_lut.lookup_i8_f32(st1[4]), x4, b0);
            b1 = fmaf(s_lut.lookup_i8_f32(st1[5]), x5, b1);
            b0 = fmaf(s_lut.lookup_i8_f32(st1[6]), x6, b0);
            b1 = fmaf(s_lut.lookup_i8_f32(st1[7]), x7, b1);
        };

        auto accum_half_pair = [&](int h_idx,
                                   const UtqLmHalf<RATE_X2>& hd0,
                                   const UtqLmHalf<RATE_X2>& hd1) {
            const uint32_t half = static_cast<uint32_t>(h_idx) & 1u;
            const int cb_base   = h_idx << 2;
            uint32_t st0[8], st1[8];
            if (cb_base >= w_cb0 && cb_base + 4 <= w_cb1) {
                hd0.template unpack<0u>(half, lane, st0); hd1.template unpack<0u>(half, lane, st1); accum_subtile(cb_base + 0, st0, st1);
                hd0.template unpack<1u>(half, lane, st0); hd1.template unpack<1u>(half, lane, st1); accum_subtile(cb_base + 1, st0, st1);
                hd0.template unpack<2u>(half, lane, st0); hd1.template unpack<2u>(half, lane, st1); accum_subtile(cb_base + 2, st0, st1);
                hd0.template unpack<3u>(half, lane, st0); hd1.template unpack<3u>(half, lane, st1); accum_subtile(cb_base + 3, st0, st1);
            } else {
                if (cb_base + 0 >= w_cb0 && cb_base + 0 < w_cb1) { hd0.template unpack<0u>(half, lane, st0); hd1.template unpack<0u>(half, lane, st1); accum_subtile(cb_base + 0, st0, st1); }
                if (cb_base + 1 >= w_cb0 && cb_base + 1 < w_cb1) { hd0.template unpack<1u>(half, lane, st0); hd1.template unpack<1u>(half, lane, st1); accum_subtile(cb_base + 1, st0, st1); }
                if (cb_base + 2 >= w_cb0 && cb_base + 2 < w_cb1) { hd0.template unpack<2u>(half, lane, st0); hd1.template unpack<2u>(half, lane, st1); accum_subtile(cb_base + 2, st0, st1); }
                if (cb_base + 3 >= w_cb0 && cb_base + 3 < w_cb1) { hd0.template unpack<3u>(half, lane, st0); hd1.template unpack<3u>(half, lane, st1); accum_subtile(cb_base + 3, st0, st1); }
            }
        };

        const int w_h0 = w_cb0 >> 2;
        const int w_h1 = (w_cb1 + 3) >> 2;
        if constexpr (RATE_X2 <= 10u) {
            auto cur0 = UtqLmHalf<RATE_X2>::load(w_base0, w_h0, lane);
            auto cur1 = UtqLmHalf<RATE_X2>::load(w_base1, w_h0, lane);
            for (int h = w_h0; h < w_h1; ++h) {
                UtqLmHalf<RATE_X2> nxt0 = UtqLmHalf<RATE_X2>::zero();
                UtqLmHalf<RATE_X2> nxt1 = UtqLmHalf<RATE_X2>::zero();
                if (h + 1 < w_h1) {
                    nxt0 = UtqLmHalf<RATE_X2>::load(w_base0, h + 1, lane);
                    nxt1 = UtqLmHalf<RATE_X2>::load(w_base1, h + 1, lane);
                }
                accum_half_pair(h, cur0, cur1);
                cur0 = nxt0;
                cur1 = nxt1;
            }
        } else {
            for (int h = w_h0; h < w_h1; ++h) {
                const auto cur0 = UtqLmHalf<RATE_X2>::load(w_base0, h, lane);
                const auto cur1 = UtqLmHalf<RATE_X2>::load(w_base1, h, lane);
                accum_half_pair(h, cur0, cur1);
            }
        }
    }

    if constexpr (FUSE_PREP) __syncthreads();
    smem.s_warp_acc[warp][0][lane] = a0 + a1;
    smem.s_warp_acc[warp][1][lane] = b0 + b1;
    __syncthreads();

    if (warp == 0u) {
        const int r0 = rt0 * 32 + static_cast<int>(lane);
        const int r1 = rt1 * 32 + static_cast<int>(lane);
        const float s0 = ((smem.s_warp_acc[0][0][lane] + smem.s_warp_acc[1][0][lane]) +
                           smem.s_warp_acc[2][0][lane]) + smem.s_warp_acc[3][0][lane];
        const float s1 = ((smem.s_warp_acc[0][1][lane] + smem.s_warp_acc[1][1][lane]) +
                           smem.s_warp_acc[2][1][lane]) + smem.s_warp_acc[3][1][lane];
        if (sk_tot == 1) {
            d_sout[static_cast<size_t>(g) * H + r0] = s0 * (__ldg(s_row_all + static_cast<size_t>(e) * H + r0) * LUT_UNIT_SCALE);
            if (has_r1) {
                d_sout[static_cast<size_t>(g) * H + r1] = s1 * (__ldg(s_row_all + static_cast<size_t>(e) * H + r1) * LUT_UNIT_SCALE);
            }
        } else {
            const size_t plane = static_cast<size_t>(n_slots) * H;
            const size_t base  = static_cast<size_t>(sk) * plane + static_cast<size_t>(g) * H;
            d_part[base + r0] = s0;
            if (has_r1) d_part[base + r1] = s1;
        }
    }
}

template <uint32_t CB_ID, uint32_t RATE_X2, bool FUSE_PREP = false>
__global__ void __launch_bounds__(128, 6) utq_moe_decode_down_kernel(
    const uint32_t*      __restrict__ words_all,  // [E, H/32, I/8, ...] or flat per-expert
    const float*         __restrict__ s_row_all,  // [E, H]
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [n_slots, I]
    const uint32_t*      __restrict__ expert_ids, // [n_slots]
    float*               __restrict__ d_part,     // [split_k, n_slots, H] (unused if split_k==1)
    float*               __restrict__ d_sout,     // [n_slots, H] (unused if split_k>1)
    const int8_t*        __restrict__ d_lut_i8,
    int H, int I, int E, int n_slots, int split_k,
    const float*         __restrict__ d_act_f32 = nullptr,
    const uint32_t*      __restrict__ su_down   = nullptr,
    const uint8_t*       __restrict__ expert_rate_cb = nullptr,
    const uint64_t*      __restrict__ expert_word_off = nullptr,
    uint32_t             write_oob_zero = 1u,
    const int8_t* lut1 = nullptr, const int8_t* lut2 = nullptr
) {
    auto run = [&](auto pair) {
        constexpr uint32_t tag = decltype(pair)::value;
        constexpr uint32_t cb = tag >> 5;
        const auto* lut = (RATE_X2 != 0 || cb == 0) ? d_lut_i8 : (cb == 1 ? lut1 : lut2);
        utq_moe_decode_down_cta<cb, tag & 31u, FUSE_PREP>(
            words_all, s_row_all, X_rot_bf16, expert_ids, d_part, d_sout, lut, H, I, E, n_slots, split_k,
            d_act_f32, su_down, expert_rate_cb, expert_word_off, write_oob_zero);
    };
    if constexpr (RATE_X2 == 0) {
        utq_route_pair<CB_ID>(expert_ids[blockIdx.y], E, expert_rate_cb, run);
    } else {
        run(std::integral_constant<uint32_t, (CB_ID << 5) | RATE_X2>{});
    }
}

static __global__ void __launch_bounds__(256) utq_moe_splitk_down_reduce_kernel(
    const float*    __restrict__ d_part,     // [split_k, n_slots, H]
    const float*    __restrict__ s_row_all,  // [E, H]
    const uint32_t* __restrict__ expert_ids, // [n_slots]
    float*          __restrict__ d_sout,     // [n_slots, H]
    int H, int E, int n_slots, int split_k
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int g   = blockIdx.y;
    if (row >= H || g >= n_slots) return;
    const uint32_t e = expert_ids[g];
    if (e >= static_cast<uint32_t>(E)) {
        d_sout[static_cast<size_t>(g) * H + row] = 0.0f;
        return;
    }
    const size_t plane = static_cast<size_t>(n_slots) * H;
    const size_t base  = static_cast<size_t>(g) * H + row;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sum += d_part[static_cast<size_t>(sk) * plane + base];
    }
    d_sout[base] = sum * (__ldg(s_row_all + static_cast<size_t>(e) * H + row) * LUT_UNIT_SCALE);
}

// One warp per slot. Every fourth occurrence starts a group in slot order.
// Followers have x == -1. Invalid experts remain singletons for zero-fill.
// The grid and storage depend only on the chunk size, including on graph replay.
static __global__ void __launch_bounds__(128) utq_moe_group_slots_kernel(
    const uint32_t* __restrict__ ids, int slots, uint32_t experts, int4* __restrict__ groups
) {
    const int slot = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (slot >= slots) return;
    const uint32_t e = ids[slot];
    int4 group = make_int4(slot, -1, -1, -1);
    if (e < experts) {
        int rank = 0;
        for (int base = 0; base < slot; base += 32) {
            const int i = base + lane;
            rank += __popc(__ballot_sync(0xffffffffu, i < slot && ids[i] == e));
        }
        if (rank & 3) {
            group.x = -1;
        } else {
            for (int base = slot + 1; base < slots && group.w < 0; base += 32) {
                const int i = base + lane;
                unsigned mask = __ballot_sync(0xffffffffu, i < slots && ids[i] == e);
                while (mask && group.w < 0) {
                    const int next = base + __ffs(mask) - 1;
                    if (group.y < 0) group.y = next;
                    else if (group.z < 0) group.z = next;
                    else group.w = next;
                    mask &= mask - 1;
                }
            }
        }
    }
    if (lane == 0) groups[slot] = group;
}

template <int WARPS>
union UtqMoeGroupScratch {
    uint4 x[WARPS][4][16];  // sixteen 8-column tiles per warp and member
    float sums[4][WARPS][2][32];
};

// Each lane owns two rows (down) or a gate/up pair. Decode each weight once,
// then issue the same even/odd FMA chains for each member as in single-slot decode.
template <uint32_t T, uint32_t CB, uint32_t R>
__device__ __forceinline__ void utq_moe_group_tile(
    const UtqLmHalf<R>& a, const UtqLmHalf<R>& b, const UtqLutSmem<CB>& lut,
    const uint4 (&x)[4][16], int offset, int half, int lane, int members, float (&acc)[4][2][2]
) {
    uint32_t sa[8], sb[8];
    a.template unpack<T>(half, lane, sa);
    b.template unpack<T>(half, lane, sb);
    float wa[8], wb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        wa[j] = lut.lookup_i8_f32(sa[j]);
        wb[j] = lut.lookup_i8_f32(sb[j]);
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < 2 || m < members) {
            const uint4 v = x[m][offset];
            const uint32_t pairs[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float even = __uint_as_float(pairs[j] << 16);
                const float odd = __uint_as_float(pairs[j] & 0xffff0000u);
                acc[m][0][0] = fmaf(wa[2 * j], even, acc[m][0][0]);
                acc[m][0][1] = fmaf(wa[2 * j + 1], odd, acc[m][0][1]);
                acc[m][1][0] = fmaf(wb[2 * j], even, acc[m][1][0]);
                acc[m][1][1] = fmaf(wb[2 * j + 1], odd, acc[m][1][1]);
            }
        }
    }
}

template <uint32_t CB, uint32_t R, int WARPS>
__device__ __forceinline__ void utq_moe_group_dot(
    const uint32_t* words0, const uint32_t* words1, const int8_t* table,
    const __nv_bfloat16* x, int4 group, int x_div, int K, int split_k,
    UtqMoeGroupScratch<WARPS>& smem
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    auto& lut = utq_decode_shared<UtqLutSmem<CB>>();
    lut.load(table, threadIdx.x);
    __syncthreads();

    // Partition in 8-column tiles before aligning the loads to half-groups.
    // A boundary can cut a half-group, particularly with a three-way split.
    const int tiles = K >> 3;
    const int per_split = (tiles + split_k - 1) / split_k;
    const int first = blockIdx.z * per_split;
    const int last = min(first + per_split, tiles);
    const int per_warp = (last - first + WARPS - 1) / WARPS;
    const int begin = first + warp * per_warp;
    const int end = min(begin + per_warp, last);
    const int members = group.w >= 0 ? 4 : (group.z >= 0 ? 3 : 2);
    float acc[4][2][2] = {};
    for (int base = begin & ~3; base < end; base += 16) {
        const int stop = min(base + 16, end);
        // Two half-warps load a pair of rows. Each subsequent read broadcasts
        // the same eight BF16 values to all lanes within this warp.
        const int col = lane & 15;
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int m = pair * 2 + (lane >> 4);
            const int slot = pair == 0 ? (lane < 16 ? group.x : group.y) : (lane < 16 ? group.z : group.w);
            if (slot >= 0 && base + col < stop) {
                const size_t row = static_cast<size_t>(slot / x_div) * tiles;
                smem.x[warp][m][col] = __ldg(reinterpret_cast<const uint4*>(x) + row + base + col);
            }
        }
        __syncwarp();
        for (int cb = base; cb < stop; cb += 4) {
            const int h = cb >> 2;
            const auto a = UtqLmHalf<R>::load(words0, h, lane);
            const auto b = UtqLmHalf<R>::load(words1, h, lane);
            const int offset = cb - base;
            if (cb >= begin)
                utq_moe_group_tile<0>(a, b, lut, smem.x[warp], offset, h & 1, lane, members, acc);
            if (cb + 1 >= begin && cb + 1 < stop)
                utq_moe_group_tile<1>(a, b, lut, smem.x[warp], offset + 1, h & 1, lane, members, acc);
            if (cb + 2 >= begin && cb + 2 < stop)
                utq_moe_group_tile<2>(a, b, lut, smem.x[warp], offset + 2, h & 1, lane, members, acc);
            if (cb + 3 < stop)
                utq_moe_group_tile<3>(a, b, lut, smem.x[warp], offset + 3, h & 1, lane, members, acc);
        }
        __syncwarp();
    }
    __syncthreads();  // all warps have finished reading the activation storage
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) smem.sums[m][warp][p][lane] = acc[m][p][0] + acc[m][p][1];
    }
    __syncthreads();
}

template <bool DOWN>
__global__ void __launch_bounds__(DOWN ? 128 : 256, 2) utq_moe_group_decode_kernel(
    const uint32_t* words, const float* scales, const uint32_t* up, const float* up_scales,
    const __nv_bfloat16* x, const uint32_t* ids, const int4* groups, float* part, float* out,
    const int8_t* lut0, const int8_t* lut1, const int8_t* lut2,
    int N, int K, int E, int slots, int x_div, int split_k,
    const uint8_t* tags, const uint64_t* offsets, uint8_t uniform_tag,
    uint32_t act_mode, float limit, float beta
) {
    constexpr int WARPS = DOWN ? 4 : 8;
    const int4 group = groups[blockIdx.y];
    if (group.x < 0) return;
    const uint32_t e = ids[group.x];
    const int rt = blockIdx.x * (DOWN ? 2 : 1);
    __shared__ UtqMoeGroupScratch<WARPS> smem;
    bool matched = false;
    auto run = [&](auto pair) {
        matched = true;
        constexpr uint32_t tag = decltype(pair)::value;
        constexpr uint32_t cb = tag >> 5;
        constexpr uint32_t r = tag & 31u;
        const auto* table = cb == 0 ? lut0 : (cb == 1 ? lut1 : lut2);
        if (group.y < 0) {
            // Retain the pipelined single-slot path, including sentinel stores.
            if constexpr (DOWN) {
                utq_moe_decode_down_cta<cb, r>(
                    words, scales, x, ids, part, out, table, N, K, E, slots, split_k,
                    nullptr, nullptr, tags, offsets);
            } else {
                utq_moe_decode_gu_swiglu_cta<cb, r>(
                    words, scales, up, up_scales, x, ids, part, out, table, N, K, E, slots, x_div,
                    split_k, act_mode, limit, beta, nullptr, nullptr, tags, offsets);
            }
            return;
        }
        const size_t stride = size_t(K >> 6) * UtqLmHalf<r>::GRP_STRIDE;
        const size_t off = (offsets ? offsets[e] : size_t(e) * (N >> 5) * stride) + rt * stride;
        const auto* second = DOWN ? words + off + stride : up + off;
        utq_moe_group_dot<cb, r, WARPS>(words + off, second, table, x, group, x_div, K, split_k, smem);
    };
    utq_route_pair<7>(e, E, tags, run, uniform_tag);
    if (group.y < 0 || !matched) return;

    // One warp per member, reducing partial sums in the original warp order.
    const int m = threadIdx.x >> 5;
    if (m >= 4) return;
    const int slot = m == 0 ? group.x : (m == 1 ? group.y : (m == 2 ? group.z : group.w));
    if (slot < 0) return;
    const int lane = threadIdx.x & 31;
    float a = DOWN ? smem.sums[m][0][0][lane] : 0.0f;
    float b = DOWN ? smem.sums[m][0][1][lane] : 0.0f;
    #pragma unroll
    for (int w = DOWN ? 1 : 0; w < WARPS; ++w) {
        a += smem.sums[m][w][0][lane];
        b += smem.sums[m][w][1][lane];
    }
    const int row = rt * 32 + lane;
    const size_t dst = size_t(slot) * N + row;
    if (split_k > 1) {
        const size_t plane = size_t(slots) * N;
        const size_t pos = blockIdx.z * plane + dst;
        part[pos] = a;
        part[pos + (DOWN ? 32 : split_k * plane)] = b;
    } else {
        const size_t i = size_t(e) * N + row;
        const float av = a * (__ldg(scales + i) * LUT_UNIT_SCALE);
        if constexpr (DOWN) {
            out[dst] = av;
            out[dst + 32] = b * (__ldg(scales + i + 32) * LUT_UNIT_SCALE);
        } else {
            const float bv = b * (__ldg(up_scales + i) * LUT_UNIT_SCALE);
            out[dst] = utq_swiglu_act(av, bv, act_mode, limit, beta);
        }
    }
}

} // namespace utq
