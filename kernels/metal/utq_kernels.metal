// SPDX-License-Identifier: Apache-2.0
//
// Provenance (Apache-2.0 §4(b)):
//   - TILE_32x8 lane offset geometry, 4-elem/lane FWHT-128 butterfly, and
//     Metal 4 NAX staging patterns are adapted from TensorFold
//     (https://github.com/ashhart/TensorFold, Apache-2.0), rewritten for frozen
//     utq.v1 (LSB-first circular ring, 0x6B859E4Du hash, analytical signed int8
//     codebooks, deterministic 2-pass Split-K decode, and unified MoE/dense Linear).
//   - Metal 4 NAX cooperative-tensor validity guard (`is_valid_element` /
//     capacity-overflow `NaN` guard, cf. `src/mpp.metal`), `relaxed=false`
//     B128F/RF INT8 descriptor setup, M-band L2 tile swizzle, and full-tile
//     `dT.store` vs edge-tile element stores are inspired by / adapted from
//     TurboNAX (https://github.com/davidtai/turbonax, Copyright (c) 2026
//     David Tai, Apache-2.0). See utq/NOTICE and utq/THIRD_PARTY_NOTICES.md.
//
// utq.v1 — Production Apple Silicon Metal 3.2+ / Metal 4 Kernels (Unified MoE + Dense Linear)
//   - Codebooks: cb=0 (gauss128_i8, 128B/256B), cb=1 (gauss512_i8, 512B/1KB), cb=2 (gauss1024_i8, 1KB/2KB)
//   - Rates: rate_x2 = 2..16 (1.0..8.0 bpw in 0.5 bpw steps), exact LSB-first circular ring
//   - Phase-keyed execution (keyed on explicit `is_prefill` flag, NOT row count!):
//       * Decode / Spec-Verify (MSL 3.2+): deterministic 2-pass Split-K GEMV (`W_f16 = m_i8 * 2^-7`, `X_rot` in BF16!)
//       * Prefill (MSL 4.0+): decode-once grouped Apple Silicon Metal 4 NAX INT8 `matmul2d` (`W_i8 = m_i8`, `g=128` i8 act)
//   - Fused 1-bit packed Rademacher `s_u` (layer-shared or per-expert) + orthonormal Sylvester `H128`
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

constant constexpr uint  UTQ_MUL_CONST  = 0x6B859E4Du;
constant constexpr float UTQ_HAD128_INV = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr float UTQ_I8_SC_INV  = 1.0f / (127.0f * 128.0f); // folds 2^-7 into x_scale!

struct UtqPrepParams {
    uint K;          // input dim (multiple of 128)
    uint M_tot;      // total rows (tokens for dense, routed slots for MoE)
    uint is_moe;     // 0 = dense (expert=0), 1 = MoE
    uint su_shared;  // 1 = layer-shared s_u [K/32], 0 = per-expert s_u [E, K/32]
};

struct UtqDecodeParams {
    uint N;          // output dim (multiple of 32)
    uint K;          // input dim (multiple of 128)
    uint n_groups;   // active experts/slots (MoE) or 1 (dense)
    uint B_actual;   // actual batch rows per group (<= B_TOK)
    uint split_k;    // K-split factor (1 = direct, >1 = deterministic 2-pass partial write)
    uint pad0, pad1, pad2;
};

struct UtqSplitKReduceParams {
    uint N;          // output dim
    uint n_groups;   // number of groups
    uint B_actual;   // batch rows per group
    uint split_k;    // number of K-splits to reduce in fixed 0..split_k-1 order
};

struct UtqExpertTile {
    uint expert;     // expert id (0 for dense)
    uint m_start;    // starting row in grouped Q_i8 / S_blk128 / Y_f32
    uint m_cnt;      // valid rows in this tile (1..32)
    uint pad;
};

struct UtqPrefillParams {
    uint N;          // output dim (multiple of 32)
    uint K;          // input dim (multiple of 128)
    uint M_tot;      // total rows
    uint n_tiles;    // number of UtqExpertTile entries
};

struct UtqSwigluParams {
    uint  n;           // total elements (slots * I)
    uint  act_mode;    // 0 = SwiGLU, 1 = clamped BF16 SwiGLU (DS4.1), 2 = GPT-OSS, 3 = SiTU-GLU (Kimi-K3.1)
    float limit;       // clamp limit (modes 1/2) or situ_beta (mode 3)
    float linear_beta; // optional situ_linear_beta (mode 3; <=0 disables up-proj tanh)
};

struct UtqReduceParams {
    uint M;          // number of tokens
    uint topk;       // experts per token
    uint H;          // hidden dim
    uint indexed;    // 0 = contiguous [tok*topk+k], 1 = indirect via slot_map[tok*topk+k]
};

struct UtqTranscodeParams {
    uint n_groups_tot; // E * (N/32) * (K/64); each group holds 8 consecutive 32x8 tiles
    uint pad0, pad1, pad2;
};

inline float utq_bf16r(float x) {
    return float(bfloat(x));
}

// ============================================================================
// Exact Little-Endian LSB-First Circular Ring Bit-Unpack (matches utq_v1.h!)
// Pure 32-bit register-shuffle path: ZERO threadgroup s_tw, ZERO K-loop barriers,
// ZERO 64-bit variable shifts!
// ============================================================================
template <uint SH, uint MODE = (SH + 16u <= 32u) ? 0u : ((SH >= 32u) ? 1u : 2u)>
struct UtqExt16;

template <uint SH>
struct UtqExt16<SH, 0u> {
    static inline uint run(uint lo32, ulong) { return (lo32 >> SH) & 0xFFFFu; }
};

template <uint SH>
struct UtqExt16<SH, 1u> {
    static inline uint run(uint, ulong hi32) { return (hi32 >> (SH - 32u)) & 0xFFFFu; }
};

template <uint SH>
struct UtqExt16<SH, 2u> {
    static inline uint run(uint lo32, ulong hi32) {
        return ((lo32 >> SH) | (hi32 << (32u - SH))) & 0xFFFFu;
    }
};

template <uint SH>
inline uint utq_ext16(uint lo32, ulong hi32) {
    return UtqExt16<SH>::run(lo32, hi32);
}

// At 7–8 bpw the last state extends past bit 63. Read only words inside this tile.
template <uint R, typename Ptr>
inline ulong utq_upper_bits(Ptr tw, uint wi, uint off, uint high) {
    if (R < 14u) return high;
    const ulong a = wi + 1u < 4u * R ? tw[wi + 1u] : 0u;
    const ulong b = wi + 2u < 4u * R ? tw[wi + 2u] : 0u;
    return ulong(high) | (((a | (b << 32)) >> off) << 32);
}

template <uint NWORDS, bool WIDE = (NWORDS > 32u)>
struct UtqRing {
    uint w_lo;
    inline void load(const device uint* tw_g, uint lane) {
        w_lo = (lane < NWORDS) ? tw_g[lane] : 0u;
    }
    inline uint read(uint ridx) const {
        const uint raw = (ridx == 0u) ? (NWORDS - 1u) : (ridx - 1u);
        const uint v = simd_shuffle(w_lo, raw & 31u);
        return (ridx <= NWORDS) ? v : 0u;
    }
};

template <uint NWORDS>
struct UtqRing<NWORDS, true> {
    uint w_lo;
    uint w_hi;
    inline void load(const device uint* tw_g, uint lane) {
        w_lo = (lane < NWORDS) ? tw_g[lane] : 0u;
        w_hi = (lane + 32u < NWORDS) ? tw_g[lane + 32u] : 0u;
    }
    inline uint read(uint ridx) const {
        const uint raw = (ridx == 0u) ? (NWORDS - 1u) : (ridx - 1u);
        const uint v0 = simd_shuffle(w_lo, raw & 31u);
        const uint v1 = simd_shuffle(w_hi, raw & 31u);
        return (ridx > NWORDS) ? 0u : ((raw < 32u) ? v0 : v1);
    }
};

template <bool TWO_WORD>
struct UtqHi32 {
    template <typename RingT>
    static inline uint build(thread const RingT& ring, uint widx, uint t1, uint off, uint rsh) {
        const uint t2 = ring.read(widx + 2u);
        return (t1 >> off) | ((t2 << rsh) << 1u);
    }
};

template <>
struct UtqHi32<true> {
    template <typename RingT>
    static inline uint build(thread const RingT&, uint, uint t1, uint off, uint) {
        return t1 >> off;
    }
};

template <uint RATE_X2>
inline void utq_lane_states_shfl(const device uint* tw_g, uint lane, thread uint (&s)[8]) {
    constexpr uint nwords   = 4u * RATE_X2;
    constexpr uint k_even   = RATE_X2 >> 1;
    constexpr uint k_odd    = (RATE_X2 + 1u) >> 1;
    constexpr bool TWO_WORD = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);

    UtqRing<nwords> ring;
    ring.load(tw_g, lane);

    const uint b0   = 16u + 4u * lane * RATE_X2 + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint t0   = ring.read(widx);
    const uint t1   = ring.read(widx + 1u);
    const uint rsh  = 31u - off;
    const uint lo32 = (t0 >> off) | ((t1 << rsh) << 1u);
    const uint high = UtqHi32<TWO_WORD>::build(ring, widx, t1, off, rsh);
    const ulong tail = RATE_X2 >= 14 ? (ulong(ring.read(widx + 2u)) | (ulong(ring.read(widx + 3u)) << 32)) : 0ul;
    const ulong hi32 = ulong(high) | ((tail >> off) << 32);

    s[0] = utq_ext16<0u>(lo32, hi32);
    s[1] = utq_ext16<k_odd>(lo32, hi32);
    s[2] = utq_ext16<RATE_X2>(lo32, hi32);
    s[3] = utq_ext16<RATE_X2 + k_odd>(lo32, hi32);
    s[4] = utq_ext16<2u * RATE_X2>(lo32, hi32);
    s[5] = utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32);
    s[6] = utq_ext16<3u * RATE_X2>(lo32, hi32);
    s[7] = utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32);
}

// ============================================================================
// Universal 8-Tile Group Lane-Major Coalesced Layout (0-ULP Bit-Exact utq.v1!)
//   - Exact 1.000x byte count: 8 tiles * (4*R) u32 = R coalesced 128B planes [R][32].
//   - Zero wire break: transcoded in-place at load time by utq_transcode_v1_to_lm_r{R}.
//   - R in 2..8:  LSB-packed lane slices `own[0..7]` across W[0..R-1] (1 shfl/tile; 2 for R=2,3).
//   - R in 9..16: Suffix-plane layout: W[0..7] = top 32b of own[0..7], W[8..R-1] = low (4R-32)b.
// ============================================================================
template <uint BITS>
struct UtqMask32 {
    static constant constexpr uint value = (1u << BITS) - 1u;
};
template <>
struct UtqMask32<32u> {
    static constant constexpr uint value = 0xFFFFFFFFu;
};

template <uint B, uint T, uint W0 = ((T * B) >> 5), uint SH = ((T * B) & 31u), bool SPLIT = ((SH + B) > 32u)>
struct UtqLmBitExtract;

template <uint B, uint T, uint W0, uint SH>
struct UtqLmBitExtract<B, T, W0, SH, false> {
    static inline uint run(thread const uint* W) {
        return ((SH == 0u) ? W[W0] : (W[W0] >> SH)) & UtqMask32<B>::value;
    }
};

template <uint B, uint T, uint W0, uint SH>
struct UtqLmBitExtract<B, T, W0, SH, true> {
    static inline uint run(thread const uint* W) {
        return ((W[W0] >> SH) | (W[W0 + 1u] << (32u - SH))) & UtqMask32<B>::value;
    }
};

template <uint RATE_X2>
struct UtqLmPrevLow {
    static inline uint run(uint own, uint lane) {
        constexpr uint B = 4u * RATE_X2;
        constexpr uint P = 16u - (RATE_X2 >> 1);
        return simd_shuffle(own, (lane + 31u) & 31u) >> (B - P);
    }
};

template <>
struct UtqLmPrevLow<2u> {
    static inline uint run(uint own, uint lane) {
        const uint p1 = simd_shuffle(own, (lane + 31u) & 31u);
        const uint p2 = simd_shuffle(own, (lane + 30u) & 31u);
        return (p2 >> 1u) | (p1 << 7u);
    }
};

template <>
struct UtqLmPrevLow<3u> {
    static inline uint run(uint own, uint lane) {
        const uint p1 = simd_shuffle(own, (lane + 31u) & 31u);
        const uint p2 = simd_shuffle(own, (lane + 30u) & 31u);
        return (p2 >> 9u) | (p1 << 3u);
    }
};

template <uint P, bool HAS_HI>
struct UtqLmHiLow;

template <uint P>
struct UtqLmHiLow<P, false> {
    static inline uint run(uint) { return 0u; }
};

template <uint P>
struct UtqLmHiLow<P, true> {
    static inline uint run(uint own) { return own >> (32u - P); }
};

template <uint RATE_X2, uint T, bool HIGH = (RATE_X2 >= 9u)>
struct UtqLmLoHi;

template <uint RATE_X2, uint T>
struct UtqLmLoHi<RATE_X2, T, false> {
    static inline void run(thread const uint* W, uint lane, thread uint& lo32, thread ulong& hi32) {
        constexpr uint B = 4u * RATE_X2;
        constexpr uint P = 16u - (RATE_X2 >> 1);
        const uint own  = UtqLmBitExtract<B, T>::run(W);
        const uint prev = UtqLmPrevLow<RATE_X2>::run(own, lane);
        lo32 = prev | (own << P);
        hi32 = UtqLmHiLow<P, (P + B > 32u)>::run(own);
    }
};

template <uint RATE_X2, uint T>
struct UtqLmLoHi<RATE_X2, T, true> {
    static inline void run(thread const uint* W, uint lane, thread uint& lo32, thread ulong& hi32) {
        constexpr uint S  = 4u * (RATE_X2 - 8u);
        constexpr uint P  = 16u - (RATE_X2 >> 1);
        constexpr uint PS = P + S;
        const uint hi   = W[T];
        const uint pre  = UtqLmBitExtract<S, T>::run(W + 8u);
        const uint prev = simd_shuffle(hi, (lane + 31u) & 31u) >> (32u - P);
        lo32 = prev | (pre << P) | uint(ulong(hi) << PS);
        hi32 = (ulong(pre) >> (32u - P)) | ((ulong(hi) << S) >> (32u - P));
    }
};

template <uint RATE_X2, uint T>
inline void utq_lm_tile_states(thread const uint* W, uint lane, thread uint (&s)[8]) {
    constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
    uint lo32; ulong hi32;
    UtqLmLoHi<RATE_X2, T>::run(W, lane, lo32, hi32);
    s[0] = utq_ext16<0u>(lo32, hi32);
    s[1] = utq_ext16<k_odd>(lo32, hi32);
    s[2] = utq_ext16<RATE_X2>(lo32, hi32);
    s[3] = utq_ext16<RATE_X2 + k_odd>(lo32, hi32);
    s[4] = utq_ext16<2u * RATE_X2>(lo32, hi32);
    s[5] = utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32);
    s[6] = utq_ext16<3u * RATE_X2>(lo32, hi32);
    s[7] = utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32);
}

template <uint RATE_X2, bool HIGH = (RATE_X2 >= 9u)>
struct UtqLmPackGroup;

template <uint RATE_X2>
struct UtqLmPackGroup<RATE_X2, false> {
    static inline void run(const thread ulong (&own)[8], thread uint (&out_w)[RATE_X2]) {
        constexpr uint B = 4u * RATE_X2;
        for (uint p = 0u; p < RATE_X2; ++p) out_w[p] = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            const uint bp = t * B;
            const uint wi = bp >> 5;
            const uint sh = bp & 31u;
            const uint v  = uint(own[t]);
            out_w[wi] |= (v << sh);
            if (sh + B > 32u) out_w[wi + 1u] |= (v >> (32u - sh));
        }
    }
};

template <uint RATE_X2>
struct UtqLmPackGroup<RATE_X2, true> {
    static inline void run(const thread ulong (&own)[8], thread uint (&out_w)[RATE_X2]) {
        constexpr uint S     = 4u * (RATE_X2 - 8u);
        constexpr uint SMASK = ~0u >> (32u - S);
        for (uint p = 8u; p < RATE_X2; ++p) out_w[p] = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            out_w[t] = uint(own[t] >> S);
            const uint pre = uint(own[t]) & SMASK;
            const uint bp  = t * S;
            const uint wi  = 8u + (bp >> 5);
            const uint sh  = bp & 31u;
            out_w[wi] |= (pre << sh);
            if (sh + S > 32u) out_w[wi + 1u] |= (pre >> (32u - sh));
        }
    }
};

template <uint RATE_X2>
inline void utq_transcode_v1_to_lm_impl(
    device uint* words_all,
    constant UtqTranscodeParams& p,
    uint lane,
    uint grp_idx
) {
    if (grp_idx >= p.n_groups_tot) return;
    constexpr uint nwords = 4u * RATE_X2;
    constexpr uint B      = 4u * RATE_X2;
    constexpr ulong BMASK = ~0ul >> (64u - B);
    device uint* g_ptr = words_all + ulong(grp_idx) * ulong(32u * RATE_X2);

    const uint bit0 = lane * B;
    const uint w0   = bit0 >> 5;
    const uint sh   = bit0 & 31u;

    ulong own[8];
    for (uint t = 0u; t < 8u; ++t) {
        const device uint* tw = g_ptr + t * nwords;
        const uint v0 = tw[w0];
        const uint v1 = (w0 + 1u < nwords) ? tw[w0 + 1u] : 0u;
        const uint v2 = (w0 + 2u < nwords) ? tw[w0 + 2u] : 0u;
        ulong bits = (ulong(v0) | (ulong(v1) << 32u)) >> sh;
        if (sh > 0u && sh + B > 64u) {
            bits |= ulong(v2) << (64u - sh);
        }
        own[t] = bits & BMASK;
    }

    uint out_w[RATE_X2];
    UtqLmPackGroup<RATE_X2>::run(own, out_w);

    simdgroup_barrier(mem_flags::mem_device);
    for (uint plane = 0u; plane < RATE_X2; ++plane) {
        g_ptr[plane * 32u + lane] = out_w[plane];
    }
}

// ============================================================================
// 1. FUSED 1-BIT s_u + ORTHONORMAL SYLVESTER FWHT-128 ACTIVATION PREP
// ============================================================================
inline void utq_fwht128(thread float4& v, uint lane) {
    #pragma unroll
    for (ushort d = 1u; d <= 16u; d <<= 1) {
        const float ox = simd_shuffle_xor(v.x, d);
        const float oy = simd_shuffle_xor(v.y, d);
        const float oz = simd_shuffle_xor(v.z, d);
        const float ow = simd_shuffle_xor(v.w, d);
        const bool lo = (lane & d) == 0u;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4((a0 + a1) * UTQ_HAD128_INV, (b0 + b1) * UTQ_HAD128_INV,
               (a0 - a1) * UTQ_HAD128_INV, (b0 - b1) * UTQ_HAD128_INV);
}

inline void utq_apply_su4(thread float4& v, const device uint* su_e, uint blk128, uint lane) {
    const uint su_w = su_e[(blk128 << 2) + (lane >> 3)];
    const uint sb   = (su_w >> ((lane & 7u) << 2)) & 0xFu;
    v.x = (sb & 1u) ? -v.x : v.x;
    v.y = (sb & 2u) ? -v.y : v.y;
    v.z = (sb & 4u) ? -v.z : v.z;
    v.w = (sb & 8u) ? -v.w : v.w;
}

// Decode / Verify Activation Prep: FP32 -> (1-bit s_u) -> H128 -> BF16 (zero FP16 overflow!)
kernel void utq_prep_bf16_su(
    const device float4* X_f32 [[buffer(0)]],
    const device uint*   su_all [[buffer(1)]],      // [K/32] if su_shared else [E, K/32]
    const device uint*   expert_ids [[buffer(2)]],  // [M_tot] (ignored if dense or su_shared)
    device bfloat4*      X_rot_bf16 [[buffer(3)]],
    constant UtqPrepParams& p [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint blk = tg.x;
    const uint row = tg.y * 4u + sg;
    if (row >= p.M_tot) return;
    const uint e = (p.is_moe != 0u && p.su_shared == 0u) ? expert_ids[row] : 0u;
    const device uint* su_e = su_all + ulong(e) * (p.K >> 5);
    const ulong idx4 = (ulong(row) * p.K + blk * 128u) / 4u + lane;
    float4 v = X_f32[idx4];
    utq_apply_su4(v, su_e, blk, lane);
    utq_fwht128(v, lane);
    X_rot_bf16[idx4] = bfloat4(v);
}

// Prefill Activation Prep: FP32 -> (1-bit s_u) -> H128 -> symmetric INT8 (g=128) + S_blk128 (with 2^-7 folded!)
kernel void utq_prep_i8_su(
    const device float4* X_f32 [[buffer(0)]],
    const device uint*   su_all [[buffer(1)]],
    const device uint*   expert_ids [[buffer(2)]],
    device char4*        Q_i8 [[buffer(3)]],
    device float*        S_blk128 [[buffer(4)]],
    constant UtqPrepParams& p [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint blk = tg.x;
    const uint row = tg.y * 4u + sg;
    if (row >= p.M_tot) return;
    const uint e = (p.is_moe != 0u && p.su_shared == 0u) ? expert_ids[row] : 0u;
    const device uint* su_e = su_all + ulong(e) * (p.K >> 5);
    const ulong idx4 = (ulong(row) * p.K + blk * 128u) / 4u + lane;
    float4 v = X_f32[idx4];
    utq_apply_su4(v, su_e, blk, lane);
    utq_fwht128(v, lane);
    float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    amax = simd_max(amax);
    const float sc  = (amax > 0.0f) ? (amax * UTQ_I8_SC_INV) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float4 q = clamp(rint(v * inv), -127.0f, 127.0f);
    Q_i8[idx4] = char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w));
    if (lane == 0u) S_blk128[ulong(row) * (p.K >> 7) + blk] = sc;
}

// ============================================================================
// 2. DETERMINISTIC 2-PASS SPLIT-K DECODE GEMV (MoE & Dense, TILE_32x8)
//    - Weights decoded from exact bit-exact half LUT (`m_i8 * 2^-7`)
//    - Activations read from BF16 `X_rot_bf16` (zero FP16 overflow!)
//    - Zero atomic_fetch_add: split_k > 1 writes partial[sk, group, b, row]
// ============================================================================
template <uint LUT_SZ>
struct UtqDecSm {
    alignas(16) ushort s_lut[LUT_SZ];
};

template <uint CB_ID, uint RATE_X2, uint B_TOK, uint LUT_SZ>
inline void utq_decode_impl(
    const device uint*   words_all,
    const device float*  s_row_all,
    const device bfloat* X_rot_bf16,
    const device uint*   expert_ids,
    device float*        Y_f32,
    const device ushort* lut_f16,
    constant UtqDecodeParams& p,
    threadgroup UtqDecSm<LUT_SZ>& sm,
    uint tid, uint sg, uint lane, uint2 tg
) {
    constexpr uint SHIFT  = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint nwords = 4u * RATE_X2;

    for (uint i = tid; i < LUT_SZ; i += 128u) sm.s_lut[i] = lut_f16[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rt = tg.x * 4u + sg;
    const uint g  = tg.y;
    const uint n_rt = p.N >> 5;
    if (rt >= n_rt || g >= p.n_groups) return;

    const uint e = expert_ids ? expert_ids[g] : g;
    const uint n_cb = p.K >> 3;
    const device uint* w_base = words_all + (ulong(e) * n_rt + rt) * ulong(n_cb) * nwords;
    const device bfloat* x_g  = X_rot_bf16 + ulong(g) * p.B_actual * p.K;

    float acc[B_TOK];
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) acc[b] = 0.0f;

    for (uint cb = 0u; cb < n_cb; ++cb) {
        const device uint* tw_g = w_base + ulong(cb) * nwords;
        uint st[8];
        utq_lane_states_shfl<RATE_X2>(tw_g, lane, st);

        const float4 w0 = float4(
            float(as_type<half>(sm.s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT])),
            float(as_type<half>(sm.s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT])),
            float(as_type<half>(sm.s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT])),
            float(as_type<half>(sm.s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT])));
        const float4 w1 = float4(
            float(as_type<half>(sm.s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT])),
            float(as_type<half>(sm.s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT])),
            float(as_type<half>(sm.s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT])),
            float(as_type<half>(sm.s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT])));

        const uint k0 = cb << 3;
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            if (b < p.B_actual) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_g + ulong(b) * p.K + k0);
                const float4 d = w0 * float4(xp[0]) + w1 * float4(xp[1]);
                acc[b] += (d.x + d.y) + (d.z + d.w);
            }
        }
    }

    const uint row = rt * 32u + lane;
    const float sc = s_row_all[ulong(e) * p.N + row];
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) {
        if (b < p.B_actual) {
            Y_f32[(ulong(g) * p.B_actual + b) * p.N + row] = acc[b] * sc;
        }
    }
}

template <uint LUT_SZ>
struct UtqDec1SgSm {
    alignas(16) ushort s_lut[LUT_SZ];
};

template <uint CB_ID, uint RATE_X2, uint B_TOK, uint LUT_SZ, bool RAGGED = false>
inline void utq_decode_splitk_impl(
    const device uint*   words_all,
    const device float*  s_row_all,
    const device bfloat* X_rot_bf16,
    const device uint*   expert_ids,
    device float*        Y_out_or_partial,
    const device ushort* lut_f16,
    constant UtqDecodeParams& p,
    threadgroup UtqDec1SgSm<LUT_SZ>& sm,
    uint lane, uint3 tg,
    const device uchar*  e_rate_cb = nullptr,
    const device ulong*  e_word_off = nullptr
) {
    constexpr uint SHIFT  = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint nwords = 4u * RATE_X2;

    const uint rt = tg.x;
    const uint g  = tg.y;
    const uint sk = tg.z;
    const uint n_rt = p.N >> 5;
    if (rt >= n_rt || g >= p.n_groups) return;

    const uint e = expert_ids ? expert_ids[g] : g;
    if (RAGGED && e_rate_cb[e] != uchar((CB_ID << 5u) | RATE_X2)) return;

    for (uint i = lane; i < LUT_SZ; i += 32u) sm.s_lut[i] = lut_f16[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_cb = p.K >> 3;
    const uint sk_tot = max(p.split_k, 1u);
    const uint cb_per = (n_cb + sk_tot - 1u) / sk_tot;
    const uint cb0 = sk * cb_per;
    const uint cb1 = min(cb0 + cb_per, n_cb);

    float acc[B_TOK];
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) acc[b] = 0.0f;

    if (cb0 < cb1) {
        const ulong exp_off = RAGGED ? e_word_off[e] : (ulong(e) * ulong(n_rt) * ulong(n_cb) * nwords);
        const device uint* w_base = words_all + exp_off + ulong(rt) * ulong(n_cb) * nwords;
        const device bfloat* x_g  = X_rot_bf16 + ulong(g) * p.B_actual * p.K;

        for (uint cb = cb0; cb < cb1; ++cb) {
            const device uint* tw_g = w_base + ulong(cb) * nwords;
            uint st[8];
            utq_lane_states_shfl<RATE_X2>(tw_g, lane, st);

            const float4 w0 = float4(
                float(as_type<half>(sm.s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT])),
                float(as_type<half>(sm.s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT])),
                float(as_type<half>(sm.s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT])),
                float(as_type<half>(sm.s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT])));
            const float4 w1 = float4(
                float(as_type<half>(sm.s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT])),
                float(as_type<half>(sm.s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT])),
                float(as_type<half>(sm.s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT])),
                float(as_type<half>(sm.s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT])));

            const uint k0 = cb << 3;
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                if (b < p.B_actual) {
                    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_g + ulong(b) * p.K + k0);
                    const float4 d = w0 * float4(xp[0]) + w1 * float4(xp[1]);
                    acc[b] += (d.x + d.y) + (d.z + d.w);
                }
            }
        }
    }

    const uint row = rt * 32u + lane;
    const ulong plane_stride = ulong(p.n_groups) * p.B_actual * p.N;
    if (sk_tot == 1u) {
        const float sc = s_row_all[ulong(e) * p.N + row];
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            if (b < p.B_actual) {
                Y_out_or_partial[(ulong(g) * p.B_actual + b) * p.N + row] = acc[b] * sc;
            }
        }
    } else {
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            if (b < p.B_actual) {
                const ulong idx = ulong(sk) * plane_stride + (ulong(g) * p.B_actual + b) * p.N + row;
                Y_out_or_partial[idx] = acc[b];
            }
        }
    }
}

template <uint CB_ID, uint RATE_X2, uint B_TOK, uint LUT_SZ, uint T>
inline void utq_dec_lm_accum_tile(
    thread const uint* W,
    const device bfloat* x_g,
    threadgroup const UtqDec1SgSm<LUT_SZ>& sm,
    constant UtqDecodeParams& p,
    uint lane,
    uint cb_base,
    thread float (&acc)[B_TOK]
) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    uint st[8];
    utq_lm_tile_states<RATE_X2, T>(W, lane, st);

    const float4 w0 = float4(
        float(as_type<half>(sm.s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT])),
        float(as_type<half>(sm.s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT])),
        float(as_type<half>(sm.s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT])),
        float(as_type<half>(sm.s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT])));
    const float4 w1 = float4(
        float(as_type<half>(sm.s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT])),
        float(as_type<half>(sm.s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT])),
        float(as_type<half>(sm.s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT])),
        float(as_type<half>(sm.s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT])));

    const uint k0 = (cb_base + T) << 3;
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) {
        if (b < p.B_actual) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_g + ulong(b) * p.K + k0);
            const float4 d = w0 * float4(xp[0]) + w1 * float4(xp[1]);
            acc[b] += (d.x + d.y) + (d.z + d.w);
        }
    }
}

template <uint CB_ID, uint RATE_X2, uint B_TOK, uint LUT_SZ, bool RAGGED = false>
inline void utq_decode_lm_splitk_impl(
    const device uint*   words_lm,
    const device float*  s_row_all,
    const device bfloat* X_rot_bf16,
    const device uint*   expert_ids,
    device float*        Y_out_or_partial,
    const device ushort* lut_f16,
    constant UtqDecodeParams& p,
    threadgroup UtqDec1SgSm<LUT_SZ>& sm,
    uint lane, uint3 tg,
    const device uchar*  e_rate_cb = nullptr,
    const device ulong*  e_word_off = nullptr
) {
    const uint rt = tg.x;
    const uint g  = tg.y;
    const uint sk = tg.z;
    const uint n_rt = p.N >> 5;
    if (rt >= n_rt || g >= p.n_groups) return;

    const uint e = expert_ids ? expert_ids[g] : g;
    if (RAGGED && e_rate_cb[e] != uchar((CB_ID << 5u) | RATE_X2)) return;

    for (uint i = lane; i < LUT_SZ; i += 32u) sm.s_lut[i] = lut_f16[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_grp   = p.K >> 6; // K/64 == (K/8)/8; K % 128 == 0 => always even!
    const uint sk_tot  = max(p.split_k, 1u);
    const uint grp_per = (n_grp + sk_tot - 1u) / sk_tot;
    const uint grp0    = sk * grp_per;
    const uint grp1    = min(grp0 + grp_per, n_grp);

    float acc[B_TOK];
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) acc[b] = 0.0f;

    if (grp0 < grp1) {
        constexpr uint grp_stride = 32u * RATE_X2;
        const ulong exp_off = RAGGED ? e_word_off[e] : (ulong(e) * ulong(n_rt) * ulong(n_grp) * ulong(grp_stride));
        const device uint* w_base = words_lm + exp_off + ulong(rt) * ulong(n_grp) * ulong(grp_stride);
        const device bfloat* x_g  = X_rot_bf16 + ulong(g) * p.B_actual * p.K;

        for (uint grp = grp0; grp < grp1; ++grp) {
            const device uint* gp = w_base + ulong(grp) * ulong(grp_stride);
            uint W[RATE_X2];
            #pragma unroll
            for (uint plane = 0u; plane < RATE_X2; ++plane) {
                W[plane] = gp[plane * 32u + lane];
            }
            const uint cb_base = grp << 3;
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 0u>(W, x_g, sm, p, lane, cb_base, acc);
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 1u>(W, x_g, sm, p, lane, cb_base, acc);
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 2u>(W, x_g, sm, p, lane, cb_base, acc);
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 3u>(W, x_g, sm, p, lane, cb_base, acc);
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 4u>(W, x_g, sm, p, lane, cb_base, acc);
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 5u>(W, x_g, sm, p, lane, cb_base, acc);
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 6u>(W, x_g, sm, p, lane, cb_base, acc);
            utq_dec_lm_accum_tile<CB_ID, RATE_X2, B_TOK, LUT_SZ, 7u>(W, x_g, sm, p, lane, cb_base, acc);
        }
    }

    const uint row = rt * 32u + lane;
    const ulong plane_stride = ulong(p.n_groups) * p.B_actual * p.N;
    if (sk_tot == 1u) {
        const float sc = s_row_all[ulong(e) * p.N + row];
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            if (b < p.B_actual) {
                Y_out_or_partial[(ulong(g) * p.B_actual + b) * p.N + row] = acc[b] * sc;
            }
        }
    } else {
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            if (b < p.B_actual) {
                const ulong idx = ulong(sk) * plane_stride + (ulong(g) * p.B_actual + b) * p.N + row;
                Y_out_or_partial[idx] = acc[b];
            }
        }
    }
}

// Deterministic Pass-2 Split-K reduction in fixed sk = 0..split_k-1 order + s_row_eff scale
kernel void utq_splitk_reduce_f32(
    const device float* partial    [[buffer(0)]], // [split_k, n_groups, B_actual, N]
    const device float* s_row_all  [[buffer(1)]], // [E, N]
    const device uint*  expert_ids [[buffer(2)]], // [n_groups] (or nullptr for dense)
    device float*       Y_out      [[buffer(3)]], // [n_groups, B_actual, N]
    constant UtqSplitKReduceParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    const uint row = gid.x;
    const uint b   = gid.y;
    const uint g   = gid.z;
    if (row >= p.N || b >= p.B_actual || g >= p.n_groups) return;
    const uint e = expert_ids ? expert_ids[g] : g;
    const ulong plane_stride = ulong(p.n_groups) * p.B_actual * p.N;
    const ulong base_idx = (ulong(g) * p.B_actual + b) * p.N + row;
    float sum = 0.0f;
    for (uint sk = 0u; sk < p.split_k; ++sk) {
        sum += partial[ulong(sk) * plane_stride + base_idx];
    }
    Y_out[base_idx] = sum * s_row_all[ulong(e) * p.N + row];
}

// ============================================================================
// 3. METAL 4 NAX INT8 GROUPED/DENSE PREFILL GEMM
//    - `utq_pre_i8_cb{CB}_r{R}`: 32x32x128 tile (4 SGs, CAP=8, compact 4 KiB
//      s_W, coalesced uint4 UtqPreBurst4, is_valid_element guard, full-tile
//      dT.store when m_cnt==32)
//    - `utq_pre_i8_t64_cb{CB}_r{R}`: 64x64x128 tile (8 SGs, CAP=16, 8 KiB s_W
//      <= 15.25 KiB TG SRAM across all rates, GRP=8 M-band L2 tile swizzle,
//      2x arithmetic intensity)
//    (Cooperative-tensor validity mask, relaxed=false, M-band L2 swizzle, and
//    full-tile dT.store adapted from / inspired by davidtai/turbonax, Apache-2.0)
// ============================================================================
#if __METAL_VERSION__ >= 400
template <int CAP>
struct UtqPreFullMask {
    static constant constexpr ulong value = (1ul << uint(CAP)) - 1ul;
};
template <>
struct UtqPreFullMask<64> {
    static constant constexpr ulong value = ~0ul;
};

template <int CAP, typename C>
inline ulong utq_pre_held_mask(thread C& c, thread bool& over) {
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

template <bool NONZERO_OFF>
struct UtqPreFunnelR {
    static inline uint run(uint lo, uint hi, uint off, uint) {
        return (lo >> off) | (hi << (32u - off));
    }
};
template <>
struct UtqPreFunnelR<false> {
    static inline uint run(uint lo, uint hi, uint off, uint rsh) {
        return (lo >> off) | ((hi << rsh) << 1u);
    }
};

template <bool TWO_WORD, bool NONZERO_OFF>
struct UtqPreHi32Tg {
    static inline uint build(const threadgroup uint* tw, uint i2, bool v2, uint t1, uint off, uint rsh) {
        const uint t2 = v2 ? tw[i2] : 0u;
        return UtqPreFunnelR<NONZERO_OFF>::run(t1, t2, off, rsh);
    }
};
template <bool NONZERO_OFF>
struct UtqPreHi32Tg<true, NONZERO_OFF> {
    static inline uint build(const threadgroup uint*, uint, bool, uint t1, uint off, uint) {
        return t1 >> off;
    }
};

template <uint NVEC4, bool WIDE = (NVEC4 > 32u)>
struct UtqPreBurst4 {
    static inline void copy(const device packed_uint4* src4, threadgroup uint4* dst4, uint lane) {
        if (lane < NVEC4) dst4[lane] = uint4(src4[lane]);
    }
};
template <uint NVEC4>
struct UtqPreBurst4<NVEC4, true> {
    static inline void copy(const device packed_uint4* src4, threadgroup uint4* dst4, uint lane) {
        dst4[lane] = uint4(src4[lane]);
        if (lane + 32u < NVEC4) dst4[lane + 32u] = uint4(src4[lane + 32u]);
    }
};

template <uint LUT_SZ, uint RATE_X2>
struct UtqPreSm {
    alignas(16) int8_t s_W[32u * 128u];
    alignas(16) uint   s_tw[4u * 4u * 4u * RATE_X2];
    alignas(16) int8_t s_lut[LUT_SZ];
    alignas(16) float  s_as[32];
};

template <uint CB_ID, uint RATE_X2, uint LUT_SZ, bool RAGGED = false>
inline void utq_prefill_nax_i8_impl(
    const device uint*          words_all,
    const device float*         s_row_all,
    const device int8_t*        Q_i8,
    const device float*         S_blk128,
    const device UtqExpertTile* tiles,
    device float*               Y_f32,
    const device int8_t*        lut_i8,
    constant UtqPrefillParams&  p,
    threadgroup UtqPreSm<LUT_SZ, RATE_X2>& sm,
    uint tid, uint sg, uint lane, uint2 tg,
    const device uchar*         e_rate_cb = nullptr,
    const device ulong*         e_word_off = nullptr
) {
    constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint nwords      = 4u * RATE_X2;
    constexpr uint nvec4       = 4u * RATE_X2;
    constexpr uint k_even      = RATE_X2 >> 1;
    constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9u);
    constexpr int  CAP         = 8;

    if (tg.y >= p.n_tiles) return;
    const UtqExpertTile et = tiles[tg.y];
    const uint rt   = tg.x;
    const uint n_rt = p.N >> 5;
    if (rt >= n_rt || et.m_cnt == 0u) return;
    if (RAGGED && e_rate_cb[et.expert] != uchar((CB_ID << 5u) | RATE_X2)) return;

    const device char4* lut4 = reinterpret_cast<const device char4*>(lut_i8);
    threadgroup char4* slut4 = reinterpret_cast<threadgroup char4*>(sm.s_lut);
    for (uint i = tid; i < (LUT_SZ >> 2); i += 128u) slut4[i] = lut4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_cb   = p.K >> 3;
    const uint n_b128 = p.K >> 7;
    const uint m_cnt  = min(et.m_cnt, 32u);
    const ulong exp_off = RAGGED ? e_word_off[et.expert] : (ulong(et.expert) * ulong(n_rt) * ulong(n_cb) * nwords);
    const device uint* w_base = words_all + exp_off + ulong(rt) * ulong(n_cb) * nwords;

    const uint b0   = 16u + 4u * lane * RATE_X2 + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5u) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    threadgroup uint*  s_tw_sg = sm.s_tw + sg * 4u * nwords;
    threadgroup uint4* dst4    = reinterpret_cast<threadgroup uint4*>(s_tw_sg);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(Q_i8) + size_t(et.m_start) * size_t(p.K),
        dextents<int32_t, 2>(int(p.K), int(m_cnt)),
        array<int32_t, 2>({1, int(p.K)}));
    tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> tW(
        sm.s_W, extents<int, 128, 32>(), array<int, 2>({1, 128}));

    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0  = tA.slice<128, 32>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), int32_t>();

    bool over = false;
    const ulong hm       = utq_pre_held_mask<CAP>(part, over);
    const bool  all_held = (hm == UtqPreFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    for (uint blk = 0u; blk < n_b128; ++blk) {
        if (tid < 32u) {
            sm.s_as[tid] = (tid < m_cnt) ? S_blk128[ulong(et.m_start + tid) * n_b128 + blk] : 0.0f;
        }
        const device packed_uint4* src4 = reinterpret_cast<const device packed_uint4*>(w_base + ulong(blk * 16u + sg * 4u) * nwords);
        UtqPreBurst4<nvec4>::copy(src4, dst4, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const threadgroup uint* tw = s_tw_sg + t * nwords;
            const uint t0   = tw[i0];
            const uint t1   = v1 ? tw[i1] : 0u;
            const uint lo32 = UtqPreFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
            const uint high = UtqPreHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
            const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);
            const char4 w0 = char4(
                sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
            const char4 w1 = char4(
                sm.s_lut[(utq_ext16<2u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
            const uint k8 = sg * 4u + t;
            *reinterpret_cast<threadgroup char4*>(sm.s_W + lane * 128u + k8 * 8u)      = w0;
            *reinterpret_cast<threadgroup char4*>(sm.s_W + lane * 128u + k8 * 8u + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice<128, 32>(int(blk * 128u), 0);
        op.run(sA, tW, part);
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                const uint mr = uint(part.get_multidimensional_index(i)[1]);
                acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    const uint mr = uint(part.get_multidimensional_index(i)[1]);
                    acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
                }
            }
        }
        if (blk + 1u < n_b128) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* sr_e = s_row_all + ulong(et.expert) * p.N + rt * 32u;
    auto dT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), float>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = NAN;
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            const uint nc = uint(dT.get_multidimensional_index(i)[0]);
            dT[i] = acc[i] * sr_e[nc];
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                const uint nc = uint(dT.get_multidimensional_index(i)[0]);
                dT[i] = acc[i] * sr_e[nc];
            }
        }
    }
    if (m_cnt == 32u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
            Y_f32 + size_t(et.m_start) * size_t(p.N) + size_t(rt * 32u),
            dextents<int32_t, 2>(32, 32),
            array<int32_t, 2>({1, int(p.N)}));
        dT.store(tC);
    } else {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) {
                const auto idx = dT.get_multidimensional_index(i);
                const uint nc  = uint(idx[0]);
                const uint mr  = uint(idx[1]);
                if (mr < m_cnt) {
                    Y_f32[ulong(et.m_start + mr) * p.N + rt * 32u + nc] = dT[i];
                }
            }
        }
    }
}

template <uint LUT_SZ, uint RATE_X2>
struct UtqPre64Sm {
    alignas(16) int8_t s_W[64u * 128u];
    alignas(16) uint   s_tw[8u * 4u * 4u * RATE_X2];
    alignas(16) int8_t s_lut[LUT_SZ];
    alignas(16) float  s_as[64];
};

// Wider 64x64x128 grouped/dense NAX INT8 prefill (8 SGs, CAP=16, <=15.25 KiB TG SRAM)
template <uint CB_ID, uint RATE_X2, uint LUT_SZ>
inline void utq_prefill_nax_i8_t64_impl(
    const device uint*          words_all,
    const device float*         s_row_all,
    const device int8_t*        Q_i8,
    const device float*         S_blk128,
    const device UtqExpertTile* tiles,
    device float*               Y_f32,
    const device int8_t*        lut_i8,
    constant UtqPrefillParams&  p,
    threadgroup UtqPre64Sm<LUT_SZ, RATE_X2>& sm,
    uint tid, uint sg, uint lane, uint2 tg
) {
    constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint nwords      = 4u * RATE_X2;
    constexpr uint nvec4       = 4u * RATE_X2;
    constexpr uint k_even      = RATE_X2 >> 1;
    constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9u);
    constexpr int  CAP         = 16;

    const device char4* lut4 = reinterpret_cast<const device char4*>(lut_i8);
    threadgroup char4* slut4 = reinterpret_cast<threadgroup char4*>(sm.s_lut);
    for (uint i = tid; i < (LUT_SZ >> 2); i += 256u) slut4[i] = lut4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_rt = p.N >> 5;
    const uint tn_tot = (n_rt + 1u) >> 1;
    const uint tm_tot = p.n_tiles;
    const uint lin_t  = tg.y * tn_tot + tg.x;
    if (lin_t >= tm_tot * tn_tot) return;
    // TurboNAX-inspired M-band L2 swizzle (GRP=8): keeps expert weights hot across adjacent M tiles
    const uint grp    = min(8u, tm_tot);
    const uint full_m = (tm_tot / grp) * grp * tn_tot;
    uint tm_base, band_h, t_band;
    if (lin_t < full_m) {
        tm_base = (lin_t / (grp * tn_tot)) * grp;
        band_h  = grp;
        t_band  = lin_t % (grp * tn_tot);
    } else {
        tm_base = (tm_tot / grp) * grp;
        band_h  = tm_tot - tm_base;
        t_band  = lin_t - full_m;
    }
    const uint tile_idx = tm_base + (t_band % band_h);
    const uint tn_idx   = t_band / band_h;
    const UtqExpertTile et = tiles[tile_idx];
    const uint rt0  = tn_idx * 2u;
    if (rt0 >= n_rt || et.m_cnt == 0u) return;

    const uint n_cb   = p.K >> 3;
    const uint n_b128 = p.K >> 7;
    const uint m_cnt  = min(et.m_cnt, 64u);
    const uint n_cnt  = min(p.N - rt0 * 32u, 64u);

    const uint rti      = sg >> 2;
    const uint g4       = sg & 3u;
    const uint rt       = rt0 + rti;
    const bool rt_valid = (rt < n_rt);
    const device uint* w_base = words_all + (ulong(et.expert) * n_rt + rt) * ulong(n_cb) * nwords;

    const uint b0   = 16u + 4u * lane * RATE_X2 + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5u) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    threadgroup uint*  s_tw_sg = sm.s_tw + sg * 4u * nwords;
    threadgroup uint4* dst4    = reinterpret_cast<threadgroup uint4*>(s_tw_sg);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(Q_i8) + size_t(et.m_start) * size_t(p.K),
        dextents<int32_t, 2>(int(p.K), int(m_cnt)),
        array<int32_t, 2>({1, int(p.K)}));
    tensor<threadgroup int8_t, extents<int, 128, 64>, tensor_inline> tW(
        sm.s_W, extents<int, 128, 64>(), array<int, 2>({1, 128}));

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto sA0  = tA.slice<128, 64>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), int32_t>();

    bool over = false;
    const ulong hm       = utq_pre_held_mask<CAP>(part, over);
    const bool  all_held = (hm == UtqPreFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    if (!rt_valid) {
        const uint row_local = rti * 32u + lane;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint k_local = (g4 * 4u + t) * 8u;
            *reinterpret_cast<threadgroup char4*>(sm.s_W + row_local * 128u + k_local)      = char4(0);
            *reinterpret_cast<threadgroup char4*>(sm.s_W + row_local * 128u + k_local + 4u) = char4(0);
        }
    }

    for (uint blk = 0u; blk < n_b128; ++blk) {
        if (tid < 64u) {
            sm.s_as[tid] = (tid < m_cnt) ? S_blk128[ulong(et.m_start + tid) * n_b128 + blk] : 0.0f;
        }
        if (rt_valid) {
            const device packed_uint4* src4 = reinterpret_cast<const device packed_uint4*>(w_base + ulong(blk * 16u + g4 * 4u) * nwords);
            UtqPreBurst4<nvec4>::copy(src4, dst4, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const threadgroup uint* tw = s_tw_sg + t * nwords;
                const uint t0   = tw[i0];
                const uint t1   = v1 ? tw[i1] : 0u;
                const uint lo32 = UtqPreFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
                const uint high = UtqPreHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
                const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);
                const char4 w0 = char4(
                    sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    sm.s_lut[(utq_ext16<RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    sm.s_lut[(utq_ext16<RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
                const char4 w1 = char4(
                    sm.s_lut[(utq_ext16<2u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    sm.s_lut[(utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    sm.s_lut[(utq_ext16<3u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    sm.s_lut[(utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
                const uint row_local = rti * 32u + lane;
                const uint k_local   = (g4 * 4u + t) * 8u;
                *reinterpret_cast<threadgroup char4*>(sm.s_W + row_local * 128u + k_local)      = w0;
                *reinterpret_cast<threadgroup char4*>(sm.s_W + row_local * 128u + k_local + 4u) = w1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice<128, 64>(int(blk * 128u), 0);
        op.run(sA, tW, part);
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                const uint mr = uint(part.get_multidimensional_index(i)[1]);
                acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    const uint mr = uint(part.get_multidimensional_index(i)[1]);
                    acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
                }
            }
        }
        if (blk + 1u < n_b128) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* sr_e = s_row_all + ulong(et.expert) * p.N + rt0 * 32u;
    auto dT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), float>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = NAN;
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            const uint nc = uint(dT.get_multidimensional_index(i)[0]);
            dT[i] = acc[i] * sr_e[min(nc, n_cnt - 1u)];
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                const uint nc = uint(dT.get_multidimensional_index(i)[0]);
                dT[i] = acc[i] * sr_e[min(nc, n_cnt - 1u)];
            }
        }
    }
    if (m_cnt == 64u && n_cnt == 64u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
            Y_f32 + size_t(et.m_start) * size_t(p.N) + size_t(rt0 * 32u),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, int(p.N)}));
        dT.store(tC);
    } else {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) {
                const auto idx = dT.get_multidimensional_index(i);
                const uint nc  = uint(idx[0]);
                const uint mr  = uint(idx[1]);
                if (mr < m_cnt && nc < n_cnt) {
                    Y_f32[ulong(et.m_start + mr) * p.N + rt0 * 32u + nc] = dT[i];
                }
            }
        }
    }
}

template <uint CB_ID, uint RATE_X2, uint T>
inline void utq_pre_lm_store_tile(
    thread const uint* W,
    const threadgroup int8_t* s_lut,
    threadgroup int8_t* s_W_row,
    uint lane,
    uint k_local_tile
) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    uint st[8];
    utq_lm_tile_states<RATE_X2, T>(W, lane, st);
    const char4 w0 = char4(
        s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT]);
    const char4 w1 = char4(
        s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT]);
    *reinterpret_cast<threadgroup char4*>(s_W_row + k_local_tile * 8u)      = w0;
    *reinterpret_cast<threadgroup char4*>(s_W_row + k_local_tile * 8u + 4u) = w1;
}

template <uint LUT_SZ>
struct UtqPreLmSm {
    alignas(16) int8_t s_W[32u * 128u];
    alignas(16) int8_t s_lut[LUT_SZ];
    alignas(16) float  s_as[32];
};

template <uint CB_ID, uint RATE_X2, uint LUT_SZ, bool RAGGED = false>
inline void utq_prefill_nax_i8_lm_impl(
    const device uint*          words_lm,
    const device float*         s_row_all,
    const device int8_t*        Q_i8,
    const device float*         S_blk128,
    const device UtqExpertTile* tiles,
    device float*               Y_f32,
    const device int8_t*        lut_i8,
    constant UtqPrefillParams&  p,
    threadgroup UtqPreLmSm<LUT_SZ>& sm,
    uint tid, uint sg, uint lane, uint2 tg,
    const device uchar*         e_rate_cb = nullptr,
    const device ulong*         e_word_off = nullptr
) {
    constexpr uint grp_stride = 32u * RATE_X2;
    constexpr int  CAP        = 8;

    if (tg.y >= p.n_tiles) return;
    const UtqExpertTile et = tiles[tg.y];
    const uint rt   = tg.x;
    const uint n_rt = p.N >> 5;
    if (rt >= n_rt || et.m_cnt == 0u) return;
    if (RAGGED && e_rate_cb[et.expert] != uchar((CB_ID << 5u) | RATE_X2)) return;

    const device char4* lut4 = reinterpret_cast<const device char4*>(lut_i8);
    threadgroup char4* slut4 = reinterpret_cast<threadgroup char4*>(sm.s_lut);
    for (uint i = tid; i < (LUT_SZ >> 2); i += 128u) slut4[i] = lut4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_grp  = p.K >> 6;
    const uint n_b128 = p.K >> 7;
    const uint m_cnt  = min(et.m_cnt, 32u);
    const ulong exp_off = RAGGED ? e_word_off[et.expert] : (ulong(et.expert) * ulong(n_rt) * ulong(n_grp) * ulong(grp_stride));
    const device uint* w_base = words_lm + exp_off + ulong(rt) * ulong(n_grp) * ulong(grp_stride);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(Q_i8) + size_t(et.m_start) * size_t(p.K),
        dextents<int32_t, 2>(int(p.K), int(m_cnt)),
        array<int32_t, 2>({1, int(p.K)}));
    tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> tW(
        sm.s_W, extents<int, 128, 32>(), array<int, 2>({1, 128}));

    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0  = tA.slice<128, 32>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), int32_t>();

    bool over = false;
    const ulong hm       = utq_pre_held_mask<CAP>(part, over);
    const bool  all_held = (hm == UtqPreFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    const uint grp_off = sg >> 1;
    const uint half_id = sg & 1u;
    threadgroup int8_t* s_W_row = sm.s_W + lane * 128u;

    for (uint blk = 0u; blk < n_b128; ++blk) {
        if (tid < 32u) {
            sm.s_as[tid] = (tid < m_cnt) ? S_blk128[ulong(et.m_start + tid) * n_b128 + blk] : 0.0f;
        }
        const device uint* gp = w_base + ulong(blk * 2u + grp_off) * ulong(grp_stride);
        uint W[RATE_X2];
        #pragma unroll
        for (uint plane = 0u; plane < RATE_X2; ++plane) {
            W[plane] = gp[plane * 32u + lane];
        }
        const uint k_base = grp_off * 8u;
        if (half_id == 0u) {
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 0u>(W, sm.s_lut, s_W_row, lane, k_base + 0u);
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 1u>(W, sm.s_lut, s_W_row, lane, k_base + 1u);
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 2u>(W, sm.s_lut, s_W_row, lane, k_base + 2u);
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 3u>(W, sm.s_lut, s_W_row, lane, k_base + 3u);
        } else {
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 4u>(W, sm.s_lut, s_W_row, lane, k_base + 4u);
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 5u>(W, sm.s_lut, s_W_row, lane, k_base + 5u);
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 6u>(W, sm.s_lut, s_W_row, lane, k_base + 6u);
            utq_pre_lm_store_tile<CB_ID, RATE_X2, 7u>(W, sm.s_lut, s_W_row, lane, k_base + 7u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice<128, 32>(int(blk * 128u), 0);
        op.run(sA, tW, part);
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                const uint mr = uint(part.get_multidimensional_index(i)[1]);
                acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    const uint mr = uint(part.get_multidimensional_index(i)[1]);
                    acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
                }
            }
        }
        if (blk + 1u < n_b128) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* sr_e = s_row_all + ulong(et.expert) * p.N + rt * 32u;
    auto dT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), float>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = NAN;
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            const uint nc = uint(dT.get_multidimensional_index(i)[0]);
            dT[i] = acc[i] * sr_e[nc];
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                const uint nc = uint(dT.get_multidimensional_index(i)[0]);
                dT[i] = acc[i] * sr_e[nc];
            }
        }
    }
    if (m_cnt == 32u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
            Y_f32 + size_t(et.m_start) * size_t(p.N) + size_t(rt * 32u),
            dextents<int32_t, 2>(32, 32),
            array<int32_t, 2>({1, int(p.N)}));
        dT.store(tC);
    } else {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) {
                const auto idx = dT.get_multidimensional_index(i);
                const uint nc  = uint(idx[0]);
                const uint mr  = uint(idx[1]);
                if (mr < m_cnt) {
                    Y_f32[ulong(et.m_start + mr) * p.N + rt * 32u + nc] = dT[i];
                }
            }
        }
    }
}

template <uint LUT_SZ>
struct UtqPre64LmSm {
    alignas(16) int8_t s_W[64u * 128u];
    alignas(16) int8_t s_lut[LUT_SZ];
    alignas(16) float  s_as[64];
};

template <uint CB_ID, uint RATE_X2, uint LUT_SZ>
inline void utq_prefill_nax_i8_t64_lm_impl(
    const device uint*          words_lm,
    const device float*         s_row_all,
    const device int8_t*        Q_i8,
    const device float*         S_blk128,
    const device UtqExpertTile* tiles,
    device float*               Y_f32,
    const device int8_t*        lut_i8,
    constant UtqPrefillParams&  p,
    threadgroup UtqPre64LmSm<LUT_SZ>& sm,
    uint tid, uint sg, uint lane, uint2 tg
) {
    constexpr uint grp_stride = 32u * RATE_X2;
    constexpr int  CAP        = 16;

    const device char4* lut4 = reinterpret_cast<const device char4*>(lut_i8);
    threadgroup char4* slut4 = reinterpret_cast<threadgroup char4*>(sm.s_lut);
    for (uint i = tid; i < (LUT_SZ >> 2); i += 256u) slut4[i] = lut4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_rt = p.N >> 5;
    const uint tn_tot = (n_rt + 1u) >> 1;
    const uint tm_tot = p.n_tiles;
    const uint lin_t  = tg.y * tn_tot + tg.x;
    if (lin_t >= tm_tot * tn_tot) return;
    const uint grp    = min(8u, tm_tot);
    const uint full_m = (tm_tot / grp) * grp * tn_tot;
    uint tm_base, band_h, t_band;
    if (lin_t < full_m) {
        tm_base = (lin_t / (grp * tn_tot)) * grp;
        band_h  = grp;
        t_band  = lin_t % (grp * tn_tot);
    } else {
        tm_base = (tm_tot / grp) * grp;
        band_h  = tm_tot - tm_base;
        t_band  = lin_t - full_m;
    }
    const uint tile_idx = tm_base + (t_band % band_h);
    const uint tn_idx   = t_band / band_h;
    const UtqExpertTile et = tiles[tile_idx];
    const uint rt0  = tn_idx * 2u;
    if (rt0 >= n_rt || et.m_cnt == 0u) return;

    const uint n_grp  = p.K >> 6;
    const uint n_b128 = p.K >> 7;
    const uint m_cnt  = min(et.m_cnt, 64u);
    const uint n_cnt  = min(p.N - rt0 * 32u, 64u);

    const uint rti      = sg >> 2;
    const uint g4       = sg & 3u;
    const uint rt       = rt0 + rti;
    const bool rt_valid = (rt < n_rt);
    const device uint* w_base = words_lm + (ulong(et.expert) * n_rt + rt) * ulong(n_grp) * ulong(grp_stride);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(Q_i8) + size_t(et.m_start) * size_t(p.K),
        dextents<int32_t, 2>(int(p.K), int(m_cnt)),
        array<int32_t, 2>({1, int(p.K)}));
    tensor<threadgroup int8_t, extents<int, 128, 64>, tensor_inline> tW(
        sm.s_W, extents<int, 128, 64>(), array<int, 2>({1, 128}));

    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto sA0  = tA.slice<128, 64>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), int32_t>();

    bool over = false;
    const ulong hm       = utq_pre_held_mask<CAP>(part, over);
    const bool  all_held = (hm == UtqPreFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    if (!rt_valid) {
        const uint row_local = rti * 32u + lane;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint k_local = (g4 * 4u + t) * 8u;
            *reinterpret_cast<threadgroup char4*>(sm.s_W + row_local * 128u + k_local)      = char4(0);
            *reinterpret_cast<threadgroup char4*>(sm.s_W + row_local * 128u + k_local + 4u) = char4(0);
        }
    }

    const uint grp_off = g4 >> 1;
    const uint half_id = g4 & 1u;
    threadgroup int8_t* s_W_row = sm.s_W + (rti * 32u + lane) * 128u;

    for (uint blk = 0u; blk < n_b128; ++blk) {
        if (tid < 64u) {
            sm.s_as[tid] = (tid < m_cnt) ? S_blk128[ulong(et.m_start + tid) * n_b128 + blk] : 0.0f;
        }
        if (rt_valid) {
            const device uint* gp = w_base + ulong(blk * 2u + grp_off) * ulong(grp_stride);
            uint W[RATE_X2];
            #pragma unroll
            for (uint plane = 0u; plane < RATE_X2; ++plane) {
                W[plane] = gp[plane * 32u + lane];
            }
            const uint k_base = grp_off * 8u;
            if (half_id == 0u) {
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 0u>(W, sm.s_lut, s_W_row, lane, k_base + 0u);
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 1u>(W, sm.s_lut, s_W_row, lane, k_base + 1u);
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 2u>(W, sm.s_lut, s_W_row, lane, k_base + 2u);
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 3u>(W, sm.s_lut, s_W_row, lane, k_base + 3u);
            } else {
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 4u>(W, sm.s_lut, s_W_row, lane, k_base + 4u);
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 5u>(W, sm.s_lut, s_W_row, lane, k_base + 5u);
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 6u>(W, sm.s_lut, s_W_row, lane, k_base + 6u);
                utq_pre_lm_store_tile<CB_ID, RATE_X2, 7u>(W, sm.s_lut, s_W_row, lane, k_base + 7u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice<128, 64>(int(blk * 128u), 0);
        op.run(sA, tW, part);
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                const uint mr = uint(part.get_multidimensional_index(i)[1]);
                acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    const uint mr = uint(part.get_multidimensional_index(i)[1]);
                    acc[i] = fma(float(part[i]), sm.s_as[mr], acc[i]);
                }
            }
        }
        if (blk + 1u < n_b128) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* sr_e = s_row_all + ulong(et.expert) * p.N + rt0 * 32u;
    auto dT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), float>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = NAN;
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            const uint nc = uint(dT.get_multidimensional_index(i)[0]);
            dT[i] = acc[i] * sr_e[min(nc, n_cnt - 1u)];
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                const uint nc = uint(dT.get_multidimensional_index(i)[0]);
                dT[i] = acc[i] * sr_e[min(nc, n_cnt - 1u)];
            }
        }
    }
    if (m_cnt == 64u && n_cnt == 64u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
            Y_f32 + size_t(et.m_start) * size_t(p.N) + size_t(rt0 * 32u),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, int(p.N)}));
        dT.store(tC);
    } else {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) {
                const auto idx = dT.get_multidimensional_index(i);
                const uint nc  = uint(idx[0]);
                const uint mr  = uint(idx[1]);
                if (mr < m_cnt && nc < n_cnt) {
                    Y_f32[ulong(et.m_start + mr) * p.N + rt0 * 32u + nc] = dT[i];
                }
            }
        }
    }
}
#endif // __METAL_VERSION__ >= 400

// ============================================================================
// 4. KERNEL INSTANTIATIONS (cb=0: 1.0..3.5b; cb=1,2: 4.0..6.0b) + FUSED MULTI-RATE
// ============================================================================
template <uint RATE_X2>
inline float utq_dec_rag_can_rate(
    const device uint* w_base,
    const device bfloat* x_g,
    const threadgroup ushort* s_lut,
    uint shift,
    uint cb0, uint cb1, uint lane
) {
    constexpr uint nwords = 4u * RATE_X2;
    float acc = 0.0f;
    for (uint cb = cb0; cb < cb1; ++cb) {
        uint st[8];
        utq_lane_states_shfl<RATE_X2>(w_base + ulong(cb) * nwords, lane, st);
        const float4 w0 = float4(
            float(as_type<half>(s_lut[(st[0] * UTQ_MUL_CONST) >> shift])),
            float(as_type<half>(s_lut[(st[1] * UTQ_MUL_CONST) >> shift])),
            float(as_type<half>(s_lut[(st[2] * UTQ_MUL_CONST) >> shift])),
            float(as_type<half>(s_lut[(st[3] * UTQ_MUL_CONST) >> shift])));
        const float4 w1 = float4(
            float(as_type<half>(s_lut[(st[4] * UTQ_MUL_CONST) >> shift])),
            float(as_type<half>(s_lut[(st[5] * UTQ_MUL_CONST) >> shift])),
            float(as_type<half>(s_lut[(st[6] * UTQ_MUL_CONST) >> shift])),
            float(as_type<half>(s_lut[(st[7] * UTQ_MUL_CONST) >> shift])));
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_g + (cb << 3));
        const float4 d = w0 * float4(xp[0]) + w1 * float4(xp[1]);
        acc += (d.x + d.y) + (d.z + d.w);
    }
    return acc;
}

template <uint RATE_X2, uint T>
inline void utq_dec_lm_rag_tile(
    thread const uint* W,
    const device bfloat* x_g,
    const threadgroup ushort* s_lut,
    uint shift, uint lane, uint cb_base,
    thread float& acc
) {
    uint st[8];
    utq_lm_tile_states<RATE_X2, T>(W, lane, st);
    const float4 w0 = float4(
        float(as_type<half>(s_lut[(st[0] * UTQ_MUL_CONST) >> shift])),
        float(as_type<half>(s_lut[(st[1] * UTQ_MUL_CONST) >> shift])),
        float(as_type<half>(s_lut[(st[2] * UTQ_MUL_CONST) >> shift])),
        float(as_type<half>(s_lut[(st[3] * UTQ_MUL_CONST) >> shift])));
    const float4 w1 = float4(
        float(as_type<half>(s_lut[(st[4] * UTQ_MUL_CONST) >> shift])),
        float(as_type<half>(s_lut[(st[5] * UTQ_MUL_CONST) >> shift])),
        float(as_type<half>(s_lut[(st[6] * UTQ_MUL_CONST) >> shift])),
        float(as_type<half>(s_lut[(st[7] * UTQ_MUL_CONST) >> shift])));
    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_g + ((cb_base + T) << 3));
    const float4 d = w0 * float4(xp[0]) + w1 * float4(xp[1]);
    acc += (d.x + d.y) + (d.z + d.w);
}

template <uint RATE_X2>
inline float utq_dec_rag_lm_rate(
    const device uint* w_base,
    const device bfloat* x_g,
    const threadgroup ushort* s_lut,
    uint shift,
    uint grp0, uint grp1, uint lane
) {
    constexpr uint grp_stride = 32u * RATE_X2;
    float acc = 0.0f;
    for (uint grp = grp0; grp < grp1; ++grp) {
        const device uint* gp = w_base + ulong(grp) * ulong(grp_stride);
        uint W[RATE_X2];
        #pragma unroll
        for (uint plane = 0u; plane < RATE_X2; ++plane) W[plane] = gp[plane * 32u + lane];
        const uint cb_base = grp << 3;
        utq_dec_lm_rag_tile<RATE_X2, 0u>(W, x_g, s_lut, shift, lane, cb_base, acc);
        utq_dec_lm_rag_tile<RATE_X2, 1u>(W, x_g, s_lut, shift, lane, cb_base, acc);
        utq_dec_lm_rag_tile<RATE_X2, 2u>(W, x_g, s_lut, shift, lane, cb_base, acc);
        utq_dec_lm_rag_tile<RATE_X2, 3u>(W, x_g, s_lut, shift, lane, cb_base, acc);
        utq_dec_lm_rag_tile<RATE_X2, 4u>(W, x_g, s_lut, shift, lane, cb_base, acc);
        utq_dec_lm_rag_tile<RATE_X2, 5u>(W, x_g, s_lut, shift, lane, cb_base, acc);
        utq_dec_lm_rag_tile<RATE_X2, 6u>(W, x_g, s_lut, shift, lane, cb_base, acc);
        utq_dec_lm_rag_tile<RATE_X2, 7u>(W, x_g, s_lut, shift, lane, cb_base, acc);
    }
    return acc;
}

// Single-launch fused multi-rate ragged decode (all cb=0..2, rate_x2=2..16; uniform per TG)
kernel void utq_dec_rag_multi_sk_b1(
    const device uint*   words_all [[buffer(0)]],
    const device float*  s_row_all [[buffer(1)]],
    const device bfloat* X_rot_bf16 [[buffer(2)]],
    const device uint*   expert_ids [[buffer(3)]],
    device float*        Y_out_or_partial [[buffer(4)]],
    const device ushort* lut_f16_packed [[buffer(5)]],
    constant UtqDecodeParams& p [[buffer(6)]],
    const device uchar*  e_rate_cb [[buffer(7)]],
    const device ulong*  e_word_off [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const uint rt = tg.x, g = tg.y, sk = tg.z, n_rt = p.N >> 5;
    if (rt >= n_rt || g >= p.n_groups) return;
    const uint e = expert_ids ? expert_ids[g] : g;
    const uint rcb = uint(e_rate_cb[e]);
    const uint cb_id = rcb >> 5u, r = rcb & 31u;
    const uint shift = (cb_id == 0u) ? 25u : ((cb_id == 1u) ? 23u : 22u);
    const uint lut_off = (cb_id == 0u) ? 0u : ((cb_id == 1u) ? 128u : 640u);
    const uint lut_sz  = (cb_id == 0u) ? 128u : ((cb_id == 1u) ? 512u : 1024u);

    threadgroup UtqDec1SgSm<1024u> sm;
    for (uint i = lane; i < lut_sz; i += 32u) sm.s_lut[i] = lut_f16_packed[lut_off + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_cb = p.K >> 3;
    const uint sk_tot = max(p.split_k, 1u);
    const uint cb_per = (n_cb + sk_tot - 1u) / sk_tot;
    const uint cb0 = sk * cb_per, cb1 = min(cb0 + cb_per, n_cb);
    float acc = 0.0f;
    if (cb0 < cb1) {
        const device uint* w_base = words_all + e_word_off[e] + ulong(rt) * ulong(n_cb) * ulong(4u * r);
        const device bfloat* x_g  = X_rot_bf16 + ulong(g) * p.B_actual * p.K;
        switch (r) {
            case 2u:  acc = utq_dec_rag_can_rate<2u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 3u:  acc = utq_dec_rag_can_rate<3u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 4u:  acc = utq_dec_rag_can_rate<4u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 5u:  acc = utq_dec_rag_can_rate<5u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 6u:  acc = utq_dec_rag_can_rate<6u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 7u:  acc = utq_dec_rag_can_rate<7u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 8u:  acc = utq_dec_rag_can_rate<8u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 9u:  acc = utq_dec_rag_can_rate<9u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 10u: acc = utq_dec_rag_can_rate<10u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 11u: acc = utq_dec_rag_can_rate<11u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 12u: acc = utq_dec_rag_can_rate<12u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 13u: acc = utq_dec_rag_can_rate<13u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 14u: acc = utq_dec_rag_can_rate<14u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 15u: acc = utq_dec_rag_can_rate<15u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            case 16u: acc = utq_dec_rag_can_rate<16u>(w_base, x_g, sm.s_lut, shift, cb0, cb1, lane); break;
            default:  acc = NAN; break;
        }
    }
    const uint row = rt * 32u + lane;
    const ulong plane_stride = ulong(p.n_groups) * p.B_actual * p.N;
    if (sk_tot == 1u) {
        Y_out_or_partial[ulong(g) * p.B_actual * p.N + row] = acc * s_row_all[ulong(e) * p.N + row];
    } else {
        Y_out_or_partial[ulong(sk) * plane_stride + ulong(g) * p.B_actual * p.N + row] = acc;
    }
}

kernel void utq_dec_lm_rag_multi_sk_b1(
    const device uint*   words_lm [[buffer(0)]],
    const device float*  s_row_all [[buffer(1)]],
    const device bfloat* X_rot_bf16 [[buffer(2)]],
    const device uint*   expert_ids [[buffer(3)]],
    device float*        Y_out_or_partial [[buffer(4)]],
    const device ushort* lut_f16_packed [[buffer(5)]],
    constant UtqDecodeParams& p [[buffer(6)]],
    const device uchar*  e_rate_cb [[buffer(7)]],
    const device ulong*  e_word_off [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const uint rt = tg.x, g = tg.y, sk = tg.z, n_rt = p.N >> 5;
    if (rt >= n_rt || g >= p.n_groups) return;
    const uint e = expert_ids ? expert_ids[g] : g;
    const uint rcb = uint(e_rate_cb[e]);
    const uint cb_id = rcb >> 5u, r = rcb & 31u;
    const uint shift = (cb_id == 0u) ? 25u : ((cb_id == 1u) ? 23u : 22u);
    const uint lut_off = (cb_id == 0u) ? 0u : ((cb_id == 1u) ? 128u : 640u);
    const uint lut_sz  = (cb_id == 0u) ? 128u : ((cb_id == 1u) ? 512u : 1024u);

    threadgroup UtqDec1SgSm<1024u> sm;
    for (uint i = lane; i < lut_sz; i += 32u) sm.s_lut[i] = lut_f16_packed[lut_off + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_grp = p.K >> 6;
    const uint sk_tot = max(p.split_k, 1u);
    const uint grp_per = (n_grp + sk_tot - 1u) / sk_tot;
    const uint grp0 = sk * grp_per, grp1 = min(grp0 + grp_per, n_grp);
    float acc = 0.0f;
    if (grp0 < grp1) {
        const device uint* w_base = words_lm + e_word_off[e] + ulong(rt) * ulong(n_grp) * ulong(32u * r);
        const device bfloat* x_g  = X_rot_bf16 + ulong(g) * p.B_actual * p.K;
        switch (r) {
            case 2u:  acc = utq_dec_rag_lm_rate<2u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 3u:  acc = utq_dec_rag_lm_rate<3u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 4u:  acc = utq_dec_rag_lm_rate<4u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 5u:  acc = utq_dec_rag_lm_rate<5u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 6u:  acc = utq_dec_rag_lm_rate<6u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 7u:  acc = utq_dec_rag_lm_rate<7u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 8u:  acc = utq_dec_rag_lm_rate<8u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 9u:  acc = utq_dec_rag_lm_rate<9u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 10u: acc = utq_dec_rag_lm_rate<10u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 11u: acc = utq_dec_rag_lm_rate<11u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 12u: acc = utq_dec_rag_lm_rate<12u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 13u: acc = utq_dec_rag_lm_rate<13u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 14u: acc = utq_dec_rag_lm_rate<14u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 15u: acc = utq_dec_rag_lm_rate<15u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            case 16u: acc = utq_dec_rag_lm_rate<16u>(w_base, x_g, sm.s_lut, shift, grp0, grp1, lane); break;
            default:  acc = NAN; break;
        }
    }
    const uint row = rt * 32u + lane;
    const ulong plane_stride = ulong(p.n_groups) * p.B_actual * p.N;
    if (sk_tot == 1u) {
        Y_out_or_partial[ulong(g) * p.B_actual * p.N + row] = acc * s_row_all[ulong(e) * p.N + row];
    } else {
        Y_out_or_partial[ulong(sk) * plane_stride + ulong(g) * p.B_actual * p.N + row] = acc;
    }
}

#if __METAL_VERSION__ >= 400
template <uint RATE_X2>
inline void utq_pre_can_unpack_blk(
    const device uint* w_base,
    uint blk, uint sg, uint lane,
    threadgroup uint* s_tw_sg,
    const threadgroup int8_t* s_lut,
    threadgroup int8_t* s_W,
    uint shift
) {
    constexpr uint nwords      = 4u * RATE_X2;
    constexpr uint nvec4       = 4u * RATE_X2;
    constexpr uint k_even      = RATE_X2 >> 1;
    constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9u);

    const uint b0   = 16u + 4u * lane * RATE_X2 + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5u) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    const device packed_uint4* src4 = reinterpret_cast<const device packed_uint4*>(w_base + ulong(blk * 16u + sg * 4u) * nwords);
    UtqPreBurst4<nvec4>::copy(src4, reinterpret_cast<threadgroup uint4*>(s_tw_sg), lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const threadgroup uint* tw = s_tw_sg + t * nwords;
        const uint t0   = tw[i0];
        const uint t1   = v1 ? tw[i1] : 0u;
        const uint lo32 = UtqPreFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
        const uint high = UtqPreHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
        const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);
        const char4 w0 = char4(
            s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> shift],
            s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> shift],
            s_lut[(utq_ext16<RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> shift],
            s_lut[(utq_ext16<RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> shift]);
        const char4 w1 = char4(
            s_lut[(utq_ext16<2u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> shift],
            s_lut[(utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> shift],
            s_lut[(utq_ext16<3u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> shift],
            s_lut[(utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> shift]);
        const uint k8 = sg * 4u + t;
        *reinterpret_cast<threadgroup char4*>(s_W + lane * 128u + k8 * 8u)      = w0;
        *reinterpret_cast<threadgroup char4*>(s_W + lane * 128u + k8 * 8u + 4u) = w1;
    }
}

template <uint RATE_X2, uint T>
inline void utq_pre_lm_rag_store_tile(
    thread const uint* W, const threadgroup int8_t* s_lut,
    threadgroup int8_t* s_W_row, uint shift, uint lane, uint k_local_tile
) {
    uint st[8];
    utq_lm_tile_states<RATE_X2, T>(W, lane, st);
    const char4 w0 = char4(
        s_lut[(st[0] * UTQ_MUL_CONST) >> shift], s_lut[(st[1] * UTQ_MUL_CONST) >> shift],
        s_lut[(st[2] * UTQ_MUL_CONST) >> shift], s_lut[(st[3] * UTQ_MUL_CONST) >> shift]);
    const char4 w1 = char4(
        s_lut[(st[4] * UTQ_MUL_CONST) >> shift], s_lut[(st[5] * UTQ_MUL_CONST) >> shift],
        s_lut[(st[6] * UTQ_MUL_CONST) >> shift], s_lut[(st[7] * UTQ_MUL_CONST) >> shift]);
    *reinterpret_cast<threadgroup char4*>(s_W_row + k_local_tile * 8u)      = w0;
    *reinterpret_cast<threadgroup char4*>(s_W_row + k_local_tile * 8u + 4u) = w1;
}

template <uint RATE_X2>
inline void utq_pre_lm_unpack_blk(
    const device uint* w_base,
    uint blk, uint grp_off, uint half_id, uint lane,
    const threadgroup int8_t* s_lut,
    threadgroup int8_t* s_W_row,
    uint shift
) {
    constexpr uint grp_stride = 32u * RATE_X2;
    const device uint* gp = w_base + ulong(blk * 2u + grp_off) * ulong(grp_stride);
    uint W[RATE_X2];
    #pragma unroll
    for (uint plane = 0u; plane < RATE_X2; ++plane) W[plane] = gp[plane * 32u + lane];
    const uint k_base = grp_off * 8u;
    if (half_id == 0u) {
        utq_pre_lm_rag_store_tile<RATE_X2, 0u>(W, s_lut, s_W_row, shift, lane, k_base + 0u);
        utq_pre_lm_rag_store_tile<RATE_X2, 1u>(W, s_lut, s_W_row, shift, lane, k_base + 1u);
        utq_pre_lm_rag_store_tile<RATE_X2, 2u>(W, s_lut, s_W_row, shift, lane, k_base + 2u);
        utq_pre_lm_rag_store_tile<RATE_X2, 3u>(W, s_lut, s_W_row, shift, lane, k_base + 3u);
    } else {
        utq_pre_lm_rag_store_tile<RATE_X2, 4u>(W, s_lut, s_W_row, shift, lane, k_base + 4u);
        utq_pre_lm_rag_store_tile<RATE_X2, 5u>(W, s_lut, s_W_row, shift, lane, k_base + 5u);
        utq_pre_lm_rag_store_tile<RATE_X2, 6u>(W, s_lut, s_W_row, shift, lane, k_base + 6u);
        utq_pre_lm_rag_store_tile<RATE_X2, 7u>(W, s_lut, s_W_row, shift, lane, k_base + 7u);
    }
}

kernel void utq_pre_i8_rag_multi(
    const device uint*          words_all [[buffer(0)]],
    const device float*         s_row_all [[buffer(1)]],
    const device int8_t*        Q_i8 [[buffer(2)]],
    const device float*         S_blk128 [[buffer(3)]],
    const device UtqExpertTile* tiles [[buffer(4)]],
    device float*               Y_f32 [[buffer(5)]],
    const device int8_t*        lut_i8_packed [[buffer(6)]],
    constant UtqPrefillParams&  p [[buffer(7)]],
    const device uchar*         e_rate_cb [[buffer(8)]],
    const device ulong*         e_word_off [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int CAP = 8;
    if (tg.y >= p.n_tiles) return;
    const UtqExpertTile et = tiles[tg.y];
    const uint rt = tg.x, n_rt = p.N >> 5;
    if (rt >= n_rt || et.m_cnt == 0u) return;

    const uint rcb = uint(e_rate_cb[et.expert]);
    const uint cb_id = rcb >> 5u, r = rcb & 31u;
    const uint shift = (cb_id == 0u) ? 25u : ((cb_id == 1u) ? 23u : 22u);
    const uint lut_off = (cb_id == 0u) ? 0u : ((cb_id == 1u) ? 128u : 640u);
    const uint lut_sz  = (cb_id == 0u) ? 128u : ((cb_id == 1u) ? 512u : 1024u);

    threadgroup UtqPreSm<1024u, 16u> sm;
    const device char4* lut4 = reinterpret_cast<const device char4*>(lut_i8_packed + lut_off);
    threadgroup char4* slut4 = reinterpret_cast<threadgroup char4*>(sm.s_lut);
    for (uint i = tid; i < (lut_sz >> 2); i += 128u) slut4[i] = lut4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_cb = p.K >> 3, n_b128 = p.K >> 7, m_cnt = min(et.m_cnt, 32u);
    const device uint* w_base = words_all + e_word_off[et.expert] + ulong(rt) * ulong(n_cb) * ulong(4u * r);
    threadgroup uint* s_tw_sg = sm.s_tw + sg * 4u * 64u;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(Q_i8) + size_t(et.m_start) * size_t(p.K),
        dextents<int32_t, 2>(int(p.K), int(m_cnt)),
        array<int32_t, 2>({1, int(p.K)}));
    tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> tW(
        sm.s_W, extents<int, 128, 32>(), array<int, 2>({1, 128}));

    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0  = tA.slice<128, 32>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), int32_t>();

    bool over = false;
    const ulong hm       = utq_pre_held_mask<CAP>(part, over);
    const bool  all_held = (hm == UtqPreFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    for (uint blk = 0u; blk < n_b128; ++blk) {
        if (tid < 32u) {
            sm.s_as[tid] = (tid < m_cnt) ? S_blk128[ulong(et.m_start + tid) * n_b128 + blk] : 0.0f;
        }
        switch (r) {
            case 2u:  utq_pre_can_unpack_blk<2u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 3u:  utq_pre_can_unpack_blk<3u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 4u:  utq_pre_can_unpack_blk<4u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 5u:  utq_pre_can_unpack_blk<5u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 6u:  utq_pre_can_unpack_blk<6u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 7u:  utq_pre_can_unpack_blk<7u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 8u:  utq_pre_can_unpack_blk<8u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 9u:  utq_pre_can_unpack_blk<9u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 10u: utq_pre_can_unpack_blk<10u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 11u: utq_pre_can_unpack_blk<11u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 12u: utq_pre_can_unpack_blk<12u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 13u: utq_pre_can_unpack_blk<13u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 14u: utq_pre_can_unpack_blk<14u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 15u: utq_pre_can_unpack_blk<15u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            case 16u: utq_pre_can_unpack_blk<16u>(w_base, blk, sg, lane, s_tw_sg, sm.s_lut, sm.s_W, shift); break;
            default:  over = true; break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice<128, 32>(int(blk * 128u), 0);
        op.run(sA, tW, part);
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                acc[i] = fma(float(part[i]), sm.s_as[uint(part.get_multidimensional_index(i)[1])], acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    acc[i] = fma(float(part[i]), sm.s_as[uint(part.get_multidimensional_index(i)[1])], acc[i]);
                }
            }
        }
        if (blk + 1u < n_b128) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* sr_e = s_row_all + ulong(et.expert) * p.N + rt * 32u;
    auto dT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), float>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = NAN;
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            dT[i] = acc[i] * sr_e[uint(dT.get_multidimensional_index(i)[0])];
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                dT[i] = acc[i] * sr_e[uint(dT.get_multidimensional_index(i)[0])];
            }
        }
    }
    if (m_cnt == 32u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
            Y_f32 + size_t(et.m_start) * size_t(p.N) + size_t(rt * 32u),
            dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, int(p.N)}));
        dT.store(tC);
    } else {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) {
                const auto idx = dT.get_multidimensional_index(i);
                const uint nc = uint(idx[0]), mr = uint(idx[1]);
                if (mr < m_cnt) Y_f32[ulong(et.m_start + mr) * p.N + rt * 32u + nc] = dT[i];
            }
        }
    }
}

kernel void utq_pre_i8_lm_rag_multi(
    const device uint*          words_lm [[buffer(0)]],
    const device float*         s_row_all [[buffer(1)]],
    const device int8_t*        Q_i8 [[buffer(2)]],
    const device float*         S_blk128 [[buffer(3)]],
    const device UtqExpertTile* tiles [[buffer(4)]],
    device float*               Y_f32 [[buffer(5)]],
    const device int8_t*        lut_i8_packed [[buffer(6)]],
    constant UtqPrefillParams&  p [[buffer(7)]],
    const device uchar*         e_rate_cb [[buffer(8)]],
    const device ulong*         e_word_off [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int CAP = 8;
    if (tg.y >= p.n_tiles) return;
    const UtqExpertTile et = tiles[tg.y];
    const uint rt = tg.x, n_rt = p.N >> 5;
    if (rt >= n_rt || et.m_cnt == 0u) return;

    const uint rcb = uint(e_rate_cb[et.expert]);
    const uint cb_id = rcb >> 5u, r = rcb & 31u;
    const uint shift = (cb_id == 0u) ? 25u : ((cb_id == 1u) ? 23u : 22u);
    const uint lut_off = (cb_id == 0u) ? 0u : ((cb_id == 1u) ? 128u : 640u);
    const uint lut_sz  = (cb_id == 0u) ? 128u : ((cb_id == 1u) ? 512u : 1024u);

    threadgroup UtqPreLmSm<1024u> sm;
    const device char4* lut4 = reinterpret_cast<const device char4*>(lut_i8_packed + lut_off);
    threadgroup char4* slut4 = reinterpret_cast<threadgroup char4*>(sm.s_lut);
    for (uint i = tid; i < (lut_sz >> 2); i += 128u) slut4[i] = lut4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_grp = p.K >> 6, n_b128 = p.K >> 7, m_cnt = min(et.m_cnt, 32u);
    const device uint* w_base = words_lm + e_word_off[et.expert] + ulong(rt) * ulong(n_grp) * ulong(32u * r);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(Q_i8) + size_t(et.m_start) * size_t(p.K),
        dextents<int32_t, 2>(int(p.K), int(m_cnt)),
        array<int32_t, 2>({1, int(p.K)}));
    tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> tW(
        sm.s_W, extents<int, 128, 32>(), array<int, 2>({1, 128}));

    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0  = tA.slice<128, 32>(0, 0);
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), int32_t>();

    bool over = false;
    const ulong hm       = utq_pre_held_mask<CAP>(part, over);
    const bool  all_held = (hm == UtqPreFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    const uint grp_off = sg >> 1, half_id = sg & 1u;
    threadgroup int8_t* s_W_row = sm.s_W + lane * 128u;

    for (uint blk = 0u; blk < n_b128; ++blk) {
        if (tid < 32u) {
            sm.s_as[tid] = (tid < m_cnt) ? S_blk128[ulong(et.m_start + tid) * n_b128 + blk] : 0.0f;
        }
        switch (r) {
            case 2u:  utq_pre_lm_unpack_blk<2u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 3u:  utq_pre_lm_unpack_blk<3u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 4u:  utq_pre_lm_unpack_blk<4u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 5u:  utq_pre_lm_unpack_blk<5u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 6u:  utq_pre_lm_unpack_blk<6u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 7u:  utq_pre_lm_unpack_blk<7u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 8u:  utq_pre_lm_unpack_blk<8u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 9u:  utq_pre_lm_unpack_blk<9u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 10u: utq_pre_lm_unpack_blk<10u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 11u: utq_pre_lm_unpack_blk<11u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 12u: utq_pre_lm_unpack_blk<12u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 13u: utq_pre_lm_unpack_blk<13u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 14u: utq_pre_lm_unpack_blk<14u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 15u: utq_pre_lm_unpack_blk<15u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            case 16u: utq_pre_lm_unpack_blk<16u>(w_base, blk, grp_off, half_id, lane, sm.s_lut, s_W_row, shift); break;
            default:  over = true; break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice<128, 32>(int(blk * 128u), 0);
        op.run(sA, tW, part);
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                acc[i] = fma(float(part[i]), sm.s_as[uint(part.get_multidimensional_index(i)[1])], acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    acc[i] = fma(float(part[i]), sm.s_as[uint(part.get_multidimensional_index(i)[1])], acc[i]);
                }
            }
        }
        if (blk + 1u < n_b128) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* sr_e = s_row_all + ulong(et.expert) * p.N + rt * 32u;
    auto dT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tW), float>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = NAN;
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            dT[i] = acc[i] * sr_e[uint(dT.get_multidimensional_index(i)[0])];
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                dT[i] = acc[i] * sr_e[uint(dT.get_multidimensional_index(i)[0])];
            }
        }
    }
    if (m_cnt == 32u) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
            Y_f32 + size_t(et.m_start) * size_t(p.N) + size_t(rt * 32u),
            dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, int(p.N)}));
        dT.store(tC);
    } else {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) {
                const auto idx = dT.get_multidimensional_index(i);
                const uint nc = uint(idx[0]), mr = uint(idx[1]);
                if (mr < m_cnt) Y_f32[ulong(et.m_start + mr) * p.N + rt * 32u + nc] = dT[i];
            }
        }
    }
}
#endif // __METAL_VERSION__ >= 400
#define DEF_UTQ_DEC(CB, R, B) \
kernel void utq_dec_cb##CB##_r##R##_b##B( \
    const device uint* words_all [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device bfloat* X_rot_bf16 [[buffer(2)]], const device uint* expert_ids [[buffer(3)]], \
    device float* Y_f32 [[buffer(4)]], const device ushort* lut_f16 [[buffer(5)]], \
    constant UtqDecodeParams& p [[buffer(6)]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqDecSm<LSZ> sm; \
  utq_decode_impl<CB##u, R##u, B##u, LSZ>(words_all, s_row_all, X_rot_bf16, expert_ids, Y_f32, lut_f16, p, sm, tid, sg, lane, tg); \
}

#if __METAL_VERSION__ >= 400
#define DEF_UTQ_PRE(CB, R) \
kernel void utq_pre_i8_cb##CB##_r##R( \
    const device uint* words_all [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device int8_t* Q_i8 [[buffer(2)]], const device float* S_blk128 [[buffer(3)]], \
    const device UtqExpertTile* tiles [[buffer(4)]], device float* Y_f32 [[buffer(5)]], \
    const device int8_t* lut_i8 [[buffer(6)]], constant UtqPrefillParams& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqPreSm<LSZ, R##u> sm; \
  utq_prefill_nax_i8_impl<CB##u, R##u, LSZ>(words_all, s_row_all, Q_i8, S_blk128, tiles, Y_f32, lut_i8, p, sm, tid, sg, lane, tg); \
} \
kernel void utq_pre_i8_t64_cb##CB##_r##R( \
    const device uint* words_all [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device int8_t* Q_i8 [[buffer(2)]], const device float* S_blk128 [[buffer(3)]], \
    const device UtqExpertTile* tiles [[buffer(4)]], device float* Y_f32 [[buffer(5)]], \
    const device int8_t* lut_i8 [[buffer(6)]], constant UtqPrefillParams& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqPre64Sm<LSZ, R##u> sm; \
  utq_prefill_nax_i8_t64_impl<CB##u, R##u, LSZ>(words_all, s_row_all, Q_i8, S_blk128, tiles, Y_f32, lut_i8, p, sm, tid, sg, lane, tg); \
} \
kernel void utq_pre_i8_lm_cb##CB##_r##R( \
    const device uint* words_lm [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device int8_t* Q_i8 [[buffer(2)]], const device float* S_blk128 [[buffer(3)]], \
    const device UtqExpertTile* tiles [[buffer(4)]], device float* Y_f32 [[buffer(5)]], \
    const device int8_t* lut_i8 [[buffer(6)]], constant UtqPrefillParams& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqPreLmSm<LSZ> sm; \
  utq_prefill_nax_i8_lm_impl<CB##u, R##u, LSZ>(words_lm, s_row_all, Q_i8, S_blk128, tiles, Y_f32, lut_i8, p, sm, tid, sg, lane, tg); \
} \
kernel void utq_pre_i8_t64_lm_cb##CB##_r##R( \
    const device uint* words_lm [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device int8_t* Q_i8 [[buffer(2)]], const device float* S_blk128 [[buffer(3)]], \
    const device UtqExpertTile* tiles [[buffer(4)]], device float* Y_f32 [[buffer(5)]], \
    const device int8_t* lut_i8 [[buffer(6)]], constant UtqPrefillParams& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqPre64LmSm<LSZ> sm; \
  utq_prefill_nax_i8_t64_lm_impl<CB##u, R##u, LSZ>(words_lm, s_row_all, Q_i8, S_blk128, tiles, Y_f32, lut_i8, p, sm, tid, sg, lane, tg); \
} \
kernel void utq_pre_i8_rag_cb##CB##_r##R( \
    const device uint* words_all [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device int8_t* Q_i8 [[buffer(2)]], const device float* S_blk128 [[buffer(3)]], \
    const device UtqExpertTile* tiles [[buffer(4)]], device float* Y_f32 [[buffer(5)]], \
    const device int8_t* lut_i8 [[buffer(6)]], constant UtqPrefillParams& p [[buffer(7)]], \
    const device uchar* e_rate_cb [[buffer(8)]], const device ulong* e_word_off [[buffer(9)]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqPreSm<LSZ, R##u> sm; \
  utq_prefill_nax_i8_impl<CB##u, R##u, LSZ, true>(words_all, s_row_all, Q_i8, S_blk128, tiles, Y_f32, lut_i8, p, sm, tid, sg, lane, tg, e_rate_cb, e_word_off); \
} \
kernel void utq_pre_i8_lm_rag_cb##CB##_r##R( \
    const device uint* words_lm [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device int8_t* Q_i8 [[buffer(2)]], const device float* S_blk128 [[buffer(3)]], \
    const device UtqExpertTile* tiles [[buffer(4)]], device float* Y_f32 [[buffer(5)]], \
    const device int8_t* lut_i8 [[buffer(6)]], constant UtqPrefillParams& p [[buffer(7)]], \
    const device uchar* e_rate_cb [[buffer(8)]], const device ulong* e_word_off [[buffer(9)]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqPreLmSm<LSZ> sm; \
  utq_prefill_nax_i8_lm_impl<CB##u, R##u, LSZ, true>(words_lm, s_row_all, Q_i8, S_blk128, tiles, Y_f32, lut_i8, p, sm, tid, sg, lane, tg, e_rate_cb, e_word_off); \
}
#else
#define DEF_UTQ_PRE(CB, R)
#endif

#define DEF_UTQ_DEC_SK(CB, R, B) \
kernel void utq_dec_sk_cb##CB##_r##R##_b##B( \
    const device uint* words_all [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device bfloat* X_rot_bf16 [[buffer(2)]], const device uint* expert_ids [[buffer(3)]], \
    device float* Y_out_or_partial [[buffer(4)]], const device ushort* lut_f16 [[buffer(5)]], \
    constant UtqDecodeParams& p [[buffer(6)]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqDec1SgSm<LSZ> sm; \
  utq_decode_splitk_impl<CB##u, R##u, B##u, LSZ>(words_all, s_row_all, X_rot_bf16, expert_ids, Y_out_or_partial, lut_f16, p, sm, lane, tg); \
} \
kernel void utq_dec_lm_sk_cb##CB##_r##R##_b##B( \
    const device uint* words_lm [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device bfloat* X_rot_bf16 [[buffer(2)]], const device uint* expert_ids [[buffer(3)]], \
    device float* Y_out_or_partial [[buffer(4)]], const device ushort* lut_f16 [[buffer(5)]], \
    constant UtqDecodeParams& p [[buffer(6)]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqDec1SgSm<LSZ> sm; \
  utq_decode_lm_splitk_impl<CB##u, R##u, B##u, LSZ>(words_lm, s_row_all, X_rot_bf16, expert_ids, Y_out_or_partial, lut_f16, p, sm, lane, tg); \
} \
kernel void utq_dec_rag_sk_cb##CB##_r##R##_b##B( \
    const device uint* words_all [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device bfloat* X_rot_bf16 [[buffer(2)]], const device uint* expert_ids [[buffer(3)]], \
    device float* Y_out_or_partial [[buffer(4)]], const device ushort* lut_f16 [[buffer(5)]], \
    constant UtqDecodeParams& p [[buffer(6)]], \
    const device uchar* e_rate_cb [[buffer(7)]], const device ulong* e_word_off [[buffer(8)]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqDec1SgSm<LSZ> sm; \
  utq_decode_splitk_impl<CB##u, R##u, B##u, LSZ, true>(words_all, s_row_all, X_rot_bf16, expert_ids, Y_out_or_partial, lut_f16, p, sm, lane, tg, e_rate_cb, e_word_off); \
} \
kernel void utq_dec_lm_rag_sk_cb##CB##_r##R##_b##B( \
    const device uint* words_lm [[buffer(0)]], const device float* s_row_all [[buffer(1)]], \
    const device bfloat* X_rot_bf16 [[buffer(2)]], const device uint* expert_ids [[buffer(3)]], \
    device float* Y_out_or_partial [[buffer(4)]], const device ushort* lut_f16 [[buffer(5)]], \
    constant UtqDecodeParams& p [[buffer(6)]], \
    const device uchar* e_rate_cb [[buffer(7)]], const device ulong* e_word_off [[buffer(8)]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint LSZ = ((CB) == 0) ? 128u : (((CB) == 1) ? 512u : 1024u); \
  threadgroup UtqDec1SgSm<LSZ> sm; \
  utq_decode_lm_splitk_impl<CB##u, R##u, B##u, LSZ, true>(words_lm, s_row_all, X_rot_bf16, expert_ids, Y_out_or_partial, lut_f16, p, sm, lane, tg, e_rate_cb, e_word_off); \
}

#define DEF_UTQ_TRANSCODE(R) \
kernel void utq_transcode_v1_to_lm_r##R( \
    device uint* words_all [[buffer(0)]], \
    constant UtqTranscodeParams& p [[buffer(1)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint grp_idx [[threadgroup_position_in_grid]]) { \
  utq_transcode_v1_to_lm_impl<R##u>(words_all, p, lane, grp_idx); \
}

DEF_UTQ_TRANSCODE(2)
DEF_UTQ_TRANSCODE(3)
DEF_UTQ_TRANSCODE(4)
DEF_UTQ_TRANSCODE(5)
DEF_UTQ_TRANSCODE(6)
DEF_UTQ_TRANSCODE(7)
DEF_UTQ_TRANSCODE(8)
DEF_UTQ_TRANSCODE(9)
DEF_UTQ_TRANSCODE(10)
DEF_UTQ_TRANSCODE(11)
DEF_UTQ_TRANSCODE(12)
DEF_UTQ_TRANSCODE(13)
DEF_UTQ_TRANSCODE(14)
DEF_UTQ_TRANSCODE(15)
DEF_UTQ_TRANSCODE(16)

#define DEF_UTQ_RATE_SET(CB, R) \
  DEF_UTQ_DEC(CB, R, 1) \
  DEF_UTQ_DEC(CB, R, 4) \
  DEF_UTQ_DEC(CB, R, 8) \
  DEF_UTQ_DEC_SK(CB, R, 1) \
  DEF_UTQ_DEC_SK(CB, R, 4) \
  DEF_UTQ_PRE(CB, R)

// cb=0 (gauss128_i8): 1.0, 1.5, 2.0, 2.5, 3.0, 3.5 bpw
DEF_UTQ_RATE_SET(0, 2)
DEF_UTQ_RATE_SET(0, 3)
DEF_UTQ_RATE_SET(0, 4)
DEF_UTQ_RATE_SET(0, 5)
DEF_UTQ_RATE_SET(0, 6)
DEF_UTQ_RATE_SET(0, 7)

// cb=1 (gauss512_i8): 4.0, 4.5, 5.0, 5.5, 6.0 bpw
DEF_UTQ_RATE_SET(1, 8)
DEF_UTQ_RATE_SET(1, 9)
DEF_UTQ_RATE_SET(1, 10)
DEF_UTQ_RATE_SET(1, 11)
DEF_UTQ_RATE_SET(1, 12)
DEF_UTQ_RATE_SET(1, 13)
DEF_UTQ_RATE_SET(1, 14)
DEF_UTQ_RATE_SET(1, 15)
DEF_UTQ_RATE_SET(1, 16)

// cb=2 (gauss1024_i8): 4.0, 4.5, 5.0, 5.5, 6.0 bpw
DEF_UTQ_RATE_SET(2, 8)
DEF_UTQ_RATE_SET(2, 9)
DEF_UTQ_RATE_SET(2, 10)
DEF_UTQ_RATE_SET(2, 11)
DEF_UTQ_RATE_SET(2, 12)
DEF_UTQ_RATE_SET(2, 13)
DEF_UTQ_RATE_SET(2, 14)
DEF_UTQ_RATE_SET(2, 15)
DEF_UTQ_RATE_SET(2, 16)

// ============================================================================
// 5. FUSED MoE GLUE KERNELS (Model-Accurate SwiGLU + Deterministic Reduce)
// ============================================================================
kernel void utq_swiglu_f32(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant UtqSwigluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    float gv = gate[gid];
    float uv = up[gid];
    if (p.act_mode == 0u) {
        out[gid] = (gv / (1.0f + precise::exp(-gv))) * uv;
        return;
    }
    gv = utq_bf16r(gv);
    uv = utq_bf16r(uv);
    if (p.act_mode == 3u) {
        const float beta  = (p.limit > 0.0f) ? p.limit : 1.0f;
        const float g_act = (beta * precise::tanh(gv / beta)) / (1.0f + precise::exp(-gv));
        const float u_act = (p.linear_beta > 0.0f) ? (p.linear_beta * precise::tanh(uv / p.linear_beta)) : uv;
        out[gid] = utq_bf16r(g_act * u_act);
        return;
    }
    if (p.act_mode == 2u) {
        const float gc  = min(gv, p.limit);
        const float uc  = clamp(uv, -p.limit, p.limit);
        const float sg  = utq_bf16r(1.0f / (1.0f + precise::exp(-utq_bf16r(gc * 1.702f))));
        const float glu = utq_bf16r(gc * sg);
        out[gid] = utq_bf16r(utq_bf16r(uc + 1.0f) * glu);
        return;
    }
    if (p.act_mode == 1u && p.limit > 0.0f) {
        gv = min(gv, p.limit);
        uv = clamp(uv, -p.limit, p.limit);
    }
    out[gid] = utq_bf16r((gv / (1.0f + precise::exp(-gv))) * uv);
}

kernel void utq_moe_reduce_f32(
    const device float* slot_out [[buffer(0)]], // [M * topk, H] (contiguous or grouped)
    const device float* weights  [[buffer(1)]], // [M * topk] (original token order)
    const device uint*  slot_map [[buffer(2)]], // [M * topk] -> grouped row (used when p.indexed != 0)
    device float*       y_out    [[buffer(3)]], // [M, H]
    constant UtqReduceParams& p  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint tok = gid.y;
    if (col >= p.H || tok >= p.M) return;
    float acc = 0.0f;
    const ulong base = ulong(tok) * p.topk;
    for (uint k = 0u; k < p.topk; ++k) {
        const ulong orig_slot = base + k;
        const ulong src_row   = (p.indexed != 0u) ? ulong(slot_map[orig_slot]) : orig_slot;
        acc = fma(slot_out[src_row * p.H + col], weights[orig_slot], acc);
    }
    y_out[ulong(tok) * p.H + col] = acc;
}

// Dense FP32 projection. Decode one 32 x 128 block per threadgroup. Preserve the
// Python dequantizer's order (scale before H128, signs after) without rounding
// activations to BF16. Store transposed tiles for contiguous reads across rows.
struct UtqDenseParams { uint N, K, first, rows, bpw_x2, shift; };

kernel void utq_dense_unpack_f32(
    const device uint* words [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device uint* signs [[buffer(2)]],
    const device char* lut [[buffer(3)]],
    device float* weights [[buffer(4)]],
    constant UtqDenseParams& p [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float rotated[128][32];
    const uint row = tg.y * 32u + lane;
    const ulong tile = ulong((p.first >> 5) + tg.y) * (p.K >> 3) + tg.x * 16u + sg;
    const device uint* src = words + tile * (4u * p.bpw_x2);
    uint st[8];
    switch (p.bpw_x2) {
#define UTQ_DENSE_CASE(R) case R: utq_lane_states_shfl<R>(src, lane, st); break
        UTQ_DENSE_CASE(2);
        UTQ_DENSE_CASE(3);
        UTQ_DENSE_CASE(4);
        UTQ_DENSE_CASE(5);
        UTQ_DENSE_CASE(6);
        UTQ_DENSE_CASE(7);
        UTQ_DENSE_CASE(8);
        UTQ_DENSE_CASE(9);
        UTQ_DENSE_CASE(10);
        UTQ_DENSE_CASE(11);
        UTQ_DENSE_CASE(12);
        UTQ_DENSE_CASE(13);
        UTQ_DENSE_CASE(14);
        UTQ_DENSE_CASE(15);
        UTQ_DENSE_CASE(16);
#undef UTQ_DENSE_CASE
        default: return;
    }
    const float scale = scales[p.first + row];
    for (uint i = 0; i < 8; ++i) {
        const uint idx = (st[i] * UTQ_MUL_CONST) >> p.shift;
        rotated[sg * 8u + i][lane] = (float(lut[idx]) * (1.0f / 128.0f)) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Sylvester H[i,j] = (-1)^popcount(i & j) / sqrt(128).
    float acc[8] = {};
    for (uint i = 0; i < 128; ++i) {
        const float w = rotated[i][lane];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const bool neg = (popcount(i & (sg * 8u + j)) & 1u) != 0u;
            acc[j] = fma(w, neg ? -UTQ_HAD128_INV : UTQ_HAD128_INV, acc[j]);
        }
    }
    for (uint j = 0; j < 8; ++j) {
        const uint k = tg.x * 128u + sg * 8u + j;
        const bool neg = ((signs[k >> 5] >> (k & 31u)) & 1u) != 0u;
        weights[ulong(k) * p.rows + row] = neg ? -acc[j] : acc[j];
    }
}

kernel void utq_dense_linear_f32(
    const device float* x [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant UtqDenseParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        acc = fma(x[ulong(gid.y) * p.K + k], weights[ulong(k) * p.rows + gid.x], acc);
    }
    y[ulong(gid.y) * p.N + p.first + gid.x] = acc;
}
