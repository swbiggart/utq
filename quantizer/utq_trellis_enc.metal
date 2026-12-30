// SPDX-License-Identifier: Apache-2.0
//
// Provenance (Apache-2.0 §4(b)): High-level TILE_32x8 block-8 LDLQ trellis
// architecture is informed by TensorFold (https://github.com/ashhart/TensorFold,
// Apache-2.0). Implemented cleanly for utq.v1 little-endian LSB-first circular
// ring bitstream, right-shift coalesced Viterbi DP, 0x6B859E4Du integer hash,
// and analytical Gaussian signed int8 codebooks (gauss128_i8 / gauss512_i8 / gauss1024_i8).
// See utq/NOTICE.
//
// utq.v1 — Native Apple Silicon Metal 3.2+ L=16 Right-Shift WVA + Block-8 LDLQ Encoder
//   - All 24 valid (cb_id, rate_x2) pairs:
//       * cb=0 (gauss128_i8,  HALF=64,  SHIFT=25): rate_x2 in {2, 3, 4, 5, 6, 7} (1.0..3.5 bpw)
//       * cb=1 (gauss512_i8,  HALF=256, SHIFT=23): rate_x2 in {8..16} (4.0..8.0 bpw)
//       * cb=2 (gauss1024_i8, HALF=512, SHIFT=22): rate_x2 in {8..16} (4.0..8.0 bpw)
//   - Bit-exact fused 2-step Viterbi across all 24 modes:
//       * Register-fused 2-step (`uchar` bp) for rate_x2 in {2, 3, 4, 5, 6, 7} (1.0..3.5 bpw)
//         (rate_x2 == 2 packs two 2-bit drop_pairs per byte at index hi -> <= 2 MiB/slot)
//       * Bank-conflict-free XOR-swizzled threadgroup-fused 2-step (`ushort` bp) for
//         rate_x2 in {8..16} (4.0..8.0 bpw) — halves device cost traffic and
//         device barriers while preserving 100% bit-identical fma + strict `<` tie-breaking.
//   - Compiles with 0 warnings under `-std=metal3.2 -mmacosx-version-min=15.0 -Wall -Wextra -Werror`.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint  UTQ_MUL_CONST     = 0x6B859E4Du;
constant constexpr uint  UTQ_TRELLIS_S     = 65536u;
constant constexpr uint  UTQ_TILE_ROWS     = 32u;
constant constexpr uint  UTQ_TILE_COLS     = 8u;
constant constexpr uint  UTQ_TILE_ELEMS    = 256u;
constant constexpr ulong UTQ_BP_SLOT_BYTES = 2097152ul; // 2 MiB max backpointer scratch per slot

struct UtqEncViterbiParams {
    uint E;
    uint N;
    uint K;
    uint cb;
    uint warm_steps;
    uint tile_start;
    uint tile_end;
    uint has_stats;
    uint ctr_idx;
    uint has_row_swt;
    uint pad1;
    uint pad2;
};

struct UtqEncLdlqParams {
    uint E;
    uint N;
    uint K;
    uint cb;
    uint shared_L;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct UtqEncPackSuParams {
    uint total_words;
    uint pad0;
    uint pad1;
    uint pad2;
};

// ============================================================================
// Exact Codebook Hash & Lookup (matches utq_v1.h / utq_trellis_enc.cu bit-for-bit)
// ============================================================================
template <uint CB_ID>
inline float eval_cb(uint s, threadgroup const float* s_lut) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    constexpr uint HALF  = (CB_ID == 0u) ? 64u : ((CB_ID == 1u) ? 256u : 512u);
    const uint h = (s * UTQ_MUL_CONST) >> SHIFT;
    const float mag = s_lut[h & (HALF - 1u)];
    return ((h & HALF) != 0u) ? -mag : mag;
}

// ============================================================================
// Exact Little-Endian LSB-First Branch Packer & Ring Unpacker (matches utq_v1.h)
// ============================================================================
template <uint RATE_X2>
inline void pack_branches_lsb(threadgroup const uchar* b, threadgroup uint* tw) {
    constexpr uint nwords = 4u * RATE_X2;
    constexpr uint k_even = RATE_X2 >> 1;
    constexpr uint k_odd  = (RATE_X2 + 1u) >> 1;
    for (uint i = 0u; i < nwords; ++i) {
        tw[i] = 0u;
    }
    uint bit_pos = 0u;
    for (uint i = 0u; i < UTQ_TILE_ELEMS; ++i) {
        const uint k = ((i & 1u) == 0u) ? k_even : k_odd;
        const uint val = uint(b[i]) & ((1u << k) - 1u);
        const uint w = bit_pos >> 5;
        const uint o = bit_pos & 31u;
        tw[w] |= (val << o);
        if (o + k > 32u) {
            tw[w + 1u] |= (val >> (32u - o));
        }
        bit_pos += k;
    }
}

template <bool TWO_WORD>
struct UtqRingBits64 {
    static inline ulong extract(threadgroup const uint* tw_ring, uint widx, uint off) {
        const uint t0 = tw_ring[widx];
        const uint t1 = tw_ring[widx + 1u];
        const uint t2 = tw_ring[widx + 2u];
        const ulong lo64 = (ulong(t1) << 32) | ulong(t0);
        return (off != 0u) ? ((lo64 >> off) | (ulong(t2) << (64u - off))) : lo64;
    }
};

template <>
struct UtqRingBits64<true> {
    static inline ulong extract(threadgroup const uint* tw_ring, uint widx, uint off) {
        const uint t0 = tw_ring[widx];
        const uint t1 = tw_ring[widx + 1u];
        const ulong lo64 = (ulong(t1) << 32) | ulong(t0);
        return lo64 >> off;
    }
};

template <uint RATE_X2>
inline void lane_states_ring(threadgroup const uint* tw_ring, uint lane, thread uint (&s)[8]) {
    constexpr uint k_even   = RATE_X2 >> 1;
    constexpr uint k_odd    = (RATE_X2 + 1u) >> 1;
    constexpr bool TWO_WORD = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
    const uint b0   = 16u + 4u * lane * RATE_X2 + k_even;
    // A complete lane spans up to 72 bits. Each pair fits in two adjacent words.
    if (RATE_X2 >= 13u) {
        for (uint pair = 0u; pair < 4u; ++pair) {
            const uint pos = b0 + pair * RATE_X2;
            const uint wi = pos >> 5;
            const ulong window = ulong(tw_ring[wi]) | (ulong(tw_ring[wi + 1u]) << 32);
            const uint pair_bits = uint(window >> (pos & 31u));
            s[2u * pair] = pair_bits & 0xffffu;
            s[2u * pair + 1u] = (pair_bits >> k_odd) & 0xffffu;
        }
        return;
    }
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const ulong bits = UtqRingBits64<TWO_WORD>::extract(tw_ring, widx, off);
    #pragma unroll
    for (uint pair = 0u; pair < 4u; ++pair) {
        s[2u * pair]      = uint((bits >> (pair * RATE_X2)) & 0xFFFFul);
        s[2u * pair + 1u] = uint((bits >> (pair * RATE_X2 + k_odd)) & 0xFFFFul);
    }
}

// ============================================================================
// Standard 1-Step Right-Shift Viterbi (used for odd warmup boundary steps)
// Strict `<` ascending drop=0..B-1 tie-breaking + IEEE fma(d, d, best).
// ============================================================================
template <uint CB_ID, uint K_BITS, bool VEC4 = (K_BITS >= 2u)>
struct ViterbiStepNoBpImpl;

template <uint CB_ID, uint K_BITS>
struct ViterbiStepNoBpImpl<CB_ID, K_BITS, true> {
    static inline void run(
        float wi,
        float swt,
        threadgroup const float* s_lut,
        device const float* cur,
        device float* next,
        uint tid,
        uint tg_size
    ) {
        constexpr uint B   = 1u << K_BITS;
        constexpr uint M   = UTQ_TRELLIS_S >> K_BITS;
        constexpr uint NV4 = B >> 2;
        device const float4* cur4 = reinterpret_cast<device const float4*>(cur);

        for (uint lo = tid; lo < M; lo += tg_size) {
            const uint vbase = lo << (K_BITS - 2u);
            const float4 v0 = cur4[vbase];
            float best = v0.x;
            if (v0.y < best) best = v0.y;
            if (v0.z < best) best = v0.z;
            if (v0.w < best) best = v0.w;
            #pragma unroll 4
            for (uint q = 1u; q < NV4; ++q) {
                const float4 v = cur4[vbase + q];
                if (v.x < best) best = v.x;
                if (v.y < best) best = v.y;
                if (v.z < best) best = v.z;
                if (v.w < best) best = v.w;
            }
            #pragma unroll 8
            for (uint b = 0u; b < B; ++b) {
                const uint ns = (b << (16u - K_BITS)) | lo;
                const float d = (eval_cb<CB_ID>(ns, s_lut) - wi) * swt;
                next[ns] = fma(d, d, best);
            }
        }
    }
};

template <uint CB_ID, uint K_BITS>
struct ViterbiStepNoBpImpl<CB_ID, K_BITS, false> {
    static inline void run(
        float wi,
        float swt,
        threadgroup const float* s_lut,
        device const float* cur,
        device float* next,
        uint tid,
        uint tg_size
    ) {
        constexpr uint M = UTQ_TRELLIS_S >> 1;
        for (uint lo = tid; lo < M; lo += tg_size) {
            const uint src_base = lo << 1;
            const float c0 = cur[src_base];
            const float c1 = cur[src_base + 1u];
            const float best = (c1 < c0) ? c1 : c0;
            #pragma unroll
            for (uint b = 0u; b < 2u; ++b) {
                const uint ns = (b << 15u) | lo;
                const float d = (eval_cb<CB_ID>(ns, s_lut) - wi) * swt;
                next[ns] = fma(d, d, best);
            }
        }
    }
};

// ============================================================================
// Register-Fused 2-Step Right-Shift Viterbi (RATE_X2 in {2, 3, 4, 5, 6, 7})
//   K0 = k_even in {1..3}, K1 = k_odd in {1..4}, K_PAIR = K0 + K1 in {2..7}
//   M_PAIR = 65536 >> K_PAIR >= 512 (100% thread utilization up to tg_size=512)
//   drop_pair = (best_do << K0) | best_de fits in 1 uchar (2..7 bits; K_PAIR==2
//   packs both b_e in {0, 1} 2-bit drop_pairs into 1 byte at bp_pair_row[hi])
// ============================================================================
template <uint K0, uint B1, bool WRITE_BP>
struct ViterbiPairLoadMid;

template <uint B1, bool WRITE_BP>
struct ViterbiPairLoadMid<1u, B1, WRITE_BP> {
    static inline ulong run(device const float4* cur4, uint vbase, thread float (&c_mid)[B1]) {
        ulong de_packed = 0ul;
        #pragma unroll
        for (uint p = 0u; p < (B1 >> 1); ++p) {
            const float4 v = cur4[vbase + p];
            const uint d0 = 2u * p;
            const uint d1 = d0 + 1u;
            if (v.y < v.x) {
                c_mid[d0] = v.y;
                if (WRITE_BP) de_packed |= (1ul << d0);
            } else {
                c_mid[d0] = v.x;
            }
            if (v.w < v.z) {
                c_mid[d1] = v.w;
                if (WRITE_BP) de_packed |= (1ul << d1);
            } else {
                c_mid[d1] = v.z;
            }
        }
        return de_packed;
    }
};

template <uint B1, bool WRITE_BP>
struct ViterbiPairLoadMid<2u, B1, WRITE_BP> {
    static inline ulong run(device const float4* cur4, uint vbase, thread float (&c_mid)[B1]) {
        ulong de_packed = 0ul;
        #pragma unroll
        for (uint d_odd = 0u; d_odd < B1; ++d_odd) {
            const float4 v = cur4[vbase + d_odd];
            float best = v.x;
            ulong bd = 0ul;
            if (v.y < best) { best = v.y; bd = 1ul; }
            if (v.z < best) { best = v.z; bd = 2ul; }
            if (v.w < best) { best = v.w; bd = 3ul; }
            c_mid[d_odd] = best;
            if (WRITE_BP) de_packed |= (bd << (d_odd * 2u));
        }
        return de_packed;
    }
};

template <uint B1, bool WRITE_BP>
struct ViterbiPairLoadMid<3u, B1, WRITE_BP> {
    static inline ulong run(device const float4* cur4, uint vbase, thread float (&c_mid)[B1]) {
        ulong de_packed = 0ul;
        #pragma unroll
        for (uint d_odd = 0u; d_odd < B1; ++d_odd) {
            const float4 va = cur4[vbase + 2u * d_odd];
            const float4 vb = cur4[vbase + 2u * d_odd + 1u];
            float best = va.x;
            ulong bd = 0ul;
            if (va.y < best) { best = va.y; bd = 1ul; }
            if (va.z < best) { best = va.z; bd = 2ul; }
            if (va.w < best) { best = va.w; bd = 3ul; }
            if (vb.x < best) { best = vb.x; bd = 4ul; }
            if (vb.y < best) { best = vb.y; bd = 5ul; }
            if (vb.z < best) { best = vb.z; bd = 6ul; }
            if (vb.w < best) { best = vb.w; bd = 7ul; }
            c_mid[d_odd] = best;
            if (WRITE_BP) de_packed |= (bd << (d_odd * 3u));
        }
        return de_packed;
    }
};

template <uint CB_ID, uint K0, uint K1, bool WRITE_BP>
inline void viterbi_pair_reg_dev(
    float w_even,
    float w_odd,
    float swt,
    threadgroup const float* s_lut,
    device const float* cur,
    device float* next,
    device uchar* bp_pair_row,
    uint tid,
    uint tg_size
) {
    constexpr uint K_PAIR    = K0 + K1;
    constexpr uint B0        = 1u << K0;
    constexpr uint B1        = 1u << K1;
    constexpr uint B_PAIR    = 1u << K_PAIR;
    constexpr uint M_PAIR    = UTQ_TRELLIS_S >> K_PAIR;
    constexpr uint F4_PER_HI = B_PAIR >> 2;

    device const float4* cur4 = reinterpret_cast<device const float4*>(cur);

    for (uint hi = tid; hi < M_PAIR; hi += tg_size) {
        const uint vbase = hi * F4_PER_HI;
        float c_mid[B1];
        const ulong de_packed = ViterbiPairLoadMid<K0, B1, WRITE_BP>::run(cur4, vbase, c_mid);

        uchar packed_dp = 0u;
        #pragma unroll 2
        for (uint b_e = 0u; b_e < B0; ++b_e) {
            const uint s1_base = (b_e << (16u - K0)) | (hi << K1);
            float best1   = 0.0f;
            uint  best_do = 0u;
            #pragma unroll 4
            for (uint d_odd = 0u; d_odd < B1; ++d_odd) {
                const float de = (eval_cb<CB_ID>(s1_base | d_odd, s_lut) - w_even) * swt;
                const float c1 = fma(de, de, c_mid[d_odd]);
                if (d_odd == 0u || c1 < best1) {
                    best1   = c1;
                    best_do = d_odd;
                }
            }
            const uint lo1 = (b_e << (16u - K_PAIR)) | hi;
            if (WRITE_BP) {
                const uint best_de = uint((de_packed >> (best_do * K0)) & ulong(B0 - 1u));
                const uchar dp = uchar((best_do << K0) | best_de);
                if (K_PAIR == 2u) {
                    if (b_e == 0u) {
                        packed_dp = dp;
                    } else {
                        bp_pair_row[hi] = uchar(packed_dp | (dp << 2u));
                    }
                } else {
                    bp_pair_row[lo1] = dp;
                }
            }
            #pragma unroll 4
            for (uint b_o = 0u; b_o < B1; ++b_o) {
                const uint ns = (b_o << (16u - K1)) | lo1;
                const float d_o = (eval_cb<CB_ID>(ns, s_lut) - w_odd) * swt;
                next[ns] = fma(d_o, d_o, best1);
            }
        }
    }
}

// ============================================================================
// Bank-Conflict-Free Threadgroup-Fused 2-Step Viterbi (RATE_X2 in {8..16})
//   K0 = k_even in {4..8}, K1 = k_odd in {4..8}, K_PAIR = K0 + K1 in {8..16}
//   Phase A: M0 = 65536 >> K0 in {4096, 2048, 1024, 512, 256} -> 100% coalesced cur4 reads,
//            XOR-swizzled writes to threadgroup s_cmid[M0] + s_demid[M0].
//   Phase B: M1 = 65536 >> K1 in {4096, 2048, 1024, 512, 256} -> 0-bank-conflict reads from
//            s_cmid/s_demid, coalesced ushort bp writes, 100% coalesced next writes!
//   Halves device cost traffic & device barriers while staying 100% bit-identical!
// ============================================================================
template <uint CB_ID, uint K0, uint K1, bool WRITE_BP>
inline void viterbi_pair_tg_dev(
    float w_even,
    float w_odd,
    float swt,
    threadgroup const float* s_lut,
    threadgroup float* s_cmid,
    threadgroup uchar* s_demid,
    device const float* cur,
    device float* next,
    device ushort* bp_pair_row_u16,
    uint tid,
    uint tg_size
) {
    constexpr uint K_PAIR    = K0 + K1;
    constexpr uint B0        = 1u << K0;
    constexpr uint B1        = 1u << K1;
    constexpr uint NV4       = B0 >> 2;
    constexpr uint M0        = UTQ_TRELLIS_S >> K0;
    constexpr uint M1        = UTQ_TRELLIS_S >> K1;
    constexpr uint HI_SHIFT  = 16u - K_PAIR;
    constexpr uint HI_MASK   = (1u << HI_SHIFT) - 1u;
    constexpr uint SWIZ_MASK = (B1 < 32u) ? (B1 - 1u) : 31u;

    device const float4* cur4 = reinterpret_cast<device const float4*>(cur);

    // Phase A: reduce B0 contiguous predecessors for each lo0 = (hi << K1) | d_odd
    for (uint lo0 = tid; lo0 < M0; lo0 += tg_size) {
        const uint vbase = lo0 << (K0 - 2u);
        const float4 v0 = cur4[vbase];
        float best = v0.x;
        uchar best_de = 0u;
        if (v0.y < best) { best = v0.y; best_de = 1u; }
        if (v0.z < best) { best = v0.z; best_de = 2u; }
        if (v0.w < best) { best = v0.w; best_de = 3u; }
        #pragma unroll 4
        for (uint q = 1u; q < NV4; ++q) {
            const float4 v = cur4[vbase + q];
            const uint base_d = q << 2;
            if (v.x < best) { best = v.x; best_de = uchar(base_d); }
            if (v.y < best) { best = v.y; best_de = uchar(base_d + 1u); }
            if (v.z < best) { best = v.z; best_de = uchar(base_d + 2u); }
            if (v.w < best) { best = v.w; best_de = uchar(base_d + 3u); }
        }
        const uint hi   = lo0 >> K1;
        const uint sidx = lo0 ^ (hi & SWIZ_MASK);
        s_cmid[sidx] = best;
        if (WRITE_BP) {
            s_demid[sidx] = best_de;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase B: for each lo1 = (b_e << (16 - K_PAIR)) | hi, reduce across B1 d_odd values and emit B1 next states
    for (uint lo1 = tid; lo1 < M1; lo1 += tg_size) {
        const uint b_e      = lo1 >> HI_SHIFT;
        const uint hi       = lo1 & HI_MASK;
        const uint hi_swiz  = hi & SWIZ_MASK;
        const uint s1_base  = (b_e << (16u - K0)) | (hi << K1);
        const uint mid_base = hi << K1;

        float best1   = 0.0f;
        uint  best_do = 0u;
        #pragma unroll 4
        for (uint d_odd = 0u; d_odd < B1; ++d_odd) {
            const float de = (eval_cb<CB_ID>(s1_base | d_odd, s_lut) - w_even) * swt;
            const float c1 = fma(de, de, s_cmid[mid_base | (d_odd ^ hi_swiz)]);
            if (d_odd == 0u || c1 < best1) {
                best1   = c1;
                best_do = d_odd;
            }
        }
        if (WRITE_BP) {
            const uint best_de = uint(s_demid[mid_base | (best_do ^ hi_swiz)]);
            bp_pair_row_u16[lo1] = ushort((best_do << K0) | best_de);
        }
        #pragma unroll 4
        for (uint b_o = 0u; b_o < B1; ++b_o) {
            const uint ns = (b_o << (16u - K1)) | lo1;
            const float d_o = (eval_cb<CB_ID>(ns, s_lut) - w_odd) * swt;
            next[ns] = fma(d_o, d_o, best1);
        }
    }
}

// ============================================================================
// Viterbi Sweep & Backtrack Dispatch
//   - RATE_X2 in {2..7}: register-fused 2-step (`uchar` bp)
//   - RATE_X2 in {8..16}: threadgroup-fused 2-step (`ushort` bp)
// ============================================================================
template <uint CB_ID, uint RATE_X2, bool WRITE_BP, bool REG_FUSED = (RATE_X2 <= 7u)>
struct ViterbiSweepImpl;

template <uint CB_ID, uint RATE_X2, bool WRITE_BP>
struct ViterbiSweepImpl<CB_ID, RATE_X2, WRITE_BP, true> {
    static inline device float* run(
        threadgroup const float* s_target,
        threadgroup const float* s_swt,
        threadgroup const float* s_lut,
        threadgroup float* /*s_cmid*/,
        threadgroup uchar* /*s_demid*/,
        device float* cost_a,
        device float* cost_b,
        device uchar* bp_slot,
        uint start_step,
        uint num_steps,
        uint tid,
        uint tg_size
    ) {
        constexpr uint  k_even      = RATE_X2 >> 1;
        constexpr uint  k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr ulong PAIR_STRIDE = (RATE_X2 == 2u) ? ulong(UTQ_TRELLIS_S >> 2u) : ulong(UTQ_TRELLIS_S >> k_odd);

        device float* cur  = cost_a;
        device float* next = cost_b;
        uint st = 0u;

        if (st < num_steps && (((start_step + st) & 1u) != 0u)) {
            const uint i = start_step + st;
            ViterbiStepNoBpImpl<CB_ID, k_odd>::run(s_target[i], s_swt[i >> 3], s_lut, cur, next, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device);
            device float* tmp = cur; cur = next; next = tmp;
            ++st;
        }
        for (; st + 1u < num_steps; st += 2u) {
            const uint i0 = start_step + st;
            device uchar* bp_pair_row = WRITE_BP ? (bp_slot + ulong(i0 >> 1) * PAIR_STRIDE) : nullptr;
            viterbi_pair_reg_dev<CB_ID, k_even, k_odd, WRITE_BP>(
                s_target[i0], s_target[i0 + 1u], s_swt[i0 >> 3], s_lut, cur, next, bp_pair_row, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device);
            device float* tmp = cur; cur = next; next = tmp;
        }
        if (st < num_steps) {
            const uint i = start_step + st;
            ViterbiStepNoBpImpl<CB_ID, k_even>::run(s_target[i], s_swt[i >> 3], s_lut, cur, next, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device);
            device float* tmp = cur; cur = next; next = tmp;
        }
        return cur;
    }
};

template <uint CB_ID, uint RATE_X2, bool WRITE_BP>
struct ViterbiSweepImpl<CB_ID, RATE_X2, WRITE_BP, false> {
    static inline device float* run(
        threadgroup const float* s_target,
        threadgroup const float* s_swt,
        threadgroup const float* s_lut,
        threadgroup float* s_cmid,
        threadgroup uchar* s_demid,
        device float* cost_a,
        device float* cost_b,
        device uchar* bp_slot,
        uint start_step,
        uint num_steps,
        uint tid,
        uint tg_size
    ) {
        constexpr uint  k_even      = RATE_X2 >> 1;
        constexpr uint  k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr ulong PAIR_STRIDE = ulong(UTQ_TRELLIS_S >> k_odd);

        device ushort* bp_u16 = reinterpret_cast<device ushort*>(bp_slot);
        device float* cur  = cost_a;
        device float* next = cost_b;
        uint st = 0u;

        if (st < num_steps && (((start_step + st) & 1u) != 0u)) {
            const uint i = start_step + st;
            ViterbiStepNoBpImpl<CB_ID, k_odd>::run(s_target[i], s_swt[i >> 3], s_lut, cur, next, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device);
            device float* tmp = cur; cur = next; next = tmp;
            ++st;
        }
        for (; st + 1u < num_steps; st += 2u) {
            const uint i0 = start_step + st;
            device ushort* bp_pair_row = WRITE_BP ? (bp_u16 + ulong(i0 >> 1) * PAIR_STRIDE) : nullptr;
            viterbi_pair_tg_dev<CB_ID, k_even, k_odd, WRITE_BP>(
                s_target[i0], s_target[i0 + 1u], s_swt[i0 >> 3], s_lut, s_cmid, s_demid, cur, next, bp_pair_row, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            device float* tmp = cur; cur = next; next = tmp;
        }
        if (st < num_steps) {
            const uint i = start_step + st;
            ViterbiStepNoBpImpl<CB_ID, k_even>::run(s_target[i], s_swt[i >> 3], s_lut, cur, next, tid, tg_size);
            threadgroup_barrier(mem_flags::mem_device);
            device float* tmp = cur; cur = next; next = tmp;
        }
        return cur;
    }
};

template <uint RATE_X2, bool REG_FUSED = (RATE_X2 <= 7u)>
struct BacktrackImpl;

template <uint RATE_X2>
struct BacktrackImpl<RATE_X2, true> {
    static inline ushort run(
        ushort end_state,
        device const uchar* bp_slot,
        threadgroup uchar* s_branches
    ) {
        constexpr uint  k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr uint  lo1_shift   = 16u - k_odd;
        constexpr uint  lo1_mask    = (1u << lo1_shift) - 1u;
        constexpr uint  hi_shift    = 16u - RATE_X2;
        constexpr uint  hi_mask     = (1u << hi_shift) - 1u;
        constexpr ulong pair_stride = (RATE_X2 == 2u) ? ulong(UTQ_TRELLIS_S >> 2u) : ulong(UTQ_TRELLIS_S >> k_odd);

        uint s = uint(end_state);
        for (int p = int(UTQ_TILE_ELEMS / 2u) - 1; p >= 0; --p) {
            const uint b_o       = s >> lo1_shift;
            const uint lo1       = s & lo1_mask;
            const uint b_e       = lo1 >> hi_shift;
            const uint hi        = lo1 & hi_mask;
            const uint drop_pair = (RATE_X2 == 2u)
                ? ((uint(bp_slot[ulong(p) * pair_stride + ulong(hi)]) >> (b_e << 1u)) & 3u)
                : uint(bp_slot[ulong(p) * pair_stride + ulong(lo1)]);
            s_branches[2 * p + 1] = uchar(b_o);
            s_branches[2 * p]     = uchar(b_e);
            s = (hi << RATE_X2) | drop_pair;
        }
        return ushort(s);
    }
};

template <uint RATE_X2>
struct BacktrackImpl<RATE_X2, false> {
    static inline ushort run(
        ushort end_state,
        device const uchar* bp_slot,
        threadgroup uchar* s_branches
    ) {
        constexpr uint  k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr uint  lo1_shift   = 16u - k_odd;
        constexpr uint  lo1_mask    = (1u << lo1_shift) - 1u;
        constexpr uint  hi_shift    = 16u - RATE_X2;
        constexpr uint  hi_mask     = (1u << hi_shift) - 1u;
        constexpr ulong pair_stride = ulong(UTQ_TRELLIS_S >> k_odd);

        device const ushort* bp_u16 = reinterpret_cast<device const ushort*>(bp_slot);
        uint s = uint(end_state);
        for (int p = int(UTQ_TILE_ELEMS / 2u) - 1; p >= 0; --p) {
            const uint b_o       = s >> lo1_shift;
            const uint lo1       = s & lo1_mask;
            const uint b_e       = lo1 >> hi_shift;
            const uint hi        = lo1 & hi_mask;
            const uint drop_pair = uint(bp_u16[ulong(p) * pair_stride + ulong(lo1)]);
            s_branches[2 * p + 1] = uchar(b_o);
            s_branches[2 * p]     = uchar(b_e);
            s = (hi << RATE_X2) | drop_pair;
        }
        return ushort(s);
    }
};

// ============================================================================
// Core Colblock Viterbi Kernel Body (persistent slot loop across [tile_start..tile_end))
// ============================================================================
template <uint CB_ID, uint RATE_X2>
inline void utq_viterbi_colblock_impl(
    device const float* W_cur,
    device float*       Wq_out,
    device uint*        words_out,
    device float*       scratch_cost,
    device uchar*       scratch_bp,
    device const float* d_lut,
    device const float* d_row_swt,
    device atomic_int*  d_stats,
    device atomic_uint* d_ctr,
    constant UtqEncViterbiParams& p,
    threadgroup float*  s_lut,
    threadgroup float*  s_target,
    threadgroup float*  s_swt,
    threadgroup uchar*  s_branches,
    threadgroup uint*   s_tw_ring,
    threadgroup float*  s_red_val,
    threadgroup uint*   s_red_idx,
    threadgroup uint*   s_ctrl,
    threadgroup float*  s_cmid,
    threadgroup uchar*  s_demid,
    uint slot,
    uint tid,
    uint tg_size,
    uint simd_lane,
    uint simd_id,
    uint n_simds
) {
    constexpr uint HALF   = (CB_ID == 0u) ? 64u : ((CB_ID == 1u) ? 256u : 512u);
    constexpr uint nwords = 4u * RATE_X2;

    for (uint i = tid; i < HALF; i += tg_size) {
        s_lut[i] = d_lut[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* cost_a  = scratch_cost + ulong(slot) * 2ul * ulong(UTQ_TRELLIS_S);
    device float* cost_b  = cost_a + ulong(UTQ_TRELLIS_S);
    device uchar* bp_slot = scratch_bp + ulong(slot) * UTQ_BP_SLOT_BYTES;

    const uint n_rt = p.N / UTQ_TILE_ROWS;
    const uint n_cb = p.K / UTQ_TILE_COLS;

    int local_closed   = 0;
    int local_fallback = 0;

    for (;;) {
        if (tid == 0u) {
            const uint rel = atomic_fetch_add_explicit(&d_ctr[p.ctr_idx], 1u, memory_order_relaxed);
            s_ctrl[0] = p.tile_start + rel;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tile_idx = s_ctrl[0];
        if (tile_idx >= p.tile_end) break;
        const uint e  = tile_idx / n_rt;
        const uint rt = tile_idx % n_rt;
        const uint r0 = rt * UTQ_TILE_ROWS;
        const uint c0 = p.cb * UTQ_TILE_COLS;
        const ulong e_base = ulong(e) * ulong(p.N) * ulong(p.K);

        for (uint idx = tid; idx < UTQ_TILE_ELEMS; idx += tg_size) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            s_target[idx] = W_cur[e_base + ulong(r0 + lr) * ulong(p.K) + ulong(c0 + lc)];
        }
        if (tid < UTQ_TILE_ROWS) {
            s_swt[tid] = (p.has_row_swt != 0u) ? d_row_swt[ulong(e) * ulong(p.N) + ulong(r0 + tid)] : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Lap 1: WVA tail-biting warmup
        for (uint s = tid; s < UTQ_TRELLIS_S; s += tg_size) {
            cost_a[s] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device);
        device float* c1 = ViterbiSweepImpl<CB_ID, RATE_X2, false>::run(
            s_target, s_swt, s_lut, s_cmid, s_demid, cost_a, cost_b, bp_slot,
            UTQ_TILE_ELEMS - p.warm_steps, p.warm_steps, tid, tg_size);

        // Normalize cost floor before Lap 2
        float my_min = 1e30f;
        for (uint s = tid; s < UTQ_TRELLIS_S; s += tg_size) {
            my_min = fmin(my_min, c1[s]);
        }
        my_min = simd_min(my_min);
        if (simd_lane == 0u) {
            s_red_val[simd_id] = my_min;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m = s_red_val[0];
            for (uint w = 1u; w < n_simds; ++w) {
                m = fmin(m, s_red_val[w]);
            }
            s_red_val[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float m1 = s_red_val[0];
        device float* c1_other = (c1 == cost_a) ? cost_b : cost_a;
        for (uint s = tid; s < UTQ_TRELLIS_S; s += tg_size) {
            c1[s] -= m1;
        }
        threadgroup_barrier(mem_flags::mem_device);

        // Lap 2: full 256-step sweep writing backpointers
        device float* c2 = ViterbiSweepImpl<CB_ID, RATE_X2, true>::run(
            s_target, s_swt, s_lut, s_cmid, s_demid, c1, c1_other, bp_slot, 0u, UTQ_TILE_ELEMS, tid, tg_size);

        // Deterministic argmin (lowest state breaks ties)
        float best_c = 1e30f;
        uint  best_s = 0u;
        for (uint s = tid; s < UTQ_TRELLIS_S; s += tg_size) {
            const float c = c2[s];
            if (c < best_c || (c == best_c && s < best_s)) {
                best_c = c;
                best_s = s;
            }
        }
        #pragma unroll
        for (ushort d = 16u; d >= 1u; d >>= 1) {
            const float oc = simd_shuffle_xor(best_c, d);
            const uint  os = simd_shuffle_xor(best_s, d);
            if (oc < best_c || (oc == best_c && os < best_s)) {
                best_c = oc;
                best_s = os;
            }
        }
        if (simd_lane == 0u) {
            s_red_val[simd_id] = best_c;
            s_red_idx[simd_id] = best_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bc = s_red_val[0];
            uint  bs = s_red_idx[0];
            for (uint w = 1u; w < n_simds; ++w) {
                if (s_red_val[w] < bc || (s_red_val[w] == bc && s_red_idx[w] < bs)) {
                    bc = s_red_val[w];
                    bs = s_red_idx[w];
                }
            }
            const ushort s_start = BacktrackImpl<RATE_X2>::run(ushort(bs), bp_slot, s_branches);
            if (s_start == ushort(bs)) {
                s_ctrl[0] = 0u;
                ++local_closed;
                pack_branches_lsb<RATE_X2>(s_branches, s_tw_ring + 1u);
            } else {
                const ushort s_try = BacktrackImpl<RATE_X2>::run(s_start, bp_slot, s_branches);
                if (s_try == s_start) {
                    s_ctrl[0] = 0u;
                    ++local_closed;
                    pack_branches_lsb<RATE_X2>(s_branches, s_tw_ring + 1u);
                } else {
                    s_ctrl[0] = 1u;
                    s_ctrl[1] = uint(s_start);
                    ++local_fallback;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_ctrl[0] != 0u) {
            const uint seed = s_ctrl[1];
            for (uint s = tid; s < UTQ_TRELLIS_S; s += tg_size) {
                cost_a[s] = (s == seed) ? 0.0f : 1e30f;
            }
            threadgroup_barrier(mem_flags::mem_device);
            (void)ViterbiSweepImpl<CB_ID, RATE_X2, true>::run(
                s_target, s_swt, s_lut, s_cmid, s_demid, cost_a, cost_b, bp_slot, 0u, UTQ_TILE_ELEMS, tid, tg_size);
            if (tid == 0u) {
                (void)BacktrackImpl<RATE_X2>::run(ushort(seed), bp_slot, s_branches);
                pack_branches_lsb<RATE_X2>(s_branches, s_tw_ring + 1u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            s_tw_ring[0]          = s_tw_ring[nwords];
            s_tw_ring[nwords + 1u] = 0u;
            s_tw_ring[nwords + 2u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Write packed LSB-first words + exact bit-roundtrip decoded Wq
        device uint* dst_w = words_out + ((ulong(e) * ulong(n_rt) + ulong(rt)) * ulong(n_cb) + ulong(p.cb)) * ulong(nwords);
        for (uint wi = tid; wi < nwords; wi += tg_size) {
            dst_w[wi] = s_tw_ring[wi + 1u];
        }
        if (tid < 32u) {
            uint st8[8];
            lane_states_ring<RATE_X2>(s_tw_ring, tid, st8);
            const ulong row_base = e_base + ulong(r0 + tid) * ulong(p.K) + ulong(c0);
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                Wq_out[row_base + ulong(q)] = eval_cb<CB_ID>(st8[q], s_lut);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (tid == 0u && p.has_stats != 0u) {
        if (local_closed > 0) {
            atomic_fetch_add_explicit(&d_stats[0], local_closed, memory_order_relaxed);
        }
        if (local_fallback > 0) {
            atomic_fetch_add_explicit(&d_stats[1], local_fallback, memory_order_relaxed);
        }
    }
}

// ============================================================================
// Block-8 LDLQ Reverse-Column Error Feedback Update (64 rows x 128 cols float4 tiled)
//   - N is always a multiple of 32, K a multiple of 128, c_end = 8*cb a multiple of 8
//     -> every row & column block is strictly float4-aligned!
//   - Loads L_ldlq[8 x 32 float4] ONCE per 64 rows into threadgroup memory (8x less L traffic)
//     and preserves exact c=0..7 fma accumulation order (100% bit-identical to scalar LDLQ).
// ============================================================================
kernel void utq_enc_ldlq_update(
    device const float* W_init [[buffer(0)]],
    device const float* Wq     [[buffer(1)]],
    device float*       W_cur  [[buffer(2)]],
    device const float* L_ldlq [[buffer(3)]],
    constant UtqEncLdlqParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float4 tg_L[8][32];
    threadgroup float  tg_err[64][8];

    const uint e       = tgid.z;
    const uint r_base  = tgid.y * 64u;
    const uint j4      = tgid.x * 32u + lid.x;
    const uint c_end   = p.cb * UTQ_TILE_COLS;
    const uint c_end4  = c_end >> 2;
    const uint K4      = p.K >> 2;

    if (e >= p.E) return;

    const ulong L_off4 = (p.shared_L != 0u) ? 0ul : (ulong(e) * ulong(p.K) * ulong(K4));
    device const float4* L4 = reinterpret_cast<device const float4*>(L_ldlq);

    // 1. Load 8 rows x 32 float4 (128 cols) of L_ldlq collaboratively across 256 threads
    if (j4 < c_end4) {
        const uint m = c_end + lid.y;
        tg_L[lid.y][lid.x] = L4[L_off4 + ulong(m) * ulong(K4) + ulong(j4)];
    }

    // 2. Load 64 rows x 8 cols of error (W_init - Wq) collaboratively across 256 threads (2 floats/thread)
    const uint tid = lid.y * 32u + lid.x;
    const ulong e_row_base = ulong(e) * ulong(p.N);
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint flat = pass * 256u + tid;
        const uint lr   = flat >> 3;
        const uint lc   = flat & 7u;
        const uint r    = r_base + lr;
        if (r < p.N) {
            const ulong idx = (e_row_base + ulong(r)) * ulong(p.K) + ulong(c_end + lc);
            tg_err[lr][lc] = W_init[idx] - Wq[idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (j4 >= c_end4) return;

    device float4* W_cur4 = reinterpret_cast<device float4*>(W_cur);
    const float4 l0 = tg_L[0][lid.x];
    const float4 l1 = tg_L[1][lid.x];
    const float4 l2 = tg_L[2][lid.x];
    const float4 l3 = tg_L[3][lid.x];
    const float4 l4 = tg_L[4][lid.x];
    const float4 l5 = tg_L[5][lid.x];
    const float4 l6 = tg_L[6][lid.x];
    const float4 l7 = tg_L[7][lid.x];

    #pragma unroll
    for (uint u = 0u; u < 8u; ++u) {
        const uint lr = lid.y + u * 8u;
        const uint r  = r_base + lr;
        if (r < p.N) {
            float4 acc = float4(0.0f);
            acc = fma(float4(tg_err[lr][0]), l0, acc);
            acc = fma(float4(tg_err[lr][1]), l1, acc);
            acc = fma(float4(tg_err[lr][2]), l2, acc);
            acc = fma(float4(tg_err[lr][3]), l3, acc);
            acc = fma(float4(tg_err[lr][4]), l4, acc);
            acc = fma(float4(tg_err[lr][5]), l5, acc);
            acc = fma(float4(tg_err[lr][6]), l6, acc);
            acc = fma(float4(tg_err[lr][7]), l7, acc);
            const ulong dst_idx = (e_row_base + ulong(r)) * ulong(K4) + ulong(j4);
            W_cur4[dst_idx] += acc;
        }
    }
}

// ============================================================================
// 1-Bit Rademacher s_u Sign Packer (bit==1 -> -1.0f, bit==0 -> +1.0f)
// ============================================================================
kernel void utq_enc_pack_su_f32(
    device const float* su_f32     [[buffer(0)]],
    device uint*        out_u32    [[buffer(1)]],
    constant UtqEncPackSuParams& p [[buffer(2)]],
    uint wi [[thread_position_in_grid]]
) {
    if (wi >= p.total_words) return;
    device const float* src = su_f32 + ulong(wi) * 32ul;
    uint mask = 0u;
    #pragma unroll
    for (uint b = 0u; b < 32u; ++b) {
        if (src[b] < 0.0f) mask |= (1u << b);
    }
    out_u32[wi] = mask;
}

// ============================================================================
// Concrete Kernel Entrypoints for ALL 16 Valid (codebook_id, rate_x2) Pairs
// ============================================================================
#define UTQ_ENC_VITERBI_KERNEL_REG(CB_ID, RATE_X2, HALF_SZ)                                       \
kernel void utq_enc_viterbi_cb##CB_ID##_r##RATE_X2(                                               \
    device const float* W_cur        [[buffer(0)]],                                               \
    device float*       Wq_out       [[buffer(1)]],                                               \
    device uint*        words_out    [[buffer(2)]],                                               \
    device float*       scratch_cost [[buffer(3)]],                                               \
    device uchar*       scratch_bp   [[buffer(4)]],                                               \
    device const float* d_lut        [[buffer(5)]],                                               \
    device atomic_int*  d_stats      [[buffer(6)]],                                               \
    device atomic_uint* d_ctr        [[buffer(7)]],                                               \
    constant UtqEncViterbiParams& p  [[buffer(8)]],                                               \
    device const float* d_row_swt    [[buffer(9)]],                                               \
    uint slot      [[threadgroup_position_in_grid]],                                              \
    uint tid       [[thread_index_in_threadgroup]],                                               \
    uint tg_size   [[threads_per_threadgroup]],                                                   \
    uint simd_lane [[thread_index_in_simdgroup]],                                                 \
    uint simd_id   [[simdgroup_index_in_threadgroup]],                                            \
    uint n_simds   [[simdgroups_per_threadgroup]]                                                 \
) {                                                                                               \
    threadgroup float s_lut[HALF_SZ];                                                             \
    threadgroup float s_target[UTQ_TILE_ELEMS];                                                   \
    threadgroup float s_swt[UTQ_TILE_ROWS];                                                       \
    threadgroup uchar s_branches[UTQ_TILE_ELEMS];                                                 \
    threadgroup uint  s_tw_ring[4 * RATE_X2 + 3];                                                              \
    threadgroup float s_red_val[32];                                                              \
    threadgroup uint  s_red_idx[32];                                                              \
    threadgroup uint  s_ctrl[2];                                                                  \
    utq_viterbi_colblock_impl<CB_ID##u, RATE_X2##u>(                                              \
        W_cur, Wq_out, words_out, scratch_cost, scratch_bp, d_lut, d_row_swt, d_stats, d_ctr, p,  \
        s_lut, s_target, s_swt, s_branches, s_tw_ring, s_red_val, s_red_idx, s_ctrl,              \
        nullptr, nullptr,                                                                         \
        slot, tid, tg_size, simd_lane, simd_id, n_simds);                                         \
}

#define UTQ_ENC_VITERBI_KERNEL_TG(CB_ID, RATE_X2, HALF_SZ, M0_SZ)                                 \
kernel void utq_enc_viterbi_cb##CB_ID##_r##RATE_X2(                                               \
    device const float* W_cur        [[buffer(0)]],                                               \
    device float*       Wq_out       [[buffer(1)]],                                               \
    device uint*        words_out    [[buffer(2)]],                                               \
    device float*       scratch_cost [[buffer(3)]],                                               \
    device uchar*       scratch_bp   [[buffer(4)]],                                               \
    device const float* d_lut        [[buffer(5)]],                                               \
    device atomic_int*  d_stats      [[buffer(6)]],                                               \
    device atomic_uint* d_ctr        [[buffer(7)]],                                               \
    constant UtqEncViterbiParams& p  [[buffer(8)]],                                               \
    device const float* d_row_swt    [[buffer(9)]],                                               \
    uint slot      [[threadgroup_position_in_grid]],                                              \
    uint tid       [[thread_index_in_threadgroup]],                                               \
    uint tg_size   [[threads_per_threadgroup]],                                                   \
    uint simd_lane [[thread_index_in_simdgroup]],                                                 \
    uint simd_id   [[simdgroup_index_in_threadgroup]],                                            \
    uint n_simds   [[simdgroups_per_threadgroup]]                                                 \
) {                                                                                               \
    threadgroup float s_lut[HALF_SZ];                                                             \
    threadgroup float s_target[UTQ_TILE_ELEMS];                                                   \
    threadgroup float s_swt[UTQ_TILE_ROWS];                                                       \
    threadgroup uchar s_branches[UTQ_TILE_ELEMS];                                                 \
    threadgroup uint  s_tw_ring[4 * RATE_X2 + 3];                                                              \
    threadgroup float s_red_val[32];                                                              \
    threadgroup uint  s_red_idx[32];                                                              \
    threadgroup uint  s_ctrl[2];                                                                  \
    threadgroup float s_cmid[M0_SZ];                                                              \
    threadgroup uchar s_demid[M0_SZ];                                                             \
    utq_viterbi_colblock_impl<CB_ID##u, RATE_X2##u>(                                              \
        W_cur, Wq_out, words_out, scratch_cost, scratch_bp, d_lut, d_row_swt, d_stats, d_ctr, p,  \
        s_lut, s_target, s_swt, s_branches, s_tw_ring, s_red_val, s_red_idx, s_ctrl,              \
        s_cmid, s_demid,                                                                          \
        slot, tid, tg_size, simd_lane, simd_id, n_simds);                                         \
}

// cb=0 (gauss128_i8): 1.0..3.5 bpw (6 modes — register-fused 2-step)
UTQ_ENC_VITERBI_KERNEL_REG(0, 2, 64)
UTQ_ENC_VITERBI_KERNEL_REG(0, 3, 64)
UTQ_ENC_VITERBI_KERNEL_REG(0, 4, 64)
UTQ_ENC_VITERBI_KERNEL_REG(0, 5, 64)
UTQ_ENC_VITERBI_KERNEL_REG(0, 6, 64)
UTQ_ENC_VITERBI_KERNEL_REG(0, 7, 64)

// cb=1 (gauss512_i8): 4.0..8.0 bpw (9 modes — XOR-swizzled threadgroup-fused 2-step)
UTQ_ENC_VITERBI_KERNEL_TG(1, 8,  256, 4096)
UTQ_ENC_VITERBI_KERNEL_TG(1, 9,  256, 4096)
UTQ_ENC_VITERBI_KERNEL_TG(1, 10, 256, 2048)
UTQ_ENC_VITERBI_KERNEL_TG(1, 11, 256, 2048)
UTQ_ENC_VITERBI_KERNEL_TG(1, 12, 256, 1024)
UTQ_ENC_VITERBI_KERNEL_TG(1, 13, 256, 1024)
UTQ_ENC_VITERBI_KERNEL_TG(1, 14, 256, 512)
UTQ_ENC_VITERBI_KERNEL_TG(1, 15, 256, 512)
UTQ_ENC_VITERBI_KERNEL_TG(1, 16, 256, 256)

// cb=2 (gauss1024_i8): 4.0..8.0 bpw (9 modes — XOR-swizzled threadgroup-fused 2-step)
UTQ_ENC_VITERBI_KERNEL_TG(2, 8,  512, 4096)
UTQ_ENC_VITERBI_KERNEL_TG(2, 9,  512, 4096)
UTQ_ENC_VITERBI_KERNEL_TG(2, 10, 512, 2048)
UTQ_ENC_VITERBI_KERNEL_TG(2, 11, 512, 2048)
UTQ_ENC_VITERBI_KERNEL_TG(2, 12, 512, 1024)
UTQ_ENC_VITERBI_KERNEL_TG(2, 13, 512, 1024)
UTQ_ENC_VITERBI_KERNEL_TG(2, 14, 512, 512)
UTQ_ENC_VITERBI_KERNEL_TG(2, 15, 512, 512)
UTQ_ENC_VITERBI_KERNEL_TG(2, 16, 512, 256)
