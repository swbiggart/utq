// SPDX-License-Identifier: Apache-2.0
// Shared MSL 3.2+ 8-tile lane-major coalesced layout unpack & zero-hi32 streaming decode loops.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_LM_HEADER_EXT ===
// Universal 8-Tile Group Lane-Major Coalesced Layout (0-ULP Bit-Exact utq.v1):
//   - Exact 1.000x byte count: 8 tiles * (4*R) u32 = R coalesced 128B planes [R][32].
//   - Zero wire/disk break: transcoded on GPU at load time from canonical utq.v1.
//   - R in 2..8:  LSB-packed lane slices `own[0..7]` across planes 0..R-1 (streaming 3-reg window).
//   - R in 9..12: Suffix-plane layout: planes 0..7 = top 32b of own[0..7], 8..R-1 = low (4R-32)b.
template <uint BITS> struct UtqMask32 { static constant constexpr uint value = (1u << BITS) - 1u; };
template <> struct UtqMask32<32u> { static constant constexpr uint value = 0xFFFFFFFFu; };

template <uint B, uint T, uint W0 = ((T * B) >> 5), uint SH = ((T * B) & 31u), bool SPLIT = ((SH + B) > 32u)>
struct UtqLmBitExtract;
template <uint B, uint T, uint W0, uint SH>
struct UtqLmBitExtract<B, T, W0, SH, false> {
    static inline uint run(thread const uint* W) {
        return (SH == 0u) ? (W[W0] & UtqMask32<B>::value) : extract_bits(W[W0], SH, B);
    }
};
template <uint B, uint T, uint W0, uint SH>
struct UtqLmBitExtract<B, T, W0, SH, true> {
    static inline uint run(thread const uint* W) {
        return ((W[W0] >> SH) | (W[W0 + 1u] << (32u - SH))) & UtqMask32<B>::value;
    }
};

template <uint B, uint SH, bool SPLIT = ((SH + B) > 32u)> struct UtqLmWinExtract;
template <uint B, uint SH> struct UtqLmWinExtract<B, SH, false> {
    static inline uint run(uint wa, uint) {
        return (SH == 0u) ? (wa & UtqMask32<B>::value) : extract_bits(wa, SH, B);
    }
};
template <uint B, uint SH> struct UtqLmWinExtract<B, SH, true> {
    static inline uint run(uint wa, uint wb) {
        return ((wa >> SH) | (wb << (32u - SH))) & UtqMask32<B>::value;
    }
};

template <bool ADV, bool LOAD, uint NEXT_P> struct UtqLmWinStep {
    static inline void run(const device uint*, uint, thread uint&, thread uint&, thread uint&) {}
};
template <uint NEXT_P> struct UtqLmWinStep<true, false, NEXT_P> {
    static inline void run(const device uint*, uint, thread uint& wa, thread uint& wb, thread uint& wc) {
        wa = wb; wb = wc;
    }
};
template <uint NEXT_P> struct UtqLmWinStep<true, true, NEXT_P> {
    static inline void run(const device uint* gp, uint lane, thread uint& wa, thread uint& wb, thread uint& wc) {
        wa = wb; wb = wc; wc = gp[NEXT_P * 32u + lane];
    }
};

template <bool ADV, bool LOAD, uint NEXT_P> struct UtqLmPreStep {
    static inline void run(const device uint*, uint, thread uint&, thread uint&) {}
};
template <uint NEXT_P> struct UtqLmPreStep<true, false, NEXT_P> {
    static inline void run(const device uint*, uint, thread uint& pa, thread uint& pb) { pa = pb; }
};
template <uint NEXT_P> struct UtqLmPreStep<true, true, NEXT_P> {
    static inline void run(const device uint* gp, uint lane, thread uint& pa, thread uint& pb) {
        pa = pb; pb = gp[NEXT_P * 32u + lane];
    }
};

template <uint RATE_X2> struct UtqLmPrevLow {
    static inline uint run(uint own) {
        constexpr uint B = 4u * RATE_X2;
        constexpr uint P = 16u - (RATE_X2 >> 1);
        return simd_shuffle_rotate_up(own, 1) >> (B - P);
    }
};
template <> struct UtqLmPrevLow<2u> {
    static inline uint run(uint own) {
        const uint p1 = simd_shuffle_rotate_up(own, 1);
        const uint p2 = simd_shuffle_rotate_up(own, 2);
        return (p2 >> 1u) | (p1 << 7u);
    }
};
template <> struct UtqLmPrevLow<3u> {
    static inline uint run(uint own) {
        const uint p1 = simd_shuffle_rotate_up(own, 1);
        const uint p2 = simd_shuffle_rotate_up(own, 2);
        return (p2 >> 9u) | (p1 << 3u);
    }
};

template <uint P, bool HAS_HI> struct UtqLmHiLow;
template <uint P> struct UtqLmHiLow<P, false> { static inline uint run(uint) { return 0u; } };
template <uint P> struct UtqLmHiLow<P, true>  { static inline uint run(uint own) { return own >> (32u - P); } };

// Zero-hi32 / zero-mid32 1-cycle state extractor directly from (lo32, raw, pre):
//   R in 3..8:  raw = own (B=4R bits starting at bit P); every state j=0..7 is 1 hardware op!
//   R in 9..12: raw = hi  (32 bits starting at bit PS=P+S), pre = low S bits at bit P.
template <
    uint RATE_X2, uint J,
    uint K_ODD = ((RATE_X2 + 1u) >> 1),
    uint POS   = ((J >> 1) * RATE_X2 + (J & 1u) * K_ODD),
    uint P     = (16u - (RATE_X2 >> 1)),
    uint OFF   = ((RATE_X2 <= 8u) ? P : (P + 4u * (RATE_X2 - 8u))),
    uint BRAW  = ((RATE_X2 <= 8u) ? (4u * RATE_X2) : 32u),
    uint KIND  = ((POS == 0u) ? 0u
                  : ((POS + 16u <= 32u) ? 1u
                  : ((POS >= OFF) ? (((POS - OFF) + 16u == BRAW) ? 2u : 3u) : 4u)))>
struct UtqLmState;

template <uint R, uint J, uint KO, uint POS, uint P, uint OFF, uint BR>
struct UtqLmState<R, J, KO, POS, P, OFF, BR, 0u> {
    static inline uint run(uint lo32, uint, uint) { return lo32 & 0xFFFFu; }
};
template <uint R, uint J, uint KO, uint POS, uint P, uint OFF, uint BR>
struct UtqLmState<R, J, KO, POS, P, OFF, BR, 1u> {
    static inline uint run(uint lo32, uint, uint) { return extract_bits(lo32, POS, 16u); }
};
template <uint R, uint J, uint KO, uint POS, uint P, uint OFF, uint BR>
struct UtqLmState<R, J, KO, POS, P, OFF, BR, 2u> {
    static inline uint run(uint, uint raw, uint) { return raw >> (POS - OFF); }
};
template <uint R, uint J, uint KO, uint POS, uint P, uint OFF, uint BR>
struct UtqLmState<R, J, KO, POS, P, OFF, BR, 3u> {
    static inline uint run(uint, uint raw, uint) { return extract_bits(raw, POS - OFF, 16u); }
};
template <uint R, uint J, uint KO, uint POS, uint P, uint OFF, uint BR>
struct UtqLmState<R, J, KO, POS, P, OFF, BR, 4u> {
    static inline uint run(uint, uint raw, uint pre) {
        return ((pre >> (POS - P)) | (raw << (OFF - POS))) & 0xFFFFu;
    }
};

template <uint RATE_X2, uint T, bool HIGH = (RATE_X2 >= 9u)> struct UtqLmLoHi;
template <uint RATE_X2, uint T> struct UtqLmLoHi<RATE_X2, T, false> {
    static inline void run(thread const uint* W, uint, thread uint& lo32, thread uint& hi32) {
        constexpr uint B = 4u * RATE_X2;
        constexpr uint P = 16u - (RATE_X2 >> 1);
        const uint own  = UtqLmBitExtract<B, T>::run(W);
        lo32 = UtqLmPrevLow<RATE_X2>::run(own) | (own << P);
        hi32 = UtqLmHiLow<P, (P + B > 32u)>::run(own);
    }
};
template <uint RATE_X2, uint T> struct UtqLmLoHi<RATE_X2, T, true> {
    static inline void run(thread const uint* W, uint, thread uint& lo32, thread uint& hi32) {
        constexpr uint S  = 4u * (RATE_X2 - 8u);
        constexpr uint P  = 16u - (RATE_X2 >> 1);
        constexpr uint PS = P + S;
        const uint hi   = W[T];
        const uint pre  = UtqLmBitExtract<S, T>::run(W + 8u);
        const uint prev = simd_shuffle_rotate_up(hi, 1) >> (32u - P);
        lo32 = prev | (pre << P) | (hi << PS);
        hi32 = hi >> (32u - PS);
    }
};

template <uint RATE_X2>
inline void utq_lm_lohi_to_s8(uint lo32, uint hi32, thread uint (&s)[8]) {
    constexpr uint k_odd  = (RATE_X2 + 1u) >> 1;
    constexpr uint mid_sh = 2u * RATE_X2;
    const uint mid32  = (lo32 >> mid_sh) | (hi32 << (32u - mid_sh));
    const uint hi_top = hi32 >> mid_sh;
    s[0] = utq_ext16<0u>(lo32, hi32);           s[1] = utq_ext16<k_odd>(lo32, hi32);
    s[2] = utq_ext16<RATE_X2>(lo32, hi32);      s[3] = utq_ext16<RATE_X2 + k_odd>(lo32, hi32);
    s[4] = utq_ext16<0u>(mid32, hi_top);        s[5] = utq_ext16<k_odd>(mid32, hi_top);
    s[6] = utq_ext16<RATE_X2>(mid32, hi_top);   s[7] = utq_ext16<RATE_X2 + k_odd>(mid32, hi_top);
}

template <uint RATE_X2, uint T>
inline void utq_lm_tile_states(thread const uint* W, uint lane, thread uint (&s)[8]) {
    uint lo32, hi32;
    UtqLmLoHi<RATE_X2, T>::run(W, lane, lo32, hi32);
    utq_lm_lohi_to_s8<RATE_X2>(lo32, hi32, s);
}

template <uint BITS, typename PtrT>
inline uint utq_lm_read_slice_dev(PtrT gp, uint wi, uint sh, uint row) {
    const uint w0 = gp[wi * 32u + row];
    if (sh == 0u) return w0 & UtqMask32<BITS>::value;
    if (sh + BITS <= 32u) return (w0 >> sh) & UtqMask32<BITS>::value;
    return ((w0 >> sh) | (gp[(wi + 1u) * 32u + row] << (32u - sh))) & UtqMask32<BITS>::value;
}

template <uint RATE_X2, bool HIGH = (RATE_X2 >= 9u)> struct UtqLmTileLoHiDev;
template <uint RATE_X2> struct UtqLmTileLoHiDev<RATE_X2, false> {
    template <typename PtrT>
    static inline void run(PtrT gp, uint t, uint lane, thread uint& lo32, thread uint& hi32) {
        constexpr uint B = 4u * RATE_X2, P = 16u - (RATE_X2 >> 1);
        const uint bp = t * B, own = utq_lm_read_slice_dev<B>(gp, bp >> 5, bp & 31u, lane);
        lo32 = UtqLmPrevLow<RATE_X2>::run(own) | (own << P);
        hi32 = UtqLmHiLow<P, (P + B > 32u)>::run(own);
    }
};
template <uint RATE_X2> struct UtqLmTileLoHiDev<RATE_X2, true> {
    template <typename PtrT>
    static inline void run(PtrT gp, uint t, uint lane, thread uint& lo32, thread uint& hi32) {
        constexpr uint S = 4u * (RATE_X2 - 8u), P = 16u - (RATE_X2 >> 1), PS = P + S;
        const uint hi = gp[t * 32u + lane], prev = simd_shuffle_rotate_up(hi, 1) >> (32u - P);
        const uint bp = t * S, pre = utq_lm_read_slice_dev<S>(gp, 8u + (bp >> 5), bp & 31u, lane);
        lo32 = prev | (pre << P) | (hi << PS);
        hi32 = hi >> (32u - PS);
    }
};

template <uint RATE_X2, bool HIGH = (RATE_X2 >= 9u)> struct UtqLmRowLoHi;
template <uint RATE_X2> struct UtqLmRowLoHi<RATE_X2, false> {
    template <typename PtrT>
    static inline void run(PtrT gp, uint t, uint r_lane, thread uint& lo32, thread uint& hi32) {
        constexpr uint B = 4u * RATE_X2, P = 16u - (RATE_X2 >> 1);
        const uint bp = t * B, wi = bp >> 5, sh = bp & 31u;
        const uint own = utq_lm_read_slice_dev<B>(gp, wi, sh, r_lane);
        const uint p1  = utq_lm_read_slice_dev<B>(gp, wi, sh, (r_lane + 31u) & 31u);
        lo32 = (p1 >> (B - P)) | (own << P);
        hi32 = UtqLmHiLow<P, (P + B > 32u)>::run(own);
    }
};
template <> struct UtqLmRowLoHi<2u, false> {
    template <typename PtrT>
    static inline void run(PtrT gp, uint t, uint r_lane, thread uint& lo32, thread uint& hi32) {
        const uint bp = t * 8u, wi = bp >> 5, sh = bp & 31u;
        const uint own = utq_lm_read_slice_dev<8u>(gp, wi, sh, r_lane);
        const uint p1  = utq_lm_read_slice_dev<8u>(gp, wi, sh, (r_lane + 31u) & 31u);
        const uint p2  = utq_lm_read_slice_dev<8u>(gp, wi, sh, (r_lane + 30u) & 31u);
        lo32 = ((p2 >> 1u) | (p1 << 7u)) | (own << 15u);
        hi32 = 0u;
    }
};
template <> struct UtqLmRowLoHi<3u, false> {
    template <typename PtrT>
    static inline void run(PtrT gp, uint t, uint r_lane, thread uint& lo32, thread uint& hi32) {
        const uint bp = t * 12u, wi = bp >> 5, sh = bp & 31u;
        const uint own = utq_lm_read_slice_dev<12u>(gp, wi, sh, r_lane);
        const uint p1  = utq_lm_read_slice_dev<12u>(gp, wi, sh, (r_lane + 31u) & 31u);
        const uint p2  = utq_lm_read_slice_dev<12u>(gp, wi, sh, (r_lane + 30u) & 31u);
        lo32 = ((p2 >> 9u) | (p1 << 3u)) | (own << 15u);
        hi32 = 0u;
    }
};
template <uint RATE_X2> struct UtqLmRowLoHi<RATE_X2, true> {
    template <typename PtrT>
    static inline void run(PtrT gp, uint t, uint r_lane, thread uint& lo32, thread uint& hi32) {
        constexpr uint S = 4u * (RATE_X2 - 8u), P = 16u - (RATE_X2 >> 1), PS = P + S;
        const uint hi   = gp[t * 32u + r_lane];
        const uint prev = gp[t * 32u + ((r_lane + 31u) & 31u)] >> (32u - P);
        const uint bp   = t * S, pre = utq_lm_read_slice_dev<S>(gp, 8u + (bp >> 5), bp & 31u, r_lane);
        lo32 = prev | (pre << P) | (hi << PS);
        hi32 = hi >> (32u - PS);
    }
};

template <uint RATE_X2, bool HIGH = (RATE_X2 >= 9u)> struct UtqLmPackGroup;
template <uint RATE_X2> struct UtqLmPackGroup<RATE_X2, false> {
    static inline void run(const thread ulong (&own)[8], thread uint (&out_w)[RATE_X2]) {
        constexpr uint B = 4u * RATE_X2;
        for (uint p = 0u; p < RATE_X2; ++p) out_w[p] = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            const uint bp = t * B, wi = bp >> 5, sh = bp & 31u, v = uint(own[t]);
            out_w[wi] |= (v << sh);
            if (sh > 0u && sh + B > 32u) out_w[wi + 1u] |= (v >> (32u - sh));
        }
    }
};
template <uint RATE_X2> struct UtqLmPackGroup<RATE_X2, true> {
    static inline void run(const thread ulong (&own)[8], thread uint (&out_w)[RATE_X2]) {
        constexpr uint S = 4u * (RATE_X2 - 8u), SMASK = (1u << S) - 1u;
        for (uint p = 8u; p < RATE_X2; ++p) out_w[p] = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            out_w[t] = uint(own[t] >> S);
            const uint pre = uint(own[t]) & SMASK, bp = t * S, wi = 8u + (bp >> 5), sh = bp & 31u;
            out_w[wi] |= (pre << sh);
            if (sh > 0u && sh + S > 32u) out_w[wi + 1u] |= (pre >> (32u - sh));
        }
    }
};

// Overloaded TG-LUT + simd_broadcast tile FMA (zero s_tw/xstage TG SRAM, zero K-loop barriers)
template <uint CB_ID, uint RATE_X2>
inline void utq_lm_fma_state(
    uint lo32, uint raw, uint pre, const threadgroup half* s_lut,
    half4 vxh, ushort xb, thread half4& bacc) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    const half4 w0 = half4(
        s_lut[(UtqLmState<RATE_X2, 0u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 1u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 2u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 3u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]);
    const half4 w1 = half4(
        s_lut[(UtqLmState<RATE_X2, 4u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 5u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 6u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 7u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]);
    bacc = fma(w0, simd_broadcast(vxh, xb), bacc);
    bacc = fma(w1, simd_broadcast(vxh, ushort(xb + 1u)), bacc);
}

template <uint CB_ID, uint RATE_X2>
inline void utq_lm_fma_state(
    uint lo32, uint raw, uint pre, const threadgroup half* s_lut,
    float4 vx, ushort xb, thread float4& acc4) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    const float4 w0 = float4(
        float(s_lut[(UtqLmState<RATE_X2, 0u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 1u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 2u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 3u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]));
    const float4 w1 = float4(
        float(s_lut[(UtqLmState<RATE_X2, 4u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 5u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 6u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 7u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]));
    acc4 = fma(w0, simd_broadcast(vx, xb), acc4);
    acc4 = fma(w1, simd_broadcast(vx, ushort(xb + 1u)), acc4);
}

template <uint CB_ID, uint RATE_X2, bool HIGH = (RATE_X2 >= 9u)> struct UtqLmStreamGrp;

template <uint CB_ID, uint RATE_X2>
struct UtqLmStreamGrp<CB_ID, RATE_X2, false> {
    template <uint T, typename VecT>
    static inline void tile(
        const device uint* gp, uint lane, const threadgroup half* s_lut,
        thread uint& wa, thread uint& wb, thread uint& wc, VecT vx, uint gbase, thread VecT& acc) {
        constexpr uint B = 4u * RATE_X2, P = 16u - (RATE_X2 >> 1);
        constexpr uint W0 = (T * B) >> 5, SH = (T * B) & 31u, W0_NEXT = ((T + 1u) * B) >> 5;
        constexpr bool ADV = (T < 7u) && (W0_NEXT > W0), LD = ADV && (W0_NEXT + 2u < RATE_X2);
        const uint own  = UtqLmWinExtract<B, SH>::run(wa, wb);
        const uint lo32 = UtqLmPrevLow<RATE_X2>::run(own) | (own << P);
        UtqLmWinStep<ADV, LD, W0_NEXT + 2u>::run(gp, lane, wa, wb, wc);
        utq_lm_fma_state<CB_ID, RATE_X2>(lo32, own, 0u, s_lut, vx, ushort(gbase + T * 2u), acc);
    }
    template <typename VecT>
    static inline void run(
        const device uint* gp, uint lane, const threadgroup half* s_lut, VecT vx, uint gbase, thread VecT& acc) {
        uint wa = gp[0u * 32u + lane], wb = gp[1u * 32u + lane];
        uint wc = (RATE_X2 > 2u) ? gp[2u * 32u + lane] : 0u;
        tile<0u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<1u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<2u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<3u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<4u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<5u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<6u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<7u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
    }
};

template <uint CB_ID, uint RATE_X2>
struct UtqLmStreamGrp<CB_ID, RATE_X2, true> {
    template <uint T, typename VecT>
    static inline void tile(
        const device uint* gp, uint lane, const threadgroup half* s_lut,
        thread uint& hi_cur, thread uint& hi_nxt, thread uint& pa, thread uint& pb,
        VecT vx, uint gbase, thread VecT& acc) {
        constexpr uint S = 4u * (RATE_X2 - 8u), P = 16u - (RATE_X2 >> 1), PS = P + S;
        constexpr uint PW0 = (T * S) >> 5, PSH = (T * S) & 31u, PW0_NEXT = ((T + 1u) * S) >> 5;
        constexpr bool PADV = (T < 7u) && (PW0_NEXT > PW0), PLD = PADV && (8u + PW0_NEXT + 1u < RATE_X2);
        const uint hi   = hi_cur;
        const uint pre  = UtqLmWinExtract<S, PSH>::run(pa, pb);
        const uint lo32 = (simd_shuffle_rotate_up(hi, 1) >> (32u - P)) | (pre << P) | (hi << PS);
        hi_cur = hi_nxt;
        if (T + 2u < 8u) hi_nxt = gp[(T + 2u) * 32u + lane];
        UtqLmPreStep<PADV, PLD, 8u + PW0_NEXT + 1u>::run(gp, lane, pa, pb);
        utq_lm_fma_state<CB_ID, RATE_X2>(lo32, hi, pre, s_lut, vx, ushort(gbase + T * 2u), acc);
    }
    template <typename VecT>
    static inline void run(
        const device uint* gp, uint lane, const threadgroup half* s_lut, VecT vx, uint gbase, thread VecT& acc) {
        uint hi_cur = gp[0u * 32u + lane], hi_nxt = gp[1u * 32u + lane];
        uint pa = gp[8u * 32u + lane], pb = (RATE_X2 > 9u) ? gp[9u * 32u + lane] : 0u;
        tile<0u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<1u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<2u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<3u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<4u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<5u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<6u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<7u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
    }
};

template <typename XPtrT>
inline float4 utq_lm_load_x4(XPtrT x, uint k_base, uint orig_K, bool aligned4) {
    if (k_base + 4u <= orig_K) {
        if (aligned4) return utq_load4(x + k_base);
        return float4(float(x[k_base]), float(x[k_base + 1u]), float(x[k_base + 2u]), float(x[k_base + 3u]));
    }
    return float4(
        (k_base + 0u < orig_K) ? float(x[k_base + 0u]) : 0.0f,
        (k_base + 1u < orig_K) ? float(x[k_base + 1u]) : 0.0f,
        (k_base + 2u < orig_K) ? float(x[k_base + 2u]) : 0.0f,
        (k_base + 3u < orig_K) ? float(x[k_base + 3u]) : 0.0f);
}

// Lane-major C=1 fused decode inner K-loop (non-unrolled g=0..1 prevents G17 register/icache cliff!)
template <uint CB_ID, uint RATE_X2, uint SK_TG, uint NR, bool USE_HALF> struct UtqC1LmLoop;

template <uint CB_ID, uint RATE_X2, uint SK_TG, uint NR>
struct UtqC1LmLoop<CB_ID, RATE_X2, SK_TG, NR, true> {
    template <typename XPtrT, typename SuPtrT>
    static inline void run(
        XPtrT x, SuPtrT s_u, const device uint* words, const threadgroup half* s_lut,
        uint rt_base, uint n_rt, uint pad_K, uint orig_K, uint sg, uint lane,
        thread float (&out_acc)[NR]) {
        constexpr uint grp_stride = 32u * RATE_X2;
        const uint n_blk128 = pad_K >> 7;
        #pragma unroll
        for (uint r = 0u; r < NR; ++r) out_acc[r] = 0.0f;
        if (n_blk128 == 0u || (pad_K & 127u) != 0u) return;
        const uint blk_per = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0 = sg * blk_per, blk1 = min(blk0 + blk_per, n_blk128);
        const ulong rt_stride = ulong(pad_K >> 6) * ulong(grp_stride);
        const bool aligned4 = ((orig_K & 3u) == 0u);

        for (uint blk = blk0; blk < blk1; ++blk) {
            float4 vx = utq_lm_load_x4(x, blk * 128u + lane * 4u, orig_K, aligned4);
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);
            const float4 avx = abs(vx);
            const float amax = simd_max(max(max(avx.x, avx.y), max(avx.z, avx.w)));
            const float inv  = (amax > 1e-37f) ? (1.0f / amax) : 0.0f;
            const half4 vxh  = half4(vx * inv);
            #pragma clang loop unroll(disable)
            for (uint r = 0u; r < NR; ++r) {
                const uint rt = rt_base + r;
                if (rt >= n_rt) continue;
                const device uint* w_blk = words + ulong(rt) * rt_stride + ulong(blk * 2u) * ulong(grp_stride);
                half4 bacc = half4(0.0h);
                #pragma clang loop unroll(disable)
                for (uint g = 0u; g < 2u; ++g) {
                    UtqLmStreamGrp<CB_ID, RATE_X2>::run(w_blk + g * grp_stride, lane, s_lut, vxh, g * 16u, bacc);
                }
                out_acc[r] = fma((float(bacc.x) + float(bacc.y)) + (float(bacc.z) + float(bacc.w)), amax, out_acc[r]);
            }
        }
    }
};

template <uint CB_ID, uint RATE_X2, uint SK_TG, uint NR>
struct UtqC1LmLoop<CB_ID, RATE_X2, SK_TG, NR, false> {
    template <typename XPtrT, typename SuPtrT>
    static inline void run(
        XPtrT x, SuPtrT s_u, const device uint* words, const threadgroup half* s_lut,
        uint rt_base, uint n_rt, uint pad_K, uint orig_K, uint sg, uint lane,
        thread float (&out_acc)[NR]) {
        constexpr uint grp_stride = 32u * RATE_X2;
        const uint n_blk128 = pad_K >> 7;
        if (n_blk128 == 0u || (pad_K & 127u) != 0u) {
            #pragma unroll
            for (uint r = 0u; r < NR; ++r) out_acc[r] = 0.0f;
            return;
        }
        const uint blk_per = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0 = sg * blk_per, blk1 = min(blk0 + blk_per, n_blk128);
        const ulong rt_stride = ulong(pad_K >> 6) * ulong(grp_stride);
        const bool aligned4 = ((orig_K & 3u) == 0u);
        float4 acc4[NR];
        #pragma unroll
        for (uint r = 0u; r < NR; ++r) acc4[r] = float4(0.0f);

        for (uint blk = blk0; blk < blk1; ++blk) {
            float4 vx = utq_lm_load_x4(x, blk * 128u + lane * 4u, orig_K, aligned4);
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);
            #pragma clang loop unroll(disable)
            for (uint r = 0u; r < NR; ++r) {
                const uint rt = rt_base + r;
                if (rt >= n_rt) continue;
                const device uint* w_blk = words + ulong(rt) * rt_stride + ulong(blk * 2u) * ulong(grp_stride);
                #pragma clang loop unroll(disable)
                for (uint g = 0u; g < 2u; ++g) {
                    UtqLmStreamGrp<CB_ID, RATE_X2>::run(w_blk + g * grp_stride, lane, s_lut, vx, g * 16u, acc4[r]);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < NR; ++r) out_acc[r] = (acc4[r].x + acc4[r].y) + (acc4[r].z + acc4[r].w);
    }
};

// Lane-major fused MoE gate+up decode inner loop (non-unrolled p=0..1 and g=0..1!)
template <uint CB_ID, uint RATE_X2, uint SK_TG, bool USE_HALF> struct UtqMoeGuLmLoop;

template <uint CB_ID, uint RATE_X2, uint SK_TG>
struct UtqMoeGuLmLoop<CB_ID, RATE_X2, SK_TG, true> {
    template <typename XPtrT, typename SuPtrT>
    static inline void run(
        XPtrT x_row, SuPtrT s_u, const device uint* wg_rt, const device uint* wu_rt,
        const threadgroup half* s_lut, uint pad_K, uint orig_K, uint sg, uint lane,
        thread float& acc_g, thread float& acc_u) {
        constexpr uint grp_stride = 32u * RATE_X2;
        const uint n_blk128 = pad_K >> 7, blk_per = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0 = sg * blk_per, blk1 = min(blk0 + blk_per, n_blk128);
        const bool aligned4 = ((orig_K & 3u) == 0u);
        acc_g = 0.0f; acc_u = 0.0f;
        for (uint blk = blk0; blk < blk1; ++blk) {
            float4 vx = utq_lm_load_x4(x_row, blk * 128u + lane * 4u, orig_K, aligned4);
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);
            const float4 avx = abs(vx);
            const float amax = simd_max(max(max(avx.x, avx.y), max(avx.z, avx.w)));
            const float inv  = (amax > 1e-37f) ? (1.0f / amax) : 0.0f;
            const half4 vxh  = half4(vx * inv);
            const ulong blk_off = ulong(blk * 2u) * ulong(grp_stride);
            #pragma clang loop unroll(disable)
            for (uint p = 0u; p < 2u; ++p) {
                const device uint* wp = ((p == 0u) ? wg_rt : wu_rt) + blk_off;
                half4 bacc = half4(0.0h);
                #pragma clang loop unroll(disable)
                for (uint g = 0u; g < 2u; ++g) {
                    UtqLmStreamGrp<CB_ID, RATE_X2>::run(wp + g * grp_stride, lane, s_lut, vxh, g * 16u, bacc);
                }
                const float bsum = (float(bacc.x) + float(bacc.y)) + (float(bacc.z) + float(bacc.w));
                if (p == 0u) acc_g = fma(bsum, amax, acc_g); else acc_u = fma(bsum, amax, acc_u);
            }
        }
    }
};

template <uint CB_ID, uint RATE_X2, uint SK_TG>
struct UtqMoeGuLmLoop<CB_ID, RATE_X2, SK_TG, false> {
    template <typename XPtrT, typename SuPtrT>
    static inline void run(
        XPtrT x_row, SuPtrT s_u, const device uint* wg_rt, const device uint* wu_rt,
        const threadgroup half* s_lut, uint pad_K, uint orig_K, uint sg, uint lane,
        thread float& acc_g, thread float& acc_u) {
        constexpr uint grp_stride = 32u * RATE_X2;
        const uint n_blk128 = pad_K >> 7, blk_per = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0 = sg * blk_per, blk1 = min(blk0 + blk_per, n_blk128);
        const bool aligned4 = ((orig_K & 3u) == 0u);
        float4 ag4 = float4(0.0f), au4 = float4(0.0f);
        for (uint blk = blk0; blk < blk1; ++blk) {
            float4 vx = utq_lm_load_x4(x_row, blk * 128u + lane * 4u, orig_K, aligned4);
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);
            const ulong blk_off = ulong(blk * 2u) * ulong(grp_stride);
            #pragma clang loop unroll(disable)
            for (uint p = 0u; p < 2u; ++p) {
                const device uint* wp = ((p == 0u) ? wg_rt : wu_rt) + blk_off;
                thread float4& acc_ref = (p == 0u) ? ag4 : au4;
                #pragma clang loop unroll(disable)
                for (uint g = 0u; g < 2u; ++g) {
                    UtqLmStreamGrp<CB_ID, RATE_X2>::run(wp + g * grp_stride, lane, s_lut, vx, g * 16u, acc_ref);
                }
            }
        }
        acc_g = (ag4.x + ag4.y) + (ag4.z + ag4.w);
        acc_u = (au4.x + au4.y) + (au4.z + au4.w);
    }
};
// === UTQ_MLX_SHADER_END: _UTQ_MLX_LM_HEADER_EXT ===
