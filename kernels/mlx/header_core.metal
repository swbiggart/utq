// SPDX-License-Identifier: Apache-2.0
// Shared MSL 3.2+ core helpers for mx.fast.metal_kernel (C++14-safe, 0 warnings).

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_METAL_HEADER_CORE ===
constant constexpr uint  UTQ_MUL_CONST  = 0x6B859E4Du;
constant constexpr float UTQ_HAD128_INV = 0.08838834764831845f;

// Typed coalesced 4-element device/constant loads & device stores (float, half, bfloat)
inline float4 utq_load4(const device float* p) {
    return *reinterpret_cast<const device float4*>(p);
}
inline float4 utq_load4(const device half* p) {
    return float4(*reinterpret_cast<const device half4*>(p));
}
inline float4 utq_load4(const device bfloat* p) {
    return float4(*reinterpret_cast<const device bfloat4*>(p));
}
inline float4 utq_load4(const constant float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}
inline float4 utq_load4(const constant half* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline float4 utq_load4(const constant bfloat* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}

inline const device uint4* utq_as_u4(const device uint* p) {
    return reinterpret_cast<const device uint4*>(p);
}
inline const constant uint4* utq_as_u4(const constant uint* p) {
    return reinterpret_cast<const constant uint4*>(p);
}

inline void utq_store4(device float* p, float4 v) {
    *reinterpret_cast<device float4*>(p) = v;
}
inline void utq_store4(device half* p, float4 v) {
    *reinterpret_cast<device half4*>(p) = half4(v);
}
inline void utq_store4(device bfloat* p, float4 v) {
    *reinterpret_cast<device bfloat4*>(p) = bfloat4(v);
}

inline void utq_store4_raw(device float* p, float a, float b, float c, float d) {
    *reinterpret_cast<device float4*>(p) = float4(a, b, c, d);
}
inline void utq_store4_raw(device half* p, half a, half b, half c, half d) {
    *reinterpret_cast<device half4*>(p) = half4(a, b, c, d);
}
inline void utq_store4_raw(device bfloat* p, bfloat a, bfloat b, bfloat c, bfloat d) {
    *reinterpret_cast<device bfloat4*>(p) = bfloat4(a, b, c, d);
}

inline float4 utq_load_f4(const device float* p, ulong off) {
    return *reinterpret_cast<const device float4*>(p + off);
}
inline float4 utq_load_f4(const constant float* p, ulong off) {
    return float4(p[off], p[off + 1u], p[off + 2u], p[off + 3u]);
}

// Compile-time half4-inner vs float4-inner accumulator trait (exact FP32 for float inputs)
template <typename T>
struct UtqUseHalfAcc { static constant constexpr bool value = true; };
template <>
struct UtqUseHalfAcc<float> { static constant constexpr bool value = false; };

// Exact LSB-first 16-bit trellis state extraction from a window of up to 72 bits (lo32, hi32)
template <uint SH, uint MODE = (SH == 0u) ? 3u : ((SH + 16u <= 32u) ? 0u : ((SH >= 32u) ? 1u : 2u))>
struct UtqExt16;

template <uint SH>
struct UtqExt16<SH, 3u> {
    static inline uint run(uint lo32, ulong) { return lo32 & 0xFFFFu; }
};

template <uint SH>
struct UtqExt16<SH, 0u> {
    static inline uint run(uint lo32, ulong) { return extract_bits(lo32, SH, 16u); }
};

template <uint SH>
struct UtqExt16<SH, 1u> {
    static inline uint run(uint, ulong hi32) { return uint(hi32 >> (SH - 32u)) & 0xffffu; }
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

// UB-free funnel shift: for all rates except rate_x2==9, off is strictly in [1..31]
template <bool NONZERO_OFF>
struct UtqFunnelR {
    static inline uint run(uint lo, uint hi, uint off, uint) {
        return (lo >> off) | (hi << (32u - off));
    }
};

template <>
struct UtqFunnelR<false> {
    static inline uint run(uint lo, uint hi, uint off, uint rsh) {
        return (lo >> off) | ((hi << rsh) << 1u);
    }
};

template <bool TWO_WORD, bool NONZERO_OFF>
struct UtqHi32Tg {
    static inline uint build(const threadgroup uint* tw, uint i2, bool v2, uint t1, uint off, uint rsh) {
        const uint t2 = v2 ? tw[i2] : 0u;
        return UtqFunnelR<NONZERO_OFF>::run(t1, t2, off, rsh);
    }
};

template <bool NONZERO_OFF>
struct UtqHi32Tg<true, NONZERO_OFF> {
    static inline uint build(const threadgroup uint*, uint, bool, uint t1, uint off, uint) {
        return t1 >> off;
    }
};

template <bool TWO_WORD, bool NONZERO_OFF>
struct UtqHi32Dev {
    template <typename PtrT>
    static inline uint build(PtrT tw_g, uint nwords, uint widx, uint t1, uint off, uint rsh) {
        const uint t2 = (widx + 1u < nwords) ? tw_g[widx + 1u] : 0u;
        return UtqFunnelR<NONZERO_OFF>::run(t1, t2, off, rsh);
    }
};

template <bool NONZERO_OFF>
struct UtqHi32Dev<true, NONZERO_OFF> {
    template <typename PtrT>
    static inline uint build(PtrT, uint, uint, uint t1, uint off, uint) {
        return t1 >> off;
    }
};

// Coalesced 4-tile uint4 loader into per-simdgroup threadgroup staging buffer
template <uint NVEC4, bool WIDE = (NVEC4 > 32u)>
struct UtqBurst4 {
    template <typename SrcPtrT>
    static inline void load(SrcPtrT src4, uint lane, thread uint4& p0, thread uint4&) {
        if (lane < NVEC4) p0 = src4[lane];
    }
    static inline void store(threadgroup uint4* dst4, uint lane, uint4 p0, uint4) {
        if (lane < NVEC4) dst4[lane] = p0;
    }
    template <typename SrcPtrT>
    static inline void copy(SrcPtrT src4, threadgroup uint4* dst4, uint lane) {
        if (lane < NVEC4) dst4[lane] = src4[lane];
    }
};

template <uint NVEC4>
struct UtqBurst4<NVEC4, true> {
    template <typename SrcPtrT>
    static inline void load(SrcPtrT src4, uint lane, thread uint4& p0, thread uint4& p1) {
        p0 = src4[lane];
        if (lane + 32u < NVEC4) p1 = src4[lane + 32u];
    }
    static inline void store(threadgroup uint4* dst4, uint lane, uint4 p0, uint4 p1) {
        dst4[lane] = p0;
        if (lane + 32u < NVEC4) dst4[lane + 32u] = p1;
    }
    template <typename SrcPtrT>
    static inline void copy(SrcPtrT src4, threadgroup uint4* dst4, uint lane) {
        dst4[lane] = src4[lane];
        if (lane + 32u < NVEC4) dst4[lane + 32u] = src4[lane + 32u];
    }
};

// Orthonormal Sylvester FWHT-128 (4 elements/lane across 32-lane simdgroup)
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

template <typename PtrT>
inline void utq_apply_su4(thread float4& v, PtrT su_e, uint blk128, uint lane) {
    const uint su_w = su_e[(blk128 << 2) + (lane >> 3)];
    const uint sb   = (su_w >> ((lane & 7u) << 2)) & 0xFu;
    v.x = (sb & 1u) ? -v.x : v.x;
    v.y = (sb & 2u) ? -v.y : v.y;
    v.z = (sb & 4u) ? -v.z : v.z;
    v.w = (sb & 8u) ? -v.w : v.w;
}

template <uint LUT_SZ, uint NTHREADS>
inline void utq_load_lut_tg(const device half* lut_f16, threadgroup half* s_lut, uint tid) {
    constexpr uint NV4 = LUT_SZ >> 2;
    const device half4* src4 = reinterpret_cast<const device half4*>(lut_f16);
    threadgroup half4*  dst4 = reinterpret_cast<threadgroup half4*>(s_lut);
    for (uint i = tid; i < NV4; i += NTHREADS) {
        dst4[i] = src4[i];
    }
}

template <uint LUT_SZ, uint NTHREADS>
inline void utq_load_lut_tg(const constant half* lut_f16, threadgroup half* s_lut, uint tid) {
    constexpr uint NV4 = LUT_SZ >> 2;
    const constant half4* src4 = reinterpret_cast<const constant half4*>(lut_f16);
    threadgroup half4*    dst4 = reinterpret_cast<threadgroup half4*>(s_lut);
    for (uint i = tid; i < NV4; i += NTHREADS) {
        dst4[i] = src4[i];
    }
}

// Per-simdgroup staged x_rot storage for C=1 fused decode
template <bool USE_HALF, uint SK_TG>
struct UtqC1XStage {
    alignas(16) half s_x[SK_TG * 128u];
};

template <uint SK_TG>
struct UtqC1XStage<false, SK_TG> {
    alignas(16) float s_x[SK_TG * 128u];
};

// C=1 fused decode inner K-loop (specialized for half4-inner vs exact FP32-inner)
template <uint CB_ID, uint RATE_X2, uint SK_TG, uint NR, bool USE_HALF>
struct UtqC1Loop;

// Fast half4-inner + overflow-proof per-blk128 b_amax FP32-outer path (BF16 / FP16 inputs)
template <uint CB_ID, uint RATE_X2, uint SK_TG, uint NR>
struct UtqC1Loop<CB_ID, RATE_X2, SK_TG, NR, true> {
    template <typename XPtrT, typename SuPtrT, typename WPtrT>
    static inline void run(
        XPtrT  x,
        SuPtrT s_u,
        WPtrT  words,
        const threadgroup half* s_lut,
        threadgroup uint*  s_tw_sg,
        threadgroup UtqC1XStage<true, SK_TG>& xstage,
        uint rt_base, uint n_rt, uint pad_K, uint orig_K,
        uint sg, uint lane,
        thread float (&out_acc)[NR]) {
        constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
        constexpr uint nwords      = 4u * RATE_X2;
        constexpr uint nvec4       = 4u * RATE_X2;
        constexpr uint k_even      = RATE_X2 >> 1;
        constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr bool TWO_WORD    = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
        constexpr bool NONZERO_OFF = (RATE_X2 != 9u);

        const uint n_cb     = pad_K >> 3;
        const uint n_blk128 = pad_K >> 7;
        const uint blk_per  = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0     = sg * blk_per;
        const uint blk1     = min(blk0 + blk_per, n_blk128);

        const uint b0   = 16u + 4u * lane * RATE_X2 + k_even;
        const uint widx = b0 >> 5;
        const uint off  = b0 & 31u;
        const uint rsh  = 31u - off;
        const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
        const bool v1   = (RATE_X2 >= 5u) || (widx < nwords);
        const bool v2   = (widx + 1u < nwords);
        const uint i1   = v1 ? widx : 0u;
        const uint i2   = v2 ? (widx + 1u) : 0u;

        const ulong rt_stride = ulong(n_cb) * nwords;
        const bool aligned4   = ((orig_K & 3u) == 0u);
        threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(s_tw_sg);
        threadgroup half4* sx4  = reinterpret_cast<threadgroup half4*>(xstage.s_x + sg * 128u);

        #pragma unroll
        for (uint r = 0u; r < NR; ++r) out_acc[r] = 0.0f;

        for (uint blk = blk0; blk < blk1; ++blk) {
            const uint k_base = blk * 128u + lane * 4u;
            float4 vx;
            if (k_base + 4u <= orig_K) {
                if (aligned4) {
                    vx = utq_load4(x + k_base);
                } else {
                    vx = float4(float(x[k_base]), float(x[k_base + 1u]),
                                float(x[k_base + 2u]), float(x[k_base + 3u]));
                }
            } else {
                vx = float4(
                    (k_base + 0u < orig_K) ? float(x[k_base + 0u]) : 0.0f,
                    (k_base + 1u < orig_K) ? float(x[k_base + 1u]) : 0.0f,
                    (k_base + 2u < orig_K) ? float(x[k_base + 2u]) : 0.0f,
                    (k_base + 3u < orig_K) ? float(x[k_base + 3u]) : 0.0f);
            }
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);

            const float4 avx  = abs(vx);
            const float amax  = simd_max(max(max(avx.x, avx.y), max(avx.z, avx.w)));
            const float inv   = (amax > 1e-37f) ? (1.0f / amax) : 0.0f;
            sx4[lane]         = half4(vx * inv);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const uint rt = rt_base + r;
                if (rt >= n_rt) continue;
                WPtrT w_blk = words + ulong(rt) * rt_stride + ulong(blk * 16u) * nwords;

                half4 bacc = half4(0.0h);
                uint4 pf0 = uint4(0u), pf1 = uint4(0u);
                UtqBurst4<nvec4>::load(utq_as_u4(w_blk), lane, pf0, pf1);

                #pragma unroll
                for (uint g4 = 0u; g4 < 4u; ++g4) {
                    UtqBurst4<nvec4>::store(dst4, lane, pf0, pf1);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    if (g4 < 3u) {
                        UtqBurst4<nvec4>::load(
                            utq_as_u4(w_blk + (g4 + 1u) * 4u * nwords),
                            lane, pf0, pf1);
                    }

                    #pragma unroll
                    for (uint t = 0u; t < 4u; ++t) {
                        const threadgroup uint* tw = s_tw_sg + t * nwords;
                        const uint t0 = tw[i0];
                        const uint t1 = v1 ? tw[i1] : 0u;
                        const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
                        const uint high = UtqHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
                        const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);

                        const half4 w0 = half4(
                            s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                            s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                            s_lut[(utq_ext16<RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                            s_lut[(utq_ext16<RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
                        const half4 w1 = half4(
                            s_lut[(utq_ext16<2u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                            s_lut[(utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                            s_lut[(utq_ext16<3u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                            s_lut[(utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);

                        const uint x_idx = (g4 * 4u + t) * 2u;
                        const half4 x0   = sx4[x_idx];
                        const half4 x1   = sx4[x_idx + 1u];
                        bacc = fma(w0, x0, bacc);
                        bacc = fma(w1, x1, bacc);
                    }
                    if (g4 < 3u) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                const float bsum = (float(bacc.x) + float(bacc.y)) + (float(bacc.z) + float(bacc.w));
                out_acc[r] = fma(bsum, amax, out_acc[r]);
                if (r + 1u < NR) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (blk + 1u < blk1) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
};

// Exact FP32-inner path (FP32 inputs — guarantees < 1e-5 L2 conformance parity)
template <uint CB_ID, uint RATE_X2, uint SK_TG, uint NR>
struct UtqC1Loop<CB_ID, RATE_X2, SK_TG, NR, false> {
    template <typename XPtrT, typename SuPtrT, typename WPtrT>
    static inline void run(
        XPtrT  x,
        SuPtrT s_u,
        WPtrT  words,
        const threadgroup half* s_lut,
        threadgroup uint*  s_tw_sg,
        threadgroup UtqC1XStage<false, SK_TG>& xstage,
        uint rt_base, uint n_rt, uint pad_K, uint orig_K,
        uint sg, uint lane,
        thread float (&out_acc)[NR]) {
        constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
        constexpr uint nwords      = 4u * RATE_X2;
        constexpr uint nvec4       = 4u * RATE_X2;
        constexpr uint k_even      = RATE_X2 >> 1;
        constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr bool TWO_WORD    = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
        constexpr bool NONZERO_OFF = (RATE_X2 != 9u);

        const uint n_cb     = pad_K >> 3;
        const uint n_blk128 = pad_K >> 7;
        const uint blk_per  = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0     = sg * blk_per;
        const uint blk1     = min(blk0 + blk_per, n_blk128);

        const uint b0   = 16u + 4u * lane * RATE_X2 + k_even;
        const uint widx = b0 >> 5;
        const uint off  = b0 & 31u;
        const uint rsh  = 31u - off;
        const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
        const bool v1   = (RATE_X2 >= 5u) || (widx < nwords);
        const bool v2   = (widx + 1u < nwords);
        const uint i1   = v1 ? widx : 0u;
        const uint i2   = v2 ? (widx + 1u) : 0u;

        const ulong rt_stride = ulong(n_cb) * nwords;
        const bool aligned4   = ((orig_K & 3u) == 0u);
        threadgroup uint4*  dst4 = reinterpret_cast<threadgroup uint4*>(s_tw_sg);
        threadgroup float4* sx4  = reinterpret_cast<threadgroup float4*>(xstage.s_x + sg * 128u);

        float4 acc4[NR];
        #pragma unroll
        for (uint r = 0u; r < NR; ++r) acc4[r] = float4(0.0f);

        for (uint blk = blk0; blk < blk1; ++blk) {
            const uint k_base = blk * 128u + lane * 4u;
            float4 vx;
            if (k_base + 4u <= orig_K) {
                if (aligned4) {
                    vx = utq_load4(x + k_base);
                } else {
                    vx = float4(float(x[k_base]), float(x[k_base + 1u]),
                                float(x[k_base + 2u]), float(x[k_base + 3u]));
                }
            } else {
                vx = float4(
                    (k_base + 0u < orig_K) ? float(x[k_base + 0u]) : 0.0f,
                    (k_base + 1u < orig_K) ? float(x[k_base + 1u]) : 0.0f,
                    (k_base + 2u < orig_K) ? float(x[k_base + 2u]) : 0.0f,
                    (k_base + 3u < orig_K) ? float(x[k_base + 3u]) : 0.0f);
            }
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);
            sx4[lane] = vx;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const uint rt = rt_base + r;
                if (rt >= n_rt) continue;
                WPtrT w_blk = words + ulong(rt) * rt_stride + ulong(blk * 16u) * nwords;

                uint4 pf0 = uint4(0u), pf1 = uint4(0u);
                UtqBurst4<nvec4>::load(utq_as_u4(w_blk), lane, pf0, pf1);

                #pragma unroll
                for (uint g4 = 0u; g4 < 4u; ++g4) {
                    UtqBurst4<nvec4>::store(dst4, lane, pf0, pf1);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    if (g4 < 3u) {
                        UtqBurst4<nvec4>::load(
                            utq_as_u4(w_blk + (g4 + 1u) * 4u * nwords),
                            lane, pf0, pf1);
                    }

                    #pragma unroll
                    for (uint t = 0u; t < 4u; ++t) {
                        const threadgroup uint* tw = s_tw_sg + t * nwords;
                        const uint t0 = tw[i0];
                        const uint t1 = v1 ? tw[i1] : 0u;
                        const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
                        const uint high = UtqHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
                        const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);

                        const float4 w0 = float4(
                            float(s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                            float(s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                            float(s_lut[(utq_ext16<RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                            float(s_lut[(utq_ext16<RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
                        const float4 w1 = float4(
                            float(s_lut[(utq_ext16<2u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                            float(s_lut[(utq_ext16<2u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                            float(s_lut[(utq_ext16<3u * RATE_X2>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                            float(s_lut[(utq_ext16<3u * RATE_X2 + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));

                        const uint x_idx = (g4 * 4u + t) * 2u;
                        const float4 x0  = sx4[x_idx];
                        const float4 x1  = sx4[x_idx + 1u];
                        acc4[r] = fma(w0, x0, acc4[r]);
                        acc4[r] = fma(w1, x1, acc4[r]);
                    }
                    if (g4 < 3u) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (r + 1u < NR) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (blk + 1u < blk1) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        #pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            out_acc[r] = (acc4[r].x + acc4[r].y) + (acc4[r].z + acc4[r].w);
        }
    }
};

// Deterministic TG-local Split-K reduction + s_row epilogue for C=1 decode
template <uint SK_TG, uint NR, typename OutT, typename SrPtrT>
inline void utq_c1_epilogue(
    const thread float (&acc)[NR],
    threadgroup float* s_red,
    SrPtrT s_row,
    device OutT* y,
    uint rt_base, uint orig_N, uint sg, uint lane) {
    if (SK_TG == 1u) {
        #pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = (rt_base + r) * 32u + lane;
            if (row < orig_N) {
                y[row] = OutT(acc[r] * s_row[row]);
            }
        }
        return;
    }
    #pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        s_red[(sg * NR + r) * 32u + lane] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = (rt_base + r) * 32u + lane;
            if (row < orig_N) {
                float sum = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < SK_TG; ++s) {
                    sum += s_red[(s * NR + r) * 32u + lane];
                }
                y[row] = OutT(sum * s_row[row]);
            }
        }
    }
}
// === UTQ_MLX_SHADER_END: _UTQ_MLX_METAL_HEADER_CORE ===
