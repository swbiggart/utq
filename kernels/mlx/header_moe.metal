// SPDX-License-Identifier: Apache-2.0
// Shared MSL 3.2+ MoE activation, shuffle-ring unpack, and fused gate+up helpers.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_METAL_HEADER_MOE ===
// Model-accurate MoE activation (matches utq/include/utq_v1.h & utq_kernels.metal bit-for-bit)
inline float utq_bf16r(float x) {
    return float(bfloat(x));
}

inline float utq_apply_act(float gv, float uv, uint act_mode, float limit, float linear_beta) {
    if (act_mode == 0u) {
        return (gv / (1.0f + precise::exp(-gv))) * uv;
    }
    gv = utq_bf16r(gv);
    uv = utq_bf16r(uv);
    if (act_mode == 3u) {
        const float beta  = (limit > 0.0f) ? limit : 1.0f;
        const float g_act = (beta * precise::tanh(gv / beta)) / (1.0f + precise::exp(-gv));
        const float u_act = (linear_beta > 0.0f) ? (linear_beta * precise::tanh(uv / linear_beta)) : uv;
        return utq_bf16r(g_act * u_act);
    }
    if (act_mode == 2u) {
        const float gc  = min(gv, limit);
        const float uc  = clamp(uv, -limit, limit);
        const float sg  = utq_bf16r(1.0f / (1.0f + precise::exp(-utq_bf16r(gc * 1.702f))));
        const float glu = utq_bf16r(gc * sg);
        return utq_bf16r(utq_bf16r(uc + 1.0f) * glu);
    }
    if (act_mode == 1u && limit > 0.0f) {
        gv = min(gv, limit);
        uv = clamp(uv, -limit, limit);
    }
    return utq_bf16r((gv / (1.0f + precise::exp(-gv))) * uv);
}

// Register-shuffle circular ring unpack (zero s_tw TG memory for pipelined MoE prefill)
template <uint NWORDS, bool WIDE = (NWORDS > 32u)>
struct UtqShflRing {
    uint w_lo;
    template <typename PtrT>
    inline void load(PtrT tw_g, uint lane) {
        w_lo = (lane < NWORDS) ? tw_g[lane] : 0u;
    }
    inline uint read(uint ridx) const {
        const uint raw = (ridx == 0u) ? (NWORDS - 1u) : (ridx - 1u);
        const uint v = simd_shuffle(w_lo, ushort(raw & 31u));
        return (ridx <= NWORDS) ? v : 0u;
    }
};

template <uint NWORDS>
struct UtqShflRing<NWORDS, true> {
    uint w_lo;
    uint w_hi;
    template <typename PtrT>
    inline void load(PtrT tw_g, uint lane) {
        w_lo = (lane < NWORDS) ? tw_g[lane] : 0u;
        w_hi = (lane + 32u < NWORDS) ? tw_g[lane + 32u] : 0u;
    }
    inline uint read(uint ridx) const {
        const uint raw = (ridx == 0u) ? (NWORDS - 1u) : (ridx - 1u);
        const uint v0 = simd_shuffle(w_lo, ushort(raw & 31u));
        const uint v1 = simd_shuffle(w_hi, ushort(raw & 31u));
        return (ridx > NWORDS) ? 0u : ((raw < 32u) ? v0 : v1);
    }
};

template <bool TWO_WORD, bool NONZERO_OFF>
struct UtqHi32Shfl {
    template <typename RingT>
    static inline uint build(thread const RingT& ring, uint widx, uint t1, uint off, uint rsh) {
        const uint t2 = ring.read(widx + 2u);
        return UtqFunnelR<NONZERO_OFF>::run(t1, t2, off, rsh);
    }
};

template <bool NONZERO_OFF>
struct UtqHi32Shfl<true, NONZERO_OFF> {
    template <typename RingT>
    static inline uint build(thread const RingT&, uint, uint t1, uint off, uint) {
        return t1 >> off;
    }
};

// Aliased TG memory for pipelined on-chip MoE prefill (s_C aliases s_W + s_X)
template <uint LUT_SZ, uint BM, uint LDW, uint LDX, uint LDC, uint NUM_C>
struct UtqMoePreSm {
    alignas(16) half s_lut[LUT_SZ];
    uint s_src_r[BM];
    union {
        struct {
            alignas(16) half s_W[32u * LDW];
            alignas(16) half s_X[BM * LDX];
        } k;
        alignas(16) float s_C[NUM_C * BM * LDC];
    } u;
};

// Fused MoE gate+up decode inner loop sharing ONE s_u + FWHT-128 xstage across BOTH gate & up
template <uint CB_ID, uint RATE_X2, uint SK_TG, bool USE_HALF>
struct UtqMoeGuLoop;

template <uint CB_ID, uint RATE_X2, uint SK_TG>
struct UtqMoeGuLoop<CB_ID, RATE_X2, SK_TG, true> {
    template <typename XPtrT, typename SuPtrT, typename WPtrT>
    static inline void run(
        XPtrT x_row,
        SuPtrT s_u,
        WPtrT wg_rt,
        WPtrT wu_rt,
        const threadgroup half* s_lut,
        threadgroup uint* s_tw_sg,
        threadgroup UtqC1XStage<true, SK_TG>& xstage,
        uint pad_K, uint orig_K,
        uint sg, uint lane,
        thread float& acc_g,
        thread float& acc_u) {
        constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
        constexpr uint nwords      = 4u * RATE_X2;
        constexpr uint nvec4       = 4u * RATE_X2;
        constexpr uint k_even      = RATE_X2 >> 1;
        constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr bool TWO_WORD    = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
        constexpr bool NONZERO_OFF = (RATE_X2 != 9u);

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

        const bool aligned4     = ((orig_K & 3u) == 0u);
        threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(s_tw_sg);
        threadgroup half4* sx4  = reinterpret_cast<threadgroup half4*>(xstage.s_x + sg * 128u);

        acc_g = 0.0f;
        acc_u = 0.0f;

        for (uint blk = blk0; blk < blk1; ++blk) {
            const uint k_base = blk * 128u + lane * 4u;
            float4 vx;
            if (k_base + 4u <= orig_K) {
                if (aligned4) {
                    vx = utq_load4(x_row + k_base);
                } else {
                    vx = float4(float(x_row[k_base]), float(x_row[k_base + 1u]),
                                float(x_row[k_base + 2u]), float(x_row[k_base + 3u]));
                }
            } else {
                vx = float4(
                    (k_base + 0u < orig_K) ? float(x_row[k_base + 0u]) : 0.0f,
                    (k_base + 1u < orig_K) ? float(x_row[k_base + 1u]) : 0.0f,
                    (k_base + 2u < orig_K) ? float(x_row[k_base + 2u]) : 0.0f,
                    (k_base + 3u < orig_K) ? float(x_row[k_base + 3u]) : 0.0f);
            }
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);

            const float4 avx = abs(vx);
            const float amax = simd_max(max(max(avx.x, avx.y), max(avx.z, avx.w)));
            const float inv  = (amax > 1e-37f) ? (1.0f / amax) : 0.0f;
            sx4[lane]        = half4(vx * inv);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                WPtrT w_blk = ((p == 0u) ? wg_rt : wu_rt) + ulong(blk * 16u) * nwords;
                half4 bacc  = half4(0.0h);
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
                        bacc = fma(w0, sx4[x_idx], bacc);
                        bacc = fma(w1, sx4[x_idx + 1u], bacc);
                    }
                    if (g4 < 3u) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                const float bsum = (float(bacc.x) + float(bacc.y)) + (float(bacc.z) + float(bacc.w));
                if (p == 0u) {
                    acc_g = fma(bsum, amax, acc_g);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    acc_u = fma(bsum, amax, acc_u);
                }
            }
            if (blk + 1u < blk1) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
};

template <uint CB_ID, uint RATE_X2, uint SK_TG>
struct UtqMoeGuLoop<CB_ID, RATE_X2, SK_TG, false> {
    template <typename XPtrT, typename SuPtrT, typename WPtrT>
    static inline void run(
        XPtrT x_row,
        SuPtrT s_u,
        WPtrT wg_rt,
        WPtrT wu_rt,
        const threadgroup half* s_lut,
        threadgroup uint* s_tw_sg,
        threadgroup UtqC1XStage<false, SK_TG>& xstage,
        uint pad_K, uint orig_K,
        uint sg, uint lane,
        thread float& acc_g,
        thread float& acc_u) {
        constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
        constexpr uint nwords      = 4u * RATE_X2;
        constexpr uint nvec4       = 4u * RATE_X2;
        constexpr uint k_even      = RATE_X2 >> 1;
        constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr bool TWO_WORD    = (RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
        constexpr bool NONZERO_OFF = (RATE_X2 != 9u);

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

        const bool aligned4      = ((orig_K & 3u) == 0u);
        threadgroup uint4*  dst4 = reinterpret_cast<threadgroup uint4*>(s_tw_sg);
        threadgroup float4* sx4  = reinterpret_cast<threadgroup float4*>(xstage.s_x + sg * 128u);

        float4 ag4 = float4(0.0f);
        float4 au4 = float4(0.0f);

        for (uint blk = blk0; blk < blk1; ++blk) {
            const uint k_base = blk * 128u + lane * 4u;
            float4 vx;
            if (k_base + 4u <= orig_K) {
                if (aligned4) {
                    vx = utq_load4(x_row + k_base);
                } else {
                    vx = float4(float(x_row[k_base]), float(x_row[k_base + 1u]),
                                float(x_row[k_base + 2u]), float(x_row[k_base + 3u]));
                }
            } else {
                vx = float4(
                    (k_base + 0u < orig_K) ? float(x_row[k_base + 0u]) : 0.0f,
                    (k_base + 1u < orig_K) ? float(x_row[k_base + 1u]) : 0.0f,
                    (k_base + 2u < orig_K) ? float(x_row[k_base + 2u]) : 0.0f,
                    (k_base + 3u < orig_K) ? float(x_row[k_base + 3u]) : 0.0f);
            }
            utq_apply_su4(vx, s_u, blk, lane);
            utq_fwht128(vx, lane);
            sx4[lane] = vx;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                WPtrT w_blk = ((p == 0u) ? wg_rt : wu_rt) + ulong(blk * 16u) * nwords;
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
                        if (p == 0u) {
                            ag4 = fma(w0, x0, ag4);
                            ag4 = fma(w1, x1, ag4);
                        } else {
                            au4 = fma(w0, x0, au4);
                            au4 = fma(w1, x1, au4);
                        }
                    }
                    if (g4 < 3u) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (p == 0u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (blk + 1u < blk1) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        acc_g = (ag4.x + ag4.y) + (ag4.z + ag4.w);
        acc_u = (au4.x + au4.y) + (au4.z + au4.w);
    }
};
// === UTQ_MLX_SHADER_END: _UTQ_MLX_METAL_HEADER_MOE ===
