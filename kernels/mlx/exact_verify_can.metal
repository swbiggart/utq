// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ canonical 0-ULP batch-invariant small-M exact-verify decode kernels (1/2/3-way).

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_EXACT_CAN_EXT ===
template <typename XPtrT>
inline float4 utq_exact_load_x4(XPtrT x, uint k_base, uint orig_K, bool aligned4) {
    if (k_base + 4u <= orig_K) {
        if (aligned4) return utq_load4(x + k_base);
        return float4(float(x[k_base]), float(x[k_base + 1u]),
                      float(x[k_base + 2u]), float(x[k_base + 3u]));
    }
    return float4(
        (k_base + 0u < orig_K) ? float(x[k_base + 0u]) : 0.0f,
        (k_base + 1u < orig_K) ? float(x[k_base + 1u]) : 0.0f,
        (k_base + 2u < orig_K) ? float(x[k_base + 2u]) : 0.0f,
        (k_base + 3u < orig_K) ? float(x[k_base + 3u]) : 0.0f);
}

// Deterministic TG-local Split-K reduction + s_row epilogue matching utq_c1_epilogue 0-ULP per token
template <uint SK_TG, uint B_TOK, typename OutT, typename SrPtrT>
inline void utq_exact_epilogue(
    const thread float (&acc)[B_TOK],
    threadgroup float* s_red,
    SrPtrT s_row,
    device OutT* y,
    uint rt, uint orig_N, uint m0, uint M, uint sg, uint lane) {
    const uint row = rt * 32u + lane;
    if (SK_TG == 1u) {
        if (row < orig_N) {
            const float sc = s_row[row];
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                if (m0 + b < M) {
                    y[ulong(m0 + b) * orig_N + row] = OutT(acc[b] * sc);
                }
            }
        }
        return;
    }
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) {
        s_red[(sg * B_TOK + b) * 32u + lane] = acc[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && row < orig_N) {
        const float sc = s_row[row];
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            if (m0 + b < M) {
                float sum = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < SK_TG; ++s) {
                    sum += s_red[(s * B_TOK + b) * 32u + lane];
                }
                y[ulong(m0 + b) * orig_N + row] = OutT(sum * sc);
            }
        }
    }
}

// Canonical 0-ULP multi-token inner K-loop (bit-identical per token to UtqC1Loop<..., NR=1>)
template <uint CB_ID, uint RATE_X2, uint SK_TG, uint B_TOK, bool USE_HALF>
struct UtqExactCanLoop;

template <uint CB_ID, uint RATE_X2, uint SK_TG, uint B_TOK>
struct UtqExactCanLoop<CB_ID, RATE_X2, SK_TG, B_TOK, true> {
    template <typename XPtrT, typename SuPtrT, typename WPtrT>
    static inline void run(
        XPtrT x, SuPtrT s_u, WPtrT words, const threadgroup half* s_lut,
        threadgroup uint* s_tw_sg, uint rt, uint pad_K, uint orig_K,
        uint m0, uint M, uint sg, uint lane, thread float (&out_acc)[B_TOK]) {
        constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
        constexpr uint nwords      = 4u * RATE_X2;
        constexpr uint nvec4       = 4u * RATE_X2;
        constexpr uint k_even      = RATE_X2 >> 1;
        constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr bool TWO_WORD = (
            RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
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

        const ulong rt_stride   = ulong(n_cb) * nwords;
        const bool aligned4     = ((orig_K & 3u) == 0u);
        threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(s_tw_sg);

        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) out_acc[b] = 0.0f;

        for (uint blk = blk0; blk < blk1; ++blk) {
            half4 vxh[B_TOK];
            half4 bacc[B_TOK];
            float amax[B_TOK];
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                const uint mr = m0 + b;
                float4 vx = (mr < M)
                    ? utq_exact_load_x4(x + ulong(mr) * orig_K, blk * 128u + lane * 4u, orig_K, aligned4)
                    : float4(0.0f);
                utq_apply_su4(vx, s_u, blk, lane);
                utq_fwht128(vx, lane);
                const float4 avx = abs(vx);
                const float am   = simd_max(max(max(avx.x, avx.y), max(avx.z, avx.w)));
                const float inv  = (am > 1e-37f) ? (1.0f / am) : 0.0f;
                amax[b] = am;
                vxh[b]  = half4(vx * inv);
                bacc[b] = half4(0.0h);
            }

            WPtrT w_blk = words + ulong(rt) * rt_stride + ulong(blk * 16u) * nwords;
            uint4 pf0 = uint4(0u), pf1 = uint4(0u);
            UtqBurst4<nvec4>::load(utq_as_u4(w_blk), lane, pf0, pf1);

            #pragma unroll
            for (uint g4 = 0u; g4 < 4u; ++g4) {
                UtqBurst4<nvec4>::store(dst4, lane, pf0, pf1);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (g4 < 3u) {
                    UtqBurst4<nvec4>::load(utq_as_u4(w_blk + (g4 + 1u) * 4u * nwords), lane, pf0, pf1);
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

                    const ushort xb = ushort((g4 * 4u + t) * 2u);
                    #pragma unroll
                    for (uint b = 0u; b < B_TOK; ++b) {
                        bacc[b] = fma(w0, simd_broadcast(vxh[b], xb), bacc[b]);
                        bacc[b] = fma(w1, simd_broadcast(vxh[b], ushort(xb + 1u)), bacc[b]);
                    }
                }
                if (g4 < 3u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                const float bsum = (float(bacc[b].x) + float(bacc[b].y)) + (float(bacc[b].z) + float(bacc[b].w));
                out_acc[b] = fma(bsum, amax[b], out_acc[b]);
            }
            if (blk + 1u < blk1) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
};

template <uint CB_ID, uint RATE_X2, uint SK_TG, uint B_TOK>
struct UtqExactCanLoop<CB_ID, RATE_X2, SK_TG, B_TOK, false> {
    template <typename XPtrT, typename SuPtrT, typename WPtrT>
    static inline void run(
        XPtrT x, SuPtrT s_u, WPtrT words, const threadgroup half* s_lut,
        threadgroup uint* s_tw_sg, uint rt, uint pad_K, uint orig_K,
        uint m0, uint M, uint sg, uint lane, thread float (&out_acc)[B_TOK]) {
        constexpr uint SHIFT       = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
        constexpr uint nwords      = 4u * RATE_X2;
        constexpr uint nvec4       = 4u * RATE_X2;
        constexpr uint k_even      = RATE_X2 >> 1;
        constexpr uint k_odd       = (RATE_X2 + 1u) >> 1;
        constexpr bool TWO_WORD = (
            RATE_X2 == 2u || RATE_X2 == 3u || RATE_X2 == 4u || RATE_X2 == 5u || RATE_X2 == 6u || RATE_X2 == 8u);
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

        const ulong rt_stride   = ulong(n_cb) * nwords;
        const bool aligned4     = ((orig_K & 3u) == 0u);
        threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(s_tw_sg);

        float4 acc4[B_TOK];
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) acc4[b] = float4(0.0f);

        for (uint blk = blk0; blk < blk1; ++blk) {
            float4 vx[B_TOK];
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                const uint mr = m0 + b;
                vx[b] = (mr < M)
                    ? utq_exact_load_x4(x + ulong(mr) * orig_K, blk * 128u + lane * 4u, orig_K, aligned4)
                    : float4(0.0f);
                utq_apply_su4(vx[b], s_u, blk, lane);
                utq_fwht128(vx[b], lane);
            }

            WPtrT w_blk = words + ulong(rt) * rt_stride + ulong(blk * 16u) * nwords;
            uint4 pf0 = uint4(0u), pf1 = uint4(0u);
            UtqBurst4<nvec4>::load(utq_as_u4(w_blk), lane, pf0, pf1);

            #pragma unroll
            for (uint g4 = 0u; g4 < 4u; ++g4) {
                UtqBurst4<nvec4>::store(dst4, lane, pf0, pf1);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (g4 < 3u) {
                    UtqBurst4<nvec4>::load(utq_as_u4(w_blk + (g4 + 1u) * 4u * nwords), lane, pf0, pf1);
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

                    const ushort xb = ushort((g4 * 4u + t) * 2u);
                    #pragma unroll
                    for (uint b = 0u; b < B_TOK; ++b) {
                        acc4[b] = fma(w0, simd_broadcast(vx[b], xb), acc4[b]);
                        acc4[b] = fma(w1, simd_broadcast(vx[b], ushort(xb + 1u)), acc4[b]);
                    }
                }
                if (g4 < 3u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (blk + 1u < blk1) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            out_acc[b] = (acc4[b].x + acc4[b].y) + (acc4[b].z + acc4[b].w);
        }
    }
};
// === UTQ_MLX_SHADER_END: _UTQ_MLX_EXACT_CAN_EXT ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_EXACT_1_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords   = 4u * uint(RATE_X2);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt0   = params[0];
    const uint orig_N0 = params[1];
    const uint pad_K   = params[2];
    const uint orig_K  = params[3];
    const uint M       = params[4];

    const uint rt = threadgroup_position_in_grid.x;
    const uint m0 = threadgroup_position_in_grid.y * uint(B_TOK);
    if (rt >= n_rt0 || m0 >= M) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(B_TOK) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[B_TOK];
    UtqExactCanLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
        x, s_u, w0, s_lut, s_tw + sg * 4u * nwords, rt, pad_K, orig_K, m0, M, sg, lane, acc);
    utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr0, y0, rt, orig_N0, m0, M, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_EXACT_1_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_EXACT_2_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords   = 4u * uint(RATE_X2);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt0   = params[0];
    const uint orig_N0 = params[1];
    const uint n_rt1   = params[2];
    const uint orig_N1 = params[3];
    const uint ntg0    = params[4];
    const uint pad_K   = params[5];
    const uint orig_K  = params[6];
    const uint M       = params[7];

    const uint tgx    = threadgroup_position_in_grid.x;
    const uint m0     = threadgroup_position_in_grid.y * uint(B_TOK);
    const bool is0    = (tgx < ntg0);
    const uint rt     = is0 ? tgx : (tgx - ntg0);
    const uint n_rt   = is0 ? n_rt0 : n_rt1;
    const uint orig_N = is0 ? orig_N0 : orig_N1;
    if (rt >= n_rt || m0 >= M) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(B_TOK) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[B_TOK];
    if (is0) {
        UtqExactCanLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
            x, s_u, w0, s_lut, s_tw + sg * 4u * nwords, rt, pad_K, orig_K, m0, M, sg, lane, acc);
        utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr0, y0, rt, orig_N, m0, M, sg, lane);
    } else {
        UtqExactCanLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
            x, s_u, w1, s_lut, s_tw + sg * 4u * nwords, rt, pad_K, orig_K, m0, M, sg, lane, acc);
        utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr1, y1, rt, orig_N, m0, M, sg, lane);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_EXACT_2_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_EXACT_3_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords   = 4u * uint(RATE_X2);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt0   = params[0];
    const uint orig_N0 = params[1];
    const uint n_rt1   = params[2];
    const uint orig_N1 = params[3];
    const uint n_rt2   = params[4];
    const uint orig_N2 = params[5];
    const uint ntg0    = params[6];
    const uint ntg01   = params[7];
    const uint pad_K   = params[8];
    const uint orig_K  = params[9];
    const uint M       = params[10];

    const uint tgx    = threadgroup_position_in_grid.x;
    const uint m0     = threadgroup_position_in_grid.y * uint(B_TOK);
    const bool is0    = (tgx < ntg0);
    const bool is1    = (!is0 && tgx < ntg01);
    const uint rt     = is0 ? tgx : (is1 ? (tgx - ntg0) : (tgx - ntg01));
    const uint n_rt   = is0 ? n_rt0 : (is1 ? n_rt1 : n_rt2);
    const uint orig_N = is0 ? orig_N0 : (is1 ? orig_N1 : orig_N2);
    if (rt >= n_rt || m0 >= M) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(B_TOK) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[B_TOK];
    if (is0) {
        UtqExactCanLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
            x, s_u, w0, s_lut, s_tw + sg * 4u * nwords, rt, pad_K, orig_K, m0, M, sg, lane, acc);
        utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr0, y0, rt, orig_N, m0, M, sg, lane);
    } else if (is1) {
        UtqExactCanLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
            x, s_u, w1, s_lut, s_tw + sg * 4u * nwords, rt, pad_K, orig_K, m0, M, sg, lane, acc);
        utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr1, y1, rt, orig_N, m0, M, sg, lane);
    } else {
        UtqExactCanLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
            x, s_u, w2, s_lut, s_tw + sg * 4u * nwords, rt, pad_K, orig_K, m0, M, sg, lane, acc);
        utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr2, y2, rt, orig_N, m0, M, sg, lane);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_EXACT_3_SRC ===
