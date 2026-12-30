// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ dense activation prep, fused C=1 decode (1/2/3-way), batched decode & Split-K reduce.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_PREP_SRC ===
    const uint pad_K  = params[0];
    const uint orig_K = params[1];
    const uint M      = params[2];

    const uint blk  = threadgroup_position_in_grid.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row  = threadgroup_position_in_grid.y * 4u + sg;
    if (row >= M || blk >= (pad_K >> 7)) return;

    const uint k_base = blk * 128u + lane * 4u;
    const ulong x_row = ulong(row) * orig_K;
    float4 v;
    if (k_base + 4u <= orig_K) {
        if ((orig_K & 3u) == 0u) {
            v = utq_load4(x + x_row + k_base);
        } else {
            v = float4(
                float(x[x_row + k_base]),
                float(x[x_row + k_base + 1u]),
                float(x[x_row + k_base + 2u]),
                float(x[x_row + k_base + 3u]));
        }
    } else {
        v = float4(
            (k_base + 0u < orig_K) ? float(x[x_row + k_base + 0u]) : 0.0f,
            (k_base + 1u < orig_K) ? float(x[x_row + k_base + 1u]) : 0.0f,
            (k_base + 2u < orig_K) ? float(x[x_row + k_base + 2u]) : 0.0f,
            (k_base + 3u < orig_K) ? float(x[x_row + k_base + 3u]) : 0.0f);
    }

    utq_apply_su4(v, s_u, blk, lane);
    utq_fwht128(v, lane);

    const ulong out_off = ulong(row) * pad_K + k_base;
    utq_store4(x_rot + out_off, v);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_PREP_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_C1_1_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords   = 4u * uint(RATE_X2);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt0   = params[0];
    const uint orig_N0 = params[1];
    const uint pad_K   = params[2];
    const uint orig_K  = params[3];

    const uint tgx     = threadgroup_position_in_grid.x;
    const uint rt_base = tgx * uint(NR);
    if (rt_base >= n_rt0) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup UtqC1XStage<USE_HALF, uint(SK_TG)> xstage;
    threadgroup float s_red[uint(SK_TG) * uint(NR) * 32u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[NR];
    UtqC1Loop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
        x, s_u, w0, s_lut, s_tw + sg * 4u * nwords, xstage,
        rt_base, n_rt0, pad_K, orig_K, sg, lane, acc);
    utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr0, y0, rt_base, orig_N0, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_C1_1_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_C1_2_SRC ===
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

    const uint tgx = threadgroup_position_in_grid.x;
    const bool is0 = (tgx < ntg0);
    const uint rt_base = (is0 ? tgx : (tgx - ntg0)) * uint(NR);
    const uint n_rt    = is0 ? n_rt0 : n_rt1;
    if (rt_base >= n_rt) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup UtqC1XStage<USE_HALF, uint(SK_TG)> xstage;
    threadgroup float s_red[uint(SK_TG) * uint(NR) * 32u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[NR];
    if (is0) {
        UtqC1Loop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
            x, s_u, w0, s_lut, s_tw + sg * 4u * nwords, xstage,
            rt_base, n_rt0, pad_K, orig_K, sg, lane, acc);
        utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr0, y0, rt_base, orig_N0, sg, lane);
    } else {
        UtqC1Loop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
            x, s_u, w1, s_lut, s_tw + sg * 4u * nwords, xstage,
            rt_base, n_rt1, pad_K, orig_K, sg, lane, acc);
        utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr1, y1, rt_base, orig_N1, sg, lane);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_C1_2_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_C1_3_SRC ===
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

    const uint tgx = threadgroup_position_in_grid.x;
    const bool is0 = (tgx < ntg0);
    const bool is1 = (!is0 && tgx < ntg01);
    const uint rt_base = (is0 ? tgx : (is1 ? (tgx - ntg0) : (tgx - ntg01))) * uint(NR);
    const uint n_rt    = is0 ? n_rt0 : (is1 ? n_rt1 : n_rt2);
    if (rt_base >= n_rt) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup UtqC1XStage<USE_HALF, uint(SK_TG)> xstage;
    threadgroup float s_red[uint(SK_TG) * uint(NR) * 32u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[NR];
    if (is0) {
        UtqC1Loop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
            x, s_u, w0, s_lut, s_tw + sg * 4u * nwords, xstage,
            rt_base, n_rt0, pad_K, orig_K, sg, lane, acc);
        utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr0, y0, rt_base, orig_N0, sg, lane);
    } else if (is1) {
        UtqC1Loop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
            x, s_u, w1, s_lut, s_tw + sg * 4u * nwords, xstage,
            rt_base, n_rt1, pad_K, orig_K, sg, lane, acc);
        utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr1, y1, rt_base, orig_N1, sg, lane);
    } else {
        UtqC1Loop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
            x, s_u, w2, s_lut, s_tw + sg * 4u * nwords, xstage,
            rt_base, n_rt2, pad_K, orig_K, sg, lane, acc);
        utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr2, y2, rt_base, orig_N2, sg, lane);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_C1_3_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_BATCH_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ      = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint nvec4       = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);
    constexpr uint NTHREADS    = uint(SK_TG) * 32u;

    const uint N       = params[0];
    const uint K       = params[1];
    const uint M       = params[2];
    const uint orig_N  = params[3];
    const uint grid_sk = params[4];

    const uint rt   = threadgroup_position_in_grid.x;
    const uint mb   = threadgroup_position_in_grid.y;
    const uint sk   = threadgroup_position_in_grid.z;
    const uint n_rt = N >> 5;
    const uint m0   = mb * uint(B_TOK);
    if (rt >= n_rt || m0 >= M || sk >= grid_sk) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup float s_red[uint(SK_TG) * uint(B_TOK) * 32u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // n_cb = K/8 is always a multiple of 16, so n_cb4 = K/32 >= 4
    const uint n_cb     = K >> 3;
    const uint n_cb4    = K >> 5;
    const uint sk_per   = (n_cb4 + grid_sk - 1u) / grid_sk;
    const uint sk_g4_0  = sk * sk_per;
    const uint sk_g4_1  = min(sk_g4_0 + sk_per, n_cb4);
    const uint sk_cnt   = (sk_g4_1 > sk_g4_0) ? (sk_g4_1 - sk_g4_0) : 0u;
    const uint sg_per   = (sk_cnt + uint(SK_TG) - 1u) / uint(SK_TG);
    const uint g4_0     = sk_g4_0 + sg * sg_per;
    const uint g4_1     = min(g4_0 + sg_per, sk_g4_1);
    const uint b_actual = min(uint(B_TOK), M - m0);

    const uint b0   = 16u + 4u * lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    float4 acc4[B_TOK];
    #pragma unroll
    for (uint b = 0u; b < uint(B_TOK); ++b) acc4[b] = float4(0.0f);

    if (g4_0 < g4_1) {
        const ulong w_base_off   = ulong(rt) * ulong(n_cb) * nwords;
        threadgroup uint*  s_tw_sg = s_tw + sg * 4u * nwords;
        threadgroup uint4* dst4    = reinterpret_cast<threadgroup uint4*>(s_tw_sg);

        for (uint g4 = g4_0; g4 < g4_1; ++g4) {
            UtqBurst4<nvec4>::copy(utq_as_u4(words + w_base_off + ulong(g4 * 4u) * nwords), dst4, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);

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
                    float(s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
                const float4 w1 = float4(
                    float(s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));

                const uint k0 = (g4 * 4u + t) << 3;
                #pragma unroll
                for (uint b = 0u; b < uint(B_TOK); ++b) {
                    if (b < b_actual) {
                        const ulong xoff = ulong(m0 + b) * K + k0;
                        const float4 x0  = utq_load_f4(x_rot, xoff);
                        const float4 x1  = utq_load_f4(x_rot, xoff + 4u);
                        acc4[b] = fma(w0, x0, acc4[b]);
                        acc4[b] = fma(w1, x1, acc4[b]);
                    }
                }
            }
            if (g4 + 1u < g4_1) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint row = rt * 32u + lane;
    if (SK_TG == 1) {
        if (row >= orig_N) return;
        if (grid_sk == 1u) {
            const float sc = s_row[row];
            #pragma unroll
            for (uint b = 0u; b < uint(B_TOK); ++b) {
                if (b < b_actual) {
                    const float sum = (acc4[b].x + acc4[b].y) + (acc4[b].z + acc4[b].w);
                    y[ulong(m0 + b) * orig_N + row] = OutT(sum * sc);
                }
            }
        } else {
            const ulong plane_stride = ulong(M) * orig_N;
            #pragma unroll
            for (uint b = 0u; b < uint(B_TOK); ++b) {
                if (b < b_actual) {
                    const float sum = (acc4[b].x + acc4[b].y) + (acc4[b].z + acc4[b].w);
                    y[ulong(sk) * plane_stride + ulong(m0 + b) * orig_N + row] = OutT(sum);
                }
            }
        }
    } else {
        #pragma unroll
        for (uint b = 0u; b < uint(B_TOK); ++b) {
            s_red[(sg * uint(B_TOK) + b) * 32u + lane] =
                (acc4[b].x + acc4[b].y) + (acc4[b].z + acc4[b].w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && row < orig_N) {
            if (grid_sk == 1u) {
                const float sc = s_row[row];
                #pragma unroll
                for (uint b = 0u; b < uint(B_TOK); ++b) {
                    if (b < b_actual) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (uint s = 0u; s < uint(SK_TG); ++s) {
                            sum += s_red[(s * uint(B_TOK) + b) * 32u + lane];
                        }
                        y[ulong(m0 + b) * orig_N + row] = OutT(sum * sc);
                    }
                }
            } else {
                const ulong plane_stride = ulong(M) * orig_N;
                #pragma unroll
                for (uint b = 0u; b < uint(B_TOK); ++b) {
                    if (b < b_actual) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (uint s = 0u; s < uint(SK_TG); ++s) {
                            sum += s_red[(s * uint(B_TOK) + b) * 32u + lane];
                        }
                        y[ulong(sk) * plane_stride + ulong(m0 + b) * orig_N + row] = OutT(sum);
                    }
                }
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_BATCH_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_RED_SRC ===
    const uint orig_N = params[0];
    const uint M      = params[1];
    const uint sk_tot = params[2];

    const uint row = thread_position_in_grid.x;
    const uint m   = thread_position_in_grid.y;
    if (row >= orig_N || m >= M) return;

    const ulong plane_stride = ulong(M) * orig_N;
    const ulong base_idx     = ulong(m) * orig_N + row;
    float sum = 0.0f;
    for (uint sk = 0u; sk < sk_tot; ++sk) {
        sum += partial[ulong(sk) * plane_stride + base_idx];
    }
    y[base_idx] = OutT(sum * s_row[row]);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_RED_SRC ===
