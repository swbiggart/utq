// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ lane-major v1->lm runtime transcode, fused C=1 decode (1/2/3-way) & batched decode.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_TRANSCODE_LM_SRC ===
    constexpr uint R      = uint(RATE_X2);
    constexpr uint nwords = 4u * R;
    constexpr uint B      = 4u * R;
    constexpr ulong BMASK = ~0ul >> (64u - B);

    const uint n_groups_tot = params[0];
    const uint grp_idx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    if (grp_idx >= n_groups_tot) return;

    const uint lane = thread_index_in_simdgroup;
    const ulong grp_off = ulong(grp_idx) * ulong(32u * R);
    const device uint* src_g = words_v1 + grp_off;
    device uint*       dst_g = words_lm + grp_off;

    const uint bit0 = lane * B;
    const uint w0   = bit0 >> 5;
    const uint sh   = bit0 & 31u;

    ulong own[8];
    for (uint t = 0u; t < 8u; ++t) {
        const device uint* tw = src_g + t * nwords;
        const uint v0 = tw[w0];
        const uint v1 = (w0 + 1u < nwords) ? tw[w0 + 1u] : 0u;
        const uint v2 = (w0 + 2u < nwords) ? tw[w0 + 2u] : 0u;
        ulong bits = (ulong(v0) | (ulong(v1) << 32u)) >> sh;
        if (sh > 0u && sh + B > 64u) {
            bits |= ulong(v2) << (64u - sh);
        }
        own[t] = bits & BMASK;
    }

    uint out_w[R];
    UtqLmPackGroup<R>::run(own, out_w);

    for (uint plane = 0u; plane < R; ++plane) {
        dst_g[plane * 32u + lane] = out_w[plane];
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_TRANSCODE_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_C1_1_LM_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt0   = params[0];
    const uint orig_N0 = params[1];
    const uint pad_K   = params[2];
    const uint orig_K  = params[3];

    const uint tgx     = threadgroup_position_in_grid.x;
    const uint rt_base = tgx * uint(NR);
    if (rt_base >= n_rt0) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(NR) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[NR];
    UtqC1LmLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
        x, s_u, w0, s_lut, rt_base, n_rt0, pad_K, orig_K, sg, lane, acc);
    utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr0, y0, rt_base, orig_N0, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_C1_1_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_C1_2_LM_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt0   = params[0];
    const uint orig_N0 = params[1];
    const uint n_rt1   = params[2];
    const uint orig_N1 = params[3];
    const uint ntg0    = params[4];
    const uint pad_K   = params[5];
    const uint orig_K  = params[6];

    const uint tgx     = threadgroup_position_in_grid.x;
    const bool is0     = (tgx < ntg0);
    const uint rt_base = (is0 ? tgx : (tgx - ntg0)) * uint(NR);
    const uint n_rt    = is0 ? n_rt0 : n_rt1;
    const uint orig_N  = is0 ? orig_N0 : orig_N1;
    if (rt_base >= n_rt) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(NR) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint*  w_ptr  = is0 ? w0  : w1;
    const device float* sr_ptr = is0 ? sr0 : sr1;
    device OutT*        y_ptr  = is0 ? y0  : y1;

    float acc[NR];
    UtqC1LmLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
        x, s_u, w_ptr, s_lut, rt_base, n_rt, pad_K, orig_K, sg, lane, acc);
    utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr_ptr, y_ptr, rt_base, orig_N, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_C1_2_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_C1_3_LM_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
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

    const uint tgx     = threadgroup_position_in_grid.x;
    const bool is0     = (tgx < ntg0);
    const bool is1     = (!is0 && tgx < ntg01);
    const uint rt_base = (is0 ? tgx : (is1 ? (tgx - ntg0) : (tgx - ntg01))) * uint(NR);
    const uint n_rt    = is0 ? n_rt0 : (is1 ? n_rt1 : n_rt2);
    const uint orig_N  = is0 ? orig_N0 : (is1 ? orig_N1 : orig_N2);
    if (rt_base >= n_rt) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(NR) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint*  w_ptr  = is0 ? w0  : (is1 ? w1  : w2);
    const device float* sr_ptr = is0 ? sr0 : (is1 ? sr1 : sr2);
    device OutT*        y_ptr  = is0 ? y0  : (is1 ? y1  : y2);

    float acc[NR];
    UtqC1LmLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(NR), USE_HALF>::run(
        x, s_u, w_ptr, s_lut, rt_base, n_rt, pad_K, orig_K, sg, lane, acc);
    utq_c1_epilogue<uint(SK_TG), uint(NR), OutT>(acc, s_red, sr_ptr, y_ptr, rt_base, orig_N, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_C1_3_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_BATCH_LM_SRC ===
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint NTHREADS   = uint(SK_TG) * 32u;
    constexpr uint R          = uint(RATE_X2);
    constexpr uint grp_stride = 32u * R;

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

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(B_TOK) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // n_grp = K/64 is always even and >= 2 because K % 128 == 0
    const uint n_grp    = K >> 6;
    const uint sk_per   = (n_grp + grid_sk - 1u) / grid_sk;
    const uint sk_g0    = sk * sk_per;
    const uint sk_g1    = min(sk_g0 + sk_per, n_grp);
    const uint sk_cnt   = (sk_g1 > sk_g0) ? (sk_g1 - sk_g0) : 0u;
    const uint sg_per   = (sk_cnt + uint(SK_TG) - 1u) / uint(SK_TG);
    const uint grp0     = sk_g0 + sg * sg_per;
    const uint grp1     = min(grp0 + sg_per, sk_g1);
    const uint b_actual = min(uint(B_TOK), M - m0);

    float4 acc4[B_TOK];
    #pragma unroll
    for (uint b = 0u; b < uint(B_TOK); ++b) acc4[b] = float4(0.0f);

    if (grp0 < grp1) {
        constexpr uint SHIFT = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
        const device uint* w_base = words + ulong(rt) * ulong(n_grp) * ulong(grp_stride);
        for (uint grp = grp0; grp < grp1; ++grp) {
            const device uint* gp = w_base + ulong(grp) * ulong(grp_stride);
            for (uint t = 0u; t < 8u; ++t) {
                uint lo32; ulong hi32;
                UtqLmTileLoHiDev<R>::run(gp, t, lane, lo32, hi32);
                uint st[8];
                utq_lm_lohi_to_s8<R>(lo32, hi32, st);
                const float4 w0 = float4(
                    float(s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT]));
                const float4 w1 = float4(
                    float(s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT]),
                    float(s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT]));
                const uint k0 = ((grp << 3) + t) << 3;
                for (uint b = 0u; b < uint(B_TOK); ++b) {
                    if (b < b_actual) {
                        const ulong xoff = ulong(m0 + b) * K + k0;
                        acc4[b] = fma(w0, utq_load_f4(x_rot, xoff), acc4[b]);
                        acc4[b] = fma(w1, utq_load_f4(x_rot, xoff + 4u), acc4[b]);
                    }
                }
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_BATCH_LM_SRC ===
