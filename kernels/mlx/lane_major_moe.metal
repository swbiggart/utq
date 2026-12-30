// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ lane-major MoE SwitchGLU decode (fused gate+up+act, proj) & grouped prefill.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_DEC_GU_ACT_LM_SRC ===
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint NTHREADS   = uint(SK_TG) * 32u;
    constexpr uint R          = uint(RATE_X2);
    constexpr uint grp_stride = 32u * R;
    constexpr bool USE_HALF   = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt     = params[0];
    const uint orig_N   = params[1];
    const uint pad_N    = params[2];
    const uint pad_K    = params[3];
    const uint orig_K   = params[4];
    const uint top_k    = params[5];
    const uint n_slots  = params[6];
    const uint su_per_e = params[7];
    const uint E        = params[8];
    const uint act_mode = params[9];
    const float limit   = as_type<float>(params[10]);
    const float lbeta   = as_type<float>(params[11]);

    const uint rt   = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    if (rt >= n_rt || slot >= n_slots) return;

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row  = rt * 32u + lane;

    const uint e = expert_ids[slot];
    if (e >= E) {
        if (sg == 0u && row < orig_N) {
            out[ulong(slot) * orig_N + row] = OutT(NAN);
        }
        return;
    }

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * 2u * 32u) : 1u];

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tok     = slot / top_k;
    const uint n_grp   = pad_K >> 6;
    const ulong rt_off = (ulong(e) * n_rt + rt) * ulong(n_grp) * ulong(grp_stride);
    const auto su_ptr  = s_u + (su_per_e ? (ulong(e) * (pad_K >> 5)) : 0ul);

    float acc_g = 0.0f, acc_u = 0.0f;
    UtqMoeGuLmLoop<uint(CB_ID), R, uint(SK_TG), USE_HALF>::run(
        x + ulong(tok) * orig_K, su_ptr, wg + rt_off, wu + rt_off, s_lut,
        pad_K, orig_K, sg, lane, acc_g, acc_u);

    if (SK_TG == 1) {
        if (row < orig_N) {
            const ulong sr_off = ulong(e) * pad_N + row;
            float gv = acc_g * srg[sr_off];
            float uv = acc_u * sru[sr_off];
            if (HAS_BIAS != 0) {
                const ulong b_off = ulong(e) * orig_N + row;
                gv += bg[b_off];
                uv += bu[b_off];
            }
            out[ulong(slot) * orig_N + row] = OutT(utq_apply_act(gv, uv, act_mode, limit, lbeta));
        }
    } else {
        s_red[(sg * 2u + 0u) * 32u + lane] = acc_g;
        s_red[(sg * 2u + 1u) * 32u + lane] = acc_u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && row < orig_N) {
            float sg_sum = 0.0f, su_sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < uint(SK_TG); ++s) {
                sg_sum += s_red[(s * 2u + 0u) * 32u + lane];
                su_sum += s_red[(s * 2u + 1u) * 32u + lane];
            }
            const ulong sr_off = ulong(e) * pad_N + row;
            float gv = sg_sum * srg[sr_off];
            float uv = su_sum * sru[sr_off];
            if (HAS_BIAS != 0) {
                const ulong b_off = ulong(e) * orig_N + row;
                gv += bg[b_off];
                uv += bu[b_off];
            }
            out[ulong(slot) * orig_N + row] = OutT(utq_apply_act(gv, uv, act_mode, limit, lbeta));
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_DEC_GU_ACT_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_DEC_PROJ_LM_SRC ===
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint NTHREADS   = uint(SK_TG) * 32u;
    constexpr uint R          = uint(RATE_X2);
    constexpr uint grp_stride = 32u * R;
    constexpr bool USE_HALF   = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint n_rt     = params[0];
    const uint orig_N   = params[1];
    const uint pad_N    = params[2];
    const uint pad_K    = params[3];
    const uint orig_K   = params[4];
    const uint top_k    = params[5];
    const uint n_slots  = params[6];
    const uint su_per_e = params[7];
    const uint E        = params[8];

    const uint rt   = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    if (rt >= n_rt || slot >= n_slots) return;

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row  = rt * 32u + lane;

    const uint e = expert_ids[slot];
    if (e >= E) {
        if (sg == 0u && row < orig_N) {
            out[ulong(slot) * orig_N + row] = OutT(NAN);
        }
        return;
    }

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * 32u) : 1u];

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint x_row_idx = (X_PER_SLOT != 0) ? slot : (slot / top_k);
    const uint n_grp     = pad_K >> 6;
    const ulong e_off    = ulong(e) * ulong(n_rt) * ulong(n_grp) * ulong(grp_stride);
    const auto su_ptr    = s_u + (su_per_e ? (ulong(e) * (pad_K >> 5)) : 0ul);

    float acc[1];
    UtqC1LmLoop<uint(CB_ID), R, uint(SK_TG), 1u, USE_HALF>::run(
        x + ulong(x_row_idx) * orig_K, su_ptr, w + e_off, s_lut,
        rt, n_rt, pad_K, orig_K, sg, lane, acc);

    if (SK_TG == 1) {
        if (row < orig_N) {
            float val = acc[0] * sr[ulong(e) * pad_N + row];
            if (HAS_BIAS != 0) {
                val += bias[ulong(e) * orig_N + row];
            }
            out[ulong(slot) * orig_N + row] = OutT(val);
        }
    } else {
        s_red[sg * 32u + lane] = acc[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && row < orig_N) {
            float sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < uint(SK_TG); ++s) {
                sum += s_red[s * 32u + lane];
            }
            float val = sum * sr[ulong(e) * pad_N + row];
            if (HAS_BIAS != 0) {
                val += bias[ulong(e) * orig_N + row];
            }
            out[ulong(slot) * orig_N + row] = OutT(val);
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_DEC_PROJ_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_PRE_GU_ACT_LM_SRC ===
    constexpr uint SHIFT      = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint R          = uint(RATE_X2);
    constexpr uint k_odd      = (R + 1u) >> 1;
    constexpr uint grp_stride = 32u * R;
    constexpr uint LD         = 36u;
    constexpr uint LDC        = 36u;

    const uint n_rt      = params[0];
    const uint orig_N    = params[1];
    const uint pad_N     = params[2];
    const uint pad_K     = params[3];
    const uint max_tiles = params[4];
    const uint E         = params[5];
    const uint act_mode  = params[6];
    const float limit    = as_type<float>(params[7]);
    const float lbeta    = as_type<float>(params[8]);

    const uint rt    = threadgroup_position_in_grid.x;
    const uint t_idx = threadgroup_position_in_grid.y;
    if (rt >= n_rt || t_idx >= max_tiles) return;
    const uint m_cnt = tiles[t_idx * 4u + 2u];
    if (m_cnt == 0u) return;

    const uint e       = tiles[t_idx * 4u + 0u];
    const uint m_start = tiles[t_idx * 4u + 1u];
    const uint tid     = thread_index_in_threadgroup;
    const uint sg      = simdgroup_index_in_threadgroup;
    const uint lane    = thread_index_in_simdgroup;
    const uint n_col   = rt * 32u + lane;

    if (e >= E) {
        if (n_col < orig_N) {
            for (uint r = sg; r < m_cnt; r += 4u) {
                out[ulong(m_start + r) * orig_N + n_col] = OutT(NAN);
            }
        }
        return;
    }

    threadgroup UtqMoePreSm<LUT_SZ, 16u, LD, LD, LDC, 2u> sm;

    utq_load_lut_tg<LUT_SZ, 128u>(lut_f16, sm.s_lut, tid);
    if (tid < 16u) {
        sm.s_src_r[tid] = (tid < m_cnt) ? ((USE_TOK_ORDER != 0) ? tok_order[m_start + tid] : (m_start + tid)) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_grp     = pad_K >> 6;
    const uint n_g4      = pad_K >> 5;
    const ulong w_rt_off = (ulong(e) * n_rt + rt) * ulong(n_grp) * ulong(grp_stride);

    simdgroup_float8x8 ag00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint m_sub = (sg >> 1) * 8u;
    const uint n_sub = (sg & 1u) * 16u;
    const uint xr    = tid >> 3;
    const uint xc    = (tid & 7u) * 4u;
    const uint src_r = sm.s_src_r[xr];

    half4 x_pf = (xr < m_cnt)
        ? *reinterpret_cast<const device half4*>(x_rot_f16 + ulong(src_r) * pad_K + xc)
        : half4(0.0h);

    for (uint g4 = 0u; g4 < n_g4; ++g4) {
        const uint grp = g4 >> 1;
        const uint t   = ((g4 & 1u) << 2) + sg;
        {
            uint lo32; ulong hi32;
            UtqLmTileLoHiDev<R>::run(wg + w_rt_off + ulong(grp) * ulong(grp_stride), t, lane, lo32, hi32);
            threadgroup half* dw = sm.u.k.s_W + lane * LD + sg * 8u;
            *reinterpret_cast<threadgroup half4*>(dw) = half4(
                sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
            *reinterpret_cast<threadgroup half4*>(dw + 4u) = half4(
                sm.s_lut[(utq_ext16<2u * R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<2u * R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        }
        *reinterpret_cast<threadgroup half4*>(sm.u.k.s_X + xr * LD + xc) = x_pf;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0u; k < 32u; k += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, sm.u.k.s_X + m_sub * LD + k, LD);
            simdgroup_load(b0, sm.u.k.s_W + (n_sub + 0u) * LD + k, LD, ulong2(0), true);
            simdgroup_load(b1, sm.u.k.s_W + (n_sub + 8u) * LD + k, LD, ulong2(0), true);
            simdgroup_multiply_accumulate(ag00, a0, b0, ag00);
            simdgroup_multiply_accumulate(ag01, a0, b1, ag01);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint lo32; ulong hi32;
            UtqLmTileLoHiDev<R>::run(wu + w_rt_off + ulong(grp) * ulong(grp_stride), t, lane, lo32, hi32);
            threadgroup half* dw = sm.u.k.s_W + lane * LD + sg * 8u;
            *reinterpret_cast<threadgroup half4*>(dw) = half4(
                sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
            *reinterpret_cast<threadgroup half4*>(dw + 4u) = half4(
                sm.s_lut[(utq_ext16<2u * R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<2u * R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g4 + 1u < n_g4) {
            x_pf = (xr < m_cnt)
                ? *reinterpret_cast<const device half4*>(x_rot_f16 + ulong(src_r) * pad_K + (g4 + 1u) * 32u + xc)
                : half4(0.0h);
        }
        #pragma unroll
        for (uint k = 0u; k < 32u; k += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, sm.u.k.s_X + m_sub * LD + k, LD);
            simdgroup_load(b0, sm.u.k.s_W + (n_sub + 0u) * LD + k, LD, ulong2(0), true);
            simdgroup_load(b1, sm.u.k.s_W + (n_sub + 8u) * LD + k, LD, ulong2(0), true);
            simdgroup_multiply_accumulate(au00, a0, b0, au00);
            simdgroup_multiply_accumulate(au01, a0, b1, au01);
        }
        if (g4 + 1u < n_g4) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* s_cg = sm.u.s_C;
    threadgroup float* s_cu = sm.u.s_C + 16u * LDC;
    simdgroup_store(ag00, s_cg + m_sub * LDC + n_sub + 0u, LDC);
    simdgroup_store(ag01, s_cg + m_sub * LDC + n_sub + 8u, LDC);
    simdgroup_store(au00, s_cu + m_sub * LDC + n_sub + 0u, LDC);
    simdgroup_store(au01, s_cu + m_sub * LDC + n_sub + 8u, LDC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_col < orig_N) {
        const ulong sr_off = ulong(e) * pad_N + n_col;
        const float sc_g   = srg[sr_off];
        const float sc_u   = sru[sr_off];
        const float bv_g   = (HAS_BIAS != 0) ? bg[ulong(e) * orig_N + n_col] : 0.0f;
        const float bv_u   = (HAS_BIAS != 0) ? bu[ulong(e) * orig_N + n_col] : 0.0f;
        for (uint r = sg; r < m_cnt; r += 4u) {
            const float xsc = x_scale[sm.s_src_r[r]];
            const float gv  = fma(s_cg[r * LDC + lane] * xsc, sc_g, bv_g);
            const float uv  = fma(s_cu[r * LDC + lane] * xsc, sc_u, bv_u);
            out[ulong(m_start + r) * orig_N + n_col] = OutT(utq_apply_act(gv, uv, act_mode, limit, lbeta));
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_PRE_GU_ACT_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_PRE_PROJ_LM_SRC ===
    constexpr uint SHIFT      = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint R          = uint(RATE_X2);
    constexpr uint k_odd      = (R + 1u) >> 1;
    constexpr uint grp_stride = 32u * R;
    constexpr uint LD         = 36u;
    constexpr uint LDC        = 36u;

    const uint n_rt      = params[0];
    const uint orig_N    = params[1];
    const uint pad_N     = params[2];
    const uint pad_K     = params[3];
    const uint max_tiles = params[4];
    const uint E         = params[5];

    const uint rt    = threadgroup_position_in_grid.x;
    const uint t_idx = threadgroup_position_in_grid.y;
    if (rt >= n_rt || t_idx >= max_tiles) return;
    const uint m_cnt = tiles[t_idx * 4u + 2u];
    if (m_cnt == 0u) return;

    const uint e       = tiles[t_idx * 4u + 0u];
    const uint m_start = tiles[t_idx * 4u + 1u];
    const uint tid     = thread_index_in_threadgroup;
    const uint sg      = simdgroup_index_in_threadgroup;
    const uint lane    = thread_index_in_simdgroup;
    const uint n_col   = rt * 32u + lane;

    if (e >= E) {
        if (n_col < orig_N) {
            for (uint r = sg; r < m_cnt; r += 4u) {
                y[ulong(m_start + r) * orig_N + n_col] = OutT(NAN);
            }
        }
        return;
    }

    threadgroup UtqMoePreSm<LUT_SZ, 16u, LD, LD, LDC, 1u> sm;

    utq_load_lut_tg<LUT_SZ, 128u>(lut_f16, sm.s_lut, tid);
    if (tid < 16u) {
        sm.s_src_r[tid] = (tid < m_cnt) ? ((USE_TOK_ORDER != 0) ? tok_order[m_start + tid] : (m_start + tid)) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_grp     = pad_K >> 6;
    const uint n_g4      = pad_K >> 5;
    const ulong w_rt_off = (ulong(e) * n_rt + rt) * ulong(n_grp) * ulong(grp_stride);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint m_sub = (sg >> 1) * 8u;
    const uint n_sub = (sg & 1u) * 16u;
    const uint xr    = tid >> 3;
    const uint xc    = (tid & 7u) * 4u;
    const uint src_r = sm.s_src_r[xr];

    half4 x_pf = (xr < m_cnt)
        ? *reinterpret_cast<const device half4*>(x_rot_f16 + ulong(src_r) * pad_K + xc)
        : half4(0.0h);

    for (uint g4 = 0u; g4 < n_g4; ++g4) {
        const uint grp = g4 >> 1;
        const uint t   = ((g4 & 1u) << 2) + sg;
        uint lo32; ulong hi32;
        UtqLmTileLoHiDev<R>::run(words + w_rt_off + ulong(grp) * ulong(grp_stride), t, lane, lo32, hi32);
        threadgroup half* dw = sm.u.k.s_W + lane * LD + sg * 8u;
        *reinterpret_cast<threadgroup half4*>(dw) = half4(
            sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        *reinterpret_cast<threadgroup half4*>(dw + 4u) = half4(
            sm.s_lut[(utq_ext16<2u * R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<2u * R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<3u * R>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<3u * R + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        *reinterpret_cast<threadgroup half4*>(sm.u.k.s_X + xr * LD + xc) = x_pf;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g4 + 1u < n_g4) {
            x_pf = (xr < m_cnt)
                ? *reinterpret_cast<const device half4*>(x_rot_f16 + ulong(src_r) * pad_K + (g4 + 1u) * 32u + xc)
                : half4(0.0h);
        }

        #pragma unroll
        for (uint k = 0u; k < 32u; k += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, sm.u.k.s_X + m_sub * LD + k, LD);
            simdgroup_load(b0, sm.u.k.s_W + (n_sub + 0u) * LD + k, LD, ulong2(0), true);
            simdgroup_load(b1, sm.u.k.s_W + (n_sub + 8u) * LD + k, LD, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        }
        if (g4 + 1u < n_g4) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc00, sm.u.s_C + m_sub * LDC + n_sub + 0u, LDC);
    simdgroup_store(acc01, sm.u.s_C + m_sub * LDC + n_sub + 8u, LDC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_col < orig_N) {
        const float sr = s_row[ulong(e) * pad_N + n_col];
        const float bv = (HAS_BIAS != 0) ? bias[ulong(e) * orig_N + n_col] : 0.0f;
        for (uint r = sg; r < m_cnt; r += 4u) {
            const float xsc = x_scale[sm.s_src_r[r]];
            y[ulong(m_start + r) * orig_N + n_col] = OutT(fma(sm.u.s_C[r * LDC + lane] * xsc, sr, bv));
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_PRE_PROJ_LM_SRC ===
