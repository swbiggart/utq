// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ grouped MoE prefill activation prep and pipelined on-chip simdgroup MMA kernels.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_PREP_NORM_SRC ===
    const uint pad_K    = params[0];
    const uint orig_K   = params[1];
    const uint n_rows   = params[2];
    const uint su_per_e = params[3];
    const uint E        = params[4];

    const uint row = threadgroup_position_in_grid.y;
    if (row >= n_rows) return;

    const uint tid      = thread_index_in_threadgroup;
    const uint sg       = simdgroup_index_in_threadgroup;
    const uint lane     = thread_index_in_simdgroup;
    const uint n_blk128 = pad_K >> 7;
    const ulong out_row = ulong(row) * pad_K;

    uint e = 0u;
    if (su_per_e != 0u) {
        e = sorted_idx[row];
        if (e >= E) {
            for (uint blk = sg; blk < n_blk128; blk += 4u) {
                const uint k_base = blk * 128u + lane * 4u;
                *reinterpret_cast<device half4*>(x_rot_f16 + out_row + k_base) = half4(0.0h);
            }
            if (tid == 0u) x_scale[row] = NAN;
            return;
        }
    }

    const uint src_row  = (USE_TOK_MAP != 0) ? tok_order[row] : row;
    const ulong x_base  = ulong(src_row) * orig_K;
    const auto su_ptr   = s_u + (su_per_e ? (ulong(e) * (pad_K >> 5)) : 0ul);
    const bool aligned4 = ((orig_K & 3u) == 0u);

    threadgroup float s_amax[4];
    threadgroup uint  s_bad[4];

    float local_amax = 0.0f;
    bool  local_bad  = false;
    for (uint blk = sg; blk < n_blk128; blk += 4u) {
        const uint k_base = blk * 128u + lane * 4u;
        float4 vx;
        if (k_base + 4u <= orig_K) {
            if (aligned4) {
                vx = utq_load4(x + x_base + k_base);
            } else {
                vx = float4(
                    float(x[x_base + k_base]),
                    float(x[x_base + k_base + 1u]),
                    float(x[x_base + k_base + 2u]),
                    float(x[x_base + k_base + 3u]));
            }
        } else {
            vx = float4(
                (k_base + 0u < orig_K) ? float(x[x_base + k_base + 0u]) : 0.0f,
                (k_base + 1u < orig_K) ? float(x[x_base + k_base + 1u]) : 0.0f,
                (k_base + 2u < orig_K) ? float(x[x_base + k_base + 2u]) : 0.0f,
                (k_base + 3u < orig_K) ? float(x[x_base + k_base + 3u]) : 0.0f);
        }
        utq_apply_su4(vx, su_ptr, blk, lane);
        utq_fwht128(vx, lane);
        if (!isfinite(vx.x) || !isfinite(vx.y) || !isfinite(vx.z) || !isfinite(vx.w)) {
            local_bad = true;
        } else {
            const float4 av = abs(vx);
            local_amax = max(local_amax, max(max(av.x, av.y), max(av.z, av.w)));
        }
    }
    const float sg_max = simd_max(local_amax);
    const bool  sg_bad = simd_any(local_bad);
    if (lane == 0u) {
        s_amax[sg] = sg_max;
        s_bad[sg]  = sg_bad ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float row_amax = max(max(s_amax[0], s_amax[1]), max(s_amax[2], s_amax[3]));
    const bool  row_bad  = (s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3]) != 0u;
    const float inv      = (!row_bad && row_amax > 1e-37f) ? (1.0f / row_amax) : 0.0f;

    if (tid == 0u) {
        x_scale[row] = row_bad ? NAN : row_amax;
    }

    for (uint blk = sg; blk < n_blk128; blk += 4u) {
        const uint k_base = blk * 128u + lane * 4u;
        float4 vx;
        if (k_base + 4u <= orig_K) {
            if (aligned4) {
                vx = utq_load4(x + x_base + k_base);
            } else {
                vx = float4(
                    float(x[x_base + k_base]),
                    float(x[x_base + k_base + 1u]),
                    float(x[x_base + k_base + 2u]),
                    float(x[x_base + k_base + 3u]));
            }
        } else {
            vx = float4(
                (k_base + 0u < orig_K) ? float(x[x_base + k_base + 0u]) : 0.0f,
                (k_base + 1u < orig_K) ? float(x[x_base + k_base + 1u]) : 0.0f,
                (k_base + 2u < orig_K) ? float(x[x_base + k_base + 2u]) : 0.0f,
                (k_base + 3u < orig_K) ? float(x[x_base + k_base + 3u]) : 0.0f);
        }
        utq_apply_su4(vx, su_ptr, blk, lane);
        utq_fwht128(vx, lane);
        *reinterpret_cast<device half4*>(x_rot_f16 + out_row + k_base) = half4(vx * inv);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_PREP_NORM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_PRE_GU_ACT_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ      = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);
    constexpr uint LD          = 36u;
    constexpr uint LDC         = 36u;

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

    const uint n_cb     = pad_K >> 3;
    const uint n_g4     = pad_K >> 5;
    const ulong w_rt_off = (ulong(e) * n_rt + rt) * ulong(n_cb) * nwords;

    const uint b0   = 16u + 4u * lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;

    simdgroup_float8x8 ag00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ag01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 au01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint m_sub = (sg >> 1) * 8u;
    const uint n_sub = (sg & 1u) * 16u;
    const uint xr    = tid >> 3;        // 0..15
    const uint xc    = (tid & 7u) * 4u; // 0, 4, .. 28
    const uint src_r = sm.s_src_r[xr];

    // Initial prefetch for g4=0
    UtqShflRing<nwords> rg, ru;
    rg.load(wg + w_rt_off + ulong(sg) * nwords, lane);
    ru.load(wu + w_rt_off + ulong(sg) * nwords, lane);
    half4 x_pf = (xr < m_cnt)
        ? *reinterpret_cast<const device half4*>(x_rot_f16 + ulong(src_r) * pad_K + xc)
        : half4(0.0h);

    for (uint g4 = 0u; g4 < n_g4; ++g4) {
        // Unpack gate -> s_W and store X -> s_X
        {
            const uint t0 = rg.read(widx);
            const uint t1 = rg.read(widx + 1u);
            const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
            const uint high = UtqHi32Shfl<TWO_WORD, NONZERO_OFF>::build(rg, widx, t1, off, rsh);
            const ulong tail = RATE_X2 >= 14 ? (ulong(rg.read(widx + 2u)) | (ulong(rg.read(widx + 3u)) << 32)) : 0ul;
            const ulong hi32 = ulong(high) | ((tail >> off) << 32);
            threadgroup half* dw = sm.u.k.s_W + lane * LD + sg * 8u;
            *reinterpret_cast<threadgroup half4*>(dw) = half4(
                sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
            *reinterpret_cast<threadgroup half4*>(dw + 4u) = half4(
                sm.s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        }
        *reinterpret_cast<threadgroup half4*>(sm.u.k.s_X + xr * LD + xc) = x_pf;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g4 + 1u < n_g4) {
            rg.load(wg + w_rt_off + ulong((g4 + 1u) * 4u + sg) * nwords, lane);
        }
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

        // Unpack up -> s_W (reusing the SAME s_X!)
        {
            const uint t0 = ru.read(widx);
            const uint t1 = ru.read(widx + 1u);
            const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
            const uint high = UtqHi32Shfl<TWO_WORD, NONZERO_OFF>::build(ru, widx, t1, off, rsh);
            const ulong tail = RATE_X2 >= 14 ? (ulong(ru.read(widx + 2u)) | (ulong(ru.read(widx + 3u)) << 32)) : 0ul;
            const ulong hi32 = ulong(high) | ((tail >> off) << 32);
            threadgroup half* dw = sm.u.k.s_W + lane * LD + sg * 8u;
            *reinterpret_cast<threadgroup half4*>(dw) = half4(
                sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
            *reinterpret_cast<threadgroup half4*>(dw + 4u) = half4(
                sm.s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                sm.s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g4 + 1u < n_g4) {
            ru.load(wu + w_rt_off + ulong((g4 + 1u) * 4u + sg) * nwords, lane);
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_PRE_GU_ACT_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_PRE_PROJ_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ      = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);
    constexpr uint LD          = 36u;
    constexpr uint LDC         = 36u;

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

    const uint n_cb     = pad_K >> 3;
    const uint n_g4     = pad_K >> 5;
    const ulong w_rt_off = (ulong(e) * n_rt + rt) * ulong(n_cb) * nwords;

    const uint b0   = 16u + 4u * lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint m_sub = (sg >> 1) * 8u;
    const uint n_sub = (sg & 1u) * 16u;
    const uint xr    = tid >> 3;
    const uint xc    = (tid & 7u) * 4u;
    const uint src_r = sm.s_src_r[xr];

    UtqShflRing<nwords> ring;
    ring.load(words + w_rt_off + ulong(sg) * nwords, lane);
    half4 x_pf = (xr < m_cnt)
        ? *reinterpret_cast<const device half4*>(x_rot_f16 + ulong(src_r) * pad_K + xc)
        : half4(0.0h);

    for (uint g4 = 0u; g4 < n_g4; ++g4) {
        const uint t0 = ring.read(widx);
        const uint t1 = ring.read(widx + 1u);
        const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
        const uint high = UtqHi32Shfl<TWO_WORD, NONZERO_OFF>::build(ring, widx, t1, off, rsh);
        const ulong tail = RATE_X2 >= 14 ? (ulong(ring.read(widx + 2u)) | (ulong(ring.read(widx + 3u)) << 32)) : 0ul;
        const ulong hi32 = ulong(high) | ((tail >> off) << 32);
        threadgroup half* dw = sm.u.k.s_W + lane * LD + sg * 8u;
        *reinterpret_cast<threadgroup half4*>(dw) = half4(
            sm.s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        *reinterpret_cast<threadgroup half4*>(dw + 4u) = half4(
            sm.s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            sm.s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        *reinterpret_cast<threadgroup half4*>(sm.u.k.s_X + xr * LD + xc) = x_pf;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g4 + 1u < n_g4) {
            ring.load(words + w_rt_off + ulong((g4 + 1u) * 4u + sg) * nwords, lane);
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_PRE_PROJ_SRC ===
