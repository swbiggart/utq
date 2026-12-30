// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ prefill tile dequantization, on-the-fly embedding lookup, and full dequantization.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEQUANT_Q_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ      = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint nvec4       = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);
    constexpr uint LD          = 36u;

    const uint rt0    = params[0];
    const uint rt_cnt = params[1];
    const uint pad_K  = params[2];
    const uint orig_N = params[3];

    const uint tid      = thread_index_in_threadgroup;
    const uint sg       = simdgroup_index_in_threadgroup;
    const uint lane     = thread_index_in_simdgroup;
    const uint local_rt = threadgroup_position_in_grid.x;
    const uint g4       = threadgroup_position_in_grid.y * 2u + sg;
    if (local_rt >= rt_cnt || g4 >= (pad_K >> 5)) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    alignas(16) threadgroup uint s_tw[2u * 4u * nwords];
    threadgroup OutT s_tile[2u * 32u * LD];

    utq_load_lut_tg<LUT_SZ, 64u>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rt   = rt0 + local_rt;
    const uint n_cb = pad_K >> 3;
    const ulong w_blk_off = (ulong(rt) * ulong(n_cb) + ulong(g4 * 4u)) * nwords;
    const float sc = (SCALE_SROW == 1) ? s_row[rt * 32u + lane] : 1.0f;

    threadgroup uint*  s_tw_sg   = s_tw + sg * 4u * nwords;
    threadgroup OutT*  s_tile_sg = s_tile + sg * 32u * LD;
    threadgroup uint4* dst4      = reinterpret_cast<threadgroup uint4*>(s_tw_sg);
    UtqBurst4<nvec4>::copy(utq_as_u4(words + w_blk_off), dst4, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0   = 16u + 4u * lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    #pragma unroll
    for (uint t = 0u; t < 4u; ++t) {
        const threadgroup uint* tw = s_tw_sg + t * nwords;
        const uint t0 = tw[i0];
        const uint t1 = v1 ? tw[i1] : 0u;
        const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
        const uint high = UtqHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
        const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);

        threadgroup OutT* d = s_tile_sg + lane * LD + t * 8u;
        if (SCALE_SROW == 1) {
            d[0] = OutT(float(s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
            d[1] = OutT(float(s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
            d[2] = OutT(float(s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
            d[3] = OutT(float(s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
            d[4] = OutT(float(s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
            d[5] = OutT(float(s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
            d[6] = OutT(float(s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
            d[7] = OutT(float(s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc);
        } else {
            d[0] = OutT(float(s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
            d[1] = OutT(float(s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
            d[2] = OutT(float(s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
            d[3] = OutT(float(s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
            d[4] = OutT(float(s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
            d[5] = OutT(float(s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
            d[6] = OutT(float(s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
            d[7] = OutT(float(s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes burst-store 4 rows x 8 OutT4 (32 cols) per step across 8 steps (100% coalesced)
    const uint row0    = rt0 * 32u;
    const uint tile_r0 = rt * 32u;
    const uint sub_r   = lane >> 3;
    const uint sub_c   = (lane & 7u) * 4u;
    const uint k_col   = g4 * 32u + sub_c;
    #pragma unroll
    for (uint rb = 0u; rb < 32u; rb += 4u) {
        const uint r = rb + sub_r;
        const uint global_row = tile_r0 + r;
        if (global_row < orig_N) {
            const threadgroup OutT* src = s_tile_sg + r * LD + sub_c;
            const ulong out_off = ulong(global_row - row0) * pad_K + k_col;
            utq_store4_raw(out + out_off, src[0], src[1], src[2], src[3]);
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEQUANT_Q_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_EMBED_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);

    const uint n_cb   = params[0];
    const uint orig_V = params[1];
    const uint orig_D = params[2];
    const uint T      = params[3];

    const uint blk   = threadgroup_position_in_grid.x;
    const uint tok_i = threadgroup_position_in_grid.y;
    const uint lane  = thread_index_in_simdgroup;
    if (tok_i >= T || blk >= (n_cb >> 4)) return;

    const uint k_base   = blk * 128u + lane * 4u;
    const ulong out_row = ulong(tok_i) * orig_D;

    const int raw_id = token_ids[tok_i];
    if (raw_id < 0 || uint(raw_id) >= orig_V) {
        if (k_base + 4u <= orig_D && (orig_D & 3u) == 0u) {
            utq_store4(out + out_row + k_base, float4(NAN));
        } else {
            if (k_base + 0u < orig_D) out[out_row + k_base + 0u] = OutT(NAN);
            if (k_base + 1u < orig_D) out[out_row + k_base + 1u] = OutT(NAN);
            if (k_base + 2u < orig_D) out[out_row + k_base + 2u] = OutT(NAN);
            if (k_base + 3u < orig_D) out[out_row + k_base + 3u] = OutT(NAN);
        }
        return;
    }

    const uint uid    = uint(raw_id);
    const uint rt     = uid >> 5;
    const uint r_lane = uid & 31u;
    const uint cb     = blk * 16u + (lane >> 1);
    const ulong tw_off = (ulong(rt) * ulong(n_cb) + ulong(cb)) * nwords;
    const auto tw_g = words + tw_off;

    const uint b0   = 16u + 4u * r_lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;

    const uint t0   = (widx == 0u) ? tw_g[nwords - 1u] : ((widx <= nwords) ? tw_g[widx - 1u] : 0u);
    const uint t1   = (widx < nwords) ? tw_g[widx] : 0u;
    const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
    const uint high = UtqHi32Dev<TWO_WORD, NONZERO_OFF>::build(tw_g, nwords, widx, t1, off, rsh);
    const ulong hi32 = utq_upper_bits<RATE_X2>(tw_g, widx, off, high);

    uint s0, s1, s2, s3;
    if ((lane & 1u) == 0u) {
        s0 = utq_ext16<0u>(lo32, hi32);
        s1 = utq_ext16<k_odd>(lo32, hi32);
        s2 = utq_ext16<uint(RATE_X2)>(lo32, hi32);
        s3 = utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32);
    } else {
        s0 = utq_ext16<2u * uint(RATE_X2)>(lo32, hi32);
        s1 = utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32);
        s2 = utq_ext16<3u * uint(RATE_X2)>(lo32, hi32);
        s3 = utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32);
    }

    const float sc = s_row[uid];
    float4 v = float4(
        float(lut_f16[(s0 * UTQ_MUL_CONST) >> SHIFT]),
        float(lut_f16[(s1 * UTQ_MUL_CONST) >> SHIFT]),
        float(lut_f16[(s2 * UTQ_MUL_CONST) >> SHIFT]),
        float(lut_f16[(s3 * UTQ_MUL_CONST) >> SHIFT])) * sc;

    utq_fwht128(v, lane);
    utq_apply_su4(v, s_u, blk, lane);

    if (k_base + 4u <= orig_D) {
        if ((orig_D & 3u) == 0u) {
            utq_store4(out + out_row + k_base, v);
        } else {
            out[out_row + k_base + 0u] = OutT(v.x);
            out[out_row + k_base + 1u] = OutT(v.y);
            out[out_row + k_base + 2u] = OutT(v.z);
            out[out_row + k_base + 3u] = OutT(v.w);
        }
    } else {
        if (k_base + 0u < orig_D) out[out_row + k_base + 0u] = OutT(v.x);
        if (k_base + 1u < orig_D) out[out_row + k_base + 1u] = OutT(v.y);
        if (k_base + 2u < orig_D) out[out_row + k_base + 2u] = OutT(v.z);
        if (k_base + 3u < orig_D) out[out_row + k_base + 3u] = OutT(v.w);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_EMBED_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEQUANT_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ      = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint nvec4       = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);
    constexpr uint LD          = 132u;

    const uint rt0    = params[0];
    const uint rt_cnt = params[1];
    const uint K      = params[2];
    const uint orig_N = params[3];
    const uint orig_K = params[4];

    const uint local_rt = threadgroup_position_in_grid.x;
    const uint blk      = threadgroup_position_in_grid.y;
    if (local_rt >= rt_cnt || blk >= (K >> 7)) return;

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[4u * 4u * nwords];
    threadgroup float s_tile[32u * LD];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, 128u>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rt          = rt0 + local_rt;
    const uint n_cb        = K >> 3;
    const ulong w_blk_off  = (ulong(rt) * ulong(n_cb) + ulong(blk * 16u + sg * 4u)) * nwords;
    const uint row_lane    = rt * 32u + lane;
    const float sc         = s_row[row_lane];

    threadgroup uint*  s_tw_sg = s_tw + sg * 4u * nwords;
    threadgroup uint4* dst4    = reinterpret_cast<threadgroup uint4*>(s_tw_sg);
    UtqBurst4<nvec4>::copy(utq_as_u4(words + w_blk_off), dst4, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0   = 16u + 4u * lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    #pragma unroll
    for (uint t = 0u; t < 4u; ++t) {
        const threadgroup uint* tw = s_tw_sg + t * nwords;
        const uint t0 = tw[i0];
        const uint t1 = v1 ? tw[i1] : 0u;
        const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
        const uint high = UtqHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
        const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);

        const uint k8 = sg * 4u + t;
        threadgroup float* dst = s_tile + lane * LD + k8 * 8u;
        dst[0] = float(s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
        dst[1] = float(s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
        dst[2] = float(s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
        dst[3] = float(s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
        dst[4] = float(s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
        dst[5] = float(s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
        dst[6] = float(s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
        dst[7] = float(s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]) * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 4 simdgroups transforms 8 rows: H128 -> s_u -> coalesced store
    const uint k_base   = blk * 128u + lane * 4u;
    const uint row0     = rt0 * 32u;
    const uint tile_r0  = rt * 32u;
    const bool aligned4 = ((orig_K & 3u) == 0u);
    #pragma unroll
    for (uint ri = 0u; ri < 8u; ++ri) {
        const uint r = sg * 8u + ri;
        const uint global_row = tile_r0 + r;
        if (global_row >= orig_N) break;
        const threadgroup float* src = s_tile + r * LD + lane * 4u;
        float4 v = float4(src[0], src[1], src[2], src[3]);
        utq_fwht128(v, lane);
        utq_apply_su4(v, s_u, blk, lane);
        const ulong out_row = ulong(global_row - row0) * orig_K;
        if (k_base + 4u <= orig_K) {
            if (aligned4) {
                utq_store4(out + out_row + k_base, v);
            } else {
                out[out_row + k_base + 0u] = OutT(v.x);
                out[out_row + k_base + 1u] = OutT(v.y);
                out[out_row + k_base + 2u] = OutT(v.z);
                out[out_row + k_base + 3u] = OutT(v.w);
            }
        } else {
            if (k_base + 0u < orig_K) out[out_row + k_base + 0u] = OutT(v.x);
            if (k_base + 1u < orig_K) out[out_row + k_base + 1u] = OutT(v.y);
            if (k_base + 2u < orig_K) out[out_row + k_base + 2u] = OutT(v.z);
            if (k_base + 3u < orig_K) out[out_row + k_base + 3u] = OutT(v.w);
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEQUANT_SRC ===
