// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ lane-major prefill tile dequantization, embedding lookup, and full dequantization.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEQUANT_Q_LM_SRC ===
    constexpr uint SHIFT      = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint R          = uint(RATE_X2);
    constexpr uint grp_stride = 32u * R;
    constexpr uint LD         = 36u;

    const uint rt0    = params[0];
    const uint rt_cnt = params[1];
    const uint pad_K  = params[2];
    const uint orig_N = params[3];

    const uint tid      = thread_index_in_threadgroup;
    const uint sg       = simdgroup_index_in_threadgroup;
    const uint lane     = thread_index_in_simdgroup;
    const uint local_rt = threadgroup_position_in_grid.x;
    const uint grp      = threadgroup_position_in_grid.y;
    const uint n_grp    = pad_K >> 6;
    if (local_rt >= rt_cnt || grp >= n_grp) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup OutT s_tile[2u * 32u * LD];

    utq_load_lut_tg<LUT_SZ, 64u>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rt = rt0 + local_rt;
    const device uint* gp = words + (ulong(rt) * ulong(n_grp) + ulong(grp)) * ulong(grp_stride);
    const float sc = (SCALE_SROW == 1) ? s_row[rt * 32u + lane] : 1.0f;

    uint W[R];
    #pragma unroll
    for (uint p = 0u; p < R; ++p) W[p] = gp[p * 32u + lane];

    threadgroup OutT* s_tile_sg = s_tile + sg * 32u * LD;

    #define UTQ_LM_DEQQ_TILE(T_IDX, LOCAL_T) \
        { \
            uint st[8]; \
            utq_lm_tile_states<R, (T_IDX)>(W, lane, st); \
            threadgroup OutT* d = s_tile_sg + lane * LD + (LOCAL_T) * 8u; \
            if (SCALE_SROW == 1) { \
                d[0] = OutT(float(s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
                d[1] = OutT(float(s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
                d[2] = OutT(float(s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
                d[3] = OutT(float(s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
                d[4] = OutT(float(s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
                d[5] = OutT(float(s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
                d[6] = OutT(float(s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
                d[7] = OutT(float(s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT]) * sc); \
            } else { \
                d[0] = OutT(float(s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT])); \
                d[1] = OutT(float(s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT])); \
                d[2] = OutT(float(s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT])); \
                d[3] = OutT(float(s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT])); \
                d[4] = OutT(float(s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT])); \
                d[5] = OutT(float(s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT])); \
                d[6] = OutT(float(s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT])); \
                d[7] = OutT(float(s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT])); \
            } \
        }
    if (sg == 0u) {
        UTQ_LM_DEQQ_TILE(0u, 0u)
        UTQ_LM_DEQQ_TILE(1u, 1u)
        UTQ_LM_DEQQ_TILE(2u, 2u)
        UTQ_LM_DEQQ_TILE(3u, 3u)
    } else {
        UTQ_LM_DEQQ_TILE(4u, 0u)
        UTQ_LM_DEQQ_TILE(5u, 1u)
        UTQ_LM_DEQQ_TILE(6u, 2u)
        UTQ_LM_DEQQ_TILE(7u, 3u)
    }
    #undef UTQ_LM_DEQQ_TILE
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0    = rt0 * 32u;
    const uint tile_r0 = rt * 32u;
    const uint sub_r   = lane >> 3;
    const uint sub_c   = (lane & 7u) * 4u;
    const uint g4      = grp * 2u + sg;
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEQUANT_Q_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_EMBED_LM_SRC ===
    constexpr uint SHIFT      = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint R          = uint(RATE_X2);
    constexpr uint k_odd      = (R + 1u) >> 1;
    constexpr uint grp_stride = 32u * R;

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
    const uint n_grp  = n_cb >> 3;
    const uint grp    = blk * 2u + (lane >> 4);
    const uint t      = (lane >> 1) & 7u;
    const device uint* gp = words + (ulong(rt) * ulong(n_grp) + ulong(grp)) * ulong(grp_stride);

    uint lo32; ulong hi32;
    UtqLmRowLoHi<R>::run(gp, t, r_lane, lo32, hi32);

    uint s0, s1, s2, s3;
    if ((lane & 1u) == 0u) {
        s0 = utq_ext16<0u>(lo32, hi32);
        s1 = utq_ext16<k_odd>(lo32, hi32);
        s2 = utq_ext16<R>(lo32, hi32);
        s3 = utq_ext16<R + k_odd>(lo32, hi32);
    } else {
        s0 = utq_ext16<2u * R>(lo32, hi32);
        s1 = utq_ext16<2u * R + k_odd>(lo32, hi32);
        s2 = utq_ext16<3u * R>(lo32, hi32);
        s3 = utq_ext16<3u * R + k_odd>(lo32, hi32);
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_EMBED_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEQUANT_LM_SRC ===
    constexpr uint SHIFT      = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint R          = uint(RATE_X2);
    constexpr uint grp_stride = 32u * R;
    constexpr uint LD         = 132u;

    const uint rt0    = params[0];
    const uint rt_cnt = params[1];
    const uint K      = params[2];
    const uint orig_N = params[3];
    const uint orig_K = params[4];

    const uint local_rt = threadgroup_position_in_grid.x;
    const uint blk      = threadgroup_position_in_grid.y;
    if (local_rt >= rt_cnt || blk >= (K >> 7)) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_tile[32u * LD];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, 128u>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rt       = rt0 + local_rt;
    const uint n_grp    = K >> 6;
    const uint grp_off  = sg >> 1;
    const uint half_id  = sg & 1u;
    const device uint* gp = words + (ulong(rt) * ulong(n_grp) + ulong(blk * 2u + grp_off)) * ulong(grp_stride);
    const float sc      = s_row[rt * 32u + lane];

    uint W[R];
    #pragma unroll
    for (uint p = 0u; p < R; ++p) W[p] = gp[p * 32u + lane];

    const uint k8_base = grp_off * 8u;
    #define UTQ_LM_DEQ_TILE(T_IDX) \
        { \
            uint st[8]; \
            utq_lm_tile_states<R, (T_IDX)>(W, lane, st); \
            threadgroup float* dst = s_tile + lane * LD + (k8_base + (T_IDX)) * 8u; \
            dst[0] = float(s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
            dst[1] = float(s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
            dst[2] = float(s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
            dst[3] = float(s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
            dst[4] = float(s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
            dst[5] = float(s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
            dst[6] = float(s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
            dst[7] = float(s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT]) * sc; \
        }
    if (half_id == 0u) {
        UTQ_LM_DEQ_TILE(0u)
        UTQ_LM_DEQ_TILE(1u)
        UTQ_LM_DEQ_TILE(2u)
        UTQ_LM_DEQ_TILE(3u)
    } else {
        UTQ_LM_DEQ_TILE(4u)
        UTQ_LM_DEQ_TILE(5u)
        UTQ_LM_DEQ_TILE(6u)
        UTQ_LM_DEQ_TILE(7u)
    }
    #undef UTQ_LM_DEQ_TILE
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEQUANT_LM_SRC ===
