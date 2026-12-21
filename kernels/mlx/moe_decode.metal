// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ MoE fused gate+up+act decode, expert projection decode, activation & tile builder.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_DEC_GU_ACT_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords   = 4u * uint(RATE_X2);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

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

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup UtqC1XStage<USE_HALF, uint(SK_TG)> xstage;
    threadgroup float s_red[uint(SK_TG) * 2u * 32u];

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tok = slot / top_k;
    const uint n_cb = pad_K >> 3;
    const ulong rt_off = (ulong(e) * n_rt + rt) * ulong(n_cb) * nwords;
    const auto su_ptr = s_u + (su_per_e ? (ulong(e) * (pad_K >> 5)) : 0ul);

    float acc_g = 0.0f, acc_u = 0.0f;
    UtqMoeGuLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), USE_HALF>::run(
        x + ulong(tok) * orig_K, su_ptr, wg + rt_off, wu + rt_off,
        s_lut, s_tw + sg * 4u * nwords, xstage, pad_K, orig_K, sg, lane, acc_g, acc_u);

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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_DEC_GU_ACT_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_DEC_PROJ_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords   = 4u * uint(RATE_X2);
    constexpr uint NTHREADS = uint(SK_TG) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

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

    alignas(16) threadgroup half  s_lut[LUT_SZ];
    alignas(16) threadgroup uint  s_tw[uint(SK_TG) * 4u * nwords];
    threadgroup UtqC1XStage<USE_HALF, uint(SK_TG)> xstage;
    threadgroup float s_red[uint(SK_TG) * 32u];

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint x_row_idx = (X_PER_SLOT != 0) ? slot : (slot / top_k);
    const uint n_cb = pad_K >> 3;
    const ulong e_off = ulong(e) * ulong(n_rt) * ulong(n_cb) * nwords;
    const auto su_ptr = s_u + (su_per_e ? (ulong(e) * (pad_K >> 5)) : 0ul);

    float acc[1];
    UtqC1Loop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), 1u, USE_HALF>::run(
        x + ulong(x_row_idx) * orig_K, su_ptr, w + e_off,
        s_lut, s_tw + sg * 4u * nwords, xstage,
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_DEC_PROJ_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_ACT_SRC ===
    const uint n_tot    = params[0];
    const uint act_mode = params[1];
    const float limit   = as_type<float>(params[2]);
    const float lbeta   = as_type<float>(params[3]);

    const uint gid = thread_position_in_grid.x;
    if (gid >= n_tot) return;
    out[gid] = OutT(utq_apply_act(float(gate[gid]), float(up[gid]), act_mode, limit, lbeta));
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_ACT_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MOE_BUILD_TILES_SRC ===
    const uint S         = params[0];
    const uint BM        = params[1];
    const uint max_tiles = params[2];
    if (thread_index_in_threadgroup != 0u) return;

    uint n_tiles = 0u;
    uint pos = 0u;
    while (pos < S && n_tiles < max_tiles) {
        const uint e = sorted_idx[pos];
        uint end = pos + 1u;
        const uint lim = min(pos + BM, S);
        while (end < lim && sorted_idx[end] == e) {
            ++end;
        }
        tiles[n_tiles * 4u + 0u] = e;
        tiles[n_tiles * 4u + 1u] = pos;
        tiles[n_tiles * 4u + 2u] = end - pos;
        tiles[n_tiles * 4u + 3u] = 0u;
        ++n_tiles;
        pos = end;
    }
    for (uint t = n_tiles; t < max_tiles; ++t) {
        tiles[t * 4u + 0u] = 0u;
        tiles[t * 4u + 1u] = 0u;
        tiles[t * 4u + 2u] = 0u;
        tiles[t * 4u + 3u] = 0u;
    }
    tile_cnt[0] = n_tiles;
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MOE_BUILD_TILES_SRC ===
