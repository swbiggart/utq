// SPDX-License-Identifier: Apache-2.0
// Parallel slot grouping and LIVE-specialized lane-major MultiRate decode.
// Split-K and reduction order match single-slot decode bit-for-bit across all group sizes.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MULTI_GROUP_SLOTS_SRC ===
    constexpr uint INVALID = 0xFFFFFFFFu;
    const uint slots = params[0], num_e = params[1];
    const uint tid = thread_index_in_threadgroup;
    const uint i = thread_position_in_grid.x;
    const bool use_smem = (slots <= 256u);
    threadgroup uint s_e[256];
    if (use_smem) {
        s_e[tid] = (tid < slots) ? eids[tid] : INVALID;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i >= slots) return;
    const uint e = use_smem ? s_e[tid] : eids[i];
    if (e >= num_e) {
        groups[i * 4u + 0u] = i;
        groups[i * 4u + 1u] = INVALID;
        groups[i * 4u + 2u] = INVALID;
        groups[i * 4u + 3u] = INVALID;
        return;
    }
    uint rank = 0u;
    for (uint j = 0u; j < i; ++j) {
        if ((use_smem ? s_e[j] : eids[j]) == e) ++rank;
    }
    if ((rank & 3u) != 0u) {
        groups[i * 4u + 0u] = INVALID;
        groups[i * 4u + 1u] = INVALID;
        groups[i * 4u + 2u] = INVALID;
        groups[i * 4u + 3u] = INVALID;
        return;
    }
    uint g1 = INVALID, g2 = INVALID, g3 = INVALID, found = 0u;
    for (uint j = i + 1u; j < slots && found < 3u; ++j) {
        if ((use_smem ? s_e[j] : eids[j]) == e) {
            if (found == 0u) g1 = j;
            else if (found == 1u) g2 = j;
            else g3 = j;
            ++found;
        }
    }
    groups[i * 4u + 0u] = i;
    groups[i * 4u + 1u] = g1;
    groups[i * 4u + 2u] = g2;
    groups[i * 4u + 3u] = g3;
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MULTI_GROUP_SLOTS_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MULTI_GROUP_HEADER ===
inline float utq_mr_sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

template <uint CB_ID, uint R, uint LIVE, typename VecT>
inline void utq_mr_group_fma(
    uint lo32, uint raw, uint pre, const threadgroup half* s_lut,
    ushort b0, ushort b1, thread const VecT (&vx)[LIVE], thread VecT (&acc)[LIVE]) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    const VecT w0 = VecT(
        s_lut[(UtqLmState<R, 0u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<R, 1u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<R, 2u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<R, 3u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]);
    const VecT w1 = VecT(
        s_lut[(UtqLmState<R, 4u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<R, 5u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<R, 6u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<R, 7u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]);
    #pragma unroll
    for (uint i = 0u; i < LIVE; ++i) {
        acc[i] = fma(w1, simd_broadcast(vx[i], b1), fma(w0, simd_broadcast(vx[i], b0), acc[i]));
    }
}

template <uint CB_ID, uint RATE_X2, uint LIVE, bool HIGH = (RATE_X2 >= 9u)>
struct UtqMrGroupStream;

template <uint CB_ID, uint RATE_X2, uint LIVE>
struct UtqMrGroupStream<CB_ID, RATE_X2, LIVE, false> {
    template <uint T, typename VecT>
    static inline void tile(
        const device uint* gp, const threadgroup half* s_lut,
        thread uint& wa, thread uint& wb, thread uint& wc,
        thread const VecT (&vx)[LIVE], thread VecT (&acc)[LIVE]) {
        constexpr uint B = 4u * RATE_X2, P = 16u - (RATE_X2 >> 1);
        constexpr uint W0 = (T * B) >> 5, SH = (T * B) & 31u, W0_NEXT = ((T + 1u) * B) >> 5;
        constexpr bool ADV = (T < 7u) && (W0_NEXT > W0), LD = ADV && (W0_NEXT + 2u < RATE_X2);
        const uint own = UtqLmWinExtract<B, SH>::run(wa, wb);
        const uint lo32 = UtqLmPrevLow<RATE_X2>::run(own) | (own << P);
        UtqLmWinStep<ADV, LD, W0_NEXT + 2u>::run(gp, 0u, wa, wb, wc);
        utq_mr_group_fma<CB_ID, RATE_X2, LIVE>(lo32, own, 0u, s_lut, ushort(T * 2u), ushort(T * 2u + 1u), vx, acc);
    }
    template <typename VecT>
    static inline void run(
        const device uint* gp, const threadgroup half* s_lut,
        thread const VecT (&vx)[LIVE], thread VecT (&acc)[LIVE]) {
        uint wa = gp[0u * 32u], wb = gp[1u * 32u];
        uint wc = (RATE_X2 > 2u) ? gp[2u * 32u] : 0u;
        tile<0u>(gp, s_lut, wa, wb, wc, vx, acc);
        tile<1u>(gp, s_lut, wa, wb, wc, vx, acc);
        tile<2u>(gp, s_lut, wa, wb, wc, vx, acc);
        tile<3u>(gp, s_lut, wa, wb, wc, vx, acc);
        tile<4u>(gp, s_lut, wa, wb, wc, vx, acc);
        tile<5u>(gp, s_lut, wa, wb, wc, vx, acc);
        tile<6u>(gp, s_lut, wa, wb, wc, vx, acc);
        tile<7u>(gp, s_lut, wa, wb, wc, vx, acc);
    }
};

template <uint CB_ID, uint RATE_X2, uint LIVE>
struct UtqMrGroupStream<CB_ID, RATE_X2, LIVE, true> {
    template <uint T, typename VecT>
    static inline void tile(
        const device uint* gp, const threadgroup half* s_lut,
        thread uint& hi_cur, thread uint& hi_nxt, thread uint& pa, thread uint& pb,
        thread const VecT (&vx)[LIVE], thread VecT (&acc)[LIVE]) {
        constexpr uint S = 4u * (RATE_X2 - 8u), P = 16u - (RATE_X2 >> 1), PS = P + S;
        constexpr uint PW0 = (T * S) >> 5, PSH = (T * S) & 31u, PW0_NEXT = ((T + 1u) * S) >> 5;
        constexpr bool PADV = (T < 7u) && (PW0_NEXT > PW0), PLD = PADV && (8u + PW0_NEXT + 1u < RATE_X2);
        const uint hi = hi_cur;
        const uint pre = UtqLmWinExtract<S, PSH>::run(pa, pb);
        const uint lo32 = (simd_shuffle_rotate_up(hi, 1) >> (32u - P)) | (pre << P) | uint(ulong(hi) << PS);
        hi_cur = hi_nxt;
        if (T + 2u < 8u) hi_nxt = gp[(T + 2u) * 32u];
        UtqLmPreStep<PADV, PLD, 8u + PW0_NEXT + 1u>::run(gp, 0u, pa, pb);
        utq_mr_group_fma<CB_ID, RATE_X2, LIVE>(lo32, hi, pre, s_lut, ushort(T * 2u), ushort(T * 2u + 1u), vx, acc);
    }
    template <typename VecT>
    static inline void run(
        const device uint* gp, const threadgroup half* s_lut,
        thread const VecT (&vx)[LIVE], thread VecT (&acc)[LIVE]) {
        uint hi_cur = gp[0u * 32u], hi_nxt = gp[1u * 32u];
        uint pa = gp[8u * 32u], pb = (RATE_X2 > 9u) ? gp[9u * 32u] : 0u;
        tile<0u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
        tile<1u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
        tile<2u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
        tile<3u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
        tile<4u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
        tile<5u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
        tile<6u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
        tile<7u>(gp, s_lut, hi_cur, hi_nxt, pa, pb, vx, acc);
    }
};

template <uint CB, uint R, uint LIVE, typename VecT>
inline void utq_mr_group_block(
    const device uint* wp_lane, const threadgroup half* lut,
    thread VecT (&vx)[LIVE], thread VecT (&acc)[LIVE], bool restore) {
    constexpr uint stride = 32u * R;
    #pragma clang loop unroll(disable)
    for (uint g = 0u; g < 2u; ++g) {
        if (g == 1u) {
            #pragma unroll
            for (uint i = 0u; i < LIVE; ++i) vx[i] = simd_shuffle_xor(vx[i], ushort(16));
        }
        UtqMrGroupStream<CB, R, LIVE>::run(wp_lane + g * stride, lut, vx, acc);
    }
    if (restore) {
        #pragma unroll
        for (uint i = 0u; i < LIVE; ++i) vx[i] = simd_shuffle_xor(vx[i], ushort(16));
    }
}

template <uint SK, uint THREADS, uint PROJS, typename OutT, typename GbPtrT, typename UbPtrT>
inline void utq_mr_group_write_slot(
    threadgroup float* partial, device OutT* out,
    const device float* gs_row, const device float* us_row,
    GbPtrT g_bias, UbPtrT u_bias,
    ulong scale_idx, ulong bias_idx, uint slot, uint row, uint orig_N,
    uint sg, uint lane, bool has_bias, uint act_mode, float act_lim, float act_beta) {
    if (sg != 0u || row >= orig_N) return;
    float v = 0.0f, u = 0.0f;
    for (uint j = 0u; j < SK; ++j) {
        v += partial[j * 32u + lane];
        if (PROJS == 2u) u += partial[THREADS + j * 32u + lane];
    }
    v *= gs_row[scale_idx];
    if (has_bias) v += g_bias[bias_idx];
    if (PROJS == 2u) {
        u *= us_row[scale_idx];
        if (has_bias) u += u_bias[bias_idx];
        v = utq_apply_act(v, u, act_mode, act_lim, act_beta);
    }
    out[ulong(slot) * orig_N + row] = OutT(v);
}

template <uint CB, uint R, uint SK, uint THREADS, uint PROJS, uint LIVE, bool USE_HALF>
struct UtqMrGroupLoop;

template <uint CB, uint R, uint SK, uint THREADS, uint PROJS, uint LIVE>
struct UtqMrGroupLoop<CB, R, SK, THREADS, PROJS, LIVE, true> {
    template <typename XPtrT, typename SuPtrT, typename OutT, typename GbPtrT, typename UbPtrT>
    static inline void run(
        XPtrT x, SuPtrT signs, const device uint* wg, const device uint* wu,
        const device half* lut_all, threadgroup half* lut, threadgroup float* partial,
        device OutT* out, const device float* gs_row, const device float* us_row,
        GbPtrT g_bias, UbPtrT u_bias,
        uint rt, uint pad_K, uint orig_K, uint orig_N, ulong scale_idx, ulong bias_idx,
        thread const uint (&slots_g)[LIVE], uint x_div, bool x_per_slot,
        uint tid, uint sg, uint lane, bool has_bias, uint act_mode, float act_lim, float act_beta) {
        utq_mr_load_lut<CB, THREADS>(lut_all, lut, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint blocks = pad_K / 128u, per_sg = (blocks + SK - 1u) / SK;
        const uint end = min((sg + 1u) * per_sg, blocks);
        const bool aligned4 = ((orig_K & 3u) == 0u);
        float sums[PROJS][LIVE] = {};
        for (uint blk = sg * per_sg; blk < end; ++blk) {
            half4 vx[LIVE];
            float scales[LIVE];
            #pragma unroll
            for (uint i = 0u; i < LIVE; ++i) {
                const uint xr = x_per_slot ? slots_g[i] : (slots_g[i] / x_div);
                float4 v = utq_lm_load_x4(x + ulong(xr) * orig_K, blk * 128u + lane * 4u, orig_K, aligned4);
                utq_apply_su4(v, signs, blk, lane);
                utq_fwht128(v, lane);
                const float4 a = abs(v);
                const float scale = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
                scales[i] = scale;
                v *= scale > 1e-37f ? (1.0f / scale) : 0.0f;
                vx[i] = half4(v);
            }
            const ulong offset = (ulong(rt) * blocks + blk) * (64u * R);
            #pragma clang loop unroll(disable)
            for (uint p = 0u; p < PROJS; ++p) {
                half4 bacc[LIVE];
                #pragma unroll
                for (uint i = 0u; i < LIVE; ++i) bacc[i] = half4(0.0h);
                utq_mr_group_block<CB, R, LIVE>(
                    (p == 0u ? wg : wu) + offset + lane, lut, vx, bacc, (PROJS == 2u) && (p == 0u));
                #pragma unroll
                for (uint i = 0u; i < LIVE; ++i) {
                    sums[p][i] = fma(utq_mr_sum4(float4(bacc[i])), scales[i], sums[p][i]);
                }
            }
        }
        const uint row = rt * 32u + lane;
        for (uint i = 0u; i < LIVE; ++i) {
            partial[tid] = sums[0][i];
            if (PROJS == 2u) partial[THREADS + tid] = sums[1][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            utq_mr_group_write_slot<SK, THREADS, PROJS>(
                partial, out, gs_row, us_row, g_bias, u_bias, scale_idx, bias_idx,
                slots_g[i], row, orig_N, sg, lane, has_bias, act_mode, act_lim, act_beta);
            if (i + 1u < LIVE) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
};

template <uint CB, uint R, uint SK, uint THREADS, uint PROJS, uint LIVE>
struct UtqMrGroupLoop<CB, R, SK, THREADS, PROJS, LIVE, false> {
    template <typename XPtrT, typename SuPtrT, typename OutT, typename GbPtrT, typename UbPtrT>
    static inline void run(
        XPtrT x, SuPtrT signs, const device uint* wg, const device uint* wu,
        const device half* lut_all, threadgroup half* lut, threadgroup float* partial,
        device OutT* out, const device float* gs_row, const device float* us_row,
        GbPtrT g_bias, UbPtrT u_bias,
        uint rt, uint pad_K, uint orig_K, uint orig_N, ulong scale_idx, ulong bias_idx,
        thread const uint (&slots_g)[LIVE], uint x_div, bool x_per_slot,
        uint tid, uint sg, uint lane, bool has_bias, uint act_mode, float act_lim, float act_beta) {
        utq_mr_load_lut<CB, THREADS>(lut_all, lut, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint blocks = pad_K / 128u, per_sg = (blocks + SK - 1u) / SK;
        const uint end = min((sg + 1u) * per_sg, blocks);
        const bool aligned4 = ((orig_K & 3u) == 0u);
        float4 dot[PROJS][LIVE];
        #pragma unroll
        for (uint p = 0u; p < PROJS; ++p)
            #pragma unroll
            for (uint i = 0u; i < LIVE; ++i) dot[p][i] = float4(0.0f);
        for (uint blk = sg * per_sg; blk < end; ++blk) {
            float4 vx[LIVE];
            #pragma unroll
            for (uint i = 0u; i < LIVE; ++i) {
                const uint xr = x_per_slot ? slots_g[i] : (slots_g[i] / x_div);
                float4 v = utq_lm_load_x4(x + ulong(xr) * orig_K, blk * 128u + lane * 4u, orig_K, aligned4);
                utq_apply_su4(v, signs, blk, lane);
                utq_fwht128(v, lane);
                vx[i] = v;
            }
            const ulong offset = (ulong(rt) * blocks + blk) * (64u * R);
            #pragma clang loop unroll(disable)
            for (uint p = 0u; p < PROJS; ++p) {
                utq_mr_group_block<CB, R, LIVE>(
                    (p == 0u ? wg : wu) + offset + lane, lut, vx, dot[p], (PROJS == 2u) && (p == 0u));
            }
        }
        const uint row = rt * 32u + lane;
        for (uint i = 0u; i < LIVE; ++i) {
            partial[tid] = utq_mr_sum4(dot[0][i]);
            if (PROJS == 2u) partial[THREADS + tid] = utq_mr_sum4(dot[1][i]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            utq_mr_group_write_slot<SK, THREADS, PROJS>(
                partial, out, gs_row, us_row, g_bias, u_bias, scale_idx, bias_idx,
                slots_g[i], row, orig_N, sg, lane, has_bias, act_mode, act_lim, act_beta);
            if (i + 1u < LIVE) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
};

template <uint CB, uint R, uint SK, uint THREADS, uint PROJS, bool USE_HALF,
          typename XPtrT, typename SuPtrT, typename OutT, typename GbPtrT, typename UbPtrT>
inline void utq_mr_group_dispatch(
    XPtrT x, SuPtrT signs, const device uint* wg, const device uint* wu,
    const device half* lut_all, threadgroup half* lut, threadgroup float* partial,
    device OutT* out, const device float* gs_row, const device float* us_row,
    GbPtrT g_bias, UbPtrT u_bias,
    uint rt, uint n_rt, uint pad_K, uint orig_K, uint orig_N, ulong scale_idx, ulong bias_idx,
    uint g0, uint g1, uint g2, uint g3, uint count, uint x_div, bool x_per_slot,
    uint tid, uint sg, uint lane, bool has_bias, uint act_mode, float act_lim, float act_beta) {
    if (count == 1u) {
        const auto x_in = x + ulong(x_per_slot ? g0 : (g0 / x_div)) * orig_K;
        utq_mr_load_lut<CB, THREADS>(lut_all, lut, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PROJS == 2u) {
            float ag = 0.0f, au = 0.0f;
            const ulong rt_off = ulong(rt) * ulong(pad_K >> 6) * ulong(32u * R);
            UtqMoeGuLmLoop<CB, R, SK, USE_HALF>::run(
                x_in, signs, wg + rt_off, wu + rt_off, lut, pad_K, orig_K, sg, lane, ag, au);
            partial[tid] = ag;
            partial[THREADS + tid] = au;
        } else {
            float acc[1] = {0.0f};
            UtqC1LmLoop<CB, R, SK, 1u, USE_HALF>::run(x_in, signs, wg, lut, rt, n_rt, pad_K, orig_K, sg, lane, acc);
            partial[tid] = acc[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        utq_mr_group_write_slot<SK, THREADS, PROJS>(
            partial, out, gs_row, us_row, g_bias, u_bias, scale_idx, bias_idx,
            g0, rt * 32u + lane, orig_N, sg, lane, has_bias, act_mode, act_lim, act_beta);
    } else if (count == 2u) {
        const uint s2[2] = {g0, g1};
        UtqMrGroupLoop<CB, R, SK, THREADS, PROJS, 2u, USE_HALF>::run(
            x, signs, wg, wu, lut_all, lut, partial, out, gs_row, us_row, g_bias, u_bias,
            rt, pad_K, orig_K, orig_N, scale_idx, bias_idx, s2, x_div, x_per_slot,
            tid, sg, lane, has_bias, act_mode, act_lim, act_beta);
    } else if (count == 3u) {
        const uint s3[3] = {g0, g1, g2};
        UtqMrGroupLoop<CB, R, SK, THREADS, PROJS, 3u, USE_HALF>::run(
            x, signs, wg, wu, lut_all, lut, partial, out, gs_row, us_row, g_bias, u_bias,
            rt, pad_K, orig_K, orig_N, scale_idx, bias_idx, s3, x_div, x_per_slot,
            tid, sg, lane, has_bias, act_mode, act_lim, act_beta);
    } else {
        const uint s4[4] = {g0, g1, g2, g3};
        UtqMrGroupLoop<CB, R, SK, THREADS, PROJS, 4u, USE_HALF>::run(
            x, signs, wg, wu, lut_all, lut, partial, out, gs_row, us_row, g_bias, u_bias,
            rt, pad_K, orig_K, orig_N, scale_idx, bias_idx, s4, x_div, x_per_slot,
            tid, sg, lane, has_bias, act_mode, act_lim, act_beta);
    }
}
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MULTI_GROUP_HEADER ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MULTI_GROUP_SRC ===
    constexpr uint INVALID = 0xFFFFFFFFu, THREADS = uint(SK_MAX) * 32u, PROJS = GU ? 2u : 1u;
    const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup, rt = threadgroup_position_in_grid.x;
    const uint row = rt * 32u + lane, gbase = threadgroup_position_in_grid.y * 4u;
    const uint g0 = groups[gbase + 0u];
    if (g0 == INVALID) return;
    const uint num_e = params[0], pad_K = params[1], pad_N = params[2];
    const uint top_k = params[3], orig_K = params[4], orig_N = params[5];
    const uint e = eids[g0];
    if (e >= num_e) {
        if (sg == 0u && row < orig_N) out[ulong(g0) * orig_N + row] = OutT(0);
        return;
    }
    const uint g1 = groups[gbase + 1u], g2 = groups[gbase + 2u], g3 = groups[gbase + 3u];
    const uint count = 1u + uint(g1 != INVALID) + uint(g2 != INVALID) + uint(g3 != INVALID);
    const auto signs = SU_PER_E ? s_u + ulong(e) * (pad_K / 32u) : s_u;
    const auto wg = wg_flat + g_word_off[e], wu = wu_flat + u_word_off[e];
    const uint rcb = uint(e_rate_cb[e]);
    const ulong scale_idx = ulong(e) * pad_N + row, bias_idx = ulong(e) * orig_N + row;
    const float act_lim = as_type<float>(uint(ACT_LIM_U32)), act_beta = as_type<float>(uint(ACT_BETA_U32));
    alignas(16) threadgroup half lut[1024];
    threadgroup float partial[PROJS * THREADS];
    bool matched = false;
    #define UTQ_GROUP_BUCKET(I) \
        if (I < K_ACT && rcb == ((uint(C##I) << 5u) | uint(R##I))) { \
            matched = true; \
            utq_mr_group_dispatch<C##I, R##I, S##I, THREADS, PROJS, ((ACC_HALF != 0) && UtqUseHalfAcc<OutT>::value)>( \
                x, signs, wg, wu, lut_all, lut, partial, out, gs_row, us_row, g_bias, u_bias, \
                rt, pad_N / 32u, pad_K, orig_K, orig_N, scale_idx, bias_idx, \
                g0, g1, g2, g3, count, top_k, (X_PER_SLOT != 0), \
                tid, sg, lane, (HAS_BIAS != 0), uint(ACT_MODE), act_lim, act_beta); \
        }
    UTQ_GROUP_BUCKET(0) else UTQ_GROUP_BUCKET(1) else UTQ_GROUP_BUCKET(2) else UTQ_GROUP_BUCKET(3)
    else UTQ_GROUP_BUCKET(4) else UTQ_GROUP_BUCKET(5) else UTQ_GROUP_BUCKET(6) else UTQ_GROUP_BUCKET(7)
    #undef UTQ_GROUP_BUCKET
    if (!matched && sg == 0u && row < orig_N) {
        out[ulong(g0) * orig_N + row] = OutT(NAN);
        if (g1 != INVALID) out[ulong(g1) * orig_N + row] = OutT(NAN);
        if (g2 != INVALID) out[ulong(g2) * orig_N + row] = OutT(NAN);
        if (g3 != INVALID) out[ulong(g3) * orig_N + row] = OutT(NAN);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MULTI_GROUP_SRC ===
