// SPDX-License-Identifier: Apache-2.0
// MLX MSL 3.2+ lane-major 0-ULP batch-invariant small-M exact-verify decode kernels (1/2/3-way).

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_EXACT_LM_EXT ===
// Single-weight-read, B_TOK-token FMA tile helpers (0-ULP identical per token to utq_lm_fma_state)
template <uint CB_ID, uint RATE_X2, uint B_TOK>
inline void utq_lm_fma_state_batch(
    uint lo32, uint raw, uint pre, const threadgroup half* s_lut,
    const thread half4 (&vxh)[B_TOK], ushort xb, thread half4 (&bacc)[B_TOK]) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    const half4 w0 = half4(
        s_lut[(UtqLmState<RATE_X2, 0u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 1u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 2u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 3u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]);
    const half4 w1 = half4(
        s_lut[(UtqLmState<RATE_X2, 4u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 5u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 6u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT],
        s_lut[(UtqLmState<RATE_X2, 7u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]);
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) {
        bacc[b] = fma(w0, simd_broadcast(vxh[b], xb), bacc[b]);
        bacc[b] = fma(w1, simd_broadcast(vxh[b], ushort(xb + 1u)), bacc[b]);
    }
}

template <uint CB_ID, uint RATE_X2, uint B_TOK>
inline void utq_lm_fma_state_batch(
    uint lo32, uint raw, uint pre, const threadgroup half* s_lut,
    const thread float4 (&vx)[B_TOK], ushort xb, thread float4 (&acc4)[B_TOK]) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    const float4 w0 = float4(
        float(s_lut[(UtqLmState<RATE_X2, 0u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 1u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 2u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 3u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]));
    const float4 w1 = float4(
        float(s_lut[(UtqLmState<RATE_X2, 4u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 5u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 6u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]),
        float(s_lut[(UtqLmState<RATE_X2, 7u>::run(lo32, raw, pre) * UTQ_MUL_CONST) >> SHIFT]));
    #pragma unroll
    for (uint b = 0u; b < B_TOK; ++b) {
        acc4[b] = fma(w0, simd_broadcast(vx[b], xb), acc4[b]);
        acc4[b] = fma(w1, simd_broadcast(vx[b], ushort(xb + 1u)), acc4[b]);
    }
}

template <uint CB_ID, uint RATE_X2, uint B_TOK, bool HIGH = (RATE_X2 >= 9u)>
struct UtqLmStreamGrpBatch;

template <uint CB_ID, uint RATE_X2, uint B_TOK>
struct UtqLmStreamGrpBatch<CB_ID, RATE_X2, B_TOK, false> {
    template <uint T, typename VecT>
    static inline void tile(
        const device uint* gp, uint lane, const threadgroup half* s_lut,
        thread uint& wa, thread uint& wb, thread uint& wc,
        const thread VecT (&vx)[B_TOK], uint gbase, thread VecT (&acc)[B_TOK]) {
        constexpr uint B = 4u * RATE_X2, P = 16u - (RATE_X2 >> 1);
        constexpr uint W0 = (T * B) >> 5, SH = (T * B) & 31u, W0_NEXT = ((T + 1u) * B) >> 5;
        constexpr bool ADV = (T < 7u) && (W0_NEXT > W0), LD = ADV && (W0_NEXT + 2u < RATE_X2);
        const uint own  = UtqLmWinExtract<B, SH>::run(wa, wb);
        const uint lo32 = UtqLmPrevLow<RATE_X2>::run(own) | (own << P);
        UtqLmWinStep<ADV, LD, W0_NEXT + 2u>::run(gp, lane, wa, wb, wc);
        utq_lm_fma_state_batch<CB_ID, RATE_X2, B_TOK>(lo32, own, 0u, s_lut, vx, ushort(gbase + T * 2u), acc);
    }
    template <typename VecT>
    static inline void run(
        const device uint* gp, uint lane, const threadgroup half* s_lut,
        const thread VecT (&vx)[B_TOK], uint gbase, thread VecT (&acc)[B_TOK]) {
        uint wa = gp[0u * 32u + lane], wb = gp[1u * 32u + lane];
        uint wc = (RATE_X2 > 2u) ? gp[2u * 32u + lane] : 0u;
        tile<0u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<1u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<2u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<3u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<4u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<5u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<6u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
        tile<7u>(gp, lane, s_lut, wa, wb, wc, vx, gbase, acc);
    }
};

template <uint CB_ID, uint RATE_X2, uint B_TOK>
struct UtqLmStreamGrpBatch<CB_ID, RATE_X2, B_TOK, true> {
    template <uint T, typename VecT>
    static inline void tile(
        const device uint* gp, uint lane, const threadgroup half* s_lut,
        thread uint& hi_cur, thread uint& hi_nxt, thread uint& pa, thread uint& pb,
        const thread VecT (&vx)[B_TOK], uint gbase, thread VecT (&acc)[B_TOK]) {
        constexpr uint S = 4u * (RATE_X2 - 8u), P = 16u - (RATE_X2 >> 1), PS = P + S;
        constexpr uint PW0 = (T * S) >> 5, PSH = (T * S) & 31u, PW0_NEXT = ((T + 1u) * S) >> 5;
        constexpr bool PADV = (T < 7u) && (PW0_NEXT > PW0), PLD = PADV && (8u + PW0_NEXT + 1u < RATE_X2);
        const uint hi   = hi_cur;
        const uint pre  = UtqLmWinExtract<S, PSH>::run(pa, pb);
        const uint lo32 = (simd_shuffle_rotate_up(hi, 1) >> (32u - P)) | (pre << P) | uint(ulong(hi) << PS);
        hi_cur = hi_nxt;
        if (T + 2u < 8u) hi_nxt = gp[(T + 2u) * 32u + lane];
        UtqLmPreStep<PADV, PLD, 8u + PW0_NEXT + 1u>::run(gp, lane, pa, pb);
        utq_lm_fma_state_batch<CB_ID, RATE_X2, B_TOK>(lo32, hi, pre, s_lut, vx, ushort(gbase + T * 2u), acc);
    }
    template <typename VecT>
    static inline void run(
        const device uint* gp, uint lane, const threadgroup half* s_lut,
        const thread VecT (&vx)[B_TOK], uint gbase, thread VecT (&acc)[B_TOK]) {
        uint hi_cur = gp[0u * 32u + lane], hi_nxt = gp[1u * 32u + lane];
        uint pa = gp[8u * 32u + lane], pb = (RATE_X2 > 9u) ? gp[9u * 32u + lane] : 0u;
        tile<0u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<1u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<2u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<3u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<4u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<5u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<6u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
        tile<7u>(gp, lane, s_lut, hi_cur, hi_nxt, pa, pb, vx, gbase, acc);
    }
};

// Lane-major 0-ULP multi-token inner K-loop (non-unrolled g=0..1 prevents G17 register/icache cliff)
template <uint CB_ID, uint RATE_X2, uint SK_TG, uint B_TOK, bool USE_HALF>
struct UtqExactLmLoop;

template <uint CB_ID, uint RATE_X2, uint SK_TG, uint B_TOK>
struct UtqExactLmLoop<CB_ID, RATE_X2, SK_TG, B_TOK, true> {
    template <typename XPtrT, typename SuPtrT>
    static inline void run(
        XPtrT x, SuPtrT s_u, const device uint* words, const threadgroup half* s_lut,
        uint rt, uint pad_K, uint orig_K, uint m0, uint M, uint sg, uint lane,
        thread float (&out_acc)[B_TOK]) {
        constexpr uint grp_stride = 32u * RATE_X2;
        const uint n_blk128 = pad_K >> 7;
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) out_acc[b] = 0.0f;
        if (n_blk128 == 0u || (pad_K & 127u) != 0u) return;
        const uint blk_per    = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0       = sg * blk_per;
        const uint blk1       = min(blk0 + blk_per, n_blk128);
        const ulong rt_stride = ulong(pad_K >> 6) * ulong(grp_stride);
        const bool aligned4   = ((orig_K & 3u) == 0u);

        for (uint blk = blk0; blk < blk1; ++blk) {
            half4 vxh[B_TOK];
            half4 bacc[B_TOK];
            float amax[B_TOK];
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                const uint mr = m0 + b;
                float4 vx = (mr < M)
                    ? utq_lm_load_x4(x + ulong(mr) * orig_K, blk * 128u + lane * 4u, orig_K, aligned4)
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
            const device uint* w_blk = words + ulong(rt) * rt_stride + ulong(blk * 2u) * ulong(grp_stride);
            #pragma clang loop unroll(disable)
            for (uint g = 0u; g < 2u; ++g) {
                UtqLmStreamGrpBatch<CB_ID, RATE_X2, B_TOK>::run(
                    w_blk + g * grp_stride, lane, s_lut, vxh, g * 16u, bacc);
            }
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                out_acc[b] = fma((float(bacc[b].x) + float(bacc[b].y)) + (float(bacc[b].z) + float(bacc[b].w)),
                                 amax[b], out_acc[b]);
            }
        }
    }
};

template <uint CB_ID, uint RATE_X2, uint SK_TG, uint B_TOK>
struct UtqExactLmLoop<CB_ID, RATE_X2, SK_TG, B_TOK, false> {
    template <typename XPtrT, typename SuPtrT>
    static inline void run(
        XPtrT x, SuPtrT s_u, const device uint* words, const threadgroup half* s_lut,
        uint rt, uint pad_K, uint orig_K, uint m0, uint M, uint sg, uint lane,
        thread float (&out_acc)[B_TOK]) {
        constexpr uint grp_stride = 32u * RATE_X2;
        const uint n_blk128 = pad_K >> 7;
        if (n_blk128 == 0u || (pad_K & 127u) != 0u) {
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) out_acc[b] = 0.0f;
            return;
        }
        const uint blk_per    = (n_blk128 + SK_TG - 1u) / SK_TG;
        const uint blk0       = sg * blk_per;
        const uint blk1       = min(blk0 + blk_per, n_blk128);
        const ulong rt_stride = ulong(pad_K >> 6) * ulong(grp_stride);
        const bool aligned4   = ((orig_K & 3u) == 0u);
        float4 acc4[B_TOK];
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) acc4[b] = float4(0.0f);

        for (uint blk = blk0; blk < blk1; ++blk) {
            float4 vx[B_TOK];
            #pragma unroll
            for (uint b = 0u; b < B_TOK; ++b) {
                const uint mr = m0 + b;
                vx[b] = (mr < M)
                    ? utq_lm_load_x4(x + ulong(mr) * orig_K, blk * 128u + lane * 4u, orig_K, aligned4)
                    : float4(0.0f);
                utq_apply_su4(vx[b], s_u, blk, lane);
                utq_fwht128(vx[b], lane);
            }
            const device uint* w_blk = words + ulong(rt) * rt_stride + ulong(blk * 2u) * ulong(grp_stride);
            #pragma clang loop unroll(disable)
            for (uint g = 0u; g < 2u; ++g) {
                UtqLmStreamGrpBatch<CB_ID, RATE_X2, B_TOK>::run(w_blk + g * grp_stride, lane, s_lut, vx, g * 16u, acc4);
            }
        }
        #pragma unroll
        for (uint b = 0u; b < B_TOK; ++b) {
            out_acc[b] = (acc4[b].x + acc4[b].y) + (acc4[b].z + acc4[b].w);
        }
    }
};
// === UTQ_MLX_SHADER_END: _UTQ_MLX_EXACT_LM_EXT ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_EXACT_1_LM_SRC ===
    constexpr uint LUT_SZ   = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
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

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(B_TOK) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[B_TOK];
    UtqExactLmLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
        x, s_u, w0, s_lut, rt, pad_K, orig_K, m0, M, sg, lane, acc);
    utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr0, y0, rt, orig_N0, m0, M, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_EXACT_1_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_EXACT_2_LM_SRC ===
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
    const uint M       = params[7];

    const uint tgx    = threadgroup_position_in_grid.x;
    const uint m0     = threadgroup_position_in_grid.y * uint(B_TOK);
    const bool is0    = (tgx < ntg0);
    const uint rt     = is0 ? tgx : (tgx - ntg0);
    const uint n_rt   = is0 ? n_rt0 : n_rt1;
    const uint orig_N = is0 ? orig_N0 : orig_N1;
    if (rt >= n_rt || m0 >= M) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(B_TOK) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint*  w_ptr  = is0 ? w0  : w1;
    const device float* sr_ptr = is0 ? sr0 : sr1;
    device OutT*        y_ptr  = is0 ? y0  : y1;

    float acc[B_TOK];
    UtqExactLmLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
        x, s_u, w_ptr, s_lut, rt, pad_K, orig_K, m0, M, sg, lane, acc);
    utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr_ptr, y_ptr, rt, orig_N, m0, M, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_EXACT_2_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DEC_EXACT_3_LM_SRC ===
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
    const uint M       = params[10];

    const uint tgx    = threadgroup_position_in_grid.x;
    const uint m0     = threadgroup_position_in_grid.y * uint(B_TOK);
    const bool is0    = (tgx < ntg0);
    const bool is1    = (!is0 && tgx < ntg01);
    const uint rt     = is0 ? tgx : (is1 ? (tgx - ntg0) : (tgx - ntg01));
    const uint n_rt   = is0 ? n_rt0 : (is1 ? n_rt1 : n_rt2);
    const uint orig_N = is0 ? orig_N0 : (is1 ? orig_N1 : orig_N2);
    if (rt >= n_rt || m0 >= M) return;

    alignas(16) threadgroup half s_lut[LUT_SZ];
    threadgroup float s_red[(uint(SK_TG) > 1u) ? (uint(SK_TG) * uint(B_TOK) * 32u) : 1u];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    utq_load_lut_tg<LUT_SZ, NTHREADS>(lut_f16, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint*  w_ptr  = is0 ? w0  : (is1 ? w1  : w2);
    const device float* sr_ptr = is0 ? sr0 : (is1 ? sr1 : sr2);
    device OutT*        y_ptr  = is0 ? y0  : (is1 ? y1  : y2);

    float acc[B_TOK];
    UtqExactLmLoop<uint(CB_ID), uint(RATE_X2), uint(SK_TG), uint(B_TOK), USE_HALF>::run(
        x, s_u, w_ptr, s_lut, rt, pad_K, orig_K, m0, M, sg, lane, acc);
    utq_exact_epilogue<uint(SK_TG), uint(B_TOK), OutT>(acc, s_red, sr_ptr, y_ptr, rt, orig_N, m0, M, sg, lane);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DEC_EXACT_3_LM_SRC ===
