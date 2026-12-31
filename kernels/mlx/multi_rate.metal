// SPDX-License-Identifier: Apache-2.0
// Fused N-rate (K=2..8 active (cb, rate) buckets) single-launch ragged lane-major MoE kernels.
// Every threadgroup owns one expert slot or tile, so (cb, rate) is uniform across all barriers.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MULTI_RATE_HEADER ===
template <uint CB_ID, uint NTHREADS>
inline void utq_mr_load_lut(const device half* lut_all, threadgroup half* s_lut, uint tid) {
    constexpr uint OFF = (CB_ID == 0u) ? 0u : ((CB_ID == 1u) ? 128u : 640u);
    constexpr uint SZ  = (CB_ID == 0u) ? 128u : ((CB_ID == 1u) ? 512u : 1024u);
    utq_load_lut_tg<SZ, NTHREADS>(lut_all + OFF, s_lut, tid);
}

template <bool EN, uint CB_ID, uint RATE_X2, uint SK_I, uint NTHREADS, bool USE_HALF>
struct UtqMrDecGuSlot {
    template <typename XPtrT, typename SuPtrT>
    static inline uint run(
        XPtrT, SuPtrT, const device uint*, const device uint*, ulong, ulong,
        const device half*, threadgroup half*, uint, uint, uint, uint, uint, uint,
        thread float&, thread float&) {
        return 0u;
    }
};

template <uint CB_ID, uint RATE_X2, uint SK_I, uint NTHREADS, bool USE_HALF>
struct UtqMrDecGuSlot<true, CB_ID, RATE_X2, SK_I, NTHREADS, USE_HALF> {
    template <typename XPtrT, typename SuPtrT>
    static inline uint run(
        XPtrT x_in, SuPtrT su_in, const device uint* wg_flat, const device uint* wu_flat,
        ulong g_off, ulong u_off, const device half* lut_all, threadgroup half* s_lut,
        uint rt, uint pad_K, uint orig_K, uint tid, uint sg, uint lane,
        thread float& acc_g, thread float& acc_u) {
        utq_mr_load_lut<CB_ID, NTHREADS>(lut_all, s_lut, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong rt_off = ulong(rt) * ulong(pad_K >> 6) * ulong(32u * RATE_X2);
        UtqMoeGuLmLoop<CB_ID, RATE_X2, SK_I, USE_HALF>::run(
            x_in, su_in, wg_flat + g_off + rt_off, wu_flat + u_off + rt_off,
            s_lut, pad_K, orig_K, sg, lane, acc_g, acc_u);
        return SK_I;
    }
};

template <bool EN, uint CB_ID, uint RATE_X2, uint SK_I, uint NTHREADS, bool USE_HALF>
struct UtqMrDecProjSlot {
    template <typename XPtrT, typename SuPtrT>
    static inline uint run(
        XPtrT, SuPtrT, const device uint*, ulong, const device half*, threadgroup half*,
        uint, uint, uint, uint, uint, uint, uint, thread float (&)[1]) {
        return 0u;
    }
};

template <uint CB_ID, uint RATE_X2, uint SK_I, uint NTHREADS, bool USE_HALF>
struct UtqMrDecProjSlot<true, CB_ID, RATE_X2, SK_I, NTHREADS, USE_HALF> {
    template <typename XPtrT, typename SuPtrT>
    static inline uint run(
        XPtrT x_in, SuPtrT su_in, const device uint* w_flat, ulong w_off,
        const device half* lut_all, threadgroup half* s_lut,
        uint rt, uint n_rt, uint pad_K, uint orig_K, uint tid, uint sg, uint lane,
        thread float (&acc)[1]) {
        utq_mr_load_lut<CB_ID, NTHREADS>(lut_all, s_lut, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqC1LmLoop<CB_ID, RATE_X2, SK_I, 1u, USE_HALF>::run(
            x_in, su_in, w_flat + w_off, s_lut, rt, n_rt, pad_K, orig_K, sg, lane, acc);
        return SK_I;
    }
};

template <bool EN, uint CB_ID>
struct UtqMrPreLutSlot {
    static inline void run(const device half*, threadgroup half*, uint) {}
};

template <uint CB_ID>
struct UtqMrPreLutSlot<true, CB_ID> {
    static inline void run(const device half* lut_all, threadgroup half* s_lut, uint tid) {
        utq_mr_load_lut<CB_ID, 128u>(lut_all, s_lut, tid);
    }
};

template <uint CB_ID, uint RATE_X2, uint T>
inline void utq_mr_store8(thread const uint* w, const threadgroup half* lut, threadgroup half* dst, uint lane) {
    constexpr uint SHIFT = (CB_ID == 0u) ? 25u : ((CB_ID == 1u) ? 23u : 22u);
    uint st[8];
    utq_lm_tile_states<RATE_X2, T>(w, lane, st);
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        dst[8u * T + j] = lut[(st[j] * UTQ_MUL_CONST) >> SHIFT];
    }
}

template <bool EN, uint CB_ID, uint RATE_X2>
struct UtqMrPreUnpackSlot {
    static inline void run(const device uint*, ulong, const threadgroup half*, threadgroup half*, uint) {}
};

template <uint CB_ID, uint RATE_X2>
struct UtqMrPreUnpackSlot<true, CB_ID, RATE_X2> {
    static inline void run(
        const device uint* w_exp, ulong grp_idx, const threadgroup half* lut, threadgroup half* dst, uint lane) {
        const device uint* gp = w_exp + grp_idx * ulong(32u * RATE_X2);
        uint w[RATE_X2];
        #pragma unroll
        for (uint p = 0u; p < RATE_X2; ++p) w[p] = gp[p * 32u + lane];
        utq_mr_store8<CB_ID, RATE_X2, 0u>(w, lut, dst, lane);
        utq_mr_store8<CB_ID, RATE_X2, 1u>(w, lut, dst, lane);
        utq_mr_store8<CB_ID, RATE_X2, 2u>(w, lut, dst, lane);
        utq_mr_store8<CB_ID, RATE_X2, 3u>(w, lut, dst, lane);
        utq_mr_store8<CB_ID, RATE_X2, 4u>(w, lut, dst, lane);
        utq_mr_store8<CB_ID, RATE_X2, 5u>(w, lut, dst, lane);
        utq_mr_store8<CB_ID, RATE_X2, 6u>(w, lut, dst, lane);
        utq_mr_store8<CB_ID, RATE_X2, 7u>(w, lut, dst, lane);
    }
};

// Both prefill kernels use the same packed LUT and expert word offsets.
template <int K_ACT, int C0, int R0, int C1, int R1, int C2, int R2, int C3, int R3,
          int C4, int R4, int C5, int R5, int C6, int R6, int C7, int R7>
struct UtqMrPreBuckets {
    static inline bool load(uint rcb, const device half* lut_all, threadgroup half* s_lut, uint tid) {
        if (0 < K_ACT && rcb == ((uint(C0) << 5u) | uint(R0))) {
            UtqMrPreLutSlot<(0 < K_ACT), uint(C0)>::run(lut_all, s_lut, tid);
        } else if (1 < K_ACT && rcb == ((uint(C1) << 5u) | uint(R1))) {
            UtqMrPreLutSlot<(1 < K_ACT), uint(C1)>::run(lut_all, s_lut, tid);
        } else if (2 < K_ACT && rcb == ((uint(C2) << 5u) | uint(R2))) {
            UtqMrPreLutSlot<(2 < K_ACT), uint(C2)>::run(lut_all, s_lut, tid);
        } else if (3 < K_ACT && rcb == ((uint(C3) << 5u) | uint(R3))) {
            UtqMrPreLutSlot<(3 < K_ACT), uint(C3)>::run(lut_all, s_lut, tid);
        } else if (4 < K_ACT && rcb == ((uint(C4) << 5u) | uint(R4))) {
            UtqMrPreLutSlot<(4 < K_ACT), uint(C4)>::run(lut_all, s_lut, tid);
        } else if (5 < K_ACT && rcb == ((uint(C5) << 5u) | uint(R5))) {
            UtqMrPreLutSlot<(5 < K_ACT), uint(C5)>::run(lut_all, s_lut, tid);
        } else if (6 < K_ACT && rcb == ((uint(C6) << 5u) | uint(R6))) {
            UtqMrPreLutSlot<(6 < K_ACT), uint(C6)>::run(lut_all, s_lut, tid);
        } else if (7 < K_ACT && rcb == ((uint(C7) << 5u) | uint(R7))) {
            UtqMrPreLutSlot<(7 < K_ACT), uint(C7)>::run(lut_all, s_lut, tid);
        } else {
            return false;
        }
        return true;
    }

    static inline void unpack(uint rcb, const device uint* w_exp, ulong gi, const threadgroup half* s_lut,
                              threadgroup half* dst, uint lane) {
        if (0 < K_ACT && rcb == ((uint(C0) << 5u) | uint(R0))) {
            UtqMrPreUnpackSlot<(0 < K_ACT), uint(C0), uint(R0)>::run(w_exp, gi, s_lut, dst, lane);
        } else if (1 < K_ACT && rcb == ((uint(C1) << 5u) | uint(R1))) {
            UtqMrPreUnpackSlot<(1 < K_ACT), uint(C1), uint(R1)>::run(w_exp, gi, s_lut, dst, lane);
        } else if (2 < K_ACT && rcb == ((uint(C2) << 5u) | uint(R2))) {
            UtqMrPreUnpackSlot<(2 < K_ACT), uint(C2), uint(R2)>::run(w_exp, gi, s_lut, dst, lane);
        } else if (3 < K_ACT && rcb == ((uint(C3) << 5u) | uint(R3))) {
            UtqMrPreUnpackSlot<(3 < K_ACT), uint(C3), uint(R3)>::run(w_exp, gi, s_lut, dst, lane);
        } else if (4 < K_ACT && rcb == ((uint(C4) << 5u) | uint(R4))) {
            UtqMrPreUnpackSlot<(4 < K_ACT), uint(C4), uint(R4)>::run(w_exp, gi, s_lut, dst, lane);
        } else if (5 < K_ACT && rcb == ((uint(C5) << 5u) | uint(R5))) {
            UtqMrPreUnpackSlot<(5 < K_ACT), uint(C5), uint(R5)>::run(w_exp, gi, s_lut, dst, lane);
        } else if (6 < K_ACT && rcb == ((uint(C6) << 5u) | uint(R6))) {
            UtqMrPreUnpackSlot<(6 < K_ACT), uint(C6), uint(R6)>::run(w_exp, gi, s_lut, dst, lane);
        } else if (7 < K_ACT && rcb == ((uint(C7) << 5u) | uint(R7))) {
            UtqMrPreUnpackSlot<(7 < K_ACT), uint(C7), uint(R7)>::run(w_exp, gi, s_lut, dst, lane);
        }
    }
};

template <uint LIVE, uint LD>
inline void utq_mr_mma(const threadgroup half* a, const threadgroup half* weights, uint sg,
                       thread simdgroup_float8x8 (&sums)[4][4]) {
    #pragma unroll
    for (uint p = 0u; p < 64u; p += 8u) {
        simdgroup_half8x8 ws[4];
        #pragma unroll
        for (uint n = 0u; n < 4u; ++n) {
            simdgroup_load(ws[n], weights + (sg * 32u + n * 8u) * LD + p, LD, ulong2(0), true);
        }
        #pragma unroll
        for (uint m = 0u; m < LIVE; ++m) {
            simdgroup_half8x8 xs;
            simdgroup_load(xs, a + m * 8u * LD + p, LD);
            #pragma unroll
            for (uint n = 0u; n < 4u; ++n) simdgroup_multiply_accumulate(sums[m][n], xs, ws[n], sums[m][n]);
        }
    }
}
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MULTI_RATE_HEADER ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MULTI_DEC_GU_ACT_SRC ===
    constexpr uint NTHREADS = uint(SK_MAX) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint num_e   = params[0];
    const uint pad_H   = params[1];
    const uint pad_I   = params[2];
    const uint top_k   = params[3];
    const uint n_slots = params[4];
    const uint orig_H  = params[5];
    const uint orig_I  = params[6];

    const uint rt   = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n_rt = pad_I >> 5;
    if (rt >= n_rt || slot >= n_slots) return;

    const uint row = rt * 32u + lane;
    const int e_raw = int(expert_ids[slot]);
    if (e_raw < 0 || uint(e_raw) >= num_e) {
        if (sg == 0u && row < orig_I) out[ulong(slot) * ulong(orig_I) + ulong(row)] = OutT(0);
        return;
    }

    const uint e   = uint(e_raw);
    const uint rcb = uint(e_rate_cb[e]);
    const ulong g_off = ulong(g_word_off[e]);
    const ulong u_off = ulong(u_word_off[e]);
    const auto x_in = x + ulong(slot / top_k) * ulong(orig_H);
    const auto su_in = (SU_PER_E != 0) ? (s_u + ulong(e) * ulong(pad_H >> 5)) : s_u;

    alignas(16) threadgroup half s_lut[1024];
    threadgroup float s_red[NTHREADS * 2u];
    float acc_g = 0.0f, acc_u = 0.0f;
    uint active_sk = 0u;

    if (0 < K_ACT && rcb == ((uint(C0) << 5u) | uint(R0))) {
        active_sk = UtqMrDecGuSlot<(0 < K_ACT), uint(C0), uint(R0), uint(S0), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    } else if (1 < K_ACT && rcb == ((uint(C1) << 5u) | uint(R1))) {
        active_sk = UtqMrDecGuSlot<(1 < K_ACT), uint(C1), uint(R1), uint(S1), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    } else if (2 < K_ACT && rcb == ((uint(C2) << 5u) | uint(R2))) {
        active_sk = UtqMrDecGuSlot<(2 < K_ACT), uint(C2), uint(R2), uint(S2), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    } else if (3 < K_ACT && rcb == ((uint(C3) << 5u) | uint(R3))) {
        active_sk = UtqMrDecGuSlot<(3 < K_ACT), uint(C3), uint(R3), uint(S3), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    } else if (4 < K_ACT && rcb == ((uint(C4) << 5u) | uint(R4))) {
        active_sk = UtqMrDecGuSlot<(4 < K_ACT), uint(C4), uint(R4), uint(S4), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    } else if (5 < K_ACT && rcb == ((uint(C5) << 5u) | uint(R5))) {
        active_sk = UtqMrDecGuSlot<(5 < K_ACT), uint(C5), uint(R5), uint(S5), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    } else if (6 < K_ACT && rcb == ((uint(C6) << 5u) | uint(R6))) {
        active_sk = UtqMrDecGuSlot<(6 < K_ACT), uint(C6), uint(R6), uint(S6), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    } else if (7 < K_ACT && rcb == ((uint(C7) << 5u) | uint(R7))) {
        active_sk = UtqMrDecGuSlot<(7 < K_ACT), uint(C7), uint(R7), uint(S7), NTHREADS, USE_HALF>::run(
            x_in, su_in, wg_flat, wu_flat, g_off, u_off, lut_all, s_lut, rt, pad_H, orig_H, tid, sg, lane, acc_g, acc_u);
    }

    s_red[sg * 64u + lane]       = acc_g;
    s_red[sg * 64u + lane + 32u] = acc_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && row < orig_I) {
        if (active_sk == 0u) {
            out[ulong(slot) * ulong(orig_I) + ulong(row)] = OutT(NAN);
            return;
        }
        float g_sum = 0.0f, u_sum = 0.0f;
        for (uint i = 0u; i < active_sk; ++i) {
            g_sum += s_red[i * 64u + lane];
            u_sum += s_red[i * 64u + lane + 32u];
        }
        const ulong sr_idx = ulong(e) * ulong(pad_I) + ulong(row);
        float gv = g_sum * gs_row[sr_idx];
        float uv = u_sum * us_row[sr_idx];
        if (HAS_BIAS != 0) {
            const ulong b_idx = ulong(e) * ulong(orig_I) + ulong(row);
            gv += g_bias[b_idx];
            uv += u_bias[b_idx];
        }
        const float lim  = as_type<float>(uint(ACT_LIM_U32));
        const float beta = as_type<float>(uint(ACT_BETA_U32));
        out[ulong(slot) * ulong(orig_I) + ulong(row)] = OutT(utq_apply_act(gv, uv, uint(ACT_MODE), lim, beta));
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MULTI_DEC_GU_ACT_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MULTI_DEC_PROJ_SRC ===
    constexpr uint NTHREADS = uint(SK_MAX) * 32u;
    constexpr bool USE_HALF = (ACC_HALF != 0) && UtqUseHalfAcc<InT>::value;

    const uint num_e   = params[0];
    const uint pad_K   = params[1];
    const uint pad_N   = params[2];
    const uint top_k   = params[3];
    const uint n_slots = params[4];
    const uint orig_K  = params[5];
    const uint orig_N  = params[6];

    const uint rt   = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n_rt = pad_N >> 5;
    if (rt >= n_rt || slot >= n_slots) return;

    const uint row = rt * 32u + lane;
    const int e_raw = int(expert_ids[slot]);
    if (e_raw < 0 || uint(e_raw) >= num_e) {
        if (sg == 0u && row < orig_N) out[ulong(slot) * ulong(orig_N) + ulong(row)] = OutT(0);
        return;
    }

    const uint e   = uint(e_raw);
    const uint rcb = uint(e_rate_cb[e]);
    const ulong w_off = ulong(w_word_off[e]);
    const uint x_row  = (X_PER_SLOT != 0) ? slot : (slot / top_k);
    const auto x_in   = x + ulong(x_row) * ulong(orig_K);
    const auto su_in  = (SU_PER_E != 0) ? (s_u + ulong(e) * ulong(pad_K >> 5)) : s_u;

    alignas(16) threadgroup half s_lut[1024];
    threadgroup float s_red[NTHREADS];
    float acc[1];
    acc[0] = 0.0f;
    uint active_sk = 0u;

    if (0 < K_ACT && rcb == ((uint(C0) << 5u) | uint(R0))) {
        active_sk = UtqMrDecProjSlot<(0 < K_ACT), uint(C0), uint(R0), uint(S0), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    } else if (1 < K_ACT && rcb == ((uint(C1) << 5u) | uint(R1))) {
        active_sk = UtqMrDecProjSlot<(1 < K_ACT), uint(C1), uint(R1), uint(S1), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    } else if (2 < K_ACT && rcb == ((uint(C2) << 5u) | uint(R2))) {
        active_sk = UtqMrDecProjSlot<(2 < K_ACT), uint(C2), uint(R2), uint(S2), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    } else if (3 < K_ACT && rcb == ((uint(C3) << 5u) | uint(R3))) {
        active_sk = UtqMrDecProjSlot<(3 < K_ACT), uint(C3), uint(R3), uint(S3), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    } else if (4 < K_ACT && rcb == ((uint(C4) << 5u) | uint(R4))) {
        active_sk = UtqMrDecProjSlot<(4 < K_ACT), uint(C4), uint(R4), uint(S4), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    } else if (5 < K_ACT && rcb == ((uint(C5) << 5u) | uint(R5))) {
        active_sk = UtqMrDecProjSlot<(5 < K_ACT), uint(C5), uint(R5), uint(S5), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    } else if (6 < K_ACT && rcb == ((uint(C6) << 5u) | uint(R6))) {
        active_sk = UtqMrDecProjSlot<(6 < K_ACT), uint(C6), uint(R6), uint(S6), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    } else if (7 < K_ACT && rcb == ((uint(C7) << 5u) | uint(R7))) {
        active_sk = UtqMrDecProjSlot<(7 < K_ACT), uint(C7), uint(R7), uint(S7), NTHREADS, USE_HALF>::run(
            x_in, su_in, w_flat, w_off, lut_all, s_lut, rt, n_rt, pad_K, orig_K, tid, sg, lane, acc);
    }

    s_red[sg * 32u + lane] = acc[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && row < orig_N) {
        if (active_sk == 0u) {
            out[ulong(slot) * ulong(orig_N) + ulong(row)] = OutT(NAN);
            return;
        }
        float v = 0.0f;
        for (uint i = 0u; i < active_sk; ++i) v += s_red[i * 32u + lane];
        v *= s_row[ulong(e) * ulong(pad_N) + ulong(row)];
        if (HAS_BIAS != 0) v += bias[ulong(e) * ulong(orig_N) + ulong(row)];
        out[ulong(slot) * ulong(orig_N) + ulong(row)] = OutT(v);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MULTI_DEC_PROJ_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_MULTI_PRE_SRC ===
    constexpr uint BM = 32u;
    constexpr uint BN = (GU != 0) ? 64u : 128u;
    constexpr uint LD = 72u;

    const uint num_e   = params[0];
    const uint pad_K   = params[1];
    const uint pad_N   = params[2];
    const uint orig_N  = params[3];
    const uint max_t   = params[4];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t_idx = threadgroup_position_in_grid.y;
    if (t_idx >= max_t) return;

    const uint e     = tiles[t_idx * 4u + 0u];
    const uint start = tiles[t_idx * 4u + 1u];
    const uint rows  = tiles[t_idx * 4u + 2u];
    if (rows == 0u) return;

    const uint n0   = threadgroup_position_in_grid.x * BN;
    const uint n_rt = pad_N >> 5;
    if (e >= num_e) {
        for (uint j = tid; j < rows * BN; j += 128u) {
            const uint col = j % BN;
            const uint n = n0 + col;
            if (n < orig_N) {
                const uint s = start + (j / BN);
                const uint dst_row = (OUT_SCATTER != 0) ? order[s] : s;
                out[ulong(dst_row) * ulong(orig_N) + ulong(n)] = OutT(0);
            }
        }
        return;
    }

    const uint rcb   = uint(e_rate_cb[e]);
    const uint rt    = (n0 >> 5) + ((GU != 0) ? (sg & 1u) : sg);
    const bool rt_ok = (rt < n_rt);
    const bool is_up = (GU != 0) && (sg >= 2u);
    const device uint* w_exp = (is_up ? wu_flat : wg_flat) + ulong(is_up ? u_word_off[e] : g_word_off[e]);
    const uint n_grp = pad_K >> 6;
    const ulong rt_grp_base = ulong(rt) * ulong(n_grp);

    alignas(16) threadgroup half s_lut[1024];
    alignas(16) threadgroup half weights[128u * LD];
    alignas(16) threadgroup half a[BM * LD];

    using Buckets = UtqMrPreBuckets<K_ACT, C0, R0, C1, R1, C2, R2, C3, R3, C4, R4, C5, R5, C6, R6, C7, R7>;
    const bool matched = Buckets::load(rcb, lut_all, s_lut, tid);
    if (!matched) {
        for (uint j = tid; j < rows * BN; j += 128u) {
            const uint n = n0 + (j % BN);
            if (n < orig_N) {
                const uint s = start + (j / BN);
                const uint dst_row = (OUT_SCATTER != 0) ? order[s] : s;
                out[ulong(dst_row) * ulong(orig_N) + ulong(n)] = OutT(NAN);
            }
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint live = (rows + 7u) / 8u;
    simdgroup_float8x8 sums[4][4];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m * 8u >= rows) continue;
        #pragma unroll
        for (uint n = 0u; n < 4u; ++n) sums[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k = 0u; k < n_grp; ++k) {
        threadgroup half* dst = weights + tid * LD;
        if (rt_ok) {
            const ulong gi = rt_grp_base + ulong(k);
            Buckets::unpack(rcb, w_exp, gi, s_lut, dst, lane);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 64u; j += 4u) *reinterpret_cast<threadgroup half4*>(dst + j) = half4(0.0h);
        }
        #pragma unroll
        for (uint r = tid >> 3; r < BM; r += 16u) {
            if (r >= live * 8u) continue;
            const uint c = (tid & 7u) * 8u;
            const uint src = (r < rows) ? ((USE_TOK_ORDER != 0) ? tok_order[start + r] : (start + r)) : 0u;
            *reinterpret_cast<threadgroup uint4*>(a + r * LD + c) = (r < rows)
                ? *reinterpret_cast<const device uint4*>(x + ulong(src) * ulong(pad_K) + ulong(k * 64u + c))
                : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // One uniform branch per K group keeps the inner MMA loops fully unrolled.
        if (live == 1u) utq_mr_mma<1, LD>(a, weights, sg, sums);
        else if (live == 2u) utq_mr_mma<2, LD>(a, weights, sg, sums);
        else if (live == 3u) utq_mr_mma<3, LD>(a, weights, sg, sums);
        else utq_mr_mma<4, LD>(a, weights, sg, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tmp = reinterpret_cast<threadgroup float*>(weights);
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m * 8u >= rows) continue;
        #pragma unroll
        for (uint n = 0u; n < 4u; ++n) simdgroup_store(sums[m][n], tmp + m * 8u * 128u + sg * 32u + n * 8u, 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float lim  = as_type<float>(uint(ACT_LIM_U32));
    const float beta = as_type<float>(uint(ACT_BETA_U32));
    for (uint i = tid; i < rows * BN; i += 128u) {
        const uint r_i = i / BN;
        const uint col = i % BN;
        const uint n   = n0 + col;
        if (n >= orig_N) continue;
        const uint s   = start + r_i;
        const uint p   = r_i * 128u + col;
        const ulong sr_j = ulong(e) * ulong(pad_N) + ulong(n);
        const float xsc  = x_scale[(USE_TOK_ORDER != 0) ? tok_order[s] : s];
        float v = (tmp[p] * xsc) * gs_row[sr_j];
        if (HAS_BIAS != 0) v += g_bias[ulong(e) * ulong(orig_N) + ulong(n)];
        const uint dst_row = (OUT_SCATTER != 0) ? order[s] : s;
        if (GU != 0) {
            float u = (tmp[p + 64u] * xsc) * us_row[sr_j];
            if (HAS_BIAS != 0) u += u_bias[ulong(e) * ulong(orig_N) + ulong(n)];
            out[ulong(dst_row) * ulong(orig_N) + ulong(n)] = OutT(utq_apply_act(v, u, uint(ACT_MODE), lim, beta));
        } else {
            out[ulong(dst_row) * ulong(orig_N) + ulong(n)] = OutT(v);
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_MULTI_PRE_SRC ===
