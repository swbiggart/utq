// SPDX-License-Identifier: Apache-2.0
// Apple Silicon M5+ Metal 4 NAX lane-major W8A16 Split-K, fused B128F INT8 GEMM & INT8 dequant (MSL 4.0+).
// Adapted from TurboNAX (Copyright (c) 2026 David Tai, Apache-2.0); see NOTICE and THIRD_PARTY_NOTICES.md.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_W8A16_SK_LM_SRC ===
    constexpr uint SHIFT      = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint R          = uint(RATE_X2);
    constexpr uint grp_stride = 32u * R;
    constexpr uint NTHREADS   = uint(KS_TG) * 32u;
    constexpr int  CAP        = (BM < 16) ? 16 : BM;
    constexpr uint RED_SLOTS  = (uint(KS_TG) > 1u) ? (uint(KS_TG) - 1u) : 1u;

    const uint M       = params[0];
    const uint orig_N  = params[1];
    const uint pad_K   = params[2];
    const uint used_rt = params[3];

    const uint rt = threadgroup_position_in_grid.x;
    const uint tm = threadgroup_position_in_grid.y;
    const uint m0 = tm * uint(BM);
    if (rt >= used_rt || m0 >= M) return;

    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid  = sg * 32u + lane;
    const int  rows = int(min(uint(BM), M - m0));
    const uint n0   = rt * 32u;

    alignas(16) threadgroup int8_t s_lut[LUT_SZ];
    alignas(16) threadgroup int8_t s_W[uint(KS_TG) * 32u * 32u];
    threadgroup float s_red[RED_SLOTS * uint(CAP) * 32u];

    utq_load_lut_i8_tg<LUT_SZ, NTHREADS>(lut_i8, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_grp   = pad_K >> 6;
    const uint grp_per = (n_grp + uint(KS_TG) - 1u) / uint(KS_TG);
    const uint grp0    = sg * grp_per;
    const uint grp1    = min(grp0 + grp_per, n_grp);

    threadgroup int8_t* s_W_sg = s_W + sg * 1024u;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(x_rot) + size_t(m0) * size_t(pad_K),
        dextents<int32_t, 2>(int(pad_K), rows),
        array<int32_t, 2>({1, int(pad_K)}));
    tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline> tW(
        s_W_sg, extents<int, 32, 32>(), array<int, 2>({1, 32}));

    constexpr auto desc_m = matmul2d_descriptor(BM, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_a = matmul2d_descriptor(BM, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_m, execution_simdgroup> op_m;
    matmul2d<desc_a, execution_simdgroup> op_a;
    auto a0  = tA.template slice<32, BM>(0, 0);
    auto acc = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(tW), float>();

    bool over = false;
    const ulong hm = utq_held_mask<CAP>(acc, over);
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) {
        if (((hm >> uint(i)) & 1ul) != 0ul) acc[i] = 0.0f;
    }

    if (grp0 < grp1) {
        const device uint* w_base = words + ulong(rt) * ulong(n_grp) * ulong(grp_stride);
        #define UTQ_LM_W8_STORE(T_IDX, LOCAL_T) \
            { \
                uint st[8]; \
                utq_lm_tile_states<R, (T_IDX)>(W, lane, st); \
                const char4 c0 = char4( \
                    s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT], \
                    s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT], \
                    s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT], \
                    s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT]); \
                const char4 c1 = char4( \
                    s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT], \
                    s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT], \
                    s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT], \
                    s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT]); \
                *reinterpret_cast<threadgroup char4*>(s_W_sg + lane * 32u + (LOCAL_T) * 8u)      = c0; \
                *reinterpret_cast<threadgroup char4*>(s_W_sg + lane * 32u + (LOCAL_T) * 8u + 4u) = c1; \
            }
        for (uint grp = grp0; grp < grp1; ++grp) {
            const device uint* gp = w_base + ulong(grp) * ulong(grp_stride);
            uint W[R];
            #pragma unroll
            for (uint p = 0u; p < R; ++p) W[p] = gp[p * 32u + lane];

            UTQ_LM_W8_STORE(0u, 0u)
            UTQ_LM_W8_STORE(1u, 1u)
            UTQ_LM_W8_STORE(2u, 2u)
            UTQ_LM_W8_STORE(3u, 3u)
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sA0 = tA.template slice<32, BM>(int(grp * 64u), 0);
            if (grp == grp0) op_m.run(sA0, tW, acc);
            else             op_a.run(sA0, tW, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            UTQ_LM_W8_STORE(4u, 0u)
            UTQ_LM_W8_STORE(5u, 1u)
            UTQ_LM_W8_STORE(6u, 2u)
            UTQ_LM_W8_STORE(7u, 3u)
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sA1 = tA.template slice<32, BM>(int(grp * 64u + 32u), 0);
            op_a.run(sA1, tW, acc);
            if (grp + 1u < grp1) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        #undef UTQ_LM_W8_STORE
    }

    if (uint(KS_TG) > 1u) {
        if (sg > 0u) {
            const uint base = (sg - 1u) * uint(CAP) * 32u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    s_red[base + uint(i) * 32u + lane] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        #pragma clang loop unroll(full)
        for (uint s = 1u; s < uint(KS_TG); ++s) {
            const uint base = (s - 1u) * uint(CAP) * 32u;
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    acc[i] += s_red[base + uint(i) * 32u + lane];
                }
            }
        }
    }

    if (over) {
        const int cap_out = int(acc.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (acc.is_valid_element(i)) {
                const auto idx = acc.get_multidimensional_index(i);
                const uint m = m0 + uint(idx[1]);
                const uint n = n0 + uint(idx[0]);
                if (m < M && n < orig_N) y[ulong(m) * orig_N + n] = OutT(NAN);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                const auto idx = acc.get_multidimensional_index(i);
                const uint m = m0 + uint(idx[1]);
                const uint n = n0 + uint(idx[0]);
                if (m < M && n < orig_N) {
                    y[ulong(m) * orig_N + n] = OutT(acc[i] * (1.0f / 128.0f) * s_row[n]);
                }
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_W8A16_SK_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_FUSED_I8_LM_SRC ===
    constexpr uint SHIFT      = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ     = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint R          = uint(RATE_X2);
    constexpr uint grp_stride = 32u * R;
    constexpr int  FB         = 128;
    constexpr int  BN         = 64;
    constexpr int  NT         = NSG * 32;
    constexpr int  CAP        = (BM * BN) / NT;
    constexpr int  LD         = 128;

    const int  M       = int(params[0]);
    const int  N       = int(params[1]);
    const int  K       = int(params[2]);
    const uint used_rt = params[3];

    const int TN  = (N + BN - 1) / BN;
    const int TM  = (M + BM - 1) / BM;
    const int GRP = min(1 << SWZ, TM);
    const int t   = int(threadgroup_position_in_grid.x);
    if (t >= TM * TN) return;
    const int full_m = (TM / GRP) * GRP * TN;
    int tm_base, band_h, t_band;
    if (t < full_m) {
        tm_base = (t / (GRP * TN)) * GRP;
        band_h  = GRP;
        t_band  = t % (GRP * TN);
    } else {
        tm_base = (TM / GRP) * GRP;
        band_h  = TM - tm_base;
        t_band  = t - full_m;
    }
    const int tm = tm_base + (t_band % band_h);
    const int tn = t_band / band_h;

    const int  m0    = tm * BM;
    const int  n0    = tn * BN;
    const int  rows  = min(BM, M - m0);
    const int  cols  = min(BN, N - n0);
    const int  NB    = K / FB;
    const uint n_grp = uint(K >> 6);
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;
    const uint tid   = sg * 32u + lane;

    alignas(16) threadgroup int8_t s_lut[LUT_SZ];
    alignas(16) threadgroup int8_t s_W[BN * LD];
    alignas(16) threadgroup float  s_as[BM];

    utq_load_lut_i8_tg<LUT_SZ, uint(NT)>(lut_i8, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NSG == 8 -> 2 row-tiles (BN=64) x 2 8-tile groups (128 cols) x 2 halves = 8 SGs
    const uint  rti         = sg >> 2;
    const uint  grp_off     = (sg >> 1) & 1u;
    const uint  half_id     = sg & 1u;
    const uint  rt          = (uint(n0) >> 5) + rti;
    const bool  rt_valid    = (rt < used_rt);
    const ulong rt_base_off = ulong(rt) * ulong(n_grp) * ulong(grp_stride);
    const uint  row_local   = rti * 32u + lane;
    threadgroup int8_t* s_W_row = s_W + row_local * uint(LD);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(q_x) + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(K, rows),
        array<int32_t, 2>({1, K}));
    tensor<threadgroup int8_t, extents<int, 128, 64>, tensor_inline> tW(
        s_W, extents<int, 128, 64>(), array<int, 2>({1, LD}));

    constexpr auto desc = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto a0 = tA.template slice<FB, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tW), int32_t>();

    bool over = false;
    const ulong hm       = utq_held_mask<CAP>(c0, over);
    const bool  all_held = (hm == UtqFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    if (!rt_valid) {
        const uint k_base = (grp_off * 8u + half_id * 4u) * 8u;
        #pragma clang loop unroll(full)
        for (uint t_i = 0u; t_i < 4u; ++t_i) {
            *reinterpret_cast<threadgroup char4*>(s_W_row + k_base + t_i * 8u)      = char4(0);
            *reinterpret_cast<threadgroup char4*>(s_W_row + k_base + t_i * 8u + 4u) = char4(0);
        }
    }

    #define UTQ_LM_FI8_STORE(T_IDX) \
        { \
            uint st[8]; \
            utq_lm_tile_states<R, (T_IDX)>(W, lane, st); \
            const char4 cc0 = char4( \
                s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT]); \
            const char4 cc1 = char4( \
                s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT]); \
            const uint k_local = (grp_off * 8u + (T_IDX)) * 8u; \
            *reinterpret_cast<threadgroup char4*>(s_W_row + k_local)      = cc0; \
            *reinterpret_cast<threadgroup char4*>(s_W_row + k_local + 4u) = cc1; \
        }

    for (int blk = 0; blk < NB; ++blk) {
        if (int(tid) < BM) {
            s_as[tid] = (int(tid) < rows) ? s_x[size_t(blk) * size_t(M) + size_t(m0 + int(tid))] : 0.0f;
        }
        if (rt_valid) {
            const device uint* gp = words + rt_base_off + ulong(uint(blk) * 2u + grp_off) * ulong(grp_stride);
            uint W[R];
            #pragma unroll
            for (uint p = 0u; p < R; ++p) W[p] = gp[p * 32u + lane];
            if (half_id == 0u) {
                UTQ_LM_FI8_STORE(0u)
                UTQ_LM_FI8_STORE(1u)
                UTQ_LM_FI8_STORE(2u)
                UTQ_LM_FI8_STORE(3u)
            } else {
                UTQ_LM_FI8_STORE(4u)
                UTQ_LM_FI8_STORE(5u)
                UTQ_LM_FI8_STORE(6u)
                UTQ_LM_FI8_STORE(7u)
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.template slice<FB, BM>(blk * FB, 0);
        op.run(sA, tW, c0);
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                const int r = int(c0.get_multidimensional_index(i)[1]);
                acc[i] = metal::fma(float(c0[i]), s_as[r], acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < short(CAP); ++i) {
                if (((hm >> uint(i)) & 1ul) != 0ul) {
                    const int r = int(c0.get_multidimensional_index(i)[1]);
                    acc[i] = metal::fma(float(c0[i]), s_as[r], acc[i]);
                }
            }
        }
        if (blk + 1 < NB) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #undef UTQ_LM_FI8_STORE

    auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tW), OutT>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = OutT(NAN);
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            const int c = int(dT.get_multidimensional_index(i)[0]);
            dT[i] = OutT(acc[i] * s_row[min(n0 + c, N - 1)]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                const int c = int(dT.get_multidimensional_index(i)[0]);
                dT[i] = OutT(acc[i] * s_row[min(n0 + c, N - 1)]);
            }
        }
    }
    if (rows == BM && cols == BN) {
        tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(
            const_cast<device OutT*>(y) + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(BN, BM),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) {
                const auto idx = dT.get_multidimensional_index(i);
                const int m = m0 + int(idx[1]);
                const int n = n0 + int(idx[0]);
                if (m < M && n < N) y[size_t(m) * size_t(N) + size_t(n)] = dT[i];
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_FUSED_I8_LM_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_DEQUANT_I8_LM_SRC ===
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
    const uint blk      = threadgroup_position_in_grid.y;
    const uint g4       = blk * 4u + sg;
    if (local_rt >= rt_cnt || g4 >= (pad_K >> 5)) return;

    alignas(16) threadgroup int8_t s_lut[LUT_SZ];
    alignas(16) threadgroup int8_t s_tile[4u * 32u * LD];

    utq_load_lut_i8_tg<LUT_SZ, 128u>(lut_i8, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rt      = rt0 + local_rt;
    const uint n_grp   = pad_K >> 6;
    const uint grp_off = sg >> 1;
    const uint half_id = sg & 1u;
    const device uint* gp = words + (ulong(rt) * ulong(n_grp) + ulong(blk * 2u + grp_off)) * ulong(grp_stride);
    threadgroup int8_t* s_tile_sg = s_tile + sg * 32u * LD;

    uint W[R];
    #pragma unroll
    for (uint p = 0u; p < R; ++p) W[p] = gp[p * 32u + lane];

    #define UTQ_LM_DQI8_TILE(T_IDX, LOCAL_T) \
        { \
            uint st[8]; \
            utq_lm_tile_states<R, (T_IDX)>(W, lane, st); \
            const char4 w0 = char4( \
                s_lut[(st[0] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[1] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[2] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[3] * UTQ_MUL_CONST) >> SHIFT]); \
            const char4 w1 = char4( \
                s_lut[(st[4] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[5] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[6] * UTQ_MUL_CONST) >> SHIFT], \
                s_lut[(st[7] * UTQ_MUL_CONST) >> SHIFT]); \
            *reinterpret_cast<threadgroup char4*>(s_tile_sg + lane * LD + (LOCAL_T) * 8u)      = w0; \
            *reinterpret_cast<threadgroup char4*>(s_tile_sg + lane * LD + (LOCAL_T) * 8u + 4u) = w1; \
        }
    if (half_id == 0u) {
        UTQ_LM_DQI8_TILE(0u, 0u)
        UTQ_LM_DQI8_TILE(1u, 1u)
        UTQ_LM_DQI8_TILE(2u, 2u)
        UTQ_LM_DQI8_TILE(3u, 3u)
    } else {
        UTQ_LM_DQI8_TILE(4u, 0u)
        UTQ_LM_DQI8_TILE(5u, 1u)
        UTQ_LM_DQI8_TILE(6u, 2u)
        UTQ_LM_DQI8_TILE(7u, 3u)
    }
    #undef UTQ_LM_DQI8_TILE
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0    = rt0 * 32u;
    const uint tile_r0 = rt * 32u;
    const uint sub_r   = lane >> 1;
    const uint sub_c   = (lane & 1u) * 16u;
    const uint k_col   = g4 * 32u + sub_c;
    #pragma clang loop unroll(full)
    for (uint rb = 0u; rb < 32u; rb += 16u) {
        const uint r          = rb + sub_r;
        const uint global_row = tile_r0 + r;
        if (global_row < orig_N) {
            const threadgroup char4* src = reinterpret_cast<const threadgroup char4*>(s_tile_sg + r * LD + sub_c);
            const uint4 packed = uint4(
                as_type<uint>(src[0]), as_type<uint>(src[1]),
                as_type<uint>(src[2]), as_type<uint>(src[3]));
            *reinterpret_cast<device uint4*>(out + ulong(global_row - row0) * pad_K + k_col) = packed;
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_DEQUANT_I8_LM_SRC ===
