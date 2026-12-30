// SPDX-License-Identifier: Apache-2.0
// Apple Silicon M5+ Metal 4 NAX fused B128F/RF INT8 GEMM, INT8 dequant, and two-stage GEMM (MSL 4.0+).
// Adapted from TurboNAX (Copyright (c) 2026 David Tai, Apache-2.0); see NOTICE and THIRD_PARTY_NOTICES.md.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_FUSED_I8_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ      = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint nvec4       = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);
    constexpr int  FB          = 128;
    constexpr int  BN          = 64;
    constexpr int  NT          = NSG * 32;
    constexpr int  CAP         = (BM * BN) / NT;
    constexpr int  LD          = 128;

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

    const int  m0   = tm * BM;
    const int  n0   = tn * BN;
    const int  rows = min(BM, M - m0);
    const int  cols = min(BN, N - n0);
    const int  NB   = K / FB;
    const uint n_cb = uint(K >> 3);
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid  = sg * 32u + lane;

    alignas(16) threadgroup int8_t s_lut[LUT_SZ];
    alignas(16) threadgroup uint   s_tw[uint(NSG) * 4u * nwords];
    alignas(16) threadgroup int8_t s_W[BN * LD];
    alignas(16) threadgroup float  s_as[BM];

    utq_load_lut_i8_tg<LUT_SZ, uint(NT)>(lut_i8, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0   = 16u + 4u * lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    threadgroup uint*  s_tw_sg = s_tw + sg * 4u * nwords;
    threadgroup uint4* dst4    = reinterpret_cast<threadgroup uint4*>(s_tw_sg);

    // NSG == 8 -> 2 row-tiles (BN=64) x 4 K-bursts (128 cols) = 8 bursts (1 per SG)
    const uint  rti         = sg >> 2;
    const uint  g4          = sg & 3u;
    const uint  rt          = (uint(n0) >> 5) + rti;
    const bool  rt_valid    = (rt < used_rt);
    const ulong rt_base_off = ulong(rt) * ulong(n_cb) * nwords;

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
        const uint row_local = rti * 32u + lane;
        #pragma clang loop unroll(full)
        for (uint t_i = 0u; t_i < 4u; ++t_i) {
            const uint k_local = (g4 * 4u + t_i) * 8u;
            *reinterpret_cast<threadgroup char4*>(s_W + row_local * uint(LD) + k_local)      = char4(0);
            *reinterpret_cast<threadgroup char4*>(s_W + row_local * uint(LD) + k_local + 4u) = char4(0);
        }
    }

    for (int blk = 0; blk < NB; ++blk) {
        if (int(tid) < BM) {
            s_as[tid] = (int(tid) < rows) ? s_x[size_t(blk) * size_t(M) + size_t(m0 + int(tid))] : 0.0f;
        }
        if (rt_valid) {
            const ulong w_off = rt_base_off + ulong(uint(blk) * 16u + g4 * 4u) * nwords;
            UtqBurst4<nvec4>::copy(utq_as_u4(words + w_off), dst4, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint t_i = 0u; t_i < 4u; ++t_i) {
                const threadgroup uint* tw = s_tw_sg + t_i * nwords;
                const uint t0   = tw[i0];
                const uint t1   = v1 ? tw[i1] : 0u;
                const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
                const uint high = UtqHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
                const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);
                const char4 cc0 = char4(
                    s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
                const char4 cc1 = char4(
                    s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
                const uint row_local = rti * 32u + lane;
                const uint k_local   = (g4 * 4u + t_i) * 8u;
                *reinterpret_cast<threadgroup char4*>(s_W + row_local * uint(LD) + k_local)      = cc0;
                *reinterpret_cast<threadgroup char4*>(s_W + row_local * uint(LD) + k_local + 4u) = cc1;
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_FUSED_I8_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_DEQUANT_I8_SRC ===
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
    const uint g4       = threadgroup_position_in_grid.y * 4u + sg;
    if (local_rt >= rt_cnt || g4 >= (pad_K >> 5)) return;

    alignas(16) threadgroup int8_t s_lut[LUT_SZ];
    alignas(16) threadgroup uint   s_tw[4u * 4u * nwords];
    alignas(16) threadgroup int8_t s_tile[4u * 32u * LD];

    utq_load_lut_i8_tg<LUT_SZ, 128u>(lut_i8, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint  rt        = rt0 + local_rt;
    const uint  n_cb      = pad_K >> 3;
    const ulong w_blk_off = (ulong(rt) * ulong(n_cb) + ulong(g4 * 4u)) * nwords;

    threadgroup uint*   s_tw_sg   = s_tw + sg * 4u * nwords;
    threadgroup int8_t* s_tile_sg = s_tile + sg * 32u * LD;
    UtqBurst4<nvec4>::copy(utq_as_u4(words + w_blk_off), reinterpret_cast<threadgroup uint4*>(s_tw_sg), lane);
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

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const threadgroup uint* tw = s_tw_sg + t * nwords;
        const uint t0   = tw[i0];
        const uint t1   = v1 ? tw[i1] : 0u;
        const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
        const uint high = UtqHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
        const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);
        const char4 w0 = char4(
            s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        const char4 w1 = char4(
            s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
            s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
        *reinterpret_cast<threadgroup char4*>(s_tile_sg + lane * LD + t * 8u)      = w0;
        *reinterpret_cast<threadgroup char4*>(s_tile_sg + lane * LD + t * 8u + 4u) = w1;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes burst-store 16 rows x 2 (uint4 = 16 bytes = 16 cols) across 2 steps (100% coalesced)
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_DEQUANT_I8_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_B128_GEMM_SRC ===
    const int M       = int(params[0]);
    const int N       = int(params[1]);
    const int K       = int(params[2]);
    const int row0_sr = int(params[3]);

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
    int tm, tn;
    if (ORDER2D != 0) {
        const int GC     = min(1 << SWZ, TN);
        const int full_n = band_h * ((TN / GC) * GC);
        int tn_base, w_;
        if (t_band < full_n) {
            tn_base = (t_band / (band_h * GC)) * GC;
            w_      = t_band % (band_h * GC);
        } else {
            tn_base = (TN / GC) * GC;
            w_      = t_band - full_n;
        }
        tm = tm_base + (w_ % band_h);
        tn = tn_base + (w_ / band_h);
    } else {
        tm = tm_base + (t_band % band_h);
        tn = t_band / band_h;
    }

    const int m0   = tm * BM;
    const int n0   = tn * BN;
    const int rows = min(BM, M - m0);
    const int cols = min(BN, N - n0);

    constexpr int FB   = 128;
    constexpr int NT   = NSG * 32;
    constexpr int CAP  = (BM * BN) / NT;
    constexpr int SG_B = 8;
    const int     NB   = K / FB;
    const int     tid  = int(simdgroup_index_in_threadgroup) * 32 + int(thread_index_in_simdgroup);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(q_x) + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(K, rows),
        array<int32_t, 2>({1, K}));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device int8_t*>(w_i8) + size_t(n0) * size_t(K),
        dextents<int32_t, 2>(K, cols),
        array<int32_t, 2>({1, K}));

    constexpr auto desc = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto a0 = tA.template slice<FB, BM>(0, 0);
    auto b0 = tB.template slice<FB, BN>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

    bool over = false;
    const ulong hm       = utq_held_mask<CAP>(c0, over);
    const bool  all_held = (hm == UtqFullMask<CAP>::value);

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < short(CAP); ++i) acc[i] = 0.0f;

    threadgroup float sx[SG_B][BM];
    for (int g0 = 0; g0 < NB; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, NB - g0);
        for (int idx = tid; idx < cnt * BM; idx += NT) {
            const int b = idx / BM;
            const int r = idx % BM;
            sx[b][r] = (r < rows) ? s_x[size_t(g0 + b) * size_t(M) + size_t(m0 + r)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < cnt; ++b) {
            const int g = g0 + b;
            auto sa = tA.template slice<FB, BM>(g * FB, 0);
            auto sb = tB.template slice<FB, BN>(g * FB, 0);
            op.run(sa, sb, c0);
            const threadgroup float* sxb = sx[b];
            if (all_held) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < short(CAP); ++i) {
                    const int r = int(c0.get_multidimensional_index(i)[1]);
                    acc[i] = metal::fma(float(c0[i]), sxb[r], acc[i]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (short i = 0; i < short(CAP); ++i) {
                    if (((hm >> uint(i)) & 1ul) != 0ul) {
                        const int r = int(c0.get_multidimensional_index(i)[1]);
                        acc[i] = metal::fma(float(c0[i]), sxb[r], acc[i]);
                    }
                }
            }
        }
    }

    auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), OutT>();
    if (over) {
        const int cap_out = int(dT.get_capacity());
        for (int i = 0; i < cap_out; ++i) {
            if (dT.is_valid_element(i)) dT[i] = OutT(NAN);
        }
    } else if (all_held) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            const int c = int(dT.get_multidimensional_index(i)[0]);
            dT[i] = OutT(acc[i] * s_row[row0_sr + min(n0 + c, N - 1)]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < short(CAP); ++i) {
            if (((hm >> uint(i)) & 1ul) != 0ul) {
                const int c = int(dT.get_multidimensional_index(i)[0]);
                dT[i] = OutT(acc[i] * s_row[row0_sr + min(n0 + c, N - 1)]);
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_B128_GEMM_SRC ===
