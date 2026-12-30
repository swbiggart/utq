// SPDX-License-Identifier: Apache-2.0
// Apple Silicon M5+ Metal 4 NAX INT8 activation prep and 1-SG Split-K W8A16 GEMM (MSL 4.0+).
// Adapted from TurboNAX (Copyright (c) 2026 David Tai, Apache-2.0); see NOTICE and THIRD_PARTY_NOTICES.md.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_PREP_I8_SRC ===
    const uint pad_K  = params[0];
    const uint orig_K = params[1];
    const uint M      = params[2];

    const uint blk  = threadgroup_position_in_grid.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row  = threadgroup_position_in_grid.y * 4u + sg;
    if (row >= M || blk >= (pad_K >> 7)) return;

    const uint k_base = blk * 128u + lane * 4u;
    const ulong x_row = ulong(row) * orig_K;
    float4 v;
    if (k_base + 4u <= orig_K) {
        if ((orig_K & 3u) == 0u) {
            v = utq_load4(x + x_row + k_base);
        } else {
            v = float4(
                float(x[x_row + k_base]),
                float(x[x_row + k_base + 1u]),
                float(x[x_row + k_base + 2u]),
                float(x[x_row + k_base + 3u]));
        }
    } else {
        v = float4(
            (k_base + 0u < orig_K) ? float(x[x_row + k_base + 0u]) : 0.0f,
            (k_base + 1u < orig_K) ? float(x[x_row + k_base + 1u]) : 0.0f,
            (k_base + 2u < orig_K) ? float(x[x_row + k_base + 2u]) : 0.0f,
            (k_base + 3u < orig_K) ? float(x[x_row + k_base + 3u]) : 0.0f);
    }

    utq_apply_su4(v, s_u, blk, lane);
    utq_fwht128(v, lane);

    const bool has_nonfinite = simd_any(
        utq_is_nan_f32(v.x) || utq_is_nan_f32(v.y) || utq_is_nan_f32(v.z) || utq_is_nan_f32(v.w) ||
        utq_is_inf_f32(v.x) || utq_is_inf_f32(v.y) || utq_is_inf_f32(v.z) || utq_is_inf_f32(v.w));
    const float4 av        = abs(v);
    const float  amax      = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    const bool   finite_nz = !has_nonfinite && (amax > 1e-35f);
    const float  sc        = has_nonfinite ? as_type<float>(0x7FC00000u)
                                           : (finite_nz ? (amax * UTQ_I8_SC_INV) : 0.0f);
    const float  inv       = finite_nz ? (127.0f / amax) : 0.0f;
    const float4 q         = has_nonfinite ? float4(1.0f)
                                           : (finite_nz ? clamp(rint(v * inv), -127.0f, 127.0f) : float4(0.0f));
    *reinterpret_cast<device char4*>(q_x + ulong(row) * pad_K + k_base) =
        char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w));
    if (lane == 0u) {
        s_x[ulong(blk) * M + row] = sc;
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_PREP_I8_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_W8A16_SK_SRC ===
    constexpr uint SHIFT       = (CB_ID == 0) ? 25u : ((CB_ID == 1) ? 23u : 22u);
    constexpr uint LUT_SZ      = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    constexpr uint nwords      = 4u * uint(RATE_X2);
    constexpr uint nvec4       = 4u * uint(RATE_X2);
    constexpr uint k_even      = uint(RATE_X2) >> 1;
    constexpr uint k_odd       = (uint(RATE_X2) + 1u) >> 1;
    constexpr bool TWO_WORD    = (RATE_X2 == 2 || RATE_X2 == 3 || RATE_X2 == 4 || RATE_X2 == 5 || RATE_X2 == 6 || RATE_X2 == 8);
    constexpr bool NONZERO_OFF = (RATE_X2 != 9);
    constexpr uint NTHREADS    = uint(KS_TG) * 32u;
    // Apple M5 NAX minimum hardware tile is 16x16, so BM=8, BN=32 still has cooperative capacity 16
    constexpr int  CAP         = (BM < 16) ? 16 : BM;
    constexpr uint RED_SLOTS   = (uint(KS_TG) > 1u) ? (uint(KS_TG) - 1u) : 1u;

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
    alignas(16) threadgroup uint   s_tw[uint(KS_TG) * 4u * nwords];
    alignas(16) threadgroup int8_t s_W[uint(KS_TG) * 32u * 32u];
    threadgroup float s_red[RED_SLOTS * uint(CAP) * 32u];

    utq_load_lut_i8_tg<LUT_SZ, NTHREADS>(lut_i8, s_lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_cb   = pad_K >> 3;
    const uint n_cb4  = pad_K >> 5;
    const uint g4_per = (n_cb4 + uint(KS_TG) - 1u) / uint(KS_TG);
    const uint g4_0   = sg * g4_per;
    const uint g4_1   = min(g4_0 + g4_per, n_cb4);

    const uint b0   = 16u + 4u * lane * uint(RATE_X2) + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint rsh  = 31u - off;
    const uint i0   = (widx == 0u) ? (nwords - 1u) : (widx - 1u);
    const bool v1   = (RATE_X2 >= 5) || (widx < nwords);
    const bool v2   = (widx + 1u < nwords);
    const uint i1   = v1 ? widx : 0u;
    const uint i2   = v2 ? (widx + 1u) : 0u;

    threadgroup uint*   s_tw_sg = s_tw + sg * 4u * nwords;
    threadgroup uint4*  dst4    = reinterpret_cast<threadgroup uint4*>(s_tw_sg);
    threadgroup int8_t* s_W_sg  = s_W + sg * 1024u;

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

    if (g4_0 < g4_1) {
        const ulong w_base = ulong(rt) * ulong(n_cb) * nwords;
        uint4 pf0 = uint4(0u), pf1 = uint4(0u);
        UtqBurst4<nvec4>::load(utq_as_u4(words + w_base + ulong(g4_0 * 4u) * nwords), lane, pf0, pf1);

        for (uint g4 = g4_0; g4 < g4_1; ++g4) {
            UtqBurst4<nvec4>::store(dst4, lane, pf0, pf1);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (g4 + 1u < g4_1) {
                UtqBurst4<nvec4>::load(
                    utq_as_u4(words + w_base + ulong((g4 + 1u) * 4u) * nwords), lane, pf0, pf1);
            }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const threadgroup uint* tw = s_tw_sg + t * nwords;
                const uint t0   = tw[i0];
                const uint t1   = v1 ? tw[i1] : 0u;
                const uint lo32 = UtqFunnelR<NONZERO_OFF>::run(t0, t1, off, rsh);
                const uint high = UtqHi32Tg<TWO_WORD, NONZERO_OFF>::build(tw, i2, v2, t1, off, rsh);
                const ulong hi32 = utq_upper_bits<RATE_X2>(tw, widx, off, high);
                const char4 c0 = char4(
                    s_lut[(utq_ext16<0u>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
                const char4 c1 = char4(
                    s_lut[(utq_ext16<2u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<2u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<3u * uint(RATE_X2)>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT],
                    s_lut[(utq_ext16<3u * uint(RATE_X2) + k_odd>(lo32, hi32) * UTQ_MUL_CONST) >> SHIFT]);
                *reinterpret_cast<threadgroup char4*>(s_W_sg + lane * 32u + t * 8u)      = c0;
                *reinterpret_cast<threadgroup char4*>(s_W_sg + lane * 32u + t * 8u + 4u) = c1;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.template slice<32, BM>(int(g4 * 32u), 0);
            if (g4 == g4_0) op_m.run(sA, tW, acc);
            else            op_a.run(sA, tW, acc);
            if (g4 + 1u < g4_1) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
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
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_W8A16_SK_SRC ===
