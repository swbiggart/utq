// SPDX-License-Identifier: Apache-2.0
// Apple Silicon M5+ Metal 4 NAX (mpp::tensor_ops::matmul2d) grouped MoE prefill.
// Zero-wire FP16-operand / FP32-accumulate grouped GEMM (BM=64, NSG=4, LD=68)
// with direct device tA reads and 2D L2 tile swizzle for single-rate
// UTQMLXSwitchGLU (K=1), DualRate (K=2), and MultiRate (K=2..8).
// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_MOE_HEADER ===
template<uint C, uint R, uint T>
inline void utq_nax_store8(thread const uint* w, const threadgroup half* lut, threadgroup half* dst, uint lane) {
    constexpr uint SHIFT = (C == 0u) ? 25u : ((C == 1u) ? 23u : 22u);
    uint states[8];
    utq_lm_tile_states<R, T>(w, lane, states);
    #pragma unroll
    for (uint j = 0; j < 8; j++)
        dst[8u * T + j] = lut[(states[j] * UTQ_MUL_CONST) >> SHIFT];
}

template<uint C, uint R>
inline void utq_nax_unpack64(const device uint* words, const threadgroup half* lut, threadgroup half* dst, uint lane) {
    uint w[R];
    #pragma unroll
    for (uint p = 0; p < R; p++) w[p] = words[p * 32u + lane];
    utq_nax_store8<C, R, 0>(w, lut, dst, lane);
    utq_nax_store8<C, R, 1>(w, lut, dst, lane);
    utq_nax_store8<C, R, 2>(w, lut, dst, lane);
    utq_nax_store8<C, R, 3>(w, lut, dst, lane);
    utq_nax_store8<C, R, 4>(w, lut, dst, lane);
    utq_nax_store8<C, R, 5>(w, lut, dst, lane);
    utq_nax_store8<C, R, 6>(w, lut, dst, lane);
    utq_nax_store8<C, R, 7>(w, lut, dst, lane);
}
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_MOE_HEADER ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_DUAL_TILES_SRC ===
    // One thread per expert (up to 512). Build BM=64 tiles + sentinel bucket num_e.
    const uint e = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint slots = params[0], capacity = params[1], num_e = params[2];
    threadgroup uint ends[512], sums[16];
    uint lo = 0u;
    if (e < num_e) {
        uint hi = slots;
        while (lo < hi) {
            const uint mid = lo + (hi - lo) / 2u;
            if (ids[mid] <= e) lo = mid + 1u;
            else hi = mid;
        }
        ends[e] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint start = (e > 0u && e < num_e) ? ends[e - 1u] : 0u;
    const uint count = e < num_e ? (lo - start + 63u) / 64u : 0u;
    uint offset = simd_prefix_exclusive_sum(count);
    if (lane == 31u) sums[sg] = offset + count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < sg; i++) offset += sums[i];
    auto dst = reinterpret_cast<device uint4*>(tiles);
    if (e < num_e) {
        for (; start < lo; start += 64u) dst[offset++] = uint4(e, start, min(64u, lo - start), 0u);
    }
    if (e + 1u == num_e) {
        for (; lo < slots; lo += 64u) dst[offset++] = uint4(num_e, lo, min(64u, slots - lo), 0u);
        for (; offset < capacity; offset++) dst[offset] = uint4(0u);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_DUAL_TILES_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_DUAL_PRE_SRC ===
    // Unified DualRate K=2 Metal 4 NAX grouped prefill (BM=64, NSG=4, LD=68).
    // GU=1: x is pre-gathered [slots, H] half; single matmul2d<64,128,64> computes
    //       64 gate + 64 up cols per TG, then fuses SwiGLU in weights[] scratch.
    // GU=0: x is [slots, I] half; single matmul2d<64,128,64> scatters via order[].
    constexpr uint BM = 64u, LD = 68u;
    constexpr uint N = GU ? uint(I) : uint(H), K = GU ? uint(H) : uint(I);
    constexpr uint BN = GU ? 64u : 128u, TN_TOT = N / BN;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tm_tot = params[0];
    const uint lin_t = threadgroup_position_in_grid.y * TN_TOT + threadgroup_position_in_grid.x;
    const uint grp_sz = min(8u, tm_tot);
    const uint full_m = (tm_tot / grp_sz) * grp_sz * TN_TOT;
    uint tile_idx, tn_idx;
    if (lin_t < full_m) {
        const uint tm_base = (lin_t / (grp_sz * TN_TOT)) * grp_sz;
        const uint t_band = lin_t % (grp_sz * TN_TOT);
        tile_idx = tm_base + (t_band % grp_sz);
        tn_idx = t_band / grp_sz;
    } else {
        const uint tm_base = (tm_tot / grp_sz) * grp_sz;
        const uint band_h = tm_tot - tm_base;
        const uint t_band = lin_t - full_m;
        tile_idx = tm_base + (t_band % band_h);
        tn_idx = t_band / band_h;
    }
    const uint tile = tile_idx * 4u;
    const uint rows = tiles[tile + 2u];
    if (!rows) return;
    const uint id = tiles[tile], start = tiles[tile + 1u];
    const uint n0 = tn_idx * BN;
    if (id >= uint(NUM_E)) {
        for (uint j = tid; j < rows * BN; j += 128u) {
            const uint s = start + j / BN;
            out[ulong(GU ? s : order[s]) * N + n0 + j % BN] = bfloat(0);
        }
        return;
    }
    const uint route = routes[id], e = route & 0xFFFFu;
    const bool hi = (route >> 16u) != 0u;
    const uint rt = n0 / 32u + (GU ? (sg % 2u) : sg);
    const ulong base = (ulong(e) * ulong(N / 32u) + ulong(rt)) * ulong(K / 64u);
    const device uint* w0 = (GU && sg >= 2u) ? u0 : g0;
    const device uint* w1 = (GU && sg >= 2u) ? u1 : g1;

    alignas(16) threadgroup half lut[1024];
    alignas(16) threadgroup half weights[128u * LD];
    if (hi) utq_load_lut_tg<(C1 == 0 ? 128 : (C1 == 1 ? 512 : 1024)), 128>(lut1, lut, tid);
    else    utq_load_lut_tg<(C0 == 0 ? 128 : (C0 == 1 ? 512 : 1024)), 128>(lut0, lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device half*>(x) + size_t(start) * size_t(K),
        dextents<int32_t, 2>(int(K), int(rows)),
        array<int32_t, 2>({1, int(K)}));
    tensor<threadgroup half, extents<int, 64, 128>, tensor_inline> tW(
        weights, extents<int, 64, 128>(), array<int, 2>({1, int(LD)}));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = tA.slice<64, int(BM)>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k = 0; k < K / 64u; ++k) {
        threadgroup half* dst = weights + tid * LD;
        if (hi) utq_nax_unpack64<C1, R1>(w1 + (base + ulong(k)) * 32ul * ulong(R1), lut, dst, lane);
        else    utq_nax_unpack64<C0, R0>(w0 + (base + ulong(k)) * 32ul * ulong(R0), lut, dst, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, int(BM)>(int(k * 64u), 0);
        op.run(sA, tW, acc);
        if (k + 1u < K / 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (GU) {
        // Reuse weights[] (17,408 B) as 32x128 float scratch (16,384 B) in 2 half-tile passes.
        threadgroup float* sm_f = reinterpret_cast<threadgroup float*>(weights);
        const device float* srg = (hi ? gs1 : gs0) + ulong(e) * ulong(N) + n0;
        const device float* sru = (hi ? us1 : us0) + ulong(e) * ulong(N) + n0;
        const float lim = as_type<float>(uint(ACT_LIM_U32));
        for (uint half_r = 0; half_r < 2u; ++half_r) {
            const uint r0 = half_r * 32u;
            if (r0 >= rows) break;
            const uint rlim = min(32u, rows - r0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    const uint nc = uint(idx[0]), mr = uint(idx[1]);
                    if (mr >= r0 && mr < r0 + rlim && nc < 128u) {
                        sm_f[(mr - r0) * 128u + nc] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < rlim * 64u; j += 128u) {
                const uint dr = j / 64u, nc = j % 64u;
                const uint s = start + r0 + dr;
                const float xsc = scale[order[s] / uint(TOPK)];
                const float v = (sm_f[dr * 128u + nc] * xsc) * srg[nc];
                const float u = (sm_f[dr * 128u + 64u + nc] * xsc) * sru[nc];
                out[ulong(s) * N + n0 + nc] = bfloat(utq_apply_act(v, u, uint(ACT_MODE), lim, 0.0f));
            }
        }
    } else {
        const device float* sr = (hi ? gs1 : gs0) + ulong(e) * ulong(N) + n0;
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint nc = uint(idx[0]), mr = uint(idx[1]);
                if (mr < rows && nc < 128u) {
                    const uint s = start + mr;
                    out[ulong(order[s]) * N + n0 + nc] = bfloat((acc[i] * scale[s]) * sr[nc]);
                }
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_DUAL_PRE_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_MOE_GU_SRC ===
    // Generic single-rate (K=1) lane-major Metal 4 NAX grouped MoE Gate+Up+Act prefill (BM=64, BN=64, LD=68).
    // params = [n_rt, orig_N, pad_N, pad_K, max_tiles, num_experts, act_mode, lim_u32, lbeta_u32]
    constexpr uint BM = 64u, BN = 64u, LD = 68u;
    constexpr int LUT_SZ = (CB_ID == 0) ? 128 : ((CB_ID == 1) ? 512 : 1024);
    const uint n_rt = params[0], orig_N = params[1], pad_N = params[2], pad_K = params[3];
    const uint tm_tot = params[4], num_experts = params[5];
    const int act_mode = int(params[6]);
    const float act_lim = as_type<float>(params[7]);
    const float act_lbeta = as_type<float>(params[8]);
    const uint tn_tot = pad_N / BN;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint lin_t = threadgroup_position_in_grid.y * tn_tot + threadgroup_position_in_grid.x;
    const uint grp_sz = min(8u, tm_tot);
    const uint full_m = (tm_tot / grp_sz) * grp_sz * tn_tot;
    uint tile_idx, tn_idx;
    if (lin_t < full_m) {
        const uint tm_base = (lin_t / (grp_sz * tn_tot)) * grp_sz;
        const uint t_band = lin_t % (grp_sz * tn_tot);
        tile_idx = tm_base + (t_band % grp_sz);
        tn_idx = t_band / grp_sz;
    } else {
        const uint tm_base = (tm_tot / grp_sz) * grp_sz;
        const uint band_h = tm_tot - tm_base;
        const uint t_band = lin_t - full_m;
        tile_idx = tm_base + (t_band % band_h);
        tn_idx = t_band / band_h;
    }
    const uint tile = tile_idx * 4u;
    const uint rows = tiles[tile + 2u];
    if (!rows) return;
    const uint e = tiles[tile], start = tiles[tile + 1u];
    const uint n0 = tn_idx * BN;
    if (e >= num_experts) {
        for (uint j = tid; j < rows * BN; j += 128u) {
            const uint nc = j % BN;
            if (n0 + nc < orig_N) {
                out[ulong(start + j / BN) * orig_N + n0 + nc] = OutT(NAN);
            }
        }
        return;
    }

    const uint n_k64 = pad_K / 64u;
    const uint rt = n0 / 32u + (sg % 2u);
    const ulong base = (ulong(e) * ulong(n_rt) + ulong(rt)) * ulong(n_k64);
    const device uint* w_ptr = (sg >= 2u) ? wu : wg;

    alignas(16) threadgroup half lut[1024];
    alignas(16) threadgroup half weights[128u * LD];
    utq_load_lut_tg<LUT_SZ, 128>(lut_f16, lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device half*>(x_rot_f16) + size_t(start) * size_t(pad_K),
        dextents<int32_t, 2>(int(pad_K), int(rows)),
        array<int32_t, 2>({1, int(pad_K)}));
    tensor<threadgroup half, extents<int, 64, 128>, tensor_inline> tW(
        weights, extents<int, 64, 128>(), array<int, 2>({1, int(LD)}));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = tA.slice<64, int(BM)>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k = 0; k < n_k64; ++k) {
        threadgroup half* dst = weights + tid * LD;
        utq_nax_unpack64<CB_ID, RATE_X2>(w_ptr + (base + ulong(k)) * 32ul * ulong(RATE_X2), lut, dst, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, int(BM)>(int(k * 64u), 0);
        op.run(sA, tW, acc);
        if (k + 1u < n_k64) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sm_f = reinterpret_cast<threadgroup float*>(weights);
    const device float* g_sr = srg + ulong(e) * ulong(pad_N) + n0;
    const device float* u_sr = sru + ulong(e) * ulong(pad_N) + n0;
    const ulong bias_off = ulong(e) * ulong(orig_N) + n0;
    for (uint half_r = 0; half_r < 2u; ++half_r) {
        const uint r0 = half_r * 32u;
        if (r0 >= rows) break;
        const uint rlim = min(32u, rows - r0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint nc = uint(idx[0]), mr = uint(idx[1]);
                if (mr >= r0 && mr < r0 + rlim && nc < 128u) {
                    sm_f[(mr - r0) * 128u + nc] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < rlim * BN; j += 128u) {
            const uint dr = j / BN, nc = j % BN;
            if (n0 + nc < orig_N) {
                const uint s = start + r0 + dr;
                const float xsc = x_scale[USE_TOK_ORDER ? tok_order[s] : s];
                float v = (sm_f[dr * 128u + nc] * xsc) * g_sr[nc];
                float u = (sm_f[dr * 128u + 64u + nc] * xsc) * u_sr[nc];
                if (HAS_BIAS) { v += bg[bias_off + nc]; u += bu[bias_off + nc]; }
                out[ulong(s) * orig_N + n0 + nc] = OutT(utq_apply_act(v, u, act_mode, act_lim, act_lbeta));
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_MOE_GU_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_MOE_DN_SRC ===
    // Generic single-rate (K=1) lane-major Metal 4 NAX grouped MoE projection (BM=64, BN=128, LD=68).
    // Scatters directly to slot order via order[] when SCATTER_ORDER=1.
    // params = [n_rt, orig_N, pad_N, pad_K, max_tiles, num_experts, 0]
    constexpr uint BM = 64u, BN = 128u, LD = 68u;
    constexpr int LUT_SZ = (CB_ID == 0) ? 128 : ((CB_ID == 1) ? 512 : 1024);
    const uint n_rt = params[0], orig_N = params[1], pad_N = params[2], pad_K = params[3];
    const uint tm_tot = params[4], num_experts = params[5];
    const uint tn_tot = pad_N / BN;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint lin_t = threadgroup_position_in_grid.y * tn_tot + threadgroup_position_in_grid.x;
    const uint grp_sz = min(8u, tm_tot);
    const uint full_m = (tm_tot / grp_sz) * grp_sz * tn_tot;
    uint tile_idx, tn_idx;
    if (lin_t < full_m) {
        const uint tm_base = (lin_t / (grp_sz * tn_tot)) * grp_sz;
        const uint t_band = lin_t % (grp_sz * tn_tot);
        tile_idx = tm_base + (t_band % grp_sz);
        tn_idx = t_band / grp_sz;
    } else {
        const uint tm_base = (tm_tot / grp_sz) * grp_sz;
        const uint band_h = tm_tot - tm_base;
        const uint t_band = lin_t - full_m;
        tile_idx = tm_base + (t_band % band_h);
        tn_idx = t_band / band_h;
    }
    const uint tile = tile_idx * 4u;
    const uint rows = tiles[tile + 2u];
    if (!rows) return;
    const uint e = tiles[tile], start = tiles[tile + 1u];
    const uint n0 = tn_idx * BN;
    if (e >= num_experts) {
        for (uint j = tid; j < rows * BN; j += 128u) {
            const uint nc = j % BN;
            if (n0 + nc < orig_N) {
                const uint s = start + j / BN;
                const uint dst_row = SCATTER_ORDER ? order[s] : s;
                y[ulong(dst_row) * orig_N + n0 + nc] = OutT(NAN);
            }
        }
        return;
    }

    const uint n_k64 = pad_K / 64u;
    const uint rt = n0 / 32u + sg;
    const ulong base = (ulong(e) * ulong(n_rt) + ulong(rt)) * ulong(n_k64);

    alignas(16) threadgroup half lut[1024];
    alignas(16) threadgroup half weights[128u * LD];
    utq_load_lut_tg<LUT_SZ, 128>(lut_f16, lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device half*>(x_rot_f16) + size_t(start) * size_t(pad_K),
        dextents<int32_t, 2>(int(pad_K), int(rows)),
        array<int32_t, 2>({1, int(pad_K)}));
    tensor<threadgroup half, extents<int, 64, 128>, tensor_inline> tW(
        weights, extents<int, 64, 128>(), array<int, 2>({1, int(LD)}));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = tA.slice<64, int(BM)>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k = 0; k < n_k64; ++k) {
        threadgroup half* dst = weights + tid * LD;
        utq_nax_unpack64<CB_ID, RATE_X2>(words + (base + ulong(k)) * 32ul * ulong(RATE_X2), lut, dst, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, int(BM)>(int(k * 64u), 0);
        op.run(sA, tW, acc);
        if (k + 1u < n_k64) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* sr = s_row + ulong(e) * ulong(pad_N) + n0;
    const ulong bias_off = ulong(e) * ulong(orig_N) + n0;
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint nc = uint(idx[0]), mr = uint(idx[1]);
            if (mr < rows && nc < BN && (n0 + nc < orig_N)) {
                const uint s = start + mr;
                float val = (acc[i] * x_scale[s]) * sr[nc];
                if (HAS_BIAS) val += bias[bias_off + nc];
                const uint dst_row = SCATTER_ORDER ? order[s] : s;
                y[ulong(dst_row) * orig_N + n0 + nc] = OutT(val);
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_MOE_DN_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_NAX_MULTI_PRE_SRC ===
    // Rotated inputs are contiguous in expert order. Shared signs retain per-token scales.
    static_assert(!((GU != 0) && (OUT_SCATTER != 0)), "GU fused NAX prefill does not support OUT_SCATTER");
    constexpr uint BM = 64u, LD = 68u, BN = GU ? 64u : 128u;
    const uint num_e = params[0], K = params[1], pad_N = params[2], orig_N = params[3], tm_tot = params[4];
    const uint TN_TOT = pad_N / BN;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint lin_t = threadgroup_position_in_grid.y * TN_TOT + threadgroup_position_in_grid.x;
    const uint grp_sz = min(8u, tm_tot);
    const uint full_m = (tm_tot / grp_sz) * grp_sz * TN_TOT;
    uint tile_idx, tn_idx;
    if (lin_t < full_m) {
        const uint tm_base = (lin_t / (grp_sz * TN_TOT)) * grp_sz;
        const uint t_band = lin_t % (grp_sz * TN_TOT);
        tile_idx = tm_base + (t_band % grp_sz);
        tn_idx = t_band / grp_sz;
    } else {
        const uint tm_base = (tm_tot / grp_sz) * grp_sz;
        const uint band_h = tm_tot - tm_base;
        const uint t_band = lin_t - full_m;
        tile_idx = tm_base + (t_band % band_h);
        tn_idx = t_band / band_h;
    }
    const uint tile = tile_idx * 4u;
    const uint rows = tiles[tile + 2u];
    if (!rows) return;
    const uint e = tiles[tile], start = tiles[tile + 1u];
    const uint n0 = tn_idx * BN;
    alignas(16) threadgroup half s_lut[1024];
    alignas(16) threadgroup half weights[128u * LD];
    const uint rcb = e < num_e ? uint(e_rate_cb[e]) : 0u;
    using Buckets = UtqMrPreBuckets<K_ACT, C0, R0, C1, R1, C2, R2, C3, R3, C4, R4, C5, R5, C6, R6, C7, R7>;
    const bool matched = e < num_e && Buckets::load(rcb, lut_all, s_lut, tid);
    if (!matched) {
        for (uint j = tid; j < rows * BN; j += 128u) {
            const uint s = start + j / BN, n = n0 + j % BN;
            const uint dst_row = OUT_SCATTER ? order[s] : s;
            if (n < orig_N) out[ulong(dst_row) * orig_N + n] = OutT(e >= num_e ? 0.0f : NAN);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_up = GU && sg >= 2u;
    const uint rt = n0 / 32u + (GU ? sg % 2u : sg);
    const ulong base = ulong(rt) * ulong(K / 64u);
    const device uint* w_exp = (is_up ? wu_flat : wg_flat) + ulong(is_up ? u_word_off[e] : g_word_off[e]);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device half*>(x) + size_t(start) * size_t(K),
        dextents<int32_t, 2>(int(K), int(rows)),
        array<int32_t, 2>({1, int(K)}));
    tensor<threadgroup half, extents<int, 64, 128>, tensor_inline> tW(
        weights, extents<int, 64, 128>(), array<int, 2>({1, int(LD)}));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = tA.slice<64, int(BM)>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    for (uint k = 0; k < K / 64u; ++k) {
        threadgroup half* dst = weights + tid * LD;
        Buckets::unpack(rcb, w_exp, base + ulong(k), s_lut, dst, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, int(BM)>(int(k * 64u), 0);
        op.run(sA, tW, acc);
        if (k + 1u < K / 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (GU) {
        const float act_lim = as_type<float>(uint(ACT_LIM_U32));
        const float act_lbeta = as_type<float>(uint(ACT_BETA_U32));
        const int act_mode = ACT_MODE;
        threadgroup float* sm_f = reinterpret_cast<threadgroup float*>(weights);
        const device float* g_sr = gs_row + ulong(e) * ulong(pad_N) + n0;
        const device float* u_sr = us_row + ulong(e) * ulong(pad_N) + n0;
        const ulong bias_off = ulong(e) * ulong(orig_N) + n0;
        for (uint half_r = 0; half_r < 2u; ++half_r) {
            const uint r0 = half_r * 32u;
            if (r0 >= rows) break;
            const uint rlim = min(32u, rows - r0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    const uint nc = uint(idx[0]), mr = uint(idx[1]);
                    if (mr >= r0 && mr < r0 + rlim && nc < 128u) {
                        sm_f[(mr - r0) * 128u + nc] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < rlim * BN; j += 128u) {
                const uint dr = j / BN, nc = j % BN;
                if (n0 + nc < orig_N) {
                    const uint s = start + r0 + dr;
                    const float xsc = x_scale[USE_TOK_ORDER ? tok_order[s] : s];
                    float v = (sm_f[dr * 128u + nc] * xsc) * g_sr[nc];
                    float u = (sm_f[dr * 128u + 64u + nc] * xsc) * u_sr[nc];
                    if (HAS_BIAS) { v += g_bias[bias_off + nc]; u += u_bias[bias_off + nc]; }
                    out[ulong(s) * orig_N + n0 + nc] = OutT(utq_apply_act(v, u, act_mode, act_lim, act_lbeta));
                }
            }
        }
    } else {
        const device float* sr = gs_row + ulong(e) * ulong(pad_N) + n0;
        const ulong bias_off = ulong(e) * ulong(orig_N) + n0;
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint nc = uint(idx[0]), mr = uint(idx[1]);
                if (mr < rows && nc < BN && (n0 + nc < orig_N)) {
                    const uint s = start + mr;
                    float val = (acc[i] * x_scale[USE_TOK_ORDER ? tok_order[s] : s]) * sr[nc];
                    if (HAS_BIAS) val += g_bias[bias_off + nc];
                    const uint dst_row = OUT_SCATTER ? order[s] : s;
                    out[ulong(dst_row) * orig_N + n0 + nc] = OutT(val);
                }
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_NAX_MULTI_PRE_SRC ===
