// SPDX-License-Identifier: Apache-2.0
// Fused shared-expert lane-major Metal 3.2/4.0 decode & verify kernels (M=1..8).
// Kernel 1 fuses gate_proj + up_proj + SwiGLU with single x read/rotation.
// Kernel 2 fuses down_proj + scalar sigmoid gate + routed top-k weighted combine.
// Every row m in [0, M) executes identically (0-ULP M=1 == M=2..8 parity).
// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_SHARED_GU_SRC ===
    const uint m = threadgroup_position_in_grid.y;
    const uint rt = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint threads = SK * 32u;
    constexpr uint LUT_SZ = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    alignas(16) threadgroup half lut[1024];
    threadgroup float red[threads * 2u];
    utq_load_lut_tg<LUT_SZ, threads>(lut_f16, lut, thread_index_in_threadgroup);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = 0.0f, u = 0.0f;
    const auto in = x + ulong(m) * uint(H);
    const ulong tile = ulong(rt) * (ulong(H) / 2ul);
    UtqMoeGuLmLoop<CB_ID, RATE_X2, SK, true>::run(
        in, signs, wg + tile * RATE_X2, wu + tile * RATE_X2, lut, uint(H), uint(H), sg, lane, g, u);
    red[sg * 64u + lane] = g;
    red[sg * 64u + lane + 32u] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float a = 0.0f, b = 0.0f;
        #pragma unroll
        for (uint i = 0; i < SK; ++i) {
            a += red[i * 64u + lane];
            b += red[i * 64u + lane + 32u];
        }
        const uint row = rt * 32u + lane;
        out[ulong(m) * uint(I) + row] = bfloat(utq_apply_act(a * srg[row], b * sru[row], 0u, 0.0f, 0.0f));
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_SHARED_GU_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_SHARED_DN_COMBINE_SRC ===
    const uint m = threadgroup_position_in_grid.y;
    const uint rt = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint threads = SK * 32u;
    constexpr uint LUT_SZ = (CB_ID == 0) ? 128u : ((CB_ID == 1) ? 512u : 1024u);
    alignas(16) threadgroup half lut[1024];
    threadgroup float red[threads];
    threadgroup float red_g[SK];
    utq_load_lut_tg<LUT_SZ, threads>(lut_f16, lut, tid);
    const device bfloat* xm = x_orig + ulong(m) * uint(H);
    float gp = 0.0f;
    for (uint i = tid; i < uint(H); i += threads) {
        gp = fma(float(xm[i]), float(gate_w[i]), gp);
    }
    gp = simd_sum(gp);
    if (lane == 0u) red_g[sg] = gp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[1];
    UtqC1LmLoop<CB_ID, RATE_X2, SK, 1u, true>::run(
        h + ulong(m) * uint(I), signs, wd, lut, rt, uint(H) / 32u, uint(I), uint(I), sg, lane, acc);
    red[sg * 32u + lane] = acc[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sd = 0.0f, gt = 0.0f;
        #pragma unroll
        for (uint i = 0; i < SK; ++i) {
            sd += red[i * 32u + lane];
            gt += red_g[i];
        }
        const uint col = rt * 32u + lane;
        const float sh_bf = float(bfloat(sd * srd[col]));
        const float g_sig = 1.0f / (1.0f + exp(-float(bfloat(gt))));
        const auto rm = routed + ulong(m) * ulong(TOPK) * uint(H) + col;
        const auto sm = scores + ulong(m) * ulong(TOPK);
        float tot = sh_bf * g_sig;
        #pragma unroll
        for (uint k = 0; k < uint(TOPK); ++k) {
            tot = fma(float(sm[k]), float(rm[ulong(k) * uint(H)]), tot);
        }
        out[ulong(m) * uint(H) + col] = bfloat(tot);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_SHARED_DN_COMBINE_SRC ===
