// SPDX-License-Identifier: Apache-2.0
// One threadgroup per (expert slot, 32 output channels). Rate is uniform
// across the whole threadgroup, including barriers in the existing loops.
// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DUAL_GU_SRC ===
    const uint slot = threadgroup_position_in_grid.y;
    const uint rt = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint id = uint(ids[slot]);
    const uint packed = id < uint(NUM_E) ? routes[id] : 0u;
    const uint e = packed & 0xFFFFu;
    const bool hi = (packed >> 16u) != 0u;
    constexpr uint threads = uint(SK) * 32u;
    constexpr uint N_RT = uint(I) / 32u;
    constexpr ulong TILE_STRIDE = ulong(H) / 2ul;
    alignas(16) threadgroup half lut[1024];
    threadgroup float red[threads * 2];
    // On Ultra the two rates may need different splits. Extra simdgroups
    // have an empty K range. Reduce only the active groups in stock order.
    float g = 0, u = 0;
    const auto in = x + ulong(slot / uint(TOPK)) * ulong(H);
    const ulong tile = (ulong(e) * ulong(N_RT) + ulong(rt)) * TILE_STRIDE;
    if (hi) {
        utq_load_lut_tg<(C1 == 0 ? 128u : (C1 == 1 ? 512u : 1024u)), threads>(lut1, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqMoeGuLmLoop<C1, R1, SK1, true>::run(
            in, signs, g1 + tile * ulong(R1), u1 + tile * ulong(R1), lut, uint(H), uint(H), sg, lane, g, u);
    } else {
        utq_load_lut_tg<(C0 == 0 ? 128u : (C0 == 1 ? 512u : 1024u)), threads>(lut0, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqMoeGuLmLoop<C0, R0, SK0, true>::run(
            in, signs, g0 + tile * ulong(R0), u0 + tile * ulong(R0), lut, uint(H), uint(H), sg, lane, g, u);
    }
    red[sg * 64u + lane] = g;
    red[sg * 64u + lane + 32u] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float a = 0, b = 0;
        const uint active = hi ? uint(SK1) : uint(SK0);
        for (uint i = 0; i < active; ++i) {
            a += red[i * 64u + lane];
            b += red[i * 64u + lane + 32u];
        }
        const uint row = rt * 32u + lane;
        const ulong j = ulong(e) * ulong(I) + ulong(row);
        a *= hi ? gs1[j] : gs0[j];
        b *= hi ? us1[j] : us0[j];
        const float lim = as_type<float>(uint(ACT_LIM_U32));
        out[ulong(slot) * ulong(I) + ulong(row)] = T(utq_apply_act(a, b, uint(ACT_MODE), lim, 0.0f));
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DUAL_GU_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DUAL_DN_SRC ===
    const uint slot = threadgroup_position_in_grid.y;
    const uint rt = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint id = uint(ids[slot]);
    const uint packed = id < uint(NUM_E) ? routes[id] : 0u;
    const uint e = packed & 0xFFFFu;
    const bool hi = (packed >> 16u) != 0u;
    constexpr uint threads = uint(SK) * 32u;
    constexpr uint N_RT = uint(H) / 32u;
    constexpr ulong EXP_STRIDE = ulong(N_RT) * (ulong(I) / 2ul);
    alignas(16) threadgroup half lut[1024];
    threadgroup float red[threads];
    float acc[1];
    const auto in = x + ulong(slot) * ulong(I);
    const ulong base = ulong(e) * EXP_STRIDE;
    if (hi) {
        utq_load_lut_tg<(C1 == 0 ? 128u : (C1 == 1 ? 512u : 1024u)), threads>(lut1, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqC1LmLoop<C1, R1, SK1, 1u, true>::run(
            in, signs, d1 + base * ulong(R1), lut, rt, N_RT, uint(I), uint(I), sg, lane, acc);
    } else {
        utq_load_lut_tg<(C0 == 0 ? 128u : (C0 == 1 ? 512u : 1024u)), threads>(lut0, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqC1LmLoop<C0, R0, SK0, 1u, true>::run(
            in, signs, d0 + base * ulong(R0), lut, rt, N_RT, uint(I), uint(I), sg, lane, acc);
    }
    red[sg * 32u + lane] = acc[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float a = 0;
        const uint active = hi ? uint(SK1) : uint(SK0);
        for (uint i = 0; i < active; ++i) a += red[i * 32u + lane];
        const uint row = rt * 32u + lane;
        const ulong j = ulong(e) * ulong(H) + ulong(row);
        out[ulong(slot) * ulong(H) + ulong(row)] = id < uint(NUM_E) ? T(a * (hi ? ds1[j] : ds0[j])) : T(0);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DUAL_DN_SRC ===
