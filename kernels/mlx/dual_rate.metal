// SPDX-License-Identifier: Apache-2.0
// One threadgroup per (expert slot, 32 output channels). Rate is uniform
// across the whole threadgroup, including barriers in the existing loops.
// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DUAL_GU_SRC ===
    const uint slot = threadgroup_position_in_grid.y;
    const uint rt = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint id = uint(ids[slot]);
    const uint packed = id < 256u ? routes[id] : 0u;
    const uint e = packed & 255u;
    const bool hi = packed >= 256u;
    constexpr uint threads = SK * 32u;
    alignas(16) threadgroup half lut[1024];
    threadgroup float red[threads * 2];
    // On Ultra the two rates may need different splits. Extra simdgroups
    // have an empty K range. Reduce only the active groups in stock order.
    float g = 0, u = 0;
    const auto in = x + (slot / 8u) * 2048u;
    const uint tile = (e * 16u + rt) * 1024u;
    if (hi) {
        utq_load_lut_tg<(C1 == 0 ? 128u : 1024u), threads>(lut1, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqMoeGuLmLoop<C1, R1, SK1, true>::run(
            in, signs, g1 + tile * R1, u1 + tile * R1, lut, 2048u, 2048u, sg, lane, g, u);
    } else {
        utq_load_lut_tg<(C0 == 0 ? 128u : 1024u), threads>(lut0, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqMoeGuLmLoop<C0, R0, SK0, true>::run(
            in, signs, g0 + tile * R0, u0 + tile * R0, lut, 2048u, 2048u, sg, lane, g, u);
    }
    red[sg * 64u + lane] = g;
    red[sg * 64u + lane + 32u] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float a = 0, b = 0;
        const uint active = hi ? SK1 : SK0;
        for (uint i = 0; i < active; ++i) {
            a += red[i * 64u + lane];
            b += red[i * 64u + lane + 32u];
        }
        const uint row = rt * 32u + lane;
        const uint j = e * 512u + row;
        a *= hi ? gs1[j] : gs0[j];
        b *= hi ? us1[j] : us0[j];
        out[slot * 512u + row] = T(utq_apply_act(a, b, 0u, 0.0f, 0.0f));
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DUAL_GU_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DUAL_DN_SRC ===
    const uint slot = threadgroup_position_in_grid.y;
    const uint rt = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint id = uint(ids[slot]);
    const uint packed = id < 256u ? routes[id] : 0u;
    const uint e = packed & 255u;
    const bool hi = packed >= 256u;
    constexpr uint threads = SK * 32u;
    alignas(16) threadgroup half lut[1024];
    threadgroup float red[threads];
    float acc[1];
    const auto in = x + slot * 512u;
    const uint base = e * 16384u;
    if (hi) {
        utq_load_lut_tg<(C1 == 0 ? 128u : 1024u), threads>(lut1, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqC1LmLoop<C1, R1, SK, 1u, true>::run(
            in, signs, d1 + base * R1, lut, rt, 64u, 512u, 512u, sg, lane, acc);
    } else {
        utq_load_lut_tg<(C0 == 0 ? 128u : 1024u), threads>(lut0, lut, thread_index_in_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UtqC1LmLoop<C0, R0, SK, 1u, true>::run(
            in, signs, d0 + base * R0, lut, rt, 64u, 512u, 512u, sg, lane, acc);
    }
    red[sg * 32u + lane] = acc[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float a = 0;
        #pragma unroll
        for (uint i = 0; i < SK; ++i) a += red[i * 32u + lane];
        const uint row = rt * 32u + lane;
        const uint j = e * 2048u + row;
        out[slot * 2048u + row] = id < 256u ? T(a * (hi ? ds1[j] : ds0[j])) : T(0);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DUAL_DN_SRC ===
