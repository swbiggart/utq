// SPDX-License-Identifier: Apache-2.0
// DualRate grouped prefill. Each of four simdgroups unpacks 32 output channels.
// Gate and up share one input tile. Keep the stock normalized half operands.
// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DUAL_PRE_HEADER ===
template<uint C, uint R, uint T>
inline void utq_store8(thread const uint* w, const threadgroup half* lut, threadgroup half* dst, uint lane) {
    constexpr uint SHIFT = (C == 0u) ? 25u : ((C == 1u) ? 23u : 22u);
    uint states[8];
    utq_lm_tile_states<R, T>(w, lane, states);
    #pragma unroll
    for (uint j = 0; j < 8; j++)
        dst[8*T+j] = lut[(states[j] * UTQ_MUL_CONST) >> SHIFT];
}

template<uint C, uint R>
inline void utq_unpack64(const device uint* words, const threadgroup half* lut, threadgroup half* dst, uint lane) {
    uint w[R];
    #pragma unroll
    for (uint p = 0; p < R; p++) w[p] = words[p*32 + lane];
    utq_store8<C,R,0>(w,lut,dst,lane);
    utq_store8<C,R,1>(w,lut,dst,lane);
    utq_store8<C,R,2>(w,lut,dst,lane);
    utq_store8<C,R,3>(w,lut,dst,lane);
    utq_store8<C,R,4>(w,lut,dst,lane);
    utq_store8<C,R,5>(w,lut,dst,lane);
    utq_store8<C,R,6>(w,lut,dst,lane);
    utq_store8<C,R,7>(w,lut,dst,lane);
}
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DUAL_PRE_HEADER ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DUAL_PRE_SRC ===
    constexpr uint BM = 32;
    constexpr uint N = GU ? uint(I) : uint(H), K = GU ? uint(H) : uint(I);
    constexpr uint BN = GU ? 64 : 128;
    constexpr uint LD = 72;
    const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.y * 4;
    const uint rows = tiles[tile + 2];
    if (!rows) return;
    const uint id = tiles[tile], start = tiles[tile + 1];
    const uint n0 = threadgroup_position_in_grid.x * BN;
    if (id >= uint(NUM_E)) {
        for (uint j = tid; j < rows * BN; j += 128) {
            uint s = start + j / BN;
            out[ulong(GU ? s : order[s]) * N + n0 + j % BN] = bfloat(0);
        }
        return;
    }
    const uint route = routes[id], e = route & 0xFFFFu;
    const bool hi = (route >> 16u) != 0u;
    const uint rt = n0 / 32 + (GU ? sg % 2 : sg);
    const ulong base = (ulong(e) * ulong(N / 32) + ulong(rt)) * ulong(K / 64);
    const device uint* w0 = GU && sg >= 2 ? u0 : g0;
    const device uint* w1 = GU && sg >= 2 ? u1 : g1;
    alignas(16) threadgroup half lut[1024];
    alignas(16) threadgroup half weights[128*LD];
    if (hi) utq_load_lut_tg<(C1 == 0 ? 128 : (C1 == 1 ? 512 : 1024)),128>(lut1,lut,tid);
    else utq_load_lut_tg<(C0 == 0 ? 128 : (C0 == 1 ? 512 : 1024)),128>(lut0,lut,tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alignas(16) threadgroup half a[BM*LD];
    simdgroup_float8x8 sums[4][4];
    #pragma unroll
    for (uint m = 0; m < 4; m++) {
        #pragma unroll
        for (uint n = 0; n < 4; n++) sums[m][n] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    for (uint k = 0; k < K/64; ++k) {
        threadgroup half* dst = weights + tid * LD;
        if (hi) utq_unpack64<C1,R1>(w1 + (base+ulong(k))*32ul*ulong(R1), lut, dst, lane);
        else utq_unpack64<C0,R0>(w0 + (base+ulong(k))*32ul*ulong(R0), lut, dst, lane);
        #pragma unroll
        for (uint r = tid / 8; r < BM; r += 16) {
            const uint c = (tid % 8) * 8;
            const uint src = GU && r < rows ? order[start+r]/uint(TOPK) : start+r;
            *reinterpret_cast<threadgroup uint4*>(a + r*LD + c) = r < rows ?
                *reinterpret_cast<const device uint4*>(x + ulong(src)*K + k*64+c) : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p = 0; p < 64; p += 8) {
            simdgroup_half8x8 xs[4], ws[4];
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                simdgroup_load(xs[i], a + i*8*LD + p, LD);
                simdgroup_load(ws[i], weights + (sg*32+i*8)*LD + p, LD, ulong2(0), true);
            }
            #pragma unroll
            for (uint m = 0; m < 4; m++) {
                #pragma unroll
                for (uint n = 0; n < 4; n++) simdgroup_multiply_accumulate(sums[m][n], xs[m], ws[n], sums[m][n]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Reuse the weight tile for the epilogue, preserving slot order and per-row scaling.
    threadgroup float* tmp = reinterpret_cast<threadgroup float*>(weights);
    #pragma unroll
    for (uint m = 0; m < 4; m++) {
        #pragma unroll
        for (uint n = 0; n < 4; n++) simdgroup_store(sums[m][n],tmp + m*8*128 + sg*32 + n*8,128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lim = as_type<float>(uint(ACT_LIM_U32));
    for (uint i = tid; i < rows*BN; i += 128) {
        uint s = start+i/BN, n = n0+i%BN, p = i/BN*128+i%BN;
        const ulong j = ulong(e)*ulong(N)+ulong(n);
        const float xsc = scale[GU ? order[s]/uint(TOPK) : s];
        float v = (tmp[p] * xsc) * (hi ? gs1[j] : gs0[j]);
        if (GU) {
            float u = (tmp[p+64] * xsc) * (hi ? us1[j] : us0[j]);
            out[ulong(s)*N+n] = bfloat(utq_apply_act(v,u,uint(ACT_MODE),lim,0.0f));
        } else out[ulong(order[s])*N+n] = bfloat(v);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DUAL_PRE_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_DUAL_TILES_SRC ===
    // One thread per expert (up to 512). Find upper bounds in sorted IDs, then scan tile counts.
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
    const uint count = e < num_e ? (lo - start + 31u) / 32u : 0u;
    uint offset = simd_prefix_exclusive_sum(count);
    if (lane == 31u) sums[sg] = offset + count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < sg; i++) offset += sums[i];
    auto dst = reinterpret_cast<device uint4*>(tiles);
    if (e < num_e) {
        for (; start < lo; start += 32u) dst[offset++] = uint4(e, start, min(32u, lo - start), 0u);
    }
    // All invalid IDs share the last bucket. Every unused tile must have zero count.
    if (e + 1u == num_e) {
        for (; lo < slots; lo += 32u) dst[offset++] = uint4(num_e, lo, min(32u, slots - lo), 0u);
        for (; offset < capacity; offset++) dst[offset] = uint4(0u);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_DUAL_TILES_SRC ===
