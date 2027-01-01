// SPDX-License-Identifier: Apache-2.0
// Additive `utq.v1` auxiliary passthrough kernels (MSL 3.2+ and Metal 4.0) for `utq.mlx`:
//   - `int8_gs64`: row-invariant fused GEMV (M <= 16 rows) and group-64 dequantization.
//   - `nf4_ple_gs64` / `nf4_mtp_gs64`: NF4 group-64 dequantization and fused PLE row gather.
// Every activation row executes an identical FP32 `fma` sequence independent of the batch row
// count, so `M=1` decode and `M=2..16` verify rows are bit-identical (0-ULP row invariance).
// The 16-entry NF4 table arrives as an FP32 buffer (`lut`) pinned to `NF4_LUT_F32`.

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_AUX_HEADER ===
static inline float4 utq_aux_load4(const device float* p) {
    return *reinterpret_cast<const device float4*>(p);
}
static inline float4 utq_aux_load4(const device half* p) {
    return float4(*reinterpret_cast<const device half4*>(p));
}
static inline float4 utq_aux_load4(const device bfloat* p) {
    return float4(*reinterpret_cast<const device bfloat4*>(p));
}

static inline float utq_aux_dot4(const float4 xv, const float4 q, float p) {
    p = fma(xv.x, q.x, p);
    p = fma(xv.y, q.y, p);
    p = fma(xv.z, q.z, p);
    p = fma(xv.w, q.w, p);
    return p;
}

template <typename OutT>
static inline void utq_aux_store_nf4_byte(
    device OutT* dst, const uchar b, const float s, const device float* lut) {
    dst[0] = OutT(lut[b & 0x0Fu] * s);
    dst[1] = OutT(lut[(b >> 4) & 0x0Fu] * s);
}
// === UTQ_MLX_SHADER_END: _UTQ_MLX_AUX_HEADER ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_AUX_I8_GEMV_SRC ===
    // y[M, N] = x[M, K] @ (w[N, K] * scales[N, K / 64])^T  (int8_gs64, FP32 accumulate).
    // Each threadgroup row block (`grid.y`) serves up to `MB` activation rows that share every
    // decoded weight register; each row owns its accumulators and runs the identical `fma`
    // chain, so the M=1 decode result equals every row of an M=2..16 verify block bit for bit.
    const uint N = params[0];
    const uint K = params[1];
    const uint M = params[2];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n0 = (threadgroup_position_in_grid.x * uint(NSG) + sg) * uint(NR);
    const uint m0 = threadgroup_position_in_grid.y * uint(MB);
    if (n0 >= N || m0 >= M) {
        return;
    }
    const uint mcnt = min(uint(MB), M - m0);
    const uint ngroups = K >> 6;

    float acc[MB][NR];
    #pragma unroll
    for (uint m = 0; m < uint(MB); ++m) {
        #pragma unroll
        for (uint r = 0; r < uint(NR); ++r) {
            acc[m][r] = 0.0f;
        }
    }
    for (uint k = lane * 16u; k < K; k += 512u) {
        float4 q[NR][4];
        float s[NR];
        #pragma unroll
        for (uint r = 0; r < uint(NR); ++r) {
            const uint n = min(n0 + r, N - 1u);
            const device char4* wq = reinterpret_cast<const device char4*>(w + ulong(n) * K + k);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                q[r][j] = float4(wq[j]);
            }
            s[r] = float(scales[ulong(n) * ngroups + (k >> 6)]);
        }
        #pragma unroll
        for (uint m = 0; m < uint(MB); ++m) {
            if (m < mcnt) {
                const device InT* xr = x + ulong(m0 + m) * K + k;
                const float4 x0 = utq_aux_load4(xr);
                const float4 x1 = utq_aux_load4(xr + 4u);
                const float4 x2 = utq_aux_load4(xr + 8u);
                const float4 x3 = utq_aux_load4(xr + 12u);
                #pragma unroll
                for (uint r = 0; r < uint(NR); ++r) {
                    float p = 0.0f;
                    p = utq_aux_dot4(x0, q[r][0], p);
                    p = utq_aux_dot4(x1, q[r][1], p);
                    p = utq_aux_dot4(x2, q[r][2], p);
                    p = utq_aux_dot4(x3, q[r][3], p);
                    acc[m][r] = fma(p, s[r], acc[m][r]);
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < uint(MB); ++m) {
        if (m < mcnt) {
            #pragma unroll
            for (uint r = 0; r < uint(NR); ++r) {
                const float v = simd_sum(acc[m][r]);
                const uint n = n0 + r;
                if (lane == 0u && n < N) {
                    y[ulong(m0 + m) * N + n] = OutT(v);
                }
            }
        }
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_AUX_I8_GEMV_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_AUX_I8_DEQUANT_SRC ===
    // out[R, K] = float(w[R, K]) * float(scales[R, K / 64])
    const uint R = params[0];
    const uint K = params[1];
    const uint k = thread_position_in_grid.x * 8u;
    const uint row = thread_position_in_grid.y;
    if (row >= R || k >= K) {
        return;
    }
    const ulong base = ulong(row) * K + k;
    const float s = float(scales[ulong(row) * (K >> 6) + (k >> 6)]);
    const char4 qa = *reinterpret_cast<const device char4*>(w + base);
    const char4 qb = *reinterpret_cast<const device char4*>(w + base + 4u);
    out[base + 0u] = OutT(float(qa.x) * s);
    out[base + 1u] = OutT(float(qa.y) * s);
    out[base + 2u] = OutT(float(qa.z) * s);
    out[base + 3u] = OutT(float(qa.w) * s);
    out[base + 4u] = OutT(float(qb.x) * s);
    out[base + 5u] = OutT(float(qb.y) * s);
    out[base + 6u] = OutT(float(qb.z) * s);
    out[base + 7u] = OutT(float(qb.w) * s);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_AUX_I8_DEQUANT_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_AUX_NF4_DEQUANT_SRC ===
    // out[R, K] = lut[nibble(packed[R, K / 2])] * float(scales[R, K / 64]) (low nibble first)
    const uint R = params[0];
    const uint K = params[1];
    const uint k = thread_position_in_grid.x * 8u;
    const uint row = thread_position_in_grid.y;
    if (row >= R || k >= K) {
        return;
    }
    const float s = float(scales[ulong(row) * (K >> 6) + (k >> 6)]);
    const uchar4 b = *reinterpret_cast<const device uchar4*>(packed + ulong(row) * (K >> 1) + (k >> 1));
    device OutT* dst = out + ulong(row) * K + k;
    utq_aux_store_nf4_byte(dst + 0u, b.x, s, lut);
    utq_aux_store_nf4_byte(dst + 2u, b.y, s, lut);
    utq_aux_store_nf4_byte(dst + 4u, b.z, s, lut);
    utq_aux_store_nf4_byte(dst + 6u, b.w, s, lut);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_AUX_NF4_DEQUANT_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_AUX_NF4_GATHER_SRC ===
    // out[n, D] = NF4 row idx[n] of (packed[rows, D / 2], scales[rows, D / 64]); OOB rows yield 0
    const uint rows = params[0];
    const uint D = params[1];
    const uint n_idx = params[2];
    const uint k = thread_position_in_grid.x * 8u;
    const uint i = thread_position_in_grid.y;
    if (i >= n_idx || k >= D) {
        return;
    }
    device OutT* dst = out + ulong(i) * D + k;
    const int src = idx[i];
    if (src < 0 || uint(src) >= rows) {
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            dst[j] = OutT(0.0f);
        }
        return;
    }
    const ulong r = ulong(uint(src));
    const float s = float(scales[r * (D >> 6) + (k >> 6)]);
    const uchar4 b = *reinterpret_cast<const device uchar4*>(packed + r * (D >> 1) + (k >> 1));
    utq_aux_store_nf4_byte(dst + 0u, b.x, s, lut);
    utq_aux_store_nf4_byte(dst + 2u, b.y, s, lut);
    utq_aux_store_nf4_byte(dst + 4u, b.z, s, lut);
    utq_aux_store_nf4_byte(dst + 6u, b.w, s, lut);
// === UTQ_MLX_SHADER_END: _UTQ_MLX_AUX_NF4_GATHER_SRC ===

// === UTQ_MLX_SHADER_BEGIN: _UTQ_MLX_AUX_I8_GATHER_SRC ===
    // out[n, D] = INT8 row idx[n] of (w[rows, D], scales[rows, D / 64]); OOB rows yield 0
    const uint rows = params[0];
    const uint D = params[1];
    const uint n_idx = params[2];
    const uint k = thread_position_in_grid.x * 8u;
    const uint i = thread_position_in_grid.y;
    if (i >= n_idx || k >= D) {
        return;
    }
    device OutT* dst = out + ulong(i) * D + k;
    const int src = idx[i];
    if (src < 0 || uint(src) >= rows) {
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            dst[j] = OutT(0.0f);
        }
        return;
    }
    const ulong r = ulong(uint(src));
    const float s = float(scales[r * (D >> 6) + (k >> 6)]);
    const device char4* q = reinterpret_cast<const device char4*>(w + r * D + k);
    #pragma unroll
    for (uint j = 0; j < 2u; ++j) {
        const char4 v = q[j];
        dst[4u * j] = OutT(float(v.x) * s);
        dst[4u * j + 1u] = OutT(float(v.y) * s);
        dst[4u * j + 2u] = OutT(float(v.z) * s);
        dst[4u * j + 3u] = OutT(float(v.w) * s);
    }
// === UTQ_MLX_SHADER_END: _UTQ_MLX_AUX_I8_GATHER_SRC ===
