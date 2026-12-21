// SPDX-License-Identifier: Apache-2.0
// Group-64 passthrough operations. All pointers (including mapped pinned
// tables) are device-accessible. Launch on the caller's current stream.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {
// NF4_LUT_F32 from utq.pack.constants, rounded once to IEEE binary32.
__device__ constexpr float nf4[] = {
    -1.f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.f
};

// Each warp reads a contiguous group. Reuse the two dequantized values
// across adjacent input vectors, including the partial final batch.
template<class T, int Batch, bool NF4>
__global__ void linear(const T* x, const uint8_t* w, const half* scales, T* y, int m, int n, int k) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= n) return;
    const int token = blockIdx.y * Batch;
    float acc[Batch] = {};
    for (int j = 2 * lane; j < k; j += 64) {
        const size_t col = size_t(row) * k + j;
        const float s = __half2float(scales[col / 64]);
        float a, b;
        if constexpr (NF4) {
            const uint8_t q = w[col / 2];
            a = nf4[q & 15] * s;
            b = nf4[q >> 4] * s;
        } else {
            const char2 q = reinterpret_cast<const char2*>(w)[col / 2];
            a = float(q.x) * s;
            b = float(q.y) * s;
        }
        #pragma unroll
        for (int t = 0; t < Batch; ++t) {
            if (token + t < m) {
                const size_t idx = size_t(token + t) * k + j;
                acc[t] = fmaf(float(x[idx]), a, acc[t]);
                acc[t] = fmaf(float(x[idx + 1]), b, acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Batch; ++t) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], d);
        if (lane == 0 && token + t < m) y[size_t(token + t) * n + row] = T(acc[t]);
    }
}

// Null IDs expand an entire matrix (or flattened expert stack). Otherwise
// each warp fetches one group of one selected row. Non-local IDs contribute
// zeros to the embedding-parallel reduction, without touching the table.
template<class T>
__global__ void gather(const uint8_t* w, const half* scales, const int64_t* ids, T* y,
                       int64_t first, int64_t rows, int groups, int64_t count) {
    const int64_t group = int64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (group >= count) return;
    const int64_t id = ids ? ids[group / groups] : group / groups;
    const int lane = threadIdx.x % 32;
    float a = 0.f, b = 0.f;
    if (id >= first && id < first + rows) {
        const int64_t src = (id - first) * groups + group % groups;
        const uint8_t q = w[src * 32 + lane];
        const float s = __half2float(scales[src]);
        a = nf4[q & 15] * s;
        b = nf4[q >> 4] * s;
    }
    y[group * 64 + 2 * lane] = T(a);
    y[group * 64 + 2 * lane + 1] = T(b);
}

template<class T>
__device__ __forceinline__ float2 to_f2(const T a, const T b) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return make_float2(__bfloat162float(a), __bfloat162float(b));
    } else {
        return make_float2(__half2float(a), __half2float(b));
    }
}

// Fast 128-bit/64-bit vectorized INT8 group-64 GEMV for small decode/verify batches (M <= 32).
// 1 warp per output row (grid.x = n) keeps full SM occupancy even for N = 256 hyper-connections.
// 8 threads cover each group of 64 weights (8 weights/thread via 64-bit load + 8 activations via 128-bit load).
template<class T, int Batch>
__global__ void int8_fast(const T* __restrict__ x, const int8_t* __restrict__ w,
                          const half* __restrict__ scales, T* __restrict__ y, int m, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    if (row >= n) return;
    const int token = blockIdx.y * Batch;
    const int grp_in_warp = lane >> 3;
    const int sub = lane & 7;
    const int num_groups = k >> 6;
    const int8_t* w_row = w + size_t(row) * k;
    const half* s_row = scales + size_t(row) * num_groups;

    float acc[Batch] = {};
    for (int g = grp_in_warp; g < num_groups; g += 4) {
        const float s = __half2float(__ldg(s_row + g));
        const int col = (g << 6) + (sub << 3);
        int8_t qb[8];
        std::memcpy(qb, w_row + col, sizeof(qb));
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] = float(qb[i]) * s;
        #pragma unroll
        for (int t = 0; t < Batch; ++t) {
            if (token + t < m) {
                T xv[8];
                std::memcpy(xv, x + size_t(token + t) * k + col, sizeof(xv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = to_f2<T>(xv[2 * i], xv[2 * i + 1]);
                    acc[t] = fmaf(xf.x, wf[2 * i], acc[t]);
                    acc[t] = fmaf(xf.y, wf[2 * i + 1], acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Batch; ++t) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], d);
        if (lane == 0 && token + t < m) y[size_t(token + t) * n + row] = T(acc[t]);
    }
}

template<class T, bool NF4>
void launch(cudaStream_t stream, const void* x, const uint8_t* w, const half* scales,
            void* y, int m, int n, int k) {
    if constexpr (!NF4) {
        const bool aligned = ((reinterpret_cast<uintptr_t>(w) & 7u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                             ((k & 63) == 0);
        if (aligned) {
            auto run_fast = [&](auto batch) {
                constexpr int B = decltype(batch)::value;
                const dim3 grid(n, (m + B - 1) / B);
                int8_fast<T, B><<<grid, 32, 0, stream>>>(
                    static_cast<const T*>(x), reinterpret_cast<const int8_t*>(w), scales,
                    static_cast<T*>(y), m, n, k);
            };
            if (m == 1) { run_fast(std::integral_constant<int, 1>{}); return; }
            if (m == 2) { run_fast(std::integral_constant<int, 2>{}); return; }
            run_fast(std::integral_constant<int, 4>{});
            return;
        }
    }
    auto run = [&](auto batch) {
        constexpr int B = decltype(batch)::value;
        const dim3 grid((n + 3) / 4, (m + B - 1) / B);
        linear<T, B, NF4><<<grid, 128, 0, stream>>>(
            static_cast<const T*>(x), w, scales, static_cast<T*>(y), m, n, k);
    };
    if (m == 1) run(std::integral_constant<int, 1>{});
    else run(std::integral_constant<int, 4>{});
}

// One lane owns eight consecutive values. Only promise vector alignment for
// aligned views. Slices with a nonzero storage offset can still be contiguous.
template<class Vec, bool Aligned, class T>
__device__ __forceinline__ void load8(T (&dst)[8], const T* src) {
    static_assert(sizeof(Vec) == sizeof(dst));
    if constexpr (Aligned) {
        const Vec v = *reinterpret_cast<const Vec*>(src);
        std::memcpy(dst, &v, sizeof(v));
    } else {
        std::memcpy(dst, src, sizeof(dst));
    }
}

// Convert each lane's eight packed weights once for the entire token tile.
template<bool Aligned>
__device__ __forceinline__ void hc_weights(float (&qf)[8], const int8_t* w) {
    int8_t q[8];
    load8<int2, Aligned>(q, w);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qf[i] = float(q[i]);
}

// Both operands of each product (int8 and an FP16/BF16 activation)
// multiply exactly in FP32. Apply the common group scale once per lane.
template<class T>
__device__ __forceinline__ float dot8(const float (&q)[8], const T* x) {
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        a = fmaf(q[i], float(x[i]), a);
        b = fmaf(q[i + 1], float(x[i + 1]), b);
    }
    return a + b;
}

constexpr int DownThreads = 256;
template<class T, int Batch, bool Qwen>
__global__ void hc_down(const T* __restrict__ x, const int8_t* __restrict__ w, const half* __restrict__ scales,
                        T* __restrict__ low, T* __restrict__ inject, int m, int width, int rank, int hc) {
    const int k = Qwen ? 8192 : width;
    constexpr int Warps = DownThreads / 32;
    const int row = blockIdx.x, first = blockIdx.y * Batch;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    float acc[Batch] = {};
    // Fixed row partition and reduction tree for every token, including tails.
    #pragma unroll (Qwen ? 4 : 1)
    for (size_t j = size_t(tid) * 8; j < size_t(k); j += size_t(DownThreads) * 8) {
        const size_t idx = size_t(row) * size_t(k) + j;
        const float scale = float(scales[idx / 64]);
        float qf[8];
        hc_weights<Qwen>(qf, w + idx);
        #pragma unroll
        for (int t = 0; t < Batch; ++t) {
            T vals[8];
            load8<uint4, Qwen>(vals, x + size_t(min(first + t, m - 1)) * size_t(k) + j);
            acc[t] = fmaf(dot8(qf, vals), scale, acc[t]);
        }
    }
    __shared__ float partial[Batch][Warps];
    #pragma unroll
    for (int t = 0; t < Batch; ++t) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], d);
        if (!lane) partial[t][warp] = acc[t];
    }
    __syncthreads();
    // One warp finishes each token using the same tree for every tile size.
    static_assert(Batch <= Warps);
    if (warp >= Batch || first + warp >= m) return;
    float v = lane < Warps ? partial[warp][lane] : 0.f;
    #pragma unroll
    for (int d = Warps / 2; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    if (!lane) {
        if (row < rank) {
            // Match vLLM's eager Linear -> hc_silu activation rounding boundary.
            const float u = float(T(v)) / float(hc);
            low[size_t(first + warp) * rank + row] = T(u / (1.f + expf(-u)));
        } else {
            inject[size_t(first + warp) * hc + (row - rank)] = T(v);
        }
    }
}

constexpr int UpWarps = 8;
template<class T, int Batch, bool Qwen>
__global__ void hc_up(const T* __restrict__ low, const T* __restrict__ x, const int8_t* __restrict__ w,
                      const half* __restrict__ scales, T* __restrict__ out, int m, int dim, int rank, int count) {
    const int k = Qwen ? 256 : rank, hc = Qwen ? 4 : count;
    const int first = blockIdx.y * Batch;
    const int lane = threadIdx.x % 32, col = blockIdx.x * UpWarps + threadIdx.x / 32;
    extern __shared__ __align__(16) float staged[];
    if (k <= 1024) {
        // Store each group as [two halves][eight lanes][four floats].
        // Each float4 load then spans all 32 banks across the eight lanes.
        for (int i = threadIdx.x; i < k; i += UpWarps * 32) {
            const int half_group = (i / 4) % 2;
            const int pos = (i / 64) * 64 + half_group * 32 + ((i / 8) % 8) * 4 + i % 4;
            #pragma unroll
            for (int t = 0; t < Batch; ++t) {
                staged[t * k + pos] = float(low[size_t(min(first + t, m - 1)) * k + i]);
            }
        }
        __syncthreads();
    }
    if (col >= dim) return;
    // A warp mixes one column. Four independent 8-lane groups evaluate
    // four streams concurrently, then mix one token per lane in stream order.
    const int token = lane & 7;
    float mix = 0.f;
    for (int base = 0; base < hc; base += 4) {
        const int s = base + lane / 8;
        const int row = (s < hc ? s : 0) * dim + col;
        float gate[Batch] = {};
        #pragma unroll (Qwen ? 4 : 1)
        for (size_t group = 0; group < size_t(k); group += 64) {
            const size_t j = group + size_t(lane & 7) * 8;
            const size_t idx = size_t(row) * size_t(k) + j;
            const float scale = float(scales[idx / 64]);
            float qf[8];
            hc_weights<Qwen>(qf, w + idx);
            #pragma unroll
            for (int t = 0; t < Batch; ++t) {
                float dot;
                if (k <= 1024) {
                    const auto* src = reinterpret_cast<const float4*>(staged + size_t(t) * size_t(k) + group) + (lane & 7);
                    const float4 pair[2] = {src[0], src[8]};
                    float vals[8];
                    std::memcpy(vals, pair, sizeof(vals));
                    dot = dot8(qf, vals);
                } else {
                    T vals[8];
                    load8<uint4, Qwen>(vals, low + size_t(min(first + t, m - 1)) * size_t(k) + j);
                    dot = dot8(qf, vals);
                }
                gate[t] = fmaf(dot, scale, gate[t]);
            }
        }
        float selected = 0.f;
        #pragma unroll
        for (int t = 0; t < Batch; ++t) {
            float g = gate[t];
            #pragma unroll
            for (int d = 4; d; d >>= 1) g += __shfl_xor_sync(0xffffffff, g, d, 8);
            if (token == t) selected = g;
        }
        // Each group now has one lane per token. Round the eager gate
        // before sigmoid and shuffle across streams in their original order.
        float value = 0.f;
        if (token < Batch && first + token < m) {
            const float sigmoid = 1.f / (1.f + expf(-float(T(selected))));
            value = float(x[size_t(first + token) * dim * hc + row]) * sigmoid;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (base + i < hc) mix += __shfl_sync(0xffffffff, value, i * 8 + token);
        }
    }
    if (lane < Batch && first + lane < m) out[size_t(first + lane) * dim + col] = T(mix / float(hc));
}

template<class F>
void launch_hc(int m, int bf16, bool fast, const void* input, F run) {
    auto dispatch = [&](const auto* x, auto batch) {
        if (fast) run(x, batch, std::true_type{});
        else run(x, batch, std::false_type{});
    };
    auto launch_batch = [&](const auto* x) {
        if (m == 1) dispatch(x, std::integral_constant<int, 1>{});
        else if (m == 2) dispatch(x, std::integral_constant<int, 2>{});
        else if (m <= 4) dispatch(x, std::integral_constant<int, 4>{});
        else dispatch(x, std::integral_constant<int, 8>{});
    };
    if (bf16) launch_batch(static_cast<const __nv_bfloat16*>(input));
    else launch_batch(static_cast<const half*>(input));
}
} // namespace

extern "C" __attribute__((visibility("default")))
int utq_aux_linear(cudaStream_t stream, const void* x, const uint8_t* w, const half* scales,
                   void* y, int m, int n, int k, int bf16, int packed) {
    if (!m) return 0;
    if (bf16) {
        if (packed) launch<__nv_bfloat16, true>(stream, x, w, scales, y, m, n, k);
        else launch<__nv_bfloat16, false>(stream, x, w, scales, y, m, n, k);
    } else {
        if (packed) launch<half, true>(stream, x, w, scales, y, m, n, k);
        else launch<half, false>(stream, x, w, scales, y, m, n, k);
    }
    return int(cudaGetLastError());
}

extern "C" __attribute__((visibility("default")))
int utq_aux_nf4(cudaStream_t stream, const uint8_t* w, const half* scales, const int64_t* ids,
                void* y, int64_t first, int64_t rows, int groups, int64_t count, int bf16) {
    if (!count) return 0;
    const unsigned grid = (count + 3) / 4;
    if (bf16) {
        gather<<<grid, 128, 0, stream>>>(w, scales, ids, static_cast<__nv_bfloat16*>(y), first, rows, groups, count);
    } else {
        gather<<<grid, 128, 0, stream>>>(w, scales, ids, static_cast<half*>(y), first, rows, groups, count);
    }
    return int(cudaGetLastError());
}

extern "C" __attribute__((visibility("default")))
int utq_hc_down_silu_int8(cudaStream_t stream, const void* x, const int8_t* w, const half* scales,
                          void* low, void* inject, int m, int k, int rank, int hc, int bf16) {
    if (!m) return 0;
    auto run = [&](const auto* input, auto batch, auto qwen) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
        constexpr int B = decltype(batch)::value;
        const dim3 grid(rank + (inject ? hc : 0), (m + B - 1) / B);
        hc_down<T, B, decltype(qwen)::value><<<grid, DownThreads, 0, stream>>>(
            input, w, scales, static_cast<T*>(low), static_cast<T*>(inject), m, k, rank, hc);
    };
    const bool fast = k == 8192 && !(uintptr_t(w) & 7) && !(uintptr_t(x) & 15);
    launch_hc(m, bf16, fast, x, run);
    return int(cudaGetLastError());
}

extern "C" __attribute__((visibility("default")))
int utq_hc_up_gate_mix_int8(cudaStream_t stream, const void* low, const void* x, const int8_t* w,
                            const half* scales, void* out, int m, int dim, int rank, int hc, int bf16) {
    if (!m) return 0;
    auto run = [&](const auto* input, auto batch, auto qwen) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
        constexpr int B = decltype(batch)::value;
        const dim3 grid((dim + UpWarps - 1) / UpWarps, (m + B - 1) / B);
        const int smem = rank <= 1024 ? B * rank * sizeof(float) : 0;
        hc_up<T, B, decltype(qwen)::value><<<grid, 32 * UpWarps, smem, stream>>>(
            input, static_cast<const T*>(x), w, scales, static_cast<T*>(out), m, dim, rank, hc);
    };
    const bool fast = rank == 256 && hc == 4 && !(uintptr_t(w) & 7);
    launch_hc(m, bf16, fast, low, run);
    return int(cudaGetLastError());
}
