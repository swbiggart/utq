// SPDX-License-Identifier: Apache-2.0
// Qwen4 sparse attention. One CTA owns a row. Visible block IDs form a prefix.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include <stdint.h>

namespace {
template<int Threads, int Items>
__device__ __forceinline__ void ranked(const float* x, int n, int* dst, void* temp) {
    using Sort = cub::BlockRadixSort<float, Threads, Items, int>;
    float scores[Items];
    int ids[Items];
    // Stable descending order gives lower IDs priority, including at the
    // cutoff and for real -inf scores tied with the padding at the end.
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int j = threadIdx.x * Items + i;
        ids[i] = j;
        scores[i] = j < n ? x[j] : -CUDART_INF_F;
    }
    auto& storage = *reinterpret_cast<typename Sort::TempStorage*>(temp);
    Sort(storage).SortDescendingBlockedToStriped(scores, ids);
    #pragma unroll
    for (int i = 0; i < 512 / Threads; ++i) {
        int j = threadIdx.x + i * Threads;
        dst[j] = j < n ? ids[i] : -1;
    }
}

template<int T, int W>
__global__ void select512(const float* __restrict__ x, const int* __restrict__ vis,
                          int* __restrict__ dst, int stride, int width, int out_stride) {
    // The graph fixes the physical stride. Select the sort size per row on the device.
    __shared__ union {
        typename cub::BlockRadixSort<float, T, 512/T, int>::TempStorage small;
        typename cub::BlockRadixSort<float, T, 1024/T, int>::TempStorage medium;
        typename cub::BlockRadixSort<float, T, (W < 2048 ? W : 2048)/T, int>::TempStorage large;
        typename cub::BlockRadixSort<float, T, W/T, int>::TempStorage full;
    } temp;
    int r = blockIdx.x;
    int n = min(width, max(0, vis[r]));
    x += int64_t(r) * stride;
    dst += int64_t(r) * out_stride;
    if (n <= 512) ranked<T, 512/T>(x, n, dst, &temp.small);
    else if (n <= 1024) ranked<T, 1024/T>(x, n, dst, &temp.medium);
    else if constexpr (W >= 2048) {
        if (n <= 2048) ranked<T, 2048/T>(x, n, dst, &temp.large);
        else if constexpr (W > 2048) ranked<T, W/T>(x, n, dst, &temp.full);
    }
}
}  // namespace

extern "C" __attribute__((visibility("default")))
int utq_qsa_select512(cudaStream_t stream, const float* x, const int* vis, int* dst,
                      int rows, int stride, int width, int out_stride) {
    if (!x || !vis || !dst || rows <= 0 || width < 512 || width > 4608 || stride < width || out_stride < 512)
        return -1;
    if (width <= 1024) select512<128, 1024><<<rows, 128, 0, stream>>>(x, vis, dst, stride, width, out_stride);
    else if (width <= 2048) select512<256, 2048><<<rows, 256, 0, stream>>>(x, vis, dst, stride, width, out_stride);
    else select512<256, 4608><<<rows, 256, 0, stream>>>(x, vis, dst, stride, width, out_stride);
    return static_cast<int>(cudaGetLastError());
}
