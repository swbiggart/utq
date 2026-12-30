// SPDX-License-Identifier: Apache-2.0
// Compare identical weight bytes against a baseline checkout in one process.
// git show <base>:kernels/cuda/kernels_utq.cuh > "$BUILD/reference.cuh"
// nvcc -std=c++17 -O3 -arch=native -Iinclude -Ikernels/cuda -I"$BUILD" tests/bench_cuda_reconstruction.cu -o bench
// ./bench [minimum_weight_bank_MiB=320] [rounds=15]  (use 0 for one copy, reused)
// Define QUICK for the 1024-entry codebook at 4, 5 and 6 bits only.
#include "utq_v1.h"
namespace stock {
using namespace utq;
}
#define utq stock
#include "reference.cuh"
#undef utq
#include "kernels_utq.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(cudaError_t status, int line) {
    if (status == cudaSuccess)
        return;
    std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
    std::exit(1);
}
#define CUDA(call) check((call), __LINE__)

template <class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CUDA(cudaMalloc(&p, sizeof(T) * n)); }
    ~Buffer() { CUDA(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void assign(const T* src, size_t n) { CUDA(cudaMemcpy(p, src, sizeof(T) * n, cudaMemcpyHostToDevice)); }
};

// Any bit pattern in a circular tile is valid. Fill the transposed representation
// once per shape and use the same allocation for both implementations.
__global__ void fill(unsigned* words, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned a = i * 0xd2511f53u + 0x235427abu;
        a = (a ^ (a >> 16)) * 0x38fd6835u;
        words[i] = a ^ (a >> 12);
    }
}

enum Op { Dense, Fused, Gate, Down, Experts, Strip };
struct Shape {
    Op op;
    int n, k, slots, split;
    const char* name;
    bool masked = false;
};

template <class Desc> static Desc describe(int n, int k, const unsigned* words, const float* scales) {
    Desc d{};
    d.K = k;
    d.total_n_rt = d.rt_end[0] = n / 32;
    d.orig_n[0] = d.out_stride = n;
    d.num_projs = 1;
    d.words[0] = words;
    d.s_row[0] = scales;
    return d;
}

// Switch only the namespace. Match the FP32 split-K reduction and FWHT in both paths.
#define RUN_KERNEL(NS)                                                                                                 \
    do {                                                                                                               \
        if (op == Experts) {                                                                                           \
            NS::utq_moe_decode_gu_swiglu_kernel<C, R, true><<<dim3(n / 32, slots, split), 256, 0, stream>>>(           \
                w, scales.p, w + stride / 3, scales.p + n * slots, nullptr, ids.p, part.p, act.p, lut.p, n, k, slots,  \
                slots, slots, split, 0u, 0.f, 0.f, reinterpret_cast<uint16_t*>(x.p), signs.p);                         \
            if (split > 1) {                                                                                           \
                NS::utq_moe_splitk_swiglu_reduce_kernel<<<dim3((n + 255) / 256, slots), 256, 0, stream>>>(             \
                    part.p, scales.p, scales.p + n * slots, ids.p, act.p, n, slots, slots, split, 0u, 0.f, 0.f);       \
            }                                                                                                          \
            NS::utq_moe_decode_down_kernel<C, R, true><<<dim3((k + 63) / 64, slots), 128, 0, stream>>>(                \
                w + 2 * (stride / 3), scales.p + 2 * n * slots, nullptr, ids.p, nullptr, slots_out.p, lut.p, k, n,     \
                slots, slots, 1, act.p, signs.p + k / 32);                                                             \
            NS::utq_moe_reduce_bf16_kernel<<<(k + 255) / 256, 256, 0, stream>>>(slots_out.p, weights.p, ids.p,         \
                                                                                nullptr, out, 1, slots, k, k, slots);  \
        } else if (op == Gate) {                                                                                       \
            NS::utq_moe_decode_gu_swiglu_kernel<C, R, false><<<dim3(n / 32, slots), 256, 0, stream>>>(                 \
                w, scales.p, w + stride / 2, scales.p + n * slots, x.p, ids.p, nullptr, reinterpret_cast<float*>(out), \
                lut.p, n, k, slots, slots, slots, 1, 0u, 0.f, 0.f);                                                    \
        } else if (op == Down) {                                                                                       \
            NS::utq_moe_decode_down_kernel<C, R, false><<<dim3((n + 63) / 64, slots), 128, 0, stream>>>(               \
                w, scales.p, x.p, ids.p, nullptr, reinterpret_cast<float*>(out), lut.p, n, k, slots, slots, 1);        \
        } else if (op == Strip) {                                                                                      \
            NS::utq_dequant_dense_bf16_kernel<C, R>                                                                    \
                <<<dim3(k / 128, n / 32), 128, 0, stream>>>(w, scales.p, lut.p, out, 0, n, k);                         \
        } else {                                                                                                       \
            auto d = describe<NS::UtqFusedDenseDesc>(n, k, w, scales.p);                                               \
            dim3 grid((n + 63) / 64, 1, split);                                                                        \
            if (op == Fused) {                                                                                         \
                NS::utq_dense_decode_bf16_kernel<C, R, 1, true><<<grid, 256, 2 * k, stream>>>(                         \
                    d, x.p, part.p, out, lut.p, 1, split, reinterpret_cast<uint16_t*>(x.p), signs.p, k);               \
            } else {                                                                                                   \
                NS::utq_dense_decode_bf16_kernel<C, R, 1, false>                                                       \
                    <<<grid, 256, 0, stream>>>(d, x.p, part.p, out, lut.p, 1, split);                                  \
            }                                                                                                          \
            if (split > 1)                                                                                             \
                NS::utq_dense_splitk_reduce_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d, part.p, out, 1,        \
                                                                                             split);                   \
        }                                                                                                              \
    } while (0)

template <unsigned C, unsigned R> void measure(Shape shape, int cache_mib, int rounds) {
    const Op op = shape.op;
    const int n = shape.n, k = shape.k, slots = shape.slots, split = shape.split;
    const char* label = shape.name;
    const size_t stride = size_t(n) * k * slots * R / 64 * (op == Experts ? 3 : op == Gate ? 2 : 1);
    const int copies = std::max<size_t>(1, ((size_t(cache_mib) << 20) + stride * 4 - 1) / (stride * 4));
    const size_t count = op == Experts ? k : size_t(n) * slots * (op == Strip ? k : (op == Gate || op == Down ? 2 : 1));
    const int part_count = split * n * (op == Experts ? 2 * slots : 1);
    const int scale_count = (2 * n + (op == Experts ? k : 0)) * slots;
    const int sign_count = (k + (op == Experts ? n : 0)) / 32;
    Buffer<unsigned> words(stride * copies), ids(slots), signs(sign_count);
    Buffer<float> scales(scale_count), part(part_count), weights(slots), act(n * slots), slots_out(k * slots);
    Buffer<__nv_bfloat16> x(k * slots);
    Buffer<int8_t> lut(utq::codebook_full_size(C));
    Buffer<uint16_t> y(count);
    std::mt19937 gen(1234567);
    std::vector<int8_t> table(utq::codebook_full_size(C));
    utq::build_signed_luts(C, table.data());
    lut.assign(table.data(), table.size());
    std::vector<__nv_bfloat16> inputs(k * slots);
    for (auto& f : inputs)
        f = __float2bfloat16_rn((int(gen() % 16384) - 8192) / 2048.f);
    x.assign(inputs.data(), inputs.size());
    std::vector<float> mix(slots);
    for (int i = 0; i < slots; ++i)
        mix[i] = 2.f * (i + 1) / (slots * (slots + 1));
    weights.assign(mix.data(), slots);
    std::vector<float> scale(scale_count);
    for (auto& f : scale)
        f = (gen() % 10000 + 1) / 250000.f;
    scales.assign(scale.data(), scale.size());
    std::vector<unsigned> route(slots);
    for (int i = 0; i < slots; ++i)
        route[i] = slots - 1 - i;
    if (shape.masked) {
        route[1] = 0xffffffffu;
        route[2] = route[0];
        route[7] = slots;
    }
    ids.assign(route.data(), slots);
    fill<<<(stride * copies + 255) / 256, 256>>>(words.p, stride * copies);
    fill<<<(sign_count + 255) / 256, 256>>>(signs.p, sign_count);
    CUDA(cudaGetLastError());
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    auto issue = [&](int which, int copy) {
        const unsigned* w = words.p + stride * copy;
        uint16_t* out = y.p;
        if (which && op == Fused && C == 2 && R == 10 && split == 1 && k == 512) {
            auto d = describe<utq::UtqFusedDenseDesc>(n, k, w, scales.p);
            utq::utq_dense_fixed_kernel<512><<<n / 32, 256, 0, stream>>>(
                d, reinterpret_cast<uint16_t*>(x.p), signs.p, nullptr, lut.p, out);
            return;
        }
        if (which && op == Fused && C == 2 && R == 10 && split > 1 && k == 1024 * split) {
            auto d = describe<utq::UtqFusedDenseDesc>(n, k, w, scales.p);
            utq::utq_dense_fixed_kernel<1024><<<dim3(n / 32, 1, split), 256, 0, stream>>>(
                d, reinterpret_cast<uint16_t*>(x.p), signs.p, part.p, lut.p, nullptr);
            utq::utq_dense_splitk_reduce_bf16_kernel<<<(n + 127) / 128, 128, 0, stream>>>(d, part.p, out, 1, split);
        } else if (which && op == Experts && C == 2 && R == 8 && n == 512 && k == 2048 && slots == 8) {
            if (split == 2) {
                utq::utq_moe128_kernel<false><<<dim3(16, 8, 4), 256, 0, stream>>>(
                    w, w + stride / 3, nullptr, ids.p, slots, reinterpret_cast<uint16_t*>(x.p), nullptr,
                    signs.p, lut.p, part.p);
                utq::utq_moe_splitk_swiglu_reduce_kernel<<<dim3(2, slots), 256, 0, stream>>>(
                    part.p, scales.p, scales.p + n * slots, ids.p, act.p, n, slots, slots, split, 0u, 0.f, 0.f);
            } else {
                utq::utq_moe_decode_gu_swiglu_kernel<2, 8, true><<<dim3(16, slots), 256, 0, stream>>>(
                    w, scales.p, w + stride / 3, scales.p + n * slots, nullptr, ids.p, part.p, act.p, lut.p, n, k,
                    slots, slots, slots, 1, 0u, 0.f, 0.f, reinterpret_cast<uint16_t*>(x.p), signs.p);
            }
            utq::utq_moe128_kernel<true><<<dim3(64, 8), 128, 0, stream>>>(
                w + 2 * (stride / 3), nullptr, scales.p + 2 * n * slots, ids.p, slots, nullptr,
                act.p, signs.p + k / 32, lut.p, slots_out.p);
            utq::utq_reduce8_kernel<<<32, 64, 0, stream>>>(slots_out.p, weights.p, ids.p, out, slots);
        } else if (which)
            RUN_KERNEL(utq);
        else
            RUN_KERNEL(stock);
    };
    // Poison all written buffers differently before comparing the first bank.
    // Include FP32 intermediates so BF16 rounding cannot conceal a mismatch.
    struct Region {
        void* ptr;
        size_t bytes;
    };
    std::vector<Region> written{{y.p, count * sizeof(uint16_t)}};
    if (split > 1)
        written.push_back({part.p, part_count * sizeof(float)});
    if (op == Experts) {
        written.push_back({act.p, n * slots * sizeof(float)});
        written.push_back({slots_out.p, k * slots * sizeof(float)});
    }
    std::vector<std::vector<unsigned char>> reference(written.size());
    for (int j = 0; j < 2; ++j) {
        for (const auto& region : written)
            CUDA(cudaMemset(region.ptr, j ? 0x93 : 0x54, region.bytes));
        issue(j, 0);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < written.size(); ++i) {
            const auto& region = written[i];
            std::vector<unsigned char> bytes(region.bytes);
            CUDA(cudaMemcpy(bytes.data(), region.ptr, region.bytes, cudaMemcpyDeviceToHost));
            if (!j)
                reference[i].swap(bytes);
            else if (bytes != reference[i]) {
                std::fprintf(stderr, "FAIL cb=%u R=%u %s region=%zu\n", C, R, label, i);
                std::exit(1);
            }
        }
    }
    // Graph replay amortizes CPU submission. Each sweep cycles through the entire weight bank.
    cudaGraphExec_t graph[2];
    // Average multiple sweeps to limit event timer quantization on short graphs.
    const int repeats = std::max(2, int((size_t(640) << 20) / (stride * 4 * copies)));
    cudaEvent_t begin, end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    for (int j = 0; j < 2; ++j) {
        cudaGraph_t capture;
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < copies; ++i)
            issue(j, i);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamEndCapture(stream, &capture));
        CUDA(cudaGraphInstantiate(&graph[j], capture, nullptr, nullptr, 0));
        CUDA(cudaGraphDestroy(capture));
    }
    // Each timed sample follows one untimed graph launch. Alternate baseline and candidate order.
    auto time = [&](int j) {
        CUDA(cudaGraphLaunch(graph[j], stream));
        CUDA(cudaEventRecord(begin, stream));
        for (int i = 0; i < repeats; ++i)
            CUDA(cudaGraphLaunch(graph[j], stream));
        CUDA(cudaEventRecord(end, stream));
        CUDA(cudaEventSynchronize(end));
        float elapsed;
        CUDA(cudaEventElapsedTime(&elapsed, begin, end));
        return 1000. * elapsed / (copies * repeats);
    };
    std::vector<double> samples[2], ratio;
    for (int r = 0; r < rounds + 3; ++r) {
        double t[2];
        for (int j = 0; j < 2; ++j)
            t[j ^ (r & 1)] = time(j ^ (r & 1));
        if (r < 3)
            continue;
        for (int j = 0; j < 2; ++j)
            samples[j].push_back(t[j]);
        ratio.push_back(t[0] / t[1]);
    }
    for (int j = 0; j < 2; ++j) {
        CUDA(cudaGraphExecDestroy(graph[j]));
        std::sort(samples[j].begin(), samples[j].end());
    }
    std::sort(ratio.begin(), ratio.end());
    std::printf("%u,%.1f,%s,%d,%d,%d,%d,%zu,%d,%.3f,%.3f,%.4f,%.4f,%.4f\n", C, R / 2., label, n, k, slots, split,
                stride * 4, copies, samples[0][rounds / 2], samples[1][rounds / 2], ratio[rounds / 2],
                ratio[rounds / 10], ratio[rounds - 1 - rounds / 10]);
    std::fflush(stdout);
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaStreamDestroy(stream));
}
#undef RUN_KERNEL

template <unsigned C, unsigned R> void run(int mib, int rounds, int sms) {
    if constexpr (C == 2 && R == 8) {
        for (int sk : {1, 2}) {
            measure<C, R>({Experts, 512, 2048, 8, sk, "routed"}, mib, rounds);
            measure<C, R>({Experts, 512, 2048, 8, sk, "masked", true}, mib, rounds);
        }
    }
    if constexpr (C == 2 && R == 10) {
        measure<C, R>({Fused, 2048, 512, 1, 1, "direct"}, mib, rounds);
        measure<C, R>({Fused, 1024, 2048, 1, 2, "narrow"}, mib, rounds);
        measure<C, R>({Fused, 2080, 4096, 1, 4, "odd_tiles"}, mib, rounds);
        measure<C, R>({Fused, 12288, 2048, 1, 2, "wide_split"}, mib, rounds);
    }
    // Runtime default for these shapes at one token with shared signs and sufficient scratch.
    // Dense has 128 CTAs before splitting. Gate/up has 256. Down is capped by K=1024.
    const int target = (2 * 128 >= 3 * sms ? 3 : 4) * sms;
    const int dense_sk = std::min(4, (target + 127) / 128);
    const int gate_sk = std::min(4, (2 * sms + 255) / 256);
    for (Shape s : {Shape{Dense, 8192, 4096, 1, 4, "dense"}, Shape{Fused, 8192, 4096, 1, dense_sk, "fused"},
                    Shape{Dense, 65536, 4096, 1, 1, "wide"}, Shape{Gate, 1024, 4096, 8, 1, "gate_up"},
                    Shape{Down, 4096, 1024, 8, 1, "down"}, Shape{Experts, 1024, 4096, 8, gate_sk, "experts"},
                    Shape{Strip, 4096, 4096, 1, 1, "dequant"}})
        measure<C, R>(s, mib, rounds);
}

int main(int argc, char** argv) {
    const int mib = argc > 1 ? std::atoi(argv[1]) : 320;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 15;
    if (argc > 3 || mib < 0 || mib > 1024 || rounds < 3 || rounds > 101 || rounds % 2 == 0) {
        std::fprintf(stderr, "Usage: %s [0..1024 MiB] [odd rounds, 3..101]\n", argv[0]);
        return 2;
    }
    cudaDeviceProp p;
    CUDA(cudaGetDeviceProperties(&p, 0));
    std::fprintf(stderr, "%s sm_%d%d, SMs %d, L2 %d, %d rounds, min weight bank %d MiB\n", p.name, p.major, p.minor,
                 p.multiProcessorCount, p.l2CacheSize, rounds, mib);
    std::puts("cb,bpw,op,N,K,slots,split,bytes,copies,base_us,new_us,speedup,p10,p90");
    run<2, 8>(mib, rounds, p.multiProcessorCount);
    run<2, 10>(mib, rounds, p.multiProcessorCount);
    run<2, 12>(mib, rounds, p.multiProcessorCount);
#ifndef QUICK
    run<1, 8>(mib, rounds, p.multiProcessorCount);
    run<1, 10>(mib, rounds, p.multiProcessorCount);
    run<1, 12>(mib, rounds, p.multiProcessorCount);
    run<2, 9>(mib, rounds, p.multiProcessorCount);
    run<2, 11>(mib, rounds, p.multiProcessorCount);
    run<1, 9>(mib, rounds, p.multiProcessorCount);
    run<1, 11>(mib, rounds, p.multiProcessorCount);
#endif
}
