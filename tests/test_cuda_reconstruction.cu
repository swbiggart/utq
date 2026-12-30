// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA conformance test. Build with nvcc -std=c++17 -O3 -Iinclude -Ikernels/cuda.
// Pass spec/luts.bin as an optional argument to check the generated host tables against the frozen bytes.
#include "kernels_utq.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace {

void check(cudaError_t error, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(error));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) check((call), __LINE__)

struct Result {
    unsigned failures;
    unsigned completed;
    unsigned group, tile, lane, element, got, want;
};

template <unsigned T, unsigned R>
__device__ __forceinline__ void compare_tile(const utq::UtqLmHalf<R>& loaded, unsigned group, unsigned half_idx,
                                             unsigned lane, const uint32_t* canonical, Result* result) {
    const unsigned tile = 4 * half_idx + T;
    uint32_t actual[8], expected[8];
    loaded.template unpack<T>(half_idx, lane, actual);
    utq::lane_states_rt(canonical + (8 * group + tile) * (4 * R), R, lane, expected);
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        if (actual[j] != expected[j] && atomicAdd(&result->failures, 1u) == 0u) {
            result->group = group;
            result->tile = tile;
            result->lane = lane;
            result->element = j;
            result->got = actual[j];
            result->want = expected[j];
        }
    }
}

template <unsigned R>
__global__ void check_halves(const uint32_t* canonical, const uint32_t* lm, unsigned groups, Result* result) {
    // Each warp owns one complete half group, including lanes wrapping back to the end of the ring.
    const unsigned h = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned group = h / 2;
    if (group >= groups) return;
    const unsigned lane = threadIdx.x % 32;
    const auto loaded = utq::UtqLmHalf<R>::load(lm, h, lane);
    compare_tile<0>(loaded, group, h % 2, lane, canonical, result);
    compare_tile<1>(loaded, group, h % 2, lane, canonical, result);
    compare_tile<2>(loaded, group, h % 2, lane, canonical, result);
    compare_tile<3>(loaded, group, h % 2, lane, canonical, result);
    if (lane == 0) atomicAdd(&result->completed, 1u);
}

template <unsigned R>
unsigned test_rate() {
    constexpr unsigned stride = 32 * R;
    constexpr unsigned bits = 32 * stride;
    constexpr unsigned groups = bits + 5;
    std::vector<uint32_t> raw(groups * stride, 0);
    // Sweep every bit of the full eight-tile group separately. This catches cross-tile leakage.
    for (unsigned b = 0; b < bits; ++b) raw[b * stride + b / 32] = 1u << (b % 32);
    std::mt19937 rng(0x6b859e4du + R);
    for (unsigned w = 0; w < stride; ++w) {
        // Group 'bits' remains zero.
        raw[(bits + 1) * stride + w] = 0xffffffffu;
        raw[(bits + 2) * stride + w] = w % 2 ? 0x55555555u : 0xaaaaaaaau;
        raw[(bits + 3) * stride + w] = 0x80000001u ^ (w * 0x9e3779b9u);
        raw[(bits + 4) * stride + w] = rng();
    }

    const size_t bytes = raw.size() * sizeof(uint32_t);
    uint32_t *canonical, *lm;
    Result* result;
    CUDA_CHECK(cudaMalloc(&canonical, bytes));
    CUDA_CHECK(cudaMalloc(&lm, bytes));
    CUDA_CHECK(cudaMalloc(&result, sizeof(Result)));
    CUDA_CHECK(cudaMemset(result, 0, sizeof(Result)));
    CUDA_CHECK(cudaMemcpy(canonical, raw.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(lm, canonical, bytes, cudaMemcpyDeviceToDevice));
    // A short grid exercises the in-place transcoder's warp stride and partial final block.
    utq::utq_transcode_v1_to_lm_kernel<R><<<64, 128>>>(lm, groups);
    CUDA_CHECK(cudaGetLastError());
    check_halves<R><<<(groups + 1) / 2, 128>>>(canonical, lm, groups, result);
    CUDA_CHECK(cudaGetLastError());
    Result host{};
    CUDA_CHECK(cudaMemcpy(&host, result, sizeof(host), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(result));
    CUDA_CHECK(cudaFree(lm));
    CUDA_CHECK(cudaFree(canonical));
    if (host.failures || host.completed != 2 * groups) {
        std::fprintf(stderr, "bpw_x2=%u: %u/%u halves, %u mismatches. First group=%u tile=%u lane=%u "
                             "element=%u got=%08x want=%08x\n",
                     R, host.completed, groups * 2, host.failures, host.group, host.tile, host.lane,
                     host.element, host.got, host.want);
        std::exit(1);
    }
    return groups * 8 * 32 * 8;
}

template <unsigned C>
__global__ void lookup_all(const int8_t* table, uint32_t* out) {
    __shared__ utq::UtqLutSmem<C> lut;
    __shared__ utq::UtqLutSmem<C, true> compact;
    compact.load(table, threadIdx.x);
    lut.load(table, threadIdx.x);
    __syncthreads();
    const unsigned state = blockIdx.x * blockDim.x + threadIdx.x;
    out[state] = __float_as_uint(lut.lookup_i8_f32(state));
    out[65536 + state] = __float_as_uint(compact.lookup_i8_f32(state));
}

template <unsigned C>
void test_lut(std::ifstream* frozen) {
    const unsigned size = utq::codebook_full_size(C);
    std::vector<int8_t> table(size);
    utq::build_signed_luts(C, table.data());
    if (frozen) {
        std::vector<int8_t> bytes(size);
        if (!frozen->read(reinterpret_cast<char*>(bytes.data()), size) || table != bytes) {
            std::fprintf(stderr, "Codebook %u differs from the supplied LUT file\n", C);
            std::exit(1);
        }
    }

    constexpr unsigned states = 65536;
    int8_t* device_table;
    uint32_t* output;
    std::vector<uint32_t> actual(2 * states);
    CUDA_CHECK(cudaMalloc(&device_table, size));
    CUDA_CHECK(cudaMalloc(&output, actual.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(device_table, table.data(), size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0xff, actual.size() * sizeof(uint32_t)));
    lookup_all<C><<<states / 256, 256>>>(device_table, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(actual.data(), output, actual.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(device_table));

    // Compare signed FP32 bit patterns, including the sign of zero. Use the full canonical host table.
    for (unsigned state = 0; state < states; ++state) {
        const uint32_t h = state * 0x6b859e4du;
        const float expected = static_cast<float>(table[h >> utq::codebook_shift(C)]);
        uint32_t want;
        std::memcpy(&want, &expected, sizeof(want));
        if (actual[state] != want || actual[states + state] != want) {
            std::fprintf(stderr, "Codebook %u state=%04x signed=%08x compact=%08x want=%08x\n",
                         C, state, actual[state], actual[states + state], want);
            std::exit(1);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::fprintf(stderr, "Usage: %s [spec/luts.bin]\n", argv[0]);
        return 2;
    }
    std::ifstream input;
    if (argc == 2) {
        input.open(argv[1], std::ios::binary);
        if (!input) {
            std::fprintf(stderr, "Could not open %s\n", argv[1]);
            return 1;
        }
    }
    std::ifstream* frozen = argc == 2 ? &input : nullptr;
    test_lut<0>(frozen);
    test_lut<1>(frozen);
    test_lut<2>(frozen);
    if (frozen && frozen->peek() != std::ifstream::traits_type::eof()) {
        std::fprintf(stderr, "Trailing bytes in LUT file\n");
        return 1;
    }
    const unsigned checked = test_rate<2>() + test_rate<3>() + test_rate<4>() + test_rate<5>() + test_rate<6>()
                           + test_rate<7>() + test_rate<8>() + test_rate<9>() + test_rate<10>() + test_rate<11>()
                           + test_rate<12>() + test_rate<13>() + test_rate<14>() + test_rate<15>() + test_rate<16>();
    std::printf("PASS: %u unpacked states, both halves, bpw_x2=2..16, %u bit-exact FP32 lookups\n",
                checked, 2 * 3 * 65536);
    return 0;
}
