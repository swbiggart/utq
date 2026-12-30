// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA conformance test. Build with nvcc -std=c++17 -O3 -Iinclude -Ikernels/cuda.
#include "kernels_utq.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

void expect(bool ok, const char* what, unsigned index, unsigned width) {
    if (!ok) {
        std::fprintf(stderr, "%s mismatch at %u (width %u)\n", what, index, width);
        std::exit(1);
    }
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        CUDA_CHECK(cudaMemset(p, 0xa5, n * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& data) : Buffer(data.size()) {
        CUDA_CHECK(cudaMemcpy(p, data.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CUDA_CHECK(cudaFree(p)); }
    std::vector<T> read() const {
        std::vector<T> out(n);
        CUDA_CHECK(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

std::mt19937 rng(0x6b859e4du);

std::vector<float> floats(unsigned n) {
    std::vector<float> data(n);
    for (auto& x : data) x = (int(rng() % 2001) - 1000) / 997.0f;
    return data;
}

std::vector<uint16_t> bf16(unsigned n) {
    std::vector<uint16_t> data(n);
    for (auto& x : data) x = utq::f32_to_bf16_rne((int(rng() % 4001) - 2000) / 251.0f);
    return data;
}

using Bf16 = __nv_bfloat16;

void compare(const Buffer<uint16_t>& got, const Buffer<uint16_t>& want, const char* what, unsigned width) {
    const auto a = got.read(), b = want.read();
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "%s width=%u index=%zu got=%04x want=%04x\n", what, width, i,
                         unsigned(a[i]), unsigned(b[i]));
            std::exit(1);
        }
    }
}

// Preserve the original FP32 store between the pointwise activation and the down projection's rotation.
__global__ void activate(const Bf16* gate, const Bf16* up, const float* gs, const float* us, const uint32_t* ids,
                         float* out, unsigned slots, unsigned width, unsigned experts, unsigned mode, float beta) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slots * width) return;
    const unsigned e = ids[i / width];
    if (e >= experts) {
        out[i] = 0.0f;
        return;
    }
    const unsigned j = e * width + i % width;
    const float g = __bfloat162float(gate[i]) * gs[j];
    const float u = __bfloat162float(up[i]) * us[j];
    out[i] = utq::utq_swiglu_act(g, u, mode, 2.75f, beta);
}

void test_prep(unsigned slots, unsigned width, bool shared) {
    constexpr unsigned experts = 17;
    const unsigned n = slots * width;
    std::vector<uint32_t> ids(slots), signs((shared ? 1 : experts) * width / 32);
    for (auto& x : signs) x = rng();
    for (auto& e : ids) e = rng() % experts;
    if (slots > 1) ids[1] = UINT32_MAX;
    Buffer<uint32_t> d_ids(ids), d_signs(signs);
    Buffer<float> gs(floats(experts * width)), us(floats(experts * width)), tmp(n);
    Buffer<uint16_t> gate(bf16(n)), up(bf16(n)), got(n + 8), want(n + 8);
    const auto* g = reinterpret_cast<const Bf16*>(gate.p);
    const auto* u = reinterpret_cast<const Bf16*>(up.p);
    const dim3 grid(width / 128, (slots + 3) / 4);
    for (unsigned mode = 0; mode <= 3; ++mode) {
        const float beta = shared ? 0.0f : 1.75f;
        activate<<<(n + 255) / 256, 256>>>(g, u, gs.p, us.p, d_ids.p, tmp.p, slots, width, experts, mode, beta);
        CUDA_CHECK(cudaGetLastError());
        utq::utq_prep_bf16_su_kernel<<<grid, 128>>>(
            reinterpret_cast<const float4*>(tmp.p), d_signs.p, d_ids.p, reinterpret_cast<Bf16*>(want.p),
            width, slots, shared, experts);
        CUDA_CHECK(cudaGetLastError());
        utq::utq_swiglu_bf16_prep_kernel<<<grid, 128>>>(
            g, u, gs.p, us.p, d_ids.p, d_signs.p, reinterpret_cast<Bf16*>(got.p),
            slots, width, experts, shared, mode, 2.75f, beta);
        CUDA_CHECK(cudaGetLastError());
        compare(got, want, "activation + FWHT", width);
    }
}

template <bool Parallel>
void test_routing(unsigned tokens, unsigned topk, unsigned experts, unsigned shift, bool all_invalid = false) {
    const unsigned slots = tokens * topk;
    const unsigned blocks = (slots + 255) / 256;
    const unsigned cap = utq::utq_max_expert_tiles(slots, experts, shift);
    std::vector<uint32_t> ids(slots), histogram(experts);
    for (unsigned s = 0; s < slots; ++s) {
        // Exercise contention on one expert, empty bins, invalid IDs and the last expert.
        unsigned e = s % 3 == 0 ? experts - 1 : (rng() % experts) & ~1u;
        if (all_invalid || s % 19 == 0) e = s & 1u ? experts : UINT32_MAX;
        ids[s] = e;
        if (e < experts) ++histogram[e];
    }
    Buffer<uint32_t> d_ids(ids), counts(experts), offsets(experts), tile_offsets(experts), cursor(experts);
    Buffer<uint32_t> src(slots), grouped(slots), mapping(slots);
    Buffer<utq::UtqExpertTile> tiles(cap);
    if constexpr (Parallel) {
        CUDA_CHECK(cudaMemset(counts.p, 0, experts * sizeof(uint32_t)));
        utq::utq_count_experts_kernel<<<blocks, 256>>>(d_ids.p, slots, experts, counts.p);
        CUDA_CHECK(cudaGetLastError());
    }
    utq::utq_build_expert_tiles_kernel<Parallel><<<1, 256>>>(
        d_ids.p, slots, topk, experts, cap, counts.p, offsets.p, tile_offsets.p, cursor.p,
        tiles.p, src.p, grouped.p, mapping.p, shift);
    CUDA_CHECK(cudaGetLastError());
    if constexpr (Parallel) {
        utq::utq_scatter_experts_kernel<<<blocks, 256>>>(
            d_ids.p, slots, topk, experts, cursor.p, src.p, grouped.p, mapping.p);
        CUDA_CHECK(cudaGetLastError());
    }
    const auto cnt = counts.read(), off = offsets.read(), toff = tile_offsets.read(), end = cursor.read();
    const auto table = tiles.read();
    unsigned valid = 0, t = 0;
    for (unsigned e = 0; e < experts; ++e) {
        expect(cnt[e] == histogram[e] && off[e] == valid && toff[e] == t, "expert prefix", e, slots);
        for (unsigned i = 0; i < histogram[e]; i += 1u << shift) {
            const unsigned rows = std::min(1u << shift, histogram[e] - i);
            expect(t < cap && table[t].expert == e && table[t].m_start == valid + i && table[t].m_cnt == rows,
                   "tile", t, slots);
            ++t;
        }
        valid += histogram[e];
        expect(end[e] == valid, "final scatter cursor", e, slots);
    }
    for (; t < cap; ++t) expect(table[t].m_cnt == 0, "unused tile", t, slots);
    const auto token = src.read(), eid = grouped.read(), map = mapping.read();
    // Atomic scatter permits any ordering inside an expert. The slot map must invert that permutation.
    std::vector<bool> seen(valid);
    for (unsigned s = 0; s < slots; ++s) {
        const unsigned e = ids[s], dst = map[s];
        if (e >= experts) {
            expect(dst == UINT32_MAX, "invalid route", s, slots);
            continue;
        }
        expect(dst >= off[e] && dst < end[e] && !seen[dst], "scatter permutation", s, slots);
        seen[dst] = true;
        expect(token[dst] == s / topk && eid[dst] == e, "scatter identity", s, slots);
    }
    for (unsigned i = valid; i < slots; ++i) {
        expect(token[i] == 0 && eid[i] == 0, "unused grouped row", i, slots);
    }
}

void test_reduce(unsigned width, unsigned offset) {
    constexpr unsigned tokens = 37, slots = tokens * 8, hidden = 2048, experts = 31;
    std::vector<uint32_t> ids(slots), map(slots);
    for (unsigned i = 0; i < slots; ++i) {
        ids[i] = i < 8 || i % 11 == 0 ? experts : rng() % experts;
        map[i] = i % 13 == 0 ? UINT32_MAX : slots - 1 - i;
    }
    Buffer<uint32_t> d_ids(ids), d_map(map);
    Buffer<float> scales(floats(experts * hidden)), weights(floats(slots));
    Buffer<uint16_t> output(bf16(slots * hidden)), got(tokens * width + 16), want(tokens * width + 16);
    const auto* x = reinterpret_cast<const Bf16*>(output.p);
    utq::utq_moe_reduce_bf16_in_bf16_kernel<<<dim3((width + 255) / 256, tokens), 256>>>(
        x, scales.p, d_ids.p, weights.p, d_map.p, want.p + offset, tokens, 8, hidden, width, experts);
    CUDA_CHECK(cudaGetLastError());
    utq::utq_moe_reduce_bf16_top8_kernel<<<dim3((width + 511) / 512, tokens), 128>>>(
        x, scales.p, d_ids.p, weights.p, d_map.p, got.p + offset, hidden, width, experts);
    CUDA_CHECK(cudaGetLastError());
    compare(got, want, "top-8 reduction with guards", width);
}

}  // namespace

int main() {
    for (bool shared : {false, true}) {
        test_prep(1, 128, shared);
        test_prep(7, 384, shared);
        test_prep(257, 512, shared);
        test_prep(32, 1024, shared);
    }
    test_routing<false>(2, 8, 256, 6);
    test_routing<false>(1023, 8, 256, 6);
    test_routing<true>(1024, 8, 256, 6);
    test_routing<true>(1025, 8, 257, 6);
    test_routing<true>(8190, 8, 256, 6);
    test_routing<true>(2731, 3, 17, 5);
    test_routing<true>(1025, 8, 256, 6, true);
    for (unsigned width : {4u, 508u, 512u, 516u, 2044u, 2048u}) {
        // Two BF16 elements give the minimum supported 4-byte alignment. Include both guard bands.
        test_reduce(width, 2);
        test_reduce(width, 8);
    }
    std::puts("PASS: grouped routing, BF16 activation + rotation and top-8 reduction");
    return 0;
}
