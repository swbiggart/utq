// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA test. Link with kernels/cuda/utq_cuda_runtime.cu.
#include "kernels_utq.cuh"
#include "utq_cuda_runtime.h"
#include "cuda_moe_fixture.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unistd.h>

namespace {

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::exit(1);
    }
}

void check(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(rc));
        std::exit(1);
    }
}
#define CHECK(call) check((call), __LINE__)

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t size) : n(size) { CHECK(cudaMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& data) : Buffer(data.size()) { write(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(cudaFree(p)); }
    void write(const std::vector<T>& data) {
        require(data.size() == n, "buffer size");
        CHECK(cudaMemcpy(p, data.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> result(n);
        CHECK(cudaMemcpy(result.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

std::mt19937 rng(0x31515455u);

std::vector<uint32_t> words(size_t n) {
    std::vector<uint32_t> data(n);
    for (auto& v : data) v = rng();
    return data;
}

std::vector<float> scales(size_t n) {
    std::vector<float> data(n);
    for (auto& v : data) v = 0.03f + 0.04f * float(rng() % 1024) / 1024.0f;
    return data;
}

std::vector<uint16_t> inputs(size_t n) {
    std::vector<uint16_t> data(n);
    for (auto& v : data) {
        const uint32_t bits = rng();
        const float mag = std::ldexp(1.0f + float(bits & 127u) / 128.0f, int((bits >> 7) & 7u) - 4);
        v = utq::f32_to_bf16_rne((bits & (1u << 10)) ? -mag : mag);
    }
    return data;
}

void exact(const std::vector<float>& ref, const std::vector<float>& got, const char* label) {
    require(ref.size() == got.size(), "result size");
    bool nonzero = false;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || std::memcmp(&got[i], &ref[i], sizeof(float))) {
            std::fprintf(stderr, "%s at %zu: expected %a, got %a\n", label, i, ref[i], got[i]);
            std::exit(1);
        }
        nonzero |= ref[i] != 0.0f;
    }
    require(nonzero, "degenerate output");
}

// Check ownership separately so a dispatch which silently uses only singletons cannot pass.
void check_groups(const std::vector<uint32_t>& ids, uint32_t E) {
    const int n = int(ids.size());
    Buffer<uint32_t> routes(ids);
    Buffer<int4> groups(n);
    utq::utq_moe_group_slots_kernel<<<(n + 3) / 4, 128>>>(routes.p, n, E, groups.p);
    CHECK(cudaGetLastError());
    const auto got = groups.read();
    std::vector<int> seen(n);
    for (int i = 0; i < n; ++i) {
        const int4 g = got[i];
        if (seen[i]) {
            require(g.x == -1, "follower");
            continue;
        }
        require(g.x == i, "leader");
        int next = i;
        for (int slot : {g.x, g.y, g.z, g.w}) {
            while (next < n && ids[next] != ids[i]) ++next;
            require(slot == (next < n ? next : -1), "group membership");
            if (slot >= 0) ++seen[slot];
            next = ids[i] < E ? next + 1 : n;
        }
    }
    for (int count : seen) require(count == 1, "slot coverage");
}

void decode(UtqCudaCtx* ctx, int E, int H, int I, int C, int topk, uint32_t mode, bool fused_gu) {
    (void)I;
    (void)fused_gu;
    const int n = C * topk;
    std::vector<uint32_t> ids(n), changed(n);
    const int counts[] = {1, 2, 3, 4, 5, 8, 4, 3};
    std::vector<uint32_t> pattern;
    for (int t = 0; t < 8; ++t) {
        for (int e = 0; e < E; ++e) if (t < counts[e % 8]) pattern.push_back(e);
    }
    pattern.push_back(UINT32_MAX);
    pattern.push_back(E);
    for (int i = 0; i < n; ++i) {
        ids[i] = pattern[i % pattern.size()];
        changed[i] = (i % 11 == 0) ? UINT32_MAX : uint32_t((i * 7 + 1) % E);
    }
    if (n >= 64) std::fill_n(changed.begin(), topk, UINT32_MAX);
    check_groups(ids, E);
    check_groups(changed, E);

    Buffer<uint16_t> x(inputs(size_t(C) * H));
    Buffer<float> w(scales(n)), y(size_t(C) * H);
    Buffer<uint32_t> routes(ids);
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&]() {
        const int rc = utq_cuda_moe_forward_dev_bf16(
            ctx, stream, 0, x.p, routes.p, w.p, C, topk, mode, 1, 10.0f, 0.0f, y.p);
        require(rc == 0, "device decode");
    };
    auto run = [&](cudaGraphExec_t graph, const std::vector<uint32_t>& route) {
        routes.write(route);
        CHECK(cudaStreamSynchronize(nullptr));
        CHECK(cudaMemsetAsync(y.p, 0xff, y.n * sizeof(float), stream));
        if (graph) CHECK(cudaGraphLaunch(graph, stream));
        else launch();
        CHECK(cudaStreamSynchronize(stream));
        return y.read();
    };
    auto capture = [&](size_t& nodes) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        launch();
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
        return exec;
    };

    size_t solo_nodes = 0, grouped_nodes = 0;
    setenv("UTQ_CUDA_MOE_GROUP_DECODE", "0", 1);
    const auto ref = run(nullptr, ids);
    const auto ref2 = run(nullptr, changed);
    const auto solo = capture(solo_nodes);
    setenv("UTQ_CUDA_MOE_GROUP_DECODE", "1", 1);
    exact(ref, run(nullptr, ids), "grouped eager");
    const auto grouped = capture(grouped_nodes);
    // C <= 2 retains the low-register single-slot path and fused down prep.
    const int chunk_tok = std::max(1, 512 / topk);
    size_t extra_nodes = 0;
    if (C > 2) {
        for (int tok0 = 0; tok0 < C; tok0 += chunk_tok) {
            const int sub_tok = std::min(chunk_tok, C - tok0);
            if (sub_tok > 2) ++extra_nodes;
        }
    }
    require(grouped_nodes == solo_nodes + extra_nodes, "grouping graph nodes");
    exact(ref, run(grouped, ids), "grouped replay");
    exact(ref2, run(grouped, changed), "rerouted replay");
    exact(ref, run(grouped, ids), "restored replay");
    exact(ref2, run(solo, changed), "ungrouped replay");
    CHECK(cudaGraphExecDestroy(grouped));
    CHECK(cudaGraphExecDestroy(solo));
    CHECK(cudaStreamDestroy(stream));
}

void test_decode(int E, int H, int I, int split, bool fused_gu = true, bool all_pairs = false) {
    std::printf("Decode E=%d H=%d I=%d Split-K=%d fused_gu=%d all_pairs=%d\n",
                E, H, I, split, int(fused_gu), int(all_pairs));
    if (all_pairs) require(E == 24, "all_pairs expects E=24");
    std::vector<uint8_t> rates(E), cbs(E);
    size_t count = 0;
    for (int e = 0; e < E; ++e) {
        if (all_pairs) {
            if (e < 6)       { cbs[e] = 0; rates[e] = uint8_t(2 + e); }
            else if (e < 15) { cbs[e] = 1; rates[e] = uint8_t(8 + (e - 6)); }
            else             { cbs[e] = 2; rates[e] = uint8_t(8 + (e - 15)); }
        } else {
            rates[e] = uint8_t(5 + e % 8);
            cbs[e] = rates[e] < 8 ? 0 : 2;
        }
        count += size_t(H) * I * rates[e] / 64;
    }
    auto up_rates = rates, up_cbs = cbs;
    if (!fused_gu) {
        std::rotate(up_rates.begin(), up_rates.begin() + 1, up_rates.end());
        std::rotate(up_cbs.begin(), up_cbs.begin() + 1, up_cbs.end());
    }
    auto down_rates = rates, down_cbs = cbs;
    std::reverse(down_rates.begin(), down_rates.end());
    std::reverse(down_cbs.begin(), down_cbs.end());
    const char* tmpdir = std::getenv("TMPDIR");
    std::string path_str = std::string(tmpdir && tmpdir[0] ? tmpdir : "/tmp") + "/utq-grouped-XXXXXX";
    std::vector<char> path_buf(path_str.begin(), path_str.end());
    path_buf.push_back('\0');
    const int fd = mkstemp(path_buf.data());
    require(fd >= 0, "temporary shard");
    close(fd);
    const char* path = path_buf.data();
    require(write_ragged_moe_file(path, E, H, I, rates, cbs, up_rates, up_cbs, down_rates, down_cbs,
                                  words(count), words(count), words(count), scales(E * I), scales(E * I),
                                  scales(E * H), words(H / 32), words(I / 32)), "write shard");
    setenv("UTQ_CUDA_DECODE_SPLIT_K", std::to_string(split).c_str(), 1);
    char err[512] = {};
    auto* ctx = utq_cuda_init(0, err, sizeof(err));
    require(ctx != nullptr, err);
    const int rc = utq_cuda_load_moe_shard(ctx, 0, path, UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, err, sizeof(err));
    unlink(path);
    require(rc == 0, err);
    require(utq_cuda_layer_can_fuse_gu(ctx, 0) == (fused_gu ? 1 : 0), "gate/up fusion");
    for (uint32_t mode : {UTQ_EXEC_DECODE, UTQ_CUDA_MOE_DECODE_EXACT}) {
        if (!fused_gu || all_pairs) {
            for (int C : {1, 2, 3, 4, 8, 65, 66, 67}) decode(ctx, E, H, I, C, 8, mode, fused_gu);
        } else {
            for (int C : {1, 2, 3, 4, 8, 16, 32, 64, 65, 66, 67}) decode(ctx, E, H, I, C, 8, mode, fused_gu);
            decode(ctx, E, H, I, 32, 1, mode, fused_gu);
        }
    }
    utq_cuda_destroy(ctx);
}

// Exercise the uniform tag path and compare every slot before weighted reduction.
// For Split-K, this also checks each unscaled partial, including both gate/up planes.
template <bool DOWN>
void test_uniform_slots() {
    constexpr int E = 5, N = 128, K = 384, R = 9;
    const std::vector<uint32_t> ids = {1, 4, 2, 0, 2, 1, E, 2, 1, 1, 0, 1, 3, UINT32_MAX};
    const int slots = int(ids.size());
    const int div = DOWN ? 1 : 2;
    Buffer<uint32_t> routes(ids), w(words(E * N * K * R / 64)), up(words(E * N * K * R / 64));
    Buffer<float> scale(scales(E * N)), up_scale(scales(E * N));
    Buffer<uint16_t> inputs_bf16(inputs(slots / div * K));
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(inputs_bf16.p);
    std::vector<int8_t> table(512);
    utq::build_signed_luts(1, table.data());
    Buffer<int8_t> lut(table);
    Buffer<int4> groups(slots);
    utq::utq_moe_group_slots_kernel<<<(slots + 3) / 4, 128>>>(routes.p, slots, E, groups.p);
    CHECK(cudaGetLastError());
    for (int sk : {1, 3}) {
        const int planes = sk == 1 ? 1 : (DOWN ? sk : 2 * sk);
        Buffer<float> ref(planes * slots * N), got(planes * slots * N);
        CHECK(cudaMemset(ref.p, 0xff, ref.n * sizeof(float)));
        CHECK(cudaMemset(got.p, 0xff, got.n * sizeof(float)));
        const dim3 grid(N / (DOWN ? 64 : 32), slots, sk);
        if constexpr (DOWN) {
            utq::utq_moe_decode_down_kernel<1, R><<<grid, 128>>>(
                w.p, scale.p, x, routes.p, sk > 1 ? ref.p : nullptr, sk == 1 ? ref.p : nullptr,
                lut.p, N, K, E, slots, sk);
        } else {
            utq::utq_moe_decode_gu_swiglu_kernel<1, R><<<grid, 256>>>(
                w.p, scale.p, up.p, up_scale.p, x, routes.p, sk > 1 ? ref.p : nullptr,
                sk == 1 ? ref.p : nullptr, lut.p, N, K, E, slots, div, sk, 0, 0.0f, 0.0f);
        }
        CHECK(cudaGetLastError());
        utq::utq_moe_group_decode_kernel<DOWN><<<grid, DOWN ? 128 : 256>>>(
            w.p, scale.p, up.p, up_scale.p, x, routes.p, groups.p,
            sk > 1 ? got.p : nullptr, sk == 1 ? got.p : nullptr, nullptr, lut.p, nullptr,
            N, K, E, slots, div, sk, nullptr, nullptr, (1 << 5) | R, 0, 0.0f, 0.0f);
        CHECK(cudaGetLastError());
        exact(ref.read(), got.read(), DOWN ? "down slots" : "gate/up slots");
    }
}

void test_prefill() {
    constexpr int N = 64, K = 384, R = 9;
    Buffer<uint32_t> weight(words(N * K * R / 64));
    Buffer<float> scale(scales(N)), y(66 * N);
    Buffer<uint16_t> x(inputs(66 * K));
    std::vector<uint16_t> table(1024);
    utq::build_signed_luts(2, nullptr, nullptr, table.data());
    Buffer<uint16_t> lut(table);
    Buffer<utq::UtqExpertTile> tile(1);
    auto run = [&](unsigned rows) {
        tile.write({{0, 1, rows, 0}});
        CHECK(cudaMemset(y.p, 0, y.n * sizeof(float)));
        utq::utq_prefill_bf16_tc_kernel<2, R><<<N / 32, 128>>>(
            weight.p, scale.p, reinterpret_cast<const __nv_bfloat16*>(x.p), tile.p, y.p, lut.p, N, K);
        CHECK(cudaGetLastError());
        return y.read();
    };
    // A full tile executes both warp halves on both subtiles. Compare valid rows
    // against that reference and require bitwise +0 on both sides of the tile.
    auto ref = run(64);
    std::fill_n(ref.begin(), N, 0.0f);
    std::fill_n(ref.end() - N, N, 0.0f);
    for (int m = 64; m >= 1; --m) {
        std::fill(ref.begin() + (m + 1) * N, ref.end(), 0.0f);
        exact(ref, run(m), "BF16 prefill and guards");
    }
}

} // namespace

int main() {
    require(utq_cuda_abi_version() == 3, "runtime ABI");
    test_uniform_slots<false>();
    test_uniform_slots<true>();
    test_prefill();
    for (int split : {1, 2, 3, 4}) test_decode(8, 1152, 640, split);
    test_decode(17, 2304, 384, 0);
    test_decode(8, 1152, 640, 2, false, false);
    test_decode(24, 512, 256, 1, true, true);
    std::puts("Grouped decode and BF16 prefill passed.");
}
