// SPDX-License-Identifier: Apache-2.0
// Comprehensive hardened CUDA verification harness for `utq.v1` `per_expert_bpw`.
// Exercises: 1.0 bpw (rate_x2=2, cb=0), fused single-launch N-rate (K=2, 3, 4) ragged dispatch,
// SK=1..4 0-ULP memcmp, clamped SwiGLU (act_mode=1, limit=10), scattered rates,
// TP=2 decode + prefill, CUDA Graph capture + multi-route replay + single-launch node gates,
// and exact fail-closed negative rejections.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#if defined(__has_include)
#  if __has_include("utq_v1.h")
#    include "utq_v1.h"
#  else
#    include "../include/utq_v1.h"
#  endif
#else
#  include "../include/utq_v1.h"
#endif
#include "utq_cuda_runtime.h"

static void check_rc(int rc, const char* label, const char* err = nullptr) {
    if (rc != 0) {
        fprintf(stderr, "FAIL [%s]: rc=%d err=%s\n", label, rc, err ? err : "");
        std::exit(1);
    }
}

static void poison(std::vector<float>& v) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (float& x : v) x = qnan;
}

static void assert_all_finite_nonzero(const std::vector<float>& v, const char* label) {
    double sq = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            fprintf(stderr, "FAIL [%s]: non-finite output at idx=%zu (%f)\n", label, i, v[i]);
            std::exit(1);
        }
        sq += double(v[i]) * double(v[i]);
    }
    const double rms = std::sqrt(sq / std::max<size_t>(1, v.size()));
    if (!(rms > 1e-6)) {
        fprintf(stderr, "FAIL [%s]: degenerate near-zero output rms=%.3e\n", label, rms);
        std::exit(1);
    }
}

static void assert_exact_0ulp(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    if (a.size() != b.size()) {
        fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
        std::exit(1);
    }
    assert_all_finite_nonzero(a, label);
    assert_all_finite_nonzero(b, label);
    if (memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ua = 0, ub = 0;
            memcpy(&ua, &a[i], 4);
            memcpy(&ub, &b[i], 4);
            if (ua != ub) {
                fprintf(stderr, "FAIL [%s]: 0-ULP mismatch at idx=%zu (0x%08x %.8g vs 0x%08x %.8g)\n",
                        label, i, ua, a[i], ub, b[i]);
                std::exit(1);
            }
        }
    }
    printf("  PASS [%-28s]: 0-ULP EXACT (%zu/%zu floats)\n", label, a.size(), a.size());
}

static void assert_close(const std::vector<float>& a, const std::vector<float>& b,
                         double tol_rel, double tol_abs, const char* label) {
    if (a.size() != b.size()) {
        fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
        std::exit(1);
    }
    assert_all_finite_nonzero(a, label);
    assert_all_finite_nonzero(b, label);
    double max_abs = 0.0, sq_b = 0.0, sq_d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > max_abs) max_abs = d;
        sq_b += double(b[i]) * double(b[i]);
        sq_d += d * d;
    }
    const double rms_b = std::sqrt(sq_b / std::max<size_t>(1, b.size()));
    const double rel = std::sqrt(sq_d / std::max<size_t>(1, b.size())) / std::max(rms_b, 1e-12);
    if (!(max_abs <= tol_abs || rel <= tol_rel)) {
        fprintf(stderr, "FAIL [%s]: max_abs=%.3e rel=%.3e (rms=%.3e)\n", label, max_abs, rel, rms_b);
        std::exit(1);
    }
    printf("  PASS [%-28s]: max_abs=%.3e rel=%.3e (rms=%.3e)\n", label, max_abs, rel, rms_b);
}

static double bench_graph_us(
    UtqCudaCtx* ctx, uint32_t layer_idx, uint32_t H, uint32_t topk,
    const std::vector<float>& x_f32, const std::vector<uint32_t>& eids, const std::vector<float>& wts,
    uint32_t act_mode, float swiglu_limit, std::vector<float>& y_out,
    const std::vector<uint32_t>* replay_eids2 = nullptr, std::vector<float>* y_out2 = nullptr
) {
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) std::exit(1);

    // Convert x to BF16 for native device-pointer API
    std::vector<uint16_t> x_bf16(H);
    for (uint32_t i = 0; i < H; ++i) {
        uint32_t u = 0;
        memcpy(&u, &x_f32[i], 4);
        x_bf16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    uint16_t* d_x = nullptr;
    uint32_t* d_e = nullptr;
    float* d_w = nullptr;
    float* d_y = nullptr;
    if (cudaMalloc(&d_x, size_t(H) * 2) != cudaSuccess ||
        cudaMalloc(&d_e, size_t(topk) * 4) != cudaSuccess ||
        cudaMalloc(&d_w, size_t(topk) * 4) != cudaSuccess ||
        cudaMalloc(&d_y, size_t(H) * 4) != cudaSuccess) std::exit(1);
    cudaMemcpyAsync(d_x, x_bf16.data(), size_t(H) * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_e, eids.data(), size_t(topk) * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_w, wts.data(), size_t(topk) * 4, cudaMemcpyHostToDevice, st);

    // Warmup before capture (and record eager BF16 output for strict 0-ULP Graph==Eager proof!)
    check_rc(utq_cuda_moe_forward_dev_bf16(ctx, st, layer_idx, d_x, d_e, d_w, 1u, topk, 0u, act_mode, swiglu_limit, 0.0f, d_y), "graph_warmup");
    cudaStreamSynchronize(st);
    std::vector<float> y_eager(H);
    poison(y_eager);
    cudaMemcpy(y_eager.data(), d_y, size_t(H) * 4, cudaMemcpyDeviceToHost);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        fprintf(stderr, "FAIL: cudaStreamBeginCapture\n"); std::exit(1);
    }
    check_rc(utq_cuda_moe_forward_dev_bf16(ctx, st, layer_idx, d_x, d_e, d_w, 1u, topk, 0u, act_mode, swiglu_limit, 0.0f, d_y), "graph_capture");
    if (cudaStreamEndCapture(st, &graph) != cudaSuccess ||
        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        fprintf(stderr, "FAIL: cudaGraphInstantiate\n"); std::exit(1);
    }

    // Poison d_y on device, then replay graph and prove 0-ULP exact Graph == Eager!
    cudaMemsetAsync(d_y, 0xFF, size_t(H) * 4, st);
    for (int i = 0; i < 10; ++i) cudaGraphLaunch(exec, st);
    cudaStreamSynchronize(st);
    y_out.resize(H);
    poison(y_out);
    cudaMemcpy(y_out.data(), d_y, size_t(H) * 4, cudaMemcpyDeviceToHost);
    assert_exact_0ulp(y_out, y_eager, "CUDAGraph_eq_Eager_BF16");

    // Timed replays
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int iters = 100;
    cudaEventRecord(e0, st);
    for (int i = 0; i < iters; ++i) cudaGraphLaunch(exec, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);

    // Optional route-2 replay (mutating d_e in place without recapturing graph!)
    if (replay_eids2 && y_out2) {
        cudaMemcpyAsync(d_e, replay_eids2->data(), size_t(topk) * 4, cudaMemcpyHostToDevice, st);
        cudaGraphLaunch(exec, st);
        cudaStreamSynchronize(st);
        y_out2->resize(H);
        poison(*y_out2);
        cudaMemcpy(y_out2->data(), d_y, size_t(H) * 4, cudaMemcpyDeviceToHost);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
    cudaFree(d_x); cudaFree(d_e); cudaFree(d_w); cudaFree(d_y);
    cudaStreamDestroy(st);
    return double(ms) * 1000.0 / double(iters);
}

static size_t capture_graph_node_count(
    UtqCudaCtx* ctx, uint32_t layer_idx, uint32_t H,
    uint32_t n_tokens, uint32_t topk, uint32_t exec_mode,
    uint32_t act_mode, float swiglu_limit,
    const std::vector<float>& x_f32, const std::vector<uint32_t>& eids, const std::vector<float>& wts,
    std::vector<float>* out_eager = nullptr, std::vector<float>* out_graph = nullptr,
    const std::vector<uint32_t>* replay_eids2 = nullptr, std::vector<float>* out_graph2 = nullptr
) {
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) std::exit(1);
    std::vector<uint16_t> x_bf16(size_t(n_tokens) * H);
    for (size_t i = 0; i < x_bf16.size(); ++i) x_bf16[i] = utq::f32_to_bf16_rne(x_f32[i]);

    uint16_t* d_x = nullptr; uint32_t* d_e = nullptr; float *d_w = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_x, x_bf16.size() * 2u) != cudaSuccess ||
        cudaMalloc(&d_e, eids.size() * 4u) != cudaSuccess ||
        cudaMalloc(&d_w, wts.size() * 4u) != cudaSuccess ||
        cudaMalloc(&d_y, size_t(n_tokens) * H * 4u) != cudaSuccess) std::exit(1);
    cudaMemcpyAsync(d_x, x_bf16.data(), x_bf16.size() * 2u, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_e, eids.data(), eids.size() * 4u, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_w, wts.data(), wts.size() * 4u, cudaMemcpyHostToDevice, st);

    check_rc(utq_cuda_moe_forward_dev_bf16(ctx, st, layer_idx, d_x, d_e, d_w, n_tokens, topk, exec_mode, act_mode, swiglu_limit, 0.0f, d_y), "nr_graph_warm");
    cudaStreamSynchronize(st);
    if (out_eager) {
        out_eager->resize(size_t(n_tokens) * H);
        poison(*out_eager);
        cudaMemcpy(out_eager->data(), d_y, out_eager->size() * 4u, cudaMemcpyDeviceToHost);
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) std::exit(1);
    check_rc(utq_cuda_moe_forward_dev_bf16(ctx, st, layer_idx, d_x, d_e, d_w, n_tokens, topk, exec_mode, act_mode, swiglu_limit, 0.0f, d_y), "nr_graph_cap");
    if (cudaStreamEndCapture(st, &graph) != cudaSuccess) std::exit(1);
    size_t n_nodes = 0u;
    if (cudaGraphGetNodes(graph, nullptr, &n_nodes) != cudaSuccess ||
        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) std::exit(1);
    cudaGraphDestroy(graph);

    cudaMemsetAsync(d_y, 0xFF, size_t(n_tokens) * H * 4u, st);
    cudaGraphLaunch(exec, st);
    cudaStreamSynchronize(st);
    if (out_graph) {
        out_graph->resize(size_t(n_tokens) * H);
        poison(*out_graph);
        cudaMemcpy(out_graph->data(), d_y, out_graph->size() * 4u, cudaMemcpyDeviceToHost);
    }
    if (replay_eids2 && out_graph2) {
        cudaMemcpyAsync(d_e, replay_eids2->data(), replay_eids2->size() * 4u, cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(d_y, 0xFF, size_t(n_tokens) * H * 4u, st);
        cudaGraphLaunch(exec, st);
        cudaStreamSynchronize(st);
        out_graph2->resize(size_t(n_tokens) * H);
        poison(*out_graph2);
        cudaMemcpy(out_graph2->data(), d_y, out_graph2->size() * 4u, cudaMemcpyDeviceToHost);
    }

    cudaGraphExecDestroy(exec);
    cudaFree(d_x); cudaFree(d_e); cudaFree(d_w); cudaFree(d_y);
    cudaStreamDestroy(st);
    return n_nodes;
}

static bool write_ragged_moe_file(
    const std::string& path, uint32_t E, uint32_t H, uint32_t I,
    const std::vector<uint8_t>& g_r, const std::vector<uint8_t>& g_cb,
    const std::vector<uint8_t>& u_r, const std::vector<uint8_t>& u_cb,
    const std::vector<uint8_t>& d_r, const std::vector<uint8_t>& d_cb,
    const std::vector<uint32_t>& g_tw, const std::vector<uint32_t>& u_tw, const std::vector<uint32_t>& d_tw,
    const std::vector<float>& g_sr, const std::vector<float>& u_sr, const std::vector<float>& d_sr,
    const std::vector<uint32_t>& gu_su, const std::vector<uint32_t>& dn_su
) {
    struct Entry {
        std::string name;
        const char* dtype;
        std::string shape;
        const void* data;
        size_t bytes;
        size_t off;
    };
    const std::string pfx = "model.layers.0.mlp.experts.";
    std::vector<Entry> entries = {
        {pfx + "gate_proj.trellis_flat", "U32", "[" + std::to_string(g_tw.size()) + "]", g_tw.data(), g_tw.size() * 4u, 0u},
        {pfx + "gate_proj.scales",       "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]", g_sr.data(), g_sr.size() * 4u, 0u},
        {pfx + "gate_proj.signs",        "U32", "[" + std::to_string(H / 32u) + "]", gu_su.data(), gu_su.size() * 4u, 0u},
        {pfx + "up_proj.trellis_flat",   "U32", "[" + std::to_string(u_tw.size()) + "]", u_tw.data(), u_tw.size() * 4u, 0u},
        {pfx + "up_proj.scales",         "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]", u_sr.data(), u_sr.size() * 4u, 0u},
        {pfx + "down_proj.trellis_flat", "U32", "[" + std::to_string(d_tw.size()) + "]", d_tw.data(), d_tw.size() * 4u, 0u},
        {pfx + "down_proj.scales",       "F32", "[" + std::to_string(E) + "," + std::to_string(H) + "]", d_sr.data(), d_sr.size() * 4u, 0u},
        {pfx + "down_proj.signs",        "U32", "[" + std::to_string(I / 32u) + "]", dn_su.data(), dn_su.size() * 4u, 0u},
        {pfx + "gate_proj.expert_bpw_x2",      "U8", "[" + std::to_string(E) + "]", g_r.data(),  g_r.size(),  0u},
        {pfx + "gate_proj.expert_codebook_id", "U8", "[" + std::to_string(E) + "]", g_cb.data(), g_cb.size(), 0u},
        {pfx + "up_proj.expert_bpw_x2",        "U8", "[" + std::to_string(E) + "]", u_r.data(),  u_r.size(),  0u},
        {pfx + "up_proj.expert_codebook_id",   "U8", "[" + std::to_string(E) + "]", u_cb.data(), u_cb.size(), 0u},
        {pfx + "down_proj.expert_bpw_x2",      "U8", "[" + std::to_string(E) + "]", d_r.data(),  d_r.size(),  0u},
        {pfx + "down_proj.expert_codebook_id", "U8", "[" + std::to_string(E) + "]", d_cb.data(), d_cb.size(), 0u},
    };
    size_t cur = 0u;
    for (auto& e : entries) { e.off = cur; cur += e.bytes; }
    char mhex[32];
    snprintf(mhex, sizeof(mhex), "0x%08X", utq::MUL_CONST);
    std::string hdr = "{\"__metadata__\":{\"mul_const\":\"" + std::string(mhex) +
                      "\",\"bit_order\":\"lsb_ring\"" +
                      ",\"required_features_json\":\"[\\\"lsb_ring\\\",\\\"packed_1bit_u32_signs\\\",\\\"per_expert_bpw\\\"]\"" +
                      ",\"signs_alias_json\":\"{\\\"" + pfx + "up_proj\\\":\\\"" + pfx + "gate_proj.signs\\\"}\"}";
    for (const auto& e : entries) {
        hdr += ",\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":" + e.shape +
               ",\"data_offsets\":[" + std::to_string(e.off) + "," + std::to_string(e.off + e.bytes) + "]}";
    }
    hdr += "}";
    const size_t min_tot = 8u + hdr.size();
    const size_t aligned_tot = ((min_tot + utq::ALIGN_BYTES - 1u) / utq::ALIGN_BYTES) * utq::ALIGN_BYTES;
    hdr.append(aligned_tot - min_tot, ' ');
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint64_t hlen = static_cast<uint64_t>(hdr.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.data), static_cast<std::streamsize>(e.bytes));
    }
    return ofs.good();
}

static bool write_uniform_moe_file(
    const std::string& path, uint32_t E, uint32_t H, uint32_t I,
    uint32_t rate_x2, uint32_t cb_id,
    const std::vector<uint32_t>& g_tw, const std::vector<uint32_t>& u_tw, const std::vector<uint32_t>& d_tw,
    const std::vector<float>& g_sr, const std::vector<float>& u_sr, const std::vector<float>& d_sr,
    const std::vector<uint32_t>& gu_su, const std::vector<uint32_t>& dn_su
) {
    struct Entry {
        std::string name;
        const char* dtype;
        std::string shape;
        const void* data;
        size_t bytes;
        size_t off;
    };
    const uint32_t nw = 4u * rate_x2;
    const uint32_t gu_rt = I / utq::TILE_ROWS, gu_cb = H / utq::TILE_COLS;
    const uint32_t dn_rt = H / utq::TILE_ROWS, dn_cb = I / utq::TILE_COLS;
    const std::string pfx = "model.layers.0.mlp.experts.";
    std::vector<Entry> entries = {
        {pfx + "gate_proj.trellis", "U32", "[" + std::to_string(E) + "," + std::to_string(gu_rt) + "," + std::to_string(gu_cb) + "," + std::to_string(nw) + "]", g_tw.data(), g_tw.size() * 4u, 0u},
        {pfx + "gate_proj.scales",  "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]", g_sr.data(), g_sr.size() * 4u, 0u},
        {pfx + "gate_proj.signs",   "U32", "[" + std::to_string(H / 32u) + "]", gu_su.data(), gu_su.size() * 4u, 0u},
        {pfx + "up_proj.trellis",   "U32", "[" + std::to_string(E) + "," + std::to_string(gu_rt) + "," + std::to_string(gu_cb) + "," + std::to_string(nw) + "]", u_tw.data(), u_tw.size() * 4u, 0u},
        {pfx + "up_proj.scales",    "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]", u_sr.data(), u_sr.size() * 4u, 0u},
        {pfx + "down_proj.trellis", "U32", "[" + std::to_string(E) + "," + std::to_string(dn_rt) + "," + std::to_string(dn_cb) + "," + std::to_string(nw) + "]", d_tw.data(), d_tw.size() * 4u, 0u},
        {pfx + "down_proj.scales",  "F32", "[" + std::to_string(E) + "," + std::to_string(H) + "]", d_sr.data(), d_sr.size() * 4u, 0u},
        {pfx + "down_proj.signs",   "U32", "[" + std::to_string(I / 32u) + "]", dn_su.data(), dn_su.size() * 4u, 0u},
    };
    size_t cur = 0u;
    for (auto& e : entries) { e.off = cur; cur += e.bytes; }
    char mhex[32];
    snprintf(mhex, sizeof(mhex), "0x%08X", utq::MUL_CONST);
    std::string hdr = "{\"__metadata__\":{\"mul_const\":\"" + std::string(mhex) +
                      "\",\"bit_order\":\"lsb_ring\",\"bpw_x2\":\"" + std::to_string(rate_x2) +
                      "\",\"codebook_id\":\"" + std::to_string(cb_id) + "\"" +
                      ",\"signs_alias_json\":\"{\\\"" + pfx + "up_proj\\\":\\\"" + pfx + "gate_proj.signs\\\"}\"}";
    for (const auto& e : entries) {
        hdr += ",\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":" + e.shape +
               ",\"data_offsets\":[" + std::to_string(e.off) + "," + std::to_string(e.off + e.bytes) + "]}";
    }
    hdr += "}";
    const size_t min_tot = 8u + hdr.size();
    const size_t aligned_tot = ((min_tot + utq::ALIGN_BYTES - 1u) / utq::ALIGN_BYTES) * utq::ALIGN_BYTES;
    hdr.append(aligned_tot - min_tot, ' ');
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint64_t hlen = static_cast<uint64_t>(hdr.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.data), static_cast<std::streamsize>(e.bytes));
    }
    return ofs.good();
}

static void run_multirate_synthetic_suite() {
    printf("\n[Self-Test Suite] 1.0 bpw + Fused Single-Launch N-Rate (K=3/K=4) Ragged Verification\n");
    uint32_t rng = 0x55545132u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

    int8_t h_li8[3][1024];
    for (uint32_t cid = 0u; cid <= 2u; ++cid) utq::build_signed_luts(cid, h_li8[cid]);

    const uint32_t E = 12u, H = 256u, I = 256u, topk = 4u, M_pre = 32u;
    const uint32_t gu_rt = I / utq::TILE_ROWS, gu_cb = H / utq::TILE_COLS;
    const uint32_t dn_rt = H / utq::TILE_ROWS, dn_cb = I / utq::TILE_COLS;
    const uint32_t act_mode = 1u;
    const float swiglu_limit = 10.0f;
    const std::string pid_s = std::to_string(static_cast<unsigned long>(getpid()));

    std::vector<float> x_m32(size_t(M_pre) * H), x_c4(4u * H), x_c1(H);
    for (size_t i = 0; i < x_m32.size(); ++i) {
        const float v = utq::bf16_to_f32(utq::f32_to_bf16_rne(2.0f * next_f32()));
        x_m32[i] = v;
        if (i < x_c4.size()) x_c4[i] = v;
        if (i < x_c1.size()) x_c1[i] = v;
    }

    const char* prev_cb = getenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
    const bool had_cb = (prev_cb != nullptr);
    const std::string saved_cb = had_cb ? std::string(prev_cb) : std::string();
    auto restore_cb = [&]() {
        if (had_cb) setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", saved_cb.c_str(), 1);
        else unsetenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
    };

    struct MixCase {
        const char* label;
        std::vector<uint8_t> rates;
        std::vector<uint8_t> cbs;
    };
    const MixCase cases[] = {
        {"3rate_1.0_1.5_2.0",     {2, 3, 4},    {0, 0, 0}},
        {"3rate_3.5_4.0_4.5",     {7, 8, 9},    {0, 2, 2}},
        {"4rate_1.0_1.5_2.0_2.5", {2, 3, 4, 5}, {0, 0, 0, 0}},
    };

    for (const auto& mc : cases) {
        const size_t K_rates = mc.rates.size();
        std::vector<float> g_sr(size_t(E) * I), u_sr(size_t(E) * I), d_sr(size_t(E) * H);
        std::vector<uint32_t> gu_su(H / 32u), dn_su(I / 32u);
        for (auto& v : g_sr) v = 0.03f + 0.04f * fabsf(next_f32());
        for (auto& v : u_sr) v = 0.03f + 0.04f * fabsf(next_f32());
        for (auto& v : d_sr) v = 0.03f + 0.04f * fabsf(next_f32());
        for (auto& w : gu_su) w = next_u32();
        for (auto& w : dn_su) w = next_u32();

        // Build K uniform shards (one per rate in mc) and stitch exact per-expert slices into the ragged shard.
        std::vector<std::vector<uint32_t>> uni_g(K_rates), uni_u(K_rates), uni_d(K_rates);
        std::vector<UtqCudaCtx*> c_uni(K_rates, nullptr);
        char err[512] = {0};
        for (size_t k = 0; k < K_rates; ++k) {
            const uint32_t nw = 4u * mc.rates[k];
            uni_g[k].resize(size_t(E) * gu_rt * gu_cb * nw);
            uni_u[k].resize(size_t(E) * gu_rt * gu_cb * nw);
            uni_d[k].resize(size_t(E) * dn_rt * dn_cb * nw);
            for (auto& w : uni_g[k]) w = next_u32();
            for (auto& w : uni_u[k]) w = next_u32();
            for (auto& w : uni_d[k]) w = next_u32();
            const std::string upath = "/tmp/utq_pe_uni_" + pid_s + "_" + std::to_string(k) + ".safetensors";
            if (!write_uniform_moe_file(upath, E, H, I, mc.rates[k], mc.cbs[k], uni_g[k], uni_u[k], uni_d[k], g_sr, u_sr, d_sr, gu_su, dn_su)) std::exit(1);
            c_uni[k] = utq_cuda_init(0, err, sizeof(err));
            if (!c_uni[k]) { unlink(upath.c_str()); fprintf(stderr, "init failed: %s\n", err); std::exit(1); }
            check_rc(utq_cuda_load_moe_shard(c_uni[k], 0u, upath.c_str(), UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, err, sizeof(err)), "load_uni", err);
            unlink(upath.c_str());
        }

        std::vector<uint8_t> e_r(E), e_cb(E);
        std::vector<uint32_t> rag_g, rag_u, rag_d;
        std::vector<size_t> g_off(E), u_off(E), d_off(E);
        for (uint32_t e = 0u; e < E; ++e) {
            const size_t k = e % K_rates;
            const size_t gu_w = size_t(gu_rt) * gu_cb * (4u * mc.rates[k]);
            const size_t dn_w = size_t(dn_rt) * dn_cb * (4u * mc.rates[k]);
            e_r[e] = mc.rates[k];
            e_cb[e] = mc.cbs[k];
            g_off[e] = rag_g.size();
            u_off[e] = rag_u.size();
            d_off[e] = rag_d.size();
            rag_g.insert(rag_g.end(), uni_g[k].begin() + ptrdiff_t(e * gu_w), uni_g[k].begin() + ptrdiff_t((e + 1u) * gu_w));
            rag_u.insert(rag_u.end(), uni_u[k].begin() + ptrdiff_t(e * gu_w), uni_u[k].begin() + ptrdiff_t((e + 1u) * gu_w));
            rag_d.insert(rag_d.end(), uni_d[k].begin() + ptrdiff_t(e * dn_w), uni_d[k].begin() + ptrdiff_t((e + 1u) * dn_w));
        }

        const std::string rpath = "/tmp/utq_pe_rag_" + pid_s + "_" + mc.label + ".safetensors";
        if (!write_ragged_moe_file(rpath, E, H, I, e_r, e_cb, e_r, e_cb, e_r, e_cb, rag_g, rag_u, rag_d, g_sr, u_sr, d_sr, gu_su, dn_su)) std::exit(1);
        UtqCudaCtx* c_rag = utq_cuda_init(0, err, sizeof(err));
        UtqCudaCtx* c_tp0 = utq_cuda_init(0, err, sizeof(err));
        UtqCudaCtx* c_tp1 = utq_cuda_init(0, err, sizeof(err));
        if (!c_rag || !c_tp0 || !c_tp1) { unlink(rpath.c_str()); std::exit(1); }
        check_rc(utq_cuda_load_moe_shard(c_rag, 0u, rpath.c_str(), UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, err, sizeof(err)), "load_rag", err);
        check_rc(utq_cuda_load_moe_shard_tp(c_tp0, 0u, rpath.c_str(), 0u, 2u, UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, err, sizeof(err)), "load_rag_tp0", err);
        check_rc(utq_cuda_load_moe_shard_tp(c_tp1, 0u, rpath.c_str(), 1u, 2u, UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, err, sizeof(err)), "load_rag_tp1", err);
        unlink(rpath.c_str());
        if (utq_cuda_layer_is_per_expert(c_rag, 0u) != 1 || utq_cuda_layer_can_fuse_gu(c_rag, 0u) != 1) {
            fprintf(stderr, "FAIL [%s]: expected per_expert=1 can_fuse_gu=1\n", mc.label);
            std::exit(1);
        }

        std::vector<float> w_c1(topk, 1.0f / float(topk));
        // 1. Pure-rate 0-ULP memcmp for EVERY rate bucket in the mix (decode M=1 + prefill INT8 & BF16 M=32)
        for (size_t k = 0; k < K_rates; ++k) {
            std::vector<uint32_t> e_pure(topk);
            for (uint32_t s = 0; s < topk; ++s) e_pure[s] = uint32_t((s * K_rates + k) % E);
            std::vector<float> y_ref(H), y_got(H);
            poison(y_ref); poison(y_got);
            check_rc(utq_cuda_moe_forward_f32(c_uni[k], 0u, x_c1.data(), e_pure.data(), w_c1.data(), 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, y_ref.data(), nullptr), "pure_ref");
            check_rc(utq_cuda_moe_forward_f32(c_rag,    0u, x_c1.data(), e_pure.data(), w_c1.data(), 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, y_got.data(), nullptr), "pure_got");
            std::string tag = std::string(mc.label) + "_r" + std::to_string(mc.rates[k]) + "_c1";
            assert_exact_0ulp(y_got, y_ref, tag.c_str());

            std::vector<uint32_t> e_m32_pure(size_t(M_pre) * topk);
            std::vector<float> w_m32(size_t(M_pre) * topk, 1.0f / float(topk));
            for (uint32_t t = 0; t < M_pre; ++t) {
                for (uint32_t s = 0; s < topk; ++s) e_m32_pure[size_t(t) * topk + s] = uint32_t((((t + s) * K_rates) + k) % E);
            }
            for (uint32_t pf : {UTQ_CUDA_MOE_PREFILL_INT8, UTQ_CUDA_MOE_PREFILL_BF16, UTQ_CUDA_MOE_PREFILL_FP8}) {
                setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "0", 1);
                std::vector<float> ym_ref(size_t(M_pre) * H), ym_got(size_t(M_pre) * H);
                poison(ym_ref); poison(ym_got);
                check_rc(utq_cuda_moe_forward_f32(c_uni[k], 0u, x_m32.data(), e_m32_pure.data(), w_m32.data(), M_pre, topk, pf, act_mode, swiglu_limit, ym_ref.data(), nullptr), "pf_pure_ref");
                check_rc(utq_cuda_moe_forward_f32(c_rag,    0u, x_m32.data(), e_m32_pure.data(), w_m32.data(), M_pre, topk, pf, act_mode, swiglu_limit, ym_got.data(), nullptr), "pf_pure_got");
                restore_cb();
                const char* psfx = (pf == UTQ_CUDA_MOE_PREFILL_INT8) ? "_i8" : ((pf == UTQ_CUDA_MOE_PREFILL_BF16) ? "_bf16" : "_fp8");
                std::string ptag = std::string(mc.label) + "_r" + std::to_string(mc.rates[k]) + psfx;
                assert_exact_0ulp(ym_got, ym_ref, ptag.c_str());
            }
        }

        // 2. Mixed route hitting ALL K rates simultaneously in 1 token: vs linear combo of uniform shards AND FP64 ref!
        std::vector<uint32_t> e_all(topk);
        for (uint32_t s = 0; s < topk; ++s) e_all[s] = s % E;
        std::vector<float> y_mix(H), y_lin(H, 0.0f), y_part(H);
        poison(y_mix);
        check_rc(utq_cuda_moe_forward_f32(c_rag, 0u, x_c1.data(), e_all.data(), w_c1.data(), 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, y_mix.data(), nullptr), "mix_all");
        for (size_t k = 0; k < K_rates; ++k) {
            std::vector<float> wk(topk, 0.0f);
            for (uint32_t s = 0; s < topk; ++s) {
                if ((e_all[s] % K_rates) == k) wk[s] = w_c1[s];
            }
            poison(y_part);
            check_rc(utq_cuda_moe_forward_f32(c_uni[k], 0u, x_c1.data(), e_all.data(), wk.data(), 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, y_part.data(), nullptr), "mix_part");
            for (uint32_t c = 0; c < H; ++c) y_lin[c] += y_part[c];
        }
        assert_close(y_mix, y_lin, 1e-6, 1e-5, (std::string(mc.label) + "_lin_ref").c_str());

        // Also check against exact host FP64 reference!
        std::vector<float> y_f64_ref(H, 0.0f);
        {
            std::vector<double> g_o(I), u_o(I), d_o(H), acc(H, 0.0);
            std::vector<float> act(I);
            for (uint32_t s = 0; s < topk; ++s) {
                const uint32_t e = e_all[s];
                utq::ref_matvec_f64(rag_g.data() + g_off[e], g_sr.data() + size_t(e) * I, gu_su.data(), h_li8[e_cb[e]], e_cb[e], e_r[e], I, H, x_c1.data(), g_o.data());
                utq::ref_matvec_f64(rag_u.data() + u_off[e], u_sr.data() + size_t(e) * I, gu_su.data(), h_li8[e_cb[e]], e_cb[e], e_r[e], I, H, x_c1.data(), u_o.data());
                for (uint32_t j = 0; j < I; ++j) act[j] = utq::utq_swiglu_act(float(g_o[j]), float(u_o[j]), act_mode, swiglu_limit, 0.0f);
                utq::ref_matvec_f64(rag_d.data() + d_off[e], d_sr.data() + size_t(e) * H, dn_su.data(), h_li8[e_cb[e]], e_cb[e], e_r[e], H, I, act.data(), d_o.data());
                for (uint32_t c = 0; c < H; ++c) acc[c] += d_o[c] * double(w_c1[s]);
            }
            for (uint32_t c = 0; c < H; ++c) y_f64_ref[c] = float(acc[c]);
        }
        assert_close(y_mix, y_f64_ref, 1e-2, 5e-2, (std::string(mc.label) + "_f64_ref").c_str());

        // 3. TP=2 decode & prefill BF16 on mixed route
        std::vector<float> y_tp0(H), y_tp1(H), y_tp_sum(H);
        poison(y_tp0); poison(y_tp1);
        check_rc(utq_cuda_moe_forward_f32(c_tp0, 0u, x_c1.data(), e_all.data(), w_c1.data(), 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, y_tp0.data(), nullptr), "nr_tp0_dec");
        check_rc(utq_cuda_moe_forward_f32(c_tp1, 0u, x_c1.data(), e_all.data(), w_c1.data(), 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, y_tp1.data(), nullptr), "nr_tp1_dec");
        for (uint32_t c = 0; c < H; ++c) y_tp_sum[c] = y_tp0[c] + y_tp1[c];
        assert_close(y_tp_sum, y_mix, 1e-5, 1e-5, (std::string(mc.label) + "_TP2_dec").c_str());

        std::vector<uint32_t> e_m32_mix(size_t(M_pre) * topk);
        std::vector<float> w_m32(size_t(M_pre) * topk, 1.0f / float(topk));
        for (uint32_t t = 0; t < M_pre; ++t) {
            for (uint32_t s = 0; s < topk; ++s) e_m32_mix[size_t(t) * topk + s] = (t + s) % E;
        }
        std::vector<float> pf_ref(size_t(M_pre) * H), pf_tp0(size_t(M_pre) * H), pf_tp1(size_t(M_pre) * H), pf_sum(size_t(M_pre) * H);
        poison(pf_ref); poison(pf_tp0); poison(pf_tp1);
        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "0", 1);
        check_rc(utq_cuda_moe_forward_f32(c_rag, 0u, x_m32.data(), e_m32_mix.data(), w_m32.data(), M_pre, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, swiglu_limit, pf_ref.data(), nullptr), "nr_pf_ref");
        check_rc(utq_cuda_moe_forward_f32(c_tp0, 0u, x_m32.data(), e_m32_mix.data(), w_m32.data(), M_pre, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, swiglu_limit, pf_tp0.data(), nullptr), "nr_pf_tp0");
        check_rc(utq_cuda_moe_forward_f32(c_tp1, 0u, x_m32.data(), e_m32_mix.data(), w_m32.data(), M_pre, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, swiglu_limit, pf_tp1.data(), nullptr), "nr_pf_tp1");
        // Also exercise cuBLAS grouped prefill and FP8 prefill on mixed route!
        std::vector<float> pf_cb(size_t(M_pre) * H), pf_fp8(size_t(M_pre) * H);
        poison(pf_cb); poison(pf_fp8);
        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "1", 1);
        check_rc(utq_cuda_moe_forward_f32(c_rag, 0u, x_m32.data(), e_m32_mix.data(), w_m32.data(), M_pre, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, swiglu_limit, pf_cb.data(), nullptr), "nr_pf_cb");
        restore_cb();
        check_rc(utq_cuda_moe_forward_f32(c_rag, 0u, x_m32.data(), e_m32_mix.data(), w_m32.data(), M_pre, topk, UTQ_CUDA_MOE_PREFILL_FP8, act_mode, swiglu_limit, pf_fp8.data(), nullptr), "nr_pf_fp8");
        for (size_t i = 0; i < pf_ref.size(); ++i) pf_sum[i] = pf_tp0[i] + pf_tp1[i];
        assert_close(pf_sum, pf_ref, 1e-4, 1e-4, (std::string(mc.label) + "_TP2_bf16").c_str());
        assert_close(pf_cb,  pf_ref, 1e-2, 5e-2, (std::string(mc.label) + "_cuBLAS").c_str());
        assert_close(pf_fp8, pf_ref, 6e-2, 2e-1, (std::string(mc.label) + "_FP8").c_str());

        // 4. Single-launch CUDA Graph node count proof (uniform == ragged!) + route-2 replay 0-ULP!
        std::vector<uint32_t> e_pure0(topk);
        for (uint32_t s = 0; s < topk; ++s) e_pure0[s] = uint32_t((s * K_rates) % E);
        std::vector<float> yg_eag, yg_cap, yg_r2, yg_u0;
        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "0", 1);
        const size_t n_dec_u = capture_graph_node_count(c_uni[0], 0u, H, 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, x_c1, e_pure0, w_c1, nullptr, &yg_u0);
        const size_t n_dec_r = capture_graph_node_count(c_rag,    0u, H, 1u, topk, UTQ_EXEC_DECODE, act_mode, swiglu_limit, x_c1, e_all,   w_c1, &yg_eag, &yg_cap, &e_pure0, &yg_r2);
        const size_t n_pf_u  = capture_graph_node_count(c_uni[0], 0u, H, M_pre, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, swiglu_limit, x_m32, e_m32_mix, w_m32);
        const size_t n_pf_r  = capture_graph_node_count(c_rag,    0u, H, M_pre, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, swiglu_limit, x_m32, e_m32_mix, w_m32);
        restore_cb();
        if (n_dec_r != n_dec_u || n_pf_r != n_pf_u) {
            fprintf(stderr, "FAIL [%s]: multi-launch detected (dec=%zu vs uni=%zu, pre=%zu vs uni=%zu)\n",
                    mc.label, n_dec_r, n_dec_u, n_pf_r, n_pf_u);
            std::exit(1);
        }
        assert_exact_0ulp(yg_cap, yg_eag, (std::string(mc.label) + "_CG_eq_Eager").c_str());
        assert_exact_0ulp(yg_r2,  yg_u0,  (std::string(mc.label) + "_CG_route2").c_str());
        printf("  PASS [%-28s]: single-launch Graph nodes exact (dec=%zu pre=%zu)\n",
               (std::string(mc.label) + "_1launch").c_str(), n_dec_r, n_pf_r);

        for (UtqCudaCtx* cu : c_uni) utq_cuda_destroy(cu);
        utq_cuda_destroy(c_rag); utq_cuda_destroy(c_tp0); utq_cuda_destroy(c_tp1);
    }

    // 5. Fail-closed negative check: 1.0 bpw (rate_x2=2) with cb_id != 0 must be rejected!
    {
        std::vector<uint8_t> bad_r(E, 2u), bad_cb(E, 1u);
        std::vector<uint32_t> g_tw(size_t(E) * gu_rt * gu_cb * 8u, 0u);
        std::vector<uint32_t> u_tw(size_t(E) * gu_rt * gu_cb * 8u, 0u);
        std::vector<uint32_t> d_tw(size_t(E) * dn_rt * dn_cb * 8u, 0u);
        std::vector<float> g_sr(size_t(E) * I, 0.05f), u_sr(size_t(E) * I, 0.05f), d_sr(size_t(E) * H, 0.05f);
        std::vector<uint32_t> gu_su(H / 32u, 0u), dn_su(I / 32u, 0u);
        const std::string bpath = "/tmp/utq_pe_bad10_cb1_" + pid_s + ".safetensors";
        if (!write_ragged_moe_file(bpath, E, H, I, bad_r, bad_cb, bad_r, bad_cb, bad_r, bad_cb, g_tw, u_tw, d_tw, g_sr, u_sr, d_sr, gu_su, dn_su)) std::exit(1);
        char err[512] = {0};
        UtqCudaCtx* c_bad = utq_cuda_init(0, err, sizeof(err));
        int rc = utq_cuda_load_moe_shard(c_bad, 0u, bpath.c_str(), UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, err, sizeof(err));
        unlink(bpath.c_str());
        utq_cuda_destroy(c_bad);
        if (rc == 0 || strstr(err, "Invalid per-expert") == nullptr) {
            fprintf(stderr, "FAIL [neg 1.0b_cb1]: rc=%d err=%s\n", rc, err);
            std::exit(1);
        }
        printf("  PASS [neg %-24s]: rc=%d (%s)\n", "1.0b_cb1_rejected", rc, err);
    }
}

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && strcmp(argv[1], "--self-test") == 0)) {
        run_multirate_synthetic_suite();
        printf("ALL PER-EXPERT CUDA VERIFICATION CHECKS PASSED!\n");
        return 0;
    }
    if (argc < 4) {
        fprintf(stderr, "Usage: %s [--self-test | <cold_shard> <hot_shard> <mixed_shard> [unfused_shard] [neg_dir]]\n", argv[0]);
        return 2;
    }
    const char* cold_path    = argv[1];
    const char* hot_path     = argv[2];
    const char* mixed_path   = argv[3];
    const char* unfused_path = (argc >= 5 && argv[4][0]) ? argv[4] : nullptr;
    const char* neg_dir      = (argc >= 6 && argv[5][0]) ? argv[5] : nullptr;

    char err[512] = {0};
    UtqCudaCtx* c_cold = utq_cuda_init(0, err, sizeof(err));
    UtqCudaCtx* c_hot  = utq_cuda_init(0, err, sizeof(err));
    UtqCudaCtx* c_mix  = utq_cuda_init(0, err, sizeof(err));
    if (!c_cold || !c_hot || !c_mix) { fprintf(stderr, "init failed: %s\n", err); return 1; }

    check_rc(utq_cuda_load_moe_shard(c_cold, 0, cold_path, 0, 0xFFFFFFFFu, err, sizeof(err)), "load_cold", err);
    check_rc(utq_cuda_load_moe_shard(c_hot,  0, hot_path,  0, 0xFFFFFFFFu, err, sizeof(err)), "load_hot",  err);
    check_rc(utq_cuda_load_moe_shard(c_mix,  0, mixed_path, 0, 0xFFFFFFFFu, err, sizeof(err)), "load_mix", err);

    uint32_t E = 0, H = 0, I = 0;
    check_rc(utq_cuda_layer_dims(c_mix, 0, &E, &H, &I), "dims");
    const char* sk_env = getenv("UTQ_CUDA_DECODE_SPLIT_K");
    printf("[Per-Expert CUDA Verify] Device=%s E=%u H=%u I=%u UTQ_CUDA_DECODE_SPLIT_K=%s\n",
           utq_cuda_device_name(c_mix), E, H, I, sk_env ? sk_env : "auto");

    // Large-magnitude input to exercise DS4.1 clamped SwiGLU saturation (act_mode=1, limit=10.0)
    const uint32_t topk = 8u;
    const uint32_t act_mode = 1u;
    const float swiglu_limit = 10.0f;
    std::vector<float> x_c1(H), x_c4(4u * H), x_m64(64u * H);
    for (size_t i = 0; i < x_m64.size(); ++i) {
        const float v = float(((int((i * 1103515245u + 12345u) >> 16) & 0x7FF) - 1024)) / 128.0f;
        x_m64[i] = v;
        if (i < x_c4.size()) x_c4[i] = v;
        if (i < x_c1.size()) x_c1[i] = v;
    }

    // Scattered hot experts: e % 4 == 1 (so 1,5,9,13,... are hot; 0,2,3,4,6,... are cold)
    std::vector<uint32_t> e_hot(topk), e_cold(topk), e_mix(topk);
    std::vector<float> w_c1(topk);
    for (uint32_t k = 0; k < topk; ++k) {
        e_hot[k]  = (4u * k + 1u) % E;
        e_cold[k] = (4u * k + 2u) % E;
        e_mix[k]  = (k < 3u) ? ((4u * k + 1u) % E) : ((4u * k + 2u) % E);
        w_c1[k]   = 1.0f / float(topk);
    }

    // 1. Pure-hot & pure-cold C=1 0-ULP memcmp (with DS4.1 clamped SwiGLU!)
    std::vector<float> y_ref(H), y_got(H);
    poison(y_ref); poison(y_got);
    check_rc(utq_cuda_moe_forward_f32(c_hot, 0, x_c1.data(), e_hot.data(), w_c1.data(), 1, topk, 0, act_mode, swiglu_limit, y_ref.data(), nullptr), "hot_c1");
    check_rc(utq_cuda_moe_forward_f32(c_mix, 0, x_c1.data(), e_hot.data(), w_c1.data(), 1, topk, 0, act_mode, swiglu_limit, y_got.data(), nullptr), "mix_hot_c1");
    assert_exact_0ulp(y_got, y_ref, "C1_pure_hot_clampedSwiGLU");

    poison(y_ref); poison(y_got);
    check_rc(utq_cuda_moe_forward_f32(c_cold, 0, x_c1.data(), e_cold.data(), w_c1.data(), 1, topk, 0, act_mode, swiglu_limit, y_ref.data(), nullptr), "cold_c1");
    check_rc(utq_cuda_moe_forward_f32(c_mix,  0, x_c1.data(), e_cold.data(), w_c1.data(), 1, topk, 0, act_mode, swiglu_limit, y_got.data(), nullptr), "mix_cold_c1");
    assert_exact_0ulp(y_got, y_ref, "C1_pure_cold_clampedSwiGLU");

    // 2. Mixed C=1 (3 hot + 5 cold) vs additive linear reference (exact per-slot linear combo)
    std::vector<float> w_hot_only(topk, 0.0f), w_cold_only(topk, 0.0f);
    for (uint32_t k = 0; k < topk; ++k) {
        if (k < 3u) w_hot_only[k] = w_c1[k]; else w_cold_only[k] = w_c1[k];
    }
    std::vector<float> y_hpart(H), y_cpart(H), y_sum(H);
    poison(y_hpart); poison(y_cpart); poison(y_got);
    check_rc(utq_cuda_moe_forward_f32(c_hot,  0, x_c1.data(), e_mix.data(), w_hot_only.data(),  1, topk, 0, act_mode, swiglu_limit, y_hpart.data(), nullptr), "mix_ref_h");
    check_rc(utq_cuda_moe_forward_f32(c_cold, 0, x_c1.data(), e_mix.data(), w_cold_only.data(), 1, topk, 0, act_mode, swiglu_limit, y_cpart.data(), nullptr), "mix_ref_c");
    check_rc(utq_cuda_moe_forward_f32(c_mix,  0, x_c1.data(), e_mix.data(), w_c1.data(),        1, topk, 0, act_mode, swiglu_limit, y_got.data(),   nullptr), "mix_c1");
    for (uint32_t i = 0; i < H; ++i) y_sum[i] = y_hpart[i] + y_cpart[i];
    assert_close(y_got, y_sum, 1e-6, 1e-5, "C1_mixed_3hot_5cold");

    // 3. C=4 decode & M=64 prefill (INT8 TC + BF16 TC) 0-ULP memcmp on pure hot/cold
    std::vector<uint32_t> e_m64_hot(64u * topk), e_m64_mix(64u * topk);
    std::vector<float> w_m64(64u * topk, 1.0f / float(topk));
    for (uint32_t t = 0; t < 64u; ++t) {
        for (uint32_t k = 0; k < topk; ++k) {
            e_m64_hot[t * topk + k] = (4u * ((t + k) % (E / 4u)) + 1u) % E;
            e_m64_mix[t * topk + k] = ((t + k) % 3u == 0u) ? ((4u * ((t + k) % (E / 4u)) + 1u) % E)
                                                           : ((4u * ((t + k) % (E / 4u)) + 2u) % E);
        }
    }
    std::vector<float> yc4_ref(4u * H), yc4_got(4u * H);
    poison(yc4_ref); poison(yc4_got);
    check_rc(utq_cuda_moe_forward_f32(c_hot, 0, x_c4.data(), e_m64_hot.data(), w_m64.data(), 4, topk, 0, act_mode, swiglu_limit, yc4_ref.data(), nullptr), "c4_ref");
    check_rc(utq_cuda_moe_forward_f32(c_mix, 0, x_c4.data(), e_m64_hot.data(), w_m64.data(), 4, topk, 0, act_mode, swiglu_limit, yc4_got.data(), nullptr), "c4_got");
    assert_exact_0ulp(yc4_got, yc4_ref, "C4_pure_hot_0ulp");

    for (uint32_t pf = 1u; pf <= 2u; ++pf) {
        std::vector<float> ym_ref(64u * H), ym_got(64u * H);
        poison(ym_ref); poison(ym_got);
        check_rc(utq_cuda_moe_forward_f32(c_hot, 0, x_m64.data(), e_m64_hot.data(), w_m64.data(), 64, topk, pf, act_mode, swiglu_limit, ym_ref.data(), nullptr), "pf_ref");
        check_rc(utq_cuda_moe_forward_f32(c_mix, 0, x_m64.data(), e_m64_hot.data(), w_m64.data(), 64, topk, pf, act_mode, swiglu_limit, ym_got.data(), nullptr), "pf_got");
        assert_exact_0ulp(ym_got, ym_ref, pf == 1u ? "Prefill_I8_M64_0ulp" : "Prefill_BF16_M64_0ulp");
    }

    // 4. TP=2 decode AND TP=2 prefill (R0 + R1 == TP1) on mixed routes
    UtqCudaCtx* c_tp0 = utq_cuda_init(0, err, sizeof(err));
    UtqCudaCtx* c_tp1 = utq_cuda_init(0, err, sizeof(err));
    check_rc(utq_cuda_load_moe_shard_tp(c_tp0, 0, mixed_path, 0, 2, 0, 0xFFFFFFFFu, err, sizeof(err)), "tp0_load", err);
    check_rc(utq_cuda_load_moe_shard_tp(c_tp1, 0, mixed_path, 1, 2, 0, 0xFFFFFFFFu, err, sizeof(err)), "tp1_load", err);
    std::vector<float> y_tp0(H), y_tp1(H), y_tp_sum(H);
    poison(y_tp0); poison(y_tp1);
    check_rc(utq_cuda_moe_forward_f32(c_tp0, 0, x_c1.data(), e_mix.data(), w_c1.data(), 1, topk, 0, act_mode, swiglu_limit, y_tp0.data(), nullptr), "tp0_dec");
    check_rc(utq_cuda_moe_forward_f32(c_tp1, 0, x_c1.data(), e_mix.data(), w_c1.data(), 1, topk, 0, act_mode, swiglu_limit, y_tp1.data(), nullptr), "tp1_dec");
    for (uint32_t i = 0; i < H; ++i) y_tp_sum[i] = y_tp0[i] + y_tp1[i];
    assert_close(y_tp_sum, y_got, 1e-5, 1e-5, "TP2_decode_R0plusR1_eq_TP1");

    std::vector<float> pf_tp_ref(64u * H), pf_tp0(64u * H), pf_tp1(64u * H), pf_tp_sum(64u * H);
    poison(pf_tp_ref); poison(pf_tp0); poison(pf_tp1);
    check_rc(utq_cuda_moe_forward_f32(c_mix, 0, x_m64.data(), e_m64_mix.data(), w_m64.data(), 64, topk, 2, act_mode, swiglu_limit, pf_tp_ref.data(), nullptr), "tp_pf_ref");
    check_rc(utq_cuda_moe_forward_f32(c_tp0, 0, x_m64.data(), e_m64_mix.data(), w_m64.data(), 64, topk, 2, act_mode, swiglu_limit, pf_tp0.data(),    nullptr), "tp0_pf");
    check_rc(utq_cuda_moe_forward_f32(c_tp1, 0, x_m64.data(), e_m64_mix.data(), w_m64.data(), 64, topk, 2, act_mode, swiglu_limit, pf_tp1.data(),    nullptr), "tp1_pf");
    for (size_t i = 0; i < pf_tp_ref.size(); ++i) pf_tp_sum[i] = pf_tp0[i] + pf_tp1[i];
    assert_close(pf_tp_sum, pf_tp_ref, 1e-4, 1e-4, "TP2_prefill_BF16_M64");
    utq_cuda_destroy(c_tp0); utq_cuda_destroy(c_tp1);

    // 5. CUDA Graph capture + multi-route replay + aux_stream latency benchmark!
    std::vector<float> yg_cold, yg_hot, yg_mix1, yg_mix2;
    const double us_cold = bench_graph_us(c_cold, 0, H, topk, x_c1, e_mix, w_c1, act_mode, swiglu_limit, yg_cold);
    const double us_hot  = bench_graph_us(c_hot,  0, H, topk, x_c1, e_mix, w_c1, act_mode, swiglu_limit, yg_hot);
    const double us_mix  = bench_graph_us(c_mix,  0, H, topk, x_c1, e_mix, w_c1, act_mode, swiglu_limit, yg_mix1, &e_hot, &yg_mix2);
    // Verify BF16 graph replay is close to FP32 eager (BF16 input rounding <= 1e-2 rel) AND route 2 is 0-ULP!
    assert_close(yg_mix1, y_got, 1e-2, 2e-1, "CUDAGraph_BF16_vs_F32");
    std::vector<float> yg_hot_direct;
    (void)bench_graph_us(c_hot, 0, H, topk, x_c1, e_hot, w_c1, act_mode, swiglu_limit, yg_hot_direct);
    assert_exact_0ulp(yg_mix2, yg_hot_direct, "CUDAGraph_replay_route2_0ulp");

    const double exp_weighted = (3.0 * us_hot + 5.0 * us_cold) / 8.0;
    const double ovh_pct = (us_mix - exp_weighted) / exp_weighted * 100.0;
    printf("  [CUDA Graph C=1 Latency] uniform_cold=%.1f us/L | uniform_hot=%.1f us/L | expected_weighted=%.1f us/L | MIX_aux=%.1f us/L (overhead=%+.1f%%)\n",
           us_cold, us_hot, exp_weighted, us_mix, ovh_pct);

    // 6. Optional unfused distinct gate!=up shard test
    if (unfused_path) {
        UtqCudaCtx* c_unf = utq_cuda_init(0, err, sizeof(err));
        check_rc(utq_cuda_load_moe_shard(c_unf, 0, unfused_path, 0, 0xFFFFFFFFu, err, sizeof(err)), "load_unfused", err);
        std::vector<float> y_unf(H);
        poison(y_unf);
        check_rc(utq_cuda_moe_forward_f32(c_unf, 0, x_c1.data(), e_hot.data(), w_c1.data(), 1, topk, 0, act_mode, swiglu_limit, y_unf.data(), nullptr), "unfused_hot");
        assert_all_finite_nonzero(y_unf, "unfused_distinct_gu");
        printf("  PASS [%-28s]: loaded & executed distinct gate!=up\n", "unfused_distinct_gu");
        utq_cuda_destroy(c_unf);
    }

    // 7. Exact fail-closed negative rejections (specific error message checks!)
    if (neg_dir) {
        struct NegCase { const char* file; const char* needle; };
        const NegCase cases[] = {
            {"neg_missing_feature.safetensors", "per_expert_bpw"},
            {"neg_reader_v2.safetensors",       "min_reader_version"},
            {"neg_bad_pair.safetensors",        "Invalid per-expert"},
            {"neg_bad_len.safetensors",         "trellis_flat length"},
            {"neg_u8_misaligned.safetensors",   "Misaligned multibyte"},
            {"neg_orphan_u8.safetensors",       "Orphan expert_bpw_x2"},
            {"neg_ambiguous.safetensors",       "Ambiguous shard"},
            {"neg_dup_key.safetensors",         "Bad safetensors JSON"},
        };
        UtqCudaCtx* c_neg = utq_cuda_init(0, err, sizeof(err));
        for (const auto& nc : cases) {
            std::string p = std::string(neg_dir) + "/" + nc.file;
            err[0] = '\0';
            int rc = utq_cuda_load_moe_shard(c_neg, 0, p.c_str(), 0, 0xFFFFFFFFu, err, sizeof(err));
            if (rc == 0 || strstr(err, nc.needle) == nullptr) {
                fprintf(stderr, "FAIL [neg %s]: rc=%d err=%s (expected needle '%s')\n", nc.file, rc, err, nc.needle);
                return 1;
            }
            printf("  PASS [neg %-24s]: rc=%d (%s)\n", nc.file, rc, err);
        }
        utq_cuda_destroy(c_neg);
    }

    utq_cuda_destroy(c_cold);
    utq_cuda_destroy(c_hot);
    utq_cuda_destroy(c_mix);
    run_multirate_synthetic_suite();
    printf("ALL PER-EXPERT CUDA VERIFICATION CHECKS PASSED!\n");
    return 0;
}
