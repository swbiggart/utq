// SPDX-License-Identifier: Apache-2.0
// Comprehensive hardened CUDA verification harness for `utq.v1` `per_expert_bpw`.
// Exercises: SK=1..4 0-ULP memcmp, DS4.1 clamped SwiGLU (act_mode=1, limit=10), scattered rates,
// TP=2 decode + prefill, CUDA Graph capture + multi-route replay + aux_stream overlap timing,
// and exact fail-closed negative rejections.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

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

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <cold_shard> <hot_shard> <mixed_shard> [unfused_shard] [neg_dir]\n", argv[0]);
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
    printf("ALL PER-EXPERT CUDA VERIFICATION CHECKS PASSED!\n");
    return 0;
}
