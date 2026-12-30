// SPDX-License-Identifier: Apache-2.0
// Live NVIDIA CUDA (sm_86 / sm_89 / sm_120 / sm_121) Verifier & Benchmark for `utq.v1`
// Mirrors `kernels/metal/utq_metal_verify.mm` bit-for-bit on identical seeds & shards!
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>
#include "kernels_utq.cuh"
#include "utq_cuda_runtime.h"

extern "C" uint64_t utq_cuda_moe_cublas_proj_count(const UtqCudaCtx* ctx);

static bool verify_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return false;
    while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
    std::string s;
    while (*v) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*v++))));
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return (s == "1" || s == "true" || s == "yes" || s == "on");
}

static bool verify_cublas_grouped_available() {
    static const char* const kNames[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so", nullptr};
    for (const char* name : kNames) {
        void* dl = name ? dlopen(name, RTLD_LAZY | RTLD_LOCAL) : RTLD_DEFAULT;
        if (!dl && name) continue;
        bool ok = dlsym(dl, "cublasCreate_v2") && dlsym(dl, "cublasDestroy_v2") &&
                  dlsym(dl, "cublasSetStream_v2") && dlsym(dl, "cublasGemmGroupedBatchedEx");
        if (dl && name) dlclose(dl);
        if (ok) return true;
    }
    return false;
}

static float verify_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

using namespace utq;

#define CK(c) do { cudaError_t _e = (c); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while(0)

static uint64_t fnv1a_bf16_digest(const float* y, size_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t b = f32_to_bf16_rne(y[i]);
        h ^= (b & 0xFFu);        h *= 0x100000001B3ull;
        h ^= ((b >> 8) & 0xFFu); h *= 0x100000001B3ull;
    }
    return h;
}

template <typename F>
static double bench_us(int warmup, int iters, F&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) fn();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, a, b));
        double us = (double(ms) * 1000.0) / double(iters);
        if (us < best) best = us;
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return best;
}

template <uint32_t CB_ID, uint32_t R>
static void run_parity_case(
    const char* tag,
    uint64_t expected_golden,
    const float* h_X, const float* h_sr, const uint32_t* h_su,
    const int8_t* h_li8, const uint16_t* d_lf16, const uint16_t* d_lbf16, const int8_t* d_li8,
    const __nv_bfloat16* d_Xrot, const int8_t* d_Qi8, const float* d_Sblk,
    const float* d_sr, const uint32_t* d_eids_zero, const UtqExpertTile* d_tile,
    float* d_Ydec_all, float* d_Part, float* d_Ysk1, float* d_Ysk2,
    float* d_Ypre_i8, float* d_Ypre_bf16, uint32_t& rng
) {
    const int N = 256, K = 512, M_pre = 32, SK = 4;
    const uint32_t nwords = 4u * R;
    std::vector<uint32_t> W((N / 32) * (K / 8) * nwords);
    for (auto& w : W) { rng = rng * 1664525u + 1013904223u; w = rng; }

    uint32_t* d_W = nullptr;
    CK(cudaMalloc(&d_W, W.size() * 4));
    CK(cudaMemcpy(d_W, W.data(), W.size() * 4, cudaMemcpyHostToDevice));
    {
        const uint64_t n_grp_tot = uint64_t(N / 32) * uint64_t(K / 64);
        utq_transcode_v1_to_lm_kernel<R><<<uint32_t((n_grp_tot + 3u) >> 2), 128>>>(d_W, n_grp_tot);
        CK(cudaGetLastError());
    }

    std::vector<double> ref0(N);
    ref_matvec_f64(W.data(), h_sr, h_su, h_li8, CB_ID, R, N, K, h_X, ref0.data());

    // 1. Single-pass decode (SK=1) across ALL M_pre=32 rows (row 0 is golden vector, all 32 rows verify BF16 TC!)
    utq_decode_sk_kernel<CB_ID, R, 1><<<dim3(N / 32, M_pre, 1), UTQ_DECODE_THREADS>>>(
        d_W, d_sr, d_Xrot, d_eids_zero, d_Ydec_all, d_lf16, N, K, M_pre, 1, 1);

    // 2. Deterministic 2-pass Split-K=4 decode (twice for 0-ULP determinism check!)
    utq_decode_sk_kernel<CB_ID, R, 1><<<dim3(N / 32, 1, SK), UTQ_DECODE_THREADS>>>(
        d_W, d_sr, d_Xrot, nullptr, d_Part, d_lf16, N, K, 1, 1, SK);
    utq_splitk_reduce_kernel<<<dim3((N + 255) / 256, 1, 1), 256>>>(
        d_Part, d_sr, nullptr, d_Ysk1, N, 1, 1, SK);

    utq_decode_sk_kernel<CB_ID, R, 1><<<dim3(N / 32, 1, SK), UTQ_DECODE_THREADS>>>(
        d_W, d_sr, d_Xrot, nullptr, d_Part, d_lf16, N, K, 1, 1, SK);
    utq_splitk_reduce_kernel<<<dim3((N + 255) / 256, 1, 1), 256>>>(
        d_Part, d_sr, nullptr, d_Ysk2, N, 1, 1, SK);

    // 3. Zero-drift BF16 Tensor Core prefill (ALL M_pre=32 rows!)
    utq_prefill_bf16_tc_kernel<CB_ID, R><<<dim3(N / 32, 1), 128>>>(
        d_W, d_sr, d_Xrot, d_tile, d_Ypre_bf16, d_lbf16, N, K);

    // 4. INT8 Tensor Core prefill (ALL M_pre=32 rows!)
    utq_prefill_i8_tc_kernel<CB_ID, R><<<dim3(N / 32, 1), 128>>>(
        d_W, d_sr, d_Qi8, d_Sblk, d_tile, d_Ypre_i8, d_li8, N, K);

    // 5. Roofline fused BF16 decode (B=1 SK=1, B=1 SK=4, B=8 SK=1, B=16 SK=1) + BF16 dequant parity!
    uint16_t *d_Ybf16 = nullptr, *d_Wbf16 = nullptr;
    CK(cudaMalloc(&d_Ybf16, size_t(M_pre) * N * sizeof(uint16_t)));
    CK(cudaMalloc(&d_Wbf16, size_t(N) * K * sizeof(uint16_t)));
    UtqFusedDenseDesc desc{};
    desc.words[0]   = d_W;
    desc.s_row[0]   = d_sr;
    desc.rt_end[0]  = uint32_t(N / 32);
    desc.col_off[0] = 0u;
    desc.orig_n[0]  = uint32_t(N);
    desc.num_projs  = 1u;
    desc.total_n_rt = uint32_t(N / 32);
    desc.K          = uint32_t(K);
    desc.out_stride = uint32_t(N);

    const uint32_t n_cta_b1 = (uint32_t(N / 32) + 1u) >> 1;
    utq_dense_decode_bf16_kernel<CB_ID, R, 1><<<dim3(n_cta_b1, 1, 1), 256>>>(
        desc, d_Xrot, d_Part, d_Ybf16, d_li8, 1, 1);
    std::vector<uint16_t> ybf_b1(N), ybf_b1_sk4(N), ybf_b8(8 * N), ybf_b16(16 * N), h_wbf16(size_t(N) * K);
    CK(cudaMemcpy(ybf_b1.data(), d_Ybf16, N * 2, cudaMemcpyDeviceToHost));

    utq_dense_decode_bf16_kernel<CB_ID, R, 1><<<dim3(n_cta_b1, 1, SK), 256>>>(
        desc, d_Xrot, d_Part, d_Ybf16, d_li8, 1, SK);
    utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255) / 256, 1, 1), 256>>>(desc, d_Part, d_Ybf16, 1, SK, LUT_UNIT_SCALE);
    CK(cudaMemcpy(ybf_b1_sk4.data(), d_Ybf16, N * 2, cudaMemcpyDeviceToHost));

    utq_dense_tc_decode_bf16_kernel<CB_ID, R, 8><<<dim3(N / 32, 1, 1), 128>>>(
        desc, d_Xrot, d_Part, d_Ybf16, d_lbf16, 8, 1);
    CK(cudaMemcpy(ybf_b8.data(), d_Ybf16, size_t(8) * N * 2, cudaMemcpyDeviceToHost));

    utq_dense_tc_decode_bf16_kernel<CB_ID, R, 16><<<dim3(N / 32, 1, SK), 128>>>(
        desc, d_Xrot, d_Part, d_Ybf16, d_lbf16, 16, SK);
    utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255) / 256, 16, 1), 256>>>(desc, d_Part, d_Ybf16, 16, SK, 1.0f);
    CK(cudaMemcpy(ybf_b16.data(), d_Ybf16, size_t(16) * N * 2, cudaMemcpyDeviceToHost));

    utq_dequant_dense_bf16_kernel<CB_ID, R><<<dim3(K / 128, N / 32), 128>>>(
        d_W, d_sr, d_li8, d_Wbf16, 0u, uint32_t(N), uint32_t(K));
    CK(cudaMemcpy(h_wbf16.data(), d_Wbf16, size_t(N) * K * 2, cudaMemcpyDeviceToHost));
    CK(cudaFree(d_Ybf16));
    CK(cudaFree(d_Wbf16));
    CK(cudaDeviceSynchronize());

    std::vector<float> ydec_all(M_pre * N), ysk1(N), ysk2(N), ypre_i8(M_pre * N), ypre_bf16(M_pre * N);
    CK(cudaMemcpy(ydec_all.data(), d_Ydec_all, size_t(M_pre) * N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ysk1.data(), d_Ysk1, N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ysk2.data(), d_Ysk2, N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ypre_i8.data(), d_Ypre_i8, size_t(M_pre) * N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ypre_bf16.data(), d_Ypre_bf16, size_t(M_pre) * N * 4, cudaMemcpyDeviceToHost));
    CK(cudaFree(d_W));

    const float* ydec = ydec_all.data();
    bool det_ok = (memcmp(ysk1.data(), ysk2.data(), N * sizeof(float)) == 0);
    double ed = 0, esk = 0, en = 0, er_b1 = 0, er_sk4 = 0;
    for (int i = 0; i < N; ++i) {
        double dd  = ydec[i] - ref0[i]; ed  += dd * dd;
        double dsk = ysk1[i] - ref0[i]; esk += dsk * dsk;
        double db1 = double(bf16_to_f32(ybf_b1[i])) - double(ydec[i]); er_b1 += db1 * db1;
        double ds4 = double(bf16_to_f32(ybf_b1_sk4[i])) - double(ydec[i]); er_sk4 += ds4 * ds4;
        en += ref0[i] * ref0[i];
    }
    double er_b8 = 0, er_b16 = 0, er_dq = 0, en_b16 = 0;
    // Compare dequantized BF16 W @ X_rot[0] vs ref0 (using host X_rot reconstructed via fwht128_exact_f32)
    std::vector<float> h_xrot0(K);
    for (int blk = 0; blk < K; blk += 128) {
        float tmp[128];
        for (int q = 0; q < 128; ++q) tmp[q] = apply_su_f32(h_X[blk + q], h_su, uint32_t(blk + q));
        fwht128_exact_f32(tmp);
        for (int q = 0; q < 128; ++q) h_xrot0[blk + q] = bf16_to_f32(f32_to_bf16_rne(tmp[q]));
    }
    for (int r = 0; r < N; ++r) {
        double dot = 0.0;
        for (int c = 0; c < K; ++c) dot += double(bf16_to_f32(h_wbf16[size_t(r) * K + c])) * double(h_xrot0[c]);
        double ddq = dot - ref0[r];
        er_dq += ddq * ddq;
    }
    for (int m = 0; m < 16; ++m) {
        const float* ydec_m = ydec_all.data() + size_t(m) * N;
        for (int i = 0; i < N; ++i) {
            double d16 = double(bf16_to_f32(ybf_b16[size_t(m) * N + i])) - double(ydec_m[i]);
            er_b16 += d16 * d16;
            en_b16 += double(ydec_m[i]) * double(ydec_m[i]);
            if (m < 8) {
                double d8 = double(bf16_to_f32(ybf_b8[size_t(m) * N + i])) - double(ydec_m[i]);
                er_b8 += d8 * d8;
            }
        }
    }
    double ep_i8 = 0, ep_bf16 = 0, ep_bf16_vs_dec = 0, en_all = 0, edec_all = 0;
    std::vector<double> ref_m(N);
    for (int m = 0; m < M_pre; ++m) {
        ref_matvec_f64(W.data(), h_sr, h_su, h_li8, CB_ID, R, N, K, h_X + size_t(m) * K, ref_m.data());
        const float* ydec_m   = ydec_all.data() + size_t(m) * N;
        const float* ypre_m   = ypre_i8.data() + size_t(m) * N;
        const float* ypreb_m  = ypre_bf16.data() + size_t(m) * N;
        for (int i = 0; i < N; ++i) {
            double di8  = ypre_m[i] - ref_m[i];
            double dbf  = ypreb_m[i] - ref_m[i];
            double dbd  = double(ypreb_m[i]) - double(ydec_m[i]);
            ep_i8          += di8 * di8;
            ep_bf16        += dbf * dbf;
            ep_bf16_vs_dec += dbd * dbd;
            en_all         += ref_m[i] * ref_m[i];
            edec_all       += double(ydec_m[i]) * double(ydec_m[i]);
        }
    }
    double rdec = sqrt(ed / en), rsk = sqrt(esk / en);
    double rpre_i8 = sqrt(ep_i8 / en_all);
    double rpre_bf16 = sqrt(ep_bf16 / en_all);
    double rpre_bf16_dec = sqrt(ep_bf16_vs_dec / edec_all);
    double rr_b1  = sqrt(er_b1 / en);
    double rr_sk4 = sqrt(er_sk4 / en);
    double rr_b8  = sqrt(er_b8 / (en_b16 * 0.5));
    double rr_b16 = sqrt(er_b16 / en_b16);
    double rr_dq  = sqrt(er_dq / en);
    const uint64_t dec_bf16_hash = fnv1a_bf16_digest(ydec, N);
    const uint64_t sk_bf16_hash  = fnv1a_bf16_digest(ysk1.data(), N);
    bool golden_ok = dec_bf16_hash == expected_golden && sk_bf16_hash == expected_golden;
    bool ok = (rdec < 5e-3 && rsk < 5e-3 && rpre_bf16 < 5e-3 && rpre_bf16_dec < 5e-4 &&
               rpre_i8 < 1.2e-2 && rr_b1 < 3e-3 && rr_sk4 < 3e-3 && rr_b8 < 3e-3 && rr_b16 < 3e-3 &&
               rr_dq < 5e-3 && det_ok && golden_ok);
    printf("  [%s] %-18s | dec=%.2e sk4=%.2e (det=%d) | roof(b1=%.1e b8=%.1e b16=%.1e dq=%.1e) | pre_BF16=%.2e | golden=0x%016llx\n",
           ok ? "PASS" : "FAIL", tag, rdec, rsk, int(det_ok), rr_b1, rr_b8, rr_b16, rr_dq, rpre_bf16_dec,
           (unsigned long long)dec_bf16_hash);
    if (!ok) {
        fprintf(stderr, "    exp=0x%016llx dec=0x%016llx sk4=0x%016llx b1=%.2e sk4=%.2e b8=%.2e b16=%.2e dq=%.2e\n",
                (unsigned long long)expected_golden, (unsigned long long)dec_bf16_hash, (unsigned long long)sk_bf16_hash,
                rr_b1, rr_sk4, rr_b8, rr_b16, rr_dq);
        exit(3);
    }
}

template <uint32_t CB_ID, uint32_t R>
static void run_large_k_splitk_and_partial_m(
    const char* tag,
    const int8_t* h_li8, const int8_t* d_li8, const uint16_t* d_lbf16,
    uint32_t& rng
) {
    // Exercises K=6656 for 5 bpw and K=2048 (n_k16=128) otherwise with odd/non-power-of-2 SK in {1, 2, 3, 5, 7}
    // (specifically SK=3 -> per_w=11 odd >= 3 for B_MMA=8 PIPE=2 prefetch bounds!),
    // odd total_n_rt=3 (N=96, orig_n=77 crop), non-4-aligned orig_k,
    // unaligned 2-byte base pointer for utq_prep_dense_bf16_kernel,
    // and partial-M across B_TOK={1,2} & B_MMA={8,16,32} + M=33 2-chunk!
    const uint32_t N = 96u, orig_n = 77u, K = R == 10u ? 6656u : 2048u, orig_k = K - 2u, M_max = 33u, SK_max = 7u;
    const uint32_t nwords = 4u * R;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

    std::vector<uint32_t> W(size_t(N / 32u) * (K / 8u) * nwords);
    std::vector<float> h_sr(N), h_X_f32(size_t(M_max) * K, 0.0f);
    std::vector<uint16_t> h_X_bf16_unaligned(size_t(M_max) * orig_k + 1u, 0u);
    std::vector<uint32_t> h_su(K / 32u);
    for (auto& w : W) w = next_u32();
    for (uint32_t i = 0u; i < N; ++i) h_sr[i] = (i < orig_n) ? (0.05f + 0.08f * fabsf(next_f32())) : 0.0f;
    for (auto& u : h_su) u = next_u32();
    for (uint32_t m = 0u; m < M_max; ++m) {
        for (uint32_t k = 0u; k < orig_k; ++k) {
            uint16_t b = f32_to_bf16_rne(next_f32());
            h_X_bf16_unaligned[1u + size_t(m) * orig_k + k] = b;
            h_X_f32[size_t(m) * K + k] = bf16_to_f32(b);
        }
    }

    std::vector<std::vector<double>> refs(M_max, std::vector<double>(N));
    for (uint32_t m = 0u; m < M_max; ++m) {
        ref_matvec_f64(W.data(), h_sr.data(), h_su.data(), h_li8, CB_ID, R, int(N), int(K),
                       h_X_f32.data() + size_t(m) * K, refs[m].data());
    }

    uint32_t *d_W = nullptr, *d_su = nullptr;
    float *d_sr = nullptr, *d_Part = nullptr;
    uint16_t *d_X_raw = nullptr, *d_Y = nullptr;
    __nv_bfloat16* d_Xrot = nullptr;
    CK(cudaMalloc(&d_W, W.size() * 4u));
    CK(cudaMemcpy(d_W, W.data(), W.size() * 4u, cudaMemcpyHostToDevice));
    {
        const uint64_t n_grp_tot = uint64_t(N / 32u) * uint64_t(K / 64u);
        utq_transcode_v1_to_lm_kernel<R><<<uint32_t((n_grp_tot + 3u) >> 2), 128>>>(d_W, n_grp_tot);
        CK(cudaGetLastError());
    }
    CK(cudaMalloc(&d_sr, N * 4u));
    CK(cudaMemcpy(d_sr, h_sr.data(), N * 4u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_su, h_su.size() * 4u));
    CK(cudaMemcpy(d_su, h_su.data(), h_su.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_X_raw, h_X_bf16_unaligned.size() * 2u));
    CK(cudaMemcpy(d_X_raw, h_X_bf16_unaligned.data(), h_X_bf16_unaligned.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_Xrot, size_t(M_max) * K * 2u));
    CK(cudaMalloc(&d_Part, size_t(SK_max) * M_max * N * 4u));
    CK(cudaMalloc(&d_Y, size_t(M_max) * orig_n * 2u));

    // Deliberately pass 2-byte aligned pointer (d_X_raw + 1) with non-4-aligned orig_k.
    const uint32_t total_warps = M_max * (K >> 7);
    utq_prep_dense_bf16_kernel<<<(total_warps + 3u) >> 2, 128>>>(
        d_X_raw + 1u, d_su, d_Xrot, orig_k, K, M_max);
    CK(cudaDeviceSynchronize());

    UtqFusedDenseDesc desc{};
    desc.words[0]   = d_W;
    desc.s_row[0]   = d_sr;
    desc.rt_end[0]  = N / 32u;
    desc.col_off[0] = 0u;
    desc.orig_n[0]  = orig_n;
    desc.num_projs  = 1u;
    desc.total_n_rt = N / 32u;
    desc.K          = K;
    desc.out_stride = orig_n;

    double worst_rel = 0.0;
    const int sk_list[] = {1, 2, 3, 5, 7};
    const int m_list[]  = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    std::vector<uint16_t> h_Y(size_t(M_max) * orig_n);
    std::vector<uint16_t> h_Y_b1_sk1(orig_n), h_Y_b1_ref(orig_n);

    for (int sk : sk_list) {
        for (int m_tot : m_list) {
            CK(cudaMemset(d_Y, 0xFF, size_t(m_tot) * orig_n * 2u));
            for (int b0 = 0; b0 < m_tot; ) {
                const int b_cur = ((m_tot - b0) >= 32) ? 32 : (m_tot - b0);
                const __nv_bfloat16* x_sub = d_Xrot + size_t(b0) * K;
                uint16_t* y_sub = d_Y + size_t(b0) * orig_n;
                if (b_cur <= 2) {
                    const uint32_t n_cta_x = (desc.total_n_rt + 1u) >> 1;
                    if (b_cur == 1) {
                        utq_dense_decode_bf16_kernel<CB_ID, R, 1><<<dim3(n_cta_x, 1u, uint32_t(sk)), 256>>>(
                            desc, x_sub, d_Part, y_sub, d_li8, b_cur, sk);
                    } else {
                        utq_dense_decode_bf16_kernel<CB_ID, R, 2><<<dim3(n_cta_x, 1u, uint32_t(sk)), 256>>>(
                            desc, x_sub, d_Part, y_sub, d_li8, b_cur, sk);
                    }
                    if (sk > 1) {
                        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255u) / 256u, uint32_t(b_cur), 1u), 256>>>(
                            desc, d_Part, y_sub, b_cur, sk, LUT_UNIT_SCALE);
                    }
                } else if (b_cur <= 8) {
                    utq_dense_tc_decode_bf16_kernel<CB_ID, R, 8><<<dim3(desc.total_n_rt, 1u, uint32_t(sk)), 128>>>(
                        desc, x_sub, d_Part, y_sub, d_lbf16, b_cur, sk);
                    if (sk > 1) {
                        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255u) / 256u, uint32_t(b_cur), 1u), 256>>>(
                            desc, d_Part, y_sub, b_cur, sk, 1.0f);
                    }
                } else if (b_cur <= 16) {
                    utq_dense_tc_decode_bf16_kernel<CB_ID, R, 16><<<dim3(desc.total_n_rt, 1u, uint32_t(sk)), 128>>>(
                        desc, x_sub, d_Part, y_sub, d_lbf16, b_cur, sk);
                    if (sk > 1) {
                        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255u) / 256u, uint32_t(b_cur), 1u), 256>>>(
                            desc, d_Part, y_sub, b_cur, sk, 1.0f);
                    }
                } else {
                    utq_dense_tc_decode_bf16_kernel<CB_ID, R, 32><<<dim3(desc.total_n_rt, 1u, uint32_t(sk)), 128>>>(
                        desc, x_sub, d_Part, y_sub, d_lbf16, b_cur, sk);
                    if (sk > 1) {
                        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255u) / 256u, uint32_t(b_cur), 1u), 256>>>(
                            desc, d_Part, y_sub, b_cur, sk, 1.0f);
                    }
                }
                b0 += b_cur;
            }
            CK(cudaMemcpy(h_Y.data(), d_Y, size_t(m_tot) * orig_n * 2u, cudaMemcpyDeviceToHost));
            // 0-ULP memcmp gate: B_TOK=2 row 0 must be bit-identical to B_TOK=1 row 0 at every SK!
            if (m_tot == 1) {
                memcpy(h_Y_b1_ref.data(), h_Y.data(), orig_n * 2u);
                if (sk == 1) memcpy(h_Y_b1_sk1.data(), h_Y.data(), orig_n * 2u);
                // Fused prep must preserve the output even when a split cuts a FWHT block.
                const dim3 grid((desc.total_n_rt + 1u) >> 1, 1u, uint32_t(sk));
                CK(cudaMemset(d_Y, 0xFF, orig_n * 2u));
                utq_dense_decode_bf16_kernel<CB_ID, R, 1, true><<<grid, 256, K * sizeof(uint16_t)>>>(
                    desc, nullptr, d_Part, d_Y, d_li8, 1, sk, d_X_raw + 1u, d_su, orig_k);
                if (sk > 1) {
                    utq_dense_splitk_reduce_bf16_kernel<<<(N + 255u) / 256u, 256>>>(
                        desc, d_Part, d_Y, 1, sk, LUT_UNIT_SCALE);
                }
                CK(cudaMemcpy(h_Y.data(), d_Y, orig_n * 2u, cudaMemcpyDeviceToHost));
                if (memcmp(h_Y.data(), h_Y_b1_ref.data(), orig_n * 2u) != 0) {
                    fprintf(stderr, "FAIL Part 1b %s SK=%d fused prep mismatch\n", tag, sk);
                    exit(3);
                }
            } else if (m_tot == 2) {
                if (memcmp(h_Y.data(), h_Y_b1_ref.data(), orig_n * 2u) != 0) {
                    fprintf(stderr, "FAIL Part 1b %s SK=%d B_TOK=2 row 0 != B_TOK=1 (0-ULP memcmp)\n", tag, sk);
                    exit(3);
                }
            }
            double err2 = 0.0, ref2 = 0.0;
            for (int m = 0; m < m_tot; ++m) {
                for (uint32_t i = 0u; i < orig_n; ++i) {
                    const double d = double(bf16_to_f32(h_Y[size_t(m) * orig_n + i])) - refs[size_t(m)][i];
                    err2 += d * d;
                    ref2 += refs[size_t(m)][i] * refs[size_t(m)][i];
                }
            }
            const double rel = sqrt(err2 / (ref2 + 1e-18));
            if (rel > worst_rel) worst_rel = rel;
            if (rel >= 8e-3) {
                fprintf(stderr, "FAIL Part 1b %s SK=%d M=%d rel=%.3e\n", tag, sk, m_tot, rel);
                exit(3);
            }
        }
    }

    // Also exercise B_TOK=2 kernel called directly with B_actual=1 (verifies xp1 bounds guard + 0-ULP parity!)
    {
        const uint32_t n_cta_x = (desc.total_n_rt + 1u) >> 1;
        utq_dense_decode_bf16_kernel<CB_ID, R, 2><<<dim3(n_cta_x, 1u, 1u), 256>>>(
            desc, d_Xrot, d_Part, d_Y, d_li8, 1, 1);
        CK(cudaMemcpy(h_Y.data(), d_Y, orig_n * 2u, cudaMemcpyDeviceToHost));
        if (memcmp(h_Y.data(), h_Y_b1_sk1.data(), orig_n * 2u) != 0) {
            fprintf(stderr, "FAIL Part 1b %s B_TOK=2 B_actual=1 != B_TOK=1 (0-ULP memcmp)\n", tag);
            exit(3);
        }
    }

    // Odd K/128 (K=384 = 128*3, n_cb=48 -> 12 tiles/warp) parity + B_TOK=2==B_TOK=1 0-ULP check!
    {
        const uint32_t K_odd = 384u;
        std::vector<uint32_t> W_odd(size_t(N / 32u) * (K_odd / 8u) * nwords);
        for (auto& w : W_odd) w = next_u32();
        std::vector<uint32_t> su_odd(K_odd / 32u);
        for (auto& u : su_odd) u = next_u32();
        std::vector<float> Xo_f32(2u * K_odd);
        std::vector<uint16_t> Xo_bf16(2u * K_odd);
        for (uint32_t i = 0u; i < 2u * K_odd; ++i) {
            Xo_bf16[i] = f32_to_bf16_rne(next_f32());
            Xo_f32[i] = bf16_to_f32(Xo_bf16[i]);
        }
        std::vector<double> ref_o0(N), ref_o1(N);
        ref_matvec_f64(W_odd.data(), h_sr.data(), su_odd.data(), h_li8, CB_ID, R, int(N), int(K_odd), Xo_f32.data(), ref_o0.data());
        ref_matvec_f64(W_odd.data(), h_sr.data(), su_odd.data(), h_li8, CB_ID, R, int(N), int(K_odd), Xo_f32.data() + K_odd, ref_o1.data());

        uint32_t *d_Wo = nullptr, *d_suo = nullptr;
        uint16_t *d_Xo = nullptr, *d_Yo1 = nullptr, *d_Yo2 = nullptr;
        __nv_bfloat16* d_Xro = nullptr;
        CK(cudaMalloc(&d_Wo, W_odd.size() * 4u));
        CK(cudaMemcpy(d_Wo, W_odd.data(), W_odd.size() * 4u, cudaMemcpyHostToDevice));
        const uint64_t ng_o = uint64_t(N / 32u) * uint64_t(K_odd / 64u);
        utq_transcode_v1_to_lm_kernel<R><<<uint32_t((ng_o + 3u) >> 2), 128>>>(d_Wo, ng_o);
        CK(cudaMalloc(&d_suo, su_odd.size() * 4u));
        CK(cudaMemcpy(d_suo, su_odd.data(), su_odd.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Xo, Xo_bf16.size() * 2u));
        CK(cudaMemcpy(d_Xo, Xo_bf16.data(), Xo_bf16.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Xro, 2u * K_odd * 2u));
        CK(cudaMalloc(&d_Yo1, orig_n * 2u));
        CK(cudaMalloc(&d_Yo2, 2u * orig_n * 2u));
        utq_prep_dense_bf16_kernel<<<(2u * (K_odd >> 7) + 3u) >> 2, 128>>>(d_Xo, d_suo, d_Xro, K_odd, K_odd, 2u);

        UtqFusedDenseDesc do_desc = desc;
        do_desc.words[0] = d_Wo;
        do_desc.K = K_odd;
        const uint32_t n_cta_x = (do_desc.total_n_rt + 1u) >> 1;
        for (int sk_o : {1, 3}) {
            utq_dense_decode_bf16_kernel<CB_ID, R, 1><<<dim3(n_cta_x, 1u, uint32_t(sk_o)), 256>>>(
                do_desc, d_Xro, d_Part, d_Yo1, d_li8, 1, sk_o);
            if (sk_o > 1) {
                utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255u) / 256u, 1u, 1u), 256>>>(
                    do_desc, d_Part, d_Yo1, 1, sk_o, LUT_UNIT_SCALE);
            }
            utq_dense_decode_bf16_kernel<CB_ID, R, 2><<<dim3(n_cta_x, 1u, uint32_t(sk_o)), 256>>>(
                do_desc, d_Xro, d_Part, d_Yo2, d_li8, 2, sk_o);
            if (sk_o > 1) {
                utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255u) / 256u, 2u, 1u), 256>>>(
                    do_desc, d_Part, d_Yo2, 2, sk_o, LUT_UNIT_SCALE);
            }
            std::vector<uint16_t> h_o1(orig_n), h_o2(2u * orig_n);
            CK(cudaMemcpy(h_o1.data(), d_Yo1, orig_n * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_o2.data(), d_Yo2, 2u * orig_n * 2u, cudaMemcpyDeviceToHost));
            if (memcmp(h_o1.data(), h_o2.data(), orig_n * 2u) != 0) {
                fprintf(stderr, "FAIL Part 1b %s K=384(odd) SK=%d B_TOK=2 row 0 != B_TOK=1 (0-ULP memcmp)\n", tag, sk_o);
                exit(3);
            }
            double e2 = 0.0, r2 = 0.0;
            for (uint32_t i = 0u; i < orig_n; ++i) {
                double d0 = double(bf16_to_f32(h_o2[i])) - ref_o0[i];
                double d1 = double(bf16_to_f32(h_o2[orig_n + i])) - ref_o1[i];
                e2 += d0 * d0 + d1 * d1;
                r2 += ref_o0[i] * ref_o0[i] + ref_o1[i] * ref_o1[i];
            }
            const double rel_o = sqrt(e2 / (r2 + 1e-18));
            if (rel_o > worst_rel) worst_rel = rel_o;
            if (rel_o >= 8e-3) {
                fprintf(stderr, "FAIL Part 1b %s K=384(odd) SK=%d rel=%.3e\n", tag, sk_o, rel_o);
                exit(3);
            }
        }
        CK(cudaFree(d_Wo)); CK(cudaFree(d_suo)); CK(cudaFree(d_Xo));
        CK(cudaFree(d_Xro)); CK(cudaFree(d_Yo1)); CK(cudaFree(d_Yo2));
    }

    CK(cudaFree(d_W)); CK(cudaFree(d_sr)); CK(cudaFree(d_su));
    CK(cudaFree(d_X_raw)); CK(cudaFree(d_Xrot)); CK(cudaFree(d_Part)); CK(cudaFree(d_Y));
    printf("  [PASS] %-18s | K=%u+384(odd) N=96(orig=77) | SK={1,2,3,5,7} x M={1..33} | B2==B1 | worst_rel=%.2e\n",
           tag, K, worst_rel);
}

template <uint32_t CB_ID, uint32_t R>
static void run_embed_lookup_verify(
    const char* tag,
    const int8_t* h_li8, const int8_t* d_li8,
    uint32_t& rng
) {
    const uint32_t pad_v = 96u, orig_v = 77u, pad_k = 256u, orig_k = 190u;
    const uint32_t nwords = 4u * R;
    const uint32_t shift  = codebook_shift(CB_ID);
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

    std::vector<uint32_t> W(size_t(pad_v / 32u) * (pad_k / 8u) * nwords);
    std::vector<float> h_sr(pad_v);
    std::vector<uint32_t> h_su(pad_k / 32u);
    for (auto& w : W) w = next_u32();
    for (uint32_t i = 0u; i < pad_v; ++i) h_sr[i] = (i < orig_v) ? (0.05f + 0.08f * fabsf(next_f32())) : 0.0f;
    for (auto& u : h_su) u = next_u32();

    // Mix valid IDs (local_r in {0, 1, 15, 31}, tiles 0..2) and OOB IDs (-1, -1000, orig_v, pad_v-1, pad_v, 1000000)
    const int64_t ids_list[] = {0, 1, 15, 31, 32, 47, 63, 64, 76, -1, -1000, int64_t(orig_v), int64_t(pad_v - 1u), int64_t(pad_v), 1000000};
    const uint32_t n_tok = static_cast<uint32_t>(sizeof(ids_list) / sizeof(ids_list[0]));
    std::vector<int64_t> h_ids64(ids_list, ids_list + n_tok);
    std::vector<int32_t> h_ids32(n_tok);
    for (uint32_t i = 0u; i < n_tok; ++i) h_ids32[i] = static_cast<int32_t>(h_ids64[i]);

    // Host reference: W_orig[uid, :] = (W_rot[uid, :] @ H128) * s_u
    auto ref_row = [&](uint32_t uid, std::vector<float>& out_k) {
        out_k.assign(orig_k, 0.0f);
        const uint32_t rt = uid >> 5, lr = uid & 31u, n_cb = pad_k >> 3;
        const float sc = h_sr[uid] * LUT_UNIT_SCALE;
        for (uint32_t blk = 0u; blk < (pad_k >> 7); ++blk) {
            float tmp[128];
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t* tw = W.data() + (size_t(rt) * n_cb + blk * 16u + c) * nwords;
                uint32_t st[8];
                lane_states_rt(tw, R, lr, st);
                for (uint32_t q = 0u; q < 8u; ++q) {
                    const uint32_t idx = (st[q] * MUL_CONST) >> shift;
                    tmp[c * 8u + q] = float(h_li8[idx]) * sc;
                }
            }
            fwht128_exact_f32(tmp);
            for (uint32_t q = 0u; q < 128u; ++q) {
                const uint32_t col = blk * 128u + q;
                if (col < orig_k) {
                    out_k[col] = tmp[q] * su_sign_f32(h_su.data(), col);
                }
            }
        }
    };

    uint32_t *d_W = nullptr, *d_su = nullptr;
    float* d_sr = nullptr;
    int64_t* d_ids64 = nullptr;
    int32_t* d_ids32 = nullptr;
    uint16_t *d_out64 = nullptr, *d_out32 = nullptr, *d_out_cg = nullptr;
    CK(cudaMalloc(&d_W, W.size() * 4u));
    CK(cudaMemcpy(d_W, W.data(), W.size() * 4u, cudaMemcpyHostToDevice));
    {
        const uint64_t n_grp_tot = uint64_t(pad_v / 32u) * uint64_t(pad_k / 64u);
        utq_transcode_v1_to_lm_kernel<R><<<uint32_t((n_grp_tot + 3u) >> 2), 128>>>(d_W, n_grp_tot);
        CK(cudaGetLastError());
    }
    CK(cudaMalloc(&d_sr, pad_v * 4u));
    CK(cudaMemcpy(d_sr, h_sr.data(), pad_v * 4u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_su, h_su.size() * 4u));
    CK(cudaMemcpy(d_su, h_su.data(), h_su.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ids64, n_tok * sizeof(int64_t)));
    CK(cudaMemcpy(d_ids64, h_ids64.data(), n_tok * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ids32, n_tok * sizeof(int32_t)));
    CK(cudaMemcpy(d_ids32, h_ids32.data(), n_tok * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out64, size_t(n_tok) * orig_k * 2u));
    CK(cudaMalloc(&d_out32, size_t(n_tok) * orig_k * 2u));
    CK(cudaMalloc(&d_out_cg, size_t(n_tok) * orig_k * 2u));

    const uint32_t total_warps = n_tok * (pad_k >> 7);
    const uint32_t n_blocks    = (total_warps + 3u) >> 2;
    utq_embed_lookup_bf16_kernel<CB_ID, R><<<n_blocks, 128>>>(
        d_W, d_sr, d_su, d_li8, d_ids64, d_out64, orig_v, pad_k, orig_k, n_tok, 1u);
    utq_embed_lookup_bf16_kernel<CB_ID, R><<<n_blocks, 128>>>(
        d_W, d_sr, d_su, d_li8, d_ids32, d_out32, orig_v, pad_k, orig_k, n_tok, 0u);
    CK(cudaDeviceSynchronize());

    // Capture & replay inside a CUDA Graph to verify 100% capture safety + 0-ULP determinism
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    utq_embed_lookup_bf16_kernel<CB_ID, R><<<n_blocks, 128, 0, st>>>(
        d_W, d_sr, d_su, d_li8, d_ids64, d_out_cg, orig_v, pad_k, orig_k, n_tok, 1u);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaStreamDestroy(st));

    std::vector<uint16_t> h_o64(size_t(n_tok) * orig_k), h_o32(size_t(n_tok) * orig_k), h_ocg(size_t(n_tok) * orig_k);
    CK(cudaMemcpy(h_o64.data(), d_out64, h_o64.size() * 2u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_o32.data(), d_out32, h_o32.size() * 2u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ocg.data(), d_out_cg, h_ocg.size() * 2u, cudaMemcpyDeviceToHost));

    const bool i32_eq = (memcmp(h_o64.data(), h_o32.data(), h_o64.size() * 2u) == 0);
    const bool cg_eq  = (memcmp(h_o64.data(), h_ocg.data(), h_o64.size() * 2u) == 0);
    double worst_rel = 0.0;
    uint32_t oob_bad = 0u;
    std::vector<float> ref_v;
    for (uint32_t t = 0u; t < n_tok; ++t) {
        const int64_t id = h_ids64[t];
        if (id < 0 || id >= int64_t(orig_v)) {
            for (uint32_t c = 0u; c < orig_k; ++c) {
                if (h_o64[size_t(t) * orig_k + c] != 0x7FC0u) ++oob_bad;
            }
        } else {
            ref_row(static_cast<uint32_t>(id), ref_v);
            double err2 = 0.0, ref2 = 0.0;
            for (uint32_t c = 0u; c < orig_k; ++c) {
                const double d = double(bf16_to_f32(h_o64[size_t(t) * orig_k + c])) - double(ref_v[c]);
                err2 += d * d;
                ref2 += double(ref_v[c]) * double(ref_v[c]);
            }
            const double rel = sqrt(err2 / (ref2 + 1e-18));
            if (rel > worst_rel) worst_rel = rel;
        }
    }

    CK(cudaFree(d_W)); CK(cudaFree(d_sr)); CK(cudaFree(d_su));
    CK(cudaFree(d_ids64)); CK(cudaFree(d_ids32));
    CK(cudaFree(d_out64)); CK(cudaFree(d_out32)); CK(cudaFree(d_out_cg));

    const bool ok = (i32_eq && cg_eq && oob_bad == 0u && worst_rel < 5e-3);
    printf("  [%s] %-18s | orig=(%u,%u) i32_eq=%d cg_eq=%d oob_qnan_bad=%u | worst_rel=%.2e\n",
           ok ? "PASS" : "FAIL", tag, orig_v, orig_k, int(i32_eq), int(cg_eq), oob_bad, worst_rel);
    if (!ok) exit(3);
}

template <uint32_t CB_ID, uint32_t R>
static void run_dense_bench(
    const char* tag,
    const uint16_t* d_lf16, const uint16_t* d_lbf16, const int8_t* d_li8,
    const __nv_bfloat16* d_Xrot, const int8_t* d_Qi8, const float* d_Sblk,
    const float* d_sr, const UtqExpertTile* d_tiles, float* d_Part, float* d_Y
) {
    (void)d_Qi8; (void)d_Sblk; (void)d_lbf16; (void)d_tiles;
    const int N = 5120, K = 5120, SK = 4;
    size_t wbytes = size_t(N / 32) * (K / 8) * (4u * R) * 4u;
    uint32_t* d_W = nullptr;
    uint16_t *d_Ybf = nullptr, *d_Wbf = nullptr;
    CK(cudaMalloc(&d_W, wbytes));
    CK(cudaMemset(d_W, 0x5A, wbytes));
    CK(cudaMalloc(&d_Ybf, size_t(16) * N * sizeof(uint16_t)));
    CK(cudaMalloc(&d_Wbf, size_t(N) * K * sizeof(uint16_t)));

    UtqFusedDenseDesc desc{};
    desc.words[0]   = d_W;
    desc.s_row[0]   = d_sr;
    desc.rt_end[0]  = uint32_t(N / 32);
    desc.col_off[0] = 0u;
    desc.orig_n[0]  = uint32_t(N);
    desc.num_projs  = 1u;
    desc.total_n_rt = uint32_t(N / 32);
    desc.K          = uint32_t(K);
    desc.out_stride = uint32_t(N);

    double us_old = bench_us(10, 40, [&]() {
        utq_decode_sk_kernel<CB_ID, R, 1><<<dim3(N / 32, 1, 8), UTQ_DECODE_THREADS>>>(
            d_W, d_sr, d_Xrot, nullptr, d_Part, d_lf16, N, K, 1, 1, 8);
        utq_splitk_reduce_kernel<<<dim3((N + 255) / 256, 1, 1), 256>>>(
            d_Part, d_sr, nullptr, d_Y, N, 1, 1, 8);
    });
    const uint32_t n_cta_b1 = (uint32_t(N / 32) + 1u) >> 1;
    double us_b1 = bench_us(10, 40, [&]() {
        utq_dense_decode_bf16_kernel<CB_ID, R, 1><<<dim3(n_cta_b1, 1, 8), 256>>>(
            desc, d_Xrot, d_Part, d_Ybf, d_li8, 1, 8);
        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255) / 256, 1, 1), 256>>>(desc, d_Part, d_Ybf, 1, 8, LUT_UNIT_SCALE);
    });
    double us_b4 = bench_us(10, 40, [&]() {
        utq_dense_tc_decode_bf16_kernel<CB_ID, R, 8><<<dim3(N / 32, 1, SK), 128>>>(
            desc, d_Xrot, d_Part, d_Ybf, d_lbf16, 4, SK);
        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255) / 256, 4, 1), 256>>>(desc, d_Part, d_Ybf, 4, SK, 1.0f);
    });
    double us_b8 = bench_us(10, 40, [&]() {
        utq_dense_tc_decode_bf16_kernel<CB_ID, R, 8><<<dim3(N / 32, 1, SK), 128>>>(
            desc, d_Xrot, d_Part, d_Ybf, d_lbf16, 8, SK);
        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255) / 256, 8, 1), 256>>>(desc, d_Part, d_Ybf, 8, SK, 1.0f);
    });
    double us_b16 = bench_us(10, 40, [&]() {
        utq_dense_tc_decode_bf16_kernel<CB_ID, R, 16><<<dim3(N / 32, 1, SK), 128>>>(
            desc, d_Xrot, d_Part, d_Ybf, d_lbf16, 16, SK);
        utq_dense_splitk_reduce_bf16_kernel<<<dim3((N + 255) / 256, 16, 1), 256>>>(desc, d_Part, d_Ybf, 16, SK, 1.0f);
    });
    double us_dq = bench_us(10, 40, [&]() {
        utq_dequant_dense_bf16_kernel<CB_ID, R><<<dim3(K / 128, N / 32), 128>>>(
            d_W, d_sr, d_li8, d_Wbf, 0u, uint32_t(N), uint32_t(K));
    });
    CK(cudaFree(d_W));
    CK(cudaFree(d_Ybf));
    CK(cudaFree(d_Wbf));
    double gbps_old = (double(wbytes) / 1e9) / (us_old * 1e-6);
    double gbps_b1  = (double(wbytes) / 1e9) / (us_b1 * 1e-6);
    double gbps_dq  = (double(wbytes + size_t(N) * K * 2u) / 1e9) / (us_dq * 1e-6);
    printf("  %-14s (%5.1f MB) | OldB1:%5.1fus(%4.0fGB/s) | NewB1:%5.1fus(%4.0fGB/s) | B4:%5.1fus | B8:%5.1fus | B16:%5.1fus | DQ:%5.1fus(%4.0fGB/s)\n",
           tag, wbytes / (1024.0 * 1024.0), us_old, gbps_old, us_b1, gbps_b1, us_b4, us_b8, us_b16, us_dq, gbps_dq);
}

static bool write_synthetic_moe_shard(
    const std::string& path, uint32_t layer_idx,
    uint32_t E, uint32_t H, uint32_t I, uint32_t rate_x2, uint32_t cb_id, uint32_t& rng
) {
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

    const uint32_t nwords = 4u * rate_x2;
    const uint32_t gu_rt = I / TILE_ROWS, gu_cb = H / TILE_COLS;
    const uint32_t dn_rt = H / TILE_ROWS, dn_cb = I / TILE_COLS;

    std::vector<uint32_t> g_tw(size_t(E) * gu_rt * gu_cb * nwords);
    std::vector<uint32_t> u_tw(size_t(E) * gu_rt * gu_cb * nwords);
    std::vector<uint32_t> d_tw(size_t(E) * dn_rt * dn_cb * nwords);
    std::vector<float>    g_sr(size_t(E) * I), u_sr(size_t(E) * I), d_sr(size_t(E) * H);
    std::vector<uint32_t> gu_su(H / 32u), dn_su(I / 32u);

    for (auto& w : g_tw) w = next_u32();
    for (auto& w : u_tw) w = next_u32();
    for (auto& w : d_tw) w = next_u32();
    for (auto& v : g_sr) v = 0.02f + 0.03f * fabsf(next_f32());
    for (auto& v : u_sr) v = 0.02f + 0.03f * fabsf(next_f32());
    for (auto& v : d_sr) v = 0.02f + 0.03f * fabsf(next_f32());
    for (auto& w : gu_su) w = next_u32();
    for (auto& w : dn_su) w = next_u32();

    struct Entry {
        std::string name;
        const char* dtype;
        std::string shape;
        const void* data;
        size_t bytes;
        size_t off;
    };
    const std::string pfx = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
    std::vector<Entry> entries = {
        {pfx + "gate_proj.trellis",   "U32", "[" + std::to_string(E) + "," + std::to_string(gu_rt) + "," + std::to_string(gu_cb) + "," + std::to_string(nwords) + "]", g_tw.data(),  g_tw.size() * 4u, 0u},
        {pfx + "gate_proj.scales",    "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]",                                                                    g_sr.data(),  g_sr.size() * 4u, 0u},
        {pfx + "gate_proj.signs",     "U32", "[" + std::to_string(H / 32u) + "]",                                                                                        gu_su.data(), gu_su.size() * 4u, 0u},
        {pfx + "up_proj.trellis",     "U32", "[" + std::to_string(E) + "," + std::to_string(gu_rt) + "," + std::to_string(gu_cb) + "," + std::to_string(nwords) + "]",   u_tw.data(),  u_tw.size() * 4u, 0u},
        {pfx + "up_proj.scales",      "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]",                                                                    u_sr.data(),  u_sr.size() * 4u, 0u},
        {pfx + "up_proj.signs",       "U32", "[" + std::to_string(H / 32u) + "]",                                                                                        gu_su.data(), gu_su.size() * 4u, 0u},
        {pfx + "down_proj.trellis",   "U32", "[" + std::to_string(E) + "," + std::to_string(dn_rt) + "," + std::to_string(dn_cb) + "," + std::to_string(nwords) + "]",   d_tw.data(),  d_tw.size() * 4u, 0u},
        {pfx + "down_proj.scales",    "F32", "[" + std::to_string(E) + "," + std::to_string(H) + "]",                                                                    d_sr.data(),  d_sr.size() * 4u, 0u},
        {pfx + "down_proj.signs",     "U32", "[" + std::to_string(I / 32u) + "]",                                                                                        dn_su.data(), dn_su.size() * 4u, 0u},
    };
    size_t cur = 0u;
    for (auto& e : entries) {
        e.off = cur;
        cur += e.bytes;
    }

    char mhex[32];
    snprintf(mhex, sizeof(mhex), "0x%08X", MUL_CONST);
    std::string hdr = "{\"__metadata__\":{\"mul_const\":\"" + std::string(mhex) +
                      "\",\"bit_order\":\"lsb_ring\",\"bpw_x2\":\"" + std::to_string(rate_x2) +
                      "\",\"codebook_id\":\"" + std::to_string(cb_id) + "\"}";
    for (const auto& e : entries) {
        hdr += ",\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":" + e.shape +
               ",\"data_offsets\":[" + std::to_string(e.off) + "," + std::to_string(e.off + e.bytes) + "]}";
    }
    hdr += "}";
    const size_t min_tot = 8u + hdr.size();
    const size_t aligned_tot = ((min_tot + ALIGN_BYTES - 1u) / ALIGN_BYTES) * ALIGN_BYTES;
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

static int verify_dense_multitoken_decode(const int8_t* h_li8, uint32_t& rng) {
    const uint32_t N = 256u, K = 512u, rate_x2 = 8u, cb_id = 2u;
    const uint32_t n_rt = N / TILE_ROWS, n_cb = K / TILE_COLS, nwords = 4u * rate_x2;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

    std::vector<uint32_t> tw(size_t(n_rt) * n_cb * nwords);
    std::vector<float> sr(N);
    std::vector<uint32_t> su(K / 32u);
    for (auto& w : tw) w = next_u32();
    for (auto& v : sr) v = 0.04f + 0.06f * fabsf(next_f32());
    for (auto& w : su) w = next_u32();

    const std::string pfx = "model.layers.0.self_attn.q_proj";
    const size_t tw_bytes = tw.size() * 4u, sr_bytes = sr.size() * 4u, su_bytes = su.size() * 4u;
    char mhex[32];
    snprintf(mhex, sizeof(mhex), "0x%08X", MUL_CONST);
    std::string hdr = "{\"__metadata__\":{\"mul_const\":\"" + std::string(mhex) +
                      "\",\"bit_order\":\"lsb_ring\",\"bpw_x2\":\"" + std::to_string(rate_x2) +
                      "\",\"codebook_id\":\"" + std::to_string(cb_id) + "\"}" +
                      ",\"" + pfx + ".trellis\":{\"dtype\":\"U32\",\"shape\":[" +
                      std::to_string(n_rt) + "," + std::to_string(n_cb) + "," + std::to_string(nwords) +
                      "],\"data_offsets\":[0," + std::to_string(tw_bytes) + "]}" +
                      ",\"" + pfx + ".scales\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(N) +
                      "],\"data_offsets\":[" + std::to_string(tw_bytes) + "," + std::to_string(tw_bytes + sr_bytes) + "]}" +
                      ",\"" + pfx + ".signs\":{\"dtype\":\"U32\",\"shape\":[" + std::to_string(K / 32u) +
                      "],\"data_offsets\":[" + std::to_string(tw_bytes + sr_bytes) + "," +
                      std::to_string(tw_bytes + sr_bytes + su_bytes) + "]}}";
    const size_t min_tot = 8u + hdr.size();
    const size_t aligned_tot = ((min_tot + ALIGN_BYTES - 1u) / ALIGN_BYTES) * ALIGN_BYTES;
    hdr.append(aligned_tot - min_tot, ' ');

    const std::string dpath = "/tmp/utq_verify_dense_mt_" + std::to_string(static_cast<unsigned long>(getpid())) + ".safetensors";
    {
        std::ofstream ofs(dpath, std::ios::binary | std::ios::trunc);
        if (!ofs) return 9;
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(tw.data()), static_cast<std::streamsize>(tw_bytes));
        ofs.write(reinterpret_cast<const char*>(sr.data()), static_cast<std::streamsize>(sr_bytes));
        ofs.write(reinterpret_cast<const char*>(su.data()), static_cast<std::streamsize>(su_bytes));
        if (!ofs.good()) return 9;
    }

    const uint32_t M_max = 8u;
    std::vector<float> h_X(size_t(M_max) * K);
    for (auto& v : h_X) v = next_f32();
    std::vector<std::vector<double>> refs(M_max, std::vector<double>(N));
    for (uint32_t m = 0u; m < M_max; ++m) {
        ref_matvec_f64(tw.data(), sr.data(), su.data(), h_li8, cb_id, rate_x2, int(N), int(K),
                       h_X.data() + size_t(m) * K, refs[m].data());
    }

    const char* prev_sk_env = getenv("UTQ_CUDA_DECODE_SPLIT_K");
    const bool had_prev_sk = (prev_sk_env != nullptr);
    const std::string saved_sk_env = had_prev_sk ? std::string(prev_sk_env) : std::string();
    auto restore_env = [&]() {
        if (had_prev_sk) setenv("UTQ_CUDA_DECODE_SPLIT_K", saved_sk_env.c_str(), 1);
        else unsetenv("UTQ_CUDA_DECODE_SPLIT_K");
    };

    char ebuf[256] = {};
    unsetenv("UTQ_CUDA_DECODE_SPLIT_K");
    UtqCudaCtx* ctx_def = utq_cuda_init(0, ebuf, sizeof(ebuf));
    if (!ctx_def) { unlink(dpath.c_str()); restore_env(); fprintf(stderr, "utq_cuda_init(def) failed: %s\n", ebuf); return 9; }
    int h_def = utq_cuda_load_dense_proj(ctx_def, dpath.c_str(), pfx.c_str(), rate_x2, cb_id, ebuf, sizeof(ebuf));
    if (h_def < 0) { utq_cuda_destroy(ctx_def); unlink(dpath.c_str()); restore_env(); fprintf(stderr, "load_dense(def) failed: %s\n", ebuf); return 9; }

    std::vector<float> y_def_m1(N), y_def_m4(4u * N), y_def_m8(8u * N);
    if (utq_cuda_dense_forward_f32(ctx_def, h_def, h_X.data(), 1u, UTQ_EXEC_DECODE, y_def_m1.data(), nullptr) != 0 ||
        utq_cuda_dense_forward_f32(ctx_def, h_def, h_X.data(), 4u, UTQ_EXEC_DECODE, y_def_m4.data(), nullptr) != 0 ||
        utq_cuda_dense_forward_f32(ctx_def, h_def, h_X.data(), 8u, UTQ_EXEC_DECODE, y_def_m8.data(), nullptr) != 0) {
        utq_cuda_destroy(ctx_def); unlink(dpath.c_str()); restore_env();
        fprintf(stderr, "FAIL: dense decode forward (default) failed\n");
        return 9;
    }
    utq_cuda_destroy(ctx_def);

    setenv("UTQ_CUDA_DECODE_SPLIT_K", "8", 1);
    UtqCudaCtx* ctx_sk8 = utq_cuda_init(0, ebuf, sizeof(ebuf));
    if (!ctx_sk8) { unlink(dpath.c_str()); restore_env(); fprintf(stderr, "utq_cuda_init(sk8) failed: %s\n", ebuf); return 9; }
    int h_sk8 = utq_cuda_load_dense_proj(ctx_sk8, dpath.c_str(), pfx.c_str(), rate_x2, cb_id, ebuf, sizeof(ebuf));
    unlink(dpath.c_str());
    restore_env();
    if (h_sk8 < 0) { utq_cuda_destroy(ctx_sk8); fprintf(stderr, "load_dense(sk8) failed: %s\n", ebuf); return 9; }

    std::vector<float> y_sk8_m4(4u * N), y_sk8_m8(8u * N), y_sk8_row(N);
    if (utq_cuda_dense_forward_f32(ctx_sk8, h_sk8, h_X.data(), 4u, UTQ_EXEC_DECODE, y_sk8_m4.data(), nullptr) != 0 ||
        utq_cuda_dense_forward_f32(ctx_sk8, h_sk8, h_X.data(), 8u, UTQ_EXEC_DECODE, y_sk8_m8.data(), nullptr) != 0) {
        utq_cuda_destroy(ctx_sk8);
        fprintf(stderr, "FAIL: dense decode forward (SK=8) failed\n");
        return 9;
    }

    auto rel_err = [&](const float* y, uint32_t m_cnt) -> double {
        double e2 = 0.0, r2 = 0.0;
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            for (uint32_t i = 0u; i < N; ++i) {
                const double d = double(y[size_t(m) * N + i]) - refs[m][i];
                e2 += d * d;
                r2 += refs[m][i] * refs[m][i];
            }
        }
        return sqrt(e2 / (r2 + 1e-18));
    };

    const double r_def_m1 = rel_err(y_def_m1.data(), 1u);
    const double r_def_m4 = rel_err(y_def_m4.data(), 4u);
    const double r_def_m8 = rel_err(y_def_m8.data(), 8u);
    bool m1_exact_sk8 = false;
    bool btok_0ulp_ok = true;
    for (uint32_t m = 0u; m < M_max; ++m) {
        if (utq_cuda_dense_forward_f32(ctx_sk8, h_sk8, h_X.data() + size_t(m) * K, 1u, UTQ_EXEC_DECODE, y_sk8_row.data(), nullptr) != 0) {
            utq_cuda_destroy(ctx_sk8);
            return 9;
        }
        if (m == 0u) {
            m1_exact_sk8 = (memcmp(y_def_m1.data(), y_sk8_row.data(), size_t(N) * sizeof(float)) == 0);
        }
        if (memcmp(y_sk8_m8.data() + size_t(m) * N, y_sk8_row.data(), size_t(N) * sizeof(float)) != 0) {
            btok_0ulp_ok = false;
        }
        if (m < 4u && memcmp(y_sk8_m4.data() + size_t(m) * N, y_sk8_row.data(), size_t(N) * sizeof(float)) != 0) {
            btok_0ulp_ok = false;
        }
    }
    utq_cuda_destroy(ctx_sk8);

    const bool ok = (r_def_m1 < 5e-3 && r_def_m4 < 5e-3 && r_def_m8 < 5e-3 && m1_exact_sk8 && btok_0ulp_ok);
    printf("  [%s] Dense Decode M=1/4/8 (def rel=%.2e/%.2e/%.2e) | M=1==SK8(0-ULP)=%d | M=4/8@SK8==M=1(0-ULP)=%d\n",
           ok ? "PASS" : "FAIL", r_def_m1, r_def_m4, r_def_m8, int(m1_exact_sk8), int(btok_0ulp_ok));
    return ok ? 0 : 9;
}

static int verify_fused_prep_0ulp_parity(
    const int8_t* const d_li8[3], const uint16_t* const d_lbf16[3], uint32_t& rng
) {
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

    // 1. Dense B_TOK=1 (M=1) & B_MMA=8 (M=4) FUSE_PREP=true vs FUSE_PREP=false + full-call aliasing rejection
    bool dense_m1_eq = false, dense_m4_eq = false;
    bool alias_m1_rej = false, alias_m4_rej = false, alias_xchunk_rej = false, alias_mproj_rej = false;
    {
        const uint32_t N = 256u, K = 512u, orig_n = 240u, orig_k = 500u;
        const uint32_t rate_x2 = 8u, cb_id = 2u;
        const uint32_t n_rt = N / TILE_ROWS, n_cb = K / TILE_COLS, nwords = 4u * rate_x2;
        std::vector<uint32_t> tw(size_t(n_rt) * n_cb * nwords);
        std::vector<float> sr(N);
        std::vector<uint32_t> su(K / 32u);
        for (auto& w : tw) w = next_u32();
        for (auto& v : sr) v = 0.04f + 0.06f * fabsf(next_f32());
        for (auto& w : su) w = next_u32();
        std::vector<uint32_t> su2 = su;
        su2[0] ^= 0x1u;

        const std::string pfx = "model.layers.0.mlp.shared_expert.down_proj";
        const size_t tw_b = tw.size() * 4u, sr_b = sr.size() * 4u, su_b = su.size() * 4u;
        char mhex[32];
        snprintf(mhex, sizeof(mhex), "0x%08X", MUL_CONST);
        std::string hdr = "{\"__metadata__\":{\"mul_const\":\"" + std::string(mhex) +
                          "\",\"bit_order\":\"lsb_ring\",\"bpw_x2\":\"" + std::to_string(rate_x2) +
                          "\",\"codebook_id\":\"" + std::to_string(cb_id) + "\"}" +
                          ",\"" + pfx + ".trellis\":{\"dtype\":\"U32\",\"shape\":[" +
                          std::to_string(n_rt) + "," + std::to_string(n_cb) + "," +
                          std::to_string(nwords) + "],\"data_offsets\":[0," + std::to_string(tw_b) + "]}" +
                          ",\"" + pfx + ".scales\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(N) +
                          "],\"data_offsets\":[" + std::to_string(tw_b) + "," +
                          std::to_string(tw_b + sr_b) + "]}" +
                          ",\"" + pfx + ".signs\":{\"dtype\":\"U32\",\"shape\":[" + std::to_string(K / 32u) +
                          "],\"data_offsets\":[" + std::to_string(tw_b + sr_b) + "," +
                          std::to_string(tw_b + sr_b + su_b) + "]}}";
        const size_t min_tot = 8u + hdr.size();
        const size_t aln_tot = ((min_tot + ALIGN_BYTES - 1u) / ALIGN_BYTES) * ALIGN_BYTES;
        hdr.append(aln_tot - min_tot, ' ');

        auto write_shard = [&](const std::string& path, const std::vector<uint32_t>& signs) -> bool {
            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            if (!ofs) return false;
            const uint64_t hlen = static_cast<uint64_t>(hdr.size());
            ofs.write(reinterpret_cast<const char*>(&hlen), 8);
            ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            ofs.write(reinterpret_cast<const char*>(tw.data()), static_cast<std::streamsize>(tw_b));
            ofs.write(reinterpret_cast<const char*>(sr.data()), static_cast<std::streamsize>(sr_b));
            ofs.write(reinterpret_cast<const char*>(signs.data()), static_cast<std::streamsize>(su_b));
            return ofs.good();
        };

        const std::string dpath =
            "/tmp/utq_verify_fuse_" + std::to_string(static_cast<unsigned long>(getpid())) + ".safetensors";
        const std::string dpath2 =
            "/tmp/utq_verify_fuse2_" + std::to_string(static_cast<unsigned long>(getpid())) + ".safetensors";
        if (!write_shard(dpath, su) || !write_shard(dpath2, su2)) {
            unlink(dpath.c_str()); unlink(dpath2.c_str());
            return 10;
        }

        char ebuf[256] = {};
        UtqCudaCtx* ctx = utq_cuda_init(0, ebuf, sizeof(ebuf));
        if (!ctx) { unlink(dpath.c_str()); unlink(dpath2.c_str()); return 10; }
        int h = utq_cuda_load_dense_proj(ctx, dpath.c_str(), pfx.c_str(), rate_x2, cb_id, ebuf, sizeof(ebuf));
        int h2 = utq_cuda_load_dense_proj(ctx, dpath2.c_str(), pfx.c_str(), rate_x2, cb_id, ebuf, sizeof(ebuf));
        unlink(dpath.c_str()); unlink(dpath2.c_str());
        if (h < 0 || h2 < 0) { utq_cuda_destroy(ctx); return 10; }

        const uint32_t M4 = 4u, M36 = 36u;
        std::vector<uint16_t> h_x(size_t(M4) * orig_k);
        for (auto& v : h_x) v = f32_to_bf16_rne(next_f32());

        // Compare direct kernel calls (FUSE_PREP=false) vs runtime C-ABI (FUSE_PREP=true) and alias checks.
        uint32_t* d_tw = nullptr;
        float* d_sr = nullptr;
        uint32_t* d_su = nullptr;
        uint16_t *d_x = nullptr, *d_y_fused = nullptr, *d_y_ref = nullptr, *d_alias = nullptr;
        __nv_bfloat16* d_xrot = nullptr;
        const size_t alias_elems = size_t(32u) * orig_k + size_t(M36) * orig_n;
        CK(cudaMalloc(&d_tw, tw_b));
        CK(cudaMalloc(&d_sr, sr_b));
        CK(cudaMalloc(&d_su, su_b));
        CK(cudaMalloc(&d_x, size_t(M4) * orig_k * sizeof(uint16_t)));
        CK(cudaMalloc(&d_y_fused, size_t(M4) * orig_n * sizeof(uint16_t)));
        CK(cudaMalloc(&d_y_ref, size_t(M4) * orig_n * sizeof(uint16_t)));
        CK(cudaMalloc(&d_alias, alias_elems * sizeof(uint16_t)));
        CK(cudaMalloc(&d_xrot, size_t(M4) * K * sizeof(__nv_bfloat16)));
        CK(cudaMemcpy(d_tw, tw.data(), tw_b, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sr, sr.data(), sr_b, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_su, su.data(), su_b, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, h_x.data(), size_t(M4) * orig_k * sizeof(uint16_t), cudaMemcpyHostToDevice));
        const uint64_t n_grp_tot = uint64_t(n_rt) * uint64_t(K >> 6);
        utq_transcode_v1_to_lm_kernel<8><<<static_cast<uint32_t>(n_grp_tot), 32>>>(d_tw, n_grp_tot);

        UtqFusedDenseDesc desc{};
        desc.num_projs  = 1u;
        desc.total_n_rt = n_rt;
        desc.K          = K;
        desc.out_stride = orig_n;
        desc.words[0]   = d_tw;
        desc.s_row[0]   = d_sr;
        desc.rt_end[0]  = n_rt;
        desc.col_off[0] = 0u;
        desc.orig_n[0]  = orig_n;

        const uint32_t col_off = 0u;
        std::vector<uint16_t> h_fused(size_t(M4) * orig_n), h_ref(size_t(M4) * orig_n);

        // M=1 dense
        utq_prep_dense_bf16_kernel<<<((K >> 7) + 3u) >> 2, 128>>>(d_x, d_su, d_xrot, orig_k, K, 1u);
        utq_dense_decode_bf16_kernel<2, 8, 1, false><<<dim3((n_rt + 1u) >> 1, 1u, 1u), 256>>>(
            desc, d_xrot, nullptr, d_y_ref, d_li8[2], 1, 1);
        if (utq_cuda_dense_multi_decode_dev_bf16(
                ctx, nullptr, &h, &col_off, &orig_n, 1u, d_x, orig_k, 1u, orig_n, d_y_fused) != 0) {
            return 10;
        }
        alias_m1_rej = (utq_cuda_dense_multi_decode_dev_bf16(
            ctx, nullptr, &h, &col_off, &orig_n, 1u, d_alias, orig_k, 1u, orig_n, d_alias) == -1);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_ref.data(), d_y_ref, orig_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_fused.data(), d_y_fused, orig_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        dense_m1_eq = (memcmp(h_ref.data(), h_fused.data(), orig_n * sizeof(uint16_t)) == 0);

        // M=4 dense TC
        utq_prep_dense_bf16_kernel<<<(M4 * (K >> 7) + 3u) >> 2, 128>>>(d_x, d_su, d_xrot, orig_k, K, M4);
        utq_dense_tc_decode_bf16_kernel<2, 8, 8, false><<<dim3(n_rt, 1u, 1u), 128>>>(
            desc, d_xrot, nullptr, d_y_ref, d_lbf16[2], int(M4), 1);
        if (utq_cuda_dense_multi_decode_dev_bf16(
                ctx, nullptr, &h, &col_off, &orig_n, 1u, d_x, orig_k, M4, orig_n, d_y_fused) != 0) {
            return 10;
        }
        alias_m4_rej = (utq_cuda_dense_multi_decode_dev_bf16(
            ctx, nullptr, &h, &col_off, &orig_n, 1u, d_alias, orig_k, M4, orig_n, d_alias) == -1);
        // Cross-chunk overlap: chunk 0 y [32*orig_k..) overwrites chunk 1 x [32*orig_k..36*orig_k).
        alias_xchunk_rej = (utq_cuda_dense_multi_decode_dev_bf16(
            ctx, nullptr, &h, &col_off, &orig_n, 1u,
            d_alias, orig_k, M36, orig_n, d_alias + size_t(32u) * orig_k) == -1);
        // Multi-projection overlap (different d_su groups within one chunk).
        const int mp_h[2] = {h, h2};
        const uint32_t mp_off[2] = {0u, orig_n};
        const uint32_t mp_n[2] = {orig_n, orig_n};
        alias_mproj_rej = (utq_cuda_dense_multi_decode_dev_bf16(
            ctx, nullptr, mp_h, mp_off, mp_n, 2u,
            d_alias, orig_k, M4, 2u * orig_n, d_alias + orig_k) == -1);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_ref.data(), d_y_ref, size_t(M4) * orig_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_fused.data(), d_y_fused, size_t(M4) * orig_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        dense_m4_eq = (memcmp(h_ref.data(), h_fused.data(), size_t(M4) * orig_n * sizeof(uint16_t)) == 0);

        CK(cudaFree(d_tw)); CK(cudaFree(d_sr)); CK(cudaFree(d_su));
        CK(cudaFree(d_x)); CK(cudaFree(d_y_fused)); CK(cudaFree(d_y_ref));
        CK(cudaFree(d_alias)); CK(cudaFree(d_xrot));
        utq_cuda_destroy(ctx);
    }

    // 2. MoE M=1 GU+SwiGLU (SK=1 & SK=2) and Down (SK=1) FUSE_PREP=true vs FUSE_PREP=false 0-ULP parity
    bool moe_gu_sk1_eq = false, moe_gu_sk2_eq = false, moe_dn_sk1_eq = false;
    {
        const uint32_t E = 4u, H = 2048u, I = 512u, topk = 4u, rate_x2 = 5u;
        const uint32_t nwords = 4u * rate_x2;
        const size_t gu_tw_n = size_t(E) * (I / 32u) * (H / 8u) * nwords;
        const size_t dn_tw_n = size_t(E) * (H / 32u) * (I / 8u) * nwords;
        std::vector<uint32_t> h_wg(gu_tw_n), h_wu(gu_tw_n), h_wd(dn_tw_n);
        std::vector<float> h_srg(size_t(E) * I), h_sru(size_t(E) * I), h_srd(size_t(E) * H);
        std::vector<uint32_t> h_su_h(H / 32u), h_su_i(I / 32u), h_eids(topk);
        std::vector<uint16_t> h_x(H);
        for (auto& w : h_wg) w = next_u32();
        for (auto& w : h_wu) w = next_u32();
        for (auto& w : h_wd) w = next_u32();
        for (auto& v : h_srg) v = 0.03f + 0.05f * fabsf(next_f32());
        for (auto& v : h_sru) v = 0.03f + 0.05f * fabsf(next_f32());
        for (auto& v : h_srd) v = 0.03f + 0.05f * fabsf(next_f32());
        for (auto& w : h_su_h) w = next_u32();
        for (auto& w : h_su_i) w = next_u32();
        for (uint32_t k = 0u; k < topk; ++k) h_eids[k] = k % E;
        for (auto& v : h_x) v = f32_to_bf16_rne(next_f32());

        uint32_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        uint32_t *d_su_h = nullptr, *d_su_i = nullptr, *d_eids = nullptr;
        float *d_srg = nullptr, *d_sru = nullptr, *d_srd = nullptr;
        float *d_part = nullptr, *d_act_ref = nullptr, *d_act_fus = nullptr;
        float *d_out_ref = nullptr, *d_out_fus = nullptr;
        uint16_t* d_x = nullptr;
        __nv_bfloat16 *d_xrot = nullptr, *d_drot = nullptr;

        CK(cudaMalloc(&d_wg, gu_tw_n * 4u));
        CK(cudaMalloc(&d_wu, gu_tw_n * 4u));
        CK(cudaMalloc(&d_wd, dn_tw_n * 4u));
        CK(cudaMalloc(&d_srg, h_srg.size() * 4u));
        CK(cudaMalloc(&d_sru, h_sru.size() * 4u));
        CK(cudaMalloc(&d_srd, h_srd.size() * 4u));
        CK(cudaMalloc(&d_su_h, h_su_h.size() * 4u));
        CK(cudaMalloc(&d_su_i, h_su_i.size() * 4u));
        CK(cudaMalloc(&d_eids, topk * 4u));
        CK(cudaMalloc(&d_x, H * sizeof(uint16_t)));
        CK(cudaMalloc(&d_xrot, H * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_drot, size_t(topk) * I * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_part, 2u * 2u * size_t(topk) * H * sizeof(float)));
        CK(cudaMalloc(&d_act_ref, size_t(topk) * I * sizeof(float)));
        CK(cudaMalloc(&d_act_fus, size_t(topk) * I * sizeof(float)));
        CK(cudaMalloc(&d_out_ref, size_t(topk) * H * sizeof(float)));
        CK(cudaMalloc(&d_out_fus, size_t(topk) * H * sizeof(float)));

        CK(cudaMemcpy(d_wg, h_wg.data(), gu_tw_n * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wu, h_wu.data(), gu_tw_n * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wd, h_wd.data(), dn_tw_n * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_srg, h_srg.data(), h_srg.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sru, h_sru.data(), h_sru.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_srd, h_srd.data(), h_srd.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_su_h, h_su_h.data(), h_su_h.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_su_i, h_su_i.data(), h_su_i.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_eids, h_eids.data(), topk * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, h_x.data(), H * sizeof(uint16_t), cudaMemcpyHostToDevice));

        const uint64_t gu_grps = uint64_t(E) * (I / 32u) * (H >> 6);
        const uint64_t dn_grps = uint64_t(E) * (H / 32u) * (I >> 6);
        utq_transcode_v1_to_lm_kernel<5><<<static_cast<uint32_t>(gu_grps), 32>>>(d_wg, gu_grps);
        utq_transcode_v1_to_lm_kernel<5><<<static_cast<uint32_t>(gu_grps), 32>>>(d_wu, gu_grps);
        utq_transcode_v1_to_lm_kernel<5><<<static_cast<uint32_t>(dn_grps), 32>>>(d_wd, dn_grps);

        utq_prep_bf16_from_bf16_su_kernel<<<dim3(H >> 7, 1u), 128>>>(d_x, d_su_h, nullptr, d_xrot, int(H), 1, 1);

        std::vector<float> a_ref(size_t(topk) * I), a_fus(size_t(topk) * I);
        // SK=1 GU+SwiGLU
        utq_moe_decode_gu_swiglu_kernel<0, 5, false><<<dim3(I >> 5, topk, 1u), 256>>>(
            d_wg, d_srg, d_wu, d_sru, d_xrot, d_eids, d_part, d_act_ref, d_li8[0],
            int(I), int(H), int(E), int(topk), int(topk), 1, 0u, 0.0f, 0.0f);
        utq_moe_decode_gu_swiglu_kernel<0, 5, true><<<dim3(I >> 5, topk, 1u), 256>>>(
            d_wg, d_srg, d_wu, d_sru, d_xrot, d_eids, d_part, d_act_fus, d_li8[0],
            int(I), int(H), int(E), int(topk), int(topk), 1, 0u, 0.0f, 0.0f, d_x, d_su_h);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(a_ref.data(), d_act_ref, a_ref.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(a_fus.data(), d_act_fus, a_fus.size() * 4u, cudaMemcpyDeviceToHost));
        moe_gu_sk1_eq = (memcmp(a_ref.data(), a_fus.data(), a_ref.size() * 4u) == 0);

        // SK=2 GU+SwiGLU
        utq_moe_decode_gu_swiglu_kernel<0, 5, false><<<dim3(I >> 5, topk, 2u), 256>>>(
            d_wg, d_srg, d_wu, d_sru, d_xrot, d_eids, d_part, d_act_ref, d_li8[0],
            int(I), int(H), int(E), int(topk), int(topk), 2, 0u, 0.0f, 0.0f);
        utq_moe_splitk_swiglu_reduce_kernel<<<dim3((I + 255u) / 256u, topk, 1u), 256>>>(
            d_part, d_srg, d_sru, d_eids, d_act_ref, int(I), int(E), int(topk), 2, 0u, 0.0f, 0.0f);
        utq_moe_decode_gu_swiglu_kernel<0, 5, true><<<dim3(I >> 5, topk, 2u), 256>>>(
            d_wg, d_srg, d_wu, d_sru, d_xrot, d_eids, d_part, d_act_fus, d_li8[0],
            int(I), int(H), int(E), int(topk), int(topk), 2, 0u, 0.0f, 0.0f, d_x, d_su_h);
        utq_moe_splitk_swiglu_reduce_kernel<<<dim3((I + 255u) / 256u, topk, 1u), 256>>>(
            d_part, d_srg, d_sru, d_eids, d_act_fus, int(I), int(E), int(topk), 2, 0u, 0.0f, 0.0f);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(a_ref.data(), d_act_ref, a_ref.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(a_fus.data(), d_act_fus, a_fus.size() * 4u, cudaMemcpyDeviceToHost));
        moe_gu_sk2_eq = (memcmp(a_ref.data(), a_fus.data(), a_ref.size() * 4u) == 0);

        // Down SK=1
        utq_prep_bf16_su_kernel<<<dim3(I >> 7, (topk + 3u) / 4u), 128>>>(
            reinterpret_cast<const float4*>(d_act_ref), d_su_i, d_eids, d_drot, int(I), int(topk), 1, E);
        const uint32_t dn_cta_x = ((H >> 5) + 1u) >> 1;
        utq_moe_decode_down_kernel<0, 5, false><<<dim3(dn_cta_x, topk, 1u), 128>>>(
            d_wd, d_srd, d_drot, d_eids, d_part, d_out_ref, d_li8[0], int(H), int(I), int(E), int(topk), 1);
        utq_moe_decode_down_kernel<0, 5, true><<<dim3(dn_cta_x, topk, 1u), 128>>>(
            d_wd, d_srd, d_drot, d_eids, d_part, d_out_fus, d_li8[0], int(H), int(I), int(E), int(topk), 1,
            d_act_ref, d_su_i);
        CK(cudaDeviceSynchronize());
        std::vector<float> o_ref(size_t(topk) * H), o_fus(size_t(topk) * H);
        CK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o_fus.data(), d_out_fus, o_fus.size() * 4u, cudaMemcpyDeviceToHost));
        moe_dn_sk1_eq = (memcmp(o_ref.data(), o_fus.data(), o_ref.size() * 4u) == 0);

        CK(cudaFree(d_wg)); CK(cudaFree(d_wu)); CK(cudaFree(d_wd));
        CK(cudaFree(d_srg)); CK(cudaFree(d_sru)); CK(cudaFree(d_srd));
        CK(cudaFree(d_su_h)); CK(cudaFree(d_su_i)); CK(cudaFree(d_eids));
        CK(cudaFree(d_x)); CK(cudaFree(d_xrot)); CK(cudaFree(d_drot));
        CK(cudaFree(d_part)); CK(cudaFree(d_act_ref)); CK(cudaFree(d_act_fus));
        CK(cudaFree(d_out_ref)); CK(cudaFree(d_out_fus));
    }

    const bool ok = dense_m1_eq && dense_m4_eq &&
                    alias_m1_rej && alias_m4_rej && alias_xchunk_rej && alias_mproj_rej &&
                    moe_gu_sk1_eq && moe_gu_sk2_eq && moe_dn_sk1_eq;
    printf(
        "  [%s] FUSE_PREP 0-ULP Parity: dense(M1=%d M4=%d aliasRej=%d/%d/%d/%d) | "
        "moe(GU_SK1=%d GU_SK2=%d DN_SK1=%d)\n",
        ok ? "PASS" : "FAIL", int(dense_m1_eq), int(dense_m4_eq),
        int(alias_m1_rej), int(alias_m4_rej), int(alias_xchunk_rej), int(alias_mproj_rej),
        int(moe_gu_sk1_eq), int(moe_gu_sk2_eq), int(moe_dn_sk1_eq));
    return ok ? 0 : 10;
}

static int verify_large_m_and_graph(
    UtqCudaCtx* rctx, uint32_t layer_idx, uint32_t E, uint32_t H, uint32_t topk,
    uint32_t act_mode, float limit, float lin_beta, const char* label
) {
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // 1. Capture a real CUDA Graph for M=1 decode BEFORE any large-M prefill!
    std::vector<uint16_t> h_g_x(H);
    std::vector<uint32_t> h_g_ids(topk);
    std::vector<float>    h_g_wts(topk), y_graph_before(H), y_graph_after(H);
    for (uint32_t i = 0; i < H; ++i) h_g_x[i] = f32_to_bf16_rne(float(int((i * 13u + 7u) % 21u) - 10) * 0.05f);
    for (uint32_t k = 0; k < topk; ++k) {
        h_g_ids[k] = (k * 3u + 1u) % E;
        h_g_wts[k] = 1.0f / float(topk);
    }
    uint16_t* d_gx = nullptr; uint32_t* d_gids = nullptr; float *d_gwts = nullptr, *d_gy = nullptr;
    CK(cudaMalloc(&d_gx,   H * sizeof(uint16_t)));    CK(cudaMemcpy(d_gx,   h_g_x.data(),   H * sizeof(uint16_t),    cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gids, topk * sizeof(uint32_t))); CK(cudaMemcpy(d_gids, h_g_ids.data(), topk * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gwts, topk * sizeof(float)));    CK(cudaMemcpy(d_gwts, h_g_wts.data(), topk * sizeof(float),    cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gy,   H * sizeof(float)));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    if (utq_cuda_moe_forward_dev_bf16(rctx, st, layer_idx, d_gx, d_gids, d_gwts, 1u, topk, 0u, act_mode, limit, lin_beta, d_gy) != 0) {
        fprintf(stderr, "FAIL(%s): decode graph capture failed\n", label);
        return 8;
    }
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(y_graph_before.data(), d_gy, H * sizeof(float), cudaMemcpyDeviceToHost));

    // 2. Run grouped MoE prefill for M=300 (non-multiple-of-16, >256) and M=512 (both i8_tc & bf16_tc)
    const uint32_t test_ms[] = {300u, 512u};
    for (uint32_t n_tok : test_ms) {
        std::vector<uint16_t> h_xbf16(size_t(n_tok) * H);
        std::vector<float>    h_xbf16_f32(size_t(n_tok) * H);
        std::vector<float>    y_dec(size_t(n_tok) * H), y_pre_i8(size_t(n_tok) * H), y_pre_i8_2(size_t(n_tok) * H), y_pre_bf16(size_t(n_tok) * H), y_pre_bf16_2(size_t(n_tok) * H);
        std::vector<uint32_t> ids(size_t(n_tok) * topk);
        std::vector<float>    wts(size_t(n_tok) * topk);
        for (size_t i = 0; i < h_xbf16.size(); ++i) {
            float v = float(int((i * 19u + 5u) % 29u) - 14) * 0.04f;
            h_xbf16[i] = f32_to_bf16_rne(v);
            h_xbf16_f32[i] = bf16_to_f32(h_xbf16[i]);
        }
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                ids[size_t(t) * topk + k] = (t * 11u + k * 5u) % E;
                wts[size_t(t) * topk + k] = 1.0f / float(topk);
            }
        }
        // Reference decode (also exercises chunked decode path when n_tok * topk > DEC_STATIC_SLOTS)
        if (utq_cuda_moe_forward_f32_ex(rctx, layer_idx, h_xbf16_f32.data(), ids.data(), wts.data(), n_tok, topk, 0u, act_mode, limit, lin_beta, y_dec.data(), nullptr) != 0) {
            fprintf(stderr, "FAIL(%s): decode ref M=%u failed\n", label, n_tok);
            return 8;
        }
        uint16_t* d_x = nullptr; uint32_t* d_ids = nullptr; float *d_wts = nullptr, *d_y = nullptr;
        CK(cudaMalloc(&d_x,   h_xbf16.size() * sizeof(uint16_t))); CK(cudaMemcpy(d_x,   h_xbf16.data(), h_xbf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_ids, ids.size() * sizeof(uint32_t)));     CK(cudaMemcpy(d_ids, ids.data(),     ids.size() * sizeof(uint32_t),     cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wts, wts.size() * sizeof(float)));        CK(cudaMemcpy(d_wts, wts.data(),     wts.size() * sizeof(float),        cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_y,   y_dec.size() * sizeof(float)));

        const char* prev_cb_env = getenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
        const bool had_prev_cb = (prev_cb_env != nullptr);
        std::string saved_cb_env = had_prev_cb ? std::string(prev_cb_env) : std::string();
        auto restore_cb = [&]() {
            if (had_prev_cb) setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", saved_cb_env.c_str(), 1);
            else unsetenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
        };

        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "0", 1);
        if (utq_cuda_moe_forward_dev_bf16(rctx, st, layer_idx, d_x, d_ids, d_wts, n_tok, topk, 1u, act_mode, limit, lin_beta, d_y) != 0) { restore_cb(); return 8; }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_pre_i8.data(), d_y, y_pre_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));

        if (utq_cuda_moe_forward_dev_bf16(rctx, st, layer_idx, d_x, d_ids, d_wts, n_tok, topk, 1u, act_mode, limit, lin_beta, d_y) != 0) { restore_cb(); return 8; }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_pre_i8_2.data(), d_y, y_pre_i8_2.size() * sizeof(float), cudaMemcpyDeviceToHost));

        if (utq_cuda_moe_forward_dev_bf16(rctx, st, layer_idx, d_x, d_ids, d_wts, n_tok, topk, 2u, act_mode, limit, lin_beta, d_y) != 0) { restore_cb(); return 8; }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_pre_bf16.data(), d_y, y_pre_bf16.size() * sizeof(float), cudaMemcpyDeviceToHost));

        if (utq_cuda_moe_forward_dev_bf16(rctx, st, layer_idx, d_x, d_ids, d_wts, n_tok, topk, 2u, act_mode, limit, lin_beta, d_y) != 0) { restore_cb(); return 8; }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_pre_bf16_2.data(), d_y, y_pre_bf16_2.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<uint16_t> y_pre_cb_bf16(y_dec.size()), y_pre_cb_bf16_2(y_dec.size());
        uint16_t* d_y_bf16 = nullptr;
        CK(cudaMalloc(&d_y_bf16, y_dec.size() * sizeof(uint16_t)));
        const char* prev_cs_env = getenv("UTQ_CUDA_PRE_CHUNK_SLOTS");
        const bool had_prev_cs = (prev_cs_env != nullptr);
        std::string saved_cs_env = had_prev_cs ? std::string(prev_cs_env) : std::string();
        auto restore_all = [&]() {
            restore_cb();
            if (had_prev_cs) setenv("UTQ_CUDA_PRE_CHUNK_SLOTS", saved_cs_env.c_str(), 1);
            else unsetenv("UTQ_CUDA_PRE_CHUNK_SLOTS");
        };
        const bool det_batch_active = verify_env_truthy("UTQ_VLLM_DETERMINISTIC_BATCH") ||
                                      verify_env_truthy("VLLM_BATCH_INVARIANT");
        const bool expect_cublas = !det_batch_active && verify_cublas_grouped_available();

        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "1", 1);
        if (n_tok >= 512u) setenv("UTQ_CUDA_PRE_CHUNK_SLOTS", "512", 1); // exercises multi-chunk cuBLAS path!
        // Async dev_bf16 API MUST stay strictly free of cuBLAS D2H/sync even when forced=1!
        const uint64_t cb_forced_async0 = utq_cuda_moe_cublas_proj_count(rctx);
        if (utq_cuda_moe_forward_dev_bf16(rctx, st, layer_idx, d_x, d_ids, d_wts, n_tok, topk, 2u, act_mode, limit, lin_beta, d_y) != 0) {
            CK(cudaFree(d_y_bf16)); restore_all(); return 8;
        }
        CK(cudaStreamSynchronize(st));
        const uint64_t cb_forced_async_delta = utq_cuda_moe_cublas_proj_count(rctx) - cb_forced_async0;

        // Eligible dev_bf16_io entry point exercises forced cuBLAS (or fused fallback when unavailable/deterministic).
        const uint64_t cb_before = utq_cuda_moe_cublas_proj_count(rctx);
        if (utq_cuda_moe_forward_dev_bf16_io(rctx, st, layer_idx, d_x, d_ids, d_wts, n_tok, topk, 2u, act_mode, limit, lin_beta, H, d_y_bf16) != 0) {
            CK(cudaFree(d_y_bf16)); restore_all(); return 8;
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_pre_cb_bf16.data(), d_y_bf16, y_pre_cb_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        const uint64_t cb_mid = utq_cuda_moe_cublas_proj_count(rctx);

        if (utq_cuda_moe_forward_dev_bf16_io(rctx, st, layer_idx, d_x, d_ids, d_wts, n_tok, topk, 2u, act_mode, limit, lin_beta, H, d_y_bf16) != 0) {
            CK(cudaFree(d_y_bf16)); restore_all(); return 8;
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y_pre_cb_bf16_2.data(), d_y_bf16, y_pre_cb_bf16_2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        const uint64_t cb_after = utq_cuda_moe_cublas_proj_count(rctx);
        restore_all();

        CK(cudaFree(d_x)); CK(cudaFree(d_ids)); CK(cudaFree(d_wts)); CK(cudaFree(d_y)); CK(cudaFree(d_y_bf16));

        const uint64_t min_expected_projs = (n_tok >= 512u && topk >= 2u) ? 6u : 3u;
        bool cb_exec_ok = (cb_forced_async_delta == 0u) && (
            expect_cublas
                ? ((cb_mid - cb_before >= min_expected_projs) && (cb_after - cb_mid >= min_expected_projs))
                : ((cb_mid == cb_before) && (cb_after == cb_mid))
        );
        bool rep_i8_ok   = (memcmp(y_pre_i8.data(),   y_pre_i8_2.data(),   y_pre_i8.size() * sizeof(float)) == 0);
        bool rep_bf16_ok = (memcmp(y_pre_bf16.data(), y_pre_bf16_2.data(), y_pre_bf16.size() * sizeof(float)) == 0);
        bool rep_cb_ok   = (memcmp(y_pre_cb_bf16.data(), y_pre_cb_bf16_2.data(), y_pre_cb_bf16.size() * sizeof(uint16_t)) == 0);
        double e2_i8 = 0.0, e2_bf16 = 0.0, e2_cb = 0.0, r2 = 0.0;
        bool all_fin = true;
        for (size_t i = 0; i < y_dec.size(); ++i) {
            float y_cb = verify_bf16_to_f32(y_pre_cb_bf16[i]);
            if (!std::isfinite(y_pre_i8[i]) || !std::isfinite(y_pre_bf16[i]) || !std::isfinite(y_cb)) all_fin = false;
            double di8 = double(y_pre_i8[i]) - double(y_dec[i]);
            double dbf = double(y_pre_bf16[i]) - double(y_dec[i]);
            double dcb = double(y_cb) - double(y_dec[i]);
            e2_i8   += di8 * di8;
            e2_bf16 += dbf * dbf;
            e2_cb   += dcb * dcb;
            r2      += double(y_dec[i]) * double(y_dec[i]);
        }
        double rel_i8   = (r2 > 0.0) ? sqrt(e2_i8 / r2) : 1.0;
        double rel_bf16 = (r2 > 0.0) ? sqrt(e2_bf16 / r2) : 1.0;
        double rel_cb   = (r2 > 0.0) ? sqrt(e2_cb / r2) : 1.0;
        bool ok = all_fin && cb_exec_ok && rep_i8_ok && rep_bf16_ok && rep_cb_ok &&
                  rel_i8 < 2.5e-2 && rel_bf16 < 5e-4 && rel_cb < 1.0e-2;
        printf("  [%s] %s Prefill M=%3u (dev_bf16/io): TC-I8 rel=%.2e (rep=%d) | TC-BF16 rel=%.2e (rep=%d) | cuBLAS-BF16 rel=%.2e (rep=%d projs=%llu async_forced=%llu req_cb=%d)\n",
               ok ? "PASS" : "FAIL", label, n_tok, rel_i8, int(rep_i8_ok), rel_bf16, int(rep_bf16_ok),
               rel_cb, int(rep_cb_ok), static_cast<unsigned long long>(cb_mid - cb_before),
               static_cast<unsigned long long>(cb_forced_async_delta), int(expect_cublas));
        if (!ok) return 8;
    }

    // 3. Replay pre-prefill CUDA Graph AFTER M=300 & M=512 prefills (must NOT UAF / error 700!)
    CK(cudaMemsetAsync(d_gy, 0, H * sizeof(float), st));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(y_graph_after.data(), d_gy, H * sizeof(float), cudaMemcpyDeviceToHost));
    bool graph_ok = (memcmp(y_graph_before.data(), y_graph_after.data(), H * sizeof(float)) == 0);
    printf("  [%s] %s Decode CUDA Graph replay after M=300 & M=512 prefill (0-ULP exact=%d)\n",
           graph_ok ? "PASS" : "FAIL", label, int(graph_ok));

    // 4. Verify dev_bf16 stays strictly async in auto mode AND prefill graph capture preserves
    //    warmed chunk capacity for subsequent long auto-cuBLAS prefill on dev_bf16_io.
    bool pgraph_ok = true;
    {
        const uint32_t long_tok = (4096u / std::max(1u, topk)) + 128u; // > PRE_CHUNK_SLOTS (4096) slots
        const uint32_t cap_tok  = 32u;
        std::vector<uint16_t> h_lx(size_t(long_tok) * H), h_py0(size_t(cap_tok) * H), h_py1(size_t(cap_tok) * H);
        std::vector<uint32_t> h_lids(size_t(long_tok) * topk);
        std::vector<float>    h_lwts(size_t(long_tok) * topk);
        for (size_t i = 0; i < h_lx.size(); ++i) h_lx[i] = f32_to_bf16_rne(float(int((i * 17u + 3u) % 23u) - 11) * 0.04f);
        for (uint32_t t = 0; t < long_tok; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                h_lids[size_t(t) * topk + k] = (t * 7u + k * 3u) % E;
                h_lwts[size_t(t) * topk + k] = 1.0f / float(topk);
            }
        }
        uint16_t *d_lx = nullptr, *d_ly_bf16 = nullptr;
        uint32_t *d_lids = nullptr;
        float    *d_lwts = nullptr, *d_ly_f32 = nullptr;
        CK(cudaMalloc(&d_lx,      h_lx.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_lids,    h_lids.size() * sizeof(uint32_t)));
        CK(cudaMalloc(&d_lwts,    h_lwts.size() * sizeof(float)));
        CK(cudaMalloc(&d_ly_bf16, h_lx.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_ly_f32,  h_lx.size() * sizeof(float)));
        CK(cudaMemcpy(d_lx,   h_lx.data(),   h_lx.size() * sizeof(uint16_t),   cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lids, h_lids.data(), h_lids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lwts, h_lwts.data(), h_lwts.size() * sizeof(float),    cudaMemcpyHostToDevice));

        const char* prev_cb = getenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
        const char* prev_me = getenv("UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E");
        const char* prev_cs = getenv("UTQ_CUDA_PRE_CHUNK_SLOTS");
        std::string saved_cb = prev_cb ? prev_cb : "";
        std::string saved_me = prev_me ? prev_me : "";
        std::string saved_cs = prev_cs ? prev_cs : "";
        const bool had_cb = (prev_cb != nullptr), had_me = (prev_me != nullptr), had_cs = (prev_cs != nullptr);
        auto restore_env = [&]() {
            if (had_cb) setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", saved_cb.c_str(), 1);
            else unsetenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
            if (had_me) setenv("UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E", saved_me.c_str(), 1);
            else unsetenv("UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E");
            if (had_cs) setenv("UTQ_CUDA_PRE_CHUNK_SLOTS", saved_cs.c_str(), 1);
            else unsetenv("UTQ_CUDA_PRE_CHUNK_SLOTS");
        };
        unsetenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
        unsetenv("UTQ_CUDA_PRE_CHUNK_SLOTS");
        const uint32_t min_m_per_e = (cap_tok * topk) / std::max<uint32_t>(1u, E) + 1u;
        const std::string min_m_str = std::to_string(min_m_per_e);
        setenv("UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E", min_m_str.c_str(), 1);

        // 4a. Warm large prefill scratch on dev_bf16 and verify auto mode stays async (0 cuBLAS calls).
        const uint64_t cb_async0 = utq_cuda_moe_cublas_proj_count(rctx);
        const int rc_4a = utq_cuda_moe_forward_dev_bf16(rctx, st, layer_idx, d_lx, d_lids, d_lwts, long_tok, topk, 2u, act_mode, limit, lin_beta, d_ly_f32);
        if (rc_4a != 0) {
            fprintf(stderr, "FAIL: %s step 4a dev_bf16 long prefill failed rc=%d\n", label, rc_4a);
            restore_env();
            return 8;
        }
        CK(cudaStreamSynchronize(st));
        const uint64_t cb_async_delta = utq_cuda_moe_cublas_proj_count(rctx) - cb_async0;

        // 4b. Capture a real prefill CUDA Graph on dev_bf16_io (sets pre_graph_captured = true).
        cudaGraph_t pgraph = nullptr;
        cudaGraphExec_t pexec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const int rc_4b = utq_cuda_moe_forward_dev_bf16_io(rctx, st, layer_idx, d_lx, d_lids, d_lwts, cap_tok, topk, 2u, act_mode, limit, lin_beta, H, d_ly_bf16);
        if (rc_4b != 0) {
            fprintf(stderr, "FAIL: %s step 4b prefill graph capture failed rc=%d (cap_tok=%u topk=%u E=%u min_m_per_e=%u)\n",
                    label, rc_4b, cap_tok, topk, E, min_m_per_e);
            restore_env();
            return 8;
        }
        CK(cudaStreamEndCapture(st, &pgraph));
        CK(cudaGraphInstantiate(&pexec, pgraph, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(pgraph));
        CK(cudaGraphLaunch(pexec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_py0.data(), d_ly_bf16, h_py0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        // 4c. Long auto-cuBLAS prefill (> 4096 slots) AFTER prefill graph capture MUST stay 1 chunk (projs == 3).
        const uint64_t cb_post0 = utq_cuda_moe_cublas_proj_count(rctx);
        const int rc_4c = utq_cuda_moe_forward_dev_bf16_io(rctx, st, layer_idx, d_lx, d_lids, d_lwts, long_tok, topk, 2u, act_mode, limit, lin_beta, H, d_ly_bf16);
        if (rc_4c != 0) {
            fprintf(stderr, "FAIL: %s step 4c post-graph long prefill failed rc=%d\n", label, rc_4c);
            restore_env();
            return 8;
        }
        CK(cudaStreamSynchronize(st));
        const uint64_t cb_post_delta = utq_cuda_moe_cublas_proj_count(rctx) - cb_post0;

        // 4d. Replay captured prefill CUDA Graph (0-ULP exact, no UAF).
        CK(cudaMemsetAsync(d_ly_bf16, 0, h_py0.size() * sizeof(uint16_t), st));
        CK(cudaGraphLaunch(pexec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h_py1.data(), d_ly_bf16, h_py1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        restore_env();

        const bool expect_cb_post = !verify_env_truthy("UTQ_VLLM_DETERMINISTIC_BATCH") &&
                                    !verify_env_truthy("VLLM_BATCH_INVARIANT") &&
                                    verify_cublas_grouped_available();
        const uint64_t expected_post_projs = expect_cb_post ? 3u : 0u;
        const bool pgraph_exact = (memcmp(h_py0.data(), h_py1.data(), h_py0.size() * sizeof(uint16_t)) == 0);
        pgraph_ok = (cb_async_delta == 0u) && (cb_post_delta == expected_post_projs) && pgraph_exact;
        printf("  [%s] %s Post-Prefill-Graph Long Prefill (dev_bf16 async_projs=%llu | dev_bf16_io 1-chunk projs=%llu exp=%llu | pgraph 0-ULP=%d)\n",
               pgraph_ok ? "PASS" : "FAIL", label,
               static_cast<unsigned long long>(cb_async_delta),
               static_cast<unsigned long long>(cb_post_delta),
               static_cast<unsigned long long>(expected_post_projs),
               int(pgraph_exact));

        CK(cudaGraphExecDestroy(pexec));
        CK(cudaFree(d_lx)); CK(cudaFree(d_lids)); CK(cudaFree(d_lwts)); CK(cudaFree(d_ly_bf16)); CK(cudaFree(d_ly_f32));
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaFree(d_gx)); CK(cudaFree(d_gids)); CK(cudaFree(d_gwts)); CK(cudaFree(d_gy));
    CK(cudaStreamDestroy(st));
    return (graph_ok && pgraph_ok) ? 0 : 8;
}

static size_t capture_moe_graph_nodes(
    UtqCudaCtx* ctx, uint32_t layer_idx, uint32_t H,
    uint32_t n_tokens, uint32_t topk, uint32_t exec_mode,
    uint32_t act_mode, float limit,
    const uint16_t* d_x, const uint32_t* d_ids, const float* d_wts, float* d_y,
    std::vector<float>* out_eager = nullptr, std::vector<float>* out_graph = nullptr
) {
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (utq_cuda_moe_forward_dev_bf16(ctx, st, layer_idx, d_x, d_ids, d_wts, n_tokens, topk, exec_mode, act_mode, limit, 0.0f, d_y) != 0) {
        CK(cudaStreamDestroy(st));
        return 0u;
    }
    CK(cudaStreamSynchronize(st));
    if (out_eager) {
        out_eager->resize(size_t(n_tokens) * H);
        CK(cudaMemcpy(out_eager->data(), d_y, out_eager->size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    if (utq_cuda_moe_forward_dev_bf16(ctx, st, layer_idx, d_x, d_ids, d_wts, n_tokens, topk, exec_mode, act_mode, limit, 0.0f, d_y) != 0) {
        CK(cudaStreamEndCapture(st, &graph));
        if (graph) CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
        return 0u;
    }
    CK(cudaStreamEndCapture(st, &graph));
    size_t n_nodes = 0u;
    CK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));
    CK(cudaMemsetAsync(d_y, 0xFF, size_t(n_tokens) * H * sizeof(float), st));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    if (out_graph) {
        out_graph->resize(size_t(n_tokens) * H);
        CK(cudaMemcpy(out_graph->data(), d_y, out_graph->size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaStreamDestroy(st));
    return n_nodes;
}

static int verify_multirate_ragged_moe(const int8_t h_li8[3][1024], uint32_t& rng) {
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

    const uint32_t E = 12u, H = 256u, I = 128u, topk = 4u;
    const uint32_t gu_rt = I / TILE_ROWS, gu_cb = H / TILE_COLS;
    const uint32_t dn_rt = H / TILE_ROWS, dn_cb = I / TILE_COLS;

    auto write_ragged_shard = [&](
        const std::string& path,
        const std::vector<uint8_t>& g_r, const std::vector<uint8_t>& g_cb,
        const std::vector<uint8_t>& u_r, const std::vector<uint8_t>& u_cb,
        const std::vector<uint8_t>& d_r, const std::vector<uint8_t>& d_cb,
        const std::vector<uint32_t>& g_tw, const std::vector<uint32_t>& u_tw, const std::vector<uint32_t>& d_tw,
        const std::vector<float>& g_sr, const std::vector<float>& u_sr, const std::vector<float>& d_sr,
        const std::vector<uint32_t>& gu_su, const std::vector<uint32_t>& dn_su,
        bool alias_up_su
    ) -> bool {
        struct Entry {
            std::string name;
            const char* dtype;
            std::string shape;
            const void* data;
            size_t bytes;
            size_t off;
        };
        const std::string pfx = "model.layers.0.mlp.experts.";
        const std::string gu_shape = gu_su.size() == H / 32u
            ? "[" + std::to_string(H / 32u) + "]"
            : "[" + std::to_string(E) + "," + std::to_string(H / 32u) + "]";
        std::vector<Entry> entries;
        entries.push_back({pfx + "gate_proj.trellis_flat", "U32", "[" + std::to_string(g_tw.size()) + "]", g_tw.data(), g_tw.size() * 4u, 0u});
        entries.push_back({pfx + "gate_proj.scales",       "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]", g_sr.data(), g_sr.size() * 4u, 0u});
        entries.push_back({pfx + "gate_proj.signs",        "U32", gu_shape, gu_su.data(), gu_su.size() * 4u, 0u});
        entries.push_back({pfx + "up_proj.trellis_flat",   "U32", "[" + std::to_string(u_tw.size()) + "]", u_tw.data(), u_tw.size() * 4u, 0u});
        entries.push_back({pfx + "up_proj.scales",         "F32", "[" + std::to_string(E) + "," + std::to_string(I) + "]", u_sr.data(), u_sr.size() * 4u, 0u});
        if (!alias_up_su) {
            entries.push_back({pfx + "up_proj.signs",      "U32", gu_shape, gu_su.data(), gu_su.size() * 4u, 0u});
        }
        entries.push_back({pfx + "down_proj.trellis_flat", "U32", "[" + std::to_string(d_tw.size()) + "]", d_tw.data(), d_tw.size() * 4u, 0u});
        entries.push_back({pfx + "down_proj.scales",       "F32", "[" + std::to_string(E) + "," + std::to_string(H) + "]", d_sr.data(), d_sr.size() * 4u, 0u});
        entries.push_back({pfx + "down_proj.signs",        "U32", "[" + std::to_string(I / 32u) + "]", dn_su.data(), dn_su.size() * 4u, 0u});
        // Place all U8 metadata tensors last so multibyte tensors stay 4-byte aligned.
        entries.push_back({pfx + "gate_proj.expert_bpw_x2",      "U8", "[" + std::to_string(E) + "]", g_r.data(),  g_r.size(),  0u});
        entries.push_back({pfx + "gate_proj.expert_codebook_id", "U8", "[" + std::to_string(E) + "]", g_cb.data(), g_cb.size(), 0u});
        entries.push_back({pfx + "up_proj.expert_bpw_x2",        "U8", "[" + std::to_string(E) + "]", u_r.data(),  u_r.size(),  0u});
        entries.push_back({pfx + "up_proj.expert_codebook_id",   "U8", "[" + std::to_string(E) + "]", u_cb.data(), u_cb.size(), 0u});
        entries.push_back({pfx + "down_proj.expert_bpw_x2",      "U8", "[" + std::to_string(E) + "]", d_r.data(),  d_r.size(),  0u});
        entries.push_back({pfx + "down_proj.expert_codebook_id", "U8", "[" + std::to_string(E) + "]", d_cb.data(), d_cb.size(), 0u});

        size_t cur = 0u;
        for (auto& e : entries) {
            e.off = cur;
            cur += e.bytes;
        }
        char mhex[32];
        snprintf(mhex, sizeof(mhex), "0x%08X", MUL_CONST);
        std::string hdr = "{\"__metadata__\":{\"mul_const\":\"" + std::string(mhex) +
                          "\",\"bit_order\":\"lsb_ring\"" +
                          ",\"required_features_json\":\"[\\\"lsb_ring\\\",\\\"packed_1bit_u32_signs\\\",\\\"per_expert_bpw\\\"]\"";
        if (alias_up_su) {
            hdr += ",\"signs_alias_json\":\"{\\\"" + pfx + "up_proj\\\":\\\"" + pfx + "gate_proj.signs\\\"}\"";
        }
        hdr += "}";
        for (const auto& e : entries) {
            hdr += ",\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":" + e.shape +
                   ",\"data_offsets\":[" + std::to_string(e.off) + "," + std::to_string(e.off + e.bytes) + "]}";
        }
        hdr += "}";
        const size_t min_tot = 8u + hdr.size();
        const size_t aligned_tot = ((min_tot + ALIGN_BYTES - 1u) / ALIGN_BYTES) * ALIGN_BYTES;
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
    };

    // Baseline uniform 1.0 bpw (rate_x2=2, cb=0) graph node counts (single-launch reference for fused & unfused GU)
    size_t uni_dec_nodes = 0u, uni_unfused_dec_nodes = 0u, uni_pre_bf16_nodes = 0u, uni_pre_i8_nodes = 0u;
    const char* init_cb_env = getenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
    const bool had_init_cb = (init_cb_env != nullptr);
    const std::string saved_init_cb = had_init_cb ? std::string(init_cb_env) : std::string();
    auto restore_cb_env = [&]() {
        if (had_init_cb) setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", saved_init_cb.c_str(), 1);
        else unsetenv("UTQ_CUDA_MOE_PREFILL_CUBLAS");
    };
    {
        // Build fused-GU (gate==up==1.0b, aliased signs) and unfused-GU (gate=1.0b, up=1.5b, aliased signs) baselines.
        std::vector<uint8_t> u1_r(E, 2u), u15_r(E, 3u), u1_cb(E, 0u);
        std::vector<uint32_t> g_tw(size_t(E) * gu_rt * gu_cb * 8u);
        std::vector<uint32_t> u_tw(size_t(E) * gu_rt * gu_cb * 8u);
        std::vector<uint32_t> u15_tw(size_t(E) * gu_rt * gu_cb * 12u);
        std::vector<uint32_t> d_tw(size_t(E) * dn_rt * dn_cb * 8u);
        std::vector<float> g_sr(size_t(E) * I, 0.05f), u_sr(size_t(E) * I, 0.05f), d_sr(size_t(E) * H, 0.05f);
        std::vector<uint32_t> gu_su(H / 32u, 0x55555555u), dn_su(I / 32u, 0xAAAAAAAAu);
        for (auto& w : g_tw) w = next_u32();
        for (auto& w : u_tw) w = next_u32();
        for (auto& w : u15_tw) w = next_u32();
        for (auto& w : d_tw) w = next_u32();

        const std::string uni_f_path = "/tmp/utq_verify_uni10f_" + std::to_string(static_cast<unsigned long>(getpid())) + ".safetensors";
        const std::string uni_u_path = "/tmp/utq_verify_uni10u_" + std::to_string(static_cast<unsigned long>(getpid())) + ".safetensors";
        if (!write_ragged_shard(uni_f_path, u1_r, u1_cb, u1_r, u1_cb, u1_r, u1_cb, g_tw, u_tw, d_tw, g_sr, u_sr, d_sr, gu_su, dn_su, true) ||
            !write_ragged_shard(uni_u_path, u1_r, u1_cb, u15_r, u1_cb, u1_r, u1_cb, g_tw, u15_tw, d_tw, g_sr, u_sr, d_sr, gu_su, dn_su, true)) {
            unlink(uni_f_path.c_str()); unlink(uni_u_path.c_str());
            return 11;
        }
        char ebuf[256] = {};
        UtqCudaCtx* uctx_f = utq_cuda_init(0, ebuf, sizeof(ebuf));
        UtqCudaCtx* uctx_u = utq_cuda_init(0, ebuf, sizeof(ebuf));
        if (!uctx_f || !uctx_u) {
            unlink(uni_f_path.c_str()); unlink(uni_u_path.c_str());
            if (uctx_f) utq_cuda_destroy(uctx_f);
            if (uctx_u) utq_cuda_destroy(uctx_u);
            return 11;
        }
        int rcf = utq_cuda_load_moe_shard(uctx_f, 0u, uni_f_path.c_str(), UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, ebuf, sizeof(ebuf));
        int rcu = utq_cuda_load_moe_shard(uctx_u, 0u, uni_u_path.c_str(), UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, ebuf, sizeof(ebuf));
        unlink(uni_f_path.c_str()); unlink(uni_u_path.c_str());
        if (rcf != 0 || rcu != 0 ||
            utq_cuda_layer_can_fuse_gu(uctx_f, 0u) != 1 ||
            utq_cuda_layer_can_fuse_gu(uctx_u, 0u) != 0) {
            fprintf(stderr, "FAIL uniform 1.0b load: rcf=%d rcu=%d err=%s\n", rcf, rcu, ebuf);
            utq_cuda_destroy(uctx_f); utq_cuda_destroy(uctx_u);
            return 11;
        }

        const uint32_t M_pre = 32u;
        std::vector<uint16_t> h_x(size_t(M_pre) * H);
        std::vector<uint32_t> h_ids(size_t(M_pre) * topk);
        std::vector<float> h_wts(size_t(M_pre) * topk, 1.0f / float(topk));
        for (auto& v : h_x) v = f32_to_bf16_rne(next_f32());
        for (uint32_t t = 0u; t < M_pre; ++t) {
            for (uint32_t k = 0u; k < topk; ++k) h_ids[size_t(t) * topk + k] = (t * 3u + k) % E;
        }
        uint16_t* d_x = nullptr; uint32_t* d_ids = nullptr; float *d_wts = nullptr, *d_y = nullptr;
        CK(cudaMalloc(&d_x, h_x.size() * 2u)); CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_ids, h_ids.size() * 4u)); CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wts, h_wts.size() * 4u)); CK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_y, size_t(M_pre) * H * 4u));
        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "0", 1);
        uni_dec_nodes         = capture_moe_graph_nodes(uctx_f, 0u, H, 1u, topk, UTQ_EXEC_DECODE, 0u, 0.0f, d_x, d_ids, d_wts, d_y);
        uni_unfused_dec_nodes = capture_moe_graph_nodes(uctx_u, 0u, H, 1u, topk, UTQ_EXEC_DECODE, 0u, 0.0f, d_x, d_ids, d_wts, d_y);
        uni_pre_i8_nodes      = capture_moe_graph_nodes(uctx_f, 0u, H, M_pre, topk, UTQ_CUDA_MOE_PREFILL_INT8, 0u, 0.0f, d_x, d_ids, d_wts, d_y);
        uni_pre_bf16_nodes    = capture_moe_graph_nodes(uctx_f, 0u, H, M_pre, topk, UTQ_CUDA_MOE_PREFILL_BF16, 0u, 0.0f, d_x, d_ids, d_wts, d_y);
        restore_cb_env();
        CK(cudaFree(d_x)); CK(cudaFree(d_ids)); CK(cudaFree(d_wts)); CK(cudaFree(d_y));
        utq_cuda_destroy(uctx_f); utq_cuda_destroy(uctx_u);
        if (uni_dec_nodes == 0u || uni_unfused_dec_nodes == 0u || uni_pre_i8_nodes == 0u || uni_pre_bf16_nodes == 0u) return 11;
    }

    struct MixSpec {
        const char* name;
        std::vector<uint8_t> g_pat_r;
        std::vector<uint8_t> g_pat_cb;
        std::vector<uint8_t> u_pat_r;
        std::vector<uint8_t> u_pat_cb;
        bool expect_fuse_gu;
        bool per_expert_signs = false;
    };
    const MixSpec mixes[] = {
        {"3-rate cb0   1.0/1.5/2.0",     {2, 3, 4},    {0, 0, 0},    {2, 3, 4},    {0, 0, 0},    true},
        {"3-rate cross 3.5/4.0/4.5",     {7, 8, 9},    {0, 2, 2},    {7, 8, 9},    {0, 2, 2},    true},
        {"4-rate cb0   1.0/1.5/2.0/2.5", {2, 3, 4, 5}, {0, 0, 0, 0}, {2, 3, 4, 5}, {0, 0, 0, 0}, true},
        {"4-rate unfused gate!=up",      {2, 3, 4, 5}, {0, 0, 0, 0}, {3, 4, 5, 2}, {0, 0, 0, 0}, false},
        {"4-rate per-expert signs",      {2, 3, 4, 5}, {0, 0, 0, 0}, {2, 3, 4, 5}, {0, 0, 0, 0}, false, true},
    };

    for (const auto& mx : mixes) {
        std::vector<uint8_t> g_r(E), g_cb(E), u_r(E), u_cb(E), d_r(E), d_cb(E);
        std::vector<size_t> g_off(E), u_off(E), d_off(E);
        size_t g_tot = 0u, u_tot = 0u, d_tot = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const size_t gi = e % mx.g_pat_r.size();
            const size_t ui = e % mx.u_pat_r.size();
            g_r[e] = mx.g_pat_r[gi]; g_cb[e] = mx.g_pat_cb[gi];
            u_r[e] = mx.u_pat_r[ui]; u_cb[e] = mx.u_pat_cb[ui];
            d_r[e] = mx.g_pat_r[gi]; d_cb[e] = mx.g_pat_cb[gi];
            g_off[e] = g_tot; g_tot += size_t(gu_rt) * gu_cb * (4u * g_r[e]);
            u_off[e] = u_tot; u_tot += size_t(gu_rt) * gu_cb * (4u * u_r[e]);
            d_off[e] = d_tot; d_tot += size_t(dn_rt) * dn_cb * (4u * d_r[e]);
        }
        std::vector<uint32_t> g_tw(g_tot), u_tw(u_tot), d_tw(d_tot);
        std::vector<float> g_sr(size_t(E) * I), u_sr(size_t(E) * I), d_sr(size_t(E) * H);
        const uint32_t sign_stride = mx.per_expert_signs ? H / 32u : 0u;
        std::vector<uint32_t> gu_su((mx.per_expert_signs ? E : 1u) * (H / 32u)), dn_su(I / 32u);
        for (auto& w : g_tw) w = next_u32();
        for (auto& w : u_tw) w = next_u32();
        for (auto& w : d_tw) w = next_u32();
        for (auto& v : g_sr) v = 0.03f + 0.04f * fabsf(next_f32());
        for (auto& v : u_sr) v = 0.03f + 0.04f * fabsf(next_f32());
        for (auto& v : d_sr) v = 0.03f + 0.04f * fabsf(next_f32());
        for (auto& w : gu_su) w = next_u32();
        for (auto& w : dn_su) w = next_u32();

        const std::string spath = "/tmp/utq_verify_ragged_" + std::to_string(static_cast<unsigned long>(getpid())) + ".safetensors";
        if (!write_ragged_shard(spath, g_r, g_cb, u_r, u_cb, d_r, d_cb, g_tw, u_tw, d_tw, g_sr, u_sr, d_sr, gu_su, dn_su, true)) {
            return 11;
        }
        char ebuf[256] = {};
        UtqCudaCtx* rctx = utq_cuda_init(0, ebuf, sizeof(ebuf));
        if (!rctx) { unlink(spath.c_str()); return 11; }
        int rc = utq_cuda_load_moe_shard(rctx, 0u, spath.c_str(), UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, ebuf, sizeof(ebuf));
        unlink(spath.c_str());
        if (rc != 0) {
            fprintf(stderr, "FAIL [%s] load: %s\n", mx.name, ebuf);
            utq_cuda_destroy(rctx);
            return 11;
        }
        if (utq_cuda_layer_is_per_expert(rctx, 0u) != 1 ||
            utq_cuda_layer_can_fuse_gu(rctx, 0u) != (mx.expect_fuse_gu ? 1 : 0)) {
            fprintf(stderr, "FAIL [%s] layer capabilities mismatch\n", mx.name);
            utq_cuda_destroy(rctx);
            return 11;
        }

        const uint32_t M_test = 32u;
        const uint32_t act_mode = 1u;
        const float limit = 10.0f;
        std::vector<float> h_x(size_t(M_test) * H);
        std::vector<uint16_t> h_xbf(size_t(M_test) * H);
        std::vector<uint32_t> h_ids(size_t(M_test) * topk);
        std::vector<float> h_wts(size_t(M_test) * topk, 1.0f / float(topk));
        for (size_t i = 0u; i < h_x.size(); ++i) {
            h_xbf[i] = f32_to_bf16_rne(next_f32());
            h_x[i] = bf16_to_f32(h_xbf[i]);
        }
        for (uint32_t t = 0u; t < M_test; ++t) {
            for (uint32_t k = 0u; k < topk; ++k) {
                // Token 0 hits experts 0, 1, 2, 3 simultaneously -> exercises all 3/4 active rates in 1 token!
                h_ids[size_t(t) * topk + k] = (t + k) % E;
            }
        }

        // Exact FP64 host reference for all M_test tokens
        std::vector<double> ref_y(size_t(M_test) * H, 0.0);
        std::vector<double> g_out(I), u_out(I), d_out(H);
        std::vector<float> act_f32(I);
        for (uint32_t t = 0u; t < M_test; ++t) {
            const float* xt = h_x.data() + size_t(t) * H;
            for (uint32_t k = 0u; k < topk; ++k) {
                const uint32_t e = h_ids[size_t(t) * topk + k];
                const double w = double(h_wts[size_t(t) * topk + k]);
                const uint32_t* signs = gu_su.data() + size_t(e) * sign_stride;
                ref_matvec_f64(g_tw.data() + g_off[e], g_sr.data() + size_t(e) * I, signs,
                               h_li8[g_cb[e]], g_cb[e], g_r[e], I, H, xt, g_out.data());
                ref_matvec_f64(u_tw.data() + u_off[e], u_sr.data() + size_t(e) * I, signs,
                               h_li8[u_cb[e]], u_cb[e], u_r[e], I, H, xt, u_out.data());
                for (uint32_t j = 0u; j < I; ++j) {
                    act_f32[j] = utq_swiglu_act(float(g_out[j]), float(u_out[j]), act_mode, limit, 0.0f);
                }
                ref_matvec_f64(d_tw.data() + d_off[e], d_sr.data() + size_t(e) * H, dn_su.data(),
                               h_li8[d_cb[e]], d_cb[e], d_r[e], H, I, act_f32.data(), d_out.data());
                for (uint32_t c = 0u; c < H; ++c) ref_y[size_t(t) * H + c] += d_out[c] * w;
            }
        }

        auto rel_vs_ref = [&](const std::vector<float>& y, uint32_t m_cnt) -> double {
            if (y.size() != size_t(m_cnt) * H) return 1e9;
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0u; i < size_t(m_cnt) * H; ++i) {
                if (!std::isfinite(y[i])) return 1e9;
                const double d = double(y[i]) - ref_y[i];
                e2 += d * d;
                r2 += ref_y[i] * ref_y[i];
            }
            return sqrt(e2 / (r2 + 1e-18));
        };

        std::vector<float> y_dec1(H), y_dec4(4u * H), y_pre_i8(size_t(M_test) * H), y_pre_bf16(size_t(M_test) * H);
        std::vector<float> y_pre_cb(size_t(M_test) * H), y_pre_fp8(size_t(M_test) * H);

        if (utq_cuda_moe_forward_f32_ex(rctx, 0u, h_x.data(), h_ids.data(), h_wts.data(), 1u, topk, UTQ_EXEC_DECODE, act_mode, limit, 0.0f, y_dec1.data(), nullptr) != 0 ||
            utq_cuda_moe_forward_f32_ex(rctx, 0u, h_x.data(), h_ids.data(), h_wts.data(), 4u, topk, UTQ_CUDA_MOE_DECODE_EXACT, act_mode, limit, 0.0f, y_dec4.data(), nullptr) != 0 ||
            utq_cuda_moe_forward_f32_ex(rctx, 0u, h_x.data(), h_ids.data(), h_wts.data(), M_test, topk, UTQ_CUDA_MOE_PREFILL_INT8, act_mode, limit, 0.0f, y_pre_i8.data(), nullptr) != 0 ||
            utq_cuda_moe_forward_f32_ex(rctx, 0u, h_x.data(), h_ids.data(), h_wts.data(), M_test, topk, UTQ_CUDA_MOE_PREFILL_FP8, act_mode, limit, 0.0f, y_pre_fp8.data(), nullptr) != 0) {
            fprintf(stderr, "FAIL [%s] forward failed\n", mx.name);
            utq_cuda_destroy(rctx);
            return 11;
        }
        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "0", 1);
        int rc_bf = utq_cuda_moe_forward_f32_ex(rctx, 0u, h_x.data(), h_ids.data(), h_wts.data(), M_test, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, limit, 0.0f, y_pre_bf16.data(), nullptr);
        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "1", 1);
        int rc_cb = utq_cuda_moe_forward_f32_ex(rctx, 0u, h_x.data(), h_ids.data(), h_wts.data(), M_test, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, limit, 0.0f, y_pre_cb.data(), nullptr);
        setenv("UTQ_CUDA_MOE_PREFILL_CUBLAS", "0", 1);
        if (rc_bf != 0 || rc_cb != 0) {
            restore_cb_env();
            fprintf(stderr, "FAIL [%s] prefill bf16/cuBLAS failed\n", mx.name);
            utq_cuda_destroy(rctx);
            return 11;
        }

        // Verify single-launch CUDA Graph node count matches uniform shard AND Graph == Eager 0-ULP!
        uint16_t* d_x = nullptr; uint32_t* d_ids = nullptr; float *d_wts = nullptr, *d_y = nullptr;
        CK(cudaMalloc(&d_x, h_xbf.size() * 2u)); CK(cudaMemcpy(d_x, h_xbf.data(), h_xbf.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_ids, h_ids.size() * 4u)); CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_wts, h_wts.size() * 4u)); CK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_y, size_t(M_test) * H * 4u));
        std::vector<float> y_eag_d, y_grp_d;
        const size_t dec_nodes      = capture_moe_graph_nodes(rctx, 0u, H, 1u, topk, UTQ_EXEC_DECODE, act_mode, limit, d_x, d_ids, d_wts, d_y, &y_eag_d, &y_grp_d);
        // Each token has distinct BF16 inputs and four expert slots. Check the gather
        // against the host reference even when eager and replay share the same indexing.
        bool gather_ok = true;
        if (!mx.expect_fuse_gu) {
            std::vector<float> y_eag4, y_grp4;
            const size_t nodes4 = capture_moe_graph_nodes(
                rctx, 0u, H, 4u, topk, UTQ_EXEC_DECODE, act_mode, limit, d_x, d_ids, d_wts, d_y, &y_eag4, &y_grp4);
            const double r1 = rel_vs_ref(y_eag_d, 1u);
            const double r4 = rel_vs_ref(y_eag4, 4u);
            gather_ok = nodes4 != 0u && r1 < 1e-2 && r4 < 1e-2 && y_grp4.size() == 4u * H &&
                        memcmp(y_eag4.data(), y_grp4.data(), 4u * H * sizeof(float)) == 0;
            if (!gather_ok) fprintf(stderr, "FAIL [%s] BF16 gather M=1 %.3e M=4 %.3e\n", mx.name, r1, r4);
        }
        const size_t pre_i8_nodes   = capture_moe_graph_nodes(rctx, 0u, H, M_test, topk, UTQ_CUDA_MOE_PREFILL_INT8, act_mode, limit, d_x, d_ids, d_wts, d_y);
        const size_t pre_bf16_nodes = capture_moe_graph_nodes(rctx, 0u, H, M_test, topk, UTQ_CUDA_MOE_PREFILL_BF16, act_mode, limit, d_x, d_ids, d_wts, d_y);
        restore_cb_env();
        CK(cudaFree(d_x)); CK(cudaFree(d_ids)); CK(cudaFree(d_wts)); CK(cudaFree(d_y));
        utq_cuda_destroy(rctx);

        const bool exact_m4_ok = (memcmp(y_dec1.data(), y_dec4.data(), H * sizeof(float)) == 0);
        const bool graph_eq_ok = (y_eag_d.size() == H && y_grp_d.size() == H &&
                                  memcmp(y_eag_d.data(), y_grp_d.data(), H * sizeof(float)) == 0);
        const size_t exp_dec_nodes = mx.expect_fuse_gu ? uni_dec_nodes : uni_unfused_dec_nodes;
        const bool nodes_ok    = (dec_nodes == exp_dec_nodes) &&
                                 (pre_i8_nodes == uni_pre_i8_nodes) && (pre_bf16_nodes == uni_pre_bf16_nodes);
        const double r_dec1 = rel_vs_ref(y_dec1, 1u);
        const double r_dec4 = rel_vs_ref(y_dec4, 4u);
        const double r_bf16 = rel_vs_ref(y_pre_bf16, M_test);
        const double r_cb   = rel_vs_ref(y_pre_cb, M_test);
        const double r_i8   = rel_vs_ref(y_pre_i8, M_test);
        const double r_fp8  = rel_vs_ref(y_pre_fp8, M_test);
        const bool ok = exact_m4_ok && graph_eq_ok && gather_ok && nodes_ok &&
                        r_dec1 < 1e-2 && r_dec4 < 1e-2 && r_bf16 < 1e-2 &&
                        r_cb < 1.5e-2 && r_i8 < 3.5e-2 && r_fp8 < 1.0e-1;
        printf("  [%s] %-29s | dec=%.1e bf16=%.1e cb=%.1e i8=%.1e fp8=%.1e | nodes=%zu/%zu/%zu (1-launch=%d) m4==m1=%d cg=%d\n",
               ok ? "PASS" : "FAIL", mx.name, r_dec1, r_bf16, r_cb, r_i8, r_fp8,
               dec_nodes, pre_i8_nodes, pre_bf16_nodes, int(nodes_ok), int(exact_m4_ok), int(graph_eq_ok));
        if (!ok) return 11;
    }
    return 0;
}

int main(int argc, char** argv) {
    bool skip_bench = false;
    std::string shard_path;
    uint32_t shard_layer = 0u;
    uint32_t shard_topk = 8u;
    uint32_t shard_act_mode = 0u;
    float shard_limit = 0.0f;
    float shard_lin_beta = 0.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--skip-bench") skip_bench = true;
        else if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
        else if (a == "--layer" && i + 1 < argc) shard_layer = uint32_t(strtoul(argv[++i], nullptr, 0));
        else if (a == "--topk" && i + 1 < argc) shard_topk = uint32_t(strtoul(argv[++i], nullptr, 0));
        else if (a == "--act-mode" && i + 1 < argc) shard_act_mode = uint32_t(strtoul(argv[++i], nullptr, 0));
        else if (a == "--limit" && i + 1 < argc) shard_limit = strtof(argv[++i], nullptr);
        else if (a == "--linear-beta" && i + 1 < argc) shard_lin_beta = strtof(argv[++i], nullptr);
    }
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("=== NVIDIA CUDA sm_%d%d UTQ v1 Verifier: %s (%d SMs) ===\n",
           prop.major, prop.minor, prop.name, prop.multiProcessorCount);

    int8_t h_li8[3][1024]; uint16_t h_lf16[3][1024]; uint16_t h_lbf16[3][1024];
    int8_t* d_li8[3]; uint16_t* d_lf16[3]; uint16_t* d_lbf16[3];
    for (uint32_t cid = 0; cid <= 2; ++cid) {
        build_signed_luts(cid, h_li8[cid], h_lf16[cid], h_lbf16[cid]);
        uint32_t full = codebook_full_size(cid);
        CK(cudaMalloc(&d_li8[cid], full));     CK(cudaMemcpy(d_li8[cid], h_li8[cid], full, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_lf16[cid], full * 2)); CK(cudaMemcpy(d_lf16[cid], h_lf16[cid], full * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_lbf16[cid], full * 2)); CK(cudaMemcpy(d_lbf16[cid], h_lbf16[cid], full * 2, cudaMemcpyHostToDevice));
    }

    // Part 1: Exact FP64 parity + Golden Conformance Vectors (IDENTICAL seed to utq_metal_verify!)
    printf("\n--- Part 1: Exact FP64 Parity, Zero-Drift BF16 TC Prefill & Golden Conformance Vectors (mul=0x%08X, lsb_ring) ---\n", MUL_CONST);
    const int N = 256, K = 512, M_pre = 32, SK = 4;
    uint32_t rng = 0x55545131u; // "UTQ1" exact match with utq_metal_verify.mm!
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };
    std::vector<float> h_X(M_pre * K), h_sr(N); std::vector<uint32_t> h_su(K / 32);
    for (auto& v : h_X) v = next_f32();
    for (auto& v : h_sr) v = 0.05f + 0.1f * fabsf(next_f32());
    for (auto& v : h_su) v = next_u32();

    float *d_X, *d_sr, *d_Sblk, *d_Ydec_all, *d_Part, *d_Ysk1, *d_Ysk2, *d_Ypre_i8, *d_Ypre_bf16;
    uint32_t *d_su, *d_eids_zero; __nv_bfloat16 *d_Xrot; int8_t *d_Qi8; UtqExpertTile *d_tile;
    CK(cudaMalloc(&d_X, h_X.size()*4)); CK(cudaMemcpy(d_X, h_X.data(), h_X.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sr, N*4)); CK(cudaMemcpy(d_sr, h_sr.data(), N*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_su, h_su.size()*4)); CK(cudaMemcpy(d_su, h_su.data(), h_su.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_eids_zero, M_pre*4)); CK(cudaMemset(d_eids_zero, 0, M_pre*4));
    CK(cudaMalloc(&d_Xrot, M_pre*K*2)); CK(cudaMalloc(&d_Qi8, M_pre*K)); CK(cudaMalloc(&d_Sblk, M_pre*(K/128)*4));
    CK(cudaMalloc(&d_Ydec_all, M_pre*N*4)); CK(cudaMalloc(&d_Part, size_t(SK)*M_pre*N*4));
    CK(cudaMalloc(&d_Ysk1, N*4)); CK(cudaMalloc(&d_Ysk2, N*4));
    CK(cudaMalloc(&d_Ypre_i8, M_pre*N*4)); CK(cudaMalloc(&d_Ypre_bf16, M_pre*N*4));
    UtqExpertTile t0 = {0, 0, M_pre, 0};
    CK(cudaMalloc(&d_tile, sizeof(t0))); CK(cudaMemcpy(d_tile, &t0, sizeof(t0), cudaMemcpyHostToDevice));

    utq_prep_bf16_su_kernel<<<dim3(K/128, (M_pre+3)/4), 128>>>((const float4*)d_X, d_su, nullptr, d_Xrot, K, M_pre, 1);
    utq_prep_i8_su_kernel<<<dim3(K/128, (M_pre+3)/4), 128>>>((const float4*)d_X, d_su, nullptr, (char4*)d_Qi8, d_Sblk, K, M_pre, 1);
    CK(cudaDeviceSynchronize());

    run_parity_case<0, 4>("cb0_wrl128  2.0b", 0x555a29a69c18f375ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[0], d_lf16[0], d_lbf16[0], d_li8[0], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<0, 5>("cb0_wrl128  2.5b", 0x3153957efb46f778ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[0], d_lf16[0], d_lbf16[0], d_li8[0], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<0, 6>("cb0_wrl128  3.0b", 0xd9267febe42b3f5eull, h_X.data(), h_sr.data(), h_su.data(), h_li8[0], d_lf16[0], d_lbf16[0], d_li8[0], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<0, 7>("cb0_wrl128  3.5b", 0xeae738fca1e58ac4ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[0], d_lf16[0], d_lbf16[0], d_li8[0], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<1, 8>("cb1_wrl512  4.0b", 0x9ae00e2edb7ec878ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[1], d_lf16[1], d_lbf16[1], d_li8[1], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<1, 9>("cb1_wrl512  4.5b", 0xcb95d302bfe5771dull, h_X.data(), h_sr.data(), h_su.data(), h_li8[1], d_lf16[1], d_lbf16[1], d_li8[1], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<1,10>("cb1_wrl512  5.0b", 0x889da6a91de0085full, h_X.data(), h_sr.data(), h_su.data(), h_li8[1], d_lf16[1], d_lbf16[1], d_li8[1], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<1,11>("cb1_wrl512  5.5b", 0xa3973ab6edbd19a4ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[1], d_lf16[1], d_lbf16[1], d_li8[1], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<1,12>("cb1_wrl512  6.0b", 0x4d3b114d583638d4ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[1], d_lf16[1], d_lbf16[1], d_li8[1], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<2, 8>("cb2_wrl1024 4.0b", 0x5560d6836b99bed6ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[2], d_lf16[2], d_lbf16[2], d_li8[2], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<2, 9>("cb2_wrl1024 4.5b", 0x7b310bfb4284dc97ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[2], d_lf16[2], d_lbf16[2], d_li8[2], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<2,10>("cb2_wrl1024 5.0b", 0x9eba20d38437ebe2ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[2], d_lf16[2], d_lbf16[2], d_li8[2], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<2,11>("cb2_wrl1024 5.5b", 0x69b90214ebb86be6ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[2], d_lf16[2], d_lbf16[2], d_li8[2], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<2,12>("cb2_wrl1024 6.0b", 0x2f604dced4f003baull, h_X.data(), h_sr.data(), h_su.data(), h_li8[2], d_lf16[2], d_lbf16[2], d_li8[2], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<0, 3>("cb0_wrl128  1.5b", 0x117a4c844490320aull, h_X.data(), h_sr.data(), h_su.data(), h_li8[0], d_lf16[0], d_lbf16[0], d_li8[0], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);
    run_parity_case<0, 2>("cb0_wrl128  1.0b", 0x2bc750e308c66693ull, h_X.data(), h_sr.data(), h_su.data(), h_li8[0], d_lf16[0], d_lbf16[0], d_li8[0], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng);

    // Compare both decode paths against the reference for the extended precisions.
#define CHECK_HIGH(C, R, GOLDEN) \
    run_parity_case<C, R>("cb" #C " bpw_x2=" #R, GOLDEN, h_X.data(), h_sr.data(), h_su.data(), h_li8[C], \
        d_lf16[C], d_lbf16[C], d_li8[C], d_Xrot, d_Qi8, d_Sblk, d_sr, d_eids_zero, d_tile, d_Ydec_all, \
        d_Part, d_Ysk1, d_Ysk2, d_Ypre_i8, d_Ypre_bf16, rng)
    CHECK_HIGH(1, 13, 0xc088d21e360f5efdull);
    CHECK_HIGH(1, 14, 0xababaa054046cd42ull);
    CHECK_HIGH(1, 15, 0xaf76b2b23ba305beull);
    CHECK_HIGH(1, 16, 0xd9577537e01df005ull);
    CHECK_HIGH(2, 13, 0x81242d39a4be1388ull);
    CHECK_HIGH(2, 14, 0x4cee078cc577a22bull);
    CHECK_HIGH(2, 15, 0x2a5b65d77944f31eull);
    CHECK_HIGH(2, 16, 0x051f5880bc6e5728ull);
#undef CHECK_HIGH

    CK(cudaFree(d_X)); CK(cudaFree(d_sr)); CK(cudaFree(d_su)); CK(cudaFree(d_eids_zero));
    CK(cudaFree(d_Xrot)); CK(cudaFree(d_Qi8)); CK(cudaFree(d_Sblk));
    CK(cudaFree(d_Ydec_all)); CK(cudaFree(d_Part)); CK(cudaFree(d_Ysk1)); CK(cudaFree(d_Ysk2));
    CK(cudaFree(d_Ypre_i8)); CK(cudaFree(d_Ypre_bf16)); CK(cudaFree(d_tile));

    // Part 1b: Large-K (K=2048) Forced Split-K {1,2,3,5,7} & Partial-M {1..33} Memcheck + Parity Suite
    printf("\n--- Part 1b: Large-K Forced Split-K {1,2,3,5,7}, Partial-M {1..33}, Odd N-Tiles & Unaligned Prep ---\n");
    run_large_k_splitk_and_partial_m<0, 2>("cb0_wrl128  1.0b", h_li8[0], d_li8[0], d_lbf16[0], rng);
    run_large_k_splitk_and_partial_m<0, 3>("cb0_wrl128  1.5b", h_li8[0], d_li8[0], d_lbf16[0], rng);
    run_large_k_splitk_and_partial_m<0, 7>("cb0_wrl128  3.5b", h_li8[0], d_li8[0], d_lbf16[0], rng);
    run_large_k_splitk_and_partial_m<1, 8>("cb1_wrl512  4.0b", h_li8[1], d_li8[1], d_lbf16[1], rng);
    run_large_k_splitk_and_partial_m<2, 9>("cb2_wrl1024 4.5b", h_li8[2], d_li8[2], d_lbf16[2], rng);
    run_large_k_splitk_and_partial_m<2,10>("gauss1024_i8 5 bpw", h_li8[2], d_li8[2], d_lbf16[2], rng);
    run_large_k_splitk_and_partial_m<2,12>("cb2_wrl1024 6.0b", h_li8[2], d_li8[2], d_lbf16[2], rng);
    run_large_k_splitk_and_partial_m<2,13>("cb2 6.5b", h_li8[2], d_li8[2], d_lbf16[2], rng);
    run_large_k_splitk_and_partial_m<2,14>("cb2 7.0b", h_li8[2], d_li8[2], d_lbf16[2], rng);
    run_large_k_splitk_and_partial_m<2,15>("cb2 7.5b", h_li8[2], d_li8[2], d_lbf16[2], rng);
    run_large_k_splitk_and_partial_m<2,16>("cb2 8.0b", h_li8[2], d_li8[2], d_lbf16[2], rng);

    // Part 1c: Native CUDA-Graph Capture-Safe Embedding Lookup (all 3 codebooks, i32/i64, padded, OOB->qNaN, Graph)
    printf("\n--- Part 1c: Native UTQ Embedding Lookup Parity, OOB qNaN Guard & CUDA Graph Replay ---\n");
    run_embed_lookup_verify<0, 2>("cb0_wrl128  1.0b", h_li8[0], d_li8[0], rng);
    run_embed_lookup_verify<0, 3>("cb0_wrl128  1.5b", h_li8[0], d_li8[0], rng);
    run_embed_lookup_verify<0, 7>("cb0_wrl128  3.5b", h_li8[0], d_li8[0], rng);
    run_embed_lookup_verify<1, 8>("cb1_wrl512  4.0b", h_li8[1], d_li8[1], rng);
    run_embed_lookup_verify<2, 9>("cb2_wrl1024 4.5b", h_li8[2], d_li8[2], rng);
    run_embed_lookup_verify<2,12>("cb2_wrl1024 6.0b", h_li8[2], d_li8[2], rng);
    run_embed_lookup_verify<2,13>("cb2 6.5b", h_li8[2], d_li8[2], rng);
    run_embed_lookup_verify<2,14>("cb2 7.0b", h_li8[2], d_li8[2], rng);
    run_embed_lookup_verify<2,15>("cb2 7.5b", h_li8[2], d_li8[2], rng);
    run_embed_lookup_verify<2,16>("cb2 8.0b", h_li8[2], d_li8[2], rng);

    // Part 2: Model-Accurate SwiGLU / SiTU-GLU Parity (act_mode = 0, 1, 2, 3)
    printf("\n--- Part 2: Model-Accurate SwiGLU / SiTU-GLU Parity (act_mode 0, 1, 2, 3) ---\n");
    {
        const uint32_t SN = 4096;
        std::vector<float> h_G(SN), h_U(SN), h_O(SN);
        for (uint32_t i = 0; i < SN; ++i) {
            h_G[i] = 15.0f * next_f32();
            h_U[i] = 15.0f * next_f32();
        }
        // Include both sides of the BF16 clamp boundaries and the uncapped negative gate.
        const float edges[] = {-12.0f, -10.0625f, -10.0f, -9.9375f, 9.9375f, 10.0f, 10.0625f, 12.0f};
        uint32_t edge = 0;
        for (float g : edges) {
            for (float u : edges) {
                h_G[edge] = g;
                h_U[edge++] = u;
            }
        }
        float *d_G, *d_U, *d_O;
        CK(cudaMalloc(&d_G, SN*4)); CK(cudaMemcpy(d_G, h_G.data(), SN*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_U, SN*4)); CK(cudaMemcpy(d_U, h_U.data(), SN*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_O, SN*4));
        struct SwCase { uint32_t mode; float lim; float lin_beta; const char* name; };
        SwCase swcases[] = {
            {0u, 0.0f,  0.0f,  "ACT_SWIGLU         (Qwen/Llama)"},
            {1u, 10.0f, 0.0f,  "ACT_SWIGLU_CLAMPED (DS4.1 lim=10)"},
            {2u, 7.0f,  0.0f,  "ACT_SWIGLU_GPTOSS  (GPT-OSS lim=7)"},
            {3u, 4.0f,  25.0f, "ACT_SITU           (Kimi-K3.1 b=4,25)"},
        };
        for (auto& sc : swcases) {
            utq_swiglu_kernel<<<(SN + 255u)/256u, 256>>>(d_G, d_U, d_O, SN, sc.mode, sc.lim, sc.lin_beta);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_O.data(), d_O, SN*4, cudaMemcpyDeviceToHost));
            double max_abs = 0.0;
            uint32_t ulp_gt1 = 0;
            for (uint32_t i = 0; i < SN; ++i) {
                float ref = utq_swiglu_act(h_G[i], h_U[i], sc.mode, sc.lim, sc.lin_beta);
                double d = fabs(double(h_O[i]) - double(ref));
                if (d > max_abs) max_abs = d;
                if (sc.mode != 0u) {
                    uint16_t b0 = f32_to_bf16_rne(h_O[i]), b1 = f32_to_bf16_rne(ref);
                    if (abs(int(b0) - int(b1)) > 1) ++ulp_gt1;
                }
            }
            bool ok = (sc.mode == 0u) ? (max_abs < 2e-5) : (ulp_gt1 == 0);
            printf("  [%s] %-38s | max_abs=%.2e | bf16_diff>1ulp=%u\n", ok ? "PASS" : "FAIL", sc.name, max_abs, ulp_gt1);
            if (!ok) return 4;
        }
        CK(cudaFree(d_G)); CK(cudaFree(d_U)); CK(cudaFree(d_O));
    }

    // Part 3: Dense Linear Speed (N=5120, K=5120, 4-warp pipelined SK=8 + TC-BF16 + TC-I8)
    if (!skip_bench) {
        printf("\n--- Part 3: Dense Linear Speed (N=5120, K=5120, 4-warp SK=8 + TC-BF16 + TC-I8) ---\n");
        const int DN = 5120, DK = 5120, DM = 1024, DSK = 8;
        __nv_bfloat16* d_dXrot; int8_t* d_dQi8; float *d_dSblk, *d_dSr, *d_dPart, *d_dY; UtqExpertTile* d_dtiles;
        CK(cudaMalloc(&d_dXrot, size_t(DM)*DK*2)); CK(cudaMemset(d_dXrot, 0, size_t(DM)*DK*2));
        CK(cudaMalloc(&d_dQi8, size_t(DM)*DK)); CK(cudaMemset(d_dQi8, 1, size_t(DM)*DK));
        CK(cudaMalloc(&d_dSblk, size_t(DM)*(DK/128)*4)); CK(cudaMemset(d_dSblk, 0, size_t(DM)*(DK/128)*4));
        CK(cudaMalloc(&d_dSr, DN*4)); CK(cudaMemset(d_dSr, 0, DN*4));
        CK(cudaMalloc(&d_dPart, size_t(DSK)*16u*DN*4));
        CK(cudaMalloc(&d_dY, size_t(DM)*DN*4));
        std::vector<UtqExpertTile> ht(DM/32);
        for (int t = 0; t < DM/32; ++t) ht[t] = {0, uint32_t(t*32), 32, 0};
        CK(cudaMalloc(&d_dtiles, ht.size()*sizeof(UtqExpertTile)));
        CK(cudaMemcpy(d_dtiles, ht.data(), ht.size()*sizeof(UtqExpertTile), cudaMemcpyHostToDevice));

        run_dense_bench<0, 2>("wrl128  1.0b", d_lf16[0], d_lbf16[0], d_li8[0], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);
        run_dense_bench<0, 3>("wrl128  1.5b", d_lf16[0], d_lbf16[0], d_li8[0], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);
        run_dense_bench<0, 5>("wrl128  2.5b", d_lf16[0], d_lbf16[0], d_li8[0], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);
        run_dense_bench<1, 8>("wrl512  4.0b", d_lf16[1], d_lbf16[1], d_li8[1], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);
        run_dense_bench<2, 8>("wrl1024 4.0b", d_lf16[2], d_lbf16[2], d_li8[2], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);
        run_dense_bench<2, 9>("wrl1024 4.5b", d_lf16[2], d_lbf16[2], d_li8[2], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);
        run_dense_bench<1,12>("wrl512  6.0b", d_lf16[1], d_lbf16[1], d_li8[1], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);
        run_dense_bench<2,12>("wrl1024 6.0b", d_lf16[2], d_lbf16[2], d_li8[2], d_dXrot, d_dQi8, d_dSblk, d_dSr, d_dtiles, d_dPart, d_dY);

        CK(cudaFree(d_dXrot)); CK(cudaFree(d_dQi8)); CK(cudaFree(d_dSblk));
        CK(cudaFree(d_dSr)); CK(cudaFree(d_dPart)); CK(cudaFree(d_dY)); CK(cudaFree(d_dtiles));
    }

    // Part 3b: Always-run Runtime M>256 (M=300, M=512) Grouped MoE Prefill + CUDA Graph Survival Test
    {
        printf("\n--- Part 3b: Synthetic MoE Runtime M=300 & M=512 Prefill + CUDA Graph Survival ---\n");
        const std::string synth_path = "/tmp/utq_verify_synth_" + std::to_string(static_cast<unsigned long>(getpid())) + ".safetensors";
        const uint32_t sE = 16u, sH = 256u, sI = 128u, sTopk = 8u;
        if (!write_synthetic_moe_shard(synth_path, 0u, sE, sH, sI, 5u, 0u, rng)) {
            fprintf(stderr, "FAIL: could not write synthetic UTQ shard %s\n", synth_path.c_str());
            return 8;
        }
        char ebuf[256] = {};
        UtqCudaCtx* sctx = utq_cuda_init(0, ebuf, sizeof(ebuf));
        if (!sctx) { unlink(synth_path.c_str()); fprintf(stderr, "utq_cuda_init failed: %s\n", ebuf); return 8; }
        int rc = utq_cuda_load_moe_shard(sctx, 0u, synth_path.c_str(), 5u, 0u, ebuf, sizeof(ebuf));
        unlink(synth_path.c_str());
        if (rc != 0) {
            fprintf(stderr, "utq_cuda_load_moe_shard(synth) failed rc=%d: %s\n", rc, ebuf);
            utq_cuda_destroy(sctx);
            return 8;
        }
        int vrc = verify_large_m_and_graph(sctx, 0u, sE, sH, sTopk, 0u, 0.0f, 0.0f, "Synth");
        utq_cuda_destroy(sctx);
        if (vrc != 0) return vrc;
    }

    // Part 3c: Always-run Multi-Token Dense Decode (M=1 exact SK=8 preservation + M=4/8 0-ULP parity)
    {
        printf("\n--- Part 3c: Multi-Token Dense Decode (M=1 exact SK=8 + M=4/8 BF16 & 0-ULP Parity) ---\n");
        int drc = verify_dense_multitoken_decode(h_li8[2], rng);
        if (drc != 0) return drc;
    }

    // Part 3d: Always-run FUSE_PREP=true vs FUSE_PREP=false 0-ULP Bitwise Parity + Dense I/O Aliasing Guard
    {
        printf("\n--- Part 3d: FUSE_PREP=true vs false 0-ULP Parity & Dense Aliasing Guard ---\n");
        int frc = verify_fused_prep_0ulp_parity(d_li8, d_lbf16, rng);
        if (frc != 0) return frc;
    }

    // Part 3e: Always-run 1.0 bpw + Fused Single-Launch N-Rate (K=3 & K=4) Ragged MoE Verification
    {
        printf("\n--- Part 3e: 1.0 bpw & Single-Launch N-Rate (K=3/K=4) Ragged MoE Exactness + Graph Node Gate ---\n");
        int mrc = verify_multirate_ragged_moe(h_li8, rng);
        if (mrc != 0) return mrc;
    }

    // Part 4 (Optional): Live Real-Shard C-ABI Runtime Verification (`utq_cuda_runtime`)
    if (!shard_path.empty()) {
        printf("\n--- Part 4: Live Real-Shard utq_cuda_runtime Verification ---\n");
        char ebuf[256] = {};
        UtqCudaCtx* rctx = utq_cuda_init(0, ebuf, sizeof(ebuf));
        if (!rctx) { fprintf(stderr, "utq_cuda_init failed: %s\n", ebuf); return 5; }
        int rc = utq_cuda_load_moe_shard(rctx, shard_layer, shard_path.c_str(), 0u, 0xFFFFFFFFu, ebuf, sizeof(ebuf));
        if (rc != 0) {
            fprintf(stderr, "utq_cuda_load_moe_shard failed rc=%d: %s\n", rc, ebuf);
            utq_cuda_destroy(rctx);
            return 5;
        }
        uint32_t E = 0, H = 0, I = 0;
        utq_cuda_layer_dims(rctx, shard_layer, &E, &H, &I);
        printf("  Loaded L%u (%s): E=%u H=%u I=%u VRAM=%.2f MiB fp=0x%016llx\n",
               shard_layer, shard_path.c_str(), E, H, I,
               double(utq_cuda_vram_bytes(rctx)) / (1024.0 * 1024.0),
               (unsigned long long)utq_cuda_model_fingerprint(rctx));

        // 4a. Decode M=1 & M=8: 0-ULP repeat exactness + latency
        for (uint32_t n_tok : {1u, 8u}) {
            std::vector<float> x(size_t(n_tok) * H), y1(size_t(n_tok) * H), y2(size_t(n_tok) * H);
            std::vector<uint32_t> ids(size_t(n_tok) * shard_topk);
            std::vector<float> wts(size_t(n_tok) * shard_topk);
            for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 17u + 3u) % 23u) - 11) * 0.05f;
            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t k = 0; k < shard_topk; ++k) {
                    ids[t * shard_topk + k] = (t * 13u + k * 7u) % E;
                    wts[t * shard_topk + k] = 1.0f / float(shard_topk);
                }
            }
            double us = 0.0, best_us = 1e30;
            for (int w = 0; w < 3; ++w) {
                if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, x.data(), ids.data(), wts.data(), n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, y1.data(), &us) != 0) return 6;
            }
            for (int it = 0; it < 20; ++it) {
                if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, x.data(), ids.data(), wts.data(), n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, y1.data(), &us) != 0) return 6;
                if (us < best_us) best_us = us;
            }
            if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, x.data(), ids.data(), wts.data(), n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, y2.data(), &us) != 0) return 6;
            if (memcmp(y1.data(), y2.data(), y1.size() * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL: non-deterministic decode M=%u\n", n_tok);
                return 6;
            }
            // Verify zero-copy dev BF16 path matches host F32 path (after BF16 input quantization)!
            std::vector<uint16_t> h_xbf16(x.size());
            std::vector<float> h_xbf16_f32(x.size()), y_bf16_ref(y1.size()), y_dev(y1.size());
            for (size_t i = 0; i < x.size(); ++i) {
                h_xbf16[i] = f32_to_bf16_rne(x[i]);
                h_xbf16_f32[i] = bf16_to_f32(h_xbf16[i]);
            }
            if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, h_xbf16_f32.data(), ids.data(), wts.data(), n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, y_bf16_ref.data(), nullptr) != 0) return 6;
            uint16_t* d_xbf = nullptr; uint32_t* d_ids = nullptr; float *d_wts = nullptr, *d_yd = nullptr;
            uint16_t* d_ybf16 = nullptr;
            CK(cudaMalloc(&d_xbf, h_xbf16.size() * 2)); CK(cudaMemcpy(d_xbf, h_xbf16.data(), h_xbf16.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_ids, ids.size() * 4));     CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_wts, wts.size() * 4));     CK(cudaMemcpy(d_wts, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_yd,  y_dev.size() * 4));
            CK(cudaMalloc(&d_ybf16, y_dev.size() * 2));
            if (utq_cuda_moe_forward_dev_bf16(rctx, nullptr, shard_layer, d_xbf, d_ids, d_wts, n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, d_yd) != 0) return 6;
            if (utq_cuda_moe_forward_dev_bf16_io(rctx, nullptr, shard_layer, d_xbf, d_ids, d_wts, n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, H, d_ybf16) != 0) return 6;
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> y_bf16_io(y_dev.size());
            CK(cudaMemcpy(y_dev.data(), d_yd, y_dev.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y_bf16_io.data(), d_ybf16, y_bf16_io.size() * 2, cudaMemcpyDeviceToHost));
            // Verify in-kernel OOB expert_id guard (-1 / >= E treated as zero weight with zero crash)
            std::vector<uint32_t> oob_ids = ids;
            std::vector<float> oob_wts = wts;
            oob_ids[0] = 0xFFFFFFFFu; oob_wts[0] = 0.0f;
            if (oob_ids.size() > 1u) { oob_ids[1] = E + 5u; oob_wts[1] = 0.0f; }
            std::vector<uint32_t> ref_ids = ids;
            std::vector<float> ref_wts = wts;
            ref_ids[0] = 0u; ref_wts[0] = 0.0f;
            if (ref_ids.size() > 1u) { ref_ids[1] = 0u; ref_wts[1] = 0.0f; }
            std::vector<float> y_oob_ref(y_dev.size());
            if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, h_xbf16_f32.data(), ref_ids.data(), ref_wts.data(), n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, y_oob_ref.data(), nullptr) != 0) return 6;
            CK(cudaMemcpy(d_ids, oob_ids.data(), oob_ids.size() * 4, cudaMemcpyHostToDevice));
            if (utq_cuda_moe_forward_dev_bf16_io(rctx, nullptr, shard_layer, d_xbf, d_ids, d_wts, n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, H, d_ybf16) != 0) return 6;
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> y_oob_io(y_dev.size());
            CK(cudaMemcpy(y_oob_io.data(), d_ybf16, y_oob_io.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaFree(d_xbf)); CK(cudaFree(d_ids)); CK(cudaFree(d_wts)); CK(cudaFree(d_yd)); CK(cudaFree(d_ybf16));
            bool dev_exact = (memcmp(y_dev.data(), y_bf16_ref.data(), y_dev.size() * sizeof(float)) == 0);
            bool bf16_io_exact = true;
            for (size_t i = 0; i < y_dev.size(); ++i) {
                if (y_bf16_io[i] != f32_to_bf16_rne(y_bf16_ref[i])) { bf16_io_exact = false; break; }
                if (y_oob_io[i] != f32_to_bf16_rne(y_oob_ref[i])) { bf16_io_exact = false; break; }
            }
            dev_exact = dev_exact && bf16_io_exact;
            double l2 = 0.0;
            for (float v : y1) l2 += double(v) * double(v);
            l2 = sqrt(l2);
            printf("  [%s] Decode M=%2u (0-ULP repeat exact, dev_bf16 exact=%d): best_gpu=%.1f us | out_L2=%.4f | bf16_digest=0x%016llx\n",
                   (dev_exact && l2 > 0.0) ? "PASS" : "FAIL", n_tok, int(dev_exact), best_us, l2,
                   (unsigned long long)fnv1a_bf16_digest(y1.data(), y1.size()));
            if (!dev_exact || !(l2 > 0.0)) return 6;
        }

        // 4b. Prefill M=32 INT8 TC & BF16 TC vs Decode agreement
        {
            const uint32_t n_tok = 32u;
            std::vector<float> x(size_t(n_tok) * H), y_dec(size_t(n_tok) * H), y_pre_i8(size_t(n_tok) * H), y_pre_bf16(size_t(n_tok) * H);
            std::vector<uint32_t> ids(size_t(n_tok) * shard_topk);
            std::vector<float> wts(size_t(n_tok) * shard_topk);
            for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 19u + 5u) % 29u) - 14) * 0.04f;
            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t k = 0; k < shard_topk; ++k) {
                    ids[t * shard_topk + k] = (t * 11u + k * 5u) % E;
                    wts[t * shard_topk + k] = 1.0f / float(shard_topk);
                }
            }
            double dec_us = 0.0, pre_i8_us = 0.0, pre_bf16_us = 0.0;
            if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, x.data(), ids.data(), wts.data(), n_tok, shard_topk, 0u, shard_act_mode, shard_limit, shard_lin_beta, y_dec.data(), &dec_us) != 0) return 7;
            if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, x.data(), ids.data(), wts.data(), n_tok, shard_topk, 1u, shard_act_mode, shard_limit, shard_lin_beta, y_pre_i8.data(), &pre_i8_us) != 0) return 7;
            if (utq_cuda_moe_forward_f32_ex(rctx, shard_layer, x.data(), ids.data(), wts.data(), n_tok, shard_topk, 2u, shard_act_mode, shard_limit, shard_lin_beta, y_pre_bf16.data(), &pre_bf16_us) != 0) return 7;
            double e2_i8 = 0.0, e2_bf16 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < y_pre_i8.size(); ++i) {
                double di8 = double(y_pre_i8[i]) - double(y_dec[i]);
                double dbf = double(y_pre_bf16[i]) - double(y_dec[i]);
                e2_i8   += di8 * di8;
                e2_bf16 += dbf * dbf;
                r2      += double(y_dec[i]) * double(y_dec[i]);
            }
            double rel_i8 = sqrt(e2_i8 / r2);
            double rel_bf16 = sqrt(e2_bf16 / r2);
            bool ok_i8 = std::isfinite(rel_i8) && rel_i8 < 2.5e-2;
            bool ok_bf16 = std::isfinite(rel_bf16) && rel_bf16 < 5e-4;
            printf("  [%s] Prefill M=32 (grouped TC-I8):   gpu=%.1f us (dec=%.1f us) | rel_vs_decode=%.2e\n",
                   ok_i8 ? "PASS" : "FAIL", pre_i8_us, dec_us, rel_i8);
            printf("  [%s] Prefill M=32 (grouped TC-BF16): gpu=%.1f us (dec=%.1f us) | rel_vs_decode=%.2e\n",
                   ok_bf16 ? "PASS" : "FAIL", pre_bf16_us, dec_us, rel_bf16);
            if (!ok_i8 || !ok_bf16) return 7;
        }
        if (verify_large_m_and_graph(rctx, shard_layer, E, H, shard_topk, shard_act_mode, shard_limit, shard_lin_beta, "Shard") != 0) {
            utq_cuda_destroy(rctx);
            return 8;
        }
        utq_cuda_destroy(rctx);
    }

    for (uint32_t cid = 0; cid <= 2; ++cid) {
        CK(cudaFree(d_li8[cid])); CK(cudaFree(d_lf16[cid])); CK(cudaFree(d_lbf16[cid]));
    }
    printf("\n=== ALL CUDA sm_%d%d UTQ v1 CHECKS PASSED ===\n", prop.major, prop.minor);
    return 0;
}
