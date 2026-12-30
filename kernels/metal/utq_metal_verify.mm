// SPDX-License-Identifier: Apache-2.0
// Live Apple Silicon Metal 4 Verifier & Zero-Copy mmap Benchmark for `utq.v1`
// Tests:
//   1. Exact FP64 CPU parity across ALL 3 codebooks (gauss128_i8, gauss512_i8, gauss1024_i8)
//      and rates 1.0..8.0 bpw:
//        * Single-pass decode (BF16 X_rot, LSB-ring, 0x6B859E4Du)
//        * Deterministic 2-pass Split-K decode (SK=4) + 0-ULP repeat determinism
//        * Grouped Metal 4 NAX INT8 Prefill GEMM
//        * Deterministic cross-backend Golden Conformance Checksum (compare vs CUDA!)
//   2. Model-accurate SwiGLU kernel parity (act_mode = 0, 1, 2 vs utq_swiglu_act)
//   3. High-bitrate M5 Ultra Dense Linear benchmark (N=5120, K=5120, 2-pass SK + NAX I8)
//   4. Optional `--shard <layer.safetensors>`: live zero-copy mmap via utq_metal_runtime
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>
#include "../../include/utq_v1.h"
#include "utq_metal_runtime.h"

using namespace utq;

struct UtqPrepParams         { uint32_t K, M_tot, is_moe, su_shared; };
struct UtqDecodeParams       { uint32_t N, K, n_groups, B_actual, split_k, pad0, pad1, pad2; };
struct UtqSplitKReduceParams { uint32_t N, n_groups, B_actual, split_k; };
struct UtqExpertTile         { uint32_t expert, m_start, m_cnt, pad; };
struct UtqPrefillParams      { uint32_t N, K, M_tot, n_tiles; };
struct UtqSwigluParams       { uint32_t n, act_mode; float limit; float linear_beta; };
struct UtqTranscodeParams    { uint32_t n_groups_tot, pad0, pad1, pad2; };

static uint64_t fnv1a_bf16_digest(const float* y, size_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t b = f32_to_bf16_rne(y[i]);
        h ^= (b & 0xFFu);        h *= 0x100000001B3ull;
        h ^= ((b >> 8) & 0xFFu); h *= 0x100000001B3ull;
    }
    return h;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name) {
    NSString* ns = [NSString stringWithUTF8String:name.c_str()];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) { fprintf(stderr, "FATAL: Metal function '%s' not found!\n", name.c_str()); exit(2); }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "FATAL: PSO '%s' failed: %s\n", name.c_str(), [[err description] UTF8String]); exit(2); }
    return pso;
}

static id<MTLComputePipelineState> try_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name) {
    NSString* ns = [NSString stringWithUTF8String:name.c_str()];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) return nil;
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "FATAL: PSO '%s' failed: %s\n", name.c_str(), [[err description] UTF8String]); exit(2); }
    return pso;
}

static double bench_kernel(id<MTLCommandQueue> q, int warmup, int iters, void (^encode)(id<MTLComputeCommandEncoder>)) {
    for (int i = 0; i < warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    double best_us = 1e30;
    for (int r = 0; r < 5; ++r) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int i = 0; i < iters; ++i) encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double dt_us = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6 / double(iters);
            if (dt_us > 0.0 && dt_us < best_us) best_us = dt_us;
        }
    }
    return best_us;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string metallib_path = ".build/bin/utq_kernels.metallib";
        std::string shard_path = "";
        uint32_t shard_layer = 24;
        uint32_t shard_rate_x2 = 0;
        uint32_t shard_cb_id = 0xFFFFFFFFu;
        bool skip_bench = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--metallib" && i + 1 < argc) metallib_path = argv[++i];
            else if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
            else if (a == "--layer" && i + 1 < argc) shard_layer = uint32_t(atoi(argv[++i]));
            else if (a == "--rate-x2" && i + 1 < argc) shard_rate_x2 = uint32_t(atoi(argv[++i]));
            else if (a == "--codebook-id" && i + 1 < argc) shard_cb_id = uint32_t(atoi(argv[++i]));
            else if (a == "--skip-bench") skip_bench = true;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device!\n"); return 1; }
        printf("=== Apple Silicon Metal 4 UTQ v1 Verifier: %s ===\n", [[dev name] UTF8String]);

        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) { fprintf(stderr, "Failed loading metallib: %s\n", [[err description] UTF8String]); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        id<MTLComputePipelineState> pso_prep_bf16 = make_pso(dev, lib, "utq_prep_bf16_su");
        id<MTLComputePipelineState> pso_prep_i8   = make_pso(dev, lib, "utq_prep_i8_su");
        id<MTLComputePipelineState> pso_sk_red    = make_pso(dev, lib, "utq_splitk_reduce_f32");
        id<MTLComputePipelineState> pso_swiglu    = make_pso(dev, lib, "utq_swiglu_f32");

        // Prebuild all 3 canonical LUT buffers
        id<MTLBuffer> b_lut_f16[3], b_lut_i8[3];
        int8_t host_lut_i8[3][1024];
        uint16_t host_lut_f16[3][1024];
        for (uint32_t cid = 0; cid <= 2; ++cid) {
            build_signed_luts(cid, host_lut_i8[cid], host_lut_f16[cid]);
            uint32_t full = codebook_full_size(cid);
            b_lut_i8[cid]  = [dev newBufferWithBytes:host_lut_i8[cid]  length:full     options:MTLResourceStorageModeShared];
            b_lut_f16[cid] = [dev newBufferWithBytes:host_lut_f16[cid] length:full * 2 options:MTLResourceStorageModeShared];
        }

        // ====================================================================
        // PART 1: EXACT FP64 PARITY + PINNED GOLDEN CONFORMANCE MATRIX (24 CONFIGS)
        // ====================================================================
        printf("\n--- Part 1: Exact FP64 Parity & Pinned Golden Conformance Vectors (mul=0x%08X, lsb_ring) ---\n", MUL_CONST);
        struct Case { uint32_t cb; uint32_t r; const char* tag; uint64_t expected_golden; };
        Case cases[] = {
            {0, 4,  "cb0_wrl128  2.0b", 0x555a29a69c18f375ull},
            {0, 5,  "cb0_wrl128  2.5b", 0x3153957efb46f778ull},
            {0, 6,  "cb0_wrl128  3.0b", 0xd9267febe42b3f5eull},
            {0, 7,  "cb0_wrl128  3.5b", 0xeae738fca1e58ac4ull},
            {1, 8,  "cb1_wrl512  4.0b", 0x9ae00e2edb7ec878ull},
            {1, 9,  "cb1_wrl512  4.5b", 0xcb95d302bfe5771dull},
            {1, 10, "cb1_wrl512  5.0b", 0x889da6a91de0085full},
            {1, 11, "cb1_wrl512  5.5b", 0xa3973ab6edbd19a4ull},
            {1, 12, "cb1_wrl512  6.0b", 0x4d3b114d583638d4ull},
            {2, 8,  "cb2_wrl1024 4.0b", 0x5560d6836b99bed6ull},
            {2, 9,  "cb2_wrl1024 4.5b", 0x7b310bfb4284dc97ull},
            {2, 10, "cb2_wrl1024 5.0b", 0x9eba20d38437ebe2ull},
            {2, 11, "cb2_wrl1024 5.5b", 0x69b90214ebb86be6ull},
            {2, 12, "cb2_wrl1024 6.0b", 0x2f604dced4f003baull},
            {0, 3,  "cb0_wrl128  1.5b", 0x117a4c844490320aull},
            {0, 2,  "cb0_wrl128  1.0b", 0x2bc750e308c66693ull},
            {1, 13, "cb1 6.5b", 0xc088d21e360f5efdull},
            {1, 14, "cb1 7.0b", 0xababaa054046cd42ull},
            {1, 15, "cb1 7.5b", 0xaf76b2b23ba305beull},
            {1, 16, "cb1 8.0b", 0xd9577537e01df005ull},
            {2, 13, "cb2 6.5b", 0x81242d39a4be1388ull},
            {2, 14, "cb2 7.0b", 0x4cee078cc577a22bull},
            {2, 15, "cb2 7.5b", 0x2a5b65d77944f31eull},
            {2, 16, "cb2 8.0b", 0x051f5880bc6e5728ull},
        };
        const uint32_t N = 256, K = 512, M_pre = 32, SK = 4;
        uint32_t rng = 0x55545131u; // "UTQ1" fixed cross-backend conformance seed!
        auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
        auto next_f32 = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f; };

        std::vector<float> X(M_pre * K), s_row(N);
        std::vector<uint32_t> su(K / 32);
        for (auto& v : X) v = next_f32();
        for (auto& v : s_row) v = 0.05f + 0.1f * fabsf(next_f32());
        for (auto& v : su) v = next_u32();

        id<MTLBuffer> b_X    = [dev newBufferWithBytes:X.data()     length:X.size()*4     options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sr   = [dev newBufferWithBytes:s_row.data() length:s_row.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_su   = [dev newBufferWithBytes:su.data()    length:su.size()*4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Xrot = [dev newBufferWithLength:M_pre*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Qi8  = [dev newBufferWithLength:M_pre*K   options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Sblk = [dev newBufferWithLength:M_pre*(K/128)*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Ydec = [dev newBufferWithLength:N*4      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Part = [dev newBufferWithLength:SK*N*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Ysk1 = [dev newBufferWithLength:N*4      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Ysk2 = [dev newBufferWithLength:N*4      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Ypre = [dev newBufferWithLength:M_pre*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Yp64 = [dev newBufferWithLength:M_pre*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Ylm  = [dev newBufferWithLength:N*4      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_YlmP = [dev newBufferWithLength:M_pre*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Ylm6 = [dev newBufferWithLength:M_pre*N*4 options:MTLResourceStorageModeShared];
        uint32_t zero_e = 0;
        id<MTLBuffer> b_eid  = [dev newBufferWithBytes:&zero_e length:4 options:MTLResourceStorageModeShared];
        UtqExpertTile tile0  = {0, 0, M_pre, 0};
        id<MTLBuffer> b_tile = [dev newBufferWithBytes:&tile0 length:sizeof(tile0) options:MTLResourceStorageModeShared];

        // Run prep once (shared s_u = 1)
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            UtqPrepParams pp = {K, M_pre, 0u, 1u};
            [enc setComputePipelineState:pso_prep_bf16];
            [enc setBuffer:b_X offset:0 atIndex:0]; [enc setBuffer:b_su offset:0 atIndex:1];
            [enc setBuffer:b_eid offset:0 atIndex:2]; [enc setBuffer:b_Xrot offset:0 atIndex:3];
            [enc setBytes:&pp length:sizeof(pp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(K/128, (M_pre+3)/4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_prep_i8];
            [enc setBuffer:b_X offset:0 atIndex:0]; [enc setBuffer:b_su offset:0 atIndex:1];
            [enc setBuffer:b_eid offset:0 atIndex:2]; [enc setBuffer:b_Qi8 offset:0 atIndex:3];
            [enc setBuffer:b_Sblk offset:0 atIndex:4]; [enc setBytes:&pp length:sizeof(pp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(K/128, (M_pre+3)/4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        for (auto& c : cases) {
            const uint32_t nwords = 4u * c.r;
            std::vector<uint32_t> W((N / 32) * (K / 8) * nwords);
            for (auto& w : W) w = next_u32();
            id<MTLBuffer> b_W = [dev newBufferWithBytes:W.data() length:W.size()*4 options:MTLResourceStorageModeShared];

            std::vector<double> ref0(N);
            ref_matvec_f64(W.data(), s_row.data(), su.data(), host_lut_i8[c.cb], c.cb, c.r, N, K, X.data(), ref0.data());

            id<MTLComputePipelineState> pso_dec    = make_pso(dev, lib, "utq_dec_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r) + "_b1");
            id<MTLComputePipelineState> pso_dec_sk = make_pso(dev, lib, "utq_dec_sk_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r) + "_b1");
            id<MTLComputePipelineState> pso_pre    = try_make_pso(dev, lib, "utq_pre_i8_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r));
            id<MTLComputePipelineState> pso_pre64  = try_make_pso(dev, lib, "utq_pre_i8_t64_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r));
            id<MTLComputePipelineState> pso_xc     = make_pso(dev, lib, "utq_transcode_v1_to_lm_r" + std::to_string(c.r));
            id<MTLComputePipelineState> pso_dec_lm = make_pso(dev, lib, "utq_dec_lm_sk_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r) + "_b1");
            id<MTLComputePipelineState> pso_pre_lm = try_make_pso(dev, lib, "utq_pre_i8_lm_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r));
            id<MTLComputePipelineState> pso_p64_lm = try_make_pso(dev, lib, "utq_pre_i8_t64_lm_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r));
            id<MTLBuffer> b_Wlm = [dev newBufferWithBytes:W.data() length:W.size()*4 options:MTLResourceStorageModeShared];

            auto run_sk = [&](id<MTLBuffer> out_buf) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                UtqDecodeParams dp_sk = {N, K, 1, 1, SK, 0, 0, 0};
                [enc setComputePipelineState:pso_dec_sk];
                [enc setBuffer:b_W offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                [enc setBuffer:b_Xrot offset:0 atIndex:2]; [enc setBuffer:b_eid offset:0 atIndex:3];
                [enc setBuffer:b_Part offset:0 atIndex:4]; [enc setBuffer:b_lut_f16[c.cb] offset:0 atIndex:5];
                [enc setBytes:&dp_sk length:sizeof(dp_sk) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N/32, 1, SK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                UtqSplitKReduceParams srp = {N, 1, 1, SK};
                [enc setComputePipelineState:pso_sk_red];
                [enc setBuffer:b_Part offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                [enc setBuffer:b_eid offset:0 atIndex:2]; [enc setBuffer:out_buf offset:0 atIndex:3];
                [enc setBytes:&srp length:sizeof(srp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            };

            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                UtqDecodeParams dp = {N, K, 1, 1, 1, 0, 0, 0};
                [enc setComputePipelineState:pso_dec];
                [enc setBuffer:b_W offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                [enc setBuffer:b_Xrot offset:0 atIndex:2]; [enc setBuffer:b_eid offset:0 atIndex:3];
                [enc setBuffer:b_Ydec offset:0 atIndex:4]; [enc setBuffer:b_lut_f16[c.cb] offset:0 atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N/32 + 3)/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (pso_pre != nil) {
                    UtqPrefillParams prp = {N, K, M_pre, 1};
                    [enc setComputePipelineState:pso_pre];
                    [enc setBuffer:b_W offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                    [enc setBuffer:b_Qi8 offset:0 atIndex:2]; [enc setBuffer:b_Sblk offset:0 atIndex:3];
                    [enc setBuffer:b_tile offset:0 atIndex:4]; [enc setBuffer:b_Ypre offset:0 atIndex:5];
                    [enc setBuffer:b_lut_i8[c.cb] offset:0 atIndex:6]; [enc setBytes:&prp length:sizeof(prp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(N/32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (pso_pre64 != nil) {
                    UtqPrefillParams prp = {N, K, M_pre, 1};
                    [enc setComputePipelineState:pso_pre64];
                    [enc setBuffer:b_W offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                    [enc setBuffer:b_Qi8 offset:0 atIndex:2]; [enc setBuffer:b_Sblk offset:0 atIndex:3];
                    [enc setBuffer:b_tile offset:0 atIndex:4]; [enc setBuffer:b_Yp64 offset:0 atIndex:5];
                    [enc setBuffer:b_lut_i8[c.cb] offset:0 atIndex:6]; [enc setBytes:&prp length:sizeof(prp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            run_sk(b_Ysk1);
            run_sk(b_Ysk2);
            // Transcode v1 -> lane-major in-place on b_Wlm and verify 0-ULP bit-exactness vs v1!
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                UtqTranscodeParams xp = {(N / 32u) * (K / 64u), 0u, 0u, 0u};
                [enc setComputePipelineState:pso_xc];
                [enc setBuffer:b_Wlm offset:0 atIndex:0];
                [enc setBytes:&xp length:sizeof(xp) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(xp.n_groups_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                UtqDecodeParams dp_lm = {N, K, 1, 1, SK, 0, 0, 0};
                [enc setComputePipelineState:pso_dec_lm];
                [enc setBuffer:b_Wlm offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                [enc setBuffer:b_Xrot offset:0 atIndex:2]; [enc setBuffer:b_eid offset:0 atIndex:3];
                [enc setBuffer:b_Part offset:0 atIndex:4]; [enc setBuffer:b_lut_f16[c.cb] offset:0 atIndex:5];
                [enc setBytes:&dp_lm length:sizeof(dp_lm) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N/32, 1, SK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                UtqSplitKReduceParams srp = {N, 1, 1, SK};
                [enc setComputePipelineState:pso_sk_red];
                [enc setBuffer:b_Part offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                [enc setBuffer:b_eid offset:0 atIndex:2]; [enc setBuffer:b_Ylm offset:0 atIndex:3];
                [enc setBytes:&srp length:sizeof(srp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (pso_pre_lm != nil) {
                    UtqPrefillParams prp = {N, K, M_pre, 1};
                    [enc setComputePipelineState:pso_pre_lm];
                    [enc setBuffer:b_Wlm offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                    [enc setBuffer:b_Qi8 offset:0 atIndex:2]; [enc setBuffer:b_Sblk offset:0 atIndex:3];
                    [enc setBuffer:b_tile offset:0 atIndex:4]; [enc setBuffer:b_YlmP offset:0 atIndex:5];
                    [enc setBuffer:b_lut_i8[c.cb] offset:0 atIndex:6]; [enc setBytes:&prp length:sizeof(prp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(N/32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (pso_p64_lm != nil) {
                    UtqPrefillParams prp = {N, K, M_pre, 1};
                    [enc setComputePipelineState:pso_p64_lm];
                    [enc setBuffer:b_Wlm offset:0 atIndex:0]; [enc setBuffer:b_sr offset:0 atIndex:1];
                    [enc setBuffer:b_Qi8 offset:0 atIndex:2]; [enc setBuffer:b_Sblk offset:0 atIndex:3];
                    [enc setBuffer:b_tile offset:0 atIndex:4]; [enc setBuffer:b_Ylm6 offset:0 atIndex:5];
                    [enc setBuffer:b_lut_i8[c.cb] offset:0 atIndex:6]; [enc setBytes:&prp length:sizeof(prp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            const float* ydec = (const float*)[b_Ydec contents];
            const float* ysk1 = (const float*)[b_Ysk1 contents];
            const float* ysk2 = (const float*)[b_Ysk2 contents];
            const float* ypre = (const float*)[b_Ypre contents];
            const float* yp64 = (const float*)[b_Yp64 contents];
            const float* ylm  = (const float*)[b_Ylm  contents];
            const float* ylmP = (const float*)[b_YlmP contents];
            const float* ylm6 = (const float*)[b_Ylm6 contents];
            bool det_ok = (memcmp(ysk1, ysk2, N * sizeof(float)) == 0);
            bool lm_dec_exact = (memcmp(ysk1, ylm, N * sizeof(float)) == 0);
            bool lm_pre_exact = (pso_pre_lm == nil) || (memcmp(ypre, ylmP, size_t(M_pre) * N * sizeof(float)) == 0);
            bool lm_p64_exact = (pso_p64_lm == nil) || (memcmp(yp64, ylm6, size_t(M_pre) * N * sizeof(float)) == 0);
            bool lm_ok = lm_dec_exact && lm_pre_exact && lm_p64_exact;
            double ed = 0, esk = 0, en = 0;
            for (uint32_t i = 0; i < N; ++i) {
                double dd  = ydec[i] - ref0[i]; ed  += dd * dd;
                double dsk = ysk1[i] - ref0[i]; esk += dsk * dsk;
                en += ref0[i] * ref0[i];
            }
            double rel_dec = sqrt(ed / en), rel_sk = sqrt(esk / en), rel_pre = 0.0;
            bool pre_ok = true;
            if (pso_pre != nil) {
                // Verify ALL M_pre=32 prefill rows against exact FP64 reference (not just row 0!)
                double ep_all = 0, ep64_all = 0, en_all = 0;
                std::vector<double> ref_m(N);
                for (uint32_t m = 0; m < M_pre; ++m) {
                    ref_matvec_f64(W.data(), s_row.data(), su.data(), host_lut_i8[c.cb], c.cb, c.r, N, K, X.data() + size_t(m) * K, ref_m.data());
                    const float* ypre_m = ypre + size_t(m) * N;
                    const float* yp64_m = yp64 + size_t(m) * N;
                    for (uint32_t i = 0; i < N; ++i) {
                        double dpr = ypre_m[i] - ref_m[i];
                        ep_all += dpr * dpr;
                        if (pso_pre64 != nil) {
                            double dp64 = yp64_m[i] - ref_m[i];
                            ep64_all += dp64 * dp64;
                        }
                        en_all += ref_m[i] * ref_m[i];
                    }
                }
                rel_pre = sqrt(ep_all / en_all);
                double rel_p64 = (pso_pre64 != nil) ? sqrt(ep64_all / en_all) : 0.0;
                pre_ok = (rel_pre < 1.2e-2) && (pso_pre64 == nil || rel_p64 < 1.2e-2);
            }
            const uint64_t dec_bf16_hash = fnv1a_bf16_digest(ydec, N);
            const uint64_t sk_bf16_hash  = fnv1a_bf16_digest(ysk1, N);
            bool golden_ok = dec_bf16_hash == c.expected_golden && sk_bf16_hash == c.expected_golden;
            // BF16 X_rot has ~0.002-0.003 rel RMS error (vs 0.0005 for FP16), zero overflow!
            bool ok = (rel_dec < 5e-3 && rel_sk < 5e-3 && pre_ok && det_ok && golden_ok && lm_ok);
            if (pso_pre != nil) {
                printf("  [%s] %-18s | dec=%.2e sk4=%.2e (det=%d lm0ulp=%d/%d/%d) | pre_I8(32r)=%.2e | golden_bf16=0x%016llx\n",
                       ok ? "PASS" : "FAIL", c.tag, rel_dec, rel_sk, int(det_ok),
                       int(lm_dec_exact), int(lm_pre_exact), int(lm_p64_exact), rel_pre,
                       (unsigned long long)dec_bf16_hash);
            } else {
                printf("  [%s] %-18s | dec=%.2e sk4=%.2e (det=%d lm0ulp=%d) | pre_I8=N/A(MSL3.2) | golden_bf16=0x%016llx\n",
                       ok ? "PASS" : "FAIL", c.tag, rel_dec, rel_sk, int(det_ok), int(lm_dec_exact),
                       (unsigned long long)dec_bf16_hash);
            }
            if (!ok) return 3;
        }

        // ====================================================================
        // PART 1b: METAL 4 NAX t64-vs-t32 EXACT PARITY
        //   >8 tiles (GRP=8 swizzle + tail), m_cnt={64,33,1,...}, odd N/32, multi-expert
        // ====================================================================
        {
            id<MTLComputePipelineState> probe64 = try_make_pso(dev, lib, "utq_pre_i8_t64_cb0_r5");
            if (probe64 != nil) {
                printf("\n--- Part 1b: Metal 4 NAX t64-vs-t32 Parity (>8 tiles, m_cnt={64,33,1}, odd N/32, E=4) ---\n");
                const uint32_t TE = 4u, TN = 288u, TK = 512u; // TN/32 = 9 (odd!) -> tests !rt_valid & edge store
                const uint32_t t64_mcnts[10] = {64u, 33u, 1u, 64u, 32u, 17u, 64u, 33u, 1u, 64u};
                const uint32_t t64_exps[10]  = { 0u,  1u, 2u,  3u,  0u,  1u,  2u,  3u, 0u,  1u};
                std::vector<UtqExpertTile> t64_tiles, t32_tiles;
                uint32_t TM = 0u;
                for (uint32_t ti = 0u; ti < 10u; ++ti) {
                    const uint32_t e = t64_exps[ti], c = t64_mcnts[ti];
                    t64_tiles.push_back({e, TM, c, 0u});
                    uint32_t rem = c, pos = TM;
                    while (rem > 0u) {
                        const uint32_t sub = std::min<uint32_t>(rem, 32u);
                        t32_tiles.push_back({e, pos, sub, 0u});
                        pos += sub;
                        rem -= sub;
                    }
                    TM += c;
                }
                std::vector<float> tX(size_t(TM) * TK), tSr(size_t(TE) * TN);
                std::vector<uint32_t> tSu(TK / 32u), tEid(TM, 0u);
                for (auto& v : tX)  v = next_f32();
                for (auto& v : tSr) v = 0.05f + 0.1f * fabsf(next_f32());
                for (auto& v : tSu) v = next_u32();
                for (const auto& tl : t64_tiles) {
                    for (uint32_t r = 0u; r < tl.m_cnt; ++r) tEid[tl.m_start + r] = tl.expert;
                }
                id<MTLBuffer> b_tX    = [dev newBufferWithBytes:tX.data() length:tX.size()*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tSr   = [dev newBufferWithBytes:tSr.data() length:tSr.size()*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tSu   = [dev newBufferWithBytes:tSu.data() length:tSu.size()*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tEid  = [dev newBufferWithBytes:tEid.data() length:tEid.size()*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tQi8  = [dev newBufferWithLength:size_t(TM)*TK options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tSblk = [dev newBufferWithLength:size_t(TM)*(TK/128u)*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_t32   = [dev newBufferWithBytes:t32_tiles.data() length:t32_tiles.size()*sizeof(UtqExpertTile) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_t64   = [dev newBufferWithBytes:t64_tiles.data() length:t64_tiles.size()*sizeof(UtqExpertTile) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tY32  = [dev newBufferWithLength:size_t(TM)*TN*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tY64  = [dev newBufferWithLength:size_t(TM)*TN*4 options:MTLResourceStorageModeShared];

                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    UtqPrepParams pp = {TK, TM, 1u, 1u};
                    [enc setComputePipelineState:pso_prep_i8];
                    [enc setBuffer:b_tX offset:0 atIndex:0]; [enc setBuffer:b_tSu offset:0 atIndex:1];
                    [enc setBuffer:b_tEid offset:0 atIndex:2]; [enc setBuffer:b_tQi8 offset:0 atIndex:3];
                    [enc setBuffer:b_tSblk offset:0 atIndex:4]; [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(TK/128u, (TM+3u)/4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                struct T64Case { uint32_t cb, r; const char* tag; };
                T64Case t64_cases[] = {
                    {0u, 5u, "cb0_wrl128  2.5b"},
                    {2u, 8u, "cb2_wrl1024 4.0b"},
                };
                for (const auto& tc : t64_cases) {
                    const uint32_t nwords = 4u * tc.r;
                    std::vector<uint32_t> tW(size_t(TE) * (TN / 32u) * (TK / 8u) * nwords);
                    for (auto& w : tW) w = next_u32();
                    id<MTLBuffer> b_tW = [dev newBufferWithBytes:tW.data() length:tW.size()*4 options:MTLResourceStorageModeShared];

                    // Pre-poison outputs with NaN so any skipped swizzle/edge store fails immediately!
                    float* p32 = (float*)[b_tY32 contents];
                    float* p64 = (float*)[b_tY64 contents];
                    for (size_t i = 0; i < size_t(TM) * TN; ++i) { p32[i] = NAN; p64[i] = NAN; }

                    id<MTLComputePipelineState> p_32 = make_pso(dev, lib, "utq_pre_i8_cb" + std::to_string(tc.cb) + "_r" + std::to_string(tc.r));
                    id<MTLComputePipelineState> p_64 = make_pso(dev, lib, "utq_pre_i8_t64_cb" + std::to_string(tc.cb) + "_r" + std::to_string(tc.r));

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    UtqPrefillParams pr32 = {TN, TK, TM, uint32_t(t32_tiles.size())};
                    [enc setComputePipelineState:p_32];
                    [enc setBuffer:b_tW offset:0 atIndex:0]; [enc setBuffer:b_tSr offset:0 atIndex:1];
                    [enc setBuffer:b_tQi8 offset:0 atIndex:2]; [enc setBuffer:b_tSblk offset:0 atIndex:3];
                    [enc setBuffer:b_t32 offset:0 atIndex:4]; [enc setBuffer:b_tY32 offset:0 atIndex:5];
                    [enc setBuffer:b_lut_i8[tc.cb] offset:0 atIndex:6]; [enc setBytes:&pr32 length:sizeof(pr32) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(TN/32u, uint32_t(t32_tiles.size()), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    UtqPrefillParams pr64 = {TN, TK, TM, uint32_t(t64_tiles.size())};
                    [enc setComputePipelineState:p_64];
                    [enc setBuffer:b_tW offset:0 atIndex:0]; [enc setBuffer:b_tSr offset:0 atIndex:1];
                    [enc setBuffer:b_tQi8 offset:0 atIndex:2]; [enc setBuffer:b_tSblk offset:0 atIndex:3];
                    [enc setBuffer:b_t64 offset:0 atIndex:4]; [enc setBuffer:b_tY64 offset:0 atIndex:5];
                    [enc setBuffer:b_lut_i8[tc.cb] offset:0 atIndex:6]; [enc setBytes:&pr64 length:sizeof(pr64) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((TN + 63u)/64u, uint32_t(t64_tiles.size()), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    double max_abs = 0.0;
                    uint64_t bit_diff = 0, non_fin = 0;
                    for (size_t i = 0; i < size_t(TM) * TN; ++i) {
                        if (!std::isfinite(p32[i]) || !std::isfinite(p64[i])) { ++non_fin; continue; }
                        double d = fabs(double(p64[i]) - double(p32[i]));
                        if (d > max_abs) max_abs = d;
                        uint32_t b0 = 0, b1 = 0;
                        memcpy(&b0, &p32[i], 4);
                        memcpy(&b1, &p64[i], 4);
                        if (b0 != b1) ++bit_diff;
                    }
                    bool tok = (non_fin == 0 && bit_diff == 0 && max_abs < 1e-5);
                    printf("  [%s] %-18s | tiles64=%zu tiles32=%zu M=%u N=%u | max_abs=%.2e | bit_diff=%llu | non_fin=%llu\n",
                           tok ? "PASS" : "FAIL", tc.tag, t64_tiles.size(), t32_tiles.size(), TM, TN,
                           max_abs, (unsigned long long)bit_diff, (unsigned long long)non_fin);
                    if (!tok) return 3;
                }
            }
        }

        // ====================================================================
        // PART 2: MODEL-ACCURATE SwiGLU / SiTU-GLU PARITY (act_mode = 0, 1, 2, 3)
        // ====================================================================
        printf("\n--- Part 2: Model-Accurate SwiGLU / SiTU-GLU Parity (act_mode 0, 1, 2, 3) ---\n");
        {
            const uint32_t SN = 4096;
            std::vector<float> G(SN), U(SN);
            for (uint32_t i = 0; i < SN; ++i) {
                G[i] = 15.0f * next_f32(); // exercise clamp limits (e.g. > 10.0)
                U[i] = 15.0f * next_f32();
            }
            id<MTLBuffer> b_G = [dev newBufferWithBytes:G.data() length:SN*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_U = [dev newBufferWithBytes:U.data() length:SN*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_O = [dev newBufferWithLength:SN*4 options:MTLResourceStorageModeShared];
            struct SwCase { uint32_t mode; float lim; float lin_beta; const char* name; };
            SwCase swcases[] = {
                {0u, 0.0f,  0.0f,  "ACT_SWIGLU         (Qwen/Llama)"},
                {1u, 10.0f, 0.0f,  "ACT_SWIGLU_CLAMPED (DS4.1 lim=10)"},
                {2u, 7.0f,  0.0f,  "ACT_SWIGLU_GPTOSS  (GPT-OSS lim=7)"},
                {3u, 4.0f,  25.0f, "ACT_SITU           (Kimi-K3.1 b=4,25)"},
            };
            for (auto& sc : swcases) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                UtqSwigluParams sp = {SN, sc.mode, sc.lim, sc.lin_beta};
                [enc setComputePipelineState:pso_swiglu];
                [enc setBuffer:b_G offset:0 atIndex:0]; [enc setBuffer:b_U offset:0 atIndex:1];
                [enc setBuffer:b_O offset:0 atIndex:2]; [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((SN + 255u)/256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const float* out = (const float*)[b_O contents];
                double max_abs = 0.0;
                uint32_t ulp_gt1 = 0;
                for (uint32_t i = 0; i < SN; ++i) {
                    float ref = utq_swiglu_act(G[i], U[i], sc.mode, sc.lim, sc.lin_beta);
                    double d = fabs(double(out[i]) - double(ref));
                    if (d > max_abs) max_abs = d;
                    if (sc.mode != 0u) {
                        uint16_t b0 = f32_to_bf16_rne(out[i]), b1 = f32_to_bf16_rne(ref);
                        if (abs(int(b0) - int(b1)) > 1) ++ulp_gt1;
                    }
                }
                bool ok = (sc.mode == 0u) ? (max_abs < 2e-5) : (ulp_gt1 == 0);
                printf("  [%s] %-38s | max_abs=%.2e | bf16_diff>1ulp=%u\n", ok ? "PASS" : "FAIL", sc.name, max_abs, ulp_gt1);
                if (!ok) return 4;
            }
        }

        // ====================================================================
        // PART 2b: PER-PROJECTION MIXED-RATE / MIXED-CODEBOOK RUNTIME PARITY
        //   gate=2.5b (cb0), up=3.0b (cb0), down=4.0b (cb2) in ONE shard!
        // ====================================================================
        printf("\n--- Part 2b: Metal Runtime Per-Projection Mixed-Rate Parity (gate=2.5b/cb0, up=3.0b/cb0, down=4.0b/cb2) ---\n");
        {
            const uint32_t ME = 4, MH = 256, MI = 128, MTOK = 4, MTOPK = 2;
            const uint32_t rg = 5, cbg = 0, ru = 6, cbu = 0, rd = 8, cbd = 2;
            const uint32_t nwg = 4 * rg, nwu = 4 * ru, nwd = 4 * rd;
            std::vector<uint32_t> tw_g(ME * (MI / 32) * (MH / 8) * nwg);
            std::vector<uint32_t> tw_u(ME * (MI / 32) * (MH / 8) * nwu);
            std::vector<uint32_t> tw_d(ME * (MH / 32) * (MI / 8) * nwd);
            std::vector<float> sr_g(ME * MI), sr_u(ME * MI), sr_d(ME * MH);
            std::vector<uint32_t> su_gu(MH / 32), su_dn(MI / 32);
            for (auto& w : tw_g) w = next_u32();
            for (auto& w : tw_u) w = next_u32();
            for (auto& w : tw_d) w = next_u32();
            for (auto& v : sr_g) v = 0.05f + 0.08f * fabsf(next_f32());
            for (auto& v : sr_u) v = 0.05f + 0.08f * fabsf(next_f32());
            for (auto& v : sr_d) v = 0.05f + 0.08f * fabsf(next_f32());
            for (auto& v : su_gu) v = next_u32();
            for (auto& v : su_dn) v = next_u32();

            // Write minimal 16 KB-aligned mixed-projection safetensors shard to NSTemporaryDirectory
            std::string tmp_path = std::string([NSTemporaryDirectory() UTF8String]) + "utq_mixed_proj_test_" + std::to_string(getpid()) + ".safetensors";
            std::string pfx_g = "model.layers.0.mlp.experts.gate_proj";
            std::string pfx_u = "model.layers.0.mlp.experts.up_proj";
            std::string pfx_d = "model.layers.0.mlp.experts.down_proj";

            struct BinItem { std::string name, dtype, shape; const void* ptr; size_t bytes; };
            std::vector<BinItem> items = {
                {pfx_g + ".trellis", "U32", "[" + std::to_string(ME) + "," + std::to_string(MI/32) + "," + std::to_string(MH/8) + "," + std::to_string(nwg) + "]", tw_g.data(), tw_g.size() * 4},
                {pfx_u + ".trellis", "U32", "[" + std::to_string(ME) + "," + std::to_string(MI/32) + "," + std::to_string(MH/8) + "," + std::to_string(nwu) + "]", tw_u.data(), tw_u.size() * 4},
                {pfx_d + ".trellis", "U32", "[" + std::to_string(ME) + "," + std::to_string(MH/32) + "," + std::to_string(MI/8) + "," + std::to_string(nwd) + "]", tw_d.data(), tw_d.size() * 4},
                {pfx_g + ".scales",  "F32", "[" + std::to_string(ME) + "," + std::to_string(MI) + "]", sr_g.data(), sr_g.size() * 4},
                {pfx_u + ".scales",  "F32", "[" + std::to_string(ME) + "," + std::to_string(MI) + "]", sr_u.data(), sr_u.size() * 4},
                {pfx_d + ".scales",  "F32", "[" + std::to_string(ME) + "," + std::to_string(MH) + "]", sr_d.data(), sr_d.size() * 4},
                {pfx_g + ".signs",   "U32", "[" + std::to_string(MH/32) + "]", su_gu.data(), su_gu.size() * 4},
                {pfx_d + ".signs",   "U32", "[" + std::to_string(MI/32) + "]", su_dn.data(), su_dn.size() * 4},
            };
            std::string cb_map_esc = "{\\\"" + pfx_g + "\\\":0,\\\"" + pfx_u + "\\\":0,\\\"" + pfx_d + "\\\":2}";
            std::string rm_map_esc = "{\\\"" + pfx_g + "\\\":5,\\\"" + pfx_u + "\\\":6,\\\"" + pfx_d + "\\\":8}";
            std::string su_al_esc  = "{\\\"" + pfx_u + "\\\":\\\"" + pfx_g + ".signs\\\"}";
            std::string hdr = "{\"__metadata__\":{\"format\":\"utq.v1\",\"min_reader_version\":\"1\",\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\","
                              "\"bpw_x2_map_json\":\"" + rm_map_esc + "\",\"codebook_map_json\":\"" + cb_map_esc + "\","
                              "\"signs_alias_json\":\"" + su_al_esc + "\"}";
            size_t off = 0;
            for (const auto& it : items) {
                hdr += ",\"" + it.name + "\":{\"dtype\":\"" + it.dtype + "\",\"shape\":" + it.shape +
                       ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + it.bytes) + "]}";
                off += it.bytes;
            }
            hdr += "}";
            size_t rem = (8u + hdr.size()) % ALIGN_BYTES;
            size_t pad = (ALIGN_BYTES - rem) % ALIGN_BYTES;
            hdr.append(pad, ' ');
            FILE* fp = fopen(tmp_path.c_str(), "wb");
            if (!fp) { fprintf(stderr, "Failed writing temp mixed shard\n"); return 4; }
            uint64_t hl = uint64_t(hdr.size());
            fwrite(&hl, 8, 1, fp);
            fwrite(hdr.data(), 1, hdr.size(), fp);
            for (const auto& it : items) fwrite(it.ptr, 1, it.bytes, fp);
            fclose(fp);

            char ebuf[256] = {};
            UtqMetalCtx* mctx = utq_metal_init(metallib_path.c_str(), ebuf, sizeof(ebuf));
            if (!mctx || utq_metal_load_moe_shard(mctx, 0, tmp_path.c_str(), 0, 0xFFFFFFFFu, ebuf, sizeof(ebuf)) != 0) {
                fprintf(stderr, "Mixed-proj load failed: %s\n", ebuf);
                unlink(tmp_path.c_str());
                if (mctx) utq_metal_destroy(mctx);
                return 4;
            }

            std::vector<float> mx(MTOK * MH), my_dec(MTOK * MH), my_pre(MTOK * MH);
            std::vector<uint32_t> meid = {0, 2, 1, 3, 2, 0, 3, 1};
            std::vector<float> mwt = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.8f, 0.2f};
            for (auto& v : mx) v = 0.5f * next_f32();

            double us_d = 0, us_p = 0;
            int rc_d = utq_metal_moe_forward_f32(mctx, 0, mx.data(), meid.data(), mwt.data(), MTOK, MTOPK, 0, 0, 0.0f, my_dec.data(), &us_d);
            int rc_p = utq_metal_moe_forward_f32(mctx, 0, mx.data(), meid.data(), mwt.data(), MTOK, MTOPK, 1, 0, 0.0f, my_pre.data(), &us_p);
            utq_metal_destroy(mctx);
            unlink(tmp_path.c_str());
            if (rc_d != 0 || rc_p != 0) {
                fprintf(stderr, "Mixed-proj forward failed rc_d=%d rc_p=%d\n", rc_d, rc_p);
                return 4;
            }

            // Exact FP64 CPU reference for full MoE layer with mixed (gate=r5/cb0, up=r6/cb0, down=r8/cb2)
            std::vector<double> mref(MTOK * MH, 0.0);
            const size_t eg_stride = size_t(MI / 32) * (MH / 8) * nwg;
            const size_t eu_stride = size_t(MI / 32) * (MH / 8) * nwu;
            const size_t ed_stride = size_t(MH / 32) * (MI / 8) * nwd;
            for (uint32_t t = 0; t < MTOK; ++t) {
                for (uint32_t k = 0; k < MTOPK; ++k) {
                    const uint32_t e = meid[t * MTOPK + k];
                    const double w = mwt[t * MTOPK + k];
                    std::vector<double> g_out(MI), u_out(MI), d_out(MH);
                    ref_matvec_f64(tw_g.data() + e * eg_stride, sr_g.data() + e * MI, su_gu.data(), host_lut_i8[cbg], cbg, rg, MI, MH, mx.data() + t * MH, g_out.data());
                    ref_matvec_f64(tw_u.data() + e * eu_stride, sr_u.data() + e * MI, su_gu.data(), host_lut_i8[cbu], cbu, ru, MI, MH, mx.data() + t * MH, u_out.data());
                    std::vector<float> act(MI);
                    for (uint32_t i = 0; i < MI; ++i) act[i] = utq_swiglu_act(float(g_out[i]), float(u_out[i]), 0u, 0.0f);
                    ref_matvec_f64(tw_d.data() + e * ed_stride, sr_d.data() + e * MH, su_dn.data(), host_lut_i8[cbd], cbd, rd, MH, MI, act.data(), d_out.data());
                    for (uint32_t h = 0; h < MH; ++h) mref[t * MH + h] += w * d_out[h];
                }
            }
            double ed_err = 0, ep_err = 0, en_ref = 0;
            for (size_t i = 0; i < MTOK * MH; ++i) {
                double dd = my_dec[i] - mref[i], dp = my_pre[i] - mref[i];
                ed_err += dd * dd; ep_err += dp * dp; en_ref += mref[i] * mref[i];
            }
            double rel_d = sqrt(ed_err / en_ref), rel_p = sqrt(ep_err / en_ref);
            bool mok = (rel_d < 6e-3 && rel_p < 2e-2);
            printf("  [%s] Mixed-proj MoE (2.5b/cb0 + 3.0b/cb0 + 4.0b/cb2) | dec=%.2e (%.1f us) | pre_I8=%.2e (%.1f us)\n",
                   mok ? "PASS" : "FAIL", rel_d, us_d, rel_p, us_p);
            if (!mok) return 4;
        }

        // ====================================================================
        // PART 3: HIGH-BITRATE DENSE BENCHMARK (N=5120, K=5120, 2-pass SK)
        // ====================================================================
        if (!skip_bench) {
            printf("\n--- Part 3: M5 Ultra Dense Linear Speed (N=5120, K=5120, 2-pass deterministic SK=8 + NAX-I8) ---\n");
            const uint32_t DN = 5120, DK = 5120, DM = 1024, DSK = 8;
            id<MTLBuffer> b_dXrot = [dev newBufferWithLength:DM * DK * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dQi8  = [dev newBufferWithLength:DM * DK options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dSblk = [dev newBufferWithLength:DM * (DK/128) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dPart = [dev newBufferWithLength:DSK * DN * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dY    = [dev newBufferWithLength:DM * DN * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dSr   = [dev newBufferWithLength:DN * 4 options:MTLResourceStorageModeShared];
            std::vector<UtqExpertTile> dtiles(DM / 32);
            for (uint32_t t = 0; t < DM / 32; ++t) dtiles[t] = {0, t * 32u, 32u, 0};
            id<MTLBuffer> b_dtiles = [dev newBufferWithBytes:dtiles.data() length:dtiles.size()*sizeof(UtqExpertTile) options:MTLResourceStorageModeShared];
            std::vector<UtqExpertTile> dtiles64(DM / 64);
            for (uint32_t t = 0; t < DM / 64; ++t) dtiles64[t] = {0, t * 64u, 64u, 0};
            id<MTLBuffer> b_dtiles64 = [dev newBufferWithBytes:dtiles64.data() length:dtiles64.size()*sizeof(UtqExpertTile) options:MTLResourceStorageModeShared];

            Case dcases[] = {
                {0, 3,  "wrl128  1.5b", 0}, {0, 5,  "wrl128  2.5b", 0}, {0, 6,  "wrl128  3.0b", 0},
                {1, 8,  "wrl512  4.0b", 0}, {2, 9,  "wrl1024 4.5b", 0}, {2, 12, "wrl1024 6.0b", 0},
            };
            for (auto& c : dcases) {
                size_t wbytes = size_t(DN / 32) * (DK / 8) * (4u * c.r) * 4u;
                id<MTLBuffer> b_dW = [dev newBufferWithLength:wbytes options:MTLResourceStorageModePrivate];
                id<MTLComputePipelineState> p_dec    = make_pso(dev, lib, "utq_dec_sk_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r) + "_b1");
                id<MTLComputePipelineState> p_dec_lm = make_pso(dev, lib, "utq_dec_lm_sk_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r) + "_b1");
                id<MTLComputePipelineState> p_pre    = try_make_pso(dev, lib, "utq_pre_i8_lm_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r));
                id<MTLComputePipelineState> p_pre64  = try_make_pso(dev, lib, "utq_pre_i8_t64_lm_cb" + std::to_string(c.cb) + "_r" + std::to_string(c.r));
                UtqDecodeParams dp = {DN, DK, 1, 1, DSK, 0, 0, 0};
                UtqSplitKReduceParams srp = {DN, 1, 1, DSK};
                UtqPrefillParams prp   = {DN, DK, DM, DM / 32};
                UtqPrefillParams prp64 = {DN, DK, DM, DM / 64};
                id<MTLBuffer> lf16 = b_lut_f16[c.cb];
                id<MTLBuffer> li8  = b_lut_i8[c.cb];
                double us_dec = bench_kernel(q, 5, 30, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:p_dec];
                    [enc setBuffer:b_dW offset:0 atIndex:0]; [enc setBuffer:b_dSr offset:0 atIndex:1];
                    [enc setBuffer:b_dXrot offset:0 atIndex:2]; [enc setBuffer:b_eid offset:0 atIndex:3];
                    [enc setBuffer:b_dPart offset:0 atIndex:4]; [enc setBuffer:lf16 offset:0 atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(DN/32, 1, DSK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_sk_red];
                    [enc setBuffer:b_dPart offset:0 atIndex:0]; [enc setBuffer:b_dSr offset:0 atIndex:1];
                    [enc setBuffer:b_eid offset:0 atIndex:2]; [enc setBuffer:b_dY offset:0 atIndex:3];
                    [enc setBytes:&srp length:sizeof(srp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(DN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                double us_lm = bench_kernel(q, 5, 30, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:p_dec_lm];
                    [enc setBuffer:b_dW offset:0 atIndex:0]; [enc setBuffer:b_dSr offset:0 atIndex:1];
                    [enc setBuffer:b_dXrot offset:0 atIndex:2]; [enc setBuffer:b_eid offset:0 atIndex:3];
                    [enc setBuffer:b_dPart offset:0 atIndex:4]; [enc setBuffer:lf16 offset:0 atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(DN/32, 1, DSK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_sk_red];
                    [enc setBuffer:b_dPart offset:0 atIndex:0]; [enc setBuffer:b_dSr offset:0 atIndex:1];
                    [enc setBuffer:b_eid offset:0 atIndex:2]; [enc setBuffer:b_dY offset:0 atIndex:3];
                    [enc setBytes:&srp length:sizeof(srp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(DN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                double gbps = (double(wbytes) / 1e9) / (us_dec * 1e-6);
                double gbps_lm = (double(wbytes) / 1e9) / (us_lm * 1e-6);
                if (p_pre != nil) {
                    double us_pre = bench_kernel(q, 3, 10, ^(id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:p_pre];
                        [enc setBuffer:b_dW offset:0 atIndex:0]; [enc setBuffer:b_dSr offset:0 atIndex:1];
                        [enc setBuffer:b_dQi8 offset:0 atIndex:2]; [enc setBuffer:b_dSblk offset:0 atIndex:3];
                        [enc setBuffer:b_dtiles offset:0 atIndex:4]; [enc setBuffer:b_dY offset:0 atIndex:5];
                        [enc setBuffer:li8 offset:0 atIndex:6]; [enc setBytes:&prp length:sizeof(prp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(DN/32, DM/32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    double tflops = (2.0 * double(DM) * DN * DK / 1e12) / (us_pre * 1e-6);
                    if (p_pre64 != nil) {
                        double us_pre64 = bench_kernel(q, 3, 10, ^(id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:p_pre64];
                            [enc setBuffer:b_dW offset:0 atIndex:0]; [enc setBuffer:b_dSr offset:0 atIndex:1];
                            [enc setBuffer:b_dQi8 offset:0 atIndex:2]; [enc setBuffer:b_dSblk offset:0 atIndex:3];
                            [enc setBuffer:b_dtiles64 offset:0 atIndex:4]; [enc setBuffer:b_dY offset:0 atIndex:5];
                            [enc setBuffer:li8 offset:0 atIndex:6]; [enc setBytes:&prp64 length:sizeof(prp64) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(DN/64, DM/64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        });
                        double tflops64 = (2.0 * double(DM) * DN * DK / 1e12) / (us_pre64 * 1e-6);
                        printf("  %-14s (%5.1f MB) | v1: %5.1f us (%4.0f GB/s) -> LM: %5.1f us (%4.0f GB/s, %+.1f%%) | NAX-32: %5.1f TF/s | NAX-64: %5.1f TF/s\n",
                               c.tag, wbytes / (1024.0*1024.0), us_dec, gbps, us_lm, gbps_lm, 100.0 * (us_dec / us_lm - 1.0), tflops, tflops64);
                    } else {
                        printf("  %-14s (%5.1f MB) | v1: %5.1f us (%4.0f GB/s) -> LM: %5.1f us (%4.0f GB/s, %+.1f%%) | NAX-I8: %5.1f TF/s\n",
                               c.tag, wbytes / (1024.0*1024.0), us_dec, gbps, us_lm, gbps_lm, 100.0 * (us_dec / us_lm - 1.0), tflops);
                    }
                } else {
                    printf("  %-14s (%5.1f MB) | v1: %5.1f us (%4.0f GB/s) -> LM: %5.1f us (%4.0f GB/s, %+.1f%%) | NAX-I8: N/A\n",
                           c.tag, wbytes / (1024.0*1024.0), us_dec, gbps, us_lm, gbps_lm, 100.0 * (us_dec / us_lm - 1.0));
                }
            }
        }

        // ====================================================================
        // PART 4: OPTIONAL LIVE ZERO-COPY SHARD VERIFICATION VIA C RUNTIME
        // ====================================================================
        if (!shard_path.empty()) {
            printf("\n--- Part 4: Live Zero-Copy Runtime Verification on %s ---\n", shard_path.c_str());
            char ebuf[256] = {};
            UtqMetalCtx* rctx = utq_metal_init(metallib_path.c_str(), ebuf, sizeof(ebuf));
            if (!rctx) { fprintf(stderr, "utq_metal_init failed: %s\n", ebuf); return 5; }
            if (utq_metal_load_moe_shard(rctx, shard_layer, shard_path.c_str(), shard_rate_x2, shard_cb_id, ebuf, sizeof(ebuf)) != 0) {
                fprintf(stderr, "utq_metal_load_moe_shard failed: %s\n", ebuf);
                utq_metal_destroy(rctx);
                return 5;
            }
            uint32_t E = 0, H = 0, I = 0;
            utq_metal_layer_dims(rctx, shard_layer, &E, &H, &I);
            printf("  [PASS] Loaded L%u (E=%u, H=%u, I=%u) wired=%.1f MiB fp=0x%016llx\n",
                   shard_layer, E, H, I, utq_metal_wired_bytes(rctx) / (1024.0 * 1024.0),
                   (unsigned long long)utq_metal_model_fingerprint(rctx));
            std::vector<float> sx(H), sy1(H), sy2(H);
            std::vector<uint32_t> seid(8);
            std::vector<float> swt(8, 0.125f);
            for (auto& v : sx) v = next_f32() * 0.25f;
            for (uint32_t k = 0; k < 8; ++k) seid[k] = (k * 31u) % E;
            double us1 = 0, us2 = 0;
            if (utq_metal_moe_forward_f32(rctx, shard_layer, sx.data(), seid.data(), swt.data(), 1, 8, 0, 0, 0.0f, sy1.data(), &us1) != 0 ||
                utq_metal_moe_forward_f32(rctx, shard_layer, sx.data(), seid.data(), swt.data(), 1, 8, 0, 0, 0.0f, sy2.data(), &us2) != 0) {
                fprintf(stderr, "utq_metal_moe_forward_f32 failed!\n");
                utq_metal_destroy(rctx);
                return 5;
            }
            if (memcmp(sy1.data(), sy2.data(), H * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL: non-deterministic decode on shard!\n");
                utq_metal_destroy(rctx);
                return 5;
            }
            printf("  [PASS] Full MoE decode (0-ULP repeat exact): %.1f us\n", us2);
            utq_metal_destroy(rctx);
        }

        printf("\n=== ALL METAL 4 UTQ v1 CHECKS PASSED ===\n");
        return 0;
    }
}
