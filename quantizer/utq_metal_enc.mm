// SPDX-License-Identifier: Apache-2.0
//
// Provenance (Apache-2.0 §4(b)): High-level TILE_32x8 block-8 LDLQ trellis
// architecture is informed by TensorFold (https://github.com/ashhart/TensorFold,
// Apache-2.0). Implemented cleanly for utq.v1 Apple Silicon Metal 3.2+ encoder.
// See utq/NOTICE.
//
// utq.v1 — Apple Silicon Metal 3.2+ Trellis Encoder C ABI (ObjC++ / ARC)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

#include "utq_v1.h"

namespace {

static constexpr size_t UTQ_TRELLIS_S     = 65536u;
static constexpr size_t UTQ_BP_SLOT_BYTES = 2u * 1024u * 1024u; // 2 MiB max per slot across all 16 modes

struct UtqEncViterbiParams {
    uint32_t E;
    uint32_t N;
    uint32_t K;
    uint32_t cb;
    uint32_t warm_steps;
    uint32_t tile_start;
    uint32_t tile_end;
    uint32_t has_stats;
    uint32_t ctr_idx;
    uint32_t has_row_swt;
    uint32_t pad1;
    uint32_t pad2;
};

struct UtqEncLdlqParams {
    uint32_t E;
    uint32_t N;
    uint32_t K;
    uint32_t cb;
    uint32_t shared_L;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct UtqEncPackSuParams {
    uint32_t total_words;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct UtqMetalEncCtx {
    std::mutex mu;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    std::string dev_name;

    int n_slots = 0;
    uint32_t tg_size_override = 0u;

    id<MTLComputePipelineState> pso_ldlq = nil;
    id<MTLComputePipelineState> pso_pack_su = nil;
    std::map<std::string, id<MTLComputePipelineState>> pso_cache;

    // Fixed per-slot GPU-private Viterbi scratch
    id<MTLBuffer> buf_cost = nil;
    id<MTLBuffer> buf_bp = nil;
    id<MTLBuffer> buf_stats = nil;
    id<MTLBuffer> buf_lut = nil;
    id<MTLBuffer> buf_ctr = nil;

    // Lazily grown matrix buffers (reused across projections)
    id<MTLBuffer> buf_w_init = nil;
    id<MTLBuffer> buf_w_cur = nil;
    id<MTLBuffer> buf_wq = nil;
    id<MTLBuffer> buf_words = nil;
    id<MTLBuffer> buf_l = nil;
    id<MTLBuffer> buf_row_swt = nil;
    id<MTLBuffer> buf_su_in = nil;
    id<MTLBuffer> buf_su_out = nil;

    size_t cap_w_bytes = 0u;
    size_t cap_w_cur_bytes = 0u;
    size_t cap_words_bytes = 0u;
    size_t cap_l_bytes = 0u;
    size_t cap_row_swt_bytes = 0u;
    size_t cap_ctr_bytes = 0u;
    size_t cap_su_in_bytes = 0u;
    size_t cap_su_out_bytes = 0u;
};

static void set_err(char* buf, size_t cap, const char* msg) {
    if (buf && cap > 0u) {
        std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
    }
}

static bool has_suffix(const char* str, const char* suffix) {
    if (!str || !suffix) return false;
    const size_t slen = std::strlen(str);
    const size_t xlen = std::strlen(suffix);
    return slen >= xlen && std::strcmp(str + slen - xlen, suffix) == 0;
}

static bool valid_rate_cb_pair(int cb_id, int rate_x2) {
    if (rate_x2 < 2 || rate_x2 > 12 || cb_id < 0 || cb_id > 2) return false;
    return (rate_x2 <= 7) ? (cb_id == 0) : (cb_id == 1 || cb_id == 2);
}

static int parse_env_int(const char* name, int lo, int hi, int fallback) {
    const char* s = std::getenv(name);
    if (!s || s[0] == '\0') return fallback;
    char* endp = nullptr;
    long v = std::strtol(s, &endp, 10);
    if (endp == s || *endp != '\0' || v < lo || v > hi) return fallback;
    return static_cast<int>(v);
}

static int resolve_n_slots(id<MTLDevice> dev, int requested_n_slots) {
    const int env_slots = parse_env_int("UTQ_ENCODER_SLOTS", 1, 1024, 0);
    if (env_slots > 0) return env_slots;
    if (requested_n_slots > 0) return std::min(requested_n_slots, 1024);
    const uint64_t wss = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
    // Keep active Viterbi cost buffers (512 KiB/slot) L2/SLC-resident (~1 slot/GPU core)
    // across Apple Silicon tiers while dynamic work-stealing eliminates tail imbalance.
    if (wss >= (132ull << 30)) return 64; // Ultra (192-512 GB, 60-80 GPU cores)
    if (wss >= (44ull << 30))  return 36; // Max   (64-128 GB, 30-40 GPU cores)
    if (wss >= (20ull << 30))  return 24; // Pro   (24-48 GB,  14-20 GPU cores)
    return 16;                            // Base  (8-24 GB,   8-10 GPU cores)
}

static uint32_t resolve_tg_size_override() {
    const int v = parse_env_int("UTQ_METAL_ENCODER_THREADGROUP_SIZE", 32, 1024, 0);
    if (v <= 0) return 0u;
    uint32_t u = static_cast<uint32_t>(v) & ~31u;
    return (u >= 32u) ? u : 32u;
}

static id<MTLComputePipelineState> get_pso(
    UtqMetalEncCtx* ctx,
    const std::string& name,
    char* err_buf,
    size_t err_cap
) {
    auto it = ctx->pso_cache.find(name);
    if (it != ctx->pso_cache.end()) return it->second;

    NSString* ns = [NSString stringWithUTF8String:name.c_str()];
    id<MTLFunction> fn = [ctx->lib newFunctionWithName:ns];
    if (!fn) {
        set_err(err_buf, err_cap, ("Missing Metal encoder kernel: " + name).c_str());
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [ctx->dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        set_err(err_buf, err_cap, err ? [[err localizedDescription] UTF8String] : "Metal PSO build failed");
        return nil;
    }
    ctx->pso_cache[name] = pso;
    return pso;
}

static bool ensure_buf(
    id<MTLDevice> dev,
    id<MTLBuffer> __strong& buf,
    size_t& cap,
    size_t need,
    MTLResourceOptions opts,
    char* err_buf,
    size_t err_cap,
    const char* label
) {
    const size_t req = std::max<size_t>(need, 256u);
    if (buf != nil && cap >= req) return true;
    buf = [dev newBufferWithLength:req options:opts];
    if (!buf) {
        cap = 0u;
        char msg[256];
        std::snprintf(msg, sizeof(msg), "Metal buffer allocation failed for %s (%zu bytes)", label, req);
        set_err(err_buf, err_cap, msg);
        return false;
    }
    cap = req;
    return true;
}

static bool check_cmd_buf(id<MTLCommandBuffer> cb, char* err_buf, size_t err_cap) {
    if (!cb) {
        set_err(err_buf, err_cap, "Failed to create Metal command buffer");
        return false;
    }
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cb error];
        set_err(err_buf, err_cap, err ? [[err localizedDescription] UTF8String] : "Metal command buffer failed");
        return false;
    }
    return true;
}

} // namespace

extern "C" void* utq_metal_enc_init(
    const char* metallib_or_source_path,
    int n_slots,
    char* err_buf,
    size_t err_cap
) {
    if (!metallib_or_source_path || metallib_or_source_path[0] == '\0') {
        set_err(err_buf, err_cap, "metallib_or_source_path must not be empty");
        return nullptr;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil (no Metal GPU)");
            return nullptr;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            set_err(err_buf, err_cap, "Failed to create Metal command queue");
            return nullptr;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        NSString* path_ns = [NSString stringWithUTF8String:metallib_or_source_path];
        if (has_suffix(metallib_or_source_path, ".metal")) {
            NSString* src = [NSString stringWithContentsOfFile:path_ns encoding:NSUTF8StringEncoding error:&err];
            if (!src) {
                set_err(err_buf, err_cap, err ? [[err localizedDescription] UTF8String] : "Failed reading .metal source");
                return nullptr;
            }
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_2;
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                set_err(err_buf, err_cap, err ? [[err localizedDescription] UTF8String] : "Metal runtime shader compile failed");
                return nullptr;
            }
        } else {
            NSURL* url = [NSURL fileURLWithPath:path_ns];
            lib = [dev newLibraryWithURL:url error:&err];
            if (!lib) {
                set_err(err_buf, err_cap, err ? [[err localizedDescription] UTF8String] : "Failed loading .metallib");
                return nullptr;
            }
        }

        UtqMetalEncCtx* ctx = new UtqMetalEncCtx();
        ctx->dev = dev;
        ctx->q = q;
        ctx->lib = lib;
        ctx->dev_name = [[dev name] UTF8String];
        ctx->n_slots = resolve_n_slots(dev, n_slots);
        ctx->tg_size_override = resolve_tg_size_override();

        ctx->pso_ldlq = get_pso(ctx, "utq_enc_ldlq_update", err_buf, err_cap);
        ctx->pso_pack_su = get_pso(ctx, "utq_enc_pack_su_f32", err_buf, err_cap);
        if (!ctx->pso_ldlq || !ctx->pso_pack_su) {
            delete ctx;
            return nullptr;
        }

        const size_t cost_bytes = static_cast<size_t>(ctx->n_slots) * 2u * UTQ_TRELLIS_S * sizeof(float);
        const size_t bp_bytes   = static_cast<size_t>(ctx->n_slots) * UTQ_BP_SLOT_BYTES;
        ctx->buf_cost  = [dev newBufferWithLength:cost_bytes options:MTLResourceStorageModePrivate];
        ctx->buf_bp    = [dev newBufferWithLength:bp_bytes   options:MTLResourceStorageModePrivate];
        ctx->buf_stats   = [dev newBufferWithLength:256u       options:MTLResourceStorageModeShared];
        ctx->buf_lut     = [dev newBufferWithLength:512u * sizeof(float) options:MTLResourceStorageModeShared];
        ctx->buf_row_swt = [dev newBufferWithLength:256u       options:MTLResourceStorageModeShared];
        ctx->cap_row_swt_bytes = ctx->buf_row_swt ? 256u : 0u;
        if (!ctx->buf_cost || !ctx->buf_bp || !ctx->buf_stats || !ctx->buf_lut || !ctx->buf_row_swt) {
            set_err(err_buf, err_cap, "Failed allocating Metal Viterbi scratch buffers");
            delete ctx;
            return nullptr;
        }
        return static_cast<void*>(ctx);
    }
}

extern "C" void utq_metal_enc_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        UtqMetalEncCtx* ctx = static_cast<UtqMetalEncCtx*>(handle);
        delete ctx;
    }
}

extern "C" const char* utq_metal_enc_device_name(const void* handle) {
    if (!handle) return "";
    return static_cast<const UtqMetalEncCtx*>(handle)->dev_name.c_str();
}

extern "C" int utq_metal_enc_num_slots(const void* handle) {
    if (!handle) return 0;
    return static_cast<const UtqMetalEncCtx*>(handle)->n_slots;
}

extern "C" int utq_metal_enc_matrix_weighted(
    void* handle,
    const float* h_W_init,
    const float* h_L_ldlq,
    int shared_L,
    const float* h_lut,
    const float* h_row_swt,
    int cb_id,
    int E, int N, int K,
    int rate_x2,
    int warm_steps,
    float* h_Wq_out,
    uint32_t* h_words_out,
    int* out_tb_closed,
    int* out_tb_fallback,
    char* err_buf,
    size_t err_cap
) {
    if (!handle || !h_W_init || !h_lut || !h_words_out) {
        set_err(err_buf, err_cap, "Null pointer argument to utq_metal_enc_matrix_weighted");
        return -1;
    }
    if (E <= 0 || N <= 0 || K <= 0 ||
        (N % static_cast<int>(utq::TILE_ROWS)) != 0 ||
        (K % static_cast<int>(utq::HADAMARD_BLOCK)) != 0) {
        set_err(err_buf, err_cap, "Invalid matrix dimensions (N must be multiple of 32, K multiple of 128)");
        return -3;
    }
    if (!valid_rate_cb_pair(cb_id, rate_x2)) {
        set_err(err_buf, err_cap, "Invalid (cb_id, rate_x2) pair for utq.v1");
        return -2;
    }
    if (warm_steps <= 0 || warm_steps > static_cast<int>(utq::TILE_ELEMS)) {
        warm_steps = static_cast<int>(utq::TILE_ELEMS);
    }

    UtqMetalEncCtx* ctx = static_cast<UtqMetalEncCtx*>(handle);
    std::lock_guard<std::mutex> guard(ctx->mu);

    @autoreleasepool {
        const std::string kname = "utq_enc_viterbi_cb" + std::to_string(cb_id) + "_r" + std::to_string(rate_x2);
        id<MTLComputePipelineState> pso_vit = get_pso(ctx, kname, err_buf, err_cap);
        if (!pso_vit) return -2;

        const NSUInteger simd_w = [pso_vit threadExecutionWidth];
        if (simd_w != 32u) {
            char msg[160];
            std::snprintf(
                msg, sizeof(msg),
                "Unsupported Metal threadExecutionWidth %zu for %s (shader requires 32)",
                static_cast<size_t>(simd_w), kname.c_str()
            );
            set_err(err_buf, err_cap, msg);
            return -2;
        }

        const uint32_t max_tg = static_cast<uint32_t>([pso_vit maxTotalThreadsPerThreadgroup]);
        const uint32_t default_tg = (rate_x2 <= 6) ? 1024u : 512u;
        const uint32_t pref_tg = (ctx->tg_size_override != 0u) ? ctx->tg_size_override : default_tg;
        uint32_t tg_size = std::min(pref_tg, max_tg) & ~31u;
        if (tg_size < 32u) tg_size = 32u;

        const int n_rt = N / static_cast<int>(utq::TILE_ROWS);
        const int n_cb = K / static_cast<int>(utq::TILE_COLS);
        const uint32_t nwords = 4u * static_cast<uint32_t>(rate_x2);

        const size_t w_elems_per_e = static_cast<size_t>(N) * static_cast<size_t>(K);
        const size_t l_elems_per_e = static_cast<size_t>(K) * static_cast<size_t>(K);
        const size_t words_per_e   = static_cast<size_t>(n_rt) * static_cast<size_t>(n_cb) * static_cast<size_t>(nwords);

        // Copy positive scaled LUT into shared Metal buffer
        const size_t lut_elems = static_cast<size_t>(utq::codebook_half_size(static_cast<uint32_t>(cb_id)));
        std::memcpy([ctx->buf_lut contents], h_lut, lut_elems * sizeof(float));

        // Bound peak Metal working memory across experts
        const bool has_L = (h_L_ldlq != nullptr);
        const bool has_swt = (h_row_swt != nullptr);
        const size_t bytes_per_e =
            (has_L ? 3u : 2u) * w_elems_per_e * sizeof(float) +
            ((has_L && !shared_L) ? l_elems_per_e * sizeof(float) : 0u) +
            (has_swt ? static_cast<size_t>(N) * sizeof(float) : 0u) +
            words_per_e * sizeof(uint32_t);
        const uint64_t wss = static_cast<uint64_t>([ctx->dev recommendedMaxWorkingSetSize]);
        const size_t mem_budget = static_cast<size_t>(std::min<uint64_t>(4ull << 30, std::max<uint64_t>(512ull << 20, wss / 4ull)));
        int chunk_E = static_cast<int>(mem_budget / std::max<size_t>(bytes_per_e, 1u));
        if (chunk_E < 1) chunk_E = 1;
        if (chunk_E > E) chunk_E = E;

        const size_t max_w_bytes     = static_cast<size_t>(chunk_E) * w_elems_per_e * sizeof(float);
        const size_t max_words_bytes = static_cast<size_t>(chunk_E) * words_per_e * sizeof(uint32_t);

        if (!ensure_buf(ctx->dev, ctx->buf_w_init, ctx->cap_w_bytes, max_w_bytes, MTLResourceStorageModeShared, err_buf, err_cap, "W_init")) return -1;
        // Allocate Wq with the same capacity tracker (separate buffer!)
        if (!ctx->buf_wq || [ctx->buf_wq length] < max_w_bytes) {
            ctx->buf_wq = [ctx->dev newBufferWithLength:std::max<size_t>(max_w_bytes, 256u) options:MTLResourceStorageModeShared];
            if (!ctx->buf_wq) {
                set_err(err_buf, err_cap, "Metal buffer allocation failed for Wq");
                return -1;
            }
        }
        if (!ensure_buf(ctx->dev, ctx->buf_words, ctx->cap_words_bytes, max_words_bytes, MTLResourceStorageModeShared, err_buf, err_cap, "words")) return -1;
        if (has_swt) {
            const size_t max_swt_bytes = static_cast<size_t>(chunk_E) * static_cast<size_t>(N) * sizeof(float);
            if (!ensure_buf(ctx->dev, ctx->buf_row_swt, ctx->cap_row_swt_bytes, max_swt_bytes, MTLResourceStorageModeShared, err_buf, err_cap, "row_swt")) return -1;
        }

        if (has_L) {
            if (!ensure_buf(ctx->dev, ctx->buf_w_cur, ctx->cap_w_cur_bytes, max_w_bytes, MTLResourceStorageModePrivate, err_buf, err_cap, "W_cur")) return -1;
            const size_t l_alloc_bytes = (shared_L ? 1u : static_cast<size_t>(chunk_E)) * l_elems_per_e * sizeof(float);
            if (!ensure_buf(ctx->dev, ctx->buf_l, ctx->cap_l_bytes, l_alloc_bytes, MTLResourceStorageModeShared, err_buf, err_cap, "L_ldlq")) return -1;
            if (shared_L) {
                std::memcpy([ctx->buf_l contents], h_L_ldlq, l_elems_per_e * sizeof(float));
            }
        }

        const bool want_stats = (out_tb_closed != nullptr || out_tb_fallback != nullptr);
        int tot_closed = 0;
        int tot_fallback = 0;

        for (int e0 = 0; e0 < E; e0 += chunk_E) {
            const int ec = std::min(chunk_E, E - e0);
            const size_t w_bytes     = static_cast<size_t>(ec) * w_elems_per_e * sizeof(float);
            const size_t words_bytes = static_cast<size_t>(ec) * words_per_e * sizeof(uint32_t);

            std::memcpy([ctx->buf_w_init contents], h_W_init + static_cast<size_t>(e0) * w_elems_per_e, w_bytes);
            if (has_swt) {
                const size_t swt_bytes = static_cast<size_t>(ec) * static_cast<size_t>(N) * sizeof(float);
                std::memcpy([ctx->buf_row_swt contents], h_row_swt + static_cast<size_t>(e0) * static_cast<size_t>(N), swt_bytes);
            }
            if (has_L && !shared_L) {
                const size_t l_bytes = static_cast<size_t>(ec) * l_elems_per_e * sizeof(float);
                std::memcpy([ctx->buf_l contents], h_L_ldlq + static_cast<size_t>(e0) * l_elems_per_e, l_bytes);
            }
            if (want_stats) {
                std::memset([ctx->buf_stats contents], 0, 2u * sizeof(int));
            }

            id<MTLBuffer> w_cur_buf = has_L ? ctx->buf_w_cur : ctx->buf_w_init;
            id<MTLCommandBuffer> prev_cb = nil;
            auto drain_prev = [&]() {
                if (prev_cb != nil) {
                    [prev_cb waitUntilCompleted];
                    prev_cb = nil;
                }
            };
            if (has_L) {
                id<MTLCommandBuffer> init_cb = [ctx->q commandBuffer];
                if (!init_cb) {
                    set_err(err_buf, err_cap, "Failed creating Metal init command buffer");
                    return -1;
                }
                id<MTLBlitCommandEncoder> blit = [init_cb blitCommandEncoder];
                if (!blit) {
                    set_err(err_buf, err_cap, "Failed creating Metal blit encoder");
                    return -1;
                }
                [blit copyFromBuffer:ctx->buf_w_init sourceOffset:0 toBuffer:ctx->buf_w_cur destinationOffset:0 size:w_bytes];
                [blit endEncoding];
                [init_cb commit];
                prev_cb = init_cb;
            }

            const int total_tiles = ec * n_rt;
            constexpr int MAX_TILES_PER_CMD = 1024;
            const int chunks_per_cb = (total_tiles + MAX_TILES_PER_CMD - 1) / MAX_TILES_PER_CMD;
            const size_t n_dispatches = static_cast<size_t>(n_cb) * static_cast<size_t>(std::max(1, chunks_per_cb));
            const size_t ctr_bytes = n_dispatches * sizeof(uint32_t);
            if (!ensure_buf(ctx->dev, ctx->buf_ctr, ctx->cap_ctr_bytes, ctr_bytes, MTLResourceStorageModeShared, err_buf, err_cap, "tile_ctr")) {
                drain_prev();
                return -1;
            }
            std::memset([ctx->buf_ctr contents], 0, ctr_bytes);
            uint32_t dispatch_idx = 0u;

            // Batch column blocks into <=1024-tile command buffers (2-deep pipelined) so every
            // command buffer completes well under the macOS GPU watchdog limit with zero idle bubbles,
            // including huge vocab embedding/lm_head matrices where total_tiles > 1024.
            const int cbs_per_cmd = std::min(32, std::max(1, MAX_TILES_PER_CMD / std::max(1, total_tiles)));

            for (int cb_hi = n_cb - 1; cb_hi >= 0; cb_hi -= cbs_per_cmd) {
                const int cb_lo = std::max(0, cb_hi - cbs_per_cmd + 1);
                if (total_tiles <= MAX_TILES_PER_CMD) {
                    id<MTLCommandBuffer> cmd = [ctx->q commandBuffer];
                    if (!cmd) {
                        drain_prev();
                        set_err(err_buf, err_cap, "Failed creating Metal command buffer");
                        return -1;
                    }
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    if (!enc) {
                        drain_prev();
                        set_err(err_buf, err_cap, "Failed creating Metal compute encoder");
                        return -1;
                    }
                    const int active_slots = std::min(total_tiles, ctx->n_slots);
                    for (int cb = cb_hi; cb >= cb_lo; --cb) {
                        UtqEncViterbiParams vp;
                        vp.E          = static_cast<uint32_t>(ec);
                        vp.N          = static_cast<uint32_t>(N);
                        vp.K          = static_cast<uint32_t>(K);
                        vp.cb         = static_cast<uint32_t>(cb);
                        vp.warm_steps = static_cast<uint32_t>(warm_steps);
                        vp.tile_start = 0u;
                        vp.tile_end   = static_cast<uint32_t>(total_tiles);
                        vp.has_stats  = want_stats ? 1u : 0u;
                        vp.ctr_idx     = dispatch_idx++;
                        vp.has_row_swt = has_swt ? 1u : 0u;
                        vp.pad1        = 0u;
                        vp.pad2        = 0u;

                        [enc setComputePipelineState:pso_vit];
                        [enc setBuffer:w_cur_buf        offset:0 atIndex:0];
                        [enc setBuffer:ctx->buf_wq      offset:0 atIndex:1];
                        [enc setBuffer:ctx->buf_words   offset:0 atIndex:2];
                        [enc setBuffer:ctx->buf_cost    offset:0 atIndex:3];
                        [enc setBuffer:ctx->buf_bp      offset:0 atIndex:4];
                        [enc setBuffer:ctx->buf_lut     offset:0 atIndex:5];
                        [enc setBuffer:ctx->buf_stats   offset:0 atIndex:6];
                        [enc setBuffer:ctx->buf_ctr     offset:0 atIndex:7];
                        [enc setBytes:&vp length:sizeof(vp) atIndex:8];
                        [enc setBuffer:ctx->buf_row_swt offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(active_slots), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tg_size), 1, 1)];

                        if (has_L && cb > 0) {
                            UtqEncLdlqParams lp;
                            lp.E        = static_cast<uint32_t>(ec);
                            lp.N        = static_cast<uint32_t>(N);
                            lp.K        = static_cast<uint32_t>(K);
                            lp.cb       = static_cast<uint32_t>(cb);
                            lp.shared_L = shared_L ? 1u : 0u;
                            lp.pad0     = 0u;
                            lp.pad1     = 0u;
                            lp.pad2     = 0u;

                            const uint32_t c_end = static_cast<uint32_t>(cb) * utq::TILE_COLS;
                            const NSUInteger gx  = static_cast<NSUInteger>((c_end + 127u) / 128u);
                            const NSUInteger gy  = static_cast<NSUInteger>((static_cast<uint32_t>(N) + 63u) / 64u);
                            const NSUInteger gz  = static_cast<NSUInteger>(ec);

                            [enc setComputePipelineState:ctx->pso_ldlq];
                            [enc setBuffer:ctx->buf_w_init offset:0 atIndex:0];
                            [enc setBuffer:ctx->buf_wq     offset:0 atIndex:1];
                            [enc setBuffer:ctx->buf_w_cur  offset:0 atIndex:2];
                            [enc setBuffer:ctx->buf_l      offset:0 atIndex:3];
                            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }
                    }
                    [enc endEncoding];
                    [cmd commit];

                    if (prev_cb != nil) {
                        if (!check_cmd_buf(prev_cb, err_buf, err_cap)) {
                            [cmd waitUntilCompleted];
                            return -1;
                        }
                    }
                    prev_cb = cmd;
                } else {
                    // Large row count (e.g. vocab embeddings / lm_head): split single cb across
                    // <=1024-tile command buffers, then run LDLQ update once all tiles for cb finish.
                    const int cb = cb_hi;
                    for (int t0 = 0; t0 < total_tiles; t0 += MAX_TILES_PER_CMD) {
                        const int t1 = std::min(total_tiles, t0 + MAX_TILES_PER_CMD);
                        const bool is_last_chunk = (t1 == total_tiles);
                        const int active_slots = std::min(t1 - t0, ctx->n_slots);

                        id<MTLCommandBuffer> cmd = [ctx->q commandBuffer];
                        if (!cmd) {
                            drain_prev();
                            set_err(err_buf, err_cap, "Failed creating Metal command buffer");
                            return -1;
                        }
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        if (!enc) {
                            drain_prev();
                            set_err(err_buf, err_cap, "Failed creating Metal compute encoder");
                            return -1;
                        }

                        UtqEncViterbiParams vp;
                        vp.E          = static_cast<uint32_t>(ec);
                        vp.N          = static_cast<uint32_t>(N);
                        vp.K          = static_cast<uint32_t>(K);
                        vp.cb         = static_cast<uint32_t>(cb);
                        vp.warm_steps = static_cast<uint32_t>(warm_steps);
                        vp.tile_start = static_cast<uint32_t>(t0);
                        vp.tile_end   = static_cast<uint32_t>(t1);
                        vp.has_stats  = want_stats ? 1u : 0u;
                        vp.ctr_idx     = dispatch_idx++;
                        vp.has_row_swt = has_swt ? 1u : 0u;
                        vp.pad1        = 0u;
                        vp.pad2        = 0u;

                        [enc setComputePipelineState:pso_vit];
                        [enc setBuffer:w_cur_buf        offset:0 atIndex:0];
                        [enc setBuffer:ctx->buf_wq      offset:0 atIndex:1];
                        [enc setBuffer:ctx->buf_words   offset:0 atIndex:2];
                        [enc setBuffer:ctx->buf_cost    offset:0 atIndex:3];
                        [enc setBuffer:ctx->buf_bp      offset:0 atIndex:4];
                        [enc setBuffer:ctx->buf_lut     offset:0 atIndex:5];
                        [enc setBuffer:ctx->buf_stats   offset:0 atIndex:6];
                        [enc setBuffer:ctx->buf_ctr     offset:0 atIndex:7];
                        [enc setBytes:&vp length:sizeof(vp) atIndex:8];
                        [enc setBuffer:ctx->buf_row_swt offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(active_slots), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tg_size), 1, 1)];

                        if (is_last_chunk && has_L && cb > 0) {
                            UtqEncLdlqParams lp;
                            lp.E        = static_cast<uint32_t>(ec);
                            lp.N        = static_cast<uint32_t>(N);
                            lp.K        = static_cast<uint32_t>(K);
                            lp.cb       = static_cast<uint32_t>(cb);
                            lp.shared_L = shared_L ? 1u : 0u;
                            lp.pad0     = 0u;
                            lp.pad1     = 0u;
                            lp.pad2     = 0u;

                            const uint32_t c_end = static_cast<uint32_t>(cb) * utq::TILE_COLS;
                            const NSUInteger gx  = static_cast<NSUInteger>((c_end + 127u) / 128u);
                            const NSUInteger gy  = static_cast<NSUInteger>((static_cast<uint32_t>(N) + 63u) / 64u);
                            const NSUInteger gz  = static_cast<NSUInteger>(ec);

                            [enc setComputePipelineState:ctx->pso_ldlq];
                            [enc setBuffer:ctx->buf_w_init offset:0 atIndex:0];
                            [enc setBuffer:ctx->buf_wq     offset:0 atIndex:1];
                            [enc setBuffer:ctx->buf_w_cur  offset:0 atIndex:2];
                            [enc setBuffer:ctx->buf_l      offset:0 atIndex:3];
                            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }
                        [enc endEncoding];
                        [cmd commit];

                        if (prev_cb != nil) {
                            if (!check_cmd_buf(prev_cb, err_buf, err_cap)) {
                                [cmd waitUntilCompleted];
                                return -1;
                            }
                        }
                        prev_cb = cmd;
                    }
                }
            }
            if (prev_cb != nil) {
                if (!check_cmd_buf(prev_cb, err_buf, err_cap)) return -1;
            }

            if (want_stats) {
                const int* st = static_cast<const int*>([ctx->buf_stats contents]);
                tot_closed   += st[0];
                tot_fallback += st[1];
            }
            if (h_Wq_out != nullptr) {
                std::memcpy(h_Wq_out + static_cast<size_t>(e0) * w_elems_per_e, [ctx->buf_wq contents], w_bytes);
            }
            std::memcpy(h_words_out + static_cast<size_t>(e0) * words_per_e, [ctx->buf_words contents], words_bytes);
        }

        if (out_tb_closed)   *out_tb_closed   = tot_closed;
        if (out_tb_fallback) *out_tb_fallback = tot_fallback;
        return 0;
    }
}

extern "C" int utq_metal_enc_matrix(
    void* handle,
    const float* h_W_init,
    const float* h_L_ldlq,
    int shared_L,
    const float* h_lut,
    int cb_id,
    int E, int N, int K,
    int rate_x2,
    int warm_steps,
    float* h_Wq_out,
    uint32_t* h_words_out,
    int* out_tb_closed,
    int* out_tb_fallback,
    char* err_buf,
    size_t err_cap
) {
    return utq_metal_enc_matrix_weighted(
        handle, h_W_init, h_L_ldlq, shared_L, h_lut, nullptr,
        cb_id, E, N, K, rate_x2, warm_steps,
        h_Wq_out, h_words_out, out_tb_closed, out_tb_fallback,
        err_buf, err_cap
    );
}

extern "C" int utq_metal_enc_pack_su(
    void* handle,
    const float* h_su_f32,
    uint32_t* h_out_u32,
    int n_rows,
    int K,
    char* err_buf,
    size_t err_cap
) {
    if (!handle || !h_su_f32 || !h_out_u32 || n_rows <= 0 || K <= 0 || (K % 32) != 0) {
        set_err(err_buf, err_cap, "Invalid arguments to utq_metal_enc_pack_su");
        return -3;
    }
    UtqMetalEncCtx* ctx = static_cast<UtqMetalEncCtx*>(handle);
    std::lock_guard<std::mutex> guard(ctx->mu);

    @autoreleasepool {
        const uint64_t total_words_u64 = static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(K / 32);
        if (total_words_u64 == 0ull || total_words_u64 > 0xFFFFFFFFull) {
            set_err(err_buf, err_cap, "utq_metal_enc_pack_su total_words exceeds uint32_t range");
            return -3;
        }
        const size_t total_words = static_cast<size_t>(total_words_u64);
        const size_t in_bytes    = total_words * 32u * sizeof(float);
        const size_t out_bytes   = total_words * sizeof(uint32_t);

        if (!ensure_buf(ctx->dev, ctx->buf_su_in, ctx->cap_su_in_bytes, in_bytes, MTLResourceStorageModeShared, err_buf, err_cap, "su_in")) return -1;
        if (!ensure_buf(ctx->dev, ctx->buf_su_out, ctx->cap_su_out_bytes, out_bytes, MTLResourceStorageModeShared, err_buf, err_cap, "su_out")) return -1;

        std::memcpy([ctx->buf_su_in contents], h_su_f32, in_bytes);

        UtqEncPackSuParams pp;
        pp.total_words = static_cast<uint32_t>(total_words);
        pp.pad0 = pp.pad1 = pp.pad2 = 0u;

        id<MTLCommandBuffer> cmd = [ctx->q commandBuffer];
        if (!cmd) {
            set_err(err_buf, err_cap, "Failed creating Metal command buffer for pack_su");
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            set_err(err_buf, err_cap, "Failed creating Metal compute encoder for pack_su");
            return -1;
        }
        [enc setComputePipelineState:ctx->pso_pack_su];
        [enc setBuffer:ctx->buf_su_in  offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_su_out offset:0 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        const NSUInteger tg = std::min<NSUInteger>(256u, [ctx->pso_pack_su maxTotalThreadsPerThreadgroup]);
        const NSUInteger ng = (static_cast<NSUInteger>(total_words) + tg - 1u) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        if (!check_cmd_buf(cmd, err_buf, err_cap)) return -1;

        std::memcpy(h_out_u32, [ctx->buf_su_out contents], out_bytes);
        return 0;
    }
}
