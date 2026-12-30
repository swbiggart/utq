// SPDX-License-Identifier: Apache-2.0
// utq.v1 — Apple Silicon Metal 3.2+ / Metal 4 Zero-Copy mmap Runtime Implementation (C ABI)
//
// Attribution (Apache-2.0): Selected Metal 4 NAX prefill tile-sizing and 64x64x128
// (`utq_pre_i8_t64`) dispatch patterns are inspired by TurboNAX
// (https://github.com/davidtai/turbonax, Copyright (c) 2026 David Tai, Apache-2.0).
// See `utq/THIRD_PARTY_NOTICES.md` and `utq/NOTICE` for full attribution.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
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
struct UtqReduceParams       { uint32_t M, topk, H, indexed; };
struct UtqTranscodeParams    { uint32_t n_groups_tot, pad0, pad1, pad2; };

struct ProjOffsets {
    uint64_t trellis_off = 0, srow_off = 0, su_off = 0;
    uint32_t E = 0, N = 0, K = 0;
    uint32_t su_shared = 0;
    uint32_t rate_x2 = 5;
    uint32_t cb_id = 0;
    bool is_ragged = false;
    uint32_t pair_mask = 0;
    id<MTLBuffer> e_rate_cb_buf = nil;
    id<MTLBuffer> e_word_off_buf = nil;
    std::vector<uint8_t> h_rate;
    std::vector<uint64_t> h_word_off;
};

static constexpr uint32_t MAX_READER_VERSION = 1u;

static inline bool valid_cb_rate(uint32_t cb, uint32_t r) {
    if (r < 2u || r > 16u) return false;
    return (r <= 7u) ? (cb == 0u) : (cb == 1u || cb == 2u);
}

static inline uint32_t pair_bit(uint32_t cb, uint32_t r) {
    if (cb == 0u) return r - 2u;
    if (cb == 1u) return 6u + (r - 8u);
    return 15u + (r - 8u);
}

static inline void decode_pair_bit(uint32_t bit, uint32_t* out_cb, uint32_t* out_r) {
    if (bit < 6u) {
        *out_cb = 0u;
        *out_r  = bit + 2u;
    } else if (bit < 15u) {
        *out_cb = 1u;
        *out_r  = (bit - 6u) + 8u;
    } else {
        *out_cb = 2u;
        *out_r  = (bit - 15u) + 8u;
    }
}

struct LoadedMoeLayer {
    void* map_base = nullptr;
    size_t map_len = 0;
    size_t wired_off = 0;
    size_t wired_len = 0;
    bool mlocked = false;
    int fd = -1;
    id<MTLBuffer> buf = nil;
    uint32_t rate_x2 = 5;
    uint32_t cb_id = 0;
    ProjOffsets gate, up, down;
    bool use_lane_major = false;
    bool loaded = false;
};

struct LoadedDense {
    uint32_t N, K, orig_n, orig_k, bpw_x2, cb;
    id<MTLBuffer> words, scales, signs;
};

struct UtqMetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    std::string dev_name;
    id<MTLBuffer> lut_f16[3] = {nil, nil, nil};
    id<MTLBuffer> lut_i8[3]  = {nil, nil, nil};
    id<MTLBuffer> lut_f16_packed = nil;
    id<MTLBuffer> lut_i8_packed  = nil;
    id<MTLComputePipelineState> pso_prep_bf16 = nil;
    id<MTLComputePipelineState> pso_prep_i8   = nil;
    id<MTLComputePipelineState> pso_sk_red    = nil;
    id<MTLComputePipelineState> pso_swiglu    = nil;
    id<MTLComputePipelineState> pso_reduce    = nil;
    std::map<std::string, id<MTLComputePipelineState>> pso_cache;
    std::set<std::string> missing_psos;
    std::map<uint32_t, LoadedMoeLayer> layers;
    std::vector<LoadedDense> dense;
    uint64_t wired_bytes = 0;
    uint64_t limit_bytes = 0;
    uint64_t fingerprint = 0xCBF29CE484222325ull;
    // Reusable scratch buffers (resized lazily, separate caps for decode vs prefill)
    id<MTLBuffer> s_x = nil, s_xrot = nil, s_qi8 = nil, s_sblk = nil;
    id<MTLBuffer> s_part_g = nil, s_part_u = nil, s_part_d = nil;
    id<MTLBuffer> s_gate = nil, s_up = nil, s_act = nil;
    id<MTLBuffer> s_drot = nil, s_dqi8 = nil, s_dsblk = nil;
    id<MTLBuffer> s_sout = nil, s_y = nil, s_eid = nil, s_wt = nil;
    id<MTLBuffer> s_tiles = nil, s_smap = nil;
    size_t cap_slots = 0, cap_tok = 0, cap_H = 0, cap_I = 0;
    size_t cap_dec_slots = 0, cap_dec_H = 0, cap_dec_I = 0;
    size_t cap_pre_slots = 0, cap_pre_H = 0, cap_pre_I = 0, cap_tiles = 0;
};

static constexpr uint32_t DECODE_SK = 2u;

static void set_err(char* buf, size_t cap, const char* msg) {
    if (buf && cap > 0) snprintf(buf, cap, "%s", msg);
}

static uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ull;
    }
    return h;
}

static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0ull && b > (UINT64_MAX / a)) return false;
    *out = a * b;
    return true;
}

static bool parse_shape_dim_u32(id obj, uint32_t* out) {
    if (!obj || ![obj isKindOfClass:[NSNumber class]]) return false;
    if (CFGetTypeID((__bridge CFTypeRef)obj) == CFBooleanGetTypeID()) return false;
    const char* ot = [(NSNumber*)obj objCType];
    if (!ot || ot[0] == 'f' || ot[0] == 'd') return false;
    long long v = [(NSNumber*)obj longLongValue];
    if (v < 0 || v > static_cast<long long>(INT32_MAX)) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

static bool parse_offset_u64(id obj, uint64_t* out) {
    if (!obj || ![obj isKindOfClass:[NSNumber class]]) return false;
    if (CFGetTypeID((__bridge CFTypeRef)obj) == CFBooleanGetTypeID()) return false;
    const char* ot = [(NSNumber*)obj objCType];
    if (!ot || ot[0] == 'f' || ot[0] == 'd') return false;
    long long v = [(NSNumber*)obj longLongValue];
    if (v < 0) return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

static id<MTLComputePipelineState> get_pso(UtqMetalCtx* ctx, const std::string& name, char* err_buf, size_t err_cap) {
    auto it = ctx->pso_cache.find(name);
    if (it != ctx->pso_cache.end()) return it->second;
    NSString* ns = [NSString stringWithUTF8String:name.c_str()];
    id<MTLFunction> fn = [ctx->lib newFunctionWithName:ns];
    if (!fn) { set_err(err_buf, err_cap, ("Missing Metal fn: " + name).c_str()); return nil; }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [ctx->dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { set_err(err_buf, err_cap, err ? [[err description] UTF8String] : "PSO build failed"); return nil; }
    ctx->pso_cache[name] = pso;
    return pso;
}

static id<MTLComputePipelineState> try_get_pso(UtqMetalCtx* ctx, const std::string& name) {
    auto it = ctx->pso_cache.find(name);
    if (it != ctx->pso_cache.end()) return it->second;
    if (ctx->missing_psos.count(name) != 0u) return nil;
    NSString* ns = [NSString stringWithUTF8String:name.c_str()];
    id<MTLFunction> fn = [ctx->lib newFunctionWithName:ns];
    if (!fn) {
        ctx->missing_psos.insert(name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [ctx->dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        ctx->missing_psos.insert(name);
        return nil;
    }
    ctx->pso_cache[name] = pso;
    return pso;
}

static void ensure_scratch(UtqMetalCtx* ctx, size_t n_tok, size_t slots, size_t H, size_t I, size_t n_tiles, bool is_prefill) {
    auto mk = [&](size_t bytes) {
        return [ctx->dev newBufferWithLength:std::max(bytes, size_t(256)) options:MTLResourceStorageModeShared];
    };
    const bool dims_grown = (H > ctx->cap_H || I > ctx->cap_I);
    if (dims_grown) {
        ctx->cap_H = std::max(H, ctx->cap_H);
        ctx->cap_I = std::max(I, ctx->cap_I);
    }
    if (dims_grown || slots > ctx->cap_slots || n_tok > ctx->cap_tok) {
        ctx->cap_slots = std::max(slots, std::max(ctx->cap_slots, size_t(64)));
        ctx->cap_tok   = std::max(n_tok, std::max(ctx->cap_tok, size_t(16)));
        ctx->s_x    = mk(ctx->cap_slots * ctx->cap_H * 4);
        ctx->s_gate = mk(ctx->cap_slots * ctx->cap_I * 4);
        ctx->s_up   = mk(ctx->cap_slots * ctx->cap_I * 4);
        ctx->s_act  = mk(ctx->cap_slots * ctx->cap_I * 4);
        ctx->s_sout = mk(ctx->cap_slots * ctx->cap_H * 4);
        ctx->s_y    = mk(ctx->cap_tok   * ctx->cap_H * 4);
        ctx->s_eid  = mk(ctx->cap_slots * 4);
        ctx->s_wt   = mk(ctx->cap_slots * 4);
        ctx->s_smap = mk(ctx->cap_slots * 4);
    }
    if (!is_prefill) {
        if (H > ctx->cap_dec_H || I > ctx->cap_dec_I || slots > ctx->cap_dec_slots) {
            ctx->cap_dec_slots = std::max(slots, std::max(ctx->cap_dec_slots, size_t(64)));
            ctx->cap_dec_H     = std::max(H, ctx->cap_dec_H);
            ctx->cap_dec_I     = std::max(I, ctx->cap_dec_I);
            ctx->s_xrot   = mk(ctx->cap_dec_slots * ctx->cap_dec_H * 2);
            ctx->s_drot   = mk(ctx->cap_dec_slots * ctx->cap_dec_I * 2);
            ctx->s_part_g = mk(size_t(DECODE_SK) * ctx->cap_dec_slots * ctx->cap_dec_I * 4);
            ctx->s_part_u = mk(size_t(DECODE_SK) * ctx->cap_dec_slots * ctx->cap_dec_I * 4);
            ctx->s_part_d = mk(size_t(DECODE_SK) * ctx->cap_dec_slots * ctx->cap_dec_H * 4);
        }
    } else {
        if (H > ctx->cap_pre_H || I > ctx->cap_pre_I || slots > ctx->cap_pre_slots) {
            ctx->cap_pre_slots = std::max(slots, std::max(ctx->cap_pre_slots, size_t(64)));
            ctx->cap_pre_H     = std::max(H, ctx->cap_pre_H);
            ctx->cap_pre_I     = std::max(I, ctx->cap_pre_I);
            ctx->s_qi8   = mk(ctx->cap_pre_slots * ctx->cap_pre_H);
            ctx->s_sblk  = mk(ctx->cap_pre_slots * (ctx->cap_pre_H / 128) * 4);
            ctx->s_dqi8  = mk(ctx->cap_pre_slots * ctx->cap_pre_I);
            ctx->s_dsblk = mk(ctx->cap_pre_slots * (ctx->cap_pre_I / 128) * 4);
        }
        if (n_tiles > ctx->cap_tiles) {
            ctx->cap_tiles = std::max(n_tiles, std::max(ctx->cap_tiles, size_t(64)));
            ctx->s_tiles   = mk(ctx->cap_tiles * sizeof(UtqExpertTile));
        }
    }
}

static UtqMetalCtx* init_metal_ctx_for_path(
    id<MTLDevice> dev, NSString* ns_path, char* err_buf, size_t err_cap
) {
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
    if (!lib) {
        set_err(err_buf, err_cap, err ? [[err description] UTF8String] : "Failed loading metallib");
        return nullptr;
    }
    UtqMetalCtx* ctx = new UtqMetalCtx();
    ctx->dev = dev;
    ctx->q = [dev newCommandQueue];
    ctx->lib = lib;
    ctx->dev_name = [[dev name] UTF8String];

    int8_t packed_i8[1664];
    uint16_t packed_f16[1664];
    const uint32_t packed_offs[3] = {0u, 128u, 640u};
    for (uint32_t cid = 0; cid <= 2; ++cid) {
        int8_t li8[1024]; uint16_t lf16[1024];
        build_signed_luts(cid, li8, lf16);
        uint32_t full = codebook_full_size(cid);
        ctx->lut_i8[cid]  = [dev newBufferWithBytes:li8  length:full     options:MTLResourceStorageModeShared];
        ctx->lut_f16[cid] = [dev newBufferWithBytes:lf16 length:full * 2 options:MTLResourceStorageModeShared];
        memcpy(packed_i8  + packed_offs[cid], li8,  full);
        memcpy(packed_f16 + packed_offs[cid], lf16, full * 2u);
    }
    ctx->lut_i8_packed  = [dev newBufferWithBytes:packed_i8  length:sizeof(packed_i8)  options:MTLResourceStorageModeShared];
    ctx->lut_f16_packed = [dev newBufferWithBytes:packed_f16 length:sizeof(packed_f16) options:MTLResourceStorageModeShared];
    ctx->pso_prep_bf16 = get_pso(ctx, "utq_prep_bf16_su", err_buf, err_cap);
    ctx->pso_prep_i8   = get_pso(ctx, "utq_prep_i8_su", err_buf, err_cap);
    ctx->pso_sk_red    = get_pso(ctx, "utq_splitk_reduce_f32", err_buf, err_cap);
    ctx->pso_swiglu    = get_pso(ctx, "utq_swiglu_f32", err_buf, err_cap);
    ctx->pso_reduce    = get_pso(ctx, "utq_moe_reduce_f32", err_buf, err_cap);
    if (!ctx->pso_prep_bf16 || !ctx->pso_prep_i8 || !ctx->pso_sk_red || !ctx->pso_swiglu || !ctx->pso_reduce) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

extern "C" UtqMetalCtx* utq_metal_init(const char* metallib_path, char* err_buf, size_t err_cap) {
    if (!metallib_path || !metallib_path[0]) {
        set_err(err_buf, err_cap, "Empty metallib_path");
        return nullptr;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { set_err(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil"); return nullptr; }
        NSString* ns_path = [NSString stringWithUTF8String:metallib_path];
        if (!ns_path) { set_err(err_buf, err_cap, "Invalid UTF-8 metallib_path"); return nullptr; }
        UtqMetalCtx* ctx = init_metal_ctx_for_path(dev, ns_path, err_buf, err_cap);
        if (ctx) {
            return ctx;
        }
        if ([[ns_path lastPathComponent] isEqualToString:@"utq_metal4.metallib"]) {
            NSString* fb_path = [[ns_path stringByDeletingLastPathComponent]
                stringByAppendingPathComponent:@"utq_metal32.metallib"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:fb_path]) {
                char fb_err[512] = {0};
                UtqMetalCtx* fb_ctx = init_metal_ctx_for_path(dev, fb_path, fb_err, sizeof(fb_err));
                if (fb_ctx) {
                    fprintf(
                        stderr,
                        "[utq-metal] WARN: failed loading %s; fell back to %s\n",
                        metallib_path,
                        [fb_path UTF8String]
                    );
                    if (err_buf && err_cap > 0) err_buf[0] = '\0';
                    return fb_ctx;
                }
            }
        }
        return nullptr;
    }
}

extern "C" void utq_metal_destroy(UtqMetalCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        for (auto& kv : ctx->layers) {
            if (kv.second.mlocked && kv.second.map_base && kv.second.map_base != MAP_FAILED) {
                munlock(static_cast<uint8_t*>(kv.second.map_base) + kv.second.wired_off, kv.second.wired_len);
            }
            if (kv.second.map_base && kv.second.map_base != MAP_FAILED) munmap(kv.second.map_base, kv.second.map_len);
            if (kv.second.fd >= 0) close(kv.second.fd);
        }
        delete ctx;
    }
}

extern "C" const char* utq_metal_device_name(const UtqMetalCtx* ctx)      { return ctx ? ctx->dev_name.c_str() : ""; }
extern "C" uint64_t    utq_metal_wired_bytes(const UtqMetalCtx* ctx)      { return ctx ? ctx->wired_bytes : 0; }
extern "C" uint64_t    utq_metal_model_fingerprint(const UtqMetalCtx* ctx){ return ctx ? ctx->fingerprint : 0; }
extern "C" uint32_t    utq_metal_num_layers(const UtqMetalCtx* ctx)       { return ctx ? uint32_t(ctx->layers.size()) : 0; }
extern "C" void        utq_metal_set_limit_bytes(UtqMetalCtx* ctx, uint64_t limit_bytes) {
    if (ctx) ctx->limit_bytes = limit_bytes;
}

extern "C" int utq_metal_layer_dims(
    const UtqMetalCtx* ctx,
    uint32_t layer_idx,
    uint32_t* out_experts,
    uint32_t* out_hidden,
    uint32_t* out_inter
) {
    if (!ctx) return -1;
    auto it = ctx->layers.find(layer_idx);
    if (it == ctx->layers.end() || !it->second.loaded) return -2;
    if (out_experts) *out_experts = it->second.gate.E;
    if (out_hidden)  *out_hidden  = it->second.gate.K;
    if (out_inter)   *out_inter   = it->second.gate.N;
    return 0;
}

static bool parse_u32_str(id obj, uint32_t* out) {
    if (!obj) return false;
    if ([obj isKindOfClass:[NSNumber class]]) {
        if (CFGetTypeID((__bridge CFTypeRef)obj) == CFBooleanGetTypeID()) return false;
        long long v = [obj longLongValue];
        if (v < 0 || v > 0xFFFFFFFFll) return false;
        *out = static_cast<uint32_t>(v);
        return true;
    }
    if ([obj isKindOfClass:[NSString class]]) {
        const char* s = [(NSString*)obj UTF8String];
        if (!s || !s[0] || s[0] == '-') return false;
        char* end = nullptr;
        unsigned long v = strtoul(s, &end, 0);
        if (!end || *end != '\0' || v > 0xFFFFFFFFul) return false;
        *out = static_cast<uint32_t>(v);
        return true;
    }
    return false;
}

static int load_shard(
    UtqMetalCtx* ctx, uint32_t layer_idx, const char* shard_path, const char* dense_prefix,
    uint32_t req_rate_x2, uint32_t req_cb_id, char* err_buf, size_t err_cap
) {
    if (!ctx || !shard_path) { set_err(err_buf, err_cap, "Invalid args"); return -1; }
    if (!dense_prefix && ctx->layers.find(layer_idx) != ctx->layers.end()) {
        set_err(err_buf, err_cap, "Duplicate layer_idx");
        return -1;
    }
    @autoreleasepool {
        int fd = open(shard_path, O_RDONLY);
        if (fd < 0) { set_err(err_buf, err_cap, "Failed opening shard"); return -2; }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); set_err(err_buf, err_cap, "Bad shard stat"); return -2; }
        size_t fsize = size_t(st.st_size);
        void* map = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) { close(fd); set_err(err_buf, err_cap, "mmap failed"); return -3; }

        uint64_t hlen = 0;
        memcpy(&hlen, map, 8);
        if (hlen == 0 || hlen > (128ull << 20) || 8ull + hlen > fsize) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, "Invalid safetensors header length");
            return -4;
        }
        const uint64_t data_start = 8ull + hlen;
        const bool aligned_16kb = ((data_start % ALIGN_BYTES) == 0u);
        if (!dense_prefix && !aligned_16kb) {
            fprintf(stderr,
                    "[utq-metal] WARN: %s data_start=%llu is not 16KB aligned; falling back to buffered MTLBuffer\n",
                    shard_path, (unsigned long long)data_start);
        }
        NSData* jd = [NSData dataWithBytesNoCopy:(uint8_t*)map + 8 length:(NSUInteger)hlen freeWhenDone:NO];
        NSError* jerr = nil;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:jd options:0 error:&jerr];
        if (!root || jerr || ![root isKindOfClass:[NSDictionary class]]) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, "Bad safetensors JSON");
            return -5;
        }

        // Strict metadata validation: min_reader_version, required_features_json, mul_const, bit_order
        uint32_t meta_rate = 0, meta_cb = 0xFFFFFFFFu;
        bool has_per_expert_feature = false, declares_high = false, uses_high = false;
        NSDictionary* meta = root[@"__metadata__"];
        if (!meta || ![meta isKindOfClass:[NSDictionary class]]) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, "Missing __metadata__ block in utq.v1 shard");
            return -5;
        }
        {
            if (dense_prefix && ((meta[@"schema_version"] && ![meta[@"schema_version"] isEqual:@"utq.v1"]) ||
                                 (meta[@"format"] && ![meta[@"format"] isEqual:@"utq.v1"]))) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Unsupported dense shard format");
                return -5;
            }
            if (id mv = meta[@"min_reader_version"]) {
                uint32_t mver = 0;
                if (!parse_u32_str(mv, &mver) || mver < 1u || mver > MAX_READER_VERSION) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Unsupported min_reader_version in utq shard");
                    return -5;
                }
            }
            if (id rf = meta[@"required_features_json"]) {
                if (![rf isKindOfClass:[NSString class]]) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Invalid required_features_json type in utq shard");
                    return -5;
                }
                NSData* rfd = [(NSString*)rf dataUsingEncoding:NSUTF8StringEncoding];
                id parsed_rf = rfd ? [NSJSONSerialization JSONObjectWithData:rfd options:0 error:nil] : nil;
                if (!parsed_rf || ![parsed_rf isKindOfClass:[NSArray class]]) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Malformed required_features_json in utq shard");
                    return -5;
                }
                for (id feat in (NSArray*)parsed_rf) {
                    if (![feat isKindOfClass:[NSString class]]) {
                        munmap(map, fsize); close(fd);
                        set_err(err_buf, err_cap, "Unsupported mandatory feature in required_features_json");
                        return -5;
                    }
                    NSString* fs = (NSString*)feat;
                    if ([fs isEqualToString:@"per_expert_bpw"]) {
                        has_per_expert_feature = true;
                    } else if ([fs isEqualToString:@"rate_high"]) {
                        declares_high = true;
                    } else if (![fs isEqualToString:@"lsb_ring"] &&
                               ![fs isEqualToString:@"packed_1bit_u32_signs"] &&
                               ![fs isEqualToString:@"embedding"] &&
                               ![fs isEqualToString:@"tied_weights"] &&
                               ![fs isEqualToString:@"rate_1p0"]) {
                        munmap(map, fsize); close(fd);
                        set_err(err_buf, err_cap, "Unsupported mandatory feature in required_features_json");
                        return -5;
                    }
                }
            }
            if (id ro = meta[@"rot_out"]) {
                bool ok_ro = false;
                if ([ro isKindOfClass:[NSNumber class]] &&
                    CFGetTypeID((__bridge CFTypeRef)ro) == CFBooleanGetTypeID()) {
                    ok_ro = ![ro boolValue];
                } else if ([ro isKindOfClass:[NSString class]]) {
                    NSString* low = [(NSString*)ro lowercaseString];
                    ok_ro = ([low isEqualToString:@"false"] || [low isEqualToString:@"0"]);
                }
                if (!ok_ro) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Unsupported rot_out in utq.v1 shard (expected false)");
                    return -5;
                }
            }
            if (id tb = meta[@"tail_bite"]) {
                bool ok_tb = false;
                if ([tb isKindOfClass:[NSNumber class]] &&
                    CFGetTypeID((__bridge CFTypeRef)tb) == CFBooleanGetTypeID()) {
                    ok_tb = [tb boolValue];
                } else if ([tb isKindOfClass:[NSString class]]) {
                    NSString* low = [(NSString*)tb lowercaseString];
                    ok_tb = ([low isEqualToString:@"true"] || [low isEqualToString:@"1"]);
                }
                if (!ok_tb) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Unsupported tail_bite in utq.v1 shard (expected true)");
                    return -5;
                }
            }
            if (id sd = meta[@"signs_dtype"]) {
                if (![sd isKindOfClass:[NSString class]] || ![(NSString*)sd isEqualToString:@"packed_1bit_u32"]) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Unsupported signs_dtype in utq.v1 shard (expected packed_1bit_u32)");
                    return -5;
                }
            }
            if (id ts = meta[@"tile_shape"]) {
                if (![ts isKindOfClass:[NSString class]] || ![(NSString*)ts isEqualToString:@"32x8"]) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Unsupported tile_shape in utq.v1 shard (expected 32x8)");
                    return -5;
                }
            }
            if (id hb = meta[@"hadamard_block"]) {
                uint32_t hval = 0u;
                if (!parse_u32_str(hb, &hval) || hval != HADAMARD_BLOCK) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Unsupported hadamard_block in utq.v1 shard (expected 128)");
                    return -5;
                }
            }
            if (id sf = meta[@"scale_factor"]) {
                double sfv = 0.0;
                bool ok_sf = false;
                if ([sf isKindOfClass:[NSNumber class]] &&
                    CFGetTypeID((__bridge CFTypeRef)sf) != CFBooleanGetTypeID()) {
                    sfv = [sf doubleValue];
                    ok_sf = true;
                } else if ([sf isKindOfClass:[NSString class]]) {
                    const char* s = [(NSString*)sf UTF8String];
                    char* end = nullptr;
                    if (s && s[0]) {
                        sfv = strtod(s, &end);
                        ok_sf = (end && *end == '\0');
                    }
                }
                if (!ok_sf || !std::isfinite(sfv) || sfv != 128.0) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Invalid scale_factor (expected 128.0)");
                    return -5;
                }
            }
            uint32_t mval = 0;
            if (!parse_u32_str(meta[@"mul_const"], &mval) || mval != MUL_CONST) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Missing or invalid mul_const (expected 0x6B859E4D)");
                return -5;
            }
            NSString* bo = meta[@"bit_order"];
            if (!bo || ![bo isKindOfClass:[NSString class]] || ![bo isEqualToString:@"lsb_ring"]) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Missing or invalid bit_order (expected lsb_ring)");
                return -5;
            }
            if (meta[@"bpw_x2"] != nil) {
                if (!parse_u32_str(meta[@"bpw_x2"], &meta_rate) || meta_rate < 2u || meta_rate > 16u) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Invalid bpw_x2 in shard metadata");
                    return -5;
                }
            }
            if (meta[@"codebook_id"] != nil) {
                if (!parse_u32_str(meta[@"codebook_id"], &meta_cb) || meta_cb > 2u) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Invalid codebook_id in shard metadata");
                    return -5;
                }
            }
        }

        NSDictionary* cb_map = nil;
        if (id cb_raw = meta[@"codebook_map_json"]) {
            if (![cb_raw isKindOfClass:[NSString class]]) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Invalid codebook_map_json type in shard metadata");
                return -5;
            }
            NSData* cbd = [(NSString*)cb_raw dataUsingEncoding:NSUTF8StringEncoding];
            id parsed = cbd ? [NSJSONSerialization JSONObjectWithData:cbd options:0 error:nil] : nil;
            if (!parsed || ![parsed isKindOfClass:[NSDictionary class]]) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Invalid codebook_map_json in shard metadata");
                return -5;
            }
            cb_map = (NSDictionary*)parsed;
            for (id ck in cb_map) {
                uint32_t cv_u32 = 0xFFFFFFFFu;
                if (!parse_u32_str(cb_map[ck], &cv_u32) || cv_u32 > 2u) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Invalid entry in codebook_map_json");
                    return -5;
                }
                if (meta_cb != 0xFFFFFFFFu && cv_u32 != meta_cb) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Shard codebook_id conflicts with codebook_map_json");
                    return -5;
                }
            }
        }

        NSDictionary* rate_map = nil;
        if (id rm_raw = meta[@"bpw_x2_map_json"]) {
            if (![rm_raw isKindOfClass:[NSString class]]) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Invalid bpw_x2_map_json type in shard metadata");
                return -5;
            }
            NSData* rmd = [(NSString*)rm_raw dataUsingEncoding:NSUTF8StringEncoding];
            id parsed = rmd ? [NSJSONSerialization JSONObjectWithData:rmd options:0 error:nil] : nil;
            if (!parsed || ![parsed isKindOfClass:[NSDictionary class]]) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Invalid bpw_x2_map_json in shard metadata");
                return -5;
            }
            rate_map = (NSDictionary*)parsed;
            for (id rk in rate_map) {
                uint32_t rv_u32 = 0u;
                if (!parse_u32_str(rate_map[rk], &rv_u32) || rv_u32 < 2u || rv_u32 > 16u) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Invalid entry in bpw_x2_map_json");
                    return -5;
                }
                if (meta_rate != 0u && rv_u32 != meta_rate) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Shard bpw_x2 conflicts with bpw_x2_map_json");
                    return -5;
                }
            }
        }

        NSDictionary* su_alias_map = nil;
        if (id sm_raw = meta[@"signs_alias_json"]) {
            if (![sm_raw isKindOfClass:[NSString class]]) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Invalid signs_alias_json type in shard metadata");
                return -5;
            }
            NSData* smd = [(NSString*)sm_raw dataUsingEncoding:NSUTF8StringEncoding];
            id parsed = smd ? [NSJSONSerialization JSONObjectWithData:smd options:0 error:nil] : nil;
            if (!parsed || ![parsed isKindOfClass:[NSDictionary class]]) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Invalid signs_alias_json in shard metadata");
                return -5;
            }
            su_alias_map = (NSDictionary*)parsed;
        }

        uint32_t rate_x2 = (req_rate_x2 != 0u) ? req_rate_x2 : meta_rate;
        uint32_t cb_id   = (req_cb_id != 0xFFFFFFFFu) ? req_cb_id : meta_cb;
        if (meta_rate != 0u && req_rate_x2 != 0u && meta_rate != req_rate_x2) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, "CLI rate_x2 conflicts with shard metadata");
            return -5;
        }
        if (meta_cb != 0xFFFFFFFFu && req_cb_id != 0xFFFFFFFFu && meta_cb != req_cb_id) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, "Caller codebook_id conflicts with shard metadata");
            return -5;
        }
        if ((rate_x2 != 0u && (rate_x2 < 2u || rate_x2 > 16u)) ||
            (cb_id != 0xFFFFFFFFu && cb_id > 2u)) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, "Invalid rate_x2 / cb_id");
            return -5;
        }

        size_t plen = fsize - size_t(data_start);
        size_t alen = (plen + ALIGN_BYTES - 1u) & ~size_t(ALIGN_BYTES - 1u);
        if (!dense_prefix && ctx->limit_bytes > 0u && (ctx->wired_bytes + plen) > ctx->limit_bytes) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, "Wired memory limit exceeded");
            return -6;
        }

        // Global safetensors span validation + orphan/ambiguous v2 projection checks
        {
            std::vector<std::pair<uint64_t, uint64_t>> spans;
            std::set<std::string> trellis_pfxs, flat_pfxs, rate_pfxs, cb_pfxs;
            for (id k_obj in root) {
                if (![k_obj isKindOfClass:[NSString class]]) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Non-string key in safetensors header");
                    return -5;
                }
                NSString* ks = (NSString*)k_obj;
                if ([ks isEqualToString:@"__metadata__"]) continue;
                id info_obj = root[ks];
                if (![info_obj isKindOfClass:[NSDictionary class]]) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Malformed tensor entry in safetensors header");
                    return -5;
                }
                NSDictionary* info = (NSDictionary*)info_obj;
                NSArray* offs = info[@"data_offsets"];
                if (!offs || ![offs isKindOfClass:[NSArray class]] || [offs count] != 2 ||
                    ![offs[0] isKindOfClass:[NSNumber class]] || ![offs[1] isKindOfClass:[NSNumber class]]) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Malformed data_offsets in safetensors header");
                    return -5;
                }
                uint64_t s = [offs[0] unsignedLongLongValue];
                uint64_t e = [offs[1] unsignedLongLongValue];
                if (s > e || e > plen) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Out-of-bounds tensor data_offsets in shard");
                    return -5;
                }
                spans.emplace_back(s, e);
                std::string kstr([ks UTF8String]);
                auto ends_with = [&](const char* suf) -> bool {
                    size_t sl = strlen(suf);
                    return kstr.size() > sl && kstr.compare(kstr.size() - sl, sl, suf) == 0;
                };
                static constexpr char kSufTrellis[]     = ".trellis";
                static constexpr char kSufTrellisFlat[] = ".trellis_flat";
                static constexpr char kSufExpertBpw[]   = ".expert_bpw_x2";
                static constexpr char kSufExpertCb[]    = ".expert_codebook_id";
                if (ends_with(kSufTrellis)) {
                    NSArray* shape = info[@"shape"];
                    uint32_t nw = 0;
                    if (![shape isKindOfClass:[NSArray class]] || !parse_u32_str(shape.lastObject, &nw) ||
                        nw < 8u || nw > 64u || nw % 4u) {
                        munmap(map, fsize); close(fd);
                        set_err(err_buf, err_cap, "Invalid trellis width");
                        return -5;
                    }
                    uses_high |= nw >= 52u;
                } else if (ends_with(kSufExpertBpw)) {
                    const auto* rates = static_cast<const uint8_t*>(map) + data_start;
                    for (uint64_t i = s; i < e; ++i) {
                        if (rates[i] < 2u || rates[i] > 16u) {
                            munmap(map, fsize); close(fd);
                            set_err(err_buf, err_cap, "Invalid per-expert precision");
                            return -5;
                        }
                        uses_high |= rates[i] >= 13u;
                    }
                }
                if (ends_with(kSufTrellis))
                    trellis_pfxs.insert(kstr.substr(0, kstr.size() - (sizeof(kSufTrellis) - 1u)));
                else if (ends_with(kSufTrellisFlat))
                    flat_pfxs.insert(kstr.substr(0, kstr.size() - (sizeof(kSufTrellisFlat) - 1u)));
                else if (ends_with(kSufExpertBpw))
                    rate_pfxs.insert(kstr.substr(0, kstr.size() - (sizeof(kSufExpertBpw) - 1u)));
                else if (ends_with(kSufExpertCb))
                    cb_pfxs.insert(kstr.substr(0, kstr.size() - (sizeof(kSufExpertCb) - 1u)));
            }
            if (uses_high != declares_high) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "rate_high declaration disagrees with tensor precisions");
                return -5;
            }
            std::sort(spans.begin(), spans.end());
            uint64_t cur_off = 0ull;
            for (size_t si = 0; si < spans.size(); ++si) {
                if (spans[si].first != cur_off) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Non-contiguous or overlapping tensor data_offsets in shard");
                    return -5;
                }
                cur_off = spans[si].second;
            }
            if (cur_off != plen) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Trailing bytes after last tensor in shard payload");
                return -5;
            }
            for (const std::string& p : flat_pfxs) {
                if (trellis_pfxs.count(p) != 0u) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Ambiguous projection has both .trellis and .trellis_flat");
                    return -5;
                }
            }
            for (const std::string& p : rate_pfxs) {
                if (flat_pfxs.count(p) == 0u) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Orphan .expert_bpw_x2 without .trellis_flat");
                    return -5;
                }
            }
            for (const std::string& p : cb_pfxs) {
                if (flat_pfxs.count(p) == 0u) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Orphan .expert_codebook_id without .trellis_flat");
                    return -5;
                }
            }
            if (!flat_pfxs.empty()) {
                if (!has_per_expert_feature) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "trellis_flat requires \"per_expert_bpw\" feature in required_features_json");
                    return -5;
                }
                for (id k_obj in root) {
                    if (![k_obj isKindOfClass:[NSString class]]) continue;
                    NSString* ks = (NSString*)k_obj;
                    if ([ks isEqualToString:@"__metadata__"]) continue;
                    NSDictionary* info = (NSDictionary*)root[ks];
                    NSString* dt = info[@"dtype"];
                    NSArray* offs = info[@"data_offsets"];
                    if ([dt isKindOfClass:[NSString class]] &&
                        ([dt isEqualToString:@"U32"] || [dt isEqualToString:@"F32"] || [dt isEqualToString:@"I32"])) {
                        uint64_t s = [offs[0] unsignedLongLongValue];
                        if ((s & 3ull) != 0ull) {
                            munmap(map, fsize); close(fd);
                            set_err(err_buf, err_cap, "Misaligned multibyte tensor in per-expert shard (place U8 tables last)");
                            return -5;
                        }
                    }
                }
            }
            if (!trellis_pfxs.empty() && cb_id == UTQ_CODEBOOK_AUTO && !cb_map) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap,
                        "Missing codebook_id and codebook_map_json in shard. Pass an explicit codebook_id.");
                return -5;
            }
        }

        auto check_bounds = [&](NSDictionary* info, uint64_t expected_bytes, uint64_t* out_off, bool align4 = true) -> bool {
            if (!info || ![info isKindOfClass:[NSDictionary class]]) return false;
            NSArray* offs = info[@"data_offsets"];
            if (!offs || ![offs isKindOfClass:[NSArray class]] || [offs count] != 2) return false;
            uint64_t s = 0ull, e = 0ull;
            if (!parse_offset_u64(offs[0], &s) || !parse_offset_u64(offs[1], &e)) return false;
            if (s > e || e > plen || (e - s) != expected_bytes || (align4 && (s % 4u) != 0u)) return false;
            *out_off = s;
            return true;
        };

        const uint8_t* map_pbase = static_cast<const uint8_t*>(map) + data_start;
        std::string load_err;
        auto load_proj = [&](const std::string& pfx, ProjOffsets& dst) -> bool {
            dst = ProjOffsets{};
            NSString* ns_pfx = [NSString stringWithUTF8String:pfx.c_str()];
            id tw_raw = root[[NSString stringWithUTF8String:(pfx + ".trellis").c_str()]];
            id tf_raw = root[[NSString stringWithUTF8String:(pfx + ".trellis_flat").c_str()]];
            id sr_raw = root[[NSString stringWithUTF8String:(pfx + ".scales").c_str()]];
            NSString* direct_su_key = [NSString stringWithUTF8String:(pfx + ".signs").c_str()];
            id direct_su_raw = root[direct_su_key];
            if ((!tw_raw && !tf_raw) || !sr_raw) return false;
            if (tw_raw && tf_raw) {
                load_err = "Ambiguous projection has both .trellis and .trellis_flat (" + pfx + ")";
                return false;
            }
            if (![sr_raw isKindOfClass:[NSDictionary class]]) return false;
            if (tw_raw && ![tw_raw isKindOfClass:[NSDictionary class]]) return false;
            if (tf_raw && ![tf_raw isKindOfClass:[NSDictionary class]]) return false;
            id su_raw = direct_su_raw;
            if (su_alias_map && su_alias_map[ns_pfx]) {
                id al = su_alias_map[ns_pfx];
                if (![al isKindOfClass:[NSString class]] || [(NSString*)al length] == 0 ||
                    (dense_prefix && ![(NSString*)al hasSuffix:@".signs"])) {
                    load_err = "Invalid signs_alias_json target for " + pfx;
                    return false;
                }
                if (direct_su_raw && ![(NSString*)al isEqualToString:direct_su_key]) {
                    load_err = "Conflicting direct signs and signs_alias_json for " + pfx;
                    return false;
                }
                if (!direct_su_raw) {
                    if ([(NSString*)al isEqualToString:@"__metadata__"]) {
                        load_err = "Invalid signs_alias_json target for " + pfx;
                        return false;
                    }
                    su_raw = root[(NSString*)al];
                    if (!su_raw) {
                        load_err = "Broken same-shard signs_alias_json target for " + pfx;
                        return false;
                    }
                }
            }
            NSDictionary* sr = (NSDictionary*)sr_raw;
            NSDictionary* su = (su_raw && [su_raw isKindOfClass:[NSDictionary class]]) ? (NSDictionary*)su_raw : nil;
            if (!su) {
                load_err = "Missing .signs tensor (and no valid same-shard signs_alias_json target) for " + pfx;
                return false;
            }
            if (![sr[@"dtype"] isKindOfClass:[NSString class]] || ![sr[@"dtype"] isEqualToString:@"F32"]) return false;

            if (tf_raw) {
                if (dense_prefix) return false;
                if (!has_per_expert_feature) {
                    load_err = "trellis_flat requires \"per_expert_bpw\" feature (" + pfx + ")";
                    return false;
                }
                if (req_rate_x2 != UTQ_BPW_X2_AUTO || req_cb_id != UTQ_CODEBOOK_AUTO ||
                    meta_rate != 0u || meta_cb != 0xFFFFFFFFu ||
                    (rate_map && rate_map[ns_pfx]) || (cb_map && cb_map[ns_pfx])) {
                    load_err = "Conflicting scalar bpw/codebook metadata on ragged .trellis_flat (" + pfx + ")";
                    return false;
                }
                id er_raw = root[[NSString stringWithUTF8String:(pfx + ".expert_bpw_x2").c_str()]];
                id ec_raw = root[[NSString stringWithUTF8String:(pfx + ".expert_codebook_id").c_str()]];
                if (!er_raw || !ec_raw ||
                    ![er_raw isKindOfClass:[NSDictionary class]] || ![ec_raw isKindOfClass:[NSDictionary class]]) {
                    load_err = "Missing .expert_bpw_x2 or .expert_codebook_id for .trellis_flat (" + pfx + ")";
                    return false;
                }
                NSDictionary* tf = (NSDictionary*)tf_raw;
                NSDictionary* er = (NSDictionary*)er_raw;
                NSDictionary* ec = (NSDictionary*)ec_raw;
                if (![tf[@"dtype"] isKindOfClass:[NSString class]] || ![tf[@"dtype"] isEqualToString:@"U32"]) return false;
                if (![er[@"dtype"] isKindOfClass:[NSString class]] || ![er[@"dtype"] isEqualToString:@"U8"]) return false;
                if (![ec[@"dtype"] isKindOfClass:[NSString class]] || ![ec[@"dtype"] isEqualToString:@"U8"]) return false;

                NSArray* sr_sh = sr[@"shape"];
                NSArray* tf_sh = tf[@"shape"];
                NSArray* er_sh = er[@"shape"];
                NSArray* ec_sh = ec[@"shape"];
                if (!sr_sh || ![sr_sh isKindOfClass:[NSArray class]] || [sr_sh count] != 2 ||
                    !tf_sh || ![tf_sh isKindOfClass:[NSArray class]] || [tf_sh count] != 1 ||
                    !er_sh || ![er_sh isKindOfClass:[NSArray class]] || [er_sh count] != 1 ||
                    !ec_sh || ![ec_sh isKindOfClass:[NSArray class]] || [ec_sh count] != 1) {
                    load_err = "Malformed shapes on ragged per-expert projection (" + pfx + ")";
                    return false;
                }
                if (![sr_sh[0] isKindOfClass:[NSNumber class]] || ![sr_sh[1] isKindOfClass:[NSNumber class]] ||
                    ![tf_sh[0] isKindOfClass:[NSNumber class]] ||
                    ![er_sh[0] isKindOfClass:[NSNumber class]] || ![ec_sh[0] isKindOfClass:[NSNumber class]]) {
                    load_err = "Malformed non-numeric shape on ragged projection (" + pfx + ")";
                    return false;
                }
                const uint64_t E64 = [sr_sh[0] unsignedLongLongValue];
                const uint64_t N64 = [sr_sh[1] unsignedLongLongValue];
                const uint64_t total_words = [tf_sh[0] unsignedLongLongValue];
                if (E64 == 0ull || N64 == 0ull || E64 > 0x7FFFFFFFull || N64 > 0x7FFFFFFFull ||
                    [er_sh[0] unsignedLongLongValue] != E64 || [ec_sh[0] unsignedLongLongValue] != E64) {
                    load_err = "Invalid E/N dimensions on ragged projection (" + pfx + ")";
                    return false;
                }
                const uint32_t E = static_cast<uint32_t>(E64);
                const uint32_t N = static_cast<uint32_t>(N64);
                if ((N % TILE_ROWS) != 0u) return false;

                uint32_t K = 0u;
                if (![su[@"dtype"] isKindOfClass:[NSString class]] || ![su[@"dtype"] isEqualToString:@"U32"]) return false;
                NSArray* sush = su[@"shape"];
                if (!sush || ![sush isKindOfClass:[NSArray class]]) return false;
                for (NSUInteger si = 0; si < [sush count]; ++si) {
                    if (![sush[si] isKindOfClass:[NSNumber class]]) return false;
                }
                if ([sush count] == 1) {
                    uint64_t kw = [sush[0] unsignedLongLongValue];
                    if (kw == 0ull || kw > (0x7FFFFFFFull / 32ull)) return false;
                    K = static_cast<uint32_t>(kw * 32ull);
                    dst.su_shared = 1u;
                    if (!check_bounds(su, kw * 4ull, &dst.su_off, true)) return false;
                } else if ([sush count] == 2 && [sush[0] unsignedLongLongValue] == E64) {
                    uint64_t kw = [sush[1] unsignedLongLongValue];
                    if (kw == 0ull || kw > (0x7FFFFFFFull / 32ull) || E64 > ((UINT64_MAX / 4ull) / kw)) return false;
                    K = static_cast<uint32_t>(kw * 32ull);
                    dst.su_shared = 0u;
                    if (!check_bounds(su, E64 * kw * 4ull, &dst.su_off, true)) return false;
                } else {
                    return false;
                }
                if (K == 0u || (K % HADAMARD_BLOCK) != 0u) return false;

                uint64_t er_off = 0ull, ec_off = 0ull;
                if (uint64_t(E) > ((UINT64_MAX / 4ull) / uint64_t(N))) return false;
                if (!check_bounds(sr, uint64_t(E) * uint64_t(N) * 4ull, &dst.srow_off, true)) return false;
                if (!check_bounds(er, uint64_t(E), &er_off, false)) return false;
                if (!check_bounds(ec, uint64_t(E), &ec_off, false)) return false;
                if (total_words > (UINT64_MAX / 4ull) ||
                    !check_bounds(tf, total_words * 4ull, &dst.trellis_off, true)) return false;

                const uint8_t* er_ptr = map_pbase + er_off;
                const uint8_t* ec_ptr = map_pbase + ec_off;
                const uint64_t tiles_per_exp = uint64_t(N / TILE_ROWS) * uint64_t(K / TILE_COLS);
                std::vector<uint8_t> h_rcb(E, 0u);
                dst.h_rate.assign(E, 0u);
                dst.h_word_off.assign(E, 0ull);
                uint64_t off_words = 0ull;
                uint32_t pmask = 0u;
                for (uint32_t e = 0u; e < E; ++e) {
                    const uint32_t er_v = er_ptr[e];
                    const uint32_t ec_v = ec_ptr[e];
                    if (!valid_cb_rate(ec_v, er_v)) {
                        load_err = "Invalid per-expert (cb_id, rate_x2) in " + pfx;
                        return false;
                    }
                    h_rcb[e] = static_cast<uint8_t>((ec_v << 5u) | er_v);
                    dst.h_rate[e] = static_cast<uint8_t>(er_v);
                    dst.h_word_off[e] = off_words;
                    const uint64_t exp_words = tiles_per_exp * uint64_t(er_v) * 4ull;
                    if (exp_words > total_words || off_words > total_words - exp_words) {
                        load_err = "trellis_flat word count overflow or short payload (" + pfx + ")";
                        return false;
                    }
                    off_words += exp_words;
                    pmask |= (1u << pair_bit(ec_v, er_v));
                }
                if (off_words != total_words) {
                    load_err = "trellis_flat length mismatch vs sum of per-expert rates (" + pfx + ")";
                    return false;
                }
                dst.e_rate_cb_buf = [ctx->dev newBufferWithBytes:h_rcb.data()
                                                          length:E
                                                         options:MTLResourceStorageModeShared];
                dst.e_word_off_buf = [ctx->dev newBufferWithBytes:dst.h_word_off.data()
                                                           length:size_t(E) * sizeof(uint64_t)
                                                          options:MTLResourceStorageModeShared];
                if (!dst.e_rate_cb_buf || !dst.e_word_off_buf) {
                    load_err = "Failed allocating Metal metadata buffers for ragged projection";
                    return false;
                }
                dst.is_ragged = true;
                dst.pair_mask = pmask;
                dst.E = E; dst.N = N; dst.K = K;
                dst.rate_x2 = 0u; dst.cb_id = 0xFFFFFFFFu;
                return true;
            }

            NSDictionary* tw = (NSDictionary*)tw_raw;
            if (![tw[@"dtype"] isKindOfClass:[NSString class]] || ![tw[@"dtype"] isEqualToString:@"U32"]) return false;
            NSArray* sh = tw[@"shape"];
            const NSUInteger lead = dense_prefix ? 0 : 1;
            if (![sh isKindOfClass:[NSArray class]] || [sh count] != lead + 3) return false;
            uint32_t E = 1u, n_rt = 0u, n_cb = 0u, nw = 0u;
            if ((lead && !parse_shape_dim_u32(sh[0], &E)) || !parse_shape_dim_u32(sh[lead], &n_rt) ||
                !parse_shape_dim_u32(sh[lead + 1], &n_cb) || !parse_shape_dim_u32(sh[lead + 2], &nw)) {
                load_err = "Malformed or out-of-range trellis shape entry";
                return false;
            }
            if (E == 0u || n_rt == 0u || n_cb == 0u || (nw % 4u) != 0u ||
                E > uint32_t(INT32_MAX) ||
                n_rt > (uint32_t(INT32_MAX) / TILE_ROWS) ||
                n_cb > (uint32_t(INT32_MAX) / TILE_COLS)) {
                load_err = "Invalid or out-of-range trellis geometry";
                return false;
            }
            uint32_t p_rate = nw / 4u;
            if (p_rate < 2u || p_rate > 16u) return false;
            if (req_rate_x2 != 0u && p_rate != req_rate_x2) {
                load_err = "CLI rate_x2 conflicts with per-projection trellis width (" + pfx + ")";
                return false;
            }
            if (meta_rate != 0u && p_rate != meta_rate) {
                load_err = "Metadata rate_x2 conflicts with per-projection trellis width (" + pfx + ")";
                return false;
            }
            if (rate_map && rate_map[ns_pfx]) {
                uint32_t rm_r = 0u;
                if (!parse_u32_str(rate_map[ns_pfx], &rm_r) || rm_r != p_rate) {
                    load_err = "bpw_x2_map_json conflicts with per-projection trellis width (" + pfx + ")";
                    return false;
                }
            }
            uint32_t p_cb = 0xFFFFFFFFu;
            if (cb_map) {
                id cv = cb_map[ns_pfx];
                if (!cv) {
                    load_err = "codebook_map_json missing entry for projection " + pfx;
                    return false;
                }
                if (!parse_u32_str(cv, &p_cb) || p_cb > 2u) {
                    load_err = "Invalid codebook_map_json entry for projection " + pfx;
                    return false;
                }
                if (meta_cb != 0xFFFFFFFFu && p_cb != meta_cb) {
                    load_err = "Shard codebook_id conflicts with codebook_map_json (" + pfx + ")";
                    return false;
                }
                if (req_cb_id != 0xFFFFFFFFu && p_cb != req_cb_id) {
                    load_err = "Caller codebook_id conflicts with per-projection codebook_map_json (" + pfx + ")";
                    return false;
                }
            } else {
                p_cb = cb_id;
            }
            if (!valid_cb_rate(p_cb, p_rate)) {
                load_err = "Invalid (rate_x2, cb_id) pairing for projection " + pfx;
                return false;
            }
            uint32_t N = n_rt * TILE_ROWS;
            uint32_t K = n_cb * TILE_COLS;
            if ((N % TILE_ROWS) != 0u || (K % HADAMARD_BLOCK) != 0u) return false;

            NSArray* srsh = sr[@"shape"];
            uint32_t sr_e = 1u, sr_n = 0u;
            if (![srsh isKindOfClass:[NSArray class]] || [srsh count] != lead + 1 ||
                (lead && !parse_shape_dim_u32(srsh[0], &sr_e)) || !parse_shape_dim_u32(srsh[lead], &sr_n) ||
                sr_e != E || sr_n != N) {
                load_err = "Bad projection scales shape";
                return false;
            }

            uint64_t tw_bytes = 0ull, sr_bytes = 0ull, tmp_u64 = 0ull;
            if (!checked_mul_u64(uint64_t(E), uint64_t(n_rt), &tmp_u64) ||
                !checked_mul_u64(tmp_u64, uint64_t(n_cb), &tmp_u64) ||
                !checked_mul_u64(tmp_u64, uint64_t(nw), &tmp_u64) ||
                !checked_mul_u64(tmp_u64, 4ull, &tw_bytes) ||
                !checked_mul_u64(uint64_t(E), uint64_t(N), &tmp_u64) ||
                !checked_mul_u64(tmp_u64, 4ull, &sr_bytes)) {
                load_err = "Tensor byte length overflow";
                return false;
            }
            if (!check_bounds(tw, tw_bytes, &dst.trellis_off, true)) return false;
            if (!check_bounds(sr, sr_bytes, &dst.srow_off, true)) return false;

            if (![su[@"dtype"] isKindOfClass:[NSString class]] || ![su[@"dtype"] isEqualToString:@"U32"]) return false;
            NSArray* sush = su[@"shape"];
            if (!sush || ![sush isKindOfClass:[NSArray class]]) return false;
            uint32_t su_d0 = 0u, su_d1 = 0u;
            uint64_t su_bytes = 0ull;
            if ([sush count] == 1) {
                if (!parse_shape_dim_u32(sush[0], &su_d0) || su_d0 != (K / 32u)) return false;
                if (!checked_mul_u64(uint64_t(K / 32u), 4ull, &su_bytes)) return false;
                dst.su_shared = 1u;
                if (!check_bounds(su, su_bytes, &dst.su_off)) return false;
            } else if (!dense_prefix && [sush count] == 2) {
                if (!parse_shape_dim_u32(sush[0], &su_d0) || !parse_shape_dim_u32(sush[1], &su_d1) ||
                    su_d0 != E || su_d1 != (K / 32u)) return false;
                if (!checked_mul_u64(uint64_t(E), uint64_t(K / 32u), &tmp_u64) ||
                    !checked_mul_u64(tmp_u64, 4ull, &su_bytes)) {
                    load_err = "Signs tensor byte length overflow";
                    return false;
                }
                dst.su_shared = 0u;
                if (!check_bounds(su, su_bytes, &dst.su_off, true)) return false;
            } else {
                return false;
            }
            dst.E = E; dst.N = N; dst.K = K;
            dst.rate_x2 = p_rate; dst.cb_id = p_cb;
            dst.pair_mask = (1u << pair_bit(p_cb, p_rate));
            return true;
        };

        if (dense_prefix) {
            ProjOffsets pr;
            NSString* name = [NSString stringWithUTF8String:dense_prefix];
            if (!name || !load_proj(dense_prefix, pr)) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, load_err.empty() ? "Invalid dense projection" : load_err.c_str());
                return -7;
            }
            LoadedDense d = {pr.N, pr.K, pr.N, pr.K, pr.rate_x2, pr.cb_id, nil, nil, nil};
            if (id raw = meta[@"orig_shapes_json"]) {
                NSData* data = [raw isKindOfClass:[NSString class]]
                    ? [raw dataUsingEncoding:NSUTF8StringEncoding] : nil;
                id shapes = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
                bool valid = [shapes isKindOfClass:[NSDictionary class]];
                NSArray* dims = valid ? shapes[name] : nil;
                if (!valid || (dims && (![dims isKindOfClass:[NSArray class]] || dims.count != 2 ||
                    !parse_shape_dim_u32(dims[0], &d.orig_n) || !d.orig_n || d.orig_n > d.N ||
                    !parse_shape_dim_u32(dims[1], &d.orig_k) || !d.orig_k || d.orig_k > d.K))) {
                    munmap(map, fsize); close(fd);
                    set_err(err_buf, err_cap, "Invalid dense orig_shapes_json");
                    return -7;
                }
            }
            // load_proj already checked each byte span against the mapped payload.
            const size_t words = size_t(d.N / 32u) * (d.K / 8u) * (4u * d.bpw_x2) * sizeof(uint32_t);
            const size_t scales = size_t(d.N) * sizeof(float), signs = size_t(d.K / 32u) * sizeof(uint32_t);
            const size_t bytes = words + scales + signs;
            if (ctx->limit_bytes && (bytes > ctx->limit_bytes || ctx->wired_bytes > ctx->limit_bytes - bytes)) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "Wired memory limit exceeded");
                return -6;
            }
            auto copy = [&](size_t off, size_t len) -> id<MTLBuffer> {
                if (len > ctx->dev.maxBufferLength) return nil;
                return [ctx->dev newBufferWithBytes:map_pbase + off length:len options:MTLResourceStorageModeShared];
            };
            d.words = copy(pr.trellis_off, words);
            d.scales = copy(pr.srow_off, scales);
            d.signs = copy(pr.su_off, signs);
            uint64_t fp = fnv1a_update(ctx->fingerprint, static_cast<const uint8_t*>(map) + 8, size_t(hlen));
            munmap(map, fsize); close(fd);
            if (!d.words || !d.scales || !d.signs || ctx->dense.size() >= INT32_MAX) {
                set_err(err_buf, err_cap, "Cannot allocate dense projection");
                return -2;
            }
            ctx->dense.push_back(d);
            ctx->wired_bytes += bytes;
            ctx->fingerprint = fnv1a_update(fp, dense_prefix, strlen(dense_prefix));
            return int(ctx->dense.size() - 1);
        }

        LoadedMoeLayer lay;
        lay.map_base = map; lay.map_len = fsize; lay.fd = fd;
        lay.wired_off = size_t(data_start); lay.wired_len = plen;
        lay.rate_x2 = rate_x2; lay.cb_id = cb_id;

        // Support Qwen4/GLM5.3 (`model.language_model.layers.L.mlp.experts.*`),
        // standard Qwen/Llama (`model.layers.L.mlp.experts.*`),
        // DeepSeek-V4.1 (`layers.L.ffn.experts.*`), and Kimi (`language_model.model.layers.L.block_sparse_moe.experts.*`)
        std::string qwen_lm_base = "model.language_model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
        std::string qwen_base    = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.";
        std::string ds_base      = "layers." + std::to_string(layer_idx) + ".ffn.experts.";
        std::string km_base      = "language_model.model.layers." + std::to_string(layer_idx) + ".block_sparse_moe.experts.";
        bool ok_load =
            (load_proj(qwen_lm_base + "gate_proj", lay.gate) &&
             load_proj(qwen_lm_base + "up_proj",   lay.up) &&
             load_proj(qwen_lm_base + "down_proj", lay.down)) ||
            (load_proj(qwen_base + "gate_proj", lay.gate) &&
             load_proj(qwen_base + "up_proj",   lay.up) &&
             load_proj(qwen_base + "down_proj", lay.down)) ||
            (load_proj(ds_base + "w1", lay.gate) &&
             load_proj(ds_base + "w3", lay.up) &&
             load_proj(ds_base + "w2", lay.down)) ||
            (load_proj(km_base + "w1", lay.gate) &&
             load_proj(km_base + "w3", lay.up) &&
             load_proj(km_base + "w2", lay.down));

        if (!ok_load ||
            lay.gate.E != lay.up.E || lay.gate.E != lay.down.E ||
            lay.gate.N != lay.up.N || lay.gate.K != lay.up.K ||
            lay.down.N != lay.gate.K || lay.down.K != lay.gate.N) {
            munmap(map, fsize); close(fd);
            set_err(err_buf, err_cap, load_err.empty() ? "Missing, mismatched, or out-of-bounds gate/up/down tensors" : load_err.c_str());
            return -7;
        }
        lay.rate_x2 = lay.gate.rate_x2;
        lay.cb_id   = lay.gate.cb_id;
        // Fail closed if up_proj has a distinct s_u tensor from gate_proj (fused gate/up prep assumes identical s_u)
        if (lay.up.su_off != lay.gate.su_off || lay.up.su_shared != lay.gate.su_shared) {
            const uint8_t* pbase = static_cast<const uint8_t*>(map) + data_start;
            const size_t su_bytes = size_t(lay.gate.K / 32u) * (lay.gate.su_shared ? 1u : size_t(lay.gate.E)) * 4u;
            if (lay.up.su_shared != lay.gate.su_shared ||
                memcmp(pbase + lay.gate.su_off, pbase + lay.up.su_off, su_bytes) != 0) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "up_proj.signs differs from gate_proj.signs (must share signs for fused prep)");
                return -7;
            }
        }

        // Hash shard header + payload length before unmapping (if buffered fallback is taken)
        uint64_t next_fp = fnv1a_update(ctx->fingerprint, (const uint8_t*)map + 8, size_t(hlen));
        next_fp = fnv1a_update(next_fp, &plen, sizeof(plen));

        // Default preserves zero-copy 16 KiB mmap + mlock on `utq.v1` canonical bytes; opt in via
        // UTQ_METAL_LAYOUT=lane_major for 1.000x mlocked page-aligned GPU-transcoded lane-major layout.
        const char* layout_env = getenv("UTQ_METAL_LAYOUT");
        bool want_lm = (layout_env && strcmp(layout_env, "lane_major") == 0);
        const ProjOffsets* all_prs[3] = {&lay.gate, &lay.up, &lay.down};
        if (want_lm) {
            for (int pi = 0; pi < 3 && want_lm; ++pi) {
                const ProjOffsets* pr = all_prs[pi];
                if (!pr->is_ragged) {
                    if (!try_get_pso(ctx, "utq_transcode_v1_to_lm_r" + std::to_string(pr->rate_x2)) ||
                        !try_get_pso(ctx, "utq_dec_lm_sk_cb" + std::to_string(pr->cb_id) + "_r" + std::to_string(pr->rate_x2) + "_b1")) {
                        want_lm = false;
                    }
                } else {
                    const bool has_lm_multi = (try_get_pso(ctx, "utq_dec_lm_rag_multi_sk_b1") != nil);
                    for (uint32_t m = pr->pair_mask; m != 0u; m &= (m - 1u)) {
                        uint32_t cb_i = 0u, r_i = 0u;
                        decode_pair_bit(static_cast<uint32_t>(__builtin_ctz(m)), &cb_i, &r_i);
                        if (!try_get_pso(ctx, "utq_transcode_v1_to_lm_r" + std::to_string(r_i)) ||
                            (!has_lm_multi && !try_get_pso(ctx, "utq_dec_lm_rag_sk_cb" + std::to_string(cb_i) + "_r" + std::to_string(r_i) + "_b1"))) {
                            want_lm = false;
                            break;
                        }
                    }
                }
            }
        }

        id<MTLBuffer> buf = nil;
        if (want_lm) {
            // 1.000x exact-size 16 KiB page-aligned copy + mlock + in-place GPU transcode to
            // 8-tile lane-major layout; release temporary mmap immediately after memcpy.
            void* lm_ptr = nullptr;
            if (alen == 0u || posix_memalign(&lm_ptr, ALIGN_BYTES, alen) != 0 || !lm_ptr) {
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "posix_memalign failed for lane-major shard");
                return -6;
            }
            memcpy(lm_ptr, static_cast<const uint8_t*>(map) + data_start, plen);
            if (alen > plen) {
                memset(static_cast<uint8_t*>(lm_ptr) + plen, 0, alen - plen);
            }
            munmap(map, fsize); close(fd);
            lay.map_base = nullptr;
            lay.map_len = 0;
            lay.wired_off = 0;
            lay.wired_len = 0;
            lay.fd = -1;
            const bool lm_mlocked = (mlock(lm_ptr, alen) == 0);
            lay.mlocked = lm_mlocked;
            buf = [ctx->dev newBufferWithBytesNoCopy:lm_ptr
                                              length:alen
                                             options:MTLResourceStorageModeShared
                                         deallocator:^(void* ptr, NSUInteger len) {
                if (lm_mlocked) munlock(ptr, len);
                free(ptr);
            }];
            if (!buf) {
                if (lm_mlocked) munlock(lm_ptr, alen);
                free(lm_ptr);
                set_err(err_buf, err_cap, "newBufferWithBytesNoCopy failed for lane-major shard");
                return -6;
            }
            id<MTLCommandBuffer> cb = [ctx->q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int pi = 0; pi < 3; ++pi) {
                const ProjOffsets* pr = all_prs[pi];
                uint64_t grps_per_exp = 0ull;
                if (!checked_mul_u64(uint64_t(pr->N / 32u), uint64_t(pr->K / 64u), &grps_per_exp) ||
                    grps_per_exp == 0ull) {
                    [enc endEncoding];
                    set_err(err_buf, err_cap, "Lane-major transcode group count overflow");
                    return -6;
                }
                if (!pr->is_ragged) {
                    uint64_t n_grp_tot = 0ull;
                    if (!checked_mul_u64(uint64_t(pr->E), grps_per_exp, &n_grp_tot) ||
                        n_grp_tot == 0ull || n_grp_tot > 0xFFFFFFFFull) {
                        [enc endEncoding];
                        set_err(err_buf, err_cap, "Lane-major transcode group count overflow");
                        return -6;
                    }
                    UtqTranscodeParams xp = {uint32_t(n_grp_tot), 0u, 0u, 0u};
                    [enc setComputePipelineState:try_get_pso(ctx, "utq_transcode_v1_to_lm_r" + std::to_string(pr->rate_x2))];
                    [enc setBuffer:buf offset:pr->trellis_off atIndex:0];
                    [enc setBytes:&xp length:sizeof(xp) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(xp.n_groups_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    for (uint32_t e0 = 0u; e0 < pr->E; ) {
                        const uint32_t r_cur = pr->h_rate[e0];
                        uint32_t e1 = e0 + 1u;
                        while (e1 < pr->E && pr->h_rate[e1] == r_cur) ++e1;
                        uint64_t n_grp_run = 0ull;
                        if (!checked_mul_u64(uint64_t(e1 - e0), grps_per_exp, &n_grp_run) ||
                            n_grp_run == 0ull || n_grp_run > 0xFFFFFFFFull) {
                            [enc endEncoding];
                            set_err(err_buf, err_cap, "Lane-major ragged transcode group count overflow");
                            return -6;
                        }
                        UtqTranscodeParams xp = {uint32_t(n_grp_run), 0u, 0u, 0u};
                        [enc setComputePipelineState:try_get_pso(ctx, "utq_transcode_v1_to_lm_r" + std::to_string(r_cur))];
                        [enc setBuffer:buf offset:pr->trellis_off + pr->h_word_off[e0] * 4ull atIndex:0];
                        [enc setBytes:&xp length:sizeof(xp) atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(xp.n_groups_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        e0 = e1;
                    }
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                set_err(err_buf, err_cap, "Lane-major GPU transcode command buffer failed");
                return -6;
            }
            lay.use_lane_major = true;
        } else if (aligned_16kb) {
            // Fast path: 16 KB page-aligned zero-copy mmap (default)
            madvise(map, fsize, MADV_WILLNEED);
            if (mlock((uint8_t*)map + data_start, plen) == 0) {
                lay.mlocked = true;
            }
            buf = [ctx->dev newBufferWithBytesNoCopy:(uint8_t*)map + data_start
                                              length:alen
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
            if (!buf) {
                if (lay.mlocked) munlock((uint8_t*)map + data_start, plen);
                munmap(map, fsize); close(fd);
                set_err(err_buf, err_cap, "newBufferWithBytesNoCopy failed");
                return -6;
            }
        } else {
            // Spec §2 fallback: buffered Metal buffer for unaligned shards
            buf = [ctx->dev newBufferWithBytes:(const uint8_t*)map + data_start
                                        length:plen
                                       options:MTLResourceStorageModeShared];
            munmap(map, fsize); close(fd);
            lay.map_base = nullptr;
            lay.map_len = 0;
            lay.wired_off = 0;
            lay.wired_len = 0;
            lay.mlocked = false;
            lay.fd = -1;
            if (!buf) {
                set_err(err_buf, err_cap, "newBufferWithBytes failed for unaligned shard");
                return -6;
            }
        }
        lay.buf = buf;

        // Pre-warm Decode Split-K PSO (required) and NAX INT8 Prefill PSO (optional on MSL 3.2)
        const char* dec_pfx      = lay.use_lane_major ? "utq_dec_lm_sk_cb"     : "utq_dec_sk_cb";
        const char* dec_rag_pfx  = lay.use_lane_major ? "utq_dec_lm_rag_sk_cb" : "utq_dec_rag_sk_cb";
        const char* pre_pfx      = lay.use_lane_major ? "utq_pre_i8_lm_cb"     : "utq_pre_i8_cb";
        const char* pre_rag_pfx  = lay.use_lane_major ? "utq_pre_i8_lm_rag_cb" : "utq_pre_i8_rag_cb";
        const char* pre64_pfx    = lay.use_lane_major ? "utq_pre_i8_t64_lm_cb" : "utq_pre_i8_t64_cb";
        for (const ProjOffsets* pr : {&lay.gate, &lay.up, &lay.down}) {
            if (!pr->is_ragged) {
                if (!get_pso(ctx, std::string(dec_pfx) + std::to_string(pr->cb_id) + "_r" + std::to_string(pr->rate_x2) + "_b1", err_buf, err_cap)) {
                    if (lay.mlocked && lay.map_base) munlock((uint8_t*)lay.map_base + lay.wired_off, lay.wired_len);
                    if (lay.map_base) munmap(lay.map_base, lay.map_len);
                    if (lay.fd >= 0) close(lay.fd);
                    return -8;
                }
                (void)try_get_pso(ctx, std::string(pre_pfx) + std::to_string(pr->cb_id) + "_r" + std::to_string(pr->rate_x2));
                (void)try_get_pso(ctx, std::string(pre64_pfx) + std::to_string(pr->cb_id) + "_r" + std::to_string(pr->rate_x2));
            } else {
                const std::string dec_multi_name = lay.use_lane_major
                    ? "utq_dec_lm_rag_multi_sk_b1" : "utq_dec_rag_multi_sk_b1";
                const std::string pre_multi_name = lay.use_lane_major
                    ? "utq_pre_i8_lm_rag_multi" : "utq_pre_i8_rag_multi";
                const bool has_dec_multi = (try_get_pso(ctx, dec_multi_name) != nil);
                (void)try_get_pso(ctx, pre_multi_name);
                for (uint32_t m = pr->pair_mask; m != 0u; m &= (m - 1u)) {
                    uint32_t cb_i = 0u, r_i = 0u;
                    decode_pair_bit(static_cast<uint32_t>(__builtin_ctz(m)), &cb_i, &r_i);
                    if (!has_dec_multi &&
                        !get_pso(ctx, std::string(dec_rag_pfx) + std::to_string(cb_i) + "_r" + std::to_string(r_i) + "_b1", err_buf, err_cap)) {
                        if (lay.mlocked && lay.map_base) munlock((uint8_t*)lay.map_base + lay.wired_off, lay.wired_len);
                        if (lay.map_base) munmap(lay.map_base, lay.map_len);
                        if (lay.fd >= 0) close(lay.fd);
                        return -8;
                    }
                    (void)try_get_pso(ctx, std::string(pre_rag_pfx) + std::to_string(cb_i) + "_r" + std::to_string(r_i));
                }
            }
        }

        ctx->fingerprint = next_fp;
        lay.loaded = true;
        ctx->layers[layer_idx] = lay;
        ctx->wired_bytes += plen;
        return 0;
    }
}

extern "C" int utq_metal_load_moe_shard(
    UtqMetalCtx* ctx, uint32_t layer_idx, const char* shard_path,
    uint32_t bpw_x2, uint32_t codebook_id, char* err_buf, size_t err_cap
) {
    return load_shard(ctx, layer_idx, shard_path, nullptr, bpw_x2, codebook_id, err_buf, err_cap);
}

extern "C" int utq_metal_load_dense_proj(
    UtqMetalCtx* ctx, const char* shard_path, const char* proj_prefix,
    uint32_t bpw_x2, uint32_t codebook_id, char* err_buf, size_t err_cap
) {
    if (!proj_prefix || !*proj_prefix) { set_err(err_buf, err_cap, "Missing projection prefix"); return -1; }
    return load_shard(ctx, 0, shard_path, proj_prefix, bpw_x2, codebook_id, err_buf, err_cap);
}

extern "C" int utq_metal_dense_dims(
    const UtqMetalCtx* ctx, int handle,
    uint32_t* out_n, uint32_t* out_k, uint32_t* out_orig_n, uint32_t* out_orig_k
) {
    if (!ctx || handle < 0 || size_t(handle) >= ctx->dense.size()) return -1;
    const auto& d = ctx->dense[handle];
    if (out_n) *out_n = d.N;
    if (out_k) *out_k = d.K;
    if (out_orig_n) *out_orig_n = d.orig_n;
    if (out_orig_k) *out_orig_k = d.orig_k;
    return 0;
}

extern "C" int utq_metal_dense_forward_f32(
    UtqMetalCtx* ctx, int handle, const float* x_in, uint32_t n_tokens,
    uint32_t execution_mode, float* y_out, double* out_gpu_us
) {
    if (!ctx || handle < 0 || size_t(handle) >= ctx->dense.size() || !x_in || !y_out || !n_tokens ||
        execution_mode != UTQ_EXEC_DECODE || uintptr_t(x_in) % alignof(float) || uintptr_t(y_out) % alignof(float))
        return -1;
    @autoreleasepool {
        const auto& d = ctx->dense[handle];
        const size_t limit = ctx->dev.maxBufferLength;
        if (n_tokens > limit / sizeof(float) / std::max(d.N, d.K)) return -1;
        const size_t x_bytes = size_t(n_tokens) * d.K * sizeof(float);
        const size_t y_bytes = size_t(n_tokens) * d.N * sizeof(float);
        // At most 32 MiB of dequantized weights, or one 32-row tile for very wide matrices.
        const size_t tile_bytes = 32ull * d.K * sizeof(float);
        if (tile_bytes > limit) return -2;
        const size_t tiles = std::max<size_t>(1, std::min<size_t>(32u << 20, limit) / tile_bytes);
        const uint32_t chunk = std::min<size_t>(d.N, 32 * tiles);
        auto unpack = get_pso(ctx, "utq_dense_unpack_f32", nullptr, 0);
        auto linear = get_pso(ctx, "utq_dense_linear_f32", nullptr, 0);
        if (!unpack || !linear || unpack.threadExecutionWidth != 32 || unpack.maxTotalThreadsPerThreadgroup < 512 ||
            !ctx->lut_i8[d.cb]) return -3;
        const auto opts = MTLResourceStorageModeShared;
        id<MTLBuffer> x = [ctx->dev newBufferWithBytes:x_in length:x_bytes options:opts];
        id<MTLBuffer> y = [ctx->dev newBufferWithLength:y_bytes options:opts];
        id<MTLBuffer> w = [ctx->dev newBufferWithLength:size_t(chunk) * d.K * sizeof(float) options:opts];
        if (!x || !y || !w) return -2;
        id<MTLCommandBuffer> cb = [ctx->q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3;
        const uint32_t shifts[] = {25, 23, 22};
        for (uint32_t first = 0; first < d.N; first += chunk) {
            const uint32_t rows = std::min(chunk, d.N - first);
            const uint32_t params[] = {d.N, d.K, first, rows, d.bpw_x2, shifts[d.cb]};
            [enc setComputePipelineState:unpack];
            [enc setBuffer:d.words offset:0 atIndex:0];
            [enc setBuffer:d.scales offset:0 atIndex:1];
            [enc setBuffer:d.signs offset:0 atIndex:2];
            [enc setBuffer:ctx->lut_i8[d.cb] offset:0 atIndex:3];
            [enc setBuffer:w offset:0 atIndex:4];
            [enc setBytes:params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(d.K / 128, rows / 32, 1)
                 threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            [enc setComputePipelineState:linear];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:w offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:params length:sizeof(params) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(rows, n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -4;
        if (out_gpu_us) *out_gpu_us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        memcpy(y_out, y.contents, y_bytes);
        return 0;
    }
}

static int run_moe_decode_chunk(
    UtqMetalCtx* ctx, const LoadedMoeLayer& lay,
    const float* x_in, const uint32_t* expert_ids, const float* weights,
    uint32_t n_tokens, uint32_t topk,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    float* y_out, double* out_gpu_us
) {
    const uint32_t H = lay.gate.K, I = lay.gate.N;
    const uint64_t slots64 = uint64_t(n_tokens) * uint64_t(topk);
    if (slots64 == 0ull || slots64 > UINT32_MAX) return -1;
    const uint32_t slots = static_cast<uint32_t>(slots64);
    char ebuf[128];

    ensure_scratch(ctx, n_tokens, slots, H, I, 0, false);
    float* px = (float*)[ctx->s_x contents];
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        for (uint32_t k = 0u; k < topk; ++k) {
            memcpy(px + size_t(t * topk + k) * H, x_in + size_t(t) * H, H * sizeof(float));
        }
    }
    memcpy([ctx->s_eid contents], expert_ids, slots * sizeof(uint32_t));
    memcpy([ctx->s_wt  contents], weights,    slots * sizeof(float));

    const std::string dec_pfx     = lay.use_lane_major ? "utq_dec_lm_sk_cb"     : "utq_dec_sk_cb";
    const std::string dec_rag_pfx = lay.use_lane_major ? "utq_dec_lm_rag_sk_cb" : "utq_dec_rag_sk_cb";
    auto encode_dec_proj = [&](
        id<MTLComputeCommandEncoder> enc, const ProjOffsets& pr,
        id<MTLBuffer> xrot_buf, id<MTLBuffer> part_buf, uint32_t N, uint32_t K
    ) -> bool {
        UtqDecodeParams dp = {N, K, slots, 1u, DECODE_SK, 0u, 0u, 0u};
        [enc setBuffer:lay.buf offset:pr.trellis_off atIndex:0];
        [enc setBuffer:lay.buf offset:pr.srow_off atIndex:1];
        [enc setBuffer:xrot_buf offset:0 atIndex:2];
        [enc setBuffer:ctx->s_eid offset:0 atIndex:3];
        [enc setBuffer:part_buf offset:0 atIndex:4];
        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        if (!pr.is_ragged) {
            id<MTLComputePipelineState> pso = get_pso(
                ctx, dec_pfx + std::to_string(pr.cb_id) + "_r" + std::to_string(pr.rate_x2) + "_b1",
                ebuf, sizeof(ebuf));
            if (!pso) return false;
            [enc setComputePipelineState:pso];
            [enc setBuffer:ctx->lut_f16[pr.cb_id] offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, slots, DECODE_SK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return true;
        }
        [enc setBuffer:pr.e_rate_cb_buf offset:0 atIndex:7];
        [enc setBuffer:pr.e_word_off_buf offset:0 atIndex:8];
        const std::string dec_multi_name = lay.use_lane_major
            ? "utq_dec_lm_rag_multi_sk_b1" : "utq_dec_rag_multi_sk_b1";
        id<MTLComputePipelineState> multi_pso = try_get_pso(ctx, dec_multi_name);
        if (multi_pso && ctx->lut_f16_packed) {
            [enc setComputePipelineState:multi_pso];
            [enc setBuffer:ctx->lut_f16_packed offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, slots, DECODE_SK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return true;
        }
        for (uint32_t m = pr.pair_mask; m != 0u; m &= (m - 1u)) {
            uint32_t cb_i = 0u, r_i = 0u;
            decode_pair_bit(static_cast<uint32_t>(__builtin_ctz(m)), &cb_i, &r_i);
            id<MTLComputePipelineState> pso = get_pso(
                ctx, dec_rag_pfx + std::to_string(cb_i) + "_r" + std::to_string(r_i) + "_b1",
                ebuf, sizeof(ebuf));
            if (!pso) return false;
            [enc setComputePipelineState:pso];
            [enc setBuffer:ctx->lut_f16[cb_i] offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, slots, DECODE_SK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        return true;
    };

    id<MTLCommandBuffer> cb = [ctx->q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Single fused 1-bit s_u + H128 -> BF16 prep shared by gate & up
    UtqPrepParams pp_gu = {H, slots, 1u, lay.gate.su_shared};
    [enc setComputePipelineState:ctx->pso_prep_bf16];
    [enc setBuffer:ctx->s_x offset:0 atIndex:0];
    [enc setBuffer:lay.buf offset:lay.gate.su_off atIndex:1];
    [enc setBuffer:ctx->s_eid offset:0 atIndex:2];
    [enc setBuffer:ctx->s_xrot offset:0 atIndex:3];
    [enc setBytes:&pp_gu length:sizeof(pp_gu) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(H / 128u, (slots + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 2. Gate & Up Deterministic 2-Pass Split-K Decode (supports per-projection & per-expert rate/cb)
    if (!encode_dec_proj(enc, lay.gate, ctx->s_xrot, ctx->s_part_g, I, H) ||
        !encode_dec_proj(enc, lay.up,   ctx->s_xrot, ctx->s_part_u, I, H)) {
        [enc endEncoding];
        return -2;
    }

    // Pass-2 deterministic Split-K reduction for Gate & Up
    UtqSplitKReduceParams sr_gu = {I, slots, 1u, DECODE_SK};
    [enc setComputePipelineState:ctx->pso_sk_red];
    [enc setBuffer:ctx->s_part_g offset:0 atIndex:0];
    [enc setBuffer:lay.buf offset:lay.gate.srow_off atIndex:1];
    [enc setBuffer:ctx->s_eid offset:0 atIndex:2];
    [enc setBuffer:ctx->s_gate offset:0 atIndex:3];
    [enc setBytes:&sr_gu length:sizeof(sr_gu) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(I, 1, slots) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(I, 256u), 1, 1)];

    [enc setBuffer:ctx->s_part_u offset:0 atIndex:0];
    [enc setBuffer:lay.buf offset:lay.up.srow_off atIndex:1];
    [enc setBuffer:ctx->s_up offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(I, 1, slots) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(I, 256u), 1, 1)];

    // 3. Model-accurate SwiGLU / SiTU-GLU
    UtqSwigluParams sp = {slots * I, act_mode, swiglu_limit, linear_beta};
    [enc setComputePipelineState:ctx->pso_swiglu];
    [enc setBuffer:ctx->s_gate offset:0 atIndex:0];
    [enc setBuffer:ctx->s_up offset:0 atIndex:1];
    [enc setBuffer:ctx->s_act offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((sp.n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 4. Down prep -> BF16 + Down Deterministic 2-Pass Split-K Decode
    UtqPrepParams pp_dn = {I, slots, 1u, lay.down.su_shared};
    [enc setComputePipelineState:ctx->pso_prep_bf16];
    [enc setBuffer:ctx->s_act offset:0 atIndex:0];
    [enc setBuffer:lay.buf offset:lay.down.su_off atIndex:1];
    [enc setBuffer:ctx->s_eid offset:0 atIndex:2];
    [enc setBuffer:ctx->s_drot offset:0 atIndex:3];
    [enc setBytes:&pp_dn length:sizeof(pp_dn) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(I / 128u, (slots + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (!encode_dec_proj(enc, lay.down, ctx->s_drot, ctx->s_part_d, H, I)) {
        [enc endEncoding];
        return -2;
    }

    UtqSplitKReduceParams sr_dn = {H, slots, 1u, DECODE_SK};
    [enc setComputePipelineState:ctx->pso_sk_red];
    [enc setBuffer:ctx->s_part_d offset:0 atIndex:0];
    [enc setBuffer:lay.buf offset:lay.down.srow_off atIndex:1];
    [enc setBuffer:ctx->s_eid offset:0 atIndex:2];
    [enc setBuffer:ctx->s_sout offset:0 atIndex:3];
    [enc setBytes:&sr_dn length:sizeof(sr_dn) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(H, 1, slots) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(H, 256u), 1, 1)];

    // 5. Weighted top-k reduction
    UtqReduceParams rp = {n_tokens, topk, H, 0u};
    [enc setComputePipelineState:ctx->pso_reduce];
    [enc setBuffer:ctx->s_sout offset:0 atIndex:0];
    [enc setBuffer:ctx->s_wt offset:0 atIndex:1];
    [enc setBuffer:ctx->s_smap offset:0 atIndex:2];
    [enc setBuffer:ctx->s_y offset:0 atIndex:3];
    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(H, n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(H, 256u), 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) return -4;
    if (out_gpu_us) *out_gpu_us = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
    memcpy(y_out, [ctx->s_y contents], size_t(n_tokens) * H * sizeof(float));
    return 0;
}

extern "C" int utq_metal_moe_forward_f32_ex(
    UtqMetalCtx* ctx, uint32_t layer_idx, const float* x_in,
    const uint32_t* expert_ids, const float* weights,
    uint32_t n_tokens, uint32_t topk,
    uint32_t execution_mode, uint32_t act_mode, float swiglu_limit, float linear_beta,
    float* y_out, double* out_gpu_us
) {
    if (!ctx || !x_in || !expert_ids || !weights || !y_out || n_tokens == 0u || topk == 0u) return -1;
    if (execution_mode != UTQ_EXEC_DECODE && execution_mode != UTQ_METAL_MOE_PREFILL) return -1;
    auto it = ctx->layers.find(layer_idx);
    if (it == ctx->layers.end() || !it->second.loaded) return -1;
    const LoadedMoeLayer& lay = it->second;
    const uint32_t E = lay.gate.E, H = lay.gate.K, I = lay.gate.N;
    const uint64_t slots64 = uint64_t(n_tokens) * uint64_t(topk);
    if (slots64 == 0ull || slots64 > UINT32_MAX) return -1;
    const uint32_t slots = static_cast<uint32_t>(slots64);

    // Validate all expert IDs up front (strict bounds check)
    for (uint32_t s = 0u; s < slots; ++s) {
        if (expert_ids[s] >= E) return -3;
    }

    @autoreleasepool {
        if (execution_mode == UTQ_EXEC_DECODE) {
            // ================================================================
            // DECODE / SPECULATIVE VERIFY PATH (100% bitwise deterministic!)
            // ================================================================
            return run_moe_decode_chunk(
                ctx, lay, x_in, expert_ids, weights, n_tokens, topk,
                act_mode, swiglu_limit, linear_beta, y_out, out_gpu_us);
        }

        // Check if Metal 4 NAX INT8 prefill PSOs are present in the loaded metallib;
        // on MSL 3.2 (Apple Silicon Metal 3), gracefully fall back to chunked Split-K decode.
        const std::string pre_pfx        = lay.use_lane_major ? "utq_pre_i8_lm_cb"        : "utq_pre_i8_cb";
        const std::string pre_rag_pfx    = lay.use_lane_major ? "utq_pre_i8_lm_rag_cb"    : "utq_pre_i8_rag_cb";
        const std::string pre_multi_name = lay.use_lane_major ? "utq_pre_i8_lm_rag_multi" : "utq_pre_i8_rag_multi";
        const bool any_ragged = (lay.gate.is_ragged || lay.up.is_ragged || lay.down.is_ragged);
        auto has_prefill_for = [&](const ProjOffsets& pr) -> bool {
            if (!pr.is_ragged) {
                return try_get_pso(ctx, pre_pfx + std::to_string(pr.cb_id) + "_r" + std::to_string(pr.rate_x2)) != nil;
            }
            if (ctx->lut_i8_packed && try_get_pso(ctx, pre_multi_name) != nil) return true;
            for (uint32_t m = pr.pair_mask; m != 0u; m &= (m - 1u)) {
                uint32_t cb_i = 0u, r_i = 0u;
                decode_pair_bit(static_cast<uint32_t>(__builtin_ctz(m)), &cb_i, &r_i);
                if (!try_get_pso(ctx, pre_rag_pfx + std::to_string(cb_i) + "_r" + std::to_string(r_i))) return false;
            }
            return true;
        };
        if (!has_prefill_for(lay.gate) || !has_prefill_for(lay.up) || !has_prefill_for(lay.down)) {
            const uint32_t chunk_tok = std::max<uint32_t>(1u, 64u / topk);
            double total_us = 0.0;
            for (uint32_t t0 = 0u; t0 < n_tokens; t0 += chunk_tok) {
                const uint32_t cnt = std::min<uint32_t>(chunk_tok, n_tokens - t0);
                double chunk_us = 0.0;
                int rc = run_moe_decode_chunk(
                    ctx, lay,
                    x_in + size_t(t0) * H,
                    expert_ids + size_t(t0) * topk,
                    weights + size_t(t0) * topk,
                    cnt, topk, act_mode, swiglu_limit, linear_beta,
                    y_out + size_t(t0) * H,
                    out_gpu_us ? &chunk_us : nullptr);
                if (rc != 0) return rc;
                total_us += chunk_us;
            }
            if (out_gpu_us) *out_gpu_us = total_us;
            return 0;
        }
        id<MTLComputePipelineState> p_pre_g = lay.gate.is_ragged ? nil : try_get_pso(ctx, pre_pfx + std::to_string(lay.gate.cb_id) + "_r" + std::to_string(lay.gate.rate_x2));
        id<MTLComputePipelineState> p_pre_u = lay.up.is_ragged   ? nil : try_get_pso(ctx, pre_pfx + std::to_string(lay.up.cb_id)   + "_r" + std::to_string(lay.up.rate_x2));
        id<MTLComputePipelineState> p_pre_d = lay.down.is_ragged ? nil : try_get_pso(ctx, pre_pfx + std::to_string(lay.down.cb_id) + "_r" + std::to_string(lay.down.rate_x2));

        // ====================================================================
        // DECODE-ONCE GROUPED METAL 4 NAX INT8 PREFILL PATH (`UTQ_METAL_MOE_PREFILL`)
        // ====================================================================
        std::vector<uint32_t> counts(E, 0u);
        for (uint32_t s = 0u; s < slots; ++s) counts[expert_ids[s]]++;
        uint32_t max_expert_cnt = 0u;
        std::vector<uint32_t> offsets(E + 1u, 0u);
        for (uint32_t e = 0u; e < E; ++e) {
            if (counts[e] > max_expert_cnt) max_expert_cnt = counts[e];
            offsets[e + 1u] = offsets[e] + counts[e];
        }

        // Use wider 64x64x128 (8-SG, 2x arithmetic intensity) tiles when expert groups exceed 32 rows
        bool use_t64 = false;
        if (!any_ragged && max_expert_cnt > 32u) {
            const std::string p64_pfx = lay.use_lane_major ? "utq_pre_i8_t64_lm_cb" : "utq_pre_i8_t64_cb";
            id<MTLComputePipelineState> p64_g = try_get_pso(ctx, p64_pfx + std::to_string(lay.gate.cb_id) + "_r" + std::to_string(lay.gate.rate_x2));
            id<MTLComputePipelineState> p64_u = try_get_pso(ctx, p64_pfx + std::to_string(lay.up.cb_id)   + "_r" + std::to_string(lay.up.rate_x2));
            id<MTLComputePipelineState> p64_d = try_get_pso(ctx, p64_pfx + std::to_string(lay.down.cb_id) + "_r" + std::to_string(lay.down.rate_x2));
            if (p64_g && p64_u && p64_d) {
                p_pre_g = p64_g;
                p_pre_u = p64_u;
                p_pre_d = p64_d;
                use_t64 = true;
            }
        }
        const uint32_t tile_m   = use_t64 ? 64u : 32u;
        const uint32_t tile_n   = use_t64 ? 64u : 32u;
        const uint32_t pre_tgsz = use_t64 ? 256u : 128u;

        std::vector<UtqExpertTile> tiles;
        tiles.reserve(E + slots / tile_m + 1u);
        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t cnt = counts[e];
            uint32_t pos = offsets[e];
            while (cnt > 0u) {
                uint32_t c = std::min<uint32_t>(cnt, tile_m);
                tiles.push_back({e, pos, c, 0u});
                pos += c;
                cnt -= c;
            }
        }
        const uint32_t n_tiles = static_cast<uint32_t>(tiles.size());
        ensure_scratch(ctx, n_tokens, slots, H, I, n_tiles, true);

        std::vector<uint32_t> cursor = offsets;
        float* px = (float*)[ctx->s_x contents];
        uint32_t* peid = (uint32_t*)[ctx->s_eid contents];
        uint32_t* psmap = (uint32_t*)[ctx->s_smap contents];
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            for (uint32_t k = 0u; k < topk; ++k) {
                const uint32_t orig_s = t * topk + k;
                const uint32_t e = expert_ids[orig_s];
                const uint32_t g_row = cursor[e]++;
                psmap[orig_s] = g_row;
                peid[g_row] = e;
                memcpy(px + size_t(g_row) * H, x_in + size_t(t) * H, H * sizeof(float));
            }
        }
        memcpy([ctx->s_wt contents], weights, slots * sizeof(float));
        memcpy([ctx->s_tiles contents], tiles.data(), n_tiles * sizeof(UtqExpertTile));

        id<MTLCommandBuffer> cb = [ctx->q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto encode_pre_proj = [&](
            const ProjOffsets& pr, id<MTLBuffer> q_buf, id<MTLBuffer> sb_buf,
            id<MTLBuffer> out_buf, uint32_t N, uint32_t K, id<MTLComputePipelineState> uni_pso
        ) {
            UtqPrefillParams pp = {N, K, slots, n_tiles};
            const uint32_t grid_n = (N + tile_n - 1u) / tile_n;
            [enc setBuffer:lay.buf offset:pr.trellis_off atIndex:0];
            [enc setBuffer:lay.buf offset:pr.srow_off atIndex:1];
            [enc setBuffer:q_buf offset:0 atIndex:2];
            [enc setBuffer:sb_buf offset:0 atIndex:3];
            [enc setBuffer:ctx->s_tiles offset:0 atIndex:4];
            [enc setBuffer:out_buf offset:0 atIndex:5];
            [enc setBytes:&pp length:sizeof(pp) atIndex:7];
            if (!pr.is_ragged) {
                [enc setComputePipelineState:uni_pso];
                [enc setBuffer:ctx->lut_i8[pr.cb_id] offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(grid_n, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(pre_tgsz, 1, 1)];
                return;
            }
            [enc setBuffer:pr.e_rate_cb_buf offset:0 atIndex:8];
            [enc setBuffer:pr.e_word_off_buf offset:0 atIndex:9];
            id<MTLComputePipelineState> multi_pso = try_get_pso(ctx, pre_multi_name);
            if (multi_pso && ctx->lut_i8_packed) {
                [enc setComputePipelineState:multi_pso];
                [enc setBuffer:ctx->lut_i8_packed offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(grid_n, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            for (uint32_t m = pr.pair_mask; m != 0u; m &= (m - 1u)) {
                uint32_t cb_i = 0u, r_i = 0u;
                decode_pair_bit(static_cast<uint32_t>(__builtin_ctz(m)), &cb_i, &r_i);
                [enc setComputePipelineState:try_get_pso(ctx, pre_rag_pfx + std::to_string(cb_i) + "_r" + std::to_string(r_i))];
                [enc setBuffer:ctx->lut_i8[cb_i] offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(grid_n, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };

        // 1. Grouped Gate/Up INT8 prep
        UtqPrepParams pp_gu = {H, slots, 1u, lay.gate.su_shared};
        [enc setComputePipelineState:ctx->pso_prep_i8];
        [enc setBuffer:ctx->s_x offset:0 atIndex:0];
        [enc setBuffer:lay.buf offset:lay.gate.su_off atIndex:1];
        [enc setBuffer:ctx->s_eid offset:0 atIndex:2];
        [enc setBuffer:ctx->s_qi8 offset:0 atIndex:3];
        [enc setBuffer:ctx->s_sblk offset:0 atIndex:4];
        [enc setBytes:&pp_gu length:sizeof(pp_gu) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H / 128u, (slots + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 2. Decode-once NAX INT8 Gate & Up GEMM (supports per-projection & per-expert rate/cb)
        encode_pre_proj(lay.gate, ctx->s_qi8, ctx->s_sblk, ctx->s_gate, I, H, p_pre_g);
        encode_pre_proj(lay.up,   ctx->s_qi8, ctx->s_sblk, ctx->s_up,   I, H, p_pre_u);

        // 3. Model-accurate SwiGLU / SiTU-GLU
        UtqSwigluParams sp = {slots * I, act_mode, swiglu_limit, linear_beta};
        [enc setComputePipelineState:ctx->pso_swiglu];
        [enc setBuffer:ctx->s_gate offset:0 atIndex:0];
        [enc setBuffer:ctx->s_up offset:0 atIndex:1];
        [enc setBuffer:ctx->s_act offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((sp.n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. Grouped Down INT8 prep + NAX INT8 Down GEMM
        UtqPrepParams pp_dn = {I, slots, 1u, lay.down.su_shared};
        [enc setComputePipelineState:ctx->pso_prep_i8];
        [enc setBuffer:ctx->s_act offset:0 atIndex:0];
        [enc setBuffer:lay.buf offset:lay.down.su_off atIndex:1];
        [enc setBuffer:ctx->s_eid offset:0 atIndex:2];
        [enc setBuffer:ctx->s_dqi8 offset:0 atIndex:3];
        [enc setBuffer:ctx->s_dsblk offset:0 atIndex:4];
        [enc setBytes:&pp_dn length:sizeof(pp_dn) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(I / 128u, (slots + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_pre_proj(lay.down, ctx->s_dqi8, ctx->s_dsblk, ctx->s_sout, H, I, p_pre_d);

        // 5. Indexed deterministic top-k weighted reduction
        UtqReduceParams rp = {n_tokens, topk, H, 1u};
        [enc setComputePipelineState:ctx->pso_reduce];
        [enc setBuffer:ctx->s_sout offset:0 atIndex:0];
        [enc setBuffer:ctx->s_wt offset:0 atIndex:1];
        [enc setBuffer:ctx->s_smap offset:0 atIndex:2];
        [enc setBuffer:ctx->s_y offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H, n_tokens, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(H, 256u), 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -4;
        if (out_gpu_us) *out_gpu_us = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
        memcpy(y_out, [ctx->s_y contents], size_t(n_tokens) * H * sizeof(float));
        return 0;
    }
}

extern "C" int utq_metal_moe_forward_f32(
    UtqMetalCtx* ctx, uint32_t layer_idx, const float* x_in,
    const uint32_t* expert_ids, const float* weights,
    uint32_t n_tokens, uint32_t topk,
    uint32_t execution_mode, uint32_t act_mode, float swiglu_limit,
    float* y_out, double* out_gpu_us
) {
    return utq_metal_moe_forward_f32_ex(
        ctx, layer_idx, x_in, expert_ids, weights,
        n_tokens, topk, execution_mode, act_mode, swiglu_limit, 0.0f, y_out, out_gpu_us);
}
