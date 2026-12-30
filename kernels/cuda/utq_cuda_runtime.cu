// SPDX-License-Identifier: Apache-2.0
// utq.v1 — NVIDIA CUDA (sm_86 / sm_89 / sm_120 / sm_121) Runtime Implementation (C ABI)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__has_include)
#  if __has_include("utq_v1.h")
#    include "utq_v1.h"
#  else
#    include "../../include/utq_v1.h"
#  endif
#else
#  include "utq_v1.h"
#endif
#include "kernels_utq.cuh"
#include "utq_fp8_prefill.cuh"
#include "utq_cuda_runtime.h"

using namespace utq;

namespace {

static constexpr uint32_t MAX_READER_VERSION  = 1u;
[[maybe_unused]] static constexpr uint32_t MOE_DECODE_SK = 2u;
static constexpr uint32_t MOE_DECODE_MAX_SK   = 4u;
static constexpr uint32_t DENSE_DECODE_SK     = 8u;
static constexpr uint32_t DENSE_DECODE_MAX_BTOK = 8u;
static constexpr uint32_t DENSE_ROOFLINE_MAX_SK = 12u;
static constexpr uint32_t DEC_STATIC_SLOTS    = 512u;  // immutable decode scratch (covers <=64x8 or <=32x16 CUDA Graphs)
static constexpr uint32_t DEC_DENSE_CHUNK_TOK = 32u;
static constexpr uint32_t PRE_CHUNK_SLOTS     = 4096u;  // baseline prefill chunk budget (512 rows @ topk=8)
static constexpr uint32_t PRE_CHUNK_SLOTS_MAX = 65520u; // single-chunk prefill ceiling (<=65535 CUDA gridDim.y; 8190 rows @ topk=8)
static constexpr uint32_t PRE_DENSE_CHUNK_TOK = 256u;
static constexpr uint32_t MOE_CUBLAS_MAX_CHUNK = 64u;
static constexpr size_t   MOE_CUBLAS_W_BUDGET  = size_t(64) << 20; // upper bound on BF16 dequant scratch
static constexpr uint32_t MOE_CUBLAS_DEFAULT_MIN_M_PER_E = 112u;

static void set_err(char* buf, size_t cap, const char* msg) {
    if (buf && cap > 0) snprintf(buf, cap, "%s", msg ? msg : "unknown error");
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

// ============================================================================
// Minimal Strict JSON Parser (Zero External Dependencies, Safetensors Header)
// ============================================================================
struct JVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    bool is_int = false;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* p;
    const char* end;
    int depth = 0;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20u) return false;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end - p < 4) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *p++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= unsigned(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= unsigned(10 + h - 'A');
                            else return false;
                        }
                        if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JVal& out) {
        skip_ws();
        if (p >= end || depth > 32) return false;
        char c = *p;
        if (c == '"') {
            out.type = JVal::J_STR;
            return parse_str(out.str);
        }
        if (c == '{') {
            ++p; ++depth;
            out.type = JVal::J_OBJ;
            skip_ws();
            if (p < end && *p == '}') { ++p; --depth; return true; }
            while (p < end) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JVal v;
                if (!parse_val(v)) return false;
                if (!out.obj.emplace(std::move(k), std::move(v)).second) return false;
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; --depth; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p; ++depth;
            out.type = JVal::J_ARR;
            skip_ws();
            if (p < end && *p == ']') { ++p; --depth; return true; }
            while (p < end) {
                JVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; --depth; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && end - p >= 4 && memcmp(p, "true", 4) == 0) {
            out.type = JVal::J_BOOL; out.b = true; p += 4; return true;
        }
        if (c == 'f' && end - p >= 5 && memcmp(p, "false", 5) == 0) {
            out.type = JVal::J_BOOL; out.b = false; p += 5; return true;
        }
        if (c == 'n' && end - p >= 4 && memcmp(p, "null", 4) == 0) {
            out.type = JVal::J_NULL; p += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* s0 = p;
            if (*p == '-') ++p;
            bool has_dot = false;
            while (p < end && (*p >= '0' && *p <= '9')) ++p;
            if (p < end && *p == '.') { has_dot = true; ++p; while (p < end && (*p >= '0' && *p <= '9')) ++p; }
            if (p < end && (*p == 'e' || *p == 'E')) {
                has_dot = true; ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && (*p >= '0' && *p <= '9')) ++p;
            }
            std::string tok(s0, size_t(p - s0));
            out.type = JVal::J_NUM;
            out.num = strtod(tok.c_str(), nullptr);
            if (!has_dot) {
                char* eptr = nullptr;
                out.i64 = strtoll(tok.c_str(), &eptr, 10);
                out.is_int = (eptr && *eptr == '\0');
            }
            return true;
        }
        return false;
    }
};

static bool parse_json(const char* data, size_t len, JVal& root) {
    JsonParser jp{data, data + len, 0};
    if (!jp.parse_val(root)) return false;
    jp.skip_ws();
    return jp.p == jp.end;
}

static bool parse_u32_jval(const JVal* v, uint32_t* out) {
    if (!v) return false;
    if (v->type == JVal::J_NUM && v->is_int && v->i64 >= 0 && v->i64 <= 0xFFFFFFFFll) {
        *out = static_cast<uint32_t>(v->i64);
        return true;
    }
    if (v->type == JVal::J_STR && !v->str.empty() && v->str[0] != '-') {
        char* end = nullptr;
        unsigned long val = strtoul(v->str.c_str(), &end, 0);
        if (end && *end == '\0' && val <= 0xFFFFFFFFul) {
            *out = static_cast<uint32_t>(val);
            return true;
        }
    }
    return false;
}

static std::string ascii_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

struct CudaDeviceGuard {
    int prev_dev = -1;
    bool switched = false;
    bool ok = false;

    explicit CudaDeviceGuard(int target_dev) {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            prev_dev = cur;
        }
        if (cur == target_dev) {
            ok = true;
        } else if (cudaSetDevice(target_dev) == cudaSuccess) {
            switched = (prev_dev >= 0 && prev_dev != target_dev);
            ok = true;
        }
    }

    ~CudaDeviceGuard() {
        if (switched && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
    }

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;
};

// ============================================================================
// Device Projection Descriptor & Safetensors Parsing Helpers
// ============================================================================
struct CudaProj {
    uint32_t* d_words      = nullptr;
    float*    d_srow       = nullptr;
    uint32_t* d_su         = nullptr;
    uint8_t*  d_e_rate_cb  = nullptr; // [E] packed (cb_id<<5)|rate_x2 (nullptr = uniform utq.v1)
    uint64_t* d_e_word_off = nullptr; // [E] base offset in u32 words (nullptr = uniform utq.v1)
    bool      su_owned     = true;
    bool      shared_dense = false; // Immutable lane assignment for this dense handle.
    size_t    bytes        = 0;
    uint32_t  E = 1, N = 0, K = 0;
    uint32_t  orig_N = 0, orig_K = 0;
    uint32_t  full_N = 0, full_K = 0;
    uint32_t  full_orig_N = 0, full_orig_K = 0;
    uint32_t  su_shared = 1;
    uint32_t  rate_x2 = 5;
    uint32_t  cb_id = 0;
    uint32_t  pair_mask = 0;          // 24-bit mask of active (cb_id, rate_x2) pairs when ragged (bit 15 = cb0/1.0 bpw)
    std::vector<uint8_t> h_e_rate_cb; // host mirror for O(1) gate==up fusion check
};

struct LoadedCudaMoeLayer {
    CudaProj gate, up, down;
    size_t   total_bytes = 0;
    uint32_t full_I = 0;
    bool     can_fuse_gu = false;
    bool     loaded = false;
};

static inline uint32_t utq_ctz32(uint32_t x) {
    uint32_t n = 0u;
    while ((x & 1u) == 0u && n < 32u) { x >>= 1u; ++n; }
    return n;
}

static inline bool has_multi_pairs(uint32_t mask) {
    return (mask & (mask - 1u)) != 0u;
}

static inline uint32_t utq_fused_cb_mask(uint32_t pair_mask) {
    uint32_t m = 0u;
    if (pair_mask & 0x801Fu) m |= 1u; // cb=0: bits 0..4 (1.5..3.5) and bit 15 (1.0)
    if (pair_mask & 0x0F03E0u) m |= 2u; // cb=1: bits 5..9 and 16..19
    if (pair_mask & 0xF07C00u) m |= 4u; // cb=2: bits 10..14 and 20..23
    return (m == 1u || m == 2u || m == 4u || m == 5u) ? m : 7u;
}

static inline int utq_pair_bit(uint32_t cb_id, uint32_t rate_x2) {
    if ((cb_id == 1u || cb_id == 2u) && rate_x2 >= 13u && rate_x2 <= 16u)
        return int(16u + (cb_id - 1u) * 4u + rate_x2 - 13u);
    if (cb_id == 0u && rate_x2 == 2u) return 15;
    if (cb_id == 0u && rate_x2 >= 3u && rate_x2 <= 7u) return int(rate_x2 - 3u);
    if (cb_id == 1u && rate_x2 >= 8u && rate_x2 <= 12u) return int(5u + (rate_x2 - 8u));
    if (cb_id == 2u && rate_x2 >= 8u && rate_x2 <= 12u) return int(10u + (rate_x2 - 8u));
    return -1;
}

static inline void utq_pair_from_bit(uint32_t bit, uint32_t& cb_id, uint32_t& rate_x2) {
    if (bit >= 16u) { cb_id = 1u + (bit - 16u) / 4u; rate_x2 = 13u + (bit & 3u); }
    else if (bit == 15u) { cb_id = 0u; rate_x2 = 2u; }
    else if (bit < 5u) { cb_id = 0u; rate_x2 = 3u + bit; }
    else if (bit < 10u) { cb_id = 1u; rate_x2 = 8u + (bit - 5u); }
    else { cb_id = 2u; rate_x2 = 8u + (bit - 10u); }
}

static void free_proj(CudaProj& p) {
    if (p.d_words)      { cudaFree(p.d_words);      p.d_words = nullptr; }
    if (p.d_srow)       { cudaFree(p.d_srow);       p.d_srow  = nullptr; }
    if (p.d_su && p.su_owned) { cudaFree(p.d_su); }
    if (p.d_e_rate_cb)  { cudaFree(p.d_e_rate_cb);  p.d_e_rate_cb  = nullptr; }
    if (p.d_e_word_off) { cudaFree(p.d_e_word_off); p.d_e_word_off = nullptr; }
    p.d_su = nullptr;
    p.su_owned = true;
    p.bytes = 0;
    p.pair_mask = 0;
    p.h_e_rate_cb.clear();
}

struct ScopedProjGuard {
    CudaProj* p = nullptr;
    ~ScopedProjGuard() { if (p) free_proj(*p); }
    void release() noexcept { p = nullptr; }
};

static void free_moe_layer(LoadedCudaMoeLayer& lay) {
    free_proj(lay.gate);
    free_proj(lay.up);
    free_proj(lay.down);
    lay.total_bytes = 0;
    lay.can_fuse_gu = false;
    lay.loaded = false;
}

static bool dispatch_transcode_v1_to_lm_async(uint32_t rate_x2, uint32_t* d_words, uint64_t n_groups_tot) {
    if (!d_words || n_groups_tot == 0ull) return false;
    const uint32_t blocks = static_cast<uint32_t>(
        std::min<uint64_t>((n_groups_tot + 3ull) >> 2, 65535ull));
    switch (rate_x2) {
        case  2: utq_transcode_v1_to_lm_kernel< 2><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case  3: utq_transcode_v1_to_lm_kernel< 3><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case  4: utq_transcode_v1_to_lm_kernel< 4><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case  5: utq_transcode_v1_to_lm_kernel< 5><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case  6: utq_transcode_v1_to_lm_kernel< 6><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case  7: utq_transcode_v1_to_lm_kernel< 7><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case  8: utq_transcode_v1_to_lm_kernel< 8><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case  9: utq_transcode_v1_to_lm_kernel< 9><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case 10: utq_transcode_v1_to_lm_kernel<10><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case 11: utq_transcode_v1_to_lm_kernel<11><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case 12: utq_transcode_v1_to_lm_kernel<12><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case 13: utq_transcode_v1_to_lm_kernel<13><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case 14: utq_transcode_v1_to_lm_kernel<14><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case 15: utq_transcode_v1_to_lm_kernel<15><<<blocks, 128>>>(d_words, n_groups_tot); break;
        case 16: utq_transcode_v1_to_lm_kernel<16><<<blocks, 128>>>(d_words, n_groups_tot); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool dispatch_transcode_v1_to_lm(uint32_t rate_x2, uint32_t* d_words, uint64_t n_groups_tot) {
    if (!dispatch_transcode_v1_to_lm_async(rate_x2, d_words, n_groups_tot)) return false;
    return cudaStreamSynchronize(0) == cudaSuccess;
}

// Template dispatch for decode & prefill across all (CB_ID in 0..2, RATE_X2 in 2..16)
template <uint32_t CB_ID, uint32_t R, int B_TOK>
static void launch_decode_btok_raw(
    cudaStream_t st, const CudaProj& pr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_y, const uint16_t* d_lf16,
    int n_groups, int b_actual, int split_k, uint32_t write_oob_zero = 1u
) {
    const int eff_sk = (split_k > 1) ? split_k : 1;
    float* dst = (eff_sk > 1) ? d_part : d_y;
    utq_decode_sk_kernel<CB_ID, R, B_TOK><<<dim3(pr.N >> 5, n_groups, eff_sk), UTQ_DECODE_THREADS, 0, st>>>(
        pr.d_words, pr.d_srow, d_xrot, d_eids, dst, d_lf16,
        int(pr.N), int(pr.K), n_groups, b_actual, eff_sk, pr.E,
        pr.d_e_rate_cb, pr.d_e_word_off, write_oob_zero);
}

template <uint32_t CB_ID, uint32_t R>
static bool launch_decode_raw(
    cudaStream_t st, const CudaProj& pr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_y, const uint16_t* d_lf16,
    int n_groups, int b_actual, int split_k, uint32_t write_oob_zero = 1u
) {
    if (b_actual == 1) {
        launch_decode_btok_raw<CB_ID, R, 1>(
            st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, 1, split_k, write_oob_zero);
        return true;
    }
    if (b_actual >= 2 && b_actual <= 4) {
        launch_decode_btok_raw<CB_ID, R, 4>(
            st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
        return true;
    }
    if (b_actual >= 5 && b_actual <= 8) {
        launch_decode_btok_raw<CB_ID, R, 8>(
            st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
        return true;
    }
    return false;
}

// The loader checks identical gate/up tags and dimensions before enabling
// fusion, so both projections have the same per-expert word offsets.
template <bool DOWN, uint32_t CB_ID, uint32_t R>
static bool launch_moe128(
    cudaStream_t st, const CudaProj& pr, const uint32_t* up, const uint32_t* ids,
    const uint16_t* x, const float* act, const uint32_t* signs, const int8_t* table,
    const int8_t* lut2, float* result, uint32_t write_oob_zero
) {
    constexpr bool kRagged = (R == 0u ? (CB_ID == 1u || CB_ID == 4u || CB_ID == 5u) : (CB_ID == 0u || CB_ID == 2u));
    constexpr bool kUniform = ((CB_ID == 0u && R >= 5u && R <= 7u) || (CB_ID == 2u && R >= 8u && R <= 10u));
    if constexpr (!kRagged && !kUniform) {
        (void)st; (void)pr; (void)up; (void)ids; (void)x; (void)act;
        (void)signs; (void)table; (void)lut2; (void)result; (void)write_oob_zero;
        return false;
    } else {
        const dim3 grid = DOWN ? dim3(64, 8) : dim3(16, 8, 4);
        constexpr int threads = DOWN ? 128 : 256;
        if constexpr (kRagged) {
            if (pr.d_e_rate_cb && pr.d_e_word_off) {
                // A single-pair ragged shard arrives with its resolved table.
                utq_moe128_kernel<DOWN, 0><<<grid, threads, 0, st>>>(
                    pr.d_words, up, pr.d_srow, ids, pr.E, x, act, signs, table, result,
                    pr.d_e_rate_cb, pr.d_e_word_off, R == 0u ? lut2 : table, write_oob_zero);
                return true;
            }
        }
        if constexpr (kUniform) {
            if (!pr.d_e_rate_cb && !pr.d_e_word_off) {
                utq_moe128_kernel<DOWN, R><<<grid, threads, 0, st>>>(
                    pr.d_words, up, pr.d_srow, ids, pr.E, x, act, signs, table, result,
                    nullptr, nullptr, nullptr, write_oob_zero);
                return true;
            }
        }
        (void)lut2;
        return false;
    }
}

template <uint32_t CB_ID, uint32_t R>
static void launch_moe_gu_swiglu_raw(
    cudaStream_t st, const CudaProj& gpr, const CudaProj& upr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_act, const int8_t* d_li8,
    int n_slots, int x_div, int split_k,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr,
    uint32_t write_oob_zero = 1u, const int8_t* lut1 = nullptr, const int8_t* lut2 = nullptr
) {
    const int eff_sk = (split_k > 1) ? split_k : 1;
    if (d_xraw && eff_sk == 2 && n_slots == 8 && x_div == 8 && gpr.N == 512 && gpr.K == 2048 &&
        launch_moe128<false, CB_ID, R>(st, gpr, upr.d_words, d_eids, d_xraw, nullptr, d_su, d_li8,
                                       lut2, d_part, write_oob_zero)) return;
    if (d_xraw != nullptr) {
        utq_moe_decode_gu_swiglu_kernel<CB_ID, R, true><<<dim3(gpr.N >> 5, n_slots, eff_sk), 256, 0, st>>>(
            gpr.d_words, gpr.d_srow, upr.d_words, upr.d_srow, d_xrot, d_eids,
            d_part, d_act, d_li8, int(gpr.N), int(gpr.K), int(gpr.E),
            n_slots, x_div, eff_sk, act_mode, swiglu_limit, linear_beta, d_xraw, d_su,
            gpr.d_e_rate_cb, gpr.d_e_word_off, write_oob_zero, lut1, lut2);
    } else {
        utq_moe_decode_gu_swiglu_kernel<CB_ID, R, false><<<dim3(gpr.N >> 5, n_slots, eff_sk), 256, 0, st>>>(
            gpr.d_words, gpr.d_srow, upr.d_words, upr.d_srow, d_xrot, d_eids,
            d_part, d_act, d_li8, int(gpr.N), int(gpr.K), int(gpr.E),
            n_slots, x_div, eff_sk, act_mode, swiglu_limit, linear_beta, nullptr, nullptr,
            gpr.d_e_rate_cb, gpr.d_e_word_off, write_oob_zero, lut1, lut2);
    }
}

template <uint32_t CB_ID>
static bool dispatch_moe_gu_swiglu_cb_raw(
    cudaStream_t st, uint32_t rate_x2, const CudaProj& gpr, const CudaProj& upr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_act, const int8_t* d_li8,
    int n_slots, int x_div, int split_k,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr,
    uint32_t write_oob_zero = 1u
) {
    auto run = [&](auto rate_tag) {
        constexpr uint32_t R = decltype(rate_tag)::value;
        launch_moe_gu_swiglu_raw<CB_ID, R>(
            st, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8,
            n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta, d_xraw, d_su, write_oob_zero);
        return true;
    };
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: return run(std::integral_constant<uint32_t, 2>{});
            case 3: return run(std::integral_constant<uint32_t, 3>{});
            case 4: return run(std::integral_constant<uint32_t, 4>{});
            case 5: return run(std::integral_constant<uint32_t, 5>{});
            case 6: return run(std::integral_constant<uint32_t, 6>{});
            case 7: return run(std::integral_constant<uint32_t, 7>{});
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: return run(std::integral_constant<uint32_t,  8>{});
            case  9: return run(std::integral_constant<uint32_t,  9>{});
            case 10: return run(std::integral_constant<uint32_t, 10>{});
            case 11: return run(std::integral_constant<uint32_t, 11>{});
            case 12: return run(std::integral_constant<uint32_t, 12>{});
            case 13: return run(std::integral_constant<uint32_t, 13>{});
            case 14: return run(std::integral_constant<uint32_t, 14>{});
            case 15: return run(std::integral_constant<uint32_t, 15>{});
            case 16: return run(std::integral_constant<uint32_t, 16>{});
            default: return false;
        }
    }
}

static bool dispatch_moe_gu_swiglu_pair(
    cudaStream_t st, uint32_t cb_id, uint32_t rate_x2,
    const CudaProj& gpr, const CudaProj& upr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_act, const int8_t* const d_li8[3],
    int n_slots, int x_div, int split_k,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr,
    uint32_t write_oob_zero = 1u
) {
    switch (cb_id) {
        case 0:
            return dispatch_moe_gu_swiglu_cb_raw<0>(
                st, rate_x2, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[0],
                n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta, d_xraw, d_su, write_oob_zero);
        case 1:
            return dispatch_moe_gu_swiglu_cb_raw<1>(
                st, rate_x2, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[1],
                n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta, d_xraw, d_su, write_oob_zero);
        case 2:
            return dispatch_moe_gu_swiglu_cb_raw<2>(
                st, rate_x2, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[2],
                n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta, d_xraw, d_su, write_oob_zero);
        default:
            return false;
    }
}

template <bool DOWN>
static bool launch_moe_group_decode(
    cudaStream_t st, const CudaProj& pr, const CudaProj* up, const __nv_bfloat16* x,
    const uint32_t* ids, const int4* groups, float* part, float* out, const int8_t* const lut[3],
    int slots, int x_div, int split_k, uint32_t act_mode = 0, float limit = 0.0f, float beta = 0.0f
) {
    if (!pr.d_e_rate_cb) {
        if (utq_pair_bit(pr.cb_id, pr.rate_x2) < 0) return false;
    } else if (pr.pair_mask == 0u) {
        return false;
    }
    // H and I are both projection input dimensions, padded to multiples of 128.
    const dim3 grid(pr.N / (DOWN ? 64 : 32), slots, split_k);
    const uint8_t tag = static_cast<uint8_t>((pr.cb_id << 5) | pr.rate_x2);
    utq_moe_group_decode_kernel<DOWN><<<grid, DOWN ? 128 : 256, 0, st>>>(
        pr.d_words, pr.d_srow, up ? up->d_words : nullptr, up ? up->d_srow : nullptr,
        x, ids, groups, part, out, lut[0], lut[1], lut[2], int(pr.N), int(pr.K), int(pr.E),
        slots, x_div, split_k, pr.d_e_rate_cb, pr.d_e_word_off, tag, act_mode, limit, beta);
    return true;
}

static bool dispatch_moe_gu_swiglu(
    cudaStream_t st,
    const CudaProj& gpr, const CudaProj& upr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_act, const int8_t* const d_li8[3],
    int n_slots, int x_div, int split_k,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    const uint16_t* d_xraw, const uint32_t* d_su, const int4* groups
) {
    if (groups) {
        if (!launch_moe_group_decode<false>(st, gpr, &upr, d_xrot, d_eids, groups, d_part, d_act, d_li8,
                                            n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta)) {
            return false;
        }
    } else if (!gpr.d_e_rate_cb) {
        if (!dispatch_moe_gu_swiglu_pair(
                st, gpr.cb_id, gpr.rate_x2, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8,
                n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta, d_xraw, d_su, 1u)) {
            return false;
        }
    } else if (has_multi_pairs(gpr.pair_mask)) {
        switch (utq_fused_cb_mask(gpr.pair_mask)) {
            case 1u:
                launch_moe_gu_swiglu_raw<1, 0>(
                    st, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[0], n_slots, x_div, split_k,
                    act_mode, swiglu_limit, linear_beta, d_xraw, d_su, 1u, d_li8[1], d_li8[2]);
                break;
            case 2u:
                launch_moe_gu_swiglu_raw<2, 0>(
                    st, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[0], n_slots, x_div, split_k,
                    act_mode, swiglu_limit, linear_beta, d_xraw, d_su, 1u, d_li8[1], d_li8[2]);
                break;
            case 4u:
                launch_moe_gu_swiglu_raw<4, 0>(
                    st, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[0], n_slots, x_div, split_k,
                    act_mode, swiglu_limit, linear_beta, d_xraw, d_su, 1u, d_li8[1], d_li8[2]);
                break;
            case 5u:
                launch_moe_gu_swiglu_raw<5, 0>(
                    st, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[0], n_slots, x_div, split_k,
                    act_mode, swiglu_limit, linear_beta, d_xraw, d_su, 1u, nullptr, d_li8[2]);
                break;
            default:
                launch_moe_gu_swiglu_raw<7, 0>(
                    st, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8[0], n_slots, x_div, split_k,
                    act_mode, swiglu_limit, linear_beta, d_xraw, d_su, 1u, d_li8[1], d_li8[2]);
                break;
        }
    } else {
        if (gpr.pair_mask == 0u) return false;
        uint32_t cb = 0u, r = 0u;
        utq_pair_from_bit(utq_ctz32(gpr.pair_mask), cb, r);
        if (!dispatch_moe_gu_swiglu_pair(
                st, cb, r, gpr, upr, d_xrot, d_eids, d_part, d_act, d_li8,
                n_slots, x_div, split_k, act_mode, swiglu_limit, linear_beta, d_xraw, d_su, 1u)) {
            return false;
        }
    }
    if (split_k > 1) {
        utq_moe_splitk_swiglu_reduce_kernel<<<dim3((gpr.N + 255u) / 256u, n_slots, 1), 256, 0, st>>>(
            d_part, gpr.d_srow, upr.d_srow, d_eids, d_act,
            int(gpr.N), int(gpr.E), n_slots, split_k, act_mode, swiglu_limit, linear_beta);
    }
    return true;
}

template <uint32_t CB_ID, uint32_t R>
static void launch_moe_down_raw(
    cudaStream_t st, const CudaProj& pr,
    const __nv_bfloat16* d_drot, const uint32_t* d_eids,
    float* d_part, float* d_sout, const int8_t* d_li8,
    int n_slots, int split_k,
    const float* d_act_f32 = nullptr, const uint32_t* d_su = nullptr,
    uint32_t write_oob_zero = 1u, const int8_t* lut1 = nullptr, const int8_t* lut2 = nullptr
) {
    const uint32_t n_cta_x = ((pr.N >> 5) + 1u) >> 1;
    const int eff_sk = (split_k > 1) ? split_k : 1;
    if (d_act_f32 && eff_sk == 1 && n_slots == 8 && pr.N == 2048 && pr.K == 512 &&
        launch_moe128<true, CB_ID, R>(st, pr, nullptr, d_eids, nullptr, d_act_f32, d_su, d_li8,
                                      lut2, d_sout, write_oob_zero)) return;
    if (d_act_f32 != nullptr) {
        utq_moe_decode_down_kernel<CB_ID, R, true><<<dim3(n_cta_x, n_slots, eff_sk), 128, 0, st>>>(
            pr.d_words, pr.d_srow, d_drot, d_eids, d_part, d_sout, d_li8,
            int(pr.N), int(pr.K), int(pr.E), n_slots, eff_sk, d_act_f32, d_su,
            pr.d_e_rate_cb, pr.d_e_word_off, write_oob_zero, lut1, lut2);
    } else {
        utq_moe_decode_down_kernel<CB_ID, R, false><<<dim3(n_cta_x, n_slots, eff_sk), 128, 0, st>>>(
            pr.d_words, pr.d_srow, d_drot, d_eids, d_part, d_sout, d_li8,
            int(pr.N), int(pr.K), int(pr.E), n_slots, eff_sk, nullptr, nullptr,
            pr.d_e_rate_cb, pr.d_e_word_off, write_oob_zero, lut1, lut2);
    }
}

template <uint32_t CB_ID>
static bool dispatch_moe_down_cb_raw(
    cudaStream_t st, uint32_t rate_x2, const CudaProj& pr,
    const __nv_bfloat16* d_drot, const uint32_t* d_eids,
    float* d_part, float* d_sout, const int8_t* d_li8,
    int n_slots, int split_k,
    const float* d_act_f32 = nullptr, const uint32_t* d_su = nullptr,
    uint32_t write_oob_zero = 1u
) {
    auto run = [&](auto rate_tag) {
        constexpr uint32_t R = decltype(rate_tag)::value;
        launch_moe_down_raw<CB_ID, R>(
            st, pr, d_drot, d_eids, d_part, d_sout, d_li8, n_slots, split_k, d_act_f32, d_su, write_oob_zero);
        return true;
    };
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: return run(std::integral_constant<uint32_t, 2>{});
            case 3: return run(std::integral_constant<uint32_t, 3>{});
            case 4: return run(std::integral_constant<uint32_t, 4>{});
            case 5: return run(std::integral_constant<uint32_t, 5>{});
            case 6: return run(std::integral_constant<uint32_t, 6>{});
            case 7: return run(std::integral_constant<uint32_t, 7>{});
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: return run(std::integral_constant<uint32_t,  8>{});
            case  9: return run(std::integral_constant<uint32_t,  9>{});
            case 10: return run(std::integral_constant<uint32_t, 10>{});
            case 11: return run(std::integral_constant<uint32_t, 11>{});
            case 12: return run(std::integral_constant<uint32_t, 12>{});
            case 13: return run(std::integral_constant<uint32_t, 13>{});
            case 14: return run(std::integral_constant<uint32_t, 14>{});
            case 15: return run(std::integral_constant<uint32_t, 15>{});
            case 16: return run(std::integral_constant<uint32_t, 16>{});
            default: return false;
        }
    }
}

static bool dispatch_moe_down_pair(
    cudaStream_t st, uint32_t cb_id, uint32_t rate_x2, const CudaProj& pr,
    const __nv_bfloat16* d_drot, const uint32_t* d_eids,
    float* d_part, float* d_sout, const int8_t* const d_li8[3],
    int n_slots, int split_k,
    const float* d_act_f32 = nullptr, const uint32_t* d_su = nullptr,
    uint32_t write_oob_zero = 1u
) {
    switch (cb_id) {
        case 0:
            return dispatch_moe_down_cb_raw<0>(
                st, rate_x2, pr, d_drot, d_eids, d_part, d_sout, d_li8[0],
                n_slots, split_k, d_act_f32, d_su, write_oob_zero);
        case 1:
            return dispatch_moe_down_cb_raw<1>(
                st, rate_x2, pr, d_drot, d_eids, d_part, d_sout, d_li8[1],
                n_slots, split_k, d_act_f32, d_su, write_oob_zero);
        case 2:
            return dispatch_moe_down_cb_raw<2>(
                st, rate_x2, pr, d_drot, d_eids, d_part, d_sout, d_li8[2],
                n_slots, split_k, d_act_f32, d_su, write_oob_zero);
        default:
            return false;
    }
}

static bool dispatch_moe_down(
    cudaStream_t st,
    const CudaProj& pr,
    const __nv_bfloat16* d_drot, const uint32_t* d_eids,
    float* d_part, float* d_sout, const int8_t* const d_li8[3],
    int n_slots, int split_k,
    const float* d_act_f32, const uint32_t* d_su, const int4* groups
) {
    if (groups) {
        if (!launch_moe_group_decode<true>(st, pr, nullptr, d_drot, d_eids, groups, d_part, d_sout, d_li8,
                                           n_slots, 1, split_k)) {
            return false;
        }
    } else if (!pr.d_e_rate_cb) {
        if (!dispatch_moe_down_pair(
                st, pr.cb_id, pr.rate_x2, pr, d_drot, d_eids, d_part, d_sout, d_li8,
                n_slots, split_k, d_act_f32, d_su, 1u)) {
            return false;
        }
    } else if (has_multi_pairs(pr.pair_mask)) {
        switch (utq_fused_cb_mask(pr.pair_mask)) {
            case 1u:
                launch_moe_down_raw<1, 0>(
                    st, pr, d_drot, d_eids, d_part, d_sout, d_li8[0], n_slots, split_k,
                    d_act_f32, d_su, 1u, d_li8[1], d_li8[2]);
                break;
            case 2u:
                launch_moe_down_raw<2, 0>(
                    st, pr, d_drot, d_eids, d_part, d_sout, d_li8[0], n_slots, split_k,
                    d_act_f32, d_su, 1u, d_li8[1], d_li8[2]);
                break;
            case 4u:
                launch_moe_down_raw<4, 0>(
                    st, pr, d_drot, d_eids, d_part, d_sout, d_li8[0], n_slots, split_k,
                    d_act_f32, d_su, 1u, d_li8[1], d_li8[2]);
                break;
            case 5u:
                launch_moe_down_raw<5, 0>(
                    st, pr, d_drot, d_eids, d_part, d_sout, d_li8[0], n_slots, split_k,
                    d_act_f32, d_su, 1u, nullptr, d_li8[2]);
                break;
            default:
                launch_moe_down_raw<7, 0>(
                    st, pr, d_drot, d_eids, d_part, d_sout, d_li8[0], n_slots, split_k,
                    d_act_f32, d_su, 1u, d_li8[1], d_li8[2]);
                break;
        }
    } else {
        if (pr.pair_mask == 0u) return false;
        uint32_t cb = 0u, r = 0u;
        utq_pair_from_bit(utq_ctz32(pr.pair_mask), cb, r);
        if (!dispatch_moe_down_pair(
                st, cb, r, pr, d_drot, d_eids, d_part, d_sout, d_li8,
                n_slots, split_k, d_act_f32, d_su, 1u)) {
            return false;
        }
    }
    if (split_k > 1) {
        utq_moe_splitk_down_reduce_kernel<<<dim3((pr.N + 255u) / 256u, n_slots, 1), 256, 0, st>>>(
            d_part, pr.d_srow, d_eids, d_sout, int(pr.N), int(pr.E), n_slots, split_k);
    }
    return true;
}

template <uint32_t CB_ID>
static bool dispatch_decode_cb_raw(
    cudaStream_t st, uint32_t rate_x2, const CudaProj& pr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_y, const uint16_t* d_lf16,
    int n_groups, int b_actual, int split_k, uint32_t write_oob_zero = 1u
) {
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: return launch_decode_raw<CB_ID, 2>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 3: return launch_decode_raw<CB_ID, 3>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 4: return launch_decode_raw<CB_ID, 4>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 5: return launch_decode_raw<CB_ID, 5>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 6: return launch_decode_raw<CB_ID, 6>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 7: return launch_decode_raw<CB_ID, 7>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: return launch_decode_raw<CB_ID,  8>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case  9: return launch_decode_raw<CB_ID,  9>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 10: return launch_decode_raw<CB_ID, 10>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 11: return launch_decode_raw<CB_ID, 11>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 12: return launch_decode_raw<CB_ID, 12>(st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 13: return launch_decode_raw<CB_ID, 13>(
                st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 14: return launch_decode_raw<CB_ID, 14>(
                st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 15: return launch_decode_raw<CB_ID, 15>(
                st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            case 16: return launch_decode_raw<CB_ID, 16>(
                st, pr, d_xrot, d_eids, d_part, d_y, d_lf16, n_groups, b_actual, split_k, write_oob_zero);
            default: return false;
        }
    }
}

static bool dispatch_decode_pair(
    cudaStream_t st, uint32_t cb_id, uint32_t rate_x2, const CudaProj& pr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_y, const uint16_t* const d_lf16[3],
    int n_groups, int b_actual, int split_k, uint32_t write_oob_zero = 1u
) {
    switch (cb_id) {
        case 0: return dispatch_decode_cb_raw<0>(st, rate_x2, pr, d_xrot, d_eids, d_part, d_y, d_lf16[0], n_groups, b_actual, split_k, write_oob_zero);
        case 1: return dispatch_decode_cb_raw<1>(st, rate_x2, pr, d_xrot, d_eids, d_part, d_y, d_lf16[1], n_groups, b_actual, split_k, write_oob_zero);
        case 2: return dispatch_decode_cb_raw<2>(st, rate_x2, pr, d_xrot, d_eids, d_part, d_y, d_lf16[2], n_groups, b_actual, split_k, write_oob_zero);
        default: return false;
    }
}

static bool dispatch_decode(
    cudaStream_t st, const CudaProj& pr,
    const __nv_bfloat16* d_xrot, const uint32_t* d_eids,
    float* d_part, float* d_y, const uint16_t* const d_lf16[3],
    int n_groups, int b_actual, int split_k
) {
    if (!pr.d_e_rate_cb) {
        if (!dispatch_decode_pair(
                st, pr.cb_id, pr.rate_x2, pr, d_xrot, d_eids, d_part, d_y, d_lf16,
                n_groups, b_actual, split_k, 1u)) {
            return false;
        }
    } else if (b_actual == 1 && has_multi_pairs(pr.pair_mask)) {
        const int eff_sk = (split_k > 1) ? split_k : 1;
        float* dst = (eff_sk > 1) ? d_part : d_y;
        const dim3 grid(pr.N >> 5, n_groups, eff_sk);
        switch (utq_fused_cb_mask(pr.pair_mask)) {
            case 1u:
                utq_decode_sk_kernel<1, 0, 1><<<grid, UTQ_DECODE_THREADS, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_eids, dst, d_lf16[0],
                    int(pr.N), int(pr.K), n_groups, 1, eff_sk, pr.E, pr.d_e_rate_cb, pr.d_e_word_off,
                    1u, d_lf16[1], d_lf16[2]);
                break;
            case 2u:
                utq_decode_sk_kernel<2, 0, 1><<<grid, UTQ_DECODE_THREADS, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_eids, dst, d_lf16[0],
                    int(pr.N), int(pr.K), n_groups, 1, eff_sk, pr.E, pr.d_e_rate_cb, pr.d_e_word_off,
                    1u, d_lf16[1], d_lf16[2]);
                break;
            case 4u:
                utq_decode_sk_kernel<4, 0, 1><<<grid, UTQ_DECODE_THREADS, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_eids, dst, d_lf16[0],
                    int(pr.N), int(pr.K), n_groups, 1, eff_sk, pr.E, pr.d_e_rate_cb, pr.d_e_word_off,
                    1u, d_lf16[1], d_lf16[2]);
                break;
            case 5u:
                utq_decode_sk_kernel<5, 0, 1><<<grid, UTQ_DECODE_THREADS, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_eids, dst, d_lf16[0],
                    int(pr.N), int(pr.K), n_groups, 1, eff_sk, pr.E, pr.d_e_rate_cb, pr.d_e_word_off,
                    1u, nullptr, d_lf16[2]);
                break;
            default:
                utq_decode_sk_kernel<7, 0, 1><<<grid, UTQ_DECODE_THREADS, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_eids, dst, d_lf16[0],
                    int(pr.N), int(pr.K), n_groups, 1, eff_sk, pr.E, pr.d_e_rate_cb, pr.d_e_word_off,
                    1u, d_lf16[1], d_lf16[2]);
                break;
        }
    } else {
        uint32_t m = pr.pair_mask;
        if (m == 0u) return false;
        uint32_t idx = 0u;
        while (m) {
            const uint32_t bit = utq_ctz32(m);
            m &= (m - 1u);
            uint32_t cb = 0u, r = 0u;
            utq_pair_from_bit(bit, cb, r);
            const uint32_t oob_z = (idx == 0u) ? 1u : 0u;
            ++idx;
            if (!dispatch_decode_pair(
                    st, cb, r, pr, d_xrot, d_eids, d_part, d_y, d_lf16,
                    n_groups, b_actual, split_k, oob_z)) {
                return false;
            }
        }
    }
    if (split_k > 1) {
        utq_splitk_reduce_kernel<<<dim3((pr.N + 255u) / 256u, b_actual, n_groups), 256, 0, st>>>(
            d_part, pr.d_srow, d_eids, d_y, int(pr.N), n_groups, b_actual, split_k, pr.E);
    }
    return true;
}

template <uint32_t CB_ID>
static bool dispatch_prefill_cb_raw(
    cudaStream_t st, uint32_t rate_x2, const CudaProj& pr,
    const int8_t* d_qi8, const float* d_sblk,
    const UtqExpertTile* d_tiles, uint32_t n_tiles,
    float* d_y, const int8_t* d_li8
) {
    dim3 grid(pr.N >> 5, n_tiles);
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: utq_prefill_i8_tc_kernel<CB_ID, 2><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 3: utq_prefill_i8_tc_kernel<CB_ID, 3><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 4: utq_prefill_i8_tc_kernel<CB_ID, 4><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 5: utq_prefill_i8_tc_kernel<CB_ID, 5><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 6: utq_prefill_i8_tc_kernel<CB_ID, 6><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 7: utq_prefill_i8_tc_kernel<CB_ID, 7><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: utq_prefill_i8_tc_kernel<CB_ID,  8><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case  9: utq_prefill_i8_tc_kernel<CB_ID,  9><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 10: utq_prefill_i8_tc_kernel<CB_ID, 10><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 11: utq_prefill_i8_tc_kernel<CB_ID, 11><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 12: utq_prefill_i8_tc_kernel<CB_ID, 12><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 13: utq_prefill_i8_tc_kernel<CB_ID, 13><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            case 14: utq_prefill_i8_tc_kernel<CB_ID, 14><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            case 15: utq_prefill_i8_tc_kernel<CB_ID, 15><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            case 16: utq_prefill_i8_tc_kernel<CB_ID, 16><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            default: return false;
        }
    }
}

static bool dispatch_prefill_pair(
    cudaStream_t st, uint32_t cb_id, uint32_t rate_x2, const CudaProj& pr,
    const int8_t* d_qi8, const float* d_sblk,
    const UtqExpertTile* d_tiles, uint32_t n_tiles,
    float* d_y, const int8_t* const d_li8[3]
) {
    switch (cb_id) {
        case 0: return dispatch_prefill_cb_raw<0>(st, rate_x2, pr, d_qi8, d_sblk, d_tiles, n_tiles, d_y, d_li8[0]);
        case 1: return dispatch_prefill_cb_raw<1>(st, rate_x2, pr, d_qi8, d_sblk, d_tiles, n_tiles, d_y, d_li8[1]);
        case 2: return dispatch_prefill_cb_raw<2>(st, rate_x2, pr, d_qi8, d_sblk, d_tiles, n_tiles, d_y, d_li8[2]);
        default: return false;
    }
}

static bool dispatch_prefill(
    cudaStream_t st, const CudaProj& pr,
    const int8_t* d_qi8, const float* d_sblk,
    const UtqExpertTile* d_tiles, uint32_t n_tiles,
    float* d_y, const int8_t* const d_li8[3]
) {
    if (!pr.d_e_rate_cb) {
        return dispatch_prefill_pair(st, pr.cb_id, pr.rate_x2, pr, d_qi8, d_sblk, d_tiles, n_tiles, d_y, d_li8);
    }
    if (has_multi_pairs(pr.pair_mask)) {
        const dim3 grid(pr.N >> 5, n_tiles);
        switch (utq_fused_cb_mask(pr.pair_mask)) {
            case 1u:
                utq_prefill_i8_tc_kernel<1, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_li8[1], d_li8[2]);
                return true;
            case 2u:
                utq_prefill_i8_tc_kernel<2, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_li8[1], d_li8[2]);
                return true;
            case 4u:
                utq_prefill_i8_tc_kernel<4, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_li8[1], d_li8[2]);
                return true;
            case 5u:
                utq_prefill_i8_tc_kernel<5, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, nullptr, d_li8[2]);
                return true;
            default:
                utq_prefill_i8_tc_kernel<7, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_qi8, d_sblk, d_tiles, d_y, d_li8[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_li8[1], d_li8[2]);
                return true;
        }
    }
    if (pr.pair_mask == 0u) return false;
    uint32_t cb = 0u, r = 0u;
    utq_pair_from_bit(utq_ctz32(pr.pair_mask), cb, r);
    return dispatch_prefill_pair(st, cb, r, pr, d_qi8, d_sblk, d_tiles, n_tiles, d_y, d_li8);
}

template <uint32_t CB_ID>
static bool dispatch_prefill_bf16_cb_raw(
    cudaStream_t st, uint32_t rate_x2, const CudaProj& pr,
    const __nv_bfloat16* d_xrot,
    const UtqExpertTile* d_tiles, uint32_t n_tiles,
    float* d_y, const uint16_t* d_lbf16
) {
    dim3 grid(pr.N >> 5, n_tiles);
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: utq_prefill_bf16_tc_kernel<CB_ID, 2><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 3: utq_prefill_bf16_tc_kernel<CB_ID, 3><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 4: utq_prefill_bf16_tc_kernel<CB_ID, 4><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 5: utq_prefill_bf16_tc_kernel<CB_ID, 5><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 6: utq_prefill_bf16_tc_kernel<CB_ID, 6><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 7: utq_prefill_bf16_tc_kernel<CB_ID, 7><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: utq_prefill_bf16_tc_kernel<CB_ID,  8><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case  9: utq_prefill_bf16_tc_kernel<CB_ID,  9><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 10: utq_prefill_bf16_tc_kernel<CB_ID, 10><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 11: utq_prefill_bf16_tc_kernel<CB_ID, 11><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 12: utq_prefill_bf16_tc_kernel<CB_ID, 12><<<grid, 128, 0, st>>>(pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off); return true;
            case 13: utq_prefill_bf16_tc_kernel<CB_ID, 13><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            case 14: utq_prefill_bf16_tc_kernel<CB_ID, 14><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            case 15: utq_prefill_bf16_tc_kernel<CB_ID, 15><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            case 16: utq_prefill_bf16_tc_kernel<CB_ID, 16><<<grid, 128, 0, st>>>(
                pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16, int(pr.N), int(pr.K),
                pr.d_e_rate_cb, pr.d_e_word_off);
                return true;
            default: return false;
        }
    }
}

static bool dispatch_prefill_bf16_pair(
    cudaStream_t st, uint32_t cb_id, uint32_t rate_x2, const CudaProj& pr,
    const __nv_bfloat16* d_xrot,
    const UtqExpertTile* d_tiles, uint32_t n_tiles,
    float* d_y, const uint16_t* const d_lbf16[3]
) {
    switch (cb_id) {
        case 0: return dispatch_prefill_bf16_cb_raw<0>(st, rate_x2, pr, d_xrot, d_tiles, n_tiles, d_y, d_lbf16[0]);
        case 1: return dispatch_prefill_bf16_cb_raw<1>(st, rate_x2, pr, d_xrot, d_tiles, n_tiles, d_y, d_lbf16[1]);
        case 2: return dispatch_prefill_bf16_cb_raw<2>(st, rate_x2, pr, d_xrot, d_tiles, n_tiles, d_y, d_lbf16[2]);
        default: return false;
    }
}

static bool dispatch_prefill_bf16(
    cudaStream_t st, const CudaProj& pr,
    const __nv_bfloat16* d_xrot,
    const UtqExpertTile* d_tiles, uint32_t n_tiles,
    float* d_y, const uint16_t* const d_lbf16[3]
) {
    if (!pr.d_e_rate_cb) {
        return dispatch_prefill_bf16_pair(st, pr.cb_id, pr.rate_x2, pr, d_xrot, d_tiles, n_tiles, d_y, d_lbf16);
    }
    if (has_multi_pairs(pr.pair_mask)) {
        const dim3 grid(pr.N >> 5, n_tiles);
        switch (utq_fused_cb_mask(pr.pair_mask)) {
            case 1u:
                utq_prefill_bf16_tc_kernel<1, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
            case 2u:
                utq_prefill_bf16_tc_kernel<2, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
            case 4u:
                utq_prefill_bf16_tc_kernel<4, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
            case 5u:
                utq_prefill_bf16_tc_kernel<5, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, nullptr, d_lbf16[2]);
                return true;
            default:
                utq_prefill_bf16_tc_kernel<7, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xrot, d_tiles, d_y, d_lbf16[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
        }
    }
    if (pr.pair_mask == 0u) return false;
    uint32_t cb = 0u, r = 0u;
    utq_pair_from_bit(utq_ctz32(pr.pair_mask), cb, r);
    return dispatch_prefill_bf16_pair(st, cb, r, pr, d_xrot, d_tiles, n_tiles, d_y, d_lbf16);
}

// Roofline Dense Dequant-to-BF16 Dispatcher (24 valid utq.v1 (cb, rate) pairs)
template <uint32_t CB_ID>
static bool dispatch_dequant_dense_bf16_cb(
    cudaStream_t st, const CudaProj& pr,
    uint32_t rt_start, uint32_t row_count, uint32_t apply_srow,
    uint16_t* d_w_bf16, const int8_t* d_li8
) {
    const dim3 grid(pr.K >> 7, (row_count + 31u) >> 5);
    const float* sr_ptr = apply_srow ? pr.d_srow : nullptr;
    if constexpr (CB_ID == 0u) {
        switch (pr.rate_x2) {
            case 2: utq_dequant_dense_bf16_kernel<CB_ID, 2><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 3: utq_dequant_dense_bf16_kernel<CB_ID, 3><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 4: utq_dequant_dense_bf16_kernel<CB_ID, 4><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 5: utq_dequant_dense_bf16_kernel<CB_ID, 5><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 6: utq_dequant_dense_bf16_kernel<CB_ID, 6><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 7: utq_dequant_dense_bf16_kernel<CB_ID, 7><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            default: return false;
        }
    } else {
        switch (pr.rate_x2) {
            case  8: utq_dequant_dense_bf16_kernel<CB_ID,  8><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case  9: utq_dequant_dense_bf16_kernel<CB_ID,  9><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 10: utq_dequant_dense_bf16_kernel<CB_ID, 10><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 11: utq_dequant_dense_bf16_kernel<CB_ID, 11><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 12: utq_dequant_dense_bf16_kernel<CB_ID, 12><<<grid, 128, 0, st>>>(pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 13: utq_dequant_dense_bf16_kernel<CB_ID, 13><<<grid, 128, 0, st>>>(
                pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 14: utq_dequant_dense_bf16_kernel<CB_ID, 14><<<grid, 128, 0, st>>>(
                pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 15: utq_dequant_dense_bf16_kernel<CB_ID, 15><<<grid, 128, 0, st>>>(
                pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            case 16: utq_dequant_dense_bf16_kernel<CB_ID, 16><<<grid, 128, 0, st>>>(
                pr.d_words, sr_ptr, d_li8, d_w_bf16, rt_start, row_count, pr.K); return true;
            default: return false;
        }
    }
}

static bool dispatch_dequant_dense_bf16(
    cudaStream_t st, const CudaProj& pr,
    uint32_t rt_start, uint32_t row_count, uint32_t apply_srow,
    uint16_t* d_w_bf16, const int8_t* const d_li8[3]
) {
    switch (pr.cb_id) {
        case 0: return dispatch_dequant_dense_bf16_cb<0>(st, pr, rt_start, row_count, apply_srow, d_w_bf16, d_li8[0]);
        case 1: return dispatch_dequant_dense_bf16_cb<1>(st, pr, rt_start, row_count, apply_srow, d_w_bf16, d_li8[1]);
        case 2: return dispatch_dequant_dense_bf16_cb<2>(st, pr, rt_start, row_count, apply_srow, d_w_bf16, d_li8[2]);
        default: return false;
    }
}

template <uint32_t CB_ID>
static bool dispatch_dequant_canonical_bf16_cb(
    cudaStream_t st, uint32_t rate_x2, uint32_t grid_x,
    const uint32_t* d_tw, const float* d_sr, const uint32_t* d_su, const int8_t* d_li8,
    uint16_t* d_out, uint32_t pad_n, uint32_t pad_k, uint32_t orig_n, uint32_t orig_k
) {
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: utq_dequant_canonical_bf16_kernel<CB_ID, 2><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 3: utq_dequant_canonical_bf16_kernel<CB_ID, 3><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 4: utq_dequant_canonical_bf16_kernel<CB_ID, 4><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 5: utq_dequant_canonical_bf16_kernel<CB_ID, 5><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 6: utq_dequant_canonical_bf16_kernel<CB_ID, 6><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 7: utq_dequant_canonical_bf16_kernel<CB_ID, 7><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: utq_dequant_canonical_bf16_kernel<CB_ID,  8><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case  9: utq_dequant_canonical_bf16_kernel<CB_ID,  9><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 10: utq_dequant_canonical_bf16_kernel<CB_ID, 10><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 11: utq_dequant_canonical_bf16_kernel<CB_ID, 11><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 12: utq_dequant_canonical_bf16_kernel<CB_ID, 12><<<grid_x, 128, 0, st>>>(d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 13: utq_dequant_canonical_bf16_kernel<CB_ID, 13><<<grid_x, 128, 0, st>>>(
                d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 14: utq_dequant_canonical_bf16_kernel<CB_ID, 14><<<grid_x, 128, 0, st>>>(
                d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 15: utq_dequant_canonical_bf16_kernel<CB_ID, 15><<<grid_x, 128, 0, st>>>(
                d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            case 16: utq_dequant_canonical_bf16_kernel<CB_ID, 16><<<grid_x, 128, 0, st>>>(
                d_tw, d_sr, d_su, d_li8, d_out, pad_n, pad_k, orig_n, orig_k); return true;
            default: return false;
        }
    }
}

// Roofline Dense Dequant-to-FP8-E4M3 Dispatcher (24 valid utq.v1 (cb, rate) pairs)
template <uint32_t CB_ID>
static bool dispatch_dequant_dense_e4m3_cb(
    cudaStream_t st, const CudaProj& pr,
    uint32_t rt_start, uint32_t row_count,
    uint8_t* d_w_e4m3, const uint8_t* d_le4m3
) {
    const dim3 grid(pr.K >> 7, (row_count + 31u) >> 5);
    if constexpr (CB_ID == 0u) {
        switch (pr.rate_x2) {
            case 2: utq_dequant_dense_e4m3_kernel<CB_ID, 2><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 3: utq_dequant_dense_e4m3_kernel<CB_ID, 3><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 4: utq_dequant_dense_e4m3_kernel<CB_ID, 4><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 5: utq_dequant_dense_e4m3_kernel<CB_ID, 5><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 6: utq_dequant_dense_e4m3_kernel<CB_ID, 6><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 7: utq_dequant_dense_e4m3_kernel<CB_ID, 7><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            default: return false;
        }
    } else {
        switch (pr.rate_x2) {
            case  8: utq_dequant_dense_e4m3_kernel<CB_ID,  8><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case  9: utq_dequant_dense_e4m3_kernel<CB_ID,  9><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 10: utq_dequant_dense_e4m3_kernel<CB_ID, 10><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 11: utq_dequant_dense_e4m3_kernel<CB_ID, 11><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 12: utq_dequant_dense_e4m3_kernel<CB_ID, 12><<<grid, 128, 0, st>>>(pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 13: utq_dequant_dense_e4m3_kernel<CB_ID, 13><<<grid, 128, 0, st>>>(
                pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 14: utq_dequant_dense_e4m3_kernel<CB_ID, 14><<<grid, 128, 0, st>>>(
                pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 15: utq_dequant_dense_e4m3_kernel<CB_ID, 15><<<grid, 128, 0, st>>>(
                pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            case 16: utq_dequant_dense_e4m3_kernel<CB_ID, 16><<<grid, 128, 0, st>>>(
                pr.d_words, d_le4m3, d_w_e4m3, rt_start, row_count, pr.K); return true;
            default: return false;
        }
    }
}

static bool dispatch_dequant_dense_e4m3(
    cudaStream_t st, const CudaProj& pr,
    uint32_t rt_start, uint32_t row_count,
    uint8_t* d_w_e4m3, const uint8_t* const d_le4m3[3]
) {
    switch (pr.cb_id) {
        case 0: return dispatch_dequant_dense_e4m3_cb<0>(st, pr, rt_start, row_count, d_w_e4m3, d_le4m3[0]);
        case 1: return dispatch_dequant_dense_e4m3_cb<1>(st, pr, rt_start, row_count, d_w_e4m3, d_le4m3[1]);
        case 2: return dispatch_dequant_dense_e4m3_cb<2>(st, pr, rt_start, row_count, d_w_e4m3, d_le4m3[2]);
        default: return false;
    }
}

// Fast rank-1 epilogue for FP8 cublasLtMatmul: d_y[tok, y_col + n0 + col] = raw[tok, col] * s_row[n0 + col] * x_sc[tok]
static __global__ void __launch_bounds__(256) utq_scale_dense_fp8_out_kernel(
    const void*  __restrict__ d_raw,       // [sub_tok, n_pad] (BF16 if raw_is_bf16 else F32)
    uint32_t                  n_pad,
    uint32_t                  raw_is_bf16,
    const float* __restrict__ s_row_off,   // s_row + n0
    const float* __restrict__ x_sc,        // [sub_tok]
    void*        __restrict__ d_y_off,     // d_y + tok0 * y_ld
    uint32_t                  y_ld,
    uint32_t                  y_col_off,   // y_col + n0
    uint32_t                  y_is_f32,
    uint32_t                  sub_tok,
    uint32_t                  n_cur
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t j0  = (blockIdx.x * blockDim.x + threadIdx.x) * 2u;
    if (tok >= sub_tok || j0 >= n_cur) return;
    const float xs = __ldg(x_sc + tok);
    const size_t src_idx = static_cast<size_t>(tok) * n_pad + j0;
    const size_t dst_idx = static_cast<size_t>(tok) * y_ld + y_col_off + j0;

    float v0, v1 = 0.0f;
    const bool has1 = (j0 + 1u) < n_cur;
    if (raw_is_bf16) {
        const uint16_t* src16 = static_cast<const uint16_t*>(d_raw);
        if (has1) {
            const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(src16 + src_idx));
            v0 = __uint_as_float(p << 16);
            v1 = __uint_as_float(p & 0xFFFF0000u);
        } else {
            v0 = __uint_as_float(static_cast<uint32_t>(__ldg(src16 + src_idx)) << 16);
        }
    } else {
        const float* src32 = static_cast<const float*>(d_raw);
        if (has1) {
            const float2 f2 = __ldg(reinterpret_cast<const float2*>(src32 + src_idx));
            v0 = f2.x; v1 = f2.y;
        } else {
            v0 = __ldg(src32 + src_idx);
        }
    }

    const float sr0 = __ldg(s_row_off + j0);
    const float out0 = v0 * (sr0 * xs);
    const float out1 = has1 ? (v1 * (__ldg(s_row_off + j0 + 1u) * xs)) : 0.0f;

    if (y_is_f32) {
        float* dst32 = static_cast<float*>(d_y_off);
        dst32[dst_idx] = out0;
        if (has1) dst32[dst_idx + 1u] = out1;
    } else {
        uint16_t* dst16 = static_cast<uint16_t*>(d_y_off);
        if (has1 && ((reinterpret_cast<uintptr_t>(dst16 + dst_idx) & 3u) == 0u)) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(out0, out1);
            uint32_t packed;
            memcpy(&packed, &b2, 4);
            *reinterpret_cast<uint32_t*>(dst16 + dst_idx) = packed;
        } else {
            __nv_bfloat16 b0 = __float2bfloat16_rn(out0);
            uint16_t u0; memcpy(&u0, &b0, 2);
            dst16[dst_idx] = u0;
            if (has1) {
                __nv_bfloat16 b1 = __float2bfloat16_rn(out1);
                uint16_t u1; memcpy(&u1, &b1, 2);
                dst16[dst_idx + 1u] = u1;
            }
        }
    }
}

// Chunked MoE Dequant-to-BF16 Dispatcher (24 valid utq.v1 (cb, rate) pairs, single-launch K>=2 per_expert_bpw)
template <uint32_t CB_ID>
static bool dispatch_dequant_moe_bf16_cb(
    cudaStream_t st, uint32_t rate_x2, const CudaProj& pr,
    const uint32_t* d_chunk_eids, uint32_t n_chunk,
    uint16_t* d_w_bf16, const uint16_t* d_lbf16
) {
    const dim3 grid(pr.K >> 7, pr.N >> 5, n_chunk);
    const uint8_t*  erc = pr.d_e_rate_cb;
    const uint64_t* ewo = pr.d_e_word_off;
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: utq_dequant_moe_bf16_kernel<CB_ID, 2><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 3: utq_dequant_moe_bf16_kernel<CB_ID, 3><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 4: utq_dequant_moe_bf16_kernel<CB_ID, 4><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 5: utq_dequant_moe_bf16_kernel<CB_ID, 5><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 6: utq_dequant_moe_bf16_kernel<CB_ID, 6><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 7: utq_dequant_moe_bf16_kernel<CB_ID, 7><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: utq_dequant_moe_bf16_kernel<CB_ID,  8><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case  9: utq_dequant_moe_bf16_kernel<CB_ID,  9><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 10: utq_dequant_moe_bf16_kernel<CB_ID, 10><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 11: utq_dequant_moe_bf16_kernel<CB_ID, 11><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 12: utq_dequant_moe_bf16_kernel<CB_ID, 12><<<grid, 128, 0, st>>>(pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 13: utq_dequant_moe_bf16_kernel<CB_ID, 13><<<grid, 128, 0, st>>>(
                pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 14: utq_dequant_moe_bf16_kernel<CB_ID, 14><<<grid, 128, 0, st>>>(
                pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 15: utq_dequant_moe_bf16_kernel<CB_ID, 15><<<grid, 128, 0, st>>>(
                pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            case 16: utq_dequant_moe_bf16_kernel<CB_ID, 16><<<grid, 128, 0, st>>>(
                pr.d_words, d_lbf16, d_chunk_eids, d_w_bf16, pr.N, pr.K, erc, ewo); return true;
            default: return false;
        }
    }
}

static bool dispatch_dequant_moe_bf16_pair(
    cudaStream_t st, uint32_t cb_id, uint32_t rate_x2, const CudaProj& pr,
    const uint32_t* d_chunk_eids, uint32_t n_chunk,
    uint16_t* d_w_bf16, const uint16_t* const d_lbf16[3]
) {
    switch (cb_id) {
        case 0: return dispatch_dequant_moe_bf16_cb<0>(st, rate_x2, pr, d_chunk_eids, n_chunk, d_w_bf16, d_lbf16[0]);
        case 1: return dispatch_dequant_moe_bf16_cb<1>(st, rate_x2, pr, d_chunk_eids, n_chunk, d_w_bf16, d_lbf16[1]);
        case 2: return dispatch_dequant_moe_bf16_cb<2>(st, rate_x2, pr, d_chunk_eids, n_chunk, d_w_bf16, d_lbf16[2]);
        default: return false;
    }
}

static bool dispatch_dequant_moe_bf16(
    cudaStream_t st, const CudaProj& pr,
    const uint32_t* d_chunk_eids, uint32_t n_chunk,
    uint16_t* d_w_bf16, const uint16_t* const d_lbf16[3]
) {
    if (n_chunk == 0u) return true;
    if (!pr.d_e_rate_cb) {
        return dispatch_dequant_moe_bf16_pair(st, pr.cb_id, pr.rate_x2, pr, d_chunk_eids, n_chunk, d_w_bf16, d_lbf16);
    }
    if (has_multi_pairs(pr.pair_mask)) {
        const dim3 grid(pr.K >> 7, pr.N >> 5, n_chunk);
        switch (utq_fused_cb_mask(pr.pair_mask)) {
            case 1u:
                utq_dequant_moe_bf16_kernel<1, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, d_lbf16[0], d_chunk_eids, d_w_bf16, pr.N, pr.K,
                    pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
            case 2u:
                utq_dequant_moe_bf16_kernel<2, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, d_lbf16[0], d_chunk_eids, d_w_bf16, pr.N, pr.K,
                    pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
            case 4u:
                utq_dequant_moe_bf16_kernel<4, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, d_lbf16[0], d_chunk_eids, d_w_bf16, pr.N, pr.K,
                    pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
            case 5u:
                utq_dequant_moe_bf16_kernel<5, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, d_lbf16[0], d_chunk_eids, d_w_bf16, pr.N, pr.K,
                    pr.d_e_rate_cb, pr.d_e_word_off, nullptr, d_lbf16[2]);
                return true;
            default:
                utq_dequant_moe_bf16_kernel<7, 0><<<grid, 128, 0, st>>>(
                    pr.d_words, d_lbf16[0], d_chunk_eids, d_w_bf16, pr.N, pr.K,
                    pr.d_e_rate_cb, pr.d_e_word_off, d_lbf16[1], d_lbf16[2]);
                return true;
        }
    }
    if (pr.pair_mask == 0u) return false;
    uint32_t cb = 0u, r = 0u;
    utq_pair_from_bit(utq_ctz32(pr.pair_mask), cb, r);
    return dispatch_dequant_moe_bf16_pair(st, cb, r, pr, d_chunk_eids, n_chunk, d_w_bf16, d_lbf16);
}

// Roofline Fused Dense Decode Dispatcher:
//   - B in {1, 2}:  8-warp RPT=2 (64 rows/CTA) activation-reusing scalar decode
//   - B in {3..32}: Transposed Split-K BF16 Tensor Core decode (B_MMA in {8, 16, 32})
template <uint32_t CB_ID, uint32_t R, int B_TOK, bool FUSE_PREP = false>
static void launch_dense_decode_bf16_impl(
    cudaStream_t st, const UtqFusedDenseDesc& desc,
    const __nv_bfloat16* d_xrot, float* d_part, uint16_t* d_y_bf16,
    const int8_t* d_li8, int b_actual, int split_k,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr, uint32_t orig_k = 0u
) {
    if constexpr (CB_ID == 2u && R == 10u && B_TOK == 1 && FUSE_PREP) {
        if (b_actual == 1 && split_k == 1 && desc.K == 512u && orig_k == desc.K) {
            utq_dense_fixed_kernel<512><<<desc.total_n_rt, 256, 0, st>>>(
                desc, d_xraw, d_su, nullptr, d_li8, d_y_bf16);
            return;
        }
        if (b_actual == 1 && split_k > 1 && desc.K == 1024u * uint32_t(split_k) && orig_k == desc.K) {
            utq_dense_fixed_kernel<1024><<<dim3(desc.total_n_rt, 1, split_k), 256, 0, st>>>(
                desc, d_xraw, d_su, d_part, d_li8, nullptr);
            const uint32_t n = desc.total_n_rt * 32u;
            utq_dense_splitk_reduce_bf16_kernel<<<(n + 127u) / 128u, 128, 0, st>>>(
                desc, d_part, d_y_bf16, 1, split_k, LUT_UNIT_SCALE);
            return;
        }
    }
    const uint32_t n_cta_x = (desc.total_n_rt + 1u) >> 1;
    const size_t prep_bytes = FUSE_PREP ? size_t(desc.K) * sizeof(__nv_bfloat16) : 0u;
    if (split_k <= 1) {
        utq_dense_decode_bf16_kernel<CB_ID, R, B_TOK, FUSE_PREP><<<dim3(n_cta_x, 1u, 1u), 256, prep_bytes, st>>>(
            desc, d_xrot, d_part, d_y_bf16, d_li8, b_actual, 1, d_xraw, d_su, orig_k);
    } else {
        const dim3 grid_sk(n_cta_x, 1u, static_cast<uint32_t>(split_k));
        utq_dense_decode_bf16_kernel<CB_ID, R, B_TOK, FUSE_PREP><<<grid_sk, 256, prep_bytes, st>>>(
            desc, d_xrot, d_part, d_y_bf16, d_li8, b_actual, split_k, d_xraw, d_su, orig_k);
        const uint32_t total_N = desc.total_n_rt * 32u;
        const dim3 grid_red((total_N + 255u) / 256u, static_cast<uint32_t>(b_actual), 1u);
        utq_dense_splitk_reduce_bf16_kernel<<<grid_red, 256, 0, st>>>(
            desc, d_part, d_y_bf16, b_actual, split_k, LUT_UNIT_SCALE);
    }
}

template <uint32_t CB_ID, uint32_t R, int B_MMA, bool FUSE_PREP = false>
static void launch_dense_tc_decode_bf16_impl(
    cudaStream_t st, const UtqFusedDenseDesc& desc,
    const __nv_bfloat16* d_xrot, float* d_part, uint16_t* d_y_bf16,
    const uint16_t* d_lbf16, int b_actual, int split_k,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr, uint32_t orig_k = 0u
) {
    if (split_k <= 1) {
        utq_dense_tc_decode_bf16_kernel<CB_ID, R, B_MMA, FUSE_PREP><<<dim3(desc.total_n_rt, 1u, 1u), 128, 0, st>>>(
            desc, d_xrot, d_part, d_y_bf16, d_lbf16, b_actual, 1, d_xraw, d_su, orig_k);
    } else {
        const dim3 grid_sk(desc.total_n_rt, 1u, static_cast<uint32_t>(split_k));
        utq_dense_tc_decode_bf16_kernel<CB_ID, R, B_MMA, FUSE_PREP><<<grid_sk, 128, 0, st>>>(
            desc, d_xrot, d_part, d_y_bf16, d_lbf16, b_actual, split_k, d_xraw, d_su, orig_k);
        const uint32_t total_N = desc.total_n_rt * 32u;
        const dim3 grid_red((total_N + 255u) / 256u, static_cast<uint32_t>(b_actual), 1u);
        utq_dense_splitk_reduce_bf16_kernel<<<grid_red, 256, 0, st>>>(
            desc, d_part, d_y_bf16, b_actual, split_k, 1.0f);
    }
}

template <uint32_t CB_ID, uint32_t R>
static void launch_dense_decode_bf16_b(
    cudaStream_t st, const UtqFusedDenseDesc& desc,
    const __nv_bfloat16* d_xrot, float* d_part, uint16_t* d_y_bf16,
    const int8_t* d_li8, const uint16_t* d_lbf16, int b_actual, int split_k,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr, uint32_t orig_k = 0u,
    bool exact_solo_order = false
) {
    if (b_actual == 1) {
        if (d_xraw != nullptr) {
            launch_dense_decode_bf16_impl<CB_ID, R, 1, true>(
                st, desc, d_xrot, d_part, d_y_bf16, d_li8, b_actual, split_k, d_xraw, d_su, orig_k);
        } else {
            launch_dense_decode_bf16_impl<CB_ID, R, 1, false>(
                st, desc, d_xrot, d_part, d_y_bf16, d_li8, b_actual, split_k);
        }
    } else if (b_actual == 2) {
        launch_dense_decode_bf16_impl<CB_ID, R, 2, false>(
            st, desc, d_xrot, d_part, d_y_bf16, d_li8, b_actual, split_k);
    } else if (exact_solo_order && b_actual <= 4) {
        launch_dense_decode_bf16_impl<CB_ID, R, 4, false>(
            st, desc, d_xrot, d_part, d_y_bf16, d_li8, b_actual, split_k);
    } else if (exact_solo_order && b_actual <= 8) {
        launch_dense_decode_bf16_impl<CB_ID, R, 8, false>(
            st, desc, d_xrot, d_part, d_y_bf16, d_li8, b_actual, split_k);
    } else if (b_actual <= 8) {
        if (d_xraw != nullptr) {
            launch_dense_tc_decode_bf16_impl<CB_ID, R, 8, true>(
                st, desc, d_xrot, d_part, d_y_bf16, d_lbf16, b_actual, split_k, d_xraw, d_su, orig_k);
        } else {
            launch_dense_tc_decode_bf16_impl<CB_ID, R, 8, false>(
                st, desc, d_xrot, d_part, d_y_bf16, d_lbf16, b_actual, split_k);
        }
    } else if (b_actual <= 16) {
        launch_dense_tc_decode_bf16_impl<CB_ID, R, 16, false>(
            st, desc, d_xrot, d_part, d_y_bf16, d_lbf16, b_actual, split_k);
    } else {
        launch_dense_tc_decode_bf16_impl<CB_ID, R, 32, false>(
            st, desc, d_xrot, d_part, d_y_bf16, d_lbf16, b_actual, split_k);
    }
}

template <uint32_t CB_ID>
static bool dispatch_dense_decode_bf16_cb(
    cudaStream_t st, uint32_t rate_x2, const UtqFusedDenseDesc& desc,
    const __nv_bfloat16* d_xrot, float* d_part, uint16_t* d_y_bf16,
    const int8_t* d_li8, const uint16_t* d_lbf16, int b_actual, int split_k,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr, uint32_t orig_k = 0u,
    bool exact_solo_order = false
) {
    auto run = [&](auto rate_tag) {
        constexpr uint32_t R = decltype(rate_tag)::value;
        launch_dense_decode_bf16_b<CB_ID, R>(
            st, desc, d_xrot, d_part, d_y_bf16, d_li8, d_lbf16,
            b_actual, split_k, d_xraw, d_su, orig_k, exact_solo_order);
        return true;
    };
    if constexpr (CB_ID == 0u) {
        switch (rate_x2) {
            case 2: return run(std::integral_constant<uint32_t, 2>{});
            case 3: return run(std::integral_constant<uint32_t, 3>{});
            case 4: return run(std::integral_constant<uint32_t, 4>{});
            case 5: return run(std::integral_constant<uint32_t, 5>{});
            case 6: return run(std::integral_constant<uint32_t, 6>{});
            case 7: return run(std::integral_constant<uint32_t, 7>{});
            default: return false;
        }
    } else {
        switch (rate_x2) {
            case  8: return run(std::integral_constant<uint32_t,  8>{});
            case  9: return run(std::integral_constant<uint32_t,  9>{});
            case 10: return run(std::integral_constant<uint32_t, 10>{});
            case 11: return run(std::integral_constant<uint32_t, 11>{});
            case 12: return run(std::integral_constant<uint32_t, 12>{});
            case 13: return run(std::integral_constant<uint32_t, 13>{});
            case 14: return run(std::integral_constant<uint32_t, 14>{});
            case 15: return run(std::integral_constant<uint32_t, 15>{});
            case 16: return run(std::integral_constant<uint32_t, 16>{});
            default: return false;
        }
    }
}

static bool dispatch_dense_decode_bf16(
    cudaStream_t st, uint32_t cb_id, uint32_t rate_x2, const UtqFusedDenseDesc& desc,
    const __nv_bfloat16* d_xrot, float* d_part, uint16_t* d_y_bf16,
    const int8_t* const d_li8[3], const uint16_t* const d_lbf16[3], int b_actual, int split_k,
    const uint16_t* d_xraw = nullptr, const uint32_t* d_su = nullptr, uint32_t orig_k = 0u,
    bool exact_solo_order = false
) {
    switch (cb_id) {
        case 0:
            return dispatch_dense_decode_bf16_cb<0>(
                st, rate_x2, desc, d_xrot, d_part, d_y_bf16, d_li8[0], d_lbf16[0],
                b_actual, split_k, d_xraw, d_su, orig_k, exact_solo_order);
        case 1:
            return dispatch_dense_decode_bf16_cb<1>(
                st, rate_x2, desc, d_xrot, d_part, d_y_bf16, d_li8[1], d_lbf16[1],
                b_actual, split_k, d_xraw, d_su, orig_k, exact_solo_order);
        case 2:
            return dispatch_dense_decode_bf16_cb<2>(
                st, rate_x2, desc, d_xrot, d_part, d_y_bf16, d_li8[2], d_lbf16[2],
                b_actual, split_k, d_xraw, d_su, orig_k, exact_solo_order);
        default:
            return false;
    }
}

template <uint32_t CB_ID, uint32_t R>
static void launch_embed_lookup_bf16_impl(
    cudaStream_t st, const CudaProj& pr,
    const void* d_ids, uint32_t id_is_i64, uint32_t n_tokens,
    uint32_t orig_v, uint32_t orig_k,
    uint16_t* d_out_bf16, const int8_t* d_li8
) {
    const uint32_t n_b128      = pr.K >> 7;
    const uint32_t total_warps = n_tokens * n_b128;
    const uint32_t n_blocks    = (total_warps + 3u) >> 2;
    utq_embed_lookup_bf16_kernel<CB_ID, R><<<n_blocks, 128, 0, st>>>(
        pr.d_words, pr.d_srow, pr.d_su, d_li8,
        d_ids, d_out_bf16, orig_v, pr.K, orig_k, n_tokens, id_is_i64);
}

template <uint32_t CB_ID>
static bool dispatch_embed_lookup_bf16_cb(
    cudaStream_t st, const CudaProj& pr,
    const void* d_ids, uint32_t id_is_i64, uint32_t n_tokens,
    uint32_t orig_v, uint32_t orig_k,
    uint16_t* d_out_bf16, const int8_t* d_li8
) {
    if constexpr (CB_ID == 0u) {
        switch (pr.rate_x2) {
            case 2: launch_embed_lookup_bf16_impl<CB_ID, 2>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 3: launch_embed_lookup_bf16_impl<CB_ID, 3>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 4: launch_embed_lookup_bf16_impl<CB_ID, 4>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 5: launch_embed_lookup_bf16_impl<CB_ID, 5>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 6: launch_embed_lookup_bf16_impl<CB_ID, 6>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 7: launch_embed_lookup_bf16_impl<CB_ID, 7>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            default: return false;
        }
    } else {
        switch (pr.rate_x2) {
            case  8: launch_embed_lookup_bf16_impl<CB_ID,  8>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case  9: launch_embed_lookup_bf16_impl<CB_ID,  9>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 10: launch_embed_lookup_bf16_impl<CB_ID, 10>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 11: launch_embed_lookup_bf16_impl<CB_ID, 11>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 12: launch_embed_lookup_bf16_impl<CB_ID, 12>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 13: launch_embed_lookup_bf16_impl<CB_ID, 13>(
                st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 14: launch_embed_lookup_bf16_impl<CB_ID, 14>(
                st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 15: launch_embed_lookup_bf16_impl<CB_ID, 15>(
                st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            case 16: launch_embed_lookup_bf16_impl<CB_ID, 16>(
                st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8); return true;
            default: return false;
        }
    }
}

static bool dispatch_embed_lookup_bf16(
    cudaStream_t st, const CudaProj& pr,
    const void* d_ids, uint32_t id_is_i64, uint32_t n_tokens,
    uint32_t orig_v, uint32_t orig_k,
    uint16_t* d_out_bf16, const int8_t* const d_li8[3]
) {
    switch (pr.cb_id) {
        case 0: return dispatch_embed_lookup_bf16_cb<0>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8[0]);
        case 1: return dispatch_embed_lookup_bf16_cb<1>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8[1]);
        case 2: return dispatch_embed_lookup_bf16_cb<2>(st, pr, d_ids, id_is_i64, n_tokens, orig_v, orig_k, d_out_bf16, d_li8[2]);
        default: return false;
    }
}

struct MappedShard {
    int fd = -1;
    void* map = MAP_FAILED;
    size_t fsize = 0;
    uint64_t data_start = 0;
    size_t payload_len = 0;
    JVal root;
    const JVal* meta = nullptr;
    JVal cb_map;
    bool has_cb_map = false;
    JVal rate_map;
    bool has_rate_map = false;
    JVal orig_shape_map;
    bool has_orig_shape_map = false;
    JVal su_alias_map;
    bool has_su_alias_map = false;
    bool has_per_expert_feature = false;
    uint32_t meta_rate = 0;
    uint32_t meta_cb = 0xFFFFFFFFu;

    ~MappedShard() {
        if (map != MAP_FAILED) {
            madvise(map, fsize, MADV_DONTNEED);
            munmap(map, fsize);
        }
        if (fd >= 0) {
#if defined(POSIX_FADV_DONTNEED)
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            close(fd);
        }
    }

    bool open_and_validate(const char* path, char* err_buf, size_t err_cap) {
        fd = open(path, O_RDONLY);
        if (fd < 0) { set_err(err_buf, err_cap, "Failed opening shard"); return false; }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 16) { set_err(err_buf, err_cap, "Bad shard stat"); return false; }
        fsize = size_t(st.st_size);
        map = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) { set_err(err_buf, err_cap, "mmap failed"); return false; }

        uint64_t hlen = 0;
        memcpy(&hlen, map, 8);
        if (hlen == 0 || hlen > (128ull << 20) || 8ull + hlen > fsize) {
            set_err(err_buf, err_cap, "Invalid safetensors header length");
            return false;
        }
        data_start = 8ull + hlen;
        payload_len = fsize - size_t(data_start);
        if (!parse_json(static_cast<const char*>(map) + 8, size_t(hlen), root) || root.type != JVal::J_OBJ) {
            set_err(err_buf, err_cap, "Bad safetensors JSON");
            return false;
        }
        meta = root.get("__metadata__");
        if (!meta || meta->type != JVal::J_OBJ) {
            set_err(err_buf, err_cap, "Missing __metadata__ block in utq.v1 shard");
            return false;
        }
        if (const JVal* mv = meta->get("min_reader_version")) {
            uint32_t mver = 0;
            if (!parse_u32_jval(mv, &mver) || mver < 1u || mver > MAX_READER_VERSION) {
                set_err(err_buf, err_cap, "Unsupported min_reader_version in UTQ shard");
                return false;
            }
        }
        bool declares_high = false, uses_high = false;
        if (const JVal* rf = meta->get("required_features_json")) {
            if (rf->type != JVal::J_STR) {
                set_err(err_buf, err_cap, "Invalid required_features_json type in utq.v1 shard");
                return false;
            }
            JVal rf_arr;
            if (!parse_json(rf->str.data(), rf->str.size(), rf_arr) || rf_arr.type != JVal::J_ARR) {
                set_err(err_buf, err_cap, "Malformed required_features_json in utq.v1 shard");
                return false;
            }
            for (const auto& item : rf_arr.arr) {
                if (item.type != JVal::J_STR) {
                    set_err(err_buf, err_cap, "Unsupported mandatory feature in required_features_json");
                    return false;
                }
                if (item.str == "per_expert_bpw") {
                    has_per_expert_feature = true;
                } else if (item.str == "rate_high") {
                    declares_high = true;
                } else if (item.str != "lsb_ring" &&
                           item.str != "packed_1bit_u32_signs" &&
                           item.str != "embedding" &&
                           item.str != "tied_weights" &&
                           item.str != "rate_1p0") {
                    set_err(err_buf, err_cap, "Unsupported mandatory feature in required_features_json");
                    return false;
                }
            }
        }
        if (const JVal* ro = meta->get("rot_out")) {
            const bool ok_ro = (ro->type == JVal::J_BOOL && !ro->b) ||
                               (ro->type == JVal::J_STR && (ascii_lower(ro->str) == "false" || ro->str == "0"));
            if (!ok_ro) {
                set_err(err_buf, err_cap, "Unsupported rot_out in utq.v1 shard (expected false)");
                return false;
            }
        }
        if (const JVal* tb = meta->get("tail_bite")) {
            const bool ok_tb = (tb->type == JVal::J_BOOL && tb->b) ||
                               (tb->type == JVal::J_STR && (ascii_lower(tb->str) == "true" || tb->str == "1"));
            if (!ok_tb) {
                set_err(err_buf, err_cap, "Unsupported tail_bite in utq.v1 shard (expected true)");
                return false;
            }
        }
        if (const JVal* sd = meta->get("signs_dtype")) {
            if (sd->type != JVal::J_STR || sd->str != "packed_1bit_u32") {
                set_err(err_buf, err_cap, "Unsupported signs_dtype in utq.v1 shard (expected packed_1bit_u32)");
                return false;
            }
        }
        if (const JVal* ts = meta->get("tile_shape")) {
            if (ts->type != JVal::J_STR || ts->str != "32x8") {
                set_err(err_buf, err_cap, "Unsupported tile_shape in utq.v1 shard (expected 32x8)");
                return false;
            }
        }
        if (const JVal* hb = meta->get("hadamard_block")) {
            uint32_t hval = 0;
            if (!parse_u32_jval(hb, &hval) || hval != HADAMARD_BLOCK) {
                set_err(err_buf, err_cap, "Unsupported hadamard_block in utq.v1 shard (expected 128)");
                return false;
            }
        }
        if (const JVal* sf = meta->get("scale_factor")) {
            double fv = 0.0;
            bool ok_sf = false;
            if (sf->type == JVal::J_NUM) {
                fv = sf->num;
                ok_sf = std::isfinite(fv) && fv == 128.0;
            } else if (sf->type == JVal::J_STR && !sf->str.empty()) {
                char* eptr = nullptr;
                fv = strtod(sf->str.c_str(), &eptr);
                ok_sf = (eptr && *eptr == '\0' && std::isfinite(fv) && fv == 128.0);
            }
            if (!ok_sf) {
                set_err(err_buf, err_cap, "Unsupported scale_factor in UTQ shard (expected 128.0)");
                return false;
            }
        }
        uint32_t mval = 0;
        if (!parse_u32_jval(meta->get("mul_const"), &mval) || mval != MUL_CONST) {
            set_err(err_buf, err_cap, "Missing or invalid mul_const (expected 0x6B859E4D)");
            return false;
        }
        const JVal* bo = meta->get("bit_order");
        if (!bo || bo->type != JVal::J_STR || bo->str != "lsb_ring") {
            set_err(err_buf, err_cap, "Missing or invalid bit_order (expected lsb_ring)");
            return false;
        }
        if (const JVal* mr = meta->get("bpw_x2")) {
            if (!parse_u32_jval(mr, &meta_rate) || meta_rate < 2u || meta_rate > 16u) {
                set_err(err_buf, err_cap, "Invalid bpw_x2 in shard metadata (expected 2..16)");
                return false;
            }
        }
        if (const JVal* mc = meta->get("codebook_id")) {
            if (!parse_u32_jval(mc, &meta_cb) || meta_cb > 2u) {
                set_err(err_buf, err_cap, "Invalid codebook_id in shard metadata (expected 0..2)");
                return false;
            }
        }

        if (const JVal* cm = meta->get("codebook_map_json")) {
            if (cm->type != JVal::J_STR || cm->str.empty() ||
                !parse_json(cm->str.data(), cm->str.size(), cb_map) || cb_map.type != JVal::J_OBJ) {
                set_err(err_buf, err_cap, "Invalid codebook_map_json in shard metadata");
                return false;
            }
            for (const auto& kv : cb_map.obj) {
                uint32_t cv = 0xFFFFFFFFu;
                if (!parse_u32_jval(&kv.second, &cv) || cv > 2u) {
                    set_err(err_buf, err_cap, "Invalid entry in codebook_map_json");
                    return false;
                }
                if (meta_cb != 0xFFFFFFFFu && cv != meta_cb) {
                    set_err(err_buf, err_cap, "Shard codebook_id conflicts with codebook_map_json");
                    return false;
                }
            }
            has_cb_map = true;
        }
        const bool need_top_cb = !has_cb_map && meta_cb == 0xFFFFFFFFu && !has_per_expert_feature;
        if (const JVal* rm = meta->get("bpw_x2_map_json")) {
            if (rm->type != JVal::J_STR || rm->str.empty() ||
                !parse_json(rm->str.data(), rm->str.size(), rate_map) || rate_map.type != JVal::J_OBJ) {
                set_err(err_buf, err_cap, "Invalid bpw_x2_map_json in shard metadata");
                return false;
            }
            for (const auto& kv : rate_map.obj) {
                uint32_t rv = 0u;
                if (!parse_u32_jval(&kv.second, &rv) || rv < 2u || rv > 16u) {
                    set_err(err_buf, err_cap, "Invalid entry in bpw_x2_map_json");
                    return false;
                }
                if (meta_rate != 0u && rv != meta_rate) {
                    set_err(err_buf, err_cap, "Shard bpw_x2 conflicts with bpw_x2_map_json");
                    return false;
                }
            }
            has_rate_map = true;
        }
        if (const JVal* om = meta->get("orig_shapes_json")) {
            if (om->type != JVal::J_STR || om->str.empty() ||
                !parse_json(om->str.data(), om->str.size(), orig_shape_map) || orig_shape_map.type != JVal::J_OBJ) {
                set_err(err_buf, err_cap, "Invalid orig_shapes_json in shard metadata");
                return false;
            }
            has_orig_shape_map = true;
        }
        if (const JVal* sm = meta->get("signs_alias_json")) {
            if (sm->type != JVal::J_STR || sm->str.empty() ||
                !parse_json(sm->str.data(), sm->str.size(), su_alias_map) || su_alias_map.type != JVal::J_OBJ) {
                set_err(err_buf, err_cap, "Invalid signs_alias_json in shard metadata");
                return false;
            }
            has_su_alias_map = true;
        }
        // Global zero-gap non-overlapping payload span & per-expert companion hygiene check
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        std::set<std::string> flat_pfxs, rect_pfxs, rate_pfxs, cb_pfxs;
        spans.reserve(root.obj.size());
        auto ends_with = [](const std::string& s, const char* suf) -> bool {
            const size_t n = strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            if (kv.second.type != JVal::J_OBJ) {
                set_err(err_buf, err_cap, "Invalid tensor header entry in UTQ shard");
                return false;
            }
            const JVal* of = kv.second.get("data_offsets");
            if (!of || of->type != JVal::J_ARR || of->arr.size() != 2 ||
                !of->arr[0].is_int || !of->arr[1].is_int ||
                of->arr[0].i64 < 0 || of->arr[1].i64 < of->arr[0].i64 ||
                static_cast<uint64_t>(of->arr[1].i64) > payload_len) {
                set_err(err_buf, err_cap, "Invalid tensor data_offsets in UTQ shard");
                return false;
            }
            spans.emplace_back(static_cast<uint64_t>(of->arr[0].i64), static_cast<uint64_t>(of->arr[1].i64));
            static constexpr char kSufTrellisFlat[] = ".trellis_flat";
            static constexpr char kSufTrellis[]     = ".trellis";
            static constexpr char kSufExpertBpw[]   = ".expert_bpw_x2";
            static constexpr char kSufExpertCb[]    = ".expert_codebook_id";
            if (ends_with(kv.first, kSufTrellis)) {
                const JVal* shape = kv.second.get("shape");
                uint32_t nw = 0;
                if (!shape || shape->type != JVal::J_ARR || shape->arr.empty() ||
                    !parse_u32_jval(&shape->arr.back(), &nw) || nw < 8u || nw > 64u || nw % 4u) {
                    set_err(err_buf, err_cap, "Invalid trellis width");
                    return false;
                }
                uses_high |= nw >= 52u;
            } else if (ends_with(kv.first, kSufExpertBpw)) {
                const auto* rates = static_cast<const uint8_t*>(map) + data_start;
                for (int64_t i = of->arr[0].i64; i < of->arr[1].i64; ++i) {
                    if (rates[i] < 2u || rates[i] > 16u) {
                        set_err(err_buf, err_cap, "Invalid per-expert precision");
                        return false;
                    }
                    uses_high |= rates[i] >= 13u;
                }
            }
            if (ends_with(kv.first, kSufTrellisFlat))
                flat_pfxs.insert(kv.first.substr(0, kv.first.size() - (sizeof(kSufTrellisFlat) - 1u)));
            else if (ends_with(kv.first, kSufTrellis))
                rect_pfxs.insert(kv.first.substr(0, kv.first.size() - (sizeof(kSufTrellis) - 1u)));
            else if (ends_with(kv.first, kSufExpertBpw))
                rate_pfxs.insert(kv.first.substr(0, kv.first.size() - (sizeof(kSufExpertBpw) - 1u)));
            else if (ends_with(kv.first, kSufExpertCb))
                cb_pfxs.insert(kv.first.substr(0, kv.first.size() - (sizeof(kSufExpertCb) - 1u)));
        }
        if (uses_high != declares_high) {
            set_err(err_buf, err_cap, "rate_high declaration disagrees with tensor precisions");
            return false;
        }
        std::sort(spans.begin(), spans.end());
        uint64_t cur_off = 0ull;
        for (const auto& sp : spans) {
            if (sp.first != cur_off) {
                set_err(err_buf, err_cap, "Non-contiguous or overlapping tensor spans in UTQ shard");
                return false;
            }
            cur_off = sp.second;
        }
        if (cur_off != payload_len) {
            set_err(err_buf, err_cap, "Trailing unindexed payload bytes in UTQ shard");
            return false;
        }
        for (const auto& p : rate_pfxs) {
            if (!flat_pfxs.count(p)) {
                set_err(err_buf, err_cap, "Orphan expert_bpw_x2 without matching trellis_flat");
                return false;
            }
        }
        for (const auto& p : cb_pfxs) {
            if (!flat_pfxs.count(p)) {
                set_err(err_buf, err_cap, "Orphan expert_codebook_id without matching trellis_flat");
                return false;
            }
        }
        if (!flat_pfxs.empty()) {
            if (!has_per_expert_feature) {
                set_err(err_buf, err_cap, "trellis_flat requires \"per_expert_bpw\" feature in required_features_json");
                return false;
            }
            for (const auto& p : flat_pfxs) {
                if (rect_pfxs.count(p)) {
                    set_err(err_buf, err_cap, "Ambiguous shard has both .trellis and .trellis_flat");
                    return false;
                }
            }
            for (const auto& kv : root.obj) {
                if (kv.first == "__metadata__") continue;
                const JVal* dt = kv.second.get("dtype");
                const JVal* of = kv.second.get("data_offsets");
                if (dt && dt->type == JVal::J_STR && (dt->str == "U32" || dt->str == "F32" || dt->str == "I32")) {
                    if ((static_cast<uint64_t>(of->arr[0].i64) & 3ull) != 0ull) {
                        set_err(err_buf, err_cap, "Misaligned multibyte tensor in per-expert shard (place U8 tables last)");
                        return false;
                    }
                }
            }
        } else if (need_top_cb) {
            set_err(err_buf, err_cap, "Missing required codebook_id or codebook_map_json in shard metadata");
            return false;
        }
        return true;
    }

    bool get_tensor_slice(const std::string& key, const char* req_dtype,
                          std::vector<uint32_t>& out_shape, uint64_t& out_off, uint64_t& out_len) const {
        const JVal* ti = root.get(key);
        if (!ti || ti->type != JVal::J_OBJ) return false;
        const JVal* dt = ti->get("dtype");
        if (!dt || dt->type != JVal::J_STR || dt->str != req_dtype) return false;
        const JVal* sh = ti->get("shape");
        const JVal* of = ti->get("data_offsets");
        if (!sh || sh->type != JVal::J_ARR || !of || of->type != JVal::J_ARR || of->arr.size() != 2) return false;
        out_shape.clear();
        for (const auto& d : sh->arr) {
            if (d.type != JVal::J_NUM || !d.is_int || d.i64 < 0 || d.i64 > int64_t(INT32_MAX)) return false;
            out_shape.push_back(static_cast<uint32_t>(d.i64));
        }
        if (of->arr[0].type != JVal::J_NUM || !of->arr[0].is_int || of->arr[1].type != JVal::J_NUM || !of->arr[1].is_int) return false;
        int64_t a = of->arr[0].i64, b = of->arr[1].i64;
        if (a < 0 || b < a || static_cast<uint64_t>(b) > payload_len) return false;
        out_off = static_cast<uint64_t>(a);
        out_len = static_cast<uint64_t>(b - a);
        return true;
    }
};

} // namespace

// ============================================================================
// Context Definition & Isolated Decode / Prefill / Host-IO Scratch Management
//   - `dec`: allocated ONCE at model load time and NEVER freed/reallocated by
//            prefill or large-M decode, keeping captured CUDA Graph pointers valid.
//   - `pre`: fixed-chunk prefill workspace (PRE_CHUNK_SLOTS = 4096 -> 512 rows @ topk=8)
//            with 100% on-GPU tile grouping (zero host syncs, zero per-layer allocs).
//   - `host_io`: lazy staging buffers used only by host-pointer F32 entrypoints.
// ============================================================================
struct ScratchFence {
    cudaEvent_t ev_sync = nullptr;
    bool graph_captured = false;
    bool ev_recorded = false;
    bool fence_poisoned = false;

    bool init() {
        return ev_sync || cudaEventCreateWithFlags(&ev_sync, cudaEventDisableTiming) == cudaSuccess;
    }
};

struct DecScratch {
    ScratchFence fence;
    float*         d_x_slots        = nullptr;
    __nv_bfloat16* d_xrot           = nullptr;
    float*         d_part           = nullptr;
    float*         d_gate           = nullptr;
    float*         d_up             = nullptr;
    float*         d_act            = nullptr;
    __nv_bfloat16* d_drot           = nullptr;
    float*         d_sout           = nullptr;
    uint32_t*      d_dense_eid_zero = nullptr;
    size_t cap_slots = 0, cap_H = 0, cap_I = 0, cap_part_floats = 0;
};

struct PreScratch {
    ScratchFence fence;
    float*         d_x_slots      = nullptr;
    __nv_bfloat16* d_xrot         = nullptr;
    int8_t*        d_qi8          = nullptr;
    float*         d_sblk         = nullptr;
    float*         d_gate         = nullptr;
    float*         d_up           = nullptr;
    float*         d_act          = nullptr;
    __nv_bfloat16* d_drot         = nullptr;
    int8_t*        d_dqi8         = nullptr;
    float*         d_dsblk        = nullptr;
    float*         d_sout         = nullptr;
    uint32_t*      d_src_tok      = nullptr;
    uint32_t*      d_eid          = nullptr;
    uint32_t*      d_smap         = nullptr;
    UtqExpertTile* d_tiles        = nullptr;
    uint32_t*      d_counts       = nullptr;
    uint32_t*      d_offsets      = nullptr;
    uint32_t*      d_tile_offsets = nullptr;
    uint32_t*      d_write_pos    = nullptr;
    size_t cap_slots = 0, cap_H = 0, cap_I = 0, cap_E = 0, cap_tiles = 0;
};

struct DenseScratch {
    ScratchFence fence;
    __nv_bfloat16* d_xrot           = nullptr;
    float*         d_part           = nullptr;
    uint32_t*      d_dense_eid_zero = nullptr;
    UtqExpertTile* d_tiles          = nullptr;
    // Lazy INT8 TC dense prefill workspace (only allocated when execution_mode == UTQ_CUDA_DENSE_PREFILL_INT8)
    float*         d_x_slots        = nullptr;
    int8_t*        d_qi8            = nullptr;
    float*         d_sblk           = nullptr;
    float*         d_y_tmp          = nullptr;
    uint8_t*       d_xe4m3          = nullptr;
    float*         d_xsc            = nullptr;
    uint16_t*      d_w_bf16         = nullptr;
    void*          cublas_handle    = nullptr;
    void*          cublaslt_handle  = nullptr;
    struct LtAlgoKey {
        uint32_t n_pad, m_pad, k, d_type;
        bool operator==(const LtAlgoKey& o) const {
            return n_pad == o.n_pad && m_pad == o.m_pad && k == o.k && d_type == o.d_type;
        }
    };
    struct LtAlgoKeyHash {
        size_t operator()(const LtAlgoKey& x) const {
            uint64_t h = 14695981039346656037ull;
            for (uint32_t v : {x.n_pad, x.m_pad, x.k, x.d_type}) { h ^= v; h *= 1099511628211ull; }
            return static_cast<size_t>(h);
        }
    };
    struct LtAlgoEntry { uint64_t data[8]; };
    std::unordered_map<LtAlgoKey, LtAlgoEntry, LtAlgoKeyHash> lt_algo_cache;
    size_t cap_K = 0, cap_part_floats = 0, cap_i8_K = 0, cap_y_floats = 0, cap_fp8_K = 0, cap_fp8_tok = 0, cap_w_elems = 0, cap_xrot_elems = 0, cap_tiles = 0;
};

struct HostIoScratch {
    float*    d_x_in  = nullptr;
    float*    d_y_out = nullptr;
    uint32_t* d_eid   = nullptr;
    float*    d_wt    = nullptr;
    size_t cap_tok = 0, cap_slots = 0, cap_KH = 0;
};

// Dynamic cuBLASLt loader for FP8 E4M3 Tensor Core dense prefill (zero DT_NEEDED dependency).
struct UtqCublasLtApi {
    static constexpr int OP_N        = 0;  // CUBLAS_OP_N
    static constexpr int OP_T        = 1;  // CUBLAS_OP_T
    static constexpr int TYPE_F32    = 0;  // CUDA_R_32F
    static constexpr int TYPE_BF16   = 14; // CUDA_R_16BF
    static constexpr int TYPE_E4M3   = 28; // CUDA_R_8F_E4M3
    static constexpr int COMPUTE_32F = 68; // CUBLAS_COMPUTE_32F
    static constexpr int DESC_TRANSA = 3;  // CUBLASLT_MATMUL_DESC_TRANSA
    static constexpr int DESC_TRANSB = 4;  // CUBLASLT_MATMUL_DESC_TRANSB
    static constexpr int PREF_MAX_WS = 1;  // CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES

    struct Algo { uint64_t data[8]; };
    struct HeuristicResult {
        Algo   algo;
        size_t workspaceSize;
        int    state;
        float  wavesCount;
        int    reserved[4];
    };

    using CreateFn       = int (*)(void**);
    using DestroyFn      = int (*)(void*);
    using DescCreateFn   = int (*)(void**, int, int);
    using DescDestroyFn  = int (*)(void*);
    using DescSetAttrFn  = int (*)(void*, int, const void*, size_t);
    using LayCreateFn    = int (*)(void**, int, uint64_t, uint64_t, int64_t);
    using LayDestroyFn   = int (*)(void*);
    using PrefCreateFn   = int (*)(void**);
    using PrefDestroyFn  = int (*)(void*);
    using PrefSetAttrFn  = int (*)(void*, int, const void*, size_t);
    using GetHeurFn      = int (*)(void*, void*, void*, void*, void*, void*, void*, int, HeuristicResult*, int*);
    using MatmulFn       = int (*)(void*, void*, const void*, const void*, void*, const void*, void*,
                                   const void*, const void*, void*, void*, void*,
                                   const Algo*, void*, size_t, cudaStream_t);

    CreateFn      create        = nullptr;
    DestroyFn     destroy       = nullptr;
    DescCreateFn  desc_create   = nullptr;
    DescDestroyFn desc_destroy  = nullptr;
    DescSetAttrFn desc_set_attr = nullptr;
    LayCreateFn   lay_create    = nullptr;
    LayDestroyFn  lay_destroy   = nullptr;
    PrefCreateFn  pref_create   = nullptr;
    PrefDestroyFn pref_destroy  = nullptr;
    PrefSetAttrFn pref_set_attr = nullptr;
    GetHeurFn     get_heuristic = nullptr;
    MatmulFn      matmul        = nullptr;
    bool          loaded        = false;

    static const UtqCublasLtApi& get() {
        static const UtqCublasLtApi api = []() {
            UtqCublasLtApi a{};
            static const char* const kNames[] = {
                "libcublasLt.so.13",
                "libcublasLt.so.12",
                "libcublasLt.so",
                nullptr,
            };
            for (const char* name : kNames) {
                void* dl = name ? dlopen(name, RTLD_LAZY | RTLD_LOCAL) : RTLD_DEFAULT;
                if (!dl && name) continue;
                a.create        = reinterpret_cast<CreateFn>(dlsym(dl, "cublasLtCreate"));
                a.destroy       = reinterpret_cast<DestroyFn>(dlsym(dl, "cublasLtDestroy"));
                a.desc_create   = reinterpret_cast<DescCreateFn>(dlsym(dl, "cublasLtMatmulDescCreate"));
                a.desc_destroy  = reinterpret_cast<DescDestroyFn>(dlsym(dl, "cublasLtMatmulDescDestroy"));
                a.desc_set_attr = reinterpret_cast<DescSetAttrFn>(dlsym(dl, "cublasLtMatmulDescSetAttribute"));
                a.lay_create    = reinterpret_cast<LayCreateFn>(dlsym(dl, "cublasLtMatrixLayoutCreate"));
                a.lay_destroy   = reinterpret_cast<LayDestroyFn>(dlsym(dl, "cublasLtMatrixLayoutDestroy"));
                a.pref_create   = reinterpret_cast<PrefCreateFn>(dlsym(dl, "cublasLtMatmulPreferenceCreate"));
                a.pref_destroy  = reinterpret_cast<PrefDestroyFn>(dlsym(dl, "cublasLtMatmulPreferenceDestroy"));
                a.pref_set_attr = reinterpret_cast<PrefSetAttrFn>(dlsym(dl, "cublasLtMatmulPreferenceSetAttribute"));
                a.get_heuristic = reinterpret_cast<GetHeurFn>(dlsym(dl, "cublasLtMatmulAlgoGetHeuristic"));
                a.matmul        = reinterpret_cast<MatmulFn>(dlsym(dl, "cublasLtMatmul"));
                if (a.create && a.destroy && a.desc_create && a.desc_destroy && a.desc_set_attr &&
                    a.lay_create && a.lay_destroy && a.pref_create && a.pref_destroy && a.pref_set_attr &&
                    a.get_heuristic && a.matmul) {
                    a.loaded = true;
                    break;
                }
                if (name && dl) {
                    dlclose(dl);
                }
                a = UtqCublasLtApi{};
            }
            return a;
        }();
        return api;
    }
};

// Dynamic cuBLAS loader (zero DT_NEEDED dependency; supports both CUDA 12 libcublas.so.12 and CUDA 13 libcublas.so.13).
struct UtqCublasApi {
    static constexpr int OP_N        = 0;  // CUBLAS_OP_N
    static constexpr int OP_T        = 1;  // CUBLAS_OP_T
    static constexpr int TYPE_F32    = 0;  // CUDA_R_32F
    static constexpr int TYPE_BF16   = 14; // CUDA_R_16BF
    static constexpr int COMPUTE_32F = 68; // CUBLAS_COMPUTE_32F
    static constexpr int GEMM_TC     = 99; // CUBLAS_GEMM_DEFAULT_TENSOR_OP

    using CreateFn = int (*)(void**);
    using DestroyFn = int (*)(void*);
    using SetStreamFn = int (*)(void*, cudaStream_t);
    using GemmGroupedBatchedExFn = int (*)(
        void*, const int*, const int*, const int*, const int*, const int*,
        const void*, const void* const*, int, const int*,
        const void* const*, int, const int*,
        const void*, void* const*, int, const int*,
        int, const int*, int
    );
    using GemmExFn = int (*)(
        void*, int, int, int, int, int,
        const void*, const void*, int, int,
        const void*, int, int,
        const void*, void*, int, int,
        int, int
    );

    CreateFn               create                  = nullptr;
    DestroyFn              destroy                 = nullptr;
    SetStreamFn            set_stream              = nullptr;
    GemmGroupedBatchedExFn gemm_grouped_batched_ex = nullptr;
    GemmExFn               gemm_ex                 = nullptr;
    bool                   loaded                  = false;

    static const UtqCublasApi& get() {
        static const UtqCublasApi api = []() {
            UtqCublasApi a{};
            static const char* const kNames[] = {
                "libcublas.so.13",
                "libcublas.so.12",
                "libcublas.so",
                nullptr,
            };
            for (const char* name : kNames) {
                void* dl = name ? dlopen(name, RTLD_LAZY | RTLD_LOCAL) : RTLD_DEFAULT;
                if (!dl && name) continue;
                auto fn_create  = reinterpret_cast<CreateFn>(dlsym(dl, "cublasCreate_v2"));
                auto fn_destroy = reinterpret_cast<DestroyFn>(dlsym(dl, "cublasDestroy_v2"));
                auto fn_stream  = reinterpret_cast<SetStreamFn>(dlsym(dl, "cublasSetStream_v2"));
                auto fn_grouped = reinterpret_cast<GemmGroupedBatchedExFn>(dlsym(dl, "cublasGemmGroupedBatchedEx"));
                auto fn_gemmex  = reinterpret_cast<GemmExFn>(dlsym(dl, "cublasGemmEx"));
                if (fn_create && fn_destroy && fn_stream && fn_grouped) {
                    a.create                  = fn_create;
                    a.destroy                 = fn_destroy;
                    a.set_stream              = fn_stream;
                    a.gemm_grouped_batched_ex = fn_grouped;
                    a.gemm_ex                 = fn_gemmex;
                    a.loaded                  = true;
                    break;
                }
                if (name && dl) {
                    dlclose(dl);
                }
            }
            return a;
        }();
        return api;
    }
};

struct CublasMoeScratch {
    uint16_t*   d_w_bf16          = nullptr;
    uint32_t*   d_active_eids     = nullptr;
    void**      d_ptrs            = nullptr; // 3 proj slots * 3 arrays (A, B, C) * cap_E
    uint32_t*   h_counts          = nullptr; // pinned [cap_E]
    uint32_t*   h_offsets         = nullptr; // pinned [cap_E]
    uint32_t*   h_active_eids     = nullptr; // pinned [cap_E]
    void**      h_ptrs            = nullptr; // pinned [9 * cap_E]
    size_t      cap_w_bytes       = 0;
    size_t      cap_E             = 0;
    cudaEvent_t ev_meta           = nullptr;
    void*       handle            = nullptr;
    bool        disabled          = false;
    uint64_t    cublas_proj_calls = 0;
};

struct SuPoolEntry {
    uint64_t hash = 0;
    std::vector<uint8_t> bytes;
    uint32_t* d_su = nullptr;
};

struct UtqCudaCtx {
    mutable std::mutex mu;
    int device_id = 0;
    int sm_count = 1;
    int sm_arch = 80;
    size_t dense_strip_elems = 0;
    bool fp8_mma_compiled = false;
    uint32_t decode_sk_override = 0; // 0 = auto adaptive, 1..DENSE_ROOFLINE_MAX_SK (12) = fixed override
    std::string dev_name;
    uint16_t* d_lut_f16[3]  = {nullptr, nullptr, nullptr};
    uint16_t* d_lut_bf16[3] = {nullptr, nullptr, nullptr};
    int8_t*   d_lut_i8[3]   = {nullptr, nullptr, nullptr};
    uint8_t*  d_lut_e4m3[3] = {nullptr, nullptr, nullptr};

    std::map<uint32_t, LoadedCudaMoeLayer> moe_layers;
    std::vector<CudaProj> dense_projs;
    std::unordered_map<std::string, int> dense_name_to_handle;
    std::vector<SuPoolEntry> su_pool;
    uint64_t vram_bytes = 0;
    uint64_t limit_bytes = 0;
    uint64_t fingerprint = 0xCBF29CE484222325ull;

    DecScratch       dec;
    PreScratch       pre;
    DenseScratch     dense;
    DenseScratch     shared_dense; // No CUDA resources until the first shared projection loads.
    HostIoScratch    host_io;
    CublasMoeScratch cublas_moe;

    DenseScratch& dense_lane(bool shared) { return shared ? shared_dense : dense; }
};

// Returns 0 (not capturing), 1 (capturing), or -1 (cudaStreamIsCapturing failed -> fail closed).
static int stream_is_capturing(cudaStream_t st) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_status) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (cap_status == cudaStreamCaptureStatusNone) return 0;
    return cap_status == cudaStreamCaptureStatusActive ? 1 : -1;
}

static bool realloc_buf(void** ptr, size_t bytes) {
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, std::max(bytes, size_t(256))) != cudaSuccess) return false;
    if (*ptr) cudaFree(*ptr);
    *ptr = tmp;
    return true;
}

// Returns 0 on success, -1 if growth is refused to protect live CUDA Graph-captured pointers, -2 on alloc failure.
static int ensure_dec_scratch(UtqCudaCtx* ctx, size_t min_slots, size_t H, size_t I, bool capturing = false) {
    DecScratch& d = ctx->dec;
    const size_t req_slots = std::max(min_slots, size_t(DEC_STATIC_SLOTS));
    const bool grow = (!d.d_x_slots || req_slots > d.cap_slots || H > d.cap_H || I > d.cap_I);
    if (!grow) return 0;
    if (capturing || ctx->dec.fence.graph_captured) return -1;

    const size_t new_slots = std::max(req_slots, d.cap_slots);
    const size_t new_H     = std::max(H, d.cap_H);
    const size_t new_I     = std::max(I, d.cap_I);
    const size_t KH        = std::max(new_H, new_I);
    const size_t safe_I    = std::max<size_t>(new_I, 1);
    const size_t need_part = std::max(
        std::max(size_t(MOE_DECODE_MAX_SK) * 2u * new_slots * safe_I,
                 size_t(MOE_DECODE_MAX_SK) * new_slots * KH),
        size_t(DENSE_DECODE_SK) * size_t(DEC_DENSE_CHUNK_TOK) * KH
    );

    if (!realloc_buf(reinterpret_cast<void**>(&d.d_x_slots), new_slots * KH * sizeof(float))) return -2;
    if (!realloc_buf(reinterpret_cast<void**>(&d.d_xrot),    new_slots * KH * sizeof(uint16_t))) return -2;
    if (!realloc_buf(reinterpret_cast<void**>(&d.d_gate),    new_slots * safe_I * sizeof(float))) return -2;
    if (!realloc_buf(reinterpret_cast<void**>(&d.d_up),      new_slots * safe_I * sizeof(float))) return -2;
    if (!realloc_buf(reinterpret_cast<void**>(&d.d_act),     new_slots * safe_I * sizeof(float))) return -2;
    if (!realloc_buf(reinterpret_cast<void**>(&d.d_drot),    new_slots * safe_I * sizeof(uint16_t))) return -2;
    if (!realloc_buf(reinterpret_cast<void**>(&d.d_sout),    new_slots * KH * sizeof(float))) return -2;
    if (need_part > d.cap_part_floats || !d.d_part) {
        if (!realloc_buf(reinterpret_cast<void**>(&d.d_part), need_part * sizeof(float))) return -2;
        d.cap_part_floats = need_part;
    }
    if (!d.d_dense_eid_zero) {
        if (!realloc_buf(reinterpret_cast<void**>(&d.d_dense_eid_zero), size_t(DEC_DENSE_CHUNK_TOK) * sizeof(uint32_t))) return -2;
        if (cudaMemset(d.d_dense_eid_zero, 0, size_t(DEC_DENSE_CHUNK_TOK) * sizeof(uint32_t)) != cudaSuccess) return -2;
    }
    d.cap_slots = new_slots;
    d.cap_H     = new_H;
    d.cap_I     = new_I;
    return 0;
}

static uint32_t query_pre_chunk_slots_override(uint32_t topk) {
    if (const char* env = std::getenv("UTQ_CUDA_PRE_CHUNK_SLOTS")) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end && end != env && *end == '\0' && v >= 512ul && v <= 65536ul) {
            uint32_t cap = static_cast<uint32_t>(std::min(v, static_cast<unsigned long>(PRE_CHUNK_SLOTS_MAX)));
            return (topk > 0u) ? std::max(cap, topk) : cap;
        }
    }
    return 0u;
}

static uint32_t choose_pre_chunk_slots(
    const UtqCudaCtx* ctx, uint32_t want_slots, uint32_t topk,
    size_t H, size_t I, bool need_x_slots, bool need_i8
) {
    uint32_t cap_max = PRE_CHUNK_SLOTS_MAX;
    uint32_t floor_slots = PRE_CHUNK_SLOTS;
    const uint32_t env_cap = query_pre_chunk_slots_override(topk);
    if (env_cap > 0u) {
        cap_max = env_cap;
        floor_slots = std::min(floor_slots, cap_max);
    }
    uint32_t target = std::max(floor_slots, std::min(want_slots, cap_max));
    if (topk > 0u) target = std::max(target, topk);
    if (target <= ctx->pre.cap_slots) return std::min<uint32_t>(static_cast<uint32_t>(ctx->pre.cap_slots), cap_max);

    const size_t KH = std::max(H, I);
    const size_t safe_I = std::max<size_t>(I, 1);
    size_t bytes_per_slot =
        KH * sizeof(uint16_t) + 3u * safe_I * sizeof(float) + safe_I * sizeof(uint16_t) +
        KH * sizeof(float) + 3u * sizeof(uint32_t);
    if (need_x_slots) bytes_per_slot += KH * sizeof(float);
    if (need_i8) {
        bytes_per_slot += KH * sizeof(int8_t) + ((KH + 127) / 128) * sizeof(float) +
                          safe_I * sizeof(int8_t) + ((safe_I + 127) / 128) * sizeof(float);
    }

    size_t free_mem = 0, total_mem = 0;
    size_t budget = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
        budget = free_mem;
    } else {
        (void)cudaGetLastError();
    }
    if (ctx->limit_bytes > 0u) {
        const size_t rem = (ctx->limit_bytes > ctx->vram_bytes) ? size_t(ctx->limit_bytes - ctx->vram_bytes) : 0u;
        budget = (budget > 0u) ? std::min(budget, rem) : rem;
    }
    const size_t safety_margin = size_t(2) << 30; // keep >= 2 GiB VRAM headroom
    const size_t usable = (budget > safety_margin) ? (budget - safety_margin) : 0u;
    if (usable == 0u) return std::max(PRE_CHUNK_SLOTS, topk);

    // Step down until it fits comfortably inside VRAM budget.
    uint32_t chosen = target;
    while (chosen > PRE_CHUNK_SLOTS && size_t(chosen) * bytes_per_slot > usable) {
        chosen >>= 1;
    }
    if (topk > 0u && chosen > PRE_CHUNK_SLOTS) {
        chosen = std::max(PRE_CHUNK_SLOTS, (chosen / topk) * topk);
    }
    return std::max(chosen, topk);
}

static int ensure_pre_scratch(
    UtqCudaCtx* ctx, size_t min_slots, size_t H, size_t I, size_t E,
    bool need_x_slots = true, bool need_i8 = true, bool capturing = false
) {
    PreScratch& p = ctx->pre;
    const size_t req_slots = std::max(min_slots, p.cap_slots);
    const size_t new_H     = std::max(H, p.cap_H);
    const size_t new_I     = std::max(I, p.cap_I);
    const size_t new_E     = std::max(std::max(E, size_t(1)), p.cap_E);

    const bool grow_main   = (!p.d_xrot || min_slots > p.cap_slots || H > p.cap_H || I > p.cap_I);
    const bool grow_xslots = need_x_slots && (!p.d_x_slots || grow_main);
    const bool grow_i8     = need_i8 && (!p.d_qi8 || !p.d_sblk || !p.d_dqi8 || !p.d_dsblk || grow_main);
    const bool grow_e      = (!p.d_counts || new_E > p.cap_E);
    const size_t next_slots = grow_main ? req_slots : p.cap_slots;
    const size_t next_E     = grow_e ? new_E : p.cap_E;
    const size_t need_tiles = std::max<size_t>(
        utq_max_expert_tiles(static_cast<uint32_t>(next_slots), static_cast<uint32_t>(next_E)),
        (next_slots + 31u) / 32u
    );
    const bool grow_tiles = (!p.d_tiles || need_tiles > p.cap_tiles);
    if (!grow_main && !grow_xslots && !grow_i8 && !grow_e && !grow_tiles) return 0;
    if (capturing || ctx->pre.fence.graph_captured) return -1;

    const size_t KH     = std::max(new_H, new_I);
    const size_t safe_I = std::max<size_t>(new_I, 1);
    if (grow_main) {
        if (p.d_x_slots && !need_x_slots) { cudaFree(p.d_x_slots); p.d_x_slots = nullptr; }
        if (p.d_qi8 && !need_i8) {
            cudaFree(p.d_qi8);   p.d_qi8   = nullptr;
            cudaFree(p.d_sblk);  p.d_sblk  = nullptr;
            cudaFree(p.d_dqi8);  p.d_dqi8  = nullptr;
            cudaFree(p.d_dsblk); p.d_dsblk = nullptr;
        }
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_xrot),    req_slots * KH * sizeof(uint16_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_gate),    req_slots * safe_I * sizeof(float))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_up),      req_slots * safe_I * sizeof(float))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_act),     req_slots * safe_I * sizeof(float))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_drot),    req_slots * safe_I * sizeof(uint16_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_sout),    req_slots * KH * sizeof(float))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_src_tok), req_slots * sizeof(uint32_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_eid),     req_slots * sizeof(uint32_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_smap),    req_slots * sizeof(uint32_t))) return -2;
        p.cap_slots = req_slots;
        p.cap_H     = new_H;
        p.cap_I     = new_I;
    }
    if (grow_xslots) {
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_x_slots), p.cap_slots * KH * sizeof(float))) return -2;
    }
    if (grow_i8) {
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_qi8),   p.cap_slots * KH * sizeof(int8_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_sblk),  p.cap_slots * ((KH + 127) / 128) * sizeof(float))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_dqi8),  p.cap_slots * safe_I * sizeof(int8_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_dsblk), p.cap_slots * ((safe_I + 127) / 128) * sizeof(float))) return -2;
    }
    if (grow_e) {
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_counts),       new_E * sizeof(uint32_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_offsets),      new_E * sizeof(uint32_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_tile_offsets), new_E * sizeof(uint32_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_write_pos),    new_E * sizeof(uint32_t))) return -2;
        p.cap_E = new_E;
    }
    if (grow_tiles) {
        const size_t new_tiles = std::max(need_tiles, size_t(64));
        if (!realloc_buf(reinterpret_cast<void**>(&p.d_tiles), new_tiles * sizeof(UtqExpertTile))) return -2;
        p.cap_tiles = new_tiles;
    }
    return 0;
}

static uint32_t dense_dec_chunk_for_n(uint32_t N) {
    // Keep Split-K partial buffer compact even on huge vocab heads (e.g., N=248320 -> ~32 MiB instead of 254 MiB)
    return (N > 32768u) ? 4u : DEC_DENSE_CHUNK_TOK;
}

extern "C" int utq_cuda_event_query_relaxed(void* cuda_event) {
    if (!cuda_event) return -1;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    const cudaError_t status = cudaEventQuery(static_cast<cudaEvent_t>(cuda_event));
    if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (status == cudaSuccess) return 1;
    (void)cudaGetLastError();
    return status == cudaErrorNotReady ? 0 : -1;
}

// The context mutex serializes host enqueue only. Each pool orders its own eager
// work across streams. Capture freezes addresses, and the caller orders replay.
struct ScratchScope {
    ScratchFence& fence;
    cudaStream_t st        = nullptr;
    bool         capturing = false;
    bool         entered   = false;
    bool         finished  = false;

    int enter() {
        if (!fence.ev_sync || fence.fence_poisoned) return -4;
        if (fence.ev_recorded) {
            if (capturing) {
                const int ready = utq_cuda_event_query_relaxed(fence.ev_sync);
                if (ready != 1) return ready == 0 ? -1 : -4;
                fence.ev_recorded = false;
            } else if (cudaStreamWaitEvent(st, fence.ev_sync, 0) != cudaSuccess) {
                return -4;
            }
        }
        entered = true;
        return 0;
    }

    int finish(int rc = 0) {
        if (!entered || finished) return rc;
        finished = true;
        int out_rc = rc;
        if (out_rc == 0 && cudaGetLastError() != cudaSuccess) out_rc = -4;
        if (capturing) {
            if (out_rc == 0) fence.graph_captured = true;
        } else {
            if (!fence.ev_sync || cudaEventRecord(fence.ev_sync, st) != cudaSuccess) {
                fence.fence_poisoned = true;
                return -4;
            }
            fence.ev_recorded = true;
        }
        return out_rc;
    }

    ~ScratchScope() {
        if (entered && !finished) finish(-4);
    }
};

static int ensure_dense_scratch(DenseScratch& ds, size_t K, size_t N, bool need_i8, bool capturing = false) {
    const size_t max_tok = std::max<size_t>(DEC_DENSE_CHUNK_TOK, PRE_DENSE_CHUNK_TOK);
    const size_t dec_tok = dense_dec_chunk_for_n(static_cast<uint32_t>(N));
    const size_t need_part = size_t(DENSE_DECODE_SK) * dec_tok * N;
    const bool grow_xrot  = (!ds.d_xrot || K > ds.cap_K);
    const bool grow_part  = (!ds.d_part || need_part > ds.cap_part_floats);
    const bool grow_eid   = (!ds.d_dense_eid_zero);
    const bool grow_tiles = (!ds.d_tiles);
    const bool grow_i8    = (need_i8 && (!ds.d_qi8 || K > ds.cap_i8_K));
    if (!grow_xrot && !grow_part && !grow_eid && !grow_tiles && !grow_i8) return 0;
    if (capturing || ds.fence.graph_captured) return -1;

    if (grow_xrot) {
        const size_t new_K = std::max(K, ds.cap_K);
        const size_t need_elems = std::max(max_tok * new_K, ds.cap_xrot_elems);
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_xrot), need_elems * sizeof(uint16_t))) return -2;
        ds.cap_K = new_K;
        ds.cap_xrot_elems = need_elems;
    }
    if (grow_part) {
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_part), need_part * sizeof(float))) return -2;
        ds.cap_part_floats = need_part;
    }
    if (grow_eid) {
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_dense_eid_zero), size_t(DEC_DENSE_CHUNK_TOK) * sizeof(uint32_t))) return -2;
        if (cudaMemset(ds.d_dense_eid_zero, 0, size_t(DEC_DENSE_CHUNK_TOK) * sizeof(uint32_t)) != cudaSuccess) return -2;
    }
    if (grow_tiles) {
        const size_t n_tiles = std::max<size_t>((PRE_DENSE_CHUNK_TOK + 31u) / 32u, ds.cap_tiles);
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_tiles), n_tiles * sizeof(UtqExpertTile))) return -2;
        ds.cap_tiles = n_tiles;
    }
    if (grow_i8) {
        const size_t new_K = std::max(K, ds.cap_i8_K);
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_x_slots), size_t(PRE_DENSE_CHUNK_TOK) * new_K * sizeof(float))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_qi8),     size_t(PRE_DENSE_CHUNK_TOK) * new_K * sizeof(int8_t))) return -2;
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_sblk),    size_t(PRE_DENSE_CHUNK_TOK) * ((new_K + 127) / 128) * sizeof(float))) return -2;
        ds.cap_i8_K = new_K;
    }
    return 0;
}

static bool ensure_host_io_scratch(UtqCudaCtx* ctx, size_t n_tok, size_t slots, size_t KH) {
    HostIoScratch& h = ctx->host_io;
    if (!h.d_x_in || n_tok > h.cap_tok || KH > h.cap_KH) {
        const size_t new_tok = std::max(n_tok, std::max(h.cap_tok, size_t(16)));
        const size_t new_KH  = std::max(KH, h.cap_KH);
        if (!realloc_buf(reinterpret_cast<void**>(&h.d_x_in),  new_tok * new_KH * sizeof(float))) return false;
        if (!realloc_buf(reinterpret_cast<void**>(&h.d_y_out), new_tok * new_KH * sizeof(float))) return false;
        h.cap_tok = new_tok;
        h.cap_KH  = new_KH;
    }
    if (slots > 0 && (!h.d_eid || slots > h.cap_slots)) {
        const size_t new_slots = std::max(slots, std::max(h.cap_slots, size_t(64)));
        if (!realloc_buf(reinterpret_cast<void**>(&h.d_eid), new_slots * sizeof(uint32_t))) return false;
        if (!realloc_buf(reinterpret_cast<void**>(&h.d_wt),  new_slots * sizeof(float))) return false;
        h.cap_slots = new_slots;
    }
    return true;
}

static std::string env_lower_trimmed(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return {};
    while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
    std::string out;
    while (*v) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*v))));
        ++v;
    }
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
    return out;
}

// The FP8 buffer may be larger. Limit BF16 strips independently so the expanded
// weights, compressed input and GEMM activations can share L2.
static size_t dense_strip_budget(int l2_bytes) {
    const std::string raw = env_lower_trimmed("UTQ_CUDA_DEQUANT_WORKSPACE_MIB");
    if (!raw.empty()) {
        char* end = nullptr;
        const long mib = std::strtol(raw.c_str(), &end, 10);
        if (end != raw.c_str() && *end == '\0') return size_t(std::clamp(mib, 8L, 256L)) << 19;
    }
    size_t mib = 64u;
    while (l2_bytes > 0 && mib > 8u && (mib << 21) > size_t(l2_bytes)) mib >>= 1;
    return mib << 19;
}

static uint32_t dense_strip_rows(size_t elems, uint32_t K, uint32_t N) {
    const uint32_t cap = static_cast<uint32_t>(elems / K) & ~31u;
    if (cap == 0u || N <= cap) return cap;
    // Balance the final GEMM without adding a launch. Prefer 128-row tiles,
    // falling back to the 32-row dequant granularity when the cap is tight.
    const uint32_t strips = 1u + (N - 1u) / cap;
    const uint32_t rows = 1u + (N - 1u) / strips;
    const uint32_t aligned = (rows + 127u) & ~127u;
    return aligned <= cap ? aligned : ((rows + 31u) & ~31u);
}

static bool env_truthy_flag(const char* name) {
    const std::string s = env_lower_trimmed(name);
    return (s == "1" || s == "true" || s == "yes" || s == "on");
}

// Returns: -1 = disabled, 0 = auto (use threshold), 1 = force enabled.
// Deterministic batching flags take unconditional precedence over UTQ_CUDA_MOE_PREFILL_CUBLAS.
static int query_moe_cublas_mode() {
    if (env_truthy_flag("UTQ_VLLM_DETERMINISTIC_BATCH") || env_truthy_flag("VLLM_BATCH_INVARIANT")) {
        return -1;
    }
    const std::string s = env_lower_trimmed("UTQ_CUDA_MOE_PREFILL_CUBLAS");
    if (s == "0" || s == "false" || s == "no" || s == "off") return -1;
    if (s == "1" || s == "true" || s == "yes" || s == "on") return 1;
    return 0;
}

static uint32_t query_moe_cublas_min_m_per_e() {
    if (const char* v = std::getenv("UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end && end != v && *end == '\0' && parsed >= 1ul && parsed <= 4096ul) {
            return static_cast<uint32_t>(parsed);
        }
    }
    return MOE_CUBLAS_DEFAULT_MIN_M_PER_E;
}

static bool realloc_pinned_buf(void** ptr, size_t bytes) {
    void* tmp = nullptr;
    if (cudaHostAlloc(&tmp, std::max(bytes, size_t(256)), cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (*ptr) cudaFreeHost(*ptr);
    *ptr = tmp;
    return true;
}

static bool ensure_cublas_moe_ready(
    UtqCudaCtx* ctx, size_t E, size_t max_exp_bytes, uint32_t* out_e_chunk
) {
    CublasMoeScratch& cm = ctx->cublas_moe;
    if (cm.disabled || max_exp_bytes == 0u || max_exp_bytes > MOE_CUBLAS_W_BUDGET) return false;
    const UtqCublasApi& api = UtqCublasApi::get();
    if (!api.loaded) {
        cm.disabled = true;
        return false;
    }
    if (!cm.handle) {
        if (api.create(&cm.handle) != 0 || !cm.handle) {
            cm.handle = nullptr;
            cm.disabled = true;
            return false;
        }
    }
    if (!cm.ev_meta) {
        if (cudaEventCreateWithFlags(&cm.ev_meta, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            cm.ev_meta = nullptr;
            return false;
        }
    }
    // On GB10 keep the four 2 MiB expert panels in 8 MiB of the 24 MiB L2,
    // leaving space for activation and result tiles. Larger panels spill to DRAM.
    const bool small_cache = ctx->sm_arch == 121 && E == 256 && max_exp_bytes == (size_t(2) << 20);
    const size_t budget_w = small_cache ? (size_t(8) << 20) : MOE_CUBLAS_W_BUDGET;
    const size_t want_chunk = std::max<size_t>(
        1u, std::min<size_t>({budget_w / max_exp_bytes, E, size_t(MOE_CUBLAS_MAX_CHUNK)})
    );
    const size_t want_w_bytes = want_chunk * max_exp_bytes;
    if (!cm.d_w_bf16 || want_w_bytes > cm.cap_w_bytes) {
        size_t alloc_bytes = want_w_bytes;
        size_t free_mem = 0, total_mem = 0;
        size_t budget = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
            budget = free_mem;
        } else {
            (void)cudaGetLastError();
        }
        if (ctx->limit_bytes > 0u) {
            const size_t rem = (ctx->limit_bytes > ctx->vram_bytes)
                ? size_t(ctx->limit_bytes - ctx->vram_bytes) : 0u;
            budget = (budget > 0u) ? std::min(budget, rem) : rem;
        }
        const size_t safety = size_t(128) << 20; // keep >= 128 MiB VRAM headroom
        const size_t usable = (budget > safety) ? (budget - safety) : 0u;
        const size_t existing_cap = cm.cap_w_bytes;
        if (alloc_bytes > existing_cap) {
            const size_t cap_fit = std::min(alloc_bytes, existing_cap + usable);
            const size_t fit_chunks = cap_fit / max_exp_bytes;
            if (fit_chunks == 0u) return false;
            alloc_bytes = fit_chunks * max_exp_bytes;
        }
        if (!cm.d_w_bf16 || alloc_bytes > cm.cap_w_bytes) {
            if (!realloc_buf(reinterpret_cast<void**>(&cm.d_w_bf16), alloc_bytes)) {
                (void)cudaGetLastError();
                if (!cm.d_w_bf16 || cm.cap_w_bytes < max_exp_bytes) return false;
            } else {
                cm.cap_w_bytes = alloc_bytes;
            }
        }
    }
    if (E > cm.cap_E || !cm.d_active_eids || !cm.d_ptrs ||
        !cm.h_counts || !cm.h_offsets || !cm.h_active_eids || !cm.h_ptrs) {
        const size_t new_E = std::max(E, std::max(cm.cap_E, size_t(64)));
        if (!realloc_buf(reinterpret_cast<void**>(&cm.d_active_eids), new_E * sizeof(uint32_t))) return false;
        if (!realloc_buf(reinterpret_cast<void**>(&cm.d_ptrs),        9u * new_E * sizeof(void*))) return false;
        if (!realloc_pinned_buf(reinterpret_cast<void**>(&cm.h_counts),      new_E * sizeof(uint32_t))) return false;
        if (!realloc_pinned_buf(reinterpret_cast<void**>(&cm.h_offsets),     new_E * sizeof(uint32_t))) return false;
        if (!realloc_pinned_buf(reinterpret_cast<void**>(&cm.h_active_eids), new_E * sizeof(uint32_t))) return false;
        if (!realloc_pinned_buf(reinterpret_cast<void**>(&cm.h_ptrs),        9u * new_E * sizeof(void*))) return false;
        cm.cap_E = new_E;
    }
    // A previous layer may have required a larger allocation.
    const size_t avail_chunks = std::min(cm.cap_w_bytes / max_exp_bytes, want_chunk);
    if (avail_chunks == 0u) return false;
    *out_e_chunk = static_cast<uint32_t>(avail_chunks);
    return true;
}

static bool run_moe_proj_cublas(
    UtqCudaCtx* ctx, cudaStream_t st, const CudaProj& pr, uint32_t proj_slot,
    const __nv_bfloat16* d_xrot, __nv_bfloat16* d_y_bf16,
    uint32_t active_cnt, uint32_t e_chunk
) {
    if (active_cnt == 0u) return true;
    CublasMoeScratch& cm = ctx->cublas_moe;
    const UtqCublasApi& api = UtqCublasApi::get();
    if (!api.loaded || !cm.handle || cm.disabled) return false;
    const size_t exp_elems = static_cast<size_t>(pr.N) * static_cast<size_t>(pr.K);
    if (e_chunk == 0u || e_chunk > MOE_CUBLAS_MAX_CHUNK ||
        size_t(e_chunk) * exp_elems * sizeof(uint16_t) > cm.cap_w_bytes) {
        return false;
    }

    const size_t slot_off = static_cast<size_t>(proj_slot) * 3u * cm.cap_E;
    void** h_slot = cm.h_ptrs + slot_off;
    void** d_slot = cm.d_ptrs + slot_off;
    void** h_A = h_slot;
    void** h_B = h_slot + active_cnt;
    void** h_C = h_slot + 2u * active_cnt;
    void** d_A = d_slot;
    void** d_B = d_slot + active_cnt;
    void** d_C = d_slot + 2u * active_cnt;

    for (uint32_t idx = 0u; idx < active_cnt; ++idx) {
        const uint32_t e   = cm.h_active_eids[idx];
        const uint32_t j   = idx % e_chunk;
        const size_t   off = static_cast<size_t>(cm.h_offsets[e]);
        h_A[idx] = static_cast<void*>(cm.d_w_bf16 + static_cast<size_t>(j) * exp_elems);
        h_B[idx] = const_cast<void*>(static_cast<const void*>(d_xrot + off * pr.K));
        h_C[idx] = static_cast<void*>(d_y_bf16 + off * pr.N);
    }
    if (cudaMemcpyAsync(d_slot, h_slot, 3u * size_t(active_cnt) * sizeof(void*), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (api.set_stream(cm.handle, st) != 0) {
        cm.disabled = true;
        return false;
    }

    int   ta[MOE_CUBLAS_MAX_CHUNK];
    int   tb[MOE_CUBLAS_MAX_CHUNK];
    int   m_arr[MOE_CUBLAS_MAX_CHUNK];
    int   n_arr[MOE_CUBLAS_MAX_CHUNK];
    int   k_arr[MOE_CUBLAS_MAX_CHUNK];
    int   lda[MOE_CUBLAS_MAX_CHUNK];
    int   ldb[MOE_CUBLAS_MAX_CHUNK];
    int   ldc[MOE_CUBLAS_MAX_CHUNK];
    int   gsz[MOE_CUBLAS_MAX_CHUNK];
    float alpha[MOE_CUBLAS_MAX_CHUNK];
    float beta[MOE_CUBLAS_MAX_CHUNK];
    for (uint32_t j = 0u; j < e_chunk; ++j) {
        ta[j]    = UtqCublasApi::OP_T;
        tb[j]    = UtqCublasApi::OP_N;
        m_arr[j] = static_cast<int>(pr.N);
        k_arr[j] = static_cast<int>(pr.K);
        lda[j]   = static_cast<int>(pr.K);
        ldb[j]   = static_cast<int>(pr.K);
        ldc[j]   = static_cast<int>(pr.N);
        gsz[j]   = 1;
        alpha[j] = 1.0f;
        beta[j]  = 0.0f;
    }

    for (uint32_t c0 = 0u; c0 < active_cnt; c0 += e_chunk) {
        const uint32_t n_ch = std::min(e_chunk, active_cnt - c0);
        if (!dispatch_dequant_moe_bf16(
                st, pr, cm.d_active_eids + c0, n_ch, cm.d_w_bf16,
                ctx->d_lut_bf16)) {
            return false;
        }
        for (uint32_t j = 0u; j < n_ch; ++j) {
            n_arr[j] = static_cast<int>(cm.h_counts[cm.h_active_eids[c0 + j]]);
        }
        const int cst = api.gemm_grouped_batched_ex(
            cm.handle, ta, tb, m_arr, n_arr, k_arr,
            alpha, const_cast<const void* const*>(d_A + c0), UtqCublasApi::TYPE_BF16, lda,
            const_cast<const void* const*>(d_B + c0), UtqCublasApi::TYPE_BF16, ldb,
            beta, d_C + c0, UtqCublasApi::TYPE_BF16, ldc,
            static_cast<int>(n_ch), gsz, UtqCublasApi::COMPUTE_32F
        );
        if (cst != 0) {
            cm.disabled = true;
            return false;
        }
    }
    cm.cublas_proj_calls += 1u;
    return true;
}

extern "C" UTQ_API uint64_t utq_cuda_moe_cublas_proj_count(const UtqCudaCtx* ctx) {
    if (!ctx) return 0u;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return ctx->cublas_moe.cublas_proj_calls;
}

struct SliceRange {
    uint32_t row_lo  = 0u;
    uint32_t row_len = 0u; // 0 => full [0, N)
    uint32_t col_lo  = 0u;
    uint32_t col_len = 0u; // 0 => full [0, K)
};

// Per-expert ragged MoE projection loader (`utq.v1` + required feature `"per_expert_bpw"`).
static bool upload_ragged_moe_proj_from_shard(
    const MappedShard& sh, const std::string& pfx, const std::string& su_key,
    uint32_t req_rate_x2, uint32_t req_cb_id,
    const std::string* alias_owner_pfx, const CudaProj* alias_owner_proj,
    const SliceRange& sr_range,
    CudaProj& out, char* err_buf, size_t err_cap
) {
    if (!sh.has_per_expert_feature) {
        set_err(err_buf, err_cap, "trellis_flat requires \"per_expert_bpw\" feature in required_features_json");
        return false;
    }
    if (req_rate_x2 != UTQ_BPW_X2_AUTO || req_cb_id != UTQ_CODEBOOK_AUTO ||
        sh.meta_rate != 0u || sh.meta_cb != 0xFFFFFFFFu ||
        (sh.has_rate_map && sh.rate_map.get(pfx)) ||
        (sh.has_cb_map && sh.cb_map.get(pfx))) {
        set_err(err_buf, err_cap, ("Conflicting scalar bpw/codebook metadata on ragged projection " + pfx).c_str());
        return false;
    }
    std::vector<uint32_t> tw_sh, er_sh, ec_sh, sr_sh, su_sh;
    uint64_t tw_off = 0, tw_len = 0, er_off = 0, er_len = 0, ec_off = 0, ec_len = 0;
    uint64_t sr_off = 0, sr_len = 0, su_off = 0, su_len = 0;
    const bool has_srow = sh.get_tensor_slice(pfx + ".scales", "F32", sr_sh, sr_off, sr_len);
    if (!sh.get_tensor_slice(pfx + ".trellis_flat", "U32", tw_sh, tw_off, tw_len) ||
        !sh.get_tensor_slice(pfx + ".expert_bpw_x2", "U8", er_sh, er_off, er_len) ||
        !sh.get_tensor_slice(pfx + ".expert_codebook_id", "U8", ec_sh, ec_off, ec_len) ||
        !has_srow ||
        !sh.get_tensor_slice(su_key, "U32", su_sh, su_off, su_len)) {
        set_err(err_buf, err_cap, ("Missing or invalid per-expert tensors for " + pfx).c_str());
        return false;
    }
    if (tw_sh.size() != 1 || er_sh.size() != 1 || ec_sh.size() != 1 || sr_sh.size() != 2) {
        set_err(err_buf, err_cap, ("Bad tensor rank on per-expert projection " + pfx).c_str());
        return false;
    }
    const uint32_t E = sr_sh[0];
    const uint32_t N = sr_sh[1];
    if (E == 0u || er_sh[0] != E || ec_sh[0] != E || N < TILE_ROWS || (N % TILE_ROWS) != 0u) {
        set_err(err_buf, err_cap, ("Bad E/N geometry on per-expert projection " + pfx).c_str());
        return false;
    }
    uint32_t su_shared = 1u;
    uint32_t su_k_words = 0u;
    if (su_sh.size() == 1) {
        su_shared = 1u;
        su_k_words = su_sh[0];
    } else if (su_sh.size() == 2 && su_sh[0] == E) {
        su_shared = 0u;
        su_k_words = su_sh[1];
    } else {
        set_err(err_buf, err_cap, ("Bad MoE signs shape on per-expert projection " + pfx).c_str());
        return false;
    }
    if (su_k_words == 0u || su_k_words > (UINT32_MAX / 32u)) {
        set_err(err_buf, err_cap, "Invalid K in per-expert signs");
        return false;
    }
    const uint32_t K = su_k_words * 32u;
    if ((K % HADAMARD_BLOCK) != 0u ||
        E > static_cast<uint32_t>(INT_MAX) ||
        N > static_cast<uint32_t>(INT_MAX) ||
        K > static_cast<uint32_t>(INT_MAX)) {
        set_err(err_buf, err_cap, "K must be multiple of 128 and E/N/K <= INT_MAX");
        return false;
    }

    const uint32_t row_lo  = sr_range.row_lo;
    const uint32_t row_len = sr_range.row_len ? sr_range.row_len : N;
    const uint32_t col_lo  = sr_range.col_lo;
    const uint32_t col_len = sr_range.col_len ? sr_range.col_len : K;
    if ((sr_range.row_len == 0u && row_lo != 0u) || (sr_range.col_len == 0u && col_lo != 0u) ||
        (row_lo % TILE_ROWS) != 0u || row_len < TILE_ROWS || (row_len % TILE_ROWS) != 0u ||
        uint64_t(row_lo) + uint64_t(row_len) > uint64_t(N) ||
        (col_lo % HADAMARD_BLOCK) != 0u || col_len < HADAMARD_BLOCK || (col_len % HADAMARD_BLOCK) != 0u ||
        uint64_t(col_lo) + uint64_t(col_len) > uint64_t(K)) {
        set_err(err_buf, err_cap, ("Invalid tile-aligned slice range on per-expert projection " + pfx).c_str());
        return false;
    }
    const bool row_sliced = (row_lo != 0u || row_len != N);
    const bool col_sliced = (col_lo != 0u || col_len != K);

    uint32_t parsed_orig_N = N, parsed_orig_K = K;
    if (sh.has_orig_shape_map) {
        if (const JVal* os = sh.orig_shape_map.get(pfx)) {
            if (os->type != JVal::J_ARR || os->arr.size() != 3 ||
                !os->arr[0].is_int || !os->arr[1].is_int || !os->arr[2].is_int ||
                os->arr[0].i64 != int64_t(E) ||
                os->arr[1].i64 < 1 || os->arr[1].i64 > int64_t(N) ||
                os->arr[2].i64 < 1 || os->arr[2].i64 > int64_t(K)) {
                set_err(err_buf, err_cap, ("Out-of-range MoE orig_shape for " + pfx).c_str());
                return false;
            }
            parsed_orig_N = static_cast<uint32_t>(os->arr[1].i64);
            parsed_orig_K = static_cast<uint32_t>(os->arr[2].i64);
        }
    }
    if ((row_sliced && row_lo >= parsed_orig_N) || (col_sliced && col_lo >= parsed_orig_K)) {
        set_err(err_buf, err_cap, ("Slice offset exceeds orig_shape on per-expert projection " + pfx).c_str());
        return false;
    }

    const uint64_t total_words = uint64_t(tw_sh[0]);
    const uint64_t exp_sr = uint64_t(E) * N * 4ull;
    const uint64_t exp_su = uint64_t(su_shared ? 1u : E) * su_k_words * 4ull;
    if (tw_len != total_words * 4ull || er_len != uint64_t(E) || ec_len != uint64_t(E) ||
        sr_len != exp_sr || su_len != exp_su) {
        set_err(err_buf, err_cap, "Per-expert tensor byte length mismatch");
        return false;
    }

    const uint8_t* payload = static_cast<const uint8_t*>(sh.map) + sh.data_start;
    const uint8_t* er_ptr  = payload + er_off;
    const uint8_t* ec_ptr  = payload + ec_off;
    const uint32_t n_rt    = N / TILE_ROWS;
    const uint32_t n_cb    = K / TILE_COLS;
    const uint64_t tiles_per_exp = uint64_t(n_rt) * uint64_t(n_cb);

    std::vector<uint8_t>  h_rate(E);
    std::vector<uint8_t>  h_rate_cb(E);
    std::vector<uint64_t> h_src_off(E);
    uint32_t pair_mask = 0u;
    uint64_t src_sum_words = 0ull;
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t r_e  = er_ptr[e];
        const uint32_t cb_e = ec_ptr[e];
        const int pb = utq_pair_bit(cb_e, r_e);
        if (pb < 0) {
            set_err(err_buf, err_cap, ("Invalid per-expert (cb_id, rate_x2) pair in " + pfx).c_str());
            return false;
        }
        const uint64_t w_e = tiles_per_exp * (4ull * r_e);
        if (w_e > UINT64_MAX - src_sum_words) {
            set_err(err_buf, err_cap, "Per-expert trellis word count overflow");
            return false;
        }
        h_rate[e]      = static_cast<uint8_t>(r_e);
        h_rate_cb[e]   = static_cast<uint8_t>((cb_e << 5) | r_e);
        h_src_off[e]   = src_sum_words;
        src_sum_words += w_e;
        pair_mask     |= (1u << static_cast<uint32_t>(pb));
    }
    if (src_sum_words != total_words) {
        set_err(err_buf, err_cap, "trellis_flat length does not match sum of per-expert bpw_x2 sizes");
        return false;
    }

    const bool alias_reuse = (!col_sliced && alias_owner_pfx && alias_owner_proj && alias_owner_proj->d_su && su_key == (*alias_owner_pfx + ".signs"));
    const uint32_t N_out = row_len;
    const uint32_t K_out = col_len;
    uint64_t tw_dst_words = total_words;
    uint64_t sr_dst_len = uint64_t(E) * N_out * 4ull;
    const uint32_t su_w_full = K >> 5;
    const uint32_t su_w_out  = K_out >> 5;
    uint64_t su_dst_len = uint64_t(su_shared ? 1u : E) * su_w_out * 4ull;
    std::vector<uint64_t> h_dst_off(E);

    ScopedProjGuard out_guard{&out};
    out.su_owned = !alias_reuse;
    if (!row_sliced && !col_sliced) {
        h_dst_off = h_src_off;
        if (cudaMalloc(&out.d_words, size_t(tw_dst_words * 4ull)) != cudaSuccess ||
            cudaMalloc(&out.d_srow,  size_t(sr_dst_len)) != cudaSuccess ||
            (!alias_reuse && cudaMalloc(&out.d_su, size_t(su_dst_len)) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMalloc failed for per-expert UTQ projection");
            return false;
        }
        if (cudaMemcpy(out.d_words, payload + tw_off, size_t(tw_dst_words * 4ull), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_srow,  payload + sr_off, size_t(sr_dst_len), cudaMemcpyHostToDevice) != cudaSuccess ||
            (!alias_reuse && cudaMemcpy(out.d_su, payload + su_off, size_t(su_dst_len), cudaMemcpyHostToDevice) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMemcpy H2D failed for per-expert UTQ projection");
            return false;
        }
    } else {
        const uint32_t n_rt_out = N_out / TILE_ROWS;
        const uint32_t rt0      = row_lo / TILE_ROWS;
        const uint32_t n_cb_out = K_out / TILE_COLS;
        const uint32_t cb0      = col_lo / TILE_COLS;
        const uint32_t su0      = col_lo >> 5;
        tw_dst_words = 0ull;
        for (uint32_t e = 0u; e < E; ++e) {
            h_dst_off[e] = tw_dst_words;
            tw_dst_words += uint64_t(n_rt_out) * n_cb_out * (4ull * h_rate[e]);
        }
        std::vector<uint8_t> h_tw(static_cast<size_t>(tw_dst_words * 4ull));
        for (uint32_t e = 0u; e < E; ++e) {
            const uint64_t nw = 4ull * h_rate[e];
            const uint64_t src_rt_w = uint64_t(n_cb) * nw;
            const uint64_t dst_rt_w = uint64_t(n_cb_out) * nw;
            if (!col_sliced) {
                memcpy(h_tw.data() + size_t(h_dst_off[e] * 4ull),
                       payload + tw_off + size_t((h_src_off[e] + uint64_t(rt0) * src_rt_w) * 4ull),
                       size_t(uint64_t(n_rt_out) * src_rt_w * 4ull));
            } else {
                const uint64_t cb0_w = uint64_t(cb0) * nw;
                for (uint32_t rt = 0u; rt < n_rt_out; ++rt) {
                    memcpy(h_tw.data() + size_t((h_dst_off[e] + uint64_t(rt) * dst_rt_w) * 4ull),
                           payload + tw_off + size_t((h_src_off[e] + uint64_t(rt0 + rt) * src_rt_w + cb0_w) * 4ull),
                           size_t(dst_rt_w * 4ull));
                }
            }
        }
        std::vector<uint8_t> h_sr;
        const uint8_t* sr_src_ptr = payload + sr_off;
        if (row_sliced) {
            h_sr.resize(static_cast<size_t>(sr_dst_len));
            for (uint32_t e = 0u; e < E; ++e) {
                memcpy(h_sr.data() + size_t(e) * N_out * 4u,
                       payload + sr_off + (size_t(e) * N + row_lo) * 4u,
                       size_t(N_out) * 4u);
            }
            sr_src_ptr = h_sr.data();
        }
        std::vector<uint8_t> h_su;
        const uint8_t* su_src_ptr = payload + su_off + size_t(su0) * 4u;
        if (!alias_reuse && col_sliced && su_shared == 0u) {
            h_su.resize(static_cast<size_t>(su_dst_len));
            for (uint32_t e = 0u; e < E; ++e) {
                memcpy(h_su.data() + size_t(e) * su_w_out * 4u,
                       payload + su_off + (size_t(e) * su_w_full + su0) * 4u,
                       size_t(su_w_out) * 4u);
            }
            su_src_ptr = h_su.data();
        }
        if (cudaMalloc(&out.d_words, size_t(tw_dst_words * 4ull)) != cudaSuccess ||
            cudaMalloc(&out.d_srow,  size_t(sr_dst_len)) != cudaSuccess ||
            (!alias_reuse && cudaMalloc(&out.d_su, size_t(su_dst_len)) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMalloc failed for sliced per-expert UTQ projection");
            return false;
        }
        if (cudaMemcpy(out.d_words, h_tw.data(), size_t(tw_dst_words * 4ull), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_srow,  sr_src_ptr,  size_t(sr_dst_len), cudaMemcpyHostToDevice) != cudaSuccess ||
            (!alias_reuse && cudaMemcpy(out.d_su, su_src_ptr, size_t(su_dst_len), cudaMemcpyHostToDevice) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMemcpy H2D failed for sliced per-expert UTQ projection");
            return false;
        }
    }

    if (cudaMalloc(&out.d_e_rate_cb,  size_t(E)) != cudaSuccess ||
        cudaMalloc(&out.d_e_word_off, size_t(E) * sizeof(uint64_t)) != cudaSuccess ||
        cudaMemcpy(out.d_e_rate_cb,  h_rate_cb.data(), size_t(E), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out.d_e_word_off, h_dst_off.data(), size_t(E) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        free_proj(out);
        set_err(err_buf, err_cap, "Failed uploading per-expert rate/offset tables");
        return false;
    }

    // Coalesced contiguous-rate GPU lane-major transcode (single stream sync at end)
    const uint64_t grp_per_exp = uint64_t(N_out / TILE_ROWS) * uint64_t(K_out >> 6);
    uint32_t e0 = 0u;
    while (e0 < E) {
        uint32_t e1 = e0 + 1u;
        while (e1 < E && h_rate[e1] == h_rate[e0]) ++e1;
        if (!dispatch_transcode_v1_to_lm_async(h_rate[e0], out.d_words + h_dst_off[e0], uint64_t(e1 - e0) * grp_per_exp)) {
            free_proj(out);
            set_err(err_buf, err_cap, "GPU lane-major transcode failed for per-expert UTQ projection");
            return false;
        }
        e0 = e1;
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        free_proj(out);
        set_err(err_buf, err_cap, "GPU stream sync failed after per-expert transcode");
        return false;
    }

    if (alias_reuse) {
        out.d_su = alias_owner_proj->d_su;
        out.su_owned = false;
    } else {
        out.su_owned = true;
    }

    out.bytes = size_t(tw_dst_words * 4ull + sr_dst_len + (alias_reuse ? 0ull : su_dst_len) + E + uint64_t(E) * sizeof(uint64_t));
    out.E = E; out.N = N_out; out.K = K_out;
    out.orig_N = row_sliced ? std::min(N_out, parsed_orig_N - row_lo) : parsed_orig_N;
    out.orig_K = col_sliced ? std::min(K_out, parsed_orig_K - col_lo) : parsed_orig_K;
    out.full_N = N; out.full_K = K;
    out.full_orig_N = parsed_orig_N; out.full_orig_K = parsed_orig_K;
    out.su_shared = su_shared;
    out.rate_x2 = 0u;
    out.cb_id = 0xFFFFFFFFu;
    out.pair_mask = pair_mask;
    out.h_e_rate_cb = std::move(h_rate_cb);
    out_guard.release();
    return true;
}

// Tile-aligned projection loader supporting full or sliced `[row_lo, row_lo+row_len) x [col_lo, col_lo+col_len)`.
static bool upload_proj_from_shard(
    const MappedShard& sh, const std::string& pfx, bool expect_moe,
    uint32_t req_rate_x2, uint32_t req_cb_id,
    const std::string* alias_owner_pfx, const CudaProj* alias_owner_proj,
    const SliceRange& sr_range,
    CudaProj& out, char* err_buf, size_t err_cap,
    const std::vector<SuPoolEntry>* su_pool = nullptr,
    std::vector<uint8_t>* out_su_bytes = nullptr,
    uint64_t* out_su_hash = nullptr
) {
    // Resolve same-shard signs or signs_alias_json (strictly fail-closed per SPEC §2.1)
    std::string su_key = pfx + ".signs";
    const bool has_direct_su = (sh.root.get(su_key) != nullptr);
    if (sh.has_su_alias_map) {
        if (const JVal* al = sh.su_alias_map.get(pfx)) {
            if (al->type != JVal::J_STR || al->str.empty()) {
                set_err(err_buf, err_cap, ("Invalid signs_alias_json target for " + pfx).c_str());
                return false;
            }
            if (has_direct_su && al->str != su_key) {
                set_err(err_buf, err_cap, ("Conflicting direct signs and signs_alias_json for " + pfx).c_str());
                return false;
            }
            if (!has_direct_su) {
                su_key = al->str;
            }
        }
    }
    const bool has_rect = (sh.root.get(pfx + ".trellis") != nullptr);
    const bool has_flat = (sh.root.get(pfx + ".trellis_flat") != nullptr);
    if (has_rect && has_flat) {
        set_err(err_buf, err_cap, ("Ambiguous projection has both trellis and trellis_flat: " + pfx).c_str());
        return false;
    }
    if (has_flat) {
        if (!expect_moe) {
            set_err(err_buf, err_cap, ("trellis_flat is only valid for MoE projections: " + pfx).c_str());
            return false;
        }
        return upload_ragged_moe_proj_from_shard(
            sh, pfx, su_key, req_rate_x2, req_cb_id,
            alias_owner_pfx, alias_owner_proj,
            sr_range, out, err_buf, err_cap);
    }
    std::vector<uint32_t> tw_sh, sr_sh, su_sh;
    uint64_t tw_off = 0, tw_len = 0, sr_off = 0, sr_len = 0, su_off = 0, su_len = 0;
    const bool has_srow = sh.get_tensor_slice(pfx + ".scales", "F32", sr_sh, sr_off, sr_len);
    if (!sh.get_tensor_slice(pfx + ".trellis", "U32", tw_sh, tw_off, tw_len) ||
        !has_srow ||
        !sh.get_tensor_slice(su_key, "U32", su_sh, su_off, su_len)) {
        set_err(err_buf, err_cap, ("Missing or invalid utq.v1 tensors for " + pfx).c_str());
        return false;
    }

    uint32_t E = 1, n_rt = 0, n_cb = 0, nwords = 0;
    if (expect_moe) {
        if (tw_sh.size() != 4) { set_err(err_buf, err_cap, "Expected 4D MoE trellis"); return false; }
        E = tw_sh[0]; n_rt = tw_sh[1]; n_cb = tw_sh[2]; nwords = tw_sh[3];
    } else {
        if (tw_sh.size() != 3) { set_err(err_buf, err_cap, "Expected 3D dense trellis"); return false; }
        E = 1; n_rt = tw_sh[0]; n_cb = tw_sh[1]; nwords = tw_sh[2];
    }
    if (E == 0u || n_rt == 0u || n_cb == 0u || (nwords % 4u) != 0u ||
        E > uint32_t(INT32_MAX) ||
        n_rt > (uint32_t(INT32_MAX) / TILE_ROWS) ||
        n_cb > (uint32_t(INT32_MAX) / TILE_COLS)) {
        set_err(err_buf, err_cap, "Invalid or out-of-range trellis geometry");
        return false;
    }
    const uint32_t N = n_rt * TILE_ROWS;
    const uint32_t K = n_cb * TILE_COLS;
    if ((K % HADAMARD_BLOCK) != 0u) {
        set_err(err_buf, err_cap, "K must be multiple of 128");
        return false;
    }
    const uint32_t row_lo  = sr_range.row_lo;
    const uint32_t row_len = sr_range.row_len ? sr_range.row_len : N;
    const uint32_t col_lo  = sr_range.col_lo;
    const uint32_t col_len = sr_range.col_len ? sr_range.col_len : K;
    if ((sr_range.row_len == 0u && row_lo != 0u) || (sr_range.col_len == 0u && col_lo != 0u) ||
        (row_lo % TILE_ROWS) != 0u || row_len < TILE_ROWS || (row_len % TILE_ROWS) != 0u ||
        uint64_t(row_lo) + uint64_t(row_len) > uint64_t(N) ||
        (col_lo % HADAMARD_BLOCK) != 0u || col_len < HADAMARD_BLOCK || (col_len % HADAMARD_BLOCK) != 0u ||
        uint64_t(col_lo) + uint64_t(col_len) > uint64_t(K)) {
        set_err(err_buf, err_cap, ("Invalid tile-aligned slice range for " + pfx).c_str());
        return false;
    }
    const bool row_sliced = (row_lo != 0u || row_len != N);
    const bool col_sliced = (col_lo != 0u || col_len != K);

    const uint32_t inf_rate = nwords / 4u;
    if (inf_rate < 2u || inf_rate > 16u) {
        set_err(err_buf, err_cap, "Unsupported rate_x2 (must be 2..16)");
        return false;
    }
    if (req_rate_x2 != 0u && req_rate_x2 != inf_rate) {
        set_err(err_buf, err_cap, "Requested rate_x2 conflicts with trellis shape");
        return false;
    }
    if (sh.meta_rate != 0u && sh.meta_rate != inf_rate) {
        set_err(err_buf, err_cap, "Metadata rate_x2 conflicts with trellis shape");
        return false;
    }
    if (sh.has_rate_map) {
        if (const JVal* rmv = sh.rate_map.get(pfx)) {
            uint32_t rm_r = 0u;
            if (!parse_u32_jval(rmv, &rm_r) || rm_r != inf_rate) {
                set_err(err_buf, err_cap, ("bpw_x2_map_json conflicts with trellis width for " + pfx).c_str());
                return false;
            }
        }
    }

    uint32_t cb_id = 0xFFFFFFFFu;
    if (sh.has_cb_map) {
        const JVal* mv = sh.cb_map.get(pfx);
        if (!mv) {
            set_err(err_buf, err_cap, ("codebook_map_json missing entry for " + pfx).c_str());
            return false;
        }
        uint32_t map_cb = 0xFFFFFFFFu;
        if (!parse_u32_jval(mv, &map_cb) || map_cb > 2u) {
            set_err(err_buf, err_cap, ("Invalid codebook_map_json entry for " + pfx).c_str());
            return false;
        }
        if (sh.meta_cb != 0xFFFFFFFFu && sh.meta_cb != map_cb) {
            set_err(err_buf, err_cap, ("codebook_id conflicts with codebook_map_json for " + pfx).c_str());
            return false;
        }
        if (req_cb_id != 0xFFFFFFFFu && req_cb_id != map_cb) {
            set_err(err_buf, err_cap, "Requested cb_id conflicts with codebook_map_json");
            return false;
        }
        cb_id = map_cb;
    } else {
        if (sh.meta_cb != 0xFFFFFFFFu && req_cb_id != 0xFFFFFFFFu && req_cb_id != sh.meta_cb) {
            set_err(err_buf, err_cap, "Requested cb_id conflicts with shard codebook_id");
            return false;
        }
        cb_id = (req_cb_id != 0xFFFFFFFFu) ? req_cb_id : sh.meta_cb;
    }
    if (cb_id > 2u) {
        set_err(err_buf, err_cap, ("Missing or invalid codebook_id for " + pfx).c_str());
        return false;
    }
    const bool valid_pair = (inf_rate <= 7u) ? (cb_id == 0u) : (cb_id == 1u || cb_id == 2u);
    if (!valid_pair) {
        set_err(err_buf, err_cap, ("Invalid (rate_x2, cb_id) pairing for " + pfx).c_str());
        return false;
    }

    // Validate optional orig_shape strictly BEFORE allocating device memory
    uint32_t parsed_orig_N = N;
    uint32_t parsed_orig_K = K;
    if (sh.has_orig_shape_map) {
        if (const JVal* os = sh.orig_shape_map.get(pfx)) {
            if (os->type != JVal::J_ARR) {
                set_err(err_buf, err_cap, ("Malformed orig_shape for " + pfx).c_str());
                return false;
            }
            if (expect_moe) {
                if (os->arr.size() != 3 ||
                    !os->arr[0].is_int || !os->arr[1].is_int || !os->arr[2].is_int ||
                    os->arr[0].i64 != int64_t(E) ||
                    os->arr[1].i64 < 1 || os->arr[1].i64 > int64_t(N) ||
                    os->arr[2].i64 < 1 || os->arr[2].i64 > int64_t(K)) {
                    set_err(err_buf, err_cap, ("Out-of-range MoE orig_shape for " + pfx).c_str());
                    return false;
                }
                parsed_orig_N = static_cast<uint32_t>(os->arr[1].i64);
                parsed_orig_K = static_cast<uint32_t>(os->arr[2].i64);
            } else {
                if (os->arr.size() != 2 ||
                    !os->arr[0].is_int || !os->arr[1].is_int ||
                    os->arr[0].i64 < 1 || os->arr[0].i64 > int64_t(N) ||
                    os->arr[1].i64 < 1 || os->arr[1].i64 > int64_t(K)) {
                    set_err(err_buf, err_cap, ("Out-of-range dense orig_shape for " + pfx).c_str());
                    return false;
                }
                parsed_orig_N = static_cast<uint32_t>(os->arr[0].i64);
                parsed_orig_K = static_cast<uint32_t>(os->arr[1].i64);
            }
        }
    }
    if ((row_sliced && row_lo >= parsed_orig_N) || (col_sliced && col_lo >= parsed_orig_K)) {
        set_err(err_buf, err_cap, ("Slice offset exceeds orig_shape for " + pfx).c_str());
        return false;
    }

    // Validate s_row_eff & s_u shapes + byte lengths
    uint32_t su_shared = 1u;
    if (expect_moe) {
        if (sr_sh.size() != 2 || sr_sh[0] != E || sr_sh[1] != N) {
            set_err(err_buf, err_cap, "Bad MoE s_row_eff shape");
            return false;
        }
        if (su_sh.size() == 1 && su_sh[0] == (K >> 5)) {
            su_shared = 1u;
        } else if (su_sh.size() == 2 && su_sh[0] == E && su_sh[1] == (K >> 5)) {
            su_shared = 0u;
        } else {
            set_err(err_buf, err_cap, "Bad MoE s_u shape");
            return false;
        }
    } else {
        if (sr_sh.size() != 1 || sr_sh[0] != N) {
            set_err(err_buf, err_cap, "Bad dense s_row_eff shape");
            return false;
        }
        if (su_sh.size() != 1 || su_sh[0] != (K >> 5)) {
            set_err(err_buf, err_cap, "Bad dense s_u shape");
            return false;
        }
        su_shared = 1u;
    }

    uint64_t exp_tw = 0ull, exp_sr = 0ull, exp_su = 0ull, tmp_u64 = 0ull;
    if (!checked_mul_u64(uint64_t(E), uint64_t(n_rt), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, uint64_t(n_cb), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, uint64_t(nwords), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, 4ull, &exp_tw) ||
        !checked_mul_u64(uint64_t(E), uint64_t(N), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, 4ull, &exp_sr) ||
        !checked_mul_u64(uint64_t(su_shared ? 1u : E), uint64_t(K >> 5), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, 4ull, &exp_su)) {
        set_err(err_buf, err_cap, "Tensor byte length overflow");
        return false;
    }
    if (tw_len != exp_tw || sr_len != exp_sr || su_len != exp_su) {
        set_err(err_buf, err_cap, "Tensor byte length mismatch");
        return false;
    }

    const uint8_t* payload = static_cast<const uint8_t*>(sh.map) + sh.data_start;
    const uint32_t N_out = row_len;
    const uint32_t K_out = col_len;
    const uint32_t n_rt_out = N_out / TILE_ROWS;
    const uint32_t rt0      = row_lo / TILE_ROWS;
    const uint32_t n_cb_out = K_out / TILE_COLS;
    const uint32_t cb0      = col_lo / TILE_COLS;
    const uint32_t su_w_full = K >> 5;
    const uint32_t su_w_out  = K_out >> 5;
    const uint32_t su0       = col_lo >> 5;

    uint64_t tw_dst_len = 0ull, sr_dst_len = 0ull, su_dst_len = 0ull;
    if (!checked_mul_u64(uint64_t(E), uint64_t(n_rt_out), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, uint64_t(n_cb_out), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, uint64_t(nwords), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, 4ull, &tw_dst_len) ||
        !checked_mul_u64(uint64_t(E), uint64_t(N_out), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, 4ull, &sr_dst_len) ||
        !checked_mul_u64(uint64_t(su_shared ? 1u : E), uint64_t(su_w_out), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, 4ull, &su_dst_len)) {
        set_err(err_buf, err_cap, "Sliced tensor byte size overflow");
        return false;
    }

    const uint8_t* su_dense_ptr = payload + su_off + size_t(su0) * 4u;
    uint32_t* pooled_su = nullptr;
    uint64_t su_h = 0xCBF29CE484222325ull;
    if (!expect_moe && su_pool) {
        su_h = fnv1a_update(su_h, su_dense_ptr, size_t(su_dst_len));
        for (const auto& ent : *su_pool) {
            if (ent.hash == su_h && ent.bytes.size() == size_t(su_dst_len) &&
                memcmp(ent.bytes.data(), su_dense_ptr, size_t(su_dst_len)) == 0) {
                pooled_su = ent.d_su;
                break;
            }
        }
    }
    const bool alias_reuse = (!col_sliced && alias_owner_pfx && alias_owner_proj && alias_owner_proj->d_su && su_key == (*alias_owner_pfx + ".signs"));
    const bool reuse_su = alias_reuse || (pooled_su != nullptr);

    ScopedProjGuard out_guard{&out};
    out.su_owned = !reuse_su;
    if (!row_sliced && !col_sliced) {
        if (cudaMalloc(&out.d_words, size_t(tw_dst_len)) != cudaSuccess ||
            cudaMalloc(&out.d_srow,  size_t(sr_dst_len)) != cudaSuccess ||
            (!reuse_su && cudaMalloc(&out.d_su, size_t(su_dst_len)) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMalloc failed for UTQ projection");
            return false;
        }
        if (cudaMemcpy(out.d_words, payload + tw_off, size_t(tw_dst_len), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_srow,  payload + sr_off, size_t(sr_dst_len), cudaMemcpyHostToDevice) != cudaSuccess ||
            (!reuse_su && cudaMemcpy(out.d_su, payload + su_off, size_t(su_dst_len), cudaMemcpyHostToDevice) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMemcpy H2D failed for UTQ projection");
            return false;
        }
    } else {
        const size_t tw_src_rt_bytes  = size_t(n_cb) * size_t(nwords) * 4u;
        const size_t tw_dst_rt_bytes  = size_t(n_cb_out) * size_t(nwords) * 4u;
        const size_t tw_cb0_bytes     = size_t(cb0) * size_t(nwords) * 4u;
        const size_t tw_src_exp_bytes = size_t(n_rt) * tw_src_rt_bytes;
        const size_t tw_dst_exp_bytes = size_t(n_rt_out) * tw_dst_rt_bytes;

        const uint8_t* tw_src_ptr = nullptr;
        std::vector<uint8_t> h_tw;
        if (!col_sliced && E == 1u) {
            // Contiguous row-slice of a 2D dense projection: zero host copy!
            tw_src_ptr = payload + tw_off + size_t(rt0) * tw_src_rt_bytes;
        } else {
            h_tw.resize(static_cast<size_t>(tw_dst_len));
            for (uint32_t e = 0u; e < E; ++e) {
                if (!col_sliced) {
                    memcpy(h_tw.data() + size_t(e) * tw_dst_exp_bytes,
                           payload + tw_off + size_t(e) * tw_src_exp_bytes + size_t(rt0) * tw_src_rt_bytes,
                           tw_dst_exp_bytes);
                } else {
                    for (uint32_t rt = 0u; rt < n_rt_out; ++rt) {
                        memcpy(h_tw.data() + size_t(e) * tw_dst_exp_bytes + size_t(rt) * tw_dst_rt_bytes,
                               payload + tw_off + size_t(e) * tw_src_exp_bytes + size_t(rt0 + rt) * tw_src_rt_bytes + tw_cb0_bytes,
                               tw_dst_rt_bytes);
                    }
                }
            }
            tw_src_ptr = h_tw.data();
        }

        const uint8_t* sr_src_ptr = payload + sr_off;
        std::vector<uint8_t> h_sr;
        if (row_sliced) {
            if (E == 1u) {
                sr_src_ptr = payload + sr_off + size_t(row_lo) * 4u;
            } else {
                h_sr.resize(static_cast<size_t>(sr_dst_len));
                for (uint32_t e = 0u; e < E; ++e) {
                    memcpy(h_sr.data() + size_t(e) * N_out * 4u,
                           payload + sr_off + (size_t(e) * N + row_lo) * 4u,
                           size_t(N_out) * 4u);
                }
                sr_src_ptr = h_sr.data();
            }
        }

        const uint8_t* su_src_ptr = su_dense_ptr;
        std::vector<uint8_t> h_su;
        if (!reuse_su && col_sliced && su_shared == 0u) {
            h_su.resize(static_cast<size_t>(su_dst_len));
            for (uint32_t e = 0u; e < E; ++e) {
                memcpy(h_su.data() + size_t(e) * su_w_out * 4u,
                       payload + su_off + (size_t(e) * su_w_full + su0) * 4u,
                       size_t(su_w_out) * 4u);
            }
            su_src_ptr = h_su.data();
        }

        if (cudaMalloc(&out.d_words, size_t(tw_dst_len)) != cudaSuccess ||
            cudaMalloc(&out.d_srow,  size_t(sr_dst_len)) != cudaSuccess ||
            (!reuse_su && cudaMalloc(&out.d_su, size_t(su_dst_len)) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMalloc failed for sliced UTQ projection");
            return false;
        }
        if (cudaMemcpy(out.d_words, tw_src_ptr, size_t(tw_dst_len), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(out.d_srow,  sr_src_ptr, size_t(sr_dst_len), cudaMemcpyHostToDevice) != cudaSuccess ||
            (!reuse_su && cudaMemcpy(out.d_su, su_src_ptr, size_t(su_dst_len), cudaMemcpyHostToDevice) != cudaSuccess)) {
            free_proj(out);
            set_err(err_buf, err_cap, "cudaMemcpy H2D failed for sliced UTQ projection");
            return false;
        }
    }

    uint64_t n_grp_tot = 0ull;
    if (!checked_mul_u64(uint64_t(E), uint64_t(n_rt_out), &tmp_u64) ||
        !checked_mul_u64(tmp_u64, uint64_t(K_out >> 6), &n_grp_tot)) {
        free_proj(out);
        set_err(err_buf, err_cap, "Transcode group count overflow for UTQ projection");
        return false;
    }
    if (!dispatch_transcode_v1_to_lm(inf_rate, out.d_words, n_grp_tot)) {
        free_proj(out);
        set_err(err_buf, err_cap, "GPU lane-major transcode failed for UTQ projection");
        return false;
    }

    if (alias_reuse) {
        out.d_su = alias_owner_proj->d_su;
        out.su_owned = false;
    } else if (pooled_su != nullptr) {
        out.d_su = pooled_su;
        out.su_owned = false;
    } else {
        out.su_owned = true;
        if (out_su_bytes && !expect_moe) {
            out_su_bytes->assign(su_dense_ptr, su_dense_ptr + size_t(su_dst_len));
            if (out_su_hash) *out_su_hash = su_h;
        }
    }

    out.bytes = size_t(tw_dst_len + sr_dst_len + (reuse_su ? 0ull : su_dst_len));
    out.E = E; out.N = N_out; out.K = K_out;
    out.orig_N = row_sliced ? std::min(N_out, parsed_orig_N - row_lo) : parsed_orig_N;
    out.orig_K = col_sliced ? std::min(K_out, parsed_orig_K - col_lo) : parsed_orig_K;
    out.full_N = N; out.full_K = K;
    out.full_orig_N = parsed_orig_N; out.full_orig_K = parsed_orig_K;
    out.su_shared = su_shared;
    out.rate_x2 = inf_rate;
    out.cb_id = cb_id;
    out_guard.release();
    return true;
}

// ============================================================================
// Public C ABI Implementation
// ============================================================================
extern "C" uint32_t utq_cuda_abi_version(void) {
    return UTQ_CUDA_ABI_VERSION;
}

extern "C" UtqCudaCtx* utq_cuda_init(int device_id, char* err_buf, size_t err_cap) {
    CudaDeviceGuard dg(device_id);
    if (!dg.ok) {
        set_err(err_buf, err_cap, "cudaSetDevice failed");
        return nullptr;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        set_err(err_buf, err_cap, "cudaGetDeviceProperties failed");
        return nullptr;
    }
    if (prop.major < 8) {
        char msg[512];
        snprintf(
            msg,
            sizeof(msg),
            "UTQ CUDA runtime requires compute capability >= 8.0 (Ampere+); "
            "device %d (%.128s) has sm_%d%d",
            device_id,
            prop.name,
            prop.major,
            prop.minor
        );
        fprintf(stderr, "[utq-cuda] ERROR: %s\n", msg);
        set_err(err_buf, err_cap, msg);
        return nullptr;
    }
    cudaFuncAttributes probe_attr{};
    cudaError_t probe_rc = cudaFuncGetAttributes(&probe_attr, utq_prep_dense_bf16_kernel);
    if (probe_rc != cudaSuccess) {
        (void)cudaGetLastError();
        char msg[512];
        snprintf(
            msg,
            sizeof(msg),
            "UTQ CUDA runtime has no runnable kernel image for device %d (%.128s, sm_%d%d): %.128s (%d)",
            device_id,
            prop.name,
            prop.major,
            prop.minor,
            cudaGetErrorString(probe_rc),
            int(probe_rc)
        );
        fprintf(stderr, "[utq-cuda] ERROR: %s\n", msg);
        set_err(err_buf, err_cap, msg);
        return nullptr;
    }
    auto* ctx = new UtqCudaCtx();
    ctx->device_id = device_id;
    ctx->sm_count = std::max(1, prop.multiProcessorCount);
    ctx->sm_arch = prop.major * 10 + prop.minor;
    ctx->dense_strip_elems = dense_strip_budget(prop.l2CacheSize);
    ctx->dev_name = prop.name;
    // Probe whether the selected PTX/CUBIN image was compiled with __CUDA_ARCH__ >= 890 (e4m3 mma.m16n8k32).
    if (ctx->sm_arch >= 89) {
        int* d_probe = nullptr;
        if (cudaMalloc(&d_probe, sizeof(int)) == cudaSuccess) {
            int h_probe = 0;
            utq_fp8_probe_arch_kernel<<<1, 1>>>(d_probe);
            if (cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(&h_probe, d_probe, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess) {
                ctx->fp8_mma_compiled = (h_probe == 1);
            } else {
                (void)cudaGetLastError();
            }
            cudaFree(d_probe);
        } else {
            (void)cudaGetLastError();
        }
    }
    if (const char* env_sk = getenv("UTQ_CUDA_DECODE_SPLIT_K")) {
        char* endp = nullptr;
        long v = strtol(env_sk, &endp, 10);
        if (endp && *endp == '\0' && v >= 1 && v <= long(DENSE_ROOFLINE_MAX_SK)) {
            ctx->decode_sk_override = static_cast<uint32_t>(v);
        }
    }

    int8_t h_li8[1024];
    uint16_t h_lf16[1024];
    uint16_t h_lbf16[1024];
    uint8_t h_le4m3[1024];
    for (uint32_t cid = 0; cid <= 2u; ++cid) {
        build_signed_luts(cid, h_li8, h_lf16, h_lbf16);
        const uint32_t full = codebook_full_size(cid);
        utq_build_lut_e4m3_from_i8(h_le4m3, h_li8, full);
        if (cudaMalloc(&ctx->d_lut_i8[cid], full) != cudaSuccess ||
            cudaMalloc(&ctx->d_lut_f16[cid], full * 2u) != cudaSuccess ||
            cudaMalloc(&ctx->d_lut_bf16[cid], full * 2u) != cudaSuccess ||
            cudaMalloc(&ctx->d_lut_e4m3[cid], full) != cudaSuccess ||
            cudaMemcpy(ctx->d_lut_i8[cid], h_li8, full, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_lut_f16[cid], h_lf16, full * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_lut_bf16[cid], h_lbf16, full * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_lut_e4m3[cid], h_le4m3, full, cudaMemcpyHostToDevice) != cudaSuccess) {
            utq_cuda_destroy(ctx);
            set_err(err_buf, err_cap, "Failed allocating UTQ LUTs in VRAM");
            return nullptr;
        }
    }
    if (!ctx->dense.fence.init()) {
        utq_cuda_destroy(ctx);
        set_err(err_buf, err_cap, "Failed creating UTQ dense sync event");
        return nullptr;
    }
    return ctx;
}

extern "C" void utq_cuda_destroy(UtqCudaCtx* ctx) {
    if (!ctx) return;
    CudaDeviceGuard dg(ctx->device_id);
    for (auto& kv : ctx->moe_layers) free_moe_layer(kv.second);
    for (auto& dp : ctx->dense_projs) free_proj(dp);
    for (auto& sp : ctx->su_pool) {
        if (sp.d_su) cudaFree(sp.d_su);
    }
    for (int i = 0; i < 3; ++i) {
        if (ctx->d_lut_f16[i])  cudaFree(ctx->d_lut_f16[i]);
        if (ctx->d_lut_bf16[i]) cudaFree(ctx->d_lut_bf16[i]);
        if (ctx->d_lut_i8[i])   cudaFree(ctx->d_lut_i8[i]);
        if (ctx->d_lut_e4m3[i]) cudaFree(ctx->d_lut_e4m3[i]);
    }
    auto cf = [](void* p) { if (p) cudaFree(p); };
    cf(ctx->dec.d_x_slots); cf(ctx->dec.d_xrot); cf(ctx->dec.d_part);
    cf(ctx->dec.d_gate); cf(ctx->dec.d_up); cf(ctx->dec.d_act);
    cf(ctx->dec.d_drot); cf(ctx->dec.d_sout); cf(ctx->dec.d_dense_eid_zero);
    cf(ctx->pre.d_x_slots); cf(ctx->pre.d_xrot); cf(ctx->pre.d_qi8); cf(ctx->pre.d_sblk);
    cf(ctx->pre.d_gate); cf(ctx->pre.d_up); cf(ctx->pre.d_act);
    cf(ctx->pre.d_drot); cf(ctx->pre.d_dqi8); cf(ctx->pre.d_dsblk); cf(ctx->pre.d_sout);
    cf(ctx->pre.d_src_tok); cf(ctx->pre.d_eid); cf(ctx->pre.d_smap); cf(ctx->pre.d_tiles);
    cf(ctx->pre.d_counts); cf(ctx->pre.d_offsets); cf(ctx->pre.d_tile_offsets); cf(ctx->pre.d_write_pos);
    if (ctx->dec.fence.ev_sync) cudaEventDestroy(ctx->dec.fence.ev_sync);
    if (ctx->pre.fence.ev_sync) cudaEventDestroy(ctx->pre.fence.ev_sync);
    for (DenseScratch* ds : {&ctx->dense, &ctx->shared_dense}) {
        cf(ds->d_xrot); cf(ds->d_part); cf(ds->d_dense_eid_zero); cf(ds->d_tiles);
        cf(ds->d_y_tmp); cf(ds->d_xe4m3); cf(ds->d_xsc); cf(ds->d_w_bf16);
        cf(ds->d_x_slots); cf(ds->d_qi8); cf(ds->d_sblk);
        if (ds->cublas_handle && UtqCublasApi::get().destroy)
            UtqCublasApi::get().destroy(ds->cublas_handle);
        if (ds->cublaslt_handle && UtqCublasLtApi::get().destroy)
            UtqCublasLtApi::get().destroy(ds->cublaslt_handle);
        if (ds->fence.ev_sync) cudaEventDestroy(ds->fence.ev_sync);
    }
    cf(ctx->host_io.d_x_in); cf(ctx->host_io.d_y_out); cf(ctx->host_io.d_eid); cf(ctx->host_io.d_wt);
    if (ctx->cublas_moe.handle) {
        const UtqCublasApi& api = UtqCublasApi::get();
        if (api.destroy) api.destroy(ctx->cublas_moe.handle);
        ctx->cublas_moe.handle = nullptr;
    }
    if (ctx->cublas_moe.ev_meta) {
        cudaEventDestroy(ctx->cublas_moe.ev_meta);
        ctx->cublas_moe.ev_meta = nullptr;
    }
    cf(ctx->cublas_moe.d_w_bf16);
    cf(ctx->cublas_moe.d_active_eids);
    cf(ctx->cublas_moe.d_ptrs);
    auto cfh = [](void* p) { if (p) cudaFreeHost(p); };
    cfh(ctx->cublas_moe.h_counts);
    cfh(ctx->cublas_moe.h_offsets);
    cfh(ctx->cublas_moe.h_active_eids);
    cfh(ctx->cublas_moe.h_ptrs);
    delete ctx;
}

extern "C" const char* utq_cuda_device_name(const UtqCudaCtx* ctx) { return ctx ? ctx->dev_name.c_str() : ""; }
extern "C" uint64_t utq_cuda_vram_bytes(const UtqCudaCtx* ctx) {
    if (!ctx) return 0;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return ctx->vram_bytes;
}
extern "C" uint64_t utq_cuda_model_fingerprint(const UtqCudaCtx* ctx) {
    if (!ctx) return 0;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return ctx->fingerprint;
}
extern "C" uint32_t utq_cuda_num_layers(const UtqCudaCtx* ctx) {
    if (!ctx) return 0;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return uint32_t(ctx->moe_layers.size());
}
extern "C" void utq_cuda_set_limit_bytes(UtqCudaCtx* ctx, uint64_t limit_bytes) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->limit_bytes = limit_bytes;
}

extern "C" int utq_cuda_layer_dims(
    const UtqCudaCtx* ctx, uint32_t layer_idx,
    uint32_t* out_experts, uint32_t* out_hidden, uint32_t* out_inter
) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->moe_layers.find(layer_idx);
    if (it == ctx->moe_layers.end() || !it->second.loaded) return -2;
    if (out_experts) *out_experts = it->second.gate.E;
    if (out_hidden)  *out_hidden  = it->second.gate.K;
    if (out_inter)   *out_inter   = it->second.gate.N;
    return 0;
}

extern "C" int utq_cuda_layer_dims_ex(
    const UtqCudaCtx* ctx, uint32_t layer_idx,
    uint32_t* out_experts, uint32_t* out_hidden, uint32_t* out_inter,
    uint32_t* out_orig_hidden, uint32_t* out_orig_inter, uint32_t* out_full_inter
) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->moe_layers.find(layer_idx);
    if (it == ctx->moe_layers.end() || !it->second.loaded) return -2;
    const LoadedCudaMoeLayer& lay = it->second;
    if (out_experts)     *out_experts     = lay.gate.E;
    if (out_hidden)      *out_hidden      = lay.gate.K;
    if (out_inter)       *out_inter       = lay.gate.N;
    if (out_orig_hidden) *out_orig_hidden = lay.gate.orig_K;
    if (out_orig_inter)  *out_orig_inter  = lay.gate.orig_N;
    if (out_full_inter)  *out_full_inter  = lay.full_I;
    return 0;
}

extern "C" int utq_cuda_layer_can_fuse_gu(const UtqCudaCtx* ctx, uint32_t layer_idx) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->moe_layers.find(layer_idx);
    if (it == ctx->moe_layers.end() || !it->second.loaded) return -2;
    return it->second.can_fuse_gu ? 1 : 0;
}

extern "C" int utq_cuda_layer_is_per_expert(const UtqCudaCtx* ctx, uint32_t layer_idx) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->moe_layers.find(layer_idx);
    if (it == ctx->moe_layers.end() || !it->second.loaded) return -2;
    const LoadedCudaMoeLayer& lay = it->second;
    const bool pe = (lay.gate.d_e_rate_cb != nullptr) ||
                    (lay.up.d_e_rate_cb != nullptr) ||
                    (lay.down.d_e_rate_cb != nullptr);
    return pe ? 1 : 0;
}

static int load_moe_shard_impl(
    UtqCudaCtx* ctx, uint32_t layer_idx, const char* shard_path,
    bool use_tp, uint32_t tp_rank, uint32_t tp_world,
    uint32_t req_i_lo, uint32_t req_i_len,
    uint32_t req_rate_x2, uint32_t req_cb_id, char* err_buf, size_t err_cap
) {
    if (!ctx || !shard_path || (use_tp && (tp_world == 0u || tp_rank >= tp_world))) {
        set_err(err_buf, err_cap, "Invalid args");
        return -1;
    }
    if (!use_tp && req_i_len == 0u && req_i_lo != 0u) {
        set_err(err_buf, err_cap, "Invalid slice args: i_lo must be 0 when i_len == 0");
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (ctx->moe_layers.find(layer_idx) != ctx->moe_layers.end()) {
        set_err(err_buf, err_cap, "Duplicate layer_idx");
        return -1;
    }
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) {
        set_err(err_buf, err_cap, "cudaSetDevice failed");
        return -1;
    }

    LoadedCudaMoeLayer lay;
    try {
        MappedShard sh;
        if (!sh.open_and_validate(shard_path, err_buf, err_cap)) return -2;

        const bool full_shard = use_tp ? (tp_world == 1u) : (req_i_lo == 0u && req_i_len == 0u);
        if (full_shard && ctx->limit_bytes > 0u && (ctx->vram_bytes + sh.payload_len) > ctx->limit_bytes) {
            set_err(err_buf, err_cap, "VRAM limit exceeded");
            return -6;
        }

        // Auto-detect MoE naming convention inside shard (must be unambiguous)
        const std::string ls = std::to_string(layer_idx);
        struct Triplet { std::string g, u, d; };
        const Triplet cands[] = {
            {"model.language_model.layers." + ls + ".mlp.experts.gate_proj",
             "model.language_model.layers." + ls + ".mlp.experts.up_proj",
             "model.language_model.layers." + ls + ".mlp.experts.down_proj"},
            {"model.layers." + ls + ".mlp.experts.gate_proj",
             "model.layers." + ls + ".mlp.experts.up_proj",
             "model.layers." + ls + ".mlp.experts.down_proj"},
            {"layers." + ls + ".ffn.experts.w1",
             "layers." + ls + ".ffn.experts.w3",
             "layers." + ls + ".ffn.experts.w2"},
            {"language_model.model.layers." + ls + ".block_sparse_moe.experts.w1",
             "language_model.model.layers." + ls + ".block_sparse_moe.experts.w3",
             "language_model.model.layers." + ls + ".block_sparse_moe.experts.w2"},
            {"model.layers." + ls + ".block_sparse_moe.experts.w1",
             "model.layers." + ls + ".block_sparse_moe.experts.w3",
             "model.layers." + ls + ".block_sparse_moe.experts.w2"},
        };
        const Triplet* hit = nullptr;
        auto has_proj_trellis = [&](const std::string& p) {
            return sh.root.get(p + ".trellis") != nullptr || sh.root.get(p + ".trellis_flat") != nullptr;
        };
        for (const auto& c : cands) {
            if (has_proj_trellis(c.g) && has_proj_trellis(c.u) && has_proj_trellis(c.d)) {
                if (hit != nullptr) {
                    set_err(err_buf, err_cap, "Ambiguous multiple MoE triplets found for layer_idx");
                    return -5;
                }
                hit = &c;
            }
        }
        if (!hit) {
            set_err(err_buf, err_cap, "No recognized MoE gate/up/down UTQ tensors found for layer_idx");
            return -5;
        }

        // Resolve exact intermediate slice [i_lo, i_lo + i_len) on 128-wide FWHT boundaries
        uint32_t i_lo = req_i_lo;
        uint32_t i_len = req_i_len;
        uint32_t full_I = 0u;
        {
            std::vector<uint32_t> g_sr_sh;
            uint64_t g_sr_off = 0, g_sr_len = 0;
            if (!sh.get_tensor_slice(hit->g + ".scales", "F32", g_sr_sh, g_sr_off, g_sr_len) || g_sr_sh.size() != 2) {
                set_err(err_buf, err_cap, "Missing or invalid MoE gate scales tensor");
                return -5;
            }
            full_I = g_sr_sh[1];
            if (use_tp) {
                if (tp_world > 1u) {
                    if ((full_I % (HADAMARD_BLOCK * tp_world)) != 0u) {
                        set_err(err_buf, err_cap, "TP MoE slice requires I % (128 * tp_world) == 0");
                        return -5;
                    }
                    i_len = full_I / tp_world;
                    i_lo  = tp_rank * i_len;
                } else {
                    i_lo  = 0u;
                    i_len = 0u;
                }
            } else if (i_len != 0u) {
                if ((i_lo % HADAMARD_BLOCK) != 0u || i_len < HADAMARD_BLOCK || (i_len % HADAMARD_BLOCK) != 0u ||
                    uint64_t(i_lo) + uint64_t(i_len) > uint64_t(full_I)) {
                    set_err(err_buf, err_cap, "MoE slice requires 128-aligned [i_lo, i_lo + i_len) <= I");
                    return -5;
                }
            }
        }

        const SliceRange gu_slice{i_lo, i_len, 0u, 0u};
        const SliceRange dn_slice{0u, 0u, i_lo, i_len};
        if (!upload_proj_from_shard(sh, hit->g, true, req_rate_x2, req_cb_id, nullptr, nullptr, gu_slice, lay.gate, err_buf, err_cap) ||
            !upload_proj_from_shard(sh, hit->u, true, req_rate_x2, req_cb_id, &hit->g, &lay.gate, gu_slice, lay.up, err_buf, err_cap) ||
            !upload_proj_from_shard(sh, hit->d, true, req_rate_x2, req_cb_id, nullptr, nullptr, dn_slice, lay.down, err_buf, err_cap)) {
            free_moe_layer(lay);
            return -5;
        }
        if (lay.gate.E != lay.up.E || lay.gate.E != lay.down.E ||
            lay.gate.K != lay.up.K || lay.gate.N != lay.up.N ||
            lay.down.K != lay.gate.N || lay.down.N != lay.gate.K ||
            lay.gate.orig_N != lay.up.orig_N || lay.gate.orig_K != lay.up.orig_K ||
            lay.down.orig_N != lay.gate.orig_K || lay.down.orig_K != lay.gate.orig_N ||
            lay.gate.full_N != full_I || lay.up.full_N != full_I || lay.down.full_K != full_I ||
            lay.gate.full_K != lay.up.full_K || lay.down.full_N != lay.gate.full_K ||
            lay.gate.full_orig_N != lay.up.full_orig_N || lay.down.full_orig_K != lay.gate.full_orig_N ||
            lay.gate.full_orig_K != lay.up.full_orig_K || lay.down.full_orig_N != lay.gate.full_orig_K) {
            free_moe_layer(lay);
            set_err(err_buf, err_cap, "Inconsistent gate/up/down MoE dimensions");
            return -5;
        }

        lay.total_bytes = lay.gate.bytes + lay.up.bytes + lay.down.bytes;
        lay.full_I = full_I;
        if (ctx->limit_bytes > 0u && (ctx->vram_bytes + lay.total_bytes) > ctx->limit_bytes) {
            free_moe_layer(lay);
            set_err(err_buf, err_cap, "VRAM limit exceeded");
            return -6;
        }
        // Pre-allocate immutable decode scratch (DEC_STATIC_SLOTS = 512) and fixed-chunk
        // prefill scratch (PRE_CHUNK_SLOTS = 4096) at load time so inference never triggers
        // cudaMalloc/cudaFree or invalidates captured CUDA Graphs.
        if (!ctx->dec.fence.init() || !ctx->pre.fence.init() ||
            ensure_dec_scratch(ctx, DEC_STATIC_SLOTS, lay.gate.K, lay.gate.N, false) != 0 ||
            ensure_pre_scratch(ctx, PRE_CHUNK_SLOTS, lay.gate.K, lay.gate.N, lay.gate.E, false, false, false) != 0) {
            free_moe_layer(lay);
            set_err(err_buf, err_cap, "Failed pre-allocating UTQ decode/prefill scratch buffers");
            return -6;
        }

        const bool rates_match = (lay.gate.d_e_rate_cb == nullptr && lay.up.d_e_rate_cb == nullptr)
            ? (lay.gate.rate_x2 == lay.up.rate_x2 && lay.gate.cb_id == lay.up.cb_id)
            : (lay.gate.d_e_rate_cb != nullptr && lay.up.d_e_rate_cb != nullptr &&
               lay.gate.h_e_rate_cb == lay.up.h_e_rate_cb);
        lay.can_fuse_gu = (
            rates_match &&
            lay.gate.d_su == lay.up.d_su &&
            lay.gate.su_shared != 0u &&
            lay.up.su_shared != 0u
        );
        lay.loaded = true;

        const size_t added_bytes = lay.total_bytes;
        uint64_t next_fp = fnv1a_update(ctx->fingerprint, &layer_idx, sizeof(layer_idx));
        next_fp = fnv1a_update(next_fp, &added_bytes, sizeof(added_bytes));
        if (!lay.gate.h_e_rate_cb.empty())
            next_fp = fnv1a_update(next_fp, lay.gate.h_e_rate_cb.data(), lay.gate.h_e_rate_cb.size());
        if (!lay.up.h_e_rate_cb.empty())
            next_fp = fnv1a_update(next_fp, lay.up.h_e_rate_cb.data(), lay.up.h_e_rate_cb.size());
        if (!lay.down.h_e_rate_cb.empty())
            next_fp = fnv1a_update(next_fp, lay.down.h_e_rate_cb.data(), lay.down.h_e_rate_cb.size());
        if (use_tp && tp_world > 1u) {
            next_fp = fnv1a_update(next_fp, &tp_rank, sizeof(tp_rank));
            next_fp = fnv1a_update(next_fp, &tp_world, sizeof(tp_world));
        } else if (!use_tp && (i_lo != 0u || (i_len != 0u && i_len != full_I))) {
            next_fp = fnv1a_update(next_fp, &i_lo, sizeof(i_lo));
            next_fp = fnv1a_update(next_fp, &i_len, sizeof(i_len));
        }
        ctx->moe_layers.emplace(layer_idx, std::move(lay));
        ctx->vram_bytes += added_bytes;
        ctx->fingerprint = next_fp;
        return 0;
    } catch (const std::exception&) {
        free_moe_layer(lay);
        set_err(err_buf, err_cap, "Host allocation failed while loading MoE shard");
        return -6;
    }
}

extern "C" int utq_cuda_load_moe_shard_tp(
    UtqCudaCtx* ctx, uint32_t layer_idx, const char* shard_path,
    uint32_t tp_rank, uint32_t tp_world,
    uint32_t req_rate_x2, uint32_t req_cb_id, char* err_buf, size_t err_cap
) {
    return load_moe_shard_impl(ctx, layer_idx, shard_path, true, tp_rank, tp_world, 0u, 0u, req_rate_x2, req_cb_id, err_buf, err_cap);
}

extern "C" int utq_cuda_load_moe_shard_slice(
    UtqCudaCtx* ctx, uint32_t layer_idx, const char* shard_path,
    uint32_t i_lo, uint32_t i_len,
    uint32_t req_rate_x2, uint32_t req_cb_id, char* err_buf, size_t err_cap
) {
    return load_moe_shard_impl(ctx, layer_idx, shard_path, false, 0u, 1u, i_lo, i_len, req_rate_x2, req_cb_id, err_buf, err_cap);
}

extern "C" int utq_cuda_load_moe_shard(
    UtqCudaCtx* ctx, uint32_t layer_idx, const char* shard_path,
    uint32_t req_rate_x2, uint32_t req_cb_id, char* err_buf, size_t err_cap
) {
    return utq_cuda_load_moe_shard_tp(ctx, layer_idx, shard_path, 0u, 1u, req_rate_x2, req_cb_id, err_buf, err_cap);
}

static bool finalize_dense_bundle_scratch(
    UtqCudaCtx* ctx, DenseScratch& ds, size_t max_K, size_t max_N, size_t max_prefill_N,
    char* err_buf, size_t err_cap
);

extern "C" int utq_cuda_has_disjoint_shared_scratch(void) { return 1; }

extern "C" int utq_cuda_load_dense_proj(
    UtqCudaCtx* ctx, const char* shard_path, const char* proj_prefix,
    uint32_t req_rate_x2, uint32_t req_cb_id, char* err_buf, size_t err_cap
) {
    return utq_cuda_load_dense_proj_lane(ctx, shard_path, proj_prefix, req_rate_x2, req_cb_id, 0, 0, err_buf, err_cap);
}

extern "C" int utq_cuda_load_dense_proj_lane(
    UtqCudaCtx* ctx, const char* shard_path, const char* proj_prefix,
    uint32_t req_rate_x2, uint32_t req_cb_id, uint32_t lane, uint32_t prepare_linear,
    char* err_buf, size_t err_cap
) {
    return utq_cuda_load_dense_proj_slice_lane(ctx, shard_path, proj_prefix, req_rate_x2, req_cb_id,
                                               0u, 0u, 0u, 0u, lane, prepare_linear, err_buf, err_cap);
}

extern "C" int utq_cuda_load_dense_proj_slice_lane(
    UtqCudaCtx* ctx, const char* shard_path, const char* proj_prefix,
    uint32_t req_rate_x2, uint32_t req_cb_id,
    uint32_t row_lo, uint32_t row_len, uint32_t col_lo, uint32_t col_len,
    uint32_t lane, uint32_t prepare_linear, char* err_buf, size_t err_cap
) {
    if (lane > 1u || prepare_linear > 1u) { set_err(err_buf, err_cap, "Invalid dense scratch mode"); return -1; }
    if (!ctx || !shard_path || !proj_prefix) { set_err(err_buf, err_cap, "Invalid args"); return -1; }
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) {
        set_err(err_buf, err_cap, "cudaSetDevice failed");
        return -1;
    }
    try {
        MappedShard sh;
        if (!sh.open_and_validate(shard_path, err_buf, err_cap)) return -2;

        CudaProj pr;
        ScopedProjGuard pr_guard{&pr};
        std::vector<uint8_t> su_bytes;
        uint64_t su_hash = 0;
        const SliceRange sr{row_lo, row_len, col_lo, col_len};
        if (!upload_proj_from_shard(sh, proj_prefix, false, req_rate_x2, req_cb_id, nullptr, nullptr, sr,
                                    pr, err_buf, err_cap, &ctx->su_pool, &su_bytes, &su_hash)) {
            return -5;
        }
        if (ctx->limit_bytes > 0u && (ctx->vram_bytes + pr.bytes) > ctx->limit_bytes) {
            set_err(err_buf, err_cap, "VRAM limit exceeded");
            return -6;
        }
        pr.shared_dense = lane == 1u;
        DenseScratch& ds = ctx->dense_lane(pr.shared_dense);
        if (!ds.fence.init() || ensure_dense_scratch(ds, pr.K, pr.N, false) != 0) {
            set_err(err_buf, err_cap, "Failed pre-allocating UTQ dense scratch buffers");
            return -6;
        }
        if (prepare_linear && !finalize_dense_bundle_scratch(
                ctx, ds, pr.K, pr.N, pr.N <= 32768u ? pr.N : 0u, err_buf, err_cap)) return -6;
        ctx->dense_projs.reserve(ctx->dense_projs.size() + 1u);
        if (pr.su_owned && pr.d_su && !su_bytes.empty()) {
            ctx->su_pool.push_back(SuPoolEntry{su_hash, std::move(su_bytes), pr.d_su});
            pr.su_owned = false;
        }
        ctx->vram_bytes += pr.bytes;
        ctx->fingerprint = fnv1a_update(ctx->fingerprint, proj_prefix, strlen(proj_prefix));
        ctx->fingerprint = fnv1a_update(ctx->fingerprint, &pr.bytes, sizeof(pr.bytes));
        if (row_lo || row_len || col_lo || col_len) {
            ctx->fingerprint = fnv1a_update(ctx->fingerprint, &row_lo, sizeof(row_lo));
            ctx->fingerprint = fnv1a_update(ctx->fingerprint, &row_len, sizeof(row_len));
            ctx->fingerprint = fnv1a_update(ctx->fingerprint, &col_lo, sizeof(col_lo));
            ctx->fingerprint = fnv1a_update(ctx->fingerprint, &col_len, sizeof(col_len));
        }
        const int handle = static_cast<int>(ctx->dense_projs.size());
        ctx->dense_projs.push_back(std::move(pr));
        pr_guard.release();
        return handle;
    } catch (const std::exception&) {
        set_err(err_buf, err_cap, "Host allocation failed while loading dense projection");
        return -2;
    }
}

extern "C" int utq_cuda_dense_dims(
    const UtqCudaCtx* ctx, int proj_handle,
    uint32_t* out_n, uint32_t* out_k, uint32_t* out_orig_n, uint32_t* out_orig_k
) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size()) return -1;
    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    if (out_n)      *out_n      = pr.N;
    if (out_k)      *out_k      = pr.K;
    if (out_orig_n) *out_orig_n = pr.orig_N;
    if (out_orig_k) *out_orig_k = pr.orig_K;
    return 0;
}

extern "C" int utq_cuda_dense_dims_ex(
    const UtqCudaCtx* ctx, int proj_handle,
    uint32_t* out_n, uint32_t* out_k,
    uint32_t* out_orig_n, uint32_t* out_orig_k,
    uint32_t* out_full_n, uint32_t* out_full_k
) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size()) return -1;
    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    if (out_n)      *out_n      = pr.N;
    if (out_k)      *out_k      = pr.K;
    if (out_orig_n) *out_orig_n = pr.orig_N;
    if (out_orig_k) *out_orig_k = pr.orig_K;
    if (out_full_n) *out_full_n = pr.full_N;
    if (out_full_k) *out_full_k = pr.full_K;
    return 0;
}

static bool moe_group_decode_enabled() {
    const char* value = std::getenv("UTQ_CUDA_MOE_GROUP_DECODE");
    return !value || std::strcmp(value, "0") != 0;
}

static int select_moe_decode_sk(const UtqCudaCtx* ctx, uint32_t ctas_xy, uint32_t k_dim) {
    const uint32_t n_cb = k_dim >> 3;
    const uint32_t max_k_sk = std::max(1u, std::min(MOE_DECODE_MAX_SK, n_cb >> 7)); // >= 128 col-blocks (1024 K) per split
    if (ctx->decode_sk_override >= 1u) {
        return int(std::min(ctx->decode_sk_override, std::max(1u, std::min(MOE_DECODE_MAX_SK, n_cb >> 3))));
    }
    const uint32_t target_ctas = static_cast<uint32_t>(std::max(1, ctx->sm_count)) * 2u;
    if (ctas_xy >= target_ctas || max_k_sk <= 1u) return 1;
    uint32_t sk = (target_ctas + ctas_xy - 1u) / std::max(1u, ctas_xy);
    return int(std::max(1u, std::min(sk, max_k_sk)));
}

static bool launch_prefill_fp8_one(
    cudaStream_t st, const CudaProj& pr,
    const uint8_t* d_xe4m3, const float* d_xsc,
    const uint4* d_tiles, uint32_t max_tiles,
    float* d_y_f32, uint8_t* const d_lut_e4m3[3],
    uint32_t rate_x2, uint32_t cb_id,
    const uint8_t* d_rcb, const uint64_t* d_woff
) {
    dim3 grid((pr.N + 127u) / 128u, max_tiles);
    const uint8_t* lut = d_lut_e4m3[cb_id];
#define UTQ_FP8_CASE(RX2, CB) \
    if (rate_x2 == (RX2) && cb_id == (CB)) { \
        utq_prefill_fp8_bm64_kernel<(RX2), (CB)><<<grid, 128, 0, st>>>( \
            pr.d_words, pr.d_srow, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, lut, int(pr.N), int(pr.K), d_rcb, d_woff); \
        return true; \
    }
    UTQ_FP8_CASE(2, 0); UTQ_FP8_CASE(3, 0); UTQ_FP8_CASE(4, 0); UTQ_FP8_CASE(5, 0); UTQ_FP8_CASE(6, 0); UTQ_FP8_CASE(7, 0);
    UTQ_FP8_CASE(8, 1); UTQ_FP8_CASE(9, 1); UTQ_FP8_CASE(10, 1); UTQ_FP8_CASE(11, 1); UTQ_FP8_CASE(12, 1);
    UTQ_FP8_CASE(8, 2); UTQ_FP8_CASE(9, 2); UTQ_FP8_CASE(10, 2); UTQ_FP8_CASE(11, 2); UTQ_FP8_CASE(12, 2);
    UTQ_FP8_CASE(13, 1); UTQ_FP8_CASE(14, 1); UTQ_FP8_CASE(15, 1); UTQ_FP8_CASE(16, 1);
    UTQ_FP8_CASE(13, 2); UTQ_FP8_CASE(14, 2); UTQ_FP8_CASE(15, 2); UTQ_FP8_CASE(16, 2);
#undef UTQ_FP8_CASE
    return false;
}

static bool dispatch_prefill_fp8(
    cudaStream_t st, const CudaProj& pr,
    const uint8_t* d_xe4m3, const float* d_xsc,
    const utq::UtqExpertTile* d_tiles_raw, uint32_t max_tiles,
    float* d_y_f32, uint8_t* const d_lut_e4m3[3]
) {
    const uint4* d_tiles = reinterpret_cast<const uint4*>(d_tiles_raw);
    if (!pr.d_e_rate_cb) {
        return launch_prefill_fp8_one(st, pr, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, d_lut_e4m3, pr.rate_x2, pr.cb_id, nullptr, nullptr);
    }
    if (has_multi_pairs(pr.pair_mask)) {
        const dim3 grid((pr.N + 127u) / 128u, max_tiles);
        switch (utq_fused_cb_mask(pr.pair_mask)) {
            case 1u:
                utq_prefill_fp8_bm64_kernel<0, 1><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, d_lut_e4m3[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lut_e4m3[1], d_lut_e4m3[2]);
                return true;
            case 2u:
                utq_prefill_fp8_bm64_kernel<0, 2><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, d_lut_e4m3[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lut_e4m3[1], d_lut_e4m3[2]);
                return true;
            case 4u:
                utq_prefill_fp8_bm64_kernel<0, 4><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, d_lut_e4m3[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lut_e4m3[1], d_lut_e4m3[2]);
                return true;
            case 5u:
                utq_prefill_fp8_bm64_kernel<0, 5><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, d_lut_e4m3[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, nullptr, d_lut_e4m3[2]);
                return true;
            default:
                utq_prefill_fp8_bm64_kernel<0, 7><<<grid, 128, 0, st>>>(
                    pr.d_words, pr.d_srow, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, d_lut_e4m3[0],
                    int(pr.N), int(pr.K), pr.d_e_rate_cb, pr.d_e_word_off, d_lut_e4m3[1], d_lut_e4m3[2]);
                return true;
        }
    }
    if (pr.pair_mask == 0u) return false;
    uint32_t cb = 0u, r = 0u;
    utq_pair_from_bit(utq_ctz32(pr.pair_mask), cb, r);
    return launch_prefill_fp8_one(st, pr, d_xe4m3, d_xsc, d_tiles, max_tiles, d_y_f32, d_lut_e4m3, r, cb, pr.d_e_rate_cb, pr.d_e_word_off);
}

static inline bool valid_moe_exec_mode(uint32_t execution_mode) {
    return execution_mode == UTQ_EXEC_DECODE ||
           execution_mode == UTQ_CUDA_MOE_PREFILL_INT8 ||
           execution_mode == UTQ_CUDA_MOE_PREFILL_BF16 ||
           execution_mode == UTQ_CUDA_MOE_DECODE_EXACT ||
           execution_mode == UTQ_CUDA_MOE_PREFILL_FP8;
}

static inline bool valid_dense_exec_mode(uint32_t execution_mode) {
    return execution_mode == UTQ_EXEC_DECODE ||
           execution_mode == UTQ_CUDA_DENSE_PREFILL_BF16 ||
           execution_mode == UTQ_CUDA_DENSE_PREFILL_INT8;
}

// Internal MoE executor operating on device pointers (x_f32 OR x_bf16; y_f32 OR y_bf16)
static int run_moe_dev_impl(
    UtqCudaCtx* ctx, cudaStream_t st, uint32_t layer_idx,
    const float* d_x_f32, const __nv_bfloat16* d_x_bf16,
    const uint32_t* d_eids,
    const float* d_wts,
    uint32_t n_tokens, uint32_t topk, uint32_t execution_mode,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    float* d_y_out,
    uint16_t* d_y_bf16 = nullptr,
    uint32_t orig_hidden = 0u,
    bool allow_cublas = false
) {
    if (!valid_moe_exec_mode(execution_mode)) return -1;
    auto it = ctx->moe_layers.find(layer_idx);
    if (it == ctx->moe_layers.end() || !it->second.loaded) return -1;
    const LoadedCudaMoeLayer& lay = it->second;
    const uint32_t E = lay.gate.E, H = lay.gate.K, I = lay.gate.N;
    if (d_y_bf16 != nullptr) {
        if (orig_hidden == 0u || orig_hidden > H) return -1;
    }
    const uint32_t eff_orig_h = (d_y_bf16 != nullptr) ? orig_hidden : H;
    const int cap_state = stream_is_capturing(st);
    if (cap_state < 0) return -1;
    const bool capturing = (cap_state != 0);

    if (execution_mode == UTQ_EXEC_DECODE || execution_mode == UTQ_CUDA_MOE_DECODE_EXACT) {
        // ====================================================================
        // DECODE / SPECULATIVE VERIFY (100% GPU-only, deterministic, 0-ULP!)
        // Uses immutable `ctx->dec` buffers so captured CUDA Graphs never UAF.
        // When `execution_mode == UTQ_CUDA_MOE_DECODE_EXACT`, Split-K is pinned
        // to M=1 (`topk` slots) so M=1..8 verify matches M=1 bit-for-bit.
        // ====================================================================
        const bool exact_verify = (execution_mode == UTQ_CUDA_MOE_DECODE_EXACT);
        const uint32_t need_slots = std::max(DEC_STATIC_SLOTS, topk);
        const int dec_rc = ensure_dec_scratch(ctx, need_slots, H, I, capturing);
        if (dec_rc != 0) return dec_rc;
        DecScratch& d = ctx->dec;
        ScratchScope scope{d.fence, st, capturing};
        if (int rc = scope.enter()) return rc;
        const uint32_t chunk_tok = std::max(1u, static_cast<uint32_t>(d.cap_slots / topk));
        const bool can_fuse_gu = lay.can_fuse_gu;
        const bool group_decode = n_tokens > 2u && moe_group_decode_enabled();

        for (uint32_t tok0 = 0u; tok0 < n_tokens; tok0 += chunk_tok) {
            const uint32_t sub_tok   = std::min(chunk_tok, n_tokens - tok0);
            const uint32_t sub_slots = sub_tok * topk;
            const uint32_t sk_slots  = exact_verify ? topk : sub_slots;
            const float*         sub_xf32  = d_x_f32  ? (d_x_f32  + static_cast<size_t>(tok0) * H) : nullptr;
            const __nv_bfloat16* sub_xbf16 = d_x_bf16 ? (d_x_bf16 + static_cast<size_t>(tok0) * H) : nullptr;
            const uint32_t*      sub_eids  = d_eids + static_cast<size_t>(tok0) * topk;
            const float*         sub_wts   = d_wts  + static_cast<size_t>(tok0) * topk;
            float*               sub_y     = d_y_out  ? (d_y_out  + static_cast<size_t>(tok0) * H) : nullptr;
            uint16_t*            sub_ybf16 = d_y_bf16 ? (d_y_bf16 + static_cast<size_t>(tok0) * eff_orig_h) : nullptr;

            // Keep the single-token fused prep and the original Split-K choice for both modes.
            // The gate scratch is idle for fused gate/up and reusable after the unfused epilogue.
            const bool fuse_dn_prep = (sub_tok <= 2u && I <= 2048u && lay.down.su_shared != 0u);
            int4* groups = group_decode && sub_tok > 2u ? reinterpret_cast<int4*>(d.d_gate) : nullptr;
            auto build_groups = [&]() {
                utq_moe_group_slots_kernel<<<(sub_slots + 3u) / 4u, 128, 0, st>>>(
                    sub_eids, int(sub_slots), E, groups);
            };
            if (can_fuse_gu) {
                if (groups) build_groups();
                const int sk_gu = select_moe_decode_sk(ctx, (I >> 5) * sk_slots, H);
                const bool fuse_gu_prep = (sub_tok == 1u && sub_xbf16 != nullptr && H <= 4096u);
                if (!fuse_gu_prep) {
                    // 1. Shared-token zero-gather Prep: [sub_tok, H] -> [sub_tok, H] BF16 (8x smaller!)
                    if (sub_xf32) {
                        utq_prep_bf16_su_kernel<<<dim3(H >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                            reinterpret_cast<const float4*>(sub_xf32), lay.gate.d_su, nullptr,
                            d.d_xrot, int(H), int(sub_tok), 1, E);
                    } else {
                        utq_prep_bf16_from_bf16_su_kernel<<<dim3(H >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                            reinterpret_cast<const uint16_t*>(sub_xbf16), lay.gate.d_su, nullptr,
                            d.d_xrot, int(H), int(sub_tok), 1);
                    }
                }
                // 2. Fused gate + up + SwiGLU epilogue (1 kernel at SK=1, optional in-CTA prep!)
                if (!dispatch_moe_gu_swiglu(
                        st,
                        lay.gate, lay.up, d.d_xrot, sub_eids, d.d_part, d.d_act, ctx->d_lut_i8,
                        int(sub_slots), int(topk), sk_gu, act_mode, swiglu_limit, linear_beta,
                        fuse_gu_prep ? reinterpret_cast<const uint16_t*>(sub_xbf16) : nullptr,
                        fuse_gu_prep ? lay.gate.d_su : nullptr, groups)) {
                    return -3;
                }
            } else {
                // Mixed tiers or per-expert signs. Gather BF16 directly during FWHT
                // so decode needs no intermediate FP32 slot copy or gather launch.
                const dim3 grid(H >> 7, (sub_slots + 3u) / 4u);
                if (sub_xf32) {
                    utq_gather_x_f32_kernel<<<dim3((H + 255u) / 256u, sub_slots), 256, 0, st>>>(
                        sub_xf32, nullptr, d.d_x_slots, sub_slots, topk, H);
                }
                auto prep_slots = [&](const CudaProj& proj) {
                    if (sub_xbf16) {
                        utq_prep_bf16_from_bf16_su_kernel<<<grid, 128, 0, st>>>(
                            reinterpret_cast<const uint16_t*>(sub_xbf16), proj.d_su, sub_eids,
                            d.d_xrot, int(H), int(sub_slots), int(proj.su_shared), nullptr, E, topk);
                    } else {
                        utq_prep_bf16_su_kernel<<<grid, 128, 0, st>>>(
                            reinterpret_cast<const float4*>(d.d_x_slots), proj.d_su, sub_eids,
                            d.d_xrot, int(H), int(sub_slots), int(proj.su_shared), E);
                    }
                };
                prep_slots(lay.gate);
                const int sk_fb = select_moe_decode_sk(ctx, (I >> 5) * sk_slots, H);
                if (!dispatch_decode(
                        st, lay.gate, d.d_xrot, sub_eids, d.d_part, d.d_gate, ctx->d_lut_f16,
                        int(sub_slots), 1, sk_fb)) {
                    return -3;
                }
                if (lay.up.d_su != lay.gate.d_su) prep_slots(lay.up);
                if (!dispatch_decode(
                        st, lay.up, d.d_xrot, sub_eids, d.d_part, d.d_up, ctx->d_lut_f16,
                        int(sub_slots), 1, sk_fb)) {
                    return -3;
                }
                const uint32_t act_n = sub_slots * I;
                utq_swiglu_kernel<<<(act_n + 255u) / 256u, 256, 0, st>>>(
                    d.d_gate, d.d_up, d.d_act, act_n, act_mode, swiglu_limit, linear_beta);
            }

            // 3. Down Prep -> BF16 (fused in-CTA when I <= 2048 & su_shared) + RPT=2 Roofline Down Decode
            const uint32_t dn_ctas_xy = (((H >> 5) + 1u) >> 1) * sk_slots;
            const int sk_dn = select_moe_decode_sk(ctx, dn_ctas_xy, I);
            if (!fuse_dn_prep) {
                if (groups && !can_fuse_gu) build_groups();
                utq_prep_bf16_su_kernel<<<dim3(I >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                    reinterpret_cast<const float4*>(d.d_act), lay.down.d_su, sub_eids,
                    d.d_drot, int(I), int(sub_slots), int(lay.down.su_shared), E);
            }
            if (!dispatch_moe_down(
                    st,
                    lay.down, d.d_drot, sub_eids, d.d_part, d.d_sout, ctx->d_lut_i8, int(sub_slots), sk_dn,
                    fuse_dn_prep ? d.d_act : nullptr, fuse_dn_prep ? lay.down.d_su : nullptr,
                    fuse_dn_prep ? nullptr : groups)) {
                return -3;
            }

            // 4. Deterministic fixed-order k=0..topk-1 weighted sum (direct BF16 or FP32)
            if (sub_ybf16 && sub_tok == 1u && topk == 8u && H == 2048u && eff_orig_h == H && E > 0u) {
                utq_reduce8_kernel<<<32, 64, 0, st>>>(d.d_sout, sub_wts, sub_eids, sub_ybf16, E);
            } else if (sub_ybf16) {
                utq_moe_reduce_bf16_kernel<<<dim3((eff_orig_h + 255u) / 256u, sub_tok), 256, 0, st>>>(
                    d.d_sout, sub_wts, sub_eids, nullptr, sub_ybf16, sub_tok, topk, H, eff_orig_h, E);
            } else {
                utq_moe_reduce_kernel<<<dim3((H + 255u) / 256u, sub_tok), 256, 0, st>>>(
                    d.d_sout, sub_wts, nullptr, sub_y, sub_tok, topk, H, sub_eids, E);
            }
        }
        return scope.finish();
    }

    // ========================================================================
    // PREFILL PATH (VRAM-Adaptive Single-Chunk GPU-Grouped Expert Tiles + TC GEMM)
    // Uses dedicated `ctx->pre` scratch (never touches `ctx->dec`), zero host
    // syncs, bounded VRAM for any M. On 96 GiB GPUs, runs up to 4096 tokens
    // (32768 slots) in 1 chunk so UTQ MoE weights are read once instead of 8x.
    // ========================================================================
    uint32_t eff_mode = execution_mode;
    if (eff_mode == UTQ_CUDA_MOE_PREFILL_FP8 &&
        (!ctx->fp8_mma_compiled || size_t(std::max(H, I)) * sizeof(__nv_bfloat16) > UTQ_FP8_PREP_MAX_DYN_SMEM)) {
        eff_mode = UTQ_CUDA_MOE_PREFILL_BF16;
    }
    const bool need_i8 = (eff_mode == UTQ_CUDA_MOE_PREFILL_INT8 || eff_mode == UTQ_CUDA_MOE_PREFILL_FP8);
    const bool fused_bf16_gather_prep = ((eff_mode == UTQ_CUDA_MOE_PREFILL_BF16 || eff_mode == UTQ_CUDA_MOE_PREFILL_FP8) && d_x_bf16 != nullptr);
    const bool need_x_slots = !fused_bf16_gather_prep;
    const uint32_t env_cap_slots = query_pre_chunk_slots_override(topk);
    const int cublas_mode = (allow_cublas && eff_mode == UTQ_CUDA_MOE_PREFILL_BF16 && !capturing)
        ? query_moe_cublas_mode() : -1;
    const uint32_t cublas_min_m_per_e = (cublas_mode == 0) ? query_moe_cublas_min_m_per_e() : 0u;
    const uint32_t alloc_want_slots = (capturing || ctx->pre.fence.graph_captured)
        ? std::max(1u, topk)
        : choose_pre_chunk_slots(ctx, n_tokens * topk, topk, H, I, need_x_slots, need_i8);
    const int pre_rc = ensure_pre_scratch(ctx, alloc_want_slots, H, I, E, need_x_slots, need_i8, capturing);
    if (pre_rc != 0) return pre_rc;
    PreScratch& p = ctx->pre;
    ScratchScope scope{p.fence, st, capturing};
    if (int rc = scope.enter()) return rc;
    uint32_t exec_cap_slots = std::min<uint32_t>(static_cast<uint32_t>(p.cap_slots), PRE_CHUNK_SLOTS_MAX);
    if (env_cap_slots > 0u) exec_cap_slots = std::min(exec_cap_slots, env_cap_slots);
    const uint32_t chunk_tok = std::max(1u, std::min<uint32_t>(exec_cap_slots / topk, 65535u));

    const uint32_t tile_m_shift = (eff_mode == UTQ_CUDA_MOE_PREFILL_BF16 || eff_mode == UTQ_CUDA_MOE_PREFILL_FP8) ? 6u : 5u;
    const size_t max_exp_bytes = std::max(
        size_t(lay.gate.N) * size_t(lay.gate.K),
        size_t(lay.down.N) * size_t(lay.down.K)
    ) * sizeof(uint16_t);

    for (uint32_t tok0 = 0u; tok0 < n_tokens; tok0 += chunk_tok) {
        const uint32_t sub_tok   = std::min(chunk_tok, n_tokens - tok0);
        const uint32_t sub_slots = sub_tok * topk;
        const uint32_t max_tiles = utq_max_expert_tiles(sub_slots, E, tile_m_shift);
        const float*         sub_xf32  = d_x_f32  ? (d_x_f32  + static_cast<size_t>(tok0) * H) : nullptr;
        const __nv_bfloat16* sub_xbf16 = d_x_bf16 ? (d_x_bf16 + static_cast<size_t>(tok0) * H) : nullptr;
        const uint32_t*      sub_eids  = d_eids + static_cast<size_t>(tok0) * topk;
        const float*         sub_wts   = d_wts  + static_cast<size_t>(tok0) * topk;
        float*               sub_y     = d_y_out  ? (d_y_out  + static_cast<size_t>(tok0) * H) : nullptr;
        uint16_t*            sub_ybf16 = d_y_bf16 ? (d_y_bf16 + static_cast<size_t>(tok0) * eff_orig_h) : nullptr;
        bool sout_is_bf16 = false;

        // Build both the grouped GEMM routing and the fallback tile list.
        if (sub_slots >= 8192u && eff_mode == UTQ_CUDA_MOE_PREFILL_BF16) {
            if (cudaMemsetAsync(p.d_counts, 0, size_t(E) * sizeof(uint32_t), st) != cudaSuccess) return -4;
            const uint32_t blocks = (sub_slots + 255u) / 256u;
            utq_count_experts_kernel<<<blocks, 256, 0, st>>>(sub_eids, sub_slots, E, p.d_counts);
            utq_build_expert_tiles_kernel<true><<<1, 256, 0, st>>>(
                sub_eids, sub_slots, topk, E, max_tiles,
                p.d_counts, p.d_offsets, p.d_tile_offsets, p.d_write_pos,
                p.d_tiles, p.d_src_tok, p.d_eid, p.d_smap, tile_m_shift);
            utq_scatter_experts_kernel<<<blocks, 256, 0, st>>>(
                sub_eids, sub_slots, topk, E, p.d_write_pos, p.d_src_tok, p.d_eid, p.d_smap);
        } else {
            utq_build_expert_tiles_kernel<false><<<1, 256, 0, st>>>(
                sub_eids, sub_slots, topk, E, max_tiles,
                p.d_counts, p.d_offsets, p.d_tile_offsets, p.d_write_pos,
                p.d_tiles, p.d_src_tok, p.d_eid, p.d_smap, tile_m_shift);
        }

        // 1 & 2. Grouped Prefill Gate & Up (`INT8` = 1, `BF16` = 2, `FP8` = 4)
        if (eff_mode == UTQ_CUDA_MOE_PREFILL_BF16) {
            uint32_t e_chunk = 0u;
            const bool want_cublas =
                allow_cublas &&
                ((cublas_mode == 1) ||
                 (cublas_mode == 0 &&
                  uint64_t(sub_slots) >= uint64_t(E) * uint64_t(cublas_min_m_per_e)));
            bool try_cublas = !capturing && want_cublas && ensure_cublas_moe_ready(ctx, E, max_exp_bytes, &e_chunk);
            CublasMoeScratch& cm = ctx->cublas_moe;

            if (try_cublas) {
                if (cudaMemcpyAsync(cm.h_counts, p.d_counts, size_t(E) * sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaEventRecord(cm.ev_meta, st) != cudaSuccess) {
                    (void)cudaGetLastError();
                    try_cublas = false;
                }
            }

            if (fused_bf16_gather_prep) {
                // Fused indexed gather + s_u + FWHT-128 directly from BF16 input (overlaps with counts/offsets D2H!).
                utq_prep_bf16_from_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                    reinterpret_cast<const uint16_t*>(sub_xbf16), lay.gate.d_su, p.d_eid,
                    p.d_xrot, int(H), int(sub_slots), int(lay.gate.su_shared), p.d_src_tok, E);
            } else {
                dim3 g_exp((H + 255u) / 256u, sub_slots);
                utq_gather_x_f32_kernel<<<g_exp, 256, 0, st>>>(sub_xf32, p.d_src_tok, p.d_x_slots, sub_slots, topk, H);
                utq_prep_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                    reinterpret_cast<const float4*>(p.d_x_slots), lay.gate.d_su, p.d_eid,
                    p.d_xrot, int(H), int(sub_slots), int(lay.gate.su_shared), E);
            }

            bool cublas_done = false;
            if (try_cublas) {
                if (cudaEventSynchronize(cm.ev_meta) == cudaSuccess) {
                    uint32_t active_cnt = 0u;
                    uint32_t valid_slots = 0u;
                    for (uint32_t e = 0u; e < E; ++e) {
                        if (cm.h_counts[e] > 0u) {
                            cm.h_offsets[e] = valid_slots;
                            cm.h_active_eids[active_cnt++] = e;
                            valid_slots += cm.h_counts[e];
                        }
                    }
                    bool ok_eids = true;
                    if (active_cnt > 0u) {
                        ok_eids = (cudaMemcpyAsync(
                            cm.d_active_eids, cm.h_active_eids,
                            size_t(active_cnt) * sizeof(uint32_t), cudaMemcpyHostToDevice, st
                        ) == cudaSuccess);
                        if (!ok_eids) (void)cudaGetLastError();
                    }
                    if (ok_eids) {
                        auto* d_gate_bf16 = reinterpret_cast<__nv_bfloat16*>(p.d_gate);
                        auto* d_up_bf16   = reinterpret_cast<__nv_bfloat16*>(p.d_up);
                        auto* d_sout_bf16 = reinterpret_cast<__nv_bfloat16*>(p.d_sout);
                        bool ok_all = run_moe_proj_cublas(ctx, st, lay.gate, 0u, p.d_xrot, d_gate_bf16, active_cnt, e_chunk);
                        if (ok_all) {
                            if (lay.up.d_su != lay.gate.d_su) {
                                if (fused_bf16_gather_prep) {
                                    utq_prep_bf16_from_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                                        reinterpret_cast<const uint16_t*>(sub_xbf16), lay.up.d_su, p.d_eid,
                                        p.d_xrot, int(H), int(sub_slots), int(lay.up.su_shared), p.d_src_tok, E);
                                } else {
                                    utq_prep_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                                        reinterpret_cast<const float4*>(p.d_x_slots), lay.up.d_su, p.d_eid,
                                        p.d_xrot, int(H), int(sub_slots), int(lay.up.su_shared), E);
                                }
                            }
                            ok_all = run_moe_proj_cublas(ctx, st, lay.up, 1u, p.d_xrot, d_up_bf16, active_cnt, e_chunk);
                        }
                        if (ok_all) {
                            if (active_cnt > 0u && valid_slots > 0u) {
                                utq_swiglu_bf16_prep_kernel<<<dim3(I >> 7, (valid_slots + 3u) / 4u), 128, 0, st>>>(
                                    d_gate_bf16, d_up_bf16, lay.gate.d_srow, lay.up.d_srow, p.d_eid,
                                    lay.down.d_su, p.d_drot, valid_slots, I, E, lay.down.su_shared,
                                    act_mode, swiglu_limit, linear_beta);
                                ok_all = run_moe_proj_cublas(ctx, st, lay.down, 2u, p.d_drot, d_sout_bf16, active_cnt, e_chunk);
                            }
                        }
                        if (ok_all) {
                            sout_is_bf16 = true;
                            cublas_done = true;
                        } else if (lay.up.d_su != lay.gate.d_su) {
                            // Restore gate's rotated activations before full-chunk fused TC fallback.
                            if (fused_bf16_gather_prep) {
                                utq_prep_bf16_from_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                                    reinterpret_cast<const uint16_t*>(sub_xbf16), lay.gate.d_su, p.d_eid,
                                    p.d_xrot, int(H), int(sub_slots), int(lay.gate.su_shared), p.d_src_tok, E);
                            } else {
                                utq_prep_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                                    reinterpret_cast<const float4*>(p.d_x_slots), lay.gate.d_su, p.d_eid,
                                    p.d_xrot, int(H), int(sub_slots), int(lay.gate.su_shared), E);
                            }
                        }
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }

            if (!cublas_done) {
                if (!dispatch_prefill_bf16(st, lay.gate, p.d_xrot, p.d_tiles, max_tiles, p.d_gate, ctx->d_lut_bf16)) return -3;

                if (lay.up.d_su != lay.gate.d_su) {
                    if (fused_bf16_gather_prep) {
                        utq_prep_bf16_from_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                            reinterpret_cast<const uint16_t*>(sub_xbf16), lay.up.d_su, p.d_eid,
                            p.d_xrot, int(H), int(sub_slots), int(lay.up.su_shared), p.d_src_tok, E);
                    } else {
                        utq_prep_bf16_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                            reinterpret_cast<const float4*>(p.d_x_slots), lay.up.d_su, p.d_eid,
                            p.d_xrot, int(H), int(sub_slots), int(lay.up.su_shared), E);
                    }
                }
                if (!dispatch_prefill_bf16(st, lay.up, p.d_xrot, p.d_tiles, max_tiles, p.d_up, ctx->d_lut_bf16)) return -3;

                // 3. SwiGLU / SiTU-GLU
                const uint32_t act_n = sub_slots * I;
                utq_swiglu_kernel<<<(act_n + 255u) / 256u, 256, 0, st>>>(
                    p.d_gate, p.d_up, p.d_act, act_n, act_mode, swiglu_limit, linear_beta);

                // 4. Grouped Down BF16 Prep + Down BF16 TC
                utq_prep_bf16_su_kernel<<<dim3(I >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                    reinterpret_cast<const float4*>(p.d_act), lay.down.d_su, p.d_eid,
                    p.d_drot, int(I), int(sub_slots), int(lay.down.su_shared), E);
                if (!dispatch_prefill_bf16(st, lay.down, p.d_drot, p.d_tiles, max_tiles, p.d_sout, ctx->d_lut_bf16)) return -3;
            }
        } else if (eff_mode == UTQ_CUDA_MOE_PREFILL_FP8) {
            const size_t smem_h = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
            const size_t smem_i = static_cast<size_t>(I) * sizeof(__nv_bfloat16);
            if (sub_xbf16) {
                utq_prep_e4m3_from_bf16_su_kernel<<<sub_slots, 256, smem_h, st>>>(
                    reinterpret_cast<const uint16_t*>(sub_xbf16), H, lay.gate.d_su, p.d_eid,
                    reinterpret_cast<uint8_t*>(p.d_qi8), p.d_sblk, int(H), int(sub_slots),
                    int(lay.gate.su_shared), p.d_src_tok, E);
            } else {
                dim3 g_exp((H + 255u) / 256u, sub_slots);
                utq_gather_x_f32_kernel<<<g_exp, 256, 0, st>>>(sub_xf32, p.d_src_tok, p.d_x_slots, sub_slots, topk, H);
                utq_prep_e4m3_from_f32_su_kernel<<<sub_slots, 256, smem_h, st>>>(
                    reinterpret_cast<const float4*>(p.d_x_slots), lay.gate.d_su, p.d_eid,
                    reinterpret_cast<uint8_t*>(p.d_qi8), p.d_sblk, int(H), int(sub_slots),
                    int(lay.gate.su_shared), E);
            }
            if (!dispatch_prefill_fp8(st, lay.gate, reinterpret_cast<const uint8_t*>(p.d_qi8), p.d_sblk, p.d_tiles, max_tiles, p.d_gate, ctx->d_lut_e4m3)) return -3;
            if (lay.up.d_su != lay.gate.d_su) {
                if (sub_xbf16) {
                    utq_prep_e4m3_from_bf16_su_kernel<<<sub_slots, 256, smem_h, st>>>(
                        reinterpret_cast<const uint16_t*>(sub_xbf16), H, lay.up.d_su, p.d_eid,
                        reinterpret_cast<uint8_t*>(p.d_qi8), p.d_sblk, int(H), int(sub_slots),
                        int(lay.up.su_shared), p.d_src_tok, E);
                } else {
                    utq_prep_e4m3_from_f32_su_kernel<<<sub_slots, 256, smem_h, st>>>(
                        reinterpret_cast<const float4*>(p.d_x_slots), lay.up.d_su, p.d_eid,
                        reinterpret_cast<uint8_t*>(p.d_qi8), p.d_sblk, int(H), int(sub_slots),
                        int(lay.up.su_shared), E);
                }
            }
            if (!dispatch_prefill_fp8(st, lay.up, reinterpret_cast<const uint8_t*>(p.d_qi8), p.d_sblk, p.d_tiles, max_tiles, p.d_up, ctx->d_lut_e4m3)) return -3;
            const uint32_t act_n = sub_slots * I;
            utq_swiglu_kernel<<<(act_n + 255u) / 256u, 256, 0, st>>>(
                p.d_gate, p.d_up, p.d_act, act_n, act_mode, swiglu_limit, linear_beta);
            utq_prep_e4m3_from_f32_su_kernel<<<sub_slots, 256, smem_i, st>>>(
                reinterpret_cast<const float4*>(p.d_act), lay.down.d_su, p.d_eid,
                reinterpret_cast<uint8_t*>(p.d_dqi8), p.d_dsblk, int(I), int(sub_slots),
                int(lay.down.su_shared), E);
            if (!dispatch_prefill_fp8(st, lay.down, reinterpret_cast<const uint8_t*>(p.d_dqi8), p.d_dsblk, p.d_tiles, max_tiles, p.d_sout, ctx->d_lut_e4m3)) return -3;
        } else if (eff_mode == UTQ_CUDA_MOE_PREFILL_INT8) {
            dim3 g_exp((H + 255u) / 256u, sub_slots);
            if (sub_xf32) {
                utq_gather_x_f32_kernel<<<g_exp, 256, 0, st>>>(sub_xf32, p.d_src_tok, p.d_x_slots, sub_slots, topk, H);
            } else {
                utq_gather_x_bf16_to_f32_kernel<<<g_exp, 256, 0, st>>>(sub_xbf16, p.d_src_tok, p.d_x_slots, sub_slots, topk, H);
            }
            utq_prep_i8_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                reinterpret_cast<const float4*>(p.d_x_slots), lay.gate.d_su, p.d_eid,
                reinterpret_cast<char4*>(p.d_qi8), p.d_sblk, int(H), int(sub_slots), int(lay.gate.su_shared));
            if (!dispatch_prefill(st, lay.gate, p.d_qi8, p.d_sblk, p.d_tiles, max_tiles, p.d_gate, ctx->d_lut_i8)) return -3;

            if (lay.up.d_su != lay.gate.d_su) {
                utq_prep_i8_su_kernel<<<dim3(H >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                    reinterpret_cast<const float4*>(p.d_x_slots), lay.up.d_su, p.d_eid,
                    reinterpret_cast<char4*>(p.d_qi8), p.d_sblk, int(H), int(sub_slots), int(lay.up.su_shared));
            }
            if (!dispatch_prefill(st, lay.up, p.d_qi8, p.d_sblk, p.d_tiles, max_tiles, p.d_up, ctx->d_lut_i8)) return -3;

            // 3. SwiGLU / SiTU-GLU
            const uint32_t act_n = sub_slots * I;
            utq_swiglu_kernel<<<(act_n + 255u) / 256u, 256, 0, st>>>(
                p.d_gate, p.d_up, p.d_act, act_n, act_mode, swiglu_limit, linear_beta);

            // 4. Grouped Down INT8 Prep + Down INT8 TC
            utq_prep_i8_su_kernel<<<dim3(I >> 7, (sub_slots + 3u) / 4u), 128, 0, st>>>(
                reinterpret_cast<const float4*>(p.d_act), lay.down.d_su, p.d_eid,
                reinterpret_cast<char4*>(p.d_dqi8), p.d_dsblk, int(I), int(sub_slots), int(lay.down.su_shared));
            if (!dispatch_prefill(st, lay.down, p.d_dqi8, p.d_dsblk, p.d_tiles, max_tiles, p.d_sout, ctx->d_lut_i8)) return -3;
        } else {
            return -1;
        }

        // 5. Indexed deterministic reduce back to original token order (direct BF16 or FP32)
        if (sout_is_bf16) {
            const auto* d_sout_bf16 = reinterpret_cast<const __nv_bfloat16*>(p.d_sout);
            if (sub_ybf16 && topk == 8u && (eff_orig_h & 3u) == 0u &&
                (reinterpret_cast<uintptr_t>(sub_ybf16) & 3u) == 0u) {
                utq_moe_reduce_bf16_top8_kernel<<<dim3((eff_orig_h + 511u) / 512u, sub_tok), 128, 0, st>>>(
                    d_sout_bf16, lay.down.d_srow, sub_eids, sub_wts, p.d_smap, sub_ybf16, H, eff_orig_h, E);
            } else if (sub_ybf16) {
                utq_moe_reduce_bf16_in_bf16_kernel<<<dim3((eff_orig_h + 255u) / 256u, sub_tok), 256, 0, st>>>(
                    d_sout_bf16, lay.down.d_srow, sub_eids, sub_wts, p.d_smap, sub_ybf16, sub_tok, topk, H, eff_orig_h, E);
            } else {
                utq_moe_reduce_bf16_in_f32_kernel<<<dim3((H + 255u) / 256u, sub_tok), 256, 0, st>>>(
                    d_sout_bf16, lay.down.d_srow, sub_eids, sub_wts, p.d_smap, sub_y, sub_tok, topk, H, E);
            }
        } else if (sub_ybf16) {
            utq_moe_reduce_bf16_kernel<<<dim3((eff_orig_h + 255u) / 256u, sub_tok), 256, 0, st>>>(
                p.d_sout, sub_wts, nullptr, p.d_smap, sub_ybf16, sub_tok, topk, H, eff_orig_h, E);
        } else {
            utq_moe_reduce_kernel<<<dim3((H + 255u) / 256u, sub_tok), 256, 0, st>>>(
                p.d_sout, sub_wts, p.d_smap, sub_y, sub_tok, topk, H);
        }
    }
    return scope.finish();
}

extern "C" int utq_cuda_moe_forward_f32_ex(
    UtqCudaCtx* ctx, uint32_t layer_idx, const float* x_in,
    const uint32_t* expert_ids, const float* weights,
    uint32_t n_tokens, uint32_t topk, uint32_t execution_mode,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    float* y_out, double* out_gpu_us
) {
    if (!ctx || !x_in || !expert_ids || !weights || !y_out || n_tokens == 0u || topk == 0u) return -1;
    if (!valid_moe_exec_mode(execution_mode)) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    auto it = ctx->moe_layers.find(layer_idx);
    if (it == ctx->moe_layers.end() || !it->second.loaded) return -1;
    const uint32_t E = it->second.gate.E, H = it->second.gate.K, I = it->second.gate.N;
    if (uint64_t(n_tokens) > (UINT32_MAX / uint64_t(topk))) return -1;
    const uint32_t slots = n_tokens * topk;
    for (uint32_t s = 0u; s < slots; ++s) {
        if (expert_ids[s] >= E) return -3;
    }
    if (!ensure_host_io_scratch(ctx, n_tokens, slots, std::max(H, I))) return -2;
    HostIoScratch& hio = ctx->host_io;

    if (cudaMemcpy(hio.d_x_in, x_in, size_t(n_tokens) * H * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(hio.d_eid,  expert_ids, size_t(slots) * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(hio.d_wt,   weights,    size_t(slots) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return -2;
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (out_gpu_us) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0, nullptr);
    }
    int rc = run_moe_dev_impl(
        ctx, nullptr, layer_idx, hio.d_x_in, nullptr,
        hio.d_eid, hio.d_wt,
        n_tokens, topk, execution_mode, act_mode, swiglu_limit, linear_beta,
        hio.d_y_out, nullptr, 0u, /*allow_cublas=*/true);
    if (out_gpu_us) {
        cudaEventRecord(ev1, nullptr);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        *out_gpu_us = double(ms) * 1000.0;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    } else if (rc == 0) {
        if (cudaDeviceSynchronize() != cudaSuccess) rc = -4;
    }
    if (rc != 0) return rc;
    if (cudaMemcpy(y_out, hio.d_y_out, size_t(n_tokens) * H * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    return 0;
}

extern "C" int utq_cuda_moe_forward_f32(
    UtqCudaCtx* ctx, uint32_t layer_idx, const float* x_in,
    const uint32_t* expert_ids, const float* weights,
    uint32_t n_tokens, uint32_t topk, uint32_t execution_mode,
    uint32_t act_mode, float swiglu_limit, float* y_out, double* out_gpu_us
) {
    return utq_cuda_moe_forward_f32_ex(
        ctx, layer_idx, x_in, expert_ids, weights,
        n_tokens, topk, execution_mode, act_mode, swiglu_limit, 0.0f, y_out, out_gpu_us);
}

extern "C" int utq_cuda_moe_forward_dev_bf16(
    UtqCudaCtx* ctx, void* cuda_stream, uint32_t layer_idx,
    const uint16_t* d_x_bf16, const uint32_t* d_expert_ids, const float* d_weights,
    uint32_t n_tokens, uint32_t topk, uint32_t execution_mode,
    uint32_t act_mode, float swiglu_limit, float linear_beta, float* d_y_f32
) {
    if (!ctx || !d_x_bf16 || !d_expert_ids || !d_weights || !d_y_f32 || n_tokens == 0u || topk == 0u) return -1;
    if (!valid_moe_exec_mode(execution_mode)) return -1;
    if ((reinterpret_cast<uintptr_t>(d_x_bf16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_expert_ids) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_weights) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_y_f32) & 3u) != 0u) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    return run_moe_dev_impl(
        ctx, static_cast<cudaStream_t>(cuda_stream), layer_idx,
        nullptr, reinterpret_cast<const __nv_bfloat16*>(d_x_bf16),
        d_expert_ids, d_weights,
        n_tokens, topk, execution_mode, act_mode, swiglu_limit, linear_beta, d_y_f32);
}

extern "C" int utq_cuda_moe_forward_dev_bf16_io(
    UtqCudaCtx* ctx, void* cuda_stream, uint32_t layer_idx,
    const uint16_t* d_x_bf16, const uint32_t* d_expert_ids, const float* d_weights,
    uint32_t n_tokens, uint32_t topk, uint32_t execution_mode,
    uint32_t act_mode, float swiglu_limit, float linear_beta,
    uint32_t orig_hidden, uint16_t* d_y_bf16
) {
    if (!ctx || !d_x_bf16 || !d_expert_ids || !d_weights || !d_y_bf16 ||
        n_tokens == 0u || topk == 0u || orig_hidden == 0u) return -1;
    if (!valid_moe_exec_mode(execution_mode)) return -1;
    if ((reinterpret_cast<uintptr_t>(d_x_bf16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_expert_ids) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_weights) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_y_bf16) & 1u) != 0u) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    return run_moe_dev_impl(
        ctx, static_cast<cudaStream_t>(cuda_stream), layer_idx,
        nullptr, reinterpret_cast<const __nv_bfloat16*>(d_x_bf16),
        d_expert_ids, d_weights,
        n_tokens, topk, execution_mode, act_mode, swiglu_limit, linear_beta,
        nullptr, d_y_bf16, orig_hidden, /*allow_cublas=*/true);
}

static int select_dense_decode_sk(const UtqCudaCtx* ctx, uint32_t N, uint32_t K, uint32_t n_tokens) {
    const uint32_t n_cb = K >> 3;
    const uint32_t max_single_sk = std::min(DENSE_DECODE_SK, std::max(1u, n_cb));
    if (ctx->decode_sk_override >= 1u) {
        return int(std::max(1u, std::min(ctx->decode_sk_override, max_single_sk)));
    }
    if (n_tokens == 1u) {
        // Preserve exact pre-Option-B single-token Split-K reduction order across all GPU models.
        return int(max_single_sk);
    }
    const uint32_t n_cta_x  = N >> 5;
    const uint32_t max_k_sk = std::max(1u, std::min(DENSE_DECODE_SK, n_cb >> 4));
    const uint32_t target_blocks = static_cast<uint32_t>(std::max(1, ctx->sm_count)) * 8u;
    if (n_cta_x >= target_blocks || max_k_sk <= 1u) return 1;
    const uint32_t sk = (target_blocks + n_cta_x - 1u) / std::max(1u, n_cta_x);
    return int(std::max(1u, std::min(sk, max_k_sk)));
}

static int run_dense_dev_impl(
    UtqCudaCtx* ctx, cudaStream_t st, int proj_handle,
    const float* d_x_f32, const uint16_t* d_x_bf16,
    uint32_t n_tokens, uint32_t execution_mode, float* d_y_f32
) {
    if (!ctx || proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size() ||
        (!d_x_f32 && !d_x_bf16) || !d_y_f32 || n_tokens == 0u ||
        !valid_dense_exec_mode(execution_mode)) {
        return -1;
    }
    if ((d_x_bf16 && (reinterpret_cast<uintptr_t>(d_x_bf16) & 1u) != 0u) ||
        (d_x_f32  && (reinterpret_cast<uintptr_t>(d_x_f32) & 15u) != 0u) ||
        (reinterpret_cast<uintptr_t>(d_y_f32) & 3u) != 0u) {
        return -1;
    }
    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    const int cap_state = stream_is_capturing(st);
    if (cap_state < 0) return -1;
    const bool capturing = (cap_state != 0);

    DenseScratch& ds = ctx->dense_lane(pr.shared_dense);
    const bool need_i8 = execution_mode == UTQ_CUDA_DENSE_PREFILL_INT8;
    if (int rc = ensure_dense_scratch(ds, pr.K, pr.N, need_i8, capturing)) return rc;
    ScratchScope ds_scope{ds.fence, st, capturing};
    if (int rc = ds_scope.enter()) return rc;
    if (execution_mode == UTQ_EXEC_DECODE) {
        const int sk = select_dense_decode_sk(ctx, pr.N, pr.K, n_tokens);
        // When split_k == 1, d_part is unused so up to DEC_DENSE_CHUNK_TOK tokens can be prepped
        // and dispatched in B_TOK chunks even on N > 32768 vocab heads. When split_k > 1, cap
        // per-launch b_cur by dense_dec_chunk_for_n(pr.N) so sk * b_cur * N <= ds.cap_part_floats.
        const uint32_t dec_chunk = (sk <= 1) ? DEC_DENSE_CHUNK_TOK : dense_dec_chunk_for_n(pr.N);
        const uint32_t max_b_tok = std::min<uint32_t>(DENSE_DECODE_MAX_BTOK, dec_chunk);
        for (uint32_t tok0 = 0u; tok0 < n_tokens; tok0 += dec_chunk) {
            const uint32_t sub_tok = std::min(dec_chunk, n_tokens - tok0);
            if (d_x_f32) {
                utq_prep_bf16_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                    reinterpret_cast<const float4*>(d_x_f32 + static_cast<size_t>(tok0) * pr.K),
                    pr.d_su, nullptr, ds.d_xrot, int(pr.K), int(sub_tok), 1);
            } else {
                utq_prep_bf16_from_bf16_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                    d_x_bf16 + static_cast<size_t>(tok0) * pr.K,
                    pr.d_su, nullptr, ds.d_xrot, int(pr.K), int(sub_tok), 1);
            }
            for (uint32_t b0 = 0u; b0 < sub_tok; b0 += max_b_tok) {
                const uint32_t b_cur = std::min(max_b_tok, sub_tok - b0);
                if (!dispatch_decode(st, pr,
                                     ds.d_xrot + static_cast<size_t>(b0) * pr.K,
                                     ds.d_dense_eid_zero, ds.d_part,
                                     d_y_f32 + static_cast<size_t>(tok0 + b0) * pr.N,
                                     ctx->d_lut_f16, 1, int(b_cur), sk)) {
                    return ds_scope.finish(-3);
                }
            }
        }
        return ds_scope.finish(0);
    }

    const uint32_t chunk_tok = PRE_DENSE_CHUNK_TOK;
    for (uint32_t tok0 = 0u; tok0 < n_tokens; tok0 += chunk_tok) {
        const uint32_t sub_tok = std::min(chunk_tok, n_tokens - tok0);
        const uint32_t n_tiles = (sub_tok + 31u) / 32u;
        const float*    sub_xf32  = d_x_f32  ? (d_x_f32  + static_cast<size_t>(tok0) * pr.K) : nullptr;
        const uint16_t* sub_xbf16 = d_x_bf16 ? (d_x_bf16 + static_cast<size_t>(tok0) * pr.K) : nullptr;
        float*          sub_y     = d_y_f32  + static_cast<size_t>(tok0) * pr.N;

        utq_fill_dense_tiles_kernel<<<(n_tiles + 255u) / 256u, 256, 0, st>>>(ds.d_tiles, sub_tok, n_tiles);

        if (execution_mode == UTQ_CUDA_DENSE_PREFILL_INT8) {
            // Opt-in INT8 Tensor Core prefill
            const float* x_src = sub_xf32;
            if (!x_src) {
                utq_gather_x_bf16_to_f32_kernel<<<dim3((pr.K + 255u) / 256u, sub_tok), 256, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(sub_xbf16), nullptr, ds.d_x_slots, sub_tok, 1u, pr.K);
                x_src = ds.d_x_slots;
            }
            utq_prep_i8_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                reinterpret_cast<const float4*>(x_src), pr.d_su, nullptr,
                reinterpret_cast<char4*>(ds.d_qi8), ds.d_sblk, int(pr.K), int(sub_tok), 1);
            if (!dispatch_prefill(st, pr, ds.d_qi8, ds.d_sblk, ds.d_tiles, n_tiles, sub_y, ctx->d_lut_i8)) {
                return -3;
            }
            continue;
        }

        // Default dense prefill: zero-drift BF16 Tensor Core (`m16n8k16`, exact BF16 LUT!)
        if (sub_xf32) {
            utq_prep_bf16_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                reinterpret_cast<const float4*>(sub_xf32), pr.d_su, nullptr,
                ds.d_xrot, int(pr.K), int(sub_tok), 1);
        } else {
            utq_prep_bf16_from_bf16_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                sub_xbf16, pr.d_su, nullptr,
                ds.d_xrot, int(pr.K), int(sub_tok), 1);
        }
        if (!dispatch_prefill_bf16(st, pr, ds.d_xrot, ds.d_tiles, n_tiles, sub_y, ctx->d_lut_bf16)) {
            return ds_scope.finish(-3);
        }
    }
    return ds_scope.finish(0);
}

extern "C" int utq_cuda_dense_forward_dev_f32(
    UtqCudaCtx* ctx, void* cuda_stream, int proj_handle,
    const float* d_x_f32, uint32_t n_tokens, uint32_t execution_mode, float* d_y_f32
) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    return run_dense_dev_impl(
        ctx, static_cast<cudaStream_t>(cuda_stream), proj_handle,
        d_x_f32, nullptr, n_tokens, execution_mode, d_y_f32);
}

extern "C" int utq_cuda_dense_forward_dev_bf16(
    UtqCudaCtx* ctx, void* cuda_stream, int proj_handle,
    const uint16_t* d_x_bf16, uint32_t n_tokens, uint32_t execution_mode, float* d_y_f32
) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    return run_dense_dev_impl(
        ctx, static_cast<cudaStream_t>(cuda_stream), proj_handle,
        nullptr, d_x_bf16, n_tokens, execution_mode, d_y_f32);
}

extern "C" int utq_cuda_dense_forward_f32(
    UtqCudaCtx* ctx, int proj_handle, const float* x_in,
    uint32_t n_tokens, uint32_t execution_mode, float* y_out, double* out_gpu_us
) {
    if (!ctx || !x_in || !y_out || n_tokens == 0u || !valid_dense_exec_mode(execution_mode)) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size()) {
        return -1;
    }
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    if (!ensure_host_io_scratch(ctx, n_tokens, 0u, std::max(pr.K, pr.N))) return -2;
    HostIoScratch& hio = ctx->host_io;

    if (cudaMemcpy(hio.d_x_in, x_in, size_t(n_tokens) * pr.K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return -2;
    }
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (out_gpu_us) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0, nullptr);
    }
    int rc = run_dense_dev_impl(ctx, nullptr, proj_handle, hio.d_x_in, nullptr, n_tokens, execution_mode, hio.d_y_out);
    if (out_gpu_us) {
        cudaEventRecord(ev1, nullptr);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        *out_gpu_us = double(ms) * 1000.0;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    } else if (rc == 0) {
        if (cudaDeviceSynchronize() != cudaSuccess) rc = -4;
    }
    if (rc != 0) return rc;
    if (cudaMemcpy(y_out, hio.d_y_out, size_t(n_tokens) * pr.N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    return 0;
}

static uint32_t choose_dense_decode_sk(
    int sm_count, uint32_t decode_sk_override,
    uint32_t total_n_rt, uint32_t K, uint32_t b_cur, size_t cap_part_floats,
    bool force_scalar = false
) {
    const bool     use_tc   = (!force_scalar) && (b_cur >= 3u);
    const uint32_t n_cta_x  = use_tc ? total_n_rt : ((total_n_rt + 1u) >> 1);
    const uint32_t n_cb     = K >> 3;
    const uint32_t min_cb   = use_tc ? 64u : 128u; // >= 8 K=16 pairs/warp (TC) or >= 16 cb/warp (8w RPT=2)
    const uint32_t max_sk_k = std::max(1u, n_cb / min_cb);
    const uint64_t total_N  = uint64_t(total_n_rt) * 32ull;
    const uint64_t plane    = uint64_t(b_cur) * total_N;
    const uint32_t max_sk_b = (plane > 0ull)
        ? static_cast<uint32_t>(std::min<uint64_t>(DENSE_ROOFLINE_MAX_SK, cap_part_floats / plane))
        : 1u;
    const uint32_t max_sk = std::max(1u, std::min<uint32_t>(DENSE_ROOFLINE_MAX_SK, std::min(max_sk_k, max_sk_b)));
    if (max_sk <= 1u || n_cta_x == 0u) return 1u;

    if (decode_sk_override >= 1u) {
        return std::min(decode_sk_override, max_sk);
    }

    // Wide scalar grids already offer 24 warps/SM at three CTAs per SM.
    // Avoid an extra split (and the reduction when SK reaches one) for these projections.
    const uint32_t sms = static_cast<uint32_t>(std::max(1, sm_count));
    const bool wide = b_cur <= 2u && K >= 4096u && n_cta_x * 2u >= 3u * sms;
    const uint32_t target_blocks = sms * (wide ? 3u : 4u);
    if (n_cta_x >= target_blocks) return 1u;
    const uint32_t need = (target_blocks + n_cta_x - 1u) / n_cta_x;
    return std::max(1u, std::min(need, max_sk));
}

// Bound redundant transforms on vocabulary heads and dynamic SMEM to 16 KiB per CTA.
static bool fuse_dense_m1_prep(uint32_t tokens, uint32_t K, uint32_t row_tiles) {
    return tokens == 1u && K <= 8192u && row_tiles <= 1536u;
}

extern "C" int utq_cuda_dense_same_su(const UtqCudaCtx* ctx, int handle_a, int handle_b) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (handle_a < 0 || size_t(handle_a) >= ctx->dense_projs.size() ||
        handle_b < 0 || size_t(handle_b) >= ctx->dense_projs.size()) {
        return -1;
    }
    const CudaProj& pa = ctx->dense_projs[size_t(handle_a)];
    const CudaProj& pb = ctx->dense_projs[size_t(handle_b)];
    return (pa.K == pb.K && pa.d_su == pb.d_su) ? 1 : 0;
}

extern "C" int utq_cuda_prep_dense_bf16(
    UtqCudaCtx* ctx, void* cuda_stream, int proj_handle,
    const uint16_t* d_x_bf16, uint32_t orig_k, uint32_t n_tokens,
    uint16_t* d_x_rot_bf16
) {
    if (!ctx || !d_x_bf16 || !d_x_rot_bf16 || orig_k == 0u || n_tokens == 0u) return -1;
    if ((reinterpret_cast<uintptr_t>(d_x_bf16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_x_rot_bf16) & 3u) != 0u) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size()) return -1;
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    if (orig_k > pr.K) return -1;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const uint32_t total_warps = n_tokens * (pr.K >> 7);
    const uint32_t n_blocks    = (total_warps + 3u) >> 2;
    utq_prep_dense_bf16_kernel<<<n_blocks, 128, 0, st>>>(
        d_x_bf16, pr.d_su, reinterpret_cast<__nv_bfloat16*>(d_x_rot_bf16),
        orig_k, pr.K, n_tokens);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

extern "C" int utq_cuda_dequant_dense_bf16(
    UtqCudaCtx* ctx, void* cuda_stream, int proj_handle,
    uint32_t row_start, uint32_t row_count, uint32_t apply_srow,
    uint16_t* d_w_bf16
) {
    if (!ctx || !d_w_bf16 || row_count == 0u || (row_start & 31u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_w_bf16) & 15u) != 0u) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size()) return -1;
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    if (uint64_t(row_start) + uint64_t(row_count) > uint64_t(pr.N)) return -1;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    if (!dispatch_dequant_dense_bf16(st, pr, row_start >> 5, row_count, apply_srow, d_w_bf16, ctx->d_lut_i8)) {
        return -3;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

extern "C" int utq_cuda_dequant_trellis_to_bf16(
    UtqCudaCtx* ctx, void* cuda_stream,
    const uint32_t* d_trellis_u32, const float* d_srow_f32, const uint32_t* d_su_u32,
    uint32_t cb_id, uint32_t rate_x2,
    uint32_t pad_n, uint32_t pad_k, uint32_t orig_n, uint32_t orig_k,
    uint16_t* d_out_bf16
) {
    if (!ctx || !d_trellis_u32 || !d_srow_f32 || !d_su_u32 || !d_out_bf16) return -1;
    if ((reinterpret_cast<uintptr_t>(d_trellis_u32) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_srow_f32) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_su_u32) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_out_bf16) & 1u) != 0u) {
        return -1;
    }
    if (pad_n < 32u || (pad_n & 31u) != 0u || pad_k < 128u || (pad_k & 127u) != 0u) return -1;
    if (orig_n == 0u || orig_n > pad_n || orig_k == 0u || orig_k > pad_k) return -1;
    const bool valid_pair = (cb_id == 0u && rate_x2 >= 2u && rate_x2 <= 7u) ||
                            ((cb_id == 1u || cb_id == 2u) && rate_x2 >= 8u && rate_x2 <= 16u);
    if (!valid_pair) return -1;
    const uint64_t grid_x64 = (uint64_t(orig_n) * uint64_t(pad_k >> 7) + 3ull) >> 2;
    if (grid_x64 == 0ull || grid_x64 > 0x7FFFFFFFull) return -1;
    const uint32_t grid_x = static_cast<uint32_t>(grid_x64);

    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    bool ok = false;
    switch (cb_id) {
        case 0: ok = dispatch_dequant_canonical_bf16_cb<0>(st, rate_x2, grid_x, d_trellis_u32, d_srow_f32, d_su_u32, ctx->d_lut_i8[0], d_out_bf16, pad_n, pad_k, orig_n, orig_k); break;
        case 1: ok = dispatch_dequant_canonical_bf16_cb<1>(st, rate_x2, grid_x, d_trellis_u32, d_srow_f32, d_su_u32, ctx->d_lut_i8[1], d_out_bf16, pad_n, pad_k, orig_n, orig_k); break;
        case 2: ok = dispatch_dequant_canonical_bf16_cb<2>(st, rate_x2, grid_x, d_trellis_u32, d_srow_f32, d_su_u32, ctx->d_lut_i8[2], d_out_bf16, pad_n, pad_k, orig_n, orig_k); break;
        default: ok = false; break;
    }
    if (!ok) return -3;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

extern "C" int utq_cuda_dense_multi_decode_dev_bf16_ex(
    UtqCudaCtx* ctx, void* cuda_stream,
    const int* proj_handles, const uint32_t* col_offsets, const uint32_t* orig_ns,
    uint32_t num_projs,
    const uint16_t* d_x_bf16, uint32_t orig_k, uint32_t n_tokens,
    uint32_t out_stride, uint16_t* d_y_bf16,
    uint32_t exact_solo_order
) {
    if (!ctx || !proj_handles || !col_offsets || !orig_ns || !d_x_bf16 || !d_y_bf16 ||
        num_projs == 0u || orig_k == 0u || n_tokens == 0u || out_stride == 0u) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(d_x_bf16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_y_bf16) & 1u) != 0u) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;

    const int first = proj_handles[0];
    if (first < 0 || size_t(first) >= ctx->dense_projs.size()) return -1;
    const bool shared = ctx->dense_projs[size_t(first)].shared_dense;
    DenseScratch& ds = ctx->dense_lane(shared);
    if (!ds.d_xrot) return -2;

    for (uint32_t i = 0u; i < num_projs; ++i) {
        const int h = proj_handles[i];
        if (h < 0 || size_t(h) >= ctx->dense_projs.size()) return -1;
        const CudaProj& pr = ctx->dense_projs[size_t(h)];
        if (pr.shared_dense != shared) return -1;
        if (orig_k > pr.K || pr.K > ds.cap_K) return -2;
        if (orig_ns[i] > pr.N) return -1;
        if (uint64_t(col_offsets[i]) + uint64_t(orig_ns[i]) > uint64_t(out_stride)) return -1;
    }

    // Reject overlapping input/output ranges across the full call (multi-chunk & multi-projection safe).
    const uintptr_t x_lo = reinterpret_cast<uintptr_t>(d_x_bf16);
    const uintptr_t y_lo = reinterpret_cast<uintptr_t>(d_y_bf16);
    const uint64_t x_elems = uint64_t(n_tokens) * uint64_t(orig_k);
    const uint64_t y_elems = uint64_t(n_tokens) * uint64_t(out_stride);
    if (x_elems > (UINTPTR_MAX - x_lo) / sizeof(uint16_t) ||
        y_elems > (UINTPTR_MAX - y_lo) / sizeof(uint16_t)) {
        return -1;
    }
    const uintptr_t x_hi = x_lo + static_cast<uintptr_t>(x_elems * sizeof(uint16_t));
    const uintptr_t y_hi = y_lo + static_cast<uintptr_t>(y_elems * sizeof(uint16_t));
    if ((x_lo < y_hi) && (y_lo < x_hi)) return -1;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const int cap_state = stream_is_capturing(st);
    if (cap_state < 0) return -1;
    const bool capturing = (cap_state != 0);
    ScratchScope ds_scope{ds.fence, st, capturing};
    const int sync_rc = ds_scope.enter();
    if (sync_rc != 0) return sync_rc;
    const bool solo_exact = (exact_solo_order != 0u);

    for (uint32_t tok0 = 0u; tok0 < n_tokens; tok0 += DEC_DENSE_CHUNK_TOK) {
        const uint32_t chunk_tok = std::min(DEC_DENSE_CHUNK_TOK, n_tokens - tok0);
        const uint16_t* sub_x    = d_x_bf16 + static_cast<size_t>(tok0) * orig_k;
        uint16_t*       sub_y    = d_y_bf16 + static_cast<size_t>(tok0) * out_stride;

        const uint32_t* last_su = nullptr;
        uint32_t last_k = 0u;

        uint32_t i = 0u;
        while (i < num_projs) {
            const CudaProj& p0 = ctx->dense_projs[size_t(proj_handles[i])];

            // Greedily fuse up to MAX_PROJS consecutive projections with matching (cb, rate, K, s_u).
            UtqFusedDenseDesc desc{};
            desc.K          = p0.K;
            desc.out_stride = out_stride;
            uint32_t rt_acc = 0u;
            uint32_t cnt    = 0u;
            uint32_t j      = i;
            while (j < num_projs && cnt < UtqFusedDenseDesc::MAX_PROJS) {
                const CudaProj& pj = ctx->dense_projs[size_t(proj_handles[j])];
                if (pj.cb_id != p0.cb_id || pj.rate_x2 != p0.rate_x2 || pj.K != p0.K || pj.d_su != p0.d_su) {
                    break;
                }
                const uint32_t active_rt = (orig_ns[j] + 31u) >> 5;
                if (active_rt > 0u) {
                    rt_acc += active_rt;
                    desc.words[cnt]   = pj.d_words;
                    desc.s_row[cnt]   = pj.d_srow;
                    desc.rt_end[cnt]  = rt_acc;
                    desc.col_off[cnt] = col_offsets[j];
                    desc.orig_n[cnt]  = orig_ns[j];
                    ++cnt;
                }
                ++j;
            }
            desc.num_projs  = cnt;
            desc.total_n_rt = rt_acc;
            i = j;

            if (cnt == 0u || rt_acc == 0u) continue;

            const bool fuse_m1 = fuse_dense_m1_prep(chunk_tok, p0.K, rt_acc);
            const bool fuse_tc = (
                !solo_exact && chunk_tok >= 3u && chunk_tok <= 8u
                && uint64_t(chunk_tok) * uint64_t(p0.K) <= 2048ull
                && rt_acc <= 128u
            );
            const bool fuse_prep = fuse_m1 || fuse_tc;
            if (!fuse_prep && (p0.d_su != last_su || p0.K != last_k)) {
                const uint32_t total_warps = chunk_tok * (p0.K >> 7);
                const uint32_t n_blocks    = (total_warps + 3u) >> 2;
                utq_prep_dense_bf16_kernel<<<n_blocks, 128, 0, st>>>(
                    sub_x, p0.d_su, ds.d_xrot, orig_k, p0.K, chunk_tok);
                last_su = p0.d_su;
                last_k  = p0.K;
            }

            if (solo_exact) {
                const uint32_t sk1 = choose_dense_decode_sk(
                    ctx->sm_count, ctx->decode_sk_override,
                    desc.total_n_rt, desc.K, 1u, ds.cap_part_floats, true);
                const uint64_t total_N = uint64_t(desc.total_n_rt) * 32ull;
                uint32_t max_b = 8u;
                if (sk1 > 1u && total_N > 0ull) {
                    const uint64_t fit = ds.cap_part_floats / (uint64_t(sk1) * total_N);
                    if (fit < max_b) {
                        if (fit >= 4ull) max_b = 4u;
                        else if (fit >= 2ull) max_b = 2u;
                        else max_b = 1u;
                    }
                }
                for (uint32_t b0 = 0u; b0 < chunk_tok; ) {
                    const uint32_t rem   = chunk_tok - b0;
                    const uint32_t b_cur = (rem >= max_b) ? max_b : rem;
                    if (!dispatch_dense_decode_bf16(
                            st, p0.cb_id, p0.rate_x2, desc,
                            ds.d_xrot + static_cast<size_t>(b0) * desc.K,
                            ds.d_part,
                            sub_y + static_cast<size_t>(b0) * out_stride,
                            ctx->d_lut_i8, ctx->d_lut_bf16, int(b_cur), int(sk1),
                            fuse_prep ? (sub_x + static_cast<size_t>(b0) * orig_k) : nullptr,
                            fuse_prep ? p0.d_su : nullptr,
                            fuse_prep ? orig_k : 0u,
                            true)) {
                        return -3;
                    }
                    b0 += b_cur;
                }
            } else {
                for (uint32_t b0 = 0u; b0 < chunk_tok; ) {
                    const uint32_t rem   = chunk_tok - b0;
                    const uint32_t b_cur = (rem >= 32u) ? 32u : rem;
                    const uint32_t sk    = choose_dense_decode_sk(
                        ctx->sm_count, ctx->decode_sk_override,
                        desc.total_n_rt, desc.K, b_cur, ds.cap_part_floats, false);
                    if (!dispatch_dense_decode_bf16(
                            st, p0.cb_id, p0.rate_x2, desc,
                            ds.d_xrot + static_cast<size_t>(b0) * desc.K,
                            ds.d_part,
                            sub_y + static_cast<size_t>(b0) * out_stride,
                            ctx->d_lut_i8, ctx->d_lut_bf16, int(b_cur), int(sk),
                            fuse_prep ? (sub_x + static_cast<size_t>(b0) * orig_k) : nullptr,
                            fuse_prep ? p0.d_su : nullptr,
                            fuse_prep ? orig_k : 0u,
                            false)) {
                        return -3;
                    }
                    b0 += b_cur;
                }
            }
        }
    }
    return ds_scope.finish(0);
}

extern "C" int utq_cuda_dense_multi_decode_dev_bf16(
    UtqCudaCtx* ctx, void* cuda_stream,
    const int* proj_handles, const uint32_t* col_offsets, const uint32_t* orig_ns,
    uint32_t num_projs,
    const uint16_t* d_x_bf16, uint32_t orig_k, uint32_t n_tokens,
    uint32_t out_stride, uint16_t* d_y_bf16
) {
    return utq_cuda_dense_multi_decode_dev_bf16_ex(
        ctx, cuda_stream, proj_handles, col_offsets, orig_ns, num_projs,
        d_x_bf16, orig_k, n_tokens, out_stride, d_y_bf16, 0u);
}

extern "C" int utq_cuda_embed_lookup_bf16(
    UtqCudaCtx* ctx, void* cuda_stream, int proj_handle,
    const void* d_ids, uint32_t id_is_i64, uint32_t n_tokens,
    uint32_t orig_v, uint32_t orig_k, uint16_t* d_out_bf16
) {
    if (!ctx) return -1;
    if (n_tokens == 0u) return 0;
    if (!d_ids || !d_out_bf16) return -1;
    const uintptr_t id_align_mask = (id_is_i64 != 0u) ? 7u : 3u;
    if ((reinterpret_cast<uintptr_t>(d_ids) & id_align_mask) != 0u ||
        (reinterpret_cast<uintptr_t>(d_out_bf16) & 1u) != 0u) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size()) return -1;
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;

    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    const uint32_t eff_orig_v = (orig_v > 0u) ? orig_v : pr.orig_N;
    const uint32_t eff_orig_k = (orig_k > 0u) ? orig_k : pr.orig_K;
    if (eff_orig_v == 0u || eff_orig_v > pr.N || eff_orig_k == 0u || eff_orig_k > pr.K) return -1;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const uint32_t n_b128 = pr.K >> 7;
    if (n_b128 == 0u) return -1;
    // Chunk tokens so `chunk * n_b128` strictly fits uint32_t (zero global_warp overflow on giant batches).
    const uint32_t max_chunk = std::max<uint32_t>(1u, std::min<uint32_t>(65536u, 0x7FFFFFFFu / n_b128));
    const size_t id_stride = (id_is_i64 != 0u) ? sizeof(int64_t) : sizeof(int32_t);
    for (uint32_t tok0 = 0u; tok0 < n_tokens; tok0 += max_chunk) {
        const uint32_t cur_tok = std::min(max_chunk, n_tokens - tok0);
        const void* sub_ids    = static_cast<const uint8_t*>(d_ids) + static_cast<size_t>(tok0) * id_stride;
        uint16_t*   sub_out    = d_out_bf16 + static_cast<size_t>(tok0) * eff_orig_k;
        if (!dispatch_embed_lookup_bf16(
                st, pr, sub_ids, id_is_i64 ? 1u : 0u, cur_tok, eff_orig_v, eff_orig_k, sub_out, ctx->d_lut_i8)) {
            return -3;
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

// ============================================================================
// External Runtime Helpers (residual add, scratch pre-warm, dense bundles)
// ============================================================================
static __global__ void __launch_bounds__(256) utq_add_bf16_into_f32_kernel(
    const __nv_bfloat16* __restrict__ add_bf16, float* __restrict__ dst_f32, uint64_t n
) {
    const uint64_t i = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    if (i < n) dst_f32[i] += __bfloat162float(add_bf16[i]);
}

static __global__ void __launch_bounds__(256) utq_add_bf16_into_bf16_kernel(
    const __nv_bfloat16* __restrict__ add_bf16, __nv_bfloat16* __restrict__ dst_bf16, uint64_t n
) {
    const uint64_t i = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    if (i < n) {
        dst_bf16[i] = __float2bfloat16_rn(__bfloat162float(dst_bf16[i]) + __bfloat162float(add_bf16[i]));
    }
}

extern "C" int utq_cuda_add_bf16_into_dev(
    void* cuda_stream, const uint16_t* d_add_bf16, void* d_dst, uint32_t dst_is_bf16, uint64_t n
) {
    if (!d_add_bf16 || !d_dst) return -1;
    if (n == 0ull) return 0;
    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const uint32_t blocks = uint32_t((n + 255ull) / 256ull);
    if (dst_is_bf16) {
        utq_add_bf16_into_bf16_kernel<<<blocks, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_add_bf16),
            reinterpret_cast<__nv_bfloat16*>(d_dst), n);
    } else {
        utq_add_bf16_into_f32_kernel<<<blocks, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_add_bf16),
            reinterpret_cast<float*>(d_dst), n);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

extern "C" int utq_cuda_warm_decode_scratch(
    UtqCudaCtx* ctx, uint32_t max_tokens, uint32_t topk, uint32_t H, uint32_t I
) {
    if (!ctx || max_tokens == 0u || topk == 0u || H == 0u || I == 0u) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    const size_t min_slots = size_t(max_tokens) * size_t(topk);
    int rc = ensure_dec_scratch(ctx, min_slots, H, I, false);
    if (rc != 0) return rc;
    size_t max_E = 1u;
    for (const auto& kv : ctx->moe_layers) {
        if (kv.second.loaded) max_E = std::max<size_t>(max_E, kv.second.gate.E);
    }
    const size_t pre_slots = std::max<size_t>(PRE_CHUNK_SLOTS, min_slots);
    return ensure_pre_scratch(ctx, pre_slots, H, I, max_E, false, ctx->fp8_mma_compiled, false);
}

extern "C" int utq_cuda_has_layer(const UtqCudaCtx* ctx, uint32_t layer_idx) {
    if (!ctx) return 0;
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->moe_layers.find(layer_idx);
    return (it != ctx->moe_layers.end() && it->second.loaded) ? 1 : 0;
}

static bool finalize_dense_bundle_scratch(
    UtqCudaCtx* ctx, DenseScratch& ds, size_t max_K, size_t max_N, size_t max_prefill_N,
    char* err_buf, size_t err_cap
) {
    if (max_K == 0u || max_N == 0u) return true;
    if (ds.fence.graph_captured) {
        set_err(err_buf, err_cap, "Cannot grow DenseScratch after CUDA Graph capture");
        return false;
    }
    if (ensure_dense_scratch(ds, max_K, max_N, false, false) != 0) {
        set_err(err_buf, err_cap, "Failed pre-allocating DenseScratch base buffers");
        return false;
    }
    const size_t eff_K = std::max(max_K, ds.cap_K);
    constexpr size_t FP8_DENSE_MAX_TOK = 2048u;
    const size_t need_y = std::max<size_t>(size_t(2048u) * 8192u,
                          std::max<size_t>(size_t(PRE_DENSE_CHUNK_TOK) * std::max<size_t>(max_prefill_N, 1u),
                                           size_t(16u) * max_N));
    if (!ds.d_y_tmp || need_y > ds.cap_y_floats) {
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_y_tmp), need_y * sizeof(float))) {
            set_err(err_buf, err_cap, "Failed allocating DenseScratch d_y_tmp");
            return false;
        }
        ds.cap_y_floats = need_y;
    }
    if (!ds.d_xe4m3 || eff_K > ds.cap_fp8_K || ds.cap_fp8_tok < FP8_DENSE_MAX_TOK) {
        const size_t new_K = std::max(eff_K, ds.cap_fp8_K);
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_xe4m3), FP8_DENSE_MAX_TOK * new_K * sizeof(uint8_t)) ||
            !realloc_buf(reinterpret_cast<void**>(&ds.d_xsc),   FP8_DENSE_MAX_TOK * sizeof(float))) {
            set_err(err_buf, err_cap, "Failed allocating DenseScratch FP8 buffers");
            return false;
        }
        ds.cap_fp8_K = new_K;
        ds.cap_fp8_tok = FP8_DENSE_MAX_TOK;
    }
    if (!ds.d_tiles || ds.cap_tiles < 64u) {
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_tiles), size_t(64u) * sizeof(UtqExpertTile))) {
            set_err(err_buf, err_cap, "Failed allocating DenseScratch d_tiles(64)");
            return false;
        }
        ds.cap_tiles = 64u;
    }
    // Keep the shared FP8 staging capacity, including when BF16 strips are smaller.
    const size_t weight_elems = std::max(size_t(32768u) * 1280u, ctx->dense_strip_elems);
    if (!ds.d_w_bf16 || ds.cap_w_elems < weight_elems) {
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_w_bf16), weight_elems * sizeof(uint16_t))) {
            set_err(err_buf, err_cap, "Failed allocating DenseScratch d_w_bf16");
            return false;
        }
        ds.cap_w_elems = weight_elems;
    }
    const size_t need_xrot = size_t(2048u) * eff_K;
    if (ds.cap_xrot_elems < need_xrot) {
        if (!realloc_buf(reinterpret_cast<void**>(&ds.d_xrot), need_xrot * sizeof(uint16_t))) {
            set_err(err_buf, err_cap, "Failed growing DenseScratch d_xrot to 2048 rows");
            return false;
        }
        ds.cap_xrot_elems = need_xrot;
        ds.cap_K = eff_K;
    }
    const UtqCublasApi& cb = UtqCublasApi::get();
    if (cb.loaded && cb.gemm_ex && !ds.cublas_handle) {
        if (cb.create(&ds.cublas_handle) != 0) ds.cublas_handle = nullptr;
    }
    const UtqCublasLtApi& lt = UtqCublasLtApi::get();
    if (lt.loaded && !ds.cublaslt_handle) {
        if (lt.create(&ds.cublaslt_handle) != 0) ds.cublaslt_handle = nullptr;
    }
    return true;
}

extern "C" int utq_cuda_load_dense_bundle(
    UtqCudaCtx* ctx, const char* bundle_path,
    char* err_buf, size_t err_cap
) {
    if (!ctx || !bundle_path) { set_err(err_buf, err_cap, "Invalid args"); return -1; }
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) { set_err(err_buf, err_cap, "cudaSetDevice failed"); return -1; }

    const size_t su_pool_base = ctx->su_pool.size();
    struct StagedDense { std::string pfx; CudaProj pr; };
    std::vector<StagedDense> staged;
    auto rollback = [&]() {
        for (auto& item : staged) free_proj(item.pr);
        staged.clear();
        for (size_t k = su_pool_base; k < ctx->su_pool.size(); ++k) {
            if (ctx->su_pool[k].d_su) cudaFree(ctx->su_pool[k].d_su);
        }
        ctx->su_pool.resize(su_pool_base);
    };

    try {
        MappedShard sh;
        if (!sh.open_and_validate(bundle_path, err_buf, err_cap)) return -2;

        std::vector<std::string> prefixes;
        static const std::string kTrellis = ".trellis";
        for (const auto& kv : sh.root.obj) {
            if (kv.first.size() > kTrellis.size() &&
                kv.first.compare(kv.first.size() - kTrellis.size(), kTrellis.size(), kTrellis) == 0) {
                prefixes.push_back(kv.first.substr(0, kv.first.size() - kTrellis.size()));
            }
        }
        if (prefixes.empty()) { set_err(err_buf, err_cap, "No *.trellis dense projections found in bundle"); return -3; }

        size_t max_K = 0, max_N = 0, max_prefill_N = 0;
        uint64_t pending_vram = ctx->vram_bytes;
        uint64_t next_fp = ctx->fingerprint;
        staged.reserve(prefixes.size());

        for (const std::string& pfx : prefixes) {
            CudaProj pr;
            ScopedProjGuard pr_guard{&pr};
            std::vector<uint8_t> su_bytes;
            uint64_t su_hash = 0;
            if (!upload_proj_from_shard(sh, pfx, false, UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, nullptr, nullptr, SliceRange{}, pr, err_buf, err_cap,
                                        &ctx->su_pool, &su_bytes, &su_hash)) {
                rollback();
                return -5;
            }
            if (ctx->limit_bytes > 0u && (pending_vram + pr.bytes) > ctx->limit_bytes) {
                rollback();
                set_err(err_buf, err_cap, "VRAM limit exceeded while loading dense bundle");
                return -6;
            }
            std::string pfx_copy = pfx;
            if (pr.su_owned && pr.d_su && !su_bytes.empty()) {
                ctx->su_pool.push_back(SuPoolEntry{su_hash, std::move(su_bytes), pr.d_su});
                pr.su_owned = false;
            }
            max_K = std::max<size_t>(max_K, pr.K);
            max_N = std::max<size_t>(max_N, pr.N);
            if (pr.N <= 32768u) max_prefill_N = std::max<size_t>(max_prefill_N, pr.N);
            pending_vram += pr.bytes;
            next_fp = fnv1a_update(next_fp, pfx_copy.data(), pfx_copy.size());
            next_fp = fnv1a_update(next_fp, &pr.bytes, sizeof(pr.bytes));
            staged.push_back(StagedDense{std::move(pfx_copy), std::move(pr)});
            pr_guard.release();
        }

        if (!finalize_dense_bundle_scratch(ctx, ctx->dense, max_K, max_N, max_prefill_N, err_buf, err_cap)) {
            rollback();
            return -6;
        }

        const size_t base_handle = ctx->dense_projs.size();
        std::unordered_map<std::string, int> next_map = ctx->dense_name_to_handle;
        next_map.reserve(next_map.size() + staged.size());
        for (size_t k = 0; k < staged.size(); ++k) {
            next_map[staged[k].pfx] = static_cast<int>(base_handle + k);
        }
        ctx->dense_projs.reserve(base_handle + staged.size());
        // Everything from here is noexcept (moves within reserved capacity + map swap).
        const int loaded = static_cast<int>(staged.size());
        for (size_t k = 0; k < staged.size(); ++k) {
            ctx->dense_projs.push_back(std::move(staged[k].pr));
        }
        ctx->dense_name_to_handle.swap(next_map);
        ctx->vram_bytes = pending_vram;
        ctx->fingerprint = next_fp;
        staged.clear();
        return loaded;
    } catch (const std::exception&) {
        rollback();
        set_err(err_buf, err_cap, "Host allocation failed while loading dense bundle");
        return -2;
    }
}

extern "C" int utq_cuda_load_dense_bundle_slices(
    UtqCudaCtx* ctx, const char* bundle_path,
    const UtqDenseSliceSpec* specs, uint32_t num_specs, int* out_handles,
    char* err_buf, size_t err_cap
) {
    if (!ctx || !bundle_path || (num_specs > 0u && (!specs || !out_handles))) {
        set_err(err_buf, err_cap, "Invalid args");
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) { set_err(err_buf, err_cap, "cudaSetDevice failed"); return -1; }

    for (uint32_t i = 0u; i < num_specs; ++i) out_handles[i] = -1;
    const size_t su_pool_base = ctx->su_pool.size();
    struct StagedSlice { uint32_t spec_idx; std::string pfx; bool full; CudaProj pr; };
    std::vector<StagedSlice> staged;
    auto rollback = [&]() {
        for (auto& item : staged) free_proj(item.pr);
        staged.clear();
        for (size_t k = su_pool_base; k < ctx->su_pool.size(); ++k) {
            if (ctx->su_pool[k].d_su) cudaFree(ctx->su_pool[k].d_su);
        }
        ctx->su_pool.resize(su_pool_base);
        for (uint32_t i = 0u; i < num_specs; ++i) out_handles[i] = -1;
    };

    try {
        MappedShard sh;
        if (!sh.open_and_validate(bundle_path, err_buf, err_cap)) return -2;

        size_t max_K = 0, max_N = 0, max_prefill_N = 0;
        uint64_t pending_vram = ctx->vram_bytes;
        uint64_t next_fp = ctx->fingerprint;
        staged.reserve(num_specs);

        for (uint32_t i = 0u; i < num_specs; ++i) {
            const UtqDenseSliceSpec& sp = specs[i];
            if (!sp.proj_name || sp.proj_name[0] == '\0') {
                rollback();
                set_err(err_buf, err_cap, "Empty proj_name in UtqDenseSliceSpec");
                return -1;
            }
            std::string pfx(sp.proj_name);
            if (sh.root.get(pfx + ".trellis") == nullptr) {
                continue;
            }
            CudaProj pr;
            ScopedProjGuard pr_guard{&pr};
            std::vector<uint8_t> su_bytes;
            uint64_t su_hash = 0;
            const SliceRange sr{sp.row_lo, sp.row_len, sp.col_lo, sp.col_len};
            if (!upload_proj_from_shard(sh, pfx, false, UTQ_BPW_X2_AUTO, UTQ_CODEBOOK_AUTO, nullptr, nullptr, sr, pr, err_buf, err_cap,
                                        &ctx->su_pool, &su_bytes, &su_hash)) {
                rollback();
                return -5;
            }
            if (ctx->limit_bytes > 0u && (pending_vram + pr.bytes) > ctx->limit_bytes) {
                rollback();
                set_err(err_buf, err_cap, "VRAM limit exceeded while loading dense bundle slices");
                return -6;
            }
            if (pr.su_owned && pr.d_su && !su_bytes.empty()) {
                ctx->su_pool.push_back(SuPoolEntry{su_hash, std::move(su_bytes), pr.d_su});
                pr.su_owned = false;
            }
            max_K = std::max<size_t>(max_K, pr.K);
            max_N = std::max<size_t>(max_N, pr.N);
            if (pr.N <= 32768u) max_prefill_N = std::max<size_t>(max_prefill_N, pr.N);
            pending_vram += pr.bytes;
            next_fp = fnv1a_update(next_fp, pfx.data(), pfx.size());
            next_fp = fnv1a_update(next_fp, &pr.bytes, sizeof(pr.bytes));
            const bool is_full = (sp.row_lo == 0u && sp.row_len == 0u && sp.col_lo == 0u && sp.col_len == 0u);
            if (!is_full) {
                next_fp = fnv1a_update(next_fp, &sp.row_lo, sizeof(sp.row_lo));
                next_fp = fnv1a_update(next_fp, &sp.row_len, sizeof(sp.row_len));
                next_fp = fnv1a_update(next_fp, &sp.col_lo, sizeof(sp.col_lo));
                next_fp = fnv1a_update(next_fp, &sp.col_len, sizeof(sp.col_len));
            }
            staged.push_back(StagedSlice{i, std::move(pfx), is_full, std::move(pr)});
            pr_guard.release();
        }

        if (!staged.empty() &&
            !finalize_dense_bundle_scratch(ctx, ctx->dense, max_K, max_N, max_prefill_N, err_buf, err_cap)) {
            rollback();
            return -6;
        }

        const size_t base_handle = ctx->dense_projs.size();
        std::unordered_map<std::string, int> next_map = ctx->dense_name_to_handle;
        next_map.reserve(next_map.size() + staged.size());
        for (size_t k = 0; k < staged.size(); ++k) {
            const int handle = static_cast<int>(base_handle + k);
            if (staged[k].full || next_map.find(staged[k].pfx) == next_map.end()) {
                next_map[staged[k].pfx] = handle;
            }
        }
        ctx->dense_projs.reserve(base_handle + staged.size());
        // Everything from here is noexcept (moves within reserved capacity + map swap).
        const int loaded = static_cast<int>(staged.size());
        for (size_t k = 0; k < staged.size(); ++k) {
            const int handle = static_cast<int>(base_handle + k);
            ctx->dense_projs.push_back(std::move(staged[k].pr));
            out_handles[staged[k].spec_idx] = handle;
        }
        ctx->dense_name_to_handle.swap(next_map);
        ctx->vram_bytes = pending_vram;
        ctx->fingerprint = next_fp;
        staged.clear();
        return loaded;
    } catch (const std::exception&) {
        rollback();
        set_err(err_buf, err_cap, "Host allocation failed while loading dense bundle slices");
        return -2;
    }
}

extern "C" int utq_cuda_dense_handle(const UtqCudaCtx* ctx, const char* proj_name) {
    if (!ctx || !proj_name) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->dense_name_to_handle.find(proj_name);
    return (it == ctx->dense_name_to_handle.end()) ? -1 : it->second;
}

extern "C" int utq_cuda_dense_linear_dev(
    UtqCudaCtx* ctx, void* cuda_stream, int proj_handle,
    const uint16_t* d_x_bf16, uint32_t x_ld,
    void* d_y, uint32_t y_ld, uint32_t y_col, uint32_t y_is_f32,
    uint32_t m, uint32_t orig_k, uint32_t orig_n,
    uint32_t prefill_mode
) {
    if (!ctx || !d_x_bf16 || !d_y || m == 0u) return -1;
    if (prefill_mode != UTQ_EXEC_DECODE &&
        prefill_mode != UTQ_CUDA_DENSE_PREFILL_BF16 &&
        prefill_mode != UTQ_CUDA_DENSE_DECODE_EXACT &&
        prefill_mode != UTQ_CUDA_DENSE_PREFILL_FP8) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    CudaDeviceGuard dg(ctx->device_id);
    if (!dg.ok) return -1;
    if (proj_handle < 0 || size_t(proj_handle) >= ctx->dense_projs.size()) return -1;
    const CudaProj& pr = ctx->dense_projs[size_t(proj_handle)];
    if (orig_k != pr.K || orig_n > pr.N || x_ld < pr.K || uint64_t(y_col) + uint64_t(orig_n) > uint64_t(y_ld)) {
        return -1;
    }
    // Reject overlapping input/output ranges across the full call (multi-chunk & fallback-restart safe).
    const size_t y_elem_bytes = y_is_f32 ? sizeof(float) : sizeof(uint16_t);
    const uintptr_t x_lo = reinterpret_cast<uintptr_t>(d_x_bf16);
    const uintptr_t y_lo = reinterpret_cast<uintptr_t>(d_y);
    const uint64_t x_elems = uint64_t(m) * uint64_t(x_ld);
    const uint64_t y_elems = uint64_t(m) * uint64_t(y_ld);
    if ((x_lo & 1u) != 0u || (y_lo & (y_elem_bytes - 1u)) != 0u ||
        x_elems > (UINTPTR_MAX - x_lo) / sizeof(uint16_t) ||
        y_elems > (UINTPTR_MAX - y_lo) / y_elem_bytes) {
        return -1;
    }
    const uintptr_t x_hi = x_lo + static_cast<uintptr_t>(x_elems * sizeof(uint16_t));
    const uintptr_t y_hi = y_lo + static_cast<uintptr_t>(y_elems * y_elem_bytes);
    if ((x_lo < y_hi) && (y_lo < x_hi)) return -1;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream);
    const int cap_state = stream_is_capturing(st);
    if (cap_state < 0) return -1;
    const bool capturing = (cap_state == 1);
    const bool exact_dense = (prefill_mode == UTQ_CUDA_DENSE_DECODE_EXACT);
    const bool decode_or_exact = (m <= 64u || prefill_mode == UTQ_EXEC_DECODE || exact_dense);
    if (capturing && !decode_or_exact) return -1;
    DenseScratch& ds = ctx->dense_lane(pr.shared_dense);

    ScratchScope ds_scope{ds.fence, st, capturing};
    const int sync_rc = ds_scope.enter();
    if (sync_rc != 0) return sync_rc;

    const bool direct_f32 = (y_is_f32 != 0u && y_col == 0u && y_ld == pr.N && orig_n == pr.N);

    // Fast single-pass BF16 dense decode / speculative verify (B=1..64, 100% CUDA-Graph-safe, zero d_y_tmp).
    // Note: eager and CUDA Graph capture select the exact same kernel (no capture-only algorithm override).
    if (y_is_f32 == 0u && decode_or_exact) {
        const uint32_t active_rt = (orig_n + 31u) >> 5;
        if (active_rt == 0u) return ds_scope.finish(0);
        if (!ds.d_xrot || ds.cap_xrot_elems < pr.K || !ds.d_part) return -2;
        UtqFusedDenseDesc desc{};
        desc.words[0]   = pr.d_words;
        desc.s_row[0]   = pr.d_srow;
        desc.rt_end[0]  = active_rt;
        desc.col_off[0] = y_col;
        desc.orig_n[0]  = orig_n;
        desc.num_projs  = 1u;
        desc.total_n_rt = active_rt;
        desc.K          = pr.K;
        desc.out_stride = y_ld;

        const uint32_t max_tok_xrot = std::max<uint32_t>(1u, static_cast<uint32_t>(ds.cap_xrot_elems / pr.K));
        uint32_t exact_sk = 1u;
        uint32_t tok_step = std::min<uint32_t>(32u, max_tok_xrot);
        if (exact_dense) {
            // Pin Split-K to M=1 and chunk <= 8 so scalar exact reduction order never shifts with batch size.
            exact_sk = choose_dense_decode_sk(
                ctx->sm_count, ctx->decode_sk_override,
                desc.total_n_rt, desc.K, 1u, ds.cap_part_floats, true);
            const uint64_t per_tok_part = uint64_t(exact_sk) * uint64_t(active_rt) * 32ull;
            const uint32_t max_tok_part = (exact_sk <= 1u || per_tok_part == 0ull)
                ? 8u
                : std::max<uint32_t>(1u, static_cast<uint32_t>(ds.cap_part_floats / per_tok_part));
            tok_step = std::min<uint32_t>(8u, std::min(max_tok_xrot, max_tok_part));
        }
        uint16_t* y_bf16 = static_cast<uint16_t*>(d_y);

        for (uint32_t tok0 = 0u; tok0 < m; tok0 += tok_step) {
            const uint32_t sub_tok = std::min(tok_step, m - tok0);
            const uint16_t* sub_x  = d_x_bf16 + static_cast<size_t>(tok0) * x_ld;
            uint16_t*       sub_y  = y_bf16 + static_cast<size_t>(tok0) * y_ld;
            const bool contiguous_x = (x_ld == pr.K);
            const bool fuse_m1 = !exact_dense && contiguous_x && fuse_dense_m1_prep(sub_tok, pr.K, active_rt);
            const bool fuse_tc = (!exact_dense && contiguous_x && sub_tok >= 3u && sub_tok <= 8u
                                  && uint64_t(sub_tok) * uint64_t(pr.K) <= 2048ull && active_rt <= 128u);
            const bool fuse_prep = fuse_m1 || fuse_tc;
            if (!fuse_prep) {
                utq_prep_bf16_strided_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                    sub_x, x_ld, pr.d_su, ds.d_xrot, int(pr.K), int(sub_tok));
            }
            const uint32_t sk = exact_dense ? exact_sk : choose_dense_decode_sk(
                ctx->sm_count, ctx->decode_sk_override,
                desc.total_n_rt, desc.K, sub_tok, ds.cap_part_floats, false);
            if (!dispatch_dense_decode_bf16(
                    st, pr.cb_id, pr.rate_x2, desc,
                    ds.d_xrot, ds.d_part, sub_y,
                    ctx->d_lut_i8, ctx->d_lut_bf16, int(sub_tok), int(sk),
                    fuse_prep ? sub_x : nullptr,
                    fuse_prep ? pr.d_su : nullptr,
                    fuse_prep ? pr.K : 0u,
                    exact_dense)) {
                return -3;
            }
        }
        return ds_scope.finish(0);
    }

    if (decode_or_exact) {
        if (!ds.d_xrot || ds.cap_xrot_elems < pr.K || !ds.d_part || !ds.d_dense_eid_zero) return -2;
        if (!direct_f32 && (!ds.d_y_tmp || ds.cap_y_floats < pr.N)) return -2;
        const int sk = select_dense_decode_sk(ctx, pr.N, pr.K, exact_dense ? 1u : m);
        const uint32_t dec_chunk = (sk <= 1) ? DEC_DENSE_CHUNK_TOK : dense_dec_chunk_for_n(pr.N);
        const uint32_t max_b_tok = exact_dense ? 1u : ((sk <= 1) ? 4u : std::min(4u, dec_chunk));
        const uint32_t xrot_chunk = std::max<uint32_t>(1u, static_cast<uint32_t>(ds.cap_xrot_elems / pr.K));
        const uint32_t base_chunk = std::min(dec_chunk, xrot_chunk);
        const uint32_t safe_chunk = direct_f32 ? base_chunk : std::min<uint32_t>(base_chunk, static_cast<uint32_t>(ds.cap_y_floats / pr.N));
        if (safe_chunk == 0u) return -2;

        for (uint32_t tok0 = 0u; tok0 < m; tok0 += safe_chunk) {
            const uint32_t sub_tok = std::min(safe_chunk, m - tok0);
            utq_prep_bf16_strided_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                d_x_bf16 + static_cast<size_t>(tok0) * x_ld, x_ld,
                pr.d_su, ds.d_xrot, int(pr.K), int(sub_tok));
            float* dst_f32 = direct_f32
                ? (static_cast<float*>(d_y) + static_cast<size_t>(tok0) * pr.N)
                : ds.d_y_tmp;
            for (uint32_t b0 = 0u; b0 < sub_tok; b0 += max_b_tok) {
                const uint32_t b_cur = std::min(max_b_tok, sub_tok - b0);
                if (!dispatch_decode(st, pr,
                                     ds.d_xrot + static_cast<size_t>(b0) * pr.K,
                                     ds.d_dense_eid_zero, ds.d_part,
                                     dst_f32 + static_cast<size_t>(b0) * pr.N,
                                     ctx->d_lut_f16, 1, int(b_cur), sk)) {
                    return -3;
                }
            }
            if (!direct_f32) {
                uint8_t* y_off = static_cast<uint8_t*>(d_y) + static_cast<size_t>(tok0) * y_ld * (y_is_f32 ? 4u : 2u);
                utq_store_dense_out_kernel<<<dim3((orig_n + 255u) / 256u, sub_tok), 256, 0, st>>>(
                    ds.d_y_tmp, pr.N, y_off, y_ld, y_col, y_is_f32, sub_tok, orig_n);
            }
        }
        return ds_scope.finish(0);
    }

    // Roofline FP8 E4M3 prefill (m > 64, prefill_mode == FP8, SM89+):
    // 1. Fused s_u + H128 + per-row FP8 E4M3 activation quant (zero d_xrot round-trip)
    // 2. UTQ -> FP8 E4M3 weight dequant (2x less write bandwidth into existing ds.d_w_bf16)
    // 3. cuBLASLt FP8 E4M3 Tensor Core GEMM (reusing ds.d_part as workspace -> 0 extra VRAM)
    // 4. Vectorized rank-1 s_row[n] * x_sc[m] epilogue into d_y
    const UtqCublasLtApi& lt = UtqCublasLtApi::get();
    const char* env_dense_fp8 = getenv("UTQ_CUDA_DENSE_FP8");
    const bool dense_fp8_enabled = !(env_dense_fp8 && env_dense_fp8[0] == '0' && env_dense_fp8[1] == '\0');
    const size_t fp8_smem_k = static_cast<size_t>(pr.K) * sizeof(__nv_bfloat16);
    if (prefill_mode == UTQ_CUDA_DENSE_PREFILL_FP8 && dense_fp8_enabled && ctx->sm_arch >= 89 &&
        fp8_smem_k <= UTQ_FP8_PREP_MAX_DYN_SMEM &&
        lt.loaded && ds.cublaslt_handle && ds.d_w_bf16 && ds.d_xe4m3 && ds.d_xsc && ds.d_y_tmp) {
        const uint32_t raw_is_bf16 = (y_is_f32 == 0u) ? 1u : 0u;
        const int d_type = raw_is_bf16 ? UtqCublasLtApi::TYPE_BF16 : UtqCublasLtApi::TYPE_F32;
        const size_t y_tmp_elems = raw_is_bf16 ? (ds.cap_y_floats * 2u) : ds.cap_y_floats;
        const uint32_t tok_cap = (ds.cap_fp8_K >= pr.K)
            ? static_cast<uint32_t>(ds.cap_fp8_tok & ~size_t(15u))
            : 0u;
        const size_t w_e4m3_bytes = ds.cap_w_elems * sizeof(uint16_t);
        const uint32_t max_n_rows_w = static_cast<uint32_t>((w_e4m3_bytes / pr.K) & ~size_t(31u));
        if (tok_cap >= 16u && max_n_rows_w >= 32u) {
            struct LtDescGuard {
                const UtqCublasLtApi& api; void* h = nullptr;
                ~LtDescGuard() { if (h) api.desc_destroy(h); }
            };
            struct LtLayGuard {
                const UtqCublasLtApi& api; void* h = nullptr;
                ~LtLayGuard() { if (h) api.lay_destroy(h); }
            };
            void* ws_ptr = ds.d_part;
            const size_t ws_bytes = ws_ptr ? std::min<size_t>(32ull << 20, ds.cap_part_floats * sizeof(float)) : 0u;
            const float alpha = 1.0f, beta = 0.0f;
            const int opT = UtqCublasLtApi::OP_T, opN = UtqCublasLtApi::OP_N;
            bool fp8_ok = true;
            for (uint32_t tok0 = 0u; tok0 < m && fp8_ok; tok0 += tok_cap) {
                const uint32_t sub_tok = std::min(tok_cap, m - tok0);
                const uint32_t sub_tok_pad = (sub_tok + 15u) & ~15u;
                const uint32_t max_n_rows_y = static_cast<uint32_t>((y_tmp_elems / sub_tok_pad) & ~size_t(31u));
                const uint32_t max_n_rows = std::min(max_n_rows_w, max_n_rows_y);
                if (max_n_rows < 32u) { fp8_ok = false; break; }

                utq_prep_e4m3_from_bf16_su_kernel<<<sub_tok, 256, fp8_smem_k, st>>>(
                    d_x_bf16 + static_cast<size_t>(tok0) * x_ld, x_ld,
                    pr.d_su, nullptr,
                    ds.d_xe4m3, ds.d_xsc, int(pr.K), int(sub_tok), 1, nullptr, 0u);
                if (cudaGetLastError() != cudaSuccess) return -4;
                if (sub_tok_pad > sub_tok) {
                    if (cudaMemsetAsync(ds.d_xe4m3 + static_cast<size_t>(sub_tok) * pr.K, 0,
                                        static_cast<size_t>(sub_tok_pad - sub_tok) * pr.K, st) != cudaSuccess) {
                        return -4;
                    }
                }

                LtLayGuard lB{lt};
                if (lt.lay_create(&lB.h, UtqCublasLtApi::TYPE_E4M3, pr.K, sub_tok_pad, int64_t(pr.K)) != 0) {
                    fp8_ok = false; break;
                }
                LtDescGuard op{lt};
                if (lt.desc_create(&op.h, UtqCublasLtApi::COMPUTE_32F, UtqCublasLtApi::TYPE_F32) != 0 ||
                    lt.desc_set_attr(op.h, UtqCublasLtApi::DESC_TRANSA, &opT, sizeof(opT)) != 0 ||
                    lt.desc_set_attr(op.h, UtqCublasLtApi::DESC_TRANSB, &opN, sizeof(opN)) != 0) {
                    fp8_ok = false; break;
                }

                for (uint32_t n0 = 0u; n0 < orig_n && fp8_ok; n0 += max_n_rows) {
                    const uint32_t n_cur = std::min(max_n_rows, orig_n - n0);
                    const uint32_t n_pad = (n_cur + 31u) & ~31u;
                    if (!dispatch_dequant_dense_e4m3(st, pr, n0 >> 5, n_pad,
                                                     reinterpret_cast<uint8_t*>(ds.d_w_bf16), ctx->d_lut_e4m3)) {
                        fp8_ok = false; break;
                    }
                    if (cudaGetLastError() != cudaSuccess) return -4;
                    LtLayGuard lA{lt}, lD{lt};
                    if (lt.lay_create(&lA.h, UtqCublasLtApi::TYPE_E4M3, pr.K, n_pad, int64_t(pr.K)) != 0 ||
                        lt.lay_create(&lD.h, d_type, n_pad, sub_tok_pad, int64_t(n_pad)) != 0) {
                        fp8_ok = false; break;
                    }
                    const DenseScratch::LtAlgoKey key{n_pad, sub_tok_pad, pr.K, raw_is_bf16};
                    UtqCublasLtApi::Algo algo{};
                    bool from_cache = false;
                    auto it = ds.lt_algo_cache.find(key);
                    if (it != ds.lt_algo_cache.end()) {
                        memcpy(&algo.data, &it->second.data, sizeof(algo.data));
                        from_cache = true;
                    } else {
                        void* pref = nullptr;
                        UtqCublasLtApi::HeuristicResult hr{};
                        int found = 0;
                        bool h_ok = (lt.pref_create(&pref) == 0 &&
                                     lt.pref_set_attr(pref, UtqCublasLtApi::PREF_MAX_WS, &ws_bytes, sizeof(ws_bytes)) == 0 &&
                                     lt.get_heuristic(ds.cublaslt_handle, op.h, lA.h, lB.h, lD.h, lD.h, pref, 1, &hr, &found) == 0 &&
                                     found > 0 && hr.state == 0 && hr.workspaceSize <= ws_bytes);
                        if (pref) lt.pref_destroy(pref);
                        if (!h_ok) { fp8_ok = false; break; }
                        algo = hr.algo;
                        DenseScratch::LtAlgoEntry ent{};
                        memcpy(&ent.data, &algo.data, sizeof(ent.data));
                        try { ds.lt_algo_cache.emplace(key, ent); } catch (...) {}
                    }
                    int lrc = lt.matmul(
                        ds.cublaslt_handle, op.h, &alpha,
                        ds.d_w_bf16, lA.h,
                        ds.d_xe4m3,  lB.h,
                        &beta,
                        ds.d_y_tmp,  lD.h,
                        ds.d_y_tmp,  lD.h,
                        &algo, ws_ptr, ws_bytes, st);
                    if (lrc != 0) {
                        if (from_cache) ds.lt_algo_cache.erase(key);
                        fp8_ok = false;
                        break;
                    }

                    uint8_t* y_off = static_cast<uint8_t*>(d_y) + static_cast<size_t>(tok0) * y_ld * (y_is_f32 ? 4u : 2u);
                    const uint32_t pairs = (n_cur + 1u) >> 1;
                    utq_scale_dense_fp8_out_kernel<<<dim3((pairs + 255u) / 256u, sub_tok), 256, 0, st>>>(
                        ds.d_y_tmp, n_pad, raw_is_bf16,
                        pr.d_srow + n0, ds.d_xsc,
                        y_off, y_ld, y_col + n0, y_is_f32, sub_tok, n_cur);
                    if (cudaGetLastError() != cudaSuccess) return -4;
                }
            }
            if (fp8_ok) return ds_scope.finish(0);
        }
    }

    // Roofline prefill: decode UTQ dense weight ONCE into d_w_bf16 + cuBLAS BF16 Tensor Core GEMM!
    const UtqCublasApi& cb = UtqCublasApi::get();
    if (cb.loaded && cb.gemm_ex && ds.cublas_handle && ds.d_w_bf16 && ds.d_xrot && ds.cap_xrot_elems >= pr.K) {
        if (cb.set_stream(ds.cublas_handle, st) == 0) {
            const uint32_t tok_cap = std::max<uint32_t>(1u, static_cast<uint32_t>(ds.cap_xrot_elems / pr.K));
            const size_t budget = std::max(ctx->dense_strip_elems, size_t(32u) * pr.K);
            const uint32_t max_n_rows = dense_strip_rows(std::min(budget, ds.cap_w_elems), pr.K, orig_n);
            if (max_n_rows >= 32u) {
                const float alpha = 1.0f, beta = 0.0f;
                const int y_type = y_is_f32 ? UtqCublasApi::TYPE_F32 : UtqCublasApi::TYPE_BF16;
                const size_t y_esz = y_is_f32 ? 4u : 2u;
                for (uint32_t tok0 = 0u; tok0 < m; tok0 += tok_cap) {
                    const uint32_t sub_tok = std::min(tok_cap, m - tok0);
                    utq_prep_bf16_strided_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                        d_x_bf16 + static_cast<size_t>(tok0) * x_ld, x_ld,
                        pr.d_su, ds.d_xrot, int(pr.K), int(sub_tok));
                    for (uint32_t n0 = 0u; n0 < orig_n; n0 += max_n_rows) {
                        const uint32_t n_cur = std::min(max_n_rows, orig_n - n0);
                        const uint32_t n_pad = (n_cur + 31u) & ~31u;
                        if (!dispatch_dequant_dense_bf16(st, pr, n0 >> 5, n_pad, 1u, ds.d_w_bf16, ctx->d_lut_i8)) {
                            return -3;
                        }
                        uint8_t* y_ptr = static_cast<uint8_t*>(d_y) + (static_cast<size_t>(tok0) * y_ld + y_col + n0) * y_esz;
                        int crc = cb.gemm_ex(
                            ds.cublas_handle,
                            UtqCublasApi::OP_T, UtqCublasApi::OP_N,
                            int(n_cur), int(sub_tok), int(pr.K),
                            &alpha,
                            ds.d_w_bf16, UtqCublasApi::TYPE_BF16, int(pr.K),
                            ds.d_xrot,   UtqCublasApi::TYPE_BF16, int(pr.K),
                            &beta,
                            y_ptr,       y_type,                  int(y_ld),
                            UtqCublasApi::COMPUTE_32F, UtqCublasApi::GEMM_TC
                        );
                        if (crc != 0) return -5;
                    }
                }
                return ds_scope.finish(0);
            }
        }
    }

    if (!ds.d_tiles || ds.cap_tiles == 0u) return -2;
    if (!direct_f32 && (!ds.d_y_tmp || ds.cap_y_floats < pr.N)) return -2;
    const size_t smem_k = static_cast<size_t>(pr.K) * sizeof(__nv_bfloat16);
    const bool fp8_scratch_ok = (ds.d_xe4m3 != nullptr && ds.d_xsc != nullptr && ds.cap_fp8_K >= pr.K);
    const bool use_fp8_fallback = (prefill_mode == UTQ_CUDA_DENSE_PREFILL_FP8 && dense_fp8_enabled &&
                                   ctx->fp8_mma_compiled && fp8_scratch_ok &&
                                   smem_k <= UTQ_FP8_PREP_MAX_DYN_SMEM);
    if (!use_fp8_fallback && (!ds.d_xrot || ds.cap_xrot_elems < pr.K)) return -2;
    const uint32_t tile_tok_cap = static_cast<uint32_t>(std::min<size_t>(
        use_fp8_fallback ? 2048u : PRE_DENSE_CHUNK_TOK,
        ds.cap_tiles * (use_fp8_fallback ? 64u : 32u)));
    const uint32_t mode_cap = use_fp8_fallback
        ? tile_tok_cap
        : std::min<uint32_t>(tile_tok_cap, static_cast<uint32_t>(ds.cap_xrot_elems / pr.K));
    const uint32_t max_chunk = direct_f32 ? mode_cap : std::min<uint32_t>(mode_cap, static_cast<uint32_t>(ds.cap_y_floats / pr.N));
    if (max_chunk == 0u) return -2;

    for (uint32_t tok0 = 0u; tok0 < m; tok0 += max_chunk) {
        const uint32_t sub_tok = std::min(max_chunk, m - tok0);
        const uint16_t* sub_x = d_x_bf16 + static_cast<size_t>(tok0) * x_ld;
        float* dst_f32 = direct_f32
            ? (static_cast<float*>(d_y) + static_cast<size_t>(tok0) * pr.N)
            : ds.d_y_tmp;

        if (use_fp8_fallback) {
            const uint32_t n_tiles = (sub_tok + 63u) / 64u;
            utq_fill_dense_fp8_tiles_kernel<<<(n_tiles + 255u) / 256u, 256, 0, st>>>(
                reinterpret_cast<uint4*>(ds.d_tiles), sub_tok, n_tiles);
            utq_prep_e4m3_from_bf16_su_kernel<<<sub_tok, 256, smem_k, st>>>(
                sub_x, x_ld, pr.d_su, nullptr,
                ds.d_xe4m3, ds.d_xsc, int(pr.K), int(sub_tok), 1, nullptr, 0u);
            if (!dispatch_prefill_fp8(st, pr, ds.d_xe4m3, ds.d_xsc, ds.d_tiles, n_tiles, dst_f32, ctx->d_lut_e4m3)) {
                return -3;
            }
        } else {
            const uint32_t n_tiles = (sub_tok + 31u) / 32u;
            utq_fill_dense_tiles_kernel<<<(n_tiles + 255u) / 256u, 256, 0, st>>>(ds.d_tiles, sub_tok, n_tiles);
            utq_prep_bf16_strided_su_kernel<<<dim3(pr.K >> 7, (sub_tok + 3u) / 4u), 128, 0, st>>>(
                sub_x, x_ld, pr.d_su, ds.d_xrot, int(pr.K), int(sub_tok));
            if (!dispatch_prefill_bf16(st, pr, ds.d_xrot, ds.d_tiles, n_tiles, dst_f32, ctx->d_lut_bf16)) {
                return -3;
            }
        }

        if (!direct_f32) {
            uint8_t* y_off = static_cast<uint8_t*>(d_y) + static_cast<size_t>(tok0) * y_ld * (y_is_f32 ? 4u : 2u);
            utq_store_dense_out_kernel<<<dim3((orig_n + 255u) / 256u, sub_tok), 256, 0, st>>>(
                ds.d_y_tmp, pr.N, y_off, y_ld, y_col, y_is_f32, sub_tok, orig_n);
        }
    }
    return ds_scope.finish(0);
}

static __global__ void __launch_bounds__(256) utq_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16*       __restrict__ out,
    uint64_t numel, float limit
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    if (idx >= numel) return;
    float gv = __bfloat162float(g[idx]);
    float uv = __bfloat162float(u[idx]);
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    float y = (gv / (1.0f + expf(-gv))) * uv;
    out[idx] = __float2bfloat16_rn(y);
}

extern "C" int utq_cuda_swiglu_bf16_dev(
    void* cuda_stream, const uint16_t* d_g_bf16, const uint16_t* d_u_bf16,
    uint16_t* d_out_bf16, uint64_t numel, float limit
) {
    if (!d_g_bf16 || !d_u_bf16 || !d_out_bf16) return -1;
    if (numel == 0ull) return 0;
    const uint32_t blocks = static_cast<uint32_t>((numel + 255ull) / 256ull);
    utq_swiglu_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(cuda_stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_g_bf16),
        reinterpret_cast<const __nv_bfloat16*>(d_u_bf16),
        reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
        numel, limit);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}
