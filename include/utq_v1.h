// SPDX-License-Identifier: Apache-2.0
//
// Provenance (Apache-2.0 §4(b)): High-level TILE_32x8 block-8 LDLQ + FWHT-128
// architecture is informed by TensorFold (https://github.com/ashhart/TensorFold,
// Apache-2.0). The utq.v1 little-endian LSB-first circular ring bitstream,
// 0x6B859E4Du integer hash, original analytical Gaussian signed int8 codebooks
// (gauss128_i8 / gauss512_i8 / gauss1024_i8), 1-bit packed U32 signs, optional orig_shape
// padding, and exact 2^-7 folded row scales are frozen utq.v1 definitions.
// See NOTICE.
//
// utq.v1 — Canonical Zero-Dependency C++17 / CUDA Reference Header
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define UTQ_HD __host__ __device__ __forceinline__
#else
#define UTQ_HD inline
#endif

namespace utq {

static constexpr uint32_t FORMAT_VERSION   = 1u;
static constexpr uint32_t MUL_CONST        = 0x6B859E4Du; // Verified optimal across 1.0-6.0 bpw under right-shift trellis
static constexpr uint32_t TILE_ROWS        = 32u;
static constexpr uint32_t TILE_COLS        = 8u;
static constexpr uint32_t TILE_ELEMS       = 256u;
static constexpr uint32_t HADAMARD_BLOCK   = 128u;
static constexpr uint32_t ALIGN_BYTES      = 16384u; // 16 KB page alignment for macOS zero-copy mmap
static constexpr float    HAD128_INV       = 0.08838834764831845f; // 1 / sqrt(128) (FP32)
static constexpr double   HAD128_INV_F64   = 0.08838834764831844257; // 1 / sqrt(128) (IEEE-754 FP64)
static constexpr float    LUT_UNIT_SCALE   = 1.0f / 128.0f;        // Exact power-of-two 2^-7
static constexpr float    SCALE_FACTOR     = 128.0f;

enum CodebookId : uint32_t {
    CB_GAUSS128_I8  = 0u, // 64 positive mags  -> 128 signed int8 entries  (shift=25), 1.0-3.5 bpw
    CB_GAUSS512_I8  = 1u, // 256 positive mags -> 512 signed int8 entries  (shift=23), 4.0-8.0 bpw
    CB_GAUSS1024_I8 = 2u, // 512 positive mags -> 1024 signed int8 entries (shift=22), 4.0-8.0 bpw
};

enum ActMode : uint32_t {
    ACT_SWIGLU         = 0u, // Standard SwiGLU: silu(g) * u
    ACT_SWIGLU_CLAMPED = 1u, // DeepSeek-V4.1: BF16-rounded clamped SwiGLU (g<=limit, |u|<=limit)
    ACT_SWIGLU_GPTOSS  = 2u, // GPT-OSS: BF16-rounded clamped (u+1)*silu_1.702(g)
    ACT_SITU           = 3u, // Kimi-K3.1 SiTU-GLU: beta*tanh(g/beta)*sigmoid(g) * (lin_beta*tanh(u/lin_beta))
};

UTQ_HD uint16_t f32_to_bf16_rne(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    const uint32_t lsb = (x >> 16) & 1u;
    return static_cast<uint16_t>((x + 0x7FFFu + lsb) >> 16);
}

UTQ_HD float bf16_to_f32(uint16_t b) {
    const uint32_t x = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &x, 4);
    return f;
}

UTQ_HD float bf16_round_f32(float f) {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

// Reference SwiGLU / SiTU-GLU activation matching CUDA & Metal kernels bit-for-bit
UTQ_HD float utq_swiglu_act(float gv, float uv, uint32_t act_mode, float limit, float linear_beta = 0.0f) {
    if (act_mode == ACT_SWIGLU) {
        return (gv / (1.0f + expf(-gv))) * uv;
    }
    gv = bf16_round_f32(gv);
    uv = bf16_round_f32(uv);
    if (act_mode == ACT_SITU) {
        const float beta  = (limit > 0.0f) ? limit : 1.0f;
        const float g_act = (beta * tanhf(gv / beta)) / (1.0f + expf(-gv));
        const float u_act = (linear_beta > 0.0f) ? (linear_beta * tanhf(uv / linear_beta)) : uv;
        return bf16_round_f32(g_act * u_act);
    }
    if (act_mode == ACT_SWIGLU_GPTOSS) {
        const float gc = fminf(gv, limit);
        const float uc = fminf(fmaxf(uv, -limit), limit);
        const float s  = bf16_round_f32(1.0f / (1.0f + expf(-bf16_round_f32(gc * 1.702f))));
        const float glu = bf16_round_f32(gc * s);
        return bf16_round_f32(bf16_round_f32(uc + 1.0f) * glu);
    }
    if (act_mode == ACT_SWIGLU_CLAMPED && limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return bf16_round_f32((gv / (1.0f + expf(-gv))) * uv);
}

UTQ_HD uint32_t codebook_half_size(uint32_t cb_id) {
    return (cb_id == CB_GAUSS128_I8) ? 64u : (cb_id == CB_GAUSS512_I8 ? 256u : 512u);
}

UTQ_HD uint32_t codebook_full_size(uint32_t cb_id) {
    return codebook_half_size(cb_id) * 2u;
}

UTQ_HD uint32_t codebook_shift(uint32_t cb_id) {
    return (cb_id == CB_GAUSS128_I8) ? 25u : (cb_id == CB_GAUSS512_I8 ? 23u : 22u);
}

UTQ_HD uint32_t pad_up(uint32_t x, uint32_t align) {
    return ((x + align - 1u) / align) * align;
}

// ============================================================================
// Exact Little-Endian LSB-First Circular Ring Bit-Unpack (bpw_x2 = 2..16)
//
// Input ring array `tw_ring[0 .. nwords + 1]` (nwords = 4 * bpw_x2):
//   tw_ring[0]          = tw[nwords - 1]  (circular tail-biting prefix)
//   tw_ring[1..nwords]  = tw[0..nwords-1] (LSB-first packed branch symbols)
//   tw_ring[nwords + 1] = 0u              (guard word for branchless 3-word read)
//
// Right-shift trellis transition:
//   s_i = (s_{i-1} >> k_i) | (b_i << (16 - k_i))
// Lane `lane` (0..31) extracts 8 sequential 16-bit states from the ring
// starting at ring bit `b0 = 16 + 4 * lane * bpw_x2 + k_even` with ZERO branches!
// ============================================================================
template <uint32_t BPW_X2>
UTQ_HD void lane_states_ring(const uint32_t* tw_ring, uint32_t lane, uint32_t (&s)[8]) {
    constexpr uint32_t k_even = BPW_X2 >> 1;
    constexpr uint32_t k_odd  = (BPW_X2 + 1u) >> 1;
    constexpr bool TWO_WORD = (BPW_X2 == 2u || BPW_X2 == 3u || BPW_X2 == 4u || BPW_X2 == 5u || BPW_X2 == 6u || BPW_X2 == 8u);
    const uint32_t b0   = 16u + 4u * lane * BPW_X2 + k_even;
    // A complete lane spans up to 72 bits. Each pair fits in two adjacent words.
    if constexpr (BPW_X2 >= 13u) {
        for (uint32_t pair = 0u; pair < 4u; ++pair) {
            const uint32_t pos = b0 + pair * BPW_X2;
            const uint32_t wi = pos >> 5;
            const uint64_t window = uint64_t(tw_ring[wi]) | (uint64_t(tw_ring[wi + 1u]) << 32);
            const uint32_t pair_bits = uint32_t(window >> (pos & 31u));
            s[2u * pair] = pair_bits & 0xffffu;
            s[2u * pair + 1u] = (pair_bits >> k_odd) & 0xffffu;
        }
        return;
    }
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0   = tw_ring[widx];
    const uint32_t t1   = tw_ring[widx + 1u];
    uint64_t bits;
    if constexpr (TWO_WORD) {
        // Exact: for bpw_x2 in {2, 3, 4, 5, 6, 8}, max(off + span) <= 64 -> 2 words strictly suffice (0 OOB!)
        const uint64_t lo64 = (static_cast<uint64_t>(t1) << 32) | static_cast<uint64_t>(t0);
        bits = lo64 >> off;
    } else {
        const uint32_t t2 = tw_ring[widx + 2u];
#ifdef __CUDA_ARCH__
        const uint32_t lo = __funnelshift_r(t0, t1, off);
        const uint32_t hi = __funnelshift_r(t1, t2, off);
        bits = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
#else
        const uint64_t lo64 = (static_cast<uint64_t>(t1) << 32) | static_cast<uint64_t>(t0);
        bits = off ? ((lo64 >> off) | (static_cast<uint64_t>(t2) << (64u - off))) : lo64;
#endif
    }
#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        s[2u * pair]      = static_cast<uint32_t>((bits >> (pair * BPW_X2)) & 0xFFFFu);
        s[2u * pair + 1u] = static_cast<uint32_t>((bits >> (pair * BPW_X2 + k_odd)) & 0xFFFFu);
    }
}

// Runtime-bpw direct tile unpack (takes raw `tw[0..4*bpw_x2-1]` without ring copy)
UTQ_HD void lane_states_rt(const uint32_t* tw, uint32_t bpw_x2, uint32_t lane, uint32_t s[8]) {
    const uint32_t nwords = 4u * bpw_x2;
    const uint32_t k_even = bpw_x2 >> 1;
    const uint32_t k_odd  = (bpw_x2 + 1u) >> 1;
    auto ring_word = [&](uint32_t idx) -> uint32_t {
        if (idx == 0u) return tw[nwords - 1u];
        return (idx <= nwords) ? tw[idx - 1u] : 0u;
    };
    const uint32_t b0   = 16u + 4u * lane * bpw_x2 + k_even;
    // A complete lane spans up to 72 bits. Each pair fits in two adjacent words.
    if (bpw_x2 >= 13u) {
        for (uint32_t pair = 0u; pair < 4u; ++pair) {
            const uint32_t pos = b0 + pair * bpw_x2;
            const uint32_t wi = pos >> 5;
            const uint64_t window = uint64_t(ring_word(wi)) | (uint64_t(ring_word(wi + 1u)) << 32);
            const uint32_t pair_bits = uint32_t(window >> (pos & 31u));
            s[2u * pair] = pair_bits & 0xffffu;
            s[2u * pair + 1u] = (pair_bits >> k_odd) & 0xffffu;
        }
        return;
    }
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint64_t lo64 = (static_cast<uint64_t>(ring_word(widx + 1u)) << 32) | static_cast<uint64_t>(ring_word(widx));
    const uint64_t bits = off ? ((lo64 >> off) | (static_cast<uint64_t>(ring_word(widx + 2u)) << (64u - off))) : lo64;
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        s[2u * pair]      = static_cast<uint32_t>((bits >> (pair * bpw_x2)) & 0xFFFFu);
        s[2u * pair + 1u] = static_cast<uint32_t>((bits >> (pair * bpw_x2 + k_odd)) & 0xFFFFu);
    }
}

// LSB-first branch packer (exact inverse of `lane_states_ring` / `lane_states_rt`)
UTQ_HD void pack_branches_lsb(const uint8_t b[TILE_ELEMS], uint32_t bpw_x2, uint32_t* tw) {
    const uint32_t nwords = 4u * bpw_x2;
    for (uint32_t i = 0u; i < nwords; ++i) tw[i] = 0u;
    const uint32_t k_even = bpw_x2 >> 1;
    const uint32_t k_odd  = (bpw_x2 + 1u) >> 1;
    uint32_t bit_pos = 0u;
    for (uint32_t i = 0u; i < TILE_ELEMS; ++i) {
        const uint32_t k = ((i & 1u) == 0u) ? k_even : k_odd;
        const uint32_t val = static_cast<uint32_t>(b[i]) & ((1u << k) - 1u);
        for (uint32_t bi = 0u; bi < k; ++bi) {
            if ((val >> bi) & 1u) {
                tw[bit_pos >> 5] |= (1u << (bit_pos & 31u));
            }
            ++bit_pos;
        }
    }
}

// ============================================================================
// 1-Bit Packed Rademacher Input Signs Unpack (bit == 1 -> -1.0f, bit == 0 -> +1.0f)
// ============================================================================
UTQ_HD float su_sign_f32(const uint32_t* su_bits, uint32_t k) {
    const uint32_t bit = (su_bits[k >> 5] >> (k & 31u)) & 1u;
    return bit ? -1.0f : 1.0f;
}

UTQ_HD float apply_su_f32(float x, const uint32_t* su_bits, uint32_t k) {
    const uint32_t bit = (su_bits[k >> 5] >> (k & 31u)) & 1u;
    return bit ? -x : x;
}

inline double apply_su_f64(double v, const uint32_t* su_bits, uint32_t k) {
    const uint32_t bit = (su_bits[k >> 5] >> (k & 31u)) & 1u;
    return bit ? -v : v;
}

// ============================================================================
// Canonical Codebook Table Generation (Single Canonical Signed int8_t LUT)
// ============================================================================
inline double norm_ppf(double p) {
    static constexpr double a[6] = { -3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    static constexpr double b[5] = { -5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01 };
    static constexpr double c[6] = { -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    static constexpr double d[4] = { 7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00 };
    constexpr double plow = 0.02425, phigh = 1.0 - plow;
    if (p < plow) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
    if (p <= phigh) {
        double q = p - 0.5, r = q * q;
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    }
    double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
}

// IEEE-754 FP32 -> FP16 bit-exact round-to-nearest-even (helper for optional FP16 smem decode)
inline uint16_t f32_to_f16_rne(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        uint32_t res = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t res = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
}

// Build canonical signed int8 LUT (`out_i8[full_sz]`), and optionally derive exact 2^-7
// scaled FP32 (`out_f32`), IEEE FP16 (`out_f16`), and/or BF16 (`out_bf16`) decode tables.
// Returns RMS of the positive int8 magnitudes (for folding into row scales).
// Lower half `[0 .. half-1]` is `+m_i8[j]`, upper half `[half .. full-1]` is `-m_i8[j]`.
inline double build_canonical_lut(
    uint32_t cb_id,
    int8_t* out_i8,
    float* out_f32 = nullptr,
    uint16_t* out_f16 = nullptr,
    uint16_t* out_bf16 = nullptr
) {
    const uint32_t half = codebook_half_size(cb_id);
    const uint32_t full = half * 2u;
    const double inv_sqrt2pi = 1.0 / std::sqrt(2.0 * 3.14159265358979323846);
    double raw[512];
    for (uint32_t j = 0u; j < half; ++j) {
        const double p0 = 0.5 + static_cast<double>(j) / static_cast<double>(full);
        const double p1 = 0.5 + static_cast<double>(j + 1u) / static_cast<double>(full);
        const double z0 = (j == 0u) ? 0.0 : norm_ppf(p0);
        const double phi0 = inv_sqrt2pi * std::exp(-0.5 * z0 * z0);
        const double phi1 = (j == half - 1u) ? 0.0 : inv_sqrt2pi * std::exp(-0.5 * std::pow(norm_ppf(p1), 2.0));
        raw[j] = static_cast<double>(full) * (phi0 - phi1);
    }
    const double top = raw[half - 1u];
    double sum_sq = 0.0;
    for (uint32_t j = 0u; j < half; ++j) {
        // Tie-to-even rounding matching Python round() / np.rint()
        const double scaled = 127.0 * raw[j] / top;
        const double fl = std::floor(scaled);
        const double frac = scaled - fl;
        int m = static_cast<int>(fl);
        if (frac > 0.5 || (frac == 0.5 && (m & 1))) ++m;
        if (m < 1) m = 1;
        if (m > 127) m = 127;
        sum_sq += static_cast<double>(m) * static_cast<double>(m);
        const float vpos = static_cast<float>(m) * LUT_UNIT_SCALE;
        if (out_i8) {
            out_i8[j]        = static_cast<int8_t>(m);
            out_i8[j + half] = static_cast<int8_t>(-m);
        }
        if (out_f32) {
            out_f32[j]        = vpos;
            out_f32[j + half] = -vpos;
        }
        if (out_f16) {
            const uint16_t hpos = f32_to_f16_rne(vpos);
            out_f16[j]        = hpos;
            out_f16[j + half] = static_cast<uint16_t>(hpos ^ 0x8000u);
        }
        if (out_bf16) {
            const uint16_t bpos = f32_to_bf16_rne(vpos);
            out_bf16[j]        = bpos;
            out_bf16[j + half] = static_cast<uint16_t>(bpos ^ 0x8000u);
        }
    }
    return std::sqrt(sum_sq / static_cast<double>(half));
}

inline double build_signed_luts(uint32_t cb_id, int8_t* out_i8, uint16_t* out_f16 = nullptr, uint16_t* out_bf16 = nullptr) {
    return build_canonical_lut(cb_id, out_i8, nullptr, out_f16, out_bf16);
}

// Default bpw-optimal cb_scale for N(0,1) Gaussianized weights (folded into row scales on disk)
inline float default_cb_scale(uint32_t bpw_x2) {
    switch (bpw_x2) {
        case 2u:  return 0.90f;
        case 3u:  return 0.96f;
        case 4u:  return 1.00f;
        case 5u:  return 1.04f;
        case 6u:  return 1.08f;
        case 7u:  return 1.10f;
        case 8u:  return 1.10f;
        case 9u:  return 1.10f;
        case 10u: return 1.16f;
        case 11u: return 1.16f;
        case 12u: return 1.22f;
        case 13u: return 1.28f;
        case 14u:
        case 15u:
        case 16u: return 1.18f;
        default:  return 1.10f;
    }
}

// ============================================================================
// Exact Orthonormal Sylvester FWHT-128 (matches CUDA & Metal warp butterfly)
// ============================================================================
inline void fwht128_exact_f32(float v[128]) {
    for (int d = 1; d <= 16; d <<= 1) {
        const int step = d * 4;
        for (int base = 0; base < 128; base += step * 2) {
            for (int i = 0; i < step; ++i) {
                const float a = v[base + i];
                const float b = v[base + i + step];
                v[base + i]        = a + b;
                v[base + i + step] = a - b;
            }
        }
    }
    for (int l = 0; l < 32; ++l) {
        float* p = v + l * 4;
        const float a0 = p[0] + p[1], b0 = p[0] - p[1];
        const float a1 = p[2] + p[3], b1 = p[2] - p[3];
        p[0] = (a0 + a1) * HAD128_INV;
        p[1] = (b0 + b1) * HAD128_INV;
        p[2] = (a0 - a1) * HAD128_INV;
        p[3] = (b0 - b1) * HAD128_INV;
    }
}

inline void fwht128_exact_f64(double v[128]) {
    for (int d = 1; d <= 16; d <<= 1) {
        const int step = d * 4;
        for (int base = 0; base < 128; base += step * 2) {
            for (int i = 0; i < step; ++i) {
                const double a = v[base + i];
                const double b = v[base + i + step];
                v[base + i]        = a + b;
                v[base + i + step] = a - b;
            }
        }
    }
    for (int l = 0; l < 32; ++l) {
        double* p = v + l * 4;
        const double a0 = p[0] + p[1], b0 = p[0] - p[1];
        const double a1 = p[2] + p[3], b1 = p[2] - p[3];
        p[0] = (a0 + a1) * HAD128_INV_F64;
        p[1] = (b0 + b1) * HAD128_INV_F64;
        p[2] = (a0 - a1) * HAD128_INV_F64;
        p[3] = (b0 - b1) * HAD128_INV_F64;
    }
}

// Reference FP64 MatVec `y[orig_N] = W_utq[N, K] @ x_pad[K]` (supports arbitrary K > 16384 & optional orig_shape!)
inline void ref_matvec_f64(
    const uint32_t* trellis, // [N/32, K/8, 4*bpw_x2]
    const float*    scales,  // [N] (2^-7 folded row scales, 0.0 on padded rows >= orig_N)
    const uint32_t* su_bits, // [K/32]
    const int8_t*   lut_i8,  // [codebook_full_size(cb_id)]
    uint32_t cb_id,
    uint32_t bpw_x2,
    uint32_t N,
    uint32_t K,
    const float* x_in,       // [orig_K]
    double* y_out,           // [orig_N]
    uint32_t orig_N = 0u,
    uint32_t orig_K = 0u
) {
    const uint32_t eff_N = (orig_N == 0u) ? N : orig_N;
    const uint32_t eff_K = (orig_K == 0u) ? K : orig_K;
    const uint32_t shift = codebook_shift(cb_id);
    const uint32_t n_rt = N / TILE_ROWS;
    const uint32_t n_cb = K / TILE_COLS;
    const uint32_t nwords = 4u * bpw_x2;

    std::vector<double> x_rot(K, 0.0);
    for (uint32_t blk = 0u; blk < K; blk += 128u) {
        double tmp[128];
        for (uint32_t i = 0u; i < 128u; ++i) {
            const uint32_t k = blk + i;
            const double xv = (k < eff_K) ? static_cast<double>(x_in[k]) : 0.0;
            tmp[i] = apply_su_f64(xv, su_bits, k);
        }
        fwht128_exact_f64(tmp);
        for (uint32_t i = 0u; i < 128u; ++i) x_rot[blk + i] = tmp[i];
    }

    std::vector<double> y_full(N, 0.0);
    for (uint32_t rt = 0u; rt < n_rt; ++rt) {
        for (uint32_t cb = 0u; cb < n_cb; ++cb) {
            const uint32_t* tw = trellis + (static_cast<size_t>(rt) * n_cb + cb) * nwords;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint32_t st[8];
                lane_states_rt(tw, bpw_x2, lane, st);
                double acc = 0.0;
                for (uint32_t q = 0u; q < 8u; ++q) {
                    const int8_t qi = lut_i8[(st[q] * MUL_CONST) >> shift];
                    acc += (static_cast<double>(qi) * (1.0 / 128.0)) * x_rot[cb * 8u + q];
                }
                y_full[rt * 32u + lane] += acc;
            }
        }
    }
    for (uint32_t r = 0u; r < eff_N; ++r) {
        y_out[r] = y_full[r] * static_cast<double>(scales[r]);
    }
}

} // namespace utq
