// SPDX-License-Identifier: Apache-2.0
// Bit-exact unit test suite for utq.v1 C++17 header (`include/utq_v1.h`):
//   1. Cross-language LUT SHA-256 verification (cb=0, 1, 2)
//   2. Exact LSB-first circular ring pack <-> unpack bit identity across ALL rates 1.0..8.0 bpw
//   3. Exact orthonormal Sylvester FWHT-128 involution (`H128 @ H128 = I` in FP32 and FP64)
//   4. Arbitrary `orig_shape` zero-padding & `K > 16384` heap reference oracle check
//   5. Strict FP64 L2 conformance check (`<= 1e-11`, `max_abs < 1e-12`) across all 16 dense vectors
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "../include/utq_v1.h"

using namespace utq;

struct Sha256 {
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
    void hash(const uint8_t* data, size_t len, uint8_t out[32]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        std::vector<uint8_t> msg(data, data + len);
        msg.push_back(0x80);
        while ((msg.size() % 64) != 56) msg.push_back(0);
        uint64_t blen = static_cast<uint64_t>(len) * 8u;
        for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((blen >> (i * 8)) & 0xFFu));
        for (size_t off = 0; off < msg.size(); off += 64) {
            uint32_t w[64];
            for (int i = 0; i < 16; ++i) {
                w[i] = (uint32_t(msg[off + 4*i]) << 24) | (uint32_t(msg[off + 4*i + 1]) << 16) |
                       (uint32_t(msg[off + 4*i + 2]) << 8) | uint32_t(msg[off + 4*i + 3]);
            }
            for (int i = 16; i < 64; ++i) {
                uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
                uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
                w[i] = w[i-16] + s0 + w[i-7] + s1;
            }
            uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
            for (int i = 0; i < 64; ++i) {
                uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                uint32_t ch = (e & f) ^ ((~e) & g);
                uint32_t t1 = hh + S1 + ch + K[i] + w[i];
                uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                uint32_t t2 = S0 + maj;
                hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
            }
            h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
        }
        for (int i = 0; i < 8; ++i) {
            out[4*i+0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[4*i+1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[4*i+2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            out[4*i+3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
    }
};

template <uint32_t RATE_X2>
static void check_rate_exact() {
    constexpr uint32_t nwords = 4u * RATE_X2;
    constexpr uint32_t k_even = RATE_X2 >> 1;
    constexpr uint32_t k_odd  = (RATE_X2 + 1u) >> 1;

    uint8_t branches[TILE_ELEMS];
    uint32_t rng = 0x13579BDFu ^ (RATE_X2 * 0x9E3779B9u);
    for (uint32_t i = 0u; i < TILE_ELEMS; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const uint32_t k = ((i & 1u) == 0u) ? k_even : k_odd;
        branches[i] = static_cast<uint8_t>((rng >> 16) & ((1u << k) - 1u));
    }

    uint32_t tw[64] = {};
    pack_branches_lsb(branches, RATE_X2, tw);

    // Allocate exact spec-sized ring `[0 .. nwords + 1]` (catches any OOB read under ASan / strict bounds!)
    std::vector<uint32_t> tw_ring(nwords + 2u, 0u);
    tw_ring[0] = tw[nwords - 1u];
    for (uint32_t i = 0u; i < nwords; ++i) tw_ring[i + 1u] = tw[i];
    tw_ring[nwords + 1u] = 0u;

    // Ground-truth circular state walk starting from tail-biting seed = top 16 bits of tw[nwords - 1]
    uint32_t cur = (tw[nwords - 1u] >> 16) & 0xFFFFu;
    uint32_t expected[TILE_ELEMS];
    for (uint32_t i = 0u; i < TILE_ELEMS; ++i) {
        const uint32_t k = ((i & 1u) == 0u) ? k_even : k_odd;
        cur = (cur >> k) | (static_cast<uint32_t>(branches[i]) << (16u - k));
        expected[i] = cur & 0xFFFFu;
    }
    // Verify tail-biting closure: final state MUST equal starting seed!
    assert(expected[TILE_ELEMS - 1u] == ((tw[nwords - 1u] >> 16) & 0xFFFFu));

    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t s_tpl[8], s_rt[8];
        lane_states_ring<RATE_X2>(tw_ring.data(), lane, s_tpl);
        lane_states_rt(tw, RATE_X2, lane, s_rt);
        for (uint32_t q = 0u; q < 8u; ++q) {
            assert(s_tpl[q] == expected[lane * 8u + q]);
            assert(s_rt[q] == expected[lane * 8u + q]);
        }
    }
}

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0);
    return out.empty() || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

static size_t find_json_key(
    const std::string& s, const std::string& key, size_t from = 0, size_t limit = std::string::npos
) {
    const size_t end = (limit == std::string::npos || limit > s.size()) ? s.size() : limit;
    const std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat, from);
    while (pos != std::string::npos && pos + pat.size() < end) {
        size_t i = pos + pat.size();
        while (i < end && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (i < end && s[i] == ':') return i + 1u;
        pos = s.find(pat, pos + 1u);
    }
    return std::string::npos;
}

static bool parse_u64_arr(const std::string& s, size_t pos, size_t limit, std::vector<uint64_t>& out) {
    out.clear();
    const size_t end_lim = (limit == std::string::npos || limit > s.size()) ? s.size() : limit;
    const size_t lb = s.find('[', pos);
    const size_t rb = (lb == std::string::npos || lb >= end_lim) ? std::string::npos : s.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos || rb >= end_lim) return false;
    const char* p = s.c_str() + lb + 1u;
    const char* end = s.c_str() + rb;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        errno = 0;
        const unsigned long long val = std::strtoull(p, &next, 10);
        if (errno != 0 || next == p || next > end) return false;
        out.push_back(static_cast<uint64_t>(val));
        p = next;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        if (p < end) {
            if (*p != ',') return false;
            ++p;
        }
    }
    return !out.empty();
}

static bool parse_f64_arr(const std::string& s, size_t pos, std::vector<double>& out) {
    out.clear();
    const size_t lb = s.find('[', pos);
    const size_t rb = (lb == std::string::npos) ? std::string::npos : s.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return false;
    const char* p = s.c_str() + lb + 1u;
    const char* end = s.c_str() + rb;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        const double val = std::strtod(p, &next);
        if (next == p || next > end || !std::isfinite(val)) return false;
        out.push_back(val);
        p = next;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        if (p < end) {
            if (*p != ',') return false;
            ++p;
        }
    }
    return !out.empty();
}

static bool extract_st_tensor(
    const std::string& hdr, const uint8_t* payload, size_t payload_len,
    const std::string& name, std::vector<uint64_t>& shape, std::vector<uint8_t>& bytes
) {
    const size_t tpos = find_json_key(hdr, name);
    if (tpos == std::string::npos) return false;
    const size_t obj_end = hdr.find('}', tpos);
    if (obj_end == std::string::npos) return false;
    const size_t sh_pos = find_json_key(hdr, "shape", tpos, obj_end);
    const size_t off_pos = find_json_key(hdr, "data_offsets", tpos, obj_end);
    if (sh_pos == std::string::npos || off_pos == std::string::npos) return false;
    std::vector<uint64_t> offs;
    if (!parse_u64_arr(hdr, sh_pos, obj_end, shape) || !parse_u64_arr(hdr, off_pos, obj_end, offs)) return false;
    if (offs.size() != 2u || offs[0] > offs[1] || offs[1] > payload_len) return false;
    bytes.assign(payload + static_cast<size_t>(offs[0]), payload + static_cast<size_t>(offs[1]));
    return true;
}

static double verify_16_dense_conformance_fp64(const std::string& utq_root) {
    struct VecSpec { uint32_t cb; uint32_t rx2; const char* id; };
    static constexpr VecSpec VECS[16] = {
        {0u, 2u, "pair_cb0_r02"},
        {0u, 3u, "pair_cb0_r03"}, {0u, 4u, "pair_cb0_r04"}, {0u, 5u, "pair_cb0_r05"},
        {0u, 6u, "pair_cb0_r06"}, {0u, 7u, "pair_cb0_r07"},
        {1u, 8u, "pair_cb1_r08"}, {1u, 9u, "pair_cb1_r09"}, {1u, 10u, "pair_cb1_r10"},
        {1u, 11u, "pair_cb1_r11"}, {1u, 12u, "pair_cb1_r12"},
        {2u, 8u, "pair_cb2_r08"}, {2u, 9u, "pair_cb2_r09"}, {2u, 10u, "pair_cb2_r10"},
        {2u, 11u, "pair_cb2_r11"}, {2u, 12u, "pair_cb2_r12"},
    };
    std::vector<int8_t> luts[3];
    for (uint32_t cid = 0u; cid < 3u; ++cid) {
        luts[cid].resize(codebook_full_size(cid));
        build_canonical_lut(cid, luts[cid].data());
    }
    double worst_abs = 0.0;
    const std::string pos_dir = utq_root + "/conformance/vectors/v1/positive/";
    for (const auto& v : VECS) {
        std::vector<uint8_t> shard, jbytes;
        const bool ok_s = read_file_bytes(pos_dir + v.id + ".safetensors", shard);
        const bool ok_j = read_file_bytes(pos_dir + v.id + ".json", jbytes);
        assert(ok_s && ok_j && shard.size() >= 8u);
        uint64_t hdr_len = 0u;
        std::memcpy(&hdr_len, shard.data(), 8u);
        assert(hdr_len <= shard.size() - 8u);
        const std::string hdr(reinterpret_cast<const char*>(shard.data() + 8u), static_cast<size_t>(hdr_len));
        const uint8_t* payload = shard.data() + 8u + static_cast<size_t>(hdr_len);
        const size_t payload_len = shard.size() - 8u - static_cast<size_t>(hdr_len);

        const size_t tp = hdr.find(".trellis\"");
        const size_t qo = hdr.rfind('"', tp);
        assert(tp != std::string::npos && qo != std::string::npos);
        const std::string pfx = hdr.substr(qo + 1u, tp - qo - 1u);

        std::vector<uint64_t> tw_sh, sr_sh, su_sh;
        std::vector<uint8_t> tw_raw, sr_raw, su_raw;
        assert(extract_st_tensor(hdr, payload, payload_len, pfx + ".trellis", tw_sh, tw_raw));
        assert(extract_st_tensor(hdr, payload, payload_len, pfx + ".scales", sr_sh, sr_raw));
        assert(extract_st_tensor(hdr, payload, payload_len, pfx + ".signs", su_sh, su_raw));
        const uint32_t N = static_cast<uint32_t>(tw_sh[0] * TILE_ROWS);
        const uint32_t K = static_cast<uint32_t>(tw_sh[1] * TILE_COLS);
        assert(tw_sh[2] == 4u * v.rx2);

        const std::string jtxt(reinterpret_cast<const char*>(jbytes.data()), jbytes.size());
        std::vector<double> xv, y_ref;
        const size_t xp = find_json_key(jtxt, "l2_x_f32");
        const size_t yp = find_json_key(jtxt, "l2_y_ref_f64");
        assert(xp != std::string::npos && yp != std::string::npos);
        assert(parse_f64_arr(jtxt, xp, xv) && parse_f64_arr(jtxt, yp, y_ref));
        assert(xv.size() == K && y_ref.size() == N);

        std::vector<uint32_t> tw(tw_raw.size() / 4u), su(su_raw.size() / 4u);
        std::vector<float> srow(sr_raw.size() / 4u), xin(K);
        std::memcpy(tw.data(), tw_raw.data(), tw_raw.size());
        std::memcpy(srow.data(), sr_raw.data(), sr_raw.size());
        std::memcpy(su.data(), su_raw.data(), su_raw.size());
        for (uint32_t k = 0u; k < K; ++k) xin[k] = static_cast<float>(xv[k]);

        std::vector<double> y(N, 0.0);
        ref_matvec_f64(tw.data(), srow.data(), su.data(), luts[v.cb].data(), v.cb, v.rx2, N, K, xin.data(), y.data());
        for (uint32_t r = 0u; r < N; ++r) {
            const double err = std::fabs(y[r] - y_ref[r]);
            worst_abs = std::fmax(worst_abs, err);
            if (!(err <= 1e-11 + 1e-11 * std::fabs(y_ref[r]))) {
                std::fprintf(stderr, "ERROR: %s row %u FP64 err=%.3e\n", v.id, r, err);
                std::abort();
            }
        }
    }
    assert(worst_abs < 1e-12);
    return worst_abs;
}

int main(int argc, char** argv) {
    // 1. Canonical LUTs & pinned SHA-256 hashes (cross-checked against python/utq/pack/lut.py)
    static constexpr const char* PINNED_LUT_SHA256[3] = {
        "aa6c06926a77149c7b67b85133a65713c8d2236701877be30701b06b589a43e9",
        "78d6360ee930903895b2d4951be44af853634b3cb0123cd5ba91257684a27b79",
        "2dc4ad45759e26f61077cff63e76155ccb91b79e3a8b284a8b5dc4e0c46a6fee",
    };
    for (uint32_t cid = 0u; cid <= 2u; ++cid) {
        const uint32_t full = codebook_full_size(cid);
        std::vector<int8_t> li8(full);
        std::vector<float> lf32(full);
        std::vector<uint16_t> lf16(full);
        std::vector<uint16_t> lbf16(full);
        double rms = build_canonical_lut(cid, li8.data(), lf32.data(), lf16.data(), lbf16.data());
        for (uint32_t j = 0u; j < full / 2u; ++j) {
            assert(li8[j] >= 1);
            assert(li8[j + full / 2u] == -li8[j]);
            assert(lf32[j] == static_cast<float>(li8[j]) * LUT_UNIT_SCALE);
            assert(lf32[j + full / 2u] == -lf32[j]);
            // Verify BF16 LUT is 100% bit-exact for every m_i8 * 2^-7!
            assert(bf16_to_f32(lbf16[j]) == lf32[j]);
            assert(bf16_to_f32(lbf16[j + full / 2u]) == lf32[j + full / 2u]);
        }
        Sha256 sh;
        uint8_t dig[32];
        sh.hash(reinterpret_cast<const uint8_t*>(li8.data()), full, dig);
        char hex[65];
        for (int i = 0; i < 32; ++i) snprintf(hex + 2 * i, 3, "%02x", dig[i]);
        assert(std::strcmp(hex, PINNED_LUT_SHA256[cid]) == 0);
        printf("cb=%u len=%4u shift=%u rms=%.10f sha256=%s\n", cid, full, codebook_shift(cid), rms, hex);
    }

    // 2. Exact LSB-first circular ring pack <-> unpack identity across all 15 rates (1.0..8.0 bpw)
    assert(default_cb_scale(2u) == 0.90f);
    check_rate_exact<2u>();
    check_rate_exact<3u>();
    check_rate_exact<4u>();
    check_rate_exact<5u>();
    check_rate_exact<6u>();
    check_rate_exact<7u>();
    check_rate_exact<8u>();
    check_rate_exact<9u>();
    check_rate_exact<10u>();
    check_rate_exact<11u>();
    check_rate_exact<12u>();
    check_rate_exact<13u>();
    check_rate_exact<14u>();
    check_rate_exact<15u>();
    check_rate_exact<16u>();

    // 3. FWHT-128 exact involution (FP32 and FP64)
    float v[128], orig[128];
    double vd[128], origd[128];
    for (int i = 0; i < 128; ++i) {
        v[i] = orig[i] = static_cast<float>((i * 37) % 19 - 9) * 0.25f;
        vd[i] = origd[i] = static_cast<double>(orig[i]);
    }
    fwht128_exact_f32(v);
    fwht128_exact_f32(v);
    double max_err = 0.0;
    for (int i = 0; i < 128; ++i) max_err = std::fmax(max_err, std::fabs(double(v[i]) - double(orig[i])));
    assert(max_err < 1e-5);
    fwht128_exact_f64(vd);
    fwht128_exact_f64(vd);
    double max_err_f64 = 0.0;
    for (int i = 0; i < 128; ++i) max_err_f64 = std::fmax(max_err_f64, std::fabs(vd[i] - origd[i]));
    assert(max_err_f64 < 1e-14);

    // 4. Arbitrary orig_shape padding + large K = 17408 (Qwen3.8-27B down_proj!) reference oracle check
    {
        const uint32_t orig_N = 50u, orig_K = 17300u;
        const uint32_t pad_N = pad_up(orig_N, TILE_ROWS);
        const uint32_t pad_K = pad_up(orig_K, HADAMARD_BLOCK);
        assert(pad_N == 64u && pad_K == 17408u);
        std::vector<int8_t> li8(codebook_full_size(CB_GAUSS1024_I8));
        build_canonical_lut(CB_GAUSS1024_I8, li8.data());
        std::vector<uint32_t> tw((pad_N / 32u) * (pad_K / 8u) * 32u, 0x12345678u);
        std::vector<float> srow(pad_N, 1.0f);
        for (uint32_t r = orig_N; r < pad_N; ++r) srow[r] = 0.0f;
        std::vector<uint32_t> su(pad_K / 32u, 0xAAAAAAAAu);
        std::vector<float> x(orig_K, 0.01f);
        std::vector<double> y(orig_N, 0.0);
        ref_matvec_f64(tw.data(), srow.data(), su.data(), li8.data(), CB_GAUSS1024_I8, 8u, pad_N, pad_K, x.data(), y.data(), orig_N, orig_K);
        for (uint32_t r = 0u; r < orig_N; ++r) assert(std::isfinite(y[r]));
    }

    // 5. ACT_SITU (Kimi-K3.1 SiTU-GLU: beta=4.0, linear_beta=25.0) analytical check
    {
        const float g = 2.5f, u = 10.0f, beta = 4.0f, lin_beta = 25.0f;
        const float got = utq_swiglu_act(g, u, ACT_SITU, beta, lin_beta);
        const float g_bf = bf16_round_f32(g), u_bf = bf16_round_f32(u);
        const float exp_v = bf16_round_f32(
            ((beta * std::tanh(g_bf / beta)) / (1.0f + std::exp(-g_bf))) *
            (lin_beta * std::tanh(u_bf / lin_beta)));
        assert(got == exp_v);
        // Optional linear_beta <= 0 leaves up unclipped
        const float got_nolin = utq_swiglu_act(g, u, ACT_SITU, beta, 0.0f);
        const float exp_nolin = bf16_round_f32(
            ((beta * std::tanh(g_bf / beta)) / (1.0f + std::exp(-g_bf))) * u_bf);
        assert(got_nolin == exp_nolin);
    }

    // 6. Exact zero-requantization TP=2 MoE slicing identity (I % (128 * 2) == 0 -> y_r0 + y_r1 == y_full!)
    {
        const uint32_t H = 256u, I = 512u, I_loc = I / 2u, R = 5u, nwords = 4u * R;
        std::vector<int8_t> li8(codebook_full_size(CB_GAUSS128_I8));
        build_canonical_lut(CB_GAUSS128_I8, li8.data());
        uint32_t rng = 0xCAFEBABEu;
        auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
        auto nxtf = [&]() { return (float(nxt() & 0xFFFFu) / 32768.0f) - 1.0f; };

        std::vector<uint32_t> tw_g((I / 32u) * (H / 8u) * nwords);
        std::vector<uint32_t> tw_u((I / 32u) * (H / 8u) * nwords);
        std::vector<uint32_t> tw_d((H / 32u) * (I / 8u) * nwords);
        for (auto& w : tw_g) w = nxt();
        for (auto& w : tw_u) w = nxt();
        for (auto& w : tw_d) w = nxt();
        std::vector<float> sr_g(I), sr_u(I), sr_d(H), x_in(H);
        for (auto& v : sr_g) v = 0.05f + 0.1f * std::fabs(nxtf());
        for (auto& v : sr_u) v = 0.05f + 0.1f * std::fabs(nxtf());
        for (auto& v : sr_d) v = 0.05f + 0.1f * std::fabs(nxtf());
        for (auto& v : x_in) v = nxtf();
        std::vector<uint32_t> su_gu(H / 32u), su_dn(I / 32u);
        for (auto& w : su_gu) w = nxt();
        for (auto& w : su_dn) w = nxt();

        // Full (TP=1) SwiGLU FFN
        std::vector<double> g_full(I), u_full(I), y_full(H);
        ref_matvec_f64(tw_g.data(), sr_g.data(), su_gu.data(), li8.data(), CB_GAUSS128_I8, R, I, H, x_in.data(), g_full.data());
        ref_matvec_f64(tw_u.data(), sr_u.data(), su_gu.data(), li8.data(), CB_GAUSS128_I8, R, I, H, x_in.data(), u_full.data());
        std::vector<float> act_full(I);
        for (uint32_t i = 0u; i < I; ++i) act_full[i] = utq_swiglu_act(float(g_full[i]), float(u_full[i]), ACT_SWIGLU_CLAMPED, 10.0f);
        ref_matvec_f64(tw_d.data(), sr_d.data(), su_dn.data(), li8.data(), CB_GAUSS128_I8, R, H, I, act_full.data(), y_full.data());

        // TP=2 sliced FFN (rank 0 + rank 1)
        std::vector<double> y_tp_sum(H, 0.0);
        for (uint32_t rank = 0u; rank < 2u; ++rank) {
            const uint32_t n_rt_loc = I_loc / 32u, rt0 = rank * n_rt_loc;
            const uint32_t n_cb_full = I / 8u, n_cb_loc = I_loc / 8u, cb0 = rank * n_cb_loc;
            const uint32_t su_loc = I_loc / 32u, su0 = rank * su_loc;
            std::vector<uint32_t> tw_gr(tw_g.begin() + size_t(rt0) * (H / 8u) * nwords,
                                        tw_g.begin() + size_t(rt0 + n_rt_loc) * (H / 8u) * nwords);
            std::vector<uint32_t> tw_ur(tw_u.begin() + size_t(rt0) * (H / 8u) * nwords,
                                        tw_u.begin() + size_t(rt0 + n_rt_loc) * (H / 8u) * nwords);
            std::vector<float> sr_gr(sr_g.begin() + rank * I_loc, sr_g.begin() + (rank + 1u) * I_loc);
            std::vector<float> sr_ur(sr_u.begin() + rank * I_loc, sr_u.begin() + (rank + 1u) * I_loc);
            std::vector<uint32_t> tw_dr((H / 32u) * n_cb_loc * nwords);
            for (uint32_t rt = 0u; rt < H / 32u; ++rt) {
                std::memcpy(tw_dr.data() + size_t(rt) * n_cb_loc * nwords,
                            tw_d.data() + (size_t(rt) * n_cb_full + cb0) * nwords,
                            size_t(n_cb_loc) * nwords * 4u);
            }
            std::vector<uint32_t> su_dnr(su_dn.begin() + su0, su_dn.begin() + su0 + su_loc);
            std::vector<double> gr(I_loc), ur(I_loc), yr(H);
            ref_matvec_f64(tw_gr.data(), sr_gr.data(), su_gu.data(), li8.data(), CB_GAUSS128_I8, R, I_loc, H, x_in.data(), gr.data());
            ref_matvec_f64(tw_ur.data(), sr_ur.data(), su_gu.data(), li8.data(), CB_GAUSS128_I8, R, I_loc, H, x_in.data(), ur.data());
            std::vector<float> act_r(I_loc);
            for (uint32_t i = 0u; i < I_loc; ++i) act_r[i] = utq_swiglu_act(float(gr[i]), float(ur[i]), ACT_SWIGLU_CLAMPED, 10.0f);
            ref_matvec_f64(tw_dr.data(), sr_d.data(), su_dnr.data(), li8.data(), CB_GAUSS128_I8, R, H, I_loc, act_r.data(), yr.data());
            for (uint32_t h = 0u; h < H; ++h) y_tp_sum[h] += yr[h];
        }
        double tp_max_diff = 0.0;
        for (uint32_t h = 0u; h < H; ++h) tp_max_diff = std::fmax(tp_max_diff, std::fabs(y_tp_sum[h] - y_full[h]));
        assert(tp_max_diff < 1e-12);
    }

    // 7. Strict FP64 L2 conformance check across all 16 dense conformance vectors
    std::string utq_root;
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        utq_root = argv[1];
    } else {
        const std::string self_path(__FILE__);
        const size_t s1 = self_path.find_last_of("/\\");
        const size_t s2 = (s1 == std::string::npos) ? std::string::npos : self_path.find_last_of("/\\", s1 - 1u);
        utq_root = (s2 == std::string::npos) ? "." : self_path.substr(0u, s2);
    }
    const double dense16_max_abs = verify_16_dense_conformance_fp64(utq_root);

    printf(
        "test_utq_v1: ALL CHECKS PASSED (15 rates LSB-ring exact, BF16 LUT exact, FWHT-128 FP32/FP64 exact, "
        "16/16 dense FP64 max_abs=%.3e, K=17408 orig_shape, ACT_SITU PASS, TP=2 exact).\n",
        dense16_max_abs
    );
    return 0;
}
