// SPDX-License-Identifier: Apache-2.0
//
// Minimal zero-dependency C++17 UTQ (`utq.v1`) consumer example:
//   1. Loads `spec/luts.bin` (1,664 bytes) and verifies byte-exact parity with `utq::build_canonical_lut`.
//   2. Reads a single-tensor `utq.v1` `.safetensors` vector from `conformance/vectors/v1/positive/`.
//   3. Runs `utq::ref_matvec_f64` and verifies SPEC §6 L2 agreement against `l2_y_ref_f64` (if JSON passed).
//
// Build:
//   clang++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$(python3 -c 'import utq; print(utq.get_include())')" examples/cpp_reference_decode.cpp -o /tmp/cpp_reference_decode
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include "utq_v1.h"

static bool read_file(const char* path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0);
    return out.empty() || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

static size_t find_key(const std::string& s, const std::string& key, size_t from = 0, size_t limit = std::string::npos) {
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

static bool parse_u64_array(const std::string& s, size_t pos, size_t limit, std::vector<uint64_t>& out) {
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
        if (*p < '0' || *p > '9') return false;
        errno = 0;
        char* next = nullptr;
        const unsigned long long val = std::strtoull(p, &next, 10);
        if (errno != 0 || next == p || next > end) return false;
        out.push_back(static_cast<uint64_t>(val));
        p = next;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
        if (p < end) {
            if (*p != ',') return false;
            ++p;
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
            if (p >= end) return false;
        }
    }
    return !out.empty();
}

static bool parse_f64_array(const std::string& s, size_t pos, std::vector<double>& out) {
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

static bool extract_tensor(
    const std::string& hdr, const uint8_t* payload, size_t payload_len,
    const std::string& name, std::vector<uint64_t>& shape, std::vector<uint8_t>& bytes
) {
    const size_t tpos = find_key(hdr, name);
    if (tpos == std::string::npos) return false;
    const size_t obj_end = hdr.find('}', tpos);
    if (obj_end == std::string::npos) return false;
    const size_t sh_pos = find_key(hdr, "shape", tpos, obj_end);
    const size_t off_pos = find_key(hdr, "data_offsets", tpos, obj_end);
    if (sh_pos == std::string::npos || off_pos == std::string::npos) return false;
    std::vector<uint64_t> offs;
    if (!parse_u64_array(hdr, sh_pos, obj_end, shape) || !parse_u64_array(hdr, off_pos, obj_end, offs)) return false;
    if (offs.size() != 2u || offs[0] > offs[1] || offs[1] > payload_len) return false;
    bytes.assign(payload + static_cast<size_t>(offs[0]), payload + static_cast<size_t>(offs[1]));
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "Usage: %s <luts.bin> <vector.safetensors> [vector.json]\n", argv[0]);
        return 2;
    }

    // 1. Load canonical `spec/luts.bin` and verify byte-exact parity against `utq::build_canonical_lut`
    std::vector<uint8_t> lut_bytes;
    if (!read_file(argv[1], lut_bytes) || lut_bytes.size() != 1664u) {
        std::fprintf(stderr, "ERROR: Failed to read 1664-byte luts.bin from %s\n", argv[1]);
        return 1;
    }
    static constexpr size_t LUT_OFF[3] = {0u, 128u, 640u};
    for (uint32_t cid = 0u; cid < 3u; ++cid) {
        std::vector<int8_t> ref_lut(utq::codebook_full_size(cid));
        utq::build_canonical_lut(cid, ref_lut.data());
        if (std::memcmp(lut_bytes.data() + LUT_OFF[cid], ref_lut.data(), ref_lut.size()) != 0) {
            std::fprintf(stderr, "ERROR: luts.bin mismatch for cb=%u\n", cid);
            return 1;
        }
    }

    // 2. Parse `.safetensors` header and extract `<prefix>.{trellis,scales,signs}`
    std::vector<uint8_t> shard;
    if (!read_file(argv[2], shard) || shard.size() < 8u) {
        std::fprintf(stderr, "ERROR: Failed to read shard %s (missing or < 8 bytes)\n", argv[2]);
        return 1;
    }
    uint64_t hdr_len = 0u;
    std::memcpy(&hdr_len, shard.data(), 8u);
    if (hdr_len > shard.size() - 8u) {
        std::fprintf(stderr, "ERROR: Invalid safetensors header length %llu in %s\n",
                     static_cast<unsigned long long>(hdr_len), argv[2]);
        return 1;
    }
    const std::string hdr(reinterpret_cast<const char*>(shard.data() + 8u), static_cast<size_t>(hdr_len));
    const uint8_t* payload = shard.data() + 8u + static_cast<size_t>(hdr_len);
    const size_t payload_len = shard.size() - 8u - static_cast<size_t>(hdr_len);

    const size_t trel_pos = hdr.find(".trellis\"");
    const size_t q_open = (trel_pos == std::string::npos) ? std::string::npos : hdr.rfind('"', trel_pos);
    if (q_open == std::string::npos || trel_pos <= q_open + 1u) {
        std::fprintf(stderr, "ERROR: No .trellis tensor found in %s\n", argv[2]);
        return 1;
    }
    const std::string prefix = hdr.substr(q_open + 1u, trel_pos - q_open - 1u);

    std::vector<uint64_t> tw_sh, sr_sh, su_sh;
    std::vector<uint8_t> tw_raw, sr_raw, su_raw;
    if (!extract_tensor(hdr, payload, payload_len, prefix + ".trellis", tw_sh, tw_raw) ||
        !extract_tensor(hdr, payload, payload_len, prefix + ".scales", sr_sh, sr_raw)) {
        std::fprintf(stderr, "ERROR: Missing or malformed .trellis / .scales tensor for %s\n", prefix.c_str());
        return 1;
    }
    if (tw_sh.size() != 3u) {
        std::fprintf(stderr, "ERROR: Unsupported trellis rank %zu for %s (minimal example handles 3D dense/embedding)\n",
                     tw_sh.size(), prefix.c_str());
        return 1;
    }
    if (!extract_tensor(hdr, payload, payload_len, prefix + ".signs", su_sh, su_raw)) {
        std::fprintf(stderr, "ERROR: Missing direct %s.signs tensor (signs_alias shards require manifest alias lookup)\n",
                     prefix.c_str());
        return 1;
    }

    const size_t cb_pos = find_key(hdr, "codebook_id");
    const size_t cb_q = (cb_pos == std::string::npos) ? std::string::npos : hdr.find('"', cb_pos);
    const size_t cb_q2 = (cb_q == std::string::npos) ? std::string::npos : hdr.find('"', cb_q + 1u);
    if (cb_q == std::string::npos || cb_q2 == std::string::npos || cb_q2 <= cb_q + 1u) {
        std::fprintf(stderr, "ERROR: Missing scalar codebook_id metadata in %s\n", argv[2]);
        return 1;
    }
    errno = 0;
    char* cb_end = nullptr;
    const char cb_first = hdr[cb_q + 1u];
    const unsigned long long cb_val = (cb_first >= '0' && cb_first <= '9')
        ? std::strtoull(hdr.c_str() + cb_q + 1u, &cb_end, 10)
        : 99u;
    if (errno != 0 || cb_end != hdr.c_str() + cb_q2 || cb_val > 2u) {
        std::fprintf(stderr, "ERROR: Invalid codebook_id metadata in %s\n", argv[2]);
        return 1;
    }
    const uint32_t cb_id = static_cast<uint32_t>(cb_val);

    if (tw_sh[0] == 0u || tw_sh[1] == 0u || tw_sh[2] < 12u || tw_sh[2] > 48u || (tw_sh[2] % 4u) != 0u ||
        tw_sh[0] > std::numeric_limits<uint32_t>::max() / utq::TILE_ROWS ||
        tw_sh[1] > std::numeric_limits<uint32_t>::max() / utq::TILE_COLS) {
        std::fprintf(stderr, "ERROR: Invalid or overflowing trellis shape in %s\n", argv[2]);
        return 1;
    }
    const uint32_t N = static_cast<uint32_t>(tw_sh[0] * utq::TILE_ROWS);
    const uint32_t K = static_cast<uint32_t>(tw_sh[1] * utq::TILE_COLS);
    const uint32_t bpw_x2 = static_cast<uint32_t>(tw_sh[2] / 4u);
    const bool valid_pair = (bpw_x2 <= 7u) ? (cb_id == 0u) : (cb_id == 1u || cb_id == 2u);
    if (!valid_pair || (K % utq::HADAMARD_BLOCK) != 0u) {
        std::fprintf(stderr, "ERROR: Invalid (bpw_x2=%u, cb_id=%u) pair or K=%u alignment in %s\n",
                     bpw_x2, cb_id, K, argv[2]);
        return 1;
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const uint64_t word_bytes = tw_sh[2] * 4u;
    if (tw_sh[0] > max_sz / tw_sh[1] ||
        (tw_sh[0] * tw_sh[1]) > max_sz / word_bytes ||
        tw_raw.size() != static_cast<size_t>(tw_sh[0] * tw_sh[1] * word_bytes) ||
        sr_raw.size() != static_cast<size_t>(N) * 4u ||
        su_raw.size() != static_cast<size_t>(K / 32u) * 4u) {
        std::fprintf(stderr, "ERROR: Tensor byte span mismatch in %s\n", argv[2]);
        return 1;
    }

    uint32_t orig_N = N, orig_K = K;
    const size_t os_pos = find_key(hdr, "orig_shapes_json");
    if (os_pos != std::string::npos) {
        const size_t meta_end = hdr.find('}', os_pos);
        std::vector<uint64_t> os;
        if (!parse_u64_array(hdr, os_pos, meta_end, os) || os.size() != 2u ||
            os[0] == 0u || os[0] > N || os[1] == 0u || os[1] > K) {
            std::fprintf(stderr, "ERROR: Invalid or out-of-range orig_shapes_json in %s\n", argv[2]);
            return 1;
        }
        orig_N = static_cast<uint32_t>(os[0]);
        orig_K = static_cast<uint32_t>(os[1]);
    }

    std::vector<uint32_t> trellis(tw_raw.size() / 4u), signs(su_raw.size() / 4u);
    std::vector<float> scales(sr_raw.size() / 4u);
    std::memcpy(trellis.data(), tw_raw.data(), tw_raw.size());
    std::memcpy(scales.data(), sr_raw.data(), sr_raw.size());
    std::memcpy(signs.data(), su_raw.data(), su_raw.size());

    // 3. Run `utq::ref_matvec_f64` and verify SPEC §6 L2 agreement (when conformance JSON is supplied)
    std::vector<float> x(orig_K, 1.0f / std::sqrt(static_cast<float>(orig_K)));
    std::vector<double> y_ref;
    if (argc == 4) {
        std::vector<uint8_t> jbytes;
        if (!read_file(argv[3], jbytes)) {
            std::fprintf(stderr, "ERROR: Failed to read conformance JSON %s\n", argv[3]);
            return 1;
        }
        const std::string jtxt(reinterpret_cast<const char*>(jbytes.data()), jbytes.size());
        const size_t xpos = find_key(jtxt, "l2_x_f32"), ypos = find_key(jtxt, "l2_y_ref_f64");
        std::vector<double> xv;
        if (xpos == std::string::npos || ypos == std::string::npos ||
            !parse_f64_array(jtxt, xpos, xv) || !parse_f64_array(jtxt, ypos, y_ref) ||
            xv.size() != orig_K || y_ref.size() != orig_N) {
            std::fprintf(stderr, "ERROR: Invalid l2_x_f32 / l2_y_ref_f64 vectors in %s\n", argv[3]);
            return 1;
        }
        for (uint32_t k = 0u; k < orig_K; ++k) x[k] = static_cast<float>(xv[k]);
    }

    const auto* lut_cb = reinterpret_cast<const int8_t*>(lut_bytes.data() + LUT_OFF[cb_id]);
    std::vector<double> y(orig_N, 0.0);
    utq::ref_matvec_f64(trellis.data(), scales.data(), signs.data(), lut_cb, cb_id, bpw_x2, N, K, x.data(), y.data(), orig_N, orig_K);

    double max_err = 0.0;
    for (uint32_t r = 0u; r < orig_N; ++r) {
        if (!std::isfinite(y[r])) {
            std::fprintf(stderr, "ERROR: Non-finite output at row %u\n", r);
            return 1;
        }
        if (!y_ref.empty()) {
            const double err = std::fabs(y[r] - y_ref[r]);
            max_err = std::fmax(max_err, err);
            if (err > 1e-11 + 1e-11 * std::fabs(y_ref[r])) {
                std::fprintf(stderr, "ERROR: row %u FP64 mismatch got=%.15f ref=%.15f (err=%.3e)\n", r, y[r], y_ref[r], err);
                return 1;
            }
        }
    }
    std::printf(
        "utq cpp_reference_decode PASS | luts.bin=OK (3/3) | %s [%ux%u -> %ux%u] %.1f bpw cb=%u | "
        "y[0..2]=[%.6f, %.6f, %.6f] | max_abs_err=%.3e\n",
        prefix.c_str(), orig_N, orig_K, N, K, 0.5 * bpw_x2, cb_id,
        y[0], orig_N > 1u ? y[1] : 0.0, orig_N > 2u ? y[2] : 0.0, max_err
    );
    return 0;
}
