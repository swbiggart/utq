// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../include/utq_v1.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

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
    const auto gate_shape = "[" + std::to_string(E) + "," + std::to_string(I) + "]";
    const auto down_shape = "[" + std::to_string(E) + "," + std::to_string(H) + "]";
    auto vector_shape = [](size_t n) { return "[" + std::to_string(n) + "]"; };
    std::vector<Entry> entries = {
        {pfx + "gate_proj.trellis_flat", "U32", vector_shape(g_tw.size()), g_tw.data(), g_tw.size() * 4u, 0u},
        {pfx + "gate_proj.scales",       "F32", gate_shape, g_sr.data(), g_sr.size() * 4u, 0u},
        {pfx + "gate_proj.signs",        "U32", vector_shape(H / 32u), gu_su.data(), gu_su.size() * 4u, 0u},
        {pfx + "up_proj.trellis_flat",   "U32", vector_shape(u_tw.size()), u_tw.data(), u_tw.size() * 4u, 0u},
        {pfx + "up_proj.scales",         "F32", gate_shape, u_sr.data(), u_sr.size() * 4u, 0u},
        {pfx + "down_proj.trellis_flat", "U32", vector_shape(d_tw.size()), d_tw.data(), d_tw.size() * 4u, 0u},
        {pfx + "down_proj.scales",       "F32", down_shape, d_sr.data(), d_sr.size() * 4u, 0u},
        {pfx + "down_proj.signs",        "U32", vector_shape(I / 32u), dn_su.data(), dn_su.size() * 4u, 0u},
        {pfx + "gate_proj.expert_bpw_x2",      "U8", vector_shape(E), g_r.data(),  g_r.size(),  0u},
        {pfx + "gate_proj.expert_codebook_id", "U8", vector_shape(E), g_cb.data(), g_cb.size(), 0u},
        {pfx + "up_proj.expert_bpw_x2",        "U8", vector_shape(E), u_r.data(),  u_r.size(),  0u},
        {pfx + "up_proj.expert_codebook_id",   "U8", vector_shape(E), u_cb.data(), u_cb.size(), 0u},
        {pfx + "down_proj.expert_bpw_x2",      "U8", vector_shape(E), d_r.data(),  d_r.size(),  0u},
        {pfx + "down_proj.expert_codebook_id", "U8", vector_shape(E), d_cb.data(), d_cb.size(), 0u},
    };
    size_t cur = 0u;
    for (auto& e : entries) { e.off = cur; cur += e.bytes; }
    bool has_high = false;
    for (const auto* vr : {&g_r, &u_r, &d_r}) {
        for (uint8_t r : *vr) {
            if (r >= 13u) has_high = true;
        }
    }
    char mhex[32];
    snprintf(mhex, sizeof(mhex), "0x%08X", utq::MUL_CONST);
    std::string hdr = "{\"__metadata__\":{\"mul_const\":\"" + std::string(mhex) +
                      "\",\"bit_order\":\"lsb_ring\"" +
                      ",\"required_features_json\":\""
                      "[\\\"lsb_ring\\\",\\\"packed_1bit_u32_signs\\\",\\\"per_expert_bpw\\\"" +
                      std::string(has_high ? ",\\\"rate_high\\\"" : "") +
                      "]\"" +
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
