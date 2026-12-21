// SPDX-License-Identifier: Apache-2.0
//
// Minimal pure-C11 example exercising the UTQ Metal runtime C ABI (`utq_metal_runtime.h`).
//
// Compile syntax check:
/*
 * cc -O2 -std=c11 -Wall -Wextra -Werror -I"$(python3 -c 'import utq; print(utq.get_include())')" \
 * -I./kernels/metal -fsyntax-only examples/metal_runtime.c
 */
//
// Link against prebuilt `libutq_metal_runtime.dylib` (macOS Apple Silicon):
/*
 * cc -O2 -std=c11 -Wall -Wextra -Werror \
 * -I"$(python3 -c 'import utq; print(utq.get_include())')" \
 * -L"$(python3 -c 'import utq; print(utq.get_lib_dir())')" \
 * -Wl,-rpath,"$(python3 -c 'import utq; print(utq.get_lib_dir())')" \
 * examples/metal_runtime.c -lutq_metal_runtime -o /tmp/utq_metal_runtime_example
 */
//
// Run on Apple Silicon:
//   /tmp/utq_metal_runtime_example <utq_metal.metallib> <moe_layer_shard.safetensors> [layer_idx]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "utq_metal_runtime.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <utq_metal.metallib> <moe_layer_shard.safetensors> [layer_idx]\n", argv[0]);
        return 2;
    }
    const char* metallib_path = argv[1];
    const char* shard_path = argv[2];
    const uint32_t layer_idx = (argc >= 4) ? (uint32_t)strtoul(argv[3], NULL, 10) : 0u;

    char err[512] = {0};
    UtqMetalCtx* ctx = utq_metal_init(metallib_path, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "utq_metal_init failed: %s\n", err[0] ? err : "(unknown)");
        return 1;
    }

    int rc = utq_metal_load_moe_shard(
        ctx,
        layer_idx,
        shard_path,
        UTQ_BPW_X2_AUTO,
        UTQ_CODEBOOK_AUTO,
        err,
        sizeof(err)
    );
    if (rc != 0) {
        fprintf(stderr, "utq_metal_load_moe_shard failed (rc=%d): %s\n", rc, err[0] ? err : "(unknown)");
        utq_metal_destroy(ctx);
        return 1;
    }

    uint32_t num_experts = 0u, hidden = 0u, inter = 0u;
    if (utq_metal_layer_dims(ctx, layer_idx, &num_experts, &hidden, &inter) != 0 ||
        num_experts == 0u || hidden == 0u) {
        fprintf(stderr, "utq_metal_layer_dims failed for layer %u\n", layer_idx);
        utq_metal_destroy(ctx);
        return 1;
    }

    const uint32_t n_tokens = 1u;
    const uint32_t topk = 1u;
    float* x_in = (float*)calloc((size_t)n_tokens * hidden, sizeof(float));
    float* y_out = (float*)calloc((size_t)n_tokens * hidden, sizeof(float));
    uint32_t expert_ids[1] = {0u};
    float weights[1] = {1.0f};
    if (!x_in || !y_out) {
        free(x_in);
        free(y_out);
        utq_metal_destroy(ctx);
        return 1;
    }
    x_in[0] = 1.0f;

    // Use UTQ_EXEC_DECODE (0u) for decode/verify or UTQ_METAL_MOE_PREFILL (1u) for grouped prefill.
    const uint32_t exec_mode = (n_tokens > 1u) ? UTQ_METAL_MOE_PREFILL : UTQ_EXEC_DECODE;
    double gpu_us = 0.0;
    rc = utq_metal_moe_forward_f32_ex(
        ctx,
        layer_idx,
        x_in,
        expert_ids,
        weights,
        n_tokens,
        topk,
        exec_mode,
        UTQ_ACT_SWIGLU,
        0.0f,
        0.0f,
        y_out,
        &gpu_us
    );
    if (rc != 0) {
        fprintf(stderr, "utq_metal_moe_forward_f32_ex(decode) failed: rc=%d\n", rc);
        free(x_in);
        free(y_out);
        utq_metal_destroy(ctx);
        return 1;
    }

    printf(
        "utq metal_runtime PASS | device=%s | layer=%u E=%u H=%u I=%u | decode_us=%.1f y[0]=%.6f\n",
        utq_metal_device_name(ctx),
        layer_idx,
        num_experts,
        hidden,
        inter,
        gpu_us,
        (double)y_out[0]
    );

    free(x_in);
    free(y_out);
    utq_metal_destroy(ctx);
    return 0;
}
