// SPDX-License-Identifier: Apache-2.0
// utq.v1 — C ABI for Apple Silicon Metal 3.2+ / Metal 4 Zero-Copy mmap Runtime
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Named execution modes (ABI-stable `uint32_t` values).
// Metal routed MoE accepts `UTQ_EXEC_DECODE` (0) and `UTQ_METAL_MOE_PREFILL` (1);
// unsupported values (e.g. CUDA-specific mode 2) are rejected with `-1`.
#ifndef UTQ_EXEC_DECODE
#define UTQ_EXEC_DECODE             0u
#endif
#define UTQ_METAL_MOE_PREFILL       1u

// Named activation modes (`act_mode`).
#ifndef UTQ_ACT_SWIGLU
#define UTQ_ACT_SWIGLU              0u
#define UTQ_ACT_SWIGLU_CLAMPED      1u
#define UTQ_ACT_SWIGLU_GPTOSS       2u
#define UTQ_ACT_SITU                3u
#endif

// Auto-read sentinels for shard loaders (required on ragged per-expert `.trellis_flat` projections).
#ifndef UTQ_BPW_X2_AUTO
#define UTQ_BPW_X2_AUTO             0u
#endif
#ifndef UTQ_CODEBOOK_AUTO
#define UTQ_CODEBOOK_AUTO           0xFFFFFFFFu
#endif

typedef struct UtqMetalCtx UtqMetalCtx;

UtqMetalCtx* utq_metal_init(const char* metallib_path, char* err_buf, size_t err_cap);
void         utq_metal_destroy(UtqMetalCtx* ctx);

const char*  utq_metal_device_name(const UtqMetalCtx* ctx);
uint64_t     utq_metal_wired_bytes(const UtqMetalCtx* ctx);
uint64_t     utq_metal_model_fingerprint(const UtqMetalCtx* ctx);
uint32_t     utq_metal_num_layers(const UtqMetalCtx* ctx);
void         utq_metal_set_limit_bytes(UtqMetalCtx* ctx, uint64_t limit_bytes);

int utq_metal_layer_dims(
    const UtqMetalCtx* ctx,
    uint32_t layer_idx,
    uint32_t* out_experts,
    uint32_t* out_hidden,
    uint32_t* out_inter
);

// Load a `utq.v1` MoE layer shard; 16 KiB alignment enables zero-copy mmap, while unaligned
// shards automatically fall back to a buffered `MTLBuffer`.
// Supports both Qwen/Llama (`model.layers.L.mlp.experts.{gate_proj,up_proj,down_proj}`)
// and DeepSeek (`layers.L.ffn.experts.{w1,w3,w2}`) naming, layer-shared `[K/32]` or
// per-expert `[E, K/32]` `.signs`, and strict header/bounds verification.
// Pass `UTQ_BPW_X2_AUTO` (`0u`) / `UTQ_CODEBOOK_AUTO` (`0xFFFFFFFFu`) to auto-read from shard metadata
// (mandatory for ragged per-expert `.trellis_flat` projections); otherwise verifies exact agreement
// with rectangular shard metadata if present.
int utq_metal_load_moe_shard(
    UtqMetalCtx* ctx,
    uint32_t layer_idx,
    const char* shard_path,
    uint32_t bpw_x2,
    uint32_t codebook_id,
    char* err_buf,
    size_t err_cap
);

// Execute one full routed MoE layer (gate + up + SwiGLU/SiTU + down + weighted top-k sum).
// Phase dispatch is keyed strictly on explicit `execution_mode`:
//   - `UTQ_EXEC_DECODE` (0): deterministic 2-pass Split-K decode GEMV (BF16 x_rot, bit-exact spec verify!)
//   - `UTQ_METAL_MOE_PREFILL` (1): decode-once grouped Metal 4 NAX INT8 prefill (`matmul2d`), or automatic
//                                  chunked Split-K decode fallback when running an MSL 3.2 metallib without NAX.
//   - any other value: rejected with `-1`.
// `act_mode`: `UTQ_ACT_SWIGLU` (0), `UTQ_ACT_SWIGLU_CLAMPED` (1), `UTQ_ACT_SWIGLU_GPTOSS` (2),
//             `UTQ_ACT_SITU` (3: swiglu_limit=beta, linear_beta=situ_linear_beta).
int utq_metal_moe_forward_f32_ex(
    UtqMetalCtx* ctx,
    uint32_t layer_idx,
    const float* x_in,          // [n_tokens, H]
    const uint32_t* expert_ids, // [n_tokens * topk]
    const float* weights,       // [n_tokens * topk]
    uint32_t n_tokens,
    uint32_t topk,
    uint32_t execution_mode,
    uint32_t act_mode,
    float swiglu_limit,
    float linear_beta,
    float* y_out,               // [n_tokens, H]
    double* out_gpu_us
);

int utq_metal_moe_forward_f32(
    UtqMetalCtx* ctx,
    uint32_t layer_idx,
    const float* x_in,          // [n_tokens, H]
    const uint32_t* expert_ids, // [n_tokens * topk]
    const float* weights,       // [n_tokens * topk]
    uint32_t n_tokens,
    uint32_t topk,
    uint32_t execution_mode,
    uint32_t act_mode,
    float swiglu_limit,
    float* y_out,               // [n_tokens, H]
    double* out_gpu_us
);

#ifdef __cplusplus
}
#endif
