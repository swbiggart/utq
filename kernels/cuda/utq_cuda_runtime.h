// SPDX-License-Identifier: Apache-2.0
// utq.v1 — C ABI for NVIDIA CUDA (sm_80/86/89/90/100/120) Runtime
// Mirrors `kernels/metal/utq_metal_runtime.h` with both host-pointer parity APIs
// and zero-copy async device-pointer APIs for external CUDA inference runtimes.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifndef UTQ_API
#  if defined(_WIN32)
#    define UTQ_API __declspec(dllexport)
#  else
#    define UTQ_API __attribute__((visibility("default")))
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef UTQ_CUDA_ABI_VERSION
#define UTQ_CUDA_ABI_VERSION        2u
#endif

// Named execution modes (ABI-stable `uint32_t` values).
// Note: CUDA dense and CUDA MoE preserve their distinct numeric prefill mode assignments:
//   - Dense: 0 = decode, 1 = BF16 TC prefill, 2 = INT8 TC prefill
//   - MoE:   0 = decode, 1 = INT8 TC prefill, 2 = BF16 TC prefill
#ifndef UTQ_EXEC_DECODE
#define UTQ_EXEC_DECODE             0u
#endif
#define UTQ_CUDA_DENSE_PREFILL_BF16 1u
#define UTQ_CUDA_DENSE_PREFILL_INT8 2u
#ifndef UTQ_CUDA_DENSE_DECODE_EXACT
#define UTQ_CUDA_DENSE_DECODE_EXACT 3u
#endif
#ifndef UTQ_CUDA_DENSE_PREFILL_FP8
#define UTQ_CUDA_DENSE_PREFILL_FP8  4u
#endif
#define UTQ_CUDA_MOE_PREFILL_INT8   1u
#define UTQ_CUDA_MOE_PREFILL_BF16   2u
#ifndef UTQ_CUDA_MOE_DECODE_EXACT
#define UTQ_CUDA_MOE_DECODE_EXACT   3u
#endif
#ifndef UTQ_CUDA_MOE_PREFILL_FP8
#define UTQ_CUDA_MOE_PREFILL_FP8    4u
#endif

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

// Common status codes returned by `int` status-returning APIs (0 = success, < 0 = error):
//    0 = success
//   -1 = invalid arguments, unsupported execution_mode, uninitialized context/layer, or stream capture violation
//   -2 = host/device allocation or memory transfer failure
//   -3 = kernel dispatch failure or out-of-range expert ID (host-pointer API)
//   -4 = CUDA runtime / kernel launch error

typedef struct UtqCudaCtx UtqCudaCtx;

// Return runtime ABI version (`UTQ_CUDA_ABI_VERSION`).
UTQ_API uint32_t    utq_cuda_abi_version(void);

// Returns 1 for independent routed decode/prefill and main/shared dense scratch.
// Each pool fences eager uses across streams. Drain these before capture.
// Each successful captured call freezes its pool's addresses across streams.
// If a later call in the same capture fails, the pool stays frozen. Discard the failed graph.
// The caller must order graph replays against other uses of each captured pool,
// including any side streams forked and rejoined inside a multi-stream graph.
UTQ_API int utq_cuda_has_disjoint_shared_scratch(void);

// Query a borrowed eager cudaEvent_t under thread-local relaxed capture mode.
// The caller owns the event and must prevent re-recording or destruction during
// the query. This neither waits on a stream nor orders graph replay.
// Returns 1 if complete, 0 if not ready, or -1 on query or capture-mode failure.
UTQ_API int utq_cuda_event_query_relaxed(void* cuda_event);

// Initialize a UTQ CUDA runtime context bound to `device_id` (0..N-1).
UTQ_API UtqCudaCtx* utq_cuda_init(int device_id, char* err_buf, size_t err_cap);
UTQ_API void        utq_cuda_destroy(UtqCudaCtx* ctx);

UTQ_API const char* utq_cuda_device_name(const UtqCudaCtx* ctx);
UTQ_API uint64_t    utq_cuda_vram_bytes(const UtqCudaCtx* ctx);
UTQ_API uint64_t    utq_cuda_model_fingerprint(const UtqCudaCtx* ctx);
UTQ_API uint32_t    utq_cuda_num_layers(const UtqCudaCtx* ctx);
UTQ_API void        utq_cuda_set_limit_bytes(UtqCudaCtx* ctx, uint64_t limit_bytes);

UTQ_API int utq_cuda_layer_dims(
    const UtqCudaCtx* ctx,
    uint32_t layer_idx,
    uint32_t* out_experts,
    uint32_t* out_hidden,
    uint32_t* out_inter
);

// Query loaded MoE layer capabilities (returns 1 if true, 0 if false, < 0 on invalid layer):
//   - `utq_cuda_layer_can_fuse_gu`: gate/up share identical per-expert/uniform (bpw_x2, cb_id) and shared signs.
//   - `utq_cuda_layer_is_per_expert`: any projection in the layer uses ragged `.trellis_flat` (`per_expert_bpw`).
UTQ_API int utq_cuda_layer_can_fuse_gu(const UtqCudaCtx* ctx, uint32_t layer_idx);
UTQ_API int utq_cuda_layer_is_per_expert(const UtqCudaCtx* ctx, uint32_t layer_idx);

// Load a `utq.v1` MoE layer shard directly to CUDA VRAM (16 KiB alignment recommended; unaligned shards also load).
// Supports Qwen/Llama (`model[.language_model].layers.L.mlp.experts.{gate_proj,up_proj,down_proj}`),
// DeepSeek (`layers.L.ffn.experts.{w1,w3,w2}`), and Kimi (`model.layers.L.block_sparse_moe.experts.*`).
// Pass `UTQ_BPW_X2_AUTO` (`0u`) / `UTQ_CODEBOOK_AUTO` (`0xFFFFFFFFu`) to auto-read from shard metadata
// (mandatory for ragged per-expert `.trellis_flat` projections).
UTQ_API int utq_cuda_load_moe_shard(
    UtqCudaCtx* ctx,
    uint32_t layer_idx,
    const char* shard_path,
    uint32_t bpw_x2,
    uint32_t codebook_id,
    char* err_buf,
    size_t err_cap
);

// Load an exact zero-requantization tensor-parallel slice (`tp_rank` of `tp_world`) of a
// `utq.v1` MoE layer shard onto CUDA VRAM.
// Fails closed unless `tp_world >= 1`, `tp_rank < tp_world`, and `I % (128 * tp_world) == 0`:
//   - gate/up (`w1`/`w3`): slices output row-tiles `[rt0..rt1)` and `.scales [n0..n1)`, replicates `.signs`.
//   - down (`w2`): slices input col-tiles `[cb0..cb1)` per `(e, rt)` and `.signs [su0..su1)`, replicates `.scales`.
// Pass `UTQ_BPW_X2_AUTO` (`0u`) / `UTQ_CODEBOOK_AUTO` (`0xFFFFFFFFu`) to auto-read from shard metadata
// (mandatory for ragged per-expert `.trellis_flat` projections).
UTQ_API int utq_cuda_load_moe_shard_tp(
    UtqCudaCtx* ctx,
    uint32_t layer_idx,
    const char* shard_path,
    uint32_t tp_rank,
    uint32_t tp_world,
    uint32_t bpw_x2,
    uint32_t codebook_id,
    char* err_buf,
    size_t err_cap
);

// Load an exact zero-requantization tile-aligned intermediate slice `[i_lo, i_lo + i_len)` of a
// `utq.v1` MoE layer shard onto CUDA VRAM (supports non-uniform TP splits such as I=2304 at TP=4:
// 640/640/512/512). Pass `i_lo=0, i_len=0` for the full unsharded layer.
// Fails closed unless `i_lo % 128 == 0`, `i_len >= 128`, `i_len % 128 == 0`, and `i_lo + i_len <= I`.
UTQ_API int utq_cuda_load_moe_shard_slice(
    UtqCudaCtx* ctx,
    uint32_t layer_idx,
    const char* shard_path,
    uint32_t i_lo,
    uint32_t i_len,
    uint32_t bpw_x2,
    uint32_t codebook_id,
    char* err_buf,
    size_t err_cap
);

// Return 1 if `layer_idx` is loaded in `ctx`, 0 otherwise.
UTQ_API int utq_cuda_has_layer(const UtqCudaCtx* ctx, uint32_t layer_idx);

// Pre-warm MoE decode scratch for `(max_tokens * topk, H, I)` ahead of CUDA Graph capture.
UTQ_API int utq_cuda_warm_decode_scratch(
    UtqCudaCtx* ctx,
    uint32_t max_tokens,
    uint32_t topk,
    uint32_t H,
    uint32_t I
);

// Load a single named 2D dense projection (`proj_prefix`, e.g. `model.language_model.layers.0.mlp.gate_proj`)
// from a `utq.v1` safetensors shard, returning a dense handle >= 0 (or < 0 on error).
// Pass `UTQ_BPW_X2_AUTO` (`0u`) / `UTQ_CODEBOOK_AUTO` (`0xFFFFFFFFu`) to auto-read from shard metadata.
UTQ_API int utq_cuda_load_dense_proj(
    UtqCudaCtx* ctx,
    const char* shard_path,
    const char* proj_prefix,
    uint32_t bpw_x2,
    uint32_t codebook_id,
    char* err_buf,
    size_t err_cap
);

// Load before capture. The handle selects lane 0 (main) or 1 (shared expert)
// for every dense entry point. Fused calls require a single lane. Set prepare_linear
// to 1 for the additional strided linear prefill buffers and BLAS handles.
// Warm each lane before capture. Streams may change between calls, but order
// all replays against other uses of that lane, including eager calls.
UTQ_API int utq_cuda_load_dense_proj_lane(
    UtqCudaCtx* ctx, const char* shard_path, const char* proj_prefix,
    uint32_t bpw_x2, uint32_t codebook_id, uint32_t lane, uint32_t prepare_linear,
    char* err_buf, size_t err_cap
);

// Same lane and prefill contract, with the tile ranges defined by UtqDenseSliceSpec below.
// Zero offsets and lengths load the full projection.
UTQ_API int utq_cuda_load_dense_proj_slice_lane(
    UtqCudaCtx* ctx, const char* shard_path, const char* proj_prefix,
    uint32_t req_rate_x2, uint32_t req_cb_id,
    uint32_t row_lo, uint32_t row_len, uint32_t col_lo, uint32_t col_len,
    uint32_t lane, uint32_t prepare_linear, char* err_buf, size_t err_cap
);

UTQ_API int utq_cuda_dense_dims(
    const UtqCudaCtx* ctx,
    int proj_handle,
    uint32_t* out_n,
    uint32_t* out_k,
    uint32_t* out_orig_n,
    uint32_t* out_orig_k
);

// All utq_cuda_moe_forward_* calls use separate routed decode and prefill pools,
// independent of both dense lanes. Device calls use the supplied stream. Eager
// calls fence each pool across streams. Drain before capture and order replay
// against all other uses of the same pool, even on a different stream.
//
// Host-pointer MoE forward (exact mirror of `utq_metal_moe_forward_f32_ex`).
// `execution_mode`: `UTQ_EXEC_DECODE` (0), `UTQ_CUDA_MOE_PREFILL_INT8` (1), or `UTQ_CUDA_MOE_PREFILL_BF16` (2).
// `act_mode`: `UTQ_ACT_SWIGLU` (0), `UTQ_ACT_SWIGLU_CLAMPED` (1), `UTQ_ACT_SWIGLU_GPTOSS` (2),
//             `UTQ_ACT_SITU` (3: swiglu_limit=beta, linear_beta=situ_linear_beta).
UTQ_API int utq_cuda_moe_forward_f32_ex(
    UtqCudaCtx* ctx,
    uint32_t layer_idx,
    const float* x_in,          // [n_tokens, H] host
    const uint32_t* expert_ids, // [n_tokens * topk] host
    const float* weights,       // [n_tokens * topk] host
    uint32_t n_tokens,
    uint32_t topk,
    uint32_t execution_mode,
    uint32_t act_mode,
    float swiglu_limit,
    float linear_beta,
    float* y_out,               // [n_tokens, H] host
    double* out_gpu_us
);

UTQ_API int utq_cuda_moe_forward_f32(
    UtqCudaCtx* ctx,
    uint32_t layer_idx,
    const float* x_in,
    const uint32_t* expert_ids,
    const float* weights,
    uint32_t n_tokens,
    uint32_t topk,
    uint32_t execution_mode,
    uint32_t act_mode,
    float swiglu_limit,
    float* y_out,
    double* out_gpu_us
);

// Zero-copy CUDA-stream device-pointer MoE forward for external inference runtimes.
// `cuda_stream` is a `cudaStream_t` (pass nullptr for default stream).
// `d_x_bf16`: device BF16 [n_tokens, H]; `d_expert_ids`: device u32 [n_tokens * topk];
// `d_weights`: device f32 [n_tokens * topk]; `d_y_f32`: device f32 [n_tokens, H].
// `execution_mode`: `UTQ_EXEC_DECODE` (0), `UTQ_CUDA_MOE_PREFILL_INT8` (1), or `UTQ_CUDA_MOE_PREFILL_BF16` (2).
// Both decode and prefill build grouped expert tiles 100% on GPU (`utq_build_expert_tiles_kernel`)
// with zero host transfers and zero host synchronization; CUDA-Graph capture-safe once scratch
// buffers are warmed up for the captured dimensions.
UTQ_API int utq_cuda_moe_forward_dev_bf16(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    uint32_t layer_idx,
    const uint16_t* d_x_bf16,
    const uint32_t* d_expert_ids,
    const float* d_weights,
    uint32_t n_tokens,
    uint32_t topk,
    uint32_t execution_mode,
    uint32_t act_mode,
    float swiglu_limit,
    float linear_beta,
    float* d_y_f32
);

// Zero-copy CUDA-stream device-pointer MoE forward writing directly to BF16 [n_tokens, orig_hidden].
// Handles out-of-range expert_ids (>= E or negative int32) in-kernel (treated as weight 0) and
// eliminates all host/PyTorch clamping and FP32->BF16 conversion kernels. 100% CUDA-Graph capture-safe!
UTQ_API int utq_cuda_moe_forward_dev_bf16_io(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    uint32_t layer_idx,
    const uint16_t* d_x_bf16,
    const uint32_t* d_expert_ids,
    const float* d_weights,
    uint32_t n_tokens,
    uint32_t topk,
    uint32_t execution_mode,
    uint32_t act_mode,
    float swiglu_limit,
    float linear_beta,
    uint32_t orig_hidden,
    uint16_t* d_y_bf16
);

// Host-pointer Dense Linear forward: Y[n_tokens, N] = X[n_tokens, K] @ W^T.
// `execution_mode`: `UTQ_EXEC_DECODE` (0 = deterministic Split-K decode GEMV),
//                   `UTQ_CUDA_DENSE_PREFILL_BF16` (1 = zero-drift BF16 Tensor Core prefill),
//                   `UTQ_CUDA_DENSE_PREFILL_INT8` (2 = opt-in INT8 Tensor Core prefill).
UTQ_API int utq_cuda_dense_forward_f32(
    UtqCudaCtx* ctx,
    int proj_handle,
    const float* x_in,  // [n_tokens, K] host (padded K)
    uint32_t n_tokens,
    uint32_t execution_mode,
    float* y_out,       // [n_tokens, N] host (padded N)
    double* out_gpu_us
);

// Zero-copy CUDA-stream device-pointer Dense Linear forward: d_y_f32[M, N] = d_x_f32[M, K] @ W^T.
// `execution_mode`: `UTQ_EXEC_DECODE` (0), `UTQ_CUDA_DENSE_PREFILL_BF16` (1), or `UTQ_CUDA_DENSE_PREFILL_INT8` (2).
UTQ_API int utq_cuda_dense_forward_dev_f32(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    int proj_handle,
    const float* d_x_f32,
    uint32_t n_tokens,
    uint32_t execution_mode,
    float* d_y_f32
);

// Zero-copy CUDA-stream device-pointer Dense Linear forward with BF16 input:
// d_y_f32[M, N] = d_x_bf16[M, K] @ W^T.
// `execution_mode`: `UTQ_EXEC_DECODE` (0), `UTQ_CUDA_DENSE_PREFILL_BF16` (1), or `UTQ_CUDA_DENSE_PREFILL_INT8` (2).
UTQ_API int utq_cuda_dense_forward_dev_bf16(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    int proj_handle,
    const uint16_t* d_x_bf16,
    uint32_t n_tokens,
    uint32_t execution_mode,
    float* d_y_f32
);

// Return 1 if both valid dense handles share identical (K, s_u) input rotation, 0 otherwise (< 0 on error).
UTQ_API int utq_cuda_dense_same_su(
    const UtqCudaCtx* ctx,
    int handle_a,
    int handle_b
);

// Rotate & zero-pad BF16 activations for a dense projection:
//   d_x_rot_bf16[n_tokens, pad_K] = H128(s_u * zero_pad(d_x_bf16[n_tokens, orig_k]))
// 100% CUDA-Graph capture-safe (zero allocations, zero host sync).
UTQ_API int utq_cuda_prep_dense_bf16(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    int proj_handle,
    const uint16_t* d_x_bf16,
    uint32_t orig_k,
    uint32_t n_tokens,
    uint16_t* d_x_rot_bf16
);

// Dequantize a row-tile-aligned slice [row_start, row_start + row_count) of a dense projection
// directly to contiguous row-major BF16 [row_count, pad_K] for external Tensor Core GEMM (e.g. cuBLAS).
// `row_start` must be a multiple of 32; `row_count >= 1` and `row_start + row_count <= pad_N`.
// When `apply_srow != 0`, folds s_row[r] into BF16 weights before rounding.
// 100% CUDA-Graph capture-safe (zero allocations, zero host sync).
UTQ_API int utq_cuda_dequant_dense_bf16(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    int proj_handle,
    uint32_t row_start,
    uint32_t row_count,
    uint32_t apply_srow,
    uint16_t* d_w_bf16
);

// Dequantize canonical [pad_n/32, pad_k/8, 4*rate_x2] trellis weights directly to unrotated
// row-major BF16 [orig_n, orig_k] = ((W_rot @ H128) * s_u) * s_row (all 16 valid (cb, rate) pairs).
UTQ_API int utq_cuda_dequant_trellis_to_bf16(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    const uint32_t* d_trellis_u32,
    const float* d_srow_f32,
    const uint32_t* d_su_u32,
    uint32_t cb_id,
    uint32_t rate_x2,
    uint32_t pad_n,
    uint32_t pad_k,
    uint32_t orig_n,
    uint32_t orig_k,
    uint16_t* d_out_bf16
);

// Fused multi-projection dense decode writing directly to strided BF16 output:
//   For each i in [0..num_projs-1]:
//     d_y_bf16[m, col_offsets[i] : col_offsets[i] + orig_ns[i]] = (X[m, :orig_k] @ W_i^T)[:orig_ns[i]]
// Shares FWHT-128 activation prep across identical (K, s_u) siblings, fuses matching (cb, rate, K, s_u)
// siblings into one launch, reuses weights across M=2..32 tokens, and picks adaptive Split-K.
// `d_x_bf16` and `d_y_bf16` must be non-overlapping across the full `[n_tokens, orig_k]` /
// `[n_tokens, out_stride]` ranges (overlapping buffers return -1).
// 100% CUDA-Graph capture-safe (zero allocations, zero host sync).
UTQ_API int utq_cuda_dense_multi_decode_dev_bf16(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    const int* proj_handles,
    const uint32_t* col_offsets,
    const uint32_t* orig_ns,
    uint32_t num_projs,
    const uint16_t* d_x_bf16,
    uint32_t orig_k,
    uint32_t n_tokens,
    uint32_t out_stride,
    uint16_t* d_y_bf16
);

// Extended fused multi-projection dense decode with optional exact M=1-invariant scalar reduction order
// (`exact_solo_order != 0` uses B_TOK=1/2/4 scalar FMA with M=1 Split-K for strict 0-ULP speculative verify).
UTQ_API int utq_cuda_dense_multi_decode_dev_bf16_ex(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    const int* proj_handles,
    const uint32_t* col_offsets,
    const uint32_t* orig_ns,
    uint32_t num_projs,
    const uint16_t* d_x_bf16,
    uint32_t orig_k,
    uint32_t n_tokens,
    uint32_t out_stride,
    uint16_t* d_y_bf16,
    uint32_t exact_solo_order
);

// On-the-fly CUDA-Graph capture-safe `utq.v1` embedding lookup directly into BF16 [n_tokens, orig_k].
// `proj_handle` is loaded via `utq_cuda_load_dense_proj` on a `kind="embedding"` tensor.
// `d_ids`: device pointer to `n_tokens` token IDs (`int64_t` if `id_is_i64 != 0`, else `int32_t`).
// `orig_v` / `orig_k`: pass 0 to default to the shard's `orig_N` / `orig_K`.
// Out-of-bounds token IDs (< 0 or >= orig_v) write canonical BF16 qNaN (0x7FC0) with zero OOB reads.
// 100% CUDA-Graph capture-safe (zero allocations, zero host sync, zero torch.unique).
UTQ_API int utq_cuda_embed_lookup_bf16(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    int proj_handle,
    const void* d_ids,
    uint32_t id_is_i64,
    uint32_t n_tokens,
    uint32_t orig_v,
    uint32_t orig_k,
    uint16_t* d_out_bf16
);

// Element-wise in-place residual add: d_dst[i] += d_add_bf16[i] for i in [0, n).
// `dst_is_bf16 != 0` writes BF16; `dst_is_bf16 == 0` writes F32. CUDA-Graph capture-safe.
UTQ_API int utq_cuda_add_bf16_into_dev(
    void* cuda_stream,
    const uint16_t* d_add_bf16,
    void* d_dst,
    uint32_t dst_is_bf16,
    uint64_t n
);

// Load all dense `*.trellis` projections from a single utq.v1 bundle safetensors into ctx (returns count loaded or <0).
UTQ_API int utq_cuda_load_dense_bundle(
    UtqCudaCtx* ctx,
    const char* bundle_path,
    char* err_buf,
    size_t err_cap
);

// Exact zero-requantization tile-aligned slice descriptor for `utq_cuda_load_dense_bundle_slices`:
//   - `row_lo`, `row_len`: 32-row aligned slice along output N (`row_len == 0` loads full `[0, N)`).
//   - `col_lo`, `col_len`: 128-col aligned slice along input K (`col_len == 0` loads full `[0, K)`).
typedef struct UtqDenseSliceSpec {
    const char* proj_name;
    uint32_t    row_lo;
    uint32_t    row_len;
    uint32_t    col_lo;
    uint32_t    col_len;
} UtqDenseSliceSpec;

// Open `bundle_path` once and upload only the requested tile-aligned dense slices for this TP rank.
// Missing projections in `bundle_path` receive `-1` in `out_handles[i]` without error.
// Returns number of slices loaded (>= 0), or < 0 on error.
UTQ_API int utq_cuda_load_dense_bundle_slices(
    UtqCudaCtx* ctx,
    const char* bundle_path,
    const UtqDenseSliceSpec* specs,
    uint32_t num_specs,
    int* out_handles,
    char* err_buf,
    size_t err_cap
);

// Look up a dense projection handle by name loaded via `utq_cuda_load_dense_bundle` (-1 if not found).
UTQ_API int utq_cuda_dense_handle(const UtqCudaCtx* ctx, const char* proj_name);

// General strided UTQ dense linear: y[r, y_col..y_col+orig_n) = x[r, 0..orig_k) @ W^T.
// Supports strided BF16 x (x_ld >= K), strided BF16/F32 y (y_ld, y_col), decode and BF16/FP8 prefill.
// `prefill_mode`:
//   - `UTQ_EXEC_DECODE` (0): fast decode path for all `m`
//   - `UTQ_CUDA_DENSE_PREFILL_BF16` (1): cuBLAS BF16 TC prefill (falls back to UTQ BF16 TC)
//   - `UTQ_CUDA_DENSE_DECODE_EXACT` (3): exact M=1-invariant scalar reduction order (for batch-invariant verify)
//   - `UTQ_CUDA_DENSE_PREFILL_FP8` (4): cuBLASLt FP8 E4M3 TC on SM89+ when enabled, else cuBLAS BF16 TC
//     (or UTQ FP8/BF16 TC fallback); setting `UTQ_CUDA_DENSE_FP8=0` forces BF16 across all dense prefill paths.
// CUDA-Graph capture-safe for decode and exact paths (`m <= 64`, `UTQ_EXEC_DECODE`, or `UTQ_CUDA_DENSE_DECODE_EXACT`)
// after `utq_cuda_load_dense_bundle` / `utq_cuda_load_dense_bundle_slices`; fails closed (-1) if capture reaches
// the cuBLAS / large-M prefill path (`m > 64` in BF16/FP8 prefill modes).
// Graph replay ownership applies per lane. See utq_cuda_has_disjoint_shared_scratch.
UTQ_API int utq_cuda_dense_linear_dev(
    UtqCudaCtx* ctx,
    void* cuda_stream,
    int proj_handle,
    const uint16_t* d_x_bf16,
    uint32_t x_ld,
    void* d_y,
    uint32_t y_ld,
    uint32_t y_col,
    uint32_t y_is_f32,
    uint32_t m,
    uint32_t orig_k,
    uint32_t orig_n,
    uint32_t prefill_mode
);

// Extended loaded MoE layer dimensions: physical (E, H, I), logical (orig_H, orig_I), and pre-slice full_I.
UTQ_API int utq_cuda_layer_dims_ex(
    const UtqCudaCtx* ctx,
    uint32_t layer_idx,
    uint32_t* out_experts,
    uint32_t* out_hidden,
    uint32_t* out_inter,
    uint32_t* out_orig_hidden,
    uint32_t* out_orig_inter,
    uint32_t* out_full_inter
);

// Extended dense projection dimensions: physical (N, K), logical (orig_N, orig_K), and pre-slice (full_N, full_K).
UTQ_API int utq_cuda_dense_dims_ex(
    const UtqCudaCtx* ctx,
    int proj_handle,
    uint32_t* out_n,
    uint32_t* out_k,
    uint32_t* out_orig_n,
    uint32_t* out_orig_k,
    uint32_t* out_full_n,
    uint32_t* out_full_k
);

// Element-wise SwiGLU on BF16 tensors: out[i] = silu(clamp(g[i], limit)) * clamp(u[i], -limit, limit).
// `limit <= 0.0f` disables clamping. CUDA-Graph capture-safe.
UTQ_API int utq_cuda_swiglu_bf16_dev(
    void* cuda_stream,
    const uint16_t* d_g_bf16,
    const uint16_t* d_u_bf16,
    uint16_t* d_out_bf16,
    uint64_t numel,
    float limit
);

#ifdef __cplusplus
}
#endif
