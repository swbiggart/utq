# Auxiliary quantization (`int8_gs64`, `int8_ple_gs64`, `nf4_ple_gs64`, `nf4_mtp_gs64`)

Four optional extensions compress passthrough tensors that the trellis does not cover. They stay under `schema_version = "utq.v1"` and `min_reader_version = 1`, with no change to trellis shards, codebooks, or `spec/luts.bin`. The normative wire contract is [aux-extensions.md](aux-extensions.md); this page summarizes the formats and how each runtime loads them.

Each feature **MUST** appear in `required_features` in both `utq_config.json` and `config.json` (`quantization_config.required_features`) whenever matching tensors are present on disk, and **MUST NOT** be declared when no matching tensors exist.

## 1. NF4 lookup table

`"nf4_ple_gs64"` and `"nf4_mtp_gs64"` share the pinned 16-entry NormalFloat-4 table `NF4_LUT_F32` (index `7` is exactly `0.0`):

```text
[-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
 -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
  0.07958029955625534,  0.16093020141124725,  0.24611230194568634, 0.33791524171829224,
  0.44070982933044434,  0.5626170039176941,   0.7229568362236023,  1.0]
```

Nibble packing in `U8` tensors `[..., K // 2]` is **low-nibble-first**:
- Even column `2*j`: `idx = byte & 0x0F`
- Odd column `2*j + 1`: `idx = (byte >> 4) & 0x0F`
- Dequantization: `W[..., c] = NF4_LUT_F32[idx] * float(weight_scale[..., c // 64])`

## 2. `int8_gs64`: group-64 symmetric INT8 linears

- Weight tensor `<pfx>.weight`: `I8`, shape `[N, K]` (`K >= 64`, `K % 64 == 0`).
- Companion scale `<pfx>.weight_scale`: `F16`, shape `[N, K // 64]`.
- Encoding: `scale = float16(max(|group|) / 127.0)`; quantized values use exact FP32 division `rint(W / float32(scale))` (IEEE 754 ties-to-even) clamped to `[-127, 127]` (`0` when `scale == 0`).
- Dequantization: `W[r, c] = float(weight[r, c]) * float(weight_scale[r, c // 64])`.
- `utq_config.json` **MUST** list every non-PLE `I8` weight key in `"int8_gs64_tensors"`.

## 3. Per-layer embeddings

Use `--ple-quant int8_gs64` for symmetric INT8 N-gram tables. The encoder applies the rounding rule in
section 2 to each group of 64 columns. Each 16 KiB-aligned passthrough shard pairs `I8` weights of shape
`[rows, D]` with `F16` scales of shape `[rows, D // 64]`. The width is a positive multiple of 64.
The keys end in `.weight` and `.weight_scale`, with the same optional `.shard_<i>` before each suffix.
The payload uses 1.03125 bytes per element, about 19.67 GiB for Qwen4-35B-A3B.

Both configurations declare `int8_ple_gs64` and set `ple_embedding_dtype` to `int8_gs64`.
The PLE feature is independent of the linear manifest. Only one PLE encoding applies per checkpoint.

### NF4 per-layer embeddings

- Weight shard `<pfx>.shard_<i>.weight` (or `<pfx>.weight`): `U8`, shape `[rows, D // 2]` (`D >= 64`, `D % 64 == 0`).
- Companion scale `<pfx>.shard_<i>.weight_scale` (or `<pfx>.weight_scale`): `F16`, shape `[rows, D // 64]`.
- `config.json` (`text_config.ple_embedding_dtype`) and `utq_config.json["ple_embedding_dtype"]` **MUST** be `"nf4_gs64"`.

## 4. `nf4_mtp_gs64`: group-64 NF4 multi-token prediction weights

- Weight tensor `<tname>` (`mtp.*`, 2D or 3D, `K >= 64`, `K % 64 == 0`): `U8`, shape `[..., K // 2]`.
- Companion scale `<tname.removesuffix(".weight")>.weight_scale`: `F16`, shape `[..., K // 64]`.
- `utq_config.json` **MUST** list every `U8` MTP weight key in `"nf4_mtp_gs64_tensors"`.

## 5. Apple Silicon runtime (`utq.mlx` and oMLX)

`load_mlx_model` and `load_mlx_vlm_model` bind all four features natively, with no conversion pass and no change to the trellis shaders (`kernels/mlx/aux_quant.metal`, MSL 3.2+ and Metal 4):

- **`int8_gs64`:** each listed linear becomes `utq.mlx.UTQMLXInt8Linear` (int8 weights + F16 scales stay resident). `M <= 16` rows use a fused dequant GEMV where every activation row owns its accumulators and runs an identical `fma` chain, so `M = 1..16` outputs are bit-identical per row (required by the oMLX exact verifier for hyper-connection and GDN `out_proj` verify plans). Larger `M` (prefill) dequantizes once to the activation dtype and dispatches through `mx.matmul` (Metal 4 NAX GEMM on M5 and later, SIMD GEMM on earlier Apple Silicon).
- `utq.mlx.ResidentInt8NGramEmbedding` gathers signed rows in Metal.
  `utq.mlx.OffloadedInt8NGramEmbedding` maps the files and dequantizes only the requested rows.
  Both use the same residency policy as NF4.
- **`nf4_ple_gs64`:** NF4 PLE shards are bound before `mx.load()` / `sanitize()`. `UTQ_MLX_RESIDENT_PLE=auto` (default) keeps the packed table GPU-resident (`utq.mlx.ResidentNF4NGramEmbedding`, Metal NF4 gather) on Macs with ≥ 48 GiB unified memory when swap usage is `0` and the full remaining checkpoint + PLE + 8 GiB headroom fits the recommended working set, and otherwise reads rows on demand from memory-mapped shards (`utq.mlx.OffloadedNF4NGramEmbedding`). `1` forces resident (failing closed if swap > 0 or working set is exceeded); `0` forces memory-mapped. Both paths enforce identical integer-only index typing and `[0, rows)` bounds checking, and produce bit-identical outputs for valid indices and finite scales.
- **`nf4_mtp_gs64`:** 2D and 3D MTP tensors are validated (`U8` + `F16` group-64 scales), dequantized in Metal to the model dtype when the MLX model declares MTP parameters, and dropped cleanly when it does not (stock mlx-lm / mlx-vlm skeletons discard `mtp.*`). Auxiliary features require `packaging_mode="complete"`.

## 6. NVIDIA CUDA runtime (`utq.vllm`)

- **`int8_gs64` hyper-connections:** By default (`UTQ_VLLM_INT8_HC=1`), hyper-connection weights stay packed in INT8 (~337 MiB saved, +37% 24 GB Full-VLM KV). On Qwen4, two fused CUDA kernels combine the down projection with SiLU and optional injection, then the up projection with sigmoid and stream mixing, using the same FP32 reduction order per token for 1–32 tokens (+3.7% C=1, +5.5% MTP-1 vs load-time BF16 promotion; larger batches use the dequantized cuBLAS path; LoRA wrappers retain their normal forward calls). Set `UTQ_VLLM_INT8_HC=0` to opt out and promote HC weights through FP32 to model dtype (BF16/FP16, fail-closed on non-finite overflow) at load time for vLLM's native CuTe-DSL `GatedResidual` shortcuts.
- **Other `int8_gs64` projections:** By default (`UTQ_VLLM_INT8_GDN=0`), non-HC `int8_gs64` weights such as `linear_attn.out_proj` promote to the model dtype at load time for full C=4/C=8 Tensor Core throughput. Set `UTQ_VLLM_INT8_GDN=1` (~248 MiB saved) to keep them packed in `UTQInt8LinearMethod`.
- `int8_ple_gs64` gathers selected rows and scales through zero-copy CUDA views of pinned host memory.
  Disk-backed lookup (`UTQ_VLLM_PLE_MMAP=1`) requires eager execution. Both paths multiply in FP32.
- **`nf4_ple_gs64`:** Pinned in host RAM with zero-copy CUDA UVA views when available (~10.1 GiB table, -23.2 GiB host RSS vs FP8 PLE) and fail-closed full-shard coverage verification at `process_weights_after_loading()`.
- **`nf4_mtp_gs64`:** Skipped cleanly on target models and promoted with fail-closed manifest completeness at the raw draft-loader boundary (`DefaultModelLoader.get_all_weights`) when speculative decoding is enabled.
