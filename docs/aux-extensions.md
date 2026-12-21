# Auxiliary quantization extensions (`int8_gs64`, `nf4_ple_gs64`, `nf4_mtp_gs64`)

> **Status:** Normative companion extension to the frozen [SPEC.md](../SPEC.md) (`schema_version = "utq.v1"`, `min_reader_version = 1`). The core trellis encoding, codebooks (`spec/luts.bin`), and [spec/extensions.md](../spec/extensions.md) are unchanged and frozen.

The key words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** are interpreted as described in RFC 2119.

---

## 1. Scope and fail-closed gating

Three optional, additive `utq.v1` extensions compress non-trellis weights in passthrough `.safetensors` shards without changing the frozen trellis core ABI (`min_reader_version = 1`):

| Feature identifier | Target weights | Packed weight tensor | Group-64 scale tensor |
|---|---|---|---|
| `"int8_gs64"` | Auxiliary 2D linear projections (e.g. hyper-connections, `linear_attn.out_proj`) | `<prefix>.weight` (`I8`, `[N, K]`, `K % 64 == 0`) | `<prefix>.weight_scale` (`F16`, `[N, K / 64]`) |
| `"nf4_ple_gs64"` | Per-layer embedding tables (sharded or unsharded) | `<prefix>.weight` (`U8`, `[V, D / 2]`, `D % 64 == 0`) | `<prefix>.weight_scale` (`F16`, `[V, D / 64]`) |
| `"nf4_mtp_gs64"` | Multi-token prediction (MTP) drafter weights (2D or 3D) | `<prefix>.weight` or suffixless `<key>` (`U8`, `[..., K / 2]`, `K % 64 == 0`) | `<prefix>.weight_scale` or `<key>.weight_scale` (`F16`, `[..., K / 64]`) |

- **Complete packaging only (MUST):** Checkpoints declaring any auxiliary extension **MUST** use `"packaging_mode": "complete"`; overlay checkpoints declaring auxiliary features **MUST** be rejected fail-closed.
- **Manifest and config mirroring (MUST):** Every checkpoint containing tensors encoded with one or more auxiliary extensions **MUST** list the corresponding feature identifier(s) in both `utq_config.json["required_features"]` and `config.json["quantization_config"]["required_features"]`.
- **Tensor manifest lists (MUST):**
  - When `"int8_gs64"` is active, `utq_config.json["int8_gs64_tensors"]` **MUST** list the exact sorted set of `I8` passthrough weight keys present on disk (empty or omitted when `"int8_gs64"` is absent).
  - When `"nf4_mtp_gs64"` is active, `utq_config.json["nf4_mtp_gs64_tensors"]` **MUST** list the exact sorted set of `U8` MTP weight keys present on disk (covering both `.weight` and suffixless 3D/2D MTP keys, whose companion scale key is `<prefix>.weight_scale` or `<key>.weight_scale` respectively).
- **NF4 PLE dtype declaration (MUST):** Whenever `"nf4_ple_gs64"` is active, both `utq_config.json["ple_embedding_dtype"]` and `config.json` (`text_config["ple_embedding_dtype"]` or top-level `"ple_embedding_dtype"`) **MUST** equal `"nf4_gs64"`.
- **Fail-closed readers (MUST):** Any reader that does not implement a feature listed in `required_features` **MUST** reject the checkpoint before loading weights. Directory verifiers and readers **MUST** reject undeclared `I8` passthrough tensors, undeclared `U8` PLE (`ngram_embedding`) or MTP tensors, mismatched manifest lists, orphaned scales, missing companion scales, and mixed competing scale layouts.

---

## 2. Exact dequantization arithmetic

All three extensions use group size `G = 64` along the innermost (input / embedding) dimension and IEEE-754 half-precision (`F16`) per-group scales.

### 2.1 `int8_gs64`: symmetric group-64 signed INT8

Given `q` (`I8`, shape `[N, K]`, `K % 64 == 0`) and `scale` (`F16`, shape `[N, K / 64]`):

```text
W[n, k] = float32(q[n, k]) * float32(scale[n, k // 64])
```

### 2.2 `nf4_ple_gs64` and `nf4_mtp_gs64`: packed group-64 NormalFloat-4

Given packed `p` (`U8`, shape `[..., K / 2]`, `K % 64 == 0`) and `scale` (`F16`, shape `[..., K / 64]`):

- Even column `2*j` occupies the **low nibble** `idx_lo = p[..., j] & 0x0F`.
- Odd column `2*j + 1` occupies the **high nibble** `idx_hi = (p[..., j] >> 4) & 0x0F`.

```text
W[..., 2*j]     = NF4_LUT_F32[p[..., j] & 0x0F]        * float32(scale[..., (2*j) // 64])
W[..., 2*j + 1] = NF4_LUT_F32[(p[..., j] >> 4) & 0x0F] * float32(scale[..., (2*j + 1) // 64])
```

The canonical 16-entry `NF4_LUT_F32` table (`python/utq/pack/constants.py`) is:

```text
[ -1.0,
  -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
  -0.28444138169288635, -0.18477343022823334, -0.09105003625154495,
   0.0,
   0.07958029955625534,  0.16093020141124725,  0.24611230194568634,
   0.33791524171829224,  0.44070982933044434,  0.5626170039176941,
   0.7229568362236023,   1.0 ]
```

---

## 3. Reader integration notes

- **NVIDIA CUDA (`utq.vllm`):** Pins `nf4_ple_gs64` tables in host RAM with UVA zero-copy CUDA gather (`utq_aux_nf4`), keeps `int8_gs64` hyper-connections packed via fused decode kernels by default (`UTQ_VLLM_INT8_HC=1`; `UTQ_VLLM_INT8_GDN=0` promotes `linear_attn.out_proj` to BF16 at load time), and dequantizes `nf4_mtp_gs64` on demand when speculative drafting is active.
- **Apple Silicon (`utq.mlx` / `utq omlx serve`):** Keeps `nf4_ple_gs64` fused in unified memory when working-set budget and 0 MB swap guards clear (`UTQ_MLX_RESIDENT_PLE=auto`) or streams via `mmap`, promotes `int8_gs64` hyper-connections to MLX affine-8 `hc_fused` in oMLX, and dequantizes `nf4_mtp_gs64` on GPU when an MTP head is attached.
- **Transformers (`utq.hf`):** `utq.hf.load()` materializes all three auxiliary extensions; `utq.hf.register()` fails closed on checkpoints that declare any of them.
- **More detail:** [aux-quant.md](aux-quant.md) and [INTEGRATING.md](../INTEGRATING.md).
