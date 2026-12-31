# Integrating `utq.v1` into inference engines

Part I covers the reference integrations shipped in this repository. Part II is the checklist for an independent `utq.v1` reader. Before shipping any reader, validate it against the CPU-only conformance kit (`python3 conformance/run.py` and `conformance/vectors/v1/`).

---

## Part I: Reference integrations in this repository

### 1. Native C ABI (CUDA and Metal)

Native C/C++ and Objective-C++ engines (for example TensorFold or custom CUDA/Metal serving runtimes) can link the shipped zero-dependency C ABI libraries directly:

- **Headers, discovery, and runtimes:**
  - **Headers:** `utq.get_include()` returns the C++17 reference header [`include/utq_v1.h`](include/utq_v1.h). Built wheels also stage the pure-C11 runtime ABI headers [`kernels/cuda/utq_cuda_runtime.h`](kernels/cuda/utq_cuda_runtime.h) and [`kernels/metal/utq_metal_runtime.h`](kernels/metal/utq_metal_runtime.h); in source and sdist installs they sit next to the kernel sources in `utq/_native_cuda/` and `utq/_native_metal/`.
  - **Discovery:** `utq.get_spec_dir()`, `utq.get_luts_path()`, and `utq.get_lib_dir()` locate LUTs and compiled libraries (see [`examples/cpp_reference_decode.cpp`](examples/cpp_reference_decode.cpp), [`examples/cuda_runtime.c`](examples/cuda_runtime.c), and [`examples/metal_runtime.c`](examples/metal_runtime.c)).
  - **NVIDIA CUDA** provides a [dense, MoE and embedding C ABI](kernels/cuda/utq_cuda_runtime.cu). Both Linux wheels bundle the runtime, selector and encoder for glibc 2.28 or later. Use a compatible NVIDIA driver. Only source builds require `nvcc`.
    - The x86_64 libraries target SM 80, 86, 89, 90, 100, 120 and 121 with `compute_80` and `compute_120` PTX.
    - The aarch64 libraries target SM 90 and 121 with `compute_80` PTX. The runtime also includes `compute_89` and `compute_90` PTX for FP8 prefill.
    - Use `--encoder-sm80-ptx` with `scripts/build_wheels.sh` for an SM 80 encoder cubin and `compute_80` PTX.
      For x86_64 builds in GitHub Actions, set the `UTQ_ENCODER_SM80_PTX` repository variable to `true` or enable
      the `encoder_sm80_ptx` input for a single `workflow_dispatch` run. The runtime and selector keep their targets.
  - **Apple Silicon** supports dense and routed MoE projections through the
    [Metal C ABI](kernels/metal/utq_metal_runtime.h) on macOS 15+ with Metal 3.2 and macOS 26+ with Metal 4.
    If loading `utq_metal4.metallib` fails, the runtime tries `utq_metal32.metallib` in the same directory.
  - **Metal dense projections** use `utq_metal_load_dense_proj` with the shard path and tensor prefix.
    The context retains only the selected packed weights, scales and signs. Query padded and logical dimensions
    with `utq_metal_dense_dims`. Pass zero-padded FP32 input to `utq_metal_dense_forward_f32` and trim the output
    to the logical width. The runtime applies the row scales, Hadamard-128 transform and signs in FP32, then
    multiplies in increasing column order. Each call dequantizes the entire projection once and shares each
    tile across the input tokens. Scratch space holds up to 32 MiB or one 32-row tile, whichever is larger.
    The runtime discards these tiles after use, so single-token decode pays the full dequantization cost
    on every call. If the shard omits both `codebook_id` and `codebook_map_json`, pass an explicit codebook ID.
- **Zero-copy Metal MoE `mmap` and opt-in lane-major layout** use the canonical `utq.v1` layout by default.
  When `data_start % 16384 == 0`, Metal wraps the shard with `newBufferWithBytesNoCopy` and best-effort `mlock`.
  Other alignments use a buffered allocation. Set `UTQ_METAL_LAYOUT=lane_major` for a 1.000× page-aligned copy
  with best-effort `mlock`. The GPU transcodes the copy in place to the 8-tile lane-major coalesced layout
  (`utq_transcode_v1_to_lm_r*`, `0-ULP` identical output).
- **Phase-keyed execution (`execution_mode`) and status codes:** Pass one of the published C constants from `utq_cuda_runtime.h` / `utq_metal_runtime.h` as `execution_mode`:

  | Entrypoint family | `execution_mode` constant (`uint32_t`) | Behavior |
  |---|---|---|
  | Metal dense forward | `UTQ_EXEC_DECODE` (`0u`) | Ordered FP32 projection for any positive token count |
  | CUDA decode and Metal MoE | `UTQ_EXEC_DECODE` (`0u`) | Deterministic Split-K decode |
  | CUDA dense forward | `UTQ_CUDA_DENSE_PREFILL_BF16` (`1u`) | BF16 Tensor Core prefill |
  | CUDA dense forward | `UTQ_CUDA_DENSE_PREFILL_INT8` (`2u`) | INT8 Tensor Core prefill |
  | CUDA MoE forward | `UTQ_CUDA_MOE_PREFILL_INT8` (`1u`) | INT8 Tensor Core routed MoE prefill |
  | CUDA MoE forward | `UTQ_CUDA_MOE_PREFILL_BF16` (`2u`) | BF16 Tensor Core routed MoE prefill |
  | Metal MoE forward | `UTQ_METAL_MOE_PREFILL` (`1u`) | Metal 4 NAX INT8 `matmul2d` prefill (Split-K decode fallback on Metal 3.2) |

  **Status codes:** `0` = success (`>= 0` handle index on dense/embedding handle loaders); `-1` = invalid arguments, pointer alignment, context, or CUDA Graph capture violation; `-2` = memory allocation or copy failure; `-3` = dispatch or bounds error; `-4` = device/execution error; `-5` = shard format or metadata validation failure; `-6` = memory limit exceeded.
- **Routed MoE and zero-requantization TP:** `utq_cuda_moe_forward_dev_bf16`, `utq_cuda_moe_forward_dev_bf16_io`, `utq_metal_moe_forward*`, and `utq_cuda_load_moe_shard_tp` implement routed MoE execution and exact zero-requantization tensor-parallel slicing when `I % (128 * tp_world) == 0`.
- **CUDA C ABI alignment, padding, and capture contracts:** All device-pointer CUDA entrypoints fail closed with `-1` on invalid pointers, alignment, bounds, or stream-capture errors before allocating or freeing scratch memory:
  - **Pointer alignment:** BF16 device buffers require at least 2-byte alignment (with 8-byte vectorized fast paths and 2-byte scalar fallbacks in MoE/dense-decode/embed kernels); `utq_cuda_prep_dense_bf16` requires 4-byte-aligned `d_x_rot_bf16`; `utq_cuda_dequant_dense_bf16` requires 16-byte-aligned `d_w_bf16`; `float` and `uint32_t`/`int32_t` buffers require 4-byte alignment (16-byte for `d_x_f32` in `utq_cuda_dense_forward_dev_f32`); and `int64_t` `d_ids` in `utq_cuda_embed_lookup_bf16` requires 8-byte alignment.
  - **Padded inputs & output bounds:** `utq_cuda_moe_forward_dev_bf16*` expects zero-padded `[n_tokens, H]` inputs (where `H` is the padded hidden dimension from `utq_cuda_layer_dims`), and `utq_cuda_moe_forward_dev_bf16_io` requires `orig_hidden` in `(0, H]`. `utq_cuda_dense_forward_dev_*` expects padded `[n_tokens, K]` inputs, while `utq_cuda_prep_dense_bf16` and `utq_cuda_dense_multi_decode_dev_bf16` accept unpadded `[n_tokens, orig_k]` with `orig_k` in `(0, K]`.
  - **CUDA Graph scratch lifetime:** Once a CUDA Graph captures a context's decode, prefill, or dense scratch pool, any subsequent call that would require growing that pool (or any stream for which `cudaStreamIsCapturing` returns an error) fails closed immediately with `-1` without calling `cudaFree` or invalidating live captured graph pointers.
  - **Untrusted checkpoints & `orig_shapes_json` mirroring:** Direct C ABI callers handling untrusted `.safetensors` checkpoints should run `utq verify` / `verify_utq_dir` before loading shards (in addition to native fail-closed bounds, overflow-checked 64-bit byte-span, and `INT32_MAX` dimension validation returning `-5` on CUDA / `-7` on Metal). Native single-shard loaders read per-tensor `orig_shape` from the shard header's `__metadata__["orig_shapes_json"]`, so writers setting `"orig_shape"` in `utq_config.json` must mirror identical `"orig_shapes_json"` entries in the corresponding shard header (enforced by `utq verify`).
- **Verification:** Build and run `utq_cuda_verify` (Linux CUDA) and `utq_metal_verify` (Apple Silicon macOS) against `utq::ref_matvec_f64`:
  ```bash
  # Linux CUDA (from repository root; set sm_XX to match local GPU)
  nvcc -O3 -std=c++17 -arch=sm_89 -Iinclude -Ikernels/cuda -Xcompiler -Wall,-Wextra,-Werror \
    kernels/cuda/utq_cuda_verify.cu kernels/cuda/utq_cuda_runtime.cu -o /tmp/utq_cuda_verify
  /tmp/utq_cuda_verify

  # Apple Silicon macOS (from repository root)
  xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror \
    -c kernels/metal/utq_kernels.metal -o /tmp/utq_metal32.air
  xcrun -sdk macosx metallib /tmp/utq_metal32.air -o /tmp/utq_metal32.metallib
  clang++ -ObjC++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc -mmacosx-version-min=15.0 \
    -Iinclude -Ikernels/metal -framework Metal -framework Foundation \
    kernels/metal/utq_metal_verify.mm kernels/metal/utq_metal_runtime.mm -o /tmp/utq_metal_verify
  UTQ_METAL_METALLIB=/tmp/utq_metal32.metallib /tmp/utq_metal_verify
  ```

### 2. PyTorch (`utq.hf`) and vLLM (`utq.vllm`)

- **PyTorch / Hugging Face (`utq.hf`):** `utq.hf.load(model_dir, device="cuda")` supports `transformers >= 4.45` (Python 3.9+) for both `"complete"` checkpoints and verified `base_weights/` overlays, while standard `AutoModelForCausalLM.from_pretrained(...)` after calling `utq.hf.register()` requires `transformers >= 5.0` (Python 3.11+) and accepts self-contained `"complete"` checkpoints only. Both require CUDA compute capability ≥ 8.0 (Ampere+) for native zero-materialization execution, construct an empty Hugging Face skeleton, swap quantized linear modules with `UTQLinear`, embeddings with `UTQEmbedding`, and MoE layers with `UTQMoE`, and stream passthrough tensors on CUDA.
- **Fast CUDA path:** `UTQLinear` calls `libutq_cuda_runtime.so` via `ctypes` using `x.data_ptr()` and `torch.cuda.current_stream().cuda_stream` with zero CPU copies:
  - **BF16 decode (`M < prefill_threshold`, default 64):** `utq_cuda_dense_multi_decode_dev_bf16` executes adaptive Split-K RPT=2 decode for `M <= 2` and transposed Split-K BF16 Tensor Core decode (`m16n8k16`) for `M in [3, prefill_threshold)`, writing directly to strided BF16 output with shared `FWHT-128 + signs` prep across sibling projections.
  - **BF16 prefill (`M >= prefill_threshold`):** `utq_cuda_prep_dense_bf16` + strip-tiled `utq_cuda_dequant_dense_bf16` into a pre-allocated bounded L2-resident BF16 workspace (default 64 MiB, serialized on one CUDA stream) + PyTorch/cuBLAS `torch.mm` (within SPEC L2 2e-2 tolerance; CUDA-Graph capture-safe).
- **Native CUDA embedding lookup (`UTQEmbedding` & `UTQEmbeddingMethod`):** `utq_cuda_embed_lookup_bf16` decodes only the requested token rows directly into BF16 with zero `torch.unique`, zero dynamic allocation, and a warp-uniform GPU OOB `qNaN` guard (plus eager host bounds checking in `utq.hf`). Keeping untied `kind: "embedding"` tables compressed in VRAM avoids BF16 materialization overhead (`utq.hf` also shares a single CUDA handle with tied `lm_head`, while serving plugins automatically materialize tied embeddings when needed for tied `ParallelLMHead` compatibility).
- **vLLM plugin (`utq.vllm`, verified against vLLM 0.35.0):**
  1. Registers `UTQConfig(QuantizationConfig)` via the fail-safe `vllm.general_plugins` entry point (`utq = "utq.vllm:register_plugin"`), probing required vLLM APIs before mutating any state, rolling back cleanly on error without raising into non-UTQ vLLM startup, detecting `utq_config.json` (`schema_version == "utq.v1"`), and supporting both `"complete"` checkpoints and `"overlay"` checkpoints with verified `base_weights/` shards. Two global runtime hooks are deferred until a `UTQConfig` instance is actually constructed (zero global patches during non-UTQ vLLM startup):
     - `VocabParallelEmbedding.__init__`: binds native compressed `UTQEmbeddingMethod` when the active `quant_config` is `UTQConfig` (set `UTQ_VLLM_MATERIALIZE_EMBEDDING=1` to bypass).
     - `DefaultModelLoader.get_all_weights`: streams passthrough + UTQ companion tensors (including verified `base_weights/` overlay bases) for overlay `UTQConfig` checkpoints, and returns the exact original iterator object directly for any non-UTQ config.
     Set `VLLM_PLUGINS` (for example `VLLM_PLUGINS=""` or an explicit allowlist excluding `utq`) to disable plugin auto-discovery; call `utq.vllm.register()` for explicit strict registration.
  2. Implements `UTQLinearMethod(LinearMethodBase)` delegating `apply()` to `torch.ops.utq.dense_fused_forward_bf16` (unfused and fused siblings such as `qkv_proj`, `gate_up_proj`, `in_proj_qkvz`, `in_proj_ba`, and `ParallelLMHead`, including zero-requantization TP ≥ 1 tile slicing).
  3. Implements `UTQMoEMethod(FusedMoEMethodBase)` delegating `apply()` to `torch.ops.utq.moe_forward_bf16` (with zero-requantization TP ≥ 1 via `utq_cuda_load_moe_shard_tp` when `I % (128 * TP) == 0`, zero-sync GPU clamping of masked `-1`/OOB routing IDs, and `FULL_AND_PIECEWISE` CUDA Graph capture).
  4. Implements `UTQEmbeddingMethod(QuantizeMethodBase)` delegating `embedding()` to `torch.ops.utq.embed_lookup_bf16` (`FULL_AND_PIECEWISE` CUDA-Graph capture-safe).
- **Runtime tuning and cache environment variables:**
  - `UTQ_CACHE_DIR`: Override the cache root for on-demand compiled native libraries (default `~/.cache/utq`).
  - `UTQ_PREFILL_THRESHOLD`: Token threshold switching dense layers from fused Split-K / TC decode to dequant + `torch.mm` prefill (default 64).
  - `UTQ_MOE_PREFILL_THRESHOLD`: Token threshold switching routed MoE layers to prefill dispatch (default 33 in `utq.vllm` and `utq.hf`, 8 in the core runtime helper, or `UTQ_PREFILL_THRESHOLD` if set).
  - `UTQ_CUDA_MOE_GROUP_DECODE`: Multi-token CUDA MoE decode grouping (`1` default, shares one weight decode across up to four slots routed to the same expert for chunks of three or more tokens; set `0` to disable; 1–2 token chunks keep the low-register single-slot and fused-preparation paths).
  - `UTQ_MOE_PREFILL_MODE`: Routed MoE prefill dispatch mode (`bf16` default, `int8`, `fp8`, or `auto`; deterministic batching flags unconditionally force `bf16`).
  - `UTQ_DENSE_PREFILL_MODE`: Dense CUDA prefill dispatch mode (`bf16` default, `fp8`, or `auto`; uses cuBLASLt FP8 E4M3 for eager `m > 64` when `UTQ_CUDA_DENSE_FP8 != 0`, falling back to `bf16` under CUDA Graph capture, post-capture stream mismatch, or deterministic batching).
  - `UTQ_CUDA_DEQUANT_WORKSPACE_MIB` sets the BF16 dequantization workspace in MiB within [8, 256]. The core runtime defaults to 64 MiB. vLLM targets half the device L2 cache in power-of-two steps from 8 to 64 MiB. If the cache size is unavailable, vLLM uses 8 MiB for a detected SM 121 device and 64 MiB otherwise.
  - `UTQ_CUDA_DECODE_SPLIT_K`: Optional fixed Split-K factor override in [1, 12] for dense decode (default unset = auto adaptive).
  - `UTQ_CUDA_PRE_CHUNK_SLOTS`: Optional max MoE prefill chunk slots in [512, 65536] for VRAM-adaptive prefill scratch (default unset = 32768 ceiling).
  - `UTQ_VLLM_MATERIALIZE_EMBEDDING`: Set `1` to materialize `kind: "embedding"` tables to BF16 in vLLM instead of using native compressed `utq_cuda_embed_lookup_bf16`.

#### Measuring the MoE prefill threshold

Use the same checkpoint, token inputs and routing IDs at each token count `C = 1, 4, 8, 16, 32, 64`.
Set `UTQ_MOE_PREFILL_MODE=bf16` and `UTQ_CUDA_MOE_PREFILL_CUBLAS=0`. Start a fresh worker for each
configuration so the layer settings and captured CUDA Graphs reflect the selected path.
An explicit `moe_prefill_threshold` in the model configuration takes precedence over the environment.

| Path | `UTQ_MOE_PREFILL_THRESHOLD` | `UTQ_CUDA_MOE_GROUP_DECODE` |
| --- | --- | --- |
| Single-slot decode | 65 | 0 |
| Grouped decode | 65 | 1 |
| BF16 Tensor Core prefill | 1 | 1 |

Warm each shape before timing. Record median GPU time for repeated runs with CUDA events on the same stream,
keeping eager and graph replay measurements separate. Prefill starts at the threshold, including equality.
The threshold counts tokens entering the layer, before top-k expansion.

#### Qwen4 replay

Both Linux wheels include a separate CUDA selector (`utq/_libs/libutq_selector2.so`) for Qwen4 sparse attention. On vLLM `0.35.0rc1.dev1031+g5443de9e9` it verifies the private QSA module by SHA-256 and checks the live `_topk` function before replacing it. A version, source, symbol or library mismatch logs a warning and leaves stock QSA in place. Short rows (≤ 512 columns) use stock vLLM. Wider rows through 4,608 columns use stable descending order with lower visible block IDs first on ties. Above 4,608 columns, default mode uses a stable PyTorch sort (validating tensor shapes/devices before falling back) while opt-in fixed-width deterministic mode fails closed. The normal scheduler remains active by default.

For experimental fixed-width replay, set `UTQ_VLLM_DETERMINISTIC_BATCH=1` in a fresh dedicated process with a local Qwen4-35B-A3B UTQ checkpoint (`max_model_len=16384`, `max_num_seqs=8`, `max_num_batched_tokens=8192`, `async_scheduling=True`, `enable_prefix_caching=False`, `decode_cudagraph_capture_request_sizes=[8]`). The opt-in verifies the scheduler, engine and input processor, admits one whole prompt at a time, and pads small sampling heads to eight rows to match the single decode graph.

### 3. Apple Silicon MLX (`utq.mlx`)

`utq.mlx` is a zero-fork mlx-lm integration (`mlx-lm>=0.32.2`, macOS 15+ MSL 3.2 and macOS 26+ Metal 4) powering `utq mlx generate` and `utq mlx serve`:

- **Entry point (`utq.mlx.load`):** `utq.mlx.load(repo_or_dir, backend="auto")` verifies `"complete"` or `"overlay"` (`base_weights/` or explicit `base_dir`) checkpoints via `verify_utq_dir`, constructs the mlx-lm or mlx-vlm model skeleton, swaps quantized dense layers with `UTQMLXLinear` (wiring sibling fusion groups for `q/k/v`, `gate/up`, and `in_proj_qkv/z`), swaps routed MoE layers with `UTQMLXSwitchGLU` (with zero-requantization TP ≥ 1 via `mx.distributed`), replaces quantized embeddings with `UTQMLXEmbedding`, validates passthrough tensors, and returns `(model, tokenizer_or_processor)`.
- **Metal 3.2 and Metal 4 kernels (`mx.fast.metal_kernel`):**
  - **Decode (C=1):** Fused in-register 1-bit `signs` flip + orthonormal Sylvester FWHT-128, coalesced `uint4` 4-tile trellis staging, threadgroup `s_lut`, threadgroup-local Split-K (zero global partials), and 2-output / 3-output fused sibling dispatch.
  - **Batched decode and prefill (`M >= 2`, BF16/FP16):**
    - On Apple Silicon M5+ with Metal 4 NAX (verified once per process by a tiny synthetic `matmul2d` capability probe with automatic fallback to the MSL 3.2 path if unsupported): `2 <= M <= 32` uses fused 1-simdgroup Split-K W8A16 (`bfloat × int8 -> float`) NAX (0 MiB transient, zero activation quantization); `33 <= M < 256` uses fused single-launch `B128F/RF` `int8 × int8` NAX (0 MiB transient); `M >= 256` uses lazy N-tiled `int8` weight unpack (`1 B/weight`, ≤ 128 MiB transient) feeding cooperative `B128F/RF` `int8 × int8` NAX GEMM, with shared `x_rot` / `(q_x, s_x)` reuse across `signs_alias` siblings.
    - On M1–M4 / MSL 3.2 (or when `UTQ_MLX_DISABLE_NAX=1` or the NAX probe falls back): `M >= 16` uses lazy N-tiled `utq_dequant_q_tile` (≤ 128 MiB transient workspace) feeding native `mx.matmul`, and `2 <= M < 16` uses FP32-accumulated batched decode GEMV.
  - **Native compressed embeddings (`UTQMLXEmbedding`):** On-the-fly Metal lookup kernel decoding only the requested token rows (`materialize_embedding=False` default, strict `0 <= id < V` bounds checking, `.as_linear()` for tied heads).
- **MLX tuning environment variables:**
  - `UTQ_MLX_EXACT_FP32=1`: Force exact IEEE-754 FP32 inner accumulation for BF16/FP16 inputs (bypasses Metal 4 NAX and half-precision decode accumulators).
  - `UTQ_MLX_DISABLE_NAX=1`: Disable the Apple M5+ Metal 4 NAX fast paths and route `M >= 2` through the MSL 3.2 fallback kernels.
  - `UTQ_MLX_STREAM_LARGE_PROJECTIONS=1`: Enable 1-chunk-lag tile streaming for large vocabulary output heads during prefill.
  - `UTQ_MLX_LAYOUT=lane_major|canonical`: Select resident trellis layout on Apple Silicon MLX (`lane_major` 8-tile lane-major coalesced default, 1.000× resident RAM, `0-ULP` identical output; `canonical` escape hatch).

### 4. Checkpoint release manifests

The [`utq.release.v1` schema](spec/utq.release.v1.schema.json) describes a checkpoint independently of its
`utq.v1` wire format. Generate a manifest from a local checkpoint and declare the capabilities it supports.

```python
import json
from pathlib import Path
from utq.release import generate_manifest, load_manifest, render_commands

manifest = generate_manifest("model-utq", "example/Demo-UTQ", ["cuda_tp", "mlx_standalone"])
Path("release.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
for command in render_commands(load_manifest("release.json"), tensor_parallel_size=2):
    print(command)
```

Generation verifies the shard digests against the checkpoint and records SHA-256 and byte counts for
`utq_config.json`, `model.safetensors.index.json` and each listed shard. The footprint counts these files
and the weight subset separately. `validate_manifest` checks the fields and totals in memory.
Byte counts use positive integer literals. The reader rejects floating-point values such as `5.0`,
duplicate JSON keys and excessive nesting.

For complete checkpoints, `cuda_tp` supplies tensor-parallel `utq serve` and vLLM examples, and
`mlx_standalone` supplies an `utq mlx serve` example. The renderer returns an empty list for overlays.
`split_moe_remote`, `contiguous_layer_partition` and `metal_standalone` describe engine capabilities without
selecting an executable.

---

## Part II: Implementing an independent reader

### Pre-flight checklist

1. **Manifest and version gate:** Parse `utq_config.json`, reject `min_reader_version > 1` and any unknown string in `required_features` (including additive extensions `rate_1p0` for 1.0 bpw on codebook 0, `per_expert_bpw` in [`spec/extensions.md`](spec/extensions.md), and `int8_gs64`, `nf4_ple_gs64`, `nf4_mtp_gs64` in [`docs/aux-extensions.md`](docs/aux-extensions.md) unless implemented by the reader).
2. **Auxiliary extensions (optional, fail-closed):** Readers targeting deployed 0.1.0 Qwen4 checkpoints should implement the three group-64 auxiliary extensions in [`docs/aux-extensions.md`](docs/aux-extensions.md) (`int8_gs64` symmetric INT8 weights + `F16` `[N, K/64]` scales; `nf4_ple_gs64` and `nf4_mtp_gs64` packed `U8` low/high-nibble NF4 weights + `F16` `[..., K/64]` scales using `NF4_LUT_F32`). Both `utq_config.json["required_features"]` and `config.json["quantization_config"]["required_features"]` must declare active auxiliary features (and `"ple_embedding_dtype": "nf4_gs64"` when `"nf4_ple_gs64"` is present). See also [`docs/aux-quant.md`](docs/aux-quant.md).
3. **Codebooks:** Embed or load the 1,664 literal bytes from [`spec/luts.bin`](spec/luts.bin) and verify against [`spec/luts.sha256`](spec/luts.sha256).
4. **Alignment is recommended, not required:** Writing shards with `data_start % 16384 == 0` is recommended so Apple Silicon readers can `mmap` payloads zero-copy, but alignment is **not** a format validity prerequisite. Independent readers MUST NOT reject unaligned shards and MUST fall back cleanly to buffered loads when `data_start % 16384 != 0`.
5. **Tensor invariants:** Handle `kind ∈ {"dense", "moe", "embedding"}`, resolve same-shard `signs_alias`, pad inputs to `K` and trim outputs/weights to `orig_shape`, and honor `tied_weights` when `lm_head` is omitted.
6. **Conformance:** Pass L1 (bit-exact `q` `int8` and +0.0-canonicalized little-endian `float32` `W_rot` SHA-256 digests across all 21 positive vectors covering all 16 valid `(codebook_id, bpw_x2)` pairs), L2 (numerical matvec and embedding lookup tolerances against the FP64 reference oracle), and L3 (fail-closed rejection of all 18 negative vectors).

### ggml, ik_llama.cpp, and custom C++ readers

- **Ingestion:** Read `utq.v1` `.safetensors` directly (or carry `.trellis`, `.scales`, `.signs`, `bpw_x2`, and `codebook_id` inside custom container tensors without re-encoding).
- **CPU / SIMD kernel:**
  1. Pre-transform input vector `x` in blocks of 128 (`signs` bitmask sign flip + in-place 7-stage orthonormal Sylvester FWHT-128 scaled by `1/sqrt(128)`).
  2. For each `TILE_32x8`, build the `nwords + 2` ring buffer, extract 8 states per row via 64-bit little-endian shifts, hash `((s * 0x6B859E4D) & 0xFFFFFFFF) >> shift`, look up signed `int8` from `luts.bin`, accumulate dot products (AVX2/AVX-512/NEON sdot/i8mm), and scale by `scales[r] * (1.0f / 128.0f)`.
- **GPU backends:** Reuse [`kernels/cuda/kernels_utq.cuh`](kernels/cuda/kernels_utq.cuh) and [`kernels/metal/utq_kernels.metal`](kernels/metal/utq_kernels.metal) directly (standard CUDA / Metal headers only). Note that `kernels_utq.cuh` operates on 1.000×-byte GPU-transcoded 8-tile lane-major words: direct CUDA integrators calling kernels from `kernels_utq.cuh` must invoke `utq_transcode_v1_to_lm_kernel<RATE_X2>` in-place once after uploading raw `utq.v1` `.trellis` bytes to VRAM (`utq_cuda_runtime.cu` performs this automatically on every shard/dense/embedding load). In `utq_kernels.metal`, `utq_dec_*` / `utq_pre_i8_*` read raw `utq.v1` bytes directly, while `utq_dec_lm_*` / `utq_pre_i8_lm_*` read GPU-transcoded words from `utq_transcode_v1_to_lm_r*`.
- **Validation:** Cross-check dequant and matvec kernels against `conformance/vectors/v1/` (L1 + L2 + L3).
