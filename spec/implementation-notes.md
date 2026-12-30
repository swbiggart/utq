# `utq.v1` Implementation Notes (Informative)

> **Status:** Informative (non-normative). For the frozen binary format specification (bits → weights), see [`../SPEC.md`](../SPEC.md).

This document summarizes recommended execution paths, backend kernel patterns, and model-specific integration practices used by the reference CUDA, Metal 4, and PyTorch runtimes in `utq/`.

---

## 1. Phase-Keyed Execution Contract (Speculative Decoding Determinism)

Inference engines running speculative decoding benefit from separating decode/verify from prompt prefill using an explicit `uint32_t execution_mode` parameter (never switching on batch size `M`):

- **Decode & Speculative Verification (`UTQ_EXEC_DECODE = 0`, for any `M`):** Execute unquantized-activation (`BF16`/`FP16` `x_rot`) deterministic 2-pass Split-K decode GEMV. Because reduction order is fixed across `split_k`, multi-token verification windows (`M > 1`) stay bit-exact with single-token decode (`draft ON == draft OFF`).
- **Dense Prefill (`UTQ_CUDA_DENSE_PREFILL_BF16 = 1`, default):** Execute zero-drift `BF16` Tensor Core GEMM (`mma.sync.aligned.m16n8k16` on CUDA) using the exact power-of-two `q(s) * 2^-7` `BF16` LUT. Opt-in `UTQ_CUDA_DENSE_PREFILL_INT8 = 2` selects per-block `g=128` symmetric `INT8` Tensor Core prefill.
- **MoE Prefill (`UTQ_CUDA_MOE_PREFILL_INT8 = 1` / `UTQ_METAL_MOE_PREFILL = 1`):** Group active `(token, expert)` slots into 16/32-row expert tiles on GPU and execute `INT8` Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` on CUDA `sm_80/86/89/90/120`) or Metal 4 NAX `INT8` `matmul2d` with `g=128` symmetric `int8` activation quantization post-`H128`:
  $$x_{\text{rot},g} \approx x_{\text{scale},g} \cdot \hat{x}_{\text{i8},g}, \qquad y_r = s_{\text{row,eff}}[r] \sum_g \big(x_{\text{scale},g} \cdot 2^{-7}\big) \sum_{k \in g} q_{r,k} \hat{x}_{\text{i8},k}$$
  Passing `UTQ_CUDA_MOE_PREFILL_BF16 = 2` on CUDA MoE selects zero-drift `BF16` Tensor Core prefill (default in the Python `utq.hf` / `utq.vllm` binders via `UTQ_MOE_PREFILL_MODE=bf16`).

---

## 2. Backend Kernel & Memory Architecture

### NVIDIA CUDA (`kernels/cuda/`)
- **Default Linux wheel targets** compile with zero register spills.
  - x86_64 ships `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120` and `sm_121` cubins with
    `compute_80` and `compute_120` PTX.
  - aarch64 ships `sm_90` and `sm_121` cubins with `compute_80` PTX. The runtime also includes
    `compute_89` and `compute_90` PTX for FP8 prefill.
- **Ring unpack:** Load `tw_ring[0..nwords+1]` into shared memory; extract each lane's 64-bit window via `__funnelshift_r` (2-word path for `bpw_x2 ∈ {3, 4, 5, 6, 8}`, 3-word path otherwise).
- **Isolated scratch pools:** Separate static `dec` scratch (immutable after load so captured CUDA Graphs never invalidate pointers), chunked `pre` scratch (100% GPU-side tile grouping, zero host syncs), and lazy `host_io` scratch.
- **Zero-copy C ABI:** `utq_cuda_dense_forward_dev_bf16` and `utq_cuda_moe_forward_dev_bf16` accept device pointers and `cudaStream_t` directly for PyTorch/vLLM/C++ runtimes.

### Apple Silicon Metal 4 (`kernels/metal/`)
- **16 KB zero-copy `mmap`:** When a shard's `data_start` is a multiple of `16,384` bytes (Apple Silicon VM page size), the payload can be wrapped directly with `newBufferWithBytesNoCopy` without host copies. If an external writer produces an unaligned shard, conformant readers fall back to buffered allocation.
- **Kernels:** 1-simdgroup Split-K exact `FP16` decode GEMV + Metal 4 NAX `INT8` `matmul2d` prefill + 4-element-per-lane orthonormal `FWHT-128` simdgroup butterfly.

---

## 3. Model-Specific Fused MoE Activations

The reference C++ header (`include/utq_v1.h`) and CUDA/Metal MoE runtimes support four activation modes via `act_mode` (these are model semantics, not weight format properties):

| `act_mode` | Constant | Formula |
|---:|---|---|
| `0` | `ACT_SWIGLU` | $\text{silu}(g) \cdot u$ |
| `1` | `ACT_SWIGLU_CLAMPED` | BF16-rounded clamped SwiGLU ($g \le \text{limit}$, $\lvert u \rvert \le \text{limit}$) |
| `2` | `ACT_SWIGLU_GPTOSS` | BF16-rounded clamped $(u + 1) \cdot \text{silu}_{1.702}(g)$ |
| `3` | `ACT_SITU` | BF16-rounded SiTU-GLU: $\beta \tanh(g/\beta)\sigma(g) \cdot (\beta_{\text{lin}} \tanh(u/\beta_{\text{lin}}))$ |

---

## 4. Exact Zero-Requantization Tensor Parallelism (`TP`)

Because `FWHT-128` is block-diagonal in blocks of `128` columns and `TILE_32x8` tiles are independent along both `rt` (32 rows) and `cb` (8 columns), any projection with intermediate size `I % (128 * tp_world) == 0` can be sliced across `tp_world` ranks with **zero requantization and bit-exact equivalence** (`y_rank0 + y_rank1 == y_full`):

- **Column-parallel (`gate_proj` / `up_proj` / `qkv`):** Slice output row-tiles `rt ∈ [rt0, rt1)` and `scales[n0:n1]`; replicate `signs`.
- **Row-parallel (`down_proj` / `o_proj`):** Slice input column-tiles `cb ∈ [cb0, cb1)` per `(e, rt)` and `signs[su0:su1]`; replicate `scales`; all-reduce partial outputs.

---

## 5. Embedding Table Execution (`kind: "embedding"`)

Two equivalent execution strategies are recommended for `kind: "embedding"` tables (`[V, D]`):

1. **On-The-Fly Tile Lookup (Default in `UTQEmbedding`, `materialize=False`):** For each unique token ID `t`, decode only its enclosing 32-row tile `rt = t // 32` across all `cb ∈ 0..K/8-1` (chunked to keep peak transient memory bounded), apply `FWHT-128` and `signs` to row `t % 32`, and trim to `orig_D`. Keeps resident embedding memory at the compressed `utq.v1` size (~0.59 GiB vs 2.4 GiB BF16).
2. **One-Shot Materialization at Load (`materialize=True`):** Decode the table once to `BF16` on CPU or GPU during model load (`[V, D]`, ~2.4 GiB for `V=248320, D=5120`), then execute standard `F.embedding`. Zero custom lookup kernel required; keeps on-disk checkpoint compact (e.g., `0.59 GiB` at `4.0 bpw`).

---

## 6. Quantizer Reference Settings

The included CUDA Viterbi + block-8 LDLQ quantizer (`utq quantize` / `utq calibrate`) defaults to:

- `preset = "balanced"` (`block_ldl = 8`, `warm_steps = 64`), with `"fast"` (`1, 32`) and `"quality"` (`8, 128`).
- Precision-dependent `cb_scale` folded into `scales` on disk: `DEFAULT_CB_SCALE = {3: 0.96, 4: 1.00, 5: 1.04, 6: 1.08, 7: 1.10, 8: 1.10, 9: 1.10, 10: 1.16, 11: 1.16, 12: 1.22}`.
- `signs_alias` deduplication across projections sharing identical input activations (`q/k/v`, `gate/up`, `in_proj_qkv/in_proj_z`).

---

## 7. Hugging Face Hub Cache Symlinks (`SPEC §2.1(5)`)

`SPEC §2.1(5)` forbids checkpoint files from escaping the checkpoint root via `..`, absolute paths, or arbitrary symlinks. To allow zero-copy reads directly from local `huggingface_hub` snapshot caches without breaking containment, the reference Python verifier and loader (`utq.pack._is_hf_hub_snapshot_blob`) accept **only** two canonical read-only cache layouts while rejecting every other symlink and all directory-symlink escapes:

1. **Classic 1-hop repo blob:** `<cache>/models--<org>--<repo>/snapshots/<rev>/<rel>` → regular file under the same repo's non-symlink `<cache>/models--<org>--<repo>/blobs/<etag>`, with kernel path identity (`cand.resolve() == hop1.resolve()`).
2. **2-hop shared Xet blob store (`huggingface_hub >= 2.x`):** `<repo>/blobs/<etag>` → regular file `<cache>/blobs/<2-hex>/<64-hex>` whose `<2-hex>` prefix matches the first two lowercase hex digits of the 64-char filename, under a non-symlink `<cache>/blobs/` directory containing a non-symlink regular-file `.huggingface-shared-blobs` marker, with kernel path identity (`cand.resolve() == hop2.resolve()`).
