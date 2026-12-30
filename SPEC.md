# `utq.v1` — Unified Trellis Quantization Format Specification (Frozen)

> **Status:** Frozen (`min_reader_version = 1`). This document is the sole normative specification for decoding `utq.v1` bits into floating-point weights. Execution strategies, backend kernel scheduling, and model activation formulas are informative and live in [`spec/implementation-notes.md`](spec/implementation-notes.md).

The key words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** are interpreted as described in RFC 2119.

---

## 1. Scope & Versioning

A `utq.v1` artifact stores dense, MoE and embedding weights in Hugging Face `.safetensors` shards with a
JSON manifest (`utq_config.json`). The core covers 1.5–6.0 bits per weight (bpw) in half-bit steps.
The additive extensions `rate_1p0` and `rate_high` cover 1.0 bpw and 6.5–8.0 bpw respectively.

- **Single Reader Version Gate:** `min_reader_version` (integer `1` in `utq.v1`) is the sole normative compatibility gate in both `utq_config.json` and shard `__metadata__`. A reader supporting version `V` **MUST** reject any manifest or shard with `min_reader_version > V`.
- **Mandatory Features & Additive Extensions:** `required_features` (optional JSON array of strings in `utq_config.json`, or `required_features_json` in shard `__metadata__`) lists mandatory reader capabilities. Known `utq.v1` feature identifiers are `"lsb_ring"`, `"packed_1bit_u32_signs"`, `"embedding"`, `"tied_weights"`, and the additive extensions `"per_expert_bpw"`, `"rate_1p0"` and `"rate_high"` (specified in [`spec/extensions.md`](spec/extensions.md)). Writers **MUST** emit `"rate_1p0"` only when at least one tensor or expert actually uses `bpw_x2 = 2`, preserving 100% compatibility with `utq 0.1.x` readers on all `1.5–6.0 bpw` checkpoints. A reader **MUST** reject any artifact listing an unrecognized feature in `required_features`. Additive format extensions stay under `utq.v1` (`min_reader_version = 1`) gated fail-closed by `required_features`; `min_reader_version = 2` / `utq.v2` is reserved for breaking changes to the frozen core only.
- See [`spec/VERSIONING.md`](spec/VERSIONING.md) for evolution rules and [`spec/extensions.md`](spec/extensions.md) for additive `utq.v1` extensions.

---

## 2. Container & Alignment

Weights are stored in strict Hugging Face `.safetensors` files:

- **Zero-Gap Layout (MUST):** Tensor `data_offsets` `[start, end)` **MUST** be contiguous, non-overlapping, start at `0`, match exact dtype × shape byte counts, and satisfy `8 + header_len + last_end == file_size`. All multi-byte scalars are little-endian.
- **16 KB Alignment (Writer SHOULD / Reader MUST NOT Require):** Writers **SHOULD** right-pad the UTF-8 JSON header with ASCII spaces (`0x20`) so `data_start = 8 + header_len` is an exact multiple of `16,384` bytes (`16 KB`), and **SHOULD** order tensors as `.trellis`, then `.scales`, then `.signs`. Readers **MUST NOT** reject an otherwise valid shard solely because `data_start % 16384 != 0` (readers **MAY** emit a warning and fall back from zero-copy `mmap` to buffered reads, or offer opt-in `--strict-align` verification).
- **Shard `__metadata__` (MUST for UTQ shards):**
  - `"mul_const": "0x6B859E4D"`
  - `"bit_order": "lsb_ring"`
  - `"codebook_id"` (`"0"|"1"|"2"`) and/or `"codebook_map_json"` (JSON map `prefix -> cb_id`)
  - Optional: `"schema_version": "utq.v1"`, `"min_reader_version": "1"`, `"required_features_json"`, `"bpw_x2"`, `"bpw_x2_map_json"`, `"signs_alias_json"`, `"orig_shapes_json"`, `"kind_map_json"`, `"tied_weights_json"`, `"rot_out"` (`"false"`/`"0"`), `"tail_bite"` (`"true"`/`"1"`), `"signs_dtype"` (`"packed_1bit_u32"`), `"tile_shape"` (`"32x8"`), `"hadamard_block"` (`"128"`), `"scale_factor"` (`"128.0"`).

The additive `rate_high` extension uses `bpw_x2 = 13..16` (6.5–8.0 bpw), 52–64 words per tile and
codebook 1 or 2 (default 2). Writers **MUST** declare `"rate_high"` in shard `required_features_json`
exactly when that shard contains a rectangular tensor or an expert at these precisions. The same rule applies
across the checkpoint to `utq_config.json.required_features` and complete-mode
`config.json.quantization_config.required_features`. Readers **MUST** reject missing or unused declarations.
Default encoder scales for `bpw_x2 = 13, 14, 15, 16` are respectively `1.28, 1.18, 1.18, 1.18`.
Decoders use the stored scales.

### 2.1 Metadata Precedence & Consistency

Readers **MUST** enforce strict consistency whenever redundant or per-tensor metadata keys appear together (fail closed on any conflict):

1. **`codebook_map_json` vs. `codebook_id`:**
   - Every UTQ shard containing rectangular `.trellis` tensors **MUST** specify `"codebook_map_json"`, `"codebook_id"`, or both (all-flat `"per_expert_bpw"` shards omit both per the precedence matrix below).
   - When `"codebook_map_json"` is present, it is authoritative per rectangular tensor prefix: every rectangular quantized `<prefix>` in the shard **MUST** appear in `"codebook_map_json"` with an integer value in `{0, 1, 2}` forming a valid `(codebook_id, bpw_x2)` pair.
   - Scalar `"codebook_id"` **MAY** accompany `"codebook_map_json"` **only** on single-codebook shards where `"codebook_id"` equals every entry in `"codebook_map_json"`. Multi-codebook shards **MUST** omit scalar `"codebook_id"`. Readers **MUST** reject missing map entries and any disagreement between `"codebook_id"` and `"codebook_map_json"`.
2. **Shard `bpw_x2` / `bpw_x2_map_json` vs. `.trellis` Width & Per-Expert Precedence Matrix:**
   - The authoritative precision for rectangular `<prefix>.trellis` is `bpw_x2 = trellis.shape[-1] / 4` (requiring `trellis.shape[-1] % 4 == 0` and `bpw_x2 ∈ {2..16}`).
   - When a shard uses the additive `"per_expert_bpw"` extension (`.trellis_flat` + `.expert_bpw_x2` + `.expert_codebook_id`, see [`spec/extensions.md`](spec/extensions.md)), scalar `"bpw_x2"` and `"codebook_id"` **MUST** be omitted across the entire shard, and projection maps **MUST** cover rectangular prefixes only:

     | Shard composition | Scalar `bpw_x2` / `codebook_id` | Projection maps (`bpw_x2_map_json` / `codebook_map_json`) | Expert tables (`.expert_bpw_x2` / `.expert_codebook_id`) |
     |---|---|---|---|
     | Uniform rectangular | Allowed (must agree with maps/shapes) | Optional, consistent | Absent |
     | Mixed rectangular | Omit conflicting scalars | Required for mixed prefixes | Absent |
     | Mixed rectangular + flat | Omit | Rectangular prefixes only | Flat prefixes only |
     | All flat | Omit | Omit | Required for every flat prefix |

   - If scalar `"bpw_x2"` is present on a rectangular-only shard, every `.trellis` tensor in the shard **MUST** have `trellis.shape[-1] / 4 == int(bpw_x2)` (mixed-`bpw` shards **MUST** omit scalar `"bpw_x2"`).
   - If `"bpw_x2_map_json"` is present, every listed entry **MUST** match the tensor's `.trellis` width (and scalar `"bpw_x2"`, if present). Readers **MUST** reject any discrepancy.
3. **`signs_alias` Scope & Manifest Agreement:**
   - `signs_alias` is normatively **same-shard** and carried in the shard's `__metadata__["signs_alias_json"]` mapping `<prefix> -> "<canonical_prefix>.signs"`.
   - The target tensor **MUST** exist inside the **same** `.safetensors` shard with dtype `U32` and valid shape (`[K/32]` for `dense`/`embedding`, or `[K/32]` / `[E, K/32]` for `moe`). Cross-shard `signs_alias` targets are forbidden in `utq.v1` and **MUST** be rejected.
   - `tensors[<prefix>]["signs_alias"]` in `utq_config.json` is an informative mirror that **MUST** agree with the shard's `signs_alias_json`; directory verifiers **MUST** reject any mismatch.
4. **Frozen ABI Constants:**
   - Whenever `"rot_out"`, `"tail_bite"`, `"signs_dtype"`, `"tile_shape"`, `"hadamard_block"`, or `"scale_factor"` appear in `utq_config.json` or shard `__metadata__`, readers **MUST** reject any value other than `rot_out = false`, `tail_bite = true`, `signs_dtype = "packed_1bit_u32"`, `tile_shape = "32x8"`, `hadamard_block = 128`, and `scale_factor = 128.0`.
5. **Safe Relative Paths:**
   - All shard filenames in `utq_config.json` (`tensors[*].shard`, `layers[*].shard`, `passthrough_shards`, `shard_sha256` keys) and `model.safetensors.index.json` (`weight_map` values) **MUST** be relative paths resolving strictly within the checkpoint directory (no leading `/`, backslashes, `..` traversal segments, or symlinks escaping the checkpoint root).

---

## 3. Tensors, Shapes, Padding & `signs` Sharing

Each quantized tensor `<prefix>` has `kind ∈ {"dense", "moe", "embedding"}` and is represented by three logical arrays:

| Suffix | Dtype | `dense` / `embedding` Shape | `moe` Shape | Meaning |
|---|---|---|---|---|
| `<prefix>.trellis` | `U32` | `[N/32, K/8, 4 * bpw_x2]` | `[E, N/32, K/8, 4 * bpw_x2]` | Little-endian LSB-first circular `TILE_32x8` trellis words |
| `<prefix>.scales` | `F32` | `[N]` | `[E, N]` | Effective output row scales (`2^-7` folded) |
| `<prefix>.signs` | `U32` | `[K/32]` | `[K/32]` (shared) or `[E, K/32]` | Packed 1-bit Rademacher input signs |

- **Stored Dimensions (MUST):** `E >= 1`, `N > 0`, `K > 0`, `N % 32 == 0`, `K % 128 == 0`, `bpw_x2 ∈ {2..16}` (`2` = additive `1.0 bpw` with `codebook_id = 0` and `nwords = 8`).
- **Representable Bounds (Implementation Note):** Native readers use signed 32-bit kernel dimensions (`E, N, K < 2^31`, i.e., `E <= 2,147,483,647`, `n_rt = N/32 <= floor((2^31 - 1)/32) = 67,108,863`, `n_cb = K/8 <= floor((2^31 - 1)/8) = 268,435,455`) and **SHOULD** compute all expected tensor byte spans and allocation sizes with overflow-checked 64-bit arithmetic before allocating memory or dispatching kernels.
- **Padding & Trimming (`orig_shape`):** When a natural weight shape `[orig_N, orig_K]` or `[E, orig_N, orig_K]` is not aligned to `(32, 128)`, writers zero-pad rows/columns to `N = ceil(orig_N / 32) * 32` and `K = ceil(orig_K / 128) * 128`, set `scales[..., orig_N:] = 0.0`, and record `"orig_shape": [orig_N, orig_K]` (or `[E, orig_N, orig_K]`). Readers **MUST** reject `orig_shape` outside `(0, N] × (0, K]` (or `orig_E != E`) and **MUST** trim reconstructed weights/outputs to `orig_shape`. When omitted, `orig_shape` equals the padded shape.
- **Input Sign Sharing (`signs_alias`):** Multiple projections in the **same shard** sharing identical `signs` **MAY** omit `<prefix>.signs` and map `<prefix> -> "<canonical_prefix>.signs"` in the shard's `__metadata__["signs_alias_json"]` (mirrored identically as `"signs_alias"` in `utq_config.json`; see §2.1). Every `signs_alias` target **MUST** resolve inside the same shard to an existing `U32` tensor of valid shape `[K/32]` (or `[E, K/32]` for MoE); broken, cross-shard, wrong-dtype, wrong-shape, or manifest-mismatched aliases **MUST** be rejected.
- **Embeddings & Tied Weights (`kind: "embedding"`, `tied_weights`):** An embedding table of shape `[V, D]` is encoded identically to a `dense` matrix `[N, K] = [pad32(V), pad128(D)]` with `orig_shape = [V, D]`. Row `t ∈ [0, V)` reconstructs token embedding `W[t, :D]` in the unrotated domain. Optional `"tied_weights": true` indicates that an omitted `lm_head` shares the embedding weight matrix.

---

## 4. Exact Bits-to-Weights Reconstruction

Let $N, K$ be the stored padded dimensions (`N % 32 == 0`, `K % 128 == 0`). For `moe`, apply the steps below independently per expert $e \in [0, E)$.

### 4.1 Circular Ring Tile Unpack (`TILE_32x8`)

Tile `(rt, cb)` (`0 <= rt < N/32`, `0 <= cb < K/8`) covers rows `r = 32*rt + lane` (`lane ∈ 0..31`) and columns `k = 8*cb + q` (`q ∈ 0..7`), stored as `nwords = 4 * bpw_x2` little-endian `uint32_t` words `tw[0 .. nwords - 1]`.

Let `k_even = bpw_x2 // 2` and `k_odd = (bpw_x2 + 1) // 2`. Form the ring array `tw_ring[0 .. nwords + 2]`:

```text
tw_ring[0]          = tw[nwords - 1]   // tail-biting circular wrap
tw_ring[1..nwords]  = tw[0..nwords-1]  // LSB-first packed branch symbols
tw_ring[nwords + 1] = 0
tw_ring[nwords + 2] = 0
```

For `bpw_x2 <= 12` and each `lane ∈ 0..31`, compute the starting bit offset and 64-bit unsigned little-endian window:

```text
b0    = 16 + 4 * lane * bpw_x2 + k_even
widx  = b0 >> 5
off   = b0 & 31
val96 = tw_ring[widx] | (tw_ring[widx + 1] << 32) | (tw_ring[widx + 2] << 64)
bits  = (val96 >> off) & 0xFFFFFFFFFFFFFFFF
```

Extract the 8 sequential 16-bit trellis states `s[0..7]` for `pair ∈ 0..3`:

```text
s[2 * pair]     = (bits >> (pair * bpw_x2)) & 0xFFFF
s[2 * pair + 1] = (bits >> (pair * bpw_x2 + k_odd)) & 0xFFFF
```

This is the exact inverse of the right-shift tail-biting state recurrence `s_i = (s_{i-1} >> k_i) | (b_i << (16 - k_i))` with LSB-first branch packing.

### 4.2 Codebook Hash & Canonical Signed `int8` LUTs

For `rate_high`, the lane can span 72 bits. Extract each pair independently using
`pos = b0 + pair * bpw_x2`, `i = pos >> 5` and
`window = (tw_ring[i] | (tw_ring[i + 1] << 32)) >> (pos & 31)` in unsigned 64-bit arithmetic.
The states are `window & 0xffff` and `(window >> k_odd) & 0xffff`.

Each 16-bit state `s` maps to a signed `int8` code `q ∈ [-127, +127]` via:

```text
h = ((s * 0x6B859E4D) & 0xFFFFFFFF) >> shift
q = LUT[codebook_id][h]
```

There are exactly **3** frozen canonical signed `int8` codebooks and **24** valid `(codebook_id, bpw_x2)` pairs (`15` core `1.5–6.0 bpw` pairs plus additive `(0, 2)` at `1.0 bpw` and eight high-precision pairs):

| `codebook_id` | Name | Entries (`int8`) | `shift` | Valid `bpw_x2` | Byte Offset in `spec/luts.bin` | SHA-256 of Canonical Bytes |
|---:|---|---:|---:|---|---:|---|
| `0` | `gauss128_i8` | `128` | `25` | `2, 3, 4, 5, 6, 7` (`1.0–3.5 bpw`; `2` additive via `"rate_1p0"`) | `0..128` | `aa6c06926a77149c7b67b85133a65713c8d2236701877be30701b06b589a43e9` |
| `1` | `gauss512_i8` | `512` | `23` | `8..16` (`4.0–8.0 bpw`) | `128..640` | `78d6360ee930903895b2d4951be44af853634b3cb0123cd5ba91257684a27b79` |
| `2` | `gauss1024_i8` | `1024` | `22` | `8..16` (`4.0–8.0 bpw`) | `640..1664` | `2dc4ad45759e26f61077cff63e76155ccb91b79e3a8b284a8b5dc4e0c46a6fee` |

The literal normative byte tables are shipped in [`spec/luts.bin`](spec/luts.bin) (`1664` bytes, verified by [`spec/luts.sha256`](spec/luts.sha256)). Readers **MUST** reject unknown `codebook_id`, `bpw_x2 ∉ {2..16}`, or invalid `(codebook_id, bpw_x2)` pairs (including `(1, 2)` and `(2, 2)`).

### 4.3 Rotated Weight Plane, `signs`, and Orthonormal `FWHT-128`

1. **Rotated domain weight:**
   $$W_{\text{rot}}[r, k] = \big(q[r, k] \cdot 2^{-7}\big) \cdot \text{scales}[r]$$
   Because $q \cdot 2^{-7} \in [-127/128, +127/128]$ is an exact power-of-two scaled integer, $q \cdot 2^{-7}$ is bit-exact in IEEE-754 `FP32`, `FP16`, and `BF16`. Any quantizer codebook scale is already folded into `scales` on disk.
2. **Packed Rademacher signs (`signs`):**
   $$\text{signs}[k] = \begin{cases} -1 & \text{if } \big((\text{signs\_u32}[k \gg 5] \gg (k \,\&\, 31)) \,\&\, 1\big) = 1 \\ +1 & \text{otherwise} \end{cases}$$
3. **Orthonormal Sylvester Walsh-Hadamard Transform (`H128`):**
   $H_{128} = 2^{-7/2} H_2^{\otimes 7}$ where $H_2 = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$. $H_{128}$ is symmetric and orthogonal ($H_{128} = H_{128}^T$, $H_{128}^2 = I_{128}$), applied independently to each contiguous 128-element block along the `K` axis.
4. **Original Unrotated Weight Matrix (input-only transform, `rot_out = false`):**
   $$W[r, k] = \big(W_{\text{rot}}[r, :] \cdot \operatorname{blkdiag}(H_{128})\big)[k] \cdot \text{signs}[k]$$
   trimmed to `[:orig_N, :orig_K]`. Equivalently, for linear forward $y = W x$ (with $x \in \mathbb{R}^{\text{orig\_K}}$ zero-padded to $K$):
   $$x_{\text{rot}} = \operatorname{blkdiag}(H_{128})\big(\text{signs} \odot x_{\text{pad}}\big), \qquad y[r] = \text{scales}[r] \sum_{k=0}^{K-1} \big(q[r, k] \cdot 2^{-7}\big) \, x_{\text{rot}}[k]$$
   trimmed to `[:orig_N]`.

---

## 5. Packaging Modes & `utq_config.json`

A `utq.v1` directory **MUST** declare `"packaging_mode" ∈ {"complete", "overlay"}` and integer `"min_reader_version"` (`1`):

- **`"complete"` (Self-Contained):** **MUST** contain all UTQ `.safetensors` shards, non-empty unquantized passthrough `.safetensors` shard(s) (unless explicitly opted out for synthetic all-quantized models), `config.json`, tokenizer metadata (`tokenizer.json` or `tokenizer_config.json`), verbatim upstream `LICENSE*` or `MODEL_LICENSE` (plus `NOTICE*` if present), `model.safetensors.index.json` (`utq_quantized_shards_only: false`, indexing every model tensor), and `utq_config.json` with `base_revision`, content-bound `base_manifest_sha256`, and `shard_sha256`. Loadable with zero base-model cache access.
- **`"overlay"` (Quantized Shards Only):** Contains UTQ `.safetensors` shards, `utq_config.json`, and `model.safetensors.index.json` (`utq_quantized_shards_only: true`), and **MUST** declare non-empty `"base_revision"` and 64-hex `"base_manifest_sha256"`. Unquantized tensors are loaded from the pinned base checkpoint.

### 5.1 `base_revision` and `base_manifest_sha256` Specification

- **`base_revision`:** Non-empty string pinning the upstream base checkpoint revision (for example, a Git or Hub commit SHA, or `"sha256:<first-16-hex>"` derived from the base header manifest digest when no VCS revision is supplied).
- **`base_manifest_sha256`:** Lowercase 64-hex SHA-256 digest constructed deterministically as follows:
  1. **Base Header Manifest Digest (`H_hdr`):** Initialize SHA-256 and feed, in exact UTF-8 byte order:
     - If `config.json` exists in the base directory: `b"config.json\x00"` followed by the exact raw bytes of `config.json` (before any output-only edits).
     - If `model.safetensors.index.json` exists in the base directory: `b"index.json\x00"` followed by the exact raw bytes of `model.safetensors.index.json`, then for each unique shard filename `sname` in sorted order of `weight_map.values()` present on disk: `f"{sname}:{file_size}:{data_start}\n"` followed by the canonical sorted-key compact JSON (`separators=(",",":")`, `sort_keys=True`) of that shard's safetensors header.
     - Otherwise (single/unindexed `*.safetensors` in base directory): for each `*.safetensors` file in sorted filename order: `f"{name}:{file_size}:{data_start}\n"` followed by the canonical sorted-key compact JSON of its safetensors header.
  2. **Overlay Mode:** `base_manifest_sha256 = H_hdr` (an O(header) structural manifest digest paired with pinned `base_revision`).
  3. **Complete Mode (Content-Bound):** Every passthrough shard (`model-utq-passthrough.safetensors`, etc.) is streaming SHA-256 hashed over its complete file bytes into `shard_sha256[sname]`, and `base_manifest_sha256` is bound to those content digests:
     `SHA-256(f"{H_hdr}\n" + "".join(f"passthrough:{sname}:{shard_sha256[sname]}\n" for sname in sorted(passthrough_shards)))`
     (when finalizing without a base directory, `H_hdr` is computed over the checkpoint's `config.json`). Consequently, two base checkpoints with identical shapes/headers but different passthrough weight bytes **cannot** produce the same `"complete"` `base_manifest_sha256`, and post-pack byte tampering is caught by `shard_sha256` verification.

Minimal normative `utq_config.json` fields (`shard_sha256` is required in `"complete"` mode):

```json
{
  "schema_version": "utq.v1",
  "min_reader_version": 1,
  "packaging_mode": "complete",
  "required_features": ["lsb_ring", "packed_1bit_u32_signs"],
  "bit_order": "lsb_ring",
  "mul_const": "0x6B859E4D",
  "tile_shape": "32x8",
  "tail_bite": true,
  "hadamard_block": 128,
  "rot_out": false,
  "signs_dtype": "packed_1bit_u32",
  "scale_factor": 128.0,
  "base_revision": "sha256:...",
  "base_manifest_sha256": "...",
  "passthrough_shards": ["model-utq-passthrough.safetensors"],
  "shard_sha256": {
    "model-utq-L000.safetensors": "<64-hex>",
    "model-utq-embed_head.safetensors": "<64-hex>",
    "model-utq-passthrough.safetensors": "<64-hex>"
  },
  "tensors": {
    "model.embed_tokens": {
      "kind": "embedding", "shape": [248320, 5120], "orig_shape": [248320, 5120],
      "bpw_x2": 8, "codebook_id": 2, "tied_weights": false,
      "shard": "model-utq-embed_head.safetensors"
    },
    "model.layers.0.self_attn.q_proj": {
      "kind": "dense", "shape": [6144, 5120], "bpw_x2": 9, "codebook_id": 2,
      "shard": "model-utq-L000.safetensors"
    },
    "model.layers.0.self_attn.k_proj": {
      "kind": "dense", "shape": [1024, 5120], "bpw_x2": 9, "codebook_id": 2,
      "signs_alias": "model.layers.0.self_attn.q_proj.signs",
      "shard": "model-utq-L000.safetensors"
    }
  }
}
```

---

## 6. Conformance Levels

Conformant readers are verified against `conformance/vectors/v1/` via `python3 conformance/run.py`:

- **Level 1 (Exact Bit-Plane):**
  - `q` byte layout: full padded shape `[N_pad, K_pad]` (`dense`/`embedding`) or `[E, N_pad, K_pad]` (`moe`), C-contiguous row-major order, signed 8-bit two's-complement (`int8`).
  - `W_rot` byte layout: full padded shape `[N_pad, K_pad]` (or `[E, N_pad, K_pad]`), C-contiguous row-major order, little-endian IEEE-754 `float32`, with negative zero (`-0.0`, `0x80000000`) canonicalized to positive zero (`+0.0`, `0x00000000`) on all zero entries and padded rows (`r >= orig_N` where `scales[r] = +0.0`).
  - SHA-256 digests of both `q` and `W_rot` **MUST** match the golden digests bit-for-bit across the 16 frozen `(codebook_id, bpw_x2)` pairs and structural edge cases.
- **Level 2 (Numerical MatVec / Lookup):**
  - **FP32 / FP64 Reference Decoders** (`utq_v1.h`, `utq_decode_ref.py`, `utq.decode` FP32): decoded `y = W @ x` and embedding lookups **MUST** agree with the FP64 reference oracle within `rtol = 1e-4, atol = 1e-5` (FP32) or `rtol = 1e-11, atol = 1e-11` (FP64).
  - **BF16-Activation Hardware Kernels** (CUDA / Metal kernels that round `x_rot` to `BF16` or `FP16` prior to GEMV/MMA): outputs **MUST** agree with the FP64 reference oracle within `rtol = 2e-2, atol = 2e-2` (on FP32 inputs), or within `rtol = 1e-3, atol = 1e-3` when compared against the exact BF16-rounded-`x_rot` reference.
- **Level 3 (Fail-Closed Rejection):** Readers **MUST** reject every negative vector (`negative/`): unknown `codebook_id`, `bpw_x2 ∉ {2..16}`, invalid `(codebook_id, bpw_x2)` pair (including `(1, 2)` and `(2, 2)`), manifest-only and shard-level `min_reader_version > 1`, manifest-only and shard-level unknown `required_features`, truncated payload, broken or wrong-dtype `signs_alias`, out-of-range `orig_shape`, `codebook_map_json` vs. `codebook_id` conflict, `bpw_x2` vs. trellis width mismatch, shard path traversal, and invalid frozen ABI flags.

---

## 7. Provenance & Licensing

Copyright 2026 Scott Biggart. Licensed under the Apache License, Version 2.0 ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for third-party attribution (including TensorFold Apache-2.0 §4(b)/(d) notices and ExLlamaV3 MIT reference). Derivative model checkpoints **MUST** preserve upstream model `LICENSE*` / `NOTICE*` files verbatim.
