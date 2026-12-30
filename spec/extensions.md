# `utq.v1` Extensions: Per-Expert Mixed `bpw`, Additive `1.0 bpw`, & UTQ Index Schemas

The `utq.v1` core binary format (`schema_version = "utq.v1"`, `min_reader_version = 1`, [`../SPEC.md`](../SPEC.md)) remains **100% frozen**.
Every rectangular single-`bpw` or per-projection mixed-`bpw` checkpoint at `1.5–6.0 bpw` continues to use `min_reader_version = 1` without `"per_expert_bpw"` or `"rate_1p0"` and requires zero changes to `0.1.x` readers.

Additive format extensions stay under `schema_version = "utq.v1"` and `min_reader_version = 1` and gate fail-closed via `required_features`; `min_reader_version = 2` / `utq.v2` is reserved exclusively for breaking core changes (see [`VERSIONING.md`](VERSIONING.md)).

This document specifies three additive `utq.v1` capabilities:
1. **Per-expert mixed-`bpw` MoE storage** (`schema_version = "utq.v1"`, `min_reader_version = 1`, mandatory `required_features` entry `"per_expert_bpw"`).
2. **Additive `1.0 bpw` trellis rate** (`bpw_x2 = 2`, `codebook_id = 0` `gauss128_i8`, `nwords = 8` `U32`s/tile, optional `required_features` entry `"rate_1p0"`).
3. **Decentralized UTQ Index & mixing recipes** (`utq.stats.v1`, `utq.index.v1`, `utq.recipe.v1`) enabling zero-GPU, zero-decoding budget planning and partial HTTP-Range combining from compatible `utq.v1` source checkpoints.

---

## 1. Per-Expert Mixed-`bpw` Wire Contract (`required_features: ["per_expert_bpw"]`)

### 1.1 Feature & Version Gating (Fail-Closed)
- Any shard containing one or more `.trellis_flat` tensors **MUST** set:
  - `__metadata__.schema_version = "utq.v1"`, `__metadata__.min_reader_version = "1"`, and
  - `__metadata__.required_features_json` containing `"per_expert_bpw"`.
- Any checkpoint directory containing one or more `.trellis_flat` shards **MUST** set in `utq_config.json` (and `config.json` `quantization_config` in `complete` mode):
  - `"schema_version": "utq.v1"`, `"min_reader_version": 1`, and
  - `"required_features"` containing `"per_expert_bpw"`.
- Readers that do not implement `"per_expert_bpw"` fail closed on `required_features` in `utq_config.json` before downloading shard weights (`utq >= 0.1.0` implements `"per_expert_bpw"` across CUDA, Metal/MLX, and `utq.vllm`). Readers **MUST** still reject any manifest or shard with `min_reader_version > 1`.
- Single-`bpw` projections within the same shard **SHOULD** remain standard rectangular `.trellis` (`4D` `U32`).
- Shards containing any `.trellis_flat` projection **MUST** obey the following metadata precedence matrix (matching [`../SPEC.md`](../SPEC.md) §2.1):

  | Shard composition | Scalar `bpw_x2` / `codebook_id` | Projection maps (`bpw_x2_map_json` / `codebook_map_json`) | Expert tables (`.expert_bpw_x2` / `.expert_codebook_id`) |
  |---|---|---|---|
  | Uniform rectangular | Allowed (must agree with maps/shapes) | Optional, consistent | Absent |
  | Mixed rectangular | Omit conflicting scalars | Required for mixed prefixes | Absent |
  | Mixed rectangular + flat | Omit | Rectangular prefixes only | Flat prefixes only |
  | All flat | Omit | Omit | Required for every flat prefix |

### 1.2 Tensor Layout (Canonical Flat Storage)
For a mixed-`bpw` MoE projection `<pfx>` with padded logical shape `[E, N, K]` (`N = 32 * n_rt`, `K = 8 * n_cb`, `K % 128 == 0`):

| Tensor Name | Dtype | Shape | Semantics |
|---|---|---|---|
| `<pfx>.trellis_flat` | `U32` | `[total_words]` | Contiguous concatenation of experts `0..E-1` in canonical expert index order with zero inter-expert padding. Expert `e` occupies `n_rt * n_cb * 4 * bpw_x2[e]` `U32` words (`128 B` aligned). Max `< 2^32` words (`16 GiB`) per projection. |
| `<pfx>.scales` | `F32` | `[E, N]` | Identical `2^-7`-folded row scales to `utq.v1`. |
| `<pfx>.signs` (or `signs_alias_json`) | `U32` | `[K // 32]` or `[E, K // 32]` | Identical 1-bit packed FWHT input signs to `utq.v1`. |
| `<pfx>.expert_bpw_x2` | `U8` | `[E]` | Twice the bpw (2–16). Use `rate_1p0` for 2 and `rate_high` for 13–16. |
| `<pfx>.expert_codebook_id` | `U8` | `[E]` | Per-expert codebook ID (`0..2`); every `(bpw_x2[e], codebook_id[e])` **MUST** satisfy `valid_bpw_codebook`. |

### 1.3 Alignment & Ordering Rules
- Writers **MUST** serialize all `U8` tables (`.expert_bpw_x2`, `.expert_codebook_id`) **after** all multibyte tensors (`.trellis_flat`, `.scales`, `.signs`) so every `U32`/`F32` tensor starts at a 4-byte-aligned payload offset (and `data_start % 16384 == 0` preserves 16 KiB Metal mmap alignment).
- Offsets `expert_word_off[e]` are **derived** on load as the `uint64_t` prefix sum of `n_rt * n_cb * 4 * bpw_x2[e]`, never stored redundantly on disk.
- `<pfx>.trellis` and `<pfx>.trellis_flat` **MUST NOT** coexist for the same prefix; orphan `.expert_bpw_x2` / `.expert_codebook_id` tensors without `.trellis_flat` **MUST** be rejected.
- For fused `gate + up + SwiGLU` kernels, writers **SHOULD** assign identical `(expert_bpw_x2, expert_codebook_id)` tables to `gate_proj` and `up_proj`.
- Expert-parallel (EP) ranks slice contiguous expert index ranges `[e0, e1)` directly from `trellis_flat[off[e0] : off[e1]]`.

---

## 1.4 Additive `1.0 bpw` Trellis Rate (`bpw_x2 = 2`, Optional Feature `"rate_1p0"`)

- **Tile Geometry & Bitstream:** `bpw_x2 = 2` uses the exact same `TILE_32x8` LSB-first circular ring recurrence (`SPEC.md` §4.1) with `nwords = 4 * 2 = 8` `U32` words per 256-element tile (`k_even = 1`, `k_odd = 1`, 1 bit per weight / 2 bits per pair), `b0 = 16 + 8 * lane + 1`, and two-word window reads (`max(off + span) = 48 <= 64`, 0 OOB against `tw_ring[0..9]`).
- **Codebook Pairing:** `bpw_x2 = 2` **MUST** use `codebook_id = 0` (`gauss128_i8`, `shift = 25`, default Gaussian `cb_scale = 0.90`). Readers **MUST** reject `(bpw_x2 = 2, codebook_id = 1)` and `(bpw_x2 = 2, codebook_id = 2)`, as well as any `bpw_x2 < 2` or `bpw_x2 > 12`.
- **Feature Flag Emission:** Writers (`finalize_utq_dir`, `pack_per_expert_moe_shard`, and mixed-shard builders) emit `"rate_1p0"` in `required_features` / `required_features_json` **only** when at least one quantized tensor or per-expert slice actually uses `bpw_x2 = 2`. Checkpoints whose tensors and experts all use `bpw_x2 ∈ {3..12}` (`1.5–6.0 bpw`) **MUST NOT** emit `"rate_1p0"`, preserving 100% compatibility with `utq 0.1.x` readers. Older `utq 0.1.x` readers fail closed on `bpw_x2 = 2` checkpoints both via unrecognized `"rate_1p0"` (when emitted) and via core `bpw_x2 < 3` validation. Because `"rate_1p0"` is an optional feature flag for self-describing `nwords = 8` tensors, conformant `utq >= 0.2.0` readers recognize `"rate_1p0"` in `UTQ_KNOWN_FEATURES` and decode valid `(bpw_x2 = 2, codebook_id = 0)` tensors whether or not a standalone shard includes `required_features_json`.

---

## 2. Deterministic Provenance Fingerprints (`compat_fingerprint` vs. `layer_provenance_fingerprint`)

Matching `signs` bytes alone proves identical `(seed, layer, tag)` but does not prove two source checkpoints share the same model geometry and quantization ABI. `compat_fingerprint` is reserved strictly for the canonical **model-level** compatibility digest computed directly from shard headers (never trusting a self-declared metadata value); per-layer weight binding uses the distinct `layer_provenance_fingerprint` alongside symmetric per-layer provenance checks (`model_fingerprint`, `weight_content_fp`, `seed`, `layer_idx`):

```text
compat_fingerprint = sha256(canonical_json({
  "model_fingerprint", "base_weights_fingerprint",
  "utq_abi_version": 1, "seed", "scales_shapes",
  "mul_const": "0x6B859E4D", "bit_order": "lsb_ring", "tile_shape": "32x8",
  "hadamard_block": 128, "rot_out": false, "tail_bite": true,
  "signs_dtype": "packed_1bit_u32", "scale_factor": 128.0
}))
```

Combining source checkpoints **MUST** fail closed if `compat_fingerprint` differs, if per-layer provenance fields (`weight_content_fp`, `model_fingerprint`, `seed`, `layer_idx`) are mismatched or missing on any source checkpoint, or if any matched `(layer, proj)` `signs` bytes differ.

---

## 3. Versioned UTQ Index & Recipe Sidecars

All newly frozen UTQ JSON sidecars identify their schema via `"schema_version"` (design size targets noted below; `utq_config.json` stays compact and preserves full `utq.v1` compatibility):

- **`utq_stats.json` (`schema_version: "utq.stats.v1"`):** Optional per-source sidecar (design target `<500 KB`) holding `compat_fingerprint`, explicit `metric_source` (`scale_energy_proxy`, `weight_error`, `hessian_weighted_error`, or `encoder_measurement`), per-layer `num_experts`, `trellis_bytes_per_expert`, and compact `f16` distortion stats.
- **`utq_router_profile.json` (`schema_version: "utq.router_profile.v1"`):** Optional domain routing trace holding `profile_name`, `tokens_traced`, and per-layer `num_experts`, `routing_weight_sq_share_f16_b64`, and `expert_hits_u32_b64`.
- **`utq_index.json` (`schema_version: "utq.index.v1"`):** Versioned, permissionless UTQ Index (design target `<2 MB`) stored in any HF repo (recommended: `<Model>-UTQ-Index`) or locally. Pins every HF source checkpoint to an immutable 40-char Git `revision`, per-shard `size_bytes` and optional `sha256`, `index_sha256`, optional `stats_metric_source`, optional selectable `base_components` (`dense`, `per_layer_embed`, `drafter`), and optional `domain_profiles`. Remote `utq index verify --remote` checks revision, file presence, size, and available LFS SHA-256 separately (`revision_checked`, `size_checked`, `sha256_checked`).
- **`utq_recipe.json` (`schema_version: "utq.recipe.v1"`):** Deterministic, shareable output (design target `<200 KB`) of `utq plan --index/--source ...` pinning every source `(repo_id, revision, shards[*].sha256)`, `metric_source`, `target_gib`, `weights_budget_gib`, `kv_reserve_gib`, `fixed_overhead_gib`, `weights_gib`, `estimated_resident_gib`, `headroom_gib`, parameter-weighted `avg_quant_bpw`, `selected_components`, `layers` (`whole_layer`, `per_projection`, or `per_expert` with `num_experts`), and canonical `recipe_sha256`.

## High precision (`rate_high`)

The additive 6.5–8.0 bpw tiers keep version 1 and the same circular ring, LUTs and signs.
[The format specification](../SPEC.md) defines the per-shard and checkpoint feature checks and pair extraction.
