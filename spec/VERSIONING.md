# `utq.v1` Versioning & Compatibility Policy

## 1. Frozen Core (`min_reader_version = 1`)

The `utq.v1` binary representation defined in [`../SPEC.md`](../SPEC.md) is **frozen**. No future release under `min_reader_version = 1` will alter:

- `TILE_32x8` LSB-first circular ring bit layout (frozen core `bpw_x2 ∈ {3..12}`, plus additive `1.0 bpw` with `bpw_x2 = 2`, `codebook_id = 0`, `nwords = 8` documented in [`extensions.md`](extensions.md)),
- Integer hash constant (`0x6B859E4D`) and shift counts (`25, 23, 22`),
- Canonical signed `int8` LUT bytes for `codebook_id ∈ {0, 1, 2}` ([`luts.bin`](luts.bin)),
- `2^-7` folded `scales`, 1-bit packed `U32` `signs`, or orthonormal Sylvester `FWHT-128`,
- Tensor naming suffixes (`.trellis`, `.scales`, `.signs`) and `orig_shape` padding/trimming semantics.

## 2. Compatibility Gates

Readers **MUST** enforce two fail-closed checks before executing weights:

1. **`min_reader_version` (integer):**
   - Present in `utq_config.json` (and optionally shard `__metadata__` as decimal string `"1"`).
   - If `min_reader_version > reader_max_version`, the reader **MUST** fail with a clear upgrade diagnostic.
   - Optional `format_version` (equal to `1` in `utq.v1`) is retained as informational metadata, while `min_reader_version` is the sole normative gate.
2. **`required_features` (list of strings):**
   - Lists mandatory semantic features needed to interpret the checkpoint.
   - Known `utq.v1` features: `"lsb_ring"`, `"packed_1bit_u32_signs"`, `"embedding"`, `"tied_weights"`, plus the
     additive extensions `"per_expert_bpw"`, `"rate_1p0"` and `"rate_high"` (see [`extensions.md`](extensions.md)).
   - Older `utq 0.1.x` readers fail closed on `bpw_x2 = 2` checkpoints both via unrecognized `"rate_1p0"` (when emitted) and via core `bpw_x2 < 3` validation.
   - Any unrecognized string in `required_features` **MUST** cause the reader to fail closed.

## 3. Additive vs. Breaking Changes

| Change Type | Requires Bump? | Rule |
|---|---|---|
| New optional informational metadata in `utq_config.json` or `__metadata__` (e.g., calibration provenance, SNR metrics) | No | Readers **MUST** ignore unrecognized informational keys. |
| New quantizer algorithms (better LDLQ, Hessian shrinkage, mixed-`bpw` allocation) emitting identical `utq.v1` bits | No | Fully forward- and backward-compatible with every `utq.v1` reader. |
| New optional packaging metadata or new `utq` CLI subcommands | No | Package semver (`0.x` / `1.x`) evolves independently of format ABI. |
| Additive tensor/metadata extensions preserving the frozen `utq.v1` core (e.g., per-expert variable-`bpw` layouts) | No (`required_features` only) | Stay under `schema_version = "utq.v1"`, `min_reader_version = 1`, and gate fail-closed via a mandatory `required_features` string. |
| Breaking core changes: new codebook ID (`cb_id >= 3`), new `signs_dtype` (e.g. `"f16"`), output Hadamard (`rot_out = true`), or new tile geometry | **Yes** | Reserve `min_reader_version = 2` / `schema_version = "utq.v2"` strictly for breaking changes to the frozen core. |

## 4. Conformance Vectors & Package Semver

- Conformance fixtures are versioned per format ABI under `conformance/vectors/v1/`. As of `utq 0.2.0`, the suite includes `21` positive vectors (`pair_cb0_r02` covers additive `1.0 bpw`) and `18` negative vectors (`neg_bpw_x2_1` replaces `neg_bpw_x2_2`).
- The Python package (`pyproject.toml`, `utq.__version__`) follows Semantic Versioning (`0.2.0` during initial ecosystem bring-up) independently of the frozen on-disk format version (`utq.v1`).
