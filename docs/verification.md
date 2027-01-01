# Verification and hardware matrix

This page covers UTQ 0.3.0 / 0.3.1 / 0.3.2 (`utq.v1`): the 39-vector CPU conformance suite, compiler targets, encoder tags, and multi-family conversion checks. It also records the 0.2.0 native and Qwen4-35B-A3B 8/12/16 GB PV-Tuning results, and the 0.1.0 / 0.1.1 live serving matrix.

---

## 1. CPU conformance suite (39/39 vectors)

The conformance kit runs on CPU with no GPU or ML framework dependencies:

```bash
python3 conformance/run.py
```

- **21 positive vectors (L1 + L2)** cover the 16 original `(codebook_id, bpw_x2)` pairs (1.0–6.0 bpw in
  0.5-bit steps across `gauss128_i8`, `gauss512_i8`, and `gauss1024_i8`, including additive 1.0 bpw
  `bpw_x2=2`, `cb=0` with feature `rate_1p0`), `dense`, `moe`, and `embedding` kinds, `orig_shape` trimming,
  and `signs_alias` resolution. L1 verifies bit-exact SHA-256 digests of `q` (`int8`) and +0.0-canonicalized
  little-endian `float32` `W_rot`. L2 checks matvec and embedding lookup against the FP64 reference oracle.
- **Eight additional high-precision pairs** use generated vectors in a temporary directory. The
  `test_utq_rate_high` suite checks both codebooks at 6.5–8.0 bpw against the scalar reference and
  verifies feature declarations and expert payloads. The original fixtures remain byte-identical.
- **18 negative vectors (L3):** verify fail-closed rejection of invalid `(codebook_id, bpw_x2)` pairs (including invalid 1.0 bpw `cb1`/`cb2`), unsupported `min_reader_version > 1`, unknown `required_features`, truncated payloads, broken `signs_alias`, out-of-bounds `orig_shape`, metadata conflicts, and path traversal.
- **Cross-implementation parity:** identical results on x86_64 Linux and arm64 macOS against both the C++17 exact-FP64 header oracle (`include/utq_v1.h`, compiled with `-O2 -std=c++17 -Wall -Wextra -Werror`, verified within strict FP64 L2 tolerance ≤ 1e-11 across all 16 dense vectors) and the Python 3.9+ stdlib reference decoder (`reference/utq_decode_ref.py`), with pinned LUT SHA-256 parity enforced by `utq codebooks` and `bash scripts/lint.sh --ci`.

---

## 2. Compiler targets and static checks

All native code compiles under `-Wall -Wextra -Werror` in `bash scripts/lint.sh --ci` and `bash scripts/build_wheels.sh`:

| Target | Toolchain and flags | Verified artifacts and guarantees |
|---|---|---|
| **CUDA runtime** (`kernels/cuda/`) | `nvcc -O3 -std=c++17 -Xptxas -v` | `libutq_cuda_runtime.so` targets SM 80, 86, 89, 90, 100, 120 and 121 on x86_64 with `compute_80` and `compute_120` PTX. On aarch64 it targets SM 90 and 121 with `compute_80`, `compute_89` and `compute_90` PTX. Builds reject missing cubins, warnings, stack frames and register spills. |
| **CUDA selector and auxiliary operations** (`kernels/vllm/`) | `nvcc -O3 -std=c++17 -Xptxas -v` | Both Linux wheels bundle `libutq_selector2.so` with the runtime cubins and baseline PTX. Only the aarch64 runtime adds `compute_89` and `compute_90` PTX. |
| **CUDA encoder** (`quantizer/utq_trellis_enc.cu`) | `nvcc -O3 -std=c++17 -Xcompiler -Wall,-Wextra,-Werror,-fPIC --shared` | Both Linux wheels bundle `libutq_trellis_enc.so` with the selector targets by default. The optional `--encoder-sm80-ptx` build uses an SM 80 cubin and `compute_80` PTX. Source installs compile on demand. |
| **Apple Silicon Metal 3.2** (`kernels/metal/utq_kernels.metal`) | `xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror` | 0 warnings; MTLB header `osver <= 15.0` verified (compatible with M1–M4 on macOS 15+). |
| **Apple Silicon Metal 4.0** (`kernels/metal/utq_kernels.metal`) | `xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 -O3 -Wall -Wextra -Werror` | 0 warnings; MTLB header `osver <= 26.0` verified (NAX matmul on M5 / macOS 26+). |
| **Apple Silicon ObjC++ runtime** (`kernels/metal/utq_metal_runtime.mm`) | `clang++ -ObjC++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc -mmacosx-version-min=15.0` | 0 warnings; 16 KiB zero-copy `mmap` (`newBufferWithBytesNoCopy`) with buffered fallback for unaligned shards, plus fused `gate_up` `per_expert_bpw` bucketing. |
| **Python core & plugins** (`python/utq/`) | `python3 -m py_compile`, `unittest`, `ruff check --config pyproject.toml`, `shellcheck` | Zero mandatory dependencies in `pyproject.toml`; every Python file under `python/utq/` ≤ 600 LOC; lazy imports enforced for all optional ML extras. |

The Build Wheels workflow passes `--encoder-sm80-ptx` only on x86_64 when either the `UTQ_ENCODER_SM80_PTX`
repository variable or the `encoder_sm80_ptx` input to `workflow_dispatch` is `true`. The runtime and selector
retain the targets listed above.

---

## 3. Qwen4-35B-A3B live hardware serving matrix (UTQ 0.1.0 / 0.1.1)

Legend:

- `✓*` = live-verified on the **0.1.0 or 0.1.1 release wheel** with deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64` checkpoints (clean CUDA Graph capture, 0 NaN log events, Δswap = 0.00 MB on Mac; provenance in Section 4 below).
- `✓` = verified earlier pre-NF4 Official F8_E4M3 FP8 PLE run (`673f8e73` source on RTX PRO 6000, pre-release Linux wheel `ce7930db` on RTX 5090/4090/5080, pre-release macOS wheel `9aa83483` / `14af8a60` / `1f3d1441` on Macs).
- `†` = earlier pre-release multi-arch serving checks.

**Coverage notes:** All six public Qwen4-35B-A3B slots (2.0bpw-12G through 5.0bpw-23G) and K=2 `per_expert_bpw` CUDA kernels are live hardware-verified across five NVIDIA architectures (sm_80 A100, sm_86 RTX 3090, sm_89 RTX 4090, sm_90 H100, sm_120 RTX 5080/5090/PRO 6000) plus Apple Silicon (M4 Pro, M5 Max, M5 Ultra); sm_100 remains compile-verified only in the shipped fatbin. See [benchmarks/qwen4-35b-a3b.md](benchmarks/qwen4-35b-a3b.md#serving-throughput-and-live-multimodal-verification-utq-010) for full 0.1.0 quality, KV cache, MTP/DFlash2, and live VLM image-prompt receipts.

| Hardware | Backend | 2.0-12G | 2.5 *(Src)* | 3.0-16G | 3.5 *(Src)* | 3.6-18G | 4.0 *(Src)* | 4.0-19G | 4.5 *(Src)* | 4.7-22G | 5.0-23G | Live VLM smoke |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120) | `utq.vllm` | ✓ | ✓ | — | ✓ | ✓ | ✓ | **✓*** *(0.1.1)* | ✓ | **✓*** *(32G cap)* | ✓ | **PASS** |
| RTX 5090 (32 GB, sm_120) | `utq.vllm` | † | — | — | — | — | ✓ | **✓*** | † | **✓*** | — | **2/2 PASS** |
| RTX 4090 (24 GB, sm_89) | `utq.vllm` | † | — | — | ✓ | **✓*** | — | — | — | — | — | **PASS** |
| RTX 5080 (16 GB, sm_120) | `utq.vllm` (LM-only) | **✓*** | OOM *(diag K=2 2.5)* | — | — | — | — | — | — | — | — | — |
| H100 PCIe (80 GB, sm_90) | `utq.vllm` | † | — | — | — | — | — | **✓*** *(0.1.1)* | † | — | — | **PASS** |
| A100 SXM4 (40 GB, sm_80) | `utq.vllm` | † | — | — | — | — | — | **✓*** *(0.1.1)* | † | — | — | **PASS** |
| RTX 3090 (24 GB, sm_86) | `utq.vllm` | † | — | **✓*** *(0.1.1)* | — | **✓*** *(0.1.1)* | — | — | — | — | — | **2/2 PASS** |
| M5 Ultra (512 GB, Metal 4 / NAX) | `utq omlx serve` / `utq.mlx` | — | — | — | — | — | ✓ | **✓*** | — | — | — | — |
| M5 Max (128 GB, Metal 4 / NAX) | `utq omlx serve` / `utq.mlx` | ✓ | ✓ | ✓ | ✓ | — | ✓ | **✓*** | **✓*** | ✓ | ✓ | **9/9 PASS** *(pre-NF4)* |
| M4 Pro (48 GB, Metal 3.2) | `utq omlx serve` / `utq.mlx` | † | † | † | † | **✓*** | ✓ | **✓*** | — | — | — | — |

---

## 4. Release wheel provenance and live verification

`scripts/build_wheels.sh` builds two Linux wheels, one macOS wheel and a source distribution.
The source archive uses root ownership, normalized permissions and a uniform timestamp. Release checks
verify ELF architecture, the CUDA tag group, wheel metadata and `RECORD` hashes. Published digests appear
in `SHA256SUMS.txt` on the GitHub release.

### UTQ 0.3.0 encoder tags and multi-family verification

- **CPU conformance:** 39/39 vectors pass on the stdlib, numpy, and torch backends (`luts.bin=OK`, 21/21 positive L1+L2 including additive 1.0 bpw `bpw_x2=2`, `cb=0`, and 18/18 negative L3 fail-closed rejections including invalid 1.0 bpw `cb1`/`cb2` pairs).
- **Native sources** update CUDA BF16 decode preparation, grouped MoE decode, BF16 prefill empty-tile skipping, the default cuBLAS long-prefill threshold, Metal 4 NAX `MultiRate` prefill with parallel `BM=64` tile construction, and MLX grouped decode. The encoder sources, `include/utq_v1.h` and frozen wire vectors remain unchanged. Historical serving results below refer to their listed builds.

| Build | CUDA tag | Metal tag |
|---|---|---|
| Current source tree, compatible with 0.3.0 builds by backend | `b54f96f3f3b6` | `metal_049401700e1c` |
| Prior compatible source tree (0.3.2 pre-bump) | `0753d504fa62` | `metal_a70e41eb30a1` |
| Prior compatible source tree (0.3.1) | `8f44b5c7dd38` | `metal_66813f69d43f` |
| Published 0.3.0 release wheels | `93b2ca11d8d0`, `b37ec0302f67` | `metal_ee00ca491ad5` |
| Prior compatible source tree (0.3.0) | `512dc5aeecf7` | `metal_8af6e58e81e5` |
| Earlier compatible source tree | `d412b4dafd5c` | `metal_ac3c37db3f10` |
| Earlier 0.3.0 Linux wheel builds | `c05597651ee3`, `757f9a13464d` | — |
| 0.3.0 integrated source tree | `185d710a87e2` | `metal_5f0a3ee9b97a` |
| 0.3.0 source tree | `7ee658cfb9d0` | `metal_e7fff7fd1eb8` |
| Earlier 0.3.0 sources in the same backend groups | `06690f57d415`, `3b6aa7e69e72`, `ed55de902003` | `metal_9c4152df5267`, `metal_70f617b78418`, `metal_8aac8fe2d36d` |
| Earlier validation checkpoints | `0a854a541a89` | `metal_22ff14744ddd` |
| Earlier local macOS validation wheel | — | `metal_269be8cf8cd6` |
| 0.2.0 source tree (and equivalent earlier tags in `equivalent_encoder_tags.json`) | `5c606fa222bd` | `metal_d471c8442241` |
| 0.1.1 release (`UTQ_SCALE_REFIT=1`; local macOS wheel `metal_7f6ecabe7b0f`) | `180aba4c4653` | `metal_bbc4873f7c48` |
| 0.1.0 release (prebuilt macOS wheels `metal_a4b3fdc5e2e1`, `metal_ca398fdde7a3`) | `ee1f8ecd311a` | `metal_552a6ed66e88` |

Earlier 0.2.0-era equivalent tags (`e638ad2e2aa5` / `metal_d53208c42628`, `e006d5b231b6` / `metal_e4d86893c880`, `c71ae8e72619` / `metal_ff2741e34ce0`, `692bc2f7981b` / `metal_86db15daf1e8`, `545b740d5cdf` / `metal_6e11d629bb00`, `c82de46bd64d` / `metal_54866f221b0c`, `a0aa7f9dfa69` / `metal_6b79057c1f5a`, `520f0f836785` / `metal_ed8e13288bd9`, `237a5d4de1e0` / `metal_ce31ca634f6a`) remain in the legacy group in `python/utq/pack/equivalent_encoder_tags.json`; Qwen4 0.1.0 scale-refit checkpoints recorded `9a943af0416e` and historical pre-refit checkpoints recorded `c9ec9cbe07c6`.

The checkout records source tags in `python/utq/pack/equivalent_encoder_tags.json`.
Each release wheel and the source distribution add the two Linux binary tags to the CUDA group.
The macOS wheel also adds its Metal tag to the Metal group. Binary tags depend on the encoder library
bytes and, for Metal, the encoder metallib. A local build can produce a different tag.

Local resume requires an exact encoder tag match. The shard pool tries the exact tag first, then checks
other tags in the same single-backend group. The checksum and remaining provenance must match.
`utq finalize` and `utq mix` accept different tags in the same registered group. Use a release
artifact to resolve wheel tags. CUDA and Metal remain separate in 0.3.0.

The table below lists internal architecture and runtime validation checkpoints encoded at `0a854a541a89` (not `0.3.0` model drops). CUDA serving checks ran on a single NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120) with full CUDA Graphs, C=1 single-prompt greedy decode, and `max_model_len=2048`. Apple Silicon checks ran on an M5 Ultra (512 GB) with `mlx-lm` 0.32.2 and 0 MB added swap.

| Model | Architecture | Target | Size (GiB) | KL | Top-1 | vLLM decode (tok/s) | Also verified |
|---|---|---|---:|---:|---:|---:|---|
| Qwen3-8B | Split dense | 4.0 bpw | 5.57 | 0.0305 | 93.20% | 164.2 (vLLM 0.15.1) | MLX, `utq.hf` |
| Phi-4 | Fused dense | 4.0 bpw | 8.28 | 0.0363 | 91.70% | 82.3 (vLLM 0.15.1) | MLX, `utq.hf` |
| Qwen3-Coder-30B-A3B | Three-matrix MoE | 4.0 bpw | 15.20 | 0.0245 | 93.77% | 214.3 (vLLM 0.15.1) | MLX, `utq.hf` |
| Muse-Glimmer-1.5-30B | Dense | 5.0 bpw | 23.28 | 0.006647 | 96.872% | 51.34 (vLLM 0.35.0 nightly) | MLX |
| Muse-Glimmer-1.5-30B | Dense | 4.75 bpw | 22.55 | 0.010188 | 96.200% | n/a | n/a |

KL is WikiText-2 IEEE-754 FP64 unclamped. Live `vllm/vllm-openai:nightly-x86_64` (`v0.35.0rc1.dev1031+g5443de9e9`,
full CUDA Graphs, `max_model_len=4096`, `temperature=0`, 64-token greedy completions, 0 NaNs) was also
checked on the `7d7684ce` Linux CUDA wheel (`c05597651ee3` / source `185d710a87e2`) on NVIDIA RTX PRO 6000
Blackwell Max-Q: `Qwen4-35B-A3B` 4.0 bpw `TP=1` (`--language-model-only`, 241.96 / 266.99 tok/s, 7s graph
capture, 618,496 KV tokens), `Qwen3-8B` 4.0 bpw split dense `TP=2` (229.14 / 242.15 tok/s, 15s graph capture,
1,014,784 KV tokens), and `Qwen3-Coder-30B-A3B` 4.0 bpw three-matrix MoE `TP=2` (162.58 / 248.62 tok/s, 16s
graph capture, 1,386,496 KV tokens). Unit and kernel tests cover aligned MoE slices; live `TP >= 2` serving
of large MLA/hybrid MoE models (such as GLM-5.3-Flash) remains pending dedicated checkpoints.

The current vLLM plugin loads packed projections per rank without requantization.
Column-parallel outputs require multiples of 32 rows per projection. Row-parallel inputs require
multiples of 128 columns per rank. The split axis must be unpadded. Vocabulary embeddings and
`lm_head` allow final padding and require 32-row boundaries with no added tokens.
Sharded shared experts on a separate scratch lane require `utq_cuda_load_dense_proj_slice_lane`.
Group-64 INT8 projections remain unsharded.

---

### UTQ 0.2.0 native and quality verification

Canonical 0.2.0 wheel SHA-256 digests are in the GitHub Release `SHA256SUMS.txt`.

- **NVIDIA CUDA compile & runtime verification (sm_80, sm_86, sm_89, sm_90, sm_100, sm_120a, `-Wall -Wextra -Werror`):**
  - Full 6-SM runtime (`utq_cuda_verify.cu` + `utq_cuda_runtime.cu`, `dequant_canonical=16`), trellis encoder (`utq_trellis_enc.cu`), and `test_per_expert_cuda` passed 0 warnings, 0 bytes stack frame, and 0 bytes register spill stores/loads across sm_80, sm_86, sm_89, sm_90, sm_100, and sm_120a.
  - `utq_cuda_verify --skip-bench` (sm_120a, RTX PRO 6000 Blackwell Max-Q, 188 SMs): all 24 `(cb, bpw)` pairs
    and all 24 pinned Metal==CUDA golden digests across 1.0–8.0 bpw PASS under `compute-sanitizer --tool memcheck`
    (`0 errors`), including `gauss128_i8` 1.0 bpw golden `0x2bc750e308c66693`. Live `utq_cuda_load_moe_shard` +
    `utq_cuda_moe_forward_f32` smoke on a synthetic `rate_1p0` shard PASS (0-ULP repeat exact). Large-K forced
    Split-K `{1,2,3,5,7} × M={1..33}` (`B2==B1` 0-ULP) and native UTQ embedding lookup (`i32_eq=1`, `cg_eq=1`,
    `oob_qnan_bad=0`) PASS across 1.0–8.0 bpw.
  - `test_per_expert_cuda --self-test`: ALL PASS, including 3-rate and 4-rate (1.0/1.5/2.0/2.5 bpw) single-launch
    Graph node checks (`dec=3`, `pre=8`), FP8 0-ULP parity, CUDA Graph replay (`CG_eq_Eager` 256/256), and negative
    fail-closed rejection of invalid 1.0 bpw `cb1` (`rc=-5`). The multirate FP8 relative-error tolerance in
    `utq_cuda_verify.cu` is set to 0.10 (up from 0.06) to accommodate mixed 1.0–2.5 bpw E4M3 quantization noise on
    small-norm outputs, while FP8 0-ULP repeat parity and all 24 golden digests remain bit-exact.
  - `test_utq_cuda_enc.py`: 10/10 OK (including `bpw_x2=2` ring unpack & deterministic helpers, all 24 valid
    `(cb, bpw)` pairs + large-grid dynamic queue).
  - `test_utq_cuda_dequant.py`: 3/3 OK (canonical `utq_cuda_dequant_trellis_to_bf16` verified live across all 24
    pairs and unaligned `(37, 131)` `orig_shape`).
  - `test_utq_vllm_cuda.py`: 7/7 OK (live roofline decode/prefill/embed/MoE parity and CUDA Graph replay across
    all 24 `(cb, bpw)` pairs).
- **Apple Silicon Metal 4 verification (M5 Ultra, `utq_kernels.metal -std=metal4.0 -mmacosx-version-min=26.0 -O3 -Wall -Wextra -Werror`, `utq_metal_verify --metallib utq_metal4.metallib`):**
  - All 24 `(cb, bpw)` pairs pass the pinned BF16 checks for direct and split-K decode with
    `lm0ulp=1/1/1` and `det=1`. The `gauss128_i8` 1.0 bpw golden `0x2bc750e308c66693` matches CUDA sm_120a.
    The synthetic `rate_1p0` shard check with `utq_metal_load_moe_shard` and `utq_metal_moe_forward_f32`
    shows 0-ULP repeat parity (39.0 us).
  - Metal 4 NAX `t64-vs-t32` parity (`cb0` 2.5 bpw, `cb2` 4.0 bpw, `M=373, N=288`): `max_abs=0.00e+00`, `bit_diff=0`, `non_fin=0`.
  - SwiGLU / Clamped SwiGLU / GPT-OSS / SiTU-GLU (`bf16_diff>1ulp=0`) and mixed-projection MoE (2.5 bpw `cb0` + 3.0 bpw `cb0` + 4.0 bpw `cb2`: `dec=3.07e-03`, `pre_I8=1.15e-02`) PASS.
- **Qwen4-35B-A3B 8/12/16 GB 3-way gate (`fast_core` / blind `X_ood` / WikiText-2, `deployed_nf4_ple`):**
  - 8 GB (7.825 GiB decoder, 1.5/2.0 bpw + Stage-2 PV-Tuning, 1,024 docs / 128 steps): `fast_core` macro 0.267258 (76.55%, micro 0.272240, −12.49%, 10/10 domains improved), `X_ood` 0.342905 (−10.65%), WikiText-2 0.322321 (−14.04%) — PROMOTE (`zero_overlap_verified = true`).
  - 12 GB (11.833 GiB decoder, 2.5/3.0 bpw + Stage-2 PV-Tuning, 1,024 docs / 128 steps, best step 96): `fast_core` macro 0.097074 (90.75%, micro 0.098529, −4.79%, 10/10 domains improved), `X_ood` 0.124348 (−3.90%), WikiText-2 0.124517 (−4.56%) — PROMOTE (`zero_overlap_verified = true`).
  - 16 GB (15.853 GiB decoder, 3.0–5.0 bpw joint mix, pre-PV retained): `fast_core` macro 0.051792 (94.95%, micro 0.050485), `X_ood` 0.059339, WikiText-2 0.059701 (Stage-2 candidate improved `X_ood` −1.52% and WikiText-2 −0.90%, rejected by the strict 3-way gate on `fast_core` micro +0.000115).
  - M5 Ultra dense linear speed (N=5120, K=5120, 2-pass deterministic SK=8 + NAX-I8):

| Format | Weight size | `v1` decode | Lane-major decode (LM) | Gain vs `v1` | NAX-32 | NAX-64 |
|---|---:|---:|---:|---:|---:|---:|
| `gauss128_i8` 1.5 bpw | 4.7 MB | 53.1 us (93 GB/s) | 32.2 us (153 GB/s) | +65.0% | 69.1 TF/s | 93.2 TF/s |
| `gauss128_i8` 2.5 bpw | 7.8 MB | 38.0 us (216 GB/s) | 23.2 us (353 GB/s) | +63.7% | 69.9 TF/s | 94.3 TF/s |
| `gauss128_i8` 3.0 bpw | 9.4 MB | 38.7 us (254 GB/s) | 23.6 us (416 GB/s) | +63.8% | 70.4 TF/s | 94.7 TF/s |
| `gauss512_i8` 4.0 bpw | 12.5 MB | 39.6 us (331 GB/s) | 25.3 us (518 GB/s) | +56.5% | 70.3 TF/s | 94.8 TF/s |
| `gauss1024_i8` 4.5 bpw | 14.1 MB | 54.6 us (270 GB/s) | 29.9 us (493 GB/s) | +82.8% | 68.1 TF/s | 92.0 TF/s |
| `gauss1024_i8` 6.0 bpw | 18.8 MB | 54.9 us (358 GB/s) | 30.6 us (642 GB/s) | +79.3% | 68.7 TF/s | 91.4 TF/s |

---

### UTQ 0.1.1 pre-publish hardware-tested artifacts (`4dfb34ba`)

| Artifact | Canonical digest | Pre-publish hardware-tested digest | Bundled native payloads & compiler gates |
|---|---|---|---|
| `utq-0.1.1-py3-none-manylinux_2_28_x86_64.whl` | GitHub Release `SHA256SUMS.txt` | Local bench (32,915,072 B): `ec423cd9ad2b89c45ce6809ab22d5c1a580e9a8908639160441f894e31f37bd3` | `libutq_cuda_runtime.so` (39,917,128 B, GLIBC ≤ 2.17, sm_80/86/89/90/100/120, chunked BF16 MoE dequant + dynamic `dlopen` `cublasGemmGroupedBatchedEx` with zero hard `libcublas` `DT_NEEDED`) + `libutq_selector2.so` (5 symbols). **0 warnings, 0 B stack frame, 0 B register spills** across all 6 architectures (`auditwheel` verified `manylinux_2_17_x86_64 <= manylinux_2_28_x86_64`). |
| `utq-0.1.1-py3-none-macosx_15_0_arm64.whl` | GitHub Release `SHA256SUMS.txt` | Local bench (2,854,597 B, `metal_7f6ecabe7b0f`): `affec29068ba4957ac295d99b409abb1eae9acd19f238f9d303646a5c8c47091` | `libutq_metal_runtime.dylib`, `libutq_metal_enc.dylib`, `utq_metal32.metallib` (`osver 15.0`), `utq_metal4.metallib` (`osver 26.0`), `utq_trellis_enc_m32.metallib` (`osver 15.0`), `dual_rate.metal`, `dual_prefill.metal`, `aux_quant.metal` — **0 warnings** under `-Wall -Wextra -Werror`. |
| `utq-0.1.1.tar.gz` | GitHub Release `SHA256SUMS.txt` | Local sdist (1,629,990 B, 465 archive members / 420 regular files): `755b58cb49be805d0ae5eeb66e89fcc9735c29e7ab59a334dfa96ebbd7c5dd0e` | Pure-Python source distribution (`root:root` normalized, zero-dependency core CLI/verifier). |

Final `0.1.1` release artifacts (`GitHub Release SHA256SUMS.txt`) are rebuilt cleanly by GitHub Actions (`scripts/build_wheels.sh`) with unchanged CUDA compute kernels, Metal sources, and encoder source tags (`180aba4c4653` / `metal_bbc4873f7c48`) relative to `4dfb34ba`, plus the subsequent `utq.index` local-checkpoint delta-mixing / keep-alive concurrent Range updates and the async-entry-point `UTQ_CUDA_MOE_PREFILL_CUBLAS=1` guard fix on `utq_cuda_moe_forward_dev_bf16`.

- **UTQ 0.1.1 multi-arch NVIDIA live wheel verification (`vllm/vllm-openai:nightly-x86_64`, default `UTQ_CUDA_MOE_PREFILL_CUBLAS=auto`, `UTQ_VLLM_INT8_HC=1`, `UTQ_VLLM_INT8_GDN=0`; short/long cold prefill prompts = 2,916 / 11,556 tokens):**
  - **H100 PCIe (80 GB, sm_90, Full VLM, gpu_util=0.90, 16K):** Qwen4-35B-A3B-UTQ-4.0bpw-19G reaches **163.05 tok/s** undrafted C=1, **217.50 tok/s** MTP-1 (85.3% accept 354/415), **410.0 C=4 / 429.5 C=8**, **11,769 (2,916 tok) / 17,392 (11,556 tok) PF** (**+20.0%** vs 14,496 tok/s fused TC baseline on the same pod), **1,756,988 KV (48.40 GiB)**, **15.24 GiB host RSS**, VLM smoke **PASS** (0.572s), 3.0s CUDA Graph capture, 0 NaN log events.
  - **A100 SXM4 (40 GB, sm_80, Full VLM, gpu_util=0.90, 16K):** Qwen4-35B-A3B-UTQ-4.0bpw-19G reaches **133.10 tok/s** undrafted C=1, **186.80 tok/s** MTP-1 (91.5% accept 366/400), **339.6 C=4 / 447.6 C=8**, **8,361 (2,916 tok) / 9,082 (11,556 tok) PF** (9,111 tok/s with the fused kernel), **493,080 KV (13.77 GiB)**, **15.18 GiB host RSS**, VLM smoke **PASS** (0.521s), 2.0s CUDA Graph capture, 0 NaN log events.
  - **RTX 3090 (24 GB, sm_86, Full VLM, gpu_util=0.94, 16K):**
    - Qwen4-35B-A3B-UTQ-3.6bpw-18G (K=2): **131.43 tok/s** undrafted C=1, **328.1 C=4 / 450.7 C=8**, **5,016 (2,916 tok) / 5,259 (11,556 tok) PF**, **44,470 KV (1.94 GiB)**, **15.06 GiB host RSS**, VLM smoke **PASS** (0.687s), 3.0s CUDA Graph capture, 0 NaN log events.
    - Qwen4-35B-A3B-UTQ-3.0bpw-16G (K=1): **141.95 tok/s** undrafted C=1, **349.5 C=4 / 437.1 C=8**, **5,144 (2,916 tok) / 5,358 (11,556 tok) PF**, **129,511 KV (4.26 GiB)**, **14.71 GiB host RSS**, VLM smoke **PASS** (0.524s), 3.0s CUDA Graph capture, 0 NaN log events.
  - **RTX PRO 6000 (96 GB, sm_120, Full VLM, gpu_util=0.88, 16K):** Qwen4-35B-A3B-UTQ-4.0bpw-19G reaches **227.06 tok/s** undrafted C=1 (229.46 pk; 229.57 fused baseline), **311.48 tok/s** MTP-1 (82.7% accept 348/421), **613.6 C=4 / 619.9 C=8**, **14,071 (2,916 tok) / 16,468 (11,556 tok) PF** (**+11.6%** vs 14,750 tok/s fused TC baseline on the same host), **2,215,740 KV (61.01 GiB)**, **15.53 GiB host RSS**, VLM smoke **PASS** (0.381s), 2.0s CUDA Graph capture, 0 NaN log events. Live `utq serve` + `utq bench --prompt-tokens 256,4096 --json` verified on the same wheel (4,367-tok prompt at **18,092.8 tok/s**, 241.4 ms TTFT, 244.5–248.3 tok/s streaming decode).

### UTQ 0.1.0 published artifact provenance

| Artifact | Canonical digest | Pre-publish hardware-tested digests | Bundled native payloads & compiler gates |
|---|---|---|---|
| `utq-0.1.0-py3-none-manylinux_2_28_x86_64.whl` | GitHub Release `SHA256SUMS.txt` | Local bench (32,624,299 B): `7d59c9de7df2cbaaa12182572e5d672b28abb6b3e6ad05471160a63b10b23183` · CI smoke (32,624,283 B): `19c7d26f48cf31bc48a18f97559aa984d10347a1afb4812e9b34b5eaab9fa296` | `libutq_cuda_runtime.so` (39,552,584 B, GLIBC ≤ 2.17, 6 × 330 = 1,980 kernels across sm_80/86/89/90/100/120, single-grid K=2 MoE decode) + `libutq_selector2.so` (`selector2.cu` + `aux_quant_ops.cu`: `utq_qsa_select512`, `utq_aux_linear`, `utq_aux_nf4`, `utq_hc_down_silu_int8`, `utq_hc_up_gate_mix_int8`). **0 warnings, 0 B stack frame, 0 B register spills** across all 6 architectures (`auditwheel` verified `manylinux_2_17_x86_64 <= manylinux_2_28_x86_64`). |
| `utq-0.1.0-py3-none-macosx_15_0_arm64.whl` | GitHub Release `SHA256SUMS.txt` | Local bench (2,825,712 B, `metal_ca398fdde7a3`): `fc8576d984256891b27374f731a809869633e0dec84941d948163d1f97a5decb` · CI smoke (2,824,286 B, `metal_a4b3fdc5e2e1`): `a8adb21d016a49316c824a0586214f3df40c4375b8b9108bbf5c4ad3b2d3c076` | `libutq_metal_runtime.dylib`, `libutq_metal_enc.dylib`, `utq_metal32.metallib` (`osver 15.0`), `utq_metal4.metallib` (`osver 26.0`), `utq_trellis_enc_m32.metallib` (`osver 15.0`), `dual_rate.metal`, `dual_prefill.metal`, `aux_quant.metal` — **0 warnings** under `-Wall -Wextra -Werror` on Metal 3.2 and Metal 4.0. |
| `utq-0.1.0.tar.gz` | GitHub Release `SHA256SUMS.txt` | Reproducible local & CI sdist (1,593,150 B): `dbbd9315ef52a0d2fb914cfae394f712334d7471a1eae6fb8f992a86bc05d7a1` | Pure-Python source distribution (`root:root` normalized, zero-dependency core CLI/verifier). |

**Measurement definitions:** pk = peak tok/s, PF = cold prefill tok/s, and KV = aggregate allocated KV-cache tokens across concurrent requests (configured `--max-model-len` is 16K on 24–96 GB GPUs and 12K on 16 GB GPUs). CUDA vLLM C=1 throughput is a 3-trial single-prompt median that includes TTFT; Apple Silicon `utq omlx serve` C=1 throughput is a 7-prompt pooled decode rate excluding TTFT. Mac RSS is a process RSS snapshot (Metal GPU buffer allocations live outside process RSS). On 24 GB GPUs, 4.0bpw-19G LM-only is a capacity estimate until directly measured on physical 24 GB hardware (3.6bpw-18G and 3.0bpw-16G Full VLM are measured on physical RTX 4090 and RTX 3090). Cloud RTX 5090 host/driver configurations vary (an earlier cloud RTX 5090 host measured 190.14 tok/s vs 248.02 tok/s on the selected host below).

- **NVIDIA live wheel verification (no env flags → default `UTQ_VLLM_INT8_HC=1` fused INT8 CUDA decode kernels + `UTQ_VLLM_INT8_GDN=0` load-time BF16 promotion, deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`; short/long cold prefill prompts = 2,916 / 11,556 tokens):**
  - **RTX 5090 (32 GB, sm_120) (`vllm/vllm-openai:nightly-x86_64`, Full VLM, gpu_util=0.93, 16K):**
    - Qwen4-35B-A3B-UTQ-4.0bpw-19G: **248.02 tok/s** undrafted C=1 (248.56 pk), **342.59 tok/s** MTP-1 (84.0% accept 351/418), **663.3 C=4 / 911.5 C=8**, **10,579 (2,916 tok) / 14,399 (11,556 tok) PF**, **259,803 KV (7.42 GiB)** OFF / **137,625 KV (5.78 GiB)** MTP-1, **15.52 GiB host RSS**, VLM smoke **PASS** (0.449s), clean CUDA Graph capture, 0 NaN log events.
    - Qwen4-35B-A3B-UTQ-4.7bpw-22G: **246.41 tok/s** undrafted C=1 (248.74 pk), **346.43 tok/s** MTP-1 (87.5% accept 358/409), **632.0 C=4 / 882.6 C=8**, **10,812 (2,916 tok) / 14,756 (11,556 tok) PF**, **158,378 KV (4.63 GiB)** OFF / **74,055 KV (2.99 GiB)** MTP-1, **15.21 GiB host RSS**, VLM smoke **PASS** (0.377s), clean CUDA Graph capture, 0 NaN log events.
  - **RTX 4090 (24 GB, sm_89) (`vllm/vllm-openai:nightly-x86_64`, Full VLM, gpu_util=0.94, 16K):**
    - Qwen4-35B-A3B-UTQ-3.6bpw-18G: **196.43 tok/s** undrafted C=1 (196.85 pk), **531.1 C=4 / 761.8 C=8**, **11,103 (2,916 tok) / 11,656 (11,556 tok) PF**, **38,229 KV (1.90 GiB)**, **14.82 GiB host RSS**, VLM smoke **PASS** (0.448s), clean CUDA Graph capture, 0 NaN log events. *(Physical 24,564 MiB RTX 4090 confirms 3.6bpw-18G as the recommended 24 GB Full-VLM checkpoint; 4.0bpw-19G LM-only on 24 GB is an estimate and Full VLM runs on 32 GB.)*
  - **RTX 5080 (16 GB, sm_120) (`vllm/vllm-openai:nightly-x86_64`, `--language-model-only`, gpu_util=0.95, 12K, seqs=8):**
    - Qwen4-35B-A3B-UTQ-2.0bpw-12G: **208.48 tok/s** undrafted C=1 (208.68 pk), **561.5 C=4 / 696.0 C=8**, **8,515 (2,916 tok) / 8,643 (11,556 tok) PF**, **48,429 KV (2.91 GiB)**, **14.95 GiB host RSS**, clean CUDA Graph capture, 0 NaN log events.
  - **RTX PRO 6000 (96 GB, sm_120):**
    - Qwen4-35B-A3B-UTQ-4.0bpw-19G (96 GB, gpu_util=0.88, `vllm/vllm-openai:nightly-x86_64`, 250W workstation): **238.31 tok/s** undrafted C=1, **333.64 tok/s** MTP-1 (84.6% accept 351/415), **15,239.6 (2,916 tok) / 15,088.6 (11,556 tok) cold PF**, **650.2 C=4 / 708.2 C=8**, **2,242,267 KV tokens** (61.73 GiB), **15.55 GiB host RSS** (-23.2 GiB vs FP8 PLE), live VLM image smoke **PASS** (0.290s), 1.0s clean CUDA Graph capture, 0 NaN log events. On official `vllm/vllm-openai:qwen4` (300W workstation): **225.96 OFF** / **293.89 MTP-1**, **604.4 C=4 / 820.3 C=8**, **14,766 (11,556 tok) PF**, ~22.1 GiB host RSS, VLM smoke **PASS**.
    - Qwen4-35B-A3B-UTQ-4.0bpw-19G *(simulated 24 GB VRAM cap on 96 GB workstation, gpu_util=0.252, Full VLM — distinct from physical 24,564 MiB RTX 4090)*: **238.77 tok/s** (`nightly`) / **224.99 tok/s** (`qwen4`) with **67,096 / 63,975 KV tokens** (2.09 / 2.02 GiB KV), **15.19 GiB RSS**, VLM PASS (0.234s).
    - Qwen4-35B-A3B-UTQ-4.7bpw-22G *(simulated 32 GB VRAM cap on 96 GB workstation, gpu_util=0.336, Full VLM — distinct from physical RTX 5090 above)*: **235.98 tok/s** OFF / **330.33 tok/s MTP-1** (84.8% accept 352/415) with **256,682 KV tokens** (7.28 GiB KV undrafted; **135,004 KV tokens** / 5.43 GiB with MTP-1), VLM PASS (0.270s).
- **Apple Silicon live wheel verification (`utq omlx serve` on unmodified oMLX 0.8.7, deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`, Δswap = 0.00 MB; short/long cold prefill prompts = 2,750 / 10,850 tokens, warm-cache parity = 10,854 tokens):**
  - **M5 Max (128 GB) (0.00 → 0.00 MB swap):** 4.0bpw-19G reaches **103.08 tok/s** undrafted (117.42 pooled / 133.55 peak Lightning MTP, 72.7% accept, 3,141 / 4,067 PF, 23.3 GiB RSS with fused resident NF4 PLE; 98.78 tok/s / 4,289 long PF in SSD `mmap` mode), with **8/8 exact cold==warm prompt-cache parity** (10,854-tok warm TTFT 201.7 ms resident / 139.3 ms SSD); 4.5bpw-ref reaches 96.41 tok/s undrafted / 109.22 MTP (117.57 peak). Native oMLX peers on the identical `bench_omlx_utq.py` harness: oQ4h-mtp 133.17 OFF / 158.21 MTP (214.9 peak, 5,102 long PF, 32.5–32.7 GiB RSS), oQ3h-mtp 136.41 OFF (4,695 long PF, 28.58 GiB RSS), 0.00 MB swap.
  - **M5 Ultra (512 GB) (0.00 → 0.00 MB swap):** 4.0bpw-19G reaches **91.11 tok/s** undrafted (121.52 pooled / 141.70 peak Lightning MTP, 6,128 long PF, 23.5 GiB RSS with fused resident NF4 PLE). Native Metal 4 server smoke on 4.0bpw-19G **PASS** (64 coherent tokens).
  - **M4 Pro (48 GB, Metal 3.2) (Δswap = 0.00 MB):** 3.6bpw-18G reaches **54.67 tok/s** undrafted (60.51 pooled / 68.48 peak MTP, 799 / 797 PF, 3.01 GiB RSS); 4.0bpw-19G fits and reaches **52.96 tok/s** undrafted (779 / 778 PF, 3.05 GiB RSS), with **8/8 exact cold==warm prompt-cache parity** (10,854-tok warm TTFT 384.3 ms for 3.6-18G / 236.0 ms for 4.0-19G). Native oMLX SSD-PLE peers on the identical harness: oQ3h-mtp 67.56 OFF (654 / 797 PF, 6.59 GiB RSS), oQ4h-mtp 65.58 OFF (782 / 771 PF, 10.62 GiB RSS), Δswap = 0.00 MB.
- **Hugging Face source-bank index and recipes:** Public `utq_index.json` and promoted K=2 slot recipes are generated from the seven SHA-pinned branches of `swbiggart/Qwen4-35B-A3B-UTQ-Sources` and validated with `allow_local=False` immediately upon Hugging Face publication.

### Additional compile-verified targets

- **NVIDIA B100 / B200 / GB200 (sm_100):** Included in the same zero-spill, `-Werror` release fatbin (`libutq_cuda_runtime.so`, plus `compute_80` / `compute_120` forward PTX).
- **Apple M1–M3 (Metal 3.2, macOS 15+):** Included in the same `-mmacosx-version-min=15.0 -Werror` Metal 3.2 build (`osver <= 15.0` verified).

To report results on other NVIDIA (sm_100/sm_121) or Apple Silicon (M1–M3) systems, open a GitHub issue (see [CONTRIBUTING.md](../CONTRIBUTING.md#4-hardware-verification-reports)).
