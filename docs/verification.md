# Verification and hardware matrix

What was verified for UTQ 0.1.0 (`utq.v1`): the CPU conformance suite, compiler targets and zero-spill native gates, live serving hardware, and release wheel digests.

---

## 1. CPU conformance suite (36/36 vectors)

The conformance kit runs on CPU with no GPU or ML framework dependencies:

```bash
python3 conformance/run.py
```

- **20 positive vectors (L1 + L2):** cover all 15 valid `(codebook_id, bpw_x2)` pairs (1.5–6.0 bpw in 0.5-bit steps across `gauss128_i8`, `gauss512_i8`, and `gauss1024_i8`), `dense`, `moe`, and `embedding` kinds, `orig_shape` trimming, and `signs_alias` resolution. Verifies bit-exact `q` (`int8`) and +0.0-canonicalized little-endian `float32` `W_rot` SHA-256 digests (L1) plus numerical matvec and embedding lookup agreement against the FP64 reference oracle (L2).
- **16 negative vectors (L3):** verify fail-closed rejection of invalid `(codebook_id, bpw_x2)` pairs, unsupported `min_reader_version > 1`, unknown `required_features`, truncated payloads, broken `signs_alias`, out-of-bounds `orig_shape`, metadata conflicts, and path traversal.
- **Cross-implementation parity:** identical results on x86_64 Linux and arm64 macOS against both the C++17 exact-FP64 header oracle (`include/utq_v1.h`, compiled with `-O2 -std=c++17 -Wall -Wextra -Werror`, verified within strict FP64 L2 tolerance ≤ 1e-11 across all 15 dense vectors) and the Python 3.9+ stdlib reference decoder (`reference/utq_decode_ref.py`), with pinned LUT SHA-256 parity enforced by `utq codebooks` and `bash scripts/lint.sh --ci`.

---

## 2. Compiler targets and static checks

All native code compiles under `-Wall -Wextra -Werror` in `bash scripts/lint.sh --ci` and `bash scripts/build_wheels.sh`:

| Target | Toolchain and flags | Verified artifacts and guarantees |
|---|---|---|
| **NVIDIA CUDA runtime** (`kernels/cuda/`) | `nvcc -O3 -std=c++17 -Xcompiler -Wall,-Wextra,-Werror -Xptxas -v` | Multi-arch fatbin (sm_80, sm_86, sm_89, sm_90, sm_100, sm_120 + `compute_80` / `compute_120` PTX) bundled in `manylinux_2_28_x86_64` wheels (`libutq_cuda_runtime.so`), supporting uniform + `per_expert_bpw` MoE, single-grid K=2 MoE decode, `B_TOK=1/2/4/8` dense decode with exact-solo-order option, and VRAM-adaptive chunked MoE prefill (`UTQ_CUDA_PRE_CHUNK_SLOTS`); **0 warnings, 0 bytes stack frame, 0 bytes register spills** gated at build time across all 6 shipped architectures (sm_80/86/89/90/100/120, 6 × 330 = 1,980 runtime kernels, GLIBC ≤ 2.17 verified compatible with `manylinux_2_28_x86_64`). sm_103 reuses the binary-compatible sm_100 cubin; sm_121 compiles from source via `utq._native`. |
| **NVIDIA CUDA selector & aux ops** (`kernels/vllm/selector2.cu`, `aux_quant_ops.cu`) | `nvcc -O3 -std=c++17 -Xcompiler -Wall,-Wextra,-Werror -Xptxas -v` | Bundled `libutq_selector2.so` (GLIBC ≤ 2.17, exports 5 symbols: `utq_qsa_select512`, `utq_aux_linear`, `utq_aux_nf4`, `utq_hc_down_silu_int8`, `utq_hc_up_gate_mix_int8`) with 0 warnings and 0 B spills across all 6 architectures. |
| **NVIDIA CUDA encoder** (`quantizer/utq_trellis_enc.cu`) | `nvcc -O3 -std=c++17 -Xcompiler -Wall,-Wextra,-Werror,-fPIC --shared` | Bundled source compiled on demand via `utq._native` / `utq build-encoder` (shipped 0.1.0 tags with default `UTQ_SCALE_REFIT=1`: `cuda_encoder_source_tag = ee1f8ecd311a`, source `metal_encoder_source_tag = metal_552a6ed66e88`; prebuilt macOS wheel tags hash the compiled metallib/dylib for the build Xcode version: `metal_a4b3fdc5e2e1` on GitHub Actions `macos-26`, `metal_ca398fdde7a3` on local macOS 27.2; Qwen4 0.1.0 scale-refit benchmark checkpoints recorded `9a943af0416e`; historical pre-refit uniform source-bank checkpoints recorded `c9ec9cbe07c6`). |
| **Apple Silicon Metal 3.2** (`kernels/metal/utq_kernels.metal`) | `xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror` | 0 warnings; MTLB header `osver <= 15.0` verified (compatible with M1–M4 on macOS 15+). |
| **Apple Silicon Metal 4.0** (`kernels/metal/utq_kernels.metal`) | `xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 -O3 -Wall -Wextra -Werror` | 0 warnings; MTLB header `osver <= 26.0` verified (NAX matmul on M5 / macOS 26+). |
| **Apple Silicon ObjC++ runtime** (`kernels/metal/utq_metal_runtime.mm`) | `clang++ -ObjC++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc -mmacosx-version-min=15.0` | 0 warnings; 16 KiB zero-copy `mmap` (`newBufferWithBytesNoCopy`) with buffered fallback for unaligned shards, plus fused `gate_up` `per_expert_bpw` bucketing. |
| **Python core & plugins** (`python/utq/`) | `python3 -m py_compile`, `unittest`, `ruff check --config pyproject.toml`, `shellcheck` | Zero mandatory dependencies in `pyproject.toml`; every Python file under `python/utq/` ≤ 600 LOC; lazy imports enforced for all optional ML extras. |

---

## 3. Qwen4-35B-A3B live hardware serving matrix (UTQ 0.1.0)

Legend:

- `✓*` = live-verified on the **0.1.0 release wheel** with deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64` checkpoints (clean CUDA Graph capture, 0 NaN log events, Δswap = 0.00 MB on Mac; provenance in Section 4 below).
- `✓` = verified earlier pre-NF4 Official F8_E4M3 FP8 PLE run (`673f8e73` source on RTX PRO 6000, pre-release Linux wheel `ce7930db` on RTX 5090/4090/5080, pre-release macOS wheel `9aa83483` / `14af8a60` / `1f3d1441` on Macs).
- `†` = earlier pre-release multi-arch serving checks.

**Coverage notes:** 3.0bpw-16G has no 0.1.0 NVIDIA vLLM run (only M5 Max `utq.mlx` pre-NF4 and an earlier RTX 3090 run), while its deployed NF4-PLE KL is measured on the single 2026-12-20 teacher cache; K=2 `per_expert_bpw` kernels have been hardware-tested on sm_89, sm_120, and Apple Silicon (M4 Pro, M5 Max, M5 Ultra), not yet on sm_80, sm_86, sm_90, or sm_100. See [benchmarks/qwen4-35b-a3b.md](benchmarks/qwen4-35b-a3b.md#serving-throughput-and-live-multimodal-verification-utq-010) for full throughput, KV cache, MTP/DFlash2, and live VLM image-prompt receipts.

| Hardware | Backend | 2.0-12G | 2.5 *(Src)* | 3.0-16G | 3.5 *(Src)* | 3.6-18G | 4.0 *(Src)* | 4.0-19G | 4.5 *(Src)* | 4.7-22G | 5.0-23G | Live VLM smoke |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| RTX PRO 6000 Blackwell Max-Q (96 GB) | `utq.vllm` | ✓ | ✓ | — | ✓ | ✓ | ✓ | **✓*** | ✓ | **✓*** *(32G cap)* | ✓ | **PASS** |
| RTX 5090 (32 GB, sm_120) | `utq.vllm` | † | — | — | — | — | ✓ | **✓*** | † | **✓*** | — | **2/2 PASS** |
| RTX 4090 (24 GB, sm_89) | `utq.vllm` | † | — | — | ✓ | **✓*** | — | — | — | — | — | **PASS** |
| RTX 5080 (16 GB, sm_120) | `utq.vllm` (LM-only) | **✓*** | OOM *(diag K=2 2.5)* | — | — | — | — | — | — | — | — | — |
| H100 (80 GB, sm_90) | `utq.vllm` | † | — | — | — | — | — | — | † | — | — | — |
| A100 (80 GB, sm_80) | `utq.vllm` | † | — | — | — | — | — | — | † | — | — | — |
| RTX 3090 (24 GB, sm_86) | `utq.vllm` | † | — | † | — | — | — | — | — | — | — | — |
| M5 Ultra (512 GB, Metal 4 / NAX) | `utq omlx serve` / `utq.mlx` | — | — | — | — | — | ✓ | **✓*** | — | — | — | — |
| M5 Max (128 GB, Metal 4 / NAX) | `utq omlx serve` / `utq.mlx` | ✓ | ✓ | ✓ | ✓ | — | ✓ | **✓*** | **✓*** | ✓ | ✓ | **9/9 PASS** *(pre-NF4)* |
| M4 Pro (48 GB, Metal 3.2) | `utq omlx serve` / `utq.mlx` | † | † | † | † | **✓*** | ✓ | **✓*** | — | — | — | — |

---

## 4. Release wheel provenance and live verification

All three 0.1.0 release artifacts are built by `scripts/build_wheels.sh` (with normalized `root:root` ownership, 0644/0755 permissions, uniform deterministic timestamps, and frozen `utq.v1` wire/LUT contracts intact: 36/36 conformance vectors, 0 warnings, 0 B spills across all 6 CUDA architectures and Metal 3.2/4.0). Canonical SHA-256 digests for the published artifacts live in the GitHub Release `SHA256SUMS.txt` (identical wheels and sdist are uploaded to GitHub Releases and PyPI). Pre-publish hardware-tested build digests (local release build and GitHub Actions CI smoke) are recorded below for traceability:

| Artifact | Canonical digest | Pre-publish hardware-tested digests | Bundled native payloads & compiler gates |
|---|---|---|---|
| `utq-0.1.0-py3-none-manylinux_2_28_x86_64.whl` | GitHub Release `SHA256SUMS.txt` | Local bench (32,624,299 B): `7d59c9de7df2cbaaa12182572e5d672b28abb6b3e6ad05471160a63b10b23183` · CI smoke (32,624,283 B): `19c7d26f48cf31bc48a18f97559aa984d10347a1afb4812e9b34b5eaab9fa296` | `libutq_cuda_runtime.so` (39,552,584 B, GLIBC ≤ 2.17, 6 × 330 = 1,980 kernels across sm_80/86/89/90/100/120, single-grid K=2 MoE decode) + `libutq_selector2.so` (`selector2.cu` + `aux_quant_ops.cu`: `utq_qsa_select512`, `utq_aux_linear`, `utq_aux_nf4`, `utq_hc_down_silu_int8`, `utq_hc_up_gate_mix_int8`). **0 warnings, 0 B stack frame, 0 B register spills** across all 6 architectures (`auditwheel` verified `manylinux_2_17_x86_64 <= manylinux_2_28_x86_64`). |
| `utq-0.1.0-py3-none-macosx_15_0_arm64.whl` | GitHub Release `SHA256SUMS.txt` | Local bench (2,825,712 B, `metal_ca398fdde7a3`): `fc8576d984256891b27374f731a809869633e0dec84941d948163d1f97a5decb` · CI smoke (2,824,286 B, `metal_a4b3fdc5e2e1`): `a8adb21d016a49316c824a0586214f3df40c4375b8b9108bbf5c4ad3b2d3c076` | `libutq_metal_runtime.dylib`, `libutq_metal_enc.dylib`, `utq_metal32.metallib` (`osver 15.0`), `utq_metal4.metallib` (`osver 26.0`), `utq_trellis_enc_m32.metallib` (`osver 15.0`), `dual_rate.metal`, `dual_prefill.metal`, `aux_quant.metal` — **0 warnings** under `-Wall -Wextra -Werror` on Metal 3.2 and Metal 4.0. |
| `utq-0.1.0.tar.gz` | GitHub Release `SHA256SUMS.txt` | Reproducible local & CI sdist (1,593,150 B): `dbbd9315ef52a0d2fb914cfae394f712334d7471a1eae6fb8f992a86bc05d7a1` | Pure-Python source distribution (`root:root` normalized, zero-dependency core CLI/verifier). |

**Measurement definitions:** pk = peak tok/s, PF = cold prefill tok/s, and KV = aggregate allocated KV-cache tokens across concurrent requests (configured `--max-model-len` is 16K on 24–96 GB GPUs and 12K on 16 GB GPUs). CUDA vLLM C=1 throughput is a 3-trial single-prompt median that includes TTFT; Apple Silicon `utq omlx serve` C=1 throughput is a 7-prompt pooled decode rate excluding TTFT. Mac RSS is a process RSS snapshot (Metal GPU buffer allocations live outside process RSS). On 24 GB GPUs, 4.0bpw-19G LM-only and 3.0bpw-16G max-KV are capacity estimates until directly measured on physical 24 GB hardware. Cloud RTX 5090 host/driver configurations vary (an earlier Vast.ai RTX 5090 host/driver measured 190.14 tok/s vs 248.02 tok/s on the selected host below).

- **NVIDIA live wheel verification (no env flags → default `UTQ_VLLM_INT8_HC=1` fused INT8 CUDA decode kernels + `UTQ_VLLM_INT8_GDN=0` load-time BF16 promotion, deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`; short/long cold prefill prompts = 2,916 / 11,556 tokens):**
  - **RTX 5090 (32 GB, sm_120) (`vllm/vllm-openai:nightly-x86_64`, Full VLM, gpu_util=0.93, 16K):**
    - Qwen4-35B-A3B-UTQ-4.0bpw-19G: **248.02 tok/s** undrafted C=1 (248.56 pk), **342.59 tok/s** MTP-1 (84.0% accept 351/418), **663.3 C=4 / 911.5 C=8**, **10,579 (2,916 tok) / 14,399 (11,556 tok) PF**, **259,803 KV (7.42 GiB)** OFF / **137,625 KV (5.78 GiB)** MTP-1, **15.52 GiB host RSS**, VLM smoke **PASS** (0.449s), clean CUDA Graph capture, 0 NaN log events.
    - Qwen4-35B-A3B-UTQ-4.7bpw-22G: **246.41 tok/s** undrafted C=1 (248.74 pk), **346.43 tok/s** MTP-1 (87.5% accept 358/409), **632.0 C=4 / 882.6 C=8**, **10,812 (2,916 tok) / 14,756 (11,556 tok) PF**, **158,378 KV (4.63 GiB)** OFF / **74,055 KV (2.99 GiB)** MTP-1, **15.21 GiB host RSS**, VLM smoke **PASS** (0.377s), clean CUDA Graph capture, 0 NaN log events.
  - **RTX 4090 (24 GB, sm_89) (`vllm/vllm-openai:nightly-x86_64`, Full VLM, gpu_util=0.94, 16K):**
    - Qwen4-35B-A3B-UTQ-3.6bpw-18G: **196.43 tok/s** undrafted C=1 (196.85 pk), **531.1 C=4 / 761.8 C=8**, **11,103 (2,916 tok) / 11,656 (11,556 tok) PF**, **38,229 KV (1.90 GiB)**, **14.82 GiB host RSS**, VLM smoke **PASS** (0.448s), clean CUDA Graph capture, 0 NaN log events. *(Physical 24,564 MiB RTX 4090 confirms 3.6bpw-18G as the recommended 24 GB Full-VLM SKU; 4.0bpw-19G LM-only on 24 GB is an estimate and Full VLM runs on 32 GB.)*
  - **RTX 5080 (16 GB, sm_120) (`vllm/vllm-openai:nightly-x86_64`, `--language-model-only`, gpu_util=0.95, 12K, seqs=8):**
    - Qwen4-35B-A3B-UTQ-2.0bpw-12G: **208.48 tok/s** undrafted C=1 (208.68 pk), **561.5 C=4 / 696.0 C=8**, **8,515 (2,916 tok) / 8,643 (11,556 tok) PF**, **48,429 KV (2.91 GiB)**, **14.95 GiB host RSS**, clean CUDA Graph capture, 0 NaN log events.
  - **RTX PRO 6000 (96 GB, sm_120):**
    - Qwen4-35B-A3B-UTQ-4.0bpw-19G (96 GB, gpu_util=0.88, `vllm/vllm-openai:nightly-x86_64`, 250W workstation): **238.31 tok/s** undrafted C=1, **333.64 tok/s** MTP-1 (84.6% accept 351/415), **15,239.6 (2,916 tok) / 15,088.6 (11,556 tok) cold PF**, **650.2 C=4 / 708.2 C=8**, **2,242,267 KV tokens** (61.73 GiB), **15.55 GiB host RSS** (-23.2 GiB vs FP8 PLE), live VLM image smoke **PASS** (0.290s), 1.0s clean CUDA Graph capture, 0 NaN log events. On official `vllm/vllm-openai:qwen4` (300W workstation): **225.96 OFF** / **293.89 MTP-1**, **604.4 C=4 / 820.3 C=8**, **14,766 (11,556 tok) PF**, ~22.1 GiB host RSS, VLM smoke **PASS**.
    - Qwen4-35B-A3B-UTQ-4.0bpw-19G *(simulated 24 GB VRAM cap on 96 GB workstation, gpu_util=0.252, Full VLM — distinct from physical 24,564 MiB RTX 4090)*: **238.77 tok/s** (`nightly`) / **224.99 tok/s** (`qwen4`) with **67,096 / 63,975 KV tokens** (2.09 / 2.02 GiB KV), **15.19 GiB RSS**, VLM PASS (0.234s).
    - Qwen4-35B-A3B-UTQ-4.7bpw-22G *(simulated 32 GB VRAM cap on 96 GB workstation, gpu_util=0.336, Full VLM — distinct from physical RTX 5090 above)*: **235.98 tok/s** OFF / **330.33 tok/s MTP-1** (84.8% accept 352/415) with **256,682 KV tokens** (7.28 GiB KV undrafted; **135,004 KV tokens** / 5.43 GiB with MTP-1), VLM PASS (0.270s).
- **Apple Silicon live wheel verification (`utq omlx serve` on unmodified oMLX 0.8.7, deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`, Δswap = 0.00 MB; short/long cold prefill prompts = 2,750 / 10,850 tokens, warm-cache parity = 10,854 tokens):**
  - **M5 Max (128 GB) (0.00 → 0.00 MB swap):** 4.0bpw-19G reaches **103.08 tok/s** undrafted (117.42 pooled / 133.55 peak Lightning MTP, 72.7% accept, 3,141 / 4,067 PF, 23.3 GiB RSS with fused resident NF4 PLE; 98.78 tok/s / 4,289 long PF in SSD `mmap` mode), with **8/8 exact cold==warm prompt-cache parity** (10,854-tok warm TTFT 201.7 ms resident / 139.3 ms SSD); 4.5bpw-ref reaches 96.41 tok/s undrafted / 109.22 MTP (117.57 peak). Native oMLX peers on the identical `bench_omlx_utq.py` harness: oQ4h-mtp 133.17 OFF / 158.21 MTP (214.9 peak, 5,102 long PF, 32.5–32.7 GiB RSS), oQ3h-mtp 136.41 OFF (4,695 long PF, 28.58 GiB RSS), 0.00 MB swap.
  - **M5 Ultra (512 GB) (0.00 → 0.00 MB swap):** 4.0bpw-19G reaches **91.11 tok/s** undrafted (121.52 pooled / 141.70 peak Lightning MTP, 6,128 long PF, 23.5 GiB RSS with fused resident NF4 PLE). Native HybridAFD Metal 4 server smoke on 4.0bpw-19G **PASS** (64 coherent tokens).
  - **M4 Pro (48 GB, Metal 3.2) (Δswap = 0.00 MB):** 3.6bpw-18G reaches **54.67 tok/s** undrafted (60.51 pooled / 68.48 peak MTP, 799 / 797 PF, 3.01 GiB RSS); 4.0bpw-19G fits and reaches **52.96 tok/s** undrafted (779 / 778 PF, 3.05 GiB RSS), with **8/8 exact cold==warm prompt-cache parity** (10,854-tok warm TTFT 384.3 ms for 3.6-18G / 236.0 ms for 4.0-19G). Native oMLX SSD-PLE peers on the identical harness: oQ3h-mtp 67.56 OFF (654 / 797 PF, 6.59 GiB RSS), oQ4h-mtp 65.58 OFF (782 / 771 PF, 10.62 GiB RSS), Δswap = 0.00 MB.
- **Hugging Face source-bank index and recipes:** Public `utq_index.json` and promoted K=2 slot recipes are generated from the seven SHA-pinned branches of `swbiggart/Qwen4-35B-A3B-UTQ-Sources` and validated with `allow_local=False` immediately upon Hugging Face publication.

### Additional compile-verified targets

- **NVIDIA B100 / B200 / GB200 (sm_100):** Included in the same zero-spill, `-Werror` release fatbin (`libutq_cuda_runtime.so`, plus `compute_80` / `compute_120` forward PTX).
- **Apple M1–M3 (Metal 3.2, macOS 15+):** Included in the same `-mmacosx-version-min=15.0 -Werror` Metal 3.2 build (`osver <= 15.0` verified).

To report results on other NVIDIA (sm_100/sm_121) or Apple Silicon (M1–M3) systems, open a GitHub issue (see [CONTRIBUTING.md](../CONTRIBUTING.md#4-hardware-verification-reports)).
