# Third-Party Notices & Provenance

UTQ (`utq.v1`) is Copyright 2026 Scott Biggart and licensed under the
Apache License, Version 2.0 ([LICENSE](LICENSE)).

## 1. Adapted & Referenced Software Components

### TensorFold (`TFQ5`)
- **Upstream Repository:** https://github.com/ashhart/TensorFold
- **Copyright:** Copyright 2026 TensorFold contributors
- **License:** Apache License, Version 2.0 (see verbatim `NOTICE` preservation in [NOTICE](NOTICE))
- **Affected Files & Scope of Adaptation:**
  - `include/utq_v1.h`, `SPEC.md` — `TILE_32x8` `bpw_x2` lane bit-offset structure (`b0 = 16 + 4 * lane * bpw_x2 + k_even`) adapted into a little-endian LSB-first circular ring bitstream with right-shift trellis transitions and `1.5–6.0 bpw` coverage.
  - `kernels/metal/utq_kernels.metal` — 4-element-per-lane orthonormal Sylvester `FWHT-128` simdgroup butterfly and Apple Silicon Metal 4 NAX `matmul2d` staging patterns; rewritten for `utq.v1` signed `int8` codebooks, Split-K decode, and unified MoE + dense `Linear` execution.
  - `kernels/cuda/kernels_utq.cuh` — `TILE_32x8` lane unpack and warp `FWHT-128` butterfly adapted for NVIDIA `sm_80/86/89/90/120` `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` INT8 Tensor Core prefill and Split-K decode on identical on-disk weights.
  - `quantizer/utq_trellis_enc.cu`, `quantizer/utq_trellis_enc.metal`, `quantizer/utq_metal_enc.mm` — Viterbi tail-biting trellis encoder (NVIDIA CUDA and Apple Silicon Metal 3.2+) extended to `utq.v1` analytical signed `int8` codebooks (`gauss128_i8` / `gauss512_i8` / `gauss1024_i8`) and `1.5–6.0 bpw` (`bpw_x2 = 3..12`).

### vLLM
- [vLLM](https://github.com/vllm-project/vllm) contributors, Apache License 2.0.
- `python/utq/vllm/qwen4_prefill.py` adapts Qwen4 sparse attention and block selection from
  `vllm/models/qwen4_exp/nvidia/ops/qsa.py` and `qsa_indexer.py`. The UTQ version translates
  selected blocks once per query and specializes BF16 prefill for a single request.

### TurboNAX
- **Upstream Repository:** https://github.com/davidtai/turbonax
- **Copyright:** Copyright (c) 2026 David Tai
- **License:** Apache License, Version 2.0 (see verbatim `NOTICE` excerpt in [NOTICE](NOTICE))
- **Affected Files & Scope of Adaptation:**
  - `kernels/mlx/nax_w8a16.metal`, `kernels/mlx/nax_int8.metal`, `kernels/mlx/lane_major_nax.metal`, `kernels/mlx/nax_header_probe.metal`, `python/utq/mlx/nax.py` — Apple Silicon M5+ Metal 4 NAX kernel patterns adapted from / inspired by TurboNAX: cooperative-tensor validity mask (`is_valid_element` / capacity-overflow `NaN` guard, cf. `src/mpp.metal`), 1-simdgroup Split-K W8A16 `bfloat × int8 -> float` small-M NAX schedule (`src/w8a8/hint8_w8a16_hw.metal` and `src/w8a8/hint8_nax_narrow.metal`), per-block `B128F/RF` (`g=128` activation scale, per-row weight scale) `int8 × int8 -> int32` NAX GEMM with `relaxed=false`, 2D tile swizzle, zero-spill single-accumulator `CAP=64` scheduling, and full-tile `dT.store` vs edge-tile element stores (`src/w8a8/w8a8_fold.metal` and `src/kernels/gemm.metal`).
  - `kernels/metal/utq_kernels.metal`, `kernels/metal/utq_metal_runtime.mm` — cooperative-tensor `is_valid_element` / `NaN` overflow guard, `relaxed=false` descriptor setup, `64×64×128` M-band L2-swizzled grouped NAX INT8 prefill tile, and full-tile `dT.store` vs edge-tile element stores.

### mlx-serve (via TurboNAX)
- **Upstream Repository:** https://github.com/ddalcu/mlx-serve
- **Copyright:** Copyright (c) 2026 David Dalcu
- **License:** MIT License
- **Scope:** Full-tile destination tensor store (`dT.store`) vs element-by-element edge-tile store convention referenced in TurboNAX's upstream `NOTICE`.

```text
MIT License

Copyright (c) 2026 David Dalcu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### ExLlamaV3 (`exl3_decode.cuh`)
- **Upstream Repository:** https://github.com/turboderp-org/exllamav3 (pinned reference `v1.7.4`)
- **License:** MIT License
- **Scope:** Tail-biting trellis decode concepts informed our circular wrap-around tile design.

```text
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Apple `mlx-lm`
- **Upstream Repository:** https://github.com/ml-explore/mlx-lm (pinned reference `v0.32.2`)
- **Copyright:** Copyright © 2023 Apple Inc.
- **License:** MIT License
- **Affected Files & Scope:** `python/utq/mlx/skeleton.py` (with `loader.py` and `tp.py`) integrates with `mlx-lm` model skeletons, `model.shard(group)` distributed sharding contracts, and base-checkpoint quantization configuration dispatch (`quantization` / `quantization_config` / `hf_quant_config.json`) for non-UTQ layers in overlay checkpoints.

```text
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Prebuilt Linux Wheel Statically Linked Runtime Libraries

Prebuilt Linux wheels for `manylinux_2_28_x86_64` and `manylinux_2_28_aarch64` bundle three shared libraries:
- `utq/_libs/libutq_cuda_runtime.so`
- `utq/_libs/libutq_selector2.so`
- `utq/_libs/libutq_trellis_enc.so`

Source distributions and macOS wheels omit these libraries.

### NVIDIA CUDA Runtime (`libcudart_static`) & CUB/CCCL
- **Vendor:** NVIDIA Corporation
- **Scope:** All three libraries statically link the CUDA runtime (`-cudart static`). `libutq_selector2.so` also compiles against the CUB/CCCL `BlockRadixSort` headers from the CUDA Toolkit.
- **License:** Distributed under the NVIDIA CUDA Toolkit End User License Agreement (EULA) redistributable runtime terms (https://docs.nvidia.com/cuda/eula/index.html) and Apache-2.0 with LLVM Exception / BSD-3-Clause (NVIDIA CCCL/CUB).

### GNU Compiler Collection Runtime Libraries (`libstdc++` and `libgcc`)
- **Copyright:** Copyright Free Software Foundation, Inc.
- **Scope:** All three libraries statically link both GCC runtime libraries (`-static-libstdc++ -static-libgcc`).
- **License:** Distributed under the GNU General Public License, Version 3, with the GCC Runtime Library Exception, Version 3.1 (https://www.gnu.org/licenses/gcc-exception-3.1.html).

## 3. Original Components (Zero Third-Party Code or Codebooks)

The following components of `utq.v1` are original work by Scott Biggart:
- Analytical odd-symmetric conditional-mean Gaussian signed `int8` codebooks (`gauss128_i8`, `gauss512_i8`, `gauss1024_i8`), computed directly from $E[Z \mid \text{quantile bin } j]$ for $Z \sim \mathcal{N}(0, 1)$ with positive magnitudes quantized to `[1..127]` and mirrored odd-symmetrically to `[-127..-1]` (zero excluded). Zero code or codebooks are copied from external quantization projects or papers.
- Exact `2^-7` power-of-two `scales` folding unifying unquantized-activation decode and INT8 Tensor Core / Metal 4 NAX prefill without runtime codebook-scale tables.
- Strict zero-gap Hugging Face `.safetensors` container (`python/utq/pack/`) with `16 KiB`-aligned writer layout (and buffered reader fallback), 1-bit packed `U32` `signs` with generalized `signs_alias`, optional `orig_shape` padding, and `utq_config.json` (`schema_version = "utq.v1"`).
- Metal 3.2 / Metal 4 zero-copy `mmap` safetensors loader, `utq.v1` header validator, and C ABI runtime (`kernels/metal/utq_metal_runtime.{h,mm}`, excluding the TurboNAX-inspired `64×64×128` NAX prefill tile dispatch credited in §1).
- Universal `0-ULP` `1.000×`-byte 8-tile lane-major runtime transcode & coalesced decode kernels: load-time GPU re-layout from canonical `utq.v1` bytes (`kernels/mlx/lane_major_{core,dense,dequant,moe}.metal`, plus `utq_transcode_v1_to_lm_kernel` in `kernels/cuda/kernels_utq.cuh` and `kernels/metal/utq_kernels.metal`; excluding `kernels/mlx/lane_major_nax.metal` credited under TurboNAX in §1) with zero wire-format change.
- Zero-dependency NVIDIA CUDA C ABI runtime (`kernels/cuda/utq_cuda_runtime.{h,cu}`): self-contained safetensors parser/validator, phase-keyed (`execution_mode`) Split-K / CUDA-Graph scratch isolation, zero-requantization `TP` slicing, and native compressed `embedding` lookup.
- Row-importance Viterbi weighting & block-local Antithetic MLP permutation + Hessian/Fisher calibration pipeline (`python/utq/encode/weighting.py`, `python/utq/calibrate/`, `python/utq/embed_head/`).
- CPU-only 3-level conformance suite, reference decoder, and framework/evaluation tooling (`conformance/`, `reference/utq_decode_ref.py`, `python/utq/vllm/`, `python/utq/hf/`, `python/utq/eval/`, `python/utq/card/`; excluding `python/utq/vllm/qwen4_prefill.py` and `python/utq/mlx/{skeleton,loader,tp}.py` credited to vLLM and `mlx-lm` respectively in §1).

## 4. Academic & Prior-Art Citations (Non-Code References)

- **FITQ 2.0 (Morrowmake)** — https://github.com/Morrowmake/fitq — Design inspiration: public empirical insights motivating OOM-safe KV-cache + runtime device-memory budgeting (`python/utq/allocate/vram_budget.py`).
- **CuteAFD (TJ Purtell)** — https://github.com/tpurtell/cuteafd — Design inspiration: architectural and calibration insights around large-corpus LDLQ/Hessian sweeps with error feedback, heterogeneous MoE serving topologies, and multi-format quantization workflows.
- **QTIP** — Tseng et al., *QTIP: Quantization with Trellises and Incoherence Processing*, NeurIPS 2024.
- **QuIP# / LDLQ** — Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*, ICML 2024.
- **GPTQ** — Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, ICLR 2023 (layer-by-layer Hessian calibration Catcher pattern).
- **SqueezeLLM** — Kim et al., *SqueezeLLM: Dense-and-Sparse Quantization*, ICML 2024 (Fisher-weighted sensitivity).
- **PV-Tuning** — Malinovskii et al., *PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression*, NeurIPS 2024 (interleaved continuous and discrete post-quantization tuning).
- **Acklam Inverse Normal CDF** — Peter J. Acklam, *An algorithm for computing the inverse normal cumulative distribution function* (rational minimax approximation used in `norm_ppf` in `include/utq_v1.h` and `python/utq/pack/lut.py`).
- **Calibration Corpora (On-Demand Downloads, Not Bundled):** `utq` bundles zero dataset bytes. `utq calibrate --dataset mix` (`python/utq/calibrate/presets.py`) downloads on demand from `HuggingFaceFW/fineweb-edu` (`ODC-By-1.0`), `allenai/c4` (`ODC-By-1.0`), and `OpenAssistant/oasst1` (`Apache-2.0`). `utq calibrate --dataset diverse` (`python/utq/calibrate/diverse_v1_pins.json`) downloads pinned subsets on demand from `HuggingFaceFW/fineweb-edu` (`ODC-By-1.0`), `HuggingFaceFW/finetranslations` (`ODC-By-1.0`), `HuggingFaceTB/finemath` (`ODC-By-1.0`), `epfml/FineWeb2-HQ` (`ODC-By-1.0`), `bigcode/commitpack` (per-row permissive), `common-pile/arxiv_papers_filtered` (per-row permissive), `common-pile/project_gutenberg_filtered` (`Public Domain`), `common-pile/python_enhancement_proposals_filtered` (`Public Domain`), `common-pile/usgpo_filtered` (`Public Domain`), `glaiveai/glaive-function-calling-v2` (`Apache-2.0`), `OpenAssistant/oasst2` (`Apache-2.0`), and `argilla/apigen-function-calling` (`CC-BY-4.0`).

## 5. Downstream Model Checkpoint Licenses

Quantized model checkpoints produced by UTQ are derivative works of their upstream base weights. Every released checkpoint directory MUST include the upstream model's `LICENSE*` and `NOTICE*` files verbatim (for example, Qwen Apache-2.0 `LICENSE` or `Kimi-K3.1-Pro.txt`) alongside `config.json`, `utq_config.json`, and `model.safetensors.index.json`. `python/utq/pack/` fails closed if no upstream license file is found unless explicitly bypassed for internal scratch runs.
