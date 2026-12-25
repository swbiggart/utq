# Changelog

All notable changes to **UTQ** (Unified Trellis Quantization) are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## Format specification `utq.v1` (frozen)

### Initial release

- **Wire contract (`SPEC.md`, `spec/VERSIONING.md`, `spec/extensions.md`):** Frozen `utq.v1` binary format (`min_reader_version = 1`) covering 1.5–6.0 bpw (`bpw_x2` in 3..12) dense, MoE, and embedding matrices in `.safetensors` (`*.trellis`, `*.signs`, `*.scales`), using `TILE_32x8` LSB-first circular bitstreams, 1-bit packed `U32` `signs`, orthonormal Sylvester FWHT-128, same-shard `signs_alias`, `orig_shape` trimming, optional 16 KiB alignment, `"complete"` / `"overlay"` packaging, and the additive fail-closed `"per_expert_bpw"` extension (`*.trellis_flat`, `*.expert_bpw_x2`, `*.expert_codebook_id`) alongside `utq.stats.v1`, `utq.router_profile.v1`, `utq.index.v1`, and `utq.recipe.v1`.
- **Canonical codebooks (`spec/luts.bin`, `spec/luts.sha256`):** Three signed `int8` Gaussian codebooks (`gauss128_i8`, `gauss512_i8`, `gauss1024_i8`) with pinned SHA-256 digests and exact `2^-7` scale folding into `*.scales`.
- **Conformance and reference decoders (`conformance/`, `include/utq_v1.h`, `reference/`):** CPU-only `conformance/run.py` suite with 36 fixtures (20 positive L1/L2 across all 15 codebook/`bpw_x2` pairs, 16 fail-closed L3 negative vectors), IEEE-754 FP64 C++17 header oracle, C++17 and pure-C11 examples (`examples/cpp_reference_decode.cpp`, `examples/cuda_runtime.c`, `examples/metal_runtime.c`), pure-Python reference decoder, and package discovery helpers (`utq.get_include()`, `get_spec_dir()`, `get_luts_path()`, `get_lib_dir()`).

---

## Python package `utq` [0.2.0] - 2026-12-24

### Added

- **Additive 1.0 bpw trellis rate (`bpw_x2=2`, `cb=0`, optional feature `"rate_1p0"`):** Full end-to-end support across the `utq.v1` pack/verify layer, C++17 oracle (`include/utq_v1.h`), CUDA and Metal 3.2/4.0 trellis encoders (`DEFAULT_CB_SCALE[2] = 0.90`, `nwords=8` `U32`s/tile, current encoder tags `5c606fa222bd` / `metal_d471c8442241`; equivalent earlier `0.2.0` tags including `e638ad2e2aa5` / `metal_d53208c42628`, `e006d5b231b6` / `metal_e4d86893c880`, `c71ae8e72619` / `metal_ff2741e34ce0`, `692bc2f7981b` / `metal_86db15daf1e8`, `545b740d5cdf` / `metal_6e11d629bb00`, and `c82de46bd64d` / `metal_54866f221b0c` stored in non-circular `python/utq/pack/equivalent_encoder_tags.json`), CUDA runtime, Metal 3.2/4.0 runtime, MLX kernels, and conformance suite (`21/21` positive L1+L2, `18/18` negative L3; golden `0x2bc750e308c66693` bit-exact between CUDA `sm_120a` and Apple M5 Ultra Metal 4). Fail-closed rejection of invalid 1.0 bpw `cb1`/`cb2` pairs everywhere, plus live `"rate_1p0"` shard-loader allowlist verification on both CUDA and Metal 4.
- **Single-command `utq convert` and shell completion (23 top-level commands total):**
  - `utq convert` runs planning, calibration, quantization, complete checkpoint assembly, and `utq verify` (plus optional `--pv-tune --pv-corpus FILE` writing `<output>-pv`) across inline, two-step, and pre-captured routes with pure-stdlib `--dry-run`.
  - `utq completion {bash,zsh,fish}` generates shell completion scripts covering global flags, positional choices, and subcommands.
- **Hardware VRAM budgeting, CLI ergonomics, cards, and plugins:**
  - `--device-memory-gib` on `utq plan`, `utq search`, `utq mix`, and `utq convert` (with `utq search --config-dir DIR` for offline config geometry).
  - Live stderr progress TUI with `--no-tui` / `UTQ_NO_TUI=1` and `--progress-jsonl PATH` (`utq.progress.v1` events).
  - `utq card --collection-url` and `--family-table`, `utq calibrate --embed-bpw`, `utq index stats --device` (default `cpu`), and encoder plugins (`--encoder`, `--encoder-opt`, `UTQ_ENCODER_PLUGINS`).
  - Shared external Engram shard discovery (`--engram-dir` / `UTQ_ENGRAM_DIR` / `UTQ_ENGRAM_AUTO_DISCOVER`), oMLX 0.8.7/0.8.8 wrapper compatibility, and `tools/build_reuse_hashes.py` distribution script.
- **Single-launch fused N-rate (`K=2..8`) ragged `per_expert_bpw` dispatch (`kernels/cuda/`, `kernels/metal/`, `utq/mlx/`):** Fused multi-rate ragged decode and prefill (`utq_dec_rag_multi_sk_b1`, `utq_dec_lm_rag_multi_sk_b1`, `utq_pre_i8_rag_multi`, `utq_pre_i8_lm_rag_multi` on Metal/MLX; single-launch CUDA Graph node verified across 3-rate and 4-rate `1.0/1.5/2.0/2.5` mixes).
- **Native CUDA canonical trellis-to-BF16 dequant (`utq_cuda_dequant_trellis_to_bf16`):** Compiled across `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, and `sm_120a` with 0 warnings / 0 B spills and wrapped via `utq._core.cuda_dequant` for fast PV-Tuning forward/backward passes (verified live across all 16 `(cb, rate)` pairs and unaligned `(37, 131)` `orig_shape`).
- **First-party sequential QEP + scale-refit package (`utq.sequential`):** Graduated Apache-2.0 sequential encoder wired directly into `utq quantize`, `utq calibrate`, and `utq convert` via `--mode {standard,sequential}` (default `sequential` on `--preset quality`, `standard` on `fast`/`balanced`) and `--deterministic`.
- **First-party Hybrid `utq.v1` PV-Tuning package (`utq.pv_tuning`) and `utq tune` CLI (`run`, `build-corpus`, `gate`):**
  - Stage-1 block-wise PV tuning (frozen teacher norms, cached layer inputs, selective `dense_shared` / `top_experts` / `all` discrete updates) and Stage-2 end-to-end top-K KL polish.
  - Lazy BF16 teacher streaming (`_lazy_teacher.py`: zero-copy memmap BF16 PLE + per-layer weight streaming + grouped MoE forward), reusable SHA-256-keyed `--teacher-logits-cache` (atomic write, `weights_only=True` load), BF16 student loading, and `ple-donor-*.safetensors` hardlinking during export.
  - Eval-disjoint `pv-mix` 4K corpus builder (`code`, `math`, `prose`, `multilingual`, `agentic_tools` from ungated streaming HF datasets with strict normalized SHA-256, 12-gram, 64-char substring, and JSON-schema-only tool-block overlap auditing plus fail-closed post-write re-audit).
  - Mandatory 3-way anti-overfitting promotion gate (`utq tune gate --corpus-manifest --candidate-manifest` across `fast_core`, blind `xood`, and `wt2`; requires valid 64-hex `corpus_sha256` and `--candidate-manifest` unless `--allow-unbound` is explicitly passed).
  - Optional post-quantization `--pv-tune`, `--pv-corpus`, and `--pv-preset` flags on `utq quantize`, `utq calibrate`, and `utq convert`.
- **Joint dense / embedding / `lm_head` / MoE budget solver in `utq index plan` and `utq mix`:** Exact byte-cap joint allocation via `--joint-dense`, repeatable `--dense-donor`, `--embed-donor`, `--lm-head-donor`, and `--max-rates`, plus 1.0 and 5.5 bpw source compatibility.
- **Benchmark receipts and verification ([docs/benchmarks/qwen4-35b-a3b.md](docs/benchmarks/qwen4-35b-a3b.md), [docs/verification.md](docs/verification.md)):**
  - `Qwen4-35B-A3B` 10-domain QuantMark v1.0 `fast_core` (`deployed_nf4_ple`): **8 GB (`7.825 GiB` decoder)** `76.55%` (`0.267258` KL, `+2.81 pts`, 3-way `PROMOTE`, `10/10` domains improved), **12 GB (`11.833 GiB` decoder)** `90.75%` (`0.097074` KL, `+0.48 pts`, 3-way `PROMOTE`, `10/10` domains improved), and **16 GB (`15.853 GiB` decoder)** `94.95%` (`0.051792` KL, pre-PV joint mix retained by the strict 3-way gate).
  - Apple M5 Ultra Metal 4 verification (up to `642 GB/s` lane-major decode, `+82.8%` vs `v1`, `94.8 TF/s` NAX-64) and CUDA `sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_100`/`sm_120a` zero-spill native verification.

---

## Python package `utq` [0.1.1] - 2026-12-22

### Added

- **Chunked MoE BF16 dequant + dynamic cuBLAS grouped prefill (`kernels/cuda/`):** Coalesced 128-byte BF16 expert dequant (`utq_dequant_moe_bf16_kernel`, uniform K=1 and mixed `per_expert_bpw` K=2) paired with runtime `dlopen` `cublasGemmGroupedBatchedEx` (`libcublas.so.13` / `libcublas.so.12`, zero hard `libcublas` `DT_NEEDED`, 64 MiB L2-resident scratch). Automatically engages on `utq_cuda_moe_forward_dev_bf16_io` (vLLM) at `m/E >= 112` (controlled by `UTQ_CUDA_MOE_PREFILL_CUBLAS` and `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E`), improving 11,556-token cold prefill by +20.0% on H100 PCIe (17,392 vs 14,496 tok/s) and +11.6% on RTX PRO 6000 (16,468 vs 14,750 tok/s; 18,093 tok/s at 4,367 tokens via `utq bench`) while keeping the decode kernel path unchanged. Deterministic batching (`UTQ_VLLM_DETERMINISTIC_BATCH=1` / `VLLM_BATCH_INVARIANT=1`), CUDA Graph capture, and the asynchronous `utq_cuda_moe_forward_dev_bf16` contract remain unaffected.
- **Linux disk-backed `mmap` NF4 PLE fallback (`utq.vllm`, `UTQ_VLLM_PLE_MMAP=auto|1|0`, `UTQ_VLLM_PLE_MMAP_DIR`):** Automatically switches NF4 PLE from 10.13 GiB pinned host RAM to eager `posix_fallocate` unlinked-inode `mmap` storage on Linux hosts below 24 GiB total or 15 GiB available RAM. Shared stdlib policy (`utq/_ple_policy.py`) keeps `utq doctor`, `utq serve`, and `utq.vllm` aligned and automatically adds `--enforce-eager` when `mmap` PLE is active.
- **Keep-alive concurrent `utq mix` Range downloads and progress (`utq/index/_http_keepalive.py`, `utq/index/range_io.py`, `utq/index/_progress.py`):** HTTP/1.1 keep-alive connection pooling with system proxy support and safe idle/eviction handling, concurrent HTTP `Range` worker pool (`UTQ_RANGE_WORKERS`, default 16, clamped `1..32`) for faster remote `utq mix` shard assembly, bounded retries with numeric and HTTP-date `Retry-After` backoff on HTTP 408/425/429/500/502/503/504, atomic CDN URL resolution and generation capture on HTTP 403/410 refresh (preventing stale-generation overwrites under concurrent refresh) with strict cross-origin Bearer stripping, and stderr per-layer progress/ETA (`UTQ_QUIET=1` suppresses output).
- **Local-checkpoint delta shrink, expand, and domain re-mix (`utq mix --local-checkpoint DIR`, `--minimize-diff`, `--expert-hashes`, `tools/build_reuse_hashes.py`):** Resizes or re-mixes any verified local complete `utq.v1` checkpoint into a new finalized complete checkpoint on CPU without a BF16 base download. Hardlinks shared auxiliary, PLE, and passthrough shards (with atomic `EXDEV` copy fallback), reuses cryptographically proven local routed experts (whole-shard SHA-256 for uniform tiers, optional pinned `UTQEH01` sidecar for mixed K>=2 shards, failing closed to strict partial HTTP `Range` delta fetches on unproven experts), preserves colocated 3D dense tensors, and supports opt-in bounded `--minimize-diff` planning (<= 0.5% predicted loss budget).
- **Three zero-dependency CLI subcommands (`utq doctor`, `utq serve`, `utq bench`, 20 commands total):**
  - `utq doctor`: zero-download NVIDIA CUDA and Apple Silicon pre-flight advisor with `docs/hardware-guide.md`-aligned Qwen4 quick picks, `max_fitting` slot, cuBLAS/vLLM/oMLX probes, and exact serve commands.
  - `utq serve`: unified vLLM / oMLX / MLX launcher with safe memory defaults, `--api-key` redaction in logs/JSON (rejected on Apple backends), and automatic `--enforce-eager` for `mmap` PLE.
  - `utq bench`: streaming SSE TTFT, prefill, and decode smoke benchmark with HTTPS/loopback enforcement, cross-origin Bearer stripping, strict SSE error/truncation rejection, and automatic `/v1/completions` fallback on HTTP 400.

### Fixed

- Preserved warmed prefill scratch capacity across prefill CUDA Graph captures while honoring `UTQ_CUDA_PRE_CHUNK_SLOTS` bounds (≤ 65,520 slots).
- Enforced full-chunk fused fallback repeatability if a cuBLAS down-projection fails mid-chunk.
- Suppressed overlay-only guidance warnings during complete-mode `--local-checkpoint` finalization when assembling a finalized complete checkpoint.

---

## Python package `utq` [0.1.0] - 2026-12-21

### Initial release

- **Auxiliary quantization extensions (`nf4_ple_gs64`, `int8_gs64`, `nf4_mtp_gs64`, `docs/aux-quant.md`):**
  - **NF4 per-layer embeddings (`nf4_ple_gs64`):** 10.13 GiB vs 19.07 GiB FP8 / 38.15 GiB BF16 (-28.0 GiB vs BF16 PLE) for +0.00029–+0.00087 nats Multi-domain KL on the single 2026-12-20 teacher cache. Pinned in Linux host RAM with UVA CUDA gather (14.8–15.6 GiB total process RSS on `vllm:nightly`, ~22.1 GiB on `vllm:qwen4`) and resident in Apple Silicon unified memory (`UTQ_MLX_RESIDENT_PLE=auto|1|0`, zero-swap guard with `mmap` fallback).
  - **INT8 auxiliary projections (`int8_gs64`)** on hyper-connections and `linear_attn.out_proj` (-0.54 GiB pure text on disk).
    - On NVIDIA CUDA vLLM, hyper-connections stay packed by default (`UTQ_VLLM_INT8_HC=1`) and run through two fused INT8 CUDA decode kernels (`utq_hc_down_silu_int8`, `utq_hc_up_gate_mix_int8`; bitwise batch-invariant for 1–32 tokens, ~337 MiB VRAM saved). GDN `out_proj` promotes at load time (`UTQ_VLLM_INT8_GDN=0`) for full C=4/C=8 Tensor Core scaling.
    - Decode on physical GPUs: **248.0 tok/s** C=1 / **342.6** MTP-1 / **911.5** C=8 (260K KV / 138K MTP-1) on RTX 5090 (4.0bpw-19G); **246.4 / 346.4** (158K KV / 74K MTP-1) on RTX 5090 (4.7bpw-22G); **196.4** Full VLM (38.2K KV) on RTX 4090 (3.6bpw-18G); **208.5** LM-only (48.4K KV) on RTX 5080 (2.0bpw-12G); **238.3 tok/s** C=1 / **333.6** MTP-1 / 15.1K prefill on the 11.6K-token prompt on RTX PRO 6000. Simulated 24 GB / 32 GB caps on the workstation card are recorded separately in `docs/verification.md`.
    - On Apple Silicon oMLX, `int8_gs64` hyper-connections promote to MLX affine-8 `hc_fused` (103.1 tok/s M5 Max, 54.7 tok/s M4 Pro, 16/16 exact cold==warm prompt-cache parity).
  - **NF4 MTP drafter (`nf4_mtp_gs64`):** 0.43 GiB vs 1.60 GiB BF16 (-73% on disk), with 84.0%–87.5% MTP-1 acceptance on RTX 5090 in vLLM and 72.7% / 133.6 peak in oMLX.
  - **Closed-form FP64 scale refit** (`utq quantize` / `utq finalize`): -1.2% to -3.7% Multi-domain KL across 2.0–4.0 bpw with no change to the frozen `utq.v1` wire format.
- **Official F8_E4M3 FP8 PLE support (`utq finalize --ple-dir`, `utq verify`, `utq.mlx`, `utq.hf`, `utq.vllm`):** Preserves pure FP8 per-layer embedding shards byte-for-byte (19.07 GiB / 20.48 GB), extracts mixed-file tail shards (`model-utq-ple-fp8-tail.safetensors`), streams FP8 PLE in `utq.vllm` without BF16 host-RAM expansion, and memory-maps FP8 PLE on Apple Silicon MLX.
- **Single-grid K=2 CUDA decode and zero-spill multi-arch runtime (`kernels/cuda/`, `kernels/vllm/aux_quant_ops.cu`):** Single-grid mixed-expert K=2 MoE decode, vectorized `int8_fast` CUDA decode + `utq_aux_nf4` UVA gather, VRAM-adaptive chunked MoE prefill (`UTQ_CUDA_PRE_CHUNK_SLOTS`), exact-solo-order multi-token dense decode, deterministic Split-K, and sm_80/86/89/90/100/120 fatbins (0 warnings, 0 B spills, GLIBC ≤ 2.17).
- **Qwen4 deterministic replay (`libutq_selector2.so`):** Bundled CUDA sparse-attention selector for pinned vLLM `0.35.0rc1.dev1031+g5443de9e9` with > 4,608 active-block guard (validated stable fallback in default mode; fail-closed in opt-in `UTQ_VLLM_DETERMINISTIC_BATCH=1` fixed-width batch mode).
- **Apple Silicon Metal 3.2/4.0, oMLX, and MLX (`utq omlx serve`, `utq.mlx`, `utq mlx generate`, `utq mlx serve`):**
  - Process-local `utq omlx serve` wrapper pinned to oMLX 0.8.7: no `.pth` hooks, no disk edits, version-gated Ultra command-buffer defaults, and `UTQ_OMLX_FUSED`, `UTQ_OMLX_TRUST_DIR`, `UTQ_OMLX_RESIDENT_PLE`, `UTQ_MLX_DUAL_RATE` controls.
  - Fused dual-rate Metal kernels: `kernels/mlx/dual_rate.metal` decode across 3.0/3.5, 3.5/4.0, 4.0/4.5, and 4.5/5.0 bpw, plus wide 32-row `kernels/mlx/dual_prefill.metal` with parallel prefix-scan offsets and load-time both-bank and 257-row wide-prefill parity probes.
  - Guarded fused Gated-DeltaNet prework across all 30 linear-attention layers (2-row bit-exact probe on the first), traced residual/expert decode, per-shard load-time MLX cache flushing (0 MB additional swap verified on 48 GB M4 Pro), and memory-mapped lane-major Metal decode.
  - `mlx-vlm >= 0.8.5` and `mlx-lm >= 0.32.2` support (plus the `utq.mlx.qwen4.load_causal_dflash2` helper), disk-backed FP8 PLE streaming, `mx.distributed` TP ≥ 1, and identical C=1 greedy MTP / DFlash2 token parity.
- **vLLM and Hugging Face plugins (`utq.vllm`, `utq.hf`):**
  - Out-of-tree `vllm.general_plugins` integration with zero-flag auto-detection, `FULL_AND_PIECEWISE` CUDA Graphs (0 graph breaks), fused QKV/gate-up/Gated-DeltaNet projections, `UTQLinearMethod` `lm_head`, native `UTQEmbeddingMethod`, Official FP8 PLE pinned CPU path, and `complete` + `base_weights/` overlay support.
  - `utq.hf.load()` (`transformers >= 4.45`, `complete` & `base_weights/` overlays) and `utq.hf.register()` (`transformers >= 5.0` `AutoHfQuantizer`, `complete` only) with `UTQMoE`, `UTQLinear`, `UTQEmbedding`, sharded FP8 PLE scale handling, and `quantization_config` stamping.
- **Planner, calibration, and quantizers (`utq plan`, `utq calibrate`, `utq quantize`):**
  - Header-only greedy half-bit allocator (`--target-gib` / `--target-bpw` / `--targets`) with bounded local-swap refinement, proportional memory bars, and layer bpw sparklines.
  - Built-in 3-way `mix` calibration preset (`--dataset mix`: FineWeb-Edu + C4 + OASST1, pinned commit SHAs, SHA-256 verified cache), GPU-resident FP64 Hessian accumulation across `--scope {auto,experts,dense,all}`, and untied `lm_head` Hessian + diagonal Softmax Fisher capture (`--capture-lm-head-fisher`).
  - Apple Silicon MPS Hessian capture (`utq calibrate --hessians-only --device mps`, auto-selected on Macs), so calibrate, quantize, and finalize all run locally on a Mac.
  - Streaming CUDA (sm_80+, shipped encoder tag `ee1f8ecd311a`; Qwen4 0.1.0 scale-refit benchmark checkpoints recorded `9a943af0416e`; historical pre-refit uniform source-bank tag `c9ec9cbe07c6`) and Apple Silicon Metal 3.2/4 (`--device auto|cuda|metal`, shipped tag `metal_552a6ed66e88`) Viterbi quantizers with block-8 LDLQ, `--dense-bpw`, `--exclude-proj`, `--antithetic-mlp`, `--embed-bpw`/`--lm-head-bpw`, and content-bound `--shard-pool` hardlink reuse.
- **Stdlib CLI, evaluation, and packaging (`utq verify`, `inspect`, `card`, `eval`, `compare`, `codebooks`):**
  - 17-subcommand zero-dependency core CLI (exit codes 0/1/2/130), `--strict-align` / `--check-sha256` verification, unclamped FP64 Forward/Reverse KL evaluator (`utq.eval_report.v1` with `source_ple_encoding`, `runtime_ple_dtype`, `active_ple_dtype`, and `evaluation_identity` fingerprints), paired-document bootstrap comparison (`utq compare`, enforcing matching complete PLE/evaluation identities), HF model card generator (`utq card`), header-repack migration utility (`tools/repack_wire_names.py`), and `manylinux_2_28_x86_64`, `macosx_15_0_arm64`, and normalized sdist wheel builders (`scripts/build_wheels.sh`).
- **Qwen4-35B-A3B 6+1 public lineup and benchmark suite ([docs/benchmarks/qwen4-35b-a3b.md](docs/benchmarks/qwen4-35b-a3b.md)):**
  - Six `<Model>-UTQ-<bpw>-<N>G` public slots (2.0bpw-12G, 3.0bpw-16G, 3.6bpw-18G, 4.0bpw-19G, 4.7bpw-22G, 5.0bpw-23G; 21.5–33.1 GiB `.safetensors` weight files with NF4 PLE).
  - One power-user source repo, Qwen4-35B-A3B-UTQ-Sources: 7 SHA-pinned `s*`-refit uniform branches (2.0bpw–5.0bpw), `utq_index.json` with exact `base_components` and 12 embedded domain router profiles, 7 `utq_stats.json` sidecars, and portable slot `recipes/`.
  - Backed by single-teacher-cache blind confirmation (`max|Δteacher_nll| = 0.0` across all 36 CUDA-evaluated checkpoints; ≤ 0.00112 Panel / ≤ 0.00030 WT2 on the 3 MLX-evaluated oQh rows), strictly separated matched BF16 PLE and deployed NF4 PLE tables (including deployed 4-bit PLE head-to-head vs oMLX oQ4h-mtp), sealed 6-genre X_ood verification, live VLM image smokes, and final-wheel serving receipts across RTX 5090, RTX PRO 6000, RTX 4090, RTX 5080, M5 Ultra, M5 Max, and M4 Pro (plus earlier pre-release H100, A100, and RTX 3090 sweeps).
- **Filesystem safety note:** Output writers refuse symlinked directories (aside from standard macOS `/tmp`, `/var`, and `/etc` roots); pass physical output paths for `-o`, `--shard-pool`, `--save-hessians-dir`, and `--output-json` / `--output-md`.
