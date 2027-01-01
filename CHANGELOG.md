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

## Python package `utq` [0.3.2] - 2026-12-31

### Added

- Group-64 signed INT8 per-layer embedding quantization (`int8_ple_gs64`) via `--ple-quant int8_gs64` and `utq finalize --repackage-ple`, with support across packing, verification, evaluation provenance, Transformers, vLLM (`UTQInt8PLEMethod`), and MLX/oMLX loaders.
- Scaled Linux vLLM `UTQ_VLLM_PLE_MMAP=auto` host-RAM floors for `int8_ple_gs64` (`32 GiB` total / `25 GiB` available) while keeping `nf4_ple_gs64` defaults (`24 GiB` / `15 GiB`).
- Install-time oMLX telemetry fields (`shared_fused`, `hc_promoted`, `ple_mode`) recorded in `get_omlx_install_stats()` and logged at fusion activation.
- Prefill execution documentation in `README.md` and `docs/faq.md` covering independent `TILE_32x8` decoding, CUDA Tensor Core and cuBLAS workspace crossover, and Apple Silicon Metal 4 NAX prefill tiles.

### Fixed

- Bypassed target UTQ overlay, promoted `int8_gs64`, `nf4_mtp_gs64`, and weight-transform hooks in vLLM `DefaultModelLoader.get_all_weights` when loading external speculative draft models (such as DFlash2) without their own `quant_config`.

---

## Python package `utq` [0.3.1] - 2026-12-31

### Added

- Apple Silicon Metal 4 NAX prefill for `MultiRate` lane-major blocks from 4,096 routed slots (2–8 active buckets), with empty row-tile skipping on Metal 3.2 and parallel `BM=64` tile construction (`num_e <= 512`).
- Apple Silicon 4-way slot-grouped `MultiRate` decode (`UTQ_MLX_MOE_GROUP_DECODE=1` default; bit-exact with single-slot decode; one parallel grouping pass shared by all projections).
- Fused `MultiRate` (`K=2..8`) Qwen4 routing in `utq omlx serve` with `mlx-vlm` 0.8.5 compatibility (`Qwen4ExpSparseMoeBlock`, wrapped built-in resolver validation, and exact BF16 shared-expert and router parity), lazy switch fallback when host fusion is skipped, and cached `MultiRate` decode launches with live bucket and switch-bias binding checks.
- NVIDIA CUDA 4-way repeated-expert grouped MoE decode (`UTQ_CUDA_MOE_GROUP_DECODE=1` default for chunks of three or more tokens; 0-ULP, CUDA-Graph safe, 1–2 token chunks keep the low-register single-slot path).
- Empty-M warp-tile skip in NVIDIA CUDA BF16 Tensor Core MoE prefill.

### Changed

- Raised default `UTQ_MOE_PREFILL_THRESHOLD` from 8 to 33 in `utq.vllm` and `utq.hf` serving (keeping the `UTQ_PREFILL_THRESHOLD` fallback, core default 8, and `utq.v1` encoder-tag equivalence).
- Lowered default `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E` from 112 to 96 in `kernels/cuda/utq_cuda_runtime.cu` (preserving the environment override).
- Switched BF16 `utq.hf` `UTQMoE` forward calls to direct `moe_forward_dev_bf16_io` output at the original hidden width (enabling the cuBLAS long-prefill path when `slots >= E * 96` to match vLLM; set `UTQ_CUDA_MOE_PREFILL_CUBLAS=0` or deterministic-batch flags for bit-identical tiled evaluation; non-BF16 inputs and older runtimes keep the FP32 path).

### Fixed

- Sanitized local paths written into `joint_plan` and `utq_recipe.json` during `utq mix` and allowed `utq publish` to include `utq.recipe.v1` manifests.
- Eliminated the 384-byte local stack frame in `utq_moe_group_decode_kernel` by replacing per-call lambda captures in `utq_route_pair` with force-inlined functors (0 bytes stack frame across all seven CUDA SM targets; bitwise identical output).

---

## Python package `utq` [0.3.0] - 2026-12-30

### Added

- Feature-gated `rate_high` extension (`6.5–8.0 bpw`, `bpw_x2` `13..16`) for encoding, decoding, and shard mixing across CUDA, Metal, and MLX.
- Exact joint dense, embedding, `lm_head`, and routed MoE allocation under explicit GPU and host-RAM PLE budgets.
- Portable `utq.release.v1` checkpoint manifests for verifying assembled releases.
- Opt-in `--allow-cross-hessian` flag for mixing Hessian-calibrated sources with distinct `hessian_fingerprint` values while keeping default mixing fail-closed.
- `--config FILE` launches TOML jobs with CLI overrides. `utq plan` writes `utq.plan.v1` files in TOML or JSON,
  and `convert`, `quantize`, `calibrate` and `finalize` accept both formats.
- Roofline CUDA runtime upgrades isolate shared-expert scratch for vLLM CUDA Graphs, extend `launch_moe128` to uniform and mixed codebooks, align active decode byte estimates and planning profiles, and pin local expert hashes during index builds.
- Tile-aligned dense and vocabulary tensor parallelism (`TP >= 2`) for `utq.vllm` (column-parallel, row-parallel, QKV, merged projections, and padded partial-vocab embeddings/heads).
- Header-only checkpoint discovery (`utq discover`) and signed local remote-code approvals (`utq discover --approve-remote-code`) enforced across Transformers and MLX CLI loaders, including overlay bases and server backend pins.
- Vision linear weight quantization (`--vision-bpw`) with strict resume, provenance checks, and explicit text-only evaluation reporting.
- Multi-GPU `utq index tune --gpus-per-worker` candidate scoring across disjoint CUDA groups and optional trailing MTP layer exclusion.
- Document-buffered stacked MoE Hessian calibration (`UTQ_MOE_HESSIAN_FLUSH_DOCS`, `UTQ_MOE_HESSIAN_FLUSH_MIB`), VRAM-gated CUDA lookup-table placement (`UTQ_CALIBRATE_NO_PLACE_ON_GPU`), and same-backend shard-pool reuse.
- CPU-only Hugging Face Space for `utq plan` (`spaces/utq-plan/`, excluded from wheels and sdist).
- `utq index tune` compares local dense checkpoints or MoE mixes under a measured text-weight cap.
  It reuses teacher log probabilities and carrier templates, then optionally verifies the selected checkpoint.
- `utq calibrate` and `utq convert` add `--dataset diverse` with 1,664 text documents and 384 conversations across eight domains.
  Both commands render JSONL `messages` and optional `tools` with the source tokenizer and preserve tool calls in plain JSON when needed.
- Routed quantization records per-expert Hessian errors and traffic counts. Exact planning uses these counts by default and allows up to three tiers per layer.
- The balanced preset uses 128 warmup steps. The default expert shrinkage weight is 50.
- Hessian capture stops after the requested layers and saves routed accumulators one layer at a time. `--deterministic` fails on unsupported operations.
- Dense-only carriers pair with compatible expert shards and retain their full size in budget estimates.
- Corpus loading preserves JSONL records through snapshot links. Publication checks catch array-style credential keys and validate packed per-expert arrays.
- `utq publish` previews files locally and requires `--confirm` to upload. Repositories default to private.
  `utq reproduce` checks the conversion recipe, metadata, licenses and shard digests.
- `utq convert --tiers` shares calibration across budgets. `--source-format` validates FP8 and MXFP4 inputs,
  and `--low-disk` selects overlay packaging. Hub plans record the source repository and revision.
- `utq card` accepts `--gpu`, `--tok-s`, `--kv-context` and `--eval-report` for measured results.
- Teacher-cache reuse requires the zero-swap self-KL floor and validates logit postprocessing.
- [The vLLM image](docker/Dockerfile.vllm) pins the runtime and package versions.
  [The runtime matrix](docs/runtime-matrix.md) lists model families and supported runtimes.
- Linux x86_64 and aarch64 wheels bundle the CUDA encoder, runtime and selector. Native targets include
  GH200 and GB10. `utq doctor` detects shared memory on GB10 when `nvidia-smi` cannot report VRAM.
- `utq index plan` and per-expert mixing use exact byte accounting. Large MoE plans use a near-optimal
  Lagrangian solver. Small plans retain exact dynamic programming.
- CUDA fuses wide BF16 decode preparation and balances prefill strips. vLLM sizes dequantization
  workspace from the device L2 cache. `UTQ_CUDA_DEQUANT_WORKSPACE_MIB` accepts 8 to 256 MiB.
- MLX memory-maps Qwen4 FP8 PLE by default. With mlx-vlm 0.8.5, `UTQ_MLX_RESIDENT_PLE=1` keeps
  the table in unified memory and adds about 19 GiB to peak MLX allocation for Qwen4-35B-A3B.
- MLX checks activation support before sparse expert dispatch. oMLX checks fusion compatibility and
  falls back independently for unsupported operations.
- Budgeted conversion counts packed INT8 passthrough weights and scales. Router tracing keeps
  offloaded embedding tables on the host. Layer and projection planning without measured statistics
  reduces estimated distortion by a factor of four per extra bit per weight.
- **Fail-closed target coverage and fused dense support (`utq._core.target_coverage`, `utq.calibrate.coverage`):** Rejects incomplete target coverage before encoding across `plan`, `calibrate`, `quantize`, `convert`, `finalize`, and programmatic APIs, reporting exact missing or unrecognized tensor names. Adds intact fused dense matrix conversion (`self_attn.qkv_proj`, `mlp.gate_up_proj`) with explicit sign tags, whole-matrix `--exclude-proj` rules, and `--antithetic-mlp` conflict guards. Reconciles DeepSeek MLA projections across offline header discovery and live calibration, and validates GLM KDA and two-matrix MoE schemas.
- Stock vLLM and MLX runtimes can load supported split dense, fused dense, three-matrix MoE,
  hybrid GDN and PLE, and MLA MoE architectures. Qwen4-specific paths require `qwen4_moe` or `qwen4_exp`.
  `utq.hf.load` requires Transformers 4.45 or later. `utq.hf.register` requires Transformers 5.0 or later.
- `utq serve` accepts local NemoChonk checkpoints encoded with `--scope dense` when the runtime
  supports the source-format experts. Quantized two-matrix experts require TensorFold.
- **Generic CLI sizing, preflight, and integrated evaluation (`utq.cli.doctor_model`, `utq.cli.cmd_serve`, `utq.cli.convert_preflight`):** Replaces hardcoded Qwen4 defaults in `utq doctor` and `utq serve` with header-only sizing from `config.json`, `utq_config.json`, and safetensors headers across local paths and Hub repos (using the shared 128 MiB reader without a 128-shard cap). Adds conversion resource preflight with advisory downgrades for variable-precision flags, `--exclude-prefix`, same-mount shard pools/PLE, and non-16-bit sources, plus `utq convert --eval` with scale and softcap teacher logit reconstruction (`utq.eval.teacher_cache`, `utq.eval.scoring`).
- **Hugging Face model card metadata (`utq.card.render`):** Emits `library_name: utq` alongside `pipeline_tag: text-generation`, `base_model`, and `base_model_relation: quantized`.
- **Sequential auxiliary projection and head quantization (`utq.sequential.aux_embed`):** Extends `utq convert --mode sequential` to support `--embed-bpw`, `--lm-head-bpw`, `--dense-bpw`, `:lm_head=`, and `--capture-lm-head-fisher` / Hessian capture via GPU `lm_head` streaming (`utq calibrate --mode sequential` still rejects `--embed-bpw`, `--lm-head-bpw`, and `--capture-lm-head-fisher`), plus `--aux-sim` BF16 auxiliary simulation and multi-GPU deterministic seeding (`CUBLAS_WORKSPACE_CONFIG=:4096:8` restored on exit).
- **`--preset max`, decoupled gated PV-Tuning, and self-replaying plans:**
  - Added `--preset max` to `utq convert` (`block_ldl=8`, `warm_steps=128`, `--mode standard`, default `--max-docs 1568`, default `--pv-preset thorough`).
  - Decoupled `--pv-docs` (default 256), `--pv-discrete-scope`, and `--pv-top-experts` (default 16) from calibration `--max-docs`, with safe in-place PV staging (`.utq-pre-pv.*` / `.utq-pv-cand.*`), `--pv-skip-gate`, strict candidate verification, Stage-1/Stage-2 summary checks (no extra pre-PV end-to-end teacher pass is run automatically), and default preservation of `<output>.pre-pv` on promotion (`--keep-pre-pv` remains accepted as an explicit strict-destination option).
  - Emitted self-replaying `utq_plan.json` (`plan_format = "utq.plan.v2"`, compatible with `utq.plan.v1` readers) with header-only byte breakdowns (`decoder_bytes`, `non_ple_bytes`, `ple_bytes`, `total_bytes`), sanitized provenance, and live layer-type-aware ETA reporting (`utq.cli.eta_live`).
- **Finalize-level PLE repackaging (`--repackage-ple`):** Hardlink-based BF16, FP8, and NF4 PLE repackaging with atomic manifest updates and fail-closed guards against mixed non-donor shards and overlapping directories.
- **Optional `[gdn]` extra and model-aware Triton/FLA preflight checks:** Added Linux Python 3.10+ gated `pip install "utq[gdn]"` (`einops`, `fla-core`, `flash-linear-attention`) and pure-stdlib probing (`utq.cli.gdn_preflight`) surfaced in `utq doctor`, `utq convert`, and `utq tune run` without importing `fla` or aborting on broken optional installs.
- **FP8 prefill wiring in `utq.vllm` and opt-in `utq.hf` (`utq._core.cuda_fp8`):**
  - Exposes existing CUDA runtime FP8 E4M3 MoE (`UTQ_MOE_PREFILL_MODE=fp8|auto`, alongside `bf16` and `int8`) and cuBLASLt FP8 E4M3 dense prefill (`UTQ_DENSE_PREFILL_MODE=fp8|auto`, via `utq_cuda_load_dense_bundle_slices` and `utq_cuda_dense_linear_dev` for eager `m > 64`).
  - Defaults remain off (`VLLM_MOE_FP8_DEFAULT = False`, `VLLM_DENSE_FP8_DEFAULT = False`) because Qwen4 KL deltas exceeded the +0.001 nats default gate; `utq.hf` and `utq eval` stay on BF16 unless explicitly overridden.
  - `UTQ_VLLM_DETERMINISTIC_BATCH=1`, `VLLM_BATCH_INVARIANT=1`, and `UTQ_CUDA_DENSE_FP8=0` force BF16 for both MoE and dense prefill, overriding explicit `fp8` and mode `4`.
  - Adds `warm_decode_scratch` preparation and logged post-capture dense stream-mismatch fallback to BF16.

### Verified hardware results

- **Multi-family internal architecture and runtime validation (validation checkpoints encoded at `0a854a541a89`, one 96 GB Blackwell Max-Q GPU, full CUDA Graphs, one request, `max_model_len=2048`; not `0.3.0` model drops).**
  - Qwen3-8B (split dense, 4.0 bpw, 5.57 GiB): WikiText-2 KL 0.0305, Top-1 93.20%, vLLM 0.15.1 decode 164.2 tok/s, MLX and `utq.hf` verified.
  - Phi-4 (14B fused dense, 4.0 bpw, 8.28 GiB): WikiText-2 KL 0.0363, Top-1 91.70%, vLLM 0.15.1 decode 82.3 tok/s, MLX and `utq.hf` verified.
  - Qwen3-Coder-30B-A3B (3-matrix MoE, 4.0 bpw, 15.20 GiB): WikiText-2 KL 0.0245, Top-1 93.77%, vLLM 0.15.1 decode 214.3 tok/s, MLX and `utq.hf` verified.
  - Muse-Glimmer-1.5-30B (30B dense, 5.0 bpw, 23.28 GiB): WikiText-2 FP64 KL 0.006647 ([0.006379, 0.006935]), Top-1 96.872%, confident flips 0.0044% (2/45,773), ΔPPL +0.42% (6.7142 → 6.7421), vLLM 0.35.0 nightly decode 51.34 tok/s, MLX verified.
  - Muse-Glimmer-1.5-30B (30B dense, 4.75 bpw, 22.55 GiB): WikiText-2 FP64 KL 0.010188 ([0.009784, 0.010620]), Top-1 96.200%, confident flips 0.0087% (4/45,773), ΔPPL +0.84% (6.7142 → 6.7704).

- **RTX PRO 6000 (sm_120) FP8 vs BF16+cuBLAS op-layer & CUDA-Graph check (`utq.vllm` custom ops over frozen `libutq_cuda_runtime.so`, vLLM 0.35.0rc1.dev1031+g5443de9e9, torch 2.14.0+cu132, Qwen4-35B-A3B `utq.v1` tensors; op-layer check only; no end-to-end Qwen4 serving run in this environment):**
  - MoE `L000` (`per_expert_bpw`, E=256, H=2048, I=512, topk=8): `m=1` 0.0457 ms BF16 vs 0.0462 ms FP8 (CUDA Graph `m=1` replay diff `0.0`, `fp8_moe_warmed=true`); `m=128` 0.6000 → 0.5058 ms (1.19×); `m=2900` 2.1818 → 1.3322 ms (1.64×); `m=11600` 7.0076 → 4.7180 ms (1.49×).
  - Dense (`dense_fused_forward_bf16`, 240/240 eager FP8 calls, 0 errors): `L0.in_proj_qkv` `m=128` 0.0557 → 0.0446 ms (1.25×), `m=2900` 0.3664 → 0.2745 ms (1.33×), `m=11600` 1.3350 → 1.0472 ms (1.27×); `L3.q_proj` `m=2900` 0.3664 → 0.2734 ms (1.34×), `m=11600` 1.3361 → 1.0483 ms (1.27×). Smaller `shared_expert` projections (`L0.shared.gate`, `L0.shared.down`) were faster at `m=128` (1.20–1.27×) but slower at `m=2900`/`11600` (e.g. 0.0512 → 0.0599 ms, 0.1232 → 0.1661 ms).
  - Post-CUDA-Graph-capture fallback and deterministic override: after capturing `m=1` on a non-default stream, default-stream eager `m=2900` caught 1 stream-mismatch error, permanently blocked FP8 on that stream (0 errors on call 2), and matched BF16 (`max_abs_diff=0.0`). `UTQ_VLLM_DETERMINISTIC_BATCH=1` forces BF16 for both MoE and dense prefill.
- **Qwen4 FP8 vs BF16 KL gate (`utq.hf`, RTX PRO 6000, `bf16_bf16` repeat `max_abs_diff=0.000000`, 0 NaNs):** across the 28 pure non-chat raw `fast_core` rows (`canary_legal`, `canary_literary`, `canary_scientific`, `prose`), `bf16_bf16` averaged 0.083417 nats vs `fp8_bf16` 0.086376 (+0.002959 nats; `KL(bf16 || fp8)` 0.043–0.065), `bf16_fp8` 0.095994 (+0.012577 nats; `KL(bf16 || fp8)` 0.053–0.071), and `fp8_fp8` 0.103183 (+0.019766 nats; `KL(bf16 || fp8)` 0.055–0.089). Both default flags remain `False`.
- **Apple M5 Ultra MLX parity & microbench (0.00 MB swap, `lane_major` default, Metal 4 NAX):** 4096×4096 4 bpw `M=1` decode `lane_major` vs `canonical` `max_abs_diff=0.000000e+00`, pipelined 75.9 µs/op (110.5 GB/s); `M=128` NAX prefill 0.42 ms/op (10.3 TF/s, `max_abs_diff=0.000000e+00`); `M=1024` NAX prefill 0.87 ms/op (39.4 TF/s).
- **Multi-GPU `TP >= 2` scope and live serving verification:** Live `vllm/vllm-openai:nightly-x86_64` (`v0.35.0rc1.dev1031+g5443de9e9`, full CUDA Graphs, `max_model_len=4096`, `temperature=0`, 64-token greedy completions, 0 NaNs) passed on the `7d7684ce` Linux CUDA wheel (`c05597651ee3` / source `185d710a87e2`) on NVIDIA RTX PRO 6000 Blackwell Max-Q:
  - `TP=1`: `Qwen4-35B-A3B` (`4.0 bpw`, `--language-model-only`) — 241.96 / 266.99 tok/s (7s graph capture, 618,496 KV tokens).
  - `TP=2` (2 GPUs): `Qwen3-8B` (`4.0 bpw`, split dense) — 229.14 / 242.15 tok/s (15s graph capture, 1,014,784 KV tokens); `Qwen3-Coder-30B-A3B` (`4.0 bpw`, 3-matrix MoE) — 162.58 / 248.62 tok/s (16s graph capture, 1,386,496 KV tokens).
  - Live multi-GPU serving of large MLA/hybrid MoE models (such as GLM-5.3-Flash) remains unverified until dedicated multi-GPU model drops complete.

### Changed

- **PV-Tuning output path:** `--pv-tune` now promotes the tuned checkpoint into `-o` and keeps the original in `<output>.pre-pv`. Version 0.2.0 wrote `<output>-pv`.
- **Sequential seeds:** `--mode sequential --deterministic` derives a distinct seed per layer, so output differs from 0.2.0.
- Resume and `--shard-pool` require an exact encoder tag match. Finalization and mixing accept equivalent
  tags within a backend. Release wheels and the source distribution register both Linux binary tags.
  The macOS wheel also registers its Metal binary tag.
- **Sequential safety hardening and preset defaults (`utq.sequential`, `utq.cli`):**
  - All presets (`fast`, `balanced`, `quality`, and `max`) now default to `--mode standard`, enabling multi-GPU encoding, `--hessian-dir`, and `--shard-pool`.
  - `--mode sequential` remains available as an experimental opt-in with safe damped defaults (`alpha=0.25`, `alpha_gdn=0.15`, `lambda_rel=0.05` decoupled from `--hessian-damping`, K-scaled hit gate `max(n0, 8*K)`, and per-expert `max_step_rel=0.15` trust-region cap).
  - Honors `pool_moe_c=False` instead of hard-coded pooling, wires `is_gdn` and `weight_by_routing`, enforces a 1.5× MSE guard on `cross_gram` scale refit, and populates `LayerDiagnostics` telemetry with a low-hit warning.
- **PV-Tuning throughput (`utq.pv_tuning`):**
  - Micro-batched captured decoder-layer kwargs (`position_embeddings`, `attention_mask`, `ple_input_ids`, `conv_mask`), warmed the shared memmap BF16 PLE ID cache (`max_rows=524288`, safe fallback on out-of-range IDs), and reused the native encoder handle across layers.
  - Packed mixed-length PV corpus sequences into uniform token-length windows to avoid singleton micro-batches.
  - Pre-collated GPU-resident block-wise PV-Tuning chunks bounded by live free CUDA VRAM (including collated tensor kwargs) and kept native teacher output dtype.
  - Accumulated block-wise MoE gradients on GPU when the training chunk cache is active and vectorized expert norm ranking.

### Fixed

- **Live VRAM micro-batch clamping and cleanup (`utq.pv_tuning`):** Prevented eval and train micro-batch boosting from overriding explicit `--s1-micro-batch` values below 4 or exceeding live free VRAM, reported the real effective batch size in logs and summaries, initialized `prepared_map` before the `try` block so baseline failures release cached tensors, and treated non-`None` tensor `cache` kwargs as unbatchable.
- **Sequential planning and passthrough tags:** Excluded `linear_attn.out_proj` in sequential budget planning (`utq.allocate.dense_pin`), isolated automatic PLE handling, allowed upstream safetensors format tags on verbatim passthrough shards, and resolved trunk post-layer mixer/norm modules via `layer_pfx` for GPU `lm_head` capture.
- **Documentation wording:** Updated attribution wording in `THIRD_PARTY_NOTICES.md`, `python/utq/allocate/vram_budget.py`, and the model-card generator (`python/utq/card/render.py`).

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
  - Qwen4-35B-A3B 10-domain QuantMark v1.0 `fast_core` (`deployed_nf4_ple`): **8 GB (7.825 GiB decoder)** 76.55% (0.267258 KL, +2.81 pts, 3-way PROMOTE, 10/10 domains improved), **12 GB (11.833 GiB decoder)** 90.75% (0.097074 KL, +0.48 pts, 3-way PROMOTE, 10/10 domains improved), and **16 GB (15.853 GiB decoder)** 94.95% (0.051792 KL, pre-PV joint mix retained by the strict 3-way gate).
  - Apple M5 Ultra Metal 4 verification (up to 642 GB/s lane-major decode, +82.8% vs v1, 94.8 TF/s NAX-64) and CUDA sm_80/sm_86/sm_89/sm_90/sm_100/sm_120a zero-spill native verification.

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
