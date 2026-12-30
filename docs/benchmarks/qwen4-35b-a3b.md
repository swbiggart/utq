# Qwen4-35B-A3B measurements

**Measurement scope**

- **What is scored:** the 6-slot public lineup (`<Model>-UTQ-<bpw>-<N>G` with `nf4_ple_gs64`, `int8_gs64`, `nf4_mtp_gs64`, and FP64 scale refit) plus Qwen4-35B-A3B-UTQ-Sources (encoded with scale-refit CUDA tag `9a943af0416e` — identical quantizer math to the shipped 0.1.0 tags `ee1f8ecd311a` / `metal_552a6ed66e88`, which add Apple Silicon MPS calibration; historical pre-refit uniform source-bank tag `c9ec9cbe07c6`).
- **One teacher cache:** all quality tables use the final UTQ 0.1.0 single teacher cache (2026-12-20). Teacher NLL is identical (`max|Δteacher_nll| = 0.000e+00`) across all 36 CUDA-evaluated checkpoints; the 3 MLX-evaluated oQh rows share `panel_sha256` and token sequences, with cross-backend `max|Δteacher_nll| <= 0.00112` Panel / ≤ 0.00030 WT2.
- **Sizes:** every size axis and column uses **integer pure-text tensor bytes** (excluding PLE, vision, MTP, and container headers or padding in every format).
- **PLE tracks:** matched-control BF16 per-layer embedding (PLE) scores and deployed group-64 NF4 PLE (`nf4_ple_gs64`) scores appear in separate sections, never in one column.
- **Serving:** each throughput table names its exact build (vLLM on NVIDIA CUDA; `utq omlx serve` or standalone `utq.mlx` on Apple Silicon).

The chart shows single-cache multi-domain results across all **39** scored checkpoints: UTQ 0.1.0 uniform (K=1) and per-expert (K=2), EXL3, Unsloth GGUF, QUASAR-QAT, TFQ\* (6 tiers, `ashhart/TFQ`, Apache-2.0) and FITQ\* (2 tiers) — both marked \* because they are scored weight-only with BF16 activations (native TensorFold and FITQ use INT8 activations) — oMLX (oQ2.5h, oQ3h, oQ4h, oQ4e), NVIDIA NVFP4, and the Official FP8 reference under the matched BF16 PLE control. Each point plots measured pure text tensor size against mean unclamped FP64 forward KL in nats (lower KL is closer to the BF16 teacher). **UTQ sits on the Multi-domain KL frontier ahead of EXL3, GGUF, NVFP4, and MLX across the sampled 3.0–4.7 bpw tiers** (see the equal-or-smaller and slightly-smaller paired tables below for exact pure-text byte deltas). TFQ\* leads raw weight-only BF16-activation KL via sequential calibration and Q8 dense layers, while UTQ runs natively in vLLM, `utq omlx serve`, and CPU `utq mix` from one `.safetensors` format. Distribution fidelity does not directly measure downstream task accuracy; that needs separate task evaluations.

![Qwen4-35B-A3B Multi-domain KL against pure text core size](img/qwen4-35b-a3b-multi-domain.svg)

[Checkpoint data](qwen4-35b-a3b-checkpoint-data.csv) · [Paired intervals](qwen4-35b-a3b-paired-gaps.csv) · [Throughput data](qwen4-35b-a3b-throughput.csv)

[Reproduce the 3.0 comparison on CPU](../reproducibility.md) · [Choose a checkpoint](../hardware-guide.md) · [FAQ](../faq.md)

## Public 6+1 release layout and weight sizes

The UTQ 0.1.0 Qwen4-35B-A3B release uses `<Model>-UTQ-<bpw>-<N>G` (`<N>G` is a **nominal** GPU-resident non-PLE payload label paired with exact measured tensor bytes: 11.40→12G, 15.29→16G, 17.48→18G, 19.04→19G, 21.88→22G, 22.92→23G) and publishes **6 primary public checkpoints** — selecting the best verified K=1 uniform or K=2 per-expert checkpoint per hardware envelope — plus **1 power-user source bank** ([`swbiggart/Qwen4-35B-A3B-UTQ-Sources`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources)).

Every published checkpoint ships with closed-form FP64 scale refit, **group-64 INT8 auxiliary projections (`int8_gs64`)** on hyper-connections and `linear_attn.out_proj` (-0.54 GiB pure text on disk; on CUDA `utq.vllm`, hyper-connections stay packed via fused INT8 CUDA decode kernels by default `UTQ_VLLM_INT8_HC=1` while GDN `out_proj` promotes at load time `UTQ_VLLM_INT8_GDN=0`), **group-64 NF4 MTP drafter (`nf4_mtp_gs64`, 0.43 GiB vs 1.60 GiB BF16)**, and **group-64 NF4 per-layer embeddings (`nf4_ple_gs64`, 10.13 GiB — saving -28.0 GiB vs BF16 PLE and -8.94 GiB vs FP8 PLE)**. Total `.safetensors` weight files drop **-10.65 GiB** across every slot (21.54–33.05 GiB; JSON/tokenizer metadata adds ~15 MiB, e.g. 29.17 GiB weights / 29.19 GiB total directory for 4.0bpw-19G), active GPU payload drops **-1.71 GiB**, and Linux vLLM host RSS drops from ~38.7 GiB to **14.8–15.6 GiB** on `vllm:nightly` (~22.1 GiB on `vllm:qwen4`). On physical GPUs: RTX 5080 (16 GB) runs 2.0bpw-12G LM-only with **48.4K KV**, RTX 4090 (24 GB) runs 3.6bpw-18G Full VLM with **38.2K KV**, and RTX 5090 (32 GB) runs 4.0bpw-19G Full VLM with **260K KV** (138K MTP-1) and 4.7bpw-22G Full VLM with **158K KV** (74K MTP-1). (Workstation RTX PRO 6000 simulated 24 GB / 32 GB VRAM caps are labeled separately in [verification.md](../verification.md).)

> **NVIDIA CUDA VRAM:** `<N>G` is a nominal GPU-resident non-PLE payload label (19.04 GiB → 19G) — add 2–8 GiB for KV cache (18G → 24 GB GPU Full VLM, 19G → 24 GB LM-only or 32 GB Full VLM, 22G → 32 GB GPU Full VLM).
>
> **Apple Silicon unified memory:** allow ~20–25% macOS/shared headroom (18G–19G → 36–48 GB, 22G → 48–64 GB). On Macs with ≥ 48 GB unified memory and 0 MB swap, `UTQ_MLX_RESIDENT_PLE=auto` keeps the 10.13 GiB NF4 PLE fused in unified memory (23.3 GiB total RSS on M5 Max for 4.0bpw-19G); tighter Macs automatically fall back to `mmap` with 0 MB added swap.

### 6 primary public checkpoints (`nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`)

| Hugging Face repo (`swbiggart/...`) | Kind (dense bpw) | Pure text (GiB) | Non-PLE payload with vision + MTP (GiB) | Weight files with NF4 PLE (GiB) | NVIDIA CUDA fit | Apple Silicon unified memory fit | Multi-domain KL *(BF16 / NF4 PLE)* | WikiText-2 KL *(BF16 / NF4 PLE)* | Sealed X_ood *(NF4 PLE)* |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| [Qwen4-35B-A3B-UTQ-2.0bpw-12G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G) | Uniform K=1 (4.0) | 10.14 | 11.40 | 21.54 | **16 GB** (RTX 5080, LM-only, 48K KV) | 16–24 GB unified | 0.06719 / 0.06788 | 0.24445 / 0.24619 | 16 GB floor |
| [Qwen4-35B-A3B-UTQ-3.0bpw-16G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.0bpw-16G) | Uniform K=1 (5.0) | 14.03 | 15.29 | 25.42 | 24 GB *(max KV)* | 24–32 GB unified | 0.02451 / 0.02479 | 0.09633 / 0.09908 | Fallback (K=1) |
| [Qwen4-35B-A3B-UTQ-3.6bpw-18G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.6bpw-18G) | Per-expert K=2 (3.59, 5.0) | 16.22 | 17.48 | 27.62 | **24 GB** (RTX 4090, Full VLM, 38K KV) | 32–48 GB (M4 Pro 48 GB) | 0.01605 / 0.01692 | 0.06094 / 0.06447 | 0.06432 *(gate PASS on BF16 PLE)* |
| [Qwen4-35B-A3B-UTQ-4.0bpw-19G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G) | Per-expert K=2 (4.00, 5.0) | 17.78 | 19.04 | 29.17 | **32 GB** (RTX 5090, 260K KV / 138K MTP-1) · 24 GB *(LM-only)* | **36–48 GB** (M4 Pro) / 64–128 GB (M5 Max) | 0.01315 / 0.01370 | 0.04848 / 0.05257 | 0.05186 *(gate PASS on BF16 PLE)* |
| [Qwen4-35B-A3B-UTQ-4.7bpw-22G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.7bpw-22G) | Per-expert K=2 (4.72, 6.0) | 20.62 | 21.88 | 32.02 | **32 GB** (RTX 5090, 158K KV / 74K MTP-1) | **48–64 GB** (M4/M5 Max 64 GB) | 0.01010 / 0.01059 | 0.03508 / 0.04025 | 0.03795 *(gate PASS on BF16 PLE)* |
| [Qwen4-35B-A3B-UTQ-5.0bpw-23G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-5.0bpw-23G) | Uniform K=1 (6.0) | 21.66 | 22.92 | 33.05 | 32 GB+ (RTX 5090 / 48–96 GB) | 48–64+ GB unified | **0.00968** / 0.01015 | 0.03370 / 0.03883 | Ceiling anchor |

### Deployed 4-bit PLE head-to-head vs oMLX oQ4h-mtp (2026-12-20 single frozen teacher cache)

Comparing deployed 4-bit PLE checkpoints directly on the identical 2026-12-20 frozen BF16 teacher cache (`teacher_ppl = 2.0974392` Panel, 7.5577278 WT2, 10,000-replicate paired-document bootstrap, `seed=20261215`, positive % favors UTQ; UTQ scored on CUDA with `max|Δteacher_nll| = 0.0`, oQ4h-mtp scored on MLX on identical token sequences and `panel_sha256` with cross-backend `max|Δteacher_nll| <= 0.00112` Panel / ≤ 0.00030 WT2):

| Checkpoint *(deployed 4-bit PLE)* | Active non-PLE (GiB) | Weight files (GiB) | Multi-domain KL (Top-1) | Panel KL vs oQ4h-mtp [95% CI] | WikiText-2 KL (Top-1) | WT2 KL vs oQ4h-mtp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| oMLX oQ4h-mtp (`Jundot/Qwen4-35B-A3B-oQ4h-mtp`) | 20.87 | 32.79 | 0.014650 (96.76%) | baseline | 0.051881 (90.67%) | baseline |
| **UTQ 4.0bpw-19G** (K=2, -3.62 GiB smaller disk) | **19.04** | **29.17** | **0.013699** (96.98%) | **+6.50%** [+3.33, +9.49] | 0.052566 (90.95%) | -1.32% [-2.97, +0.28] *(tie)* |
| UTQ 4.5bpw (Sources, +0.8% active, -1.61 GiB disk) | 21.04 | 31.18 | **0.011130** (97.32%) | **+24.03%** [+21.32, +26.62] | **0.042959** (91.74%) | **+17.20%** [+15.86, +18.52] |
| **UTQ 4.7bpw-22G** (K=2, -0.77 GiB smaller disk) | 21.88 | **32.02** | **0.010591** (97.41%) | **+27.71%** [+25.13, +30.17] | **0.040251** (92.03%) | **+22.42%** [+21.22, +23.60] |
| **UTQ 5.0bpw-23G** (K=1, +0.26 GiB disk) | 22.92 | 33.05 | **0.010154** (97.44%) | **+30.69%** [+27.99, +33.18] | **0.038826** (92.22%) | **+25.16%** [+23.87, +26.43] |

Across all 7 slots on the 2026-12-20 single teacher cache, replacing BF16 PLE (38.15 GiB) with group-64 NF4 PLE (10.13 GiB) moves Multi-domain KL by only **+0.000287 to +0.000869 nats** while saving **28.0 GiB** vs BF16 PLE (8.94 GiB vs FP8 PLE).

### Power-user source bank (`swbiggart/Qwen4-35B-A3B-UTQ-Sources`)

All 7 compatible 1,516-document consensus uniform source tiers (2.0bpw through 5.0bpw, identical `compat_fingerprint = d0835078ec742eb2643d63f56e6f648ce435cdb2f1cd2e301fff1e4b777da7a6`, FP64 scale-refit `s*` branches) live as **7 named Git branches** at repo root inside [`swbiggart/Qwen4-35B-A3B-UTQ-Sources`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources), pinned by 40-char commit SHA in `utq_index.json` on `main` so remote `utq mix` fetches only required expert byte ranges via coalesced HTTP `Range`. The `main` branch ships `utq_index.json` (containing exact `base_components` fixed resident bytes and all **12 embedded domain router profiles**: `code`, `math`, `tools`, `multilingual`, `thinking`, `long_context`, `prose`, `chat`, `structured`, `instruction`, `edu`, `arxiv`), all 7 `utq_stats.json` sidecars, and portable reference `recipes/` for the 3 published K=2 slots. Raw FP64 Hessians (~344 GiB) stay off HF.

*Pre-NF4 uniform source baseline footprints & KL (before `int8_gs64` aux projections, `nf4_mtp_gs64`, and `nf4_ple_gs64` packaging; see the 6-slot table above for shipped -12G..-23G sizes and post-refit KL):*

| Source branch (`UTQ-Sources@<branch>`) | Dense bpw | Pre-NF4 effective text bpw | Pre-NF4 pure text (GiB) | Pre-NF4 non-PLE (GiB) | Pre-NF4 disk w/ FP8 PLE (GiB) | Pre-refit WT2 KL (BF16 PLE) | Pre-refit Panel KL (BF16 PLE) | Shipped 0.1.0 slot |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2.0bpw | 4.0 | 2.618 | 10.68 | 13.11 | 32.19 | 0.24663 | 0.06982 | UTQ-2.0bpw-12G |
| 2.5bpw | 4.5 | 3.094 | 12.62 | 15.05 | 34.13 | 0.14819 | 0.04034 | Source branch |
| 3.0bpw | 5.0 | 3.571 | 14.56 | 17.00 | 36.08 | 0.09552 | 0.02532 | UTQ-3.0bpw-16G |
| 3.5bpw | 5.0 | 4.030 | 16.44 | 18.87 | 37.95 | 0.06667 | 0.01814 | Source branch |
| 4.0bpw | 5.0 | 4.490 | 18.31 | 20.75 | 39.83 | 0.04909 | 0.01370 | Source branch |
| 4.5bpw | 6.0 | 4.982 | 20.32 | 22.75 | 41.83 | 0.03775 | 0.01062 | Source branch |
| 5.0bpw | 6.0 | 5.442 | 22.20 | 24.63 | 43.71 | 0.03257 | 0.00943 | UTQ-5.0bpw-23G |

The **Pure text** column excludes PLE, vision (0.83 GiB), MTP, and container headers/padding. For the deployed 0.1.0 public checkpoints (2.0bpw-12G through 5.0bpw-23G), **Non-PLE payload** adds vision (0.83 GiB) and NF4 MTP (0.43 GiB = +1.26 GiB), and **Weight files w/ NF4 PLE** adds the 10.13 GiB group-64 NF4 PLE shards (21.54–33.05 GiB; JSON/tokenizer metadata adds ~15 MiB). On Linux, `utq.vllm` pins NF4 PLE in host RAM with UVA zero-copy GPU gather (~14.8–15.6 GiB total process RSS on `vllm:nightly`, ~22.1 GiB on `vllm:qwen4`); on Apple Silicon, `UTQ_MLX_RESIDENT_PLE=auto` keeps NF4 PLE fused in unified memory when safe (0 MB swap) or streams from disk via `mmap`.

## Distribution fidelity — matched control (BF16 PLE)

### Evaluation protocol

- **Unclamped FP64 KL divergence:** IEEE-754 float64 `KL(P_BF16 || Q_quant)` over the full vocabulary against unmodified `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`), with symmetric FP32 `lm_head` promotion, `--no-thinking` (`enable_thinking=False`), identical lossless BF16 per-layer embeddings (38.15 GiB), single-teacher cache invariant verified at `max|Δteacher_nll| = 0.000e+00` across all 36 CUDA-evaluated checkpoints (0 negative KL tokens and 0 NaN/Inf across all arms; the 3 MLX-evaluated oQ2.5h/oQ3h/oQ4h rows ran on identical token sequences and `panel_sha256` with observed cross-backend `max|Δteacher_nll| = 0.001117` Panel / 0.000296 WT2), and 10,000-replicate paired-document bootstrap intervals (`seed=20261215`).
  - **WikiText-2:** 580 documents, 147,900 scored tokens (`panel_sha256=7952b062817620ac99b47296dc945942b55068d0e85baf1f95f300c7ad1480ef`, BF16 teacher PPL 7.5577).
  - **Multi-Domain:** 360 documents (90 each in `code` 47,047 tok, `math` 61,582 tok, `tool_calling_json` 40,494 tok, `multi_turn_chat` 104,470 tok), 253,593 scored tokens (`panel_sha256=e86d5ee541b90c9055e8861895be37fd6c82d3323ad7b15b30a589c67378916a`, BF16 teacher PPL 2.0974) — **401,493 total scored tokens**.
  - **Sealed X_ood (6 truly unseen genres):** 240 held-out documents (40 each across `caselaw`, `gutenberg`, `pubmed`, `uk_hansard`, `unseen_code`, `unseen_langs`), held strictly blind from calibration and router tracing. Historical pre-NF4 BF16-PLE slot promotion used the BF16-PLE X_ood cache (`teacher_ppl = 5.4310`); deployed `nf4_ple_gs64` OOD validation ran on the refreshed X_ood cache (`panel_sha256=9579c09c…`, 122,640 scored tokens, `teacher_ppl = 6.4450`, reported separately below).
- **Pure-text byte accounting & scoring methodology:** Every row in the table, CSV, and both Pareto charts below uses exact integer **pure text tensor bytes** (`text_core_bytes`, excluding PLE, vision, MTP, and file headers/padding). All 36 CUDA-evaluated rows share `max|Δteacher_nll| = 0.0` on the single teacher cache; the 3 MLX-evaluated oQh rows (oQ2.5h, oQ3h, oQ4h) match `panel_sha256` and token counts exactly with cross-backend `max|Δteacher_nll| <= 0.00112` Panel / ≤ 0.00030 WT2. Competitor checkpoints (EXL3, Unsloth GGUF, QUASAR-QAT, TFQ\*, FITQ\*, oMLX oQ4e-mtp, NVIDIA NVFP4, Official FP8) were scored by dequantizing weights to BF16 in the CUDA reference evaluator (\*TFQ & \*FITQ were decoded weight-only with BF16 activations, generous relative to native INT8 activations), whereas UTQ ran end-to-end through its native CUDA runtime.

![Qwen4-35B-A3B WikiText-2 KL against pure text core size](img/qwen4-35b-a3b-wikitext-2.svg)

*PLE dtype: matched lossless BF16 PLE across all 39 rows below (2026-12-20 single teacher cache: `max|Δteacher_nll| = 0.000e+00` across all 36 CUDA-evaluated rows; ≤ 0.00112 Panel / ≤ 0.00030 WT2 across the 3 MLX-evaluated oQh rows), sorted strictly by integer pure-text tensor bytes (`Effective text bpw = pure_text_bytes × 8 / 35,037,817,856`). \*TFQ & FITQ decoded weight-only with BF16 activations (native TensorFold & FITQ runtimes use INT8 activations).*

| Checkpoint | Pure text (GiB) | Effective text bpw | WikiText-2 KL (BF16 PLE) | Multi-domain KL (BF16 PLE) | Panel Top-1 |
|---|---:|---:|---:|---:|---:|
| EXL3 2.17 | 9.9030 | 2.428 | 0.28815 | 0.09077 | 91.07% |
| **UTQ 2.0bpw-12G** (K=1) | **10.1437** | **2.487** | **0.24445** | **0.06719** | **92.79%** |
| TFQ 2.00* | 10.4319 | 2.557 | 0.21079 | 0.05983 | 93.42% |
| QUASAR-QAT IQ2_XXS | 10.5658 | 2.590 | 0.23890 | 0.07453 | 92.09% |
| Unsloth UD-IQ2_XXS | 10.5973 | 2.598 | 0.22530 | 0.06521 | 92.64% |
| EXL3 2.65 | 11.8372 | 2.902 | 0.16587 | 0.05014 | 93.65% |
| TFQ 2.50* | 12.3069 | 3.017 | 0.13078 | 0.03520 | 95.00% |
| QUASAR-QAT Q2_K_XL | 12.5597 | 3.079 | 0.15806 | 0.04630 | 93.85% |
| Unsloth UD-IQ2_S | 12.5936 | 3.087 | 0.14981 | 0.04277 | 94.23% |
| oMLX oQ2.5h-mtp | 12.7396 | 3.123 | 0.15272 | 0.04056 | 94.57% |
| EXL3 3.17 | 13.8773 | 3.402 | 0.10590 | 0.03257 | 94.93% |
| FITQ 3.20* | 13.9217 | 3.413 | 0.12330 | 0.02604 | 95.57% |
| **UTQ 3.0bpw-16G** (K=1) | **14.0280** | **3.439** | **0.09633** | **0.02451** | **95.88%** |
| TFQ 3.00* | 14.1819 | 3.477 | 0.08112 | 0.02169 | 96.22% |
| Unsloth UD-Q2_K_XL | 14.5880 | 3.576 | 0.10680 | 0.02941 | 95.21% |
| Unsloth UD-IQ3_XXS | 15.5691 | 3.817 | 0.08580 | 0.02571 | 95.57% |
| oMLX oQ3h-mtp | 15.6210 | 3.830 | 0.08167 | 0.02272 | 96.04% |
| EXL3 3.65 | 15.8115 | 3.876 | 0.06858 | 0.02019 | 96.16% |
| **UTQ 3.6bpw-18G** (K=2) | **16.2246** | **3.978** | **0.06094** | **0.01605** | **96.66%** |
| TFQ 3.55* | 16.2445 | 3.983 | 0.05380 | 0.01526 | 96.86% |
| QUASAR-QAT Q3_K_XL | 17.5428 | 4.301 | 0.06364 | 0.01861 | 96.28% |
| Unsloth UD-Q3_K_XL | 17.5675 | 4.307 | 0.06220 | 0.01866 | 96.35% |
| **UTQ 4.0bpw-19G** (K=2) | **17.7779** | **4.358** | **0.04848** | **0.01315** | **96.99%** |
| EXL3 4.17 | 17.8516 | 4.377 | 0.04960 | 0.01473 | 96.76% |
| TFQ 4.05* | 18.1195 | 4.442 | 0.04132 | 0.01156 | 97.27% |
| Unsloth UD-IQ4_XS | 18.5439 | 4.546 | 0.05862 | 0.01669 | 96.63% |
| oMLX oQ4h-mtp | 19.5587 | 4.795 | 0.04910 | 0.01420 | 96.85% |
| oMLX oQ4e-mtp | 19.5685 | 4.797 | 0.05929 | 0.01696 | 96.55% |
| **UTQ 4.5bpw** (K=1, Sources) | **19.7873** | **4.851** | **0.03829** | **0.01062** | **97.39%** |
| TFQ 4.60* | 20.1822 | 4.948 | 0.03410 | 0.00956 | 97.60% |
| **UTQ 4.7bpw-22G** (K=2) | **20.6247** | **5.056** | **0.03508** | **0.01010** | **97.45%** |
| FITQ 5.00* | 21.3500 | 5.234 | 0.04501 | 0.01159 | 97.11% |
| Unsloth UD-Q4_K_M | 21.4758 | 5.265 | 0.04216 | 0.01245 | 97.17% |
| QUASAR-QAT Q4_K_XL | 21.4936 | 5.269 | 0.03984 | 0.01192 | 97.16% |
| EXL3 5.13 | 21.6608 | 5.310 | 0.03236 | 0.00960 | 97.46% |
| **UTQ 5.0bpw-23G** (K=1) | **21.6623** | **5.311** | **0.03370** | **0.00968** | **97.51%** |
| NVIDIA NVFP4 | 22.1379 | 5.427 | 0.06222 | 0.01797 | 96.38% |
| Unsloth UD-Q4_K_XL | 22.4581 | 5.506 | 0.03993 | 0.01231 | 97.15% |
| Official FP8 (Qwen) | 35.2700 | 8.647 | 0.02985 | 0.00874 | 97.59% |

### Paired differences on the single teacher cache (BF16 PLE, `max|Δteacher_nll| = 0.0`)

Relative KL reductions are `100 × (1 − Candidate KL / Reference KL)` (positive values favor the candidate; the charts show signed KL change with the opposite sign). Brackets give 95% paired-document bootstrap intervals (10,000 replicates, `seed=20261215`, unadjusted for multiple comparisons). Every Δ Pure text (GiB) is exact `candidate_text_bytes − reference_text_bytes` divided by `2^30`.

#### UTQ 0.1.0 vs equal-or-larger peers (strictly smaller or equal pure text)

| Candidate | Reference | Δ Pure text (GiB) | WikiText-2 reduction (%) | Multi-domain reduction (%) |
|---|---|---:|---:|---:|
| **UTQ 2.0bpw-12G** (K=1) | QUASAR-QAT IQ2_XXS | -0.4220 | -2.33 [-3.48, -1.20] | **9.85** [7.87, 11.80] |
| **UTQ 2.0bpw-12G** (K=1) | Unsloth UD-IQ2_XXS | -0.4535 | -8.50 [-9.71, -7.28] | -3.03 [-5.13, -0.92] |
| **UTQ 3.0bpw-16G** (K=1) | Unsloth UD-Q2_K_XL | -0.5600 | **9.80** [8.53, 11.07] | **16.68** [14.18, 19.12] |
| **UTQ 3.6bpw-18G** (K=2) | QUASAR-QAT Q3_K_XL | -1.3182 | **4.25** [2.77, 5.70] | **13.76** [11.11, 16.30] |
| **UTQ 3.6bpw-18G** (K=2) | Unsloth UD-Q3_K_XL | -1.3429 | **2.03** [0.56, 3.44] | **13.98** [10.88, 16.89] |
| **UTQ 4.0bpw-19G** (K=2) | **EXL3 4.17** | **-0.0737** | **2.27** [0.71, 3.82] | **10.70** [7.69, 13.66] |
| **UTQ 4.0bpw-19G** (K=2) | Unsloth UD-IQ4_XS | -0.7660 | **17.30** [16.13, 18.47] | **21.21** [18.59, 23.87] |
| **UTQ 4.0bpw-19G** (K=2) | oMLX oQ4e-mtp | -1.7906 | **18.24** [16.89, 19.61] | **22.44** [19.95, 24.90] |
| UTQ 4.5bpw (Sources) | Unsloth UD-Q4_K_M | -1.6885 | **9.18** [7.79, 10.54] | **14.74** [11.43, 18.06] |
| **UTQ 4.7bpw-22G** (K=2) | FITQ 5.00* | -0.7253 | **22.07** [20.77, 23.34] | **12.85** [8.64, 16.59] |
| **UTQ 4.7bpw-22G** (K=2) | Unsloth UD-Q4_K_M | -0.8511 | **16.81** [15.54, 17.99] | **18.87** [15.62, 21.87] |
| **UTQ 4.7bpw-22G** (K=2) | QUASAR-QAT Q4_K_XL | -0.8689 | **11.95** [10.65, 13.17] | **15.26** [11.74, 18.47] |
| **UTQ 4.7bpw-22G** (K=2) | NVIDIA NVFP4 | -1.5132 | **43.62** [42.66, 44.53] | **43.78** [41.12, 46.24] |
| **UTQ 5.0bpw-23G** (K=1) | Unsloth UD-Q4_K_XL | -0.7958 | **15.60** [14.31, 16.83] | **21.32** [18.29, 24.17] |

#### UTQ 0.1.0 vs slightly smaller EXL3 and FITQ 3.20\* peers (note exact Δ Pure text)

| Candidate | Reference | Δ Pure text (GiB) | WikiText-2 reduction (%) | Multi-domain reduction (%) |
|---|---|---:|---:|---:|
| UTQ 2.0bpw-12G | EXL3 2.17 | +0.2407 | **15.16** [14.17, 16.16] | **25.98** [24.00, 27.90] |
| UTQ 3.0bpw-16G | EXL3 3.17 | +0.1507 | **9.03** [7.74, 10.29] | **24.76** [22.33, 27.14] |
| UTQ 3.0bpw-16G | FITQ 3.20* | +0.1063 | **21.88** [20.59, 23.12] | **5.90** [1.80, 9.57] |
| UTQ 5.0bpw-23G | EXL3 5.13 | +0.0015 | -4.15 [-5.72, -2.64] | -0.84 [-4.51, +2.68] |

*(Note: With `int8_gs64` auxiliary projections (-0.54 GiB pure text) and FP64 scale refit, UTQ 4.0bpw-19G (17.7779 GiB) is strictly smaller than EXL3 4.17 (17.8516 GiB, -0.0737 GiB) while beating it by -10.70% Multi-domain KL and -2.27% WikiText-2 KL; at 5.0 bpw, UTQ 5.0bpw-23G (21.6623 GiB) and EXL3 5.13 (21.6608 GiB, +0.0015 GiB) are effectively iso-byte and statistically tied on Multi-domain Panel (-0.84%, 95% CI [-4.51%, +2.68%]), while EXL3 5.13 leads WikiText-2 by 4.15%.)*

### Multi-domain KL by category (BF16 PLE control, 2026-12-20 single teacher cache)

| Checkpoint | Code | Math | Tool calling (JSON) | Multi-turn chat |
|---|---:|---:|---:|---:|
| UTQ 2.0bpw-12G (K=1) | 0.06654 | 0.05303 | 0.03295 | 0.08910 |
| UTQ 3.0bpw-16G (K=1) | 0.02518 | 0.02281 | 0.01985 | 0.02701 |
| **UTQ 3.6bpw-18G** (K=2) | **0.01790** | **0.01598** | **0.01480** | **0.01574** |
| **UTQ 4.0bpw-19G** (K=2) | **0.01471** | **0.01338** | **0.01277** | **0.01246** |
| UTQ 4.5bpw (K=1, Sources) | 0.01192 | 0.01110 | 0.01119 | 0.00953 |
| **UTQ 4.7bpw-22G** (K=2) | **0.01145** | **0.01089** | **0.01109** | **0.00865** |
| UTQ 5.0bpw-23G (K=1) | 0.01105 | 0.00987 | 0.01134 | 0.00832 |

### Calibration generalization (1,516-document consensus pack vs narrower baseline pack)

The 0.1.0 uniform source bank uses a 1,516-document (1,310,720-token) consensus Hessian calibration pack spanning diverse prose, code, math, multilingual, and dialogue sources (note: this full corpus is internal and not bundled in the repository; the quickstart `utq calibrate --dataset mix --max-docs 768` command below is an abbreviated public example). Compared with an earlier narrower calibration pack on the identical teacher cache, the 1,516-document pack trades a +3.1% to +5.9% Panel shift for clear out-of-distribution generalization on sealed X_ood (especially unseen programming languages and rare natural languages):

| Uniform source branch | Narrower pack Panel | Consensus pack Panel (Δ%, z) | Narrower pack WT2 | Consensus pack WT2 (Δ%, z) | Narrower pack X_ood | Consensus pack X_ood (Δ%, z) | `unseen_code` / `unseen_langs` (Δ%) |
|---|---:|---|---:|---|---:|---|---|
| 2.0bpw (2.0bpw-14G) | 0.067752 | 0.069818 (+3.05%, +3.45σ) | 0.244821 | 0.246632 (+0.74%, +1.33σ) | — | — | — |
| 2.5bpw (Sources) | 0.038553 | 0.040338 (+4.63%, +3.66σ) | 0.149574 | 0.148185 (-0.93%, -1.39σ) | 0.120116 | **0.114421** (-4.74%, -6.19σ) | **-15.32%** / **-6.37%** |
| 3.0bpw (3.0bpw-17G) | 0.024521 | 0.025324 (+3.27%, +2.31σ) | 0.095564 | 0.095521 (-0.04%, -0.07σ) | — | — | — |
| 3.5bpw (Sources) | 0.017136 | 0.018145 (+5.88%, +4.43σ) | 0.066559 | 0.066670 (+0.17%, +0.22σ) | — | — | — |
| 4.0bpw (Sources) | 0.012965 | 0.013698 (+5.65%, +3.78σ) | 0.048581 | 0.049086 (+1.04%, +1.38σ) | 0.036599 | **0.035879** (-1.97%, -2.12σ) | **-12.53%** / **-4.99%** |
| 4.5bpw (Sources) | 0.010156 | 0.010621 (+4.58%, +2.68σ) | 0.037092 | 0.037745 (+1.76%, +2.15σ) | — | — | — |
| 5.0bpw (5.0bpw-25G) | 0.009147 | 0.009433 (+3.13%, +1.59σ) | 0.032492 | 0.032570 (+0.24%, +0.30σ) | — | — | — |

### Sealed X_ood (6 truly unseen genres) and slot promotion gate

To guard against router-profile overfitting, K=2 per-expert candidates were evaluated blind on 6 held-out genres (`caselaw`, `gutenberg`, `pubmed`, `uk_hansard`, `unseen_code`, `unseen_langs`) against their uniform anchor under a preregistered promotion gate: **pooled ΔKL ≤ +1 SE AND every individual unseen genre ≤ +3.0%** (negative values favor K=2).

- **Deployed 0.1.0 (`nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`) OOD confirmation (`panel_sha256=9579c09c…`, 122,640 scored tokens, BF16 teacher PPL 6.4450):** 3.6bpw-18G = 0.06432, 4.0bpw-19G = 0.05186, 4.5bpw (deployed uniform anchor) = 0.04111, and 4.7bpw-22G = **0.03795** (**-7.70%** vs deployed 4.5bpw). *(Note: this deployed confirmation uses a separate teacher cache without per-genre anchor comparisons; the preregistered gate PASS verdicts attach strictly to the historical pre-NF4 BF16-PLE promotion sweep below.)*
- **Historical pre-NF4 slot promotion gate (BF16-PLE X_ood, `teacher_ppl = 5.4310`, archived under pre-NF4 -20G/-21G/-24G slot labels that became -18G/-19G/-22G after NF4/INT8 packaging):**

| Historical pre-NF4 K=2 candidate | Anchor (K=1) | Δ Pure text | `caselaw` | `gutenberg` | `pubmed` | `uk_hansard` | `unseen_code` | `unseen_langs` | Pooled X_ood (z) | Gate & Shipped Slot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| K=2 diag 2.5bpw | 2.5bpw | iso-byte | +0.59% | -7.29% | -5.37% | -3.79% | -6.71% | **+10.51%** | -0.72% (-0.90σ) | **FAIL** (not promoted) |
| K=2 diag 3.5bpw | 3.5bpw | iso-byte | +2.15% | -6.89% | -8.30% | -5.95% | -9.13% | **+6.52%** | -2.56% (-3.42σ) | **FAIL** (not promoted) |
| **UTQ 4.0bpw-21G** *(→ 4.0bpw-19G)* | 4.0bpw | -132 KiB | -0.19% | -5.07% | -5.33% | -3.35% | -2.95% | +2.61% | **-2.11%** (-2.88σ) | **PASS → 4.0bpw-19G** |
| **UTQ 3.6bpw-20G** *(→ 3.6bpw-18G)* | 3.5bpw | +0.32 GiB | -4.62% | -10.93% | -15.28% | -11.12% | -10.09% | +0.49% | **-7.69%** (-8.69σ) | **PASS → 3.6bpw-18G** |
| **UTQ 4.7bpw-24G** *(→ 4.7bpw-22G)* | 4.5bpw | +0.84 GiB | -5.88% | -9.08% | -9.16% | -8.11% | -6.25% | -6.45% | **-7.62%** (-9.29σ) | **PASS → 4.7bpw-22G** |

- **Promoted K=2 public slots (PASS, historical pre-NF4 gate evidence):**
  - **UTQ 4.0bpw-21G (shipped as 4.0bpw-19G)** (4.00 bpw avg, -132 KiB vs uniform 4.0 bpw) provides the like-for-like evidence for per-expert mixing: it improved Panel (-1.28%), WT2 (-3.02%), and sealed X_ood (-2.11%), with worst unseen genre `unseen_langs` at +2.61% ≤ +3.0%.
  - **UTQ 3.6bpw-20G (shipped as 3.6bpw-18G)** (3.59 bpw avg, **+0.32 GiB larger** than uniform 3.5 bpw) beat uniform 3.5 bpw by -7.64% on Panel (with Panel math slightly higher at 0.01790 vs 0.01738), -10.62% on WT2, and -7.69% on sealed X_ood, with worst genre `unseen_langs` at +0.49%. Because it is +0.32 GiB larger than 3.5 bpw, extra bytes account for roughly half to two-thirds of the gain over 3.5 bpw.
  - **UTQ 4.7bpw-24G (shipped as 4.7bpw-22G)** (4.72 bpw avg, **+0.84 GiB larger** than uniform 4.5 bpw) beat uniform 4.5 bpw by -7.21% on Panel, -9.21% on WT2, and -7.62% on sealed X_ood, winning **6/6 unseen genres** (-5.88% to -9.16%). Extra bytes again account for most of the gain relative to 4.5 bpw.
- **Candid tail-language disclosure (K=2 diagnostic 2.5bpw and 3.5bpw):** Both iso-byte K=2 diagnostic arms beat flat uniform on Panel (-2.63% / -2.38%), WT2 (-3.19% / -5.34%), and pooled X_ood (-0.72% / -2.56%), winning **4/6 unseen genres** each — both regressed `caselaw` (+0.59% / +2.15%, within the +3% cap) and failed the +3% cap on `unseen_langs` (+10.51% / +6.52%), likely because low-traffic experts demoted from 2.5→2.0 or 3.5→3.0 carry rare-script capacity (a hypothesis, not isolated by a targeted intervention). Accordingly, neither was promoted to a standalone public slot, and 3.0bpw-16G ships K=1 uniform as the fallback (its diagnostic K=2 3.0bpw mix regressed Panel math and was not scored on X_ood). Users who specifically want uniform 2.5 bpw or 3.5 bpw for rare tail languages can pull the 2.5bpw / 3.5bpw branches directly from Qwen4-35B-A3B-UTQ-Sources.

### Why 2.0 bpw is the clean floor for UTQ 0.1.0 (historical pre-NF4 1.5 bpw post-hoc test)

A historical pre-NF4 post-hoc feasibility test encoded a full 40-layer 1.5 bpw (`bpw_x2=3, codebook_id=0`) source (8.80 GiB pure text; note that this 1.5 bpw source used an earlier 512-document / 409,502-token Hessian pack rather than the 1,516-document / 1,310,720-token pack used for the 2.0–5.0 bpw bank) and spliced {1.5, 2.0, 2.5} K=2 `all_tied` mixes at the pre-NF4 2.0 bpw byte budget (10.68 GiB). Uniform 1.5 bpw hit a **2.71× Multi-domain KL cliff** (0.189548 vs 0.069818 at 2.0 bpw; 0.474623 vs 0.246632 WT2; 0.416531 vs 0.193240 X_ood). Demoting cold experts from 2.0 → 1.5 bpw cost ~3.4× more KL per byte than promoting hot experts from 2.0 → 2.5 bpw recovered: even the most conservative 9.7% 1.5 bpw recipe (scaling its Hessian error proxy by 2.25×) regressed Panel KL by +3.58% (0.072314) and failed sealed X_ood (+3.00%, worst `unseen_langs` +12.19%), even though WikiText-2 improved by -2.17%; all five tested 1.5 bpw mixes failed X_ood.

Against 2.0 bpw-class GGUF peers on current 0.1.0 pure text (UTQ 2.0bpw-12G = 10.1437 GiB): **Unsloth UD-IQ2_XXS** (10.5973 GiB, 0.4535 GiB larger) achieves lower KL (2.94% lower on Panel / 7.84% lower on WT2; i.e., UTQ is 3.03% / 8.50% higher relative to UD-IQ2_XXS), while against **QUASAR-QAT IQ2_XXS** (10.5658 GiB, 0.4220 GiB larger), UTQ 2.0bpw-12G cuts Multi-domain Panel KL by **9.85%** (0.06719 vs 0.07453) with -2.33% on WikiText-2 (0.24445 vs 0.23890). Uniform **UTQ 2.0bpw-12G** is retained as the 16 GB UTQ floor for its verified 16 GB VRAM fit (RTX 5080, 208.48 tok/s C=1, 48,429 KV tokens under vLLM).

## Distribution fidelity — deployed group-64 NF4 PLE (`nf4_ple_gs64`)

*Strictly separated from the matched BF16 PLE control tables above, measured on the exact same 2026-12-20 single teacher cache (`max|Δteacher_nll| = 0.000e+00`). Every deployed 0.1.0 checkpoint ships group-64 NF4 per-layer embeddings (10.13 GiB — saving -28.0 GiB vs 38.15 GiB BF16 PLE and -8.94 GiB vs 19.07 GiB FP8 PLE).*

| Deployed checkpoint (`nf4_ple_gs64`) | Non-PLE payload (GiB) | Weight files (GiB) | Multi-domain KL (NF4 PLE) | Panel Top-1 | Δ vs BF16 PLE | WikiText-2 KL (NF4 PLE) | WT2 Top-1 | Δ vs BF16 PLE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **UTQ 2.0bpw-12G** (K=1) | 11.40 | 21.54 | 0.067882 | 92.79% | +0.000693 | 0.246191 | 81.03% | +0.001736 |
| **UTQ 3.0bpw-16G** (K=1) | 15.29 | 25.42 | 0.024794 | 95.83% | +0.000287 | 0.099076 | 87.85% | +0.002748 |
| **UTQ 3.6bpw-18G** (K=2) | 17.48 | 27.62 | 0.016918 | 96.66% | +0.000869 | 0.064470 | 90.03% | +0.003533 |
| **UTQ 4.0bpw-19G** (K=2) | 19.04 | 29.17 | 0.013699 | 96.98% | +0.000548 | 0.052566 | 90.95% | +0.004089 |
| UTQ 4.5bpw (K=1, Sources) | 21.04 | 31.18 | 0.011130 | 97.32% | +0.000513 | 0.042959 | 91.74% | +0.004667 |
| **UTQ 4.7bpw-22G** (K=2) | 21.88 | 32.02 | 0.010591 | 97.41% | +0.000487 | 0.040251 | 92.03% | +0.005175 |
| **UTQ 5.0bpw-23G** (K=1) | 22.92 | 33.05 | 0.010154 | 97.44% | +0.000471 | 0.038826 | 92.22% | +0.005125 |

Across all 7 deployed checkpoints, replacing BF16 PLE (38.15 GiB) with group-64 NF4 PLE (10.13 GiB) moves Multi-domain KL by only **+0.000287 to +0.000869 nats** while saving **28.0 GiB** vs BF16 PLE (8.94 GiB vs Official F8_E4M3 FP8 PLE) and cutting Linux vLLM host RSS from ~38.7 GiB to **14.8–15.6 GiB** on `vllm:nightly` (~22.1 GiB on `vllm:qwen4`). (Earlier Official F8_E4M3 FP8 PLE sweeps moved Multi-domain KL by -0.000043 to +0.000265 nats; `utq finalize --ple-dir` remains supported for users who prefer FP8 PLE.)

### Qwen4-specific precision choices

Every published 0.1.0 checkpoint excludes residual routing tensors and all 30 Gated-DeltaNet `linear_attn.out_proj` matrices from 2–5 bpw trellis quantization (in an earlier 4.0 bpw ablation, keeping `linear_attn.out_proj` out of 4.0 bpw trellis cut WikiText-2 KL from 0.05939 to 0.04881 and Multi-domain KL from 0.01741 to 0.01408). On disk, hyper-connection projections and `linear_attn.out_proj` are stored as group-64 INT8 (`int8_gs64`); on CUDA vLLM, hyper-connections run via fused INT8 decode kernels by default (`UTQ_VLLM_INT8_HC=1`) while `linear_attn.out_proj` promotes to BF16 at load time (`UTQ_VLLM_INT8_GDN=0`). The Fisher-weighted 6.0 bpw `lm_head` adds 0.00018 nats on WikiText-2 relative to a BF16 `lm_head`.

## Serving throughput and live multimodal verification (UTQ 0.1.0)

Final 0.1.0 release-wheel serving verification on deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64` checkpoints (RTX 5090, RTX PRO 6000, RTX 4090, RTX 5080, M5 Max, M5 Ultra, M4 Pro) is recorded in [Release-wheel live verification](#release-wheel-live-verification-utq-010) below. The historical pre-NF4 Official F8_E4M3 FP8 PLE sweeps immediately following (-14G..-25G pre-NF4 checkpoint names, clean CUDA Graph capture, 0 NaN log events) are preserved for cross-tier comparison across all 10 uniform/mixed slots. Each section explicitly states its measured build/wheel SHA-256, exact prompt lengths, and C=1 metric definition (vLLM C=1 is a 3-trial single-prompt median including TTFT; `utq omlx serve` C=1 is a 7-prompt pooled decode rate excluding TTFT; standalone `utq.mlx` C=1 is a 3-trial code median; KV tokens report aggregate allocated cache across concurrent requests under 12K/16K configured max request lengths; Mac RSS is a process snapshot excluding Metal GPU buffer allocations). Note that 3.0bpw-16G has no 0.1.0 NVIDIA vLLM run (only M5 Max `utq.mlx` pre-NF4 and an earlier RTX 3090 run), and K=2 per-expert kernels have been hardware-tested on sm_89 (RTX 4090), sm_120 (RTX 5090 / RTX PRO 6000), and Apple Silicon (M4 Pro, M5 Max, M5 Ultra), not yet on sm_80/sm_86/sm_90/sm_100.

### NVIDIA CUDA via vLLM — RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB)

Measured in `vllm/vllm-openai:qwen4` on pre-release source commit `673f8e73` (editable install with JIT-compiled `libutq_cuda_runtime.so`, Official F8_E4M3 FP8 PLE `Qwen4ExpPLEFp8EmbeddingMethod`, CPU pinned, ~37.8 GiB host RSS, `UTQMoEMethod` across all 40 layers, 7/7 piecewise + 5/5 full CUDA Graphs, clean CUDA Graph capture, `gpu_memory_utilization = 0.88`, `max_model_len = 16,384`, prefix caching OFF; final release-wheel live verification is recorded in [Release-wheel live verification](#release-wheel-live-verification-utq-010) below):

| Checkpoint | Model VRAM (GiB) | KV headroom (GiB / tokens) | C=1 NoMTP | C=1 MTP-1 (acc%) | C=4 agg | C=8 agg | 2K prefill | 8K prefill |
|---|---:|---|---:|---|---:|---:|---:|---:|
| **UTQ 2.0bpw-14G** (K=1) | 12.25 | 69.56 / 2,525,476 | 248.05 | 346.89 (88.4%) | 652.93 | 789.60 | 12,224.7 | 12,108.7 |
| UTQ 2.5bpw (K=1, Sources) | 14.31 | 67.49 / 2,449,798 | 240.90 | 345.58 (94.2%) | 627.93 | 763.72 | 11,999.8 | 12,063.6 |
| UTQ 3.5bpw (K=1, Sources) | 18.06 | 63.74 / 2,313,264 | 240.32 | 336.31 (88.8%) | 623.92 | 748.38 | 11,772.1 | 11,686.2 |
| **UTQ 3.6bpw-20G** (K=2) | 18.50 | 63.30 / 2,296,880 | 229.85 | 315.92 (85.7%) | 587.57 | 608.31 | 11,193.7 | 11,131.5 |
| UTQ 4.0bpw (K=1, Sources) | 19.94 | 61.87 / 2,245,388 | 235.18 | 323.47 (87.1%) | 593.95 | 541.21 | 11,166.8 | 11,175.5 |
| **UTQ 4.0bpw-21G** (K=2) | 20.07 | 61.73 / 2,239,926 | 226.25 | 316.21 (86.9%) | 573.61 | 597.99 | 10,778.4 | 10,761.5 |
| UTQ 4.5bpw (K=1, Sources) | 21.89 | 59.91 / 2,173,610 | 232.18 | 324.77 (87.1%) | 576.80 | 706.04 | 11,000.7 | 11,029.1 |
| **UTQ 4.7bpw-24G** (K=2) | 22.86 | 58.95 / 2,137,721 | 223.30 | 304.72 (86.7%) | 565.01 | 582.60 | 10,687.3 | 10,673.6 |
| **UTQ 5.0bpw-25G** (K=1) | 23.77 | 58.04 / 2,105,734 | 233.14 | 316.72 (80.6%) | 571.12 | 683.23 | 10,869.9 | 10,973.0 |
| K=2 diag 2.5bpw *(not promoted)* | 14.43 | 67.37 / 2,445,116 | 233.08 | 333.32 (89.1%) | 610.24 | 646.68 | 11,565.4 | 11,661.4 |

- **Live vLLM VLM image-prompt verification (4/4 PASS, commit `673f8e73`):** Both 4.0bpw (K=1, TTFT = 165.2 / 105.6 ms, decode 237.4 / 236.6 tok/s) and **4.0bpw-21G** (K=2, TTFT = 147.4 / 113.5 ms, decode 227.1 / 226.7 tok/s) passed all 5 semantic color/shape/position assertions on two synthetic geometric scenes with 0 NaN log events.

### NVIDIA CUDA via vLLM — RTX 5090 (32 GB), RTX 4090 (24 GB), and RTX 5080 (16 GB)

Measured with pre-release Linux wheel `ce7930db0819…` (built from commit `673f8e73`) in `vllm/vllm-openai:nightly-x86_64` (vLLM 0.36.0rc1, PyTorch 2.14.0+cu132, Official F8_E4M3 FP8 PLE, `--quantization utq --no-enable-prefix-caching`, clean CUDA Graph capture, 0 NaN log events):

| GPU (SM) | Checkpoint | Mode (NoMTP / MTP-1) | C=1 NoMTP | C=1 MTP-1 (acc%) | C=4 agg | C=8 agg | 2K prefill | 8K prefill | KV tokens (NoMTP / MTP-1) | Host RSS |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|
| RTX 5090 32 GB (sm_120) | UTQ 4.0bpw (K=1, Sources) | Full VLM (util=0.90, 16K, seqs=16/8) | **282.99** | **394.83** (89.7%) | 673.05 | 834.49 | 11,374 | 11,186 | 236,397 (6.69 GiB) / 132,382 | 24.11 GiB |
| RTX 5090 32 GB (sm_120) | **UTQ 4.7bpw-24G** (K=2) | Full VLM (util=0.90, 16K, seqs=16/8) | **261.20** | **383.08** (87.4%) | 642.87 | 683.91 | 10,950 | 10,792 | 129,511 (3.77 GiB) / 36,700 | 24.31 GiB |
| RTX 4090 24 GB (sm_89) | UTQ 3.5bpw (K=1, Sources) | Full VLM (util=0.92, 16K, seqs=16) / MTP-1 LM-only (util=0.95, 12288, seqs=4) | **200.24** | **308.46** (89.9%) | 501.25 | 709.89 | 10,791 | 10,749 | 62,415 (1.95 GiB) / LM-only | 23.73 GiB |
| RTX 4090 24 GB (sm_89) | **UTQ 3.6bpw-20G** (K=2) | Full VLM (util=0.92, 16K, seqs=16) / MTP-1 LM-only (util=0.95, 12288, seqs=4) | **194.94** | **290.21** (87.3%) | 422.34 | 583.29 | 10,331 | 10,343 | 45,251 (1.51 GiB) / LM-only | 23.98 GiB |
| RTX 5080 16 GB (sm_120) | **UTQ 2.0bpw-14G** (K=1) | `--language-model-only` (util=0.95, 12288, seqs=8) | **206.55** | OOM (16 GB) | 583.69 | — | 8,092 | 7,803 | 61,440 (2.81 GiB) / — | 23.64 GiB |

- **16 GB VRAM empirical fit boundary (RTX 5080, 15.47 GiB CUDA usable):** In the earlier pre-NF4 wheel `ce7930db` run, UTQ 2.0bpw-14G (`--language-model-only --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 8`, MTP OFF) reached 206.55 tok/s C=1 (61,440 KV tokens); enabling the VLM vision tower or BF16 MTP-1, or moving up to diagnostic K=2 2.5 bpw, exceeded 16 GB VRAM. On the final 0.1.0 wheel (see table below), deployed UTQ 2.0bpw-12G (`nf4_ple_gs64` + `int8_gs64`) was live-verified on RTX 5080 (`--language-model-only`) at **208.48 tok/s** C=1, 561.5 C=4, 696.0 C=8, **48,429 KV** (2.91 GiB), and 14.95 GiB Host RSS.

### Apple Silicon via `utq.mlx` (mlx 0.33.0, mlx-vlm 0.8.5, Official FP8 PLE mmap)

#### M5 Max (128 GB) — full monotonic sweep (pre-release macOS wheel `9aa83483`, 90s thermal cooldowns, 0.00 MB swap)

Every row reports the 3-trial median of JIT-warmed single-prompt code trials with mandatory 90-second idle thermal cooldowns, 0.00 → 0.00 MB host swap (Δswap = 0.00 MB), and 0 NaNs (see [Apple Silicon via `utq omlx serve`](#apple-silicon-via-utq-omlx-serve-omlx-087) below for the final 0.1.0 wheel HTTP serving benchmarks across M5 Ultra, M5 Max, and M4 Pro):

| Checkpoint (Official FP8 PLE) | Load (s) | C=1 code median (tok/s) | 2K prefill (tok/s) | MTP-1 (tok/s / greedy parity) | Peak MLX mem (GB) | Swap (before → after, Δ) |
|---|---:|---:|---:|---|---:|---|
| **UTQ 2.0bpw-14G** (K=1) | 1.02 | **84.53** | 1,896.49 | — | 14.56 | 0.00 → 0.00 MB (Δ0.00) |
| UTQ 2.5bpw (K=1, Sources) | 1.12 | **82.26** | 1,790.34 | — | 16.66 | 0.00 → 0.00 MB (Δ0.00) |
| **UTQ 3.0bpw-17G** (K=1) | 1.24 | **81.94** | 1,858.64 | — | 18.73 | 0.00 → 0.00 MB (Δ0.00) |
| UTQ 3.5bpw (K=1, Sources) | 1.34 | **81.58** | 1,852.88 | — | 20.75 | 0.00 → 0.00 MB (Δ0.00) |
| UTQ 4.0bpw (K=1, Sources) | 1.37 | **78.28** | 1,862.16 | 60.60 (1/1 identical greedy tokens) | 22.76 | 0.00 → 0.00 MB (Δ0.00) |
| UTQ 4.5bpw (K=1, Sources) | 1.55 | **77.26** | 1,837.55 | — | 24.92 | 0.00 → 0.00 MB (Δ0.00) |
| **UTQ 5.0bpw-25G** (K=1) | 1.59 | **76.58** | 1,840.98 | — | 26.93 | 0.00 → 0.00 MB (Δ0.00) |
| **UTQ 4.0bpw-21G** (K=2 ragged) | 2.02 | **72.71** | 1,696.42 | 70.14 (1/1 identical greedy tokens) | 22.77 | 0.00 → 0.00 MB (Δ0.00) |
| **UTQ 4.7bpw-24G** (K=2 ragged, rc2 wheel `14af8a60`) | 2.15 | **69.93** | 1,644.83 | 69.01 (1/1 identical greedy tokens) | 25.83 | 0.00 → 0.00 MB (Δ0.00) |

- **Live mlx-vlm VLM image-prompt verification (9/9 semantic checks PASS, 0.00 MB swap, wheel `9aa83483`):** Both 4.0bpw (K=1, 350 prompt tok, 147.20 tok/s prompt, 69.43 tok/s gen, 21.48 GB peak mem) and **4.0bpw-21G** (K=2, 1,009.89 tok/s prompt, 66.43 tok/s gen, 21.51 GB peak mem) accurately identified all 3 shapes, colors, left-to-right ordering, and embedded UTQ 0.1.0 text with zero NaNs.

#### M4 Pro (48 GB, Metal 3.2) and M5 Ultra (512 GB, Metal 4 / NAX) — pre-release macOS wheel `9aa83483`

| Apple Silicon host | Checkpoint (Official FP8 PLE) | Load (s) | C=1 code median (tok/s) | 2K prefill (tok/s) | MTP-1 (tok/s / greedy parity) | Peak MLX mem (GB) | Swap (before → after, Δ) |
|---|---|---:|---:|---:|---|---:|---|
| M4 Pro (48 GB) | **UTQ 3.6bpw-20G** (K=2) | 4.43 | **41.76** | 578.14 | **45.79** (1/1 identical greedy tokens) | 21.16 | 1,264.69 → 1,264.69 MB (Δ0.00) |
| M4 Pro (48 GB) | UTQ 4.0bpw (K=1, Sources) | 4.35 | **43.91** | 626.49 | **48.62** (1/1 identical greedy tokens) | 22.80 | 1,276.06 → 1,276.06 MB (Δ0.00) |
| M5 Ultra (512 GB) | UTQ 4.0bpw (K=1, Sources) | 2.49 | **70.07** | **2,674.56** | 46.97 (1/1 identical greedy tokens) | 32.63 | 0.00 → 0.00 MB (Δ0.00) |
| M5 Ultra (512 GB) | **UTQ 4.0bpw-21G** (K=2) | 2.93 | **55.95** | **2,493.79** | 67.73 (1/1 identical greedy tokens) | 32.57 | 0.00 → 0.00 MB (Δ0.00) |

### Apple Silicon via `utq omlx serve` (oMLX 0.8.7)

`utq omlx serve` wraps unmodified oMLX 0.8.7 process-locally (zero `.pth` hooks, zero edits to oMLX, all 5 native extensions available), fusing `dual_rate.metal` K=2 experts, wide 32-row `dual_prefill.metal`, guarded Gated-DeltaNet prework across all 30 linear-attention layers, traced residual/expert decode, and per-shard load-time cache flushes. Measured on the 0.1.0 macOS release wheel runtime payload (`1f3d1441…`, all compiled Metal binaries, `.metal` shaders, and 206/210 files byte-identical to final `0dd4c3cc…`) across 2–3 fresh interleaved passes per arm (medians [min–max], 7-prompt pooled C=1, 2K/8K cold prefill prompts of 2,345–2,348 and 9,286–9,289 tokens, `iogpu.wired_limit_mb == 0`, Δswap = 0.00 MB across all accepted launches; primary rows are strictly **undrafted OFF**):

| Apple Silicon host | Checkpoint (Official FP8 PLE) | Mode | C=1 pooled (tok/s) [min–max] | 2K cold prefill (tok/s) | 8K cold prefill (tok/s) | 8K warm TTFT (ms) | Footprint (GiB) | Exact C=1 parity & swap |
|---|---|---|---:|---:|---:|---:|---:|---|
| **M5 Ultra (512 GB)** *(3 passes)* | **UTQ 4.0bpw-21G** (K=2, SSD PLE) | **OFF (primary)** | **100.43** [100.37–100.59] | 3,643.1 | **5,361.3** | 109.3 | 21.0 | 21/21 exact · Δswap 0.00 MB |
| **M5 Ultra (512 GB)** *(3 passes)* | **UTQ 4.0bpw-21G** (K=2, resident PLE) | **OFF (undrafted)** | **105.25** [105.19–106.04] | 4,500.8 | **5,794.1** | 112.5 | 40.0 | 21/21 exact · Δswap 0.00 MB |
| M5 Ultra (512 GB) *(3 passes)* | UTQ 4.0bpw-21G (K=2, SSD PLE) | Lightning MTP *(optional)* | 136.21 [136.10–136.79] | 3,632.8 | 5,233.8 | 101.8 | 23.0 | 21/21 exact · Δswap 0.00 MB |
| M5 Ultra (512 GB) *(3 passes)* | UTQ 4.0bpw-21G (K=2, SSD PLE) | DFlash2 *(optional)* | 156.05 [147.08–157.29] | 3,749.0 | 5,351.2 | 105.7 | 22.0 | 21/21 exact · Δswap 0.00 MB |
| **M5 Max (128 GB)** *(2 passes)* | **UTQ 4.0bpw-21G** (K=2, SSD PLE) | **OFF (primary)** | **96.85** [96.27–97.42] | 2,367.6 | **3,068.4** | 99.2 | 21.0 | 7/7 × 2 exact · 0.00 MB swap |
| **M5 Max (128 GB)** *(2 passes)* | **UTQ 4.0bpw-21G** (K=2, resident PLE) | **OFF (undrafted)** | **100.80** [100.72–100.88] | 2,831.7 | **3,182.7** | 100.3 | 40.0 | 7/7 × 2 exact · 0.00 MB swap |
| **M5 Max (128 GB)** *(2 passes)* | **UTQ 4.7bpw-24G** (K=2, SSD PLE) | **OFF (undrafted)** | **94.72** [94.68–94.76] | 2,408.6 | **3,051.5** | 101.8 | 24.0 | 7/7 repeat · 0.00 MB swap |
| M5 Max (128 GB) *(2 passes)* | UTQ 4.0bpw-21G (K=2, SSD PLE) | Lightning MTP *(optional)* | 118.57 [115.46–121.68] | 2,411.4 | 3,005.0 | 91.0 | 23.0 | 7/7 × 2 exact · 0.00 MB swap |
| M5 Max (128 GB) *(2 passes)* | UTQ 4.0bpw-21G (K=2, SSD PLE) | DFlash2 *(optional)* | 135.41 [127.71–143.10] | 2,501.1 | 3,121.0 | 91.7 | 21.0 | 7/7 × 2 exact · 0.00 MB swap |
| **M4 Pro (48 GB)** *(2 passes)* | **UTQ 3.6bpw-20G** (K=2, SSD PLE) | **OFF (primary)** | **51.22** [51.05–51.39] | 775.9 | **784.8** | 145.0 | 19.0 | 7/7 × 2 exact · Δswap 0.00 MB |
| **M4 Pro (48 GB)** *(2 passes)* | **UTQ 4.0bpw-21G** (K=2, SSD PLE) | **OFF (48 GB fit)** | **50.48** [50.35–50.60] | 762.4 | **775.9** | 149.2 | 21.0 | 4/4 cold==warm · Δswap 0.00 MB |
| M4 Pro (48 GB) *(2 passes)* | UTQ 3.6bpw-20G (K=2, SSD PLE) | Lightning MTP *(optional)* | 65.49 [65.28–65.70] | 753.6 | 756.2 | 129.1 | 21.0 | 7/7 × 2 exact · Δswap 0.00 MB |
| M4 Pro (48 GB) *(2 passes)* | UTQ 3.6bpw-20G (K=2, SSD PLE) | DFlash2 *(optional)* | 74.94 [74.57–75.32] | 778.1 | 785.0 | 127.5 | 20.0 | 7/7 × 2 exact · Δswap 0.00 MB |

*(Notes: Mac 2K/8K cold prefill prompts are 2,345–2,348 and 9,286–9,289 tokens. On M5 Ultra (12/12 UTQ launches, 24/24 UTQ cold==warm), Δswap = 0.00 MB held across an unchanged 0.25 MB baseline; a separate C=1/2/4/8 batched GDN smoke on the UTQ checkpoint (0 errors, Δswap = 0.00 MB, +23%–+115% throughput vs the unfused `UTQ_OMLX_FUSED=0` control) confirmed 8/8 exact C=1 parity, while under C>1 batching both fused (23/48) and unfused (19/48) UTQ controls drifted relative to their own C=1 outputs (22/48 fused vs same-batch unfused; cause not isolated; native oMLX formats were not run at C>1). On M5 Max, UTQ-only coverage is 10/10 launches and 20/20 exact cold==warm (22-launch interleaved campaign). On M4 Pro 48 GB, UTQ-only coverage is 8 accepted launches of 9 attempts and 16/16 exact cold==warm (18-accepted-launch campaign), with 0.00 MB additional swap and 0 new swapouts as pre-existing desktop swap declined from 3,483.75 MB to 3,429.81 MB; one early Pass 1 MTP attempt during an active Time Machine backup tripped the swap guard and retried cleanly at 0 swapouts.)*

### Release-wheel live verification (UTQ 0.1.0)

0.1.0 hardware-verification wheels (zero env flags → default `UTQ_VLLM_INT8_HC=1` fused INT8 CUDA decode kernels + `UTQ_VLLM_INT8_GDN=0` load-time BF16 promotion on CUDA, fused resident NF4 PLE + `hc_fused` on Apple Silicon; full pre-publish build digests and canonical GitHub Release `SHA256SUMS.txt` provenance in [docs/verification.md](../verification.md)) were verified directly on RTX 5090 (32 GB), RTX PRO 6000 (96 GB, `vllm:nightly` & `vllm:qwen4`), RTX 4090 (24 GB, sm_89), RTX 5080 (16 GB), M5 Max (128 GB), M5 Ultra (512 GB), and M4 Pro (48 GB) on deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64` checkpoints (clean CUDA Graph capture, 0 NaN log events, Δswap = 0.00 MB on Mac; short/long cold prefill prompts = **2,916 / 11,556 tokens** on CUDA vLLM and **2,750 / 10,850 tokens** on Apple Silicon oMLX, with **10,854-token** warm-cache parity; CUDA C=1 includes TTFT while Mac oMLX C=1 excludes TTFT; KV counts are aggregate allocated tokens across concurrent requests; Mac RSS is a process snapshot excluding Metal GPU buffers):

| Host | Runtime | Checkpoint (`nf4_ple_gs64`) | Undrafted C=1 | MTP (acc%) | Long PF *(11.6K CUDA / 10.9K Mac)* | KV / RSS | Verification |
|---|---|---|---:|---|---:|---|---|
| **RTX 5090** (32 GB, sm_120) | vLLM (`nightly`) | 4.0bpw-19G | **248.02** | **342.59** (84.0%) | **14,398.7** | 259.8K KV (137.6K MTP) · 15.52 GiB RSS | Full VLM PASS (0.449s), C=4 663.3, **C=8 911.5**, 2,916-tok PF 10,579 |
| **RTX 5090** (32 GB, sm_120) | vLLM (`nightly`) | 4.7bpw-22G | **246.41** | **346.43** (87.5%) | **14,755.8** | 158.4K KV (74.1K MTP) · 15.21 GiB RSS | Full VLM PASS (0.377s), C=4 632.0, C=8 882.6, 2,916-tok PF 10,812 |
| **RTX PRO 6000** (96 GB, 250W) | vLLM (`nightly`) | 4.0bpw-19G | **238.31** | **333.64** (84.6%) | **15,088.6** | 2.24M KV · 15.55 GiB RSS | Full VLM PASS (0.290s), C=4 650.2, C=8 708.2, 2,916-tok PF 15,240 |
| **RTX PRO 6000** (96 GB, 300W) | vLLM (`qwen4`) | 4.0bpw-19G | **225.96** | **293.89** | **14,766.0** | 2.24M KV · 22.1 GiB RSS | Full VLM PASS, C=4 604.4, C=8 820.3 |
| **RTX 4090** (24 GB, sm_89) | vLLM (`nightly`) | 3.6bpw-18G | **196.43** | — | **11,656.1** | **38,229 KV** (1.90 GiB) · 14.82 GiB RSS | Full VLM PASS (0.448s), C=4 531.1, C=8 761.8, 2,916-tok PF 11,103 |
| **RTX 5080** (16 GB, sm_120) | vLLM (`nightly`) | 2.0bpw-12G *(LM-only)* | **208.48** | — | **8,643.3** | **48,429 KV** (2.91 GiB) · 14.95 GiB RSS | `--language-model-only`, C=4 561.5, C=8 696.0, 2,916-tok PF 8,515 |
| **M5 Max** (128 GB) | `utq omlx serve` | 4.0bpw-19G (res / SSD) | **103.08** / **98.78** | **117.42** (133.6 pk) | **4,067** / **4,289** | 23.3 / 3.7 GiB RSS | 8/8 exact cold==warm (10,854-tok warm 201.7 / 139.3 ms), 0.00 MB swap |
| **M5 Max** (128 GB) | `utq omlx serve` | 4.5bpw-ref (res) | **96.41** | **109.22** (117.6 pk) | **3,343** | 23.4 GiB RSS | 0.00 → 0.00 MB swap, within 1.2% pure-text size of oQ4h-mtp |
| **M5 Max** (128 GB) | oMLX 0.8.7 (native) | oQ4h / oQ3h *(peers)* | **133.17** / **136.41** | **158.21** (214.9 pk) / — | **5,102** / **4,695** | 32.5 / 28.6 GiB RSS | Identical `bench_omlx_utq.py` harness (2,750 / 10,850 tok PF), 0.00 MB swap |
| **M5 Ultra** (512 GB) | `utq omlx serve` | 4.0bpw-19G (res) | **91.11** | **121.52** (141.7 pk) | **6,128** | 23.5 GiB RSS | 0.00 → 0.00 MB swap; native Metal 4 smoke PASS |
| **M4 Pro** (48 GB) | `utq omlx serve` | 3.6bpw-18G / 4.0bpw-19G | **54.67** / **52.96** | **60.51** (68.5 pk) / — | **797** / **778** | 3.0 GiB RSS (SSD) | 8/8 exact cold==warm (10,854-tok warm 384.3 / 236.0 ms), Δswap = 0.00 MB |
| **M4 Pro** (48 GB) | oMLX 0.8.7 (native) | oQ3h / oQ4h *(peers)* | **67.56** / **65.58** | — | **797** / **771** | 6.6 / 10.6 GiB RSS (SSD) | Identical `bench_omlx_utq.py` harness (`qwen4_ple_ssd_offload=true`), Δswap = 0.00 MB |

*(Earlier pre-NF4 Official FP8 PLE live wheel verification rows on RTX PRO 6000, RTX 5090, RTX 4090, RTX 5080, and M5 Ultra/Max/M4 Pro are preserved above and in `qwen4-35b-a3b-throughput.csv` for transparency. Note that cloud RTX 5090 host/driver setups vary: an earlier Vast.ai 5090 host/driver scored 190.14 tok/s vs 248.02 tok/s on the selected host above. On CUDA vLLM, our two fused INT8 CUDA hyper-connection decode kernels (`UTQ_VLLM_INT8_HC=1`, default) paired with load-time GDN promotion (`UTQ_VLLM_INT8_GDN=0`) achieve **248.0 tok/s** C=1 / **342.6 MTP-1** / **911.5 C=8** on RTX 5090 (4.0bpw-19G), **246.4 / 346.4** on RTX 5090 (4.7bpw-22G), **196.4** Full VLM on RTX 4090 (3.6bpw-18G), **208.5** LM-only on RTX 5080 (2.0bpw-12G), and **238.3 / 333.6** with 15,089 long prefill (11,556 tok) on RTX PRO 6000 while cutting Host RAM to ~14.8–15.6 GiB; on Apple Silicon oMLX, `int8_gs64` hyper-connections promote to MLX affine 8-bit `hc_fused`, gaining +6.2 tok/s on M5 Max [103.1 vs 96.9] and +3.5 tok/s on M4 Pro [54.7 vs 51.2].)*

### Pinned RTX 5090 4-way CUDA peer and batch-invariance replay

Single-GPU 4-way comparison on one 32 GB RTX 5090 (575 W power limit, 16,384 max context, greedy, undrafted, prefix caching off, 12-prompt replay panel, 128 generated tokens per short prompt, 2,048- and 8,192-token prefill prompts). UTQ and NVIDIA NVFP4 ran in-process on pinned vLLM `0.35.0rc1.dev1031+g5443de9e9` (PyTorch `2.14.0+cu132`, pre-NF4 UTQ checkpoints with FP8 PLE); ExLlamaV3 1.7.4 (Torch `2.11.0+cu128`, `--ngram_ram`) ran in-process; llama.cpp `b13467` (CPU PLE) ran over loopback HTTP with complete responses. C1 decode excludes the first token; C1 full, C4, and C8 include prefill.

| Configuration | C1 decode | C1 full | C4 agg | C8 agg | 2K PF | 8K PF | Solo repeats | Batched vs solo (C4+C8+rev+stag) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **UTQ 4.0 default** (vLLM + selector2) | **287.22** | **239.34** | **695.60** | 877.39 | 13,776 | 14,194 | 24/24 | 8/252 native (12/252 HTTP) |
| **UTQ 5.0 default** (vLLM + selector2) | **273.17** | **229.96** | **673.09** | 858.49 | 13,504 | 13,852 | 24/24 | 20/252 native |
| EXL3 4.17 (ExLlamaV3 1.7.4) | 174.46 | 158.99 | 407.37 | 604.32 | 8,621 | 12,698 | 24/24 | 38/252 native |
| UD-Q3_K_XL (llama.cpp `b13467`, HTTP) | 204.70 | 171.07 | 387.22 | 478.13 | 3,273 | 7,669 | 24/24 | 6/252 HTTP |
| NVIDIA NVFP4 (vLLM, plugins off) | 196.14 | 174.22 | 590.67 | **979.92** | **24,796** | **25,728** | 0/24 | 1/252 native |
| **UTQ 4.0 fixed-width** (`UTQ_VLLM_DETERMINISTIC_BATCH=1`, opt-in) | 200.67 | 176.29 | 429.42 | 566.88 | 13,758 | 14,084 | **24/24** | **252/252** native & HTTP |

With opt-in `UTQ_VLLM_DETERMINISTIC_BATCH=1`, UTQ 4.0 matched its solo reference on 252/252 batched outputs (including reversed and staggered arrivals) and 357/357 native-vs-HTTP responses at −30.1% solo decode throughput vs default mode. Default mode is batch-order-sensitive (8/252 native, 12/252 HTTP) while preserving 24/24 solo repeats and 12/12 8K chat repeats. Different embedding formats, kernels, batching paths, and client interfaces (in-process vs loopback HTTP) affect cross-engine throughput comparisons.

### Earlier multi-architecture and competitor serving baselines

Earlier pre-release vLLM runs on H100 (80 GB), A100 (80 GB), and RTX 3090 (24 GB) (plus competitor ExLlamaV3, llama.cpp, and Unsloth MLX 4-bit runs on RTX PRO 6000, RTX 5090, and M5 Max) are retained in [qwen4-35b-a3b-throughput.csv](qwen4-35b-a3b-throughput.csv) for cross-architecture reference:

| Hardware | Checkpoint | Backend | C=1 code | C=4 agg | C=8 agg | 2K prefill | 8K prefill |
|---|---|---|---:|---:|---:|---:|---:|
| H100 (80 GB) | UTQ 2.0 / 4.5 (earlier) | vLLM | 192.03 / 176.10 | 494.30 / 437.99 | 593.53 / 525.92 | 10,975 / 9,658 | 12,265 / 10,738 |
| A100 (80 GB) | UTQ 2.0 / 4.5 (earlier) | vLLM | 138.43 / 133.77 | 397.62 / 359.54 | 446.49 / 400.59 | 7,760 / 6,751 | 8,197 / 7,316 |
| RTX 3090 (24 GB) | UTQ 2.0 / 3.0 (earlier) | vLLM | 138.29 / 134.09 | 358.47 / 322.12 | 354.39 / 340.89 | 4,120 / 4,026 | 4,224 / 4,112 |
| M5 Max (128 GB) | Qwen4-35B-A3B BF16 Ref | MLX | 53.46 | — | — | 2,085.5 | — |
| M5 Max (128 GB) | Unsloth GGUF UD-Q4_K_XL | llama.cpp | 86.76 | — | — | 1,867.5 | — |
| M5 Max (128 GB) | Unsloth MLX 4-bit | MLX | 76.62 | — | — | 2,322.4 | — |

*(On RTX PRO 6000, earlier prefill-focused comparisons measured Official FP8 at 22,747 tok/s 8K prefill; on M5 Max, Unsloth MLX 4-bit measured 2,322.4 tok/s 2K prefill.)*

## Reproducing results

### 1. Build reusable FP64 Hessians and quantize uniform source branches

*(Note: `--dataset mix --max-docs 768` below is an abbreviated public quickstart calibration example; the published UTQ 0.1.0 Qwen4 source bank used an internal 1,516-document consensus calibration pack, so re-encoding with `--dataset mix --max-docs 768` will produce a fresh checkpoint rather than reproducing the published bank byte-for-byte.)*

```bash
pip install "utq[hf]==0.3.0"

# 1. Abbreviated quickstart calibration example (768 docs)
utq calibrate ./Qwen4-35B-A3B --dataset mix --max-docs 768 --scope all \
  --hessians-only --capture-lm-head-fisher --save-hessians-dir ./qwen4-hessians --stream-layers

# 2. Reuse identical encoded tensors across all seven compatible uniform source tiers
for pair in 2.0:4.0 2.5:4.5 3.0:5.0 3.5:5.0 4.0:5.0 4.5:6.0 5.0:6.0; do
  tier=${pair%:*}
  dense=${pair#*:}
  utq quantize ./Qwen4-35B-A3B --hessian-dir ./qwen4-hessians --scope all \
    -b "$tier" --dense-bpw "$dense" --lm-head-bpw 6.0 --exclude-proj linear_attn.out_proj \
    --shard-pool ./utq-pool -o "./qwen4-utq-${tier}bpw" --no-finalize
done

# 3. Assemble complete checkpoints with Official F8_E4M3 FP8 PLE (--ple-dir) and verify
for tier in 2.0 2.5 3.0 3.5 4.0 4.5 5.0; do
  utq finalize "./qwen4-utq-${tier}bpw" --base-dir ./Qwen4-35B-A3B --ple-dir ./Qwen4-35B-A3B-FP8
  utq verify "./qwen4-utq-${tier}bpw" --strict-align --check-sha256
done
```

### 2. Replay verified slot recipes or build custom budgets via Qwen4-35B-A3B-UTQ-Sources (4-level ladder)

Replay a published `recipes/*.recipe.json` with `utq mix --recipe` to reproduce a verified K=2 slot.
Custom mixes count bytes exactly, including resident non-PLE components when the index supplies `base_components`.
Small plans use dynamic programming. Large MoE plans use a near-optimal Lagrangian allocation with an integer
byte cap. Score each custom mix with `utq eval`. Unknown `--domain` names stop planning.

For layers that also contain dense tensors, supply `--dense-carrier <local-source-tier-dir>`.
Run `utq finalize --base-dir ... --ple-dir ...` to include passthrough weights and FP8 PLE.

```bash
# Requires: pip install "utq[hub]==0.3.0" "numpy>=1.24"
# Replay a verified published K=2 slot recipe
hf download swbiggart/Qwen4-35B-A3B-UTQ-Sources recipes/Qwen4-35B-A3B-UTQ-3.6bpw-18G.recipe.json --local-dir .
utq mix --recipe ./recipes/Qwen4-35B-A3B-UTQ-3.6bpw-18G.recipe.json --dense-carrier ./qwen4-utq-3.5bpw \
  --no-finalize -o ./qwen4-3.6bpw-18G --dry-run

# Level 1 — preview a custom 19 GiB total non-PLE plan on CPU (zero GPU; unvalidated until scored)
utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --granularity expert \
  --tie-mode gud --max-k 2 --rare-prior 0.50 --target-gib 19 \
  --dense-carrier ./qwen4-utq-3.5bpw --no-finalize -o ./qwen4-custom --dry-run

# Remove --dry-run to assemble the overlay, then finalize with NF4 PLE + INT8 aux + NF4 MTP
utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --granularity expert \
  --tie-mode gud --max-k 2 --rare-prior 0.50 --target-gib 19 \
  --dense-carrier ./qwen4-utq-3.5bpw --no-finalize -o ./qwen4-custom
utq finalize ./qwen4-custom --base-dir ./Qwen4-35B-A3B --ple-dir ./Qwen4-35B-A3B-FP8 \
  --ple-quant nf4_gs64 --passthrough-quant int8_gs64 --mtp-quant nf4_gs64
utq verify ./qwen4-custom --strict-align --check-sha256

# Level 2 — preset domain blend on CPU using the 12 embedded profiles in utq_index.json
utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --granularity expert \
  --tie-mode gud --max-k 2 --rare-prior 0.50 --target-gib 19 \
  --domain 0.7:code,0.3:tools --dense-carrier ./qwen4-utq-3.5bpw --no-finalize -o ./qwen4-code-tools --dry-run

# Level 3 — trace your own corpus (1 forward pass per prompt, zero re-encoding) and splice
utq trace-router Qwen/Qwen4-35B-A3B --prompts ./my_corpus.jsonl -o ./router.json
utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --granularity expert \
  --tie-mode gud --max-k 2 --rare-prior 0.50 --target-gib 19 \
  --router-profile ./router.json --dense-carrier ./qwen4-utq-3.5bpw --no-finalize -o ./qwen4-corpus --dry-run

# Level 4 — capture your own FP64 Hessians and re-score a local UTQ tier against a higher-precision UTQ reference tier
utq calibrate ./Qwen4-35B-A3B --corpus ./my_corpus.jsonl --hessians-only --save-hessians-dir ./my_hessians
utq index stats ./qwen4-utq-3.5bpw --ref-dir ./qwen4-utq-5.0bpw --hessian-dir ./my_hessians -o ./stats-3.5.json
```

### 3. Verify a downloaded checkpoint and score with `utq eval` / `utq compare`

```bash
pip install "utq[hub]==0.3.0"
hf download swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --local-dir ./qwen4-utq-4.0bpw-19G
utq verify ./qwen4-utq-4.0bpw-19G --strict-align --check-sha256

# Full unclamped FP64 KL evaluation against the pinned BF16 teacher (deployed NF4 PLE track;
# utq eval records active_ple_dtype and evaluation_identity so BF16 vs NF4 PLE runs cannot be conflated)
utq eval ./qwen4-utq-4.0bpw-19G \
  --teacher Qwen/Qwen4-35B-A3B \
  --teacher-revision 849378c8db0d4537b7c6731738147378729d8920 \
  --teacher-cache ./qwen4-tcache --no-thinking \
  --wikitext ./wikitext2_test_raw.txt \
  --panel ./open_multi_domain_v1.jsonl \
  --output-json ./utq_4p0_eval.json --output-md ./utq_4p0_eval.md
```

### 4. Serve on NVIDIA CUDA (vLLM) or Apple Silicon (`utq omlx serve` / mlx-vlm)

```bash
# NVIDIA CUDA via vLLM (32 GB Full VLM e.g. RTX 5090, or 24 GB with --language-model-only;
# on physical 24 GB RTX 4090 Full VLM, use 3.6bpw-18G)
pip install utq==0.3.0
vllm serve swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --trust-remote-code --max-model-len 16384

# 16 GB VRAM GPU (e.g. RTX 5080) with 2.0bpw-12G (text-only, MTP OFF, ~48.4K KV tokens)
vllm serve swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G --trust-remote-code \
  --language-model-only --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 8

# Apple Silicon via utq omlx serve (recommended server, oMLX 0.8.7/0.8.8 wrapper, fused resident or mmap NF4 PLE)
python -m pip install --no-deps utq==0.3.0
export UTQ_OMLX_TRUST_DIR=/path/to/models/Qwen4-35B-A3B-UTQ-4.0bpw-19G
utq omlx serve --model-dir /path/to/models --host 127.0.0.1 --port 8080

# Or standalone MLX / mlx-vlm (macOS 15+, arm64, Python 3.11+; zero oMLX required)
python -m pip install "utq[mlx,vlm]==0.3.0" tiktoken xgrammar
utq mlx generate swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --trust-remote-code \
  -p "Explain Gated-DeltaNet in 3 bullets." -n 128
utq mlx serve swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --trust-remote-code --host 127.0.0.1 --port 8080
```

## UTQ 0.2.0 Qwen4-35B-A3B updates (10-domain QuantMark `fast_core`, deployed NF4 PLE)

- **Scope:** Public 70-prompt, 72,743-token, 10-domain QuantMark v1.0 `fast_core` split (`deployed_nf4_ple`, exact IEEE-754 FP64 full-vocab forward KL, Fidelity `% = 100 × exp(-Macro KL)`), gated by blind 6-genre `X_ood` (122,640 scored tokens) and `WikiText-2` (147,900 scored tokens). Stage-2 end-to-end KL PV-Tuning (`utq tune run`) used the eval-disjoint `pv-mix` 4K corpus with mandatory post-write overlap verification (`zero_overlap_verified = true`, `1,024` docs × `1,024` tokens, top-64 cached teacher logits).
- **VRAM accounting:** All three tiers report decoder-only GPU VRAM (excluding vision `0.832 GiB` and NF4 MTP `0.426 GiB`), non-PLE payload (`decoder + vision + NF4 MTP`), and total `.safetensors` payload including `10.13 GiB` `nf4_ple_gs64`.

| Tier | Mix & auxiliary setup | Decoder / Non-PLE / Total (GiB) | Pre-PV `fast_core` Macro KL (Fid%) | Final `fast_core` Macro KL (Fid%) | `fast_core` Micro KL | Blind `X_ood` KL | `WikiText-2` KL | Gate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **8 GB** | `{1.5, 2.0}` + `3.5` dense/embed/head (`Stage-2`, `128` steps) | `7.825 / 9.083 / 19.216` | `0.304604` (`73.74%`) | **`0.267258` (`76.55%`)** *(+2.81 pts)* | `0.272240` *(-12.49%)* | `0.342905` *(-10.65%)* | `0.322321` *(-14.04%)* | **PROMOTE** *(10/10 domains)* |
| **12 GB** | `{2.5, 3.0}` + `5.0` dense/head + `3.5` embed (`Stage-2`, `128` steps, best `96`) | `11.833 / 13.091 / 23.224` | `0.102321` (`90.27%`) | **`0.097074` (`90.75%`)** *(+0.48 pts)* | `0.098529` *(-4.79%)* | `0.124348` *(-3.90%)* | `0.124517` *(-4.56%)* | **PROMOTE** *(10/10 domains)* |
| **16 GB** | `{3.0..5.0}` + `5.0` dense/head + `4.0` embed (`joint mix`, pre-PV retained) | `15.853 / 17.111 / 27.244` | `0.051792` (`94.95%`) | **`0.051792` (`94.95%`)** | `0.050485` | `0.059339` | `0.059701` | **Pre-PV retained** |

- **8 GB 1.0 bpw screening:** Additive 1.0 bpw (`bpw_x2=2`, `cb=0`) was evaluated on Qwen4 8 GB and rejected (70.54%–71.29% `fast_core` fidelity vs 73.74% pre-PV / 76.55% Stage-2 PV-Tuned `{1.5, 2.0}`).
- **16 GB Stage-2 gate transparency:** Continuous low-variance Stage-2 PV-Tuning (`1,024` docs, `96` steps, `grad_accum=16`) over the `16 GB` joint mix improved blind `X_ood` (`0.059339 -> 0.058438`, `-1.52%`) and `WikiText-2` (`0.059701 -> 0.059165`, `-0.90%`) and nudged `fast_core` macro from `0.051792` to `0.051772`, while `fast_core` micro shifted `+0.000115` (`0.050485 -> 0.050599`). The strict 3-way promotion gate rejected the candidate and retained the pre-PV joint mix.
- **Sequential and joint-mix `fast_core` gains at higher iso-byte slots (`deployed_nf4_ple`):** `10.14 GiB` (`2.0` slot) `81.16% -> 84.97%` (`0.208795 -> 0.162916`); `14.03 GiB` (`3.0` slot) `92.20% -> 93.42%` (`0.081177 -> 0.068079`); `14.39 GiB` (`3.0+` slot) `93.94%` (`0.062548`); `17.78 GiB` (`4.0` slot) `95.55% -> 95.90%` (`0.045530 -> 0.041848`).
