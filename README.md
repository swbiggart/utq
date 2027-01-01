# utq

Unified Trellis Quantization stores dense and MoE weights in `utq.v1` safetensors at 1.0–8.0 bits per weight (bpw).

## Run

With a [Qwen4-compatible runtime](#run-a-utq-checkpoint), check the fit and start a local server.

```bash
pip install "utq[hub]"
utq doctor swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G
utq serve swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G
```

## Qwen4-35B-A3B tiers

| Tier | Eff. bpw | GPU decoder | Host-RAM PLE | Disk | Target hardware (BF16 KV budget) |
|---|---:|---:|---:|---:|---|
| [`3.92bpw-16G`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G) | 3.92 | 15.98 GiB | 19.07 GiB | 37.51 GiB | 24 GB GPU (256K planned, 48–64 GB host RAM, `utq 0.2.0+`) |

Disk includes the offloaded FP8 PLE table and metadata. Planned context assumes BF16 KV cache (`5.78 GiB` at 256K) and 48–64 GB host RAM for resident FP8 PLE.

### Legacy 0.2.0 checkpoints

The following earlier `0.2.0` Qwen4 checkpoints remain published for backwards compatibility:

| Tier | Non-PLE weights | Disk | Hardware | KV capacity |
|---|---:|---:|---|---:|
| [`2.0bpw-12G`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G) | 11.40 GiB | 21.54 GiB | NVIDIA GeForce RTX 5080 (text only) | 48.4K |
| [`3.0bpw-16G`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.0bpw-16G) | 15.29 GiB | 25.42 GiB | NVIDIA GeForce RTX 3090 | 129.5K |
| [`3.6bpw-18G`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.6bpw-18G) | 17.48 GiB | 27.62 GiB | NVIDIA GeForce RTX 4090 / NVIDIA GeForce RTX 3090 | 38.2K–44.5K |
| [`4.0bpw-19G`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G) | 19.04 GiB | 29.17 GiB | NVIDIA GeForce RTX 5090 | 260K |
| [`4.7bpw-22G`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.7bpw-22G) | 21.88 GiB | 32.02 GiB | NVIDIA GeForce RTX 5090 | 158K |
| [`5.0bpw-23G`](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-5.0bpw-23G) | 22.92 GiB | 33.05 GiB | — | — |

Disk includes the offloaded PLE table. [KV capacity](docs/hardware-guide.md) counts tokens in the tested configuration.

## Encode

```bash
pip install "utq[hf]"
utq convert ./model-bf16 -o ./model-utq -b 4
```

[Qwen4 measurements including NVFP4 and TFQ](docs/benchmarks/qwen4-35b-a3b.md) ·
[Conversion options](#encode-a-model) · [Runtime matrix](docs/runtime-matrix.md) ·
[vLLM container](docker/README.md) · [CLI](docs/cli.md) · [Format](#how-utqv1-works) · [FAQ](docs/faq.md)

[![PyPI](https://img.shields.io/pypi/v/utq.svg)](https://pypi.org/project/utq/)
[![Conformance](https://img.shields.io/badge/conformance-39%2F39%20vectors-0f766e.svg)](conformance/run.py)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-475569.svg)](LICENSE)
[![Follow @woolsey on X](https://img.shields.io/badge/Follow-%40woolsey-111827?logo=x&logoColor=white)](https://x.com/woolsey)

## Install

```bash
pip install "utq[hf]==0.3.2"         # default: utq convert, calibrate, quantize, eval, Transformers loader
pip install utq==0.3.2               # core CLI only: plan, doctor, serve, bench, verify (stdlib only)
pip install "utq[quant]==0.3.2"      # quantize with pre-captured Hessians or build-encoder
pip install "utq[hf]==0.3.2" datasets  # adds built-in PV-Tuning corpus generation (pv-mix)
pip install "utq[hf,gdn]==0.3.2"     # Linux CUDA (Py 3.10+): adds fast Triton FLA kernels for GDN models (e.g. Qwen4)
pip install "utq[hub]==0.3.2"        # Hub access for publish, reproduce, mix, index, search and source IDs
pip install "utq[mlx,vlm]==0.3.2"    # Apple Silicon MLX runtime (macOS 15+, Python 3.11+)
```

Some model tokenizers also need optional packages such as `tiktoken`, `sentencepiece`, `protobuf`, or `blobfile` installed separately.

Linux wheels bundle the CUDA runtime, selector and encoder. Install a compatible NVIDIA driver.
Only CUDA source builds need the full CUDA Toolkit (`nvcc` and `cuda_runtime.h`).

- Linux and WSL2 x86_64 support SM 80, 86, 89, 90, 100, 120 and 121.
- Linux aarch64 includes native code for GH200 (SM 90) and GB10 (SM 121).
- macOS 15 or later on Apple Silicon includes the Metal runtime and encoder.

Run `utq completion bash`, `utq completion zsh` or `utq completion fish` for shell completions.
Run `utq --agent-guide` for the operator guide and approval rules.

## Encode a model

`utq convert` is the recommended default way to encode any BF16 Hugging Face checkpoint into a verified
`utq.v1` checkpoint on NVIDIA CUDA or Apple Silicon. One command runs planning, Hessian calibration, trellis
quantization, complete checkpoint assembly, and verification automatically, with live TUI progress across
every phase (and optional post-quantization PV-Tuning via `--pv-tune --pv-corpus FILE`). Preview the route
and memory reserves first with `--dry-run`:

```bash
# Default: fit a 16 GiB device memory budget (reserves KV cache and runtime overhead automatically)
utq convert ./model-bf16 -o ./model-utq --device-memory-gib 16 --max-model-len 16384 --dry-run
utq convert ./model-bf16 -o ./model-utq --device-memory-gib 16 --max-model-len 16384

# Uniform 4.0 bpw checkpoint from BF16 source using the built-in mix preset
utq convert ./model-bf16 -o ./model-utq -b 4.0

# Encode, verify, and score against the BF16 source
utq convert ./model-bf16 -o ./model-utq -b 4.0 --eval \
  --eval-wikitext ./wikitext2_test_raw.txt --eval-output-json ./utq_eval.json

# Max preset with additive auxiliary quantization
utq convert ./model-bf16 -o ./model-utq-16g --device-memory-gib 16 --preset max \
  --ple-quant nf4_gs64 --passthrough-quant int8_gs64 --mtp-quant nf4_gs64

# Swap PLE precision (BF16 <-> FP8 <-> NF4) via hardlinks without re-encoding decoder weights
utq finalize ./model-utq-16g --repackage-ple --ple-quant nf4_gs64 -o ./model-utq-16g-nf4
```

### Encode several budgets

`utq convert ./model-bf16 -o ./tiers --tiers 12,16,24 --dry-run` estimates GPU-hours, time, RAM and disk.
Omit `--dry-run` to share one Hessian pass and a shard pool. Each output includes a conversion recipe.
Use `utq reproduce ./tiers/16G` to check its hashes. [Publishing](docs/cli.md#utq-publish) starts with a local preview.

### Step-by-step commands

Use the individual stage commands only when reusing one Hessian pack across multiple budgets, sharing a
`--shard-pool`, running distributed layer shards, or inserting standalone PV-Tuning and gated promotion
checks.

| Step | Command | Runs on | Output |
|---|---|---|---|
| 1. Plan | `utq plan` | Any CPU (stdlib only) | Per-layer half-bit allocation and memory budget JSON |
| 2. Calibrate | `utq calibrate` | NVIDIA CUDA or Apple Silicon (MPS) | FP64 Hessian pack with `MANIFEST.sha256` |
| 3. Quantize | `utq quantize` | NVIDIA CUDA or Apple Silicon (Metal) | 16 KiB-aligned `utq.v1` shards |
| 4. Finalize | `utq finalize` | Any CPU | Complete checkpoint with `utq_config.json` |
| 5. Tune (optional) | `utq tune build-corpus`, `run`, `gate` | CPU / NVIDIA CUDA | Eval-disjoint corpus, refined checkpoint, 3-way gate |
| 6. Verify and score | `utq verify`, `utq eval`, `utq compare`, `utq card` | Any CPU / CUDA for `eval` | Integrity check, KL report, paired CIs, model card |

#### 1. Plan a budget

`utq plan` reads only safetensors headers and `config.json`, loading no weights:

```bash
utq plan ./model-bf16 --targets 12,16,24 --kv-gib 2.0
utq plan ./model-bf16 --target-gib 16 --kv-gib 2.0 -o ./plan-16g.json
utq plan ./model-bf16 --device-memory-gib 24 --max-model-len 16384 --tensor-parallel-size 1 -o ./plan-24g.json
```

`--device-memory-gib` reserves KV-cache and runtime overhead from `config.json` geometry (GQA, MLA, sliding
window, or hybrid attention) and fails closed on OOM. Use `--scope all` to include dense projections,
`--target-bpw` to budget by average bits per weight, and `--min-bpw 1.0` when allowing 1.0 bpw (codebook 0 only).

#### 2. Capture Hessians or run inline sequential calibration

```bash
# Standard reusable Hessian pack (works with CUDA or Apple Silicon MPS)
utq calibrate ./model-bf16 --dataset mix --max-docs 512 --scope all --hessians-only \
  --capture-lm-head-fisher --save-hessians-dir ./hessians --stream-layers

# Inline sequential error-propagating calibration directly to one checkpoint
utq calibrate ./model-bf16 --corpus ./calib.jsonl --target 3.5=./model-utq-3p5 \
  --mode sequential --deterministic --stream-layers
```

- `--dataset mix` uses a built-in balanced corpus (FineWeb-Edu, C4, OASST1); pass `--corpus FILE` for custom
  `.jsonl` or `.txt` data (add `--chat-template auto` for `messages` JSONL).
- `--stream-layers` keeps the BF16 model in host RAM (~70 GB for a 35B model) and streams decoder layers onto
  the GPU wave by wave. Use `--gpus 0,1` to shard across CUDA GPUs instead. A full 35B FP64 Hessian pack uses
  about 344 GiB on disk.
- `--capture-lm-head-fisher` records softmax Fisher weights for output-sensitive `lm_head` quantization.
- On Apple Silicon, `--hessians-only` auto-selects MPS (or pass `--device mps`). Inline `--mode sequential`
  runs on CUDA or Metal/MPS, does not combine with `--shard-pool`, `--embed-bpw`, `--lm-head-bpw`, or
  `--capture-lm-head-fisher`, and emits no reusable Hessian pack.

#### 3. Quantize

```bash
# Follow the plan from step 1 (--device auto picks CUDA, or Metal on Apple Silicon)
utq quantize ./model-bf16 --hessian-dir ./hessians --plan ./plan-16g.json \
  --shard-pool ./utq-pool -o ./model-utq-16g --no-finalize

# Or set rates directly: 4.0 bpw experts, 5.0 bpw dense projections, 6.0 bpw lm_head
utq quantize ./model-bf16 --hessian-dir ./hessians --scope all -b 4.0 --dense-bpw 5.0 \
  --lm-head-bpw 6.0 --exclude-proj linear_attn.out_proj --shard-pool ./utq-pool \
  -o ./model-utq-4.0bpw --no-finalize
```

- Presets select `fast` (LDLQ block 1, 32 warmup steps, standard mode), `balanced` (block 8, 64 steps,
  standard mode), or `quality` (block 8, 128 steps); all presets default to `--mode standard` (`utq convert` also adds `max` with `--max-docs 1568` and `--pv-preset thorough`).
- 1.0 bpw (`bpw_x2=2`, feature `rate_1p0`) is supported only with codebook 0 (`gauss128_i8`); codebooks 1
  and 2 fail closed.
- `--shard-pool` hardlinks identical encoded layers across multiple budgets on the same filesystem mount when
  encoder provenance tags match; rerunning an identical command resumes unfinished layers (disable with
  `--no-resume`).
- Long-running commands render a live progress TUI on interactive stderr; pass `--no-tui` (or set `UTQ_NO_TUI=1`)
  for plain line logs, or `--progress-jsonl PATH` for structured `utq.progress.v1` events.

#### 4. Finalize, optional PV-Tuning, and score

```bash
utq finalize ./model-utq-16g --base-dir ./model-bf16 --plan ./plan-16g.json
utq verify ./model-utq-16g --strict-align --check-sha256
utq inspect ./model-utq-16g/model-utq-L000.safetensors

# Optional eval-disjoint PV-Tuning and 3-way promotion gate (exits 1 on REJECT)
utq tune build-corpus --dataset pv-mix --eval-scrub xood.jsonl fast_core.jsonl wt2.jsonl -o ./pv_corpus.jsonl
utq tune run ./model-utq-16g --base-model ./model-bf16 -o ./model-utq-16g-pv --corpus ./pv_corpus.jsonl
utq tune gate --corpus-manifest ./pv_corpus.jsonl.manifest.json \
  --candidate-manifest ./model-utq-16g-pv/pv_tuning_manifest.json \
  --baseline-xood ./b_xood.json --candidate-xood ./c_xood.json \
  --baseline-fast-core ./b_fc.json --candidate-fast-core ./c_fc.json \
  --baseline-wt2 ./b_wt2.json --candidate-wt2 ./c_wt2.json

# Unclamped FP64 KL evaluation, paired bootstrap CIs, and model card generation
utq eval ./model-utq-16g --teacher ./model-bf16 --teacher-cache ./tcache \
  --wikitext ./wikitext2_test_raw.txt --panel ./open_multi_domain_v1.jsonl --no-thinking \
  --output-json ./utq_eval.json
utq compare ./utq_eval.json ./baseline_eval.json --output-md ./compare.md
utq card ./model-utq-16g --repo-id org/Model-UTQ --collection-url https://huggingface.co/collections/org/utq \
  --family-table ./family.md -o ./model-utq-16g/README.md
```

`--base-dir` copies config, tokenizer, and license files and streams unquantized tensors into a self-contained
checkpoint. You can also append `--pv-tune --pv-corpus FILE` directly to `utq quantize`, `utq calibrate`, or
`utq convert`, promoting the verified tuned checkpoint atomically in place into `-o` while retaining the pre-PV checkpoint in `<output>.pre-pv`. Optional auxiliary formats
declare `required_features`, so readers without support fail closed:

| Flag | Feature | Applies to |
|---|---|---|
| `--ple-quant nf4_gs64` | `nf4_ple_gs64` | Group-64 NF4 per-layer embedding (PLE) tables |
| `--ple-quant int8_gs64` | `int8_ple_gs64` | Group-64 signed INT8 per-layer embedding (PLE) tables |
| `--ple-dir ./model-fp8` | Official FP8 PLE | Copies official F8_E4M3 or pre-packed NF4/INT8 PLE verbatim |
| `--passthrough-quant int8_gs64` | `int8_gs64` | Group-64 INT8 auxiliary projections |
| `--mtp-quant nf4_gs64` | `nf4_mtp_gs64` | Group-64 NF4 multi-token prediction drafter |

Public eval panels: [utq-eval-public-v1](https://huggingface.co/datasets/swbiggart/utq-eval-public-v1).
More: [CLI reference](docs/cli.md) · [Reproducibility](docs/reproducibility.md) ·
[Auxiliary quantization](docs/aux-quant.md)

## Mix budgets and domains on CPU

`utq mix` assembles per-expert checkpoints from uniform source encodes on CPU with zero GPU re-encoding.
The planner accepts `--max-k {1,2,3}` distinct tiers per layer and an optional model-wide `--max-rates` cap;
CUDA and Metal/MLX runtimes dispatch ragged K=2–8 multi-rate checkpoints in a single launch.

| Goal | How | Hardware |
|---|---|---|
| Fit a memory cap | `--target-gib 19` or `--device-memory-gib 24` | CPU |
| Joint dense + embed + head + MoE | `--joint-dense` with repeatable `--dense-donor` / `--embed-donor` / `--lm-head-donor` | CPU |
| Resize or re-mix a local checkpoint | `--local-checkpoint ./model-utq-19g` (no BF16 base; optional `--minimize-diff`) | CPU |
| Weight for domains | `--domain 0.7:code,0.3:tools` (12 built-in domain profiles) | CPU |
| Fit your own corpus | `utq trace-router`, then `--router-profile` | 1 forward pass per prompt |
| Use your own Hessians | `utq calibrate --hessians-only`, then `utq index stats --ref-dir ... --hessian-dir ...` | CPU default (`--device`) |

The published example below uses
[Qwen4-35B-A3B-UTQ-Sources](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources) (7 uniform source
checkpoints from 2.0 to 5.0 bpw, 12 domain router profiles, and 3 published recipes):

```bash
# Requires: pip install "utq[hub]==0.3.2" "numpy>=1.24"
# Preview a 19 GiB code/tools plan on CPU
utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --granularity expert \
  --tie-mode gud --max-k 2 --rare-prior 0.50 --target-gib 19 \
  --domain 0.7:code,0.3:tools --dense-carrier ./qwen4-utq-3.5bpw -o ./qwen4-custom --dry-run

# Jointly optimize dense, embedding, lm_head, and routed MoE experts (supports 1.0 and 5.5 bpw sources)
utq mix --index ./utq_index.json --granularity expert --target-gib 12 --joint-dense \
  --dense-donor ./dense-3.5 --dense-donor ./dense-4.5 \
  --embed-donor ./embed-3.5 --lm-head-donor ./lm-head-3.5 -o ./mixed-12g --dry-run

# Resize or domain re-mix an existing local complete checkpoint directly (no BF16 base needed)
utq mix --local-checkpoint ./Qwen4-35B-A3B-UTQ-4.0bpw-19G --index swbiggart/Qwen4-35B-A3B-UTQ-Sources \
  --target-gib 18 --domain 0.7:code,0.3:tools --minimize-diff -o ./qwen4-code-18g --dry-run
```

To mix your own model, encode two or more uniform rates plus a higher-precision reference tier with a shared
`--shard-pool`, index them, and plan a mix. Calibrated `utq quantize` runs write `utq_stats.json` inline; run
`utq index stats` (CPU by default; pass `--device` to accelerate) only for checkpoints lacking inline stats or to
recompute every tier under one offline metric source:

```bash
utq index stats ./model-utq-3.5bpw --ref-dir ./model-utq-5.0bpw --hessian-dir ./hessians \
  -o ./model-utq-3.5bpw/utq_stats.json
utq index build --source ./model-utq-3.5bpw --source ./model-utq-4.5bpw \
  --base-model org/Model-BF16 -o ./utq_index.json
utq index plan --index ./utq_index.json --target-gib 16 --tie-mode gud --max-k 3 -o ./recipe.json
utq mix --recipe ./recipe.json --no-finalize -o ./model-utq-mixed --dry-run
```

Custom mixes are unvalidated until scored with `utq eval`.

## Run a UTQ checkpoint

Run `utq doctor` for a zero-download hardware check and exact serve command, `utq serve <model> --dry-run` to
inspect launch flags, and `utq bench --url http://127.0.0.1:8000` to measure streaming TTFT and tok/s.
Review model code before passing `--trust-remote-code`.

Full two-matrix NemoChonk checkpoints require TensorFold; see the [hardware guide](docs/hardware-guide.md).

**NVIDIA CUDA (vLLM).** Accepts a local directory or Hugging Face repo ID. Install vLLM separately
(vLLM >= 0.8.0 for plugin auto-detection; Qwen4 runs in `vllm/vllm-openai:nightly-x86_64` or
`vllm/vllm-openai:qwen4` with NVIDIA Container Toolkit).

```bash
pip install utq==0.3.2
vllm serve ./model-utq-16g --trust-remote-code --max-model-len 16384
```

**Apple Silicon (oMLX or MLX).** Requires an arm64 Mac, macOS 15+, and Python 3.11+. `utq omlx serve`
wraps oMLX 0.8.7 or 0.8.8 and takes a local parent directory via `--model-dir` (not a Hub repo ID); pass
`--engram-dir` for external Engram shards and set `UTQ_OMLX_TRUST_DIR` for checkpoints
requiring custom model code.

```bash
python -m pip install --no-deps utq==0.3.2
utq omlx serve --model-dir /path/to/models --host 127.0.0.1 --port 8080

pip install "utq[mlx,vlm]==0.3.2" tiktoken xgrammar
utq mlx generate ./model-utq-16g --trust-remote-code -p "Write a Python LRU cache." -n 128
utq mlx serve ./model-utq-16g --trust-remote-code --host 127.0.0.1 --port 8080
```

**Transformers (`utq.hf`).**

```python
import utq.hf

model, tok = utq.hf.load("./model-utq-16g", device="cuda")
out = model.generate(**tok("def binary_search(nums, target):", return_tensors="pt").to("cuda"), max_new_tokens=64)
print(tok.decode(out[0], skip_special_tokens=True))
```

Pre-encoded Qwen4 checkpoints, 16 GB GPU flags, oMLX trust settings, and PLE placement:
[hardware guide](docs/hardware-guide.md) · [FAQ](docs/faq.md) · [INTEGRATING.md](INTEGRATING.md)

## How `utq.v1` works

![utq.v1 shard anatomy, decode pipeline, and four readers](docs/img/shard-anatomy.svg)

- **Encode.** Random sign flips and a block-128 Walsh–Hadamard rotation make weights near-Gaussian. Viterbi
  search, block-8 LDLQ, optional sequential QEP (`--mode sequential`), and a closed-form FP64 scale refit
  find a low-error 16-bit trellis path. Optional Hybrid PV-Tuning (`utq tune run` or `--pv-tune`) applies
  blockwise tuning followed by end-to-end KL refinement, gated by `utq tune gate`.
- **Decode.** A rolling 16-bit state indexes three analytic int8 Gaussian codebooks (1,664 bytes in
  `spec/luts.bin`). Tiles are 32×8 and decode independently.
- **Prefill.** `TILE_32x8` blocks decode independently in parallel, so multi-token prefill amortizes trellis
  unpacking across many tokens per tile. Above `UTQ_MOE_PREFILL_THRESHOLD=33` in serving, CUDA executes tiled
  BF16 Tensor Core GEMMs with empty-tile skipping and switches to dequant-then-cuBLAS inside an L2-sized dequant
  workspace starting at `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E=96` routed slots per expert. M5-family Apple Silicon runs
  parallel `BM=64` lane-major Metal 4 NAX prefill tiles from 4,096 routed slots.
- **Stable ABI.** `utq.v1` rotates inputs only, so tensor parallelism needs no requantization. Additive
  extensions (`rate_1p0`, `rate_high`, `per_expert_bpw`, `nf4_ple_gs64`, `int8_ple_gs64`, `int8_gs64`,
  `nf4_mtp_gs64`) are declared in `required_features` and fail closed in readers that lack them.

**Building a reader?** Run `python3 conformance/run.py` (39 vectors: 21 positive, 18 negative). See
[SPEC.md](SPEC.md), [INTEGRATING.md](INTEGRATING.md), [spec/extensions.md](spec/extensions.md),
[docs/aux-extensions.md](docs/aux-extensions.md), and the [C++17 reference](include/utq_v1.h),
[CUDA](kernels/cuda/utq_cuda_runtime.h), and [Metal](kernels/metal/utq_metal_runtime.h) headers.

## Reference results

![Multi-domain KL against pure-text size for 39 Qwen4-35B-A3B checkpoints](docs/benchmarks/img/qwen4-35b-a3b-multi-domain.svg)

Fidelity is defined as 100 × exp(−macro KL) on IEEE-754 FP64 full-vocabulary forward KL. Decoder VRAM
excludes the vision tower (0.83 GiB), NF4 MTP drafter (0.43 GiB), and `nf4_ple_gs64` table (10.13 GiB).

### Qwen4-35B-A3B (utq 0.2.0, QuantMark v1.0 `fast_core`, deployed `nf4_ple_gs64`)

| Tier | Decoder VRAM (GiB) | Total weights w/ NF4 PLE (GiB) | `fast_core` macro KL | Fidelity | 3-way gate |
|---|---:|---:|---:|---:|---|
| 8 GB (PV-Tuned 1.5/2.0 bpw) | 7.825 | 19.216 | 0.267258 | 76.55% | PROMOTE (10/10 domains) |
| 12 GB (PV-Tuned 2.5/3.0 bpw) | 11.833 | 23.224 | 0.097074 | 90.75% | PROMOTE (10/10 domains) |
| 16 GB (joint mix, pre-PV retained) | 15.853 | 27.244 | 0.051792 | 94.95% | Pre-PV retained |

- **Serving speed (historical 0.1.0 / 0.1.1 wheels):** 4.0bpw-19G measured 248.0 tok/s C=1 (342.6 MTP-1,
  912 C=8, 260K KV) on RTX 5090, 227.1–238.3 tok/s (311.5–333.6 MTP-1, 16.5K long prefill) on RTX PRO 6000,
  163.1 tok/s (217.5 MTP-1, 17.4K long prefill) on H100 PCIe, 133.1 tok/s (186.8 MTP-1, 493K KV) on
  A100 SXM4, and 103.1 tok/s (117.4 MTP) on M5 Max under `utq omlx serve`. 3.6bpw-18G measured 196.4 tok/s
  on RTX 4090, 131.4 tok/s on RTX 3090 (3.0bpw-16G: 142.0 tok/s), and 54.7 tok/s (0 MB added swap) on a
  48 GB M4 Pro; 2.0bpw-12G measured 208.5 tok/s LM-only on RTX 5080.

Pre-encoded Qwen4 checkpoints and `UTQ-Sources` live in the
[HF collection](https://huggingface.co/collections/swbiggart/utq-unified-trellis-quantization-6b2287ded0b837e24f108743).
[Choose a checkpoint](docs/hardware-guide.md) · [Qwen4-35B-A3B](docs/benchmarks/qwen4-35b-a3b.md)

## Backends

| Backend | Highlights | Verified hardware (see version notes) |
|---|---|---|
| vLLM (`utq.vllm`) | Fused MoE (single-launch ragged K=2–8, TP ≥ 1), dynamic cuBLAS long prefill, fused INT8 decode, pinned or `mmap` PLE, NF4 MTP, CUDA Graphs | RTX PRO 6000, RTX 5090, RTX 4090, RTX 5080, H100, A100, RTX 3090 (0.1.0 / 0.1.1) |
| oMLX / MLX (`utq omlx serve`, `utq.mlx`) | oMLX 0.8.7/0.8.8 wrapper with specialized dual-rate kernels; generic Metal/MLX fused ragged K=2–8 dispatch; resident or `mmap` PLE | M5 Ultra (0.2.0 native checks), M5 Max, M4 Pro (0.1.0) |
| Transformers (`utq.hf`) | `utq.hf.load()` (`transformers >= 4.45`) and `utq.hf.register()` (`transformers >= 5.0`) | RTX PRO 6000 |
| C ABI | `libutq_cuda_runtime.so` (x86_64 and aarch64) and `libutq_metal_runtime.dylib` | [Native checks on 0.2.0 and serving results on 0.1.0 and 0.1.1](docs/verification.md) |

The vLLM plugin stays dormant until a UTQ checkpoint loads (`VLLM_PLUGINS=""` disables it). Full matrix and
build provenance: [docs/verification.md](docs/verification.md).

## CLI commands

`utq` exposes 26 top-level commands (full flag tables in [docs/cli.md](docs/cli.md)):

| Workflow | Commands |
|---|---|
| Create & refine | `convert`, `plan`, `calibrate`, `quantize`, `finalize`, `tune` (`run`, `build-corpus`, `gate`) |
| Index & mix | `search`, `index` (`build`, `verify`, `stats`, `plan`), `trace-router`, `mix` |
| Inspect & evaluate | `discover`, `inspect`, `verify`, `card`, `reproduce`, `publish`, `eval`, `compare` |
| Serve & runtime | `doctor`, `serve`, `bench`, `omlx` (`serve`), `mlx` (`generate`, `serve`) |
| Developer | `codebooks`, `build-encoder`, `completion` (`bash`, `zsh`, `fish`) |

## Credits and license

Thanks to vLLM, [oMLX](https://github.com/jundot/omlx), MLX, mlx-vlm,
[FITQ](https://github.com/Morrowmake/fitq) (INT8 codebook nudge and device-memory budgeting inspiration),
[CuteAFD](https://github.com/tpurtell/cuteafd) (MoE Hessian-damping and LDLQ calibration insights),
Qwen, and Hugging Face. UTQ builds on QTIP (Tseng et al., NeurIPS 2024), QuIP# (Tseng et al., ICML 2024),
PV-Tuning (Malinovskii et al., NeurIPS 2024), QEP (Arai & Ichikawa, NeurIPS 2025),
[EXL3](https://github.com/turboderp-org/exllamav3) (MIT),
[TensorFold / TFQ5](https://github.com/ashhart/TensorFold) (Apache-2.0), and
[TurboNAX](https://github.com/davidtai/turbonax) (Apache-2.0).

[HF collection](https://huggingface.co/collections/swbiggart/utq-unified-trellis-quantization-6b2287ded0b837e24f108743) ·
[CHANGELOG](CHANGELOG.md) · [CONTRIBUTING](CONTRIBUTING.md) ·
Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE), [third-party notices](THIRD_PARTY_NOTICES.md)) ·
Scott Biggart ([@woolsey](https://x.com/woolsey))
