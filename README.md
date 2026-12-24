# utq

[![PyPI](https://img.shields.io/pypi/v/utq.svg)](https://pypi.org/project/utq/)
[![Conformance](https://img.shields.io/badge/conformance-39%2F39%20vectors-0f766e.svg)](conformance/run.py)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-475569.svg)](LICENSE)
[![Follow @woolsey on X](https://img.shields.io/badge/Follow-%40woolsey-111827?logo=x&logoColor=white)](https://x.com/woolsey)

**Encode a model once. Run the same files on NVIDIA and Apple Silicon.**

Unified Trellis Quantization (`utq.v1`) is an open Apache-2.0 trellis quantizer and cross-platform runtime. It encodes dense and MoE Hugging Face checkpoints at 1.0–6.0 bpw in half-bit steps (with `1.0 bpw` using the additive `"rate_1p0"` feature flag on codebook 0) and stores the result in standard `.safetensors` files that run unmodified on NVIDIA CUDA (vLLM, Transformers, C ABI) and Apple Silicon (oMLX, MLX, Metal C ABI). The core CLI and verifier have zero required dependencies on Python 3.9+.

[Encode a model](#encode-a-model) · [Custom mixes](#mix-budgets-and-domains-on-cpu) · [Run a checkpoint](#run-a-utq-checkpoint) · [Format](#how-utqv1-works) · [Reference results](#reference-results) · [CLI](docs/cli.md) · [FAQ](docs/faq.md)

## Install

```bash
pip install utq==0.2.0               # core CLI, plan, doctor, serve, bench, verify (stdlib only)
pip install "utq[hf]==0.2.0"         # calibrate, quantize, eval, Transformers loader
pip install "utq[hub]==0.2.0"        # Hugging Face Hub repo IDs in mix, index, and search
pip install "utq[mlx,vlm]==0.2.0"    # Apple Silicon MLX runtime (macOS 15+, Python 3.11+)
```

Wheels cover Linux and WSL2 x86_64 (CUDA sm_80–sm_120) and macOS 15+ arm64; other platforms build from sdist. Encoding on NVIDIA needs the full CUDA Toolkit (`nvcc` and `cuda_runtime.h`). Coding agents: run `utq --agent-guide` for the operator guide and approval rules.

## Encode a model

Five steps take a BF16 Hugging Face checkpoint to a verified `utq.v1` checkpoint. Both Hessian capture (`--hessians-only`) and trellis encoding run on NVIDIA CUDA or Apple Silicon (MPS and Metal).

| Step | Command | Runs on | Output |
|---|---|---|---|
| 1. Plan | `utq plan` | Any CPU (stdlib only) | Per-layer half-bit allocation for a GiB or bpw budget |
| 2. Calibrate | `utq calibrate` | NVIDIA CUDA or Apple Silicon (MPS) | FP64 Hessian pack with `MANIFEST.sha256` |
| 3. Quantize | `utq quantize` | NVIDIA CUDA or Apple Silicon (Metal) | 16 KiB-aligned `utq.v1` shards |
| 4. Finalize | `utq finalize` | Any CPU | Complete checkpoint with `utq_config.json` |
| 5. Verify and score | `utq verify`, `utq eval`, `utq compare` | Any CPU / CUDA for `eval` | Integrity check, KL report, paired CIs |

### 1. Plan a budget

`utq plan` reads only safetensors headers, so it runs instantly on any machine and loads no weights.

```bash
utq plan ./model-bf16 --targets 12,16,24 --kv-gib 2.0          # compare several memory budgets
utq plan ./model-bf16 --target-gib 16 --kv-gib 2.0 -o ./plan-16g.json
```

Use `--scope all` to quantize dense projections alongside routed experts, and `--target-bpw` to budget in bits per weight instead of GiB.

### 2. Capture Hessians

```bash
utq calibrate ./model-bf16 --dataset mix --max-docs 512 --scope all --hessians-only \
  --capture-lm-head-fisher --save-hessians-dir ./hessians --stream-layers
```

- `--dataset mix` uses a built-in balanced corpus (FineWeb-Edu, C4, OASST1); pass `--corpus FILE` for your own `.jsonl` or `.txt` (add `--chat-template auto` for `messages` JSONL).
- `--stream-layers` keeps the BF16 model in host RAM (~70 GB for a 35B model) and streams decoder layers onto the GPU, so models larger than VRAM calibrate on one GPU. Use `--gpus 0,1` to spread a model across CUDA GPUs instead. A full 35B FP64 Hessian pack uses ~344 GiB on disk.
- `--capture-lm-head-fisher` also records softmax Fisher weights so a quantized `lm_head` is weighted by output sensitivity.
- On Apple Silicon, `--hessians-only` auto-selects MPS (or pass `--device mps`), so the full calibrate → quantize → finalize pipeline runs locally on a Mac.

Capture once and reuse the Hessian pack for every bit rate and for both encoders.

### 3. Quantize

```bash
# Follow the plan from step 1 (--device auto picks CUDA, or Metal on Apple Silicon)
utq quantize ./model-bf16 --hessian-dir ./hessians --plan ./plan-16g.json \
  --shard-pool ./utq-pool -o ./model-utq-16g --no-finalize

# Or set rates directly: 4.0 bpw experts, 5.0 bpw dense projections, 6.0 bpw lm_head
utq quantize ./model-bf16 --hessian-dir ./hessians --scope all -b 4.0 --dense-bpw 5.0 \
  --lm-head-bpw 6.0 --exclude-proj linear_attn.out_proj --shard-pool ./utq-pool \
  -o ./model-utq-4.0bpw --no-finalize
```

- Each projection is rotated with random sign flips and a block-128 Walsh–Hadamard transform, then encoded by Viterbi search with block-8 LDLQ error feedback and a closed-form FP64 scale refit.
- On Apple Silicon, `--device auto` selects the Metal encoder automatically (or pass `--device metal`).
- `--exclude-proj` keeps named dense projections in BF16 (`linear_attn.out_proj` is the Qwen4 example); `--embed-bpw` also quantizes `embed_tokens`.
- `--shard-pool` stores shards by content and hardlinks identical ones, so encoding several budgets from one Hessian pack reuses shared layers instead of re-encoding them. Keep the pool on the same filesystem as `-o`.
- Re-running the identical command resumes an interrupted job.

### 4. Finalize

```bash
utq finalize ./model-utq-16g --base-dir ./model-bf16 --plan ./plan-16g.json
```

`--base-dir` copies config, tokenizer, and license files and streams unquantized tensors into a self-contained checkpoint. Optional auxiliary formats shrink parts the trellis does not cover; each is declared in `required_features`, so readers without support fail closed:

| Flag | Feature | Applies to |
|---|---|---|
| `--ple-quant nf4_gs64` | `nf4_ple_gs64` | Group-64 NF4 per-layer embedding (PLE) tables |
| `--ple-dir ./model-fp8` | Official FP8 PLE | Copies an official F8_E4M3 or pre-packed NF4 PLE verbatim |
| `--passthrough-quant int8_gs64` | `int8_gs64` | Group-64 INT8 auxiliary projections |
| `--mtp-quant nf4_gs64` | `nf4_mtp_gs64` | Group-64 NF4 multi-token prediction drafter |

### 5. Verify and score

```bash
utq verify ./model-utq-16g --strict-align --check-sha256
utq inspect ./model-utq-16g/model-utq-L000.safetensors

# Unclamped FP64 KL against the BF16 teacher, then paired-document bootstrap CIs
utq eval ./model-utq-16g --teacher ./model-bf16 --teacher-cache ./tcache \
  --wikitext ./wikitext2_test_raw.txt --panel ./open_multi_domain_v1.jsonl --no-thinking \
  --output-json ./utq_eval.json
utq compare ./utq_eval.json ./baseline_eval.json --output-md ./compare.md
```

`--teacher-cache` loads the BF16 teacher on the first run and caches its hidden states, so every later candidate scores against the same teacher. `./baseline_eval.json` is any second `utq eval` report scored against that cache. `utq compare` needs only the standard library and refuses reports with mismatched panels, document sets, or PLE/evaluation identities. Public eval panels: [utq-eval-public-v1](https://huggingface.co/datasets/swbiggart/utq-eval-public-v1).

More: [CLI reference](docs/cli.md) · [Reproducibility](docs/reproducibility.md) · [Auxiliary quantization](docs/aux-quant.md)

## Mix budgets and domains on CPU

`utq mix` assembles a per-expert (K=2) checkpoint from uniform source encodes on CPU, with no GPU re-encoding. Use it to hit an exact memory cap between half-bit steps or to spend bits on the experts your workload routes to.

| Goal | How | Hardware |
|---|---|---|
| Fit a memory cap | `--target-gib 19` | CPU |
| Resize or re-mix a local checkpoint | `--local-checkpoint ./model-utq-19g` (zero BF16 base; optional `--minimize-diff`) | CPU |
| Weight for domains | `--domain 0.7:code,0.3:tools` (code, math, tools, multilingual, thinking, long_context, prose, chat, structured, instruction, edu, arxiv) | CPU |
| Fit your own corpus | `utq trace-router`, then `--router-profile` | 1 forward pass per prompt |
| Use your own Hessians | `utq calibrate --hessians-only`, then `utq index stats --ref-dir ... --hessian-dir ...` | CUDA or Apple Silicon (MPS) |

The example below uses [Qwen4-35B-A3B-UTQ-Sources](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources) (7 uniform source checkpoints from 2.0 to 5.0 bpw, an index with 12 domain router profiles, and 3 published recipes):

```bash
# Requires: pip install "utq[hub]==0.2.0" "numpy>=1.24"
# Prerequisites for assembly/finalize:
#   hf download swbiggart/Qwen4-35B-A3B-UTQ-Sources --revision 3.5bpw --local-dir ./qwen4-utq-3.5bpw
#   hf download Qwen/Qwen4-35B-A3B --local-dir ./Qwen4-35B-A3B
#   hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8

# Preview a 19 GiB code/tools plan on CPU
utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --granularity expert \
  --tie-mode gud --max-k 2 --rare-prior 0.50 --target-gib 19 \
  --domain 0.7:code,0.3:tools --dense-carrier ./qwen4-utq-3.5bpw -o ./qwen4-custom --dry-run

# Drop --dry-run to assemble, then finalize with NF4 PLE, INT8 auxiliary projections, and NF4 MTP
utq mix --index swbiggart/Qwen4-35B-A3B-UTQ-Sources --granularity expert \
  --tie-mode gud --max-k 2 --rare-prior 0.50 --target-gib 19 \
  --domain 0.7:code,0.3:tools --dense-carrier ./qwen4-utq-3.5bpw --no-finalize -o ./qwen4-custom
utq finalize ./qwen4-custom --base-dir ./Qwen4-35B-A3B --ple-dir ./Qwen4-35B-A3B-FP8 \
  --ple-quant nf4_gs64 --passthrough-quant int8_gs64 --mtp-quant nf4_gs64
# Or resize / domain re-mix an existing local complete checkpoint directly (no BF16 base needed):
utq mix --local-checkpoint ./Qwen4-35B-A3B-UTQ-4.0bpw-19G --index swbiggart/Qwen4-35B-A3B-UTQ-Sources \
  --target-gib 18 --domain 0.7:code,0.3:tools --minimize-diff -o ./qwen4-code-18g --dry-run
```

To mix your own model, encode two or more uniform rates plus a higher-precision reference tier with a shared `--shard-pool`, compute per-expert stats sidecars, index them, and plan a K=2 mix:

```bash
utq index stats ./model-utq-3.5bpw --ref-dir ./model-utq-5.0bpw --hessian-dir ./hessians -o ./model-utq-3.5bpw/utq_stats.json
utq index stats ./model-utq-4.5bpw --ref-dir ./model-utq-5.0bpw --hessian-dir ./hessians -o ./model-utq-4.5bpw/utq_stats.json
utq index build --source ./model-utq-3.5bpw --source ./model-utq-4.5bpw --base-model org/Model-BF16 -o ./utq_index.json
utq index plan --index ./utq_index.json --target-gib 16 --tie-mode gud --max-k 2 -o ./recipe.json
utq mix --recipe ./recipe.json --no-finalize -o ./model-utq-mixed --dry-run
```

Custom mixes are unvalidated until scored with `utq eval`.

## Run a UTQ checkpoint

Every example accepts a local directory or a Hugging Face repo ID. Run `utq doctor` for a zero-download hardware check and exact serve command, `utq serve <model> --dry-run` to inspect launch flags, and `utq bench --url http://127.0.0.1:8000` to measure streaming TTFT and tok/s. Review model code before passing `--trust-remote-code`.

**NVIDIA CUDA (vLLM).** Install vLLM separately (`vllm >= 0.8.0` for plugin auto-detection; Qwen4 runs in `vllm/vllm-openai:nightly-x86_64` or `vllm/vllm-openai:qwen4` with NVIDIA Container Toolkit).

```bash
pip install utq==0.2.0
vllm serve ./model-utq-16g --trust-remote-code --max-model-len 16384
```

**Apple Silicon (oMLX or MLX).** Requires an arm64 Mac, macOS 15+, and Python 3.11+. `--model-dir` takes the parent directory of downloaded checkpoints (set `UTQ_OMLX_TRUST_DIR` for checkpoints requiring custom model code).

```bash
python -m pip install --no-deps utq==0.2.0    # into an existing oMLX 0.8.7 environment
utq omlx serve --model-dir /path/to/models --host 127.0.0.1 --port 8080

pip install "utq[mlx,vlm]==0.2.0" tiktoken xgrammar   # standalone MLX (tiktoken/xgrammar for Qwen4)
utq mlx generate ./model-utq-16g --trust-remote-code -p "Write a Python LRU cache." -n 128
```

**Transformers (`utq.hf`).**

```python
import utq.hf

model, tok = utq.hf.load("./model-utq-16g", device="cuda")
out = model.generate(**tok("def binary_search(nums, target):", return_tensors="pt").to("cuda"), max_new_tokens=64)
print(tok.decode(out[0], skip_special_tokens=True))
```

Pre-encoded Qwen4 checkpoints, 16 GB GPU flags, oMLX trust settings, and PLE placement: [hardware guide](docs/hardware-guide.md) · [FAQ](docs/faq.md) · [INTEGRATING.md](INTEGRATING.md)

## How `utq.v1` works

![utq.v1 shard anatomy, decode pipeline, and four readers](docs/img/shard-anatomy.svg)

- **Encode.** Random sign flips and a block-128 Walsh–Hadamard rotation make weights near-Gaussian. Viterbi search, block-8 LDLQ, sequential QEP (`--mode sequential`), and a closed-form FP64 scale refit find a low-error 16-bit trellis path. Optional Hybrid PV-Tuning (`utq tune run` / `--pv-tune`) applies Stage-1 block PV and Stage-2 end-to-end top-K KL polish gated by `utq tune gate`.
- **Decode.** A rolling 16-bit state indexes three analytic int8 Gaussian codebooks (1,664 bytes in `spec/luts.bin`). Tiles are 32×8 and decode independently.
- **Stable ABI.** `utq.v1` rotates inputs only, so tensor parallelism needs no requantization. Additive extensions (`rate_1p0`, `per_expert_bpw`, `nf4_ple_gs64`, `int8_gs64`, `nf4_mtp_gs64`) are declared in `required_features` and fail closed in readers that lack them.

**Building a reader?** Run `python3 conformance/run.py` (39 vectors). See [SPEC.md](SPEC.md), [INTEGRATING.md](INTEGRATING.md), [spec/extensions.md](spec/extensions.md), [docs/aux-extensions.md](docs/aux-extensions.md), and the [C++17 reference](include/utq_v1.h), [CUDA](kernels/cuda/utq_cuda_runtime.h), and [Metal](kernels/metal/utq_metal_runtime.h) headers.

## Reference results

![Multi-domain KL against pure-text size for 39 Qwen4-35B-A3B checkpoints](docs/benchmarks/img/qwen4-35b-a3b-multi-domain.svg)

- **UTQ 0.2.0 quality receipts (Qwen4-35B-A3B).** On the 70-prompt, 10-domain QuantMark v1.0 `fast_core` split with deployed `nf4_ple_gs64` (10.13 GiB PLE), `utq 0.2.0` reaches **76.55%** (`0.267258` KL, `7.825 GiB` decoder VRAM, 3-way `PROMOTE`, `10/10` domains improved) at `8 GB`, **90.75%** (`0.097074` KL, `11.833 GiB` decoder VRAM, 3-way `PROMOTE`, `10/10` domains improved) at `12 GB`, and **94.95%** (`0.051792` KL, `15.853 GiB` decoder VRAM, pre-PV joint mix retained by the strict 3-way gate) at `16 GB`.

- **Quality (matched BF16-PLE control & deployed NF4 PLE).** On Qwen4-35B-A3B (39 checkpoints, sized by pure-text tensor bytes), UTQ sits on the Multi-domain KL frontier ahead of EXL3, GGUF, NVFP4, and MLX across the sampled 3.0–4.7 bpw tiers. Under the matched BF16-PLE control, 4.0bpw-19G beats EXL3 4.17 (−10.7% Multi-domain / −2.3% WT2 at −0.07 GiB smaller) and oMLX oQ4h-mtp (−7.4% at −1.78 GiB smaller; 4.5bpw, within 1.2% pure-text size, cuts −25.3% / −22.0% WT2), while 4.7bpw-22G cuts −43.8% vs NVFP4, −18.9% vs UD-Q4_K_M, −15.3% vs QUASAR Q4_K_XL, and −12.9% vs FITQ 5.00\* (all strictly smaller pure-text payloads). Shipped group-64 NF4 PLE (10.13 GiB) saves 28.0 GiB vs BF16 PLE (8.94 GiB vs FP8) for +0.00029 to +0.00087 nats Multi-domain KL; on deployed 4-bit PLE head-to-head, 4.0bpw-19G beats oQ4h-mtp by −6.5% Multi-domain KL (+1.3% WT2 tie).
- **Speed (0.1.0 / 0.1.1 wheels).** 4.0bpw-19G decodes at 248.0 tok/s (342.6 MTP-1 at 84.0% accept, 912 C=8, 260K aggregate KV, 15.5 GiB RSS) on RTX 5090 under vLLM (`nightly`), 227.1–238.3 tok/s (311.5–333.6 MTP-1, 16.5K long PF at +11.6% via dynamic cuBLAS grouped GEMM, 18.1K at 4.4K via `utq bench`) on RTX PRO 6000, 163.1 tok/s (217.5 MTP-1, 17.4K long PF, +20.0% cuBLAS) on H100 PCIe, 133.1 tok/s (186.8 MTP-1, 493K KV) on A100 SXM4, and 103.1 tok/s (117.4 MTP) on M5 Max under `utq omlx serve`. 3.6bpw-18G runs Full VLM at 196.4 tok/s (38.2K KV) on RTX 4090, 131.4 tok/s (44.5K KV; 3.0bpw-16G: 142.0 tok/s, 129.5K KV) on RTX 3090, and 54.7 tok/s (3.0 GiB process RSS snapshot, +0 MB swap, 2.2–3.5× lower RSS than native oQh) on a 48 GB M4 Pro; 2.0bpw-12G fits 16 GB RTX 5080 (LM-only, 208.5 tok/s, 48.4K KV). CUDA C=1 rates include TTFT (3-trial single-prompt median); Mac oMLX C=1 rates exclude TTFT (7-prompt pooled). KV counts report total allocated cache across concurrent requests (12K/16K max request length).
- **Where peers lead & method.** TFQ\* (Apache-2.0) achieves lower weight-only KL via sequential calibration and Q8 dense layers (\*TFQ and FITQ are scored weight-only with BF16 activations; native TensorFold and FITQ runtimes use INT8 activations), NVFP4 leads CUDA C=8 (980 tok/s) and prefill, and native oMLX oQh leads Apple decode (133–136 tok/s M5 Max, 66–68 tok/s M4 Pro). All 36 CUDA-evaluated checkpoints share one frozen BF16-PLE teacher cache (`max|Δteacher_nll| = 0.0`; 360 Multi-domain / 253K tok + 580 WT2 / 148K tok); the 3 MLX-evaluated oQh rows match `panel_sha256` and tokens within 0.00112 (Multi-domain) and 0.00030 (WT2).
- **Pre-encoded reference checkpoints.** Six Qwen4-35B-A3B checkpoints (2.0–5.0 bpw) and `UTQ-Sources` are in the [HF collection](https://huggingface.co/collections/swbiggart/utq-unified-trellis-quantization-6b2287ded0b837e24f108743). [Choose a checkpoint](docs/hardware-guide.md) · [Qwen4-35B-A3B](docs/benchmarks/qwen4-35b-a3b.md)

## Backends

| Backend | Highlights | Verified on |
|---|---|---|
| vLLM (`utq.vllm`) | Fused MoE (K=1 and K=2, TP ≥ 1), dynamic cuBLAS long prefill, fused INT8 decode, pinned or `mmap` PLE, NF4 MTP, CUDA Graphs, auto-detect | RTX PRO 6000, RTX 5090, RTX 4090, RTX 5080, H100, A100, RTX 3090 |
| oMLX / MLX (`utq omlx serve`, `utq.mlx`) | oMLX 0.8.7 wrapper, fused K=2 Metal kernels, resident or `mmap` PLE, 0 MB added swap on a 48 GB Mac | M5 Ultra, M5 Max, M4 Pro |
| Transformers (`utq.hf`) | `utq.hf.load()` and a `transformers >= 5.0` quantizer | RTX PRO 6000 |
| C ABI | `libutq_cuda_runtime.so` (sm_80–sm_120, 0 B spills) and `libutq_metal_runtime.dylib` | RTX PRO 6000, RTX 5090, RTX 4090, H100, A100, RTX 3090, M5 Ultra, M5 Max, M4 Pro |

The vLLM plugin stays dormant until a UTQ checkpoint loads (`VLLM_PLUGINS=""` disables it). Wheel digests and verification runs: [docs/verification.md](docs/verification.md).

## Credits and license

Thanks to vLLM, [oMLX](https://github.com/jundot/omlx), MLX, mlx-vlm, FITQ (for the INT8 codebook nudge), Qwen, and Hugging Face. UTQ builds on QTIP (Tseng et al., NeurIPS 2024), QuIP# (Tseng et al., ICML 2024), [EXL3](https://github.com/turboderp-org/exllamav3) (MIT), [TensorFold / TFQ5](https://github.com/ashhart/TensorFold) (Apache-2.0), and [TurboNAX](https://github.com/davidtai/turbonax) (Apache-2.0).

[HF collection](https://huggingface.co/collections/swbiggart/utq-unified-trellis-quantization-6b2287ded0b837e24f108743) · [CHANGELOG](CHANGELOG.md) · [CONTRIBUTING](CONTRIBUTING.md) · Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE), [third-party notices](THIRD_PARTY_NOTICES.md)) · Scott Biggart ([@woolsey](https://x.com/woolsey))
