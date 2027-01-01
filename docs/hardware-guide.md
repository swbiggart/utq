# Size a checkpoint for your hardware

Start with the model you want to run. Check the source before encoding and inspect the result before launch.

```bash
utq doctor ./model-bf16 --json
utq convert ./model-bf16 -o ./model-utq --device-memory-gib 16 --dry-run
utq doctor ./model-utq --vram-gib 24 --ram-gib 32
utq doctor ./model-utq --mac-ram-gib 48
utq serve ./model-utq --dry-run --json
```

Local inspection reads tensor offsets from safetensors headers. A Hub repo ID uses JSON and file sizes only.
Mixed remote shards can leave component sizes unknown. For a precise breakdown, inspect a local copy.

| Platform | Estimated space for KV cache |
|---|---|
| NVIDIA CUDA | VRAM minus active weights and 1.3 GiB for the runtime |
| Apple Silicon | 75% of unified memory minus active weights |

Active weights include vision unless the launch skips it. Check host RAM or SSD placement separately for
PLE and Engram tables. A negative estimate means the weights exceed the budget. Context length and
concurrency also affect memory use. Confirm the launch with a short `utq bench` run.

For split or fused dense projections and three-matrix experts, use stable vLLM with the UTQ plugin,
mlx-lm, or `utq.hf` where the runtime supports the architecture.

Full two-matrix NemoChonk checkpoints require TensorFold. `utq.hf.load` rejects quantized two-matrix `w1`/`w2`
experts. For `--scope dense` output, pass a local checkpoint to `utq serve` and choose a runtime
that supports the remaining source-format experts. See [`utq serve`](cli.md#utq-serve).

## NVIDIA CUDA requirements

UTQ CUDA kernels require compute capability 8.0 or higher (Ampere or newer). The NVIDIA T4
(`sm_75`), including a T4 assigned by Colab, cannot run CUDA conversion or inference. Check
`nvidia-smi --query-gpu=name,compute_cap --format=csv` and select an Ampere or newer GPU.
CPU-only commands such as `utq inspect` and `utq verify` work without CUDA.

The Linux x86_64 and aarch64 wheels bundle the CUDA runtime and encoder. Conversion on a supported
GPU needs a compatible NVIDIA driver and CUDA-enabled PyTorch. The bundled encoder needs no local
`nvcc`. Source builds can require the CUDA Toolkit.

On NVIDIA GB10 (`sm_121`), `nvidia-smi` can report `[N/A]` for memory. In this case
`utq doctor --json` marks `hardware.unified_memory` as true and reports CUDA device capacity or
Linux host memory in `hardware.vram_gib`. CPU and GPU allocations draw from the same pool.
Allow for host processes and check `hardware.host_ram_avail_gib` before choosing a context length.

### Windows with WSL2

Install the NVIDIA driver on Windows and use an Ubuntu distribution running under WSL2.
Run these commands in Ubuntu with Python and its `venv` module installed. Replace
`./model-bf16` with a local source checkpoint.

```bash
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=utq "utq[quant,hf]"
python -c 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
utq doctor ./model-bf16 --json
utq convert ./model-bf16 -o ./model-utq --dry-run
```

If the GPU check fails, check GPU access from WSL2 and the PyTorch CUDA installation.
Review the memory estimate and remove `--dry-run` to convert.

## Published Qwen4-35B-A3B checkpoints

Verified on UTQ 0.1.0 / 0.1.1 wheels across RTX 5090, RTX PRO 6000 Max-Q, RTX 4090, RTX 5080, H100 PCIe, A100 SXM4, RTX 3090, M5 Ultra, M5 Max, and M4 Pro (five NVIDIA architectures — sm_80, sm_86, sm_89, sm_90, sm_120 — plus Apple Silicon). Run `utq doctor` locally for a zero-download hardware check and exact serve command. Wheel digests and full receipts are in [verification.md](verification.md).

### Current Qwen4-35B-A3B release (`3.92bpw-16G`)

- **[Qwen4-35B-A3B-UTQ-3.92bpw-16G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G):** `3.92` effective `bpw` (`15.98 GiB` GPU decoder + `19.07 GiB` offloaded FP8 PLE, `37.51 GiB` total disk; `utq 0.2.0+` compatible). Planned for `24 GB` NVIDIA GPUs at `256K` BF16 KV (`5.78 GiB` KV cache) with `48–64 GB` host RAM for resident FP8 PLE. Live serving throughput and KV measurements will be added after target-GPU verification.

## Quick picks

| You have | Pick | Why |
|---|---|---|
| 16 GB NVIDIA GPU | 2.0bpw-12G | LM-only, 48.4K KV on RTX 5080 |
| 24 GB NVIDIA GPU | 3.6bpw-18G | Full VLM, 38.2K KV on RTX 4090 (4.0bpw-19G LM-only is an estimate) |
| 32 GB NVIDIA GPU | 4.0bpw-19G or 4.7bpw-22G | Full VLM, 260K / 158K KV (138K / 74K MTP-1) on RTX 5090 |
| 48 GB Mac | 3.6bpw-18G or 4.0bpw-19G | SSD NF4 PLE, 3.0–3.1 GiB process RSS snapshot, +0 MB swap on M4 Pro |
| 64 GB+ Mac | 4.0bpw-19G or 4.7bpw-22G | Resident NF4 PLE with 0 MB swap (4.7bpw-22G for lowest K=2 KL) |

| Platform | Sizing rule |
|---|---|
| NVIDIA CUDA | `<N>G` is a nominal GPU payload label (11.40→12G, 15.29→16G, 17.48→18G, 19.04→19G, 21.88→22G, 22.92→23G). Add 2–8 GiB for KV cache. |
| Apple Silicon | Allow ~20–25% headroom for macOS. On Macs with ≥ 48 GB unified memory and 0 MB swap, `UTQ_MLX_RESIDENT_PLE=auto` keeps the 10.13 GiB NF4 PLE resident (23.3 GiB process RSS on M5 Max for 4.0bpw-19G); smaller Macs stream PLE via `mmap` with 0 MB added swap. |

## Run a checkpoint

```bash
# 1. Download and verify locally first (core verifier is stdlib only)
hf download swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --local-dir ./qwen4-utq-4.0bpw-19G
utq verify ./qwen4-utq-4.0bpw-19G --strict-align --check-sha256

# 2. NVIDIA CUDA: vLLM container (requires NVIDIA Container Toolkit;
#    vllm/vllm-openai:nightly-x86_64 gives peak MTP-1 and ~15 GiB host RSS;
#    mount the verified local model read-only rather than exposing your full HF cache)
docker run --gpus all --rm -it --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/qwen4-utq-4.0bpw-19G:/model:ro" \
  --entrypoint bash vllm/vllm-openai:nightly-x86_64 -c '
    pip install -q utq==0.3.2 && \
    vllm serve /model --trust-remote-code --max-model-len 16384
  '

# 3. Apple Silicon: oMLX 0.8.7/0.8.8 wrapper (point --model-dir at the parent directory
#    containing your checkpoint; review checkpoint code before setting UTQ_OMLX_TRUST_DIR)
python -m pip install --no-deps utq==0.3.2
export UTQ_OMLX_TRUST_DIR=/path/to/models/Qwen4-35B-A3B-UTQ-4.0bpw-19G
utq omlx serve --model-dir /path/to/models --host 127.0.0.1 --port 8080

# 4. Standalone MLX for Qwen4 needs tiktoken and xgrammar
python -m pip install "utq[mlx,vlm]==0.3.2" tiktoken xgrammar
```

- **16 GB GPUs:** serve 2.0bpw-12G with `--language-model-only --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 8` and MTP off.
- **Deterministic batching:** opt in with `UTQ_VLLM_DETERMINISTIC_BATCH=1` (252/252 exact vs solo at −30.1% solo decode; default mode is 8/252 batched native); see [Qwen4 replay](../INTEGRATING.md#qwen4-replay).

## Public 6-slot lineup (`nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`)

| Hugging Face repo (`swbiggart/...`) | Kind | Active GPU (text / non-PLE) | Weight files (with NF4 PLE) | NVIDIA CUDA fit | Apple Silicon unified memory |
|---|---|---:|---:|---|---|
| [Qwen4-35B-A3B-UTQ-2.0bpw-12G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G) | Uniform (K=1) | 10.14 / 11.40 GiB | 21.54 GiB | **16 GB** (RTX 5080, LM-only, 48.4K KV) | 16–24 GB |
| [Qwen4-35B-A3B-UTQ-3.0bpw-16G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.0bpw-16G) | Uniform (K=1) | 14.03 / 15.29 GiB | 25.42 GiB | **24 GB** (RTX 3090, Full VLM, 129.5K KV) | 24–32 GB |
| [Qwen4-35B-A3B-UTQ-3.6bpw-18G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.6bpw-18G) | Per-expert (K=2, 3.59 bpw) | 16.22 / 17.48 GiB | 27.62 GiB | **24 GB** (RTX 4090 / RTX 3090, Full VLM, 38.2K–44.5K KV) | 32–48 GB (M4 Pro 48 GB) |
| [Qwen4-35B-A3B-UTQ-4.0bpw-19G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G) | Per-expert (K=2, 4.00 bpw) | 17.78 / 19.04 GiB | 29.17 GiB | **32 GB** (RTX 5090, 260K KV / 138K MTP-1) · 24 GB *(estimated, LM-only)* | **36–48 GB** (M4 Pro) · **64–128 GB** (M5 Max) |
| [Qwen4-35B-A3B-UTQ-4.7bpw-22G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.7bpw-22G) | Per-expert (K=2, 4.72 bpw) | 20.62 / 21.88 GiB | 32.02 GiB | **32 GB** (RTX 5090, 158K KV / 74K MTP-1) | 48–64 GB |
| [Qwen4-35B-A3B-UTQ-5.0bpw-23G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-5.0bpw-23G) | Uniform (K=1) | 21.66 / 22.92 GiB | 33.05 GiB | 32 GB+ | 48–64 GB+ |

## What ran on each machine (0.1.0 / 0.1.1 wheels)

| Machine | Recommended slot | Measured checkpoint | C=1 (Undrafted / MTP) | Key results |
|---|---|---|---|---|
| **RTX 5080 · 16 GB** (sm_120) | 2.0bpw-12G | 2.0bpw-12G (LM-only) | **208.5** / — | 562 C=4, 696 C=8, 8.6K long PF, **48.4K KV** (2.91 GiB), 15.0 GiB RSS |
| **RTX 3090 · 24 GB** (sm_86, 0.1.1) | 3.6bpw-18G (VLM) / 3.0bpw-16G (max KV) | 3.6bpw-18G · 3.0bpw-16G (Full VLM) | **131.4** / — · **142.0** / — | 328 / 349 C=4, 451 / 437 C=8, 5.3K / 5.4K long PF, **44.5K / 129.5K KV**, 14.7–15.1 GiB RSS, VLM PASS |
| **RTX 4090 · 24 GB** (sm_89) | 3.6bpw-18G (VLM) / 4.0bpw-19G *(est. LM-only)* | 3.6bpw-18G (Full VLM) | **196.4** / — | 531 C=4, 762 C=8, 11.7K long PF, **38.2K KV** (1.90 GiB), 14.8 GiB RSS, VLM PASS |
| **RTX 5090 · 32 GB** (sm_120) | 4.0bpw-19G or 4.7bpw-22G | 4.0bpw-19G · 4.7bpw-22G | **248.0 / 342.6** · **246.4 / 346.4** | 663 / 632 C=4, **912** / 883 C=8, 14.4K / 14.8K long PF, **260K / 158K KV** (138K / 74K MTP-1), 15.2–15.5 GiB RSS, VLM PASS |
| **A100 SXM4 · 40 GB** (sm_80, 0.1.1) | 5.0bpw-23G or 4.7bpw-22G | 4.0bpw-19G (Full VLM) | **133.1 / 186.8** | 91.5% MTP-1 accept, 340 C=4, 448 C=8, 9.1K long PF, **493K KV** (13.8 GiB), 15.2 GiB RSS, VLM PASS |
| **H100 PCIe · 80 GB** (sm_90, 0.1.1) | 5.0bpw-23G or 4.7bpw-22G | 4.0bpw-19G (Full VLM) | **163.1 / 217.5** | 85.3% MTP-1 accept, 410 C=4, 430 C=8, **17.4K long PF** (+20.0% cuBLAS), **1.76M KV** (48.4 GiB), 15.2 GiB RSS, VLM PASS |
| **RTX PRO 6000 Max-Q · 96 GB** (sm_120) | 5.0bpw-23G or 4.7bpw-22G | 4.0bpw-19G (`nightly` 0.1.1 / 0.1.0) | **227.1 / 311.5** · **238.3 / 333.6** | 614–650 C=4, 620–708 C=8 (`nightly`; 820 on `qwen4`), **16.5K long PF** (+11.6% cuBLAS; 18.1K at 4.4K via `utq bench`), 2.22M–2.24M KV, 15.5 GiB RSS, VLM PASS |
| **M4 Pro · 48 GB** | 3.6bpw-18G or 4.0bpw-19G | 3.6bpw-18G · 4.0bpw-19G | **54.7 / 60.5** · **53.0** / — | SSD NF4 PLE, 3.0 / 3.1 GiB process RSS, 797 / 778 long PF, 8/8 exact cold==warm (384 / 236 ms), +0 MB swap |
| **M5 Max · 128 GB** | 4.0bpw-19G or 4.7bpw-22G | 4.0bpw-19G · 4.5bpw (Sources) | **103.1 / 117.4** · **96.4 / 109.2** | Resident NF4 PLE, 23.3 GiB process RSS, 4,067 long PF (SSD mode: 98.8 tok/s, 4,289 long PF), 8/8 exact cold==warm (202 / 139 ms), 0 MB swap |
| **M5 Ultra · 512 GB** | 4.7bpw-22G or 5.0bpw-23G | 4.0bpw-19G | **91.1 / 121.5** | Resident NF4 PLE, 23.5 GiB process RSS, 6,128 long PF, 0 MB swap; native Metal 4 smoke PASS |

**Measurement notes:** CUDA C=1 is the 3-trial median of a single code prompt including TTFT; Apple Silicon oMLX C=1 is a 7-prompt pooled decode rate excluding TTFT. KV is aggregate allocated KV-cache capacity in tokens under the configured per-request limit (`max-model-len` 12K on RTX 5080, 16K on RTX 3090/4090/5090/A100/H100/PRO 6000). Mac RSS figures are process RSS snapshots (not full unified-memory allocation; Metal GPU buffers live outside process RSS). Long PF is cold prefill tok/s on the long prompt.

- **vLLM launch settings:** RTX 5080 used `--language-model-only --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 8`. RTX 3090, RTX 4090, and RTX 5090 ran Full VLM with GPU memory utilization 0.94, 0.94, and 0.93, a 16K context, and 16 sequences; A100 and H100 used 0.90. On 24 GB cards (RTX 3090 and RTX 4090), 3.6bpw-18G (38.2K–44.5K KV) and 3.0bpw-16G (129.5K KV on RTX 3090) are the verified Full VLM checkpoints; 4.0bpw-19G LM-only on 24 GB is an estimate (Full VLM was verified on 32 GB RTX 5090).
- **Prompt lengths:** short / long cold prefill is 2,916 / 11,556 tokens on CUDA vLLM and 2,750 / 10,850 tokens on Apple Silicon oMLX; cold==warm prompt-cache parity uses 10,854 tokens.

## Budget for more than the text core

- **Disk:** Deployed `.safetensors` weight files (including 10.13 GiB group-64 NF4 PLE, 0.83 GiB vision, 0.43 GiB NF4 MTP, and group-64 INT8 auxiliary projections) occupy **21.54–33.05 GiB**, plus ~15 MiB of JSON and tokenizer metadata (29.17 GiB weights / 29.19 GiB directory for 4.0bpw-19G). That saves 10.65 GiB vs FP8 PLE and ~29.7 GiB vs BF16 PLE.
- **Linux host RAM:** `utq.vllm` pins the 10.13 GiB NF4 PLE in host RAM with UVA zero-copy GPU gather. Total process RSS is **14.7–15.6 GiB** on `vllm:nightly` (~22.1 GiB on `vllm:qwen4`), so **32 GB of host RAM** is enough (vs 48–64 GB for FP8 PLE and ≥ 80 GB for BF16 PLE). On hosts with < 24 GiB total or < 15 GiB available RAM, `UTQ_VLLM_PLE_MMAP=auto` switches NF4 PLE to disk-backed `mmap` (with `--enforce-eager`, handled automatically by `utq serve`).
- **Apple Silicon:** `UTQ_MLX_RESIDENT_PLE=auto` keeps the 10.13 GiB NF4 PLE resident in unified memory on 48–512 GB Macs when swap is zero and headroom fits; otherwise it streams from disk via `mmap` (force with `UTQ_MLX_RESIDENT_PLE=0`) with 0 MB added swap.
- **Two machines:** pick a checkpoint that fits the smaller machine; the same directory runs on Linux CUDA and Apple Silicon without re-encoding.
- **Resize or re-mix locally:** pass `utq mix --local-checkpoint <dir>` to shrink, expand, or domain re-mix an existing complete checkpoint on CPU without downloading the BF16 base (add `--minimize-diff` to minimize remote delta fetches).

[Hardware coverage](verification.md) · [Quality and speed tables](benchmarks/qwen4-35b-a3b.md) · [Troubleshooting](faq.md)
