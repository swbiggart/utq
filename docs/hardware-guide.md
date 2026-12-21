# Choosing a Qwen4-35B-A3B checkpoint

Encoding your own model instead? See [Encode a model](../README.md#encode-a-model).

Verified on the final UTQ 0.1.0 wheel on **RTX 5090**, **RTX PRO 6000 Max-Q**, **RTX 4090**, **RTX 5080**, **M5 Ultra**, **M5 Max**, and **M4 Pro**. Wheel digests and earlier pre-release checks (H100, A100, RTX 3090) are in [verification.md](verification.md).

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
    pip install -q utq==0.1.0 && \
    vllm serve /model --trust-remote-code --max-model-len 16384
  '

# 3. Apple Silicon: oMLX 0.8.7 wrapper (point --model-dir at the parent directory
#    containing your checkpoint; review checkpoint code before setting UTQ_OMLX_TRUST_DIR)
python -m pip install --no-deps utq==0.1.0
export UTQ_OMLX_TRUST_DIR=/path/to/models/Qwen4-35B-A3B-UTQ-4.0bpw-19G
utq omlx serve --model-dir /path/to/models --host 127.0.0.1 --port 8080

# 4. Standalone MLX for Qwen4 needs tiktoken and xgrammar
python -m pip install "utq[mlx,vlm]==0.1.0" tiktoken xgrammar
```

- **16 GB GPUs:** serve 2.0bpw-12G with `--language-model-only --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 8` and MTP off.
- **Deterministic batching:** opt in with `UTQ_VLLM_DETERMINISTIC_BATCH=1` (252/252 exact vs solo at −30.1% solo decode; default mode is 8/252 batched native); see [Qwen4 replay](../INTEGRATING.md#qwen4-replay).

## Public 6-slot lineup (`nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64`)

| Hugging Face repo (`swbiggart/...`) | Kind | Active GPU (text / non-PLE) | Weight files (with NF4 PLE) | NVIDIA CUDA fit | Apple Silicon unified memory |
|---|---|---:|---:|---|---|
| [Qwen4-35B-A3B-UTQ-2.0bpw-12G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G) | Uniform (K=1) | 10.14 / 11.40 GiB | 21.54 GiB | **16 GB** (RTX 5080, LM-only, 48.4K KV) | 16–24 GB |
| [Qwen4-35B-A3B-UTQ-3.0bpw-16G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.0bpw-16G) | Uniform (K=1) | 14.03 / 15.29 GiB | 25.42 GiB | 24 GB *(estimated, max KV)* | 24–32 GB |
| [Qwen4-35B-A3B-UTQ-3.6bpw-18G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-3.6bpw-18G) | Per-expert (K=2, 3.59 bpw) | 16.22 / 17.48 GiB | 27.62 GiB | **24 GB** (RTX 4090, Full VLM, 38.2K KV) | 32–48 GB (M4 Pro 48 GB) |
| [Qwen4-35B-A3B-UTQ-4.0bpw-19G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G) | Per-expert (K=2, 4.00 bpw) | 17.78 / 19.04 GiB | 29.17 GiB | **32 GB** (RTX 5090, 260K KV / 138K MTP-1) · 24 GB *(estimated, LM-only)* | **36–48 GB** (M4 Pro) · **64–128 GB** (M5 Max) |
| [Qwen4-35B-A3B-UTQ-4.7bpw-22G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.7bpw-22G) | Per-expert (K=2, 4.72 bpw) | 20.62 / 21.88 GiB | 32.02 GiB | **32 GB** (RTX 5090, 158K KV / 74K MTP-1) | 48–64 GB |
| [Qwen4-35B-A3B-UTQ-5.0bpw-23G](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-5.0bpw-23G) | Uniform (K=1) | 21.66 / 22.92 GiB | 33.05 GiB | 32 GB+ | 48–64 GB+ |

## What ran on each machine (final 0.1.0 wheel)

| Machine | Recommended slot | Measured checkpoint | C=1 (Undrafted / MTP) | Key results |
|---|---|---|---|---|
| **RTX 5080 · 16 GB** | 2.0bpw-12G | 2.0bpw-12G (LM-only) | **208.5** / — | 562 C=4, 696 C=8, 8.6K long PF, **48.4K KV** (2.91 GiB), 15.0 GiB RSS |
| **RTX 4090 · 24 GB** (sm_89) | 3.6bpw-18G (VLM) / 4.0bpw-19G *(est. LM-only)* | 3.6bpw-18G (Full VLM) | **196.4** / — | 531 C=4, 762 C=8, 11.7K long PF, **38.2K KV** (1.90 GiB), 14.8 GiB RSS, VLM PASS |
| **RTX 5090 · 32 GB** (sm_120) | 4.0bpw-19G or 4.7bpw-22G | 4.0bpw-19G · 4.7bpw-22G | **248.0 / 342.6** · **246.4 / 346.4** | 663 / 632 C=4, **912** / 883 C=8, 14.4K / 14.8K long PF, **260K / 158K KV** (138K / 74K MTP-1), 15.2–15.5 GiB RSS, VLM PASS |
| **RTX PRO 6000 Max-Q · 96 GB** | 5.0bpw-23G or 4.7bpw-22G | 4.0bpw-19G (`nightly` / `qwen4`) | **238.3 / 333.6** · **226.0 / 293.9** | 650 C=4, 708 / 820 C=8, 15.1K long PF, 2.24M KV, 15.6 GiB RSS (`nightly`) / ~22.1 GiB (`qwen4`), VLM PASS |
| **M4 Pro · 48 GB** | 3.6bpw-18G or 4.0bpw-19G | 3.6bpw-18G · 4.0bpw-19G | **54.7 / 60.5** · **53.0** / — | SSD NF4 PLE, 3.0 / 3.1 GiB process RSS, 797 / 778 long PF, 8/8 exact cold==warm (384 / 236 ms), +0 MB swap |
| **M5 Max · 128 GB** | 4.0bpw-19G or 4.7bpw-22G | 4.0bpw-19G · 4.5bpw (Sources) | **103.1 / 117.4** · **96.4 / 109.2** | Resident NF4 PLE, 23.3 GiB process RSS, 4,067 long PF (SSD mode: 98.8 tok/s, 4,289 long PF), 8/8 exact cold==warm (202 / 139 ms), 0 MB swap |
| **M5 Ultra · 512 GB** | 4.7bpw-22G or 5.0bpw-23G | 4.0bpw-19G | **91.1 / 121.5** | Resident NF4 PLE, 23.5 GiB process RSS, 6,128 long PF, 0 MB swap; native HybridAFD Metal 4 smoke PASS |

**Measurement notes:** CUDA C=1 is the 3-trial median of a single code prompt including TTFT; Apple Silicon oMLX C=1 is a 7-prompt pooled decode rate excluding TTFT. KV is aggregate allocated KV-cache capacity in tokens under the configured per-request limit (`max-model-len` 12K on RTX 5080, 16K on RTX 4090/5090/PRO 6000). Mac RSS figures are process RSS snapshots (not full unified-memory allocation; Metal GPU buffers live outside process RSS). Long PF is cold prefill tok/s on the long prompt.

- **Earlier pre-release checks** (H100, A100, RTX 3090): see [verification.md](verification.md).
- **vLLM launch settings:** RTX 5080 used `--language-model-only --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 8`. RTX 4090 and RTX 5090 ran Full VLM with GPU memory utilization 0.94 and 0.93, a 16K context, and 16 sequences. On a physical 24,564 MiB RTX 4090, 3.6bpw-18G is the verified Full VLM checkpoint; 4.0bpw-19G LM-only on 24 GB is an estimate (Full VLM was verified on 32 GB RTX 5090).
- **Prompt lengths:** short / long cold prefill is 2,916 / 11,556 tokens on CUDA vLLM and 2,750 / 10,850 tokens on Apple Silicon oMLX; cold==warm prompt-cache parity uses 10,854 tokens.

## Budget for more than the text core

- **Disk:** Deployed `.safetensors` weight files (including 10.13 GiB group-64 NF4 PLE, 0.83 GiB vision, 0.43 GiB NF4 MTP, and group-64 INT8 auxiliary projections) occupy **21.54–33.05 GiB**, plus ~15 MiB of JSON and tokenizer metadata (29.17 GiB weights / 29.19 GiB directory for 4.0bpw-19G). That saves 10.65 GiB vs FP8 PLE and ~29.7 GiB vs BF16 PLE.
- **Linux host RAM:** `utq.vllm` pins the 10.13 GiB NF4 PLE in host RAM with UVA zero-copy GPU gather. Total process RSS is **14.8–15.6 GiB** on `vllm:nightly` (~22.1 GiB on `vllm:qwen4`), so **32 GB of host RAM** is enough (vs 48–64 GB for FP8 PLE and ≥ 80 GB for BF16 PLE).
- **Apple Silicon:** `UTQ_MLX_RESIDENT_PLE=auto` keeps the 10.13 GiB NF4 PLE resident in unified memory on 48–512 GB Macs when swap is zero and headroom fits; otherwise it streams from disk via `mmap` (force with `UTQ_MLX_RESIDENT_PLE=0`) with 0 MB added swap.
- **Two machines:** pick a checkpoint that fits the smaller machine; the same directory runs on Linux CUDA and Apple Silicon without re-encoding.

[Hardware coverage](verification.md) · [Quality and speed tables](benchmarks/qwen4-35b-a3b.md) · [Troubleshooting](faq.md)
