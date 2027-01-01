# UTQ FAQ

## Can I move the same checkpoint from NVIDIA to a Mac?

Yes. Every UTQ `utq.v1` Qwen4 checkpoint — all 6 public slots and any custom `utq mix` build — runs unmodified on NVIDIA CUDA (vLLM, `utq.hf`, `libutq_cuda_runtime.so`) and Apple Silicon (`utq omlx serve`, `utq.mlx`, `libutq_metal_runtime.dylib`).

Copy the full checkpoint directory with symlinks resolved and without macOS `._` files, then install the backend for each machine from the [run instructions](../README.md#run-a-utq-checkpoint). Generated token streams can differ across platforms because CUDA and Metal use different kernels and reduction orders.

## What does `<N>G` mean in Qwen4-35B-A3B-UTQ-4.0bpw-19G, and why is the download 29.2 GiB?

`<N>G` is a nominal label for the GPU-resident non-PLE payload (measured: 11.40→12G, 15.29→16G, 17.48→18G, 19.04→19G, 21.88→22G, 22.92→23G). The remaining 10.13 GiB is the group-64 NF4 per-layer embedding (PLE) table, which stays offloaded in pinned host RAM on Linux vLLM or resident/mmap on Apple Silicon.

Breakdown for **4.0bpw-19G**:

| Component | Size | Where it lives |
|---|---:|---|
| Pure text core | 17.78 GiB | GPU VRAM / unified memory |
| GPU non-PLE payload (+ 0.83 GiB vision + 0.43 GiB NF4 MTP) | 19.04 GiB | GPU VRAM / unified memory |
| Weight files total (+ 10.13 GiB NF4 PLE; directory 29.19 GiB w/ metadata) | 29.17 GiB | PLE in host RAM on vLLM; resident or `mmap` on Mac |

On physical NVIDIA GPUs, allow 2–8 GiB for KV cache: 3.6bpw-18G runs Full VLM on RTX 4090 24 GB (38.2K KV), 4.0bpw-19G runs Full VLM on RTX 5090 32 GB (260K KV / 138K MTP-1; `--language-model-only` on 24 GB), and 4.7bpw-22G runs Full VLM on RTX 5090 32 GB (158K KV / 74K MTP-1). Workstation RTX PRO 6000 simulated 24 GB / 32 GB VRAM caps are labeled separately in [verification.md](verification.md). See [hardware-guide.md](hardware-guide.md) for Mac unified-memory picks.

## Which public slot should I pick, and when should I use UTQ-Sources?

- **Best all-genre accuracy (K=2 per-expert):** Pick **3.6bpw-18G**, **4.0bpw-19G**, or **4.7bpw-22G** — all three passed the blind 6-genre OOD gate (≤ +3.0% per genre). See the [quick picks table](hardware-guide.md#quick-picks) by VRAM/RAM tier.
- **Uniform K=1 slots:** Pick **2.0bpw-12G** for 16 GB NVIDIA GPUs (`--language-model-only`, 48.4K KV on RTX 5080), **3.0bpw-16G** for max-KV 24 GB GPUs or 24–32 GB Macs, or **5.0bpw-23G** as the highest-precision ceiling anchor.
- **Custom budgets or domains:** Use [swbiggart/Qwen4-35B-A3B-UTQ-Sources](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources) to replay a published recipe (`utq mix --recipe`), solve a custom GiB or domain blend (`--domain 0.7:code,0.3:tools` or `utq trace-router` — custom mixes are unvalidated until scored with `utq eval`), or pull uniform 2.5 / 3.5 / 4.0 / 4.5 bpw branches directly.

## How do I check my download?

Run `utq verify ./checkpoint --strict-align --check-sha256` on the complete local directory. If verification reports missing or mismatched shards, re-download the same revision into a clean directory. Keep shards from different checkpoints in separate directories unless splicing intentionally through `utq index` and `utq mix`.

## Why does vLLM fail to start?

Install `utq==0.3.2` inside the Qwen4 vLLM container (check with `python -m pip show utq`) and confirm the log shows `UTQMoEMethod` on all 40 MoE layers and `UTQNF4PLEMethod` / `UTQInt8PLEMethod` for quantized PLE. A read-only weights mount still needs a writable Python module cache (pass `-e HF_MODULES_CACHE=/tmp/hf-modules` to Docker). Run `utq doctor` to verify hardware readiness and `utq serve <model> --dry-run` to inspect memory-safe defaults.

For a memory error, check both host RAM (14.8–15.6 GiB RSS on `vllm:nightly`, ~22.1 GiB on `vllm:qwen4`, with NF4 PLE pinned on CPU) and GPU VRAM. On Linux hosts below 24 GiB total or 15 GiB available host RAM, `UTQ_VLLM_PLE_MMAP=auto` switches NF4 PLE to disk-backed `mmap` storage (with `--enforce-eager` added automatically by `utq serve`). For `int8_ple_gs64`, `UTQ_VLLM_PLE_MMAP=auto` enables disk-backed `mmap` below 32 GiB total or 25 GiB available host RAM. On a 16 GB GPU (RTX 5080), launch 2.0bpw-12G with `--language-model-only --gpu-memory-utilization 0.95 --max-model-len 12288 --max-num-seqs 8` and MTP off. Hyper-connections already stay packed by default (`UTQ_VLLM_INT8_HC=1`, saving ~337 MiB); on very tight VRAM, also set `UTQ_VLLM_INT8_GDN=1` (~248 MiB saved).

## Why does the Mac example report a missing module?

Use a native arm64 Python 3.11+ environment on macOS 15 or later and install all extras into the same environment as `utq`:

```bash
python -m pip install "utq[mlx,vlm]==0.3.2" tiktoken xgrammar
```

The standalone `utq.mlx` fleet checks were verified with Python 3.12, mlx 0.33.0, mlx-lm 0.32.2, mlx-vlm 0.8.5, `tiktoken`, and `xgrammar`.

## Why is UTQ prefill fast despite trellis decoding?

Single-token decode is memory-bandwidth-bound, so on-the-fly register decoding inside the GEMV kernel avoids extra weight traffic. Multi-token prefill crosses over into compute-bound arithmetic intensity: each independent `TILE_32x8` trellis tile is unpacked once per tile or expert and reused across tens to hundreds of tokens.

Above `UTQ_MOE_PREFILL_THRESHOLD=33` in serving, CUDA runs tiled BF16 Tensor Core GEMMs with empty-tile skipping and crosses over to dequant-then-cuBLAS inside a reusable L2-sized dequant workspace starting at `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E=96` routed slots per expert. On M5-family Apple Silicon, `MultiRate` prefill dispatches parallel `BM=64` lane-major Metal 4 NAX tiles from 4,096 routed slots. Neither backend converts the checkpoint on disk.

## Does speculative decoding preserve output?

- **Verified (C=1 greedy token IDs match undrafted decode):** `utq omlx serve` matched 84/84 C=1 sequences on M5 Ultra (3 passes), 7/7 prompts in both passes on M5 Max (SSD/resident OFF, Lightning MTP, DFlash2), and 7/7 prompts in both passes on M4 Pro (OFF, Lightning MTP, DFlash2); standalone `utq.mlx` matched 7/7 prompts (OFF and causal DFlash2) plus single-prompt MTP-1 checks across M4 Pro, M5 Max, and M5 Ultra.
- **Not guaranteed:** Concurrent C > 1 batching on the UTQ checkpoint is not batch-invariant even for the unfused `UTQ_OMLX_FUSED=0` control (19/48 matching own C=1 vs 23/48 fused; 22/48 fused vs same-batch unfused; native oMLX formats were not tested at C > 1). Identical greedy token streams also do not bound ULP-level logit differences, and stock vLLM speculative decoding can change greedy tokens on some prompts — keep drafting off for strict cross-engine token comparisons.

## Does lower KL mean better answers?

Forward KL measures how closely quantized next-token probabilities match the BF16 teacher. It does not directly measure downstream task benchmarks, and pooled KL can hide domain-level tradeoffs (which is why diagnostic K=2 2.5bpw / 3.5bpw mixes that regressed `caselaw` and exceeded the +3% cap on `unseen_langs` were not promoted to public slots). Review [per-domain scores, sealed OOD results, and paired intervals](benchmarks/qwen4-35b-a3b.md) and test representative prompts for your workload.

## How do I report a problem?

Open a [GitHub issue](https://github.com/swbiggart/utq/issues) with the checkpoint repo/revision, `utq --version`, OS, hardware and memory, backend versions, exact command, and smallest reproducing input. Remove access tokens, private prompts, and local paths.
