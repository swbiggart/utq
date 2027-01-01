# Reproducing the Qwen4 comparison

Every Qwen4 quality number is scored against one frozen BF16 teacher cache (2026-12-20) and sized by **integer pure-text tensor bytes** (excluding PLE, vision, MTP, and container headers or padding in every format). The comparison covers:

- **UTQ 0.1.0 uniform K=1 source tiers:** 2.0–5.0 bpw in Qwen4-35B-A3B-UTQ-Sources, calibrated with the 1,516-document consensus pack.
- **Promoted K=2 per-expert slots:** 3.6bpw-18G, 4.0bpw-19G, and 4.7bpw-22G, with closed-form FP64 scale refit and `int8_gs64` auxiliary projections.
- **Other quantization formats:** scored with matched-control BF16 PLE on the same cache.

Teacher NLL is identical (`max|Δteacher_nll| = 0.0`) across all 36 CUDA-evaluated checkpoints. The 3 MLX-evaluated oQh rows use identical `panel_sha256` and token sequences, with cross-backend `max|Δteacher_nll| <= 0.00112` Panel / ≤ 0.00030 WT2.

On this like-for-like basis:

- Against a larger Unsloth UD peer, **UTQ 3.0bpw-16G** (14.0280 GiB pure text) vs **Unsloth UD-Q2_K_XL** (14.5880 GiB pure text, 0.5600 GiB larger) measures a **16.68% [14.18%, 19.12%]** Multi-domain KL reduction and **9.80% [8.53%, 11.07%]** WikiText-2 KL reduction.
- Against the nearest EXL3 checkpoint, **UTQ 3.0bpw-16G** (14.0280 GiB pure text) vs **EXL3 3.17 bpw** (13.8773 GiB pure text, **0.1507 GiB smaller** than UTQ 3.0bpw-16G) measures a **24.76% [22.33%, 27.14%]** Multi-domain KL reduction and **9.03% [7.74%, 10.29%]** WikiText-2 KL reduction.

## Check paired intervals on CPU

Download the evaluation reports from [swbiggart/utq-eval-public-v1](https://huggingface.co/datasets/swbiggart/utq-eval-public-v1) and run `utq compare` (stdlib only; no GPU or model weights). Record the dataset revision when sharing results.

```bash
python -m pip install "utq[hub]==0.3.2"
hf download swbiggart/utq-eval-public-v1 --repo-type dataset --local-dir ./utq-eval-public-v1
cd utq-eval-public-v1
shasum -a 256 -c SHA256SUMS.txt
utq compare ./utq_3p0_eval.json ./exl3_3p17_eval.json \
  --bootstrap 10000 --seed 20261215 --output-json ../paired.json --output-md ../paired.md
```

| Panel | Paired documents | Scored tokens | UTQ 3.0bpw-16G KL (14.03 GiB) | EXL3 3.17 KL (13.88 GiB) | Relative reduction (95% interval) |
|---|---:|---:|---:|---:|---:|
| Multi-domain | 360 | 253,593 | 0.0245067 | 0.0325700 | 24.76% [22.33%, 27.14%] |
| WikiText-2 | 580 | 147,900 | 0.0963283 | 0.1058954 | 9.03% [7.74%, 10.29%] |

### Absolute and relative changes

`utq compare` reports **absolute** changes in nats, candidate first. The **relative** reduction is `100 × (1 − Candidate KL / Reference KL)` on unrounded numbers. The Pareto charts plot the signed KL change instead (opposite sign, so -24.8% favors UTQ) next to the exact pure-text Δ GiB.

To reproduce [the relative intervals](benchmarks/qwen4-35b-a3b-paired-gaps.csv):

1. Sort each report's `doc_stats` by `doc_id`.
2. Verify identical panel hashes, document IDs, token counts, and complete PLE/evaluation identities (`active_ple_dtype`, `source_ple_encoding`, `runtime_ple_dtype`), plus `max|Δteacher_nll| < 1e-6` for CUDA-evaluated pairs (≤ 0.00112 Panel / ≤ 0.00030 WT2 for MLX-evaluated oQh rows on identical token sequences and `panel_sha256`).
3. Initialize Python `random.Random(20261215)` and draw 10,000 paired resamples with replacement, using `N` successive `randrange(N)` calls per draw.
4. Sum `sum_kl` per arm within each draw, take the relative reduction, and report the linearly interpolated 2.5th and 97.5th percentiles.

## Score a checkpoint from scratch

Run the [evaluation commands](benchmarks/qwen4-35b-a3b.md#reproducing-results) against the pinned BF16 teacher `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920` with `--no-thinking`, symmetric FP32 `lm_head`, and unclamped IEEE-754 FP64 KL.

Keep **matched-control BF16 PLE**, **deployed group-64 NF4 PLE (`nf4_ple_gs64`)**, and **Official F8_E4M3 FP8 PLE** evaluations separate. `utq eval` records `source_ple_encoding`, `runtime_ple_dtype`, `active_ple_dtype`, and `evaluation_identity` fingerprints in `utq.eval_report.v1`, and `utq compare` refuses to pair reports with mismatched or incomplete PLE identities unless `--allow-teacher-mismatch` is passed.

## Compare serving performance

- **Record:** hardware, driver, checkpoint repo/revision, `utq --version`, wheel/library SHA-256, backend version, context limit, concurrency, exact prompt token length, generated tokens, prefix-cache state, and draft settings. Keep the same prompt across arms, report prefill separately from decode, and say whether C=1 is single-prompt, 3-trial median, or multi-prompt pooled.
- **NVIDIA:** UTQ 0.1.0 final-wheel vLLM checks ran in `vllm/vllm-openai:nightly-x86_64` (physical RTX 5090, RTX PRO 6000, RTX 4090, RTX 5080; short/long cold prefill prompts of 2,916 / 11,556 tokens) and `vllm/vllm-openai:qwen4` (RTX PRO 6000) on deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64` checkpoints with default `UTQ_VLLM_INT8_HC=1, UTQ_VLLM_INT8_GDN=0` and CUDA Graphs on. Earlier pre-NF4 Official F8_E4M3 FP8 PLE sweeps (`673f8e73` source on RTX PRO 6000, `ce7930db` wheel on RTX 5090 / 4090 / 5080) remain archived separately in `qwen4-35b-a3b-throughput.csv`.
- **Apple Silicon:** UTQ 0.1.0 final-wheel `utq omlx serve` runs on M5 Ultra (512 GB), M5 Max (128 GB), and M4 Pro (48 GB) used unmodified oMLX 0.8.7 on deployed `nf4_ple_gs64` + `int8_gs64` + `nf4_mtp_gs64` checkpoints (7-prompt pooled C=1, short/long cold prefill prompts of 2,750 / 10,850 tokens, 10,854-token warm-cache parity, `iogpu.wired_limit_mb == 0`, Δswap = 0.00 MB). Earlier pre-NF4 Official FP8 PLE `utq omlx serve` (2,345–2,348 / 9,286–9,289 token prompts) and standalone `utq.mlx` sweeps (`9aa83483` / `14af8a60`) remain archived separately.
- **Raw reports:** always save `utq eval` JSON with `--output-json FILE` (`--json` stdout omits `doc_stats`), and pin `--teacher-revision` so `evaluation_identity` binds both arms to the exact same teacher cache, `source_ple_encoding`, and `active_ple_dtype`.

## Reproduce a UTQ 0.3.0 encode

- **Install:** `pip install "utq[hf]==0.3.0" datasets` (`datasets` is required for `--dataset pv-mix`).
- **Deterministic encoding:** pass `--deterministic` on `utq convert`, `utq quantize`, `utq calibrate`, or `utq tune run` to enforce fixed seeds and deterministic backend reduction order.
- **Disjoint PV-Tuning gate:** build corpora with `utq tune build-corpus --dataset pv-mix --eval-scrub ... -o ./pv_corpus.jsonl` so the generated manifest records exact source digests, `corpus_sha256`, and `zero_overlap: true`, then verify candidates with `utq tune gate --corpus-manifest ... --candidate-manifest ...` across `fast_core`, blind `xood`, and `wt2` (exit `1` on `REJECT`).
- **Encoder provenance** is recorded in `python/utq/pack/equivalent_encoder_tags.json`. The checkout registers
  CUDA `b54f96f3f3b6` and Metal `metal_049401700e1c` for shard pool reuse with 0.3.0 builds on the same backend.
  These include 0.3.2 pre-bump tags (`0753d504fa62`, `metal_a70e41eb30a1`), 0.3.1 source tags
  (`8f44b5c7dd38`, `metal_66813f69d43f`), published 0.3.0 release wheel tags
  (`93b2ca11d8d0`, `b37ec0302f67`, `metal_ee00ca491ad5`),
  earlier 0.3.0 source tags `185d710a87e2` and `metal_5f0a3ee9b97a`, and earlier Linux CUDA wheel builds
  `c05597651ee3` and `757f9a13464d`.
  Release wheels and the source distribution add that release's two Linux binary tags. The macOS wheel also
  adds its Metal tag. Reusing a shard from an earlier wheel requires that wheel's tag in the same backend group.
  Local resume requires an exact tag. See [encoder tags](verification.md#utq-030-encoder-tags-and-multi-family-verification)
  for the builds accepted by `utq finalize` and `utq mix`.
