# Benchmarks

Evaluation receipts and serving benchmarks, per model.

## Published model receipts

**[Qwen4-35B-A3B](qwen4-35b-a3b.md)** — UTQ 0.1.0 lineup + 0.2.0 8/12/16 GB QuantMark `fast_core` & PV-Tuning receipts
- **Quality:** 39 checkpoints on one frozen BF16-PLE teacher cache (401,493 total scored tokens: 253,593 Multi-domain + 147,900 WikiText-2), sized strictly by integer pure-text tensor bytes.
- **Blind OOD:** sealed 6-genre promotion gate (240 held-out documents).
- **Deployed PLE:** group-64 NF4 per-layer embedding (`nf4_ple_gs64`) scores reported separately from matched BF16-PLE scores.
- **Serving:** vLLM (NVIDIA CUDA) and `utq omlx serve` / `utq.mlx` (Apple Silicon), plus live VLM image smokes.

Teacher NLL is identical (`max|Δteacher_nll| = 0.0`) across the 36 CUDA-evaluated checkpoints; the 3 MLX-evaluated oQh rows use the same `panel_sha256` and token sequences, with `max|Δteacher_nll| <= 0.00112` (Multi-domain) / ≤ 0.00030 (WikiText-2).

## Evaluation methodology (`utq eval` and `utq compare`)

`utq eval` measures quantization drift against an unmodified BF16 reference teacher using unclamped IEEE-754 float64 `KL(P_BF16 || Q_quant)` over the full vocabulary:

- **Metrics recorded (`utq.eval_report.v1`):** Forward KL, Reverse KL, Top-1 and Top-5 token agreement, confident-flip rate (teacher `P_max >= 0.90` by default), ΔPPL on WikiText-2, `torch.cuda.mem_get_info` VRAM deltas, `source_ple_encoding`, `runtime_ple_dtype`, `active_ple_dtype`, `evaluation_identity` fingerprints, and per-document statistics.
- **Symmetric logit parity:** `lm_head` outputs are promoted symmetrically to FP32 by default (`--no-fp32-lm-head` disables the hook).
- **Explicit reasoning-mode control:** Pass `--no-thinking` or `--thinking` to lock `enable_thinking` in `tokenizer.apply_chat_template` on reasoning-capable tokenizers so chat-formatted panels never drift silently across tokenizer defaults.
- **Cross-engine comparison:** Any inference engine can emit `utq.eval_report.v1` JSON and be compared with pure-stdlib `utq compare`, which enforces matching `panel_sha256`, identical `doc_id` sets, compatible complete PLE/evaluation identities, and a default minimum of `--min-docs 10` before reporting paired-document bootstrap confidence intervals (10,000 replicates by default).

```bash
# Evaluate a checkpoint against a BF16 teacher on WikiText-2 and a multi-domain panel
# (--teacher-revision is optional for Hub repo IDs; pin TEACHER_COMMIT for local directories)
utq eval ./model-utq --teacher ./model-bf16 --teacher-revision "${TEACHER_COMMIT:?Set TEACHER_COMMIT first}" \
  --teacher-cache ./teacher-cache \
  --wikitext ./wikitext2_test_raw.txt \
  --panel ./open_multi_domain_v1.jsonl \
  --no-thinking \
  --output-json ./utq_eval.json --output-md ./utq_eval.md

# Pure-stdlib paired-document bootstrap comparison (no PyTorch or GPU required)
utq compare ./utq_eval.json ./baseline_eval.json \
  --output-json ./comparison.json --output-md ./comparison.md
```
