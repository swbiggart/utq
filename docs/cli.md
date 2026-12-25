# CLI reference

`utq` has 23 top-level subcommands, grouped below by workflow (`utq convert` is the default single-command path from source checkpoint to verified `utq.v1` output; `utq tune` nests `run`, `build-corpus`, and `gate`; `utq index` nests `build`, `verify`, `stats`, and `plan`; `utq mlx` nests `generate` and `serve`). Planning, hardware checks, serving wrappers, benchmarking, completion, finalization, inspection, verification, comparison, and model-card commands need only the Python 3.9+ standard library; calibration, quantization, tuning, evaluation, and MLX serving load their optional extras lazily.

## Global options and exit codes

```text
utq [-h] [-V] [--agent-guide] [-q] [--color {auto,always,never}] [--debug] COMMAND ...
```

- `-h`, `--help` — Print help and exit.
- `-V`, `--version` — Print the installed `utq` version and exit.
- `--agent-guide` — Print the bundled operator guide for coding agents (prefixed with `<!-- utq <version> -->`) and exit `0`.
- `-q`, `--quiet` — Suppress progress output and informational stderr diagnostics (accepted on root, group, and leaf subcommands, except `utq omlx serve` passthrough arguments after `serve`).
- `--color {auto,always,never}` — Control ANSI-16 color output (`auto` respects `NO_COLOR`, `TERM=dumb`, `FORCE_COLOR`/`CLICOLOR_FORCE`, and TTY detection; `NO_COLOR` and `--color=never` also disable live cursor-rewriting TUI mode; `--color=always` colors static output only). Accepted on root, group, and leaf subcommands except `utq omlx serve` passthrough arguments after `serve`.
- `--debug` — Print full Python tracebacks on errors instead of formatted single-line diagnostics.

**JSON output and errors:** with `--json`, commands print a single JSON document on stdout (progress and warnings go to stderr). On error, `--json` writes `{"ok": false, "error": "...", "code": "ERR_..."}` (with optional `"cmd"` on parsed subcommands and optional `"hint"`) to stdout with empty stderr and returns the matching non-zero exit code.

| Exit code | Meaning |
|---:|---|
| `0` | Success (or clean pipe close on `BrokenPipeError`) |
| `1` | Runtime, I/O, verification, or promotion-gate `REJECT` failure (server wrappers `serve`, `omlx`, and `mlx serve` forward the child exit status) |
| `2` | Argument/usage error, missing optional Python dependency, or missing CUDA `nvcc` / Apple Silicon Metal toolchain |
| `130` | Interrupted (`Ctrl-C` / `KeyboardInterrupt`) |
| `137` | Process killed by OS `SIGKILL` (commonly out-of-memory / OOM killer) |
| `143` | Process terminated by OS `SIGTERM` |

---

## Create

`utq convert` is the default single-command workflow for encoding a checkpoint start-to-finish. Use `plan`, `calibrate`, `quantize`, `finalize`, and `tune` individually for multi-budget Hessian reuse, `--shard-pool` sweeps, or custom pipelines.

### `utq convert`

Default end-to-end command: convert a BF16 Hugging Face checkpoint into a verified `utq.v1` checkpoint in one step (`plan -> calibrate -> quantize -> finalize -> verify -> optional PV-Tuning` into `<output>-pv`). Renders `render_plan` and live Horizon TUI progress across every phase on interactive stderr (pass `--no-tui` or `UTQ_NO_TUI=1` for plain logs, or `--json` for pure JSON on stdout).

**Execution routes:** `pre_captured` runs quantization directly when `--hessian-dir` or `--allow-rtn-fallback` is set; `inline` runs calibration and quantization in one wave pass (default for standard CUDA runs and for all inline `--mode sequential` runs on CUDA or Apple Silicon Metal/MPS); `two_step` captures a temporary or `--save-hessians-dir` Hessian pack before calling quantization (default for standard Apple Silicon runs, `--save-hessians-dir`, or plans with `embed`/`lm_head` adjustments).

```text
utq convert [MODEL] -o DIR (-b SPEC | --target-gib GIB | --target-bpw BPW | --plan FILE | --device-memory-gib GIB) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required | Source Hugging Face checkpoint directory |
| `--output DIR` | `-o` | required | Output directory for finalized `utq.v1` checkpoint |
| `--bpw SPEC` | `-b` | — | Uniform half-bit bpw (1.0–6.0) or layer range map (e.g. `0-3:3.5,4-39:2.5`) |
| `--target-gib GIB` | — | — | Target total resident memory footprint in GiB |
| `--target-bpw BPW` | — | — | Target average quantized bits per weight (1.0–6.0) |
| `--plan FILE` | — | — | Existing `utq_plan.json` from `utq plan` |
| `--device-memory-gib GIB` | — | — | Per-device VRAM or unified memory budget in GiB (mutually exclusive with `--bpw`/`--target-gib`/`--target-bpw`/`--plan`) |
| `--max-model-len INT` | — | `8192` | Maximum sequence length for `--device-memory-gib` KV-cache budgeting |
| `--tensor-parallel-size INT` | `-tp` | `1` | Tensor-parallel device count for `--device-memory-gib` |
| `--kv-cache-dtype {fp8,auto,bf16}` | — | `fp8` | KV-cache dtype for `--device-memory-gib` |
| `--gpu-memory-utilization FLOAT` | — | `0.90` | Usable device memory fraction in `[0.10, 0.99]` |
| `--reserve-gib GIB` | — | auto | Optional per-device runtime/activation reserve override in GiB |
| `--kv-gib GIB` / `--fixed-overhead-gib GIB` | — | 0.0 / 0.0 | Extra KV-cache and fixed runtime reserves in GiB (for planning modes) |
| `--min-bpw BPW` / `--max-bpw BPW` | — | 2.0 / 6.0 | Half-bit bounds in 1.0–6.0 bpw when planning |
| `--offload-pattern REGEX` | — | none | Repeatable regex for tensors offloaded outside the resident budget |
| `--dataset {mix}` | — | `mix` | Built-in 3-way mix preset (default when no `--corpus`, `--hessian-dir`, or RTN flag is given) |
| `--corpus FILE` | — | none | Calibration corpus file (`.jsonl` or `.txt`) |
| `--hessian-dir DIR` | — | none | Pre-captured per-layer Hessian directory (skips calibration) |
| `--mix-corpus FILE` | — | none | Additional calibration corpus mixed with `--corpus` (repeatable) |
| `--mix-weights WEIGHTS` | — | equal | Comma-separated positive corpus weights |
| `--chat-template {off,auto}` | — | `auto` (`mix`), else `off` | Render JSONL `messages` rows with tokenizer chat template |
| `--save-hessians-dir DIR` | — | none | Persist captured FP64 Hessians to `DIR` (forces `two_step` route; rejected with sequential mode) |
| `--max-docs N` / `--tokens-per-doc N` | — | 64 / 1024 | Calibration documents and tokens per document |
| `--shuffle-seed SEED` | — | 42 | Corpus shuffle seed |
| `--layers-per-batch N` | — | 4 | Decoder layers per forward wave |
| `--stream-layers` | — | off | Keep BF16 model on CPU and stream waves onto one GPU (conflicts with multi-GPU `--gpus`) |
| `--capture-lm-head-fisher` | — | off | Capture diagonal softmax Fisher weights for `lm_head` |
| `--no-lm-head-fisher` | — | off | Disable auto-enabled softmax Fisher weighting for `lm_head` |
| `--preset {fast,balanced,quality}` | — | `balanced` | Encoder preset (`quality` defaults to `--mode sequential`) |
| `--mode {standard,sequential}` | — | auto | `standard` or error-propagating `sequential` pass (inline sequential rejects `--save-hessians-dir`, `--shard-pool`, `--embed-bpw`, `--lm-head-bpw`, `--capture-lm-head-fisher`, and planned aux adjustments) |
| `--deterministic` | — | off | Enforce deterministic algorithms, seeds, and reduction order |
| `--scope {auto,experts,dense,all}` | — | `auto` | Quantization scope |
| `--dense-bpw BPW` | — | none | Dense projection bpw (1.0–6.0) for `--scope all` (conflicts with `--plan`/budget flags) |
| `--exclude-proj NAMES` | — | none | Comma-separated dense projection short names to keep BF16 |
| `--embed-bpw BPW` / `--lm-head-bpw BPW` | — | none | Quantize `embed_tokens` or `lm_head` at half-bit bpw (1.0–6.0) |
| `--codebook-id {0,1,2}` | — | auto | Override codebook (`0=gauss128_i8`, `1=gauss512_i8`, `2=gauss1024_i8`; 1.0 bpw allows `0` only) |
| `--gpus GPUS` | — | all visible | Comma-separated CUDA device indices (e.g. `0,1`) |
| `--device DEVICE` | — | `auto` | Backend: `auto`, `cuda`, `cuda:N`, `metal`, or `mps` |
| `--layers LAYERS` | — | all | Subset of layer indices or ranges (e.g. `0-3,19`) |
| `--shard-pool DIR` | — | none | Content-addressed shard pool directory for hardlink reuse |
| `--hessian-damping DAMP` / `--expert-shrinkage ALPHA` | — | 1e-3 / 200.0 | Hessian damping ratio and per-expert shrinkage weight |
| `--ldlq-block-size {1,8}` / `--viterbi-warmup-steps N` | — | preset | Overrides for LDLQ block size and Viterbi warmup steps |
| `--chunk-experts N` | — | 32 | Experts per streaming chunk |
| `--seed SEED` | — | `0x55545131` | Deterministic Rademacher sign seed |
| `--antithetic-mlp` | — | off | Enable 128-col antithetic MLP permutation on dense layers |
| `--trust-remote-code` | — | off | Allow executing custom modeling/tokenizer Python from the checkpoint |
| `--no-resume` | — | off | Re-encode all layers, ignoring existing shards and pool hits |
| `--allow-rtn-fallback` | — | off | Allow RTN quantization without Hessians (rejected with `--mode sequential`) |
| `--allow-missing-license` | — | off | Allow output without an upstream `LICENSE` file |
| `--packaging-mode {complete,overlay}` | — | `complete` | Final checkpoint packaging mode |
| `--ple-dir DIR` | — | none | Replacement PLE shards directory (requires `--packaging-mode complete`) |
| `--ple-quant {none,nf4_gs64}` | — | `none` | Optional group-64 NF4 PLE quantization |
| `--passthrough-quant {none,int8_gs64}` | — | `none` | Optional group-64 INT8 passthrough projection quantization |
| `--mtp-quant {none,nf4_gs64}` | — | `none` | Optional group-64 NF4 MTP drafter quantization |
| `--exclude-prefix PREFIX` | — | none | Repeatable base tensor prefix to omit from passthrough shards |
| `--base-revision REV` | — | none | Pinned upstream revision SHA for metadata |
| `--pv-tune` / `--pv-corpus FILE` / `--pv-preset {fast,balanced,thorough}` | — | off / none / `balanced` | Optional post-quantization PV-Tuning into sibling `<output>-pv` (requires `--pv-corpus`) |
| `--dry-run` | — | off | Pure-stdlib validation and allocation preview with zero weight loads or directory writes |
| `--check-sha256` | — | off | Stream-verify shard SHA-256 digests during final verification |
| `--no-tui` / `--progress-jsonl PATH` / `--json` | — | off / none / off | Plain stderr progress, `utq.progress.v1` JSONL log, or stdout JSON summary |

```bash
utq convert ./model-bf16 -o ./model-utq -b 4.0
utq convert ./model-bf16 -o ./model-utq --device-memory-gib 16 --max-model-len 16384 --dry-run
utq convert ./model-bf16 -o ./model-utq-16g --device-memory-gib 16 --preset quality \
  --ple-quant nf4_gs64 --passthrough-quant int8_gs64 --mtp-quant nf4_gs64
```

### `utq plan`

Compute a mixed-precision half-bit (1.0–6.0 bpw) allocation from `.safetensors` headers alone, using greedy allocation with bounded local-swap refinement. No weights are loaded (stdlib only).

```text
utq plan [MODEL] (-m DIR) (--target-gib GIB | --target-bpw BPW | --targets LIST | --device-memory-gib GIB) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required* | Local source Hugging Face checkpoint directory (*mutually exclusive with `--index`/`--source`) |
| `--target-gib GIB` | — | — | Single-target total resident memory footprint in GiB |
| `--target-bpw BPW` | — | — | Single-target average quantized bits per weight (1.0–6.0 bpw; local `--target-bpw 1.0` requires `--min-bpw 1.0`) |
| `--targets LIST` | — | — | Comma-separated multi-target budgets for shard-pool planning (e.g. `16,24,32`) |
| `--targets-mode {gib,bpw}` | — | `gib` | Units for `--targets` values |
| `--device-memory-gib GIB` | — | — | Per-device VRAM or Apple Silicon unified memory budget in GiB (mutually exclusive with `--target-gib`, `--target-bpw`, `--targets`); computes exact KV cache + runtime overhead from `config.json`, emits `"memory_budget"`, and fails closed on OOM |
| `--max-model-len INT` | — | `8192` | Maximum sequence length for `--device-memory-gib` KV-cache budgeting (supports GQA, MLA, sliding window, and hybrid linear+full attention) |
| `--tensor-parallel-size INT` | `-tp` | `1` | Number of tensor-parallel devices sharing weights and KV cache |
| `--kv-cache-dtype {fp8,auto,bf16}` | — | `fp8` | KV-cache element dtype for `--device-memory-gib` budgeting |
| `--gpu-memory-utilization FLOAT` | — | `0.90` | Usable device memory fraction in `[0.10, 0.99]` |
| `--reserve-gib GIB` | — | auto | Optional per-device CUDA/MLX runtime + activation overhead reserve override in GiB |
| `--kv-gib GIB` | — | 0.0 | Reserved KV-cache memory in GiB |
| `--fixed-overhead-gib GIB` | — | 0.0 | Extra fixed runtime overhead in GiB |
| `--scope {auto,experts,dense,all}` | — | `auto` | Quantization scope |
| `--granularity {layer,projection,expert}` | — | `layer` | Precision (bpw) allocation granularity (`expert` requires `--index`) |
| `--min-bpw BPW` / `--max-bpw BPW` | — | 2.0 / 6.0 | Half-bit bounds in 1.0–6.0 bpw |
| `--index PATH_OR_REPO` | — | none | Plan from a UTQ Index (`utq_index.json` or HF `owner/repo[@rev]`) |
| `--source PATH_OR_REPO` | — | none | Plan directly from repeatable source checkpoints (zero-index mode) |
| `--domain BLEND` | — | `general` | Domain profile or weighted blend for `--index` / `--source` planning |
| `--router-profile FILE` | — | none | Custom `utq.router_profile.v1` JSON file for `--index` / `--source` planning |
| `--budget-component NAME=VARIANT` | — | none | Base component variant override for `--index` / `--source` planning |
| `--allow-cross-author` | — | off | Allow combining sources across multiple authors in `--index` / `--source` planning |
| `--output FILE` | `-o` | stdout | Write JSON plan or recipe to `FILE` |
| `--verbose` | `-v` | off | Show per-layer allocation breakdown |
| `--json` | — | off | Print machine-readable JSON to stdout |

**Advanced options:** `--sensitivity SENSITIVITY` (`uniform`, `.json`/`.jsonl` path, or comma-separated multi-domain files, default `uniform`), `--sensitivity-combine {max,mean}` (`max`), `--gamma GAMMA` (0.53), `--distortion-curve {power,empirical}` (`power`), `--embed-bpw BPW` (account for quantized `embed_tokens` in `--target-gib`), `--lm-head-bpw BPW` (account for quantized `lm_head` in `--target-gib` and reinvest saved bytes into body layers), `--pin PIN` (e.g. `0-2:4.5,39:3.5`), `--offload-pattern REGEX` (repeatable), `--min-predicted-gain PCT` (5.0), `--codebook-id {0,1,2}` (`auto`).

**Single-target vs. multi-target output:** `--target-gib`, `--target-bpw`, or `--device-memory-gib` with `-o plan.json` writes a single-target `utq.plan.v1` file consumed by `utq quantize --plan`, `utq calibrate --target plan:plan.json=...`, and `utq convert --plan`. `--targets` produces a multi-target comparison and shard-pool reuse preview.

**Terminal rendering:** on interactive TTYs (`width >= 80`, `NO_COLOR` unset, `TERM != dumb`), `utq plan` renders a proportional memory bar (fixed / quantized / KV / headroom) and, whenever bpw varies across layers, a height-graded layer bpw sparkline using standard 16-color ANSI codes. On pipes, narrow terminals, or `NO_COLOR=1`, it emits plain aligned key/value text; `--json` always emits pure JSON.

```bash
utq plan ./model-bf16 --target-gib 16 -o ./plan-16g.json
utq plan ./model-bf16 --targets 16,24,32 --kv-gib 2.0
```

### `utq quantize`

Stream-quantize decoder layers, one projection at a time, into 16 KiB-aligned `utq.v1` shards.

- **NVIDIA CUDA:** `utq[quant]` plus the full CUDA Toolkit (`nvcc` and `cuda_runtime.h`, not pip `nvidia-cuda-nvcc`) on Linux x86_64 or WSL2, or Linux aarch64 via sdist + JIT. Multi-GPU `--gpus` needs GPUs of the same SM architecture. Native Windows GPU builds are unsupported; use WSL2 Ubuntu.
- **Apple Silicon (Metal 3.2+):** `utq[quant]` on macOS 15+ arm64 (Xcode Command Line Tools when building from sdist). Without CUDA, `--device auto` selects the native Metal encoder. Capture FP64 Hessians locally with `utq calibrate --hessians-only --device mps`, pass precomputed Hessians via `--hessian-dir`, or use RTN via `--allow-rtn-fallback`. Standard inline `utq calibrate --target` and `utq build-encoder` require NVIDIA CUDA; inline `--mode sequential` (including `utq convert --preset quality`) runs on CUDA or Apple Silicon Metal/MPS.
- **Embeddings and `lm_head`:** pass `--embed-bpw` to quantize `embed_tokens` (`model-utq-embed.safetensors`, identity Hessian / row-wise RMS scaling) and `--lm-head-bpw` to quantize `lm_head` (`model-utq-lm_head.safetensors`, using `--lm-head-hessian` or an auto-discovered `hessian_lm_head*.pt` in `--hessian-dir`). Omit them to keep both as passthrough during `utq finalize --base-dir`.

```text
utq quantize [MODEL] -o DIR (-b SPEC | --plan FILE) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required | Source Hugging Face checkpoint directory |
| `--output DIR` | `-o` | required | Output directory for quantized shards |
| `--bpw SPEC` | `-b` | — | Uniform bits per weight (1.0–6.0 bpw) or layer range map (e.g. `0-3:4.5,4-59:3.5,60-63:4.5`) |
| `--plan FILE` | — | — | Single-target `utq.plan.v1` JSON generated by `utq plan` |
| `--hessian-dir DIR` | — | none | Directory containing pre-captured per-layer Hessian caches |
| `--dense-bpw BPW` | — | `--bpw` | Dense projection bits per weight (1.0–6.0 bpw) for `--scope all` |
| `--dense-hessian-dir DIR` | — | none | Optional pre-captured dense layer Hessian directory for `--scope all` |
| `--exclude-proj NAMES` | — | none | Comma-separated dense projection short names to keep lossless BF16 (e.g. `linear_attn.out_proj`) |
| `--embed-bpw BPW` | — | none | Quantize `embed_tokens` at half-bit bpw (1.0–6.0, e.g. 4.0) as `kind="embedding"` into `model-utq-embed.safetensors` |
| `--lm-head-bpw BPW` | — | none | Quantize `lm_head` at half-bit bpw (1.0–6.0, e.g. 5.0 or 6.0) as `kind="dense"` into `model-utq-lm_head.safetensors` (fails closed when word embeddings are tied and no separate `lm_head.weight` exists) |
| `--lm-head-hessian PATH` | — | auto | Optional `.pt` `[D, D]` final-hidden-state Hessian for `lm_head` (from published UTQ Hessian packs or custom pre-`lm_head` calibration; accepts `{"H": ...}` / `hessian` / `lm_head` / `H_lm_head` dicts or a raw `[D, D]` tensor). When omitted with `--lm-head-bpw`, auto-discovers `hessian_lm_head*.pt` (or fallback `lm_head.pt` / `lm_head_hessian.pt`) in `--hessian-dir` before requiring `--allow-rtn-fallback` |
| `--lm-head-fisher PATH` | — | auto | Optional `.pt` `[V]` diagonal softmax Fisher row weights for Fisher-weighted `lm_head` Viterbi encoding (auto-discovers `lm_head_fisher*.pt` in `--hessian-dir` or beside `--lm-head-hessian`) |
| `--no-lm-head-fisher` | — | off | Disable auto-discovered `lm_head_fisher*.pt` row weighting |
| `--preset {fast,balanced,quality}` | — | `balanced` | `fast` (`ldlq_block_size=1, viterbi_warmup_steps=32`), `balanced` (8, 64), `quality` (8, 128; defaults to `--mode sequential`) |
| `--mode {standard,sequential}` | — | auto | `standard` (independent per-layer Hessians) or `sequential` (error-propagating QEP pass; standalone sequential requires cross-Gram matrices in `--hessian-dir`) |
| `--deterministic` | — | off | Enable deterministic CUDA/Metal/PyTorch execution and fixed seeds |
| `--scope {auto,experts,dense,all}` | — | `auto` | Quantization scope |
| `--device DEVICE` | — | `auto` | Target backend: `auto`, `cuda`, `cuda:N`, `metal`, or `mps` (auto-selects Metal on Apple Silicon when CUDA is unavailable; cannot combine `metal`/`mps` or `cuda:N` with `--gpus`) |
| `--gpus GPUS` | — | all visible | Comma-separated CUDA GPU indices (e.g. `0,1`) |
| `--layers LAYERS` | — | all | Subset of layer indices or ranges (e.g. `0-3,19,24-25`) |
| `--shard-pool DIR` | — | none | Content-addressed shard pool directory for hardlink reuse (`--no-resume` skips local resume and pool lookup while still populating a configured pool with newly encoded shards) |
| `--pv-tune` | — | off | Run post-quantization Hybrid `utq.v1` PV-Tuning into sibling `<output>-pv` (requires `--pv-corpus FILE`; conflicts with `--no-finalize`) |
| `--pv-corpus FILE` | — | none | Eval-disjoint PV corpus JSONL for `--pv-tune` (rejected without `--pv-tune`) |
| `--pv-preset {fast,balanced,thorough}` | — | `balanced` | PV-Tuning preset for `--pv-tune` (`fast` 1/8, `balanced` 2/16, `thorough` 3/32; rejected without `--pv-tune`) |
| `--no-tui` | — | off | Disable the live ANSI Horizon progress TUI on stderr and emit plain single-line progress logs (auto-disabled on non-TTYs, `NO_COLOR=1`, `TERM=dumb`, or `UTQ_NO_TUI=1`) |
| `--progress-jsonl PATH` | — | none | Append `utq.progress.v1` JSONL events (incl. `run_done`) to `PATH` |
| `--json` | — | off | Emit summary JSON to stdout (progress on stderr) |

**Advanced options:** `--codebook-id {0,1,2}`, `--adapter {auto,hf_generic}`, `--encoder NAME` (`builtin`, plugin name from `'utq.encoders'` entry points or `UTQ_ENCODER_PLUGINS`), `--encoder-opt KEY=VALUE` (repeatable plugin-specific option forwarded to `--encoder`), `--hessian-damping DAMP` (1e-3), `--expert-shrinkage ALPHA` (200.0), `--ldlq-block-size {1,8}`, `--viterbi-warmup-steps N`, `--chunk-experts CHUNK_EXPERTS` (32), `--seed SEED` (`0x55545131`), `--no-resume`, `--no-finalize`, `--allow-rtn-fallback`, `--antithetic-mlp`, `--allow-missing-license`.

**Sharded layer runs:** when splitting quantization across `--layers ... --no-finalize --no-resume` runs into the same `--output` directory, pass auxiliary flags (`--embed-bpw` / `--lm-head-bpw`) on every sibling or on the finalizing run so earlier auxiliary shards are not pruned as stale.

```bash
utq quantize ./model-bf16 -o ./model-utq-2p5 -b 2.5 --hessian-dir ./hessians --gpus 0
utq quantize ./model-bf16 -o ./model-utq-2p5 -b 2.5 --hessian-dir ./hessians --device metal
utq quantize ./model-bf16 -o ./model-utq-mixed --plan ./plan-16g.json --hessian-dir ./hessians --shard-pool ./utq-pool
utq quantize ./model-bf16 -o ./model-utq-11gb --plan ./plan-11gb.json --hessian-dir ./hessians \
  --embed-bpw 4.0 --lm-head-bpw 5.0 --lm-head-hessian ./hessians/hessian_lm_head_cal512.pt
```

### `utq calibrate`

Run layer-batched FP32→FP64 Hessian calibration, either as a Hessian pack builder (`--hessians-only`) or with inline multi-bpw dense and routed-MoE quantization (`utq[hf]`).

- **NVIDIA CUDA:** single GPU, multi-GPU (`--gpus` via `accelerate`), or CPU-offloaded layer streaming (`--stream-layers`). `nvcc` is needed only when emitting quantized shards inline.
- **Apple Silicon:** `--hessians-only` runs on MPS (auto-selected, or pass `--device mps`), and inline `--mode sequential` runs on MPS + Metal (auto-selected, or pass `--device metal`/`mps`), so calibrate → quantize → finalize runs entirely on a Mac. CPU is also accepted for `--hessians-only`.

With `--save-hessians-dir`, `utq calibrate` atomically writes per-layer `layer_000.pt`..`layer_{L-1}.pt`, untied `hessian_lm_head.pt` (skipped cleanly with a note when word embeddings are tied), `hessian_meta.json`, and a deterministic `MANIFEST.sha256` directly consumable by `utq quantize --hessian-dir DIR` (including auto-discovery by `--lm-head-bpw`).

```text
utq calibrate [MODEL] (--corpus FILE | --dataset mix) (--target BPW=DIR [...] | --hessians-only --save-hessians-dir DIR) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required | Source Hugging Face checkpoint directory |
| `--corpus FILE` | — | required unless `--dataset` | Calibration corpus file (`.jsonl` or `.txt`) |
| `--dataset {mix}` | — | none | Built-in 3-way balanced `mix` calibration preset (`FineWeb-Edu + C4 + OASST1`; auto-enables `--chat-template auto`) |
| `--mix-corpus FILE` | — | none | Additional calibration corpus file (`.jsonl` or `.txt`) mixed with `--corpus` (repeatable) |
| `--mix-weights WEIGHTS` | — | equal | Comma-separated positive corpus weights (e.g. `0.34,0.33,0.33`) matching `--corpus`/`--mix-corpus` or `--dataset mix` |
| `--chat-template {off,auto}` | — | `off` (`auto` with `--dataset mix`) | Render JSONL `messages` conversations with `tokenizer.apply_chat_template` |
| `--target SPEC` | — | required unless `--hessians-only` | Repeatable `BPW=DIR`, `DIR@BPW` (with optional `:dense=BPW` / `:lm_head=BPW`), or `plan:FILE=DIR` target |
| `--hessians-only` | — | off | Capture per-layer + untied `lm_head` FP64 Hessians (plus optional `lm_head_fisher.pt` with `--capture-lm-head-fisher`, observed pre-final-logit-softcapping), `hessian_meta.json`, and `MANIFEST.sha256` without quantizing shards (requires `--save-hessians-dir`; conflicts with `--target`) |
| `--stream-layers` | — | off | Keep BF16 model on CPU and stream `--layers-per-batch` decoder layers onto GPU at a time to bound peak VRAM (cannot combine with multi-GPU `--gpus`) |
| `--gpus GPUS` | — | none | Comma-separated CUDA GPU indices for multi-GPU BF16 sharding via `accelerate` (e.g. `0,1`; mutually exclusive with `--device`) |
| `--preset {fast,balanced,quality}` | — | `balanced` | Encoder preset (`quality` defaults to `--mode sequential` unless `--hessians-only`) |
| `--mode {standard,sequential}` | — | auto | `standard` or inline `sequential` (rejected with `--hessians-only`, `--shard-pool`, `--embed-bpw`, `--lm-head-bpw`, `--dense-hessian-dir`, and `--capture-lm-head-fisher`) |
| `--deterministic` | — | off | Enable deterministic CUDA/Metal/PyTorch execution and fixed seeds |
| `--scope {auto,experts,dense,all}` | — | `auto` | Quantization scope (`auto`, `experts`, `dense`, or combined MoE+dense `all`) |
| `--dense-bpw BPW` | — | none | Default dense projection bits per weight (1.0–6.0 bpw) for `--scope all` |
| `--dense-hessian-dir DIR` | — | none | Optional pre-captured dense layer Hessian directory for `--scope all` (inline if omitted) |
| `--exclude-proj NAMES` | — | none | Comma-separated dense projection short names to keep lossless BF16 (e.g. `linear_attn.out_proj`) |
| `--embed-bpw BPW` | — | none | Default `embed_tokens` bits per weight (1.0–6.0 bpw) quantized inline into `model-utq-embed.safetensors` (rejected with `--hessians-only`) |
| `--lm-head-bpw BPW` | — | none | Default `lm_head` bits per weight (1.0–6.0 bpw) quantized inline into `model-utq-lm_head.safetensors` |
| `--lm-head-hessian PATH` | — | inline | Optional pre-captured `.pt` Hessian for `lm_head` |
| `--lm-head-fisher PATH` | — | inline | Optional pre-captured `.pt` softmax Fisher weights for `lm_head` |
| `--no-lm-head-fisher` | — | off | Disable softmax Fisher weighting for inline `lm_head` quantization |
| `--device DEVICE` | — | `auto` | Calibration device: `auto` (CUDA, or Apple Silicon MPS for `--hessians-only` or inline `--mode sequential`), `cuda[:N]`, `N`, `mps`/`metal`, or `cpu` (non-CUDA requires `--hessians-only`, except `mps`/`metal` with inline `--mode sequential`; mutually exclusive with `--gpus`) |
| `--layers LAYERS` | — | all | Subset of layer indices or ranges |
| `--shard-pool DIR` | — | none | Content-addressed shard pool directory for hardlink reuse (`--no-resume` skips local resume and pool lookup while still populating a configured pool with newly encoded shards) |
| `--pv-tune` | — | off | Run post-quantization Hybrid `utq.v1` PV-Tuning into sibling `<output>-pv` (requires `--pv-corpus FILE`; conflicts with `--hessians-only` and `--no-finalize`) |
| `--pv-corpus FILE` | — | none | Eval-disjoint PV corpus JSONL for `--pv-tune` (rejected without `--pv-tune`) |
| `--pv-preset {fast,balanced,thorough}` | — | `balanced` | PV-Tuning preset for `--pv-tune` (`fast` 1/8, `balanced` 2/16, `thorough` 3/32; rejected without `--pv-tune`) |
| `--no-tui` | — | off | Disable the live ANSI Horizon progress TUI on stderr and emit plain single-line progress logs (auto-disabled on non-TTYs, `NO_COLOR=1`, `TERM=dumb`, or `UTQ_NO_TUI=1`) |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Emit calibration summary JSON to stdout |

**Advanced options:** `--codebook-id {0,1,2}`, `--layers-per-batch N` (4), `--max-docs N` (64), `--tokens-per-doc N` (1024), `--shuffle-seed SEED` (42), `--hessian-damping DAMP` (1e-3), `--expert-shrinkage ALPHA` (200.0), `--ldlq-block-size {1,8}`, `--viterbi-warmup-steps N`, `--chunk-experts CHUNK_EXPERTS` (32), `--seed SEED` (`0x55545131`), `--save-hessians-dir DIR`, `--trust-remote-code` (off by default), `--no-resume`, `--no-finalize`, `--capture-lm-head-fisher`, `--antithetic-mlp`, `--allow-missing-license`.

```bash
# Build a self-contained Hessian pack using the 3-way balanced mix calibration preset
utq calibrate ./model-bf16 --dataset mix --max-docs 512 \
  --hessians-only --capture-lm-head-fisher --save-hessians-dir ./hessians --stream-layers

# Or calibrate from a custom local corpus and quantize multiple bpw tiers inline
utq calibrate ./model-bf16 --corpus ./calib.jsonl \
  --shard-pool ./utq-pool \
  --target 4.5=./model-utq-4p5 \
  --target 3.5=./model-utq-3p5
```

### `utq tune`

Run Hybrid `utq.v1` PV-Tuning (Stage-1 block-wise PV, Stage-2 end-to-end KL polish), build eval-disjoint multi-domain calibration corpora, or evaluate the fail-closed 3-way anti-overfitting promotion gate (`utq[hf]`).

```text
utq tune {run,build-corpus,gate} [options]
```

### `utq tune run`

Tune a complete `utq.v1` checkpoint against a BF16 teacher via Stage-1 block-wise PV and/or Stage-2 end-to-end logit KL polish.

```text
utq tune run CHECKPOINT --base-model MODEL -o DIR (--corpus FILE | --dataset pv-mix) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `CHECKPOINT` | — | required | Source `utq.v1` checkpoint directory |
| `--base-model MODEL` | — | required | BF16 teacher base model directory or repo ID |
| `--output DIR` | `-o` | required | Output UTQ checkpoint directory |
| `--mode {run,stage1,stage2}` | — | `run` | Tuning mode (`run`, `stage1`, or `stage2`) |
| `--pv-preset {fast,balanced,thorough}` | — | none (`2`/`16`) | Stage-1/Stage-2 cycle/step preset: `fast` (`1`/`8`), `balanced` (`2`/`16`), or `thorough` (`3`/`32`); explicit `--s1-pv-cycles` / `--s2-steps` override the preset |
| `--skip-stage1` | — | off | Skip Stage-1 block PV and run Stage-2 E2E KL only |
| `--corpus FILE` | — | none | Path to eval-disjoint PV corpus JSONL |
| `--dataset {pv-mix}` | — | none | Built-in multi-domain corpus preset (`pv-mix`; mutually exclusive with `--corpus`) |
| `--eval-scrub SPLIT [...]` | — | none | Eval split path(s) (`path` or `name=path`) to scrub against when using `--dataset pv-mix` |
| `--device DEVICE` | — | `auto` | Compute device (`auto`, `cuda:0`, `cpu`) |
| `--max-docs N` | — | `256` | Number of corpus documents to sample |
| `--tokens-per-doc N` | — | `1024` | Token sequence length per document |
| `--max-layers N` | — | all | Optional cap on number of decoder layers to tune |
| `--budget-seconds SEC` | — | none | Recorded advisory wall-clock budget metadata in seconds (not an enforced hard timeout) |
| `--target-vram-ceiling-gib GIB` | — | `60.0` | Advisory VRAM ceiling (`<= 60` GiB) |
| `--optimize-router` | — | off | Opt-in to unfreezing BF16 MoE router weights (default: frozen) |
| `--discrete-scope {dense_shared,top_experts,all}` | — | `dense_shared` | Scope of discrete PV trellis updates |
| `--top-k-experts K` | — | `16` | Top-K experts per layer for `top_experts` scope |
| `--expert-rank-metric {grad_norm,activation_energy}` | — | `grad_norm` | Metric used to rank experts for `top_experts` scope |
| `--layer-error-weighted` / `--no-layer-error-weighted` | — | on | Weight `top_experts` Viterbi budgets by per-layer validation MSE |
| `--compressed-resident` / `--no-compressed-resident` | — | on | Keep compressed `utq.v1` trellis resident on GPU during Stage-1/2 |
| `--no-lazy-layers` | — | off | Disable lazy per-layer teacher streaming |
| `--seed SEED` | — | `42` | Deterministic random seed |
| `--deterministic` | — | off | Enable deterministic PyTorch algorithms and fixed seeds |
| `--trust-remote-code` | — | off | Pass `trust_remote_code=True` to Hugging Face loader |
| `--overwrite` | — | off | Allow atomic overwrite of non-empty output directory |
| `--dry-run` | — | off | Validate config and guards without running (pass `--json` for JSON output) |
| `--no-tui` | — | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Emit machine-readable JSON to stdout |

**Stage-1 options:** `--s1-lr` (`1e-4`), `--s1-anchor-weight` (`1e-4`), `--s1-max-rkl-ratio` (`1.02`), `--s1-continuous-steps` (`8`), `--s1-pv-cycles` (`2`), `--s1-discrete-eta` (`0.05`), `--s1-routing-kl-weight` (`0.1`), `--s1-micro-batch` (`4`).

**Stage-2 options:** `--s2-lr` (`5e-5`), `--s2-aux-lr` (`1e-5`), `--s2-router-lr` (`1e-6`), `--s2-warmup-fraction` (`0.10`), `--s2-min-lr-ratio` (`0.10`), `--s2-anchor-weight` (`1e-4`), `--s2-steps` (`16`), `--s2-micro-batch-size` (`4`), `--s2-grad-accum-steps` (`4`), `--s2-eval-every` (`4`), `--s2-top-k-logits` (`64`; `0` for full-vocab fp16 cached logits on small models, guarded by 4 GiB cap), `--s2-temperature` (`1.0`), `--s2-optimize-embed-head-scales`, `--s2-no-grad-checkpointing`, `--s2-no-offload-frozen-layers`, `--teacher-logits-cache`.

### `utq tune build-corpus`

Build a deterministic eval-disjoint multi-domain PV-Tuning corpus JSONL and provenance manifest with post-write overlap auditing.

```text
utq tune build-corpus (--dataset pv-mix | --source DOMAIN=SPEC ...) --eval-scrub SPLIT [...] -o FILE [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `--dataset {pv-mix}` | — | none | Built-in 5-domain open HF corpus preset (`pv-mix`; dataset revisions are unpinned at fetch time, while each manifest pins exact source digests and `corpus_sha256` for run auditing) |
| `--source DOMAIN=SPEC` | — | none | Domain source as `domain=path_or_hf_spec` (repeatable; mutually exclusive with `--dataset`) |
| `--eval-scrub SPLIT [...]` / `--eval-split SPLIT [...]` | — | required | Eval split path(s) (`path` or `name=path`) to scrub against fail-closed |
| `--output FILE` / `--out-jsonl FILE` | `-o` | required | Output JSONL path |
| `--out-manifest FILE` | — | `<output>.manifest.json` | Provenance manifest JSON output path |
| `--target-docs N` | — | `4000` | Target document count |
| `--ngram-size N` | — | `12` | Normalized token N-gram overlap window |
| `--substring-chars N` | — | `64` | Normalized substring overlap length |
| `--min-chars N` | — | `16` | Minimum normalized document length |
| `--seed SEED` | — | `42` | Deterministic shuffle seed |
| `--strict-balance` | — | off | Fail if fewer than `--target-docs` clean docs exist |
| `--no-strip-tool-boilerplate` | — | off | Disable boilerplate-aware Qwen/ChatML tool-call framing strip during overlap fingerprinting |
| `--no-tui` | — | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Emit machine-readable JSON to stdout |

### `utq tune gate`

Evaluate the fail-closed 3-way anti-overfitting PV-Tuning promotion gate against a verified `zero_overlap: true` corpus manifest using 6 `utq eval --panel` report JSONs (accepts single-track `tracks.panel` reports for non-WT2 splits). On `--json`, prints `ok: true` with `passed` and `decision` (`PROMOTE` or `REJECT`), exiting `1` on `REJECT` and `0` on `PROMOTE`.

```text
utq tune gate --corpus-manifest FILE --candidate-manifest FILE \
  --baseline-xood FILE --candidate-xood FILE \
  --baseline-fast-core FILE --candidate-fast-core FILE \
  --baseline-wt2 FILE --candidate-wt2 FILE [options]
```

| Option | Default | Description |
|---|---|---|
| `--corpus-manifest FILE` | required | PV corpus provenance manifest JSON (`zero_overlap: true`) |
| `--baseline-xood FILE` / `--candidate-xood FILE` | required | Baseline and candidate blind `xood` eval JSON reports |
| `--baseline-fast-core FILE` / `--candidate-fast-core FILE` | required | Baseline and candidate `fast_core` eval JSON reports |
| `--baseline-wt2 FILE` / `--candidate-wt2 FILE` | required | Baseline and candidate `wt2` eval JSON reports (required by default for the 3-way gate) |
| `--baseline-dec20-panel FILE` / `--candidate-dec20-panel FILE` | none | Optional baseline and candidate `dec20_panel` eval JSON reports |
| `--min-rel-improvement FLOAT` | `0.0` | Minimum relative KL reduction in `[0.0, 1.0)` (`0.0` requires strict `<`) |
| `--expected-corpus-sha256 HEX` | none | Optional expected 64-hex corpus SHA-256 |
| `--candidate-manifest FILE` | required* | Candidate `pv_tuning_manifest.json` (`utq.pv_tuning.v1`) binding `corpus_sha256` (*required unless `--allow-unbound`) |
| `--allow-unbound` | off | Allow evaluating gate without `--candidate-manifest` `corpus_sha256` binding |
| `--ple-mode MODE` | none | Optional PLE mode key when reading bundled eval JSONs |
| `--output FILE` / `--output-json FILE` | none (`-o`) | Optional path to write JSON gate report (exits `1` on `REJECT`, `0` on `PROMOTE`) |
| `--no-tui` | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | off | Emit machine-readable JSON to stdout |

```bash
utq tune build-corpus --dataset pv-mix --eval-scrub xood.jsonl fast_core.jsonl wt2.jsonl -o ./pv_corpus.jsonl
utq tune run ./model-utq --base-model ./model-bf16 -o ./model-utq-pv --corpus ./pv_corpus.jsonl
utq tune gate --corpus-manifest ./pv_corpus.jsonl.manifest.json \
  --candidate-manifest ./model-utq-pv/pv_tuning_manifest.json \
  --baseline-xood ./b_xood.json --candidate-xood ./c_xood.json \
  --baseline-fast-core ./b_fc.json --candidate-fast-core ./c_fc.json \
  --baseline-wt2 ./b_wt2.json --candidate-wt2 ./c_wt2.json
```

### `utq finalize`

Verify quantized shards, write `utq_config.json` and `model.safetensors.index.json`, and optionally assemble a self-contained `"complete"` checkpoint (stdlib only).

```text
utq finalize DIR [options]
```

| Option | Default | Description |
|---|---|---|
| `DIR` | required | Directory containing quantized `model-utq-*.safetensors` shards |
| `--base-dir DIR` | none | Base checkpoint directory for complete assembly (copies config/tokenizer/LICENSE and streams unquantized passthrough tensors, stamping `quantization_config` in `config.json`) or `"overlay"` provenance and `LICENSE` bundling |
| `--ple-dir DIR` | none | Optional checkpoint directory supplying replacement PLE N-gram embedding tensors (official F8_E4M3 or pre-packed `nf4_gs64` PLE shards; preserves pure PLE files byte-for-byte, extracts mixed-file tail shards, and stamps `ple_embedding_dtype` in `config.json`; requires `--base-dir` and `--mode complete`) |
| `--passthrough-quant {none,int8_gs64}` | `none` | Optional additive group-64 symmetric `I8` quantization for hyper-connection and GDN `out_proj` passthrough linears (`required_features: ["int8_gs64"]`; requires `--base-dir` and `--mode complete`) |
| `--ple-quant {none,nf4_gs64}` | `none` | Optional additive group-64 4-bit NormalFloat PLE N-gram quantization (`required_features: ["nf4_ple_gs64"]`, `ple_embedding_dtype="nf4_gs64"`; requires `--base-dir` and `--mode complete`) |
| `--mtp-quant {none,nf4_gs64}` | `none` | Optional additive group-64 4-bit NormalFloat MTP head quantization (`required_features: ["nf4_mtp_gs64"]`; requires `--base-dir` and `--mode complete`) |
| `--mode {complete,overlay}` | `complete` with `--base-dir`, else `overlay` | Packaging mode (`complete` self-contained checkpoint or `overlay` quantized shards only) |
| `--base-revision REV` | none | Pinned upstream revision or commit SHA |
| `--exclude-prefix PREFIX` | none | Repeatable base tensor prefix to omit from passthrough (e.g. `model.visual.`, `mtp.`) |
| `--plan FILE` | none | Validate shards against `utq.plan.v1` and embed in `utq_config.json` |
| `--expected-layers SPEC` | none | Expected layer indices or ranges (e.g. `0-63`) |
| `--allow-partial` | off | Allow partial or non-contiguous layer ranges |
| `--allow-missing-license` | off | Bypass missing upstream `LICENSE` check when finalizing an overlay (when `--mode complete` is used with `--base-dir`, upstream `LICENSE*` / `NOTICE*` files are bundled automatically if present) |
| `--json` | off | Output summary as JSON |

```bash
utq finalize ./model-utq-2p5 --base-dir ./model-bf16
utq finalize ./model-utq-2p5 --base-dir ./model-bf16 --ple-dir ./model-fp8
utq finalize ./model-utq-2p5 --base-dir ./model-bf16 --mode overlay --base-revision main
utq finalize ./model-utq-2p5 --base-dir ./model-bf16 --exclude-prefix model.visual. --exclude-prefix mtp.
```

---

## Index and mix

### `utq search`

Read-only decentralized search for UTQ Indexes (`utq.index.v1`) and source checkpoints on Hugging Face Hub, grouped by author and ranked by downloads and likes (stdlib + `huggingface_hub`).

```text
utq search [BASE_MODEL] [--author AUTHOR] [--compat-id ID] [--limit N] [--device-memory-gib GIB] [--json]
```

| Option | Default | Description |
|---|---|---|
| `BASE_MODEL` | none | Optional base model repo filter |
| `--author AUTHOR` | none | Filter to a specific Hugging Face author or organization |
| `--compat-id ID` | none | Filter by `utq_compat_id` tag |
| `--limit N` | 50 | Maximum repos to inspect |
| `--config-dir DIR` | none | Local directory containing `config.json` for offline `--device-memory-gib` sizing (requires `--device-memory-gib`) |
| `--device-memory-gib GIB` | none | Optional per-device VRAM or unified memory budget in GiB (annotates compatibility output without filtering Hub search results) |
| `--max-model-len INT` | `8192` | Maximum sequence length for `--device-memory-gib` KV-cache sizing |
| `-tp`, `--tensor-parallel-size INT` | `1` | Tensor-parallel device count for `--device-memory-gib` |
| `--kv-cache-dtype {fp8,auto,bf16}` | `fp8` | KV-cache dtype for `--device-memory-gib` |
| `--gpu-memory-utilization FLOAT` | `0.90` | Usable device memory fraction in `[0.10, 0.99]` |
| `--reserve-gib GIB` | auto | Optional per-device runtime/activation overhead override in GiB |
| `--no-tui` | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | off | Output JSON |

```bash
utq search Qwen/Qwen3-Coder-30B-A3B-Instruct
utq search --author swbiggart --json
```

### `utq index`

Build, verify, compute per-expert stats sidecars (`utq.stats.v1`), or run exact `K`-subset DP planning for versioned UTQ Indexes (`utq_index.json`, `utq.index.v1`).

```text
utq index {build,verify,stats,plan} [options]
```

### `utq index build`

Build a versioned `utq_index.json` (`utq.index.v1`) manifest from local or Hugging Face source checkpoints.

```text
utq index build --source PATH_OR_REPO [--source ...] -o FILE --base-model REPO_ID [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `--source PATH_OR_REPO` | — | required (repeatable) | Source UTQ checkpoint dir or HF `owner/repo[@rev]` |
| `--output FILE` | `-o` | required | Output `utq_index.json` path |
| `--base-model REPO_ID` | — | required | Upstream base model repo ID |
| `--base-dir DIR` | — | none | Local unquantized base checkpoint directory for exact base-component byte sizes |
| `--author NAME` | — | auto | Publisher author or organization label |
| `--base-components FILE` | — | none | Optional JSON mapping `base_components` (`dense`, `per_layer_embed`, `drafter`) |
| `--domain-profiles FILE` | — | none | Optional JSON mapping domain names to `utq.router_profile.v1` files |
| `--allow-cross-author` | — | off | Allow combining sources across multiple authors |
| `--no-tui` | — | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Output JSON summary |

```bash
utq index build --source ./model-utq-2p5 --source ./model-utq-3p5 \
  --base-model org/Model-BF16 -o ./utq_index.json
```

### `utq index verify`

Validate a `utq_index.json` manifest (and optionally probe remote Hugging Face `Range` offsets).

```text
utq index verify INDEX_PATH [--remote] [--json]
```

| Option | Default | Description |
|---|---|---|
| `INDEX_PATH` | required | Path to `utq_index.json` |
| `--remote` | off | Probe remote HF source files via HTTP `HEAD` / `Range` |
| `--json` | off | Output verification result as JSON |

```bash
utq index verify ./utq_index.json
utq index verify ./utq_index.json --remote --json
```

### `utq index stats`

Compute per-expert quantization error sidecar (`utq_stats.json`, `utq.stats.v1`) for a local UTQ source checkpoint directory. When `--hessian-dir` is supplied, `--ref-dir` is required and must point to a compatible higher-precision UTQ source checkpoint directory (with like-named UTQ shards, codebooks, trellis, scales, and signs — not an unquantized BF16 base directory). Omitting both `--ref-dir` and `--hessian-dir` computes the no-reference scale-energy proxy.

```text
utq index stats SOURCE_DIR [--ref-dir REF_UTQ_DIR] [--hessian-dir HESSIAN_DIR] -o FILE [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `SOURCE_DIR` | — | required | Local UTQ source checkpoint directory |
| `--ref-dir DIR` | — | optional | Compatible higher-precision UTQ reference checkpoint directory (required with `--hessian-dir`) |
| `--hessian-dir DIR` | — | none | Optional per-layer Hessian directory for Hessian-weighted error (requires `--ref-dir`) |
| `--output FILE` | `-o` | `<SOURCE_DIR>/utq_stats.json` | Output `utq_stats.json` path |
| `--base-model REPO_ID` | — | none | Optional upstream base model repo ID |
| `--device SPEC` | — | `cpu` | Diff device (`cpu`, `auto`, `cuda[:N]`, `mps`; falls back to CPU on MPS) |
| `--no-tui` | — | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Output JSON summary |

```bash
utq index stats ./qwen4-utq-3.5bpw --ref-dir ./qwen4-utq-5.0bpw --hessian-dir ./my_hessians -o ./qwen4-utq-3.5bpw/utq_stats.json
```

### `utq index plan`

Plan an exact K=2/K=3 fused-`gate_up`, role-normalized per-expert DP mix under an integer byte or GiB budget (`utq.recipe.v1`, asserting `can_fuse_gu=True` on every layer). Charges exact per-layer selected shard / dense-carrier bytes plus `base_components` fixed resident bytes (`budget_scope="total_resident"`) when present in `utq_index.json` (or labels `budget_scope="routed_shards_only"` with an explicit warning when `base_components` is absent). Fails closed if any explicitly requested non-`general` `--domain` profile is missing from `utq_index.json`.

```text
utq index plan (--index PATH_OR_REPO | --source PATH_OR_REPO ...) (--target-bytes BYTES | --target-gib GIB) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `--index PATH_OR_REPO` | — | none | Path to `utq_index.json` or HF repo (`owner/repo[@rev]`) |
| `--source PATH_OR_REPO` | — | none | Raw source checkpoint dir or HF repo (repeatable) |
| `--target-bytes BYTES` | — | none | Exact integer total byte budget cap |
| `--target-gib GIB` | — | none | Target total resident memory in GiB |
| `--fixed-non-routed-bytes BYTES` | — | `0` | Exact integer fixed non-routed text/dense bytes |
| `--tie-mode {gu,gud}` | — | `gu` | Projection tying mode: `gu` (`gate==up`, independent `down`) or `gud` (`gate==up==down`) |
| `--max-k {1,2,3}` | — | 2 | Maximum distinct `(bpw, codebook)` tiers per layer |
| `--max-rates N` | — | none | Maximum active `(codebook, rate)` pairs across ragged multi-rate planning |
| `--joint-dense` | — | off | Jointly optimize dense projections, `embed_tokens`, `lm_head`, and routed MoE experts under one byte budget (requires `--granularity expert`; conflicts with `--dense-carrier`, `--local-checkpoint`, `--to-hf`) |
| `--dense-donor DIR` | — | none | Repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--dense-donors DIR` | — | none | Alias for repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--embed-donor PATH` | — | none | Optional `embed_tokens` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--lm-head-donor PATH` | — | none | Optional `lm_head` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--min-bpw BPW` / `--max-bpw BPW` | — | none | Optional source bpw floor / cap |
| `--rare-prior FLOAT` | — | 0.0 | Uniform traffic shrinkage in [0.0, 1.0] protecting rare experts |
| `--domain BLEND` | — | `general` | Domain profile or weighted blend |
| `--router-profile FILE` | — | none | Optional custom `utq.router_profile.v1` JSON file |
| `--budget-component NAME=VARIANT` | — | none | Base component variant override (repeatable) |
| `--kv-gib GIB` / `--fixed-overhead-gib GIB` | — | 0.0 / 0.0 | Reserved KV-cache and fixed overhead in GiB |
| `--local-checkpoint DIR` | — | none | Local complete `utq.v1` checkpoint dir for carrier overhead and `--minimize-diff` planning |
| `--minimize-diff` | — | off | Opt-in bounded sticky-expert planning (<= 0.5% predicted loss budget) to reduce remote delta bytes (requires `--local-checkpoint`) |
| `--expert-hashes FILE` | — | none | Optional pinned `utq_expert_hashes.bin` sidecar verifying reusable local experts (requires `--local-checkpoint`) |
| `--allow-cross-author` | — | off | Allow combining sources across multiple authors |
| `--output FILE` | `-o` | stdout | Write `utq_recipe.json` to `FILE` |
| `--json` | — | off | Output JSON recipe |

```bash
utq index plan --index ./utq_index.json --target-bytes 19664441891 --tie-mode gu --max-k 2 -o ./recipe.json
```

### `utq trace-router`

Run a single no-grad forward pass over prompts to record per-expert router traffic (`utq.router_profile.v1`).

```text
utq trace-router MODEL_DIR --prompts FILE -o PROFILE.json [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL_DIR` | — | required | Local model directory or HF repo ID |
| `--prompts FILE` | — | required | JSONL or plain-text prompts file |
| `--output FILE` | `-o` | required | Output `router_profile.json` path |
| `--name NAME` | — | `custom` | Profile label |
| `--max-docs N` / `--max-tokens-per-doc N` | — | all / 1024 | Optional prompt cap and max tokens per document |
| `--device DEVICE` | — | `auto` | Torch device |
| `--trust-remote-code` | — | off | Allow custom modeling/tokenizer Python from checkpoint |
| `--no-tui` | — | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Output JSON |

```bash
utq trace-router ./model-bf16 --prompts ./domain.jsonl -o ./router_profile.json
```

### `utq mix`

Combine verified source checkpoints into a custom local UTQ overlay checkpoint (using resumable coalesced HTTP `Range` combining) or publish directly to Hugging Face Hub (`private=True` by default, refusing existing public repos unless `--public` is passed, with zero-upload server-side copies for whole-layer HF mixes). Supports two mutually exclusive modes:

1. **Recipe mode (`--recipe FILE`):** Execute an existing `utq_recipe.json` (`utq.recipe.v1`) created by `utq plan --index ... -o recipe.json`.
2. **One-shot mode (`--index` / `--source` + `--target-gib`):** Plan and combine in a single command.

Use `utq finalize --base-dir <base>` afterwards to bundle dense/non-expert base weights into a standalone complete checkpoint. Per-expert mixed-bpw shards stay on `utq.v1` (`min_reader_version = 1`) and gate fail-closed via `required_features` containing `"per_expert_bpw"` (and `"rate_1p0"` only when `1.0 bpw` / `bpw_x2 = 2` is present; see [`spec/extensions.md`](../spec/extensions.md)).

```text
utq mix (--recipe FILE | (--index PATH_OR_REPO | --source PATH_OR_REPO ...) (--target-gib GIB | --target-bytes BYTES | --device-memory-gib GIB)) (-o DIR | --to-hf OWNER/REPO) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `--recipe FILE` | — | none | Execute a saved `utq_recipe.json` (`utq.recipe.v1`; mutually exclusive with `--index`/`--source`/`--target-gib`) |
| `--index PATH_OR_REPO` | — | none | Path to `utq_index.json` or HF repo (`owner/repo[@rev]`) |
| `--source PATH_OR_REPO` | — | none | Raw source checkpoint dir or HF repo (repeatable, zero-index mode) |
| `--target-gib GIB` | — | required in 1-shot mode (unless `--target-bytes` or `--device-memory-gib`) | Target total resident memory in GiB |
| `--device-memory-gib GIB` | — | none | Per-device VRAM or unified memory budget in GiB (mutually exclusive with `--target-gib`/`--target-bytes`); emits `"memory_budget"` and fails closed on OOM |
| `--max-model-len INT` | — | `8192` | Maximum sequence length for `--device-memory-gib` KV-cache budgeting |
| `--tensor-parallel-size INT` | `-tp` | `1` | Tensor-parallel device count for `--device-memory-gib` |
| `--kv-cache-dtype {fp8,auto,bf16}` | — | `fp8` | KV-cache dtype for `--device-memory-gib` |
| `--gpu-memory-utilization FLOAT` | — | `0.90` | Usable device memory fraction in `[0.10, 0.99]` |
| `--reserve-gib GIB` | — | auto | Optional per-device CUDA/MLX runtime overhead override in GiB |
| `--kv-gib GIB` / `--fixed-overhead-gib GIB` | — | 0.0 / 0.0 | Reserved KV-cache and fixed overhead in GiB |
| `--granularity {layer,projection,expert}` | — | `layer` | Mixing granularity |
| `--domain BLEND` | — | `general` | Domain profile or weighted blend |
| `--router-profile FILE` | — | none | Optional custom `utq.router_profile.v1` JSON file |
| `--budget-component NAME=VARIANT` | — | none | Base component variant override (repeatable, e.g. `dense`, `per_layer_embed`, `drafter`) |
| `--min-bpw BPW` / `--max-bpw BPW` | — | none | Optional source bpw floor / cap |
| `--target-bytes BYTES` | — | none | Exact integer total byte budget cap (invokes exact DP when `--granularity expert`) |
| `--fixed-non-routed-bytes BYTES` | — | none | Exact integer fixed non-routed text/dense bytes for exact DP planning |
| `--tie-mode {gu,gud}` | — | none | Exact DP projection tying mode (`gu` or `gud`) |
| `--max-k {1,2,3}` | — | none | Exact DP max distinct `(bpw, codebook)` tiers per layer |
| `--max-rates N` | — | none | Maximum active `(codebook, rate)` pairs across ragged multi-rate mixing |
| `--joint-dense` | — | off | Jointly optimize dense projections, `embed_tokens`, `lm_head`, and routed MoE experts under one byte budget (requires `--granularity expert`; conflicts with `--dense-carrier`, `--local-checkpoint`, `--to-hf`) |
| `--dense-donor DIR` | — | none | Repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--dense-donors DIR` | — | none | Alias for repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--embed-donor PATH` | — | none | Optional `embed_tokens` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--lm-head-donor PATH` | — | none | Optional `lm_head` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--rare-prior FLOAT` | — | none | Exact DP uniform traffic shrinkage in [0.0, 1.0] |
| `--dense-carrier DIR` | — | none | Hybrid dense carrier UTQ dir whose colocated 3D dense, `lm_head`, and `embed` shards are preserved |
| `--local-checkpoint DIR` | — | none | Local complete `utq.v1` checkpoint dir to delta-shrink, expand, or re-mix into a finalized complete checkpoint without a BF16 base |
| `--minimize-diff` | — | off | Opt-in bounded sticky-expert planning (<= 0.5% predicted loss budget) to reduce remote delta bytes (requires `--local-checkpoint` and 1-shot expert DP) |
| `--expert-hashes FILE` | — | none | Optional pinned `utq_expert_hashes.bin` sidecar proving per-expert byte identity inside mixed local shards (requires `--local-checkpoint`) |
| `--allow-cross-author` | — | off | Explicitly allow combining sources across multiple authors |
| `--output DIR` | `-o` | none | Output local checkpoint directory |
| `--to-hf OWNER/REPO` | — | none | Publish directly to HF Hub repo (private by default) |
| `--base-dir DIR` | — | none | Optional unquantized base checkpoint directory to compute overlay `base_manifest_sha256` |
| `--no-tui` | — | off | Disable the live ANSI Horizon progress TUI on stderr and emit plain single-line progress logs |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--public` / `--no-resume` / `--no-finalize` / `--dry-run` / `--json` | — | off | Visibility, resume bypass, finalize skip, dry-run, and JSON output controls |

```bash
# Execute a saved recipe
utq mix --recipe ./utq_recipe.json -o ./model-utq-mix --dry-run

# One-shot plan + mix from a UTQ Index
utq mix --index ./utq_index.json --target-gib 14 -o ./model-utq-14g --dry-run

# Delta-shrink, expand, or re-mix an existing local complete checkpoint (zero BF16 base required)
utq mix --local-checkpoint ./model-utq-19g --index ./utq_index.json --target-gib 16 --minimize-diff -o ./model-utq-16g --dry-run
```

---

## Inspect and verify

### `utq inspect`

Inspect a single `utq.v1` `.safetensors` shard header, bits per weight (bpw), codebook, and 16 KiB alignment (stdlib only).

```text
utq inspect FILE [--sha256] [--json]
```

| Option | Default | Description |
|---|---|---|
| `FILE` | required | Path to a `.safetensors` shard file |
| `--sha256` | off | Stream the complete shard file to compute and display its whole-file SHA-256 digest |
| `--json` | off | Output shard metadata as JSON |

```bash
utq inspect ./model-utq/model-utq-L000.safetensors
utq inspect ./model-utq/model-utq-L000.safetensors --sha256 --json
```

### `utq verify`

Verify a single `utq.v1` shard or a complete/overlay checkpoint directory (stdlib only).

```text
utq verify PATH [--strict-align] [--check-sha256] [-v] [--json]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `PATH` | — | required | Shard file or UTQ checkpoint directory |
| `--strict-align` | — | off | Fail if any shard `data_start` is not 16 KiB aligned |
| `--check-sha256` | — | off | Stream-verify shard SHA-256 digests against `utq_config.json` (directory mode) |
| `--verbose` | `-v` | off | Print per-shard verification details |
| `--json` | — | off | Output verification result as JSON |

```bash
utq verify ./model-utq --strict-align --check-sha256
utq verify ./model-utq/model-utq-L000.safetensors --strict-align
```

### `utq card`

Verify a complete `utq.v1` checkpoint directory and generate a Hugging Face `README.md` model card (stdlib only).

```text
utq card DIR --repo-id REPO_ID [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `DIR` | — | required | Complete `utq.v1` checkpoint directory |
| `--repo-id REPO_ID` | — | required | Hugging Face repository ID (e.g. `org/Model-UTQ`) |
| `--output FILE` | `-o` | stdout | Write `README.md` atomically to `FILE` |
| `--base-model ID` | — | none | Upstream `base_model` repo ID for YAML frontmatter |
| `--license ID` | — | auto | SPDX license ID (auto-detected from `LICENSE*`, fallback `other`) |
| `--license-name NAME` / `--license-link PATH` | — | none / `./LICENSE` | Custom license metadata when `--license` resolves to `other` |
| `--title TITLE` | — | `--repo-id` | Markdown heading override |
| `--eval-report FILE` | — | none | Embed metrics from a `utq.eval_report.v1` JSON file |
| `--measured-vram-gib GIB` | — | omitted | Record measured peak GPU VRAM in GiB |
| `--collection-url URL` | — | none | Embed a Hugging Face collection badge in the model card header |
| `--family-table FILE` | — | none | Embed a Markdown model-family size comparison table file |
| `--strict-align` / `--check-sha256` | — | off | Enforce alignment / SHA-256 verification before emitting card |
| `--json` | — | off | Output verified checkpoint summary as JSON |

```bash
utq card ./model-utq --repo-id org/Model-UTQ --base-model org/Model -o ./model-utq/README.md
```

---

## Evaluate

### `utq eval`

Evaluate a complete `utq.v1` checkpoint against a BF16 teacher using unclamped IEEE-754 FP64 Forward/Reverse KL, Top-1/Top-5 agreement, confident-flip rate, and ΔPPL (`utq[hf]`).

```text
utq eval [MODEL] [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model MODEL` | `-m` | required | UTQ checkpoint directory or Hugging Face repo ID |
| `--teacher TEACHER` | — | required unless cached | Reference BF16 teacher directory or repo ID |
| `--teacher-revision REV` | — | none | Pinned Hugging Face revision or commit SHA for `--teacher` |
| `--teacher-cache DIR` | — | none | Directory to load or persist compact FP32 teacher hidden states |
| `--wikitext FILE` | — | none | Raw WikiText-2 text file for WikiText-2 evaluation |
| `--panel FILE` | — | none | Multi-domain JSONL prompt panel (`{doc_id, domain, messages}`) for Multi-Domain evaluation |
| `--label LABEL` | — | auto | Display label in the evaluation report |
| `--device DEVICE` | — | `cuda:0` | PyTorch device for student and FP64 KL (`0`, `cuda:0`, `cpu`) |
| `--teacher-device DEVICE` | — | `--device` | Device for BF16 teacher capture (freed before student load) |
| `--output-json FILE` | — | none | Write full `utq.eval_report.v1` JSON including per-document `doc_stats` (required input for `utq compare`) |
| `--output-md FILE` | — | none | Write Markdown evaluation report |
| `--no-tui` | — | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Print compact `utq.eval_summary.v1` JSON to stdout (omits per-document `doc_stats`; use `--output-json` for `utq compare`) |

**Advanced options:** `--max-sequence-length N` (4096), `--wikitext-len N` (512), `--max-docs N`, `--thinking` / `--no-thinking`, `--add-bos` / `--no-add-bos`, `--allow-fallback-chat-template`, `--confident-threshold P` (0.90), `--bootstrap N` (10000), `--seed SEED` (20261215), `--no-fp32-lm-head`, `--allow-materialized`, `--trust-remote-code`.

```bash
utq eval ./model-utq --teacher ./model-bf16 \
  --teacher-cache ./tcache --wikitext ./wikitext2_test_raw.txt \
  --panel ./open_multi_domain_v1.jsonl --no-thinking \
  --output-json ./eval.json --output-md ./eval.md
```

### `utq compare`

Compare two `utq.eval_report.v1` JSON reports with deterministic paired-document bootstrap confidence intervals (stdlib only).

```text
utq compare REPORT_A REPORT_B [options]
```

| Option | Default | Description |
|---|---|---|
| `REPORT_A`, `REPORT_B` | required | Paths to two `utq.eval_report.v1` JSON reports |
| `--metric {confident_flip,forward_kl,reverse_kl,top1}` | `forward_kl` | Primary paired comparison metric |
| `--track TRACK` | all shared | Track name selector for multi-track reports |
| `--no-by-domain` | off | Skip per-domain paired bootstrap breakdown |
| `--bootstrap N` | 10000 | Bootstrap replicates |
| `--seed SEED` | 20261215 | Deterministic RNG seed |
| `--min-docs N` | 10 | Minimum paired documents required before reporting separation |
| `--allow-panel-mismatch` | off | Allow comparing reports with missing or differing `panel_sha256` |
| `--allow-teacher-mismatch` | off | Allow comparing reports with differing or incomplete teacher identity (`teacher`, `teacher_revision`, `fp32_lm_head`, `enable_thinking`, `add_bos`) or PLE identity (`source_ple_encoding`, `runtime_ple_dtype`, `active_ple_dtype`); also bypasses `evaluation_identity` digest (`identity_sha256`), internal `panel_sha256_by_track` consistency, and per-track `teacher_lm_head_sha256` checks (the independent `panel_sha256` comparison remains enforced unless `--allow-panel-mismatch` is also set) |
| `--output-json FILE` / `--output-md FILE` | none | Write structured JSON or Markdown comparison |
| `--no-tui` | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | off | Print comparison JSON to stdout |

```bash
utq compare ./eval_a.json ./eval_b.json --output-md ./comparison.md
```

---

## Apple Silicon

### `utq omlx`

Install UTQ in the same environment as oMLX 0.8.7 or 0.8.8. The wrapper extracts UTQ-owned `--engram-dir DIR` (setting `UTQ_ENGRAM_DIR` for that process) and forwards all remaining arguments after `serve` to oMLX, including `--help` and anything after `--`. Only directories with `utq_config.json` use
the UTQ loader. Plain `omlx serve` runs unchanged. For a tokenizer that requires
checkpoint Python code, first review that code and explicitly set `UTQ_OMLX_TRUST_DIR`
to the trusted checkpoint directory (or a `:`-separated list of exact directories). The
wrapper resolves symlinks and never grants trust to other directories in the model root.

```bash
utq omlx serve --model-dir ./models --host 127.0.0.1
UTQ_OMLX_FUSED=0 utq omlx serve --model-dir ./models --host 127.0.0.1
```

The Qwen4 optimization supports both uniform (K=1) and dual-rate (K=2: 3.0/3.5,
3.5/4.0, 4.0/4.5, 4.5/5.0 bpw) Qwen4 checkpoints, checking the oMLX version,
runtime hooks, model layout, and a both-bank parity probe before installation. On a
version or hook mismatch, the wrapper disables fusion process-wide and falls back to
stock `utq.mlx` for UTQ directories; per-model layout or resident-PLE failures skip
fusion for that model only. If the oMLX custom loader attribute is absent, oMLX is left
untouched.

### `utq mlx`

Run or serve a complete or overlay `utq.v1` checkpoint on Apple Silicon via MLX (`utq[mlx]`, requires Apple Silicon arm64, macOS 15+, and Python 3.11+). Subcommands: `generate` and `serve`.

Standalone `utq.mlx.load(..., backend="mlx_vlm")` selects the same parity-verified
dual-rate experts for compatible Qwen4 layers (`UTQ_MLX_DUAL_RATE=0` disables the
dual-rate fast path; `UTQ_MLX_SHARED_FUSED=0` disables fused shared-expert + scalar-gate
+ routed combine inside `utq omlx serve`). On Apple Silicon M5+ (Metal 4 NAX), grouped
MoE prefill uses FP16-operand NAX `matmul2d` for both dual-rate and generic lane-major
MoE blocks (`UTQ_MLX_NAX_MOE=0` falls back to Metal 3.2 `simdgroup_half8x8`). Other
layouts keep the general bucket implementation.
With `mlx-vlm==0.8.5`, the local five-layer causal Qwen4-35B DFlash2 checkpoint needs
the explicit Python adapter below. It sets causal attention before constructing the
draft layers, checks the result and keeps the upstream registry unchanged.

```python
from mlx_vlm.generate import generate_step
from utq.mlx.qwen4 import load_causal_dflash2

draft = load_causal_dflash2("./Qwen4-35B-A3B-Dflash2")
# input_ids has shape (1, prompt_length). model is the loaded UTQ target.
tokens = generate_step(input_ids, model, None, None, draft_model=draft, draft_kind="dflash", temperature=0.0)
```

### `utq mlx generate`

Generate text from a complete or overlay `utq.v1` checkpoint on Apple Silicon via mlx-lm (`utq[mlx]`, requires Apple Silicon arm64, macOS 15+, and Python 3.11+).

```text
utq mlx generate [MODEL] -p PROMPT [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model MODEL` | `-m` | required | Local UTQ directory or Hugging Face repo ID |
| `--prompt PROMPT` | `-p` | required | Input prompt text |
| `--image PATH_OR_URL` | — | none | Optional image path or URL for multimodal VLM generation (repeatable; routes via mlx-vlm) |
| `--backend BACKEND` | — | `auto` | MLX backend: `auto`, `mlx_lm`, or `mlx_vlm` |
| `--max-tokens N` | `-n` | 256 | Maximum tokens to generate |
| `--system-prompt TEXT` | — | none | Optional system prompt for chat template |
| `--ignore-chat-template` | — | off | Send raw prompt without chat template |
| `--thinking` / `--no-thinking` | — | template default | Enable or disable reasoning mode in chat template |
| `--temperature T` / `--top-p P` | — | 0.0 / 1.0 | Sampling temperature (0.0 = greedy) and nucleus threshold |
| `--seed SEED` | — | none | Optional RNG seed for sampling |
| `--revision REV` | — | none | Hugging Face revision, branch, or commit SHA |
| `--base-dir DIR` | — | auto | Explicit base checkpoint directory for `packaging_mode="overlay"` checkpoints |
| `--engram-dir DIR` | — | auto | External directory holding shared external Engram safetensors shards (overrides `UTQ_ENGRAM_DIR`) |
| `--allow-unverified-base` | — | off | Allow loading an overlay base directory without `base_manifest_sha256` match |
| `--materialize-embedding` | — | off | Materialize embedding table instead of native Metal lookup |
| `--trust-remote-code` | — | off | Allow custom modeling/tokenizer Python from checkpoint |
| `--verbose` / `--json` | `-v` / — | off | Print timing stats to stderr / emit JSON to stdout |

```bash
utq mlx generate swbiggart/Qwen4-35B-A3B-UTQ-3.0bpw-16G -p "Write a Python LRU cache with O(1) get and put." -n 128
```

### `utq mlx serve`

Serve a complete or overlay `utq.v1` checkpoint over HTTP via mlx-lm or mlx-vlm's OpenAI-compatible server (`utq[mlx]` / `utq[mlx,vlm]`).

```text
utq mlx serve [MODEL] [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model MODEL` | `-m` | required | Local UTQ directory or Hugging Face repo ID |
| `--host HOST` / `--port PORT` | — | `127.0.0.1` / 8080 | Bind address and HTTP port (1–65535) |
| `--max-tokens N` | `-n` | 512 | Default max tokens per response |
| `--temperature T` / `--top-p P` | — | 0.0 / 1.0 | Default sampling parameters |
| `--allowed-origins ORIGIN` | — | `http://localhost, http://127.0.0.1` | Allowed CORS origins with scheme and port (repeatable or comma-separated) |
| `--revision REV` | — | none | Hugging Face revision, branch, or commit SHA |
| `--base-dir DIR` | — | auto | Explicit base checkpoint directory for `packaging_mode="overlay"` checkpoints |
| `--engram-dir DIR` | — | auto | External directory holding shared external Engram safetensors shards (overrides `UTQ_ENGRAM_DIR`) |
| `--allow-unverified-base` | — | off | Allow loading an overlay base directory without `base_manifest_sha256` match |
| `--log-level LEVEL` | — | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |

**Advanced options:** `--chat-template`, `--use-default-chat-template`, `--chat-template-args`, `--decode-concurrency` (8), `--prompt-concurrency` (4), `--prefill-step-size` (512), `--prompt-cache-size` (10), `--materialize-embedding`, `--backend` (`auto` / `mlx_lm` / `mlx_vlm`), `--trust-remote-code`.

```bash
utq mlx serve swbiggart/Qwen4-35B-A3B-UTQ-3.0bpw-16G --host 127.0.0.1 --port 8080
```

---

## Serve & hardware tools

### `utq doctor`

Inspect NVIDIA CUDA or Apple Silicon hardware, host RAM, cuBLAS/vLLM/oMLX readiness, and recommend the best-fitting published checkpoint without downloading weights (stdlib-only).

```text
utq doctor [options]
```

| Option | Default | Description |
|---|---|---|
| `--platform {auto,cuda,macos}` | `auto` | Target hardware platform |
| `--vram-gib FLOAT` | auto | Override NVIDIA GPU VRAM in GiB for offline sizing |
| `--sm TEXT` | auto | Override CUDA compute capability (for example, `sm_86`, `sm_89`, `sm_120`) |
| `--ram-gib FLOAT` | auto | Override host RAM (Linux) or unified memory (macOS) in GiB |
| `--mac-ram-gib FLOAT` | none | Shortcut for `--platform macos --ram-gib N` |
| `--lm-only` | off | Size for `--language-model-only` on NVIDIA (skips vision encoder) |
| `--json` | off | Emit machine-readable JSON output |

```bash
utq doctor
utq doctor --vram-gib 24 --ram-gib 16 --sm sm_86
utq doctor --mac-ram-gib 48 --json
```

### `utq serve`

Unified launcher for UTQ checkpoints. Selects vLLM on NVIDIA CUDA and oMLX or MLX on Apple Silicon, applies memory-safe defaults (including auto `--language-model-only` on ≤ 16 GiB GPUs), and prints the exact underlying command.

```text
utq serve MODEL [options]
```

| Option | Default | Description |
|---|---|---|
| `MODEL` | required | Hugging Face repo ID or local checkpoint directory |
| `--backend {auto,vllm,omlx,mlx}` | `auto` | Serving backend override |
| `--host HOST` / `--port PORT` | `127.0.0.1` / 8000 | Bind address and listen port |
| `--max-model-len N` | auto | Maximum context length (vLLM) |
| `--kv-cache-dtype {fp8,auto}` | `fp8` | vLLM KV cache dtype |
| `--gpu-memory-utilization FLOAT` | auto | vLLM GPU memory fraction (0.10–0.99) |
| `--mtp` | off | Enable Qwen4 1-token MTP speculative decoding (vLLM) |
| `--lm-only` / `--no-lm-only` | auto | Force or disable `--language-model-only` (vLLM) |
| `--ple-mmap {auto,on,off}` | `auto` | Linux disk-backed `mmap` NF4 PLE mode (`auto` enables below 24 GiB RAM) |
| `--engram-dir DIR` | auto | External directory holding shared external Engram safetensors shards (sets `UTQ_ENGRAM_DIR`; Apple Silicon `omlx`/`mlx` only, rejected on `vllm`) |
| `--api-key KEY` | none | Optional API key for vLLM serving (redacted from logs/JSON; rejected on oMLX/MLX) |
| `--extra-arg ARG` | none | Extra backend flag forwarded verbatim (repeatable) |
| `--dry-run` / `--json` | off | Print resolved command and env overrides without launching (`--json` requires `--dry-run`) |

```bash
utq serve swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --dry-run
utq serve swbiggart/Qwen4-35B-A3B-UTQ-3.6bpw-18G --ple-mmap on --dry-run --json
```

### `utq bench`

Run a quick streaming TTFT, prefill throughput, and decode throughput smoke benchmark against any running OpenAI-compatible UTQ server (vLLM, oMLX, or MLX; stdlib-only).

```text
utq bench [options]
```

| Option | Default | Description |
|---|---|---|
| `--url URL` | `http://127.0.0.1:8000` | Running server base URL (`https://` or loopback `http://` only) |
| `--model NAME` | auto | Served model ID (auto-discovered from `/v1/models` if omitted) |
| `--endpoint {auto,chat,completions}` | `auto` | API endpoint (`auto` tries `/v1/chat/completions`, falling back to `/v1/completions` on HTTP 400) |
| `--prompt-tokens LIST` | `256,2048` | Comma-separated approximate prompt lengths to test |
| `--max-tokens N` | 64 | Generated tokens per prompt (4–4096) |
| `--warmup N` | 1 | Warmup requests before timing |
| `--api-key KEY` | none | Optional Bearer API key |
| `--timeout SEC` | 180 | Per-request HTTP timeout in seconds |
| `--json` | off | Emit machine-readable JSON receipt |

```bash
utq bench --url http://127.0.0.1:8000
utq bench --url http://127.0.0.1:8000 --prompt-tokens 256,2048,8192 --json
```

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `UTQ_CACHE_DIR` | `~/.cache/utq` | Cache directory for on-demand compiled CUDA/Metal native libraries |
| `UTQ_QUIET` | `0` | Set `1` to suppress per-layer `utq mix`, `utq quantize`, and `utq calibrate` progress output on stderr |
| `UTQ_NO_TUI` | `0` | Set `1` to disable the live ANSI Horizon progress TUI on stderr and fall back to plain single-line logs |
| `UTQ_RANGE_WORKERS` | `16` | Concurrent keep-alive HTTP Range workers for remote `utq mix` shard assembly (clamped to `1..32`) |
| `UTQ_PREFILL_THRESHOLD` | 64 | Token threshold switching dense CUDA layers to dequant + `torch.mm` prefill |
| `UTQ_MOE_PREFILL_THRESHOLD` | 8 (or `UTQ_PREFILL_THRESHOLD` if set) | Token threshold switching routed MoE CUDA layers to prefill dispatch |
| `UTQ_MOE_PREFILL_MODE` | `bf16` | Routed MoE CUDA prefill dispatch mode (`bf16` BF16 TC default, or `int8` INT8 TC) |
| `UTQ_CUDA_DEQUANT_WORKSPACE_MIB` | 64 | Pre-allocated BF16 dequant workspace size in MiB ([16, 256]) |
| `UTQ_CUDA_DECODE_SPLIT_K` | auto | Optional fixed Split-K factor override ([1, 12]) for dense CUDA decode |
| `UTQ_CUDA_PRE_CHUNK_SLOTS` | auto (65520 cap) | Optional max MoE prefill chunk slots ([512, 65520]) for CUDA VRAM-adaptive prefill scratch |
| `UTQ_CUDA_MOE_PREFILL_CUBLAS` | `auto` | Chunked MoE BF16 dequant + dynamic `cublasGemmGroupedBatchedEx` long-prefill path (`auto` enables on `dev_bf16_io`/vLLM above `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E` when not capturing graphs or deterministic replay while `dev_bf16` stays async; `0` forces fused TC, `1` forces cuBLAS) |
| `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E` | 112 | Minimum average tokens per expert (`slots / E`) triggering the cuBLAS MoE long-prefill path |
| `UTQ_CUDA_DENSE_FP8` | `1` | Enable cuBLASLt FP8 E4M3 dense prefill on SM89+ GPUs when `UTQ_CUDA_DENSE_PREFILL_FP8` is requested (`0` forces BF16 dense prefill via cuBLAS BF16 TC, or the UTQ BF16 TC fallback when cuBLAS is unavailable) |
| `UTQ_VLLM_MATERIALIZE_EMBEDDING` | `0` | Set `1` to materialize compressed embeddings to BF16 in vLLM |
| `UTQ_VLLM_PLE_MMAP` | `auto` | Disk-backed `mmap` NF4 PLE mode on Linux (`auto` enables below 24 GiB total or 15 GiB available host RAM to drop host RSS from ~15 GiB to ~4 GiB; `1` forces `mmap`, `0` forces pinned RAM) |
| `UTQ_VLLM_PLE_MMAP_DIR` | system temp dir | Optional directory for temporary Linux `mmap` NF4 PLE backing files |
| `UTQ_VLLM_INT8_HC` | `1` | `1` (default) keeps hyper-connection weights packed (~337 MiB saved, +37% 24 GB KV) and uses fused Qwen4 INT8 CUDA kernels for 1–32 tokens (+3.7% C=1); `0` promotes HC to model dtype at load time for native vLLM CuTe-DSL shortcuts |
| `UTQ_VLLM_INT8_GDN` | `0` | Non-HC `int8_gs64` linear handling in vLLM (e.g. `linear_attn.out_proj`): `0` (default) promotes to model dtype at load time for full C=4/C=8 Tensor Core throughput; `1` keeps weights packed in INT8 (~248 MiB VRAM savings) |
| `UTQ_MLX_EXACT_FP32` | `0` | Force IEEE-754 FP32 inner accumulation in MLX kernels |
| `UTQ_MLX_MULTI_RATE` | `1` | Enable single-launch fused N-rate (`K=2..8`) ragged multi-rate dispatch in MLX (`0` disables) |
| `UTQ_MLX_DISABLE_NAX` | `0` | Disable Apple M5+ Metal 4 NAX fast paths in MLX |
| `UTQ_MLX_DISABLE_ULTRA_CMD_BATCH` | `0` | Disable Apple Ultra MLX cmd-buffer defaults (pre-init) & decode stride |
| `UTQ_MLX_STREAM_LARGE_PROJECTIONS` | `0` | Enable 1-chunk-lag tile streaming for large output projections (`lm_head`) in MLX |
| `UTQ_OMLX_FUSED` | `1` | Enable pinned fused kernels in `utq omlx serve` (oMLX 0.8.7/0.8.8). Set to `0` to use stock UTQ. |
| `UTQ_OMLX_RESIDENT_PLE` | unset | Set to `1` with oMLX SSD offload disabled to stage the FP8 table on-device. Requires room for two copies during loading. |
| `UTQ_OMLX_RESIDENT_ENGRAM` | `0` | Set to `1` to keep external Engram tables resident in unified RAM instead of zero-RAM SSD offload in `utq omlx serve` |
| `UTQ_OMLX_MTP` | `0` | Set to `1` to force loading MTP speculative layers in `utq omlx serve` even when oMLX MTP CLI flags are not active |
| `UTQ_OMLX_CED_PREFILL` | `0` | Set to `1` to enable CED bounded-replay prefill in `utq omlx serve` |
| `UTQ_MLX_RESIDENT_PLE` | `auto` | `nf4_ple_gs64` PLE placement in `utq.mlx` / oMLX: `auto` keeps the NF4 table GPU-resident on Macs with ≥ 48 GiB unified memory when it fits the working set (else memory-mapped from the shards), `1` forces resident, `0` forces memory-mapped |
| `UTQ_MLX_RESIDENT_ENGRAM` | `0` | Set to `1` to copy external Engram tables into host RAM in `utq.mlx` instead of zero-RAM `mmap` offload |
| `UTQ_ENGRAM_DIR` | unset | External directory holding shared external Engram safetensors shards when a checkpoint omits them (also settable via `--engram-dir` on `utq serve`, `utq omlx serve`, and `utq mlx`) |
| `UTQ_ENGRAM_AUTO_DISCOVER` | `1` | Offline auto-discovery of shared external Engram shards from sibling checkpoint directories and the local Hugging Face Hub cache (`0` disables) |
| `UTQ_OMLX_TRUST_DIR` | unset | Permit checkpoint Python code only for this exact, explicitly trusted model directory. |
| `UTQ_MLX_LAYOUT` | `lane_major` | MLX resident trellis layout (`lane_major` 8-tile lane-major default, or `canonical` escape hatch) |
| `UTQ_METAL_LAYOUT` | `canonical` | Standalone Metal C ABI resident trellis layout (`canonical` zero-copy `mmap` default, or `lane_major`) |
| `UTQ_CUDA_ARCH` | auto | Optional CUDA SM architecture override (e.g. `sm_89`, `sm_120a`) for on-demand compilation |
| `UTQ_ENCODER_PLUGINS` | unset | Comma-separated external encoder plugin specs (`name=module.path:attr`) discovered alongside `utq.encoders` entry points for `utq quantize --encoder` |
| `UTQ_ENCODER_SLOTS` | auto | Optional concurrent encoder scratch slot count (1–4096 CUDA, 1–1024 Metal) for trellis quantization |
| `UTQ_SCALE_REFIT` | `1` | Closed-form FP64 Hessian row-scale refit after Viterbi LDLQ during `utq quantize` (`0` disables; bound into `encoder_tag` provenance) |
| `UTQ_METAL_ENCODER_THREADGROUP_SIZE` | auto | Optional Metal encoder threadgroup size override (32–1024, rounded down to a multiple of 32) |

### Advanced overrides

These variables override native toolchain/binary paths or overlay verification policies; leave them unset in normal use:

| Variable | Default | Description |
|---|---|---|
| `UTQ_SRC_DIR` | package source | Override source root used for on-demand CUDA/Metal compilation |
| `UTQ_NVCC` | `nvcc` on `PATH` | Override CUDA `nvcc` compiler executable path |
| `UTQ_CLANGXX` | `clang++` on `PATH` | Override macOS `clang++` compiler executable path |
| `UTQ_CUDA_ENCODER_LIB` | bundled / cached | Explicit path to `libutq_enc.so` |
| `UTQ_CUDA_RUNTIME_LIB` | bundled / cached | Explicit path to `libutq_cuda_runtime.so` |
| `UTQ_METAL_RUNTIME_LIB` | bundled / cached | Explicit path to `libutq_metal_runtime.dylib` |
| `UTQ_METAL_METALLIB` | bundled / cached | Explicit path to `utq_metal*.metallib` runtime shader archive |
| `UTQ_METAL_ENC_LIB` | bundled / cached | Explicit path to `libutq_metal_enc.dylib` |
| `UTQ_METAL_ENC_METALLIB` | bundled / cached | Explicit path to `utq_metal_enc.metallib` encoder shader archive |
| `UTQ_BASE_MODEL_DIR` | none | Explicit base checkpoint directory override for `"overlay"` checkpoints (honored by `utq.hf` and `utq.vllm`; ignored by `utq.mlx`, which requires CLI `--base-dir` or Python `base_dir=`) |
| `UTQ_ALLOW_UNVERIFIED_BASE` | `0` | Bypass `base_manifest_sha256` verification for `"overlay"` checkpoints when set to `1`/`true`/`yes` (`on` is not accepted; honored by `utq.vllm` only; `utq.hf` and `utq.mlx` require explicit Python/CLI `allow_unverified_base` / `--allow-unverified-base`) |

---

## Developer

### `utq codebooks`

Verify and print the pinned SHA-256 digests of the three frozen canonical codebooks (`gauss128_i8`, `gauss512_i8`, `gauss1024_i8`; stdlib only). `--json` emits `codebook_id`, `name`, `entries`, and `sha256` per codebook.

```bash
utq codebooks
utq codebooks --json
```

### `utq build-encoder`

Compile and cache `libutq_enc.so` for the local NVIDIA CUDA GPU (`utq[quant]` + full CUDA Toolkit `nvcc` and `cuda_runtime.h`, not pip `nvidia-cuda-nvcc`; Linux/WSL2 only).

```text
utq build-encoder [--device DEVICE] [--arch ARCH] [--json]
```

| Option | Default | Description |
|---|---|---|
| `--device DEVICE` | `0` | CUDA GPU index or `cuda:N` for SM auto-detection |
| `--arch ARCH` | auto | Explicit CUDA SM architecture override (e.g. `sm_89`, `sm_90a`, `sm_120a`) |
| `--json` | off | Output compiled library path as JSON |

```bash
utq build-encoder --device cuda:0
utq build-encoder --arch sm_120a
```

### `utq completion`

Generate shell completion scripts for `bash`, `zsh`, or `fish` on stdout (pure stdlib; no `--json` or `-o`).

```text
utq completion {bash,zsh,fish}
```

```bash
utq completion bash
utq completion zsh
utq completion fish
```
