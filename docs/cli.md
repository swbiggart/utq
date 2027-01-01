# CLI reference

The 26 top-level subcommands are grouped by workflow. Start with `utq convert` to encode and verify a
checkpoint. Use `utq tune`, `utq index` and `utq mlx` for tuning, checkpoint assembly and Apple Silicon inference.

Planning, local hardware checks, serving wrappers, benchmarking, completion, finalization, inspection,
verification, comparison and model cards use the Python 3.9+ standard library. Hub inspection, calibration,
quantization, tuning, evaluation and MLX serving load optional dependencies on demand.

`plan`, `convert`, `verify`, `card` and `reproduce` accept local paths or `org/model` IDs with `utq[hub]`.
Existing paths take precedence. Use `./` for a local path that must never resolve on the Hub.
`plan` reads config, index and safetensors headers only. It records the repository and commit for replay.
Other commands can cache full snapshots. `convert --dry-run` uses only the local cache and `convert --base-revision`
selects the remote source revision. `doctor org/model` reads only metadata. `serve` passes IDs to vLLM or MLX.

## Global options and exit codes

```text
utq [-h] [-V] [--agent-guide] [-q] [--color {auto,always,never}] [--debug] [--config FILE] [COMMAND ...]
```

- `-h`, `--help` — Print help and exit.
- `-V`, `--version` — Print the installed `utq` version and exit.
- `--agent-guide` — Print the bundled operator guide for coding agents (prefixed with `<!-- utq <version> -->`) and exit `0`.
- `-q`, `--quiet` — Suppress progress output and informational stderr diagnostics (accepted on root, group, and leaf subcommands, except `utq omlx serve` passthrough arguments after `serve`).
- `--color {auto,always,never}` — Control ANSI-16 color output (`auto` respects `NO_COLOR`, `TERM=dumb`, `FORCE_COLOR`/`CLICOLOR_FORCE`, and TTY detection; `NO_COLOR` and `--color=never` also disable live cursor-rewriting TUI mode; `--color=always` colors static output only). Accepted on root, group, and leaf subcommands except `utq omlx serve` passthrough arguments after `serve`.
- `--config FILE` — Load a TOML job or a single-target TOML plan.
- `--debug` — Print full Python tracebacks on errors instead of formatted single-line diagnostics.

**JSON output and errors:** with `--json`, commands print a single JSON document on stdout (progress and warnings go to stderr). On error, `--json` writes `{"ok": false, "error": "...", "code": "ERR_..."}` (with optional `"cmd"` on parsed subcommands and optional `"hint"`) to stdout with empty stderr and returns the matching non-zero exit code.

| Exit code | Meaning |
|---:|---|
| `0` | Success (or clean pipe close on `BrokenPipeError`) |
| `1` | Runtime, I/O, verification, or promotion-gate `REJECT` failure (server wrappers `serve`, `omlx`, and `mlx serve` forward the child exit status) |
| `2` | Argument or usage error, missing optional Python dependency, or missing toolchain for a native source build |
| `130` | Interrupted (`Ctrl-C` / `KeyboardInterrupt`) |
| `137` | Process killed by OS `SIGKILL` (commonly out-of-memory / OOM killer) |
| `143` | Process terminated by OS `SIGTERM` |

---

## TOML config files (`--config`)

Set `command` in a job file and use long option names with underscores or hyphens. For example, save
this as `job.toml` and preview it with `utq --config job.toml --dry-run --json`.

```toml
command = "convert"
model = "./model-bf16"
output = "./model-utq"
bpw = 4
gpus = [0, 1]
dataset = "mix"
```

For a shared `utq.toml`, select the command on the CLI. Each table supplies that command's options.

```toml
[plan]
model = "./model-bf16"
target_gib = 16
output = "plan.toml"

[convert]
model = "./model-bf16"
plan = "plan.toml"
output = "./model-utq"
```

```bash
utq plan --config utq.toml
utq convert --plan plan.toml ./model-bf16 -o ./model-utq --dry-run
```

Run `utq convert --config utq.toml --dry-run` to use the second table. Nested commands accept
`[index.tune]` or `["index tune"]`, or a job with `command = "index tune"` or `command = ["index", "tune"]`.
Use booleans for switches. Arrays repeat options such as `--source` and supply comma-separated values
for options such as `--gpus`. Paths resolve from the working directory. Hub IDs keep their usual meaning.

CLI arguments replace file values, including an entire repeated option or a mutually exclusive choice.
For a single-target `utq.plan.v1` file, `utq --config plan.toml ./model-bf16 -o ./model-utq --dry-run`
defaults to conversion and supplies `--plan plan.toml`. An explicit CLI budget or `--plan` takes precedence.
Use one config file per invocation. Options after `--` or `omlx serve` pass through unchanged.

## Create

`utq convert` is the default single-command workflow for encoding a checkpoint start-to-finish. Use `plan`, `calibrate`, `quantize`, `finalize`, and `tune` individually for multi-budget Hessian reuse, `--shard-pool` sweeps, or custom pipelines.

### `utq convert`

Convert a BF16 Hugging Face checkpoint into a verified `utq.v1` checkpoint. The command plans the allocation,
calibrates, encodes, packages and verifies the result. Optional PV-Tuning promotes the selected checkpoint
in place and keeps the original in `<output>.pre-pv`. Use `--no-tui` for plain logs or `--json` for a single
JSON document on stdout.

With `--trust-remote-code`, pass `--discovery-report FILE` and `--discovery-key-file FILE` for the
source model. See [utq discover](#utq-discover).

```bash
utq convert ./model-bf16 -o ./tiers --tiers 12,16,24 --dry-run --encode-mweights-s 20
utq convert ./model-bf16 -o ./tiers --tiers 12,16,24 --shard-pool ./pool
utq convert ./model-fp8 -o ./overlay -b 4 --source-format fp8 --hessian-dir ./h --low-disk
```

`--tiers GIB,...` takes distinct positive `--target-gib` budgets in standard mode. The command checks all
plans first and writes one directory per budget (`12G`, `16G`, `24G`). It captures Hessians once in
`<output>/hessians` and shares `<output>/shard-pool`. Override those paths with `--save-hessians-dir` and
`--shard-pool`, or supply `--hessian-dir` to skip capture. Use `--json` for all tier summaries. A single
`--eval-output-json` destination and `--allow-rtn-fallback` are incompatible with `--tiers`.
If a later tier fails, the JSON response includes completed tiers, `failed_tier` and `error`.

`--source-format {auto,fp8,mxfp4}` defaults to automatic discovery. An explicit format requires at least one
matching selected weight, valid companion scales and `--hessian-dir` or explicit `--allow-rtn-fallback`.
The offline encoder reads FP8 E4M3 or packed MXFP4 E2M1 with block-32 E8M0 scales through
`SafetensorsIndex`. The CLI validates headers and leaves dequantization to the existing adapter.
It creates no expanded BF16 checkpoint. This path does not add calibration support for compressed teachers.
`--low-disk` selects overlay packaging. Keep the original base for loading. Complete-only options such as
`--eval` and auxiliary repacking require a complete checkpoint.

Time estimates assume 20 million selected weights/s per GPU (set `--encode-mweights-s` to a measured value),
1,000 calibration tokens/s per GPU and ideal parallel scaling. They exclude downloads, tuning, scoring and I/O.
Peak RAM allows 110% of source size plus the largest Hessian wave. Additional peak disk includes remaining
outputs, saved Hessians and PV copies. These planning estimates depend on reuse and the actual device.

Run `--dry-run` first. The `preflight` block reports source size, estimated output and Hessian sizes, host RAM
and free space on the output volume. The estimate uses the plan when available. For BF16 sources without a
plan it multiplies source bytes by the requested bits per weight divided by 16, using the layer-weighted mean
in a layer map. Allow extra space for tensors that retain their source precision. Conversion stops before
encoding if a reliable full-checkpoint estimate plus a 5% margin exceeds free space. On resume, the hard check
subtracts existing output and verified matching shards from a same-mount `--shard-pool`. Exact plans account
for `--embed-bpw`, `--lm-head-bpw`, `--dense-bpw` and `--exclude-proj`. Without a plan these flags, layer maps
and non-16-bit sources make the check advisory. With `--vision-bpw`, the estimate is advisory because
the decoder allocation does not account for changes in vision precision.

Use `utq convert ./vlm -o ./vlm-utq -b 3 --vision-bpw 4 --dry-run` to count eligible visual matrices.
Conversion writes them to `model-utq-vision.safetensors` with an identity Hessian. The vision encoder
receives no text calibration. The filter checks the module that owns each weight. For example,
`patch_embed.weight` stays at source precision, while a 2D `patch_embed.proj.weight` can qualify.
Norms, embeddings, biases and convolution kernels keep their source precision.
Both dimensions of a visual matrix must be at least 32. Conversion stops if no eligible matrices remain.
`--exclude-prefix` omits matching passthrough tensors from the output checkpoint. For example,
`--exclude-prefix mtp.` omits the drafter. With `--vision-bpw`, conversion stops before encoding if a
prefix matches any visual tensor, including a norm or convolution kernel.
A resolved plan saves `vision_bpw` and the prefix exclusions for replay.

Local resume requires an identical encoder tag. With `--shard-pool`, the encoder checks the exact tag first,
then equivalent tags in the same single-backend group. Finalization and mixing accept equivalent
tags within a registered backend group. The checkout lists source tags. Release wheels and the source
distribution also register both Linux encoder binaries. The macOS wheel adds its Metal encoder separately.
See [encoder provenance](verification.md#utq-030-encoder-tags-and-multi-family-verification).

With `--tiers`, the check reserves space for shared Hessians and the largest remaining tier on the same volume.
A rerun counts only pack growth alongside the output and checks temporary space for atomic layer replacements
separately. The combined tier estimate stays advisory because tiers can share hardlinks. Output estimates for
overlays, `--layers`, auxiliary repacking, `--exclude-prefix`, `--no-resume` overwrites and same-mount PLE
remain advisory, as do RAM, single-tier Hessian and PV-Tuning estimates.

`--eval` scores the final verified checkpoint against the source model after any PV-Tuning decision.
Supply WikiText, a panel, or an existing teacher cache. `--eval` requires `--packaging-mode complete`
(rejected with `overlay`). Existing teacher caches are validated before encoding starts. CUDA runs use the
selected GPU. Metal runs use the CPU for FP64 evaluation. The JSON summary includes KL, Top-1 agreement,
confident flips and per-domain results. If evaluation fails after verification, the conversion summary is
still emitted with `checkpoint_verified: true` and exit code `1`. Save the full report outside the
checkpoint and any PV-Tuning retained directories (`.pre-pv`, `.pv-rejected`, `.utq-pre-pv.*`) for `utq compare`.

**Execution routes:** `pre_captured` runs quantization directly when `--hessian-dir` or `--allow-rtn-fallback` is set; `inline` runs calibration and quantization in one wave pass (default for standard CUDA runs and for all inline `--mode sequential` runs on CUDA or Apple Silicon Metal/MPS); `two_step` captures a temporary or `--save-hessians-dir` Hessian pack before calling quantization (default for standard Apple Silicon runs, `--save-hessians-dir`, or plans with `embed`/`lm_head` adjustments).

```text
utq convert [MODEL] -o DIR (-b SPEC | --target-gib GIB | --target-bpw BPW | --plan FILE | --device-memory-gib GIB) [options]
```

Standard conversion keeps fused dense projections intact, including row order and bias. Each matrix uses one
precision and codebook. Use `--exclude-proj self_attn.qkv_proj,mlp.gate_up_proj` to preserve both, or name either
matrix alone. Component exclusions require split weights. Omit `--antithetic-mlp` for fused gate/up. Sequential
mode and PV-Tuning reject selected fused dense targets.

With `--scope all`, use `--exclude-proj mlp.shared_experts.gate_proj` to keep the shared gate in BF16.
The same prefix accepts `up_proj` and `down_proj`.

With `--plan`, conversion restores `exclude_proj` when the plan includes saved `convert_params.exclude_proj`;
an explicit conflicting `--exclude-proj` override is rejected. For `utq.plan.v1` plans created by
`utq plan --exclude-proj` (without `convert_params`), pass the matching `--exclude-proj` value and replay
verifies it against source headers. To change exclusions, generate a new plan.
Replay checks the selected projections and allocation against source headers before loading weights.
Regenerate an incompatible plan from the source checkpoint. If encoder tags differ across builds, regenerate
the affected shards with the same build. Standalone finalization without source weights can check the shard
structure and any explicit plan assignments, but cannot establish full source coverage.

On `gauss1024_i8` (`cb=2`), 6.5 and 7.0 bpw give substantial gains in signal-to-noise ratio over 6.0 bpw.
At 7.5 and 8.0 bpw, gains taper off as distortion approaches the signed-int8 LUT floor.

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required | Source Hugging Face checkpoint directory |
| `--output DIR` | `-o` | required | Output directory for finalized `utq.v1` checkpoint |
| `--bpw SPEC` | `-b` | — | Uniform half-bit bpw (1.0–8.0) or layer range map (e.g. `0-3:3.5,4-39:2.5`) |
| `--target-gib GIB` | — | — | Target total resident memory footprint in GiB |
| `--target-bpw BPW` | — | — | Target average quantized bits per weight (1.0–8.0) |
| `--plan FILE` | — | — | Single-target `.json` or `.toml` plan from `utq plan` |
| `--device-memory-gib GIB` | — | — | Per-device VRAM or unified memory budget in GiB (mutually exclusive with `--bpw`/`--target-gib`/`--target-bpw`/`--plan`) |
| `--max-model-len INT` | — | `8192` | Maximum sequence length for `--device-memory-gib` KV-cache budgeting |
| `--tensor-parallel-size INT` | `-tp` | `1` | Tensor-parallel device count for `--device-memory-gib` |
| `--kv-cache-dtype {fp8,auto,bf16}` | — | `fp8` | KV-cache dtype for `--device-memory-gib` |
| `--gpu-memory-utilization FLOAT` | — | `0.90` | Usable device memory fraction in `[0.10, 0.99]` |
| `--reserve-gib GIB` | — | auto | Optional per-device runtime/activation reserve override in GiB |
| `--kv-gib GIB` / `--fixed-overhead-gib GIB` | — | 0.0 / 0.0 | Extra KV-cache and fixed runtime reserves in GiB (for planning modes) |
| `--min-bpw BPW` / `--max-bpw BPW` | — | 2.0 / 6.0 | Half-bit bounds in 1.0–8.0 bpw when planning |
| `--offload-pattern REGEX` | — | none | Repeatable regex for tensors offloaded outside the resident budget |
| `--dataset {mix,diverse}` | — | `mix` | Built-in calibration preset (default when no `--corpus`, `--hessian-dir`, or RTN flag is given) |
| `--corpus FILE` | — | none | Calibration corpus file (`.jsonl` or `.txt`) |
| `--hessian-dir DIR` | — | none | Pre-captured per-layer Hessian directory (skips calibration) |
| `--mix-corpus FILE` | — | none | Additional calibration corpus mixed with `--corpus` (repeatable) |
| `--mix-weights WEIGHTS` | — | equal | Comma-separated positive corpus weights |
| `--chat-template {off,auto,on}` | — | `auto` for both presets, else `off` | Render JSONL `messages` and optional `tools` with the source tokenizer |
| `--save-hessians-dir DIR` | — | none | Persist captured FP64 Hessians to `DIR` (forces `two_step` route; rejected with sequential mode) |
| `--max-docs N` / `--tokens-per-doc N` | — | 64 / 1024 | Documents and tokens per document. Both default to 2,048 for `--dataset diverse` |
| `--shuffle-seed SEED` | — | 42 | Corpus shuffle seed |
| `--layers-per-batch N` | — | 4 | Decoder layers per forward wave |
| `--stream-layers` | — | off | Keep BF16 model on CPU and stream waves onto one GPU (conflicts with multi-GPU `--gpus`) |
| `--stream-from-disk` | — | off | Load one physical decoder layer from safetensors at a time in standard calibration. Mutually exclusive with `--stream-layers` |
| `--activation-dir DIR` | — | system temporary directory for non-looped decoders | Required for looped decoders with `--stream-from-disk`. Use local NVMe for temporary activation memmaps |
| `--activation-cap-gib GIB` | — | unset | Positive upper bound on activation memmap bytes in GiB |
| `--cal-len N` | — | same as `--tokens-per-doc` | Set `tokens_per_doc`, passed to calibration as `cal_len` |
| `--capture-lm-head-fisher` | — | off | Capture diagonal softmax Fisher weights for `lm_head` |
| `--no-lm-head-fisher` | — | off | Disable auto-enabled softmax Fisher weighting for `lm_head` |
| `--preset {fast,balanced,quality,max}` | — | `balanced` | Encoder preset (all presets default to `--mode standard`; `max` defaults `--max-docs 1568` and `--pv-preset thorough`) |
| `--mode {standard,sequential}` | — | `standard` | `standard` (default across all presets; supports multi-GPU, `--hessian-dir`, and `--shard-pool`) or experimental opt-in error-propagating `sequential` pass (inline sequential supports `--embed-bpw`, `--lm-head-bpw`, and `--capture-lm-head-fisher`, and rejects `--save-hessians-dir` and `--shard-pool`; `--deterministic` uses per-layer seeds derived from the base seed) |
| `--deterministic` | — | off | Enforce deterministic algorithms, seeds, and reduction order |
| `--scope {auto,experts,dense,all}` | — | `auto` | Quantization scope |
| `--dense-bpw BPW` | — | none | Dense bpw (1.0–8.0) for `all` or `dense`. Allows budgets, excludes `--plan` |
| `--exclude-proj NAMES` | — | none | Comma-separated dense projection short names to keep BF16 |
| `--vision-bpw BPW` | — | none | Quantize 2D floating-point vision weights in half-bit steps (1.0–8.0 bpw) |
| `--embed-bpw BPW` / `--lm-head-bpw BPW` | — | none | Half-bit `embed_tokens` or `lm_head` precision (1–8 bpw) |
| `--codebook-id {0,1,2}` | — | auto | Override codebook (`0=gauss128_i8`, `1=gauss512_i8`, `2=gauss1024_i8`; 1.0 bpw allows `0` only) |
| `--gpus GPUS` | — | all visible | Comma-separated CUDA device indices (e.g. `0,1`) |
| `--device DEVICE` | — | `auto` | Backend: `auto`, `cuda`, `cuda:N`, `metal`, or `mps` |
| `--layers LAYERS` | — | all | Subset of layer indices or ranges (e.g. `0-3,19`) |
| `--shard-pool DIR` | — | none | Content-addressed shard pool directory for hardlink reuse |
| `--hessian-damping DAMP` / `--expert-shrinkage ALPHA` | — | 1e-3 / 50.0 | Hessian damping ratio and per-expert shrinkage weight |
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
| `--ple-quant {none,nf4_gs64,int8_gs64}` | — | `none` | Optional group-64 NF4 or signed INT8 PLE quantization |
| `--passthrough-quant {none,int8_gs64}` | — | `none` | Optional group-64 INT8 passthrough projection quantization |
| `--mtp-quant {none,nf4_gs64}` | — | `none` | Optional group-64 NF4 MTP drafter quantization |
| `--exclude-prefix PREFIX` | — | none | Omit matching passthrough tensors (repeatable). With `--vision-bpw`, only non-visual prefixes are allowed |
| `--base-revision REV` | — | none | Pinned upstream revision SHA for metadata |
| `--pv-tune` / `--pv-corpus FILE` / `--pv-preset {fast,balanced,thorough}` | — | off / none / `balanced` (`thorough` on `max`) | Optional gated post-quantization PV-Tuning promoted atomically into `-o` (requires `--pv-corpus`) |
| `--pv-docs N` / `--pv-discrete-scope {dense_shared,top_experts,all}` / `--pv-top-experts K` | — | `256` / `dense_shared` / `16` | Decoupled PV document count (independent of `--max-docs`) and discrete refinement scope |
| `--keep-pre-pv` / `--pv-skip-gate` | — | off / off | Require `<output>.pre-pv` to be unused when retaining the pre-PV checkpoint (pre-PV is retained by default on promotion), or skip inline Stage-1/Stage-2 summary checks |
| `--aux-sim {auto,int8,none}` | — | `auto` | Sequential student INT8 auxiliary simulation (`auto` enables only for `--passthrough-quant int8_gs64`) |
| `--dry-run` | — | off | Preview allocation and resource estimates without loading weights or writing files |
| `--eval` | — | off | Evaluate the final checkpoint against the source model |
| `--eval-wikitext FILE` | — | none | Raw WikiText-2 text for evaluation |
| `--eval-panel FILE` | — | none | Multi-domain JSONL panel |
| `--eval-teacher-cache DIR` | — | temporary | Reuse teacher states or save them for the supplied inputs |
| `--eval-max-docs INT` | — | all | Limit documents per evaluation track independently of calibration |
| `--eval-output-json FILE` | — | none | Write the full report including per-document results outside the checkpoint |
| `--check-sha256` | — | off | Stream-verify shard SHA-256 digests during final verification |
| `--no-tui` / `--progress-jsonl PATH` / `--json` | — | off / none / off | Plain stderr progress, `utq.progress.v1` JSONL log, or stdout JSON summary |

```bash
utq convert ./model-bf16 -o ./model-utq -b 4.0
utq convert ./model-bf16 -o ./model-utq --device-memory-gib 16 --max-model-len 16384 --dry-run
utq convert ./model-bf16 -o ./model-utq -b 4 --eval --eval-panel ./panel.jsonl \
  --eval-max-docs 32 --eval-teacher-cache ./teacher-cache --eval-output-json ./eval.json
utq convert ./model-bf16 -o ./model-utq-16g --device-memory-gib 16 --preset quality \
  --ple-quant int8_gs64 --passthrough-quant int8_gs64 --mtp-quant nf4_gs64
```

### `utq plan`

Compute a mixed-precision allocation in half-bit steps (1.0–8.0 bpw) from `.safetensors` headers alone.
The planner uses greedy allocation with bounded local swaps and loads no weights (stdlib only).

```text
utq plan [MODEL] (-m DIR) (--target-gib GIB | --target-bpw BPW | --targets LIST | --device-memory-gib GIB) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required* | Local source Hugging Face checkpoint directory (*mutually exclusive with `--index`/`--source`) |
| `--target-gib GIB` | — | — | Single-target total resident memory footprint in GiB |
| `--target-bpw BPW` | — | — | Average bpw (1.0–8.0). Local `--target-bpw 1.0` requires `--min-bpw 1.0` |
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
| `--plan-profile {quality,balanced,speed}` | — | none | Experimental CPU allocation policy for checkpoint headers. Defaults to projection granularity when enabled. |
| `--granularity {layer,projection,expert}` | — | `layer` | Precision (bpw) allocation granularity (`expert` requires `--index`) |
| `--min-bpw BPW` / `--max-bpw BPW` | — | 2.0 / 6.0 | Half-bit bounds in 1.0–8.0 bpw |
| `--index PATH_OR_REPO` | — | none | Plan from a UTQ Index (`utq_index.json` or HF `owner/repo[@rev]`) |
| `--source PATH_OR_REPO` | — | none | Plan directly from repeatable source checkpoints (zero-index mode) |
| `--domain BLEND` | — | `general` | Domain profile or weighted blend for `--index` / `--source` planning |
| `--router-profile FILE` | — | none | Custom `utq.router_profile.v1` JSON file for `--index` / `--source` planning |
| `--budget-component NAME=VARIANT` | — | none | Base component variant override for `--index` / `--source` planning |
| `--allow-cross-author` | — | off | Allow combining sources across multiple authors in `--index` / `--source` planning |
| `--output FILE` | `-o` | stdout | Write a TOML plan for `.toml`, otherwise JSON. Source recipes use JSON. |
| `--verbose` | `-v` | off | Show per-layer allocation breakdown |
| `--json` | — | off | Print machine-readable JSON to stdout |

**Advanced options:** `--sensitivity SENSITIVITY` (`uniform`, `.json`/`.jsonl` path, or comma-separated multi-domain files, default `uniform`), `--sensitivity-combine {max,mean}` (`max`), `--gamma GAMMA` (0.53), `--distortion-curve {power,empirical}` (`power`), `--embed-bpw BPW` (account for quantized `embed_tokens` in `--target-gib`), `--lm-head-bpw BPW` (account for quantized `lm_head` in `--target-gib` and reinvest saved bytes into body layers), `--pin PIN` (e.g. `0-2:4.5,39:3.5`), `--offload-pattern REGEX` (repeatable), `--min-predicted-gain PCT` (5.0), `--codebook-id {0,1,2}` (`auto`), `--mode {standard,sequential}` (`standard`; `sequential` excludes `linear_attn.out_proj`), `--exclude-proj NAMES` (comma-separated dense projection short names kept lossless BF16).

**Single-target vs. multi-target output:** `--target-gib`, `--target-bpw`, or `--device-memory-gib` with `-o plan.json` or `-o plan.toml` writes a single-target `utq.plan.v1` file consumed by `utq quantize --plan`, `utq calibrate --target plan:plan.json=...`, and `utq convert --plan`. `utq convert` always writes a sanitized, self-replaying `utq_plan.json` (`plan_format="utq.plan.v2"`, `byte_breakdown`, `convert_params`, `provenance`) directly into `-o`, and `utq finalize DIR --repackage-ple -o OUT (--ple-quant {nf4_gs64,int8_gs64} | --ple-dir DIR)` hardlink-repackages only PLE shards of a complete verified checkpoint. `--targets` produces a multi-target comparison and shard-pool reuse preview.

For budgeted conversion with `--passthrough-quant int8_gs64`, UTQ counts eligible resident passthrough
matrices at one byte per weight plus a two-byte scale per group of 64 weights. Offloaded matrices do
not count toward the device budget.

#### Experimental planning profiles

Omit `--plan-profile` to keep the default allocation. Profiles respect the selected scope, pins, precision
bounds and memory budget. With `--plan-profile`, each `--pin` value must fall within the inclusive
`--min-bpw` and `--max-bpw` range. Use `--scope all` to include attention and shared experts in MoE layers.
Set `--granularity layer` to keep one precision per layer. With uniform sensitivity, profiles omit the
predicted KL reduction and precision recommendation.

- `quality` gives dense and shared projections three times the sensitivity weight of routed projections
  and gives the first and last selected layers a further 1.5× weight.
- `balanced` divides those weights by one plus twice the fraction of each projection read per token.
  Without valid routing counts, it uses the same weights as `quality`.
- `speed` minimizes modeled traffic by keeping unpinned projections at `--min-bpw`. It can leave space unused.

#### Decode weight traffic

**Resident** includes resident weights, alignment, runtime overhead and reserved KV space.
**Active/token (modeled)** estimates the weight bytes read for one decode token. It excludes those reserves, file padding,
offloaded tensors, vision encoders and draft heads. It includes a full output projection and one embedding
row, including the sign vector for a quantized lookup. A tied table serves both operations.

The JSON fields `active_bytes_per_token`, `active_gib_per_token` and `active_bytes_breakdown` describe this
estimate. Shared experts count in full. Routed bytes use the selected expert count divided by the total
from `config.json`, assuming equal traffic across experts. Without valid counts, the estimate includes all
routed bytes and sets `routed_active_estimated` to false. These figures do not measure throughput.

**Terminal rendering:** on interactive TTYs (`width >= 80`, `NO_COLOR` unset, `TERM != dumb`), `utq plan` renders a proportional memory bar (fixed / quantized / KV / headroom) and, whenever bpw varies across layers, a height-graded layer bpw sparkline using standard 16-color ANSI codes. On pipes, narrow terminals, or `NO_COLOR=1`, it emits plain aligned key/value text; `--json` always emits pure JSON.

```bash
utq plan ./model-bf16 --target-gib 16 -o ./plan-16g.json
utq plan ./model-bf16 --scope all --target-bpw 3 --plan-profile balanced -o plan.toml
utq plan ./model-bf16 --targets 16,24,32 --kv-gib 2.0
```

### `utq quantize`

Stream-quantize decoder layers, one projection at a time, into 16 KiB-aligned `utq.v1` shards.

- **NVIDIA CUDA** uses `utq[quant]` on Linux x86_64, WSL2 x86_64 or Linux aarch64. Both Linux wheels bundle the encoder. Only the [source fallback](#utq-build-encoder) needs the CUDA Toolkit. All GPUs in `--gpus` must share an SM architecture. Use WSL2 on Windows.
- **Apple Silicon (Metal 3.2+):** `utq[quant]` on macOS 15+ arm64 (Xcode Command Line Tools when building from sdist). Without CUDA, `--device auto` selects the native Metal encoder. Capture FP64 Hessians locally with `utq calibrate --hessians-only --device mps`, pass precomputed Hessians via `--hessian-dir`, or use RTN via `--allow-rtn-fallback`. Standard inline `utq calibrate --target` and `utq build-encoder` require NVIDIA CUDA; explicit opt-in inline `--mode sequential` runs on CUDA or Apple Silicon Metal/MPS.
- **Embeddings and `lm_head`:** pass `--embed-bpw` to quantize `embed_tokens` (`model-utq-embed.safetensors`, identity Hessian / row-wise RMS scaling) and `--lm-head-bpw` to quantize `lm_head` (`model-utq-lm_head.safetensors`, using `--lm-head-hessian` or an auto-discovered `hessian_lm_head*.pt` in `--hessian-dir`). Omit them to keep both as passthrough during `utq finalize --base-dir`.
  With tied embeddings, `--lm-head-bpw` requires a separate `lm_head.weight`.

```text
utq quantize [MODEL] -o DIR (-b SPEC | --plan FILE) [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required | Source Hugging Face checkpoint directory |
| `--output DIR` | `-o` | required | Output directory for quantized shards |
| `--bpw SPEC` | `-b` | — | Uniform bpw (1.0–8.0) or layer range map (e.g. `0-3:4.5,4-59:3.5,60-63:4.5`) |
| `--plan FILE` | — | — | Single-target `utq.plan.v1` file (`.json` or `.toml`) from `utq plan` |
| `--hessian-dir DIR` | — | none | Directory containing pre-captured per-layer Hessian caches |
| `--dense-bpw BPW` | — | `--bpw` | Dense projection bits per weight (1.0–8.0 bpw) for `--scope all` |
| `--dense-hessian-dir DIR` | — | none | Optional pre-captured dense layer Hessian directory for `--scope all` |
| `--exclude-proj NAMES` | — | none | Comma-separated dense projection short names to keep lossless BF16 (e.g. `linear_attn.out_proj`) |
| `--vision-bpw BPW` | — | none | Quantize 2D floating-point vision weights in half-bit steps (1.0–8.0 bpw) |
| `--embed-bpw BPW` | — | none | Set `embed_tokens` bpw (1.0–8.0) in half-bit steps with `kind="embedding"` |
| `--lm-head-bpw BPW` | — | none | Set `lm_head` bpw (1.0–8.0) in half-bit steps with `kind="dense"` |
| `--lm-head-hessian PATH` | — | auto | Optional `.pt` `[D, D]` final-hidden-state Hessian for `lm_head` (from published UTQ Hessian packs or custom pre-`lm_head` calibration; accepts `{"H": ...}` / `hessian` / `lm_head` / `H_lm_head` dicts or a raw `[D, D]` tensor). When omitted with `--lm-head-bpw`, auto-discovers `hessian_lm_head*.pt` (or fallback `lm_head.pt` / `lm_head_hessian.pt`) in `--hessian-dir` before requiring `--allow-rtn-fallback` |
| `--lm-head-fisher PATH` | — | auto | Optional `.pt` `[V]` diagonal softmax Fisher row weights for Fisher-weighted `lm_head` Viterbi encoding (auto-discovers `lm_head_fisher*.pt` in `--hessian-dir` or beside `--lm-head-hessian`) |
| `--no-lm-head-fisher` | — | off | Disable auto-discovered `lm_head_fisher*.pt` row weighting |
| `--preset {fast,balanced,quality}` | — | `balanced` | `fast` (`ldlq_block_size=1, viterbi_warmup_steps=32`), `balanced` (8, 128), `quality` (8, 128); all presets default to `--mode standard` |
| `--mode {standard,sequential}` | — | `standard` | `standard` (independent per-layer Hessians) or experimental opt-in `sequential` (error-propagating QEP pass; standalone sequential requires cross-Gram matrices in `--hessian-dir`) |
| `--deterministic` | — | off | Enable deterministic CUDA/Metal/PyTorch execution and fixed seeds |
| `--scope {auto,experts,dense,all}` | — | `auto` | Quantization scope |
| `--device DEVICE` | — | `auto` | Target backend: `auto`, `cuda`, `cuda:N`, `metal`, or `mps` (auto-selects Metal on Apple Silicon when CUDA is unavailable; cannot combine `metal`/`mps` or `cuda:N` with `--gpus`) |
| `--gpus GPUS` | — | all visible | Comma-separated CUDA GPU indices (e.g. `0,1`) |
| `--layers LAYERS` | — | all | Subset of layer indices or ranges (e.g. `0-3,19,24-25`) |
| `--shard-pool DIR` | — | none | Content-addressed shard pool directory for hardlink reuse (`--no-resume` skips local resume and pool lookup while still populating a configured pool with newly encoded shards) |
| `--pv-tune` | — | off | Run post-quantization Hybrid `utq.v1` PV-Tuning promoted atomically in place into `-o` (retaining `<output>.pre-pv`) (requires `--pv-corpus FILE`; conflicts with `--no-finalize`) |
| `--pv-corpus FILE` | — | none | Eval-disjoint PV corpus JSONL for `--pv-tune` (rejected without `--pv-tune`) |
| `--pv-preset {fast,balanced,thorough}` | — | `balanced` | PV-Tuning preset for `--pv-tune` (`fast` 1/8, `balanced` 2/16, `thorough` 3/32; rejected without `--pv-tune`) |
| `--pv-docs N` | — | `256` | Number of documents from `--pv-corpus` for post-quant PV-Tuning (decoupled from calibration `--max-docs`) |
| `--pv-discrete-scope {dense_shared,top_experts,all}` | — | `dense_shared` | Discrete update scope for post-quant PV-Tuning |
| `--pv-top-experts K` | — | `16` | Number of top experts selected when `--pv-discrete-scope top_experts` |
| `--keep-pre-pv` | — | off | Require `<output>.pre-pv` to be unused before promotion (the pre-PV checkpoint is always retained on promotion for rollback or comparison) |
| `--pv-skip-gate` | — | off | Bypass inline Stage-1/Stage-2 summary checks and promote the verified PV checkpoint (no extra end-to-end pre-PV teacher pass runs automatically; use `utq tune gate` for full held-out comparison) |
| `--no-tui` | — | off | Disable the live ANSI Horizon progress TUI on stderr and emit plain single-line progress logs (auto-disabled on non-TTYs, `NO_COLOR=1`, `TERM=dumb`, or `UTQ_NO_TUI=1`) |
| `--progress-jsonl PATH` | — | none | Append `utq.progress.v1` JSONL events (incl. `run_done`) to `PATH` |
| `--json` | — | off | Emit summary JSON to stdout (progress on stderr) |

**Advanced options:** `--codebook-id {0,1,2}`, `--adapter {auto,hf_generic}`, `--encoder NAME` (`builtin`, plugin name from `'utq.encoders'` entry points or `UTQ_ENCODER_PLUGINS`), `--encoder-opt KEY=VALUE` (repeatable plugin-specific option forwarded to `--encoder`), `--hessian-damping DAMP` (1e-3), `--expert-shrinkage ALPHA` (50.0), `--ldlq-block-size {1,8}`, `--viterbi-warmup-steps N`, `--chunk-experts CHUNK_EXPERTS` (32), `--seed SEED` (`0x55545131`), `--no-resume`, `--no-finalize`, `--allow-rtn-fallback`, `--antithetic-mlp`, `--allow-missing-license`.

For a multimodal checkpoint, run `utq quantize ./vlm -o ./vlm-utq -b 3 --vision-bpw 4 --hessian-dir ./hessians`.
Repeat `--exclude-prefix PREFIX` to skip selected visual weights during quantization. With `--plan`, the
saved `vision_bpw` applies unless you pass `--vision-bpw`. A full run that finalizes without a vision
precision removes the old vision shard and associated passthrough shards. Runs with `--layers` or
`--no-finalize` preserve the existing vision shard when no vision precision is set.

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

With `--trust-remote-code`, pass `--discovery-report FILE` and `--discovery-key-file FILE` for the
source model. See [utq discover](#utq-discover).

- **NVIDIA CUDA** supports a single GPU, multiple GPUs (`--gpus` via `accelerate`) or CPU-offloaded layer streaming (`--stream-layers`). Inline encoding uses the same [encoder discovery](#utq-build-encoder) as quantization.
- **Apple Silicon:** `--hessians-only` runs on MPS (auto-selected, or pass `--device mps`), and inline `--mode sequential` runs on MPS + Metal (auto-selected, or pass `--device metal`/`mps`), so calibrate → quantize → finalize runs entirely on a Mac. CPU is also accepted for `--hessians-only`.

For multi-GPU calibration, `UTQ_CALIBRATE_HESSIAN_RESERVE_MIB=4096` reserves 4 GiB on each
requested GPU in addition to at least 6 GiB of runtime headroom. This switches `device_map`
from `"auto"` to `"balanced"`. Each GPU must retain at least 1 GiB for model weights.
Choose a positive value in MiB for your workload. Zero or unset keeps automatic placement
(`device_map="auto"` without the extra reserve). Streamed runs ignore this setting.
Single-GPU runs use the reserve only when checking whether lookup tables fit in VRAM.

With `--save-hessians-dir`, `utq calibrate` atomically writes per-layer `layer_000.pt`..`layer_{L-1}.pt`, untied `hessian_lm_head.pt` (skipped cleanly with a note when word embeddings are tied), `hessian_meta.json`, and a deterministic `MANIFEST.sha256` directly consumable by `utq quantize --hessian-dir DIR` (including auto-discovery by `--lm-head-bpw`).

```text
utq calibrate [MODEL] (--corpus FILE | --dataset {mix,diverse}) (--target BPW=DIR [...] | --hessians-only --save-hessians-dir DIR) [options]
```

`--dataset diverse` defaults to 2,048 documents and caps each at 2,048 tokens after rendering.
It combines 1,664 text documents across code, multilingual prose, literature, law, education,
science and math with 128 conversations each from Glaive, OASST2 and APIGen. The first run
fetches 30 pinned source files or ranges and verifies each subset and the combined JSONL by
SHA-256. Later runs verify the cached `diverse_v1.jsonl`. Lower `--max-docs` to select a
balanced prefix before shuffling. Fixed quotas preclude `--mix-weights`.

Both presets use `--chat-template auto`. For custom JSONL, `--chat-template auto` renders
`messages` and optional `tools` with the source tokenizer and falls back to plain JSON/text if the
template is missing or rejects tools, while `--chat-template on` fails closed on missing or
failing templates. The cache stores unrendered records. The default for custom files,
`--chat-template off`, reads only `text`, `prompt` or `content`.

With `--deterministic`, capture fixes the RNG seeds, sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`
and fails on operations without deterministic implementations. For multi-GPU capture, add
`--gpus 0,1,2`. Each forward pass stops after its last requested layer unless it also captures
the output head. The final batch captures the head. Routed Hessians transfer to host memory
one layer at a time before saving when the accumulators fit on the GPUs.

With `--stream-from-disk`, looped decoders require an explicit `--activation-dir`. For a
`--layers` subset, replay stops at the final visit to the last requested layer. After the
first visit, the free-space check multiplies its activation bytes by the scheduled visit
count and adds 25% headroom. A hidden size of 2,048 or more requires another 64 GiB free.
Temporary files are removed when calibration completes or raises an error.

`--scope dense` on an MoE model selects attention, dense MLP and shared expert projections.
Use `--exclude-proj linear_attn.out_proj` to leave that projection in its original precision.
Pair the dense carrier with experts from the same model, weights, seed and compatible encoder.

The manifest records the public evaluation files checked during selection. Check your own evaluation
data separately.

| Option | Short | Default | Description |
|---|---|---|---|
| `MODEL` / `--model-dir DIR` | `-m` | required | Source Hugging Face checkpoint directory |
| `--corpus FILE` | — | required unless `--dataset` | Calibration corpus file (`.jsonl` or `.txt`) |
| `--dataset {mix,diverse}` | — | none | Three sources with `mix` or eight domains with `diverse` |
| `--mix-corpus FILE` | — | none | Additional calibration corpus file (`.jsonl` or `.txt`) mixed with `--corpus` (repeatable) |
| `--mix-weights WEIGHTS` | — | equal | Comma-separated positive corpus weights (e.g. `0.34,0.33,0.33`) matching `--corpus`/`--mix-corpus` or `--dataset mix` |
| `--chat-template {off,auto,on}` | — | `off` (`auto` for either preset) | Render JSONL `messages` and optional `tools` with `tokenizer.apply_chat_template` |
| `--target SPEC` | — | required unless `--hessians-only` | Repeatable `BPW=DIR`, `DIR@BPW` (with optional `:dense=BPW` / `:lm_head=BPW`), or `plan:FILE=DIR` target |
| `--hessians-only` | — | off | Capture per-layer + untied `lm_head` FP64 Hessians (plus optional `lm_head_fisher.pt` with `--capture-lm-head-fisher`, observed pre-final-logit-softcapping), `hessian_meta.json`, and `MANIFEST.sha256` without quantizing shards (requires `--save-hessians-dir`; conflicts with `--target`) |
| `--stream-layers` | — | off | Keep BF16 model on CPU and stream `--layers-per-batch` decoder layers onto GPU at a time to bound peak VRAM (cannot combine with multi-GPU `--gpus`) |
| `--stream-from-disk` | — | off | Load one physical decoder layer from safetensors at a time in standard calibration. Mutually exclusive with `--stream-layers` |
| `--activation-dir DIR` | — | system temporary directory for non-looped decoders | Required for looped decoders with `--stream-from-disk`. Use local NVMe for temporary activation memmaps |
| `--activation-cap-gib GIB` | — | unset | Positive upper bound on activation memmap bytes in GiB |
| `--cal-len N` | — | same as `--tokens-per-doc` | Set `tokens_per_doc`, passed to calibration as `cal_len` |
| `--gpus GPUS` | — | none | Comma-separated CUDA GPU indices for multi-GPU BF16 sharding via `accelerate` (e.g. `0,1`; mutually exclusive with `--device`) |
| `--preset {fast,balanced,quality}` | — | `balanced` | Encoder preset (all presets default to `--mode standard`) |
| `--mode {standard,sequential}` | — | `standard` | `standard` or experimental opt-in inline `sequential` (rejected with `--hessians-only`, `--shard-pool`, `--embed-bpw`, `--lm-head-bpw`, `--dense-hessian-dir`, and `--capture-lm-head-fisher`) |
| `--deterministic` | — | off | Enable deterministic CUDA/Metal/PyTorch execution and fixed seeds |
| `--scope {auto,experts,dense,all}` | — | `auto` | Quantization scope (`auto`, `experts`, `dense`, or combined MoE+dense `all`) |
| `--dense-bpw BPW` | — | none | Default dense projection bits per weight (1.0–8.0 bpw) for `--scope all` |
| `--dense-hessian-dir DIR` | — | none | Optional pre-captured dense layer Hessian directory for `--scope all` (inline if omitted) |
| `--exclude-proj NAMES` | — | none | Comma-separated dense projection short names to keep lossless BF16 (e.g. `linear_attn.out_proj`) |
| `--embed-bpw BPW` | — | none | Inline `embed_tokens` default (1.0–8.0 bpw). Conflicts with `--hessians-only` |
| `--lm-head-bpw BPW` | — | none | Inline `lm_head` default (1.0–8.0 bpw) for `model-utq-lm_head.safetensors` |
| `--lm-head-hessian PATH` | — | inline | Optional pre-captured `.pt` Hessian for `lm_head` |
| `--lm-head-fisher PATH` | — | inline | Optional pre-captured `.pt` softmax Fisher weights for `lm_head` |
| `--no-lm-head-fisher` | — | off | Disable softmax Fisher weighting for inline `lm_head` quantization |
| `--device DEVICE` | — | `auto` | Calibration device: `auto` (CUDA, or Apple Silicon MPS for `--hessians-only` or inline `--mode sequential`), `cuda[:N]`, `N`, `mps`/`metal`, or `cpu` (non-CUDA requires `--hessians-only`, except `mps`/`metal` with inline `--mode sequential`; mutually exclusive with `--gpus`) |
| `--layers LAYERS` | — | all | Subset of layer indices or ranges |
| `--shard-pool DIR` | — | none | Content-addressed shard pool directory for hardlink reuse (`--no-resume` skips local resume and pool lookup while still populating a configured pool with newly encoded shards) |
| `--pv-tune` | — | off | Run post-quantization Hybrid `utq.v1` PV-Tuning promoted atomically in place into `-o` (retaining `<output>.pre-pv`) (requires `--pv-corpus FILE`; conflicts with `--hessians-only` and `--no-finalize`) |
| `--pv-corpus FILE` | — | none | Eval-disjoint PV corpus JSONL for `--pv-tune` (rejected without `--pv-tune`) |
| `--pv-preset {fast,balanced,thorough}` | — | `balanced` | PV-Tuning preset for `--pv-tune` (`fast` 1/8, `balanced` 2/16, `thorough` 3/32; rejected without `--pv-tune`) |
| `--pv-docs N` | — | `256` | Number of documents from `--pv-corpus` for post-quant PV-Tuning (decoupled from calibration `--max-docs`) |
| `--pv-discrete-scope {dense_shared,top_experts,all}` | — | `dense_shared` | Discrete update scope for post-quant PV-Tuning |
| `--pv-top-experts K` | — | `16` | Number of top experts selected when `--pv-discrete-scope top_experts` |
| `--keep-pre-pv` | — | off | Require `<output>.pre-pv` to be unused before promotion (the pre-PV checkpoint is always retained on promotion for rollback or comparison) |
| `--pv-skip-gate` | — | off | Bypass inline Stage-1/Stage-2 summary checks and promote the verified PV checkpoint (no extra end-to-end pre-PV teacher pass runs automatically; use `utq tune gate` for full held-out comparison) |
| `--no-tui` | — | off | Disable the live ANSI Horizon progress TUI on stderr and emit plain single-line progress logs (auto-disabled on non-TTYs, `NO_COLOR=1`, `TERM=dumb`, or `UTQ_NO_TUI=1`) |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Emit calibration summary JSON to stdout |

**Advanced options:** `--codebook-id {0,1,2}`, `--layers-per-batch N` (4), `--max-docs N` (64, or 2,048 for `diverse`), `--tokens-per-doc N` (1,024, or 2,048 for `diverse`), `--shuffle-seed SEED` (42), `--hessian-damping DAMP` (1e-3), `--expert-shrinkage ALPHA` (50.0), `--ldlq-block-size {1,8}`, `--viterbi-warmup-steps N`, `--chunk-experts CHUNK_EXPERTS` (32), `--seed SEED` (`0x55545131`), `--save-hessians-dir DIR`, `--trust-remote-code` (off by default), `--no-resume`, `--no-finalize`, `--capture-lm-head-fisher`, `--antithetic-mlp`, `--allow-missing-license`.

```bash
# Capture a balanced prefix from eight domains
utq calibrate ./model-bf16 --dataset diverse --max-docs 512 --hessians-only --save-hessians-dir ./hessians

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

With `--trust-remote-code`, pass `--discovery-report FILE` and `--discovery-key-file FILE` for the
base model. See [utq discover](#utq-discover).
Both checkpoints must be local. The second checkpoint must have no custom code or the same approved
Python files and mappings.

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
| `--ple-dir DIR` | none | Optional checkpoint directory supplying replacement PLE N-gram embedding tensors (official F8_E4M3 or pre-packed `nf4_gs64` or `int8_gs64` PLE shards; preserves pure PLE files byte-for-byte, extracts mixed-file tail shards, and stamps `ple_embedding_dtype` in `config.json`; requires `--base-dir` and `--mode complete`) |
| `--passthrough-quant {none,int8_gs64}` | `none` | Optional additive group-64 symmetric `I8` quantization for hyper-connection and GDN `out_proj` passthrough linears (`required_features: ["int8_gs64"]`; requires `--base-dir` and `--mode complete`) |
| `--ple-quant {none,nf4_gs64,int8_gs64}` | `none` | Group-64 NF4 or signed INT8 PLE. Complete packages declare `nf4_ple_gs64` or `int8_ple_gs64` and set `ple_embedding_dtype` to the selected mode. |
| `--mtp-quant {none,nf4_gs64}` | `none` | Optional additive group-64 4-bit NormalFloat MTP head quantization (`required_features: ["nf4_mtp_gs64"]`; requires `--base-dir` and `--mode complete`) |
| `--mode {complete,overlay}` | `complete` with `--base-dir`, else `overlay` | Packaging mode (`complete` self-contained checkpoint or `overlay` quantized shards only) |
| `--base-revision REV` | none | Pinned upstream revision or commit SHA |
| `--exclude-prefix PREFIX` | none | Omit matching base tensors from passthrough (repeatable). Complete packaging rejects visual exclusions when the output contains quantized vision tensors |
| `--plan FILE` | none | Validate shards against `utq.plan.v1` (`.json` or `.toml`) and embed in `utq_config.json` |
| `--expected-layers SPEC` | none | Expected layer indices or ranges (e.g. `0-63`) |
| `--allow-partial` | off | Allow partial or non-contiguous layer ranges |
| `--repackage-ple` | off | Hardlink-repackage only PLE shards (`BF16`/`FP8`/`NF4`) of an existing complete checkpoint into `-o`/`--output DIR` |
| `--output DIR` | none | Destination directory for `--repackage-ple` (alias `-o`) |
| `--check-sha256` | off | Verify SHA-256 digests after `--repackage-ple` |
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

For routed weights, standard `utq quantize` measures each expert’s Hessian-weighted error against
the source weights during encoding. It stores the error ratios and available routing counts
in the shard headers and assembles `utq_stats.json` from those headers, including resumed layers.

Inline calibration measures each tier against the BF16 source, including the highest tier.
In `utq.stats.v1`, `ref_mode="source"` identifies source-referenced `H_err` ratios
(`h_err_f16_b64`) and `moe_hits` counts (`expert_hits_u32_b64`). Saving Hessians is optional.
Each routed layer in inline calibration has a matching `.stats.json` file beside the output
and pooled shard. Resume and pool reuse check the shard SHA-256 and merge the measurements
into `utq_stats.json`. Missing or mismatched measurements trigger a new capture for that
layer if no valid pool entry is available.

For `utq index plan` or one-step `utq mix`, supply a JSON object such as
`{"includes_traffic":true,"layers":{"0":[0.3,0.7]}}`. Each layer lists finite nonnegative
weights in expert order with positive total mass. Weights are normalized to mean one per layer.
When `includes_traffic` is true, use `--traffic-power 0` and omit routing and domain profiles
to avoid counting traffic twice. Otherwise the weights multiply the usual routing shares.
When you use `--layers`, compatible shards already in the output directory contribute their measurements.
An explicit `--router-profile` takes precedence over calibration counts.

Build and verify a UTQ index (`utq_index.json`), compute per-expert statistics (`utq.stats.v1`) or plan and tune a mix under a byte cap.

```text
utq index {build,verify,stats,plan,tune} [options]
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
| `--expert-hashes-out FILE` | — | none | Write per-expert hashes for local sources and pin the file digest in `expert_hashes_sha256` |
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
  --base-model org/Model-BF16 -o ./utq_index.json --expert-hashes-out ./utq_expert_hashes.bin
```

With `--expert-hashes-out`, use local source directories and separate output files outside those directories.
Pass the same file to `utq index plan` and `utq mix` with `--local-checkpoint DIR --expert-hashes FILE`
to verify individual experts in a mixed checkpoint.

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
utq index stats SOURCE_DIR [--ref-dir REF_UTQ_DIR] [--hessian-dir HESSIAN_DIR] [-o FILE] [--overwrite] [options]
```

| Option | Short | Default | Description |
|---|---|---|---|
| `SOURCE_DIR` | — | required | Local UTQ source checkpoint directory |
| `--ref-dir DIR` | — | optional | Compatible higher-precision UTQ reference checkpoint directory (required with `--hessian-dir`) |
| `--hessian-dir DIR` | — | none | Optional per-layer Hessian directory for Hessian-weighted error (requires `--ref-dir`) |
| `--output FILE` | `-o` | `<SOURCE_DIR>/utq_stats.json` | Output `utq_stats.json` path |
| `--overwrite` | — | off | Allow `scale_energy_proxy` to replace `encoder_measurement` when `--ref-dir` is omitted |
| `--base-model REPO_ID` | — | none | Optional upstream base model repo ID |
| `--device SPEC` | — | `cpu` | Diff device (`cpu`, `auto`, `cuda[:N]`, `mps`; falls back to CPU on MPS) |
| `--no-tui` | — | off | Disable live ANSI Horizon progress TUI on stderr |
| `--progress-jsonl PATH` | — | none | Append structured `utq.progress.v1` JSONL progress events to `PATH` |
| `--json` | — | off | Output JSON summary |

```bash
utq index stats ./qwen4-utq-3.5bpw --ref-dir ./qwen4-utq-5.0bpw --hessian-dir ./my_hessians -o ./qwen4-utq-3.5bpw/utq_stats.json
```

### `utq index plan`

Plan a per-expert mix under an integer byte or GiB budget. Each layer keeps gate and up projections
compatible for fusion. The planner counts selected shard and dense carrier bytes exactly. With `base_components`
in `utq_index.json` it includes fixed resident bytes (`budget_scope="total_resident"`). Otherwise it warns
and reports `budget_scope="routed_shards_only"`. A missing requested domain other than `general` stops planning.

The `planner` field in `utq.recipe.v1` identifies the solver. Small plans use exact dynamic programming
(`exact_dp` or `joint_exact_dp`). Large MoE plans use a near-optimal Lagrangian solver (`lagrangian` or
`joint_lagrangian`) that prices upgrades by loss reduction per byte and spends the remaining budget on
feasible upgrades. Joint Lagrangian solves fix candidate auxiliary donor pairs over shared per-layer
curves (evaluating all feasible Pareto pairs up to 24, or a window around the Lagrangian anchor above
that) before selecting the lowest-loss allocation. All solvers enforce the byte cap. Only the dynamic
programs guarantee a global optimum for the planning objective.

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
| `--max-k {1,2,3}` | — | 3 | Maximum distinct `(bpw, codebook)` tiers per layer |
| `--max-rates N` | — | none | Maximum active `(codebook, rate)` pairs across ragged multi-rate planning |
| `--joint-dense` | — | off | Jointly optimize dense projections, `embed_tokens`, `lm_head`, and routed MoE experts under one byte budget (requires `--granularity expert`; conflicts with `--dense-carrier`, `--local-checkpoint`, `--to-hf`) |
| `--dense-donor DIR` | — | none | Repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--dense-donors DIR` | — | none | Alias for repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--embed-donor PATH` | — | none | Optional `embed_tokens` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--lm-head-donor PATH` | — | none | Optional `lm_head` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--min-bpw BPW` / `--max-bpw BPW` | — | none | Optional source bpw floor / cap |
| `--role-weights GATE,UP,DOWN` | — | 0.28,0.32,0.40 | Relative gate, up and down projection weights |
| `--protect-early-layers N` | — | `auto` | Prioritize the first 15% of layers, rounded to the nearest layer with a minimum of one. Set to zero to disable. |
| `--traffic-power FLOAT` | — | 0.7 | Exponent applied to captured hit counts when no routing or domain profile is available |
| `--sensitivity-file FILE` | — | none | Import per-expert sensitivity for exact planning. Set `--traffic-power 0` when the table includes traffic |
| `--sensitivity-blend FLOAT` | — | 1 | Interpolate from ordinary expert weights (0) to externally weighted values (1) |
| `--rare-prior FLOAT` | — | 0.10 | Uniform traffic shrinkage in [0.0, 1.0] protecting rare experts |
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

### `utq index tune`

Select a local checkpoint by full-vocabulary KL against a cached BF16 teacher. Assembly runs on the CPU.
Scoring requires CUDA and the Hugging Face dependencies. Use held-out JSONL or gzipped JSONL with
`text` or `messages`, optional `tools`, unique `id` values and optional `domain` labels.

```bash
utq index tune --index ./utq_index.json --base-dir ./base --xval valid.jsonl \
  --target-gib 16 --hard-vram-cap-gib 16 --dry-run --json
utq index tune --index ./utq_index.json --base-dir ./base --xval valid.jsonl \
  --target-gib 16 --hard-vram-cap-gib 16 --dense-carrier ./dense \
  --template-dir ./templates --teacher-cache ./teacher --gpus 0,1 \
  -o ./winner --report ./scores.json --verify-winner
```

- Supply an `--index` with local MoE sources and expert statistics, or repeat `--source DIR` for uniform
  dense checkpoints. Dense runs compare whole checkpoints. MoE runs compare carriers, then tune projection
  weights, routing, early-layer protection and tier count. `--min-bpw` sets the expert precision floor.
- Repeat `--dense-carrier DIR` or use `--branches-dir DIR --carriers NAME,NAME`. Add `--include-bf16-dense`
  to try the base dense weights and `--include-bf16-embed-lm-head` to try base embeddings and output heads.
  Multiple carriers also enter a joint search that selects a dense donor per layer and chooses quantized
  embeddings and heads independently. `--include-decoupled-lm-head` adds a quantized embedding with the
  separate BF16 output head from the base. The report identifies the selected donors and auxiliary precisions.
- Both limits are required. `--target-gib` caps total text weights (`total_gib`). `--hard-vram-cap-gib` caps
  GPU-resident text weights (`gpu_gib`, also reported as `vram_gib`). Both include applicable overlay base tensors
  and exclude vision and MTP. Reserve space separately for KV cache and runtime buffers.
- `--ple-mode auto` excludes offloaded PLE from both limits, so the smaller limit applies and `ple_gib` is zero.
  In complete packages, explicit modes count CPU-offloaded PLE weights and scales (`ple_gib`) only toward
  `--target-gib`. For example, 16 GiB of GPU weights plus 4 GiB of PLE fits
  `--target-gib 20 --hard-vram-cap-gib 16`. Use `--ple-mode bf16` for base BF16 tables, `--ple-mode fp8`
  for FP8 tables from the base or `--ple-dir DIR`, and `--ple-mode nf4_gs64` or `--ple-mode int8_gs64`
  to repack base or donor tables into 4-bit or signed 8-bit values with a 2-byte scale per 64 weights.
  Reports use `null` for sizes unavailable during a dry run or when planning finds no feasible assignment.
- `--packaging-mode` defaults to `complete`. Only complete runs accept `--ple-dir DIR` for FP8 PLE
  or `--passthrough-quant int8_gs64` (default `none`). An `overlay` needs the pinned base when loaded.
- `--base-dir DIR` and `--xval FILE` (alias `--corpus`) are required. `--tokens-per-doc` defaults to 2048.
  Each domain has equal weight. A coordinate change must reduce mean paired KL by more than both
  `--min-delta-nats` (default 0.00001) and `--se-mult` (default 1) times the paired standard error.
- `--gpus` defaults to device 0. `--gpus-per-worker` (default 1) groups devices in the order listed.
  Each group scores one candidate at a time. The group size must divide the number of devices evenly.
  For example, `--gpus 0,1,2,3 --gpus-per-worker 2` scores one candidate on GPUs 0 and 1 and another on
  GPUs 2 and 3. Each GPU holds a contiguous range of decoder layers. The weight budget applies to the
  whole candidate, so allow enough memory on each GPU for its layers and runtime buffers.
- `--workers` caps concurrent groups. Available host RAM and `--per-worker-gib` (default 54) can lower
  that limit. Low memory triggers lazy teacher reads. Teacher generation uses all selected devices.
  Set `--template-dir` and `--teacher-cache` to reuse staged carriers and FP16 log probabilities across runs.
- `--dry-run` lists candidates without writes or model loading. Otherwise `-o` / `--output` must name a new
  directory. `--verify-winner` checks SHA-256 and scans metadata and shard headers before placing the winner.
  `--report FILE` writes the search history and `--json` prints it. Keep all destinations separate from inputs.
  Pass `--allow-cross-hessian` to mix Hessian-calibrated sources (`used_hessian="true"`) whose
  `hessian_fingerprint` values differ, recording a deterministic `mixed:<sha16>` fingerprint while keeping all
  other provenance checks strict.

### `utq trace-router`

Run a single no-grad forward pass over prompts to record per-expert router traffic (`utq.router_profile.v1`).

With `--trust-remote-code`, pass `--discovery-report FILE` and `--discovery-key-file FILE` for the
model. See [utq discover](#utq-discover).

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
| `--target-bytes BYTES` | — | none | Integer byte cap. With `--granularity expert`, use the [per-expert planner](#utq-index-plan). |
| `--fixed-non-routed-bytes BYTES` | — | none | Fixed bytes for non-routed tensors in a per-expert plan |
| `--tie-mode {gu,gud}` | — | none | Tie gate and up projections (`gu`) or all three projections (`gud`) |
| `--max-k {1,2,3}` | — | 3 | Maximum number of distinct precision and codebook pairs per layer |
| `--max-rates N` | — | none | Maximum active `(codebook, rate)` pairs across ragged multi-rate mixing |
| `--joint-dense` | — | off | Jointly optimize dense projections, `embed_tokens`, `lm_head`, and routed MoE experts under one byte budget (requires `--granularity expert`; conflicts with `--dense-carrier`, `--local-checkpoint`, `--to-hf`) |
| `--dense-donor DIR` | — | none | Repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--dense-donors DIR` | — | none | Alias for repeatable single dense donor UTQ checkpoint directory for `--joint-dense` (not comma-separated) |
| `--embed-donor PATH` | — | none | Optional `embed_tokens` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--lm-head-donor PATH` | — | none | Optional `lm_head` donor UTQ shard file or checkpoint directory for `--joint-dense` |
| `--role-weights GATE,UP,DOWN` | — | 0.28,0.32,0.40 | Relative gate, up and down projection weights |
| `--protect-early-layers N` | — | `auto` | Prioritize the first 15% of layers, rounded to the nearest layer with a minimum of one. Set to zero to disable. |
| `--traffic-power FLOAT` | — | 0.7 | Exponent applied to captured hit counts when no routing or domain profile is available |
| `--sensitivity-file FILE` | — | none | Import per-expert sensitivity for exact planning. Set `--traffic-power 0` when the table includes traffic |
| `--sensitivity-blend FLOAT` | — | 1 | Interpolate from ordinary expert weights (0) to externally weighted values (1) |
| `--rare-prior FLOAT` | — | 0.10 | Shrink traffic estimates toward a uniform distribution by a fraction in [0, 1] |
| `--dense-carrier DIR` | — | none | Hybrid dense carrier UTQ dir whose colocated 3D dense, `lm_head`, and `embed` shards are preserved |
| `--local-checkpoint DIR` | — | none | Local complete `utq.v1` checkpoint dir to delta-shrink, expand, or re-mix into a finalized complete checkpoint without a BF16 base |
| `--minimize-diff` | — | off | Opt-in bounded sticky-expert planning (<= 0.5% predicted loss budget) to reduce remote delta bytes (requires `--local-checkpoint` and one-shot per-expert planning) |
| `--expert-hashes FILE` | — | none | Optional pinned `utq_expert_hashes.bin` sidecar proving per-expert byte identity inside mixed local shards (requires `--local-checkpoint`) |
| `--allow-cross-author` | — | off | Explicitly allow combining sources across multiple authors |
| `--allow-cross-hessian` | — | off | Allow mixing Hessian-calibrated sources (`used_hessian="true"`) with distinct `hessian_fingerprint` values, recording `mixed:<sha16>` |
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

### `utq discover`

Inspect a local checkpoint without importing model code or loading tensor data. The `utq.discovery.v1`
report lists every tensor, its role, its logical dimensions and the reason for its decision. Discovery
does not establish runtime support for a model or verify the contents of weight payloads. These tensor
decisions describe the text backbone; visual projection matrices are selected separately when
`--vision-bpw` is requested.

```bash
utq discover ./model --scope all -o review.json
utq discover --init-key ./operator.key
```

Review the report, the Python files and the configuration before signing. Keep the key private and
outside the checkpoint. Signing scans the directory again. Verify that the fingerprint still matches
the report you reviewed before using the approval.

```bash
utq discover ./model --scope all --sign-key-file ./operator.key --operator alex --approve-remote-code -o signed.json
utq discover ./model --verify-report signed.json --verify-key-file ./operator.key --json
```

| Argument | Behavior |
|---|---|
| `MODEL` | Local checkpoint directory, required except with `--init-key`. |
| `--scope {auto,experts,dense,all}` | Default `auto` selects experts on MoE layers and dense projections elsewhere. |
| `-o`, `--output FILE` | Write the full JSON report atomically. |
| `--json` | Print the result as JSON on stdout. |
| `--init-key FILE` | Create a private key with mode 0600. Existing files are refused. |
| `--sign-key-file FILE`, `--operator NAME` | Sign the new report with the operator's HMAC key and identity. |
| `--approve-remote-code` | Include explicit permission to execute checkpoint code in the signature. |
| `--verify-report FILE`, `--verify-key-file FILE` | Check the signature and regenerate the report using its saved scope. |

Commands with `--trust-remote-code` require both `--discovery-report signed.json` and
`--discovery-key-file ./operator.key`, including for dry runs. Use local directories for all models.
The signature covers tensor headers, configuration digests, local code files and `model_file` targets.
The signed digest includes `model_dir_name`, so keep the checkpoint directory unchanged between verification and load.
Cross-repository code and adapter redirects cannot receive local approval. Review and sign again after changes.
Anyone with the verification key can also sign reports. Approval does not sandbox the code.

### `utq inspect`

Inspect a single `utq.v1` shard header, precision, codebook and alignment, or pass a UTQ directory
to model [decode weight traffic](#decode-weight-traffic) from headers. For a directory, total footprint
counts resident tensor data without file padding. An overlay includes only the weights it contains.

For `int8_gs64`, `aux_int8_packed_bytes` includes weights and scales. If `utq_config.json` lists promoted
weights in `int8_promoted_tensors` or `bf16_promoted_tensors`, their BF16 bytes replace the packed bytes in
the runtime estimate. `aux_int8_promoted_bf16_bytes` reports that subset and `aux_int8_bytes` counts
the remaining active packed weights. Runtime-only promotion settings are unavailable to header inspection.

```text
utq inspect PATH [--sha256] [--json]
```

| Option | Default | Description |
|---|---|---|
| `PATH` | required | UTQ checkpoint directory or a single `.safetensors` shard |
| `--sha256` | off | Stream the complete shard file to compute and display its whole-file SHA-256 digest |
| `--json` | off | Output shard metadata as JSON |

```bash
utq inspect ./model-utq --json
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
| `--gpu NAME` | — | omitted | GPU name for measured context and speed |
| `--tok-s FLOAT` | — | omitted | Measured decode tokens per second on `--gpu` |
| `--kv-context INT` | — | omitted | Measured usable KV context in tokens on `--gpu` |
| `--measured-vram-gib GIB` | — | omitted | Record measured peak GPU VRAM in GiB |
| `--collection-url URL` | — | none | Embed a Hugging Face collection badge in the model card header |
| `--family-table FILE` | — | none | Embed a Markdown model-family size comparison table file |
| `--strict-align` / `--check-sha256` | — | off | Enforce alignment / SHA-256 verification before emitting card |
| `--json` | — | off | Output verified checkpoint summary as JSON |

```bash
utq card ./model-utq --repo-id org/Model-UTQ --base-model org/Model -o ./model-utq/README.md
```

### `utq reproduce`

```bash
utq reproduce ./model-utq --json
utq reproduce org/Model-UTQ
```

`convert` writes `utq_recipe.json` (`utq.convert_recipe.v1`) alongside the resolved `utq_plan.json`.
`reproduce` checks the recipe digest and SHA-256 for the plan, index, configuration, runtime metadata,
licenses, notices and optional PV tuning manifest, then streams each
shard against the digests in the hashed `utq_config.json`. Use `--json` for the verification summary.
A trusted recipe checks the distributed files. It does not authenticate the publisher, hash the model card
or require fresh encoder runs to match across GPUs or toolkits. For a fresh run use
`utq convert ./model-bf16 -o ./new --plan ./model-utq/utq_plan.json` with the same calibration inputs.
Index recipes (`utq.recipe.v1`) belong to `utq mix`.

### `utq publish`

```bash
utq publish ./model-utq --repo-id org/Model-UTQ --dry-run --json
utq publish ./model-utq --repo-id org/Model-UTQ --confirm
utq publish ./model-utq --repo-id org/Model-UTQ --public --dry-run
```

The default `--dry-run` checks a complete local conversion and lists files without contacting the Hub.
Supply `--repo-id org/model` and use `--json` for a machine-readable list. Include an upstream license and
a `README.md` from `utq card`. The check rejects links, unexpected files, recipe or shard mismatches and
common private paths and credentials in text. Review the destination, contents and redistribution rights.
Only `--confirm` creates or updates the model repository with the authenticated Hub account. The preview
shows the requested visibility. Repositories default to private. Use `--public` to create a public repository
or allow an existing public destination. Existing visibility stays unchanged. Remove stale checkpoint files
from the destination before republishing. After upload, the command checks file sizes and available
Git LFS SHA-256 digests at the new commit.

---

## Evaluate

### `utq eval`

Evaluate a complete `utq.v1` checkpoint against a BF16 teacher using unclamped IEEE-754 FP64 Forward/Reverse KL, Top-1/Top-5 agreement, confident-flip rate, and ΔPPL (`utq[hf]`).

With `--trust-remote-code`, pass `--discovery-report FILE` and `--discovery-key-file FILE` for the
teacher if supplied, otherwise the model. See [utq discover](#utq-discover).
Both checkpoints must be local. The second checkpoint must have no custom code or the same approved
Python files and mappings.

```text
utq eval [MODEL] [options]
```

For teachers with scaled or softcapped logits, rebuild older caches in a new directory. The cache records the
scale and final soft cap under `lm_head.logit_postproc`. Reconstruction applies the scale first and the soft
cap second in FP32. Comparisons check `teacher_logit_postproc` for each selected track. Teachers without
either transform keep their existing evaluation identities.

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
| `--allow-vision-mismatch` | off | Allow different vision quantization settings. Text-only KL/PPL does not measure vision quality, and footprints can differ because of vision precision. |
| `--allow-teacher-mismatch` | off | Also bypass the vision mismatch check. Allow comparing reports with differing or incomplete teacher identity (`teacher`, `teacher_revision`, `fp32_lm_head`, `enable_thinking`, `add_bos`) or PLE identity (`source_ple_encoding`, `runtime_ple_dtype`, `active_ple_dtype`); also bypasses `evaluation_identity` digest (`identity_sha256`), internal `panel_sha256_by_track` consistency, and per-track `teacher_lm_head_sha256` checks (the independent `panel_sha256` comparison remains enforced unless `--allow-panel-mismatch` is also set) |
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

MLX memory-maps Qwen4 FP8 PLE by default. With mlx-vlm 0.8.5, set `UTQ_MLX_RESIDENT_PLE=1` to keep
the table in unified memory. For Qwen4-35B-A3B this adds about 19 GiB to peak MLX allocation compared
with the default `mmap` path. The loader checks working-set headroom and requires zero swap.

Standalone `utq.mlx.load(..., backend="mlx_vlm")` selects the same parity-verified
dual-rate experts for compatible Qwen4 layers (`UTQ_MLX_DUAL_RATE=0` disables the
dual-rate fast path; `UTQ_MLX_SHARED_FUSED=0` disables fused shared-expert + scalar-gate
+ routed combine inside `utq omlx serve`). On Apple Silicon M5+ (Metal 4 NAX), grouped
MoE prefill uses FP16-operand NAX `matmul2d` for eligible single-rate, dual-rate and
`MultiRate` lane-major blocks. `MultiRate` uses NAX from 4,096 routed slots with
2–8 active buckets. Set `UTQ_MLX_NAX_MOE=0` to use Metal 3.2 `simdgroup_half8x8`.
Other layouts keep the general bucket implementation.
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

With `--trust-remote-code`, pass `--discovery-report FILE` and `--discovery-key-file FILE` for the
model. See [utq discover](#utq-discover).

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

With `--trust-remote-code`, pass `--discovery-report FILE` and `--discovery-key-file FILE` for the
model. See [utq discover](#utq-discover).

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

Run `utq doctor` to check local hardware and runtime packages, see examples for several model families
and size published Qwen4 checkpoints. Pass a model to size that checkpoint alone. Local inspection reads
JSON files and safetensors headers. A Hub repo ID requires `huggingface_hub` and may cache metadata.
Neither path downloads weights.

The report shows the architecture, component sizes, estimated KV headroom, runtime support and launch
commands. Missing sizes appear as unknown. For BF16 sources, the 4.0 and 3.0 bits per weight estimates
assume uniform compression. Run the conversion preview for a specific allocation.

On GB10, `nvidia-smi` can report unavailable VRAM. In that case `utq doctor` sets `unified_memory`
and reads device capacity from PyTorch, falling back to total or available Linux RAM. Reserve space for
the host because the CPU and GPU share memory. Use `--vram-gib` to override the estimate.

```text
utq doctor [MODEL] [options]
```

| Option | Default | Description |
|---|---|---|
| `MODEL` | optional | Local checkpoint directory or Hugging Face repo ID |
| `--platform {auto,cuda,macos}` | `auto` | Target hardware platform |
| `--vram-gib FLOAT` | auto | Override NVIDIA GPU VRAM in GiB for offline sizing |
| `--sm TEXT` | auto | Override CUDA compute capability (for example, `sm_86`, `sm_89`, `sm_120`) |
| `--ram-gib FLOAT` | auto | Override host RAM (Linux) or unified memory (macOS) in GiB |
| `--mac-ram-gib FLOAT` | none | Shortcut for `--platform macos --ram-gib N` |
| `--lm-only` | off | Size for `--language-model-only` on NVIDIA (skips vision encoder) |
| `--json` | off | Emit machine-readable JSON output |

```bash
utq doctor
utq doctor ./model-utq --vram-gib 16 --json
utq doctor --vram-gib 24 --ram-gib 16 --sm sm_86
utq doctor --mac-ram-gib 48 --json
```

### `utq serve`

Launch a UTQ checkpoint with vLLM on NVIDIA CUDA or oMLX or MLX on Apple Silicon.
For local checkpoints, `--dry-run --json` includes `model_profile`. The launcher enables
`--language-model-only` automatically only for vision models on GPUs with at most 17 GiB.
For remote IDs it recognizes known vision model names without contacting the Hub.

Disk-backed PLE enables `--enforce-eager` on vLLM. Local models without PLE keep their graph settings.
The `--mtp` shortcut selects `qwen4_mtp` and requires a Qwen4 draft head. To configure another method,
pass `--extra-arg=--speculative-config` and a second `--extra-arg` with the JSON value.
For NemoChonk, `utq serve` checks the local manifest for `--scope dense` and rejects quantized
two-matrix experts. Download the checkpoint first and run `utq doctor ./model-utq` to check its layout.
The runtime must support the source-format experts. Full two-matrix checkpoints require TensorFold.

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
| `--ple-mmap {auto,on,off}` | `auto` | Linux disk-backed `mmap` quantized PLE mode (`auto` enables below 24/15 GiB RAM for NF4 PLE or 32/25 GiB for INT8 PLE with `--enforce-eager`) |
| `--engram-dir DIR` | auto | External directory holding shared external Engram safetensors shards (sets `UTQ_ENGRAM_DIR`; Apple Silicon `omlx`/`mlx` only, rejected on `vllm`) |
| `--api-key KEY` | none | Optional API key for vLLM serving (redacted from logs/JSON; rejected on oMLX/MLX) |
| `--extra-arg ARG` | none | Extra backend flag forwarded verbatim (repeatable) |
| `--dry-run` / `--json` | off | Print resolved command and env overrides without launching (`--json` requires `--dry-run`) |

```bash
utq serve ./model-utq --dry-run --json
utq serve swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G --dry-run
utq serve swbiggart/Qwen4-35B-A3B-UTQ-3.6bpw-18G --ple-mmap on --dry-run --json
```

### `utq bench`

Run a quick streaming TTFT, prefill throughput, and decode throughput smoke benchmark against any running OpenAI-compatible UTQ server (vLLM, oMLX, or MLX; stdlib-only).

```text
utq bench [options]
```

If the server omits streaming `usage`, timing still works. Token counts and throughput appear as
unavailable in text and as `null` in JSON.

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
| `UTQ_MOE_PREFILL_THRESHOLD` | 33 in `utq.vllm` and `utq.hf` (8 in core runtime), or `UTQ_PREFILL_THRESHOLD` if set | Token threshold switching routed MoE CUDA layers to prefill dispatch |
| `UTQ_CUDA_MOE_GROUP_DECODE` | 1 | Group up to four slots per expert during CUDA decode for three or more tokens (`0` disables) |
| `UTQ_MOE_PREFILL_MODE` | `bf16` | Routed MoE CUDA prefill dispatch mode (`bf16`, `int8`, `fp8`, or `auto`; `fp8` requires SM89+ and falls back to `bf16` on un-warmed Graph capture or deterministic batching) |
| `UTQ_DENSE_PREFILL_MODE` | `bf16` | Dense CUDA prefill dispatch mode (`bf16`, `fp8`, or `auto`; `fp8` uses cuBLASLt FP8 E4M3 via `utq_cuda_dense_linear_dev` for eager `m > 64` when `UTQ_CUDA_DENSE_FP8 != 0`, and falls back to `bf16` under CUDA Graph capture, post-capture stream mismatch, or deterministic batching) |
| `UTQ_CUDA_DEQUANT_WORKSPACE_MIB` | 64 in the core runtime, device-dependent in vLLM | BF16 workspace in MiB within [8, 256]. vLLM targets half of L2 in power-of-two steps from 8 to 64 MiB. Without L2 data it uses 8 MiB on detected SM 121 devices and 64 MiB otherwise. |
| `UTQ_CUDA_DECODE_SPLIT_K` | auto | Optional fixed Split-K factor override ([1, 12]) for dense CUDA decode |
| `UTQ_CUDA_PRE_CHUNK_SLOTS` | auto (65520 cap) | Optional max MoE prefill chunk slots ([512, 65520]) for CUDA VRAM-adaptive prefill scratch |
| `UTQ_CUDA_MOE_PREFILL_CUBLAS` | `auto` | Chunked MoE BF16 dequant + dynamic `cublasGemmGroupedBatchedEx` long-prefill path (`auto` enables on `dev_bf16_io` (vLLM and HF BF16) above `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E` when not capturing graphs or deterministic replay while `dev_bf16` stays async; `0` forces fused TC, `1` forces cuBLAS) |
| `UTQ_CUDA_MOE_CUBLAS_MIN_M_PER_E` | 96 | Minimum average tokens per expert (`slots / E`) triggering the cuBLAS MoE long-prefill path |
| `UTQ_CUDA_DENSE_FP8` | `1` | Enable cuBLASLt FP8 E4M3 dense prefill on SM89+ GPUs when `UTQ_CUDA_DENSE_PREFILL_FP8` is requested (`0` forces BF16 dense prefill via cuBLAS BF16 TC, or the UTQ BF16 TC fallback when cuBLAS is unavailable) |
| `UTQ_VLLM_MATERIALIZE_EMBEDDING` | `0` | Set `1` to materialize compressed embeddings to BF16 in vLLM |
| `UTQ_VLLM_PLE_MMAP` | `auto` | Disk-backed `mmap` quantized PLE mode on Linux (`auto` enables below 24 GiB total or 15 GiB available host RAM for NF4 PLE, or 32 GiB total / 25 GiB available for INT8 PLE; `1` forces `mmap`, `0` forces pinned RAM) |
| `UTQ_VLLM_PLE_MMAP_DIR` | system temp dir | Optional directory for temporary Linux `mmap` quantized PLE backing files |
| `UTQ_VLLM_INT8_HC` | `1` | `1` (default) keeps hyper-connection weights packed (~337 MiB saved, +37% 24 GB KV) and uses fused Qwen4 INT8 CUDA kernels for 1–32 tokens (+3.7% C=1); `0` promotes HC to model dtype at load time for native vLLM CuTe-DSL shortcuts |
| `UTQ_VLLM_INT8_GDN` | `0` | Non-HC `int8_gs64` linear handling in vLLM (e.g. `linear_attn.out_proj`): `0` (default) promotes to model dtype at load time for full C=4/C=8 Tensor Core throughput; `1` keeps weights packed in INT8 (~248 MiB VRAM savings) |
| `UTQ_MLX_EXACT_FP32` | `0` | Force IEEE-754 FP32 inner accumulation in MLX kernels |
| `UTQ_MLX_MULTI_RATE` | `1` | Enable single-launch fused N-rate (`K=2..8`) ragged multi-rate dispatch in MLX (`0` disables) |
| `UTQ_MLX_MOE_GROUP_DECODE` | `1` | Group up to four slots per expert in batched `MultiRate` decode (`0` disables) |
| `UTQ_MLX_DISABLE_NAX` | `0` | Disable Apple M5+ Metal 4 NAX fast paths in MLX |
| `UTQ_MLX_DISABLE_ULTRA_CMD_BATCH` | `0` | Disable Apple Ultra MLX cmd-buffer defaults (pre-init) & decode stride |
| `UTQ_MLX_STREAM_LARGE_PROJECTIONS` | `0` | Enable 1-chunk-lag tile streaming for large output projections (`lm_head`) in MLX |
| `UTQ_OMLX_FUSED` | `1` | Enable pinned fused kernels in `utq omlx serve` (oMLX 0.8.7/0.8.8). Set to `0` to use stock UTQ. |
| `UTQ_OMLX_RESIDENT_PLE` | unset | Set to `1` with oMLX SSD offload disabled to stage the FP8 table on-device. Requires room for two copies during loading. |
| `UTQ_OMLX_RESIDENT_ENGRAM` | `0` | Set to `1` to keep external Engram tables resident in unified RAM instead of zero-RAM SSD offload in `utq omlx serve` |
| `UTQ_OMLX_MTP` | `0` | Set to `1` to force loading MTP speculative layers in `utq omlx serve` even when oMLX MTP CLI flags are not active |
| `UTQ_OMLX_CED_PREFILL` | `0` | Set to `1` to enable CED bounded-replay prefill in `utq omlx serve` |
| `UTQ_MLX_RESIDENT_PLE` | `auto` | FP8 PLE uses `mmap` unless set to `1` with mlx-vlm 0.8.5. For `nf4_ple_gs64` or `int8_ple_gs64` in `utq.mlx` / oMLX, `auto` keeps the PLE table GPU-resident on Macs with ≥ 48 GiB unified memory when it fits the working set (else memory-mapped from the shards), `1` forces resident, `0` forces memory-mapped |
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
| `UTQ_MOE_HESSIAN_FLUSH_DOCS` | 32 | Maximum documents per stacked expert batch. Batching concatenates inputs for FP32 Gram matmuls, which can introduce small FP32 batch-boundary differences versus per-document accumulation. Set `UTQ_MOE_HESSIAN_FLUSH_DOCS=1` for bit-identical per-document Hessians. |
| `UTQ_MOE_HESSIAN_FLUSH_MIB` | 512 | Input buffer budget in MiB across active MoE layers. Reaching the limit ends a batch early, changing FP32 Gram batch boundaries. Set to 0 to disable buffering. |
| `UTQ_CALIBRATE_NO_PLACE_ON_GPU` | `auto` | On single-GPU loads, `0` keeps lookup tables on CPU. When `--gpus` selects multiple GPUs, `0` defers to Transformers' native multi-GPU device map. Automatic CUDA placement reserves `(reserve + 24 GiB) × GPUs`, excluding the FP64 MoE Hessian accumulators for each wave. Use `1` for an 8 GiB aggregate margin. Each layer must fit on its assigned GPU. |
| `UTQ_CALIBRATE_HESSIAN_RESERVE_MIB` | 0 (unset) | Extra MiB reserved per selected GPU during multi-GPU calibration. Positive values select `"balanced"` placement. Zero or unset keeps `"auto"` without the extra reserve. |

### Advanced overrides

These variables override native toolchain/binary paths or overlay verification policies; leave them unset in normal use:

| Variable | Default | Description |
|---|---|---|
| `UTQ_SRC_DIR` | package source | Override source root used for on-demand CUDA/Metal compilation |
| `UTQ_NVCC` | `nvcc` on `PATH` | Override CUDA `nvcc` compiler executable path |
| `UTQ_CLANGXX` | `clang++` on `PATH` | Override macOS `clang++` compiler executable path |
| `UTQ_CUDA_ENCODER_LIB` | bundled / cached | Path to a CUDA encoder library. Takes precedence over the wheel and source build. |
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

Resolve the CUDA encoder and print its path. UTQ checks `UTQ_CUDA_ENCODER_LIB` first, then a compatible
`utq/_libs/libutq_trellis_enc.so` or `utq/_libs/libutq_enc.so`. If neither is available, UTQ builds and
caches `libutq_enc_<sm>_<hash>.so` from source with the CUDA Toolkit (`nvcc` and `cuda_runtime.h`). The `--arch`
option selects the source build target and does not force a rebuild of a bundled encoder.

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
