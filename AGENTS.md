# AGENTS.md

This guide is for contributing to `utq`. To **operate** `utq` (default: `utq convert`, plus `plan`, `quantize`, `verify`, `eval`, `serve`), run `utq --agent-guide`.

## Required local checks

Run both suites from the `utq` repository root before opening a PR:

```bash
bash scripts/lint.sh --ci
PYTHONPATH=python python3 -m unittest discover -s tests -p 'test_*.py'
```

## Immutable architecture rules

- **Zero required dependencies:** `dependencies = []` in [`pyproject.toml`](pyproject.toml).
- **Lazy ML imports:** `import utq` and core CLI subcommands use Python 3.9+ stdlib only. Optional ML packages (`torch`, `transformers`, `vllm`, `mlx`, `mlx_lm`, `numpy`, `safetensors`, `accelerate`, `huggingface_hub`) stay lazily imported.
- **Hard size limits:** every production `.py` module under `python/utq/` and every MLX shader under `kernels/mlx/` is `<= 600` LOC; every new test file under `tests/` is `<= 800` LOC; new and edited code targets 120 columns. Ruff omits E501 for existing long lines.
- **Strict package DAG:** enforced by [`tests/test_utq_architecture.py`](tests/test_utq_architecture.py) (plugins `hf`, `vllm`, `mlx` never cross-import; lower layers never import upper layers).
- **Single-owner modules:** `python/utq/_core/env.py` (`UTQ_*` env parsing), `python/utq/_core/paths.py` (path containment and symlink guards), `python/utq/_core/overlay.py` (overlay resolution and SHA-256 verification), `python/utq/_core/model_specs.py`, `python/utq/_core/cuda_ops.py`, and `python/utq/_native.py` / `python/utq/_core/enc_common.py`.

## Encoder-provenance sensitivity

Editing hashed encoder, pipeline, or core modules (`QUANTIZER_PROVENANCE_SOURCES`, `_core/`, `allocate/`, `adapters/`, `encode/`, `sequential/`) changes the encoder provenance tag and invalidates default resume and `--shard-pool` shards (disable resume with `--no-resume`). Keep unrelated refactors off that hash path unless intentional.

## Frozen wire format

[`SPEC.md`](SPEC.md), [`spec/luts.bin`](spec/luts.bin), [`spec/luts.sha256`](spec/luts.sha256), and `conformance/vectors/v1/*` are immutable for `utq.v1`. Any wire-format change follows [`spec/VERSIONING.md`](spec/VERSIONING.md).

## Hygiene

- Every `.py`, `.sh`, and native source file starts with a single-line `# SPDX-License-Identifier: Apache-2.0` (or `// SPDX-License-Identifier: Apache-2.0`) header.
- Zero private paths, hosts, or RFC1918 IPs; zero committed benchmark receipts; zero unguarded GPU or network tests.
- Keep documentation in neutral present-tense first-release voice (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

## Docs that move together

Adding or changing CLI flags requires updating [`docs/cli.md`](docs/cli.md), subcommand help `Examples:`, and [`python/utq/cli/agent_guide.md`](python/utq/cli/agent_guide.md). Drift is enforced by [`tests/test_utq_agent_docs.py`](tests/test_utq_agent_docs.py) and [`tests/test_cli_contract.py`](tests/test_cli_contract.py).

## Pull Request & Release Workflow

- Land all changes on `main` via pull request using **squash merge** (direct pushes, force-pushes, and branch deletion on `main` are blocked; merged PR branches auto-delete).
- Every PR must pass `UTQ CI` (`conformance-and-tests (ubuntu-24.04, 3.9)` and `conformance-and-tests (ubuntu-latest, 3.12)`). When a PR touches code or packaging paths that trigger `Build Wheels`, wait for those builds to pass before merging as well.
- For releases, squash-merge the release PR into `main` first, then push the annotated tag `vX.Y.Z` pointing to the merged `main` commit.
- Wait for the tag `Build Wheels` run to attach `utq-*.whl`, `utq-*.tar.gz`, and `SHA256SUMS.txt` to the draft GitHub Release, update release notes with the final digests, publish the release, and dispatch `publish-pypi.yml` with `tag=vX.Y.Z`.

## Canonical Terminology & CLI Contract

- **Format, wire keys & codebooks:** Frozen `utq.v1` (`min_reader_version = 1`; additive extensions stay under `utq.v1` via `required_features`; `min_reader_version = 2` / `utq.v2` is reserved for breaking core changes). Codebooks: `gauss128_i8` (`CB_GAUSS128_I8`), `gauss512_i8` (`CB_GAUSS512_I8`), `gauss1024_i8` (`CB_GAUSS1024_I8`). Canonical wire keys: `*.trellis`, `*.signs`, `*.scales`, `signs_alias` (`signs_alias_json`), `signs_dtype`, `scale_factor`, `bpw_x2` (`bpw_x2_map_json`), and `packed_1bit_u32_signs`.
- **Precision (`bpw`):** Use `-b`/`--bpw`, `--dense-bpw`, `--embed-bpw`, and `--lm-head-bpw` (zero `--*-rate*` flags; allocator uses `--distortion-curve`; `--max-rates` is allowed as a model-wide rate-cardinality cap). In prose use "bits per weight (`bpw`)" and "tier" / "source checkpoint" (never "bitrate" or "rung").
- **Calibration and planning.** Disk calibration uses `--stream-from-disk`, `--activation-dir` and `--activation-cap-gib` on `convert` and `calibrate`. `--cal-len` and `--tokens-per-doc` both set `tokens_per_doc` (`cal_len`). Inline `utq.stats.v1` uses `ref_mode="source"` for BF16 `H_err` (`h_err_f16_b64`) and `moe_hits` (`expert_hits_u32_b64`) at every tier. Exact `index plan` and one-step `mix` accept `--sensitivity-file` and `--sensitivity-blend`. Tables with `includes_traffic=true` require `--traffic-power 0` (`traffic_power=0`) and no additional routing profile.

- **Scope & exclusion:** `--scope` accepts `{auto, experts, dense, all}` only; projection exclusion uses `--exclude-proj` (`exclude_proj`).
- **I/O & packaging:** Every `-o` long flag is `--output` (never `--out` or `--output-dir`). `utq finalize` uses `--base-dir DIR`, optional `--ple-dir DIR` (preserving Official `F8_E4M3` FP8 PLE shards verbatim), and `--mode {complete,overlay}` (`complete`, `overlay` with `base_weights/`, `passthrough`).
- **Per-expert mixing & index:** Additive `"per_expert_bpw"` (`*.trellis_flat`, `*.expert_bpw_x2`, `*.expert_codebook_id`) stays under `utq.v1` (`min_reader_version = 1`), assembled via `utq index`, `utq trace-router`, `utq search`, and `utq mix` (public checkpoint naming: `<Model>-UTQ-<bpw>-<N>G` tiers + `-UTQ-Sources` source bank).
- **CLI & Python API layout:** `utq` exposes 26 top-level commands (`convert`, `index`, `mix`, `search`, `trace-router`, `plan`, `quantize`, `calibrate`, `tune`, `finalize`, `discover`, `inspect`, `verify`, `card`, `publish`, `reproduce`, `eval`, `compare`, `doctor`, `serve`, `bench`, `mlx`, `omlx`, `codebooks`, `build-encoder`, `completion`), with Apple Silicon commands `utq mlx {generate,serve}` and `utq omlx serve`, canonical calibration/quant/eval flags (`--corpus`, `--mix-corpus`, `--max-docs`, `--tokens-per-doc`, `--shuffle-seed`, `--max-sequence-length`, `--wikitext-len`, `--hessian-damping`, `--expert-shrinkage`, `--ldlq-block-size`, `--viterbi-warmup-steps`, `--allow-rtn-fallback`, `--layers-per-batch`, `--allow-teacher-mismatch`), `lane_major|canonical` layouts, and canonical public Python entry points (`utq.hf.{load,register,unregister}`, `utq.mlx.load`, plus the optional `utq.mlx.qwen4.load_causal_dflash2` helper for standalone `mlx-vlm 0.8.5` causal DFlash2).
- **Disallowed terms:** Never emit `wrl128_i8`/`wrl512_i8`/`wrl1024_i8`, `*.s_u`/`*.s_row`/`s_u_alias`/`s_u_dtype`/`s_row_scale_factor`/`rate_x2`/`rate_map_json`/`packed_1bit_u32_su`, `base_non_experts`, `lut-hashes`, `--wikitext-n-ctx`, `--rate-curve`, `Wave 1`, `Track A`/`Track B`, `H_mix` in prose/help, `mlx-generate`/`mlx-serve`, `--complete-from`, `--license-from`, `--exclude-dense`, `calibrate-quant`, `dump-lut-hashes`, `build-enc`, or removed hidden flag aliases (`--arm-name`, `--arm-a`, `--arm-b`, `--out-json`, `--out-md`, `--enable-thinking`, `--system`, `--temp`, `--no-chat-template`, `--cors-origin`, `--cb-id`, `--rate-out`).
