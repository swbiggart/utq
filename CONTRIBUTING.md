# Contributing to UTQ (`utq.v1`)

`utq.v1` is a frozen binary weight encoding (`min_reader_version = 1`). Contributions follow a conformance-first, modular architecture so checkpoints stay bit-compatible across engines and platforms, and the Python core stays small, auditable, and dependency-free.

## Where contributions land

- **Model recipes and checkpoint adapters:** custom per-layer or per-projection quantization mixes, domain-specific calibration setups, and architecture adapters under `python/utq/adapters/`.
- **Independent conformance-verified readers:** `utq.v1` decoders and serving integrations for additional engines validated against `conformance/vectors/v1/` (see [INTEGRATING.md](INTEGRATING.md)).
- **New runtime backends:** framework integrations (for example routed MoE or TP > 1 serving paths) and hardware backends.
- **Hardware verification reports:** live test results, filed as GitHub issues, on compile-verified hardware such as NVIDIA A100 (sm_80), NVIDIA H100 (sm_90), and Apple M1–M3 (Metal 3.2).

## 1. Claiming `utq.v1` reader conformance

A reader may claim `utq.v1` conformance at one or more of these levels against [`spec/luts.bin`](spec/luts.bin) and [`conformance/vectors/v1/`](conformance/vectors/v1/) (normative definitions in [`SPEC.md`](SPEC.md#6-conformance-levels)):

- **L1 (exact bit-plane):** bit-exact `q` (`int8`, row-major padded `[N_pad, K_pad]` or `[E, N_pad, K_pad]`) and +0.0-canonicalized little-endian `float32` `W_rot` SHA-256 digests across all 21 positive vectors covering all 16 valid `(codebook_id, bpw_x2)` pairs (including 1.0 bpw on codebook 0 with `rate_1p0`) and structural edge cases.
- **L2 (numerical matvec and lookup):** decoded `y = W @ x` and embedding lookup agreement with the FP64 reference oracle (`include/utq_v1.h`, `reference/utq_decode_ref.py`) within `rtol = 1e-4, atol = 1e-5` (FP32), `rtol = 1e-11, atol = 1e-11` (FP64), or `rtol = 2e-2, atol = 2e-2` (BF16/FP16-activation hardware kernels on FP32 inputs; `rtol = 1e-3, atol = 1e-3` against exact BF16-rounded `x_rot`).
- **L3 (fail-closed rejection):** explicit rejection of all 18 negative vectors (invalid codebook/`bpw_x2` pairs including 1.0 bpw with codebooks 1 or 2, corrupt metadata, out-of-bounds `orig_shape`, unknown `required_features`, unsupported `min_reader_version`, broken `signs_alias`, and path traversal).

Run the CPU-only conformance kit from the repository root (no GPU or PyTorch required):

```bash
python3 conformance/run.py
```

See [INTEGRATING.md](INTEGRATING.md) for the reference integrations in this repository (native C ABI, `utq.hf`, vLLM, MLX) and the checklist for independent readers (ggml / ik_llama.cpp and custom C++ engines).

## 2. Permanent architecture and CI invariants

Every pull request must pass the CI gates in `tests/test_utq_architecture.py`, `tests/test_utq_native_parity.py`, and `scripts/lint.sh --ci`:

- **Line-count ceilings (no exemptions):**
  - Every production Python module under `python/utq/**/*.py` MUST be **≤ 600 LOC**.
  - Every MLX shader under `kernels/mlx/*.metal` MUST be **≤ 600 LOC**.
  - Every new test file under `tests/test_*.py` MUST be **≤ 800 LOC**.
- **Layer DAG and package isolation:**
  - `utq/_core/*` imports only Python stdlib + `utq._core.*` (plus `_native` in `_core/{enc_common,cuda_ops}.py` and allowlisted lazy third-party imports inside function bodies).
  - `utq/pack/*` imports only stdlib + `utq._core.*` + `utq.pack.*`.
  - `utq/allocate/*` imports only stdlib + `utq._core.*` + `utq.pack` + `utq.allocate.*`.
  - `utq/adapters/*` never imports `decode`, `_cli_util`, or upper-layer packages; `encode/math_ops.py` never imports upper-layer packages.
  - Runtime plugins (`hf`, `vllm`, `mlx`) never cross-import each other.
  - Every subpackage under `python/utq/` must be registered in `pyproject.toml` (`[tool.setuptools]` `packages` and `package-dir`).
- **Single-owner modules (no duplication):**
  - `UTQ_*` environment parsing (`"" == unset`): `python/utq/_core/env.py` only.
  - Pre-read path containment, `lstat`/`S_ISLNK`/`is_symlink`, and HF Hub snapshot blob validation: `python/utq/_core/paths.py` only.
  - Overlay base resolution and manifest SHA-256 verification: `python/utq/_core/overlay.py` only.
  - Canonical MoE activation, visual key patterns, and replaced-key rules: `python/utq/_core/model_specs.py` only.
  - `torch.library.Library` and `_register_fake` registration: `python/utq/_core/cuda_ops.py` only.
  - Native toolchain discovery and on-demand compilation: `python/utq/_native.py` and `python/utq/_core/enc_common.py` only.
- **Runtime and static hygiene:**
  - **Monkeypatch quarantine:** `setattr` and `sys.modules[...]` mutation stay inside plugin packages.
  - **Hot-path sync ban:** no `.item()`, `.cpu()`, or `.synchronize()` calls inside `forward`, `apply`, or `_utq_*` CUDA/embedding/MoE execution paths (outside the single guarded eager bounds check in `hf/embedding.py:UTQEmbedding.forward`).
  - **No inline GPU shaders:** shader strings longer than 40 lines belong in `kernels/`, not in `.py` files.
  - **Duplicate-AST-hash guard:** no duplicated ≥ 12-statement AST blocks across production modules (use the `# utq-arch:allow-dup` escape only when justified).
  - **Size and import-time budgets:** `python/` ≤ 3 MiB and the standalone repository tree ≤ 8 MiB (excluding `_libs/`, enforced by `scripts/lint.sh`), and a fresh-process `import utq` stays pure-stdlib and fast (< 50 ms).

## 3. Proposing format or runtime changes

Run the full lint, C++17 reference, conformance, architecture, and Python test suite before opening a pull request:

```bash
bash scripts/lint.sh --ci
PYTHONPATH=python python3 -m unittest discover -s tests -p 'test_*.py' -v
```

Live Apple Silicon GPU tests are opt-in so headless runs stay fast. On a Mac with MLX installed, set `UTQ_RUN_METAL_GPU_TESTS=1` to run the live MLX, Metal encoder, and MPS Hessian calibration suites (for example `test_utq_mlx_shaders.py`, `test_utq_mlx_lane_major.py`, `test_utq_metal_enc_live.py`, and `test_utq_calibrate_mps.py`).

Developer helper commands:

- `utq codebooks [--json]` — verify and print the pinned SHA-256 digests of the three frozen canonical codebooks (`gauss128_i8`, `gauss512_i8`, `gauss1024_i8`).
- `utq build-encoder [--device N] [--arch sm_XX] [--json]` — compile and cache `libutq_enc.so` for a local NVIDIA CUDA GPU.

Requirements for code changes:

- **Frozen native & wire contract:** Decoding or packing changes must preserve every L1, L2, and L3 conformance vector and pinned SHA-256 in `tests/test_utq_native_parity.py`. Wire-format proposals require a versioned specification change following [`spec/VERSIONING.md`](spec/VERSIONING.md).
- **Stdlib-only core package:** `pyproject.toml` core `dependencies` must remain empty. Core CLI subcommands (`plan`, `finalize`, `verify`, `inspect`, `card`, `compare`, `codebooks`), format verification, and conformance tooling must run on Python 3.9+ stdlib alone; optional ML libraries (`torch`, `transformers`, `vllm`, `mlx`, `mlx_lm`, `numpy`, `safetensors`) must remain lazily imported.
- **Strict compiler and lint hygiene:** C++17, Objective-C++, Metal 3.2/4.0, and CUDA sources must compile under `-Wall -Wextra -Werror`. Both the CUDA runtime and CUDA trellis encoder must report `0 bytes stack frame` and `0 bytes spill stores/loads` across sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_120a. Python code must pass `ruff check --config pyproject.toml .` (`E4`, `E7`, `E9`, `F`; `line-length = 120` is the formatting target for new/edited code while `E501` is intentionally unenforced for long URLs and test fixtures), and shell scripts must pass `shellcheck`.
- **SPDX headers and privacy hygiene:** Every source file (`.py`, `.h`, `.c`, `.cpp`, `.cu`, `.cuh`, `.metal`, `.mm`, `.sh`) must carry `SPDX-License-Identifier: Apache-2.0` at the top and contain no private machine paths, RFC1918 IP addresses, or `.lan`/`.local` hostnames.

## 4. Hardware verification reports

To report live `utq_cuda_verify`, `utq_metal_verify`, `vllm serve`, `utq mlx generate`, or `utq eval` results on hardware such as NVIDIA A100, NVIDIA H100, or Apple M1–M3, open a GitHub issue with the exact GPU or chip model, OS, driver and CUDA or macOS version, git SHA or wheel version, the command, and its raw output.

## 5. Ground rules

These changes are not merged directly:

- Breaking changes to `utq.v1` bit layout, canonical LUTs, or metadata semantics without a formal version bump under [`spec/VERSIONING.md`](spec/VERSIONING.md).
- New mandatory runtime dependencies in `pyproject.toml` `[project].dependencies` or exemptions to the ≤ 600 LOC / single-owner architecture gates.
- Unverified hardware fit claims or untested target promotions in documentation.
- Pull requests adding or editing committed benchmark receipts directly. Committed receipts and verification matrix entries remain maintainer-curated so every published number stays reproducible.

All contributions are licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). Keep [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) intact.
