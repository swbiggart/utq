#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Strict zero-warning lint, attribution, LUT SHA-256 parity, and backend compile gate for utq.
#
# Usage:
#   bash scripts/lint.sh [--ci]
# With --ci (or CI=true), missing optional tools (ruff, shellcheck) are hard failures.
set -euo pipefail

UTQ_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CI_MODE=0
if [[ "${CI:-}" == "true" || "${CI:-}" == "1" ]]; then
  CI_MODE=1
fi
for arg in "$@"; do
  case "$arg" in
    --ci) CI_MODE=1 ;;
    *) echo "Usage: $0 [--ci]" >&2; exit 2 ;;
  esac
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/utq_lint.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[utq-lint] 1/6 Checking LICENSE, NOTICE, SPDX headers & privacy hygiene..."
python3 - "${UTQ_ROOT}" <<'PY'
import pathlib, re, subprocess, sys

# --- attribution-hygiene-start ---
_AI_COAUTHOR_NAMES = r"(?:claude|anthropic|chatgpt|codex|copilot|cursor|gemini|deepmind|antigravity|aider|windsurf)"
_AI_COAUTHOR_RX = re.compile(
    rf"^\s*co-authored-by\s*:.*\b{_AI_COAUTHOR_NAMES}\b|noreply@(?:anthropic|openai)\.com",
    re.IGNORECASE | re.MULTILINE,
)
_AI_GEN_FOOTER_RX = re.compile(
    rf"^\s*generated[- ]by\s*:|\bgenerated\s+with\s+(?:\[?\s*)?{_AI_COAUTHOR_NAMES}\b|\U0001f916",
    re.IGNORECASE | re.MULTILINE,
)
_AI_MODEL_CREDIT_RX = re.compile(
    r"\b(?:claude|anthropic|chatgpt|codex|copilot|antigravity|windsurf|aider"
    r"|gemini(?:\s+\d|\s+pro|\s+flash)?)\b",
    re.IGNORECASE,
)
_TIERED_REVIEW_RX = re.compile(
    r"\b(?:address|from|per|via|by)\s+[A-Z][A-Za-z0-9_-]+\s+(?:High|Max|Pro|Medium|Low|Fast|Lite|Flash)\s+review\b",
)


def check_attribution_text(text: str, *, is_commit: bool = False) -> list[str]:
    hits: list[str] = []
    for label, rx in (
        ("ai_coauthor_trailer", _AI_COAUTHOR_RX),
        ("ai_generation_footer", _AI_GEN_FOOTER_RX),
    ):
        m = rx.search(text)
        if m:
            hits.append(f"{label}: {m.group(0)!r}")
    if is_commit:
        for label, rx in (
            ("ai_model_or_tool_credit", _AI_MODEL_CREDIT_RX),
            ("tiered_review_credit", _TIERED_REVIEW_RX),
        ):
            m = rx.search(text)
            if m:
                hits.append(f"{label}: {m.group(0)!r}")
    return hits
# --- attribution-hygiene-end ---

root = pathlib.Path(sys.argv[1])
errors = []

for req in (
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "SPEC.md",
    "INTEGRATING.md",
    "spec/utq_v1.md",
    "spec/VERSIONING.md",
    "spec/implementation-notes.md",
    "spec/luts.bin",
    "spec/luts.sha256",
):
    if not (root / req).is_file():
        errors.append(f"Missing required file: {req}")

notice = (root / "NOTICE").read_text(encoding="utf-8")
for snippet in (
    "Copyright 2026 Scott Biggart",
    "Copyright 2026 TensorFold contributors",
    "https://github.com/ashhart/TensorFold",
    "Copyright (c) 2026 David Tai",
    "https://github.com/davidtai/turbonax",
    "Copyright (c) 2026 David Dalcu",
):
    if snippet not in notice:
        errors.append(f"NOTICE missing required attribution snippet: {snippet!r}")

src_exts = {".h", ".hpp", ".c", ".cpp", ".cu", ".cuh", ".metal", ".m", ".mm", ".py", ".sh"}
priv_rx = re.compile(
    r"(?:/Users/|/home/|/srv/)[A-Za-z0-9._-]+/|"
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b|"
    r"\b[A-Za-z0-9][A-Za-z0-9_-]*\.(?:lan|local)\b",
    re.IGNORECASE,
)
skip_parts = {
    "__pycache__",
    "dist",
    "build",
    "_libs",
    ".git",
    ".venv",
    "venv",
    ".ruff_cache",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".nox",
    ".eggs",
    "node_modules",
}

for p in sorted(root.rglob("*")):
    if not p.is_file() or any(
        part in skip_parts or part.endswith(".egg-info")
        for part in p.relative_to(root).parts
    ):
        continue
    rel = p.relative_to(root).as_posix()
    fsize = p.stat().st_size
    if fsize > 2 * 1024 * 1024:
        errors.append(f"{rel}: {fsize:,} B exceeds 2 MiB per-file byte cap")
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    if p.suffix in src_exts:
        head = "\n".join(text.splitlines()[:5])
        if "SPDX-License-Identifier: Apache-2.0" not in head:
            errors.append(f"{rel}: missing SPDX-License-Identifier: Apache-2.0 header")
    if rel not in {"scripts/lint.sh", "tests/test_utq_commit_hygiene.py"}:
        for i, line in enumerate(text.splitlines(), 1):
            for hit in check_attribution_text(line, is_commit=False):
                errors.append(f"{rel}:{i}: forbidden attribution ({hit})")
            if "utq-lint:allow" in line:
                continue
            m = priv_rx.search(line)
            if m:
                errors.append(f"{rel}:{i}: private path/IP/mDNS literal {m.group(0)!r}")

if (root / ".git").exists():
    log_proc = subprocess.run(
        ["git", "-C", str(root), "log", "--format=%H%x1f%B%x1e", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if log_proc.returncode != 0:
        errors.append(f"git log failed (rc={log_proc.returncode}): {log_proc.stderr.strip()}")
    else:
        for rec in log_proc.stdout.split("\x1e"):
            rec = rec.strip()
            if not rec or "\x1f" not in rec:
                continue
            sha, body = rec.split("\x1f", 1)
            for hit in check_attribution_text(body, is_commit=True):
                errors.append(f"commit {sha[:7]}: forbidden attribution ({hit})")

# Standalone byte caps (excluding _libs/, dist/, build/, .git/, caches, *.egg-info/):
# - python/ package source tree <= 4.50 MiB (4,718,592 B)
# - full standalone tree (incl. frozen conformance vectors, native kernels, docs & tests) <= 12.00 MiB (12,582,912 B)
def _tree_bytes(base: pathlib.Path) -> int:
    total = 0
    for f in base.rglob("*"):
        if not f.is_file():
            continue
        rel_parts = f.relative_to(root).parts
        if any(part in skip_parts or part.endswith(".egg-info") for part in rel_parts):
            continue
        total += f.stat().st_size
    return total

py_bytes = _tree_bytes(root / "python")
tree_bytes = _tree_bytes(root)
if py_bytes > 4718592:
    errors.append(f"python/ tree size {py_bytes:,} B ({py_bytes / (1024 * 1024):.3f} MiB) exceeds 4.500 MiB cap")
if tree_bytes > 12582912:
    errors.append(f"standalone tree size {tree_bytes:,} B ({tree_bytes / (1024 * 1024):.3f} MiB) exceeds 12.000 MiB cap")

if errors:
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    sys.exit(1)
print(
    f"  PASS: LICENSE, NOTICE, SPDX headers, privacy & byte caps clean "
    f"(python={py_bytes / (1024 * 1024):.3f}/4.500 MiB, standalone={tree_bytes / (1024 * 1024):.3f}/12.000 MiB)."
)
PY

echo "[utq-lint] 2/6 Compiling & running C++17 reference tests & C11 ABI examples (-Wall -Wextra -Werror)..."
CXX_BIN="${CXX:-c++}"
CC_BIN="${CC:-cc}"
"${CXX_BIN}" -O2 -std=c++17 -Wall -Wextra -Werror \
  -I"${UTQ_ROOT}/include" \
  "${UTQ_ROOT}/tests/test_utq_v1.cpp" \
  -o "${TMP_DIR}/test_utq_v1"
"${TMP_DIR}/test_utq_v1" "${UTQ_ROOT}" > "${TMP_DIR}/cpp_luts.txt"
"${CXX_BIN}" -O2 -std=c++17 -Wall -Wextra -Werror \
  -I"${UTQ_ROOT}/include" \
  "${UTQ_ROOT}/examples/cpp_reference_decode.cpp" \
  -o "${TMP_DIR}/cpp_reference_decode"
"${CC_BIN}" -O2 -std=c11 -Wall -Wextra -Werror \
  -I"${UTQ_ROOT}/kernels/cuda" \
  -fsyntax-only "${UTQ_ROOT}/examples/cuda_runtime.c"
"${CC_BIN}" -O2 -std=c11 -Wall -Wextra -Werror \
  -I"${UTQ_ROOT}/kernels/metal" \
  -fsyntax-only "${UTQ_ROOT}/examples/metal_runtime.c"

echo "[utq-lint] 3/6 Cross-checking C++17 == Python 3.9 bit-exact LUT SHA-256 & conformance kit..."
PYTHONPATH="${UTQ_ROOT}/python" python3 -m utq codebooks --json > "${TMP_DIR}/py_luts.json"
python3 - "${TMP_DIR}/cpp_luts.txt" "${TMP_DIR}/py_luts.json" <<'PY'
import json, pathlib, re, sys

rx = re.compile(r"cb=(\d+)\b.*?sha256=([0-9a-f]{64})")
cpp = {int(m.group(1)): m.group(2) for m in rx.finditer(pathlib.Path(sys.argv[1]).read_text())}
py_obj = json.loads(pathlib.Path(sys.argv[2]).read_text())
py = {int(v["codebook_id"]): v["sha256"] for v in py_obj["codebooks"].values()}
assert len(cpp) == 3 and cpp == py, f"LUT SHA-256 mismatch!\nCPP={cpp}\nPY ={py}"
for cid, h in sorted(cpp.items()):
    print(f"  PASS: codebook_id={cid} sha256={h}")
PY
python3 "${UTQ_ROOT}/conformance/run.py"

echo "[utq-lint] 4/6 Checking Python syntax + optional ruff / shellcheck..."
PY_FILES=()
while IFS= read -r f; do
  PY_FILES+=("$f")
done < <(find "${UTQ_ROOT}" \
  \( -name '.git' -o -name '.venv' -o -name 'venv' -o -name 'build' -o -name 'dist' \
     -o -name '__pycache__' -o -name '.ruff_cache' -o -name '.mypy_cache' -o -name '.pytest_cache' \
     -o -name '.tox' -o -name '.nox' -o -name '.eggs' -o -name 'node_modules' \) -prune \
  -o -name '*.py' -print | sort)
if [[ ${#PY_FILES[@]} -gt 0 ]]; then
  python3 -m py_compile "${PY_FILES[@]}"
  PYTHONPATH="${UTQ_ROOT}/python" python3 -m unittest discover -s "${UTQ_ROOT}/tests" -p 'test_*.py'
  if command -v ruff >/dev/null 2>&1; then
    ruff check --config "${UTQ_ROOT}/pyproject.toml" "${PY_FILES[@]}"
  elif [[ "${CI_MODE}" -eq 1 ]]; then
    echo "ERROR: ruff not found in --ci mode" >&2; exit 1
  else
    echo "  WARN: ruff not installed locally (skipped; enforced in CI)."
  fi
fi

SH_FILES=()
while IFS= read -r f; do
  SH_FILES+=("$f")
done < <(find "${UTQ_ROOT}" \
  \( -name '.git' -o -name '.venv' -o -name 'venv' -o -name 'build' -o -name 'dist' \
     -o -name '__pycache__' -o -name '.ruff_cache' -o -name '.mypy_cache' -o -name '.pytest_cache' \
     -o -name '.tox' -o -name '.nox' -o -name '.eggs' -o -name 'node_modules' \) -prune \
  -o -name '*.sh' -print | sort)
if [[ ${#SH_FILES[@]} -gt 0 ]]; then
  bash -n "${SH_FILES[@]}"
  if command -v shellcheck >/dev/null 2>&1; then
    shellcheck "${SH_FILES[@]}"
  elif [[ "${CI_MODE}" -eq 1 ]]; then
    echo "ERROR: shellcheck not found in --ci mode" >&2; exit 1
  else
    echo "  WARN: shellcheck not installed locally (skipped; enforced in CI)."
  fi
fi

echo "[utq-lint] 5/6 Checking Apple Silicon Metal 3.2 & Metal 4.0 (-Wall -Wextra -Werror)..."
if [[ "$(uname -s)" == "Darwin" ]]; then
  if xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror \
      -c "${UTQ_ROOT}/kernels/metal/utq_kernels.metal" \
      -o "${TMP_DIR}/utq_kernels_m32.air"
    xcrun -sdk macosx metallib "${TMP_DIR}/utq_kernels_m32.air" \
      -o "${TMP_DIR}/utq_metal32.metallib"
    xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 -O3 -Wall -Wextra -Werror \
      -c "${UTQ_ROOT}/kernels/metal/utq_kernels.metal" \
      -o "${TMP_DIR}/utq_kernels_m40.air"
    xcrun -sdk macosx metallib "${TMP_DIR}/utq_kernels_m40.air" \
      -o "${TMP_DIR}/utq_metal4.metallib"
    if [[ -f "${UTQ_ROOT}/quantizer/utq_trellis_enc.metal" ]]; then
      xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=15.0 -O3 -fno-fast-math -Wall -Wextra -Werror \
        -c "${UTQ_ROOT}/quantizer/utq_trellis_enc.metal" \
        -o "${TMP_DIR}/utq_trellis_enc_m32.air"
      xcrun -sdk macosx metallib "${TMP_DIR}/utq_trellis_enc_m32.air" \
        -o "${TMP_DIR}/utq_trellis_enc_m32.metallib"
      xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 -O3 -fno-fast-math -Wall -Wextra -Werror \
        -c "${UTQ_ROOT}/quantizer/utq_trellis_enc.metal" \
        -o "${TMP_DIR}/utq_trellis_enc_m40.air"
      xcrun -sdk macosx metallib "${TMP_DIR}/utq_trellis_enc_m40.air" \
        -o "${TMP_DIR}/utq_trellis_enc_m40.metallib"
    fi
    python3 - "${TMP_DIR}/utq_metal32.metallib" "${TMP_DIR}/utq_metal4.metallib" \
      "${TMP_DIR}/utq_trellis_enc_m32.metallib" "${TMP_DIR}/utq_trellis_enc_m40.metallib" <<'PY'
import pathlib, struct, sys

def parse_mtlb_osver(path: pathlib.Path) -> tuple[int, int]:
    data = path.read_bytes()
    if len(data) < 24 or data[:4] != b"MTLB":
        raise SystemExit(f"ERROR: {path} is not a valid MTLB metallib")
    _, _, _, _, _, _, os_maj, os_min, _ = struct.unpack_from("<4sHHHBBHHQ", data, 0)
    return (os_maj, os_min)

v32 = parse_mtlb_osver(pathlib.Path(sys.argv[1]))
v40 = parse_mtlb_osver(pathlib.Path(sys.argv[2]))
if v32 > (15, 0):
    raise SystemExit(f"ERROR: utq_metal32.metallib osver={v32[0]}.{v32[1]} exceeds 15.0")
if v40 > (26, 0):
    raise SystemExit(f"ERROR: utq_metal4.metallib osver={v40[0]}.{v40[1]} exceeds 26.0")
enc32_p = pathlib.Path(sys.argv[3])
enc40_p = pathlib.Path(sys.argv[4])
extra = ""
if enc32_p.is_file():
    e32 = parse_mtlb_osver(enc32_p)
    e40 = parse_mtlb_osver(enc40_p)
    if e32 > (15, 0):
        raise SystemExit(f"ERROR: utq_trellis_enc_m32.metallib osver={e32[0]}.{e32[1]} exceeds 15.0")
    if e40 > (26, 0):
        raise SystemExit(f"ERROR: utq_trellis_enc_m40.metallib osver={e40[0]}.{e40[1]} exceeds 26.0")
    extra = f", enc_m32={e32[0]}.{e32[1]}, enc_m40={e40[0]}.{e40[1]}"
print(f"  PASS: MTLB osver verified (metal3.2={v32[0]}.{v32[1]}, metal4.0={v40[0]}.{v40[1]}{extra}).")
PY
  elif [[ "${CI_MODE}" -eq 1 ]]; then
    echo "ERROR: xcrun metal toolchain unavailable on Darwin in --ci mode" >&2
    exit 1
  else
    echo "  WARN: xcrun metal CLI toolchain unavailable locally (skipping offline metallib check; ObjC++ still checked)."
  fi
  clang++ -ObjC++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -mmacosx-version-min=15.0 \
    -fsyntax-only "${UTQ_ROOT}/kernels/metal/utq_metal_runtime.mm"
  clang++ -ObjC++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -mmacosx-version-min=15.0 \
    -fsyntax-only "${UTQ_ROOT}/kernels/metal/utq_metal_verify.mm"
  if [[ -f "${UTQ_ROOT}/quantizer/utq_metal_enc.mm" ]]; then
    clang++ -ObjC++ -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc \
      -mmacosx-version-min=15.0 \
      -I"${UTQ_ROOT}/include" \
      -fsyntax-only "${UTQ_ROOT}/quantizer/utq_metal_enc.mm"
  fi
  echo "  PASS: Metal 3.2 & Metal 4.0 shaders + ObjC++ runtime/encoder compiled cleanly with 0 warnings."
else
  echo "  SKIP: macOS Metal 3.2/4.0 check (non-Darwin host)."
fi

echo "[utq-lint] 6/6 Checking NVIDIA CUDA sm_80/sm_86/sm_89/sm_90/sm_100/sm_120a (-Werror + 0-spill ptxas check)..."
if command -v nvcc >/dev/null 2>&1; then
  nvcc -O3 -std=c++17 \
    -gencode=arch=compute_80,code=sm_80 \
    -gencode=arch=compute_86,code=sm_86 \
    -gencode=arch=compute_89,code=sm_89 \
    -gencode=arch=compute_90,code=sm_90 \
    -gencode=arch=compute_100,code=sm_100 \
    -gencode=arch=compute_120a,code=sm_120a \
    -Xcompiler -Wall,-Wextra,-Werror -Xptxas -v \
    "${UTQ_ROOT}/kernels/cuda/utq_cuda_verify.cu" \
    "${UTQ_ROOT}/kernels/cuda/utq_cuda_runtime.cu" \
    -o "${TMP_DIR}/utq_cuda_verify" 2>"${TMP_DIR}/nvcc.log"
  if grep -E "([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill (stores|loads))" "${TMP_DIR}/nvcc.log"; then
    echo "ERROR: Non-zero CUDA stack frame or register spill detected!" >&2
    cat "${TMP_DIR}/nvcc.log" >&2
    exit 1
  fi
  if [[ -f "${UTQ_ROOT}/quantizer/utq_trellis_enc.cu" ]]; then
    nvcc -O3 -std=c++17 \
      -gencode=arch=compute_80,code=sm_80 \
      -gencode=arch=compute_86,code=sm_86 \
      -gencode=arch=compute_89,code=sm_89 \
      -gencode=arch=compute_90,code=sm_90 \
      -gencode=arch=compute_100,code=sm_100 \
      -gencode=arch=compute_120a,code=sm_120a \
      -I"${UTQ_ROOT}/include" \
      -Xcompiler -Wall,-Wextra,-Werror,-fPIC -Xptxas -v --shared \
      "${UTQ_ROOT}/quantizer/utq_trellis_enc.cu" \
      -o "${TMP_DIR}/libutq_enc.so" 2>"${TMP_DIR}/nvcc_enc.log"
    if grep -E "([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill (stores|loads))" "${TMP_DIR}/nvcc_enc.log"; then
      echo "ERROR: Non-zero CUDA trellis encoder stack frame or register spill detected!" >&2
      cat "${TMP_DIR}/nvcc_enc.log" >&2
      exit 1
    fi
  fi
  echo "  PASS: CUDA sm_80/sm_86/sm_89/sm_90/sm_100/sm_120a kernels & trellis encoder compiled with 0 warnings and 0 kernel/encoder spills."
else
  echo "  SKIP: CUDA nvcc not found on host."
fi

echo "[utq-lint] ALL CHECKS PASSED."
