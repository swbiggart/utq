#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build prebuilt platform wheels and pure-Python sdist for UTQ (`utq.v1`).
#
# Targets:
#   --linux-cuda          Build the x86_64 CUDA wheel inside CPU-only Docker.
#   --linux-cuda-aarch64  Build the aarch64 CUDA wheel for sm_90 and sm_121 inside CPU-only Docker.
#   --sdist        Build pure-Python `utq-<ver>.tar.gz` (zero bundled native libs).
#   --macos-arm64  Build `macosx_15_0_arm64` wheel natively on Apple Silicon macOS
#                  bundling utq_metal32.metallib, utq_metal4.metallib,
#                  libutq_metal_runtime.dylib, utq_trellis_enc_m32.metallib,
#                  and libutq_metal_enc.dylib.
#
# Release builds: run each Linux target with --compile-cuda-only --out-dir dist/native,
# then use --cuda-libs-dir dist/native on every target, including macOS and sdist.
# Usage:
#   bash scripts/build_wheels.sh --linux-cuda [--sdist] [--out-dir dist]
#   bash scripts/build_wheels.sh --macos-arm64 [--metal-libs-dir DIR] [--compile-metal]
#   bash scripts/build_wheels.sh --sdist [--out-dir dist]
set -euo pipefail

UTQ_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${UTQ_ROOT}/dist"
DOCKER_IMAGE="${UTQ_CUDA_DOCKER_IMAGE:-nvidia/cuda:12.9.1-devel-rockylinux8}"
CPUS="${UTQ_BUILD_CPUS:-8}"
PYTHON_BIN="${UTQ_PYTHON:-python3}"
METAL_LIBS_DIR=""
COMPILE_METAL=0
CUDA_TARGET=""
COMPILE_CUDA_ONLY=0
CUDA_LIBS_DIR=""
ENCODER_SM80_PTX=0
BUILD_SDIST=0
BUILD_MACOS_ARM64=0
IN_CONTAINER=0

usage() {
  cat <<'EOF'
Usage: build_wheels.sh [OPTIONS]

Targets (at least one required):
  --linux-cuda            Build manylinux_2_28_x86_64 CUDA 12.9 static wheel via CPU-only Docker
  --linux-cuda-aarch64    Build manylinux_2_28_aarch64 CUDA wheel for sm_90 and sm_121 via CPU-only Docker
  --sdist                 Build pure-Python source distribution (.tar.gz)
  --macos-arm64           Assemble macosx_15_0_arm64 wheel natively on macOS arm64

Options:
  --out-dir DIR           Output directory (default: <utq_root>/dist)
  --compile-cuda-only     Export checked libraries to OUT_DIR/cuda-ARCH without assembling a wheel
  --cuda-libs-dir DIR     Assemble from DIR/{cuda-x86_64,cuda-aarch64} on native hosts without Docker
  --encoder-sm80-ptx      Limit the encoder to an sm_80 cubin + compute_80 PTX for the 95 MB size gate
  --image IMAGE           Docker image for Linux wheels (default: nvidia/cuda:12.9.1-devel-rockylinux8)
  --cpus N                CPU count for Docker & nvcc --threads (default: 8)
  --python BIN            Python executable for local builds (default: python3)
  --metal-libs-dir DIR    Directory containing prebuilt Metal artifacts for --macos-arm64
  --compile-metal         Compile Metal runtime + encoder metallibs and dylibs natively on macOS
  --in-container          Internal entrypoint when running inside the glibc 2.28 CUDA container
  -h, --help              Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --linux-cuda|--linux-cuda-aarch64)
      if [[ -n "${CUDA_TARGET}" && "${CUDA_TARGET}" != "$1" ]]; then
        echo "ERROR: Select one Linux architecture per build." >&2
        exit 2
      fi
      CUDA_TARGET="$1"; shift ;;
    --compile-cuda-only) COMPILE_CUDA_ONLY=1; shift ;;
    --cuda-libs-dir) CUDA_LIBS_DIR="${2:?missing CUDA library directory}"; shift 2 ;;
    --encoder-sm80-ptx) ENCODER_SM80_PTX=1; shift ;;
    --sdist) BUILD_SDIST=1; shift ;;
    --macos-arm64) BUILD_MACOS_ARM64=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --image) DOCKER_IMAGE="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --metal-libs-dir) METAL_LIBS_DIR="$2"; shift 2 ;;
    --compile-metal) COMPILE_METAL=1; shift ;;
    --in-container) IN_CONTAINER=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if (( COMPILE_CUDA_ONLY )); then
  if [[ -z "${CUDA_TARGET}" || -n "${CUDA_LIBS_DIR}" ]] || (( BUILD_SDIST || BUILD_MACOS_ARM64 )); then
    echo "ERROR: --compile-cuda-only requires a single Linux target and no staged libraries." >&2
    exit 2
  fi
fi
if [[ -n "${CUDA_LIBS_DIR}" && "${ENCODER_SM80_PTX}" -eq 1 ]]; then
  echo "ERROR: --encoder-sm80-ptx applies only when compiling CUDA libraries." >&2
  exit 2
fi

if [[ -z "${CUDA_TARGET}" && "${ENCODER_SM80_PTX}" -eq 1 ]]; then
  echo "ERROR: --encoder-sm80-ptx requires a Linux CUDA target." >&2
  exit 2
fi

if [[ -z "${CUDA_TARGET}" && "${BUILD_SDIST}" -eq 0 && "${BUILD_MACOS_ARM64}" -eq 0 ]]; then
  echo "ERROR: Specify at least one target (--linux-cuda, --linux-cuda-aarch64, --sdist, --macos-arm64)." >&2
  usage >&2
  exit 2
fi

if [[ "${CUDA_TARGET}" == "--linux-cuda-aarch64" ]]; then
  CUDA_MACHINE=aarch64
  DOCKER_PLATFORM=linux/arm64
  CUDA_GENCODE=(
    "-gencode=arch=compute_80,code=compute_80"
    "-gencode=arch=compute_90,code=sm_90"
    "-gencode=arch=compute_121,code=sm_121"
  )
else
  CUDA_MACHINE=x86_64
  DOCKER_PLATFORM=linux/amd64
  CUDA_GENCODE=(
    "-gencode=arch=compute_80,code=sm_80"
    "-gencode=arch=compute_80,code=compute_80"
    "-gencode=arch=compute_86,code=sm_86"
    "-gencode=arch=compute_89,code=sm_89"
    "-gencode=arch=compute_90,code=sm_90"
    "-gencode=arch=compute_100,code=sm_100"
    "-gencode=arch=compute_120,code=sm_120"
    "-gencode=arch=compute_120,code=compute_120"
    "-gencode=arch=compute_121,code=sm_121"
  )
fi
CUDA_TAG="manylinux_2_28_${CUDA_MACHINE}"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

_CLEANUP_DIRS=()
_cleanup_tmpdirs() {
  local d
  for d in "${_CLEANUP_DIRS[@]+"${_CLEANUP_DIRS[@]}"}"; do
    if [[ -n "${d}" && -d "${d}" ]]; then
      rm -rf "${d}"
    fi
  done
}
trap _cleanup_tmpdirs EXIT

check_cuda_wheel_size() {
  local bytes
  bytes="$(wc -c < "$1")"
  if (( bytes >= 95000000 )); then
    echo "ERROR: CUDA wheel must be < 95 MB (got ${bytes} bytes)." >&2
    if [[ "${ENCODER_SM80_PTX}" -eq 0 ]]; then
      echo "Retry with --encoder-sm80-ptx to ship an sm_80 cubin + compute_80 PTX encoder." >&2
    fi
    return 1
  fi
}

build_cuda_library() {
  local stage="$1" log_out="$2" name="$3"
  shift 3
  local so_path="${stage}/python/utq/_libs/${name}" log="${log_out}.${name}"
  local gencode=("${CUDA_GENCODE[@]}") sources=()
  local host_flags="-fPIC,-Wall,-Wextra,-Werror,-static-libstdc++,-static-libgcc"
  case "${name}" in
    libutq_cuda_runtime.so)
      sources=("${stage}/kernels/cuda/utq_cuda_runtime.cu")
      if [[ "${CUDA_MACHINE}" == aarch64 ]]; then
        # GH200 and newer PTX targets need the FP8 prefill path compiled in.
        gencode+=("-gencode=arch=compute_89,code=compute_89" "-gencode=arch=compute_90,code=compute_90")
      fi
      host_flags+=",-fvisibility=hidden" ;;
    libutq_selector2.so)
      sources=("${stage}/kernels/vllm/selector2.cu" "${stage}/kernels/vllm/aux_quant_ops.cu")
      host_flags+=",-fvisibility=hidden" ;;
    libutq_trellis_enc.so)
      # Encoder extern "C" functions rely on the default symbol visibility.
      sources=("${stage}/quantizer/utq_trellis_enc.cu")
      if [[ "${ENCODER_SM80_PTX}" -eq 1 ]]; then
        gencode=("-gencode=arch=compute_80,code=sm_80" "-gencode=arch=compute_80,code=compute_80")
      fi ;;
    *) return 2 ;;
  esac
  local nvcc_threads="${CPUS}"
  if (( ${#sources[@]} > 1 )); then
    # Avoid an nvcc 12.9 multi-TU device-link temp-file race with --threads > 1.
    nvcc_threads=1
  fi
  echo "[utq-build] Compiling ${name} ${gencode[*]}"
  nvcc -O3 -std=c++17 --threads "${nvcc_threads}" "${gencode[@]}" -Xfatbin=-compress-all \
    -cudart static -I"${stage}/include" -I"${stage}/kernels/cuda" -Xcompiler "${host_flags}" \
    -Xptxas -v -Xlinker --as-needed -Xlinker --exclude-libs,ALL --shared \
    "${sources[@]}" -o "${so_path}" >"${log}" 2>&1 || { tail -100 "${log}" >&2; return 1; }
  strip --strip-unneeded "${so_path}"
  echo "=== ${name} ===" >> "${log_out}"
  cat "${log}" >> "${log_out}"
  "${PYTHON_BIN}" - "${log}" "${gencode[@]}" <<'PY'
import collections, re, sys

text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
warns = [ln for ln in text.splitlines() if "warning" in ln.lower()]
if warns:
    print("ERROR: Compiler/ptxas warnings detected:", file=sys.stderr)
    for w in warns[:20]:
        print("  ", w, file=sys.stderr)
    sys.exit(1)

stats = collections.defaultdict(
    lambda: {"kernels": 0, "reports": 0, "max_regs": 0, "max_stack": 0, "max_spill_st": 0, "max_spill_ld": 0}
)
cur_arch = None
cur_kernel = None
spillers = []
for ln in text.splitlines():
    m = re.search(r"Compiling entry function '([^']+)' for '(sm_\d+[a-z]?)'", ln)
    if m:
        cur_kernel = m.group(1)
        cur_arch = m.group(2)
        stats[cur_arch]["kernels"] += 1
        continue
    if cur_arch:
        m2 = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", ln)
        if m2:
            stats[cur_arch]["reports"] += 1
            st, sp_st, sp_ld = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
            stats[cur_arch]["max_stack"] = max(stats[cur_arch]["max_stack"], st)
            stats[cur_arch]["max_spill_st"] = max(stats[cur_arch]["max_spill_st"], sp_st)
            stats[cur_arch]["max_spill_ld"] = max(stats[cur_arch]["max_spill_ld"], sp_ld)
            if st > 0 or sp_st > 0 or sp_ld > 0:
                spillers.append((cur_arch, st, sp_st, sp_ld, cur_kernel or "<unknown>"))
        m3 = re.search(r"Used (\d+) registers", ln)
        if m3:
            stats[cur_arch]["max_regs"] = max(stats[cur_arch]["max_regs"], int(m3.group(1)))

failed = False
expected = [flag.split("code=")[-1] for flag in sys.argv[2:] if ",code=sm_" in flag]
if not expected:
    sys.exit("ERROR: No cubins requested")
for arch in expected:
    s = stats[arch]
    print(
        f"  {arch:6s}: kernels={s['kernels']:3d}  max_regs={s['max_regs']:3d}  "
        f"stack={s['max_stack']}B  spill_stores={s['max_spill_st']}B  spill_loads={s['max_spill_ld']}B"
    )
    if not s["kernels"] or not s["reports"] or s["max_stack"] > 0 or s["max_spill_st"] > 0 or s["max_spill_ld"] > 0:
        failed = True
if failed:
    for a, st, ss, sl, k in spillers[:10]:
        print(f"  SPILL {a}: stack={st}B spill_st={ss}B spill_ld={sl}B  {k}", file=sys.stderr)
    sys.exit("ERROR: Missing arch or non-zero stack/register spill detected!")
print("  PASS: 0 warnings, 0 bytes stack frame, 0 bytes spill stores/loads across all requested architectures.")
PY

  "${PYTHON_BIN}" - "${so_path}" "$@" <<'PY'
import re, subprocess, sys

so_path = sys.argv[1]
dyn = subprocess.check_output(["readelf", "-d", so_path], text=True)
needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dyn)
forbidden = [lib for lib in needed if re.match(r"^(libcudart|libstdc\+\+|libgcc_s)\.so", lib)]
if forbidden:
    sys.exit(f"ERROR: Forbidden dynamic DT_NEEDED entries in {so_path}: {forbidden}")

sym_v = subprocess.check_output(["readelf", "-V", so_path], text=True)
sym_t = subprocess.check_output(["objdump", "-T", so_path], text=True)
glibc_tags = sorted(
    set(re.findall(r"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?", sym_v + "\n" + sym_t)),
    key=lambda t: (int(t[0]), int(t[1]), int(t[2] or 0)),
)
if not glibc_tags:
    sys.exit(f"ERROR: No GLIBC version tags found in {so_path}")
max_tag = glibc_tags[-1]
max_tuple = (int(max_tag[0]), int(max_tag[1]), int(max_tag[2] or 0))
max_str = f"GLIBC_{max_tag[0]}.{max_tag[1]}" + (f".{max_tag[2]}" if max_tag[2] else "")
print(f"  DT_NEEDED: {needed}")
print(f"  Max GLIBC symbol version: {max_str}")
if max_tuple > (2, 28, 0):
    sys.exit(f"ERROR: Symbol version {max_str} exceeds GLIBC_2.28!")

nm_out = subprocess.check_output(["nm", "-D", "--defined-only", so_path], text=True)
required_syms = sys.argv[2:]
missing_syms = [s for s in required_syms if not re.search(rf"\bT\s+{re.escape(s)}\b", nm_out)]
if missing_syms:
    sys.exit(f"ERROR: Missing exported C ABI symbols: {missing_syms}")
print(f"  PASS: Static cudart/libstdc++/libgcc clean, max {max_str} <= GLIBC_2.28, all C ABI symbols exported.")
PY
}

# Hash the exact stripped encoders in fixed order on every packaging host.
# Only the staged registry changes. Metal retains its separate equivalence group.
register_cuda_tags() {
  local stage="$1" src_ctag="$2"
  shift 2
  UTQ_SCALE_REFIT=1 UTQ_CUDA_ENCODER_LIB="" UTQ_SRC_DIR="" PYTHONPATH="${stage}/python" \
    "${PYTHON_BIN}" - "${stage}" "${src_ctag}" "${CUDA_MACHINE}" "$@" <<'PY'
import json, pathlib, sys
from utq._core.enc_common import cuda_encoder_source_tag
from utq.encode.cuda import get_encoder_source_tag, _CUDA_PROVENANCE_ANCHORS

stage = pathlib.Path(sys.argv[1])
pkg = stage / "python" / "utq"
src = sys.argv[2] or get_encoder_source_tag()
registry = pkg / "pack" / "equivalent_encoder_tags.json"
data = json.loads(registry.read_text(encoding="utf-8"))
group = next((g for g in data["groups"][1:] if src in g), None)
if group is None or any(tag.startswith("metal_") for tag in group):
    sys.exit(f"ERROR: Missing dedicated CUDA provenance group for {src}")
machines = {"x86_64": 62, "aarch64": 183}
libs = sys.argv[4:]
arches = [sys.argv[3]] if len(libs) == 1 else list(machines)
if len(libs) != len(arches):
    sys.exit("ERROR: Expected one local encoder or both release encoders")
seen = set()
changed = False
for arch, name in zip(arches, libs):
    lib = pathlib.Path(name)
    if not lib.is_file() or not lib.stat().st_size:
        sys.exit(f"ERROR: Missing or empty CUDA encoder: {lib}")
    with lib.open("rb") as stream:
        header = stream.read(20)
    if len(header) != 20 or header[:4] != b"\x7fELF" or int.from_bytes(header[18:20], "little") != machines[arch]:
        sys.exit(f"ERROR: Expected an {arch} ELF CUDA encoder: {lib}")
    binary = cuda_encoder_source_tag(pkg, stage, wheel_lib=lib, extra_entries=_CUDA_PROVENANCE_ANCHORS)
    if binary in seen or any(binary in g for g in data["groups"] if g is not group):
        sys.exit(f"ERROR: Unexpected bundled CUDA encoder tag {binary}")
    seen.add(binary)
    if binary in group:
        if data["ranks"].get(binary) != data["ranks"][src]:
            sys.exit(f"ERROR: CUDA encoder tag {binary} has a different rank from {src}")
        continue
    group.append(binary)
    data["ranks"][binary] = data["ranks"][src]
    changed = True
    print(f"[utq-build] Registered {lib.parent.name} CUDA encoder tag {binary} with source {src}")
if changed:
    registry.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
}

# Copy a pristine staging tree of utq/ without build caches or pre-existing _libs/.
stage_clean_utq() {
  local dst="$1"
  mkdir -p "${dst}"
  "${PYTHON_BIN}" - "${UTQ_ROOT}" "${dst}" <<'PY'
import pathlib, shutil, sys

src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
skip_dirs = {"dist", "build", "__pycache__", ".pytest_cache", ".git", "_libs"}

for item in src.iterdir():
    if item.name in skip_dirs or item.name.endswith(".egg-info"):
        continue
    target = dst / item.name
    if item.is_dir():
        shutil.copytree(
            item,
            target,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.pyo", "*.egg-info", ".pytest_cache", "_libs", ".DS_Store"
            ),
        )
    elif item.is_file() and item.name != ".DS_Store":
        shutil.copy2(item, target)
PY
  if [[ -n "${CUDA_LIBS_DIR}" ]]; then
    register_cuda_tags "${dst}" "" \
      "${CUDA_LIBS_DIR}/cuda-x86_64/libutq_trellis_enc.so" \
      "${CUDA_LIBS_DIR}/cuda-aarch64/libutq_trellis_enc.so"
  fi
}

# Retag a wheel cleanly (`Root-Is-Purelib: false`, platform Tag, recomputed RECORD SHA-256).
retag_platform_wheel() {
  local pybin="$1"
  local src_whl="$2"
  local plat_tag="$3"
  local out_dir="$4"
  "${pybin}" - "${src_whl}" "${plat_tag}" "${out_dir}" <<'PY'
import base64
import csv
import hashlib
import io
import os
import pathlib
import zipfile
import sys

src = pathlib.Path(sys.argv[1])
plat_tag = sys.argv[2]
out_dir = pathlib.Path(sys.argv[3])

parts = src.name[:-4].split("-")
if len(parts) < 5:
    raise SystemExit(f"Unexpected wheel filename: {src.name}")
dist, ver = parts[0], parts[1]
new_tag = f"py3-none-{plat_tag}"
dst = out_dir / f"{dist}-{ver}-{new_tag}.whl"
tmp = dst.with_suffix(".whl.tmp")

entries: list[tuple[zipfile.ZipInfo, bytes]] = []
record_path = ""

with zipfile.ZipFile(src, "r") as zin:
    for info in zin.infolist():
        data = zin.read(info.filename)
        if info.filename.endswith(".dist-info/RECORD"):
            record_path = info.filename
            continue
        if info.filename.endswith(".dist-info/WHEEL"):
            out_lines = []
            for ln in data.decode("utf-8").splitlines():
                if not ln.strip():
                    continue
                if ln.startswith("Root-Is-Purelib:"):
                    out_lines.append("Root-Is-Purelib: false")
                elif ln.startswith("Tag:"):
                    continue
                else:
                    out_lines.append(ln)
            out_lines.append(f"Tag: {new_tag}")
            data = ("\n".join(out_lines) + "\n").encode("utf-8")
        entries.append((info, data))

if not record_path:
    raise SystemExit(f"Wheel missing .dist-info/RECORD: {src}")

buf = io.StringIO()
writer = csv.writer(buf, lineterminator="\n")
fixed_dt = (2026, 12, 21, 0, 0, 0)
with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for info, data in sorted(entries, key=lambda pair: pair[0].filename):
        zi = zipfile.ZipInfo(info.filename, date_time=fixed_dt)
        zi.compress_type = zipfile.ZIP_DEFLATED
        orig_mode = (info.external_attr >> 16) & 0o777
        is_exec = bool(orig_mode & 0o111) or info.filename.endswith((".so", ".dylib", ".sh"))
        norm_mode = 0o755 if is_exec else 0o644
        zi.external_attr = (0o100000 | norm_mode) << 16
        zout.writestr(zi, data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        writer.writerow([info.filename, f"sha256={digest}", str(len(data))])
    writer.writerow([record_path, "", ""])
    rec_zi = zipfile.ZipInfo(record_path, date_time=fixed_dt)
    rec_zi.compress_type = zipfile.ZIP_DEFLATED
    rec_zi.external_attr = (0o100000 | 0o644) << 16
    zout.writestr(rec_zi, buf.getvalue().encode("utf-8"))

os.replace(tmp, dst)
print(str(dst))
PY
}

normalize_sdist_tarball() {
  local pybin="$1"
  local sdist_path="$2"
  "${pybin}" - "${sdist_path}" <<'PY'
import copy, gzip, os, pathlib, sys, tarfile

sdist = pathlib.Path(sys.argv[1])
tmp = sdist.with_suffix(".gz.tmp")
fixed_mtime = int(os.environ.get("SOURCE_DATE_EPOCH", "1797811200"))
try:
    with tarfile.open(sdist, "r:gz") as tin:
        members = sorted(tin.getmembers(), key=lambda m: m.name)
        with open(tmp, "wb") as raw_out:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tout:
                    for m in members:
                        info = copy.copy(m)
                        info.uid = 0
                        info.gid = 0
                        info.uname = "root"
                        info.gname = "root"
                        info.mtime = fixed_mtime
                        if info.isdir():
                            info.mode = 0o755
                        elif info.isfile():
                            info.mode = 0o755 if (info.mode & 0o111) else 0o644
                        if info.pax_headers:
                            info.pax_headers = {
                                k: v
                                for k, v in info.pax_headers.items()
                                if k not in ("uid", "gid", "uname", "gname", "mtime", "atime", "ctime")
                                and not k.startswith("SCHILY.")
                                and not k.startswith("LIBARCHIVE.")
                            }
                        if m.isfile():
                            fobj = tin.extractfile(m)
                            tout.addfile(info, fobj)
                        else:
                            tout.addfile(info)
    os.replace(tmp, sdist)
except Exception:
    tmp.unlink(missing_ok=True)
    raise
PY
}

verify_sdist_tarball() {
  local pybin="$1"
  local sdist_path="$2"
  "${pybin}" - "${sdist_path}" <<'PY'
import sys, tarfile

sdist = sys.argv[1]
with tarfile.open(sdist, "r:gz") as tf:
    members = tf.getmembers()
names = [m.name for m in members]

bad_bins = [n for n in names if n.endswith((".so", ".dylib", ".metallib"))]
if bad_bins:
    raise SystemExit(f"ERROR: sdist contains platform binaries: {bad_bins}")

bad_owners = [
    (m.name, m.uid, m.gid, m.uname, m.gname)
    for m in members
    if m.uid != 0 or m.gid != 0 or m.uname != "root" or m.gname != "root"
]
if bad_owners:
    raise SystemExit(f"ERROR: sdist has non-root tar ownership entries: {bad_owners[:5]}")

mtimes = {m.mtime for m in members}
if len(mtimes) != 1:
    raise SystemExit(f"ERROR: sdist has non-uniform member mtimes: {sorted(mtimes)[:5]}")

required = (
    "/AGENTS.md",
    "/SPEC.md",
    "/INTEGRATING.md",
    "/LICENSE",
    "/NOTICE",
    "/THIRD_PARTY_NOTICES.md",
    "/include/utq_v1.h",
    "/quantizer/utq_trellis_enc.cu",
    "/quantizer/utq_trellis_enc.metal",
    "/quantizer/utq_metal_enc.mm",
    "/kernels/cuda/utq_cuda_runtime.cu",
    "/kernels/vllm/selector2.cu",
    "/kernels/vllm/aux_quant_ops.cu",
    "/kernels/metal/utq_kernels.metal",
    "/kernels/metal/utq_metal_runtime.h",
    "/kernels/metal/utq_metal_runtime.mm",
    "/conformance/run.py",
    "/conformance/vectors/v1/manifest.json",
    "/reference/utq_decode_ref.py",
    "/spec/luts.bin",
    "/spec/utq.release.v1.schema.json",
    "/tools/build_public_panel_v1.py",
    "/tools/repack_wire_names.py",
    "/tools/build_reuse_hashes.py",
    "/kernels/mlx/header_core.metal",
    "/kernels/mlx/dual_rate.metal",
    "/kernels/mlx/dual_prefill.metal",
    "/kernels/mlx/exact_verify_lm.metal",
    "/kernels/mlx/exact_verify_can.metal",
    "/kernels/mlx/nax_w8a16.metal",
    "/kernels/mlx/nax_int8.metal",
    "/kernels/mlx/multi_rate.metal",
    "/kernels/mlx/multi_rate_decode.metal",
    "/python/utq/release.py",
    "/python/utq/_native.py",
    "/python/utq/_native_mlx.py",
    "/python/utq/_core/__init__.py",
    "/python/utq/pack/__init__.py",
    "/python/utq/pack/equivalent_encoder_tags.json",
    "/python/utq/pack/ple_fp8.py",
    "/python/utq/allocate/__init__.py",
    "/python/utq/calibrate/__init__.py",
    "/python/utq/card/__init__.py",
    "/python/utq/cli/__init__.py",
    "/python/utq/cli/agent_guide.md",
    "/python/utq/embed_head/__init__.py",
    "/python/utq/encode/__init__.py",
    "/python/utq/eval/__init__.py",
    "/python/utq/hf/__init__.py",
    "/python/utq/index/__init__.py",
    "/python/utq/index/exact_planner.py",
    "/python/utq/index/_exact_dp.py",
    "/python/utq/mlx/__init__.py",
    "/python/utq/mlx/exact_verify.py",
    "/python/utq/mlx/per_expert.py",
    "/python/utq/mlx/ple_fp8.py",
    "/python/utq/pipeline/__init__.py",
    "/python/utq/pv_tuning/__init__.py",
    "/python/utq/sequential/__init__.py",
    "/python/utq/vllm/__init__.py",
    "/python/utq/vllm/replay.py",
    "/python/utq/vllm/fixed_batch.py",
    "/scripts/lint.sh",
    "/scripts/build_wheels.sh",
)
missing = [req for req in required if not any(n.endswith(req) for n in names)]
if missing:
    raise SystemExit(f"ERROR: sdist missing required files: {missing}")
print(f"[utq-build] PASS sdist verified ({len(names)} files, root:root normalized): {sdist}")
PY
}

prepare_cuda_toolchain() {
  echo "[utq-build] Verifying glibc <= 2.28 & ${CUDA_MACHINE} container environment..."
  if [[ "$(uname -m)" != "${CUDA_MACHINE}" ]]; then
    echo "ERROR: ${CUDA_TARGET} requires ${CUDA_MACHINE} container, got $(uname -m)" >&2
    exit 1
  fi
  local glibc_ver
  glibc_ver="$(ldd --version | head -n1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
  echo "[utq-build] Container glibc=${glibc_ver} | $(nvcc --version | grep release || true)"
  if [[ -z "${glibc_ver}" ]]; then
    echo "ERROR: Unable to determine container glibc version" >&2
    exit 1
  fi
  local g_maj="${glibc_ver%%.*}"
  local g_min="${glibc_ver#*.}"
  if (( g_maj > 2 || (g_maj == 2 && g_min > 28) )); then
    echo "ERROR: Container glibc ${glibc_ver} > 2.28; refusing to build manylinux_2_28 wheel!" >&2
    exit 1
  fi

  # Ensure static libstdc++, binutils (readelf/objdump/nm), and Python 3.11 are installed.
  local need_pkgs=()
  if [[ ! -f "$(g++ -print-file-name=libstdc++.a)" ]]; then
    local stdcpp_ver
    stdcpp_ver="$(rpm -q --qf '%{VERSION}-%{RELEASE}.%{ARCH}' libstdc++-devel)"
    need_pkgs+=("libstdc++-static-${stdcpp_ver}")
  fi
  command -v readelf >/dev/null 2>&1 || need_pkgs+=("binutils")
  command -v python3.11 >/dev/null 2>&1 || need_pkgs+=("python3.11" "python3.11-pip")

  if [[ ${#need_pkgs[@]} -gt 0 ]]; then
    echo "[utq-build] Installing container build deps: ${need_pkgs[*]}"
    dnf -q install -y --enablerepo=powertools "${need_pkgs[@]}" >/dev/null 2>&1 \
      || dnf -q install -y --enablerepo=powertools --enablerepo=extras "${need_pkgs[@]}" >/dev/null
  fi

  PYTHON_BIN="$(command -v python3.11 || command -v python3.12 || command -v python3.9 || command -v python3)"
  echo "[utq-build] Using Python: $("${PYTHON_BIN}" --version)"
}

compile_cuda() {
  local stage="$1" nvcc_log="$2"
  echo "[utq-build] Gates 1-2: Checking ptxas, static linkage, GLIBC <= 2.28 and C ABI exports..."
  build_cuda_library "${stage}" "${nvcc_log}" libutq_cuda_runtime.so \
    utq_cuda_init utq_cuda_destroy utq_cuda_load_dense_proj utq_cuda_dense_forward_dev_bf16 \
    utq_cuda_load_moe_shard utq_cuda_moe_forward_dev_bf16
  build_cuda_library "${stage}" "${nvcc_log}" libutq_selector2.so \
    utq_qsa_select512 utq_aux_linear utq_aux_nf4 utq_hc_down_silu_int8 utq_hc_up_gate_mix_int8
  build_cuda_library "${stage}" "${nvcc_log}" libutq_trellis_enc.so \
    utq_enc_create_handle utq_enc_destroy_handle utq_enc_quantize_device_ldlq \
    utq_enc_quantize_device_ldlq_weighted utq_pack_su_f32_to_u32_device
  if [[ -n "${UTQ_SAVE_PTXAS_LOG:-}" ]]; then
    cp -f "${nvcc_log}" "${UTQ_SAVE_PTXAS_LOG}"
    chmod 0644 "${UTQ_SAVE_PTXAS_LOG}"
  fi
}

build_linux() {
  if [[ "$(uname -s)" != Linux || "$(uname -m)" != "${CUDA_MACHINE}" ]]; then
    echo "ERROR: ${CUDA_TARGET} assembly requires Linux ${CUDA_MACHINE}." >&2
    exit 1
  fi
  local workdir
  workdir="$(mktemp -d "${TMPDIR:-/tmp}/utq_wheel_build.XXXXXX")"
  _CLEANUP_DIRS+=("${workdir}")

  local stage="${workdir}/utq-stage"
  stage_clean_utq "${stage}"
  local libs="${stage}/python/utq/_libs"
  if (( COMPILE_CUDA_ONLY )); then
    mkdir -p "${libs}" "${OUT_DIR}/cuda-${CUDA_MACHINE}"
    compile_cuda "${stage}" "${workdir}/nvcc.log"
    cp "${libs}"/*.so "${OUT_DIR}/cuda-${CUDA_MACHINE}/"
    return
  fi

  local bvenv="${workdir}/build-venv"
  "${PYTHON_BIN}" -m venv "${bvenv}"
  export PATH="${bvenv}/bin:${PATH}"
  "${bvenv}/bin/pip" -q install --upgrade pip >/dev/null
  "${bvenv}/bin/pip" -q install "setuptools>=77.0.3" wheel build auditwheel patchelf >/dev/null

  if [[ "${BUILD_SDIST}" -eq 1 ]]; then
    echo "[utq-build] Building pure-Python sdist..."
    local sdist_tmp="${workdir}/sdist_out"
    mkdir -p "${sdist_tmp}"
    "${bvenv}/bin/python" -m build --sdist --no-isolation --outdir "${sdist_tmp}" "${stage}"
    local sdist_file
    sdist_file="$(find "${sdist_tmp}" -maxdepth 1 -name 'utq-*.tar.gz' | head -n1)"
    normalize_sdist_tarball "${bvenv}/bin/python" "${sdist_file}"
    verify_sdist_tarball "${bvenv}/bin/python" "${sdist_file}"

    # Verify sdist installs cleanly in a fresh zero-dep venv
    local sdist_venv="${workdir}/sdist-smoke-venv"
    "${PYTHON_BIN}" -m venv "${sdist_venv}"
    "${sdist_venv}/bin/pip" -q install --no-deps --no-build-isolation "${sdist_file}" >/dev/null 2>&1 \
      || "${bvenv}/bin/pip" -q install --no-deps --target "${workdir}/sdist-site" "${sdist_file}" >/dev/null
    if [[ -d "${workdir}/sdist-site" ]]; then
      PYTHONPATH="${workdir}/sdist-site" "${PYTHON_BIN}" -c "import utq; assert len(utq.verify_lut_hashes()) == 3"
    else
      (cd /tmp && "${sdist_venv}/bin/python" -c "import utq; assert len(utq.verify_lut_hashes()) == 3")
    fi
    cp -f "${sdist_file}" "${OUT_DIR}/$(basename "${sdist_file}")"
    chmod 0644 "${OUT_DIR}/$(basename "${sdist_file}")"
    echo "[utq-build] Wrote sdist: ${OUT_DIR}/$(basename "${sdist_file}")"
  fi

  if [[ -n "${CUDA_TARGET}" ]]; then
    mkdir -p "${stage}/python/utq/_libs"
    cp -f "${stage}/kernels/cuda/utq_cuda_runtime.h" "${stage}/include/utq_cuda_runtime.h"
    cp -f "${stage}/kernels/metal/utq_metal_runtime.h" "${stage}/include/utq_metal_runtime.h"
    local nvcc_log="${workdir}/nvcc.log" src_ctag
    src_ctag="$(
      UTQ_SCALE_REFIT=1 UTQ_CUDA_ENCODER_LIB="" UTQ_SRC_DIR="" PYTHONPATH="${stage}/python" "${PYTHON_BIN}" \
        -c 'from utq.encode.cuda import get_encoder_source_tag; print(get_encoder_source_tag())'
    )"
    if [[ -n "${CUDA_LIBS_DIR}" ]]; then
      local arch_dir="${CUDA_LIBS_DIR}/cuda-${CUDA_MACHINE}"
      cp "${arch_dir}"/{libutq_cuda_runtime,libutq_selector2,libutq_trellis_enc}.so "${libs}/"
    else
      compile_cuda "${stage}" "${nvcc_log}"
      register_cuda_tags "${stage}" "${src_ctag}" "${libs}/libutq_trellis_enc.so"
    fi
    echo "[utq-build] Building & retagging ${CUDA_TAG} wheel..."
    local whl_tmp="${workdir}/whl_tmp"
    local whl_retag="${workdir}/whl_retag"
    mkdir -p "${whl_tmp}" "${whl_retag}"
    "${bvenv}/bin/python" -m build --wheel --no-isolation --outdir "${whl_tmp}" "${stage}"
    local raw_whl
    raw_whl="$(find "${whl_tmp}" -maxdepth 1 -name 'utq-*.whl' | head -n1)"
    local final_whl
    final_whl="$(retag_platform_wheel "${bvenv}/bin/python" "${raw_whl}" "${CUDA_TAG}" "${whl_retag}")"
    check_cuda_wheel_size "${final_whl}"

    echo "[utq-build] Gate 3/4: Running auditwheel show..."
    local audit_out
    audit_out="$("${bvenv}/bin/auditwheel" show "${final_whl}" 2>&1)"
    echo "${audit_out}"
    "${bvenv}/bin/python" - "${audit_out}" "${CUDA_MACHINE}" <<'PY'
import re, sys

out = sys.argv[1]
norm = re.sub(r"\s+", " ", out)
m = re.search(r'consistent with the following platform tag:\s*"([^"]+)"', norm)
if not m:
    sys.exit(f"ERROR: auditwheel did not report a consistent manylinux tag:\n{out}")
tag = m.group(1)
m_ver = re.match(rf"^manylinux_(\d+)_(\d+)_{sys.argv[2]}$", tag)
if not m_ver:
    sys.exit(f"ERROR: Unexpected auditwheel platform tag {tag!r} (expected manylinux_2_<=28_{sys.argv[2]})")
maj, mn = int(m_ver.group(1)), int(m_ver.group(2))
if (maj, mn) > (2, 28):
    sys.exit(f"ERROR: auditwheel tag {tag!r} requires glibc > 2.28!")
print(f"  PASS: auditwheel verified {tag} (compatible with manylinux_2_28_{sys.argv[2]}).")
PY

    echo "[utq-build] Gate 4/4: Installing wheel into fresh CPU-only venv & verifying _native resolution..."
    local smoke_venv="${workdir}/smoke-venv"
    "${PYTHON_BIN}" -m venv "${smoke_venv}"
    "${smoke_venv}/bin/pip" -q install --no-deps --no-index "${final_whl}"
    (
      cd /tmp
      UTQ_CUDA_RUNTIME_LIB="" UTQ_CUDA_ENCODER_LIB="" UTQ_SCALE_REFIT=1 PATH="/usr/bin:/bin" \
        "${smoke_venv}/bin/python" - "${src_ctag}" <<'PY'
import importlib.resources
import json
import pathlib
import sys
import utq
from utq import _native, release
from utq.encode import cuda
from utq.pack.constants import encoder_tags_equivalent

enc = cuda.ensure_libutq_enc()
assert enc == (pathlib.Path(utq.__file__).parent / "_libs" / "libutq_trellis_enc.so").resolve(), enc
cuda._load_cdll(enc)
tag = cuda.get_encoder_source_tag()
assert tag != sys.argv[1] and encoder_tags_equivalent([tag, sys.argv[1]]), tag
assert not encoder_tags_equivalent([tag, "metal_9c4152df5267"])
assert not encoder_tags_equivalent([tag, "237a5d4de1e0"])
art = _native.resolve_cuda_runtime(auto_build=False, arch="sm_121")
p = _native.locate_cuda_runtime(auto_build=False)
assert art.source == "wheel", f"Expected source='wheel', got {art}"
assert art.path == p and p.is_file(), f"Invalid path: {p}"
assert p.parent.name == "_libs" and p.name == "libutq_cuda_runtime.so", f"Unexpected path: {p}"
assert "site-packages" in str(p), f"Expected site-packages install, got {p}"
inc_dir = pathlib.Path(utq.get_include())
for hdr in ("utq_v1.h", "utq_cuda_runtime.h", "utq_metal_runtime.h"):
    assert (inc_dir / hdr).is_file(), f"Missing header {hdr} in {inc_dir}"
guide = importlib.resources.files("utq.cli").joinpath("agent_guide.md").read_text(encoding="utf-8")
assert "UTQ Operator Guide" in guide, "Missing bundled utq/cli/agent_guide.md in wheel"
assert importlib.resources.files("utq").joinpath("release.py").is_file(), "Missing utq/release.py"
schema = importlib.resources.files("utq").joinpath("_spec").joinpath("utq.release.v1.schema.json")
version = json.loads(schema.read_text(encoding="utf-8"))["properties"]["schema_version"]["const"]
assert version == release.SCHEMA_VERSION == "utq.release.v1", "Incompatible release schema"
assert importlib.resources.files("utq.mlx").joinpath("exact_verify.py").is_file(), "Missing utq/mlx/exact_verify.py"
for res_name in ("dual_rate.metal", "dual_prefill.metal", "exact_verify_lm.metal", "exact_verify_can.metal", "multi_rate.metal", "multi_rate_decode.metal"):
    assert importlib.resources.files("utq").joinpath("_native_mlx").joinpath(res_name).is_file(), (
        f"Missing utq/_native_mlx/{res_name} in wheel"
    )
assert len(utq.verify_lut_hashes()) == 3
print(f"  PASS: Fresh CPU-only venv resolved {p} (source={art.source!r}, size={p.stat().st_size:,} B)")
PY
    )

    cp -f "${final_whl}" "${OUT_DIR}/$(basename "${final_whl}")"
    chmod 0644 "${OUT_DIR}/$(basename "${final_whl}")"
    echo "[utq-build] Wrote wheel: ${OUT_DIR}/$(basename "${final_whl}")"
  fi
}

build_sdist_local() {
  local workdir
  workdir="$(mktemp -d "${TMPDIR:-/tmp}/utq_sdist.XXXXXX")"
  _CLEANUP_DIRS+=("${workdir}")

  local stage="${workdir}/utq-stage"
  stage_clean_utq "${stage}"

  local py="${PYTHON_BIN}"
  if ! "${py}" -c "import build, setuptools" >/dev/null 2>&1; then
    local bvenv="${workdir}/build-venv"
    "${PYTHON_BIN}" -m venv "${bvenv}"
    "${bvenv}/bin/pip" -q install "setuptools>=77.0.3" build >/dev/null
    py="${bvenv}/bin/python"
  fi

  local sdist_tmp="${workdir}/sdist_out"
  mkdir -p "${sdist_tmp}"
  COPYFILE_DISABLE=1 "${py}" -m build --sdist --no-isolation --outdir "${sdist_tmp}" "${stage}"
  local sdist_file
  sdist_file="$(find "${sdist_tmp}" -maxdepth 1 -name 'utq-*.tar.gz' | head -n1)"
  normalize_sdist_tarball "${py}" "${sdist_file}"
  verify_sdist_tarball "${py}" "${sdist_file}"
  cp -f "${sdist_file}" "${OUT_DIR}/$(basename "${sdist_file}")"
  echo "[utq-build] Wrote sdist: ${OUT_DIR}/$(basename "${sdist_file}")"
}

build_macos_arm64() {
  if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "ERROR: --macos-arm64 must be run natively on Apple Silicon macOS (got $(uname -s)/$(uname -m))." >&2
    exit 1
  fi

  local workdir
  workdir="$(mktemp -d "${TMPDIR:-/tmp}/utq_macos_whl.XXXXXX")"
  _CLEANUP_DIRS+=("${workdir}")

  local stage="${workdir}/utq-stage"
  stage_clean_utq "${stage}"
  mkdir -p "${stage}/python/utq/_libs"
  cp -f "${stage}/kernels/cuda/utq_cuda_runtime.h" "${stage}/include/utq_cuda_runtime.h"
  cp -f "${stage}/kernels/metal/utq_metal_runtime.h" "${stage}/include/utq_metal_runtime.h"

  local src_mtag
  src_mtag="$(
    UTQ_METAL_METALLIB="" UTQ_METAL_RUNTIME_LIB="" UTQ_METAL_ENC_LIB="" UTQ_METAL_ENC_METALLIB="" \
      UTQ_SCALE_REFIT=1 PYTHONPATH="${stage}/python" "${PYTHON_BIN}" - "${stage}" <<'PY'
import pathlib
import sys
from utq._core.enc_common import metal_encoder_source_tag

stage = pathlib.Path(sys.argv[1])
print(metal_encoder_source_tag(stage / "python" / "utq", stage))
PY
  )"
  echo "[utq-build] Unbundled Metal source tag: ${src_mtag}"

  local metal_src_dir="${METAL_LIBS_DIR}"
  if [[ "${COMPILE_METAL}" -eq 1 ]]; then
    echo "[utq-build] Compiling Metal 3.2 + Metal 4.0 runtime and Metal 3.2 encoder artifacts natively..."
    local mtmp="${workdir}/metal_build"
    mkdir -p "${mtmp}"
    xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror \
      -c "${stage}/kernels/metal/utq_kernels.metal" -o "${mtmp}/utq_metal32.air"
    xcrun -sdk macosx metallib "${mtmp}/utq_metal32.air" -o "${stage}/python/utq/_libs/utq_metal32.metallib"

    xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 -O3 -Wall -Wextra -Werror \
      -c "${stage}/kernels/metal/utq_kernels.metal" -o "${mtmp}/utq_metal4.air"
    xcrun -sdk macosx metallib "${mtmp}/utq_metal4.air" -o "${stage}/python/utq/_libs/utq_metal4.metallib"

    clang++ -ObjC++ -std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc -fPIC -dynamiclib \
      -mmacosx-version-min=15.0 \
      -I"${stage}/include" -I"${stage}/kernels/metal" \
      -framework Metal -framework Foundation \
      -install_name "@loader_path/libutq_metal_runtime.dylib" \
      "${stage}/kernels/metal/utq_metal_runtime.mm" \
      -o "${stage}/python/utq/_libs/libutq_metal_runtime.dylib"

    xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=15.0 -O3 -fno-fast-math -Wall -Wextra -Werror \
      -c "${stage}/quantizer/utq_trellis_enc.metal" -o "${mtmp}/utq_trellis_enc_m32.air"
    xcrun -sdk macosx metallib "${mtmp}/utq_trellis_enc_m32.air" \
      -o "${stage}/python/utq/_libs/utq_trellis_enc_m32.metallib"

    clang++ -ObjC++ -std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc -fPIC -dynamiclib \
      -mmacosx-version-min=15.0 \
      -I"${stage}/include" \
      -framework Metal -framework Foundation \
      -install_name "@loader_path/libutq_metal_enc.dylib" \
      "${stage}/quantizer/utq_metal_enc.mm" \
      -o "${stage}/python/utq/_libs/libutq_metal_enc.dylib"
  else
    if [[ -z "${metal_src_dir}" ]]; then
      if [[ -f "${UTQ_ROOT}/python/utq/_libs/libutq_metal_runtime.dylib" ]]; then
        metal_src_dir="${UTQ_ROOT}/python/utq/_libs"
      else
        metal_src_dir="${UTQ_ROOT}/kernels/metal"
      fi
    fi
    for fname in utq_metal32.metallib utq_metal4.metallib libutq_metal_runtime.dylib utq_trellis_enc_m32.metallib libutq_metal_enc.dylib; do
      local src_cand="${metal_src_dir}/${fname}"
      if [[ ! -f "${src_cand}" && -z "${METAL_LIBS_DIR}" && -f "${UTQ_ROOT}/quantizer/${fname}" ]]; then
        src_cand="${UTQ_ROOT}/quantizer/${fname}"
      fi
      if [[ ! -f "${src_cand}" ]]; then
        echo "ERROR: Missing required Metal artifact ${src_cand} (pass --metal-libs-dir DIR or --compile-metal)." >&2
        exit 1
      fi
      cp -f "${src_cand}" "${stage}/python/utq/_libs/${fname}"
    done
  fi

  echo "[utq-build] Registering and verifying macOS bundled Metal encoder_tag..."
  UTQ_METAL_METALLIB="" UTQ_METAL_RUNTIME_LIB="" UTQ_METAL_ENC_LIB="" UTQ_METAL_ENC_METALLIB="" \
    UTQ_SCALE_REFIT=1 PYTHONPATH="${stage}/python" "${PYTHON_BIN}" - "${stage}" "${src_mtag}" <<'PY'
import json
import pathlib
import sys

stage = pathlib.Path(sys.argv[1])
src_mtag = sys.argv[2].strip()
pkg = stage / "python" / "utq"
reg_p = pkg / "pack" / "equivalent_encoder_tags.json"
from utq._core.enc_common import metal_encoder_source_tag

mtag = metal_encoder_source_tag(pkg, stage)
assert mtag.startswith("metal_") and len(mtag) == len("metal_") + 12, f"Unexpected non-bundled Metal tag: {mtag}"
data = json.loads(reg_p.read_text(encoding="utf-8"))
groups = data["groups"]
ranks = data.get("ranks")
max_rank = max((int(v) for v in ranks.values()), default=-1) if isinstance(ranks, dict) else -1
changed = False
target_grp = next((g for g in groups if src_mtag in g), None)
if target_grp is not None:
    if mtag not in target_grp:
        target_grp.append(mtag)
        changed = True
    if isinstance(ranks, dict) and mtag not in ranks:
        ranks[mtag] = int(ranks.get(src_mtag, max_rank if max_rank >= 0 else 0))
        changed = True
else:
    new_grp = [src_mtag] if mtag == src_mtag else [src_mtag, mtag]
    groups.append(new_grp)
    if isinstance(ranks, dict):
        next_rank = max_rank + 1
        for tag in new_grp:
            if tag not in ranks:
                ranks[tag] = next_rank
    changed = True
if changed:
    reg_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
mtag2 = metal_encoder_source_tag(pkg, stage)
assert mtag2 == mtag, f"Circular encoder_tag change: {mtag} -> {mtag2}"
groups_after = json.loads(reg_p.read_text(encoding="utf-8"))["groups"]
assert any(mtag2 in g and src_mtag in g for g in groups_after), (
    f"Built Metal encoder_tag {mtag2} not paired with source tag {src_mtag}"
)
if src_mtag not in groups_after[0]:
    assert mtag2 not in groups_after[0], (
        f"Built Metal encoder_tag {mtag2} leaked into legacy groups[0]"
    )
print(f"[utq-build] PASS Metal encoder_tag registered (non-circular, src={src_mtag}): {mtag2}")
PY

  echo "[utq-build] Verifying MTLB deployment targets (m32/enc_m32 <= 15.0, m4 <= 26.0)..."
  "${PYTHON_BIN}" - \
    "${stage}/python/utq/_libs/utq_metal32.metallib" \
    "${stage}/python/utq/_libs/utq_metal4.metallib" \
    "${stage}/python/utq/_libs/utq_trellis_enc_m32.metallib" <<'PY'
import pathlib, struct, sys

def parse_mtlb_osver(path: pathlib.Path) -> tuple[int, int]:
    data = path.read_bytes()
    if len(data) < 24 or data[:4] != b"MTLB":
        raise SystemExit(f"ERROR: {path} is not a valid MTLB metallib")
    _, _, _, _, _, _, os_maj, os_min, _ = struct.unpack_from("<4sHHHBBHHQ", data, 0)
    return (os_maj, os_min)

v32 = parse_mtlb_osver(pathlib.Path(sys.argv[1]))
v40 = parse_mtlb_osver(pathlib.Path(sys.argv[2]))
venc = parse_mtlb_osver(pathlib.Path(sys.argv[3]))
if v32 > (15, 0):
    raise SystemExit(f"ERROR: utq_metal32.metallib osver={v32[0]}.{v32[1]} exceeds 15.0 (recompile with -mmacosx-version-min=15.0)")
if v40 > (26, 0):
    raise SystemExit(f"ERROR: utq_metal4.metallib osver={v40[0]}.{v40[1]} exceeds 26.0 (recompile with -mmacosx-version-min=26.0)")
if venc > (15, 0):
    raise SystemExit(f"ERROR: utq_trellis_enc_m32.metallib osver={venc[0]}.{venc[1]} exceeds 15.0 (recompile with -mmacosx-version-min=15.0)")
print(
    f"  PASS: MTLB osver verified (utq_metal32={v32[0]}.{v32[1]}, "
    f"utq_metal4={v40[0]}.{v40[1]}, utq_trellis_enc_m32={venc[0]}.{venc[1]})."
)
PY

  echo "[utq-build] Verifying arm64 Mach-O architecture of bundled Metal dylibs..."
  for dylib_name in libutq_metal_runtime.dylib libutq_metal_enc.dylib; do
    local arch_info
    arch_info="$(lipo -info "${stage}/python/utq/_libs/${dylib_name}" 2>&1)"
    echo "  ${arch_info}"
    if [[ "${arch_info}" != *"arm64"* ]]; then
      echo "ERROR: Expected arm64 Mach-O dylib for ${dylib_name}, got: ${arch_info}" >&2
      exit 1
    fi
  done

  "${PYTHON_BIN}" - "${stage}/python/utq/_libs/libutq_metal_runtime.dylib" <<'PY'
import subprocess, sys

required = {"utq_metal_load_dense_proj", "utq_metal_dense_dims", "utq_metal_dense_forward_f32"}
output = subprocess.check_output(["nm", "-gU", sys.argv[1]], text=True)
symbols = {line.split()[-1] for line in output.splitlines() if " T " in line}
missing = sorted(name for name in required if "_" + name not in symbols)
if missing:
    sys.exit(f"ERROR: Missing exported Metal C ABI symbols: {missing}")
print("  PASS: All Metal dense C ABI symbols exported.")
PY

  local py="${PYTHON_BIN}"
  local bvenv="${workdir}/build-venv"
  if ! "${py}" -c "import build, setuptools, wheel" >/dev/null 2>&1; then
    "${PYTHON_BIN}" -m venv "${bvenv}"
    "${bvenv}/bin/pip" -q install "setuptools>=77.0.3" wheel build >/dev/null
    py="${bvenv}/bin/python"
  fi

  local whl_tmp="${workdir}/whl_tmp"
  local whl_retag="${workdir}/whl_retag"
  mkdir -p "${whl_tmp}" "${whl_retag}"
  COPYFILE_DISABLE=1 "${py}" -m build --wheel --no-isolation --outdir "${whl_tmp}" "${stage}"
  local raw_whl
  raw_whl="$(find "${whl_tmp}" -maxdepth 1 -name 'utq-*.whl' | head -n1)"
  local final_whl
  final_whl="$(retag_platform_wheel "${py}" "${raw_whl}" "macosx_15_0_arm64" "${whl_retag}")"

  echo "[utq-build] Smoke-testing macOS wheel inside a fresh venv..."
  local smoke_venv="${workdir}/smoke-venv"
  "${PYTHON_BIN}" -m venv "${smoke_venv}"
  "${smoke_venv}/bin/pip" -q install --no-deps --no-index "${final_whl}"
  (
    cd /tmp
    UTQ_SCALE_REFIT=1 UTQ_METAL_METALLIB="" UTQ_METAL_RUNTIME_LIB="" UTQ_METAL_ENC_LIB="" UTQ_METAL_ENC_METALLIB="" \
      "${smoke_venv}/bin/python" - "${src_mtag}" <<'PY'
import importlib.resources
import json
import pathlib
import platform
import sys
import utq
from utq import _native, release
from utq.encode import metal as metal_enc

inc_dir = pathlib.Path(utq.get_include())
for hdr in ("utq_v1.h", "utq_cuda_runtime.h", "utq_metal_runtime.h"):
    assert (inc_dir / hdr).is_file(), f"Missing header {hdr} in {inc_dir}"
guide = importlib.resources.files("utq.cli").joinpath("agent_guide.md").read_text(encoding="utf-8")
assert "UTQ Operator Guide" in guide, "Missing bundled utq/cli/agent_guide.md in wheel"
assert importlib.resources.files("utq").joinpath("release.py").is_file(), "Missing utq/release.py"
schema = importlib.resources.files("utq").joinpath("_spec").joinpath("utq.release.v1.schema.json")
version = json.loads(schema.read_text(encoding="utf-8"))["properties"]["schema_version"]["const"]
assert version == release.SCHEMA_VERSION == "utq.release.v1", "Incompatible release schema"
assert importlib.resources.files("utq.mlx").joinpath("exact_verify.py").is_file(), "Missing utq/mlx/exact_verify.py"
for res_name in ("dual_rate.metal", "dual_prefill.metal", "exact_verify_lm.metal", "exact_verify_can.metal", "multi_rate.metal", "multi_rate_decode.metal"):
    assert importlib.resources.files("utq").joinpath("_native_mlx").joinpath(res_name).is_file(), (
        f"Missing utq/_native_mlx/{res_name} in wheel"
    )

mac_ver = platform.mac_ver()[0]
mac_major = int(mac_ver.split(".", 1)[0]) if mac_ver else 0
expected_pref_m4 = "utq_metal4.metallib" if mac_major >= 26 else "utq_metal32.metallib"
m4 = _native.resolve_metal_metallib(prefer_metal4=True)
m32 = _native.resolve_metal_metallib(prefer_metal4=False)
rt = _native.resolve_metal_runtime()
assert m4 is not None and m4.source == "wheel" and m4.path.name == expected_pref_m4, (m4, expected_pref_m4)
assert m32 is not None and m32.source == "wheel" and m32.path.name == "utq_metal32.metallib", m32
assert rt is not None and rt.source == "wheel" and rt.path.name == "libutq_metal_runtime.dylib", rt
enc_dylib, enc_mtlb = metal_enc.ensure_libutq_metal_enc()
assert enc_dylib.parent.name == "_libs" and enc_dylib.name == "libutq_metal_enc.dylib", enc_dylib
assert enc_mtlb.parent.name == "_libs" and enc_mtlb.name == "utq_trellis_enc_m32.metallib", enc_mtlb
enc_tag = metal_enc.get_metal_encoder_source_tag()
assert enc_tag.startswith("metal_") and len(enc_tag) == len("metal_") + 12, enc_tag
src_mtag = sys.argv[1].strip()
from utq.pack.constants import UTQ_EQUIVALENT_ENCODER_TAG_GROUPS, encoder_tags_equivalent
assert any(enc_tag in g for g in UTQ_EQUIVALENT_ENCODER_TAG_GROUPS), (
    f"{enc_tag} missing from installed equivalent_encoder_tags.json"
)
assert encoder_tags_equivalent([enc_tag, src_mtag]), (
    f"{enc_tag} not equivalent to source tag {src_mtag}"
)
if src_mtag not in UTQ_EQUIVALENT_ENCODER_TAG_GROUPS[0]:
    assert enc_tag not in UTQ_EQUIVALENT_ENCODER_TAG_GROUPS[0], (
        f"{enc_tag} leaked into legacy groups[0]"
    )
    assert not encoder_tags_equivalent([enc_tag, "237a5d4de1e0"])
    assert not encoder_tags_equivalent([enc_tag, "5c606fa222bd"])
assert len(utq.verify_lut_hashes()) == 3
print(
    f"  PASS: Fresh venv resolved {m4.path.name}, {m32.path.name}, {rt.path.name}, "
    f"{enc_dylib.name}, {enc_mtlb.name} (tag={enc_tag}, macOS {mac_ver})."
)
PY
  )

  cp -f "${final_whl}" "${OUT_DIR}/$(basename "${final_whl}")"
  echo "[utq-build] Wrote wheel: ${OUT_DIR}/$(basename "${final_whl}")"
}

if [[ "${IN_CONTAINER}" -eq 1 ]]; then
  prepare_cuda_toolchain
  build_linux
  exit 0
fi

if [[ -n "${CUDA_TARGET}" && -n "${CUDA_LIBS_DIR}" ]]; then
  build_linux
  BUILD_SDIST=0
elif [[ -n "${CUDA_TARGET}" ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker not found on PATH (required for --linux-cuda manylinux_2_28 build)." >&2
    exit 1
  fi
  DOCKER_ARGS=("${CUDA_TARGET}" --in-container --out-dir /out --cpus "${CPUS}")
  if (( COMPILE_CUDA_ONLY )); then
    DOCKER_ARGS+=(--compile-cuda-only)
  fi
  if [[ "${ENCODER_SM80_PTX}" -eq 1 ]]; then
    DOCKER_ARGS+=(--encoder-sm80-ptx)
  fi
  if [[ "${BUILD_SDIST}" -eq 1 ]]; then
    DOCKER_ARGS+=(--sdist)
    BUILD_SDIST=0
  fi
  DOCKER_ENV=(-e CUDA_VISIBLE_DEVICES="")
  if [[ -n "${UTQ_SAVE_PTXAS_LOG:-}" ]]; then
    DOCKER_ENV+=(-e "UTQ_SAVE_PTXAS_LOG=/out/$(basename "${UTQ_SAVE_PTXAS_LOG}")")
  fi
  echo "[utq-build] Launching CPU-only Docker container (${DOCKER_IMAGE}, cpus=${CPUS}, CUDA_VISIBLE_DEVICES='')..."
  docker run --rm \
    --platform "${DOCKER_PLATFORM}" --cpus="${CPUS}" \
    "${DOCKER_ENV[@]}" \
    --entrypoint "" \
    -v "${UTQ_ROOT}:/src/utq:ro" \
    -v "${OUT_DIR}:/out" \
    "${DOCKER_IMAGE}" \
    bash /src/utq/scripts/build_wheels.sh "${DOCKER_ARGS[@]}"
fi

if [[ "${BUILD_SDIST}" -eq 1 ]]; then
  build_sdist_local
fi

if [[ "${BUILD_MACOS_ARM64}" -eq 1 ]]; then
  build_macos_arm64
fi

echo "[utq-build] DONE. Output artifacts in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
