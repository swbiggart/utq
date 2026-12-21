# UTQ C & C++17 Integration Examples

Self-contained examples demonstrating programmatic C/C++ header, codebook LUT, and native library discovery from an installed `utq` package or source checkout.

## Programmatic Discovery Helpers (`stdlib`-only)

```python
import utq

print("include:", utq.get_include())    # directory containing utq_v1.h (plus utq_cuda_runtime.h & utq_metal_runtime.h in wheels)
print("spec:   ", utq.get_spec_dir())   # directory containing luts.bin & luts.sha256
print("luts:   ", utq.get_luts_path())  # exact path to 1,664-byte luts.bin
print("libs:   ", utq.get_lib_dir())    # compiled native lib dir (_libs/, local build, or cache; raises FileNotFoundError on source-only installs)
```

## 1. Portable C++17 Reference Decode (`cpp_reference_decode.cpp`)

`cpp_reference_decode.cpp` exercises the header-only C++17 reference implementation (`include/utq_v1.h`). It loads `spec/luts.bin`, verifies byte-exact parity against `utq::build_canonical_lut` across all three canonical codebooks (`gauss128_i8`, `gauss512_i8`, `gauss1024_i8`), parses a real `utq.v1` `.safetensors` conformance vector, runs `utq::ref_matvec_f64`, and verifies SPEC §6 L2 agreement against `l2_y_ref_f64`.

> This is a minimal tensor-decode illustration, not a full manifest-gating conformant reader — see [`../conformance/run.py`](../conformance/run.py) and [`../INTEGRATING.md`](../INTEGRATING.md) for complete `utq_config.json`, `min_reader_version`, and `required_features` validation.

```bash
# Compile (0 warnings with -Wall -Wextra -Werror)
clang++ -O2 -std=c++17 -Wall -Wextra -Werror \
  -I"$(python3 -c 'import utq; print(utq.get_include())')" \
  examples/cpp_reference_decode.cpp -o /tmp/utq_cpp_reference_decode

# Verify against a 4.0 bpw gauss1024_i8 conformance vector
/tmp/utq_cpp_reference_decode \
  "$(python3 -c 'import utq; print(utq.get_luts_path())')" \
  conformance/vectors/v1/positive/pair_cb2_r08.safetensors \
  conformance/vectors/v1/positive/pair_cb2_r08.json

# Verify against a non-aligned orig_shape conformance vector ([45, 190] -> padded [64, 256])
/tmp/utq_cpp_reference_decode \
  "$(python3 -c 'import utq; print(utq.get_luts_path())')" \
  conformance/vectors/v1/positive/edge_padded_orig_shape.safetensors \
  conformance/vectors/v1/positive/edge_padded_orig_shape.json
```

## 2. NVIDIA CUDA Runtime C ABI (`cuda_runtime.c`)

Pure-C11 example targeting `kernels/cuda/utq_cuda_runtime.h` (`libutq_cuda_runtime.so`) using the named C constants (`UTQ_BPW_X2_AUTO`, `UTQ_CODEBOOK_AUTO`, `UTQ_EXEC_DECODE`, `UTQ_ACT_SWIGLU`).

```bash
cc -O2 -std=c11 -Wall -Wextra -Werror \
  -I"$(python3 -c 'import utq; print(utq.get_include())')" \
  -I./kernels/cuda \
  -L"$(python3 -c 'import utq; print(utq.get_lib_dir())')" \
  -Wl,-rpath,"$(python3 -c 'import utq; print(utq.get_lib_dir())')" \
  examples/cuda_runtime.c -lutq_cuda_runtime -o /tmp/utq_cuda_runtime_example
```

## 3. Apple Silicon Metal Runtime C ABI (`metal_runtime.c`)

Pure-C11 example targeting `kernels/metal/utq_metal_runtime.h` (`libutq_metal_runtime.dylib`) using the named C constants (`UTQ_BPW_X2_AUTO`, `UTQ_CODEBOOK_AUTO`, `UTQ_EXEC_DECODE`, `UTQ_METAL_MOE_PREFILL`, `UTQ_ACT_SWIGLU`).

```bash
cc -O2 -std=c11 -Wall -Wextra -Werror \
  -I"$(python3 -c 'import utq; print(utq.get_include())')" \
  -I./kernels/metal \
  -L"$(python3 -c 'import utq; print(utq.get_lib_dir())')" \
  -Wl,-rpath,"$(python3 -c 'import utq; print(utq.get_lib_dir())')" \
  examples/metal_runtime.c -lutq_metal_runtime -o /tmp/utq_metal_runtime_example
```

See [`../INTEGRATING.md`](../INTEGRATING.md) for the full CUDA and Metal C ABI signatures, execution-mode table, and return status codes.
