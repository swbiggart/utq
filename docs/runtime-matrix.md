# Family and runtime compatibility

Run `PYTHONPATH=python python3 tools/runtime_matrix.py` to refresh this table from `utq doctor`.
Each cell describes a loading path. The installed runtime must recognize the exact architecture
and the checkpoint’s required features. See [verification](verification.md) for measured results.

`utq.hf.load` requires Transformers 4.45 or later. `utq.hf.register` requires Transformers 5.0 or later.

| Family | vLLM | MLX | oMLX | Transformers |
|---|---|---|---|---|
| Split dense | Stable vLLM with the UTQ plugin and upstream architecture support. | Use stock `mlx-lm` for supported text architectures. | Use a local checkpoint with the UTQ wrapper. | Use `utq.hf.load` with a compatible Transformers model. |
| Fused dense | Stable vLLM with the UTQ plugin and upstream architecture support. | Use stock `mlx-lm` for supported text architectures. | Use a local checkpoint with the UTQ wrapper. | Use `utq.hf.load` with a compatible Transformers model. |
| Three-matrix MoE | Stable vLLM with the UTQ plugin and upstream architecture support. | Use stock `mlx-lm` for supported text architectures. | Use a local checkpoint with the UTQ wrapper. | Use `utq.hf.load` with a compatible Transformers model. |
| MLA MoE | Check architecture support in vLLM and install the UTQ plugin. | Use stock `mlx-lm` for supported text architectures. | Use a local checkpoint with the UTQ wrapper. | Use `utq.hf.load` with a compatible Transformers model. |
| Hybrid GDN and PLE | Use a Qwen4-compatible vLLM build with the UTQ plugin. | Use `mlx-vlm` for vision. | Use a local checkpoint with the UTQ wrapper. | Use `utq.hf.load` with a compatible Transformers model. |
| Two-matrix MoE with quantized experts | Unsupported. Stock vLLM MoE requires three expert matrices. | Unsupported for two-matrix experts. | Unsupported for two-matrix experts. | Unsupported for quantized experts. `--scope dense` needs a compatible source expert loader. |

Full two-matrix checkpoints require TensorFold. For NemoChonk encoded with `--scope dense`,
run `utq doctor ./model-utq` locally before using `utq serve`. The selected runtime must support
the source-format experts.

The [runtime CI jobs](../.github/workflows/matrix-ci.yml) check package integration
without downloading weights. They do not measure inference speed or GPU memory.
