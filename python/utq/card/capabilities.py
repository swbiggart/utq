# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for shipped UTQ v0.1.0 runtime capability matrix."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeCapability:
    """One row of the shipped UTQ runtime support matrix."""

    key: str
    runtime: str
    hardware: str
    packaging: str
    status: str


VERIFIED_VLLM_VERSION = "0.35.0"
MIN_TRANSFORMERS_QUANTIZER_VERSION = "5.0"

RUNTIME_CAPABILITIES: tuple[RuntimeCapability, ...] = (
    RuntimeCapability(
        key="hf_load",
        runtime="`utq.hf.load()`",
        hardware="NVIDIA CUDA (`sm_80`–`sm_120`) / CPU",
        packaging="Complete & overlay",
        status="Dense, MoE, embedding (native CUDA runtime or CPU materialization)",
    ),
    RuntimeCapability(
        key="hf_quantizer",
        runtime="`AutoModelForCausalLM.from_pretrained()`",
        hardware="NVIDIA CUDA (`sm_80`–`sm_120`)",
        packaging="Complete only",
        status=(
            f"Dense, MoE, embedding (`transformers >= {MIN_TRANSFORMERS_QUANTIZER_VERSION}` "
            "after `utq.hf.register()`)"
        ),
    ),
    RuntimeCapability(
        key="vllm",
        runtime=f"`vllm serve --quantization utq` (vLLM {VERIFIED_VLLM_VERSION})",
        hardware="NVIDIA CUDA (`sm_80`–`sm_120`)",
        packaging="Complete & verified overlay",
        status="Aligned dense, embedding and `lm_head` slices, aligned MoE (`TP>=1`)",
    ),
    RuntimeCapability(
        key="mlx",
        runtime="`utq mlx generate` / `utq mlx serve`",
        hardware="Apple Silicon (`macOS 15+`, Metal 3.2 / Metal 4)",
        packaging="Complete & overlay",
        status="Dense, MoE, embedding (supports `--base-dir` / `--allow-unverified-base`)",
    ),
    RuntimeCapability(
        key="c_abi",
        runtime="Native CUDA / Metal C ABI",
        hardware="NVIDIA CUDA (`sm_80`–`sm_120`), Apple Silicon (`macOS 15+`)",
        packaging="Shard / complete",
        status=(
            "CUDA dense, MoE, embedding (`libutq_cuda_runtime.so`); "
            "Metal MoE C ABI (`libutq_metal_runtime.dylib`; dense + MoE via MLX)"
        ),
    ),
)

CAPABILITIES_BY_KEY: dict[str, RuntimeCapability] = {c.key: c for c in RUNTIME_CAPABILITIES}

__all__ = [
    "CAPABILITIES_BY_KEY",
    "MIN_TRANSFORMERS_QUANTIZER_VERSION",
    "RUNTIME_CAPABILITIES",
    "RuntimeCapability",
    "VERIFIED_VLLM_VERSION",
]
