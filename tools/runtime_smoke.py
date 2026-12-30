# SPDX-License-Identifier: Apache-2.0
"""Offline stock runtime API checks. No model downloads or GPU kernels."""
from __future__ import annotations

import sys
from pathlib import Path


def check(package: str) -> None:
    if package == "vllm":
        from vllm.plugins import load_general_plugins
        from vllm.model_executor.layers.quantization import get_quantization_config

        load_general_plugins()
        assert get_quantization_config("utq") is not None
    elif package == "transformers":
        import torch
        import transformers
        import utq.hf

        from utq.hf.model_paths import _resolve_skeleton_submodule

        cfg = transformers.LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                       num_attention_heads=2, num_hidden_layers=1)
        model = transformers.AutoModelForCausalLM.from_config(cfg)
        resolved = _resolve_skeleton_submodule(model, "model.layers.0.self_attn.q_proj", False)
        assert resolved and resolved[1] is model.model.layers[0].self_attn.q_proj
        assert issubclass(utq.hf.UTQLinear, torch.nn.Module)
        if int(transformers.__version__.split(".")[0]) >= 5:
            utq.hf.register()
            assert utq.hf.unregister()
    elif package == "mlx-lm":
        from mlx_lm.utils import _get_classes
        from utq.mlx.vlm import should_use_mlx_vlm

        config = {"model_type": "llama"}
        assert _get_classes(config)[0] is not None
        assert not should_use_mlx_vlm(config)
    elif package == "mlx-vlm":
        from mlx_vlm import utils
        from utq.mlx.skeleton import _resolve_vlm_model_class

        assert _resolve_vlm_model_class(utils, {"model_type": "llava"}, Path("."), False) is not None
    else:
        raise ValueError(package)


if __name__ == "__main__":
    check(sys.argv[1])
