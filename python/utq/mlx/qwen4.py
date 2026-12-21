# SPDX-License-Identifier: Apache-2.0
"""Standalone mlx-vlm 0.8.5 Qwen4 target captures for greedy DFlash verification."""
from __future__ import annotations

from typing import Any


def add_dflash_capture(model_cls: type) -> None:
    """Extend only the per-model UTQ subclass. Preserve native support if present."""
    import mlx_vlm

    if (getattr(mlx_vlm, "__version__", None) != "0.8.5"
            or hasattr(model_cls, "speculative_verify_dflash_hidden")):
        return
    from mlx_vlm.models.qwen4_exp import language

    forward_cls = getattr(language, "Qwen4ExpBatchInvariantForward", None)
    if not isinstance(forward_cls, type) or not callable(getattr(forward_cls, "verify", None)):
        return

    # The inherited verifier expects Qwen3.5 input_layernorm. Reuse Qwen4's
    # own MTP layer math and the transaction-aware verify entry point instead.
    class Capture(forward_cls):
        def __init__(self, model, ids):
            self.mixer = model.hyper_connection_mixer
            self.targets = {id(model.layers[i]): i for i in ids}
            self.states = {}

        def _layer(self, layer, *args, **kwargs):
            hidden = super()._layer(layer, *args, **kwargs)
            index = self.targets.get(id(layer))
            if index is not None:
                self.states[index] = self._hyper_connection(self.mixer, hidden)
            return hidden

    def speculative_verify_dflash_hidden(self: Any, inputs: Any, cache: Any, capture_layer_ids: Any) -> Any:
        import mlx.core as mx

        batch, width = inputs.shape
        mx.async_eval([entry.state for entry in cache])
        offset = cache[self.model.fa_idx].offset
        if isinstance(offset, mx.array) and offset.ndim:
            offsets = offset[:batch].astype(mx.int64)
        else:
            offsets = mx.full((batch,), int(offset), dtype=mx.int64)
        if self._rope_deltas is not None:
            offsets = offsets + self._rope_deltas[:batch].reshape(-1).astype(mx.int64)
        positions = offsets[:, None] + mx.arange(width, dtype=mx.int64)[None]
        if self._position_ids is not None and self._position_ids.ndim == 3:
            positions = mx.broadcast_to(positions[None], (3, batch, width))
        forward = Capture(self.model, capture_layer_ids)
        output = forward.verify(self, inputs, cache=cache, position_ids=positions, skip_logits=True)
        try:
            return [forward.states[i] for i in capture_layer_ids], output.hidden_states[-1], output.gdn_states
        except BaseException:
            output.gdn_states.abort()
            raise

    model_cls.speculative_verify_dflash_hidden = speculative_verify_dflash_hidden


def _check_drafter(config: dict[str, Any]) -> None:
    dflash = config.get("dflash_config") or {}
    if (config.get("architectures") != ["DFlash2DraftModel"] or config.get("is_causal") is not True
            or config.get("num_hidden_layers") != 5 or config.get("layer_types") != ["sliding_attention"] * 5
            or config.get("hidden_size") != 2048 or config.get("vocab_size") != 248320
            or config.get("sliding_window") != 2048 or config.get("block_size") != 8
            or config.get("num_target_layers") not in (None, 40) or dflash.get("num_target_layers") not in (None, 40)
            or dflash.get("target_layer_ids") != [19, 23, 27, 31, 35]):
        raise ValueError("expected the five-layer causal Qwen4-35B DFlash2 checkpoint")


def load_causal_dflash2(directory: str) -> Any:
    """Load the local single-file Qwen4-35B drafter without altering mlx-vlm's registry or config files."""
    import json
    from pathlib import Path

    import mlx.core as mx
    import mlx_vlm

    if getattr(mlx_vlm, "__version__", None) != "0.8.5":
        raise ValueError("the standalone causal DFlash2 adapter requires mlx-vlm 0.8.5")
    from mlx_vlm.speculative.drafters import dflash2

    root = Path(directory).expanduser()
    raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    _check_drafter(raw)
    # The 0.8.5 config parser rejects all causal blocks, while its underlying
    # sliding-window attention implements the causal mask. Validate the other
    # fields first and set causality before constructing any attention layer.
    config = dflash2.ModelConfig.from_dict(dict(raw, is_causal=False, num_target_layers=40))
    config.is_causal = True
    draft = dflash2.Model(config)
    if len(draft.layers) != 5 or not all(layer.self_attn.is_causal for layer in draft.layers):
        raise ValueError("mlx-vlm did not construct causal sliding attention")
    weights = draft.sanitize(mx.load(str(root / "model.safetensors")))
    draft.load_weights(list(weights.items()), strict=True)
    draft.eval()
    mx.eval(draft.parameters())
    return draft
