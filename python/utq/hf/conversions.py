# SPDX-License-Identifier: Apache-2.0
"""Apply Transformers checkpoint renames and grouped conversions to passthrough tensors."""
from __future__ import annotations

from concurrent.futures import Future
from typing import Any, Iterator


class CheckpointConversions:
    """One model's official mappings, with CPU inputs retained only for grouped conversions."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._rename = None
        self._pending: dict[tuple[Any, str], list[tuple[str, str, Any]]] = {}
        try:
            from transformers.conversion_mapping import get_model_conversion_mapping
            from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
        except ImportError:
            return  # Transformers 4 and stdlib-only installations.
        if not hasattr(model, "named_modules"):
            return
        mapping = get_model_conversion_mapping(model) or []
        self._renamings = [m for m in mapping if isinstance(m, WeightRenaming)]
        self._converters = [m for m in mapping if isinstance(m, WeightConverter)]
        self._by_pattern = {p: c for c in self._converters for p in c.source_patterns}
        self._rename = rename_source_key

    def rename(self, key: str) -> tuple[str, str | None]:
        if self._rename is None:
            return key, None
        return self._rename(key, self._renamings, self._converters)

    def collect(self, target: str, source: str, pattern: str, tensor: Any) -> None:
        converter = self._by_pattern[pattern]
        self._pending.setdefault((converter, target), []).append((source, pattern, tensor))

    def converted(self) -> Iterator[tuple[str, Any]]:
        while self._pending:
            (template, target), inputs = self._pending.popitem()
            missing = set(template.source_patterns) - {pattern for _, pattern, _ in inputs}
            if missing:
                raise KeyError(f"Incomplete passthrough conversion for {target!r}: missing {sorted(missing)}")
            try:
                converter = template.copy(
                    source_patterns=template.source_patterns, target_patterns=template.target_patterns,
                    operations=template.operations,
                )
                # Numbered experts may span files and must be stacked in numeric order.
                inputs.sort(key=lambda item: tuple(int(s) if s.isdigit() else s for s in item[0].split(".")))
                for source, pattern, tensor in inputs:
                    future = Future()
                    future.set_result(tensor)
                    converter.add_tensor(target, source, pattern, future)
                outputs = converter.convert(target, model=self._model, config=self._model.config)
                if not outputs:
                    raise ValueError("no converted weights")
            except Exception as exc:
                raise KeyError(f"Passthrough conversion failed for {target!r}: {exc}") from exc
            for key, value in outputs.items():
                if isinstance(value, list):
                    if len(value) != 1:
                        raise KeyError(f"Expected one converted passthrough tensor for {key!r}")
                    value = value[0]
                yield key, value
