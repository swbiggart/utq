# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only encoder plugin discovery and dispatch interface for `utq.quantize`."""
from __future__ import annotations

import importlib
import importlib.metadata
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

from ._core.env import env_str

if TYPE_CHECKING:
    from .pipeline.config import QuantizeConfig

UTQ_ENCODER_ENTRYPOINT_GROUP = "utq.encoders"
UTQ_ENCODER_PLUGINS_ENV = "UTQ_ENCODER_PLUGINS"
BUILTIN_ENCODER_NAME = "builtin"

_VALID_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_VALID_OPT_KEY_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_VALID_MODULE_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)*$")
_VALID_ATTR_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)*$")


class PluginNotFoundError(LookupError):
    """Raised when a requested encoder plugin name cannot be resolved."""


class PluginConfigError(ValueError):
    """Raised when an encoder plugin spec or `--encoder-opt` value is malformed."""


@runtime_checkable
class EncoderPlugin(Protocol):
    """Minimal contract implemented by external or private UTQ encoder plugins."""

    name: str
    description: str

    def quantize(self, cfg: QuantizeConfig, opts: Mapping[str, str]) -> dict[str, Any]:
        """Quantize according to `cfg` and plugin-specific `opts`, returning a JSON summary."""
        ...


@dataclass(frozen=True)
class _BuiltinEncoderPlugin:
    name: str = BUILTIN_ENCODER_NAME
    description: str = "Built-in layer-streaming utq.v1 quantizer (CUDA / Metal)."

    def quantize(self, cfg: QuantizeConfig, opts: Mapping[str, str]) -> dict[str, Any]:
        if opts:
            raise PluginConfigError(
                f"Built-in encoder does not accept --encoder-opt values: {sorted(opts.keys())}"
            )
        from .pipeline.runner import quantize_model_builtin

        return quantize_model_builtin(cfg)


_BUILTIN_PLUGIN = _BuiltinEncoderPlugin()


def validate_plugin_name(name: str) -> str:
    cleaned = str(name or "").strip()
    if not _VALID_NAME_RE.match(cleaned):
        raise PluginConfigError(
            f"Invalid encoder plugin name {name!r}; expected lowercase identifier matching {_VALID_NAME_RE.pattern}"
        )
    return cleaned


def parse_encoder_opts(items: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable `KEY=VALUE` strings into an ordered dict, rejecting invalid or duplicate keys."""
    out: dict[str, str] = {}
    if not items:
        return out
    for raw in items:
        if "=" not in raw:
            raise PluginConfigError(f"Malformed --encoder-opt {raw!r}; expected KEY=VALUE")
        key, val = raw.split("=", 1)
        key = key.strip()
        if not _VALID_OPT_KEY_RE.match(key):
            raise PluginConfigError(
                f"Invalid --encoder-opt key {key!r}; expected identifier matching {_VALID_OPT_KEY_RE.pattern}"
            )
        if key in out:
            raise PluginConfigError(f"Duplicate --encoder-opt key {key!r}")
        out[key] = val
    return out


def validate_encoder_opts_mapping(
    opts: Sequence[tuple[str, str]] | Mapping[str, str] | None,
) -> dict[str, str]:
    """Validate programmatic `encoder_opts` pairs/mappings, rejecting invalid or duplicate keys."""
    out: dict[str, str] = {}
    if not opts:
        return out
    items: Sequence[tuple[Any, Any]]
    if isinstance(opts, Mapping):
        items = list(opts.items())
    else:
        items = list(opts)
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise PluginConfigError(f"Malformed encoder_opts entry {entry!r}; expected (key, value) pair")
        raw_key, raw_val = entry
        if not isinstance(raw_key, str) or not isinstance(raw_val, str):
            raise PluginConfigError(
                f"Invalid encoder_opts entry {entry!r}; expected (str, str) pair"
            )
        key = raw_key.strip()
        if not _VALID_OPT_KEY_RE.match(key):
            raise PluginConfigError(
                f"Invalid --encoder-opt key {raw_key!r}; expected identifier matching {_VALID_OPT_KEY_RE.pattern}"
            )
        if key in out:
            raise PluginConfigError(f"Duplicate --encoder-opt key {key!r}")
        out[key] = raw_val
    return out


def _iter_group_entry_points(group: str) -> list[Any]:
    eps = importlib.metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=group))
    return list(eps.get(group, ()))  # type: ignore[union-attr]


def _validate_target(target: str) -> tuple[str, str]:
    cleaned = target.strip()
    if ":" not in cleaned:
        raise PluginConfigError(
            f"Invalid plugin target {cleaned!r} in {UTQ_ENCODER_PLUGINS_ENV}; expected module.path:attr"
        )
    mod_name, attr_path = cleaned.split(":", 1)
    if not _VALID_MODULE_RE.match(mod_name) or not _VALID_ATTR_RE.match(attr_path):
        raise PluginConfigError(
            f"Invalid plugin target {cleaned!r} in {UTQ_ENCODER_PLUGINS_ENV}; expected module.path:attr"
        )
    return mod_name, attr_path


def _coerce_plugin(obj: Any, *, expected_name: str, source: str) -> EncoderPlugin:
    if isinstance(obj, type):
        try:
            candidate = obj()
        except TypeError as exc:
            raise PluginConfigError(
                f"Encoder plugin class {expected_name!r} from {source} could not be instantiated with zero args: {exc}"
            ) from exc
    elif callable(obj) and not hasattr(obj, "quantize"):
        candidate = obj()
    else:
        candidate = obj

    if (
        isinstance(candidate, type)
        or not isinstance(getattr(candidate, "name", None), str)
        or not isinstance(getattr(candidate, "description", None), str)
        or not callable(getattr(candidate, "quantize", None))
    ):
        raise PluginConfigError(
            f"Encoder plugin {expected_name!r} from {source} does not implement EncoderPlugin "
            "(required instance attributes: str name, str description, callable quantize(cfg, opts))"
        )
    cand_name = validate_plugin_name(candidate.name)
    if cand_name == BUILTIN_ENCODER_NAME:
        raise PluginConfigError(
            f"Encoder plugin from {source} may not shadow reserved name {BUILTIN_ENCODER_NAME!r}"
        )
    if cand_name != expected_name:
        raise PluginConfigError(
            f"Encoder plugin registered as {expected_name!r} ({source}) reports mismatched name {cand_name!r}"
        )
    return candidate


def _load_target_attr(target: str) -> Any:
    mod_name, attr_path = _validate_target(target)
    try:
        obj: Any = importlib.import_module(mod_name)
    except ImportError as exc:
        raise PluginConfigError(
            f"Failed to import module {mod_name!r} for plugin target {target!r}: {exc}"
        ) from exc
    for part in attr_path.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError as exc:
            raise PluginConfigError(
                f"Attribute {part!r} not found in {attr_path!r} for plugin target {target!r}: {exc}"
            ) from exc
    return obj


def _parse_env_specs(raw_env: str) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for entry in raw_env.split(","):
        item = entry.strip()
        if not item:
            raise PluginConfigError(
                f"Empty entry in {UTQ_ENCODER_PLUGINS_ENV}={raw_env!r}; expected name=module.path:attr"
            )
        if "=" not in item:
            raise PluginConfigError(
                f"Malformed entry {item!r} in {UTQ_ENCODER_PLUGINS_ENV}; expected name=module.path:attr"
            )
        raw_name, target = item.split("=", 1)
        name = validate_plugin_name(raw_name)
        if name == BUILTIN_ENCODER_NAME:
            raise PluginConfigError(
                f"{UTQ_ENCODER_PLUGINS_ENV} may not override reserved encoder {BUILTIN_ENCODER_NAME!r}"
            )
        if name in seen:
            raise PluginConfigError(f"Duplicate encoder name {name!r} in {UTQ_ENCODER_PLUGINS_ENV}")
        cleaned_target = target.strip()
        _validate_target(cleaned_target)
        seen.add(name)
        specs.append((name, cleaned_target))
    return specs


def _discover_registry() -> dict[str, tuple[str, Any]]:
    """Scan entry points and `UTQ_ENCODER_PLUGINS` metadata-first, failing on any duplicate/shadowing."""
    registry: dict[str, tuple[str, Any]] = {}
    for ep in _iter_group_entry_points(UTQ_ENCODER_ENTRYPOINT_GROUP):
        ep_name = validate_plugin_name(ep.name)
        if ep_name == BUILTIN_ENCODER_NAME:
            raise PluginConfigError(
                f"Entry point in group {UTQ_ENCODER_ENTRYPOINT_GROUP!r} may not shadow {BUILTIN_ENCODER_NAME!r}"
            )
        if ep_name in registry:
            raise PluginConfigError(
                f"Duplicate encoder plugin {ep_name!r} in entry_points group {UTQ_ENCODER_ENTRYPOINT_GROUP!r}"
            )
        registry[ep_name] = ("entry_point", ep)
    raw_env = env_str(UTQ_ENCODER_PLUGINS_ENV) or ""
    if raw_env:
        for name, target in _parse_env_specs(raw_env):
            if name in registry:
                raise PluginConfigError(
                    f"Encoder plugin {name!r} in {UTQ_ENCODER_PLUGINS_ENV} conflicts with an already registered plugin"
                )
            registry[name] = ("env", target)
    return registry


def _load_registry_entry(name: str, kind: str, payload: Any) -> EncoderPlugin:
    if kind == "entry_point":
        return _coerce_plugin(payload.load(), expected_name=name, source=f"entry_point:{payload.value}")
    return _coerce_plugin(_load_target_attr(payload), expected_name=name, source=f"env:{payload}")


def list_encoder_plugin_names() -> list[str]:
    """Return discovered encoder plugin names without importing third-party plugin modules."""
    registry = _discover_registry()
    return sorted([BUILTIN_ENCODER_NAME, *registry.keys()])


def list_encoder_plugins() -> dict[str, EncoderPlugin]:
    """Discover and instantiate all registered encoder plugins (entry points + `UTQ_ENCODER_PLUGINS`)."""
    registry = _discover_registry()
    plugins: dict[str, EncoderPlugin] = {BUILTIN_ENCODER_NAME: _BUILTIN_PLUGIN}
    for name in sorted(registry.keys()):
        kind, payload = registry[name]
        plugins[name] = _load_registry_entry(name, kind, payload)
    return plugins


def resolve_encoder_plugin(name: str) -> EncoderPlugin:
    """Resolve one encoder plugin by name without eagerly loading unrelated plugins."""
    cleaned = validate_plugin_name(name)
    registry = _discover_registry()
    if cleaned == BUILTIN_ENCODER_NAME:
        return _BUILTIN_PLUGIN
    if cleaned in registry:
        kind, payload = registry[cleaned]
        return _load_registry_entry(cleaned, kind, payload)
    available = ", ".join(sorted([BUILTIN_ENCODER_NAME, *registry.keys()]))
    raise PluginNotFoundError(
        f"Unknown encoder plugin {cleaned!r}. Available encoders: {available}"
    )


__all__ = [
    "BUILTIN_ENCODER_NAME",
    "UTQ_ENCODER_ENTRYPOINT_GROUP",
    "UTQ_ENCODER_PLUGINS_ENV",
    "EncoderPlugin",
    "PluginConfigError",
    "PluginNotFoundError",
    "list_encoder_plugin_names",
    "list_encoder_plugins",
    "parse_encoder_opts",
    "resolve_encoder_plugin",
    "validate_encoder_opts_mapping",
    "validate_plugin_name",
]
