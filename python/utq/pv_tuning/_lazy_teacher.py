# SPDX-License-Identifier: Apache-2.0
"""Lazy safetensors decoder-layer loader, zero-copy BF16 PLE memmap, and fast grouped MoE forward."""
from __future__ import annotations

import gc
import inspect
import json
import pathlib
import re
import types
from typing import Any

from .._core.model_specs import is_visual_key, read_config_tie_word_embeddings
from .._core.paths import read_safetensors_header, require_safe_rel_path
from ..calibrate.data import _load_hf_config_with_fallback
from ..calibrate.stream import _extract_cpu_only_suffixes, _path_matches_suffix
from ..hf.skeleton import (
    _SHARDED_WEIGHT_RX,
    _build_empty_skeleton,
    _get_submodule,
    _materialize_meta_buffers,
    _set_param_or_buffer,
    _set_submodule,
)
from ..pack import is_ple_ngram_tensor_key

_PLE_SHARD_RX = re.compile(r"^(.+\.ngram_embedding)\.shard_(\d+)\.weight$")
_LAZY_LAYER_KEY_RX = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.")
_SHARED_MEMMAP_PLE_CLS: type | None = None


def _fast_grouped_moe_forward(self: Any, hidden_states: Any, top_k_index: Any, top_k_weights: Any) -> Any:
    """Deterministic vectorized grouped-MM MoE forward (sorted `F.linear` fallback)."""
    import torch
    import torch.nn.functional as F

    if int(hidden_states.shape[0]) == 0:
        return torch.zeros_like(hidden_states)

    t_dim, h_dim = int(hidden_states.shape[0]), int(hidden_states.shape[-1])
    e_dim = int(self.num_experts)
    k_dim = int(top_k_index.shape[-1])
    flat_e = top_k_index.reshape(-1)
    flat_w = top_k_weights.reshape(-1)
    valid_mask = (flat_e >= 0) & (flat_e < e_dim)
    all_valid = bool(valid_mask.all().item())
    if not all_valid:
        valid_pos = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
        if int(valid_pos.numel()) == 0:
            return torch.zeros_like(hidden_states)
        flat_e = flat_e.index_select(0, valid_pos)
        flat_w = flat_w.index_select(0, valid_pos)
        orig_tok_pos: Any | None = valid_pos // k_dim
    else:
        valid_pos, orig_tok_pos = None, None

    order = torch.argsort(flat_e, stable=True)
    tok_idx = (order // k_dim) if orig_tok_pos is None else orig_tok_pos.index_select(0, order)
    x_s = hidden_states.index_select(0, tok_idx).contiguous()
    w_s = flat_w.index_select(0, order).unsqueeze(-1)
    cnt_src = flat_e.detach().cpu() if getattr(flat_e.device, "type", "") == "mps" else flat_e
    counts = torch.bincount(cnt_src, minlength=e_dim)
    gu_w, dn_w = self.gate_up_proj, self.down_proj

    y_s: Any | None = None
    if hasattr(torch, "_grouped_mm") and x_s.dtype == gu_w.dtype:
        try:
            offs = counts.cumsum(0).to(device=hidden_states.device, dtype=torch.int32)
            gate, up = torch._grouped_mm(x_s, gu_w.transpose(-1, -2), offs=offs).chunk(2, dim=-1)
            act = (self.act_fn(gate) * up).to(dtype=dn_w.dtype).contiguous()
            y_s = (torch._grouped_mm(act, dn_w.transpose(-1, -2), offs=offs) * w_s).to(dtype=hidden_states.dtype)
        except (RuntimeError, NotImplementedError, AttributeError):
            y_s = None

    if y_s is None:
        counts_list = counts.detach().cpu().tolist()
        if torch.is_grad_enabled():
            y_chunks: list[Any] = []
            off = 0
            for e_i, cnt in enumerate(counts_list):
                if cnt <= 0:
                    continue
                gate, up = F.linear(x_s[off : off + cnt], gu_w[e_i]).chunk(2, dim=-1)
                y_chunks.append((F.linear(self.act_fn(gate) * up, dn_w[e_i]) * w_s[off : off + cnt]).to(dtype=hidden_states.dtype))
                off += cnt
            y_s = torch.cat(y_chunks, dim=0) if y_chunks else hidden_states.new_zeros((int(x_s.shape[0]), h_dim))
        else:
            y_s = torch.empty((int(x_s.shape[0]), h_dim), dtype=hidden_states.dtype, device=hidden_states.device)
            off = 0
            for e_i, cnt in enumerate(counts_list):
                if cnt <= 0:
                    continue
                gate, up = F.linear(x_s[off : off + cnt], gu_w[e_i]).chunk(2, dim=-1)
                y_s[off : off + cnt] = (F.linear(self.act_fn(gate) * up, dn_w[e_i]) * w_s[off : off + cnt]).to(dtype=y_s.dtype)
                off += cnt

    if all_valid:
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(int(order.numel()), device=order.device, dtype=order.dtype)
        y_tk = y_s.index_select(0, inv_order).reshape(t_dim, k_dim, h_dim)
    else:
        assert valid_pos is not None
        slot_buf = torch.zeros((t_dim * k_dim, h_dim), dtype=y_s.dtype, device=y_s.device)
        slot_buf[valid_pos.index_select(0, order)] = y_s
        y_tk = slot_buf.reshape(t_dim, k_dim, h_dim)
    return y_tk.float().sum(dim=1).to(dtype=hidden_states.dtype)


def _has_compatible_grouped_moe_signature(mod: Any) -> bool:
    fwd = getattr(mod, "forward", None)
    if not callable(fwd):
        return False
    try:
        params = tuple(inspect.signature(fwd).parameters.keys())
    except (TypeError, ValueError):
        return False
    return params == ("hidden_states", "top_k_index", "top_k_weights")


def install_fast_grouped_moe_forward(model: Any) -> int:
    """Bind vectorized `_fast_grouped_moe_forward` onto verified stacked 3D MoE expert submodules."""
    patched = 0
    for mod in model.modules():
        gu = getattr(mod, "gate_up_proj", None)
        dn = getattr(mod, "down_proj", None)
        if (
            (
                type(mod).__name__ == "Qwen3_5MoeExperts"
                or (hasattr(mod, "num_experts") and callable(getattr(mod, "act_fn", None)))
            )
            and gu is not None
            and dn is not None
            and getattr(gu, "ndim", 0) == 3
            and getattr(dn, "ndim", 0) == 3
            and _has_compatible_grouped_moe_signature(mod)
        ):
            mod.forward = types.MethodType(_fast_grouped_moe_forward, mod)
            patched += 1
    return patched


def _discover_ple_ngram_shards(base_model_dir: pathlib.Path) -> list[tuple[int, str, pathlib.Path]]:
    found: list[tuple[int, str, pathlib.Path]] = []
    idx_p = base_model_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
        for k, sname in wmap.items():
            if (m := _PLE_SHARD_RX.match(str(k))) is not None:
                found.append((int(m.group(2)), str(k), require_safe_rel_path(base_model_dir, str(sname), "weight_map")))
    else:
        for sp in sorted(base_model_dir.glob("*.safetensors")):
            hdr, _, _ = read_safetensors_header(sp)
            for k in hdr:
                if k != "__metadata__" and (m := _PLE_SHARD_RX.match(str(k))) is not None:
                    found.append((int(m.group(2)), str(k), sp))
    found.sort(key=lambda item: item[0])
    if not found:
        raise FileNotFoundError(f"No sharded BF16 PLE tensors found in {base_model_dir}")
    if [idx for idx, _, _ in found] != list(range(len(found))):
        raise ValueError(f"Non-contiguous PLE shard indices in {base_model_dir}")
    return found


def _get_shared_memmap_ple_class() -> type:
    global _SHARED_MEMMAP_PLE_CLS
    if _SHARED_MEMMAP_PLE_CLS is not None:
        return _SHARED_MEMMAP_PLE_CLS
    import numpy as np
    import torch
    import torch.nn as nn

    dt_map: dict[str, tuple[Any, Any]] = {
        "BF16": (np.uint16, torch.bfloat16),
        "F16": (np.float16, torch.float16),
        "F32": (np.float32, torch.float32),
    }

    class _SharedMemmapBF16PLE(nn.Module):
        def __init__(self, base_model_dir: str | pathlib.Path, *, padding_idx: int | None = None) -> None:
            super().__init__()
            self.base_model_dir = pathlib.Path(base_model_dir)
            self.padding_idx = padding_idx
            self.active_ple_dtype = self._ple_dtype = "bfloat16"
            entries = _discover_ple_ngram_shards(self.base_model_dir)
            parsed: dict[pathlib.Path, tuple[dict[str, Any], int]] = {}
            self._memmaps: list[tuple[Any, Any]] = []
            self._cum_starts: list[int] = []
            self._cum_ends: list[int] = []
            offset, emb_dim = 0, None
            for _si, key, spath in entries:
                if spath not in parsed:
                    hdr, dstart, _fs = read_safetensors_header(spath)
                    parsed[spath] = (hdr, int(dstart))
                hdr, dstart = parsed[spath]
                info = hdr[key]
                dt_s = str(info["dtype"])
                if dt_s not in dt_map:
                    raise ValueError(f"Unsupported PLE shard dtype {dt_s!r} on {key!r}")
                np_dt, torch_dt = dt_map[dt_s]
                sh = tuple(int(d) for d in info["shape"])
                if len(sh) != 2 or (emb_dim is not None and sh[1] != emb_dim):
                    raise ValueError(f"Invalid PLE shard shape {sh} on {key!r}")
                emb_dim = sh[1]
                off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if off1 - off0 != sh[0] * sh[1] * np.dtype(np_dt).itemsize:
                    raise ValueError(f"PLE shard byte length mismatch on {key!r}")
                self._memmaps.append((np.memmap(str(spath), dtype=np_dt, mode="r", offset=dstart + off0, shape=sh), torch_dt))
                self._cum_starts.append(offset)
                offset += sh[0]
                self._cum_ends.append(offset)
            self.num_embeddings = int(offset)
            self.embedding_dim = int(emb_dim or 0)
            self._cum_ends_cpu = torch.tensor(self._cum_ends, dtype=torch.long, device="cpu")
            self._cache_ids_cpu: Any | None = None
            self._cache_rows_cpu: Any | None = None
            self.register_buffer("weight", torch.empty((1,), dtype=torch.bfloat16, device="cpu"), persistent=False)

        def _apply(self, fn: Any, recurse: bool = True) -> Any:
            return self

        def _gather_rows_memmap(self, uniq_ids: Any) -> Any:
            shard_ids = torch.searchsorted(self._cum_ends_cpu, uniq_ids, right=True)
            uniq_out = torch.empty((int(uniq_ids.numel()), self.embedding_dim), dtype=torch.bfloat16, device="cpu")
            uniq_shards, shard_counts = torch.unique_consecutive(shard_ids, return_counts=True)
            pos = 0
            for si, cnt in zip(uniq_shards.tolist(), shard_counts.tolist()):
                local_idx = (uniq_ids[pos : pos + cnt] - self._cum_starts[si]).numpy()
                mm, torch_dt = self._memmaps[si]
                rows = torch.from_numpy(np.ascontiguousarray(mm[local_idx]))
                rows = rows.view(torch.bfloat16) if torch_dt == torch.bfloat16 else rows.to(dtype=torch.bfloat16)
                uniq_out[pos : pos + cnt].copy_(rows)
                pos += cnt
            return uniq_out

        def warm_id_cache(self, id_tensors: Any, *, max_rows: int = 524288) -> int:
            with torch.no_grad():
                flats = [t.detach().to(device="cpu", dtype=torch.long).reshape(-1) for t in id_tensors if t is not None and t.numel() > 0]
                if not flats:
                    return 0
                uniq_ids = torch.unique(torch.cat(flats, dim=0), sorted=True)
                n_u = int(uniq_ids.numel())
                if n_u == 0 or n_u > int(max_rows):
                    return 0
                if int(uniq_ids[0].item()) < 0 or int(uniq_ids[-1].item()) >= self.num_embeddings:
                    raise IndexError(f"SharedMemmapBF16PLE token id out of range [0, {self.num_embeddings})")
                self._cache_ids_cpu = uniq_ids.contiguous()
                self._cache_rows_cpu = self._gather_rows_memmap(self._cache_ids_cpu).contiguous()
                return n_u

        def close(self) -> None:
            self._cache_ids_cpu = None
            self._cache_rows_cpu = None
            for mm, _tdt in self._memmaps:
                if (m := getattr(mm, "_mmap", None)) is not None:
                    try:
                        m.close()
                    except Exception:
                        pass
            self._memmaps.clear()

        def forward(self, input_ids: Any) -> Any:
            with torch.no_grad():
                orig_shape = tuple(int(d) for d in input_ids.shape)
                out_dev = input_ids.device
                flat_ids = input_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
                if flat_ids.numel() == 0:
                    return torch.empty((*orig_shape, self.embedding_dim), dtype=torch.bfloat16, device=out_dev)
                uniq_ids, inv = torch.unique(flat_ids, sorted=True, return_inverse=True)
                uniq_np = uniq_ids.numpy()
                if int(uniq_np[0]) < 0 or int(uniq_np[-1]) >= self.num_embeddings:
                    raise IndexError(f"SharedMemmapBF16PLE token id out of range [0, {self.num_embeddings})")
                c_ids, c_rows = self._cache_ids_cpu, self._cache_rows_cpu
                uniq_out = None
                if c_ids is not None and c_rows is not None and int(c_ids.numel()) > 0:
                    n_c = int(c_ids.numel())
                    pos = torch.searchsorted(c_ids, uniq_ids)
                    if bool(((pos < n_c) & (c_ids[pos.clamp_max(n_c - 1)] == uniq_ids)).all()):
                        uniq_out = c_rows.index_select(0, pos)
                if uniq_out is None:
                    uniq_out = self._gather_rows_memmap(uniq_ids)
                out = uniq_out.index_select(0, inv).reshape(*orig_shape, self.embedding_dim)
                return out.to(device=out_dev, dtype=torch.bfloat16)

    _SharedMemmapBF16PLE.__name__ = _SharedMemmapBF16PLE.__qualname__ = "SharedMemmapBF16PLE"
    _SHARED_MEMMAP_PLE_CLS = _SharedMemmapBF16PLE
    return _SharedMemmapBF16PLE


def install_shared_memmap_bf16_ple(model: Any, base_model_dir: str | pathlib.Path) -> tuple[Any | None, list[str]]:
    targets = [
        (name, getattr(mod, "padding_idx", None))
        for name, mod in model.named_modules()
        if name.endswith(".ngram_embedding") or name == "ngram_embedding"
    ]
    if not targets:
        return None, []
    shared = _get_shared_memmap_ple_class()(base_model_dir, padding_idx=targets[0][1])
    replaced: list[str] = []
    for path, _pad_idx in targets:
        _set_submodule(model, path, shared)
        replaced.append(path)
    gc.collect()
    return shared, replaced


class LazyLayerWeightLoader:
    """Stream one BF16 decoder layer at a time from safetensors shards and evict back to `meta`."""

    def __init__(
        self,
        *,
        model: Any,
        per_layer_keys: dict[int, list[tuple[str, str, pathlib.Path]]],
        per_layer_sharded: dict[int, dict[str, list[tuple[int, str, pathlib.Path]]]],
        is_text_only: bool,
        map_name_fn: Any,
        cpu_only_suffixes: tuple[str, ...] = (),
        shared_param_ids: set[int] | None = None,
    ) -> None:
        self.model = model
        self.per_layer_keys = per_layer_keys
        self.per_layer_sharded = per_layer_sharded
        self.is_text_only = bool(is_text_only)
        self._map_name = map_name_fn
        self._cpu_only_suffixes = cpu_only_suffixes
        self._shared_pids = set(shared_param_ids or ())

    def materialize_layer(self, lid: int, layer_mod: Any, *, device: Any = "cpu") -> int:
        import torch
        from safetensors import safe_open

        tgt_dev = torch.device(device)
        loaded_bytes = 0
        by_shard: dict[pathlib.Path, list[tuple[str, str]]] = {}
        for k, mapped, spath in self.per_layer_keys.get(int(lid), ()):
            by_shard.setdefault(spath, []).append((k, mapped))
        with torch.no_grad():
            for spath, items in sorted(by_shard.items()):
                with safe_open(str(spath), framework="pt", device="cpu") as fh:
                    for k, mapped in items:
                        t = fh.get_tensor(k)
                        dt_t = torch.bfloat16 if (t.is_floating_point() and t.dtype != torch.float32) else t.dtype
                        t_out = t.to(device=tgt_dev, dtype=dt_t)
                        if not _set_param_or_buffer(self.model, mapped, t_out):
                            if (self.is_text_only and is_visual_key(k)) or k.startswith("mtp."):
                                continue
                            raise KeyError(f"Unresolved lazy BF16 tensor {k!r} on layer {lid}")
                        loaded_bytes += int(t_out.numel()) * int(t_out.element_size())
            for stem, entries in self.per_layer_sharded.get(int(lid), {}).items():
                mapped_full = self._map_name(f"{stem}.weight")
                parts = mapped_full.split(".")
                parent = _get_submodule(self.model, ".".join(parts[:-1])) if len(parts) > 1 else self.model
                if parent is None or getattr(parent, "_parameters", {}).get(parts[-1]) is None:
                    if (self.is_text_only and is_visual_key(stem)) or stem.startswith("mtp."):
                        continue
                    raise KeyError(f"Unresolved lazy sharded BF16 tensor {stem!r}")
                chunks = []
                for _si, skey, spath in sorted(entries, key=lambda x: x[0]):
                    with safe_open(str(spath), framework="pt", device="cpu") as fh:
                        chunks.append(fh.get_tensor(skey).to(dtype=torch.bfloat16))
                full_t = torch.cat(chunks, dim=0).to(device=tgt_dev)
                _set_param_or_buffer(self.model, mapped_full, full_t)
                loaded_bytes += int(full_t.numel()) * int(full_t.element_size())
        if any(b.device.type == "meta" for _n, b in layer_mod.named_buffers()):
            _materialize_meta_buffers(layer_mod, tgt_dev)
        rem = [n for n, p in layer_mod.named_parameters() if p.device.type == "meta"] + [
            n for n, b in layer_mod.named_buffers() if b.device.type == "meta"
        ]
        if rem:
            raise RuntimeError(f"Unresolved meta tensors after lazy load of layer {lid}: {rem[:5]}")
        return loaded_bytes

    def evict_layer(self, lid: int, layer_mod: Any) -> None:
        import torch
        import torch.nn as nn

        with torch.no_grad():
            for rel_m, submod in layer_mod.named_modules():
                mf = f"layers.{lid}.{rel_m}" if rel_m else f"layers.{lid}"
                if self._cpu_only_suffixes and _path_matches_suffix(mf, self._cpu_only_suffixes):
                    continue
                for pn, p in list(submod._parameters.items()):
                    if p is None or p.device.type == "meta" or id(p) in self._shared_pids:
                        continue
                    if self._cpu_only_suffixes and _path_matches_suffix(f"{mf}.{pn}", self._cpu_only_suffixes):
                        continue
                    submod._parameters[pn] = nn.Parameter(
                        torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False
                    )


def load_bf16_model_lazy(
    base_model_dir: str | pathlib.Path,
    *,
    device: str = "cpu",
    trust_remote_code: bool = False,
    lazy_layers: bool = True,
) -> tuple[Any, Any, Any | None]:
    """Load local BF16 safetensors model with zero-copy memmap PLE and lazy per-layer streaming."""
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer

    mdir = pathlib.Path(base_model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=trust_remote_code)
    hf_cfg, _used_fb = _load_hf_config_with_fallback(mdir, trust_remote_code=trust_remote_code)

    idx_p = mdir / "model.safetensors.index.json"
    shard_to_keys: dict[pathlib.Path, list[str]] = {}
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
        for k, sname in wmap.items():
            shard_to_keys.setdefault(require_safe_rel_path(mdir, str(sname), "weight_map"), []).append(str(k))
    else:
        for sp in sorted(mdir.glob("*.safetensors")):
            with safe_open(str(sp), framework="pt", device="cpu") as fh:
                shard_to_keys[sp] = list(fh.keys())

    all_keys = [k for ks in shard_to_keys.values() for k in ks]
    has_visual = any(is_visual_key(k) for k in all_keys)
    prefer_causal_lm = any("ConditionalGeneration" in a for a in (getattr(hf_cfg, "architectures", []) or [])) and not has_visual
    model = _build_empty_skeleton(hf_cfg, prefer_causal_lm=prefer_causal_lm, trust_remote_code=trust_remote_code, local_files_only=True)
    is_text_only = prefer_causal_lm or (not has_visual and _get_submodule(model, "visual") is None and _get_submodule(model, "model.visual") is None)
    strip_lm_prefix = (
        any(k.startswith("model.language_model.") for k in all_keys)
        and _get_submodule(model, "model.language_model") is None
        and _get_submodule(model, "model") is not None
    )

    def _map_name(name: str) -> str:
        return ("model." + name[len("model.language_model.") :]) if (strip_lm_prefix and name.startswith("model.language_model.")) else name

    has_ple_shards = any(_PLE_SHARD_RX.match(k) for k in all_keys)
    ple_mod, _rep = install_shared_memmap_bf16_ple(model, mdir) if has_ple_shards else (None, [])

    tgt_dev = torch.device(device)
    sharded_non_ple: dict[str, list[tuple[int, str, pathlib.Path]]] = {}
    lazy_keys: dict[int, list[tuple[str, str, pathlib.Path]]] = {}
    lazy_sharded: dict[int, dict[str, list[tuple[int, str, pathlib.Path]]]] = {}
    lazy_mapped: set[str] = set()
    with torch.no_grad():
        for spath, keys in sorted(shard_to_keys.items()):
            with safe_open(str(spath), framework="pt", device="cpu") as fh:
                for k in keys:
                    if has_ple_shards and is_ple_ngram_tensor_key(k):
                        continue
                    if (m_sh := _SHARDED_WEIGHT_RX.match(k)) is not None:
                        stem = m_sh.group(1)
                        mapped_stem = _map_name(f"{stem}.weight")
                        if lazy_layers and (m_lid := _LAZY_LAYER_KEY_RX.match(mapped_stem)) is not None:
                            lazy_sharded.setdefault(int(m_lid.group(1)), {}).setdefault(stem, []).append((int(m_sh.group(2)), k, spath))
                            lazy_mapped.add(mapped_stem)
                            continue
                        sharded_non_ple.setdefault(stem, []).append((int(m_sh.group(2)), k, spath))
                        continue
                    mapped = _map_name(k)
                    if lazy_layers and (m_lid := _LAZY_LAYER_KEY_RX.match(mapped)) is not None:
                        if not ((is_text_only and is_visual_key(k)) or k.startswith("mtp.")):
                            lazy_keys.setdefault(int(m_lid.group(1)), []).append((k, mapped, spath))
                            lazy_mapped.add(mapped)
                        continue
                    t = fh.get_tensor(k)
                    dt_t = torch.bfloat16 if (t.is_floating_point() and t.dtype != torch.float32) else t.dtype
                    if not _set_param_or_buffer(model, mapped, t.to(device=tgt_dev, dtype=dt_t)):
                        if (is_text_only and is_visual_key(k)) or k.startswith("mtp."):
                            continue
                        raise KeyError(f"Unresolved BF16 tensor {k!r} on model skeleton")
        for stem, entries in sharded_non_ple.items():
            mapped_full = _map_name(f"{stem}.weight")
            parts = mapped_full.split(".")
            parent = _get_submodule(model, ".".join(parts[:-1])) if len(parts) > 1 else model
            if parent is None or getattr(parent, "_parameters", {}).get(parts[-1]) is None:
                if (is_text_only and is_visual_key(stem)) or stem.startswith("mtp."):
                    continue
                raise KeyError(f"Unresolved sharded BF16 tensor {stem!r}")
            chunks = []
            for _si, skey, spath in sorted(entries, key=lambda x: x[0]):
                with safe_open(str(spath), framework="pt", device="cpu") as fh:
                    chunks.append(fh.get_tensor(skey).to(dtype=torch.bfloat16))
            _set_param_or_buffer(model, mapped_full, torch.cat(chunks, dim=0).to(device=tgt_dev))

    _materialize_meta_buffers(model, tgt_dev)
    tied_flag, _ = read_config_tie_word_embeddings(hf_cfg)
    if tied_flag or bool(getattr(hf_cfg, "tie_word_embeddings", False)):
        tie_fn = getattr(model, "tie_weights", None)
        if callable(tie_fn):
            tie_fn()
        in_emb = getattr(model, "get_input_embeddings", lambda: None)()
        out_emb = getattr(model, "get_output_embeddings", lambda: None)()
        in_w = getattr(in_emb, "weight", None)
        out_w = getattr(out_emb, "weight", None)
        if (
            in_w is not None
            and out_w is not None
            and getattr(out_w, "device", None) is not None
            and out_w.device.type == "meta"
            and in_w.device.type != "meta"
            and tuple(in_w.shape) == tuple(out_w.shape)
        ):
            out_emb.weight = in_w
    rem_meta = [n for n, p in model.named_parameters() if p.device.type == "meta" and n not in lazy_mapped] + [
        n for n, b in model.named_buffers() if b.device.type == "meta" and n not in lazy_mapped
    ]
    if rem_meta:
        raise RuntimeError(f"Unresolved meta tensors after lazy BF16 load ({len(rem_meta)}): {rem_meta[:5]}")
    if lazy_layers:
        if not lazy_mapped:
            raise RuntimeError("lazy_layers=True matched zero decoder-layer tensors")
        cpu_only_sfx = _extract_cpu_only_suffixes(model)
        shared_pids: set[int] = set()
        if ple_mod is not None:
            shared_pids.update(id(p) for p in ple_mod.parameters())
        model._utq_lazy_layer_loader = LazyLayerWeightLoader(
            model=model, per_layer_keys=lazy_keys, per_layer_sharded=lazy_sharded,
            is_text_only=is_text_only, map_name_fn=_map_name,
            cpu_only_suffixes=cpu_only_sfx, shared_param_ids=shared_pids,
        )
    install_fast_grouped_moe_forward(model)
    model.eval()
    return tokenizer, model, ple_mod


__all__ = [
    "LazyLayerWeightLoader",
    "install_fast_grouped_moe_forward",
    "install_shared_memmap_bf16_ple",
    "load_bf16_model_lazy",
]
