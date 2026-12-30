# SPDX-License-Identifier: Apache-2.0
"""Lazy compatibility bridge to `utq.sequential` (standalone fallback before Track 2 merges)."""
from __future__ import annotations

import importlib
import importlib.util
import os
import resource
import shlex
import shutil
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..calibrate.discovery import (
    _discover_layer_moe_spec,
    _iter_layer_linear_groups,
    is_protected_hybrid_module,
)
from ..calibrate.stream import _capture_backbone_inputs

_ATTN_OUT_HKEYS: frozenset[str] = frozenset({"self_attn.o_proj", "self_attn.q_b_proj", "self_attn.kv_b_proj"})
_MLP_OUT_HKEYS: frozenset[str] = frozenset({
    "mlp.down",
    "mlp.shared_expert.down",
    "mlp.shared_experts.down",
    "ffn.shared_expert.down",
    "ffn.shared_experts.down",
})
_MLP_IN_HKEYS: frozenset[str] = frozenset({
    "mlp.gate_up",
    "mlp.shared_expert.gate_up",
    "mlp.shared_experts.gate_up",
    "ffn.shared_expert.gate_up",
    "ffn.shared_experts.gate_up",
})


def _try_import_sequential() -> Any | None:
    try:
        return importlib.import_module("utq.sequential")
    except ImportError:
        return None


@dataclass
class DualStreamDocState:
    """Per-doc paired clean & quantized hidden states plus retained per-layer call kwargs."""

    clean_hidden_cpu: Any
    quant_hidden_cpu: Any
    tensor_pool: dict[int, Any]
    layer_calls: dict[int, Any]


@dataclass(frozen=True)
class SequentialLinearTarget:
    """One linear projection target discovered for block-wise PV tuning."""

    full_prefix: str
    rel_name: str
    hessian_key: str
    sign_group: str
    stage: int
    module: Any
    subblock: str = "attn_in"


@dataclass(frozen=True)
class LayerSequentialTargets:
    """Ordered intra-layer dense/hybrid linears and optional MoE spec."""

    attn_in_linears: tuple[SequentialLinearTarget, ...]
    attn_out_linears: tuple[SequentialLinearTarget, ...]
    mlp_in_linears: tuple[SequentialLinearTarget, ...]
    mlp_out_linears: tuple[SequentialLinearTarget, ...]
    moe_spec: Any | None


def get_peak_rss_gib() -> float:
    """Return process peak resident set size (GiB)."""
    seq = _try_import_sequential()
    if seq is not None and hasattr(seq, "get_peak_rss_gib"):
        return float(seq.get_peak_rss_gib())
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(int(parts[1])) / (1024.0 * 1024.0)
    except OSError:
        pass
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / (1024.0**3) if sys.platform == "darwin" else ru / (1024.0**2)


def compute_stream_bytes_cpu(docs: Sequence[Any]) -> int:
    """Compute unique resident CPU bytes occupied by dual clean + student hidden-state tensors."""
    seq = _try_import_sequential()
    if seq is not None and hasattr(seq, "compute_stream_bytes_cpu"):
        return int(seq.compute_stream_bytes_cpu(docs))
    total = 0
    seen_storages: set[tuple[int, int]] = set()
    for doc in docs:
        for t in (doc.clean_hidden_cpu, doc.quant_hidden_cpu):
            if t is None or not (hasattr(t, "numel") and hasattr(t, "element_size")):
                continue
            untyped = getattr(t, "untyped_storage", None)
            if callable(untyped):
                stor = untyped()
                key = (int(stor.data_ptr()), int(stor.nbytes()))
                if key[0] != 0:
                    if key in seen_storages:
                        continue
                    seen_storages.add(key)
                    total += int(stor.nbytes())
                    continue
            total += int(t.numel()) * int(t.element_size())
    return total


def capture_dual_stream_docs(
    *,
    model: Any,
    layers_mod: Any,
    layer_pfx: str,
    max_stream_lid: int,
    cal_docs: Sequence[Any],
) -> list[Any]:
    """Capture paired clean/student initial hidden states and per-layer call kwargs."""
    seq = _try_import_sequential()
    if seq is not None and hasattr(seq, "capture_dual_stream_docs"):
        return list(
            seq.capture_dual_stream_docs(
                model=model,
                layers_mod=layers_mod,
                layer_pfx=layer_pfx,
                max_stream_lid=max_stream_lid,
                cal_docs=list(cal_docs),
            )
        )
    captured = _capture_backbone_inputs(
        model=model,
        layers_mod=layers_mod,
        layer_pfx=layer_pfx,
        max_stream_lid=max_stream_lid,
        cal_docs=list(cal_docs),
    )
    docs: list[DualStreamDocState] = []
    for cap in captured:
        h_cpu = cap.hidden_states_cpu.detach().cpu()
        docs.append(
            DualStreamDocState(
                clean_hidden_cpu=h_cpu,
                quant_hidden_cpu=h_cpu.clone(),
                tensor_pool=dict(cap.tensor_pool),
                layer_calls=dict(cap.layer_calls),
            )
        )
    return docs


def discover_sequential_layer_targets(
    layer_mod: Any,
    layer_pfx: str,
    *,
    sign_seed_mode: str = "preserve",
    exclude_proj: tuple[str, ...] = (),
) -> Any:
    """Discover ordered dense/hybrid linears and optional MoE spec for one decoder layer."""
    seq = _try_import_sequential()
    if seq is not None and hasattr(seq, "discover_sequential_layer_targets"):
        return seq.discover_sequential_layer_targets(
            layer_mod, layer_pfx, sign_seed_mode=sign_seed_mode, exclude_proj=exclude_proj
        )
    mspec = _discover_layer_moe_spec(layer_mod, layer_pfx)
    raw_excl = tuple(dict.fromkeys((*exclude_proj, "linear_attn.out_proj")))
    raw_linears = _iter_layer_linear_groups(
        layer_mod, layer_pfx, allow_moe=(mspec is not None), allow_empty=(mspec is not None), exclude_proj=raw_excl
    )
    pfx_dot = f"{layer_pfx}."
    buckets: dict[str, list[SequentialLinearTarget]] = {
        "attn_in": [],
        "attn_out": [],
        "mlp_in": [],
        "mlp_out": [],
    }
    for full_pfx, hkey, _orig_su, mod in raw_linears:
        rel = full_pfx[len(pfx_dot) :] if full_pfx.startswith(pfx_dot) else full_pfx
        if rel == "linear_attn.out_proj" or rel.endswith(".linear_attn.out_proj") or is_protected_hybrid_module(rel):
            continue
        if hkey in _ATTN_OUT_HKEYS:
            subblock, stage = "attn_out", 1
        elif hkey in _MLP_OUT_HKEYS:
            subblock, stage = "mlp_out", 1
        elif hkey in _MLP_IN_HKEYS or rel.startswith(("mlp.", "ffn.")):
            subblock, stage = "mlp_in", 0
        else:
            subblock, stage = "attn_in", 0
        buckets[subblock].append(
            SequentialLinearTarget(
                full_prefix=full_pfx,
                rel_name=rel,
                hessian_key=hkey,
                sign_group=hkey,
                stage=stage,
                module=mod,
                subblock=subblock,
            )
        )
    return LayerSequentialTargets(
        attn_in_linears=tuple(buckets["attn_in"]),
        attn_out_linears=tuple(buckets["attn_out"]),
        mlp_in_linears=tuple(buckets["mlp_in"]),
        mlp_out_linears=tuple(buckets["mlp_out"]),
        moe_spec=mspec,
    )


def swap_layer_weights_inplace(
    layer_mod: Any,
    weight_map: Mapping[str, Any],
    *,
    layer_pfx: str = "",
) -> dict[str, Any]:
    """Transactionally swap matching layer weights in-place and return saved CPU snapshots."""
    seq = _try_import_sequential()
    if seq is not None and hasattr(seq, "swap_layer_weights_inplace"):
        return dict(seq.swap_layer_weights_inplace(layer_mod, weight_map, layer_pfx=layer_pfx))
    import torch

    param_map = dict(layer_mod.named_parameters())
    ops: list[tuple[str, Any, slice | None, Any]] = []
    for raw_key, new_val in weight_map.items():
        key_s = str(raw_key)
        rel = key_s[len(layer_pfx) + 1 :] if (layer_pfx and key_s.startswith(f"{layer_pfx}.")) else key_s
        if rel in param_map:
            ops.append((rel, param_map[rel], None, new_val.detach()))
        elif f"{rel}.weight" in param_map:
            ops.append((f"{rel}.weight", param_map[f"{rel}.weight"], None, new_val.detach()))
        elif "." in rel:
            parent, leaf = rel.rsplit(".", 1)
            if leaf in ("gate_proj", "up_proj", "w1", "w3"):
                gu_c = f"{parent}.gate_up_proj"
                gu_pn = gu_c if gu_c in param_map else (f"{gu_c}.weight" if f"{gu_c}.weight" in param_map else None)
                if gu_pn is not None:
                    p = param_map[gu_pn]
                    inter = int(p.shape[1]) // 2
                    sl = slice(0, inter) if leaf in ("gate_proj", "w1") else slice(inter, 2 * inter)
                    ops.append((gu_pn, p, sl, new_val.detach()))
                    continue
            if leaf in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3") and f"{parent}.0.{leaf}.weight" in param_map:
                t_all = new_val.detach()
                for e_i in range(int(t_all.shape[0])):
                    ep = f"{parent}.{e_i}.{leaf}.weight"
                    ops.append((ep, param_map[ep], None, t_all[e_i]))
                continue
            raise KeyError(f"Cannot resolve layer weight target {raw_key!r} (rel={rel!r})")
        else:
            raise KeyError(f"Cannot resolve layer weight target {raw_key!r} (rel={rel!r})")

    saved: dict[str, Any] = {}
    with torch.no_grad():
        for pname, p, sl, src in ops:
            if pname not in saved:
                saved[pname] = p.detach().cpu().clone()
            dst = p[:, sl, :] if sl is not None else p
            if tuple(src.shape) != tuple(dst.shape):
                raise ValueError(f"Weight swap shape mismatch for {pname!r}: {tuple(src.shape)} != {tuple(dst.shape)}")
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
    return saved


def restore_layer_weights_inplace(layer_mod: Any, saved_snapshots: Mapping[str, Any]) -> None:
    """Restore saved CPU parameter snapshots back into `layer_mod` in-place."""
    seq = _try_import_sequential()
    if seq is not None and hasattr(seq, "restore_layer_weights_inplace"):
        seq.restore_layer_weights_inplace(layer_mod, saved_snapshots)
        return
    import torch

    param_map = dict(layer_mod.named_parameters())
    with torch.no_grad():
        for pname, snap in saved_snapshots.items():
            if pname in param_map:
                p = param_map[pname]
                p.copy_(snap.to(device=p.device, dtype=p.dtype))


def _safe_find_spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _has_triton_c_compiler() -> bool:
    raw_cc = os.environ.get("CC", "").strip()
    if raw_cc:
        try:
            head = shlex.split(raw_cc)[0]
        except ValueError:
            head = raw_cc
        if head and ((os.path.isfile(head) and os.access(head, os.X_OK)) or shutil.which(head)):
            return True
    return any(shutil.which(c) is not None for c in ("gcc", "clang", "cc"))


def detect_fast_gdn_kernels() -> dict[str, bool]:
    """Auto-detect optional fast Gated DeltaNet kernels (`causal_conv1d`, `fla.ops`, `einops`, C compiler)."""
    fla_ok = _safe_find_spec("fla.ops.gated_delta_rule") and _safe_find_spec("einops")
    cc_ok = _has_triton_c_compiler()
    return {
        "causal_conv1d": _safe_find_spec("causal_conv1d"),
        "fla": fla_ok,
        "triton_c_compiler": cc_ok,
        "fla_ready": bool(fla_ok and cc_ok),
    }


def clamp_micro_batch_for_vram(
    requested: int,
    *,
    target_vram_ceiling_gib: float,
    device: Any,
    est_bytes_per_doc: int = 0,
) -> int:
    """Auto-clamp `micro_batch_size` to available CUDA VRAM headroom (pure heuristic on CPU/MPS)."""
    req = max(1, int(requested))
    try:
        import torch

        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return req
        free_b, total_b = torch.cuda.mem_get_info(dev)
        ceiling_b = int(float(target_vram_ceiling_gib) * (1024.0**3))
        allocated_b = int(torch.cuda.memory_allocated(dev))
        headroom_b = min(int(free_b), max(0, min(ceiling_b, int(total_b)) - allocated_b))
        # Reserve 20% safety buffer and at least 1 GiB per extra concurrent doc when unmeasured.
        per_doc = max(int(est_bytes_per_doc), 1024**3)
        usable = int(headroom_b * 0.80)
        if usable <= 0:
            return 1
        return max(1, min(req, usable // per_doc))
    except Exception:
        return req


__all__ = [
    "DualStreamDocState",
    "LayerSequentialTargets",
    "SequentialLinearTarget",
    "capture_dual_stream_docs",
    "clamp_micro_batch_for_vram",
    "compute_stream_bytes_cpu",
    "detect_fast_gdn_kernels",
    "discover_sequential_layer_targets",
    "get_peak_rss_gib",
    "restore_layer_weights_inplace",
    "swap_layer_weights_inplace",
]
