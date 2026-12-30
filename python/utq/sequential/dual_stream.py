# SPDX-License-Identifier: Apache-2.0
"""1-layer-per-wave dual-stream runner (clean BF16 + quantized student) with transactional swaps and zero `setattr`."""
from __future__ import annotations

import gc
import resource
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

from utq.calibrate.stream import (
    _capture_backbone_inputs,
    _extract_cpu_only_suffixes,
    _maybe_empty_cuda_cache,
    _move_module_respecting_cpu_only,
    _move_optional_module,
)
from utq.encode.aux_quant_np import dequantize_int8_gs64_np, quantize_int8_gs64_np
from utq.pack.aux_quant import is_int8_gs64_candidate
from .batching import forward_one_stream_pass
from .config import SequentialConfig, assert_legacy_reuse_disabled
from .engine import (
    normalize_weight_key,
    restore_layer_weights_inplace,
    swap_layer_weights_inplace,
    transactional_weight_swap,
)
from .hooks import LayerSequentialTargets, capture_linear_and_moe_pass, capture_stage_linear_inputs
from .progress import SequentialProgressReporter, deterministic_execution


@dataclass
class DualStreamDocState:
    """Per-doc paired clean & quantized hidden states plus retained per-layer call kwargs."""

    clean_hidden_cpu: Any
    quant_hidden_cpu: Any
    tensor_pool: dict[int, Any]
    layer_calls: dict[int, Any]


def get_peak_rss_gib() -> float:
    """Return process peak resident set size (GiB) from `/proc/self/status` or `resource.getrusage`."""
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


def compute_stream_bytes_cpu(docs: Sequence[DualStreamDocState]) -> int:
    """Compute unique resident CPU bytes occupied by dual clean + student hidden-state tensors."""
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


def roundtrip_int8_gs64_tensor(weight_tensor: Any) -> Any:
    """Apply exact `utq.index.aux_repack` group-64 INT8 + FP16-scale round-trip to a 2D weight tensor."""
    import numpy as np
    import torch

    with torch.no_grad():
        w_cpu = weight_tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        q_bytes, s_bytes, q_sh, s_sh = quantize_int8_gs64_np(w_cpu.numpy())
        q_arr = np.frombuffer(q_bytes, dtype=np.int8).reshape(q_sh)
        s_arr = np.frombuffer(s_bytes, dtype="<f2").reshape(s_sh)
        dq_f32 = dequantize_int8_gs64_np(q_arr, s_arr)
        return torch.from_numpy(np.ascontiguousarray(dq_f32)).to(
            device=weight_tensor.device, dtype=weight_tensor.dtype
        )


def collect_int8_aux_student_weights(layer_mod: Any, layer_pfx: str) -> dict[str, Any]:
    """Return exact `int8_gs64` round-tripped weights for GDN `out_proj` & hyper-connection aux params."""
    import torch

    out: dict[str, Any] = {}
    if not callable(getattr(layer_mod, "named_parameters", None)):
        return out
    with torch.no_grad():
        for rel_name, param in layer_mod.named_parameters():
            full_name = f"{layer_pfx}.{rel_name}" if layer_pfx else rel_name
            if is_int8_gs64_candidate(full_name, [int(d) for d in param.shape], "BF16"):
                out[rel_name] = roundtrip_int8_gs64_tensor(param.detach())
    return out


def _resolve_aux_policy(
    config: SequentialConfig | None, apply_int8_aux_in_student: bool | None
) -> bool:
    if (
        config is not None
        and apply_int8_aux_in_student is not None
        and bool(apply_int8_aux_in_student) != bool(config.apply_int8_aux_in_student)
    ):
        raise ValueError("apply_int8_aux_in_student disagrees with config.apply_int8_aux_in_student")
    if config is not None:
        return bool(config.apply_int8_aux_in_student)
    return True if apply_int8_aux_in_student is None else bool(apply_int8_aux_in_student)


def _forward_one_stream_pass(
    layer_mod: Any, lid: int, docs: Sequence[DualStreamDocState], *, stream: str, device: Any,
    inplace_advance: bool = False, release_layer_call: bool = False, batch_size: int = 1,
) -> list[Any]:
    """Execute one forward pass across all docs for `'clean'` or `'quant'` stream (optionally batched)."""
    return forward_one_stream_pass(
        layer_mod, lid, docs, stream=stream, device=device,
        inplace_advance=inplace_advance, release_layer_call=release_layer_call, batch_size=batch_size,
    )


def _same_tensor_view(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        return (
            a.device == b.device and a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
            and tuple(a.stride()) == tuple(b.stride()) and int(a.storage_offset()) == int(b.storage_offset())
            and int(a.untyped_storage().data_ptr()) == int(b.untyped_storage().data_ptr())
        )
    except Exception:
        return False


def _merge_normalized_weights(
    base_map: Mapping[str, Any], overrides: Mapping[str, Any] | None, *, layer_pfx: str
) -> dict[str, Any]:
    merged: dict[str, Any] = {
        normalize_weight_key(k, layer_pfx): (v.detach() if getattr(v, "requires_grad", False) else v)
        for k, v in base_map.items()
    }
    if overrides:
        for k, v in overrides.items():
            merged[normalize_weight_key(k, layer_pfx)] = v.detach() if getattr(v, "requires_grad", False) else v
    return merged


class DualStreamLayerContext:
    """Per-layer execution handle with transactional clean vs student passes and bounded in-place advances."""

    def __init__(
        self, *, layer_idx: int, layer_pfx: str, layer_mod: Any, docs: list[DualStreamDocState],
        device: Any, apply_int8_aux_in_student: bool = True, forward_batch_size: int = 1,
    ) -> None:
        if isinstance(forward_batch_size, bool) or int(forward_batch_size) < 1:
            raise ValueError(f"forward_batch_size must be an integer >= 1, got {forward_batch_size!r}")
        self.layer_idx, self.layer_pfx, self.layer_mod = int(layer_idx), layer_pfx, layer_mod
        self.docs, self.device, self._committed = docs, device, False
        self.apply_int8_aux_in_student: bool = bool(apply_int8_aux_in_student)
        self.forward_batch_size: int = int(forward_batch_size)
        self._student_weights: dict[str, Any] = {}
        self._installed_snaps: dict[str, Any] | None = None
        self._outer_installed_weights: dict[str, Any] | None = None
        self._clean_advanced: bool = False
        self._student_advanced: bool = False

    def set_student_weights(self, weight_map: Mapping[str, Any]) -> None:
        self._student_weights = _merge_normalized_weights({}, weight_map, layer_pfx=self.layer_pfx)

    def stage_student_weights(self, updates: Mapping[str, Any]) -> None:
        if updates:
            self._student_weights = _merge_normalized_weights(self._student_weights, updates, layer_pfx=self.layer_pfx)

    def active_student_weights(self) -> dict[str, Any]:
        return dict(self._student_weights)

    @contextmanager
    def _install_outer_student_weights(self, weight_map: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        outer_w = _merge_normalized_weights({}, weight_map, layer_pfx=self.layer_pfx)
        with transactional_weight_swap(self.layer_mod, outer_w, layer_pfx=self.layer_pfx) as snaps:
            self._installed_snaps = snaps
            self._outer_installed_weights = outer_w
            try:
                yield snaps
            finally:
                self._installed_snaps = None
                self._outer_installed_weights = None

    @contextmanager
    def _clean_teacher_guard(self) -> Iterator[None]:
        if self._installed_snaps is None:
            yield
            return
        restore_layer_weights_inplace(self.layer_mod, self._installed_snaps)
        try:
            yield
        finally:
            swap_layer_weights_inplace(self.layer_mod, self._outer_installed_weights or {}, layer_pfx=self.layer_pfx)

    @contextmanager
    def _student_weights_guard(self, extra_weight_overrides: Mapping[str, Any] | None = None) -> Iterator[None]:
        merged = _merge_normalized_weights(self._student_weights, extra_weight_overrides, layer_pfx=self.layer_pfx)
        if self._installed_snaps is None:
            with transactional_weight_swap(self.layer_mod, merged, layer_pfx=self.layer_pfx):
                yield
            return
        outer = self._outer_installed_weights or {}
        same_as_outer = (len(merged) == len(outer)) and all(
            k in outer and _same_tensor_view(merged[k], outer[k]) for k in merged
        )
        if same_as_outer:
            yield
            return
        with self._clean_teacher_guard():
            with transactional_weight_swap(self.layer_mod, merged, layer_pfx=self.layer_pfx):
                yield

    def run_clean_pass(self) -> list[Any]:
        """Run clean BF16 pass across all docs with clean teacher weights guaranteed."""
        with self._clean_teacher_guard():
            return _forward_one_stream_pass(
                self.layer_mod, self.layer_idx, self.docs, stream="clean", device=self.device,
                batch_size=self.forward_batch_size,
            )

    def run_student_pass(self, *, extra_weight_overrides: Mapping[str, Any] | None = None) -> list[Any]:
        """Run student pass with active student weights (+ overrides) installed transactionally."""
        with self._student_weights_guard(extra_weight_overrides):
            return _forward_one_stream_pass(
                self.layer_mod, self.layer_idx, self.docs, stream="quant", device=self.device,
                batch_size=self.forward_batch_size,
            )

    def advance_clean_inplace(self) -> None:
        """Advance `doc.clean_hidden_cpu` in-place per doc (bounded 2-copy host RAM)."""
        if self._clean_advanced:
            raise RuntimeError(f"clean stream already advanced on layer {self.layer_idx}")
        with self._clean_teacher_guard():
            _forward_one_stream_pass(
                self.layer_mod, self.layer_idx, self.docs, stream="clean", device=self.device,
                inplace_advance=True, release_layer_call=self._student_advanced, batch_size=self.forward_batch_size,
            )
        self._clean_advanced = True
        if self._clean_advanced and self._student_advanced:
            self._committed = True

    def advance_student_inplace(
        self, *, extra_weight_overrides: Mapping[str, Any] | None = None, release_layer_calls: bool | None = None
    ) -> None:
        """Advance `doc.quant_hidden_cpu` in-place per doc with student weights installed transactionally."""
        if self._student_advanced:
            raise RuntimeError(f"student stream already advanced on layer {self.layer_idx}")
        if release_layer_calls is True and not self._clean_advanced:
            raise ValueError("Cannot release layer_calls before clean stream has advanced")
        do_release = self._clean_advanced if release_layer_calls is None else bool(release_layer_calls)
        with self._student_weights_guard(extra_weight_overrides):
            _forward_one_stream_pass(
                self.layer_mod, self.layer_idx, self.docs, stream="quant", device=self.device,
                inplace_advance=True, release_layer_call=do_release, batch_size=self.forward_batch_size,
            )
        self._student_advanced = True
        if self._clean_advanced and self._student_advanced:
            self._committed = True

    def advance_streams_inplace(self, *, extra_weight_overrides: Mapping[str, Any] | None = None) -> None:
        """Advance both clean & student hidden states in-place per doc and release `layer_calls[layer_idx]`."""
        if not self._clean_advanced:
            self.advance_clean_inplace()
        if not self._student_advanced:
            self.advance_student_inplace(extra_weight_overrides=extra_weight_overrides)
        self._committed = True

    def commit_next_states(self, next_clean: Sequence[Any], next_quant: Sequence[Any]) -> None:
        """Advance paired stream hidden states (detached on CPU) and release `layer_calls[layer_idx]`."""
        import torch

        if len(next_clean) != len(self.docs) or len(next_quant) != len(self.docs):
            raise ValueError(
                f"Next state count mismatch on layer {self.layer_idx}: "
                f"clean={len(next_clean)}, quant={len(next_quant)}, docs={len(self.docs)}"
            )
        with torch.no_grad():
            for doc, hc, hq in zip(self.docs, next_clean, next_quant):
                doc.clean_hidden_cpu = hc.detach().cpu()
                doc.quant_hidden_cpu = hq.detach().cpu()
                doc.layer_calls.pop(self.layer_idx, None)
        self._clean_advanced = True
        self._student_advanced = True
        self._committed = True

    def stream_bytes_cpu(self) -> int:
        return compute_stream_bytes_cpu(self.docs)


def capture_dual_stream_docs(
    *, model: Any, layers_mod: Any, layer_pfx: str, max_stream_lid: int, cal_docs: list[Any],
) -> list[DualStreamDocState]:
    """Capture layer-0 inputs (shared 1x initial copy) and per-layer call specs."""
    import torch

    with torch.no_grad():
        captured = list(
            _capture_backbone_inputs(
                model=model, layers_mod=layers_mod, layer_pfx=layer_pfx,
                max_stream_lid=max_stream_lid, cal_docs=cal_docs,
            )
        )
        docs: list[DualStreamDocState] = []
        while captured:
            cap = captured.pop(0)
            h0 = cap.hidden_states_cpu.detach()
            cap.hidden_states_cpu = None
            docs.append(
                DualStreamDocState(
                    clean_hidden_cpu=h0, quant_hidden_cpu=h0,
                    tensor_pool=cap.tensor_pool, layer_calls=dict(cap.layer_calls),
                )
            )
        return docs


def run_dual_stream_layers(
    *, model: Any, layers_mod: Any, layer_pfx: str, cal_docs: list[Any], device: Any,
    on_layer: Callable[[DualStreamLayerContext], Any], max_stream_lid: int | None = None,
    config: SequentialConfig | None = None, legacy_pool_dir: Any = None, legacy_resume: bool = False,
    before_layer: Callable[[int, Any], None] | None = None,
    tui: Any | None = None, progress_cb: Callable[[dict[str, Any]], None] | None = None,
    stage_key: str | None = None, worker_label: str = "",
    on_final_docs: Callable[[list[Any]], None] | None = None,
) -> list[Any]:
    """Stream 1 decoder layer at a time with paired clean/student hidden states and CPU-only PLE safety."""
    cfg = config if config is not None else SequentialConfig()
    assert_legacy_reuse_disabled(cfg, legacy_pool_dir=legacy_pool_dir, legacy_resume=legacy_resume)

    n_total = len(layers_mod)
    if n_total == 0:
        return []
    last_lid = (n_total - 1) if max_stream_lid is None else int(max_stream_lid)
    if last_lid < 0 or last_lid >= n_total:
        raise ValueError(f"max_stream_lid={last_lid} out of range for {n_total} layers")

    reporter = (
        SequentialProgressReporter(tui=tui, progress_cb=progress_cb, stage_key=stage_key, worker=worker_label)
        if (tui is not None or progress_cb is not None)
        else None
    )
    with deterministic_execution(cfg.deterministic, seed=cfg.seed):
        cpu_only_suffixes = _extract_cpu_only_suffixes(model)
        t_cap0 = time.monotonic()
        docs = capture_dual_stream_docs(
            model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, max_stream_lid=last_lid, cal_docs=cal_docs
        )
        cap_s = max(0.0, time.monotonic() - t_cap0)
        if reporter is not None:
            reporter.capture_done(elapsed_s=cap_s, num_docs=len(docs))
        results: list[Any] = []
        try:
            for lid in range(last_lid + 1):
                layer_mod = layers_mod[lid]
                full_pfx = f"{layer_pfx}.{lid}"
                t_l0 = time.monotonic()
                if reporter is not None:
                    reporter.layer_start(lid)
                try:
                    if before_layer is not None:
                        before_layer(lid, layer_mod)
                    _move_module_respecting_cpu_only(layer_mod, device, cpu_only_suffixes, prefix=full_pfx)
                    ctx = DualStreamLayerContext(
                        layer_idx=lid, layer_pfx=full_pfx, layer_mod=layer_mod, docs=docs, device=device,
                        apply_int8_aux_in_student=cfg.apply_int8_aux_in_student,
                        forward_batch_size=cfg.forward_batch_size,
                    )
                    res = on_layer(ctx)
                    if not ctx._committed:
                        ctx.advance_streams_inplace()
                    if isinstance(res, dict):
                        res.setdefault("apply_int8_aux_in_student", bool(cfg.apply_int8_aux_in_student))
                    results.append(res)
                    if reporter is not None:
                        reporter.layer_done(
                            lid, elapsed_s=max(0.0, time.monotonic() - t_l0), result=res,
                            capture_s=cap_s if lid == 0 else None,
                        )
                except Exception as exc:
                    if reporter is not None:
                        reporter.layer_failed(lid, exc)
                    raise
                finally:
                    _move_optional_module(layer_mod, "cpu")
                    _maybe_empty_cuda_cache(device)
                gc.collect()
            if on_final_docs is not None and last_lid == n_total - 1:
                on_final_docs(docs)
        finally:
            docs.clear()
            gc.collect()
            _maybe_empty_cuda_cache(device)
        return results


def replay_dual_stream_with_weights(
    *, model: Any, layers_mod: Any, layer_pfx: str, cal_docs: list[Any], device: Any,
    student_weights_by_layer: Mapping[int, Mapping[str, Any]] | Callable[[int, Any], Mapping[str, Any]],
    apply_int8_aux_in_student: bool | None = None, max_stream_lid: int | None = None,
    on_layer_ready: Callable[[int, DualStreamLayerContext], None] | None = None,
    on_layer_done: Callable[[int, DualStreamLayerContext, list[Any], list[Any]], None] | None = None,
    max_callback_stream_bytes: int = 16 * (1024**3), allow_extra_stream_copies: bool = False,
    config: SequentialConfig | None = None, legacy_pool_dir: Any = None, legacy_resume: bool = False,
    tui: Any | None = None, progress_cb: Callable[[dict[str, Any]], None] | None = None,
    stage_key: str | None = None, worker_label: str = "",
) -> list[dict[str, Any]]:
    """Run clean BF16 vs transactionally swapped student replay with bounded host RAM and guaranteed rollback."""
    if on_layer_ready is not None and on_layer_done is not None:
        raise ValueError("Pass at most one of on_layer_ready or on_layer_done")
    eff_aux = _resolve_aux_policy(config, apply_int8_aux_in_student)

    def _handle_layer(ctx: DualStreamLayerContext) -> dict[str, Any]:
        w_map = (
            dict(student_weights_by_layer(ctx.layer_idx, ctx.layer_mod))
            if callable(student_weights_by_layer)
            else dict(student_weights_by_layer.get(ctx.layer_idx, {}))
        )
        if eff_aux:
            for k, v in collect_int8_aux_student_weights(ctx.layer_mod, ctx.layer_pfx).items():
                w_map.setdefault(k, v)
        ctx.set_student_weights(w_map)
        active_w = ctx.active_student_weights()

        if on_layer_done is None:
            swapped_names: list[str] = []
            if on_layer_ready is not None:
                with ctx._install_outer_student_weights(active_w) as snaps:
                    on_layer_ready(ctx.layer_idx, ctx)
                    swapped_names = sorted(snaps.keys())
            if not ctx._clean_advanced:
                ctx.advance_clean_inplace()
            if not ctx._student_advanced:
                with ctx._install_outer_student_weights(active_w) as snaps:
                    ctx.advance_student_inplace()
                    if not swapped_names:
                        swapped_names = sorted(snaps.keys())
            ctx._committed = True
        else:
            if not allow_extra_stream_copies and ctx.stream_bytes_cpu() > int(max_callback_stream_bytes):
                raise MemoryError(
                    "on_layer_done retains 4 simultaneous stream copies; use on_layer_ready for "
                    "bounded 2-stream host RAM or pass allow_extra_stream_copies=True"
                )
            next_clean = ctx.run_clean_pass()
            with ctx._install_outer_student_weights(active_w) as snaps:
                next_quant = ctx.run_student_pass()
                on_layer_done(ctx.layer_idx, ctx, next_clean, next_quant)
            ctx.commit_next_states(next_clean, next_quant)
            swapped_names = sorted(snaps.keys())
            del next_clean, next_quant

        return {
            "layer_idx": ctx.layer_idx,
            "stream_bytes_cpu": ctx.stream_bytes_cpu(),
            "peak_rss_gib": get_peak_rss_gib(),
            "swapped_params": swapped_names,
            "apply_int8_aux_in_student": bool(eff_aux),
        }

    eff_cfg = config if config is not None else SequentialConfig(apply_int8_aux_in_student=eff_aux)
    return run_dual_stream_layers(
        model=model, layers_mod=layers_mod, layer_pfx=layer_pfx, cal_docs=cal_docs, device=device,
        on_layer=_handle_layer, max_stream_lid=max_stream_lid, config=eff_cfg,
        legacy_pool_dir=legacy_pool_dir, legacy_resume=legacy_resume,
        tui=tui, progress_cb=progress_cb, stage_key=stage_key, worker_label=worker_label,
    )


def run_ordered_layer_subblocks(
    ctx: DualStreamLayerContext, targets: LayerSequentialTargets, *,
    on_attn_in: Callable[..., Mapping[str, Any]] | None = None,
    on_attn_out: Callable[..., Mapping[str, Any]] | None = None,
    on_mlp_in: Callable[..., Mapping[str, Any]] | None = None,
    on_mlp_out: Callable[..., Mapping[str, Any]] | None = None,
    config: SequentialConfig | None = None, apply_int8_aux_in_student: bool | None = None,
    top_k: int | None = None, advance_streams: bool = True,
) -> dict[str, Any]:
    """Execute strict intra-layer dependency staging: attn_in -> attn_out -> refreshed MLP/router -> mlp_out."""
    eff_aux = (
        bool(ctx.apply_int8_aux_in_student)
        if (config is None and apply_int8_aux_in_student is None)
        else _resolve_aux_policy(config, apply_int8_aux_in_student)
    )
    if eff_aux:
        ctx.stage_student_weights(collect_int8_aux_student_weights(ctx.layer_mod, ctx.layer_pfx))

    cap_s = 0.0

    def _cap_pair(linears: Sequence[Any]) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        nonlocal cap_s
        if not linears:
            return {}, {}
        t0 = time.monotonic()
        res = (
            capture_stage_linear_inputs(linears, ctx.run_clean_pass, early_stop=True),
            capture_stage_linear_inputs(linears, ctx.run_student_pass, early_stop=True),
        )
        cap_s += max(0.0, time.monotonic() - t0)
        return res

    if targets.attn_in_linears and on_attn_in is not None:
        c_ai, q_ai = _cap_pair(targets.attn_in_linears)
        ctx.stage_student_weights(on_attn_in(c_ai, q_ai))
        del c_ai, q_ai
    if targets.attn_out_linears and on_attn_out is not None:
        c_ao, q_ao = _cap_pair(targets.attn_out_linears)
        ctx.stage_student_weights(on_attn_out(c_ao, q_ao))
        del c_ao, q_ao
    need_mi = on_mlp_in is not None and bool(targets.mlp_in_linears)
    need_mo = on_mlp_out is not None and bool(targets.mlp_out_linears)
    need_moe = targets.moe_spec is not None and (on_mlp_in is not None or on_mlp_out is not None)
    c_mi: dict[str, list[Any]] = {}
    c_mo: dict[str, list[Any]] = {}
    q_mi: dict[str, list[Any]] = {}
    c_moe: list[Any] = []
    q_moe: list[Any] = []
    if need_mi or need_mo or need_moe:
        c_tgts = (*(targets.mlp_in_linears if need_mi else ()), *(targets.mlp_out_linears if need_mo else ()))
        c_advancing = bool(advance_streams and not ctx._clean_advanced)
        c_fwd = ctx.advance_clean_inplace if c_advancing else ctx.run_clean_pass
        t0 = time.monotonic()
        c_mlp, c_moe = capture_linear_and_moe_pass(
            c_tgts, targets.moe_spec if need_moe else None, c_fwd, top_k=top_k, early_stop=(not c_advancing)
        )
        cap_s += max(0.0, time.monotonic() - t0)
        mi_keys = {t.hessian_key for t in targets.mlp_in_linears} if need_mi else set()
        mo_keys = {t.hessian_key for t in targets.mlp_out_linears} if need_mo else set()
        c_mi, c_mo = {k: v for k, v in c_mlp.items() if k in mi_keys}, {k: v for k, v in c_mlp.items() if k in mo_keys}
        del c_mlp
        if need_mi or need_moe:
            t0 = time.monotonic()
            q_mi, q_moe = capture_linear_and_moe_pass(
                targets.mlp_in_linears if need_mi else (), targets.moe_spec if need_moe else None,
                ctx.run_student_pass, top_k=top_k, early_stop=True,
            )
            cap_s += max(0.0, time.monotonic() - t0)
    if on_mlp_in is not None and (targets.mlp_in_linears or targets.moe_spec is not None):
        ctx.stage_student_weights(on_mlp_in(c_mi, q_mi, c_moe, q_moe))
        del c_mi, q_mi
    if on_mlp_out is not None and (targets.mlp_out_linears or targets.moe_spec is not None):
        t0 = time.monotonic()
        q_mo = capture_stage_linear_inputs(targets.mlp_out_linears, ctx.run_student_pass, early_stop=True) if need_mo else {}
        cap_s += max(0.0, time.monotonic() - t0)
        ctx.stage_student_weights(on_mlp_out(c_mo, q_mo, c_moe, q_moe))
        del c_mo, q_mo
    if advance_streams:
        ctx.advance_streams_inplace()
    return {
        "layer_idx": ctx.layer_idx,
        "staged_keys": sorted(ctx.active_student_weights().keys()),
        "stream_bytes_cpu": ctx.stream_bytes_cpu(),
        "timings": {"capture": cap_s},
        "apply_int8_aux_in_student": bool(eff_aux),
    }


__all__ = [
    "DualStreamDocState",
    "DualStreamLayerContext",
    "capture_dual_stream_docs",
    "collect_int8_aux_student_weights",
    "compute_stream_bytes_cpu",
    "get_peak_rss_gib",
    "replay_dual_stream_with_weights",
    "roundtrip_int8_gs64_tensor",
    "run_dual_stream_layers",
    "run_ordered_layer_subblocks",
]
