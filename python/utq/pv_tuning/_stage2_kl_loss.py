# SPDX-License-Identifier: Apache-2.0
"""Stage-2 exact full-vocab logZ KL loss and `CachedTopKLogits` container."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


_VERIFIED_LAYER_MAJOR_MODEL_TYPES: frozenset[str] = frozenset({
    "llama", "mistral", "mixtral", "mistral3", "ministral", "ministral3",
    "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_next",
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
    "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text",
    "deepseek_v2", "deepseek_v3", "glm4", "glm4_moe", "nemotron",
    "gemma", "gemma2", "gemma3", "gemma3_text", "phi3", "olmo2", "gpt_oss",
})


def is_layer_major_architecture_supported(model: Any) -> bool:
    """Return True iff `model` has a verified sequential decoder architecture (or no config metadata)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return True
    mt = getattr(cfg, "model_type", None)
    if isinstance(mt, str) and mt.strip():
        return mt.strip().lower() in _VERIFIED_LAYER_MAJOR_MODEL_TYPES
    tcfg = getattr(cfg, "text_config", None)
    tmt = getattr(tcfg, "model_type", None) if tcfg is not None else None
    if isinstance(tmt, str) and tmt.strip():
        return tmt.strip().lower() in _VERIFIED_LAYER_MAJOR_MODEL_TYPES
    return True


def _extract_batch_size(batch: Any) -> int:
    import torch

    if torch.is_tensor(batch) and batch.ndim >= 1:
        return int(batch.shape[0])
    if isinstance(batch, dict):
        for v in batch.values():
            if torch.is_tensor(v) and v.ndim >= 1:
                return int(v.shape[0])
    return 1


def _try_collate_chunk(chunk: Sequence[Any]) -> tuple[Any, list[int]] | None:
    import torch

    if len(chunk) == 1:
        return chunk[0], [_extract_batch_size(chunk[0])]
    if all(torch.is_tensor(x) for x in chunk):
        ref = chunk[0]
        if ref.ndim >= 2 and all(x.ndim == ref.ndim and tuple(x.shape[1:]) == tuple(ref.shape[1:]) for x in chunk[1:]):
            return torch.cat(list(chunk), dim=0), [int(x.shape[0]) for x in chunk]
        return None
    if all(isinstance(x, dict) for x in chunk):
        keys = list(chunk[0].keys())
        if not all(list(x.keys()) == keys for x in chunk[1:]):
            return None
        out: dict[str, Any] = {}
        for k in keys:
            vals = [c[k] for c in chunk]
            if all(torch.is_tensor(v) for v in vals):
                ref = vals[0]
                if ref.ndim >= 2 and all(v.ndim == ref.ndim and tuple(v.shape[1:]) == tuple(ref.shape[1:]) for v in vals[1:]):
                    out[k] = torch.cat(vals, dim=0)
                else:
                    return None
            elif all(v == vals[0] for v in vals[1:]):
                out[k] = vals[0]
            else:
                return None
        return out, [_extract_batch_size(c) for c in chunk]
    return None


class NonFiniteTrainingError(ValueError):
    """Raised fail-closed when NaN or Inf occurs in logits, KL loss, gradients, or parameters."""


@dataclass(frozen=True)
class CachedTopKLogits:
    """Compact CPU cache of teacher top-K logits (`float16` values + `int32` indices) for one batch."""

    top_vals_fp16: Any
    top_idx_int32: Any
    vocab_size: int
    top_k: int

    def __post_init__(self) -> None:
        import torch

        if not torch.is_tensor(self.top_vals_fp16) or not torch.is_tensor(self.top_idx_int32):
            raise TypeError("CachedTopKLogits requires torch.Tensor fields for top_vals_fp16 and top_idx_int32.")
        if self.top_vals_fp16.dtype != torch.float16:
            raise ValueError(f"top_vals_fp16 must have dtype float16, got {self.top_vals_fp16.dtype}")
        if self.top_idx_int32.dtype != torch.int32:
            raise ValueError(f"top_idx_int32 must have dtype int32, got {self.top_idx_int32.dtype}")
        if self.top_vals_fp16.ndim != 3 or self.top_idx_int32.ndim != 3:
            raise ValueError(
                f"CachedTopKLogits expects 3D [B, T, K] tensors, got "
                f"vals={tuple(self.top_vals_fp16.shape)}, idx={tuple(self.top_idx_int32.shape)}"
            )
        if tuple(self.top_vals_fp16.shape) != tuple(self.top_idx_int32.shape):
            raise ValueError(
                f"CachedTopKLogits shape mismatch: vals={tuple(self.top_vals_fp16.shape)} "
                f"vs idx={tuple(self.top_idx_int32.shape)}"
            )
        if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int) or self.vocab_size < 1:
            raise ValueError(f"vocab_size must be an integer >= 1, got {self.vocab_size!r}")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 1
            or self.top_k != int(self.top_vals_fp16.shape[-1])
            or self.top_k > self.vocab_size
        ):
            raise ValueError(
                f"top_k={self.top_k!r} incompatible with last dim {int(self.top_vals_fp16.shape[-1])} "
                f"and vocab_size={self.vocab_size}"
            )
        if not bool(torch.isfinite(self.top_vals_fp16).all().item()):
            raise NonFiniteTrainingError("CachedTopKLogits top_vals_fp16 contains NaN or Inf.")
        if bool(((self.top_idx_int32 < 0) | (self.top_idx_int32 >= int(self.vocab_size))).any().item()):
            raise ValueError(f"CachedTopKLogits top_idx_int32 has out-of-range indices for vocab_size={self.vocab_size}")


def extract_logits(out: Any) -> Any:
    import torch

    if torch.is_tensor(out):
        return out
    logits = getattr(out, "logits", None)
    if logits is not None and torch.is_tensor(logits):
        return logits
    if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]):
        return out[0]
    raise TypeError(f"Could not extract logits tensor from model output of type {type(out).__name__}")


def forward_model_logits(model: Any, batch: Any, device: Any) -> Any:
    import torch

    if isinstance(batch, dict):
        kw = {k: (v.to(device=device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        try:
            out = model(**kw, use_cache=False)
        except TypeError:
            out = model(**kw)
        return extract_logits(out)
    inp = batch.to(device=device) if torch.is_tensor(batch) else batch
    try:
        out = model(inp, use_cache=False)
    except TypeError:
        out = model(inp)
    return extract_logits(out)


def compute_cached_topk_kl_loss(
    student_logits: Any, cached_topk: CachedTopKLogits, *, temperature: float = 1.0
) -> Any:
    """Compute exact FP32 forward KL with full-vocab student denominator (`s_top - s_log_z`)."""
    import torch
    import torch.nn.functional as F

    if not isinstance(cached_topk, CachedTopKLogits):
        raise TypeError(f"Expected CachedTopKLogits, got {type(cached_topk).__name__}")
    s_f32 = student_logits.float()
    if s_f32.ndim != 3:
        raise ValueError(f"Expected 3D student_logits [B, T, V], got shape {tuple(s_f32.shape)}")
    exp_bt = (int(cached_topk.top_idx_int32.shape[0]), int(cached_topk.top_idx_int32.shape[1]))
    if (int(s_f32.shape[0]), int(s_f32.shape[1])) != exp_bt or int(s_f32.shape[-1]) != int(cached_topk.vocab_size):
        raise ValueError(
            f"Student logits shape {tuple(s_f32.shape)} incompatible with cached top-K "
            f"(B, T)={exp_bt}, vocab_size={cached_topk.vocab_size}"
        )
    if not bool(torch.isfinite(s_f32).all().item()):
        raise NonFiniteTrainingError("Student logits contain NaN or Inf.")
    top_vals_f32 = cached_topk.top_vals_fp16.detach().to(device=s_f32.device, dtype=torch.float32)
    if not bool(torch.isfinite(top_vals_f32).all().item()):
        raise NonFiniteTrainingError("Cached teacher top-K logits contain NaN or Inf.")
    top_idx = cached_topk.top_idx_int32.detach().to(device=s_f32.device, dtype=torch.long)

    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    k = int(cached_topk.top_k)
    s_scaled = s_f32 / temp
    s_log_z = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
    s_top = torch.gather(s_scaled, dim=-1, index=top_idx)
    s_logp = (s_top - s_log_z).reshape(-1, k)
    t_logp = F.log_softmax(top_vals_f32 / temp, dim=-1).reshape(-1, k)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean() * (temp * temp)
    if not bool(torch.isfinite(kl).all().item()):
        raise NonFiniteTrainingError(f"Computed cached top-K KL loss is non-finite: {float(kl.detach().item())!r}")
    return kl


def compute_exact_kl_loss(
    student_logits: Any, teacher_logits: Any, *, temperature: float = 1.0, top_k_logits: int | None = None
) -> Any:
    """Compute exact FP32 full-vocab or top-K forward KL(p_teacher || p_student) with finiteness checks."""
    if isinstance(teacher_logits, CachedTopKLogits):
        return compute_cached_topk_kl_loss(student_logits, teacher_logits, temperature=temperature)
    import torch
    import torch.nn.functional as F

    s_f32 = student_logits.float()
    t_f32 = teacher_logits.detach().float().to(device=s_f32.device)
    if s_f32.shape != t_f32.shape:
        raise ValueError(f"Logits shape mismatch: student={tuple(s_f32.shape)} vs teacher={tuple(t_f32.shape)}")
    if not bool(torch.isfinite(t_f32).all().item()):
        raise NonFiniteTrainingError("Teacher logits contain NaN or Inf.")
    if not bool(torch.isfinite(s_f32).all().item()):
        raise NonFiniteTrainingError("Student logits contain NaN or Inf.")

    temp = float(temperature)
    s_scaled, t_scaled = s_f32 / temp, t_f32 / temp
    vocab = int(s_scaled.shape[-1])
    if top_k_logits is not None and int(top_k_logits) < vocab:
        k = int(top_k_logits)
        t_top, top_idx = torch.topk(t_scaled, k=k, dim=-1)
        s_log_z = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
        s_top = torch.gather(s_scaled, dim=-1, index=top_idx)
        t_logp = F.log_softmax(t_top, dim=-1).reshape(-1, k)
        s_logp = (s_top - s_log_z).reshape(-1, k)
        kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean() * (temp * temp)
    else:
        t_logp = F.log_softmax(t_scaled, dim=-1).reshape(-1, vocab)
        s_logp = F.log_softmax(s_scaled, dim=-1).reshape(-1, vocab)
        kl = F.kl_div(s_logp, t_logp, reduction="batchmean", log_target=True) * (temp * temp)
    if not bool(torch.isfinite(kl).all().item()):
        raise NonFiniteTrainingError(f"Computed KL loss is non-finite: {float(kl.detach().item())!r}")
    return kl


def _captured_values_equal(a: Any, pool_a: dict[int, Any], b: Any, pool_b: dict[int, Any]) -> bool:
    """Compare two frozen captured arg structures by exact tensor value equality."""
    import torch

    from ..calibrate.stream import _TensorRef

    if isinstance(a, _TensorRef) and isinstance(b, _TensorRef):
        ta, tb = pool_a.get(a.tid), pool_b.get(b.tid)
        if not (torch.is_tensor(ta) and torch.is_tensor(tb)):
            return False
        return ta.dtype == tb.dtype and tuple(ta.shape) == tuple(tb.shape) and bool(torch.equal(ta, tb))
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_captured_values_equal(x, pool_a, y, pool_b) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_captured_values_equal(a[k], pool_a, b[k], pool_b) for k in a)
    return bool(a == b)


def _verify_aux_invariance(
    teacher_model: Any,
    layers_mod: Any,
    orig_layers: Sequence[Any],
    chunks: Sequence[tuple[Any, list[int]]],
    captured: Sequence[Any],
    returns_tuple: bool,
    dev: Any,
    layer_pfx: str,
    fallback_exc: type[RuntimeError],
) -> None:
    """Verify all layer > 0 auxiliary arguments are invariant to preceding layer hidden-state outputs."""
    import torch

    from ..calibrate.stream import _CatchStop, _freeze_arg, _make_layer_catcher

    n_layers = len(layers_mod)
    for perturb_mode in ("nan", "zero", "affine", "large_pos", "large_neg"):
        for cap, (mb, _bs) in zip(captured, chunks):
            if not cap.tensor_pool:
                continue

            def _make_probe_cb(lid: int, _cap: Any = cap, _pm: str = perturb_mode) -> Any:
                def _on_call(*args: Any, **kwargs: Any) -> Any:
                    if args:
                        h_in, is_kw, ex_a, ex_kw = args[0], False, args[1:], dict(kwargs)
                    elif "hidden_states" in kwargs:
                        h_in, is_kw, ex_a = kwargs["hidden_states"], True, ()
                        ex_kw = {k: v for k, v in kwargs.items() if k != "hidden_states"}
                    else:
                        raise fallback_exc(f"Layer {layer_pfx}.{lid} missing hidden_states during aux probe")
                    if lid > 0:
                        orig = _cap.layer_calls.get(lid)
                        p_pool: dict[int, Any] = {}
                        p_ka: list[Any] = []
                        fr_a = _freeze_arg(ex_a, p_pool, p_ka)
                        fr_kw = _freeze_arg(ex_kw, p_pool, p_ka)
                        if (
                            orig is None
                            or orig.is_kwarg != is_kw
                            or not _captured_values_equal(orig.args, _cap.tensor_pool, fr_a, p_pool)
                            or not _captured_values_equal(orig.kwargs, _cap.tensor_pool, fr_kw, p_pool)
                        ):
                            raise fallback_exc(
                                f"Hidden-state-dependent auxiliary argument detected at {layer_pfx}.{lid}"
                            )
                    if lid >= n_layers - 1:
                        raise _CatchStop()
                    if torch.is_tensor(h_in) and h_in.is_floating_point():
                        if _pm == "nan":
                            pert = torch.full_like(h_in, float("nan"))
                        elif _pm == "zero":
                            pert = torch.zeros_like(h_in)
                        elif _pm == "affine":
                            pert = -(h_in.detach() + 1.25)
                        elif _pm == "large_pos":
                            pert = h_in.detach() + 1e4
                        else:
                            pert = -(h_in.detach() + 1e4)
                    else:
                        pert = h_in
                    return (pert,) if returns_tuple else pert

                return _on_call

            for lid in range(n_layers):
                layers_mod[lid] = _make_layer_catcher(orig_layers[lid], _make_probe_cb(lid))
            try:
                forward_model_logits(teacher_model, mb, dev)
            except _CatchStop:
                continue
            except fallback_exc:
                raise
            except Exception as exc:
                raise fallback_exc(f"Auxiliary invariance probe failed on {layer_pfx}: {exc}") from exc


def _layer_major_verify_budget_bytes() -> int:
    """Return memory budget for intermediate layer-major replay verification snapshots."""
    floor = 256 * 1024 * 1024
    ceiling = 4 * 1024 * 1024 * 1024
    try:
        with open("/proc/meminfo", encoding="ascii", errors="ignore") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_bytes = int(parts[1]) * 1024
                        return max(floor, min(ceiling, avail_bytes // 8))
    except OSError:
        pass
    return floor


def _verify_and_replay_layer_major(
    teacher_model: Any,
    layers_mod: Any,
    orig_layers: Sequence[Any],
    chunks: Sequence[tuple[Any, list[int]]],
    captured: Sequence[Any],
    real_outs: Sequence[list[Any] | None],
    *,
    ret_tuple: bool,
    last_ret_tuple: bool,
    dev: Any,
    layer_pfx: str,
    append_logits: Any,
    fallback_exc: type[RuntimeError],
) -> None:
    """Verify exact-induction replay and dual-poison outer independence before committing logits."""
    import torch

    from ..calibrate.stream import _freeze_arg, _make_layer_catcher

    n_layers = len(layers_mod)
    expected_seq = list(range(n_layers))
    replay_box: list[Any] = [None]
    replay_calls: list[int] = []

    def _split_call(args: tuple[Any, ...], kwargs: dict[str, Any], lid: int) -> tuple[Any, bool, Any, Any]:
        if args:
            return args[0], False, args[1:], dict(kwargs)
        if "hidden_states" in kwargs:
            return kwargs["hidden_states"], True, (), {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise fallback_exc(f"Layer {layer_pfx}.{lid} missing hidden_states during replay")

    def _make_exact_cb(lid: int, cap: Any, ro: list[Any]) -> Any:
        def _cb(*args: Any, **kwargs: Any) -> Any:
            replay_calls.append(lid)
            h_in, is_kw, ex_a, ex_kw = _split_call(args, kwargs, lid)
            if lid > 0:
                exp_h = ro[lid - 1].to(dev)
                if (
                    not torch.is_tensor(h_in)
                    or h_in.dtype != exp_h.dtype
                    or tuple(h_in.shape) != tuple(exp_h.shape)
                    or not bool(torch.equal(h_in.detach(), exp_h))
                ):
                    raise fallback_exc(f"Hidden-state mismatch at {layer_pfx}.{lid} during exact replay")
                orig = cap.layer_calls.get(lid)
                p_pool: dict[int, Any] = {}
                p_ka: list[Any] = []
                fr_a = _freeze_arg(ex_a, p_pool, p_ka)
                fr_kw = _freeze_arg(ex_kw, p_pool, p_ka)
                if (
                    orig is None
                    or orig.is_kwarg != is_kw
                    or not _captured_values_equal(orig.args, cap.tensor_pool, fr_a, p_pool)
                    or not _captured_values_equal(orig.kwargs, cap.tensor_pool, fr_kw, p_pool)
                ):
                    raise fallback_exc(f"Auxiliary argument mismatch at {layer_pfx}.{lid} during exact replay")
            if lid == n_layers - 1:
                return (replay_box[0],) if last_ret_tuple else replay_box[0]
            out_h = ro[lid].to(dev)
            return (out_h,) if ret_tuple else out_h

        return _cb

    def _make_poison_cb(lid: int, mode: str) -> Any:
        def _cb(*a: Any, **kw: Any) -> Any:
            replay_calls.append(lid)
            h_in = a[0] if a else kw["hidden_states"]
            is_fp = torch.is_tensor(h_in) and h_in.is_floating_point()
            if is_fp:
                poison = (
                    torch.full_like(h_in, float("nan"))
                    if mode == "nan"
                    else -(h_in.detach() + 1000.0)
                )
            else:
                poison = h_in
            return (poison,) if ret_tuple else poison

        return _cb

    def _last_cb(*_a: Any, **_kw: Any) -> Any:
        replay_calls.append(n_layers - 1)
        return (replay_box[0],) if last_ret_tuple else replay_box[0]

    try:
        for ci, (mb, b_sizes) in enumerate(chunks):
            cap = captured[ci]
            rb = cap.hidden_states_cpu.to(dev)
            rb_finite = bool(torch.is_tensor(rb) and torch.isfinite(rb).all().item())
            replay_box[0] = rb
            lg_exact = None
            ro = real_outs[ci]
            if ro is not None and n_layers > 1:
                if len(ro) != n_layers - 1:
                    raise fallback_exc(f"Incomplete intermediate layer snapshots for chunk {ci}")
                replay_calls.clear()
                for lid in range(n_layers):
                    layers_mod[lid] = _make_layer_catcher(orig_layers[lid], _make_exact_cb(lid, cap, ro))
                lg_exact = forward_model_logits(teacher_model, mb, dev)
                if replay_calls != expected_seq:
                    raise fallback_exc(f"Unexpected decoder layer replay sequence: {replay_calls}")
            if n_layers > 1:
                poison_logits: list[Any] = []
                for pmode in ("nan", "shift"):
                    replay_calls.clear()
                    for lid in range(n_layers - 1):
                        layers_mod[lid] = _make_layer_catcher(orig_layers[lid], _make_poison_cb(lid, pmode))
                    layers_mod[n_layers - 1] = _make_layer_catcher(orig_layers[n_layers - 1], _last_cb)
                    lg_p = forward_model_logits(teacher_model, mb, dev)
                    if replay_calls != expected_seq:
                        raise fallback_exc(f"Unexpected decoder layer replay sequence: {replay_calls}")
                    poison_logits.append(lg_p)
                lg_nan, lg_shift = poison_logits
                if torch.is_tensor(lg_nan) and torch.is_tensor(lg_shift):
                    if rb_finite and (
                        not bool(torch.isfinite(lg_nan).all().item())
                        or not bool(torch.isfinite(lg_shift).all().item())
                    ):
                        raise fallback_exc("Outer model depends on intermediate decoder outputs")
                    if not bool(torch.equal(lg_nan, lg_shift)):
                        raise fallback_exc("Outer model depends on intermediate decoder outputs")
                    if lg_exact is not None and torch.is_tensor(lg_exact) and not bool(torch.equal(lg_nan, lg_exact)):
                        raise fallback_exc("Outer model depends on intermediate decoder outputs")
                append_logits(lg_exact if lg_exact is not None else lg_nan, b_sizes)
            else:
                replay_calls.clear()
                layers_mod[0] = _make_layer_catcher(orig_layers[0], _last_cb)
                lg_one = forward_model_logits(teacher_model, mb, dev)
                if replay_calls != expected_seq:
                    raise fallback_exc(f"Unexpected decoder layer replay sequence: {replay_calls}")
                append_logits(lg_one, b_sizes)
            replay_box[0] = None
            cap.hidden_states_cpu = None
            cap.layer_calls.clear()
            cap.tensor_pool.clear()
            if isinstance(ro, list):
                ro.clear()
    finally:
        replay_box[0] = None
        for lid in range(n_layers):
            layers_mod[lid] = orig_layers[lid]


__all__ = [
    "CachedTopKLogits",
    "NonFiniteTrainingError",
    "_captured_values_equal",
    "_extract_batch_size",
    "_layer_major_verify_budget_bytes",
    "_try_collate_chunk",
    "_verify_and_replay_layer_major",
    "_verify_aux_invariance",
    "compute_cached_topk_kl_loss",
    "compute_exact_kl_loss",
    "extract_logits",
    "forward_model_logits",
    "is_layer_major_architecture_supported",
]
