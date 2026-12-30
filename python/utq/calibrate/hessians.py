# SPDX-License-Identifier: Apache-2.0
"""FP64 Hessian pack persistence, untied `lm_head` capture, `hessian_meta.json`, and `MANIFEST.sha256`."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Any

from .._core.enc_common import hash_file
from .._core.model_specs import read_config_tie_word_embeddings
from .._core.paths import assert_safe_output_dir, atomic_write_binary_stream
from .._core.shard_prov import write_text_atomic
from .discovery import _MoeLayerSpec

_LM_HEAD_ATTR_CHAINS: tuple[str, ...] = (
    "lm_head", "language_model.lm_head", "model.lm_head", "output", "embed_out", "head",
)

_EMBED_ATTR_CHAINS: tuple[str, ...] = (
    "model.embed_tokens", "model.language_model.embed_tokens", "language_model.model.embed_tokens",
    "transformer.wte", "gpt_neox.embed_in", "model.tok_embeddings", "tok_embeddings", "embed_tokens", "embed",
)


def _resolve_attr_chain(root: Any, dotted: str) -> Any | None:
    cur = root
    for part in dotted.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def _weights_are_aliased(w_a: Any, w_b: Any) -> bool:
    if w_a is None or w_b is None:
        return False
    if w_a is w_b:
        return True
    ptr_a = w_a.data_ptr() if callable(getattr(w_a, "data_ptr", None)) else 0
    ptr_b = w_b.data_ptr() if callable(getattr(w_b, "data_ptr", None)) else 0
    if ptr_a and ptr_b and ptr_a == ptr_b:
        sh_a = tuple(getattr(w_a, "shape", ()))
        sh_b = tuple(getattr(w_b, "shape", ()))
        if sh_a and sh_a == sh_b:
            return True
    return False


def _find_input_embedding_module(model: Any) -> Any | None:
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
            if emb is not None:
                return emb
        except Exception:
            pass
    for chain in _EMBED_ATTR_CHAINS:
        mod = _resolve_attr_chain(model, chain)
        if mod is not None:
            return mod
    return None


def discover_lm_head(
    model: Any,
    model_dir: pathlib.Path | None = None,
) -> tuple[str | None, Any | None, str]:
    """Locate untied `lm_head` module on `model`; returns `(prefix, module_or_None, reason)`.

    Possible reasons:
      - `"ok"`: untied `lm_head` module discovered and ready for calibration hooking.
      - `"tied_embeddings"`: `tie_word_embeddings=True` or `lm_head.weight` aliases input embeddings.
      - `"not_found"`: model has no recognized `lm_head` module.
    """
    lm_pfx: str | None = None
    lm_mod: Any | None = None
    for chain in _LM_HEAD_ATTR_CHAINS:
        cand = _resolve_attr_chain(model, chain)
        if cand is not None:
            lm_pfx = chain
            lm_mod = cand
            break

    if lm_mod is None:
        return None, None, "not_found"

    emb_mod = _find_input_embedding_module(model)
    lm_w = getattr(lm_mod, "weight", None)
    emb_w = getattr(emb_mod, "weight", None) if emb_mod is not None else None
    if lm_w is not None and emb_w is not None:
        if _weights_are_aliased(lm_w, emb_w):
            return lm_pfx, None, "tied_embeddings"
        return lm_pfx, lm_mod, "ok"

    tie_cfg, _ = read_config_tie_word_embeddings((getattr(model, "config", None), model_dir))
    if tie_cfg is True:
        return lm_pfx, None, "tied_embeddings"

    return lm_pfx, lm_mod, "ok"


class LmHeadHessianAccumulator:
    """Exact FP64 second-moment accumulator `H = (1 / N) * X^T X` + optional softmax Fisher `E[p(1-p)]`."""

    def __init__(self, prefix: str, *, capture_fisher: bool = False) -> None:
        self.prefix = prefix
        self.capture_fisher = bool(capture_fisher)
        self._gram_f64: Any | None = None
        self.n_tokens: int = 0
        self.hidden_size: int = 0
        self._fisher_f64: Any | None = None
        self._fisher_n_tokens: int = 0
        self.vocab_size: int = 0

    def update(self, x: Any, logits: Any | None = None) -> None:
        import torch

        x_2d = x.detach().reshape(-1, int(x.shape[-1]))
        n_tok = int(x_2d.shape[0])
        if n_tok == 0:
            return
        d_dim = int(x_2d.shape[-1])
        if self.hidden_size and d_dim != self.hidden_size:
            raise ValueError(
                f"lm_head calibration input hidden_size changed from {self.hidden_size} to {d_dim}"
            )
        xf = x_2d.float()
        gram = torch.matmul(xf.T, xf).to(device="cpu").to(dtype=torch.float64)
        if self._gram_f64 is None:
            self._gram_f64 = gram.clone() if hasattr(gram, "clone") else gram
            self.hidden_size = d_dim
        else:
            self._gram_f64.add_(gram)
        self.n_tokens += n_tok
        if self.capture_fisher and logits is not None:
            self.update_logits(logits)

    def update_logits(self, logits: Any, *, chunk_tokens: int = 256) -> None:
        """Accumulate exact diagonal softmax Fisher `sum_t p_t(v)*(1 - p_t(v))` in bounded VRAM."""
        import torch

        if not self.capture_fisher or logits is None:
            return
        lg = logits[0] if isinstance(logits, tuple) else logits
        if not hasattr(lg, "ndim") or int(lg.ndim) < 2:
            return
        lg_2d = lg.detach().reshape(-1, int(lg.shape[-1]))
        n_tok = int(lg_2d.shape[0])
        if n_tok == 0:
            return
        v_dim = int(lg_2d.shape[-1])
        if self.vocab_size and v_dim != self.vocab_size:
            raise ValueError(f"lm_head calibration logits vocab_size changed from {self.vocab_size} to {v_dim}")
        step = max(1, int(chunk_tokens))
        for i0 in range(0, n_tok, step):
            p = torch.softmax(lg_2d[i0 : i0 + step].float(), dim=-1)
            f_blk = (p * (1.0 - p)).clamp_min_(0.0).sum(dim=0).to(device="cpu").to(dtype=torch.float64)
            if self._fisher_f64 is None:
                self._fisher_f64 = f_blk.clone()
                self.vocab_size = v_dim
            else:
                self._fisher_f64.add_(f_blk)
            del p, f_blk
        self._fisher_n_tokens += n_tok

    def finalize(self) -> tuple[Any, int, int]:
        import torch

        if self.n_tokens <= 0 or self._gram_f64 is None:
            raise RuntimeError(
                f"lm_head calibration hook ({self.prefix}) recorded 0 tokens; "
                "refusing to write empty hessian_lm_head.pt."
            )
        h_mat = self._gram_f64 / float(self.n_tokens)
        h_mat = (0.5 * (h_mat + h_mat.transpose(-1, -2))).contiguous()
        if not bool(torch.isfinite(h_mat).all().item()):
            raise RuntimeError(f"lm_head Hessian ({self.prefix}) contains NaN or Inf values.")
        if float(h_mat.abs().sum().item()) <= 0.0:
            raise RuntimeError(f"lm_head Hessian ({self.prefix}) is identically zero; refusing to save.")
        return h_mat, self.n_tokens, self.hidden_size

    def finalize_fisher(self) -> tuple[Any, int, int] | None:
        import torch

        if not self.capture_fisher or self._fisher_f64 is None or self._fisher_n_tokens <= 0:
            return None
        f_mean = (self._fisher_f64 / float(self._fisher_n_tokens)).contiguous()
        if not bool(torch.isfinite(f_mean).all().item()):
            raise RuntimeError(f"lm_head Fisher ({self.prefix}) contains NaN or Inf values.")
        if float(f_mean.sum().item()) <= 0.0:
            raise RuntimeError(f"lm_head Fisher ({self.prefix}) is identically zero; refusing to save.")
        return f_mean, self._fisher_n_tokens, self.vocab_size


def save_pt_atomic(payload: Any, dest: pathlib.Path) -> pathlib.Path:
    """Atomically write a PyTorch `.pt` payload via an open exclusive temp stream + `os.replace()`."""
    import torch

    return atomic_write_binary_stream(pathlib.Path(dest), "save_pt_atomic", lambda tf: torch.save(payload, tf))


def validate_moe_layer_hessians(
    lid: int,
    experts_pfx: str,
    h_gu_raw: Any,
    h_dn_raw: Any,
    hits_l: Any,
) -> None:
    """Fail closed if a routed MoE layer captured zero token hits or all-zero Hessians."""
    if float(hits_l.sum().item()) <= 0.0:
        raise RuntimeError(
            f"MoE layer {lid} ({experts_pfx}) recorded 0 calibration token hits across all experts; "
            "refusing to fall back to identity Hessian while stamping used_hessian=true."
        )
    # A single nonzero expert is enough. Avoid an absolute-value copy of the entire stack.
    if not all(any(h.abs().sum().item() > 0 for h in stack) for stack in (h_gu_raw, h_dn_raw)):
        raise RuntimeError(
            f"MoE layer {lid} ({experts_pfx}) accumulated empty Hessians "
            "refusing to fall back to identity Hessian while stamping used_hessian=true."
        )


def save_moe_layer_hessian(
    save_dir: pathlib.Path,
    lid: int,
    experts_pfx: str,
    h_gu_raw: Any,
    h_dn_raw: Any,
    hits_l: Any,
    *,
    extra_dense: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Validate and atomically persist `layer_{lid:03d}.pt` for a routed MoE (or hybrid) layer."""
    validate_moe_layer_hessians(lid, experts_pfx, h_gu_raw, h_dn_raw, hits_l)
    payload: dict[str, Any] = {"gate_up": h_gu_raw, "down": h_dn_raw, "hits": hits_l}
    if extra_dense:
        payload.update(extra_dense)
    return save_pt_atomic(payload, save_dir / f"layer_{lid:03d}.pt")


def save_dense_layer_hessian(
    save_dir: pathlib.Path,
    lid: int,
    h_dict: dict[str, Any],
) -> pathlib.Path:
    """Validate non-empty dense Hessian dict and atomically persist `layer_{lid:03d}.pt`."""
    if not h_dict:
        raise RuntimeError(f"Dense layer {lid} yielded zero Hessian matrices; refusing to write empty layer file.")
    return save_pt_atomic(h_dict, save_dir / f"layer_{lid:03d}.pt")


def save_lm_head_hessian(
    save_dir: pathlib.Path,
    h_f64: Any,
    *,
    prefix: str,
    n_tokens: int,
    hidden_size: int,
) -> pathlib.Path:
    """Atomically persist `hessian_lm_head.pt` compatible with `utq.embed_head.plan.resolve_lm_head_hessian_path`."""
    payload = {
        "H": h_f64,
        "n_tokens": int(n_tokens),
        "hidden_size": int(hidden_size),
        "prefix": str(prefix),
        "dtype": "float64",
        "schema_version": "utq.hessian_lm_head.v1",
    }
    return save_pt_atomic(payload, save_dir / "hessian_lm_head.pt")


def save_lm_head_fisher(
    save_dir: pathlib.Path,
    fisher_f64: Any,
    *,
    prefix: str,
    n_tokens: int,
    vocab_size: int,
) -> pathlib.Path:
    """Atomically persist `lm_head_fisher.pt` (diagonal softmax Fisher `E[p(1-p)]`) beside `hessian_lm_head.pt`."""
    payload = {
        "fisher": fisher_f64,
        "n_tokens": int(n_tokens),
        "vocab_size": int(vocab_size),
        "prefix": str(prefix),
        "dtype": "float64",
        "schema_version": "utq.lm_head_fisher.v1",
    }
    return save_pt_atomic(payload, save_dir / "lm_head_fisher.pt")


def log_lm_head_skip(prefix: str | None, reason: str) -> None:
    """Emit a concise stderr note explaining why `hessian_lm_head.pt` was skipped."""
    if reason == "tied_embeddings":
        print(
            f"utq: skipping hessian_lm_head.pt capture ({prefix or 'lm_head'} is tied to word embeddings)",
            file=sys.stderr,
            flush=True,
        )
    elif reason == "partial_layers_subset":
        print(
            "utq: skipping streamed hessian_lm_head.pt capture "
            "(partial --layers subset omits final layer)",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            "utq: skipping hessian_lm_head.pt capture (no lm_head module discovered on model)",
            file=sys.stderr,
            flush=True,
        )


def _sha256_path(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    hash_file(h, path)
    return h.hexdigest()


def write_hessian_pack_metadata_and_manifest(
    save_dir: pathlib.Path,
    *,
    model_dir_name: str,
    model_fingerprint: str,
    scope: str,
    layer_ids: list[int],
    n_total_layers: int,
    cal_docs: int,
    cal_len: int,
    cal_file_name: str,
    cal_file_sha256: str,
    cal_shuffle_seed: int | None,
    trust_remote_code: bool,
    stream_layers: bool,
    stream_from_disk: bool = False,
    gpus: list[int] | None,
    lm_head_status: dict[str, Any],
    mix_cal_files: list[dict[str, str]] | None = None,
    chat_template: str | None = None,
    deterministic: bool = False,
    seed: int = 0x55545131,
) -> dict[str, Any]:
    """Write `hessian_meta.json` and deterministic `MANIFEST.sha256` atomically into `save_dir`."""
    save_dir = assert_safe_output_dir(pathlib.Path(save_dir), "write_hessian_pack_metadata_and_manifest")
    present_layer_ids = [
        int(lid)
        for lid in sorted(set(layer_ids))
        if (save_dir / f"layer_{int(lid):03d}.pt").is_file()
    ]
    run_layer_files = [f"layer_{lid:03d}.pt" for lid in present_layer_ids]
    lm_file_name: str | None = None
    lm_fisher_name: str | None = None
    if lm_head_status.get("captured"):
        cand = str(lm_head_status.get("file") or "hessian_lm_head.pt")
        if (save_dir / cand).is_file():
            lm_file_name = cand
        fcand = lm_head_status.get("fisher_file")
        if isinstance(fcand, str) and fcand and (save_dir / fcand).is_file():
            lm_fisher_name = fcand
        else:
            (save_dir / "lm_head_fisher.pt").unlink(missing_ok=True)
    elif lm_head_status.get("reason") != "all_layers_resumed":
        (save_dir / "hessian_lm_head.pt").unlink(missing_ok=True)
        (save_dir / "lm_head_fisher.pt").unlink(missing_ok=True)

    meta = {
        "format": "utq.hessian_pack.v1",
        "model_dir_name": model_dir_name,
        "model_fingerprint": model_fingerprint,
        "scope": scope,
        "layers": present_layer_ids,
        "num_total_layers": int(n_total_layers),
        "layer_files": run_layer_files,
        "cal_docs": int(cal_docs),
        "cal_len": int(cal_len),
        "cal_file": cal_file_name,
        "cal_file_sha256": cal_file_sha256,
        "cal_shuffle_seed": cal_shuffle_seed,
        "trust_remote_code": bool(trust_remote_code),
        "stream_layers": bool(stream_layers),
        "deterministic": deterministic,
        "seed": seed,
        "gpus": [int(g) for g in gpus] if gpus is not None else None,
        "lm_head_hessian": dict(lm_head_status),
    }
    if stream_from_disk:
        meta["stream_from_disk"] = True
    if mix_cal_files:
        meta["mix_cal_files"] = list(mix_cal_files)
    if chat_template is not None and chat_template != "off":
        meta["chat_template"] = str(chat_template)
    meta_path = save_dir / "hessian_meta.json"
    write_text_atomic(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")

    manifest_paths = [save_dir / fname for fname in run_layer_files]
    if lm_file_name is not None:
        manifest_paths.append(save_dir / lm_file_name)
    if lm_fisher_name is not None:
        manifest_paths.append(save_dir / lm_fisher_name)
    manifest_paths.append(meta_path)
    manifest_files = sorted(manifest_paths, key=lambda p: p.name)
    entries: list[str] = []
    file_hashes: dict[str, str] = {}
    for fp in manifest_files:
        dig = _sha256_path(fp)
        file_hashes[fp.name] = dig
        entries.append(f"{dig}  {fp.name}\n")
    manifest_path = save_dir / "MANIFEST.sha256"
    write_text_atomic(manifest_path, "".join(entries))
    manifest_sha = _sha256_path(manifest_path)
    return {
        "meta_path": str(meta_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "layer_files": run_layer_files,
        "manifest_files": sorted(file_hashes.keys()),
        "file_sha256": file_hashes,
        "meta": meta,
    }


def persist_wave_hessians_only(
    save_dir: pathlib.Path,
    wave: list[int],
    *,
    use_moe_on_layer: dict[int, bool],
    moe_specs: dict[int, _MoeLayerSpec],
    H_cpu: dict[tuple[int, str], Any],
    moe_H_gu: dict[int, Any],
    moe_H_dn: dict[int, Any],
    moe_hits: dict[int, Any],
    wave_linears: dict[int, list[tuple[str, str, str, Any]]],
) -> None:
    """Persist per-layer dense, MoE, or hybrid FP64 Hessians from a captured wave without quantizing."""
    for lid in wave:
        save_h_dict: dict[str, Any] = {}
        for _pfx, hkey, _sug, _mod in wave_linears.get(lid, ()):
            if hkey in save_h_dict:
                continue
            if (lid, hkey) not in H_cpu:
                raise RuntimeError(
                    f"Layer {lid} linear group {hkey!r} recorded 0 calibration tokens; "
                    "refusing to write incomplete layer Hessian file."
                )
            save_h_dict[hkey] = H_cpu.pop((lid, hkey))
        if use_moe_on_layer[lid]:
            save_moe_layer_hessian(
                save_dir,
                lid,
                moe_specs[lid].experts_pfx,
                moe_H_gu.pop(lid).cpu(),
                moe_H_dn.pop(lid).cpu(),
                moe_hits.pop(lid).cpu(),
                extra_dense=save_h_dict or None,
            )
        else:
            save_dense_layer_hessian(save_dir, lid, save_h_dict)


def setup_lm_head_capture(
    model: Any,
    *,
    model_dir: pathlib.Path,
    save_hessians_dir: pathlib.Path | None,
    stream_layers: bool,
    layer_ids: list[int],
    n_total: int,
    will_run_forward: bool,
    capture_fisher: bool = False,
    force_capture: bool = False,
) -> tuple[str | None, Any | None, LmHeadHessianAccumulator | None, str]:
    """Resolve `lm_head` hooking plan for calibration runs that persist Hessians or quantize `lm_head` inline."""
    if save_hessians_dir is None and not force_capture:
        return None, None, None, "disabled"
    if not will_run_forward:
        return None, None, None, "all_layers_resumed"
    lm_pfx, lm_mod, lm_reason = discover_lm_head(model, model_dir)
    if lm_mod is not None and stream_layers and (n_total - 1) not in layer_ids:
        log_lm_head_skip(lm_pfx, "partial_layers_subset")
        return lm_pfx, None, None, "partial_layers_subset"
    if lm_mod is None:
        log_lm_head_skip(lm_pfx, lm_reason)
        return lm_pfx, None, None, lm_reason
    return lm_pfx, lm_mod, LmHeadHessianAccumulator(lm_pfx or "lm_head", capture_fisher=capture_fisher), "ok"


def finalize_saved_hessian_pack(
    save_dir: pathlib.Path,
    *,
    lm_head_acc: LmHeadHessianAccumulator | None,
    lm_pfx: str | None,
    lm_reason: str,
    model_dir_name: str,
    model_fingerprint: str,
    scope: str,
    layer_ids: list[int],
    n_total: int,
    cal_docs_n: int,
    cal_len: int,
    cal_file_name: str,
    cal_file_sha256: str,
    cal_shuffle_seed: int | None,
    trust_remote_code: bool,
    stream_layers: bool,
    stream_from_disk: bool = False,
    gpus: list[int] | None,
    mix_cal_files: list[dict[str, str]] | None = None,
    chat_template: str | None = None,
    deterministic: bool = False,
    seed: int = 0x55545131,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Finalize optional `hessian_lm_head.pt`, `lm_head_fisher.pt`, `hessian_meta.json`, and `MANIFEST.sha256`."""
    if lm_head_acc is not None:
        h_lm, n_toks, h_dim = lm_head_acc.finalize()
        lm_path = save_lm_head_hessian(
            save_dir, h_lm, prefix=lm_head_acc.prefix, n_tokens=n_toks, hidden_size=h_dim
        )
        lm_status: dict[str, Any] = {
            "captured": True,
            "file": lm_path.name,
            "prefix": lm_head_acc.prefix,
            "n_tokens": n_toks,
            "hidden_size": h_dim,
        }
        fisher_res = lm_head_acc.finalize_fisher()
        if fisher_res is not None:
            f_lm, f_toks, v_dim = fisher_res
            f_path = save_lm_head_fisher(
                save_dir, f_lm, prefix=lm_head_acc.prefix, n_tokens=f_toks, vocab_size=v_dim
            )
            lm_status["fisher_file"] = f_path.name
            lm_status["vocab_size"] = v_dim
    else:
        lm_status = {"captured": False, "reason": lm_reason, "prefix": lm_pfx}

    pack_info = write_hessian_pack_metadata_and_manifest(
        save_dir,
        model_dir_name=model_dir_name,
        model_fingerprint=model_fingerprint,
        scope=scope,
        layer_ids=layer_ids,
        n_total_layers=n_total,
        cal_docs=cal_docs_n,
        cal_len=cal_len,
        cal_file_name=cal_file_name,
        cal_file_sha256=cal_file_sha256,
        cal_shuffle_seed=cal_shuffle_seed,
        trust_remote_code=trust_remote_code,
        stream_layers=stream_layers, stream_from_disk=stream_from_disk,
        gpus=gpus,
        lm_head_status=lm_status,
        mix_cal_files=mix_cal_files,
        chat_template=chat_template, deterministic=deterministic, seed=seed,
    )
    return lm_status, pack_info


__all__ = [
    "LmHeadHessianAccumulator",
    "discover_lm_head",
    "finalize_saved_hessian_pack",
    "log_lm_head_skip",
    "persist_wave_hessians_only",
    "save_dense_layer_hessian",
    "save_lm_head_fisher",
    "save_lm_head_hessian",
    "save_moe_layer_hessian",
    "save_pt_atomic",
    "setup_lm_head_capture",
    "validate_moe_layer_hessians",
    "write_hessian_pack_metadata_and_manifest",
]
