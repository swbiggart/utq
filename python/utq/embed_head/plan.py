# SPDX-License-Identifier: Apache-2.0
"""Pre-flight planning, discovery, tied-embedding checks, and Hessian validation for `utq.embed_head`."""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Iterable

from .._core.shard import sha256_file_cached, sha256_file_short
from ..allocate import bpw_to_bpw_x2
from ..pack import (
    UTQ_EMBED_LEAF_NAMES,
    default_codebook_for_bpw_x2,
    valid_bpw_codebook,
)

EMBED_SHARD_NAME = "model-utq-embed.safetensors"
LM_HEAD_SHARD_NAME = "model-utq-lm_head.safetensors"
DEFAULT_ROW_CHUNK = 16384  # Multiple of 32; keeps 250k x 5120 vocab < 3 GiB peak VRAM

_EMBED_WEIGHT_CANDIDATES: tuple[str, ...] = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "transformer.wte.weight",
    "gpt_neox.embed_in.weight",
    "model.tok_embeddings.weight",
    "tok_embeddings.weight",
    "embed_tokens.weight",
    "embed.weight",
)

_LM_HEAD_WEIGHT_CANDIDATES: tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.lm_head.weight",
    "output.weight",
    "embed_out.weight",
    "head.weight",
)

_NON_TEXT_PREFIX_TOKENS: tuple[str, ...] = (
    "visual.",
    "model.visual.",
    ".visual.",
    "vision_tower.",
    ".vision_tower.",
    "vision_model.",
    ".vision_model.",
    "mtp.",
    ".mtp.",
    "audio.",
    ".audio.",
    "speech.",
    ".speech.",
)


def parse_embed_head_bpw(bpw: str | float, flag_name: str = "--bpw") -> int:
    """Parse an exact half-bit bpw (`1.5..6.0` in `0.5` steps) into `bpw_x2` (`3..12`)."""
    if isinstance(bpw, bool):
        raise ValueError(f"invalid {flag_name} {bpw!r}: expected exact half-bit bpw in 1.5..6.0")
    if isinstance(bpw, str):
        raw = bpw.strip()
        if not raw:
            raise ValueError(f"invalid {flag_name}: value must not be empty")
        try:
            fval = float(raw)
        except ValueError as exc:
            raise ValueError(f"invalid {flag_name} {bpw!r}: expected exact half-bit bpw in 1.5..6.0") from exc
        if not math.isfinite(fval):
            raise ValueError(f"invalid {flag_name} {bpw!r}: must be finite")
        return bpw_to_bpw_x2(raw)
    fval = float(bpw)
    if not math.isfinite(fval):
        raise ValueError(f"invalid {flag_name} {bpw!r}: must be finite")
    return bpw_to_bpw_x2(fval)


def resolve_embed_head_codebook(bpw_x2: int, codebook_id: int | None = None) -> int:
    """Resolve canonical `utq.v1` codebook for `bpw_x2` (0=gauss128_i8 <=3.5 bpw, 2=gauss1024_i8 >=4.0 bpw)."""
    if codebook_id is None:
        return default_codebook_for_bpw_x2(bpw_x2)
    cid = int(codebook_id)
    if not valid_bpw_codebook(bpw_x2, cid):
        raise ValueError(
            f"incompatible codebook_id={cid} for bpw={0.5 * bpw_x2:.1f} (bpw_x2={bpw_x2}); "
            "valid pairs are cb=0 for 1.5-3.5 bpw and cb in {1, 2} for 4.0-6.0 bpw"
        )
    return cid


def read_tie_word_embeddings_setting(model_dir: str | pathlib.Path) -> bool | None:
    """Return explicit `tie_word_embeddings` bool from `config.json` (or `text_config`), or `None` if absent."""
    cfg_p = pathlib.Path(model_dir) / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(cfg, dict):
        return None
    if "tie_word_embeddings" in cfg and cfg["tie_word_embeddings"] is not None:
        return bool(cfg["tie_word_embeddings"])
    tcfg = cfg.get("text_config")
    if isinstance(tcfg, dict) and "tie_word_embeddings" in tcfg and tcfg["tie_word_embeddings"] is not None:
        return bool(tcfg["tie_word_embeddings"])
    return None


def read_tie_word_embeddings(
    model_dir: str | pathlib.Path,
    *,
    has_separate_lm_head: bool | None = None,
) -> bool:
    """Return True if embeddings are tied (HF `PretrainedConfig` defaults omitted key to True when no `lm_head`)."""
    setting = read_tie_word_embeddings_setting(model_dir)
    if setting is not None:
        return setting
    cfg_p = pathlib.Path(model_dir) / "config.json"
    if not cfg_p.is_file():
        return False
    if has_separate_lm_head is not None:
        return not bool(has_separate_lm_head)
    return True


def _is_non_text_tensor(name: str) -> bool:
    return any(name.startswith(tok) if not tok.startswith(".") else (tok in name) for tok in _NON_TEXT_PREFIX_TOKENS)


def discover_embed_weight_key(index_keys: Iterable[str]) -> tuple[str, str]:
    """Locate the text token-embedding `.weight` key and its `utq.v1` prefix."""
    key_set = set(index_keys)
    for cand in _EMBED_WEIGHT_CANDIDATES:
        if cand in key_set:
            return cand, cand[: -len(".weight")]

    fallback: list[str] = []
    for k in sorted(key_set):
        if not k.endswith(".weight") or _is_non_text_tensor(k):
            continue
        pfx = k[: -len(".weight")]
        leaf = pfx.rsplit(".", 1)[-1]
        if leaf in UTQ_EMBED_LEAF_NAMES:
            fallback.append(k)
    if len(fallback) == 1:
        k = fallback[0]
        return k, k[: -len(".weight")]
    if len(fallback) > 1:
        raise ValueError(
            f"Ambiguous embed_tokens weight keys found: {fallback}; "
            "cannot determine canonical text embedding tensor"
        )
    raise KeyError(
        "No embed_tokens weight tensor found in checkpoint "
        f"(checked {', '.join(_EMBED_WEIGHT_CANDIDATES[:4])}, ...)"
    )


def discover_lm_head_weight_key(
    index_keys: Iterable[str],
    model_dir: str | pathlib.Path | None = None,
) -> tuple[str, str]:
    """Locate the output `lm_head` `.weight` key and its `utq.v1` prefix (fail-closed on tied embeddings)."""
    key_set = set(index_keys)
    for cand in _LM_HEAD_WEIGHT_CANDIDATES:
        if cand in key_set:
            return cand, cand[: -len(".weight")]

    if model_dir is not None:
        tie_setting = read_tie_word_embeddings_setting(model_dir)
        has_cfg = (pathlib.Path(model_dir) / "config.json").is_file()
        if tie_setting is True:
            raise ValueError(
                f"Cannot quantize lm_head (--lm-head-bpw): config.json in {model_dir} sets "
                "tie_word_embeddings=true and no separate lm_head.weight tensor exists in the checkpoint. "
                "Word embeddings and lm_head are tied — quantize the shared table with --embed-bpw instead "
                "(and omit --lm-head-bpw)."
            )
        if tie_setting is None and has_cfg:
            raise ValueError(
                f"Cannot quantize lm_head (--lm-head-bpw): config.json in {model_dir} omits "
                "tie_word_embeddings (which defaults to true in Hugging Face) and no separate lm_head.weight "
                "tensor exists in the checkpoint. Word embeddings and lm_head are tied — quantize the shared "
                "table with --embed-bpw instead (and omit --lm-head-bpw)."
            )
    raise KeyError(
        "No lm_head weight tensor found in checkpoint "
        f"(checked {', '.join(_LM_HEAD_WEIGHT_CANDIDATES)})."
    )


def resolve_lm_head_hessian_path(
    lm_head_hessian: str | pathlib.Path | None,
    hessian_dir: str | pathlib.Path | None,
) -> pathlib.Path | None:
    """Resolve explicit `--lm-head-hessian` or auto-discover `hessian_lm_head*.pt` in `--hessian-dir`."""
    if lm_head_hessian is not None:
        p = pathlib.Path(lm_head_hessian)
        if not p.is_file():
            raise FileNotFoundError(f"--lm-head-hessian file does not exist: {p}")
        return p

    if hessian_dir is None:
        return None
    hdir = pathlib.Path(hessian_dir)
    if not hdir.is_dir():
        return None

    matches = sorted(p for p in hdir.glob("hessian_lm_head*.pt") if p.is_file())
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise ValueError(
            f"Multiple lm_head Hessian files found in {hdir}: {names}. "
            "Pass --lm-head-hessian PATH explicitly to disambiguate."
        )

    fallback = [hdir / name for name in ("lm_head.pt", "lm_head_hessian.pt") if (hdir / name).is_file()]
    if len(fallback) == 1:
        return fallback[0]
    if len(fallback) > 1:
        names = ", ".join(m.name for m in fallback)
        raise ValueError(
            f"Multiple lm_head Hessian files found in {hdir}: {names}. "
            "Pass --lm-head-hessian PATH explicitly to disambiguate."
        )
    return None


def lm_head_hessian_fingerprint(hessian_path: pathlib.Path | None) -> str:
    """Compute a full-file SHA-256 digest of an `lm_head` `.pt` Hessian file."""
    if hessian_path is None:
        return "none"
    return sha256_file_cached(hessian_path)


def load_lm_head_hessian(path: str | pathlib.Path, expected_dim: int | None = None) -> Any:
    """Load an `lm_head` Hessian `.pt` file supporting `{"H": tensor, ...}` dicts and raw `[D, D]` tensors."""
    import torch

    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"lm_head Hessian file does not exist: {p}")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(obj, torch.Tensor):
        H = obj
    elif isinstance(obj, dict):
        H = None
        for key in ("H", "hessian", "lm_head", "H_lm_head"):
            val = obj.get(key)
            if isinstance(val, torch.Tensor):
                H = val
                break
        if H is None:
            raise KeyError(
                f"lm_head Hessian dict in {p} missing required 'H' tensor "
                f"(available keys: {sorted(str(k) for k in obj.keys())})"
            )
    else:
        raise TypeError(
            f"Unsupported lm_head Hessian payload type {type(obj).__name__} in {p} "
            "(expected a 2D [D, D] torch.Tensor or dict containing 'H')"
        )

    if H.is_complex() or H.dtype == torch.bool or not H.is_floating_point():
        raise ValueError(f"lm_head Hessian in {p} must have a real floating-point dtype, got {H.dtype}")
    if H.ndim != 2 or int(H.shape[0]) != int(H.shape[1]) or int(H.shape[0]) <= 0:
        raise ValueError(f"lm_head Hessian in {p} must be a non-empty square 2D [D, D] tensor, got {tuple(H.shape)}")
    if expected_dim is not None and int(H.shape[0]) != int(expected_dim):
        raise ValueError(
            f"lm_head Hessian dimension {int(H.shape[0])} in {p} != model hidden_size {int(expected_dim)}"
        )

    H64 = H.to(dtype=torch.float64)
    if not bool(torch.isfinite(H64).all().item()):
        raise ValueError(f"lm_head Hessian in {p} contains NaN or Inf values")

    max_abs = float(H64.abs().max().item())
    asym = float((H64 - H64.transpose(-1, -2)).abs().max().item())
    sym_tol = max(1e-4, 1e-3 * max_abs)
    if asym > sym_tol:
        raise ValueError(
            f"lm_head Hessian in {p} is not symmetric (max|H - H^T|={asym:.3e} > tol={sym_tol:.3e})"
        )

    H64 = (0.5 * (H64 + H64.transpose(-1, -2))).contiguous()
    diag = H64.diagonal()
    min_diag = float(diag.min().item())
    if min_diag <= 0.0:
        n_bad = int((diag <= 0.0).sum().item())
        raise ValueError(
            f"lm_head Hessian in {p} has {n_bad} non-positive diagonal entry/entries "
            f"(min_diag={min_diag:.3e}); expected strictly positive diagonal second-moment matrix"
        )
    return H64


def resolve_lm_head_fisher_path(
    lm_head_fisher: str | pathlib.Path | None,
    hessian_dir: str | pathlib.Path | None,
    lm_head_hessian_path: pathlib.Path | None = None,
    *,
    disable_fisher: bool = False,
) -> pathlib.Path | None:
    """Resolve explicit `--lm-head-fisher` or auto-discover `lm_head_fisher*.pt` beside `hessian_lm_head.pt`."""
    if disable_fisher:
        if lm_head_fisher is not None:
            raise ValueError("Cannot combine --lm-head-fisher and --no-lm-head-fisher")
        return None
    if lm_head_fisher is not None:
        p = pathlib.Path(lm_head_fisher)
        if not p.is_file():
            raise FileNotFoundError(f"--lm-head-fisher file does not exist: {p}")
        return p

    # Bind automatic Fisher discovery strictly to the selected lm_head Hessian's directory
    # when one is provided; only fall back to hessian_dir when no lm_head Hessian was given.
    search_dirs: list[pathlib.Path] = []
    target_dir = lm_head_hessian_path.parent if lm_head_hessian_path is not None else hessian_dir
    if target_dir is not None:
        dp = pathlib.Path(target_dir)
        if dp.is_dir():
            search_dirs.append(dp)

    from .._core.paths import assert_contained_file

    def _safe_file(root_dir: pathlib.Path, name: str) -> pathlib.Path | None:
        try:
            return assert_contained_file(root_dir, name, "resolve_lm_head_fisher_path")
        except ValueError:
            return None

    for sdir in search_dirs:
        try:
            meta_path = assert_contained_file(sdir, "hessian_meta.json", "resolve_lm_head_fisher_path")
        except ValueError:
            print(
                f"utq: warning: ignoring uncontained hessian_meta.json in {sdir}; skipping auto Fisher discovery",
                file=sys.stderr,
                flush=True,
            )
            return None
        if meta_path is not None:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                print(
                    f"utq: warning: malformed hessian_meta.json in {sdir}; skipping auto Fisher discovery",
                    file=sys.stderr,
                    flush=True,
                )
                return None
            if not isinstance(meta, dict):
                return None
            lm_info = meta.get("lm_head_hessian")
            if not isinstance(lm_info, dict) or lm_info.get("captured") is not True:
                return None
            if lm_head_hessian_path is not None:
                meta_hfile = lm_info.get("file")
                if not isinstance(meta_hfile, str) or meta_hfile != lm_head_hessian_path.name:
                    return None
            if "fisher_captured" in lm_info and lm_info.get("fisher_captured") is not True:
                return None
            fcand = lm_info.get("fisher_file")
            if isinstance(fcand, str) and fcand and "/" not in fcand and "\\" not in fcand and fcand not in (".", ".."):
                fp = _safe_file(sdir, fcand)
                if fp is not None:
                    return fp
            return None
        matches: list[pathlib.Path] = []
        for cand in sorted(sdir.glob("lm_head_fisher*.pt")):
            safe_p = _safe_file(sdir, cand.name)
            if safe_p is not None:
                matches.append(safe_p)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches)
            raise ValueError(
                f"Multiple lm_head Fisher files found in {sdir}: {names}. "
                "Pass --lm-head-fisher PATH explicitly to disambiguate."
            )
        fb = _safe_file(sdir, "fisher_lm_head.pt")
        if fb is not None:
            return fb
    return None


def load_lm_head_fisher(path: str | pathlib.Path, expected_vocab: int | None = None) -> Any:
    """Load and strictly validate a 1D `[V]` diagonal softmax Fisher tensor from `.pt`."""
    import torch

    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"lm_head Fisher file does not exist: {p}")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(obj, torch.Tensor):
        f_vec = obj
    elif isinstance(obj, dict):
        f_vec = None
        for key in ("fisher", "lm_head_fisher", "row_fisher", "weights"):
            val = obj.get(key)
            if isinstance(val, torch.Tensor):
                f_vec = val
                break
        if f_vec is None:
            raise KeyError(
                f"lm_head Fisher dict in {p} missing required 'fisher' tensor "
                f"(available keys: {sorted(str(k) for k in obj.keys())})"
            )
    else:
        raise TypeError(
            f"Unsupported lm_head Fisher payload type {type(obj).__name__} in {p} "
            "(expected a 1D [V] torch.Tensor or dict containing 'fisher')"
        )
    if f_vec.is_complex() or f_vec.dtype == torch.bool or not f_vec.is_floating_point():
        raise ValueError(f"lm_head Fisher in {p} must have a real floating-point dtype, got {f_vec.dtype}")
    if f_vec.ndim != 1 or int(f_vec.shape[0]) <= 0:
        raise ValueError(f"lm_head Fisher in {p} must be a non-empty 1D [V] tensor, got {tuple(f_vec.shape)}")
    if expected_vocab is not None and int(f_vec.shape[0]) != int(expected_vocab):
        raise ValueError(
            f"lm_head Fisher vocab_size {int(f_vec.shape[0])} in {p} != model vocab_size {int(expected_vocab)}"
        )
    f64 = f_vec.to(dtype=torch.float64).contiguous()
    if not bool(torch.isfinite(f64).all().item()):
        raise ValueError(f"lm_head Fisher in {p} contains NaN or Inf values")
    if float(f64.min().item()) < 0.0:
        raise ValueError(f"lm_head Fisher in {p} contains negative values (min={float(f64.min().item()):.3e})")
    if float(f64.sum().item()) <= 0.0:
        raise ValueError(f"lm_head Fisher in {p} has non-positive sum; expected strictly positive weights")
    return f64


@dataclass(frozen=True)
class EmbedHeadPlan:
    """Validated pre-flight plan for `embed_tokens` and/or `lm_head` quantization."""

    embed_weight_key: str | None = None
    embed_prefix: str | None = None
    embed_shape: tuple[int, int] | None = None
    embed_rate_x2: int | None = None
    embed_cb_id: int | None = None

    lm_head_weight_key: str | None = None
    lm_head_prefix: str | None = None
    lm_head_shape: tuple[int, int] | None = None
    lm_head_rate_x2: int | None = None
    lm_head_cb_id: int | None = None
    lm_head_hessian_path: pathlib.Path | None = None
    lm_head_hessian_fp: str = "none"
    lm_head_fisher_path: pathlib.Path | None = None
    lm_head_fisher_fp: str = "none"


def validate_embed_head_plan(
    *,
    model_dir: str | pathlib.Path,
    embed_rate: str | float | None = None,
    lm_head_rate: str | float | None = None,
    lm_head_hessian: str | pathlib.Path | None = None,
    lm_head_fisher: str | pathlib.Path | None = None,
    no_lm_head_fisher: bool = False,
    hessian_dir: str | pathlib.Path | None = None,
    cb_id: int | None = None,
    allow_no_hessian: bool = False,
    index: Any | None = None,
    validate_hessian_contents: bool | None = None,
) -> EmbedHeadPlan:
    """Validate `--embed-bpw`, `--lm-head-bpw`, `--lm-head-hessian`, and optional Fisher upfront."""
    if lm_head_hessian is not None and lm_head_rate is None:
        raise ValueError("--lm-head-hessian requires --lm-head-bpw")
    if lm_head_fisher is not None and lm_head_rate is None:
        raise ValueError("--lm-head-fisher requires --lm-head-bpw")
    if lm_head_fisher is not None and no_lm_head_fisher:
        raise ValueError("Cannot combine --lm-head-fisher and --no-lm-head-fisher")

    if embed_rate is None and lm_head_rate is None:
        return EmbedHeadPlan()

    mdir = pathlib.Path(model_dir)
    if index is None:
        from ..adapters.base import SafetensorsIndex

        index = SafetensorsIndex(mdir)
    keys = index.keys()

    e_key = e_pfx = None
    e_shape: tuple[int, int] | None = None
    e_rx2 = e_cid = None
    if embed_rate is not None:
        from .._core.model_specs import config_has_ple_layers

        cfg_p = mdir / "config.json"
        if cfg_p.is_file():
            try:
                mcfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                mcfg = None
            if config_has_ple_layers(mcfg):
                raise ValueError(
                    "Refusing --embed-bpw on a model with PLE N-gram layers (ple_layer_ids): "
                    "PLE reverse_embedding indexes embed_tokens directly and requires exact BF16 embed_tokens."
                )
        e_rx2 = parse_embed_head_bpw(embed_rate, "--embed-bpw")
        e_cid = resolve_embed_head_codebook(e_rx2, cb_id)
        e_key, e_pfx = discover_embed_weight_key(keys)
        raw_sh = index.dequant_shape(e_key)
        if len(raw_sh) != 2 or int(raw_sh[0]) <= 0 or int(raw_sh[1]) <= 0:
            raise ValueError(f"Expected 2D [V, D] tensor for {e_key!r}, got shape {raw_sh}")
        e_shape = (int(raw_sh[0]), int(raw_sh[1]))

    h_key = h_pfx = None
    h_shape: tuple[int, int] | None = None
    h_rx2 = h_cid = None
    h_path: pathlib.Path | None = None
    h_fp = "none"
    f_path: pathlib.Path | None = None
    f_fp = "none"
    if lm_head_rate is not None:
        h_rx2 = parse_embed_head_bpw(lm_head_rate, "--lm-head-bpw")
        h_cid = resolve_embed_head_codebook(h_rx2, cb_id)
        h_key, h_pfx = discover_lm_head_weight_key(keys, model_dir=mdir)
        raw_sh = index.dequant_shape(h_key)
        if len(raw_sh) != 2 or int(raw_sh[0]) <= 0 or int(raw_sh[1]) <= 0:
            raise ValueError(f"Expected 2D [V, D] tensor for {h_key!r}, got shape {raw_sh}")
        h_shape = (int(raw_sh[0]), int(raw_sh[1]))

        h_path = resolve_lm_head_hessian_path(lm_head_hessian, hessian_dir)
        if h_path is None and not allow_no_hessian:
            raise ValueError(
                "Refusing to quantize lm_head without a Hessian (no-LDLQ degrades logit KL significantly). "
                "Pass --lm-head-hessian <path>, place hessian_lm_head*.pt inside --hessian-dir, "
                "or explicitly pass --allow-rtn-fallback for RTN ablation."
            )
        should_validate = (
            bool(validate_hessian_contents)
            if validate_hessian_contents is not None
            else (importlib.util.find_spec("torch") is not None)
        )
        if h_path is not None and should_validate:
            pkg = sys.modules.get("utq.embed_head")
            loader = (
                getattr(pkg, "load_lm_head_hessian", load_lm_head_hessian)
                if pkg is not None
                else load_lm_head_hessian
            )
            h_checked = loader(h_path, expected_dim=h_shape[1])
            del h_checked
        h_fp = lm_head_hessian_fingerprint(h_path)

        f_path = resolve_lm_head_fisher_path(
            lm_head_fisher, hessian_dir, h_path, disable_fisher=no_lm_head_fisher
        )
        if f_path is not None:
            if should_validate:
                f_checked = load_lm_head_fisher(f_path, expected_vocab=h_shape[0])
                del f_checked
            f_fp = lm_head_hessian_fingerprint(f_path)
            h_fp = f"{h_fp}+fisher:{sha256_file_short(f_path)}"

    return EmbedHeadPlan(
        embed_weight_key=e_key,
        embed_prefix=e_pfx,
        embed_shape=e_shape,
        embed_rate_x2=e_rx2,
        embed_cb_id=e_cid,
        lm_head_weight_key=h_key,
        lm_head_prefix=h_pfx,
        lm_head_shape=h_shape,
        lm_head_rate_x2=h_rx2,
        lm_head_cb_id=h_cid,
        lm_head_hessian_path=h_path,
        lm_head_hessian_fp=h_fp,
        lm_head_fisher_path=f_path,
        lm_head_fisher_fp=f_fp,
    )
