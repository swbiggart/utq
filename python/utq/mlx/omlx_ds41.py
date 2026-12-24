# SPDX-License-Identifier: Apache-2.0
"""Pinned oMLX 0.8.7/0.8.8 loader for DeepSeek-V4.1 UTQ (K=1, K=2 DualRate, UTQ dense, DSpark MTP, SSD Engram)."""
from __future__ import annotations

from contextlib import ExitStack
import gc
import hashlib
import inspect
import json
import logging
from pathlib import Path
import re
from typing import Any

from .._core.env import env_bool
from .._core.overlay import POLICY_MLX, open_overlay_base
from .._core.paths import read_safetensors_header, require_safe_rel_path
from ..pack import verify_utq_dir
from ._state import _pkg
from .deepseek_v41 import (
    _get_utq_mlx_grouped_linear_cls, is_ds41_mtp_prefix,
    parse_woa_group_prefix, translate_ds41_dense_prefix,
)
from .ds41_engram_resolve import collect_omlx_engram_descriptors, scan_omlx_base_shards
from .embedding import _get_utq_mlx_embedding_cls
from .layout import _get_default_mlx_layout, transcode_to_lane_major
from .linear import _get_utq_mlx_linear_cls
from .moe import _get_utq_mlx_switch_glu_cls
from .omlx_ds41_hooks import (
    _UTQHeadWeightSentinel, _attach_omlx_engram, _install_ds41_hooks, _setup_ds41_dual_rate,
)
from .per_expert import _get_utq_mlx_per_expert_switch_glu_cls
from .siblings import _wire_sibling_groups
from .skeleton import _get_mlx_submodule, _group_moe_triplets

_LOG = logging.getLogger("omlx.utq.ds41")

# Identical across oMLX 0.8.7 and 0.8.8. Core modules are required for native loading;
# decode_fused is optional (drifting decode_fused degrades cleanly to fused=False).
_DS41_CORE_PINS: tuple[tuple[str, str], ...] = (
    ("model", "a59f3ffee0f790f52eca39d0444fe6da376b7d05be71bd6ecd862e11abacb7fe"),
    ("language", "2ca8882bda187b2699b841ef191f981b7250038d4183d29726d2df13f32a599f"),
    ("loading", "7adb1f2bb8c4f5829c7c5b5829b1772fba7ca7eb99a53285a709f075706a3735"),
    ("convert", "c08f8b21e63ad5612f3392302545007462044096fca3f5a51bdb33435bb86e7c"),
    ("dspark", "ac7e7efa39251e132cbb3f6fc6c1595dcc372a3186b82c9a1977ea102e8e761c"),
    ("head", "16b7ecaef122021221b650126decb2a4f6525735df1d0e20846ba1de333a033a"),
    ("engram", "60839fa9ebdf312fb227bb96fbac34effeff9c91a24e14b37c282667d3d0de97"),
)
_DS41_FUSED_PINS: tuple[tuple[str, str], ...] = (
    ("decode_fused", "af1d5a41aa3592dc471e362a321bb1e88ef485fa060e6953fb54ab17d5c360b8"),
)
_DS41_PINS: tuple[tuple[str, str], ...] = _DS41_CORE_PINS + _DS41_FUSED_PINS

_EXPERT_KEY_RX = re.compile(r"^((?:layers|mtp)\.\d+\.ffn\.experts)\.(\d+)\.(w[123])\.(weight|scale|scales|biases)$")
_MOE_PARENT_RX = re.compile(r"^(?:language_model\.)?(?:layers\.(\d+)|mtp\.(\d+))\.ffn\.experts$")


def is_ds41_checkpoint(name: str | Path) -> bool:
    """Return True if `name` is a UTQ checkpoint whose config declares `model_type == 'deepseek_v41'`."""
    mdir = Path(name)
    if not (mdir / "utq_config.json").is_file():
        return False
    for cand in (mdir / "config.json", mdir / "base_weights" / "config.json"):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8")).get("model_type") == "deepseek_v41"
            except Exception:
                return False
    return False


def _import_ds41_mods(verify_pins: bool) -> dict[str, Any]:
    from .omlx import _PinError

    try:
        from omlx.patches.deepseek_v41 import (
            config, convert, decode_fused, decode_moe, decode_nax, dspark,
            engram, head, language, loading, model, mtp, processing, quantization, storage,
        )
    except Exception as exc:
        err = _PinError(f"missing oMLX deepseek_v41 core modules: {exc}")
        err.core = True  # type: ignore[attr-defined]
        raise err from exc
    if not callable(getattr(decode_fused, "supported", None)):
        err = _PinError("missing required omlx.patches.deepseek_v41.decode_fused.supported")
        err.core = True  # type: ignore[attr-defined]
        raise err

    mods = {
        "config": config, "convert": convert, "decode_fused": decode_fused, "decode_moe": decode_moe,
        "decode_nax": decode_nax, "dspark": dspark, "engram": engram, "head": head, "language": language,
        "loading": loading, "model": model, "mtp": mtp, "processing": processing,
        "quantization": quantization, "storage": storage,
    }
    def _check_group(pins: tuple[tuple[str, str], ...], *, is_core: bool) -> None:
        for key, digest in pins:
            try:
                got = hashlib.sha256(inspect.getsource(mods[key]).encode()).hexdigest()
            except Exception as exc:
                err = _PinError(f"cannot fingerprint omlx.patches.deepseek_v41.{key}: {exc}")
                err.core = is_core  # type: ignore[attr-defined]
                raise err from exc
            if got != digest:
                err = _PinError(f"unexpected omlx.patches.deepseek_v41.{key} source")
                err.core = is_core  # type: ignore[attr-defined]
                raise err

    _check_group(_DS41_CORE_PINS, is_core=True)
    if verify_pins:
        _check_group(_DS41_FUSED_PINS, is_core=False)
    return mods


def _is_moe_triplet_per_expert(
    role_pfxs: dict[str, str], tensors_cfg: dict[str, dict[str, Any]], weight_map: dict[str, str],
    st_map: dict[str, Any] | None = None,
) -> bool:
    return any(
        bool(tensors_cfg[rp].get("per_expert")) or f"{rp}.trellis_flat" in weight_map
        or (st_map is not None and f"{rp}.trellis_flat" in st_map)
        for rp in role_pfxs.values()
    )


def _ds41_moe_path(parent_pfx: str, n_layers: int) -> str | None:
    m = _MOE_PARENT_RX.match(parent_pfx)
    if m is None:
        return None
    if m.group(1) is not None:
        lid = int(m.group(1))
        if lid >= n_layers:
            return f"language_model.mtp.{lid - n_layers}.ffn.experts"
        return f"language_model.layers.{lid}.ffn.experts"
    return f"language_model.mtp.{int(m.group(2))}.ffn.experts"


def _ds41_dense_path(pfx: str, n_layers: int, conv_mod: Any) -> str:
    tr = translate_ds41_dense_prefix(pfx, n_layers=n_layers, vlm_style=False)
    if tr is not None:
        return tr
    return pfx if pfx.startswith("language_model.") else conv_mod.mapped(pfx)


def _is_base_key_owned(key: str, utq_owned: set[str], conv_mod: Any) -> bool:
    m = _EXPERT_KEY_RX.match(key)
    if m is not None:
        return conv_mod.mapped(m.group(1)) in utq_owned
    for suf in (".weight", ".scale", ".scales", ".biases"):
        if key.endswith(suf):
            return conv_mod.mapped(key[: -len(suf)]) in utq_owned
    return False


def _stream_base_weights(
    mx: Any, model: Any, raw_cfg: dict[str, Any], base_key_to_path: dict[str, Path],
    skip_keys: set[str], utq_owned: set[str], preserve_mtp: bool, mods: dict[str, Any], loaded_keys: set[str],
) -> None:
    """Stream non-UTQ base/passthrough weights with oMLX `TensorFile` + lossless MXFP8 `repack_weight`."""
    conv, load_mod, storage, quant = mods["convert"], mods["loading"], mods["storage"], mods["quantization"]
    from mlx.utils import tree_flatten

    expected_shapes = {name: tuple(int(d) for d in v.shape) for name, v in tree_flatten(model.parameters())}
    mapping = {
        k: p for k, p in base_key_to_path.items()
        if k not in skip_keys
        and not (k.startswith("mtp.") and not preserve_mtp)
        and not _is_base_key_owned(k, utq_owned, conv)
    }
    readers: dict[Path, Any] = {}
    consumed = {k for k in mapping if k.endswith((".scales", ".biases", ".scale"))}

    def read(k: str) -> tuple[Any, str]:
        p = mapping[k]
        r = readers.get(p)
        if r is None:
            r = storage.TensorFile(p)
            readers[p] = r
        return r.read(k)

    def release_readers() -> None:
        for r in readers.values():
            r.close()
        readers.clear()

    def matrix(k: str, force_dense: bool = False) -> tuple[dict[str, Any], dict[str, Any] | None]:
        prefix = k.removesuffix(".weight")
        fields: dict[str, tuple[Any, str]] = {}
        for fld in ("weight", "scales", "biases", "scale"):
            sib = f"{prefix}.{fld}"
            if sib in mapping:
                fields[fld] = read(sib)
                consumed.add(sib)
        consumed.add(k)
        raw, dtype = fields["weight"]
        spec = conv.source_quantization_spec(raw_cfg, prefix) if dtype == "U32" else None
        scale, s_dt = fields.get("scales") or fields.get("scale") or (None, None)
        bias, b_dt = fields.get("biases") or (None, None)
        return conv.repack_weight(
            raw, dtype, scale, s_dt, force_dense or (f"{prefix}.bias" in mapping),
            bias=bias, bias_dtype=b_dt, spec=spec,
        )

    def _bind(values: dict[str, Any], qspecs: dict[str, dict[str, Any]]) -> None:
        for mname, spec in qspecs.items():
            w, sc, bi = values[f"{mname}.weight"], values[f"{mname}.scales"], values.get(f"{mname}.biases")
            logical = expected_shapes[f"{mname}.weight"]
            packed = (*logical[:-1], logical[-1] * spec["bits"] // 32)
            sc_sh = (*logical[:-1], logical[-1] // spec.get("group_size", 32))
            if tuple(w.shape) != packed or tuple(sc.shape) != sc_sh:
                raise ValueError(f"Invalid packed base projection shape: {mname}")
            qmod = quant.QuantizedProjection(w, sc, biases=bi, **spec)
            load_mod.set_module(model, mname, qmod)
            loaded_keys.update(k for k in (f"{mname}.weight", f"{mname}.scales", f"{mname}.biases") if k in values)
        plain = []
        for k, v in values.items():
            mname = k.rsplit(".", 1)[0]
            if mname in qspecs:
                continue
            if k not in expected_shapes or tuple(v.shape) != expected_shapes[k]:
                raise ValueError(f"Unexpected base tensor shape {k}: {tuple(v.shape)} vs {expected_shapes.get(k)}")
            plain.append((k, v))
            loaded_keys.add(k)
        if plain:
            model.load_weights(plain, strict=False)
        mx.eval(values)

    try:
        text_cfg = raw_cfg.get("text_config", raw_cfg)
        n_groups = 0
        for key in mapping:
            if key in consumed:
                continue
            m = _EXPERT_KEY_RX.match(key)
            if m and m.group(4) == "weight":
                base, _, proj, _ = m.groups()
                n_routed = int(text_cfg["n_routed_experts"])
                cnt = int(text_cfg.get("dspark_n_routed_experts") or n_routed) if base.startswith("mtp.") else n_routed
                vals, spec = [], None
                for e in range(cnt):
                    parts, cur = matrix(f"{base}.{e}.{proj}.weight")
                    if e and cur != spec:
                        raise ValueError(f"Mixed base expert formats under {base}.{proj}")
                    spec = cur
                    vals.append(parts)
                pfx = conv.mapped(f"{base}.{proj}")
                stacked = {f"{pfx}.{nm}": mx.stack([v[nm] for v in vals]) for nm in vals[0]}
                del vals
                release_readers()
                _bind(stacked, {pfx: spec} if spec else {})
                del stacked
            elif key.endswith(".weight"):
                force_dense = key.endswith(
                    ("wo_a.weight", ".markov_head.embed.weight", ".markov_head.head.weight")
                ) or key in ("head.weight", "embed.weight")
                vals, spec = matrix(key, force_dense)
                pfx = conv.mapped(key.removesuffix(".weight"))
                _bind({f"{pfx}.{nm}": v for nm, v in vals.items()}, {pfx: spec} if spec else {})
                del vals
            else:
                raw, dtype = read(key)
                val = storage.decode_array(raw, dtype)
                consumed.add(key)
                _bind({conv.mapped(key): val}, {})
                del raw, val
            n_groups += 1
            if n_groups % 64 == 0:
                release_readers()
                mx.clear_cache()
        leftover = set(mapping) - consumed
        if leftover:
            raise ValueError(f"Unconverted DS4.1 base tensors: {sorted(leftover)[:8]}")
    finally:
        release_readers()


def load_omlx_deepseek_v41(
    model_name: str | Path, *, version: str, fused: bool, hooks: ExitStack | None = None,
    base_dir: str | Path | None = None, engram_dir: str | Path | None = None,
    allow_unverified_base: bool = False,
) -> tuple[Any, Any]:
    """Load a DeepSeek-V4.1 `utq.v1` checkpoint natively into oMLX 0.8.7/0.8.8."""
    from .omlx import _set_install_stats

    mods = _import_ds41_mods(verify_pins=fused)
    mx, nn = _pkg()._require_mlx()
    from mlx.utils import tree_flatten
    from transformers import PreTrainedTokenizerFast
    from omlx.patches.mlx_lm_mtp import get_mtp_depth, is_mtp_active

    mdir = Path(model_name)
    ver = verify_utq_dir(mdir, strict_utq=True, strict_align=False)
    utq_cfg = json.loads((mdir / "utq_config.json").read_text(encoding="utf-8"))
    idx_raw = json.loads((mdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_raw.get("weight_map", {})
    tensors_cfg: dict[str, dict[str, Any]] = utq_cfg["tensors"]
    overlay = open_overlay_base(
        mdir, utq_cfg, explicit_base_dir=base_dir, allow_unverified_base=allow_unverified_base, policy=POLICY_MLX,
    ) if ver["packaging_mode"] == "overlay" else None
    base_path = overlay.base_dir if overlay is not None else None
    cfg_path = (mdir / "config.json") if (mdir / "config.json").is_file() else Path(str(base_path)) / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if raw_cfg.get("model_type") != "deepseek_v41":
        raise ValueError(f"Expected deepseek_v41 config, got {raw_cfg.get('model_type')!r}")

    # Collect passthrough + overlay shard keys via O(header) scan (zero RAM for 188.8 GiB Engram).
    pt_shards = list(utq_cfg.get("passthrough_shards") or [])
    if not pt_shards and base_path is None:
        utq_shard_set = {str(t["shard"]) for t in tensors_cfg.values()}
        pt_shards = sorted({str(s) for s in weight_map.values() if str(s) not in utq_shard_set})
    pt_paths = [require_safe_rel_path(mdir, ps, "utq passthrough shard") for ps in pt_shards]
    base_shards = (list(overlay.shards) if overlay is not None else []) + pt_paths
    base_key_to_path, local_engram_meta = scan_omlx_base_shards(base_shards)
    engram_key_to_path, engram_meta = collect_omlx_engram_descriptors(
        mdir, utq_cfg, raw_cfg, base_key_to_path, local_engram_meta, engram_dir=engram_dir,
    )

    config = mods["config"].ModelConfig.from_dict(raw_cfg)
    tag_cands = [mdir.name, str(utq_cfg.get("base_model") or "")] + ([base_path.name] if base_path else [])
    is_1214 = any(re.search(r"(?<!\d)1214(?!\d)", s) for s in tag_cands)
    if is_1214 and config.n_layers == 40 and config.n_routed_experts == 384:
        config.bos_sink_guard = True
    has_mtp_weights = any(is_ds41_mtp_prefix(p, n_layers=config.n_layers) for p in tensors_cfg) or any(
        k.startswith("mtp.") for k in base_key_to_path
    )
    config.preserve_mtp = bool(has_mtp_weights and (is_mtp_active() or env_bool("UTQ_OMLX_MTP", False)))
    if env_bool("UTQ_OMLX_CED_PREFILL", False) and config.ced_layout_supported():
        config.ced_prefill = True

    model = mods["model"].Model(config)
    if config.preserve_mtp and not is_mtp_active():
        depth = max(int(get_mtp_depth() or 0), int(config.dspark_block_size or 1))
        model.language_model.configure_mtp(True, depth)
    conv, load_mod, storage = mods["convert"], mods["loading"], mods["storage"]

    try:
        # 1. Attach memory-mapped SSD-offloaded Engram tables + background prefetch workers.
        engram_keys, eng_ids = _attach_omlx_engram(model, raw_cfg, engram_key_to_path, engram_meta, mods)
        exp_eng = {int(lid) for lid in (config.engram_layer_ids or ())}
        if exp_eng and eng_ids != exp_eng:
            raise ValueError(f"Incomplete DS4.1 Engram attachment: attached {sorted(eng_ids)}, expected {sorted(exp_eng)}")
        engram_attached = len(eng_ids)

        # 2. Compute UTQ ownership before streaming base weights.
        moe_groups = _group_moe_triplets(tensors_cfg)
        moe_pfx_to_group = {pfx: (par, role) for par, roles in moe_groups.items() for role, pfx in roles.items()}
        moe_parent_to_path: dict[str, str] = {}
        utq_owned: set[str] = set()
        for par in sorted(moe_groups):
            mp = _ds41_moe_path(par, config.n_layers)
            if mp is None or (mp.startswith("language_model.mtp.") and not config.preserve_mtp):
                continue
            moe_parent_to_path[par] = mp
            utq_owned.add(mp)
        for pfx, tinfo in tensors_cfg.items():
            if str(tinfo.get("kind")) == "moe":
                continue
            if not config.preserve_mtp and is_ds41_mtp_prefix(pfx, n_layers=config.n_layers):
                continue
            wg = parse_woa_group_prefix(pfx, n_layers=config.n_layers)
            mp = f"language_model.{wg[0]}" if wg is not None else _ds41_dense_path(pfx, config.n_layers, conv)
            utq_owned.add(mp)

        # 3. Stream non-UTQ base weights (keeping FP8 dense as native MXFP8 QuantizedProjection).
        loaded_keys: set[str] = set()
        _stream_base_weights(
            mx, model, raw_cfg, base_key_to_path, engram_keys, utq_owned, config.preserve_mtp, mods, loaded_keys
        )

        # 4. Stream UTQ shards one by one with immediate cache flush.
        class _UTQHeadModule(nn.Module):
            def __init__(self, proj: Any) -> None:
                super().__init__()
                self.proj = proj
                object.__setattr__(self, "weight", _UTQHeadWeightSentinel(proj))

        by_shard: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for pfx, tinfo in tensors_cfg.items():
            by_shard.setdefault(str(tinfo["shard"]), []).append((pfx, tinfo))

        utq_lin_cls, utq_sw_cls = _get_utq_mlx_linear_cls(), _get_utq_mlx_switch_glu_cls()
        utq_pe_cls, utq_grp_cls = _get_utq_mlx_per_expert_switch_glu_cls(), _get_utq_mlx_grouped_linear_cls()
        pending_moe: dict[str, dict[str, dict[str, Any]]] = {}
        pending_woa: dict[str, dict[int, Any]] = {}
        utq_dense_count, mtp_utq_layers, sw_lim = 0, 0, float(config.swiglu_limit)
        utq_moe_mods: list[Any] = []

        for shard_name, entries in by_shard.items():
            sp = require_safe_rel_path(mdir, shard_name, "utq shard")
            hdr, _, _ = read_safetensors_header(sp)
            meta = hdr.get("__metadata__", {}) or {}
            su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
            orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
            st_map = mx.load(str(sp))
            su_cache: dict[str, Any] = {}
            shard_linears: list[tuple[str, Any]] = []

            for pfx, tinfo in entries:
                kind = str(tinfo["kind"])
                is_pe = bool(tinfo.get("per_expert")) or (f"{pfx}.trellis_flat" in st_map)
                cid = -1 if is_pe else int(tinfo["codebook_id"])
                orig_sh = tinfo.get("orig_shape") or orig_shapes.get(pfx)
                if kind == "moe":
                    par, role = moe_pfx_to_group[pfx]
                    if par not in moe_parent_to_path:
                        continue
                elif not config.preserve_mtp and is_ds41_mtp_prefix(pfx, n_layers=config.n_layers):
                    continue
                sr = st_map.pop(f"{pfx}.scales")
                su_key = f"{pfx}.signs" if f"{pfx}.signs" in st_map else (
                    su_aliases.get(pfx) or tinfo.get("signs_alias")
                )
                su = su_cache.get(su_key)
                if su is None:
                    su = st_map[su_key]
                    su_cache[su_key] = su
                if kind == "moe":
                    grp = pending_moe.setdefault(par, {})
                    if is_pe:
                        tf = st_map.pop(f"{pfx}.trellis_flat")
                        er = st_map.pop(f"{pfx}.expert_bpw_x2")
                        ec = st_map.pop(f"{pfx}.expert_codebook_id")
                        mx.eval(tf, er, ec, sr, su)
                        grp[role] = {
                            "per_expert": True, "trellis_flat": tf, "expert_bpw_x2": er,
                            "expert_codebook_id": ec, "s_row": sr, "s_u": su, "orig_shape": orig_sh,
                        }
                    else:
                        tw = st_map.pop(f"{pfx}.trellis")
                        if (
                            not _is_moe_triplet_per_expert(moe_groups[par], tensors_cfg, weight_map, st_map)
                            and _get_default_mlx_layout() == "lane_major"
                        ):
                            tw = transcode_to_lane_major(tw)
                        mx.eval(tw, sr, su)
                        grp[role] = {"trellis": tw, "s_row": sr, "s_u": su, "cb_id": cid, "orig_shape": orig_sh}
                    if len(grp) == 3:
                        mp = moe_parent_to_path[par]
                        target = _get_mlx_submodule(model, mp)
                        g_st, u_st, d_st = grp["gate"], grp["up"], grp["down"]
                        if any(st.get("per_expert") for st in grp.values()):
                            moe_mod = utq_pe_cls(g_st, u_st, d_st, act_mode=1, swiglu_limit=sw_lim)
                        else:
                            moe_mod = utq_sw_cls(
                                g_st["trellis"], g_st["s_row"], g_st["s_u"], g_st["cb_id"],
                                u_st["trellis"], u_st["s_row"], u_st["s_u"], u_st["cb_id"],
                                d_st["trellis"], d_st["s_row"], d_st["s_u"], d_st["cb_id"],
                                gate_orig_shape=g_st["orig_shape"], up_orig_shape=u_st["orig_shape"],
                                down_orig_shape=d_st["orig_shape"], act_mode=1, swiglu_limit=sw_lim,
                            )
                        exp_w1, exp_w2, exp_w3 = (
                            tuple(int(d) for d in getattr(target, f"w{i}").weight.shape) for i in (1, 2, 3)
                        )
                        got_gu = (moe_mod.num_experts, moe_mod.hidden_dims, moe_mod.input_dims)
                        got_dn = (moe_mod.num_experts, moe_mod.output_dims, moe_mod.hidden_dims)
                        if got_gu != exp_w1 or got_gu != exp_w3 or got_dn != exp_w2:
                            raise ValueError(f"UTQ MoE {par!r} shape mismatch against oMLX DS4.1 skeleton")
                        load_mod.set_module(model, mp, moe_mod)
                        for k, v in tree_flatten(moe_mod.parameters()):
                            loaded_keys.add(f"{mp}.{k}")
                            mx.eval(v)
                        if hasattr(moe_mod, "_bucket_luts"):
                            mx.eval(*moe_mod._bucket_luts)
                        utq_moe_mods.append(moe_mod)
                        mtp_utq_layers += int(mp.startswith("language_model.mtp."))
                        del pending_moe[par]
                    continue

                tw = st_map.pop(f"{pfx}.trellis")
                if kind == "embedding":
                    mp = _ds41_dense_path(pfx, config.n_layers, conv)
                    target = _get_mlx_submodule(model, mp)
                    if target is None or not hasattr(target, "weight"):
                        raise KeyError(f"UTQ DS4.1 embedding {pfx!r} ({mp!r}) not found in oMLX model")
                    emb = _get_utq_mlx_embedding_cls()(tw, sr, su, codebook_id=cid, orig_shape=orig_sh)
                    if (emb.num_embeddings, emb.dims) != tuple(int(d) for d in target.weight.shape):
                        raise ValueError(f"UTQ DS4.1 embedding {pfx!r} shape mismatch")
                    load_mod.set_module(model, mp, emb)
                    loaded_keys.update((f"{mp}.trellis", f"{mp}.s_row", f"{mp}.s_u"))
                    mx.eval(emb.trellis, emb.s_row, emb.s_u)
                    continue
                if kind != "dense":
                    raise NotImplementedError(f"Unsupported UTQ DS4.1 tensor kind={kind!r} for {pfx!r}")
                wg = parse_woa_group_prefix(pfx, n_layers=config.n_layers)
                if wg is not None:
                    lin = utq_lin_cls(tw, sr, su, codebook_id=cid, orig_shape=orig_sh)
                    lin._exact_rows = bool(config.preserve_mtp)
                    mx.eval(lin.trellis, lin.s_row, lin.s_u)
                    pending_woa.setdefault(f"language_model.{wg[0]}", {})[wg[1]] = lin
                    utq_dense_count += 1
                    continue
                mp = _ds41_dense_path(pfx, config.n_layers, conv)
                target = _get_mlx_submodule(model, mp)
                if target is None or not hasattr(target, "weight"):
                    raise KeyError(f"UTQ DS4.1 target {pfx!r} ({mp!r}) not found in oMLX model")
                lin = utq_lin_cls(tw, sr, su, codebook_id=cid, orig_shape=orig_sh)
                if (lin.out_features, lin.in_features) != tuple(int(d) for d in target.weight.shape):
                    raise ValueError(f"UTQ DS4.1 linear {pfx!r} shape mismatch")
                lin._exact_rows = bool(config.preserve_mtp)
                if mp == "language_model.head":
                    load_mod.set_module(model, mp, _UTQHeadModule(lin))
                    loaded_keys.update((f"{mp}.proj.trellis", f"{mp}.proj.s_row", f"{mp}.proj.s_u"))
                else:
                    load_mod.set_module(model, mp, lin)
                    shard_linears.append((mp, lin))
                    loaded_keys.update((f"{mp}.trellis", f"{mp}.s_row", f"{mp}.s_u"))
                mx.eval(lin.trellis, lin.s_row, lin.s_u)
                utq_dense_count += 1

            _wire_sibling_groups(shard_linears, model=model)
            del shard_linears, st_map, su_cache
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            mx.clear_cache()

        if pending_moe:
            raise ValueError(f"Incomplete DS4.1 UTQ MoE triplets: {sorted(pending_moe)}")
        for mp, by_g in pending_woa.items():
            if set(by_g) != set(range(config.o_groups)):
                raise ValueError(f"Incomplete grouped wo_a at {mp!r}: {sorted(by_g)}")
            target = _get_mlx_submodule(model, mp)
            if target is None or not hasattr(target, "weight"):
                raise KeyError(f"Grouped wo_a target {mp!r} not found in oMLX model")
            w_sh = tuple(int(d) for d in target.weight.shape)
            exp_rk = (w_sh[1], w_sh[2]) if (len(w_sh) == 3 and w_sh[0] == config.o_groups) else (
                (w_sh[0] // config.o_groups, w_sh[1]) if (len(w_sh) == 2 and w_sh[0] % config.o_groups == 0) else None
            )
            if exp_rk is None or any(
                (by_g[i].out_features, by_g[i].in_features) != exp_rk for i in range(config.o_groups)
            ):
                raise ValueError(f"Grouped wo_a at {mp!r} group shapes mismatch skeleton {w_sh}")
            wrapped = utq_grp_cls([by_g[i] for i in range(config.o_groups)], groups_axis=2)
            load_mod.set_module(model, mp, wrapped)
            for k, v in tree_flatten(wrapped.parameters()):
                loaded_keys.add(f"{mp}.{k}")
                mx.eval(v)

        # 5. Strict completeness check before installing hooks.
        missing = sorted({k for k, _ in tree_flatten(model.parameters())} - loaded_keys)
        if missing:
            raise ValueError(f"Incomplete DS4.1 UTQ oMLX model: {len(missing)} missing, first 5: {missing[:5]}")
        dual_layers = _setup_ds41_dual_rate(
            model, utq_moe_mods, utq_pe_cls, fused=fused,
            want_dual=fused and env_bool("UTQ_MLX_DUAL_RATE", True), log=_LOG,
        )
        rollback_hooks = _install_ds41_hooks(mx, mods, fused=fused, hooks=None)
        try:
            tok_dir = mdir if (mdir / "tokenizer.json").is_file() else (base_path or mdir)
            tokenizer = PreTrainedTokenizerFast.from_pretrained(tok_dir)
            from omlx.patches.deepseek_v41.tool_parser import parse_tool_call, tool_call_end, tool_call_start
            tokenizer.has_tool_calling, tokenizer.tool_parser = True, parse_tool_call
            tokenizer.tool_call_start, tokenizer.tool_call_end = tool_call_start, tool_call_end
            processor = mods["processing"].Processor(tokenizer, model.config)
            if model.config.engram_layer_ids:
                model.language_model.set_tokenizer(tokenizer)
            resident_engram = env_bool("UTQ_OMLX_RESIDENT_ENGRAM", False)
            if resident_engram:
                for layer in model.language_model.pipeline_layers:
                    if "engram" in layer and isinstance(layer.engram.embed, storage.DiskEngramEmbedding):
                        layer.engram.embed.make_resident()
            mx.eval(model.parameters())
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            mx.clear_cache()
            gc.collect()
            model.eval()
        except Exception:
            rollback_hooks()
            raise
        if hooks is not None:
            hooks.callback(rollback_hooks)
        n_mtp = len(getattr(model.language_model, "mtp", ()))
        _set_install_stats(
            fused_enabled=fused, model_type="deepseek_v41", omlx_version=version, layers=config.n_layers,
            dual_layers=dual_layers, utq_dense_linears=utq_dense_count, mtp_layers=n_mtp,
            mtp_utq_layers=mtp_utq_layers, engram_tables=engram_attached, resident_engram=resident_engram,
            bos_sink_guard=bool(config.bos_sink_guard), skip_reason=None if fused else "fusion disabled",
        )
        _LOG.info(
            "UTQ DeepSeek-V4.1 oMLX %s active (fused=%s, dual=%d, dense=%d, mtp=%d, engram=%d/%s)",
            version, fused, dual_layers, utq_dense_count, n_mtp, engram_attached,
            "resident" if resident_engram else "ssd",
        )
        return model, processor
    except BaseException:
        model.close()
        raise
