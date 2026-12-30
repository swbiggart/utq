# SPDX-License-Identifier: Apache-2.0
"""Internal completeness, plan-verification, and tied-weight inference helpers for `finalize_utq_dir`."""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Iterable

from .._core.discovery import config_num_hidden_layers, discover_layer_prefix, has_moe_layer
from .._core.model_specs import (
    LAYER_PREFIX_PATTERNS,
    LM_HEAD_PREFIXES,
    read_config_tie_word_embeddings,
    resolve_tied_word_embeddings,
)
from .._core.nemochonk import is_nemochonk_model_dir, nemochonk_prefixes
from .._core.overlay import base_manifest_sha256
from .._core.paths import (
    assert_contained_file,
    read_safetensors_header,
    require_safe_rel_path,
    validate_safe_rel_path,
)
from .._core.shard import (
    _scan_checkpoint_shard_keys,
    layer_weight_content_fingerprint,
    tensor_weight_content_fingerprint,
)
from .._core.target_coverage import (
    has_source,
    read_source_index,
    require_exact,
    select_unindexed_safetensors,
    selected_targets,
)
from .constants import (
    canonical_equivalent_encoder_tag,
    default_codebook_for_bpw_x2,
    encoder_tags_equivalent,
)
from .index_schemas import validate_recipe_doc

_HEX64_RE = re.compile(r"[0-9a-f]{64}")


def _valid_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64_RE.fullmatch(val))


def _scan_existing_notices(odir: pathlib.Path) -> list[str]:
    found: list[str] = []
    for cand in sorted(odir.iterdir()):
        u = cand.name.upper()
        if not (u.startswith("LICENSE") or u.startswith("NOTICE") or u == "MODEL_LICENSE"):
            continue
        v_errs: list[str] = []
        safe = validate_safe_rel_path(odir, cand.name, "finalize_utq_dir", v_errs)
        if not v_errs and safe is not None and safe.is_file():
            found.append(cand.name)
    return found


def _cleanup_stale_ple_artifacts(
    odir: pathlib.Path,
    existing_cfg: dict[str, Any],
    *,
    keep_names: set[str],
) -> None:
    """Remove stale `model-utq-ple-*.safetensors` and prior verbatim PLE shards on re-finalize."""
    for old_ple in sorted(odir.glob("model-utq-ple-*.safetensors")):
        if old_ple.name not in keep_names:
            old_ple.unlink(missing_ok=True)
    prev_verb = existing_cfg.get("verbatim_passthrough_shards")
    if isinstance(prev_verb, list):
        for raw_name in prev_verb:
            if not isinstance(raw_name, str) or not raw_name or raw_name in keep_names:
                continue
            v_errs: list[str] = []
            safe = validate_safe_rel_path(odir, raw_name, "finalize_utq_dir", v_errs)
            if not v_errs and safe is not None and safe.is_file():
                safe.unlink(missing_ok=True)


_CORE_CONSISTENCY_KEYS: tuple[str, ...] = ("model_dir_name", "model_fingerprint", "encoder_tag")
_LAYER_CONSISTENCY_KEYS: tuple[str, ...] = (
    "scope",
    "exclude_proj",
    "quant_mode",
    "block_ldl",
    "damp",
    "shrink_alpha",
    "warm_steps",
    "seed",
    "used_hessian",
    "cal_docs",
    "cal_len",
    "cal_file_sha256",
    "cal_shuffle_seed",
)


def _scan_finalize_shards(
    odir: pathlib.Path, *, keep_existing_passthrough: bool
) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """Partition `*.safetensors` in `odir` into UTQ shards and existing passthrough shards."""
    raw_shards = sorted(odir.glob("*.safetensors"))
    if not raw_shards:
        raise FileNotFoundError(f"No .safetensors shards found in {odir}")
    utq_shards: list[pathlib.Path] = []
    existing_passthrough: list[pathlib.Path] = []
    for sp in raw_shards:
        safe_sp = require_safe_rel_path(odir, sp.name, "finalize_utq_dir")
        hdr_peek, _, _ = read_safetensors_header(safe_sp)
        meta_peek = hdr_peek.get("__metadata__", {})
        has_trellis = any(
            k != "__metadata__" and (k.endswith(".trellis") or k.endswith(".trellis_flat"))
            for k in hdr_peek
        )
        is_pt = (
            meta_peek.get("utq_role") == "passthrough"
            or (safe_sp.name.startswith(("model-utq-passthrough", "model-utq-ple-")) and not has_trellis)
            or (not safe_sp.name.startswith("model-utq-") and not has_trellis)
        )
        if is_pt:
            if keep_existing_passthrough:
                existing_passthrough.append(safe_sp)
        else:
            utq_shards.append(safe_sp)
    if not utq_shards:
        raise FileNotFoundError(f"No UTQ .trellis shards found in {odir}")
    return utq_shards, existing_passthrough


def _enforce_shard_metadata_consistency(
    utq_shard_records: list[tuple[str, dict[str, Any], int | None]],
    *,
    is_mix: bool = False,
) -> dict[str, Any]:
    """Verify cross-shard metadata consistency and return `inferred_meta`."""
    inferred_meta: dict[str, Any] = {}

    def _check(group: list[tuple[str, dict[str, Any]]], keys: tuple[str, ...]) -> None:
        if not group:
            return
        for mk in keys:
            present = [(sn, m[mk]) for sn, m in group if mk in m]
            if not present:
                continue
            if 0 < len(present) < len(group):
                present_set = {sn for sn, _ in present}
                missing_in = [sn for sn, _ in group if sn not in present_set]
                raise ValueError(
                    f"Stale/inconsistent shard provenance for {mk!r}: present in {[sn for sn, _ in present][:3]} "
                    f"but missing from {missing_in[:3]}"
                )
            vals_only = [v for _, v in present]
            if mk == "encoder_tag":
                if any(v is None or not str(v).strip() for v in vals_only):
                    raise ValueError("Empty or whitespace encoder_tag in shard metadata")
                if len(set(vals_only)) > 1 and encoder_tags_equivalent(vals_only):
                    inferred_meta[mk] = canonical_equivalent_encoder_tag(vals_only)
                    continue
            first_sn, first_v = present[0]
            for sn, v in present[1:]:
                if v != first_v:
                    raise ValueError(
                        f"Inconsistent shard metadata for {mk!r}: {first_sn} has {first_v!r}, "
                        f"but {sn} has {v!r}. Regenerate the affected shards with one encoder build."
                    )
            inferred_meta[mk] = first_v

    all_group = [(sn, m) for sn, m, _ in utq_shard_records]
    layer_group = [(sn, m) for sn, m, lid in utq_shard_records if lid is not None]
    _check(all_group, _CORE_CONSISTENCY_KEYS)
    layer_keys = (
        tuple(k for k in _LAYER_CONSISTENCY_KEYS if k not in ("exclude_proj", "quant_mode"))
        if is_mix
        else _LAYER_CONSISTENCY_KEYS
    )
    _check(layer_group if layer_group else all_group, layer_keys)
    return inferred_meta


def _resolve_aux_source_weight_key(
    meta: dict[str, Any],
    shard_map: dict[str, list[str]],
    shard_tensor_keys: Iterable[str] = (),
) -> str | None:
    """Resolve the source `.weight` key for an auxiliary (`embed`/`lm_head`) shard from metadata or tensor keys."""
    all_keys = {k for keys in shard_map.values() for k in keys}

    def _match_key(raw_key: str) -> str | None:
        key = raw_key.strip()
        if not key:
            return None
        if key in all_keys or key.endswith(".weight"):
            return key
        return f"{key}.weight"

    for mk in ("source_keys", "utq_source_tensors"):
        raw = meta.get(mk)
        if not raw:
            continue
        parsed: Any = raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = [raw]
        if isinstance(parsed, dict) and len(parsed) == 1:
            k0, v0 = next(iter(parsed.items()))
            target = str(v0) if isinstance(v0, str) and v0.strip() else str(k0)
            return _match_key(target)
        if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], str):
            return _match_key(parsed[0])

    for mk in ("kind_map_json", "bpw_x2_map_json", "codebook_map_json", "orig_shapes_json"):
        raw = meta.get(mk)
        if not raw:
            continue
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            continue
        if isinstance(parsed, dict) and len(parsed) == 1:
            return _match_key(str(next(iter(parsed.keys()))))

    prefixes: list[str] = []
    seen: set[str] = set()
    for tname in sorted(str(k) for k in shard_tensor_keys):
        for suf in (".trellis", ".utq_idx", ".utq_trel"):
            if tname.endswith(suf):
                pfx = tname[: -len(suf)]
                if pfx and pfx not in seen:
                    seen.add(pfx)
                    prefixes.append(pfx)
                break
    if len(prefixes) == 1:
        return _match_key(prefixes[0])
    return None


def _validate_base_identity(
    *,
    base_src_dir: pathlib.Path | None,
    inferred_meta: dict[str, Any],
    utq_shard_records: list[tuple[str, dict[str, Any], int | None]],
    shard_tensor_keys_by_name: dict[str, Iterable[str]] | None = None,
) -> str | None:
    """Validate base header fingerprint and recorded shard `weight_content_fp` before writing to `out_dir`."""
    if base_src_dir is None:
        return None
    base_hdr_sha = base_manifest_sha256(base_src_dir)
    if inferred_meta.get("model_fingerprint"):
        shard_fp = str(inferred_meta["model_fingerprint"])
        expected_fp = base_hdr_sha[:16]
        if shard_fp != expected_fp:
            raise ValueError(
                f"Base checkpoint identity mismatch for {base_src_dir}: shards record "
                f"model_fingerprint={shard_fp!r}, but supplied base checkpoint has {expected_fp!r}"
            )
    hash_cache: dict[tuple[str, int, int], str] = {}
    shard_map_cache: dict[str, list[str]] | None = None
    for sp_name, meta, lid in utq_shard_records:
        if "weight_content_fp" not in meta:
            continue
        recorded_wfp = str(meta.get("weight_content_fp") or "").strip()
        if len(recorded_wfp) < 16 or any(ch not in "0123456789abcdef" for ch in recorded_wfp):
            raise ValueError(
                f"Invalid recorded weight_content_fp={recorded_wfp!r} on {sp_name} while validating against "
                f"{base_src_dir}"
            )
        if shard_map_cache is None:
            shard_map_cache = _scan_checkpoint_shard_keys(base_src_dir)
        if lid is not None:
            expected_wfp = layer_weight_content_fingerprint(
                base_src_dir,
                lid,
                hash_cache=hash_cache,
                shard_map_cache=shard_map_cache,
            )
        else:
            tkey = _resolve_aux_source_weight_key(
                meta,
                shard_map_cache,
                shard_tensor_keys=(shard_tensor_keys_by_name or {}).get(sp_name, ()),
            )
            if tkey is None:
                raise ValueError(
                    f"Cannot resolve base source weight tensor for {sp_name} while validating recorded "
                    f"weight_content_fp={recorded_wfp!r} against {base_src_dir}"
                )
            expected_wfp = tensor_weight_content_fingerprint(
                base_src_dir,
                tkey,
                shard_map_cache=shard_map_cache,
            )
        if len(expected_wfp) < 16 or any(ch not in "0123456789abcdef" for ch in expected_wfp):
            raise ValueError(
                f"Base checkpoint is missing source weight content for {sp_name} in {base_src_dir} "
                f"(computed weight_content_fp={expected_wfp!r}, shard records {recorded_wfp!r})"
            )
        if recorded_wfp != expected_wfp:
            raise ValueError(
                f"Base checkpoint weight content mismatch for {base_src_dir} on {sp_name}: "
                f"shard records weight_content_fp={recorded_wfp!r}, "
                f"but supplied base checkpoint has {expected_wfp!r}"
            )
    return base_hdr_sha


def _source_prefixes(root, plan, metadata, layers, mode):
    """Only reconstruct a selection when the plan or layer shards identify the conversion settings."""
    params = plan.get("convert_params") or {}
    scope = metadata.get("scope") or plan.get("scope")
    if not ({"exclude_proj", "mode"} & params.keys() or {"exclude_proj", "quant_mode"} & metadata.keys()):
        return None
    if not scope or not has_source(root):
        return None
    excluded = json.loads(metadata.get("exclude_proj", "[]"))
    if not isinstance(excluded, list) or not all(isinstance(p, str) for p in excluded):
        raise ValueError("Invalid exclude_proj shard metadata")
    quant_mode = params.get("mode") or metadata.get("quant_mode") or mode or "standard"
    if quant_mode not in ("standard", "sequential") or metadata.get("quant_mode", quant_mode) != quant_mode:
        raise ValueError(f"Invalid or conflicting quant_mode {quant_mode!r}")
    if "exclude_proj" in params:
        planned = params["exclude_proj"] or []
        if isinstance(planned, str):
            planned = [p.strip() for p in planned.split(",") if p.strip()]
        if not isinstance(planned, list) or not all(isinstance(p, str) for p in planned):
            raise ValueError("Invalid plan exclude_proj")
        defaults = {"linear_attn.out_proj"} if quant_mode == "sequential" else set()
        if "exclude_proj" in metadata and set(planned) - defaults != set(excluded) - defaults:
            raise ValueError("Plan exclude_proj conflicts with shard metadata")
        excluded = planned
    if is_nemochonk_model_dir(root):
        owners, shards = read_source_index(root, consolidated=True)

        def meta(key):
            info = shards[owners[key]][key]
            return info["dtype"], info["shape"]

        return nemochonk_prefixes(owners, meta, scope, excluded, layers)
    rows = selected_targets(root, scope, layers, excluded, mode=quant_mode)
    return {lid: [t.prefix for t in ts] for lid, ts in rows.items()}


def _is_valid_mix_finalize(odir: pathlib.Path, extra_config: dict[str, Any] | None) -> bool:
    """True only for mix runs with explicit recipe_sha256 or a contained valid utq_recipe.json."""
    if bool((extra_config or {}).get("recipe_sha256")):
        return True
    rec_p = assert_contained_file(odir, "utq_recipe.json", "finalize_utq_dir")
    if rec_p is None:
        return False
    try:
        validate_recipe_doc(json.loads(rec_p.read_text(encoding="utf-8")), allow_local=True, allow_redacted=True)
    except Exception:
        return False
    return True


def _validate_completeness_and_plan(
    *,
    odir: pathlib.Path,
    base_src_dir: pathlib.Path | None,
    plan: dict[str, Any] | None,
    expected_layers: list[int] | None,
    allow_partial: bool,
    found_layer_ids: set[int],
    inferred_meta: dict[str, Any],
    layer_manifest: dict[str, Any],
    expected_prefixes: dict[int, list[str]] | None = None,
    emitted: dict[str, Any] | None = None,
    shard_layers: dict[str, int | None] | None = None,
    mode: str | None = None,
    is_mix: bool = False,
    shard_records: list[tuple[str, dict[str, Any], int | None]] | None = None,
) -> None:
    """Enforce layer completeness and plan rate/codebook match (fail closed)."""
    mix_group_expected: dict[int, list[str]] = {}
    mix_required_layers: set[int] | None = None
    if is_mix and expected_prefixes is None and base_src_dir is not None and shard_records:
        groups: dict[tuple[Any, Any, Any], list[int]] = {}
        for _sn, meta, lid in shard_records:
            if lid is None or not ({"exclude_proj", "quant_mode"} & meta.keys()):
                continue
            key = (meta.get("scope") or inferred_meta.get("scope"), meta.get("exclude_proj"), meta.get("quant_mode"))
            groups.setdefault(key, []).append(lid)
        full_sets: list[set[int]] = []
        for (sc, ex_j, qm), lids in groups.items():
            gmeta = {k: v for k, v in (("scope", sc), ("exclude_proj", ex_j), ("quant_mode", qm)) if v is not None}
            gexp = _source_prefixes(base_src_dir, {}, gmeta, sorted(set(lids)), mode)
            if gexp is not None:
                mix_group_expected.update(gexp)
            if expected_layers is None and not allow_partial and plan is None:
                full = _source_prefixes(base_src_dir, {}, gmeta, None, mode)
                if full is not None:
                    full_sets.append(set(full))
        if full_sets:
            mix_required_layers = set.intersection(*full_sets)
    elif not is_mix and expected_prefixes is None and base_src_dir is not None:
        ids = sorted(found_layer_ids) if allow_partial else expected_layers
        expected_prefixes = _source_prefixes(base_src_dir, plan or {}, inferred_meta, ids, mode)

    if expected_layers is not None:
        missing_exp = sorted(set(int(x) for x in expected_layers) - found_layer_ids)
        if missing_exp:
            raise ValueError(
                f"Incomplete UTQ directory {odir}: missing {len(missing_exp)} expected layer shard(s): {missing_exp[:12]}"
            )
    elif mix_required_layers is not None:
        missing_mix = sorted(mix_required_layers - found_layer_ids)
        if missing_mix:
            raise ValueError(
                f"Incomplete UTQ directory {odir}: missing {len(missing_mix)} expected layer shard(s): "
                f"{missing_mix[:12]} (pass --expected-layers or --allow-partial to override)"
            )
    elif expected_prefixes is None and plan is None and not allow_partial and found_layer_ids:
        lo_l, hi_l = min(found_layer_ids), max(found_layer_ids)
        gaps = sorted(set(range(lo_l, hi_l + 1)) - found_layer_ids)
        if gaps:
            raise ValueError(
                f"Incomplete UTQ directory {odir}: missing interior layer shard(s) {gaps[:12]} "
                f"within L{lo_l}..L{hi_l} (pass --expected-layers or --allow-partial to override)"
            )
        # Dense exclusions can leave whole layers in source precision. Routed experts cannot be excluded.
        if base_src_dir is not None and inferred_meta.get("scope") == "experts":
            cfg_p = assert_contained_file(base_src_dir, "config.json", "finalize_utq_dir")
            mcfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p else {}
            shard_map = _scan_checkpoint_shard_keys(base_src_dir)
            keys = {k for group in shard_map.values() for k in group}
            lp, lids = discover_layer_prefix(keys, max_layers=config_num_hidden_layers(mcfg))
            moe = {lid for lid in lids if has_moe_layer(lp, lid, keys)}
            missing = sorted(moe - found_layer_ids)
            if missing:
                raise ValueError(
                    f"Incomplete UTQ directory {odir} vs {base_src_dir.name} "
                    f"({len(moe)} MoE layers): missing {len(missing)} layer(s) "
                    f"{missing[:12]} (pass --expected-layers or --allow-partial to override)"
                )
        elif base_src_dir is not None:
            cfg_p = assert_contained_file(base_src_dir, "config.json", "finalize_utq_dir")
            mcfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p else None
            n_hl = mcfg.get("num_hidden_layers") if isinstance(mcfg, dict) else None
            if n_hl is None and isinstance(mcfg, dict) and isinstance(mcfg.get("text_config"), dict):
                n_hl = mcfg["text_config"].get("num_hidden_layers")
            if isinstance(n_hl, int) and n_hl > 0:
                missing_m = sorted(set(range(n_hl)) - found_layer_ids)
                if missing_m:
                    raise ValueError(
                        f"Incomplete UTQ directory {odir} vs config.json ({n_hl} layers): "
                        f"missing {len(missing_m)} layer(s) {missing_m[:12]} "
                        "(pass --expected-layers or --allow-partial to override)"
                    )

    if expected_prefixes is not None or mix_group_expected:
        checked = expected_prefixes if expected_prefixes is not None else mix_group_expected
        if expected_prefixes is not None:
            require_exact(list(expected_prefixes), list(found_layer_ids), "finalized layers")
        by_layer = {lid: [] for lid in checked}
        if emitted is not None and shard_layers is not None:
            for prefix, rec in emitted.items():
                owner = shard_layers[rec["shard"]]
                if owner is not None:
                    if owner in by_layer:
                        by_layer[owner].append(prefix)
                elif expected_prefixes is not None and any(
                    pattern.match(prefix) for _, pattern in LAYER_PREFIX_PATTERNS
                ):
                    raise ValueError(f"Decoder projection {prefix} in a shard without a layer index")
        else:
            for lid in by_layer:
                by_layer[lid] = list(layer_manifest[str(lid)].get("projection_bpw_x2", {}))
        for lid, names in checked.items():
            require_exact(names, by_layer[lid], f"finalized layer {lid}")

    if plan is not None:
        plan_layers = plan.get("layers") or {}
        plan_mname = str(plan.get("model_dir_name") or "")
        if plan_mname and "model_dir_name" in inferred_meta and inferred_meta["model_dir_name"] != plan_mname:
            raise ValueError(
                f"Plan model_dir_name={plan_mname!r} conflicts with shards model_dir_name={inferred_meta['model_dir_name']!r}"
            )
        missing_pl = sorted(int(k) for k in plan_layers if int(k) not in found_layer_ids)
        if missing_pl:
            raise ValueError(
                f"Incomplete UTQ directory {odir} for plan: missing {len(missing_pl)} planned layer(s): {missing_pl[:12]}"
            )
        extra_pl = sorted(found_layer_ids - {int(k) for k in plan_layers})
        if extra_pl:
            raise ValueError(
                f"UTQ directory {odir} contains unexpected layer(s) not in plan: {extra_pl[:12]}"
            )
        for lstr, linfo in plan_layers.items():
            lm = layer_manifest[str(int(lstr))]
            got_pr = lm.get("projection_bpw_x2", {})
            got_pc = lm.get("projection_codebooks", {})
            if isinstance(linfo.get("projections"), dict):
                require_exact(list(linfo["projections"]), list(got_pr), f"finalized plan layer {lstr}")
                for pfx, pinfo in linfo["projections"].items():
                    if pfx not in got_pr:
                        raise ValueError(f"Plan projection {pfx!r} missing from finalized shard {lm['shard']}")
                    if int(got_pr[pfx]) != int(pinfo["bpw_x2"]):
                        raise ValueError(
                            f"Plan mismatch on {pfx}: shard has bpw_x2={got_pr[pfx]}, plan requires {pinfo['bpw_x2']}"
                        )
                    plan_cid = pinfo.get("codebook_id", pinfo.get("cb_id"))
                    if plan_cid is not None and int(got_pc[pfx]) != int(plan_cid):
                        raise ValueError(
                            f"Plan mismatch on {pfx}: shard has codebook_id={got_pc[pfx]}, plan requires {plan_cid}"
                        )
            else:
                exp_rx2 = int(linfo["bpw_x2"])
                exp_cid = int(linfo.get("codebook_id", linfo.get("cb_id", default_codebook_for_bpw_x2(exp_rx2))))
                if any(int(r) != exp_rx2 for r in got_pr.values()):
                    raise ValueError(
                        f"Plan mismatch on L{lstr}: shard rates {got_pr} != planned bpw_x2={exp_rx2}"
                    )
                if any(int(c) != exp_cid for c in got_pc.values()):
                    raise ValueError(
                        f"Plan mismatch on L{lstr}: shard codebooks {got_pc} != planned codebook_id={exp_cid}"
                    )


def _infer_embedding_tied_weights(
    *,
    odir: pathlib.Path,
    base_src_dir: pathlib.Path | None,
    packaging_mode: str,
    tied_weights: bool | None,
    tensors_manifest: dict[str, Any],
    weight_map: dict[str, str],
) -> None:
    """Populate `tied_weights` on embedding manifest entries when not explicitly stamped."""
    cfg_tie_default, has_config_json = read_config_tie_word_embeddings((odir, base_src_dir))
    has_separate_lm_head = any(
        (hp in tensors_manifest) or (f"{hp}.weight" in weight_map) for hp in LM_HEAD_PREFIXES
    )
    if not has_separate_lm_head and packaging_mode == "overlay" and base_src_dir is not None:
        base_idx_p = assert_contained_file(base_src_dir, "model.safetensors.index.json", "finalize_utq_dir")
        if base_idx_p is not None:
            try:
                bwmap = json.loads(base_idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
                if isinstance(bwmap, dict):
                    has_separate_lm_head = any(f"{hp}.weight" in bwmap for hp in LM_HEAD_PREFIXES)
            except Exception:
                pass
        else:
            for sname in select_unindexed_safetensors(base_src_dir):
                safe_bsp = require_safe_rel_path(base_src_dir, sname, "finalize_utq_dir")
                try:
                    bhdr, _, _ = read_safetensors_header(safe_bsp)
                    if any(f"{hp}.weight" in bhdr for hp in LM_HEAD_PREFIXES):
                        has_separate_lm_head = True
                        break
                except Exception:
                    continue
    for entry in tensors_manifest.values():
        if entry["kind"] == "embedding" and "tied_weights" not in entry:
            resolved = resolve_tied_word_embeddings(
                explicit_override=tied_weights,
                config_tie=cfg_tie_default,
                has_config=has_config_json,
                has_separate_lm_head=has_separate_lm_head,
            )
            if resolved is not None:
                entry["tied_weights"] = resolved
