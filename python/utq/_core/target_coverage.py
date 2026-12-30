# SPDX-License-Identifier: Apache-2.0
"""Physical checkpoint ownership and scope-aware decoder coverage, without loading weights."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Collection

from .model_specs import DEFAULT_FUSED_SUFFIX_MAP, EXPERT_LAYOUTS, is_visual_key
from .paths import assert_contained_file, read_safetensors_header, require_safe_rel_path, unique_object


def select_unindexed_safetensors(
    root: Path,
    *,
    consolidated: bool = False,
    allowed_snapshot_subdirs: tuple[str, ...] = (),
) -> list[str]:
    """Prefer canonical single-file checkpoints before globbing sibling safetensors files."""
    singles = ("consolidated", "model") if consolidated else ("model", "consolidated")
    for stem in singles:
        rel = f"{stem}.safetensors"
        if assert_contained_file(
            root, rel, "checkpoint headers", allowed_snapshot_subdirs=allowed_snapshot_subdirs
        ):
            return [rel]
    return sorted(p.name for p in root.glob("*.safetensors"))


def read_source_index(root: Path, *, consolidated: bool = False, listing: bool = False):
    """Read each indexed shard once. Neither the index nor the last shard wins a conflict."""
    stems = ("consolidated", "model") if consolidated else ("model",)
    owner = "checkpoint headers"
    expected = None
    for stem in stems:
        index = assert_contained_file(root, f"{stem}.safetensors.index.json", owner)
        if index:
            expected = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=unique_object).get("weight_map")
            if not isinstance(expected, dict) or not expected or not all(isinstance(v, str) for v in expected.values()):
                raise ValueError(f"Invalid weight_map in {index}")
            break
    if expected:
        files = sorted(set(expected.values()))
        # An index alone supports layer listing only. Any metadata or payload read still needs the shard.
        paths = [require_safe_rel_path(root, rel, owner) for rel in files]
        if listing and not any(path.exists() for path in paths):
            return expected, {}
    else:
        files = select_unindexed_safetensors(root, consolidated=consolidated)
    if not files:
        raise FileNotFoundError(f"No .safetensors files found under {root}")
    owners: dict[str, str] = {}
    shards = {}
    for rel in files:
        path = require_safe_rel_path(root, rel, owner)
        hdr, _, _ = read_safetensors_header(path)
        shards[rel] = hdr
        for key in hdr:
            if key == "__metadata__":
                continue
            if key in owners:
                raise ValueError(f"Duplicate tensor {key} in {owners[key]} and {rel}. Rebuild the source checkpoint.")
            owners[key] = rel
    if expected is not None and owners != expected:
        bad = sorted(k for k in owners.keys() | expected.keys() if owners.get(k) != expected.get(k))
        # Consolidated adapters validate omitted expert scales on the selected layer.
        if consolidated and all(k not in expected and k.endswith(".weight_scale") for k in bad):
            return expected, shards
        raise ValueError(f"Index-to-shard ownership mismatch for {bad[:8]}. Rebuild the checkpoint index.")
    return owners, shards


def source_headers(root: Path):
    owners, shards = read_source_index(root)
    headers = {}
    for key, rel in owners.items():
        info = shards[rel][key]
        start, end = info["data_offsets"]
        headers[key] = (str(info["dtype"]), list(info["shape"]), int(end) - int(start))
    return headers


def preserved(name: str) -> bool:
    """Known controls, routing, auxiliary tables and non-text paths stay in source precision."""
    parts = name.lower().split(".")
    controls = {"in_proj_a", "in_proj_b", "conv1d", "a_log", "dt_bias", "shared_expert_gate",
                "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "q_conv1d", "k_conv1d", "v_conv1d",
                "router", "gate", "index_qk_proj", "indexer", "ple", "ple_embedding", "ngram_embedding",
                "per_layer_input_gate", "per_layer_projection", "altup", "laurel",
                "mtp", "ple_proj", "embed_tokens", "rotary_emb"}
    return is_visual_key(name) or any(
        p in controls or p.endswith(("norm", "_norm")) or "hyper_conn" in p or p.startswith(("mhc", "hc_"))
        for p in parts
    )


def routed(name: str) -> bool:
    return any(name.startswith(lay.parent + ".") for lay in EXPERT_LAYOUTS)


def check_layout(
    names: set[str],
    excluded: Collection[str],
    layer: str,
    *,
    complete: bool = True,
    ungated_mlp: bool = False,
    require_mlp_input: bool = False,
) -> None:
    if {"self_attn.q_proj", "self_attn.q_a_proj"} <= names:
        raise ValueError(f"{layer}: conflicting self_attn.q_proj and MLA self_attn.q_a_proj")
    for parent in ("self_attn.", "mlp.", "mlp.shared_expert.", "mlp.shared_experts."):
        fused = "qkv_proj" if parent == "self_attn." else "gate_up_proj"
        parts = {parent + leaf for leaf in DEFAULT_FUSED_SUFFIX_MAP[fused]}
        if parent + fused in names:
            if parts & names:
                split = sorted(parts & names)
                raise ValueError(f"{layer}: conflicting fused {parent + fused} and split sources {split}")
            if parts.intersection(excluded):
                raise ValueError(f"{layer}: --exclude-proj must name the whole fused matrix {parent + fused}")
        elif complete and parts & names:
            # MLA can use a direct query projection alongside compressed key/value projections.
            if (parts & names) == {"self_attn.q_proj"} and "self_attn.kv_a_proj_with_mqa" in names:
                continue
            if parent == "mlp." and ungated_mlp and (parts & names) == {"mlp.up_proj"}:
                continue
            missing = parts.difference(names, excluded)
            if missing:
                raise ValueError(f"{layer}: incomplete split projections, missing={sorted(missing)}")
        elif (
            complete
            and require_mlp_input
            and parent == "mlp."
            and "mlp.down_proj" in names
        ):
            expected = {"mlp.up_proj"} if ungated_mlp else parts
            missing = expected.difference(names, excluded)
            if missing:
                raise ValueError(f"{layer}: incomplete split projections, missing={sorted(missing)}")


def require_exact(expected: Collection[str], actual: Collection[str], context: str) -> None:
    missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
    if missing or extra or len(actual) != len(set(actual)) or len(expected) != len(set(expected)):
        hint = " Regenerate the plan from the source checkpoint." if "plan" in context.split() else ""
        raise ValueError(
            f"{context}: incomplete or duplicate projection coverage, missing={missing}, extra={extra}. "
            f"Check the source layout, scope and exclusions.{hint}"
        )


def reconcile_layer(
    layer, keys, meta, targets, *, dense, moe, excluded, ungated_mlp: bool = False, require_mlp_input: bool = False,
):
    """Audit physical matrices independently of the logical projection enumerator."""
    from .discovery import scale_companions

    base = layer + "."
    selected = {k for t in targets for k in t.source_keys}
    consumed = [k for t in targets for k in t.consumed_keys]
    if len(consumed) != len(set(consumed)):
        raise ValueError(f"{layer}: multiple owners of a weight or scale")
    names, eligible, scales, companions = set(), set(), set(), set()
    for key in keys:
        if not key.startswith(base):
            continue
        rel = key[len(base):]
        if not (moe if routed(rel) else dense) or preserved(rel):
            continue
        if rel.endswith((".weight_scale", ".weight_scale_inv", ".weight.scale", ".scale", "_scale_inv", "_scale")):
            scales.add(key)
            continue
        if rel.endswith(".bias"):
            continue
        suffix = next((s for s in (".weight", ".weight_packed") if rel.endswith(s)), "")
        name = rel.removesuffix(suffix)
        if suffix:
            names.add(name)
        dt, shape = meta(key)
        sc = scale_companions(key, keys)
        companions.update(sc)
        if name in excluded:
            continue
        if key in selected:
            if dt not in ("BF16", "F16", "F32", "I8", "U8", "F8_E4M3", "F8_E4M3FN"):
                raise ValueError(f"Unsupported source dtype {dt} for {key}")
            if min(shape, default=0) <= 0:
                raise ValueError(f"Invalid dimensions for {key}: {shape}")
            if dt in ("I8", "U8", "F8_E4M3", "F8_E4M3FN"):
                if len(sc) != 1:
                    raise ValueError(f"{key}: expected one companion scale, found {sc}")
                scale_dt, dims = meta(sc[0])
                if any(d <= 0 for d in dims) or len(dims) > len(shape):
                    raise ValueError(f"Invalid scale shape for {sc[0]}: {dims}")
                if dt.startswith("F8"):
                    if not sc[0].endswith(("_scale_inv", ".scale")) or any(
                        d > s for d, s in zip(reversed(dims), reversed(shape))
                    ):
                        raise ValueError(f"Invalid FP8 scale {sc[0]} for {key}")
                elif scale_dt not in ("U8", "F8_E8M0") or sc[0].endswith("_scale_inv"):
                    raise ValueError(f"Invalid packed scale {sc[0]} for {key}")
                if dt in ("I8", "U8") and (dims[:-1] != shape[:-1] or not dims or dims[-1] * 16 != shape[-1]):
                    raise ValueError(f"Invalid MXFP4 scale {sc[0]} for {key}")
            elif sc:
                raise ValueError(f"Unexpected scale companions for {dt} tensor {key}: {sc}")
            eligible.add(key)
        elif len(shape) >= 2 or suffix or routed(rel):
            eligible.add(key)
    if dense:
        check_layout(names, excluded, layer, ungated_mlp=ungated_mlp, require_mlp_input=require_mlp_input)
    if scales - companions:
        raise ValueError(f"{layer}: orphaned scale(s) {sorted(scales - companions)}. Check the source weights.")
    require_exact(eligible, selected, layer)


def check_routes(names, *, mode="standard", antithetic_mlp=False, pv=False):
    fused = sorted(n for n in names if n.endswith((".self_attn.qkv_proj", ".mlp.gate_up_proj")))
    if not fused:
        return
    if antithetic_mlp and any(n.endswith(".mlp.gate_up_proj") for n in fused):
        raise ValueError("--antithetic-mlp requires split gate/up weights. Omit it for mlp.gate_up_proj.")
    if mode == "sequential" or pv:
        route = "--mode sequential" if mode == "sequential" else "PV-Tuning"
        raise ValueError(f"{route} does not support {fused[:2]}. Use --mode standard without PV-Tuning.")


def selected_targets(root: Path, scope: str, layers=None, exclude_proj=(), *, mode="standard",
                     antithetic_mlp=False, pv=False, headers=None):
    """Select from source headers before loading a model, opening a pool or creating output."""
    from .discovery import discover_targets

    cfg = assert_contained_file(root, "config.json", "decoder coverage")
    config = json.loads(cfg.read_text(encoding="utf-8")) if cfg else {}
    if isinstance(exclude_proj, str):
        exclude_proj = exclude_proj.split(",")
    if mode == "sequential":
        exclude_proj = (*exclude_proj, "linear_attn.out_proj")
    rows = discover_targets(headers if headers is not None else source_headers(root),
                            config=config, scope=scope, layers=layers,
                            exclude_proj=exclude_proj)[1]
    if not rows:
        raise ValueError(f"No quantizable projections for scope={scope!r}. Check the model and scope.")
    check_routes((t.prefix for group in rows.values() for t in group), mode=mode,
                 antithetic_mlp=antithetic_mlp, pv=pv)
    return rows


def has_source(root: Path) -> bool:
    return ((root / "model.safetensors.index.json").exists() or any(root.glob("*.safetensors"))
            or any(root.glob("pytorch_model*.bin*")))


def apply_projection_overrides(lid, rates, books, overrides, cb_id):
    local = {p: pair for (layer, p), pair in overrides.items() if layer == lid}
    if local:
        require_exact(list(rates), list(local), f"plan layer {lid}")
        for p, (rate, book) in local.items():
            rates[p], books[p] = int(rate), int(book if cb_id is None else cb_id)
    return rates or None, books or None


def target_shapes(rows):
    return {t.prefix: (t.E, t.N, t.K) if t.kind == "moe" else (t.N, t.K) for t in rows}


def check_target_stats(metadata, rates, books, shapes, header=None):
    """Cross-check target evidence with source geometry and the verified payload header."""
    from .geometry import pad_up

    records = json.loads(metadata["targets_json"], object_pairs_hook=unique_object)
    if not isinstance(records, list):
        raise ValueError("Invalid targets_json")
    names = [r.get("prefix", r.get("target")) for r in records]
    require_exact(list(rates), names, "targets_json")
    require_exact(list(rates), list(books), "codebooks")
    if shapes is not None:
        require_exact(list(rates), list(shapes), "source shapes")
    originals = json.loads(metadata.get("orig_shapes_json", "{}"), object_pairs_hook=unique_object)
    if set(originals) - set(names):
        raise ValueError("Unexpected original shapes")
    if header is not None:
        keys = [k.rsplit(".", 1)[0] for k in header if k.endswith((".trellis", ".trellis_flat"))]
        require_exact(names, keys, "verified payload")
    for p, rec in zip(names, records):
        # Historical callers without source geometry may supply only a target name and Hessian status.
        if shapes is None and "prefix" not in rec:
            continue
        if rec["bpw_x2"] != rates[p] or rec["codebook_id"] != books[p]:
            raise ValueError(f"Inconsistent target assignment for {p}")
        orig = tuple(rec["orig_shape"])
        if shapes is not None and orig != tuple(shapes[p]):
            raise ValueError(f"Source shape mismatch for {p}")
        padded = (*orig[:-2], pad_up(orig[-2], 32), pad_up(orig[-1], 128))
        if tuple(rec["padded_shape"]) != padded or tuple(originals.get(p, padded)) != orig:
            raise ValueError(f"Invalid target shape for {p}")
        if header is not None:
            actual = tuple(header[p + ".trellis"]["shape"])
            if actual != (*orig[:-2], padded[-2] // 32, padded[-1] // 8, 4 * rates[p]):
                raise ValueError(f"Trellis shape mismatch for {p}")
