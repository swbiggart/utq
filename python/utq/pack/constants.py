# SPDX-License-Identifier: Apache-2.0
"""Frozen `utq.v1` format constants, codebook specs, dtype sizes, and kind helpers."""
from __future__ import annotations

from collections.abc import Iterable
import json
import pathlib
from typing import Any

UTQ_CROSS_SHARD_CORE_KEYS: tuple[str, ...] = ("model_dir_name", "model_fingerprint", "encoder_tag")
UTQ_CROSS_SHARD_LAYER_KEYS: tuple[str, ...] = (
    "scope",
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
UTQ_CROSS_SHARD_ALL_KEYS: tuple[str, ...] = UTQ_CROSS_SHARD_CORE_KEYS + UTQ_CROSS_SHARD_LAYER_KEYS


def _load_equivalent_encoder_tag_groups() -> tuple[tuple[tuple[str, ...], ...], dict[str, int]]:
    """Load verified equivalent-math encoder_tag groups and shared release ranks from non-.py package data."""
    raw = json.loads(pathlib.Path(__file__).with_name("equivalent_encoder_tags.json").read_text(encoding="utf-8"))
    groups = raw.get("groups") if isinstance(raw, dict) else None
    if not isinstance(groups, list) or not groups:
        raise ValueError("Invalid equivalent_encoder_tags.json: expected non-empty 'groups' list")
    out: list[tuple[str, ...]] = []
    for grp in groups:
        if not isinstance(grp, list) or not grp or any(not isinstance(t, str) or not t.strip() for t in grp):
            raise ValueError("Invalid equivalent_encoder_tags.json group entry")
        out.append(tuple(t.strip() for t in grp))
    ranks_raw = raw.get("ranks") if isinstance(raw, dict) else None
    ranks: dict[str, int] = {}
    if isinstance(ranks_raw, dict):
        for k, v in ranks_raw.items():
            if not isinstance(k, str) or not k.strip() or isinstance(v, bool) or not isinstance(v, int):
                raise ValueError("Invalid equivalent_encoder_tags.json ranks entry")
            ranks[k.strip()] = int(v)
    return tuple(out), ranks


# Verified equivalent-math scale-refit encoder_tag groups with shared cross-backend release ranks.
# Cross-backend CUDA <-> Metal equivalence within one group is intentional for verified identical-math encoders.
UTQ_EQUIVALENT_ENCODER_TAG_GROUPS, _EQUIVALENT_ENCODER_TAG_RANKS = _load_equivalent_encoder_tag_groups()


def encoder_tags_equivalent(tags: Iterable[str]) -> bool:
    """Return True iff all tags are non-empty and match or belong to one verified equivalent-math group."""
    raw = [str(t).strip() if t is not None else "" for t in tags]
    if not raw or any(not x for x in raw):
        return False
    norm = set(raw)
    if len(norm) == 1:
        return True
    return any(norm.issubset(grp) for grp in UTQ_EQUIVALENT_ENCODER_TAG_GROUPS)


def compatible_pool_tags(tag: str) -> tuple[str, ...]:
    """Prefer the exact pool key, then registered alternatives from a single backend."""
    for group in UTQ_EQUIVALENT_ENCODER_TAG_GROUPS:
        if tag in group and all(t.startswith("metal_") == tag.startswith("metal_") for t in group):
            return tuple(t for t in reversed(group) if t != tag)
    return ()


def canonical_equivalent_encoder_tag(tags: Iterable[str]) -> str:
    """Return the sole tag, or highest shared-release-ranked tag from a verified group; else fail closed."""
    raw = [str(t).strip() if t is not None else "" for t in tags]
    if not raw or any(not x for x in raw):
        raise ValueError("Empty or whitespace encoder_tag value provided")
    norm = set(raw)
    if len(norm) == 1:
        return next(iter(norm))
    for grp in UTQ_EQUIVALENT_ENCODER_TAG_GROUPS:
        if norm.issubset(grp):
            def _rank(tag: str) -> tuple[int, int, int]:
                if tag in _EQUIVALENT_ENCODER_TAG_RANKS:
                    return (_EQUIVALENT_ENCODER_TAG_RANKS[tag], 0 if tag.startswith("metal_") else 1, grp.index(tag))
                return (grp.index(tag), 0 if tag.startswith("metal_") else 1, grp.index(tag))

            return max(norm, key=_rank)
    raise ValueError(f"Incompatible encoder_tag values: {sorted(norm)}")


def check_cross_shard_metadata_consistency(
    group: list[tuple[str, dict[str, Any]]],
    keys: tuple[str, ...] = UTQ_CROSS_SHARD_ALL_KEYS,
) -> list[str]:
    """Return error strings for any inconsistent or partially-present provenance metadata across shards/sources."""
    if len(group) < 2:
        return []
    errs: list[str] = []
    for mk in keys:
        vals = [
            (sn, str(m[mk]).strip())
            for sn, m in group
            if mk in m and m[mk] is not None and str(m[mk]).strip() != ""
        ]
        if not vals:
            continue
        if len(vals) != len(group):
            present_set = {sn for sn, _ in vals}
            missing_sn = [sn for sn, _ in group if sn not in present_set]
            errs.append(
                f"inconsistent shard provenance for {mk!r}: present in {vals[0][0]} "
                f"but missing from {missing_sn[:3]}"
            )
            continue
        uniq_vals = {v for _, v in vals}
        if len(uniq_vals) > 1 and mk == "encoder_tag" and encoder_tags_equivalent(uniq_vals):
            continue
        first_sn, first_v = vals[0]
        for sn, v in vals[1:]:
            if v != first_v:
                errs.append(
                    f"inconsistent shard metadata for {mk!r}: {first_sn} has {first_v!r}, "
                    f"{sn} has {v!r}"
                )
                break
    return errs

UTQ_FORMAT_VERSION = 1
UTQ_MIN_READER_VERSION = 1
UTQ_MAX_READER_VERSION = 1
UTQ_FEATURE_PER_EXPERT = "per_expert_bpw"
UTQ_FEATURE_RATE_HIGH = "rate_high"
UTQ_FEATURE_RATE_1P0 = "rate_1p0"
UTQ_FEATURE_INT8_GS64 = "int8_gs64"
UTQ_FEATURE_INT8_PLE_GS64 = "int8_ple_gs64"
UTQ_FEATURE_NF4_PLE_GS64 = "nf4_ple_gs64"
UTQ_FEATURE_NF4_MTP_GS64 = "nf4_mtp_gs64"
UTQ_PLE_FEATURES = {"nf4_gs64": UTQ_FEATURE_NF4_PLE_GS64, "int8_gs64": UTQ_FEATURE_INT8_PLE_GS64}
UTQ_AUX_GROUP_SIZE = 64
UTQ_KNOWN_FEATURES: frozenset[str] = frozenset({
    "lsb_ring",
    "packed_1bit_u32_signs",
    "embedding",
    "tied_weights",
    UTQ_FEATURE_PER_EXPERT,
    UTQ_FEATURE_RATE_1P0,
    UTQ_FEATURE_RATE_HIGH,
    UTQ_FEATURE_INT8_GS64,
    UTQ_FEATURE_INT8_PLE_GS64,
    UTQ_FEATURE_NF4_PLE_GS64,
    UTQ_FEATURE_NF4_MTP_GS64,
})
NF4_LUT_F32: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
UTQ_VALID_KINDS: frozenset[str] = frozenset({"dense", "moe", "embedding"})
UTQ_EMBED_LEAF_NAMES: frozenset[str] = frozenset({
    "embed_tokens",
    "tok_embeddings",
    "word_embeddings",
    "wte",
    "embed_in",
})
UTQ_ALIGN = 16384  # 16 KB page alignment for Apple Silicon Metal zero-copy mmap
UTQ_SCALE_FACTOR = 128.0
UTQ_MUL_CONST = 0x6B859E4D
UTQ_BIT_ORDER = "lsb_ring"
UTQ_STREAM_CHUNK = 16 * 1024 * 1024  # 16 MiB streaming write buffer
UTQ_MAX_PASSTHROUGH_SHARD_BYTES = 5 * 1024 * 1024 * 1024  # 5 GiB max complete-mode passthrough shard
UTQ_COMPLETE_META_FILES: tuple[str, ...] = (
    "config.json",
    "configuration.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "tiktoken.model",
    "tekken.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
)

CB_SPECS: dict[int, tuple[str, int, int]] = {
    0: ("gauss128_i8", 64, 25),
    1: ("gauss512_i8", 256, 23),
    2: ("gauss1024_i8", 512, 22),
}

PINNED_LUT_SHA256: dict[int, str] = {
    0: "aa6c06926a77149c7b67b85133a65713c8d2236701877be30701b06b589a43e9",
    1: "78d6360ee930903895b2d4951be44af853634b3cb0123cd5ba91257684a27b79",
    2: "2dc4ad45759e26f61077cff63e76155ccb91b79e3a8b284a8b5dc4e0c46a6fee",
}

DEFAULT_CB_SCALE: dict[int, float] = {
    2: 0.90,
    3: 0.96,
    4: 1.00,
    5: 1.04,
    6: 1.08,
    7: 1.10,
    8: 1.10,
    9: 1.10,
    10: 1.16,
    11: 1.16,
    12: 1.22,
    13: 1.28,
    14: 1.18,
    15: 1.18,
    16: 1.18,
}

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def default_codebook_for_bpw_x2(rate_x2: int) -> int:
    """Return canonical codebook ID for a bpw_x2 in 2..16 (1.0..8.0 bpw)."""
    if rate_x2 < 2 or rate_x2 > 16:
        raise ValueError(f"Unsupported bpw_x2={rate_x2} (expected 2..16)")
    if rate_x2 <= 7:
        return 0  # gauss128_i8 (1.0-3.5 bpw)
    return 2      # gauss1024_i8 (4.0-8.0 bpw)


def valid_bpw_codebook(rate_x2: int, cb_id: int) -> bool:
    """Return True iff `(bpw_x2, cb_id)` has a compiled CUDA + Metal 4 kernel in `utq.v1`."""
    if rate_x2 < 2 or rate_x2 > 16:
        return False
    if rate_x2 <= 7:
        return cb_id == 0
    return cb_id in (1, 2)


def infer_tensor_kind(
    prefix: str,
    trellis_shape: list[int],
    kind_map: dict[str, str] | None = None,
) -> str:
    """Resolve canonical `utq.v1` tensor kind (`dense`, `moe`, or `embedding`)."""
    if kind_map and prefix in kind_map:
        k = str(kind_map[prefix])
        if k not in UTQ_VALID_KINDS:
            raise ValueError(f"{prefix}: invalid kind {k!r} (expected one of {sorted(UTQ_VALID_KINDS)})")
        return k
    if len(trellis_shape) == 4:
        return "moe"
    leaf = prefix.rsplit(".", 1)[-1]
    if leaf in UTQ_EMBED_LEAF_NAMES:
        return "embedding"
    return "dense"
