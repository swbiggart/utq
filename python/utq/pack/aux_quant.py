# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib predicates and verification for auxiliary passthrough quantization."""
from __future__ import annotations

import re
from typing import Any

from .._core.model_specs import is_mtp_key
from .constants import (
    UTQ_AUX_GROUP_SIZE,
    UTQ_FEATURE_INT8_GS64,
    UTQ_FEATURE_NF4_MTP_GS64,
    UTQ_FEATURE_INT8_PLE_GS64,
    UTQ_FEATURE_NF4_PLE_GS64,
)
from .ple_fp8 import PLE_NGRAM_SUBSTR, is_ple_ngram_tensor_key

_FLOAT_SRC_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32"})
_PLE_SHARD_SC_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+)\.weight_scale$")
_PLE_UNSHARDED_SC_RX = re.compile(r"^(.+\.ple\.ple_embedding\.ngram_embedding)\.weight_scale$")

_INT8_HC_GDN_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.out_proj.weight",
    "_hyper_connection.input_mix_weight_down.weight",
    "_hyper_connection.input_mix_weight_up.weight",
    "_hyper_connection.block_inject_weight.weight",
    ".hyper_connection_mixer.input_mix_weight_down.weight",
    ".hyper_connection_mixer.input_mix_weight_up.weight",
    ".hyper_connection_mixer.block_inject_weight.weight",
)

_MTP_SKIP_SUFFIXES: tuple[str, ...] = (
    ".mlp.gate.weight",
    ".mlp.shared_expert_gate.weight",
    ".norm.weight",
    "_norm.weight",
    "_layernorm.weight",
)


def aux_scale_key_for_weight(weight_key: str) -> str:
    """Return canonical `.weight_scale` companion key for an `int8_gs64` or `nf4_*_gs64` weight."""
    stem = weight_key[:-7] if weight_key.endswith(".weight") else weight_key
    return f"{stem}.weight_scale"


def is_ple_nf4_scale_key(name: str) -> bool:
    """Return True iff `name` is a per-shard or unsharded NF4 PLE `.weight_scale` key."""
    return PLE_NGRAM_SUBSTR in name and bool(
        _PLE_SHARD_SC_RX.match(name) or _PLE_UNSHARDED_SC_RX.match(name)
    )


def is_int8_gs64_candidate(name: str, shape: list[int], dtype: str) -> bool:
    """Return True iff passthrough tensor `(name, shape, dtype)` is eligible for `int8_gs64`."""
    if dtype not in _FLOAT_SRC_DTYPES or is_mtp_key(name) or is_ple_ngram_tensor_key(name):
        return False
    if len(shape) != 2 or shape[0] <= 0 or shape[1] < UTQ_AUX_GROUP_SIZE or (shape[1] % UTQ_AUX_GROUP_SIZE) != 0:
        return False
    return name.endswith(_INT8_HC_GDN_SUFFIXES)


def is_nf4_mtp_candidate(name: str, shape: list[int], dtype: str) -> bool:
    """Return True iff MTP tensor `(name, shape, dtype)` is eligible for `nf4_mtp_gs64`."""
    if dtype not in _FLOAT_SRC_DTYPES or not is_mtp_key(name):
        return False
    if len(shape) not in (2, 3) or any(d <= 0 for d in shape):
        return False
    if shape[-1] < UTQ_AUX_GROUP_SIZE or (shape[-1] % UTQ_AUX_GROUP_SIZE) != 0:
        return False
    if name.endswith(_MTP_SKIP_SUFFIXES):
        return False
    if len(shape) == 2 and shape[0] <= 1:
        return False
    return True


def validate_aux_quant_invariants(
    *,
    cfg: dict[str, Any],
    cfg_req_features: list[str],
    qcfg_req_features: list[str] | None,
    passthrough_set: set[str],
    shard_headers: dict[str, dict[str, Any]],
    errors: list[str],
) -> dict[str, Any]:
    """Check auxiliary tensor headers against both feature lists and linear manifests."""
    pt_tensors: dict[str, dict[str, Any]] = {}
    for ps in sorted(passthrough_set):
        hdr = shard_headers.get(ps) or {}
        for k, v in hdr.items():
            if k != "__metadata__" and isinstance(v, dict):
                pt_tensors[k] = v

    disk_int8: list[str] = []
    disk_int8_ple: list[str] = []
    disk_nf4_ple: list[str] = []
    disk_nf4_mtp: list[str] = []
    claimed_scales: set[str] = set()
    aux_stems: set[str] = set()
    for k, info in sorted(pt_tensors.items()):
        dt = str(info.get("dtype") or "")
        sh = info.get("shape")
        if dt == "I8":
            if is_ple_ngram_tensor_key(k):
                disk_int8_ple.append(k)
                feature = UTQ_FEATURE_INT8_PLE_GS64
            else:
                disk_int8.append(k)
                feature = UTQ_FEATURE_INT8_GS64
            aux_stems.add(k[:-7] if k.endswith(".weight") else k)
            if not isinstance(sh, list) or len(sh) != 2 or sh[0] <= 0 or sh[1] < 64 or (sh[1] % 64) != 0:
                errors.append(f"{feature} tensor {k!r} requires 2D shape [N, K] with K%64==0, got {sh!r}")
                continue
            sc_k = aux_scale_key_for_weight(k)
            sc = pt_tensors.get(sc_k)
            if sc is None:
                errors.append(f"{feature} tensor {k!r} missing required scale {sc_k!r}")
            else:
                claimed_scales.add(sc_k)
                if str(sc.get("dtype")) != "F16" or sc.get("shape") != [sh[0], sh[1] // 64]:
                    errors.append(
                        f"{feature} scale {sc_k!r} expected F16 {[sh[0], sh[1] // 64]}, "
                        f"got {sc.get('dtype')!r} {sc.get('shape')!r}"
                    )
        elif dt == "U8" and is_ple_ngram_tensor_key(k):
            disk_nf4_ple.append(k)
            aux_stems.add(k[:-7] if k.endswith(".weight") else k)
            if not isinstance(sh, list) or len(sh) != 2 or sh[0] <= 0 or sh[1] < 32 or (sh[1] % 32) != 0:
                errors.append(f"nf4_ple_gs64 tensor {k!r} requires 2D U8 [rows, D//2] with D%64==0, got {sh!r}")
                continue
            sc_k = aux_scale_key_for_weight(k)
            sc = pt_tensors.get(sc_k)
            if sc is None:
                errors.append(f"nf4_ple_gs64 tensor {k!r} missing required scale {sc_k!r}")
            else:
                claimed_scales.add(sc_k)
                if str(sc.get("dtype")) != "F16" or sc.get("shape") != [sh[0], sh[1] // 32]:
                    errors.append(
                        f"nf4_ple_gs64 scale {sc_k!r} expected F16 {[sh[0], sh[1] // 32]}, "
                        f"got {sc.get('dtype')!r} {sc.get('shape')!r}"
                    )
        elif dt == "U8" and is_mtp_key(k):
            disk_nf4_mtp.append(k)
            aux_stems.add(k[:-7] if k.endswith(".weight") else k)
            if (
                not isinstance(sh, list)
                or len(sh) not in (2, 3)
                or any(d <= 0 for d in sh)
                or sh[-1] < 32
                or (sh[-1] % 32) != 0
            ):
                errors.append(f"nf4_mtp_gs64 tensor {k!r} requires 2D/3D U8 [..., K//2] with K%64==0, got {sh!r}")
                continue
            sc_k = aux_scale_key_for_weight(k)
            sc = pt_tensors.get(sc_k)
            exp_sc = [*sh[:-1], sh[-1] // 32]
            if sc is None:
                errors.append(f"nf4_mtp_gs64 tensor {k!r} missing required scale {sc_k!r}")
            else:
                claimed_scales.add(sc_k)
                if str(sc.get("dtype")) != "F16" or sc.get("shape") != exp_sc:
                    errors.append(
                        f"nf4_mtp_gs64 scale {sc_k!r} expected F16 {exp_sc}, "
                        f"got {sc.get('dtype')!r} {sc.get('shape')!r}"
                    )

    _shard_w_rx = re.compile(r"^(.+)\.shard_\d+\.weight$")
    _scale_sufs = (".weight_scale", ".weight_scale_inv", ".weight_scale_2", ".scale_inv", ".scale")
    fp8_stems: set[str] = set()
    fp8_ple_global_scales: set[str] = set()
    for k, info in pt_tensors.items():
        if str(info.get("dtype") or "") in ("F8_E4M3", "F8_E5M2"):
            fp8_stems.add(k[:-7] if k.endswith(".weight") else k)
            if (m_sh := _shard_w_rx.match(k)) is not None:
                fp8_stems.add(m_sh.group(1))
            if is_ple_ngram_tensor_key(k):
                ple_root = k.split(".shard_", 1)[0] if ".shard_" in k else (k[:-7] if k.endswith(".weight") else k)
                fp8_ple_global_scales.add(f"{ple_root}.weight_scale")

    for k in sorted(pt_tensors):
        if k in claimed_scales:
            continue
        matched_suf = next((s for s in _scale_sufs if k.endswith(s)), None)
        if matched_suf is None:
            continue
        stem = k[: -len(matched_suf)]
        if PLE_NGRAM_SUBSTR in k:
            if k in fp8_ple_global_scales and not (disk_nf4_ple or disk_int8_ple):
                continue
            errors.append(f"unmatched/competing PLE scale tensor {k!r}")
            continue
        if stem in aux_stems:
            errors.append(f"competing auxiliary scale tensor {k!r}")
            continue
        if stem in fp8_stems:
            continue
        # Any remaining scale tensor without an owning quantized (I8 / NF4 / FP8) weight is an orphan
        if matched_suf == ".weight_scale" or is_mtp_key(k) or f"{stem}.weight" in pt_tensors or stem in pt_tensors:
            errors.append(f"orphan/competing scale tensor {k!r} without matching quantized weight")

    def _check_feat(feat: str, disk_list: list[str], manifest_key: str | None) -> None:
        has_disk = bool(disk_list)
        in_utq = feat in cfg_req_features
        in_cfg = (feat in qcfg_req_features) if qcfg_req_features is not None else False
        if has_disk and not in_utq:
            errors.append(f"utq_config.json: {feat!r} tensors present on disk but omitted from required_features")
        if has_disk and qcfg_req_features is None:
            errors.append(
                f"config.json: {feat!r} tensors present on disk require quantization_config "
                f"with quant_method='utq' and {feat!r} in required_features"
            )
        elif has_disk and not in_cfg:
            errors.append(f"config.json: {feat!r} tensors present on disk but omitted from required_features")
        if not has_disk and (in_utq or in_cfg):
            errors.append(f"required_features declares {feat!r} but no matching tensors exist in passthrough shards")
        if manifest_key is not None:
            raw_m = cfg.get(manifest_key)
            if has_disk:
                if not isinstance(raw_m, list) or sorted(str(x) for x in raw_m) != disk_list:
                    errors.append(
                        f"utq_config.json: {manifest_key!r} must match exact on-disk {feat} tensor keys "
                        f"({len(disk_list)} on disk)"
                    )
            elif raw_m is not None and raw_m != []:
                errors.append(f"utq_config.json: {manifest_key!r} declared without on-disk {feat} tensors")

    _check_feat(UTQ_FEATURE_INT8_GS64, disk_int8, "int8_gs64_tensors")
    declared = set(cfg_req_features).union(qcfg_req_features or ())
    if (disk_int8_ple and disk_nf4_ple) or {UTQ_FEATURE_INT8_PLE_GS64, UTQ_FEATURE_NF4_PLE_GS64} <= declared:
        errors.append("competing PLE encodings int8_ple_gs64 and nf4_ple_gs64")
    _check_feat(UTQ_FEATURE_INT8_PLE_GS64, disk_int8_ple, None)
    _check_feat(UTQ_FEATURE_NF4_PLE_GS64, disk_nf4_ple, None)
    _check_feat(UTQ_FEATURE_NF4_MTP_GS64, disk_nf4_mtp, "nf4_mtp_gs64_tensors")
    return {
        "int8_gs64_tensors": disk_int8,
        "int8_ple_gs64_tensors": disk_int8_ple,
        "nf4_ple_gs64_tensors": disk_nf4_ple,
        "nf4_mtp_gs64_tensors": disk_nf4_mtp,
    }
