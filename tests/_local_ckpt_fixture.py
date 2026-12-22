# SPDX-License-Identifier: Apache-2.0
"""Shared zero-GPU, zero-network synthetic complete checkpoint & HTTP Range fixture helpers."""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import pathlib
import struct
import threading
import types
from typing import Any

from utq._core.compat import compute_dir_compat_fingerprint
from utq._core.overlay import complete_base_manifest_sha256
from utq._core.paths import write_json_atomic
from utq.index._local_reuse import encode_expert_hash_sidecar, expert_payload_sha256
from utq.pack import (
    UTQ_FEATURE_PER_EXPERT,
    TensorWriteSpec,
    encode_f16_b64,
    encode_u32_b64,
    finalize_utq_dir,
    write_aligned_safetensors_streaming,
)

ROLES = ("gate_proj", "up_proj", "down_proj")
N_RT = 4  # N = 128
N_CB = 16  # K = 128
N_DIM = N_RT * 32
K_DIM = N_CB * 8
UNIT_BYTES = N_RT * N_CB * 16  # 1024 bytes per bpw_x2 step per expert


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _det_bytes(seed: str, nbytes: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(f"{seed}:{ctr}".encode("utf-8")).digest())
        ctr += 1
    return bytes(out[:nbytes])


def _det_scales(seed: str, n_dim: int) -> bytes:
    raw = _det_bytes(seed, n_dim * 4)
    vals = [0.05 + (b / 255.0) * 0.5 for b in raw[:n_dim]]
    return struct.pack(f"<{n_dim}f", *vals)


def _write_uniform_layer_shard(
    out_path: pathlib.Path,
    *,
    lid: int,
    n_experts: int,
    rx2: int,
    cb_id: int,
    model_fp: str,
    wfp: str,
    with_dense: bool = False,
    encoder_tag: str = "180aba4c4653",
    hessian_fp: str = "h" * 16,
    salt: str = "src",
) -> pathlib.Path:
    specs: list[TensorWriteSpec] = []
    rate_map: dict[str, int] = {}
    cb_map: dict[str, int] = {}
    su_alias: dict[str, str] = {}
    gu_signs = _det_bytes(f"signs:L{lid}:gu:{model_fp}", n_experts * (K_DIM // 32) * 4)
    dn_signs = _det_bytes(f"signs:L{lid}:dn:{model_fp}", n_experts * (K_DIM // 32) * 4)
    gpfx = f"model.layers.{lid}.mlp.experts.gate_proj"
    upfx = f"model.layers.{lid}.mlp.experts.up_proj"
    dpfx = f"model.layers.{lid}.mlp.experts.down_proj"

    specs.append(TensorWriteSpec(f"{gpfx}.signs", "U32", [n_experts, K_DIM // 32], gu_signs))
    su_alias[upfx] = f"{gpfx}.signs"
    specs.append(TensorWriteSpec(f"{dpfx}.signs", "U32", [n_experts, K_DIM // 32], dn_signs))

    for role, pfx in (("gate_proj", gpfx), ("up_proj", upfx), ("down_proj", dpfx)):
        tw_all = b"".join(
            _det_bytes(f"{salt}:tw:L{lid}:{role}:e{e}:r{rx2}:c{cb_id}", UNIT_BYTES * rx2)
            for e in range(n_experts)
        )
        sr_all = b"".join(
            _det_scales(f"{salt}:sr:L{lid}:{role}:e{e}:r{rx2}:c{cb_id}", N_DIM)
            for e in range(n_experts)
        )
        specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [n_experts, N_RT, N_CB, 4 * rx2], tw_all))
        specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [n_experts, N_DIM], sr_all))
        rate_map[pfx] = rx2
        cb_map[pfx] = cb_id

    if with_dense:
        dp = f"model.layers.{lid}.self_attn.q_proj"
        d_su = _det_bytes(f"dense_signs:L{lid}:{model_fp}", (K_DIM // 32) * 4)
        d_tw = _det_bytes(f"dense_tw:L{lid}:{model_fp}", UNIT_BYTES * 8)
        d_sr = _det_scales(f"dense_sr:L{lid}:{model_fp}", N_DIM)
        specs.append(TensorWriteSpec(f"{dp}.signs", "U32", [K_DIM // 32], d_su))
        specs.append(TensorWriteSpec(f"{dp}.trellis", "U32", [N_RT, N_CB, 32], d_tw))
        specs.append(TensorWriteSpec(f"{dp}.scales", "F32", [N_DIM], d_sr))
        rate_map[dp] = 8
        cb_map[dp] = 2

    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"], separators=(",", ":")),
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "scale_factor": "128.0",
        "bpw_x2_map_json": json.dumps(rate_map, sort_keys=True, separators=(",", ":")),
        "codebook_map_json": json.dumps(cb_map, sort_keys=True, separators=(",", ":")),
        "signs_alias_json": json.dumps(su_alias, sort_keys=True, separators=(",", ":")),
        "model_dir_name": "SyntheticMoE",
        "model_fingerprint": model_fp,
        "weight_content_fp": wfp,
        "layer_idx": str(lid),
        "seed": "42",
        "scope": "all" if with_dense else "experts",
        "block_ldl": "8",
        "damp": "0.01",
        "shrink_alpha": "0.0",
        "warm_steps": "4",
        "used_hessian": "1",
        "encoder_tag": encoder_tag,
        "hessian_fingerprint": hessian_fp,
    }
    if len(set(rate_map.values())) == 1:
        meta["bpw_x2"] = str(rx2)
    if len(set(cb_map.values())) == 1:
        meta["codebook_id"] = str(cb_id)
    write_aligned_safetensors_streaming(out_path, specs, metadata=meta)
    return out_path


def _write_mixed_layer_shard(
    out_path: pathlib.Path,
    *,
    lid: int,
    n_experts: int,
    expert_pairs_by_role: dict[str, list[tuple[int, int]]],
    model_fp: str,
    wfp: str,
    with_dense: bool = False,
    encoder_tag: str = "180aba4c4653",
    hessian_fp: str = "h" * 16,
    salt: str = "src",
) -> pathlib.Path:
    specs: list[TensorWriteSpec] = []
    u8_specs: list[TensorWriteSpec] = []
    rate_map: dict[str, int] = {}
    cb_map: dict[str, int] = {}
    su_alias: dict[str, str] = {}
    gu_signs = _det_bytes(f"signs:L{lid}:gu:{model_fp}", n_experts * (K_DIM // 32) * 4)
    dn_signs = _det_bytes(f"signs:L{lid}:dn:{model_fp}", n_experts * (K_DIM // 32) * 4)
    gpfx = f"model.layers.{lid}.mlp.experts.gate_proj"
    upfx = f"model.layers.{lid}.mlp.experts.up_proj"
    dpfx = f"model.layers.{lid}.mlp.experts.down_proj"

    specs.append(TensorWriteSpec(f"{gpfx}.signs", "U32", [n_experts, K_DIM // 32], gu_signs))
    su_alias[upfx] = f"{gpfx}.signs"
    specs.append(TensorWriteSpec(f"{dpfx}.signs", "U32", [n_experts, K_DIM // 32], dn_signs))

    any_ragged = False
    for role, pfx in (("gate_proj", gpfx), ("up_proj", upfx), ("down_proj", dpfx)):
        pairs = expert_pairs_by_role[role]
        tw_all = b"".join(
            _det_bytes(f"{salt}:tw:L{lid}:{role}:e{e}:r{rx2}:c{cb}", UNIT_BYTES * rx2)
            for e, (rx2, cb) in enumerate(pairs)
        )
        sr_all = b"".join(
            _det_scales(f"{salt}:sr:L{lid}:{role}:e{e}:r{rx2}:c{cb}", N_DIM)
            for e, (rx2, cb) in enumerate(pairs)
        )
        if len(set(pairs)) == 1:
            rx2, cb = pairs[0]
            specs.append(TensorWriteSpec(f"{pfx}.trellis", "U32", [n_experts, N_RT, N_CB, 4 * rx2], tw_all))
            specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [n_experts, N_DIM], sr_all))
            rate_map[pfx] = rx2
            cb_map[pfx] = cb
        else:
            any_ragged = True
            specs.append(TensorWriteSpec(f"{pfx}.trellis_flat", "U32", [len(tw_all) // 4], tw_all))
            specs.append(TensorWriteSpec(f"{pfx}.scales", "F32", [n_experts, N_DIM], sr_all))
            u8_specs.append(TensorWriteSpec(f"{pfx}.expert_bpw_x2", "U8", [n_experts], bytes(r for r, _ in pairs)))
            u8_specs.append(TensorWriteSpec(f"{pfx}.expert_codebook_id", "U8", [n_experts], bytes(c for _, c in pairs)))

    if with_dense:
        dp = f"model.layers.{lid}.self_attn.q_proj"
        d_su = _det_bytes(f"dense_signs:L{lid}:{model_fp}", (K_DIM // 32) * 4)
        d_tw = _det_bytes(f"dense_tw:L{lid}:{model_fp}", UNIT_BYTES * 8)
        d_sr = _det_scales(f"dense_sr:L{lid}:{model_fp}", N_DIM)
        specs.append(TensorWriteSpec(f"{dp}.signs", "U32", [K_DIM // 32], d_su))
        specs.append(TensorWriteSpec(f"{dp}.trellis", "U32", [N_RT, N_CB, 32], d_tw))
        specs.append(TensorWriteSpec(f"{dp}.scales", "F32", [N_DIM], d_sr))
        rate_map[dp] = 8
        cb_map[dp] = 2

    specs.extend(u8_specs)
    feats = ["lsb_ring", "packed_1bit_u32_signs"]
    if any_ragged:
        feats.append(UTQ_FEATURE_PER_EXPERT)
    meta = {
        "schema_version": "utq.v1",
        "format": "utq.v1",
        "format_version": "1",
        "min_reader_version": "1",
        "required_features_json": json.dumps(feats, separators=(",", ":")),
        "mul_const": "0x6B859E4D",
        "bit_order": "lsb_ring",
        "scale_factor": "128.0",
        "signs_alias_json": json.dumps(su_alias, sort_keys=True, separators=(",", ":")),
        "model_dir_name": "SyntheticMoE",
        "model_fingerprint": model_fp,
        "weight_content_fp": wfp,
        "layer_idx": str(lid),
        "seed": "42",
        "scope": "all" if with_dense else "experts",
        "block_ldl": "8",
        "damp": "0.01",
        "shrink_alpha": "0.0",
        "warm_steps": "4",
        "used_hessian": "1",
        "encoder_tag": encoder_tag,
        "hessian_fingerprint": hessian_fp,
    }
    if rate_map:
        meta["bpw_x2_map_json"] = json.dumps(rate_map, sort_keys=True, separators=(",", ":"))
    if cb_map:
        meta["codebook_map_json"] = json.dumps(cb_map, sort_keys=True, separators=(",", ":"))
    write_aligned_safetensors_streaming(out_path, specs, metadata=meta)
    return out_path


def build_synthetic_ecosystem(
    tmp_root: pathlib.Path,
    *,
    n_layers: int = 2,
    n_experts: int = 4,
    tiers: list[tuple[int, int]] = ((4, 0), (6, 0), (8, 1), (8, 2)),
    local_pairs: dict[int, dict[str, list[tuple[int, int]]]] | None = None,
    with_dense: bool = False,
    with_aux_lm_head: bool = True,
    with_nf4_ple: bool = False,
    with_verbatim_fp8_ple: bool = False,
    source_kind: str = "local",
) -> dict[str, Any]:
    """Create uniform source tiers, a complete local checkpoint, index JSON, and expert-hash sidecar."""
    ov_base_sha = hashlib.sha256(b"synthetic-base-manifest").hexdigest()
    model_fp = ov_base_sha[:16]
    wfps = {lid: hashlib.sha256(f"wfp:L{lid}".encode()).hexdigest()[:16] for lid in range(n_layers)}

    src_dirs: dict[str, pathlib.Path] = {}
    sources_list: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}
    hash_records: list[tuple[str, str, int, int, int, bytes]] = []
    compat_fp: str | None = None

    for rx2, cb in tiers:
        sk = f"r{rx2}_cb{cb}"
        sdir = tmp_root / f"src_{sk}"
        sdir.mkdir(parents=True, exist_ok=True)
        src_dirs[sk] = sdir
        shards_meta: dict[str, Any] = {}
        stats_layers: dict[str, Any] = {}
        hdr_pairs: list[tuple[str, dict[str, Any]]] = []
        for lid in range(n_layers):
            fn = f"model-utq-L{lid:03d}.safetensors"
            sp = _write_uniform_layer_shard(
                sdir / fn, lid=lid, n_experts=n_experts, rx2=rx2, cb_id=cb,
                model_fp=model_fp, wfp=wfps[lid], with_dense=False,
            )
            fsha = sha256_file(sp)
            from utq._core.paths import read_safetensors_header

            hdr, _, _ = read_safetensors_header(sp)
            hdr_pairs.append((fn, hdr))
            shards_meta[str(lid)] = {
                "filename": fn,
                "size_bytes": sp.stat().st_size,
                "sha256": fsha,
                "num_experts": n_experts,
                "projection_roles": list(ROLES),
                "gu_signs_shared": True,
                "weight_content_fp": wfps[lid],
                "encoder_tag": "180aba4c4653",
                "hessian_fingerprint": "h" * 16,
            }
            projs_st: dict[str, Any] = {}
            gu_signs = _det_bytes(f"signs:L{lid}:gu:{model_fp}", n_experts * (K_DIM // 32) * 4)
            dn_signs = _det_bytes(f"signs:L{lid}:dn:{model_fp}", n_experts * (K_DIM // 32) * 4)
            for ri, role in enumerate(ROLES):
                pfx = f"model.layers.{lid}.mlp.experts.{role}"
                signs_b = dn_signs if role == "down_proj" else gu_signs
                for e in range(n_experts):
                    tw_b = _det_bytes(f"src:tw:L{lid}:{role}:e{e}:r{rx2}:c{cb}", UNIT_BYTES * rx2)
                    sr_b = _det_scales(f"src:sr:L{lid}:{role}:e{e}:r{rx2}:c{cb}", N_DIM)
                    dig = expert_payload_sha256(str(lid), pfx, e, rx2, cb, tw_b, sr_b, signs_b)
                    hash_records.append((fsha, pfx, e, rx2, cb, dig))
                # Distinct error curves per expert & rate so DP has clear gradients.
                errs = [
                    round((1.5 + 0.4 * e + 0.15 * ri + 0.1 * lid) / (rx2 * rx2 + 0.05 * cb), 5)
                    for e in range(n_experts)
                ]
                projs_st[role] = {
                    "num_experts": n_experts,
                    "bpw_x2": rx2,
                    "codebook_id": cb,
                    "trellis_bytes_per_expert": UNIT_BYTES * rx2,
                    "shape": [n_experts, N_DIM, K_DIM],
                    "h_err_f16_b64": encode_f16_b64(errs),
                    "expert_hits_u32_b64": encode_u32_b64([500] * n_experts),
                }
            stats_layers[str(lid)] = {"projections": projs_st}
        cfp = compute_dir_compat_fingerprint(hdr_pairs, ctx=str(sdir))
        assert cfp is not None
        compat_fp = compat_fp or cfp
        assert compat_fp == cfp
        src_entry: dict[str, Any] = {
            "key": sk,
            "bpw_x2": rx2,
            "codebook_id": cb,
            "author": "tester",
            "metric_source": "hessian_weighted_error",
            "shards": shards_meta,
        }
        if source_kind == "hf":
            src_entry["source_kind"] = "hf"
            src_entry["repo_id"] = f"tester/Synth-{sk}"
            src_entry["revision"] = "a" * 40
        else:
            src_entry["source_kind"] = "local"
            src_entry["local_dir"] = str(sdir)
        sources_list.append(src_entry)
        source_stats[sk] = stats_layers

    sidecar_bytes = encode_expert_hash_sidecar(hash_records)
    sidecar_path = tmp_root / "utq_expert_hashes.bin"
    sidecar_path.write_bytes(sidecar_bytes)

    # Build a complete local checkpoint directory.
    local_dir = tmp_root / "local_complete_ckpt"
    local_dir.mkdir(parents=True, exist_ok=True)
    for lid in range(n_layers):
        fn = f"model-utq-L{lid:03d}.safetensors"
        if local_pairs is not None and lid in local_pairs:
            _write_mixed_layer_shard(
                local_dir / fn, lid=lid, n_experts=n_experts, expert_pairs_by_role=local_pairs[lid],
                model_fp=model_fp, wfp=wfps[lid], with_dense=with_dense,
            )
        else:
            rx2, cb = tiers[0]
            _write_uniform_layer_shard(
                local_dir / fn, lid=lid, n_experts=n_experts, rx2=rx2, cb_id=cb,
                model_fp=model_fp, wfp=wfps[lid], with_dense=with_dense,
            )

    if with_aux_lm_head:
        aux_specs = [
            TensorWriteSpec("lm_head.signs", "U32", [K_DIM // 32], _det_bytes("aux:su", (K_DIM // 32) * 4)),
            TensorWriteSpec("lm_head.trellis", "U32", [N_RT, N_CB, 32], _det_bytes("aux:tw", UNIT_BYTES * 8)),
            TensorWriteSpec("lm_head.scales", "F32", [N_DIM], _det_scales("aux:sr", N_DIM)),
        ]
        aux_meta = {
            "schema_version": "utq.v1", "format": "utq.v1", "format_version": "1", "min_reader_version": "1",
            "required_features_json": json.dumps(["lsb_ring", "packed_1bit_u32_signs"], separators=(",", ":")),
            "mul_const": "0x6B859E4D", "bit_order": "lsb_ring", "scale_factor": "128.0",
            "bpw_x2": "8", "codebook_id": "2",
            "model_dir_name": "SyntheticMoE", "model_fingerprint": model_fp, "encoder_tag": "180aba4c4653",
        }
        write_aligned_safetensors_streaming(local_dir / "model-utq-lm_head.safetensors", aux_specs, metadata=aux_meta)

    pt_specs = [TensorWriteSpec("model.norm.weight", "BF16", [N_DIM], _det_bytes("pt:norm", N_DIM * 2))]
    if with_nf4_ple:
        pt_specs.extend([
            TensorWriteSpec(
                "model.language_model.ple.ple_embedding.ngram_embedding.shard_0.weight",
                "U8", [64, 32], _det_bytes("pt:ple_q", 64 * 32),
            ),
            TensorWriteSpec(
                "model.language_model.ple.ple_embedding.ngram_embedding.shard_0.weight_scale",
                "F16", [64, 1], _det_bytes("pt:ple_s", 128),
            ),
        ])
    pt_path = local_dir / "model-utq-passthrough-00001.safetensors"
    write_aligned_safetensors_streaming(pt_path, pt_specs, metadata={"utq_role": "passthrough"})
    pt_shas = {pt_path.name: sha256_file(pt_path)}
    verbatim_shards: list[str] = []

    if with_verbatim_fp8_ple:
        # Deliberately unaligned (standard HF safetensors header) verbatim FP8 PLE donor shard.
        v_path = local_dir / "ple-donor-00001.safetensors"
        t_data = _det_bytes("fp8:ple", 64 * 64)
        s_data = _det_scales("fp8:ple_s", 1)
        vhdr = {
            "model.language_model.ple.ple_embedding.ngram_embedding.shard_0.weight": {
                "dtype": "F8_E4M3", "shape": [64, 64], "data_offsets": [0, len(t_data)],
            },
            "model.language_model.ple.ple_embedding.ngram_embedding.weight_scale": {
                "dtype": "F32", "shape": [1], "data_offsets": [len(t_data), len(t_data) + len(s_data)],
            },
        }
        hb = json.dumps(vhdr, separators=(",", ":")).encode("utf-8")
        v_path.write_bytes(struct.pack("<Q", len(hb)) + hb + t_data + s_data)
        pt_shas[v_path.name] = sha256_file(v_path)
        verbatim_shards.append(v_path.name)

    comp_base_sha = complete_base_manifest_sha256(ov_base_sha, pt_shas)
    model_cfg: dict[str, Any] = {
        "model_type": "qwen4",
        "architectures": ["Qwen4ForCausalLM"],
        "text_config": {
            "model_type": "qwen4_text",
            "num_hidden_layers": n_layers,
            "num_experts": n_experts,
            "hidden_size": K_DIM,
            "moe_intermediate_size": N_DIM,
        },
    }
    if with_nf4_ple:
        model_cfg["text_config"]["ple_embedding_dtype"] = "nf4_gs64"
    elif with_verbatim_fp8_ple:
        model_cfg["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    write_json_atomic(local_dir / "config.json", model_cfg)
    write_json_atomic(local_dir / "tokenizer_config.json", {"model_max_length": 4096})
    (local_dir / "LICENSE").write_text("Apache-2.0 synthetic test license\n", encoding="utf-8")

    seed_cfg: dict[str, Any] = {
        "packaging_mode": "complete",
        "passthrough_shards": sorted(pt_shas),
        "shard_sha256": pt_shas,
        "base_manifest_sha256": comp_base_sha,
        "base_revision": "rev-synth-001",
        "base_model": "org/SyntheticMoE",
    }
    if with_nf4_ple:
        seed_cfg["ple_embedding_dtype"] = "nf4_gs64"
    elif with_verbatim_fp8_ple:
        seed_cfg["ple_embedding_dtype"] = "float8_e4m3fn"
        seed_cfg["verbatim_passthrough_shards"] = verbatim_shards
        seed_cfg["ple_source_manifest_sha256"] = hashlib.sha256(b"ple-donor").hexdigest()
    write_json_atomic(local_dir / "utq_config.json", seed_cfg)
    finalize_utq_dir(
        local_dir, model_dir=None, base_revision="rev-synth-001",
        expected_layers=list(range(n_layers)),
        extra_config={"base_model": "org/SyntheticMoE", "compat_fingerprint": compat_fp},
    )

    # Build domain profiles (general, code, math).
    dom_profs: dict[str, Any] = {}
    for dname, weights in (
        ("general", [1.0 / n_experts] * n_experts),
        ("code", [0.60, 0.25, 0.10, 0.05][:n_experts]),
        ("math", [0.05, 0.10, 0.25, 0.60][:n_experts]),
    ):
        sw = sum(weights)
        norm_w = [w / sw for w in weights]
        dom_profs[dname] = {
            "schema_version": "utq.router_profile.v1",
            "profile_name": dname,
            "tokens_traced": 4096,
            "layers": {
                str(lid): {
                    "num_experts": n_experts,
                    "routing_weight_sq_share_f16_b64": encode_f16_b64(norm_w),
                    "expert_hits_u32_b64": encode_u32_b64([500] * n_experts),
                }
                for lid in range(n_layers)
            },
        }

    index_doc = {
        "schema_version": "utq.index.v1",
        "base_model": "org/SyntheticMoE",
        "base_manifest_sha256": ov_base_sha,
        "base_revision": "rev-synth-001",
        "compat_fingerprint": compat_fp,
        "expert_hashes_sha256": sha256_file(sidecar_path),
        "author": "tester",
        "stats_metric_source": "hessian_weighted_error",
        "sources": sources_list,
        "source_stats": source_stats,
        "domain_profiles": dom_profs,
    }
    index_path = tmp_root / "utq_index.json"
    write_json_atomic(index_path, index_doc)

    return {
        "index_doc": index_doc,
        "index_path": index_path,
        "local_dir": local_dir,
        "src_dirs": src_dirs,
        "sidecar_path": sidecar_path,
        "sidecar_sha": sha256_file(sidecar_path),
        "compat_fp": compat_fp,
        "ov_base_sha": ov_base_sha,
        "comp_base_sha": comp_base_sha,
    }


class RangeTestServer:
    """Loopback HTTP server serving source shards with strict Range tracking and optional 200 fault injection."""

    def __init__(self, root_map: dict[str, pathlib.Path], *, force_http_200: bool = False) -> None:
        self.root_map = root_map
        self.force_http_200 = force_http_200
        self.requests: list[tuple[str, str | None, int]] = []
        self.total_bytes = 0
        self._srv: http.server.ThreadingHTTPServer | None = None
        self._thr: threading.Thread | None = None

    def __enter__(self) -> RangeTestServer:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                parts = self.path.lstrip("/").split("/", 1)
                if len(parts) != 2 or parts[0] not in parent.root_map:
                    self.send_error(404)
                    return
                fp = parent.root_map[parts[0]] / parts[1]
                if not fp.is_file():
                    self.send_error(404)
                    return
                data = fp.read_bytes()
                tot = len(data)
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes=") and not parent.force_http_200:
                    lo_s, hi_s = rng[6:].split("-", 1)
                    lo = int(lo_s)
                    hi = min(tot - 1, int(hi_s)) if hi_s else tot - 1
                    body = data[lo : hi + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{tot}")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    parent.requests.append((self.path, rng, len(body)))
                    parent.total_bytes += len(body)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(tot))
                    self.end_headers()
                    self.wfile.write(data)
                    parent.requests.append((self.path, rng, tot))
                    parent.total_bytes += tot

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thr = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thr.start()
        return self

    @property
    def port(self) -> int:
        assert self._srv is not None
        return int(self._srv.server_address[1])

    def url_resolver(self, repo_id: str, revision: str, filename: str) -> str:
        sk = repo_id.split("Synth-", 1)[-1]
        return f"http://127.0.0.1:{self.port}/{sk}/{filename}"

    def make_mock_api(self) -> Any:
        root_map = self.root_map

        def _repo_info(*, repo_id: str, revision: str | None = None, files_metadata: bool = True, **kw: Any) -> Any:
            sk = repo_id.split("Synth-", 1)[-1]
            sdir = root_map[sk]
            sibs = []
            for p in sorted(sdir.glob("*.safetensors")):
                sibs.append(
                    types.SimpleNamespace(
                        rfilename=p.name,
                        size=p.stat().st_size,
                        lfs={"sha256": sha256_file(p), "size": p.stat().st_size},
                    )
                )
            return types.SimpleNamespace(sha=revision or "a" * 40, siblings=sibs)

        return types.SimpleNamespace(repo_info=functools.partial(_repo_info))

    def __exit__(self, *args: Any) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()
