#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only 3-Level Conformance Runner for `utq.v1`.

Verifies with ZERO GPU required:
  - Canonical `spec/luts.bin` & `spec/luts.sha256` against analytical LUTs
  - L1 (exact SHA-256 of decoded signed int8 code plane + IEEE-754 LE FP32 `W_rot`)
  - L2 (FP64 reference matvec & embedding row lookup against golden outputs)
  - L3 (100% rejection of all negative vectors by both `utq.pack` and `utq_decode_ref`)
  - Optional NumPy & PyTorch (`utq.decode`) cross-checks whenever installed
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from typing import Any

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UTQ_ROOT / "python"))
sys.path.insert(0, str(UTQ_ROOT / "reference"))

from utq.pack import verify_lut_hashes, verify_utq_dir, verify_utq_safetensors  # noqa: E402
from utq_decode_ref import (  # noqa: E402
    _np,
    decode_codes_and_wrot_bytes,
    embedding_lookup_f64,
    load_canonical_luts,
    ref_matvec_f64,
    validate_and_load_shard,
)


def _assert_close(got: list[float], exp: list[float], rtol: float, atol: float, label: str) -> None:
    if len(got) != len(exp):
        raise AssertionError(f"{label}: length mismatch {len(got)} != {len(exp)}")
    for i, (g, e) in enumerate(zip(got, exp)):
        if not math.isfinite(g) or abs(g - e) > atol + rtol * abs(e):
            raise AssertionError(f"{label}[{i}]: got={g!r} exp={e!r} (rtol={rtol}, atol={atol})")


def _check_luts() -> None:
    luts_bin = UTQ_ROOT / "spec" / "luts.bin"
    luts_sha = UTQ_ROOT / "spec" / "luts.sha256"
    if not luts_bin.is_file() or not luts_sha.is_file():
        raise FileNotFoundError("Missing spec/luts.bin or spec/luts.sha256")
    exp_blob_sha = luts_sha.read_text(encoding="utf-8").splitlines()[0].strip().split()[0]
    got_blob_sha = hashlib.sha256(luts_bin.read_bytes()).hexdigest()
    if got_blob_sha != exp_blob_sha:
        raise AssertionError(f"luts.bin SHA-256 mismatch: {got_blob_sha} != {exp_blob_sha}")
    verify_lut_hashes()
    load_canonical_luts(luts_bin)


def _check_positive_vector(
    vec_root: pathlib.Path,
    vec_json: pathlib.Path,
    luts: dict[int, list[int]],
    engines: list[bool],
    check_torch: bool,
) -> None:
    vec = json.loads(vec_json.read_text(encoding="utf-8"))
    shard_path = vec_json.parent / vec["shard"]

    # 1. Verify shard via utq.pack (compliant reader: strict_align=False MUST succeed even on unaligned!)
    vres = verify_utq_safetensors(shard_path, strict_utq=True, strict_align=False)
    if vec.get("aligned_16kb", True):
        if not vres["aligned_16kb"] or vres["warnings"]:
            raise AssertionError(f"{vec['id']}: expected 16 KB alignment, warnings={vres['warnings']}")
    else:
        if vres["aligned_16kb"] or not vres["warnings"]:
            raise AssertionError(f"{vec['id']}: unaligned vector should emit alignment warning without failing")
        # Opt-in --strict-align MUST reject the unaligned shard
        try:
            verify_utq_safetensors(shard_path, strict_utq=True, strict_align=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{vec['id']}: strict_align=True failed to reject unaligned shard")

    # 2. Validate & load via reference decoder
    hdr, tensors = validate_and_load_shard(shard_path)
    meta = hdr.get("__metadata__", {})
    su_aliases = json.loads(meta.get("signs_alias_json", "{}"))

    for t in vec["tensors"]:
        pfx = t["prefix"]
        cid = int(t["codebook_id"])
        orig_shape = t.get("orig_shape")
        tw_b = tensors[f"{pfx}.trellis"]
        tshape = hdr[f"{pfx}.trellis"]["shape"]
        sr_b = tensors[f"{pfx}.scales"]
        su_key = f"{pfx}.signs" if f"{pfx}.signs" in tensors else su_aliases[pfx]
        su_b = tensors[su_key]
        su_sh = hdr[su_key]["shape"]

        for use_np in engines:
            tag = f"{vec['id']}:{pfx}({'numpy' if use_np else 'stdlib'})"
            q_b, wrot_b = decode_codes_and_wrot_bytes(tw_b, tshape, sr_b, cid, luts=luts, use_numpy=use_np)
            got_q_sha = hashlib.sha256(q_b).hexdigest()
            got_w_sha = hashlib.sha256(wrot_b).hexdigest()
            if got_q_sha != t["l1_q_i8_sha256"]:
                raise AssertionError(f"{tag} L1 q_i8 SHA-256 mismatch: {got_q_sha} != {t['l1_q_i8_sha256']}")
            if got_w_sha != t["l1_w_rot_f32_sha256"]:
                raise AssertionError(f"{tag} L1 W_rot SHA-256 mismatch: {got_w_sha} != {t['l1_w_rot_f32_sha256']}")

            if t["kind"] == "moe":
                for e, y_exp in enumerate(t["l2_y_ref_f64_by_expert"]):
                    y_got = ref_matvec_f64(
                        tw_b, tshape, sr_b, su_b, su_sh, cid, t["l2_x_f32"], orig_shape,
                        expert_idx=e, luts=luts, use_numpy=use_np,
                    )
                    _assert_close(y_got, y_exp, 1e-11, 1e-11, f"{tag}[e={e}]")
            else:
                if "l2_y_ref_f64" in t:
                    y_got = ref_matvec_f64(
                        tw_b, tshape, sr_b, su_b, su_sh, cid, t["l2_x_f32"], orig_shape,
                        luts=luts, use_numpy=use_np,
                    )
                    _assert_close(y_got, t["l2_y_ref_f64"], 1e-11, 1e-11, f"{tag} matvec")
                if t["kind"] == "embedding" and "l2_embed_ref_f64" in t:
                    emb_got = embedding_lookup_f64(
                        tw_b, tshape, sr_b, su_b, su_sh, cid, t["l2_token_ids"], orig_shape,
                        luts=luts, use_numpy=use_np,
                    )
                    for ri, (gr, er) in enumerate(zip(emb_got, t["l2_embed_ref_f64"])):
                        _assert_close(gr, er, 1e-11, 1e-11, f"{tag} embed[{ri}]")

        if check_torch:
            _check_torch_parity(shard_path, t, vec["id"])


def _check_torch_parity(shard_path: pathlib.Path, t: dict[str, Any], vec_id: str) -> None:
    import torch
    from safetensors import safe_open
    from utq.decode import decode_utq_embedding_rows, dequantize_utq_tensor

    pfx = t["prefix"]
    cid = int(t["codebook_id"])
    orig_shape = t.get("orig_shape")
    rtol = float(t.get("rtol", 1e-4))
    atol = float(t.get("atol", 1e-5))
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
        tw = f.get_tensor(f"{pfx}.trellis")
        sr = f.get_tensor(f"{pfx}.scales")
        su_key = f"{pfx}.signs" if f"{pfx}.signs" in f.keys() else su_aliases[pfx]
        su = f.get_tensor(su_key)
    w = dequantize_utq_tensor(tw, sr, su, cb_id=cid, orig_shape=orig_shape, device="cpu")
    x = torch.tensor(t["l2_x_f32"], dtype=torch.float32)
    if t["kind"] == "moe":
        for e, y_exp in enumerate(t["l2_y_ref_f64_by_expert"]):
            y_got = (w[e] @ x).tolist()
            _assert_close(y_got, y_exp, rtol, atol, f"{vec_id}:{pfx}(torch)[e={e}]")
    else:
        if "l2_y_ref_f64" in t:
            y_got = (w @ x).tolist()
            _assert_close(y_got, t["l2_y_ref_f64"], rtol, atol, f"{vec_id}:{pfx}(torch)")
        if t["kind"] == "embedding" and "l2_embed_ref_f64" in t:
            rows = decode_utq_embedding_rows(
                tw, sr, su, cb_id=cid, token_ids=t["l2_token_ids"], orig_shape=orig_shape, device="cpu"
            )
            for ri, (gr, er) in enumerate(zip(rows.tolist(), t["l2_embed_ref_f64"])):
                _assert_close(gr, er, rtol, atol, f"{vec_id}:{pfx}(torch_embed)[{ri}]")


def _check_negative_vector(vec_root: pathlib.Path, item: dict[str, Any]) -> None:
    target = vec_root / item["path"]
    vid = item["id"]
    if item["kind"] == "dir":
        try:
            verify_utq_dir(target, strict_utq=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Negative dir vector {vid} was NOT rejected by verify_utq_dir!")
        shard_p = vec_root / item["shard"]
        if item.get("shard_valid"):
            # Proves the directory rejection came strictly from the manifest gate, not shard headers!
            verify_utq_safetensors(shard_p, strict_utq=True)
            validate_and_load_shard(shard_p)
            return
    else:
        shard_p = target

    for fn_name, fn in (
        ("verify_utq_safetensors", lambda p: verify_utq_safetensors(p, strict_utq=True)),
        ("utq_decode_ref.validate_and_load_shard", validate_and_load_shard),
    ):
        try:
            fn(shard_p)
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
        else:
            raise AssertionError(f"Negative vector {vid} was NOT rejected by {fn_name}!")


def main() -> int:
    vec_root = UTQ_ROOT / "conformance" / "vectors" / "v1"
    manifest = json.loads((vec_root / "manifest.json").read_text(encoding="utf-8"))

    _check_luts()
    luts = load_canonical_luts()
    engines = [False, True] if _np is not None else [False]
    check_torch = False
    try:
        import safetensors  # noqa: F401
        import torch  # noqa: F401

        check_torch = True
    except ImportError:
        check_torch = False

    for entry in manifest["positive"]:
        _check_positive_vector(vec_root, vec_root / entry["json"], luts, engines, check_torch)

    for entry in manifest["negative"]:
        _check_negative_vector(vec_root, entry)

    backends = ["stdlib"] + (["numpy"] if _np is not None else []) + (["torch(utq.decode)"] if check_torch else [])
    print(
        f"[utq-conformance] PASS: luts.bin=OK | positive={manifest['positive_count']}/{manifest['positive_count']} "
        f"(L1+L2) | negative={manifest['negative_count']}/{manifest['negative_count']} rejected (L3) | "
        f"backends={', '.join(backends)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
