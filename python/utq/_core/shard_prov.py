# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only shard provenance dataclasses, accumulator, and shard-pool matching helpers."""
from __future__ import annotations

import json
import os
import pathlib
import secrets
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from .paths import assert_safe_output_file, read_safetensors_header, unique_object
from .target_coverage import check_target_stats


def format_seed_hex(seed: int) -> str:
    return f"0x{int(seed) & 0xFFFFFFFF:08X}"


def format_float_meta(val: float) -> str:
    return f"{float(val):.8g}"


def link_or_copy_atomic(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Atomically hardlink (or copy across filesystems) `src` -> `dst`."""
    dst_p = assert_safe_output_file(pathlib.Path(dst), "link_or_copy_atomic")
    tmp_path: pathlib.Path | None = None
    try:
        linked = False
        for _ in range(16):
            cand = dst_p.parent / f".{dst_p.name}.{secrets.token_hex(8)}.tmp"
            try:
                os.link(src, cand)
                tmp_path = cand
                linked = True
                break
            except FileExistsError:
                continue
            except FileNotFoundError:
                raise
            except OSError:
                break
        if not linked:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dst_p.parent,
                prefix=f".{dst_p.name}.",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_path = pathlib.Path(tf.name)
                with open(src, "rb") as sf:
                    shutil.copyfileobj(sf, tf, length=1 << 20)
                tf.flush()
                os.fsync(tf.fileno())
            shutil.copystat(src, tmp_path)
        assert tmp_path is not None
        assert_safe_output_file(dst_p, "link_or_copy_atomic")
        os.replace(tmp_path, dst_p)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def write_text_atomic(path: pathlib.Path, content: str) -> None:
    """Atomically write UTF-8 text to `path` via an exclusive same-directory temp file + `os.replace()`."""
    dst = assert_safe_output_file(pathlib.Path(path), "write_text_atomic")
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp", delete=False,
        ) as tf:
            tmp_path = pathlib.Path(tf.name)
            tf.write(content)
            tf.flush()
            os.fsync(tf.fileno())
        assert_safe_output_file(dst, "write_text_atomic")
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _scalar_or_map_match(
    m: dict[str, Any],
    scalar_key: str,
    map_key: str,
    expected_scalar: int,
    expected_map: dict[str, int] | None,
) -> bool:
    exp_set = {int(v) for v in expected_map.values()} if expected_map else {int(expected_scalar)}
    if len(exp_set) == 1:
        if scalar_key in m and int(m[scalar_key]) != next(iter(exp_set)):
            return False
        if scalar_key not in m and not expected_map:
            return False
    elif scalar_key in m:
        return False

    got_map = json.loads(m[map_key], object_pairs_hook=unique_object) if map_key in m else None
    if expected_map:
        if not isinstance(got_map, dict) or set(got_map.keys()) != set(expected_map.keys()):
            return False
        return all(int(got_map.get(pfx, -1)) == int(val) for pfx, val in expected_map.items())
    if isinstance(got_map, dict):
        return all(int(v) == int(expected_scalar) for v in got_map.values())
    return True


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


@dataclass(frozen=True)
class ShardProvenance:
    """Single source of truth for layer shard resume validation, pool keys, and metadata stamping."""

    expected_rx2: int
    expected_cid: int
    expected_proj_rates: dict[str, int] | None
    expected_proj_cbs: dict[str, int] | None
    block_ldl: int
    used_hessian: bool
    hessian_fingerprint: str
    seed: int
    damp: float
    warm_steps: int
    model_dir_name: str
    model_fingerprint: str
    scope: str
    adapter: str
    encoder_tag: str
    shrink_alpha: float | None = None
    cal_docs: int | None = None
    cal_len: int | None = None
    cal_file_name: str | None = None
    cal_file_sha256: str | None = None
    cal_shuffle_seed: int | None = None
    hessian_mode: str = "fp"
    cal_sig: str | None = None
    weight_content_fp: str | None = None
    allow_no_hessian: bool = False
    expected_shapes: dict[str, tuple[int, ...]] | None = None
    exclude_proj: tuple[str, ...] = ()
    quant_mode: str | None = None

    def selection_metadata(self) -> dict[str, str]:
        if self.quant_mode is None:
            return {}
        return {"exclude_proj": _compact_json(sorted(set(self.exclude_proj))), "quant_mode": self.quant_mode}

    def matches_metadata(self, m: dict[str, Any]) -> bool:
        """Return True iff shard header metadata matches every expected provenance parameter."""
        try:
            if not _scalar_or_map_match(m, "bpw_x2", "bpw_x2_map_json", self.expected_rx2, self.expected_proj_rates):
                return False
            if not _scalar_or_map_match(
                m, "codebook_id", "codebook_map_json", self.expected_cid, self.expected_proj_cbs
            ):
                return False
            if self.expected_proj_rates is not None:
                check_target_stats(m, self.expected_proj_rates, self.expected_proj_cbs, self.expected_shapes)
            if any(m.get(k) != v for k, v in self.selection_metadata().items()):
                return False
            eq_str = (
                ("hessian_fingerprint", self.hessian_fingerprint),
                ("model_dir_name", self.model_dir_name),
                ("model_fingerprint", self.model_fingerprint),
                ("scope", self.scope),
                ("adapter", self.adapter),
                ("encoder_tag", self.encoder_tag),
                ("seed", format_seed_hex(self.seed)),
                ("damp", format_float_meta(self.damp)),
            )
            if any(m.get(k) != v for k, v in eq_str):
                return False
            if self.weight_content_fp is not None and m.get("weight_content_fp") != self.weight_content_fp:
                return False
            if int(m.get("block_ldl", -1)) != int(self.block_ldl):
                return False
            if str(m.get("used_hessian", "")).lower() != ("true" if self.used_hessian else "false"):
                return False
            if self.used_hessian:
                if "used_hessian_all" in m and str(m.get("used_hessian_all", "")).lower() != "true":
                    return False
                hmode_val = str(m.get("hessian_mode") or m.get("utq_hessian_mode") or "").strip().lower()
                if hmode_val in ("none", "rtn", "fallback", "rtn_fallback"):
                    return False
                tstats_raw = m.get("targets_json") if "targets_json" in m else m.get("utq_target_stats")
                if tstats_raw is not None:
                    tstats = json.loads(tstats_raw) if isinstance(tstats_raw, str) else tstats_raw
                    if not isinstance(tstats, list) or not tstats:
                        return False
                    for t_rec in tstats:
                        if not isinstance(t_rec, dict) or t_rec.get("used_hessian") is not True:
                            return False
                        t_hm = str(t_rec.get("hessian_mode", "")).strip().lower()
                        if t_hm in ("none", "rtn", "fallback", "rtn_fallback"):
                            return False
                elif hmode_val == "mixed":
                    return False
            if int(m.get("warm_steps", -1)) != int(self.warm_steps):
                return False
            if self.shrink_alpha is not None and m.get("shrink_alpha") != format_float_meta(self.shrink_alpha):
                return False
            if self.cal_docs is not None and int(m.get("cal_docs", -1)) != int(self.cal_docs):
                return False
            if self.cal_len is not None and int(m.get("cal_len", -1)) != int(self.cal_len):
                return False
            if self.cal_file_sha256 is not None and m.get("cal_file_sha256") != self.cal_file_sha256:
                return False
            if self.cal_shuffle_seed is not None and m.get("cal_shuffle_seed") != str(self.cal_shuffle_seed):
                return False
            return True
        except Exception:
            return False

    def matches_shard(self, shard_path: pathlib.Path, *, verify_fn: Callable[..., dict[str, Any]]) -> bool:
        try:
            meta = verify_fn(shard_path, strict_utq=True)["metadata"]
            if not self.matches_metadata(meta):
                return False
            if self.expected_proj_rates is not None:
                hdr, _, _ = read_safetensors_header(shard_path)
                check_target_stats(meta, self.expected_proj_rates, self.expected_proj_cbs, self.expected_shapes, hdr)
            return True
        except Exception:
            return False

    def pool_key(self, layer_idx: int, *, pool_key_fn: Callable[..., str]) -> str:
        kwargs: dict[str, Any] = {
            "model_dir_name": self.model_dir_name,
            "model_fingerprint": self.model_fingerprint,
            "scope": self.scope,
            "adapter": self.adapter,
            "layer_idx": layer_idx,
            "proj_rates": self.expected_proj_rates,
            "proj_cbs": self.expected_proj_cbs,
            "rate_x2": self.expected_rx2,
            "cb_id": self.expected_cid,
            "block_ldl": self.block_ldl,
            "damp": self.damp,
            "shrink_alpha": self.shrink_alpha,
            "warm_steps": self.warm_steps,
            "seed": self.seed,
            "used_hessian": self.used_hessian,
            "hessian_mode": self.hessian_mode,
            "hessian_fingerprint": self.hessian_fingerprint,
            "encoder_tag": self.encoder_tag,
        }
        if self.cal_sig is not None:
            kwargs["cal_sig"] = self.cal_sig
        if self.weight_content_fp is not None:
            kwargs["weight_content_fp"] = self.weight_content_fp
        if self.quant_mode is not None:
            kwargs.update(self.selection_metadata())
        return pool_key_fn(**kwargs)

    def pool_shard_path(
        self, pool_dir: pathlib.Path, layer_idx: int, *, pool_key_fn: Callable[..., str]
    ) -> pathlib.Path:
        return pool_dir / f"L{layer_idx:03d}_{self.pool_key(layer_idx, pool_key_fn=pool_key_fn)}.safetensors"

    def build_metadata(
        self,
        *,
        layer_idx: int,
        format_version: int,
        mul_const: int,
        bit_order: str,
        hessian_mode: str,
        cb_map: dict[str, int],
        rate_map_proj: dict[str, int],
        target_stats: list[dict[str, Any]],
        orig_shapes: dict[str, list[int]],
        su_aliases: dict[str, str],
    ) -> dict[str, str]:
        meta: dict[str, str] = {
            "format": "utq.v1",
            "format_version": str(format_version),
            "mul_const": f"0x{mul_const:08X}",
            "bit_order": bit_order,
            "model_dir_name": self.model_dir_name,
            "model_fingerprint": self.model_fingerprint,
            "scope": self.scope,
            "adapter": self.adapter,
            "encoder_tag": self.encoder_tag,
            "layer_idx": str(layer_idx),
            "block_ldl": str(self.block_ldl),
            "damp": format_float_meta(self.damp),
        }
        meta.update(self.selection_metadata())
        if self.shrink_alpha is not None:
            meta["shrink_alpha"] = format_float_meta(self.shrink_alpha)
        meta["warm_steps"] = str(self.warm_steps)
        meta["seed"] = format_seed_hex(self.seed)
        if self.cal_docs is not None:
            meta["cal_docs"] = str(self.cal_docs)
        if self.cal_len is not None:
            meta["cal_len"] = str(self.cal_len)
        if self.cal_file_name is not None:
            meta["cal_file"] = self.cal_file_name
        if self.cal_file_sha256 is not None:
            meta["cal_file_sha256"] = self.cal_file_sha256
        if self.cal_docs is not None:
            meta["cal_shuffle_seed"] = str(self.cal_shuffle_seed)
        if self.weight_content_fp is not None:
            meta["weight_content_fp"] = self.weight_content_fp
        all_targets_hessian = (
            bool(self.used_hessian)
            and str(hessian_mode).strip().lower() not in ("none", "rtn", "fallback", "rtn_fallback")
            and (not target_stats or all(bool(t.get("used_hessian")) for t in target_stats))
        )
        meta["used_hessian"] = "true" if all_targets_hessian else "false"
        meta["used_hessian_all"] = "true" if all_targets_hessian else "false"
        meta["allow_no_hessian"] = "true" if self.allow_no_hessian else "false"
        meta["hessian_mode"] = hessian_mode
        meta["hessian_fingerprint"] = self.hessian_fingerprint
        meta["codebook_map_json"] = _compact_json(cb_map)
        meta["bpw_x2_map_json"] = _compact_json(rate_map_proj)
        if any(r >= 13 for r in rate_map_proj.values()):
            meta["required_features_json"] = _compact_json(["rate_high"])
        meta["targets_json"] = _compact_json(target_stats)
        if self.expected_shapes is not None:
            if rate_map_proj != self.expected_proj_rates or cb_map != self.expected_proj_cbs:
                raise ValueError(f"Layer {layer_idx}: emitted assignments differ from selected source targets")
        if len(set(rate_map_proj.values())) == 1:
            meta["bpw_x2"] = str(next(iter(rate_map_proj.values())))
        if len(set(cb_map.values())) == 1:
            meta["codebook_id"] = str(next(iter(cb_map.values())))
        if orig_shapes:
            meta["orig_shapes_json"] = _compact_json(orig_shapes)
        if self.expected_shapes is not None:
            check_target_stats(meta, rate_map_proj, cb_map, self.expected_shapes)
        if su_aliases:
            meta["signs_alias_json"] = _compact_json(su_aliases)
        return meta


@dataclass(frozen=True)
class AuxShardProvenance:
    """Single source of truth for `embed_tokens` / `lm_head` auxiliary shard provenance."""

    prefix: str
    kind: str
    orig_shape: tuple[int, int]
    rate_x2: int
    cb_id: int
    used_hessian: bool
    hessian_fingerprint: str
    block_ldl: int
    damp: float
    warm_steps: int
    seed: int
    row_chunk: int
    model_dir_name: str
    model_fingerprint: str
    encoder_tag: str
    weight_content_fp: str | None = None

    def matches_metadata(self, m: dict[str, Any]) -> bool:
        try:
            int_checks = (
                ("bpw_x2", self.rate_x2),
                ("codebook_id", self.cb_id),
                ("aux_block_ldl", self.block_ldl),
                ("aux_warm_steps", self.warm_steps),
                ("aux_row_chunk", self.row_chunk),
            )
            if any(int(m.get(k, -1)) != int(v) for k, v in int_checks):
                return False
            str_checks = (
                ("model_dir_name", self.model_dir_name),
                ("model_fingerprint", self.model_fingerprint),
                ("encoder_tag", self.encoder_tag),
                ("hessian_fingerprint", self.hessian_fingerprint),
                ("aux_damp", format_float_meta(self.damp)),
                ("aux_seed", format_seed_hex(self.seed)),
            )
            if any(m.get(k) != v for k, v in str_checks):
                return False
            if self.weight_content_fp is not None and m.get("weight_content_fp") != self.weight_content_fp:
                return False
            if str(m.get("aux_used_hessian", "")).lower() != ("true" if self.used_hessian else "false"):
                return False
            exp_sh = [int(self.orig_shape[0]), int(self.orig_shape[1])]
            return (
                json.loads(m.get("kind_map_json", "{}")) == {self.prefix: self.kind}
                and json.loads(m.get("orig_shapes_json", "{}")) == {self.prefix: exp_sh}
                and json.loads(m.get("bpw_x2_map_json", "{}")) == {self.prefix: int(self.rate_x2)}
                and json.loads(m.get("codebook_map_json", "{}")) == {self.prefix: int(self.cb_id)}
            )
        except Exception:
            return False

    def matches_shard(self, shard_path: pathlib.Path, *, verify_fn: Callable[..., dict[str, Any]]) -> bool:
        try:
            return self.matches_metadata(verify_fn(shard_path, strict_utq=True, strict_align=True)["metadata"])
        except Exception:
            return False

    def build_metadata(
        self,
        *,
        role: str,
        hessian_mode: str,
        format_version: int,
        min_reader_version: int,
        mul_const: int,
        bit_order: str,
        target_stat: dict[str, Any],
    ) -> dict[str, str]:
        meta: dict[str, str] = {
            "schema_version": "utq.v1",
            "format": "utq.v1",
            "format_version": str(format_version),
            "min_reader_version": str(min_reader_version),
            "mul_const": f"0x{mul_const:08X}",
            "bit_order": bit_order,
            "bpw_x2": str(int(self.rate_x2)),
            "codebook_id": str(int(self.cb_id)),
            "bpw_x2_map_json": _compact_json({self.prefix: int(self.rate_x2)}),
            "codebook_map_json": _compact_json({self.prefix: int(self.cb_id)}),
            "kind_map_json": _compact_json({self.prefix: self.kind}),
            "orig_shapes_json": _compact_json({self.prefix: [int(self.orig_shape[0]), int(self.orig_shape[1])]}),
            "model_dir_name": self.model_dir_name,
            "model_fingerprint": self.model_fingerprint,
            "encoder_tag": self.encoder_tag,
            "utq_role": role,
            "hessian_mode": hessian_mode,
            "hessian_fingerprint": self.hessian_fingerprint,
            "aux_used_hessian": "true" if self.used_hessian else "false",
            "aux_block_ldl": str(int(self.block_ldl)),
            "aux_damp": format_float_meta(self.damp),
            "aux_warm_steps": str(int(self.warm_steps)),
            "aux_seed": format_seed_hex(self.seed),
            "aux_row_chunk": str(int(self.row_chunk)),
            "targets_json": _compact_json([target_stat]),
            **({"required_features_json": '["rate_high"]'} if self.rate_x2 >= 13 else {}),
        }
        if self.weight_content_fp is not None:
            meta["weight_content_fp"] = self.weight_content_fp
        return meta


@dataclass
class LayerShardAccumulator:
    """Accumulates quantized projection write specs, `s_u` aliases, maps, and stats for one layer shard."""

    su_first_tensor: dict[str, str] = field(default_factory=dict)
    su_aliases: dict[str, str] = field(default_factory=dict)
    cb_map: dict[str, int] = field(default_factory=dict)
    rate_map_proj: dict[str, int] = field(default_factory=dict)
    orig_shapes: dict[str, list[int]] = field(default_factory=dict)
    write_specs: list[Any] = field(default_factory=list)
    target_stats: list[dict[str, Any]] = field(default_factory=list)
    seen_prefixes: set[str] = field(default_factory=set)

    def add_target(
        self,
        prefix: str,
        qres: Any,
        *,
        rate_x2: int,
        cb_id: int,
        su_group: str | None,
        used_hessian: bool,
        hessian_mode: str,
        tensor_spec_cls: type[Any],
    ) -> None:
        self.seen_prefixes.add(prefix)
        self.cb_map[prefix] = cb_id
        self.rate_map_proj[prefix] = rate_x2
        self.write_specs.append(
            tensor_spec_cls(
                name=f"{prefix}.trellis",
                dtype="U32",
                shape=list(qres.trellis_i32.shape),
                source=qres.trellis_i32,
            )
        )
        self.write_specs.append(
            tensor_spec_cls(
                name=f"{prefix}.scales",
                dtype="F32",
                shape=list(qres.s_row_eff_f32.shape),
                source=qres.s_row_eff_f32,
            )
        )
        if su_group and su_group in self.su_first_tensor:
            self.su_aliases[prefix] = self.su_first_tensor[su_group]
        else:
            su_name = f"{prefix}.signs"
            self.write_specs.append(
                tensor_spec_cls(
                    name=su_name,
                    dtype="U32",
                    shape=list(qres.su_i32.shape),
                    source=qres.su_i32,
                )
            )
            if su_group:
                self.su_first_tensor[su_group] = su_name

        if qres.orig_shape != qres.padded_shape:
            self.orig_shapes[prefix] = qres.orig_shape
        self.target_stats.append({
            "prefix": prefix,
            "orig_shape": qres.orig_shape,
            "padded_shape": qres.padded_shape,
            "bpw_x2": rate_x2,
            "codebook_id": cb_id,
            "snr_db": round(qres.snr_db, 3),
            "h_err_pct": round(qres.h_err_pct, 5),
            "tb_closed": qres.tb_closed,
            "tb_fallback": qres.tb_fallback,
            "used_hessian": used_hessian,
            "hessian_mode": hessian_mode,
        })

    def summary_metrics(self) -> tuple[float, float, float]:
        tot_cl = sum(t["tb_closed"] for t in self.target_stats)
        tot_fb = sum(t["tb_fallback"] for t in self.target_stats)
        n = max(1, len(self.target_stats))
        return (
            100.0 * tot_fb / max(1, tot_cl + tot_fb),
            sum(t["snr_db"] for t in self.target_stats) / n,
            sum(t["h_err_pct"] for t in self.target_stats) / n,
        )


def verify_pool_shard_integrity(pool_shard: pathlib.Path, *, inspect_fn: Callable[..., dict[str, Any]]) -> bool:
    return _verified_pool_digest(pool_shard, inspect_fn) is not None


def _verified_pool_digest(pool_shard: pathlib.Path, inspect_fn: Callable[..., dict[str, Any]]) -> str | None:
    sha_p = pool_shard.with_suffix(pool_shard.suffix + ".sha256")
    if not pool_shard.is_file() or not sha_p.is_file():
        return None
    try:
        expected_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
        insp = inspect_fn(pool_shard, compute_sha256=True)
        return expected_sha if expected_sha and insp["sha256"] == expected_sha else None
    except Exception:
        return None


def save_to_pool(
    shard_path: pathlib.Path, pool_shard: pathlib.Path, *, inspect_fn: Callable[..., dict[str, Any]]
) -> str:
    insp = inspect_fn(shard_path, compute_sha256=True)
    link_or_copy_atomic(shard_path, pool_shard)
    write_text_atomic(
        pool_shard.with_suffix(pool_shard.suffix + ".sha256"),
        f"{insp['sha256']}  {pool_shard.name}\n",
    )
    return insp["sha256"]


def try_resume_or_pool_shard(
    shard_path: pathlib.Path,
    *,
    prov: ShardProvenance,
    layer_idx: int,
    resume: bool,
    pool_dir: pathlib.Path | None,
    verify_fn: Callable[..., dict[str, Any]],
    inspect_fn: Callable[..., dict[str, Any]],
    pool_key_fn: Callable[..., str],
    pool_tags: tuple[str, ...] = (),
    accept_fn: Callable[[pathlib.Path, str | None], bool] | None = None,
) -> str | None:
    """Check resume or pool reuse. Optional candidate validation receives the verified pool digest when available."""
    if not resume:
        return None
    if shard_path.is_file() and prov.matches_shard(shard_path, verify_fn=verify_fn):
        if accept_fn is None or accept_fn(shard_path, None):
            return "resume"
    if pool_dir is not None:
        for tag in (prov.encoder_tag, *pool_tags):
            expected = prov if tag == prov.encoder_tag else replace(prov, encoder_tag=tag)
            path = expected.pool_shard_path(pool_dir, layer_idx, pool_key_fn=pool_key_fn)
            digest = _verified_pool_digest(path, inspect_fn)
            if digest is None or not expected.matches_shard(path, verify_fn=verify_fn):
                continue
            if accept_fn is None or accept_fn(path, digest):
                link_or_copy_atomic(path, shard_path)
                return "pool"
    return None


__all__ = [
    "AuxShardProvenance", "LayerShardAccumulator", "ShardProvenance", "format_float_meta", "format_seed_hex",
    "link_or_copy_atomic", "save_to_pool", "try_resume_or_pool_shard",
    "verify_pool_shard_integrity", "write_text_atomic",
]
