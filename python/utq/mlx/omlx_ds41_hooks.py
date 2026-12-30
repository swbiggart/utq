# SPDX-License-Identifier: Apache-2.0
"""Reversible, UTQ-instance-scoped oMLX runtime hooks for DeepSeek-V4.1."""
from __future__ import annotations

from contextlib import ExitStack
from typing import Any
import weakref

from .deepseek_v41 import _get_utq_mlx_grouped_linear_cls
from .linear import _get_utq_mlx_linear_cls
from .moe import _get_utq_mlx_switch_glu_cls
from .per_expert import _get_utq_mlx_per_expert_switch_glu_cls

_HOOK_TAG = "_utq_ds41_hook"


class _UTQHeadWeightSentinel:
    """Non-parameter sentinel placed on `language_model.head.weight` for FP32 UTQ logits."""

    def __init__(self, proj: Any) -> None:
        self.proj = proj
        self.shape = (proj.out_features, proj.in_features)


def _install_ds41_hooks(
    mx: Any,
    mods: dict[str, Any],
    *,
    fused: bool,
    hooks: ExitStack | None,
) -> Any:
    """Install reversible, UTQ-instance-scoped hooks into `omlx.patches.deepseek_v41`.

    Returns a zero-arg rollback callable that undoes only the patches installed by this call.
    """
    head_mod, lang_mod, dspark_mod, mtp_mod = mods["head"], mods["language"], mods["dspark"], mods["mtp"]
    fused_mod, dm, dn = mods.get("decode_fused"), mods.get("decode_moe"), mods.get("decode_nax")
    utq_lin_cls = _get_utq_mlx_linear_cls()
    utq_grp_cls = _get_utq_mlx_grouped_linear_cls()
    utq_sw_cls = _get_utq_mlx_switch_glu_cls()
    utq_pe_cls = _get_utq_mlx_per_expert_switch_glu_cls()
    utq_exp_types = (utq_sw_cls, utq_pe_cls)
    local_stack = ExitStack()

    def _patch(obj: Any, attr: str, fn: Any) -> None:
        orig = getattr(obj, attr)
        if getattr(orig, _HOOK_TAG, False):
            return
        setattr(fn, _HOOK_TAG, True)
        setattr(obj, attr, fn)
        local_stack.callback(setattr, obj, attr, orig)

    def _is_utq_shared(sh: Any) -> bool:
        return all(isinstance(getattr(sh, n, None), utq_lin_cls) for n in ("w1", "w3", "w2"))

    def _run_shared(sh: Any, x: Any, limit: float) -> Any:
        if _is_utq_shared(sh):
            g, u = sh.w1(x).astype(mx.float32), sh.w3(x).astype(mx.float32)
            if limit > 0:
                g = mx.minimum(g, limit)
                u = mx.clip(u, -limit, limit)
            return sh.w2((mx.sigmoid(g) * g * u).astype(x.dtype))
        return sh(x)

    def _run_routed_f32(experts: Any, x3: Any, idx3: Any, w3: Any, *, exact_rows: bool = False) -> Any:
        slots = experts(x3, idx3, exact_rows=exact_rows)
        return (slots.astype(mx.float32) * w3.astype(mx.float32)[..., None]).sum(axis=-2)

    def _is_utq_attn(att: Any) -> bool:
        return (
            isinstance(att.wo_a, utq_grp_cls)
            or any(isinstance(getattr(att, n, None), utq_lin_cls) for n in ("wq_a", "wkv", "wq_b", "wo_b"))
        )

    def _is_utq_block(blk: Any) -> bool:
        return isinstance(blk.ffn.experts, utq_exp_types) or _is_utq_attn(blk.attn)

    try:
        # 1. Mandatory UTQ compatibility hooks (active for both fused=True and fused=False).
        orig_proj_logits = head_mod.project_logits

        def utq_project_logits(x: Any, weight: Any) -> Any:
            if isinstance(weight, _UTQHeadWeightSentinel):
                x32 = x if getattr(x, "dtype", None) == mx.float32 else x.astype(mx.float32)
                return weight.proj(x32)
            return orig_proj_logits(x, weight)

        for target_mod in (head_mod, lang_mod, dspark_mod, mtp_mod):
            if getattr(target_mod, "project_logits", None) is orig_proj_logits:
                _patch(target_mod, "project_logits", utq_project_logits)

        orig_moe_call = lang_mod.MoE.__call__

        def utq_moe_call(
            self: Any, x: Any, image_mask: Any, sequence_start: bool = False, *, routing: Any = None,
        ) -> Any:
            if isinstance(self.experts, utq_exp_types) or _is_utq_shared(self.shared_experts):
                idx, weights = self.gate(x, image_mask, sequence_start) if routing is None else routing
                lim = float(self.gate._config.swiglu_limit)
                if isinstance(self.experts, utq_exp_types):
                    pb_ref = getattr(self, "_utq_parent_block_ref", None)
                    pblk = pb_ref() if pb_ref is not None else None
                    n_rows = int(x.size // x.shape[-1]) if x.ndim >= 1 and x.shape[-1] else 0
                    exact_r = bool(pblk is not None and getattr(pblk, "_omlx_verify_exact", False) and n_rows <= 16)
                    routed = _run_routed_f32(self.experts, x, idx, weights, exact_rows=exact_r)
                else:
                    rq = self.experts.quantizes_input
                    rin = mods["quantization"].quantize_activation(x) if rq else x
                    raw = self.experts(rin[..., None, None, :], idx, weights, input_quantized=rq)
                    routed = raw.squeeze(-2).astype(mx.float32).sum(-2)
                shared = _run_shared(self.shared_experts, x, lim)
                return (routed + shared.astype(mx.float32)).astype(x.dtype)
            return orig_moe_call(self, x, image_mask, sequence_start, routing=routing)

        _patch(lang_mod.MoE, "__call__", utq_moe_call)

        if not fused:
            # Unfused path must NOT touch optional decode_fused._woa_mxfp8, but language.py still
            # calls decode_fused.supported on decode — fail closed to stock MLX if it is missing.
            if fused_mod is None or not callable(getattr(fused_mod, "supported", None)):
                from .omlx_contracts import ContractError

                raise ContractError("missing decode_fused.supported for unfused DS4.1 guard", core=True)
            orig_supported = fused_mod.supported

            def utq_disable_fused(blk: Any, c: Any) -> bool:
                if _is_utq_block(blk) and not getattr(blk, "_utq_ds41_fused", False):
                    return False
                return orig_supported(blk, c)

            _patch(fused_mod, "supported", utq_disable_fused)
        else:
            orig_woa_mxfp8 = fused_mod._woa_mxfp8

            def utq_woa_mxfp8(att: Any) -> Any:
                if isinstance(att.wo_a, utq_grp_cls):
                    return None
                return orig_woa_mxfp8(att)

            _patch(fused_mod, "_woa_mxfp8", utq_woa_mxfp8)

            orig_supported = fused_mod.supported

            def _utq_or_fused_proj(p: Any) -> bool:
                return isinstance(p, utq_lin_cls) or fused_mod._fused_projection(p)

            def _shared_ok(sh: Any, c: Any) -> bool:
                if _is_utq_shared(sh):
                    return True
                fmts = tuple(dm.weight_format(getattr(sh, n, None)) for n in ("w1", "w3", "w2"))
                return (
                    all(f is not None and f != dm.MXFP4 and f[0] != "oqh" for f in fmts)
                    and c.moe_inter_dim % (2 * fmts[2][2]) == 0
                )

            def utq_supported(blk: Any, c: Any) -> bool:
                if not _is_utq_block(blk):
                    return orig_supported(blk, c)
                if not getattr(blk, "_utq_ds41_fused", False):
                    return False
                ok = getattr(blk, "_fused_decode_ok", None)
                if ok is None:
                    att = blk.attn
                    woa_ok = isinstance(att.wo_a, utq_grp_cls) or (orig_woa_mxfp8(att) is not None)
                    exp_ok = isinstance(blk.ffn.experts, utq_exp_types)
                    ok = bool(
                        c.hc_mult == 4 and c.dim % 1024 == 0 and c.head_dim % 256 == 0 and c.n_heads % 8 == 0
                        and c.dim % 256 == 0 and getattr(c, "score_func", "sqrtsoftplus") == "sqrtsoftplus"
                        and all(_utq_or_fused_proj(getattr(att, n)) for n in ("wq_a", "wkv", "wq_b", "wo_b"))
                        and woa_ok and exp_ok and _shared_ok(blk.ffn.shared_experts, c)
                    )
                    object.__setattr__(blk, "_fused_decode_ok", ok)
                return ok

            _patch(fused_mod, "supported", utq_supported)

            # 2. Fused decode / batched decode / MTP verify / DSpark draft hooks.
            orig_decode_block = fused_mod.decode_block
            orig_decode_attn = fused_mod.decode_attention
            orig_qa_kv_nb = fused_mod._qa_kv_nb
            orig_q_nb = fused_mod._q_nb
            orig_out_nb = fused_mod._out_nb
            orig_ffn_nb = fused_mod._ffn_nb
            orig_draft_nb = fused_mod.draft_block_nb

            def utq_qa_kv_nb(att: Any, x: Any, xq: Any, mma: Any, exact: bool) -> tuple[Any, Any]:
                if isinstance(att.wq_a, utq_lin_cls) or isinstance(att.wkv, utq_lin_cls):
                    qa = (
                        att.wq_a(x) if isinstance(att.wq_a, utq_lin_cls)
                        else fused_mod.gemv_fp8_nb(xq, att.wq_a, mma=mma)[0]
                    )
                    kv = (
                        att.wkv(x) if isinstance(att.wkv, utq_lin_cls)
                        else fused_mod.gemv_fp8_nb(xq, att.wkv, mma=mma)[0]
                    )
                    return qa, kv
                return orig_qa_kv_nb(att, x, xq, mma, exact)

            def utq_q_nb(att: Any, qr: Any, qrq: Any, cos: Any, sin: Any, c: Any, mma: Any, exact: bool) -> Any:
                if isinstance(att.wq_b, utq_lin_cls):
                    r_n = int(qr.shape[0])
                    q = att.wq_b(qr).reshape(1, r_n, c.n_heads, c.head_dim)
                    return fused_mod.rope_activation(q, cos.reshape(r_n, -1), sin.reshape(r_n, -1)).reshape(r_n, -1)
                return orig_q_nb(att, qr, qrq, cos, sin, c, mma, exact)

            def utq_out_nb(att: Any, oq: Any, c: Any, tiles: bool, mma: Any, exact: bool) -> Any:
                if isinstance(att.wo_a, utq_grp_cls) or isinstance(att.wo_b, utq_lin_cls):
                    if isinstance(att.wo_a, utq_grp_cls):
                        y = att.wo_a(oq.astype(mx.bfloat16))
                    elif isinstance(att.wo_b, utq_lin_cls):
                        wq, ws = orig_woa_mxfp8(att)
                        if tiles and dn.nax_enabled():
                            y = dn.woa_nax(oq, wq, ws, c, quantize=False)
                        else:
                            rows = c.o_groups * c.o_lora_rank
                            k_grp = c.n_heads * c.head_dim // c.o_groups
                            y = fused_mod.DL.kernel("woa_bf16_nb")(
                                inputs=[oq, wq, ws],
                                template=[("R", c.o_lora_rank), ("K", k_grp), ("G", c.o_groups), ("NB", oq.shape[0])],
                                grid=(rows // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(oq.shape[0], rows)], output_dtypes=[mx.bfloat16],
                            )[0]
                    else:
                        y = fused_mod.woa_nb(att, oq, c, tiles)
                    if isinstance(att.wo_b, utq_lin_cls):
                        return att.wo_b(y)
                    yq = mods["quantization"].quantize_activation(y) if isinstance(att.wo_a, utq_grp_cls) else y
                    return fused_mod.gemv_fp8_nb(yq, att.wo_b, mma=mma)[0]
                return orig_out_nb(att, oq, c, tiles, mma, exact)

            def utq_decode_attn(
                att: Any, x: Any, xq: Any, cache: Any, shared: Any, start: int, c: Any, tiles: bool = False,
            ) -> Any:
                if not _is_utq_attn(att):
                    return orig_decode_attn(att, x, xq, cache, shared, start, c, tiles)
                ratio = c.compress_ratios[att._layer]
                qa, kv_in = utq_qa_kv_nb(att, x[None], xq[None], tiles, tiles)
                cos, sin = fused_mod._cos_sin(c, bool(ratio), start)
                qr, qrq, packed = fused_mod.attn_mid(att, qa.reshape(-1), kv_in.reshape(-1), cos, sin, c)
                q = utq_q_nb(att, qr[None], qrq[None], cos[None], sin[None], c, tiles, tiles).reshape(-1)
                oq = fused_mod.attention_core(att, x, qr, q, packed, cache, shared, start, cos, sin, c)
                return utq_out_nb(att, oq[None], c, tiles, tiles, tiles).reshape(-1)

            def utq_ffn_nb(blk: Any, x: Any, c: Any, tiles: bool) -> Any:
                if not isinstance(blk.ffn.experts, utq_exp_types):
                    return orig_ffn_nb(blk, x, c, tiles)
                ffn = blk.ffn
                sh = ffn.shared_experts
                nb, dim, inter = int(x.shape[0]), c.dim, c.moe_inter_dim
                ne, topk = c.n_routed_experts, c.n_activated_experts
                sh_nax = (
                    not _is_utq_shared(sh) and nb <= dn.MAX_ROWS and dn.nax_enabled()
                    and dn.format_supported(dm.weight_format(sh.w1), inter, dim)
                    and dn.format_supported(dm.weight_format(sh.w3), inter, dim)
                    and dn.format_supported(dm.weight_format(sh.w2), dim, inter)
                )
                exact_r = bool(getattr(blk, "_omlx_verify_exact", False))
                if sh_nax:
                    scores, xq = dm._gate(ffn, x, c, xq_dtype=mx.bfloat16)
                    idx, w = dm._route_kernel()(
                        inputs=[scores, ffn.gate.routing_bias(), dm._const((c.route_scale,))],
                        template=[("NE", ne), ("TOPK", topk)],
                        grid=(32, nb, 1), threadgroup=(32, 1, 1),
                        output_shapes=[(nb, topk), (nb, topk)], output_dtypes=[mx.uint32, mx.float32],
                    )
                    routed_f32 = _run_routed_f32(
                        ffn.experts, x[None], idx[None], w[None], exact_rows=exact_r
                    ).reshape(-1)
                    hqs = dn.shared_up_nax(xq.reshape(nb, dim), sh, dm._const((c.swiglu_limit,)), c)
                    return dn.shared_down_nax(hqs, routed_f32, sh, c)
                idx, w = dm.route(ffn, x, c)
                routed_f32 = _run_routed_f32(ffn.experts, x[None], idx[None], w[None], exact_rows=exact_r)[0]
                shared = _run_shared(sh, x[None], float(c.swiglu_limit))[0]
                return (routed_f32 + shared.astype(mx.float32)).astype(x.dtype)

            def utq_decode_block(
                blk: Any, h: Any, pre: Any, cache: Any, shared: Any, start: int, c: Any,
            ) -> tuple[Any, Any]:
                if not (_is_utq_block(blk) and getattr(blk, "_utq_ds41_fused", False)):
                    return orig_decode_block(blk, h, pre, cache, shared, start, c)
                hc, dim = c.hc_mult, c.dim
                hf = h.reshape(-1)
                coef_a, x, xq, _ = fused_mod.mix(blk, "attn", c, hf, pre.reshape(-1))
                ap, ao, ac = coef_a[:hc], coef_a[hc : 2 * hc], coef_a[2 * hc :]
                tiles = getattr(blk, "_omlx_verify_exact", False)
                a = blk.sum_ranks(utq_decode_attn(blk.attn, x, xq, cache, shared, start, c, tiles))
                coef_f, x2, _, h2 = fused_mod.mix(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
                fp, fo, fc = coef_f[:hc], coef_f[hc : 2 * hc], coef_f[2 * hc :]
                f = blk.sum_ranks(utq_ffn_nb(blk, x2.reshape(1, -1), c, tiles).reshape(-1))
                h3 = fused_mod.hc_post(f, h2, fo, fc, c)
                return h3.reshape(1, 1, hc, dim), fp.reshape(1, 1, hc)

            def utq_draft_block_nb(blk: Any, h: Any, pre: Any, items: Any, c: Any) -> tuple[Any, Any]:
                if not (_is_utq_block(blk) and getattr(blk, "_utq_ds41_fused", False)):
                    return orig_draft_nb(blk, h, pre, items, c)
                b_n, r_n = h.shape[0], h.shape[1]
                t_n, hc, dim, w = b_n * r_n, c.hc_mult, c.dim, c.window_size
                att = blk.attn
                hf = h.reshape(t_n, hc * dim)
                coef_a, x, xq, _ = fused_mod.mix_nb(blk, "attn", c, hf, pre.reshape(t_n, hc))
                ap, ao, ac = coef_a[:, :hc], coef_a[:, hc : 2 * hc], coef_a[:, 2 * hc :]
                mma = dm.use_mma(t_n)
                qa, kv_in = utq_qa_kv_nb(att, x, xq, mma, False)
                cos, sin = fused_mod._cos_sin_nb(c, False, [item.offset + j for item in items for j in range(r_n)])
                qr, qrq, packed = fused_mod.attn_mid_nb(att, qa, kv_in, cos, sin, c)
                q = utq_q_nb(att, qr, qrq, cos, sin, c, mma, False)
                block = packed.reshape(b_n, r_n, -1)
                pack_act = mods["quantization"].pack_activation
                win = mx.concatenate([p for b, it in enumerate(items) for p in (pack_act(it.keys[0, 0]), block[b])])
                span = w + r_n
                oq = fused_mod.window_attention_bq(
                    att, q, win, None, {}, cos, sin, c,
                    win_offs=[b * span for b in range(b_n) for _ in range(r_n)], window=span,
                )
                a = utq_out_nb(att, oq, c, mma, mma, False)
                coef_f, x2, _, h2 = fused_mod.mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
                fp, fo, fc = coef_f[:, :hc], coef_f[:, hc : 2 * hc], coef_f[:, 2 * hc :]
                f = utq_ffn_nb(blk, x2, c, mma)
                h3 = fused_mod.hc_post_nb(f, h2, fo, fc, c)
                return h3.reshape(b_n, r_n, hc, dim), fp.reshape(b_n, r_n, hc)

            for attr, fn in (
                ("decode_block", utq_decode_block),
                ("decode_attention", utq_decode_attn),
                ("_qa_kv_nb", utq_qa_kv_nb),
                ("_q_nb", utq_q_nb),
                ("_out_nb", utq_out_nb),
                ("_ffn_nb", utq_ffn_nb),
                ("draft_block_nb", utq_draft_block_nb),
            ):
                _patch(fused_mod, attr, fn)
    except Exception:
        local_stack.close()
        raise

    rollback = local_stack.pop_all().close
    if hooks is not None:
        hooks.callback(rollback)
    return rollback


def _attach_omlx_engram(
    model: Any,
    raw_cfg: dict[str, Any],
    base_key_to_path: dict[str, Any],
    engram_meta: dict[str, tuple[Any, int, dict[str, Any]]],
    mods: dict[str, Any],
) -> tuple[set[str], set[int]]:
    """Validate and attach memory-mapped `DiskEngramEmbedding` views + prefetchers for DS4.1 oMLX."""
    from .ds41_engram import _ENGRAM_WEIGHT_RX, validate_engram_descriptors
    from .skeleton import _get_mlx_submodule

    conv, load_mod, storage = mods["convert"], mods["loading"], mods["storage"]
    engram_keys: set[str] = set()
    attached_layers: set[int] = set()
    for key, sp in list(base_key_to_path.items()):
        mw = _ENGRAM_WEIGHT_RX.match(key)
        if mw is None:
            continue
        lid = int(mw.group(1))
        if lid in attached_layers:
            raise ValueError(f"Duplicate DS4.1 Engram attachment for layer {lid}: {key!r}")
        pfx = key.rsplit(".", 1)[0]
        s_key = f"{pfx}.scale" if f"{pfx}.scale" in base_key_to_path else None
        if s_key is None and f"{pfx}.scales" in base_key_to_path:
            s_key = f"{pfx}.scales"
        b_key = f"{pfx}.biases" if f"{pfx}.biases" in base_key_to_path else None
        w_sp, w_poff, w_info = engram_meta[key]
        s_m = engram_meta.get(s_key) if s_key else None
        b_m = engram_meta.get(b_key) if b_key else None
        mod_path = conv.mapped(pfx)
        exp_w = getattr(_get_mlx_submodule(model, mod_path), "weight", None)
        exp_dims = int(exp_w.shape[1]) if exp_w is not None else None
        spec = conv.source_quantization_spec(raw_cfg, pfx) if b_key else None
        if b_key is not None and spec is None:
            raise ValueError(f"Affine DS4.1 Engram {pfx!r} missing config quantization spec")
        v_spec = validate_engram_descriptors(
            w_sp, w_info, w_poff,
            s_m[0] if s_m else None, s_m[2] if s_m else None, s_m[1] if s_m else 0,
            bias_file=b_m[0] if b_m else None, bias_info=b_m[2] if b_m else None,
            bias_payload_off=b_m[1] if b_m else 0, expected_dims=exp_dims, require_same_bias_shard=True,
            omlx_native=True, expected_affine_bits=spec["bits"] if spec else None,
            expected_affine_group_size=spec["group_size"] if spec else None,
        )
        if exp_w is not None and int(exp_w.shape[0]) != v_spec["rows"]:
            raise ValueError(f"DS4.1 Engram {pfx!r} rows {v_spec['rows']} != skeleton {int(exp_w.shape[0])}")
        embed = storage.DiskEngramEmbedding(
            sp, key, s_key, base_key_to_path.get(s_key) if s_key else None,
            bias_key=b_key, bits=spec["bits"] if spec else None, group_size=spec["group_size"] if spec else 32,
        )
        load_mod.set_module(model, mod_path, embed)
        engram_keys.update(k for k in (key, s_key, b_key) if k is not None)
        attached_layers.add(lid)
    if attached_layers:
        model.language_model._engram_prefetch = storage.EngramPrefetch()
        model.language_model._engram_next_prefetch = storage.EngramPrefetch()
    return engram_keys, attached_layers


def _setup_ds41_dual_rate(
    model: Any,
    utq_moe_mods: list[Any],
    utq_pe_cls: type,
    *,
    fused: bool,
    want_dual: bool,
    log: Any,
) -> int:
    """Tag block fusion scope and verify eligible per-expert layers with DualRate (skip ineligible)."""
    from .dual_rate import DualRate

    for blk in list(model.language_model.layers) + list(getattr(model.language_model, "mtp", ()) or ()):
        if blk is not None:
            object.__setattr__(blk, "_utq_ds41_fused", bool(fused))
            if getattr(blk, "ffn", None) is not None:
                object.__setattr__(blk.ffn, "_utq_parent_block_ref", weakref.ref(blk))
    dual_layers = 0
    for m in utq_moe_mods:
        if type(m) is not utq_pe_cls:
            continue
        if want_dual:
            try:
                plan = DualRate(m, top_k=getattr(getattr(model, "config", None), "n_activated_experts", None))
                plan.verify_once(m)
            except (ValueError, RuntimeError) as exc:
                log.warning("UTQ DualRate skipped for DS4.1 layer (%s); using stock buckets.", exc)
                m._dual_rate = None
                m._try_dual_rate = False
            else:
                m._dual_rate = plan
                m._try_dual_rate = True
                dual_layers += 1
        else:
            m._dual_rate = None
            m._try_dual_rate = False
    return dual_layers
