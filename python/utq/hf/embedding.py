# SPDX-License-Identifier: Apache-2.0
"""PyTorch/CUDA `UTQEmbedding` module for compressed `utq.v1` embeddings."""
from __future__ import annotations

import array
import json
import pathlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor, nn

from .._core.cuda_ops import UtqCudaRuntime
from ..decode import dequantize_utq_tensor, unpack_signs_u32
from ..encode.math_ops import apply_su_h128_lastdim, make_hadamard_128
from ..pack import CB_SPECS, UTQ_MUL_CONST, build_signed_i8_lut, verify_utq_safetensors
from .linear import _torch_nn_module_base


class UTQEmbedding(_torch_nn_module_base()):  # type: ignore[misc]
    """Drop-in `nn.Embedding` replacement for `utq.v1` `kind='embedding'` tensors."""

    def __init__(
        self,
        trellis_u32: Any = None,
        s_row_eff: Any = None,
        su_u32: Any = None,
        cb_id: int = 0,
        *,
        orig_shape: list[int] | None = None,
        padding_idx: int | None = None,
        device: str | Any = "cpu",
        dtype: Any = None,
        materialize: bool = False,
        materialize_embedding: bool | None = None,
        capture_safe: bool = False,
        chunk_tiles: int = 64,
        runtime: UtqCudaRuntime | None = None,
        proj_handle: int = -1,
        padded_shape: tuple[int, int] | None = None,
        rate_x2: int = 0,
        embed_norm: nn.Module | None = None,
        embed_scale: float | Tensor | None = None,
    ) -> None:
        import torch

        super().__init__()
        out_dt = dtype if dtype is not None else torch.bfloat16
        self._runtime: UtqCudaRuntime | None = runtime
        self._proj_handle: int = int(proj_handle)
        self._cuda_device = torch.device(f"cuda:{self._runtime.device_id}") if self._runtime is not None else None
        self.embed_norm = embed_norm
        if isinstance(embed_scale, torch.Tensor):
            self.register_buffer("embed_scale", embed_scale, persistent=False)
        else:
            self.embed_scale = embed_scale
        self.padding_idx = padding_idx
        self.out_dtype = out_dt
        self.capture_safe = bool(capture_safe)
        self.chunk_tiles = max(1, int(chunk_tiles))

        if self._runtime is not None:
            if self._proj_handle < 0:
                raise ValueError("UTQEmbedding CUDA native path requires proj_handle >= 0")
            if padded_shape is None or len(padded_shape) != 2:
                raise ValueError("UTQEmbedding CUDA native path requires padded_shape=(pad_v, pad_d)")
            self.padded_v = int(padded_shape[0])
            self.padded_d = int(padded_shape[1])
            self.num_embeddings = int(orig_shape[0]) if orig_shape else self.padded_v
            self.embedding_dim = int(orig_shape[1]) if orig_shape else self.padded_d
            if not (1 <= self.num_embeddings <= self.padded_v) or not (1 <= self.embedding_dim <= self.padded_d):
                raise ValueError(
                    f"UTQEmbedding orig_shape={[self.num_embeddings, self.embedding_dim]} out of range "
                    f"for padded {[self.padded_v, self.padded_d]}"
                )
            self.rate_x2 = int(rate_x2)
            self.codebook_id = int(cb_id)
            self.materialized = False
            self.weight = None
            self.register_buffer(
                "_utq_device_anchor",
                torch.empty(0, dtype=out_dt, device=self._cuda_device),
                persistent=False,
            )
            return

        if trellis_u32 is None or s_row_eff is None or su_u32 is None:
            raise ValueError("UTQEmbedding requires (trellis_u32, scales, signs) or a CUDA runtime + proj_handle")
        if trellis_u32.ndim != 3:
            raise ValueError(f"Expected 3D embedding trellis [V/32, D/8, 4*r], got {tuple(trellis_u32.shape)}")
        dev = torch.device(device)
        n_rt, n_cb, nwords = [int(d) for d in trellis_u32.shape]
        self.num_embeddings = int(orig_shape[0]) if orig_shape else n_rt * 32
        self.embedding_dim = int(orig_shape[1]) if orig_shape else n_cb * 8
        self.padded_v = n_rt * 32
        self.padded_d = n_cb * 8
        if not (1 <= self.num_embeddings <= self.padded_v) or not (1 <= self.embedding_dim <= self.padded_d):
            raise ValueError(
                f"UTQEmbedding orig_shape={[self.num_embeddings, self.embedding_dim]} out of range "
                f"for padded {[self.padded_v, self.padded_d]}"
            )
        self.rate_x2 = nwords // 4
        self.codebook_id = int(cb_id)
        eff_mat = bool(materialize_embedding) if materialize_embedding is not None else bool(materialize)
        self.materialized = eff_mat

        if self.materialized:
            w = torch.empty((self.num_embeddings, self.embedding_dim), dtype=out_dt, device=dev)
            tile_step = max(128, self.chunk_tiles)
            with torch.no_grad():
                for rt0 in range(0, n_rt, tile_step):
                    rt1 = min(rt0 + tile_step, n_rt)
                    row_start = rt0 * 32
                    row_end = min(rt1 * 32, self.num_embeddings)
                    if row_end <= row_start:
                        continue
                    w[row_start:row_end] = dequantize_utq_tensor(
                        trellis_u32[rt0:rt1],
                        s_row_eff[row_start : rt1 * 32],
                        su_u32,
                        cb_id=cb_id,
                        orig_shape=[row_end - row_start, self.embedding_dim],
                        device=dev,
                        out_dtype=out_dt,
                    )
            self.register_buffer("weight", w)
        else:
            self.weight = None
            tw_i32 = trellis_u32.view(torch.int32) if trellis_u32.dtype == torch.uint32 else trellis_u32.to(torch.int32)
            su_i32 = su_u32.view(torch.int32) if su_u32.dtype == torch.uint32 else su_u32.to(torch.int32)
            self.register_buffer("_trellis", tw_i32.to(device=dev).contiguous())
            self.register_buffer("_s_row", s_row_eff.to(device=dev, dtype=torch.float32).contiguous())
            self.register_buffer("_su_f32", unpack_signs_u32(su_i32.to(device=dev), dev).contiguous())
            self.register_buffer("_ones_k", torch.ones((self.padded_d,), dtype=torch.float32, device=dev))
            self.register_buffer("_H128", make_hadamard_128(dev, dtype=torch.float32))
            _, _, shift = CB_SPECS[cb_id]
            self._cb_shift = int(shift)
            raw_lut, _ = build_signed_i8_lut(cb_id)
            lut_arr = array.array("b")
            lut_arr.frombytes(raw_lut)
            self.register_buffer(
                "_lut_f32",
                torch.tensor(list(lut_arr), dtype=torch.float32, device=dev) * (1.0 / 128.0),
            )
            lanes = torch.arange(32, device=dev, dtype=torch.int64)
            k_even = self.rate_x2 >> 1
            b0 = 16 + 4 * lanes * self.rate_x2 + k_even
            self.register_buffer("_lanes", lanes)
            self.register_buffer("_widx", b0 >> 5)
            self.register_buffer("_off", b0 & 31)
            self.register_buffer("_rsh_mask", (1 << (32 - (b0 & 31))) - 1)
            self._k_odd = (self.rate_x2 + 1) >> 1

    @classmethod
    def from_cuda_shard(
        cls,
        runtime: UtqCudaRuntime,
        shard_path: str | pathlib.Path,
        prefix: str,
        *,
        rate_x2: int = 0,
        cb_id: int = 0xFFFFFFFF,
        orig_shape: list[int] | None = None,
        padding_idx: int | None = None,
        dtype: Any = None,
        capture_safe: bool = False,
    ) -> "UTQEmbedding":
        if not runtime.has_embed_lookup_api:
            raise RuntimeError(
                "UTQEmbedding.from_cuda_shard requires `utq_cuda_embed_lookup_bf16` in `libutq_cuda_runtime.so`"
            )
        handle, (pad_v, pad_d, orig_v, orig_d) = runtime.load_dense_proj(
            shard_path, prefix, rate_x2=rate_x2, cb_id=cb_id
        )
        eff_orig = (
            [int(orig_shape[0]), int(orig_shape[1])]
            if (orig_shape is not None and len(orig_shape) == 2)
            else [orig_v, orig_d]
        )
        return cls(
            cb_id=cb_id if cb_id != 0xFFFFFFFF else 0,
            orig_shape=eff_orig,
            padding_idx=padding_idx,
            dtype=dtype,
            capture_safe=capture_safe,
            runtime=runtime,
            proj_handle=handle,
            padded_shape=(pad_v, pad_d),
            rate_x2=rate_x2,
        )

    @classmethod
    def from_shard(
        cls,
        shard_path: str | pathlib.Path,
        prefix: str,
        *,
        cb_id: int | None = None,
        orig_shape: list[int] | None = None,
        su_alias: str | None = None,
        padding_idx: int | None = None,
        device: str | Any = "cpu",
        dtype: Any = None,
        materialize: bool = False,
        materialize_embedding: bool | None = None,
        capture_safe: bool = False,
        chunk_tiles: int = 64,
    ) -> "UTQEmbedding":
        from safetensors import safe_open

        info = verify_utq_safetensors(shard_path, strict_utq=True, strict_align=False)
        meta = info["metadata"]
        cb_map = json.loads(meta.get("codebook_map_json", "{}"))
        su_aliases = json.loads(meta.get("signs_alias_json", "{}"))
        orig_shapes = json.loads(meta.get("orig_shapes_json", "{}"))
        eff_cb = int(cb_id) if cb_id is not None else int(cb_map.get(prefix, meta["codebook_id"]))
        eff_orig = orig_shape if orig_shape is not None else orig_shapes.get(prefix)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            tw = f.get_tensor(f"{prefix}.trellis")
            sr = f.get_tensor(f"{prefix}.scales")
            shard_alias = su_aliases.get(prefix)
            if su_alias is not None and shard_alias is not None and su_alias != shard_alias:
                raise ValueError(
                    f"{prefix}: su_alias={su_alias!r} disagrees with shard signs_alias_json={shard_alias!r}"
                )
            su_key = f"{prefix}.signs" if f"{prefix}.signs" in keys else (shard_alias or su_alias)
            if not su_key or su_key not in keys:
                raise KeyError(f"{prefix}: missing same-shard signs tensor {su_key!r} in {shard_path}")
            su = f.get_tensor(su_key)
        return cls(
            tw,
            sr,
            su,
            cb_id=eff_cb,
            orig_shape=eff_orig,
            padding_idx=padding_idx,
            device=device,
            dtype=dtype,
            materialize=materialize,
            materialize_embedding=materialize_embedding,
            capture_safe=capture_safe,
            chunk_tiles=chunk_tiles,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        import torch

        if self._runtime is not None:
            probe = torch.empty(0, dtype=self.out_dtype, device=self._cuda_device)
            probed = fn(probe)
            if probed.is_floating_point():
                self.out_dtype = probed.dtype
            if recurse:
                for mod in self.children():
                    mod._apply(fn, recurse=recurse)
            return self

        if self.materialized:
            res = super()._apply(fn, recurse=recurse)
            if self.weight is not None and self.weight.is_floating_point():
                self.out_dtype = self.weight.dtype
            return res

        probe = torch.empty(0, dtype=self.out_dtype, device=self._trellis.device)
        probed = fn(probe)
        new_device = probed.device
        if probed.is_floating_point():
            self.out_dtype = probed.dtype
        for bname, buf in list(self._buffers.items()):
            if buf is not None:
                self._buffers[bname] = buf.to(device=new_device)
        if recurse:
            for mod in self.children():
                mod._apply(fn, recurse=recurse)
        return self

    def _decode_tiles(self, tile_ids: Any) -> Any:
        import torch

        u_cnt = int(tile_ids.shape[0])
        sub_tw = self._trellis.index_select(0, tile_ids).to(torch.int64) & 0xFFFFFFFF
        n_cb = int(sub_tw.shape[1])
        zeros = torch.zeros((u_cnt, n_cb, 2), dtype=torch.int64, device=sub_tw.device)
        ring = torch.cat([sub_tw[..., -1:], sub_tw, zeros], dim=-1)
        t0 = ring[..., self._widx]
        t1 = ring[..., self._widx + 1]
        t2 = ring[..., self._widx + 2]
        off = self._off
        lo32 = torch.where(off == 0, t0, ((t0 >> off) & self._rsh_mask) | ((t1 << (32 - off)) & 0xFFFFFFFF))
        hi32 = torch.where(off == 0, t1, ((t1 >> off) & self._rsh_mask) | ((t2 << (32 - off)) & 0xFFFFFFFF))

        rx2 = self.rate_x2
        ko = self._k_odd
        states_list = []
        for pair in range(4):
            for sh in (pair * rx2, pair * rx2 + ko):
                if sh + 16 <= 32:
                    st = (lo32 >> sh) & 0xFFFF
                elif sh >= 32:
                    st = (hi32 >> (sh - 32)) & 0xFFFF
                else:
                    st = ((lo32 >> sh) | (hi32 << (32 - sh))) & 0xFFFF
                states_list.append(st)
        states = torch.stack(states_list, dim=-1).permute(0, 2, 1, 3).reshape(u_cnt * 32, self.padded_d)
        idx = ((states * UTQ_MUL_CONST) & 0xFFFFFFFF) >> self._cb_shift
        row_idx = (tile_ids.unsqueeze(1) * 32 + self._lanes.unsqueeze(0)).reshape(-1)
        sr = self._s_row.index_select(0, row_idx)
        w_rot = self._lut_f32[idx] * sr.unsqueeze(-1)
        w_orig = apply_su_h128_lastdim(w_rot, self._ones_k, self._H128) * self._su_f32
        if self.embedding_dim < self.padded_d:
            w_orig = w_orig[:, : self.embedding_dim]
        return w_orig.to(dtype=self.out_dtype)

    def forward(self, input_ids: Any) -> Any:
        return self._apply_post_transform(self._raw_forward(input_ids))

    def _apply_post_transform(self, out: Any) -> Any:
        if self.embed_norm is not None:
            out = self.embed_norm(out)
        scale = self.embed_scale
        if scale is not None:
            # Round the scale to the activation dtype before multiplying, including during graph capture.
            scale = out.new_full((), scale) if isinstance(scale, (float, int)) else scale.to(out)
            out = out * scale
        return out

    def _raw_forward(self, input_ids: Any) -> Any:
        import torch
        import torch.nn.functional as F

        if self._runtime is not None:
            orig_shape = tuple(input_ids.shape)
            flat = input_ids.reshape(-1).to(device=self._cuda_device)
            if flat.dtype not in (torch.int32, torch.int64):
                flat = flat.to(dtype=torch.int64)
            flat = flat.contiguous()
            n = int(flat.numel())
            if n == 0:
                return torch.empty((*orig_shape, self.embedding_dim), dtype=self.out_dtype, device=self._cuda_device)

            is_capturing = self.capture_safe or (
                hasattr(torch.cuda, "is_current_stream_capturing") and torch.cuda.is_current_stream_capturing()
            )
            if not is_capturing:
                if bool(((flat < 0) | (flat >= self.num_embeddings)).any().item()):
                    raise IndexError(f"UTQEmbedding token ID out of range [0, {self.num_embeddings})")

            out_bf16 = torch.empty((n, self.embedding_dim), dtype=torch.bfloat16, device=self._cuda_device)
            stream_ptr = int(torch.cuda.current_stream(self._cuda_device).cuda_stream)
            self._runtime.embed_lookup_bf16(
                stream_ptr,
                self._proj_handle,
                int(flat.data_ptr()),
                1 if flat.dtype == torch.int64 else 0,
                n,
                self.num_embeddings,
                self.embedding_dim,
                int(out_bf16.data_ptr()),
            )
            out = out_bf16 if self.out_dtype == torch.bfloat16 else out_bf16.to(dtype=self.out_dtype)
            return out.reshape(*orig_shape, self.embedding_dim)

        if self.materialized:
            return F.embedding(input_ids, self.weight, self.padding_idx)

        orig_shape = tuple(input_ids.shape)
        flat = input_ids.reshape(-1).to(device=self._trellis.device, dtype=torch.long)
        n = int(flat.numel())
        if n == 0:
            return torch.empty((*orig_shape, self.embedding_dim), dtype=self.out_dtype, device=self._trellis.device)

        is_capturing = self.capture_safe or (
            self._trellis.device.type == "cuda"
            and hasattr(torch.cuda, "is_current_stream_capturing")
            and torch.cuda.is_current_stream_capturing()
        )
        if is_capturing:
            safe_flat = flat.clamp(0, self.num_embeddings - 1)
            tile_ids = safe_flat >> 5
            local_r = safe_flat & 31
            if n <= self.chunk_tiles:
                tile_rows = self._decode_tiles(tile_ids)
                row_sel = torch.arange(n, device=self._trellis.device, dtype=torch.long) * 32 + local_r
                out = tile_rows.index_select(0, row_sel)
            else:
                out = torch.empty((n, self.embedding_dim), dtype=self.out_dtype, device=self._trellis.device)
                for i0 in range(0, n, self.chunk_tiles):
                    i1 = min(i0 + self.chunk_tiles, n)
                    m_sub = i1 - i0
                    chunk_rows = self._decode_tiles(tile_ids[i0:i1])
                    row_sel = (
                        torch.arange(m_sub, device=self._trellis.device, dtype=torch.long) * 32 + local_r[i0:i1]
                    )
                    out[i0:i1] = chunk_rows.index_select(0, row_sel)
            return out.reshape(*orig_shape, self.embedding_dim)

        if bool(((flat < 0) | (flat >= self.num_embeddings)).any().item()):
            raise IndexError(f"UTQEmbedding token ID out of range [0, {self.num_embeddings})")

        tile_ids = flat >> 5
        local_r = flat & 31
        if n == 1:
            tile_rows = self._decode_tiles(tile_ids)
            out = tile_rows.index_select(0, local_r)
        else:
            uniq_tiles, inv = torch.unique(tile_ids, sorted=False, return_inverse=True)
            u_count = int(uniq_tiles.numel())
            if u_count <= self.chunk_tiles:
                tile_rows = self._decode_tiles(uniq_tiles)
                out = tile_rows.index_select(0, inv * 32 + local_r)
            else:
                out = torch.empty((n, self.embedding_dim), dtype=self.out_dtype, device=self._trellis.device)
                for u0 in range(0, u_count, self.chunk_tiles):
                    u1 = min(u0 + self.chunk_tiles, u_count)
                    chunk_rows = self._decode_tiles(uniq_tiles[u0:u1])
                    mask = (inv >= u0) & (inv < u1)
                    pos = torch.nonzero(mask, as_tuple=False).squeeze(1)
                    if pos.numel() > 0:
                        out.index_copy_(
                            0, pos, chunk_rows.index_select(0, (inv[pos] - u0) * 32 + local_r[pos])
                        )
        return out.reshape(*orig_shape, self.embedding_dim)

    def extra_repr(self) -> str:
        if self._runtime is not None:
            mode = "cuda_native"
        elif self.materialized:
            mode = "materialized"
        elif self.capture_safe:
            mode = "tile_capture_safe"
        else:
            mode = "tile_on_demand"
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"rate={self.rate_x2 / 2:.1f}bpw, cb={self.codebook_id}, mode={mode}"
        )


UTQEmbedding.__module__ = "utq.hf"


def attach_embedding_post_transform(emb_mod: UTQEmbedding, target_mod: Any) -> None:
    """Keep lookup-only transforms off the raw matrix used by a tied output head."""
    import torch
    import torch.nn as nn

    if not isinstance(target_mod, nn.Embedding) or type(target_mod).forward is nn.Embedding.forward:
        return
    children = target_mod._modules
    buffers = set(target_mod._buffers)
    if not set(target_mod._parameters) - {"weight"}:
        if set(children) == {"embed_norm"} and callable(children["embed_norm"]) and not buffers:
            emb_mod.embed_norm = target_mod.embed_norm
            return
        if not children and buffers <= {"embed_scale"}:
            scalar = getattr(target_mod, "scalar_embed_scale", None)
            if scalar is not None:
                emb_mod.embed_scale = float(scalar)
                return
            scale = getattr(target_mod, "embed_scale", None)
            if isinstance(scale, (int, float)):
                emb_mod.embed_scale = float(scale)
                return
            persistent = "embed_scale" in buffers and "embed_scale" not in target_mod._non_persistent_buffers_set
            if isinstance(scale, torch.Tensor) and scale.numel() == 1 and (persistent or not scale.is_meta):
                # A persistent meta buffer gets its value from the checkpoint after module replacement.
                del emb_mod.embed_scale
                emb_mod.register_buffer("embed_scale", scale, persistent=persistent)
                return
    raise NotImplementedError(
        f"Quantizing custom nn.Embedding subclass {type(target_mod).__name__} is unsupported because "
        "its custom forward() transform is unrecognized. Omit --embed-bpw to keep the original embedding."
    )
