# SPDX-License-Identifier: Apache-2.0
"""utq.adapters.base — Streaming Safetensors Reader & Pluggable LayerAdapter Protocol."""
from __future__ import annotations

import contextlib
import json
import pathlib
import threading
from dataclasses import dataclass
from typing import Any, Iterator, Protocol

from .._core.paths import assert_contained_file, read_safetensors_header, require_safe_rel_path


def dequantize_mxfp4_e2m1_e8m0(packed: Any, scale_e8m0: Any) -> Any:
    """Dequantize OCP MXFP4 (`I8`/`U8` packed low/high E2M1 nibbles + `U8`/`F8_E8M0` block-32 scale) -> FP32."""
    import torch

    dev = packed.device
    # Exact OCP E2M1 4-bit lookup table (sign bit 3, 2-bit exp, 1-bit mantissa)
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=dev,
    )
    u = packed.view(torch.uint8)
    lo = (u & 0x0F).to(torch.long)
    hi = ((u >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([e2m1_lut[lo], e2m1_lut[hi]], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)

    # OCP E8M0 scale: raw u8 byte `e` -> 2^(e - 127) (code 0 -> 2^-127, code 255 -> NaN/0)
    sc_u8 = scale_e8m0.view(torch.uint8).to(torch.int32)
    sc_f32 = torch.where(
        sc_u8 == 255,
        torch.zeros_like(sc_u8, dtype=torch.float32),
        torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8 - 127),
    )
    if vals.shape[-1] != sc_f32.shape[-1] * 32:
        raise ValueError(f"MXFP4 shape mismatch: vals={tuple(vals.shape)} vs scale={tuple(sc_f32.shape)} (expected *32)")
    return (vals.reshape(*vals.shape[:-1], sc_f32.shape[-1], 32) * sc_f32.unsqueeze(-1)).reshape(vals.shape)


class SafetensorsIndex:
    """Zero-copy streaming tensor loader over single or sharded Hugging Face `.safetensors` directories."""

    def __init__(self, model_dir: str | pathlib.Path):
        self.model_dir = pathlib.Path(model_dir)
        self.weight_block_size: tuple[int, int] | None = None
        self._hdr_lock = threading.Lock()
        self._shard_headers: dict[str, dict[str, Any]] = {}
        cfg_path = assert_contained_file(self.model_dir, "config.json", "SafetensorsIndex")
        if cfg_path is not None:
            try:
                cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
                qcfg = cfg_obj.get("quantization_config") or {}
                wbs = qcfg.get("weight_block_size")
                if isinstance(wbs, (list, tuple)) and len(wbs) == 2:
                    self.weight_block_size = (int(wbs[0]), int(wbs[1]))
            except Exception:
                pass
        idx_path = assert_contained_file(self.model_dir, "model.safetensors.index.json", "SafetensorsIndex")
        if idx_path is not None:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            raw_map = data["weight_map"]
            if not isinstance(raw_map, dict):
                raise ValueError(f"Invalid weight_map in {idx_path}")
            for shard_rel in sorted({str(v) for v in raw_map.values()}):
                require_safe_rel_path(self.model_dir, shard_rel, "SafetensorsIndex")
            self.weight_map: dict[str, str] = {str(k): str(v) for k, v in raw_map.items()}
        else:
            single = assert_contained_file(self.model_dir, "model.safetensors", "SafetensorsIndex")
            if single is not None:
                shards = [single]
            else:
                shards = [
                    require_safe_rel_path(self.model_dir, sp.name, "SafetensorsIndex")
                    for sp in sorted(self.model_dir.glob("*.safetensors"))
                ]
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found under {self.model_dir}")
            self.weight_map = {}

            for sh in shards:
                hdr, _, _ = read_safetensors_header(sh)
                self._shard_headers[sh.name] = hdr
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = sh.name

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def tensor_meta(self, name: str) -> tuple[str, list[int]]:
        """Return `(dtype_str, raw_shape)` from the safetensors JSON header (O(header), zero payload read)."""
        shard_rel = self.weight_map[name]
        with self._hdr_lock:
            hdr = self._shard_headers.get(shard_rel)
        if hdr is None:
            safe_path = require_safe_rel_path(self.model_dir, shard_rel, "SafetensorsIndex")
            hdr_loaded, _, _ = read_safetensors_header(safe_path)
            with self._hdr_lock:
                self._shard_headers[shard_rel] = hdr_loaded
                hdr = hdr_loaded
        info = hdr[name]
        return str(info["dtype"]), [int(d) for d in info["shape"]]

    def dequant_shape(self, name: str) -> tuple[int, ...]:
        """Return exact dequantized FP32 shape of tensor `name` without reading weight payloads."""
        dtype_s, shape = self.tensor_meta(name)
        if dtype_s in ("I8", "U8") and shape:
            shape = list(shape)
            shape[-1] *= 2
        return tuple(shape)

    def _get_open_shard(
        self,
        shard_rel: str,
        device: str,
        open_shards: dict[str, Any] | None,
        exit_stack: contextlib.ExitStack | None,
    ) -> Any:
        from safetensors import safe_open

        if open_shards is not None and exit_stack is not None:
            f = open_shards.get(shard_rel)
            if f is None:
                safe_path = require_safe_rel_path(self.model_dir, shard_rel, "SafetensorsIndex")
                f = exit_stack.enter_context(safe_open(str(safe_path), framework="pt", device=device))
                open_shards[shard_rel] = f
            return f
        return None

    def load_tensor(
        self,
        name: str,
        device: str = "cpu",
        *,
        open_shards: dict[str, Any] | None = None,
        exit_stack: contextlib.ExitStack | None = None,
    ) -> Any:
        """Load one tensor directly from its shard without touching any other shard."""
        from safetensors import safe_open

        shard_rel = self.weight_map[name]
        f = self._get_open_shard(shard_rel, device, open_shards, exit_stack)
        if f is not None:
            return f.get_tensor(name)
        shard_path = require_safe_rel_path(self.model_dir, shard_rel, "SafetensorsIndex")
        with safe_open(str(shard_path), framework="pt", device=device) as sf:
            return sf.get_tensor(name)

    def _load_tensor_slice_dim0(
        self,
        name: str,
        e0: int,
        e1: int,
        *,
        dim1_slice: tuple[int, int] | None = None,
        device: str = "cpu",
        open_shards: dict[str, Any] | None = None,
        exit_stack: contextlib.ExitStack | None = None,
    ) -> Any:
        from safetensors import safe_open

        shard_rel = self.weight_map[name]
        f = self._get_open_shard(shard_rel, device, open_shards, exit_stack)
        if f is not None:
            sl = f.get_slice(name)
            return sl[e0:e1, dim1_slice[0] : dim1_slice[1], :] if dim1_slice is not None else sl[e0:e1]
        shard_path = require_safe_rel_path(self.model_dir, shard_rel, "SafetensorsIndex")
        with safe_open(str(shard_path), framework="pt", device=device) as sf:
            sl = sf.get_slice(name)
            return sl[e0:e1, dim1_slice[0] : dim1_slice[1], :] if dim1_slice is not None else sl[e0:e1]

    def _dequant_tensor_f32(
        self,
        name: str,
        t: Any,
        *,
        device: str = "cpu",
        expert_slice: tuple[int, int] | None = None,
        full_expert_dim: int | None = None,
        open_shards: dict[str, Any] | None = None,
        exit_stack: contextlib.ExitStack | None = None,
    ) -> Any:
        import torch

        if t.dtype in (torch.float32, torch.bfloat16, torch.float16):
            return t.to(torch.float32)

        def _load_scale(cand: str) -> Any:
            if expert_slice is not None and full_expert_dim is not None:
                _, sc_shape = self.tensor_meta(cand)
                if len(sc_shape) == t.ndim and sc_shape[0] == full_expert_dim:
                    return self._load_tensor_slice_dim0(
                        cand,
                        expert_slice[0],
                        expert_slice[1],
                        device=device,
                        open_shards=open_shards,
                        exit_stack=exit_stack,
                    )
            return self.load_tensor(cand, device=device, open_shards=open_shards, exit_stack=exit_stack)

        # MXFP4 packed nibbles (`int8` / `uint8`) paired with `.scale` or `.weight_scale` (`F8_E8M0` / `uint8`)
        if t.dtype in (torch.int8, torch.uint8):
            scale_cands = [
                f"{name}.scale",
                name.replace(".weight_packed", ".weight_scale"),
                name.replace(".weight", ".scale"),
                f"{name}_scale",
                name.replace(".weight", ".weight_scale"),
            ]
            for cand in scale_cands:
                if cand != name and self.has(cand):
                    sc = _load_scale(cand)
                    return dequantize_mxfp4_e2m1_e8m0(t, sc)
            raise KeyError(f"Packed int8/uint8 tensor {name!r} missing required MXFP4 scale tensor ({scale_cands})")

        # FP8 E4M3 block-scaled (`<name>_scale_inv`, `<prefix>.weight_scale_inv`, or `<prefix>.scale`)
        if t.dtype == torch.float8_e4m3fn:
            scale_cands = [
                f"{name}_scale_inv",
                name.replace(".weight", ".weight_scale_inv"),
                f"{name}.scale",
                name.replace(".weight", ".scale"),
            ]
            for cand in scale_cands:
                if cand != name and self.has(cand):
                    tf = t.to(torch.float32)
                    sc = _load_scale(cand).to(torch.float32)
                    if sc.ndim == tf.ndim and tf.ndim >= 2:
                        blk_n = _infer_fp8_block_size(
                            int(tf.shape[-2]),
                            int(sc.shape[-2]),
                            hint=self.weight_block_size[0] if self.weight_block_size else None,
                            axis_name=f"{name} dim -2",
                        )
                        blk_k = _infer_fp8_block_size(
                            int(tf.shape[-1]),
                            int(sc.shape[-1]),
                            hint=self.weight_block_size[1] if self.weight_block_size else None,
                            axis_name=f"{name} dim -1",
                        )
                        sc_exp = sc.repeat_interleave(blk_n, dim=-2).repeat_interleave(blk_k, dim=-1)
                        sc_exp = sc_exp[..., : tf.shape[-2], : tf.shape[-1]]
                        return tf * sc_exp
                    return tf * sc
            raise KeyError(f"FP8 tensor {name!r} missing required scale tensor ({scale_cands}); refusing unscaled load")

        raise ValueError(f"Unsupported source tensor dtype {t.dtype} for {name}")

    def load_dequant_f32(
        self,
        name: str,
        device: str = "cpu",
        *,
        open_shards: dict[str, Any] | None = None,
        exit_stack: contextlib.ExitStack | None = None,
    ) -> Any:
        """Load one tensor and dequantize BF16/FP16, FP8 block-128, or MXFP4 (E2M1 + E8M0) -> FP32.

        Fails closed (raises KeyError/ValueError) if a quantized tensor is missing its scale companion.
        """
        t = self.load_tensor(name, device=device, open_shards=open_shards, exit_stack=exit_stack)
        return self._dequant_tensor_f32(name, t, device=device, open_shards=open_shards, exit_stack=exit_stack)

    def load_dequant_f32_slice(
        self,
        name: str,
        e0: int,
        e1: int,
        *,
        dim1_slice: tuple[int, int] | None = None,
        device: str = "cpu",
    ) -> Any:
        """Load and dequantize ONLY expert slice `[e0:e1]` (and optional `dim1_slice`) of a 3D stacked tensor.

        Reads only the requested expert bytes from the mmap'd `.safetensors` file so large MoE
        checkpoints never materialize the full `[E, N, K]` FP32 stack in host RAM.
        """
        import torch

        dtype_s, raw_shape = self.tensor_meta(name)
        if len(raw_shape) != 3:
            raise ValueError(f"load_dequant_f32_slice expects 3D tensor for {name!r}, got shape {raw_shape}")
        full_E = int(raw_shape[0])
        if e0 < 0 or e1 < e0 or e1 > full_E:
            raise IndexError(f"Expert slice [{e0}:{e1}] out of range for {name!r} (E={full_E})")
        deq_shape = self.dequant_shape(name)
        n_out = (dim1_slice[1] - dim1_slice[0]) if dim1_slice is not None else int(deq_shape[1])
        k_out = int(deq_shape[2])
        if e0 == e1:
            return torch.empty((0, n_out, k_out), dtype=torch.float32, device=device)

        with contextlib.ExitStack() as stack:
            open_shards: dict[str, Any] = {}
            if dtype_s in ("F32", "BF16", "F16"):
                t = self._load_tensor_slice_dim0(
                    name, e0, e1, dim1_slice=dim1_slice, device=device, open_shards=open_shards, exit_stack=stack
                )
                return t.to(torch.float32).contiguous()

            # For block-quantized FP8 / MXFP4, slice dim-0 experts on disk, dequantize the chunk,
            # then apply optional dim1_slice (guarantees bit-identical block-scale alignment).
            t = self._load_tensor_slice_dim0(
                name, e0, e1, dim1_slice=None, device=device, open_shards=open_shards, exit_stack=stack
            )
            out = self._dequant_tensor_f32(
                name,
                t,
                device=device,
                expert_slice=(e0, e1),
                full_expert_dim=full_E,
                open_shards=open_shards,
                exit_stack=stack,
            )
            del t
            if dim1_slice is not None:
                out = out[:, dim1_slice[0] : dim1_slice[1], :].contiguous()
            else:
                out = out.contiguous()
            return out


def _infer_fp8_block_size(dim: int, sdim: int, hint: int | None = None, axis_name: str = "") -> int:
    """Resolve exact FP8 block size along one axis (never divides ceil(dim/sdim) on non-multiple dims)."""
    if sdim <= 0 or dim <= 0:
        raise ValueError(f"Invalid FP8 shapes dim={dim}, sdim={sdim} ({axis_name})")
    if sdim == 1:
        return dim
    if sdim == dim:
        return 1
    cands: list[int] = []
    if hint is not None and hint > 0:
        cands.append(int(hint))
    for b in (128, 64, 32, 16, 256):
        if b not in cands:
            cands.append(b)
    for b in cands:
        if (dim + b - 1) // b == sdim:
            return b
    if dim % sdim == 0:
        return dim // sdim
    raise ValueError(
        f"Ambiguous FP8 block scale along {axis_name}: weight dim={dim}, scale dim={sdim} "
        f"(hint={hint}); specify quantization_config.weight_block_size in config.json"
    )


class StreamingExpertWeight:
    """Lazy, chunk-streamed 3D MoE expert weight `[E, N, K]` backed by `.safetensors` shards.

    Exposes `.shape`, `.ndim == 3`, `len()`, `load_chunk(e0, e1)`, and slice indexing `[e0:e1]`
    without ever materializing the full `[E, N, K]` FP32 stack in host RAM. For `E=384` (DS4.1)
    or `E=896` (Kimi-K3.1), loading `chunk_experts=32` at a time cuts peak host RAM per GPU
    worker from `34-150 GiB` down to `~1.4-2 GiB`.
    """

    ndim: int = 3

    def __init__(
        self,
        index: SafetensorsIndex,
        shape: tuple[int, int, int],
        *,
        expert_keys: list[str] | None = None,
        stacked_key: str | None = None,
        dim1_slice: tuple[int, int] | None = None,
    ) -> None:
        if (expert_keys is None) == (stacked_key is None):
            raise ValueError("Specify exactly one of expert_keys or stacked_key")
        self._index = index
        self.shape: tuple[int, int, int] = (int(shape[0]), int(shape[1]), int(shape[2]))
        self._expert_keys = list(expert_keys) if expert_keys is not None else None
        self._stacked_key = stacked_key
        self._dim1_slice = dim1_slice

    @classmethod
    def from_expert_keys(cls, index: SafetensorsIndex, expert_keys: list[str]) -> "StreamingExpertWeight":
        if not expert_keys:
            raise ValueError("expert_keys must be non-empty")
        shp0 = index.dequant_shape(expert_keys[0])
        if len(shp0) != 2:
            raise ValueError(f"Expected 2D per-expert weight for {expert_keys[0]!r}, got shape {shp0}")
        return cls(index, (len(expert_keys), int(shp0[0]), int(shp0[1])), expert_keys=expert_keys)

    @classmethod
    def from_stacked_tensor(
        cls,
        index: SafetensorsIndex,
        key: str,
        *,
        dim1_slice: tuple[int, int] | None = None,
    ) -> "StreamingExpertWeight":
        shp = index.dequant_shape(key)
        if len(shp) != 3:
            raise ValueError(f"Expected 3D stacked MoE weight for {key!r}, got shape {shp}")
        e_dim, n_full, k_dim = int(shp[0]), int(shp[1]), int(shp[2])
        if dim1_slice is not None:
            r0, r1 = int(dim1_slice[0]), int(dim1_slice[1])
            if r0 < 0 or r1 < r0 or r1 > n_full:
                raise IndexError(f"dim1_slice ({r0}, {r1}) out of range for {key!r} (N={n_full})")
            n_dim = r1 - r0
        else:
            n_dim = n_full
        return cls(index, (e_dim, n_dim, k_dim), stacked_key=key, dim1_slice=dim1_slice)

    def __len__(self) -> int:
        return self.shape[0]

    def load_chunk(self, e0: int, e1: int, device: str = "cpu") -> Any:
        """Load and dequantize ONLY experts `[e0:e1]` -> contiguous FP32 `[e1 - e0, N, K]`."""
        import torch

        E, N, K = self.shape
        if e0 < 0 or e1 < e0 or e1 > E:
            raise IndexError(f"Expert chunk [{e0}:{e1}] out of range for shape {self.shape}")
        if self._stacked_key is not None:
            return self._index.load_dequant_f32_slice(
                self._stacked_key, e0, e1, dim1_slice=self._dim1_slice, device=device
            )
        assert self._expert_keys is not None
        ec = e1 - e0
        out = torch.empty((ec, N, K), dtype=torch.float32, device=device)
        if ec == 0:
            return out
        with contextlib.ExitStack() as stack:
            open_shards: dict[str, Any] = {}
            for i, key in enumerate(self._expert_keys[e0:e1]):
                w_e = self._index.load_dequant_f32(key, device=device, open_shards=open_shards, exit_stack=stack)
                if tuple(w_e.shape) != (N, K):
                    raise ValueError(f"Expert tensor {key!r} shape {tuple(w_e.shape)} != expected {(N, K)}")
                out[i].copy_(w_e)
                del w_e
        return out

    def materialize(self, device: str = "cpu") -> Any:
        """Explicitly load all `E` experts into a contiguous `[E, N, K]` FP32 tensor."""
        return self.load_chunk(0, self.shape[0], device=device)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            if step != 1:
                raise ValueError(f"StreamingExpertWeight only supports contiguous slices (step=1), got step={step}")
            return self.load_chunk(start, stop)
        if isinstance(item, int):
            idx = item + self.shape[0] if item < 0 else item
            if idx < 0 or idx >= self.shape[0]:
                raise IndexError(f"Expert index {item} out of range for E={self.shape[0]}")
            return self.load_chunk(idx, idx + 1)[0]
        raise TypeError(f"Unsupported index type {type(item).__name__} for StreamingExpertWeight")


@dataclass
class QuantTarget:
    """One linear or stacked MoE expert projection to quantize into `utq.v1`."""
    prefix: str                  # e.g. "model.language_model.layers.24.mlp.experts.gate_proj"
    weight: Any                  # [N, K] (dense) or [E, N, K] Tensor / StreamingExpertWeight (MoE)
    hessian_key: str             # key into layer's Hessian dict
    shared_hessian: bool = True  # True for dense or pooled H; False for per-expert [E, K, K]
    sign_group: str = ""         # targets with identical sign_group share one signs vector (e.g. gate+up)
    rate_x2: int | None = None   # optional per-target override
    cb_id: int | None = None     # optional per-target override


class LayerAdapter(Protocol):
    """Minimal adapter contract for plugging any model architecture into `utq quantize`."""

    name: str

    def layer_indices(self) -> list[int]:
        """Return ordered layer indices to quantize."""
        ...

    def iter_quant_targets(self, layer_idx: int) -> Iterator[QuantTarget]:
        """Yield `QuantTarget` entries for layer `layer_idx` (streamed one layer at a time)."""
        ...
