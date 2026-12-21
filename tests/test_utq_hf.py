# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `utq.hf` (`UTQLinear`, `UTQEmbedding`, and `utq.hf.load()`).

Uses the independent pure-Python/NumPy normative reference decoder (`utq_decode_ref.py`)
as ground truth (no tautological self-checks). Auto-skips cleanly in stdlib-only
environments (no torch/transformers), and skips live CUDA GPU checks when CUDA is absent.
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import struct
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = str(UTQ_ROOT / "python")
UTQ_REF = str(UTQ_ROOT / "reference")
for _p in (UTQ_PY, UTQ_REF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    HAS_HF = True
except ImportError:
    torch = None
    transformers = None
    save_file = None
    HAS_HF = False


def _make_utq_dense_triplet(
    g: "torch.Generator",
    orig_n: int,
    orig_k: int,
    rate_x2: int,
    su_override: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", list[int]]:
    pad_n = ((orig_n + 31) // 32) * 32
    pad_k = ((orig_k + 127) // 128) * 128
    nw = 4 * rate_x2
    tw = torch.randint(-2**31, 2**31 - 1, (pad_n // 32, pad_k // 8, nw), generator=g, dtype=torch.int32)
    sr = 0.05 + 0.1 * torch.rand((pad_n,), generator=g, dtype=torch.float32)
    if orig_n < pad_n:
        sr[orig_n:] = 0.0
    su = (
        su_override
        if su_override is not None
        else torch.randint(-2**31, 2**31 - 1, (pad_k // 32,), generator=g, dtype=torch.int32)
    )
    return tw, sr, su, [pad_n, pad_k]


def _tensor_le_u32_bytes(t: "torch.Tensor") -> bytes:
    vals = [int(v) & 0xFFFFFFFF for v in t.detach().cpu().contiguous().reshape(-1).tolist()]
    return struct.pack(f"<{len(vals)}I", *vals)


def _tensor_le_f32_bytes(t: "torch.Tensor") -> bytes:
    vals = [float(v) for v in t.detach().cpu().contiguous().reshape(-1).tolist()]
    return struct.pack(f"<{len(vals)}f", *vals)


class _FakeDevice:
    def __init__(self, dev_type: str) -> None:
        self.type = dev_type


class _FakeTensor:
    def __init__(self, values: list[float], device: _FakeDevice, dtype: str = "float32") -> None:
        self.values = list(values)
        self.shape = (len(self.values),)
        self.device = device
        self.dtype = dtype

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(self.values, self.device, self.dtype)

    def to(self, *, device: _FakeDevice) -> "_FakeTensor":
        return _FakeTensor(self.values, device, self.dtype)


def _make_fake_torch_module() -> types.ModuleType:
    mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = object  # type: ignore[attr-defined]
    mod.nn = nn_mod  # type: ignore[attr-defined]

    def _zeros(shape: tuple[int, ...], dtype: str = "float32", device: _FakeDevice | None = None) -> _FakeTensor:
        return _FakeTensor([0.0] * shape[0], device or _FakeDevice("cpu"), dtype)

    def _ones(shape: tuple[int, ...], dtype: str = "float32", device: _FakeDevice | None = None) -> _FakeTensor:
        return _FakeTensor([1.0] * shape[0], device or _FakeDevice("cpu"), dtype)

    def _equal(a: _FakeTensor, b: _FakeTensor) -> bool:
        return a.shape == b.shape and a.values == b.values

    mod.zeros = _zeros  # type: ignore[attr-defined]
    mod.ones = _ones  # type: ignore[attr-defined]
    mod.equal = _equal  # type: ignore[attr-defined]
    return mod


@contextlib.contextmanager
def _import_utq_hf_cpu_stub() -> Any:
    fake_torch = _make_fake_torch_module()
    if HAS_HF:
        import utq.hf as hf_mod

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            yield hf_mod
        return

    prev_hf = sys.modules.pop("utq.hf", None)
    try:
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_torch.nn}):
            import utq.hf as hf_mod

            yield hf_mod
    finally:
        sys.modules.pop("utq.hf", None)
        if prev_hf is not None:
            sys.modules["utq.hf"] = prev_hf


class TestUtqHfStdlibGuards(unittest.TestCase):
    """Always-run CPU stdlib unit tests for `utq.hf` fail-closed guards (no torch required)."""

    def test_duplicate_moe_layer_index_rejected(self) -> None:
        def _triplet(parent: str, shard: str) -> dict[str, dict[str, object]]:
            return {
                f"{parent}.gate_proj": {"kind": "moe", "shard": shard},
                f"{parent}.up_proj": {"kind": "moe", "shard": shard},
                f"{parent}.down_proj": {"kind": "moe", "shard": shard},
            }

        with _import_utq_hf_cpu_stub() as hf_mod:
            # Distinct layer indices (0 and 1) succeed
            ok_cfg = {
                **_triplet("model.layers.0.mlp.experts", "model-utq-L000.safetensors"),
                **_triplet("model.layers.1.mlp.experts", "model-utq-L001.safetensors"),
            }
            moe_groups, non_moe = hf_mod._group_moe_triplets(ok_cfg)
            self.assertEqual(non_moe, [])
            self.assertEqual(
                hf_mod._parse_unique_moe_layer_indices(moe_groups),
                {
                    "model.layers.0.mlp.experts": 0,
                    "model.layers.1.mlp.experts": 1,
                },
            )

            # Two distinct MoE groups claiming layer 0 MUST fail closed with ValueError
            dup_cfg = {
                **_triplet("model.language_model.layers.0.mlp.experts", "model-utq-L000.safetensors"),
                **_triplet("model.aux.layers.0.mlp.experts", "model-utq-aux-L000.safetensors"),
            }
            with self.assertRaises(ValueError) as ctx:
                hf_mod._group_moe_triplets(dup_cfg)
            self.assertIn("Duplicate UTQ MoE layer index 0", str(ctx.exception))

    def test_materialize_meta_buffers_fails_closed_when_init_weights_is_noop(self) -> None:
        class _BadCtorRotary:
            """Buffer-only rotary module whose constructor refuses (config, device)."""

            def __init__(self, required_pos_arg: int) -> None:
                self.config = {"dim": required_pos_arg}
                self._buffers: dict[str, _FakeTensor] = {
                    "inv_freq": _FakeTensor([0.0, 0.0, 0.0, 0.0], _FakeDevice("meta")),
                }

            def named_parameters(self, recurse: bool = True) -> list[object]:
                return []

        class _ModelWithNoopInit:
            def __init__(self, mod: _BadCtorRotary) -> None:
                self.rotary = mod

            def named_modules(self) -> list[tuple[str, object]]:
                return [("rotary", self.rotary)]

            def _init_weights(self, _module: object) -> None:
                # Simulates PreTrainedModel._init_weights ignoring rotary modules (no-op)
                return None

        class _ModelWithInplaceInit:
            def __init__(self, mod: _BadCtorRotary) -> None:
                self.rotary = mod

            def named_modules(self) -> list[tuple[str, object]]:
                return [("rotary", self.rotary)]

            def _init_weights(self, module: object) -> None:
                if hasattr(module, "_buffers") and "inv_freq" in module._buffers:
                    module._buffers["inv_freq"].values[:] = [1.0, 0.5, 0.25, 0.125]

        class _ModelWithRebindInit:
            def __init__(self, mod: _BadCtorRotary) -> None:
                self.rotary = mod

            def named_modules(self) -> list[tuple[str, object]]:
                return [("rotary", self.rotary)]

            def _init_weights(self, module: object) -> None:
                if hasattr(module, "_buffers") and "inv_freq" in module._buffers:
                    module._buffers["inv_freq"] = _FakeTensor([2.0, 1.0, 0.5, 0.25], _FakeDevice("cpu"))

        with _import_utq_hf_cpu_stub() as hf_mod:
            # 1. No-op _init_weights MUST fail closed with RuntimeError and NOT leave zeros behind!
            rot_noop = _BadCtorRotary(8)
            orig_meta_buf = rot_noop._buffers["inv_freq"]
            with self.assertRaises(RuntimeError) as ctx:
                hf_mod._materialize_meta_buffers(_ModelWithNoopInit(rot_noop), _FakeDevice("cpu"))
            self.assertIn("rotary.inv_freq", str(ctx.exception))
            self.assertIs(rot_noop._buffers["inv_freq"], orig_meta_buf)
            self.assertEqual(rot_noop._buffers["inv_freq"].device.type, "meta")

            # 2. Deterministic in-place _init_weights populates every element -> succeeds cleanly!
            rot_ok = _BadCtorRotary(8)
            hf_mod._materialize_meta_buffers(_ModelWithInplaceInit(rot_ok), _FakeDevice("cpu"))
            self.assertEqual(rot_ok._buffers["inv_freq"].device.type, "cpu")
            self.assertEqual(rot_ok._buffers["inv_freq"].values, [1.0, 0.5, 0.25, 0.125])

            # 3. Buffer-rebinding _init_weights -> succeeds cleanly!
            rot_rebind = _BadCtorRotary(8)
            hf_mod._materialize_meta_buffers(_ModelWithRebindInit(rot_rebind), _FakeDevice("cpu"))
            self.assertEqual(rot_rebind._buffers["inv_freq"].device.type, "cpu")
            self.assertEqual(rot_rebind._buffers["inv_freq"].values, [2.0, 1.0, 0.5, 0.25])

    def test_moe_pack_replacement_filter_and_calibrate_discovery_stdlib(self) -> None:
        import array

        from utq.calibrate import _discover_layer_moe_spec
        from utq.pack import (
            UTQ_BIT_ORDER,
            UTQ_MUL_CONST,
            TensorWriteSpec,
            _is_replaced_by_utq,
            finalize_utq_dir,
            verify_utq_dir,
            write_aligned_safetensors_streaming,
        )

        # 1. _is_replaced_by_utq strips stacked gate_up_proj.weight and FP4/FP8 scale companions!
        utq_pfxs = {
            "model.layers.0.mlp.experts.gate_proj",
            "model.layers.0.mlp.experts.up_proj",
            "model.layers.0.mlp.experts.down_proj",
            "layers.1.ffn.experts.w1",
            "layers.1.ffn.experts.w3",
            "layers.1.ffn.experts.w2",
        }
        for key in (
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.gate_up_proj.weight",
            "model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv",
            "model.layers.0.mlp.experts.down_proj.weight_scale_2",
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.mlp.experts.0.up_proj.weight_scale_inv",
            "model.layers.0.mlp.experts.0.down_proj.input_scale",
            "layers.1.ffn.experts.0.w1.weight",
            "layers.1.ffn.experts.0.w3.weight_scale",
            "layers.1.ffn.experts.0.w2.weight",
        ):
            self.assertTrue(_is_replaced_by_utq(key, utq_pfxs), f"Expected replaced: {key}")
        for keep in (
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.norm.weight",
        ):
            self.assertFalse(_is_replaced_by_utq(keep, utq_pfxs), f"Must keep passthrough: {keep}")

        # 2. Complete MoE finalize + verify strips stacked & per-expert base weights and FP8 scales
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base_moe"
            base_dir.mkdir()
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
            (base_dir / "config.json").write_text(
                json.dumps({"num_hidden_layers": 1, "hidden_size": 128, "swiglu_limit": 8.0}),
                encoding="utf-8",
            )
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [
                    TensorWriteSpec("model.layers.0.mlp.experts.gate_up_proj.weight", "BF16", [2, 64, 128], b"\x00" * (2 * 64 * 128 * 2)),
                    TensorWriteSpec("model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv", "F32", [2, 1, 1], b"\x00" * 8),
                    TensorWriteSpec("model.layers.0.mlp.experts.down_proj.weight", "BF16", [2, 128, 32], b"\x00" * (2 * 128 * 32 * 2)),
                    TensorWriteSpec("model.layers.0.mlp.gate.weight", "BF16", [2, 128], b"\x3f" * (2 * 128 * 2)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x3f" * (128 * 2)),
                ],
            )
            utq_dir = root / "utq_moe_complete"
            utq_dir.mkdir()
            epfx = "model.layers.0.mlp.experts"
            tw_gu = array.array("I", [0x11223344] * (2 * 1 * 16 * 20)).tobytes()
            sr_gu = array.array("f", [0.1] * (2 * 32)).tobytes()
            su_128 = array.array("I", [0x55AA55AA] * 4).tobytes()
            tw_dn = array.array("I", [0x11223344] * (2 * 4 * 16 * 20)).tobytes()
            sr_dn = array.array("f", [0.1] * (2 * 128)).tobytes()
            write_aligned_safetensors_streaming(
                utq_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", [2, 1, 16, 20], tw_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", [2, 32], sr_gu),
                    TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", [4], su_128),
                    TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", [2, 1, 16, 20], tw_gu),
                    TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", [2, 32], sr_gu),
                    TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", [2, 4, 16, 20], tw_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", [2, 128], sr_dn),
                    TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", [4], su_128),
                ],
                metadata={
                    "format": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "layer_idx": "0",
                    "codebook_id": "0",
                    "bpw_x2": "5",
                    "signs_alias_json": json.dumps({f"{epfx}.up_proj": f"{epfx}.gate_proj.signs"}),
                },
            )
            finalize_utq_dir(utq_dir, complete_from=base_dir, require_license=True)
            ver = verify_utq_dir(utq_dir, strict_align=True, verify_hashes=True)
            self.assertTrue(ver["ok"])
            ucfg = json.loads((utq_dir / "utq_config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(ucfg["passthrough_tensors"]),
                ["model.layers.0.mlp.gate.weight", "model.norm.weight"],
            )

        # 3. _discover_layer_moe_spec discovers both stacked 3D and ModuleList expert blocks
        stacked_experts = types.SimpleNamespace(
            gate_up_proj=types.SimpleNamespace(shape=(4, 64, 128)),
            down_proj=types.SimpleNamespace(shape=(4, 128, 32)),
        )
        stacked_layer = types.SimpleNamespace(mlp=types.SimpleNamespace(experts=stacked_experts))
        spec_s = _discover_layer_moe_spec(stacked_layer, "model.layers.0")
        self.assertIsNotNone(spec_s)
        self.assertEqual((spec_s.layout, spec_s.num_experts, spec_s.hidden_dim, spec_s.intermediate_dim), ("stacked", 4, 128, 32))

        e0 = types.SimpleNamespace(
            w1=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(32, 128))),
            w3=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(32, 128))),
            w2=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(128, 32))),
        )
        list_layer = types.SimpleNamespace(block_sparse_moe=types.SimpleNamespace(experts=[e0, e0]))
        spec_l = _discover_layer_moe_spec(list_layer, "model.layers.1")
        self.assertIsNotNone(spec_l)
        self.assertEqual((spec_l.layout, spec_l.num_experts, spec_l.hidden_dim, spec_l.intermediate_dim), ("modulelist", 2, 128, 32))

        # 4. _skeleton_path_candidates covers VLM/CausalLM and mlp/ffn/block_sparse_moe naming
        with _import_utq_hf_cpu_stub() as hf_mod:
            cands = hf_mod._skeleton_path_candidates("layers.2.ffn.experts", strip_lm_prefix=False, is_moe=True)
            self.assertIn("model.layers.2.mlp.experts", cands)
            self.assertIn("model.language_model.layers.2.mlp.experts", cands)
            self.assertIn("model.layers.2.block_sparse_moe.experts", cands)
            cands_strip = hf_mod._skeleton_path_candidates(
                "model.language_model.layers.2.mlp.experts", strip_lm_prefix=True, is_moe=True
            )
            self.assertIn("model.layers.2.mlp.experts", cands_strip)

            # Regression (stdlib): Mixtral/PhiMoE/DBRX default norm_topk_prob=True when attribute is absent;
            # explicit False on parent/config is always respected.
            class MixtralSparseMoeBlock:
                pass

            class GenericMoeBlock:
                pass

            class ExplicitFalseMixtral:
                norm_topk_prob = False

            self.assertTrue(hf_mod._resolve_moe_norm_topk_prob(MixtralSparseMoeBlock(), None))
            self.assertTrue(
                hf_mod._resolve_moe_norm_topk_prob(GenericMoeBlock(), types.SimpleNamespace(model_type="mixtral"))
            )
            self.assertFalse(hf_mod._resolve_moe_norm_topk_prob(ExplicitFalseMixtral(), None))
            self.assertFalse(hf_mod._resolve_moe_norm_topk_prob(GenericMoeBlock(), None))
            self.assertTrue(
                hf_mod._resolve_moe_norm_topk_prob(GenericMoeBlock(), types.SimpleNamespace(norm_topk_prob=True))
            )

        # 5. Regression: calibrate.py fail-closed MoE & empty-layer guards
        from utq.calibrate import _validate_calibrate_layer_specs

        dense_layer = types.SimpleNamespace(
            self_attn=types.SimpleNamespace(
                q_proj=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(128, 128))),
                o_proj=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(128, 128))),
            ),
            mlp=types.SimpleNamespace(
                gate_proj=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(256, 128))),
                down_proj=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(128, 256))),
            ),
        )
        # Hybrid dense + supported MoE layer passes with scope="auto"
        _validate_calibrate_layer_specs(
            [dense_layer, stacked_layer],
            "model.layers",
            {1: spec_s},
            effective_scope="auto",
            layer_ids=[0, 1],
            model_name="hybrid-moe",
        )
        # scope="dense" on a MoE model MUST fail closed (never silently skip experts!)
        with self.assertRaises(ValueError):
            _validate_calibrate_layer_specs(
                [dense_layer, stacked_layer],
                "model.layers",
                {1: spec_s},
                effective_scope="dense",
                layer_ids=[0, 1],
                model_name="hybrid-moe",
            )
        # Non-standard MoE layout (mixer.experts / mlp.moe.experts) MUST fail closed with NotImplementedError!
        unhandled_mixer = types.SimpleNamespace(
            self_attn=dense_layer.self_attn,
            mixer=types.SimpleNamespace(experts=types.SimpleNamespace(custom_packed=True)),
        )
        with self.assertRaises(NotImplementedError):
            _validate_calibrate_layer_specs(
                [unhandled_mixer],
                "model.layers",
                {},
                effective_scope="auto",
                layer_ids=[0],
                model_name="custom-moe",
            )
        unhandled_nested = types.SimpleNamespace(
            self_attn=dense_layer.self_attn,
            mlp=types.SimpleNamespace(moe=types.SimpleNamespace(experts=types.SimpleNamespace(custom=True))),
        )
        with self.assertRaises(NotImplementedError):
            _validate_calibrate_layer_specs(
                [unhandled_nested],
                "model.layers",
                {},
                effective_scope="auto",
                layer_ids=[0],
                model_name="nested-moe",
            )
        # Config declaring routed experts with zero discovered MoE layers MUST fail closed!
        with self.assertRaises(NotImplementedError):
            _validate_calibrate_layer_specs(
                [dense_layer],
                "model.layers",
                {},
                effective_scope="auto",
                layer_ids=[0],
                hf_cfg={"num_local_experts": 8},
                model_name="unknown-moe-arch",
            )
        # Empty dense layer yielding zero linear groups MUST fail closed!
        empty_layer = types.SimpleNamespace()
        with self.assertRaises(ValueError):
            _validate_calibrate_layer_specs(
                [empty_layer],
                "model.layers",
                {},
                effective_scope="dense",
                layer_ids=[0],
                model_name="empty-dense",
            )

    def test_overlay_base_dir_resolution_and_fail_closed_stdlib(self) -> None:
        from utq.pack import (
            TensorWriteSpec,
            base_manifest_sha256,
            list_overlay_base_shards,
            resolve_overlay_base_dir,
            verify_overlay_base_manifest,
            write_aligned_safetensors_streaming,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ov_dir = root / "overlay_only"
            ov_dir.mkdir()
            # No base_weights/ and no explicit base_dir MUST fail closed
            with self.assertRaises(ValueError):
                resolve_overlay_base_dir(ov_dir)

            # Empty base_weights/ (no .safetensors) MUST fail closed
            bne = ov_dir / "base_weights"
            bne.mkdir()
            with self.assertRaises(ValueError):
                resolve_overlay_base_dir(ov_dir)

            # Populated base_weights/ succeeds cleanly
            write_aligned_safetensors_streaming(
                bne / "non_expert-00001-of-00001.safetensors",
                [TensorWriteSpec("model.norm.weight", "BF16", [16], b"\x3f" * 32)],
            )
            self.assertEqual(resolve_overlay_base_dir(ov_dir), bne)

            # Explicit base_dir takes precedence when valid, fails closed when missing
            ext_base = root / "explicit_base"
            ext_base.mkdir()
            write_aligned_safetensors_streaming(
                ext_base / "model.safetensors",
                [TensorWriteSpec("model.norm.weight", "BF16", [16], b"\x3f" * 32)],
            )
            self.assertEqual(resolve_overlay_base_dir(ov_dir, explicit_base_dir=ext_base), ext_base)
            with self.assertRaises(FileNotFoundError):
                resolve_overlay_base_dir(ov_dir, explicit_base_dir=root / "does_not_exist")

            # Security: verify_overlay_base_manifest strict pin verification + opt-in override
            bne_sha = base_manifest_sha256(bne)
            ext_sha = base_manifest_sha256(ext_base)
            self.assertEqual(
                verify_overlay_base_manifest({"base_manifest_sha256": ext_sha}, ext_base, is_bundled_non_experts=False),
                ext_sha,
            )
            self.assertEqual(
                verify_overlay_base_manifest(
                    {"base_manifest_sha256": "0" * 64, "base_weights_manifest_sha256": bne_sha},
                    bne,
                    is_bundled_non_experts=True,
                ),
                bne_sha,
            )
            with self.assertRaises(ValueError):
                verify_overlay_base_manifest({"base_manifest_sha256": "a" * 64}, bne, is_bundled_non_experts=True)
            with self.assertRaises(ValueError):
                verify_overlay_base_manifest({"base_manifest_sha256": "not-hex"}, bne, is_bundled_non_experts=True)
            with self.assertRaises(ValueError):
                verify_overlay_base_manifest({}, bne, is_bundled_non_experts=True)
            self.assertEqual(
                verify_overlay_base_manifest(
                    {"base_manifest_sha256": "a" * 64},
                    bne,
                    is_bundled_non_experts=True,
                    allow_unverified_base=True,
                ),
                bne_sha,
            )

            # Security: Symlinked base_weights/ pointing outside checkpoint root MUST fail closed!
            ov_sym = root / "overlay_symlink_attack"
            ov_sym.mkdir()
            os.symlink(str(ext_base), ov_sym / "base_weights")
            with self.assertRaises(ValueError):
                resolve_overlay_base_dir(ov_sym)

            # Regression: Simulated HF Hub snapshot with 1-hop and 2-hop Xet symlinked blobs under
            # snapshots/<rev>/base_weights/ MUST succeed, while escaping symlinks fail closed!
            hub_cache = root / "hf_cache"
            shared_blobs = hub_cache / "blobs"
            shared_prefix = shared_blobs / "ab"
            shared_prefix.mkdir(parents=True)
            (shared_blobs / ".huggingface-shared-blobs").write_text("", encoding="utf-8")
            xet_hash = "ab" + ("cd" * 31)
            xet_blob = shared_prefix / xet_hash
            xet_blob.write_bytes((bne / "non_expert-00001-of-00001.safetensors").read_bytes())

            repo_dir = hub_cache / "models--org--overlay"
            repo_blobs = repo_dir / "blobs"
            snap_dir = repo_dir / "snapshots" / "deadbeef"
            snap_bne = snap_dir / "base_weights"
            repo_blobs.mkdir(parents=True)
            snap_bne.mkdir(parents=True)

            # 1-hop blob
            blob1 = repo_blobs / ("1" * 64)
            blob1.write_bytes((bne / "non_expert-00001-of-00001.safetensors").read_bytes())
            os.symlink(f"../../../blobs/{blob1.name}", snap_bne / "non_expert-00001-of-00002.safetensors")

            # 2-hop shared Xet blob
            blob2_hop1 = repo_blobs / ("2" * 64)
            os.symlink(f"../../blobs/ab/{xet_hash}", blob2_hop1)
            os.symlink(f"../../../blobs/{blob2_hop1.name}", snap_bne / "non_expert-00002-of-00002.safetensors")

            self.assertEqual(resolve_overlay_base_dir(snap_dir), snap_bne)
            shards, keys = list_overlay_base_shards(snap_bne)
            self.assertEqual(len(shards), 2)
            self.assertIn("model.norm.weight", keys)

            # Escaping symlink inside snapshots/<rev>/base_weights/ MUST still fail closed!
            outside_shard = root / "outside.safetensors"
            outside_shard.write_bytes((bne / "non_expert-00001-of-00001.safetensors").read_bytes())
            os.symlink(str(outside_shard), snap_bne / "escape.safetensors")
            with self.assertRaises(ValueError):
                list_overlay_base_shards(snap_bne)


if __name__ == "__main__":
    unittest.main()
