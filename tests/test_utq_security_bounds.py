# SPDX-License-Identifier: Apache-2.0
"""Security regression tests for checked trellis bounds, 128 MiB header cap, and compat_fingerprint verification."""
from __future__ import annotations

import array
import json
import pathlib
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq._core.paths import MAX_SAFETENSORS_HEADER_BYTES, read_safetensors_header  # noqa: E402
from utq.pack import (  # noqa: E402
    UTQ_BIT_ORDER,
    UTQ_FORMAT_VERSION,
    UTQ_MUL_CONST,
    TensorWriteSpec,
    finalize_utq_dir,
    verify_utq_dir,
    verify_utq_safetensors,
    write_aligned_safetensors_streaming,
)


class TestUtqSecurityBounds(unittest.TestCase):
    def test_verify_shard_rejects_overflow_poc_shape_and_int32_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Exact crafted PoC shape [1444189401, 99789673, 16, 16] MUST fail closed on bounds!
            poc_hdr = {
                "__metadata__": {
                    "schema_version": "utq.v1",
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "bpw_x2": "4",
                    "codebook_id": "0",
                },
                "model.layers.0.mlp.experts.gate_proj.trellis": {
                    "dtype": "U32",
                    "shape": [1444189401, 99789673, 16, 16],
                    "data_offsets": [0, 16],
                },
            }
            raw_hdr = json.dumps(poc_hdr, separators=(",", ":")).encode("utf-8")
            poc_path = root / "poc_overflow.safetensors"
            poc_path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * 16)
            with self.assertRaisesRegex(ValueError, "max representable row tiles"):
                verify_utq_safetensors(poc_path, strict_align=False)

            # 2. E > INT32_MAX and n_cb > INT32_MAX // 8 MUST also fail closed explicitly!
            poc_hdr2 = {
                "__metadata__": poc_hdr["__metadata__"],
                "model.layers.0.mlp.experts.gate_proj.trellis": {
                    "dtype": "U32",
                    "shape": [0x80000000, 1, (0x7FFFFFFF // 8) + 1, 16],
                    "data_offsets": [0, 16],
                },
            }
            raw_hdr2 = json.dumps(poc_hdr2, separators=(",", ":")).encode("utf-8")
            poc_path2 = root / "poc_bounds.safetensors"
            poc_path2.write_bytes(struct.pack("<Q", len(raw_hdr2)) + raw_hdr2 + b"\x00" * 16)
            with self.assertRaises(ValueError) as ctx:
                verify_utq_safetensors(poc_path2, strict_align=False)
            msg = str(ctx.exception)
            self.assertIn("exceeds INT32_MAX", msg)
            self.assertIn("max representable col tiles", msg)

    def test_read_safetensors_header_enforces_128mib_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            big_hdr_path = pathlib.Path(td) / "oversized_hdr.safetensors"
            with big_hdr_path.open("wb") as f:
                f.write(struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1))
                f.seek(MAX_SAFETENSORS_HEADER_BYTES + 16)
                f.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "invalid header length"):
                read_safetensors_header(big_hdr_path)

    def test_verify_utq_dir_rejects_unverifiable_compat_fingerprint_on_dense_only_ckpt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_dir = root / "base"
            out_dir = root / "out"
            base_dir.mkdir()
            out_dir.mkdir()
            (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (base_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
            (base_dir / "config.json").write_text(
                json.dumps({"model_type": "demo", "num_hidden_layers": 1}) + "\n", encoding="utf-8"
            )
            write_aligned_safetensors_streaming(
                base_dir / "model.safetensors",
                [
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.weight", "BF16", [32, 128], b"\x00" * (32 * 128 * 2)),
                    TensorWriteSpec("model.norm.weight", "BF16", [128], b"\x00" * (128 * 2)),
                ],
            )
            nw = 32
            write_aligned_safetensors_streaming(
                out_dir / "model-utq-L000.safetensors",
                [
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.trellis", "U32", [1, 16, nw], b"\x00" * (16 * nw * 4)),
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.scales", "F32", [32], array.array("f", [1.0] * 32).tobytes()),
                    TensorWriteSpec("model.layers.0.self_attn.q_proj.signs", "U32", [4], b"\x00" * 16),
                ],
                metadata={
                    "schema_version": "utq.v1",
                    "format": "utq.v1",
                    "format_version": str(UTQ_FORMAT_VERSION),
                    "min_reader_version": "1",
                    "mul_const": f"0x{UTQ_MUL_CONST:08X}",
                    "bit_order": UTQ_BIT_ORDER,
                    "bpw_x2": "8",
                    "codebook_id": "2",
                    "layer_idx": "0",
                    "scope": "dense",
                    "kind_map_json": json.dumps({"model.layers.0.self_attn.q_proj": "dense"}),
                },
            )
            finalize_utq_dir(out_dir, complete_from=base_dir, require_license=True)
            cfg_path = out_dir / "utq_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("compat_fingerprint", cfg)
            # Injecting a forged 64-hex compat_fingerprint on a dense-only fixture MUST fail closed!
            cfg["compat_fingerprint"] = "a" * 64
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "compat_fingerprint declared but no canonical shard-derived digest could be derived"
            ):
                verify_utq_dir(out_dir, strict_align=False, verify_hashes=False)

    def test_mlx_serve_rejects_symlinked_base_weights_escape(self) -> None:
        from utq.mlx.server import _cmd_mlx_serve

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            outside = root / "outside_base"
            outside.mkdir()
            (outside / "config.json").write_text('{"model_type":"qwen4_moe"}\n', encoding="utf-8")
            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "base_weights").symlink_to(outside)

            args = types.SimpleNamespace(
                model=str(ckpt),
                base_dir=None,
                revision=None,
                backend="auto",
                port=18090,
                max_tokens=32,
                temperature=0.0,
                top_p=1.0,
                decode_concurrency=1,
                prompt_concurrency=1,
                prefill_step_size=512,
                prompt_cache_size=1,
                chat_template_args="{}",
                allowed_origins=None,
                log_level="INFO",
            )
            fake_pkg = types.SimpleNamespace(_require_mlx=lambda: (None, None))
            with mock.patch("utq.mlx.server._pkg", return_value=fake_pkg):
                with self.assertRaisesRegex(ValueError, "must not be a symlink"):
                    _cmd_mlx_serve(args)


if __name__ == "__main__":
    unittest.main()
