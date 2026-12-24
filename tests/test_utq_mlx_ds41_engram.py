# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for shared/external DeepSeek-V4.1 Engram resolution and attachment."""
from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest(f"numpy not installed: {exc}") from exc

from utq._cli_util import CliUsageError
from utq.cli import build_parser
from utq.cli.cmd_serve import _build_serve_plan
from utq.mlx import ds41_engram, ds41_engram_resolve as eng_res, omlx_ds41_hooks
from utq.pack.writer import TensorWriteSpec, write_aligned_safetensors_streaming


def _write_engram_shard(
    path: pathlib.Path,
    layer_ids: tuple[int, ...],
    *,
    prefix: str = "layers",
    include_weight: bool = True,
    include_scale: bool = True,
    extra_key: str | None = None,
) -> None:
    specs: list[TensorWriteSpec] = []
    for lid in layer_ids:
        if include_weight:
            w = np.zeros((4, 32), dtype=np.uint8)
            specs.append(TensorWriteSpec(f"{prefix}.{lid}.engram.embed.weight", "F8_E4M3", (4, 32), w.tobytes()))
        if include_scale:
            s = np.ones((4, 1), dtype=np.uint8)
            specs.append(TensorWriteSpec(f"{prefix}.{lid}.engram.embed.scale", "F8_E8M0", (4, 1), s.tobytes()))
    if extra_key is not None:
        e = np.zeros((4,), dtype=np.float32)
        specs.append(TensorWriteSpec(extra_key, "F32", (4,), e.tobytes()))
    write_aligned_safetensors_streaming(path, specs)


class TestDS41ExternalEngramResolution(unittest.TestCase):
    """Offline tests covering discovery, trust roots, identity checks, and CLI flags."""

    def test_expected_layer_ids_and_already_satisfied(self) -> None:
        self.assertEqual(eng_res.expected_engram_layer_ids({"text_config": {}, "engram_layer_ids": [14, 1]}), (1, 14))
        self.assertEqual(eng_res.expected_engram_layer_ids({"text_config": {"engram_layer_ids": [1]}}), (1,))

        raw_cfg = {"model_type": "deepseek_v41", "text_config": {"engram_layer_ids": [1, 14]}}
        res = eng_res.resolve_ds41_engram_shards(
            pathlib.Path("/nonexistent/ckpt"),
            {"base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"},
            raw_cfg=raw_cfg,
            existing_engram_layers={1, 14},
            engram_dir="/nonexistent/must-not-be-checked",
        )
        self.assertEqual(res, [])

    def test_explicit_engram_dir_whitespace_env_and_fail_closed(self) -> None:
        raw_cfg = {"model_type": "deepseek_v41", "text_config": {"engram_layer_ids": [1, 14]}}
        utq_cfg = {"base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"}
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = root / "DeepSeek-V4.1-Flash-1214-UTQ-2.5bpw-170G"
            ckpt.mkdir()
            eng_dir = root / "shared_engram"
            eng_dir.mkdir()
            s47 = eng_dir / "model-00047-of-00048.safetensors"
            s48 = eng_dir / "model-00048-of-00048.safetensors"
            _write_engram_shard(s47, (1,))
            _write_engram_shard(s48, (14,))

            # Whitespace-only explicit engram_dir must fail closed (never fall through to env/auto-discovery)
            with mock.patch.dict("os.environ", {"UTQ_ENGRAM_DIR": str(eng_dir)}, clear=False):
                with self.assertRaises(ValueError):
                    eng_res.resolve_ds41_engram_shards(ckpt, utq_cfg, raw_cfg=raw_cfg, engram_dir="   ")

            # Explicit engram_dir without index falls back to *.safetensors scan
            self.assertEqual(
                eng_res.resolve_ds41_engram_shards(ckpt, utq_cfg, raw_cfg=raw_cfg, engram_dir=eng_dir),
                [s47, s48],
            )

            # UTQ_ENGRAM_DIR with index file
            (eng_dir / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {
                    "layers.1.engram.embed.weight": s47.name,
                    "layers.1.engram.embed.scale": s47.name,
                    "layers.14.engram.embed.weight": s48.name,
                    "layers.14.engram.embed.scale": s48.name,
                    "layers.0.attn.wq_a.weight": "model-00001-of-00048.safetensors",
                }
            }), encoding="utf-8")
            with mock.patch.dict("os.environ", {"UTQ_ENGRAM_DIR": str(eng_dir)}, clear=False):
                self.assertEqual(eng_res.resolve_ds41_engram_shards(ckpt, utq_cfg, raw_cfg=raw_cfg), [s47, s48])

            # Incomplete explicit dir fails closed even when sibling has all shards
            sib = root / "DeepSeek-V4.1-Flash-1214-Engram"
            sib.mkdir()
            _write_engram_shard(sib / "both.safetensors", (1, 14))
            partial = root / "partial"
            partial.mkdir()
            _write_engram_shard(partial / "s47.safetensors", (1,))
            with self.assertRaisesRegex(FileNotFoundError, r"missing Engram layer\(s\) \[14\]"):
                eng_res.resolve_ds41_engram_shards(ckpt, utq_cfg, raw_cfg=raw_cfg, engram_dir=partial)

            # Path traversal inside explicit index fails closed
            evil = root / "evil"
            evil.mkdir()
            (evil / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"layers.1.engram.embed.weight": "../shared_engram/model-00047-of-00048.safetensors"}
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                eng_res.resolve_ds41_engram_shards(ckpt, utq_cfg, raw_cfg=raw_cfg, engram_dir=evil)

    def test_one_hop_two_hop_hf_cache_and_trust_boundaries(self) -> None:
        raw_cfg = {"model_type": "deepseek_v41", "text_config": {"engram_layer_ids": [1, 14]}}
        utq_cfg = {"base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"}
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            models_dir = root / "models"
            ckpt = models_dir / "DeepSeek-V4.1-Flash-1214-UTQ-2.5bpw-170G"
            ckpt.mkdir(parents=True)

            # Symlink sibling escaping models_dir must be ignored by auto-discovery
            outside = root / "outside_engram"
            outside.mkdir()
            _write_engram_shard(outside / "both.safetensors", (1, 14))
            (models_dir / "DeepSeek-V4.1-Flash-1214-Engram").symlink_to(outside)

            # 2-hop HF Hub shared Xet blob store (<cache>/blobs/<2-hex>/<64-hex>)
            hub = root / "hf_hub"
            shared_blobs = hub / "blobs"
            (shared_blobs / "aa").mkdir(parents=True)
            (shared_blobs / "bb").mkdir(parents=True)
            (shared_blobs / ".huggingface-shared-blobs").write_text("", encoding="utf-8")
            h47, h48 = "aa" + "1" * 62, "bb" + "2" * 62
            _write_engram_shard(shared_blobs / "aa" / h47, (1,))
            _write_engram_shard(shared_blobs / "bb" / h48, (14,))

            repo_cache = hub / "models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
            repo_blobs = repo_cache / "blobs"
            snap = repo_cache / "snapshots" / "0123456789abcdef"
            refs = repo_cache / "refs"
            repo_blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            refs.mkdir(parents=True)
            (refs / "main").write_text("0123456789abcdef\n", encoding="utf-8")
            (repo_blobs / h47).symlink_to(pathlib.Path("../../blobs/aa") / h47)
            (repo_blobs / h48).symlink_to(pathlib.Path("../../blobs/bb") / h48)
            (snap / "model-00047-of-00048.safetensors").symlink_to(pathlib.Path("../../blobs") / h47)
            (snap / "model-00048-of-00048.safetensors").symlink_to(pathlib.Path("../../blobs") / h48)

            with mock.patch.dict("os.environ", {"HF_HUB_CACHE": str(hub), "UTQ_ENGRAM_DIR": ""}, clear=False):
                found = eng_res.resolve_ds41_engram_shards(ckpt, utq_cfg, raw_cfg=raw_cfg)
            self.assertEqual([p.name for p in found], ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"])

            # Remediation sanitizes untrusted base_model and uses positional filenames (never --include)
            bad_cfg = {"base_model": "evil/repo; rm -rf /"}
            with mock.patch.dict(
                "os.environ", {"HF_HUB_CACHE": str(hub), "UTQ_ENGRAM_DIR": "", "UTQ_ENGRAM_AUTO_DISCOVER": "0"}, clear=False,
            ):
                with self.assertRaises(FileNotFoundError) as ctx:
                    eng_res.resolve_ds41_engram_shards(ckpt, bad_cfg, raw_cfg=raw_cfg)
            msg = str(ctx.exception)
            self.assertNotIn("--include", msg)
            self.assertNotIn("rm -rf", msg)
            self.assertIn("hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 model-00047-of-00048.safetensors", msg)

    def test_identity_checks_isolation_and_attachment(self) -> None:
        raw_cfg = {"model_type": "deepseek_v41", "text_config": {"engram_layer_ids": [1, 14]}}
        utq_cfg = {"base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214"}
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            ext = root / "ext_official"
            ext.mkdir()
            # External dir contains layer 1, layer 14, an unrequested layer 9, plus non-Engram dense weights
            _write_engram_shard(ext / "s47.safetensors", (1, 9), extra_key="layers.0.attn.wq_a.weight")
            _write_engram_shard(ext / "s48.safetensors", (14,))

            # 1. Partial local scale-only layer fails closed in oMLX collector
            local_bad = ckpt / "local_bad.safetensors"
            _write_engram_shard(local_bad, (1,), include_weight=False, include_scale=True)
            hdr_b, poff_b, _ = eng_res.read_safetensors_header(local_bad)
            bmap = {"layers.1.engram.embed.scale": local_bad}
            lmeta = {"layers.1.engram.embed.scale": (local_bad, poff_b, hdr_b["layers.1.engram.embed.scale"])}
            with self.assertRaisesRegex(ValueError, "Incomplete local DS4.1 Engram layer 1"):
                eng_res.collect_omlx_engram_descriptors(ckpt, utq_cfg, raw_cfg, bmap, lmeta, engram_dir=ext)

            # 2. Clean oMLX external collection isolates non-Engram keys AND excludes unrequested layer 9
            base_map = {"layers.0.norm.weight": ckpt / "pt.safetensors"}
            ekey_map, emeta = eng_res.collect_omlx_engram_descriptors(
                ckpt, utq_cfg, raw_cfg, base_map, {}, engram_dir=ext,
            )
            self.assertNotIn("layers.0.attn.wq_a.weight", base_map)
            self.assertNotIn("layers.0.attn.wq_a.weight", ekey_map)
            self.assertNotIn("layers.9.engram.embed.weight", ekey_map)
            self.assertEqual(
                sorted(ekey_map.keys()),
                [
                    "layers.1.engram.embed.scale", "layers.1.engram.embed.weight",
                    "layers.14.engram.embed.scale", "layers.14.engram.embed.weight",
                ],
            )

            # 3. Duplicate layer aliases in _attach_omlx_engram fail closed
            dup_map = dict(ekey_map)
            dup_meta = dict(emeta)
            dup_map["language_model.layers.1.engram.embed.weight"] = dup_map["layers.1.engram.embed.weight"]
            dup_meta["language_model.layers.1.engram.embed.weight"] = dup_meta["layers.1.engram.embed.weight"]
            fake_mods = {
                "convert": types.SimpleNamespace(mapped=lambda p: p if p.startswith("language_model.") else f"language_model.{p}"),
                "loading": types.SimpleNamespace(set_module=lambda *a: None),
                "storage": types.SimpleNamespace(
                    DiskEngramEmbedding=lambda *a, **kw: ("DISK", a),
                    EngramPrefetch=lambda: "PREFETCH",
                ),
            }
            fake_model = types.SimpleNamespace(language_model=types.SimpleNamespace())
            with self.assertRaisesRegex(ValueError, "Duplicate DS4.1 Engram attachment for layer 1"):
                omlx_ds41_hooks._attach_omlx_engram(fake_model, raw_cfg, dup_map, dup_meta, fake_mods)

            # 4. Clean _attach_omlx_engram returns exact layer ID set {1, 14}
            keys_ok, lids_ok = omlx_ds41_hooks._attach_omlx_engram(fake_model, raw_cfg, ekey_map, emeta, fake_mods)
            self.assertEqual(lids_ok, {1, 14})
            self.assertEqual(keys_ok, set(ekey_map))

            # 5. Actual MLX external attachment binds only layers {1, 14} and rejects missing skeleton modules
            class _FakeEmbed:
                def __init__(self) -> None:
                    self.weight = np.zeros((4, 32), dtype=np.float32)

            class _FakeOffloaded:
                def __init__(self, *args, **kwargs) -> None:
                    self.args = args

            layers = [types.SimpleNamespace() for _ in range(15)]
            layers[1].engram = types.SimpleNamespace(embed=_FakeEmbed())
            layers[14].engram = types.SimpleNamespace(embed=_FakeEmbed())
            layers[9].engram = types.SimpleNamespace(embed=_FakeEmbed())
            fake_mlx_model = types.SimpleNamespace(language_model=types.SimpleNamespace(layers=layers))
            with mock.patch.object(ds41_engram, "_get_offloaded_utq_engram_cls", return_value=_FakeOffloaded):
                attached = eng_res.attach_external_mlx_engram(
                    fake_mlx_model, ckpt, utq_cfg, raw_cfg, [], engram_dir=ext,
                )
            self.assertEqual(attached, {1, 14})
            self.assertIsInstance(layers[1].engram.embed, _FakeOffloaded)
            self.assertIsInstance(layers[14].engram.embed, _FakeOffloaded)
            self.assertIsInstance(layers[9].engram.embed, _FakeEmbed)  # unrequested layer 9 untouched

            # Missing skeleton module fails closed
            broken_layers = [types.SimpleNamespace() for _ in range(15)]
            broken_layers[1].engram = types.SimpleNamespace(embed=_FakeEmbed())
            broken_model = types.SimpleNamespace(language_model=types.SimpleNamespace(layers=broken_layers))
            with mock.patch.object(ds41_engram, "_get_offloaded_utq_engram_cls", return_value=_FakeOffloaded):
                with self.assertRaisesRegex(ValueError, "missing engram.embed module for layer 14"):
                    eng_res.attach_external_mlx_engram(broken_model, ckpt, utq_cfg, raw_cfg, [], engram_dir=ext)

            # 6. Duplicate identical Engram key across overlay shards fails closed in scan_omlx_base_shards
            ov_a = root / "overlay_a.safetensors"
            ov_b = root / "overlay_b.safetensors"
            _write_engram_shard(ov_a, (1,))
            _write_engram_shard(ov_b, (1,), include_scale=False)
            with self.assertRaisesRegex(ValueError, "Duplicate local DS4.1 Engram key across shards"):
                eng_res.scan_omlx_base_shards([ov_a, ov_b])

            # Non-dict Engram descriptor (e.g. JSON null) fails closed before updating either map
            ov_null = root / "overlay_null.safetensors"
            hb = json.dumps({"layers.1.engram.embed.weight": None}).encode("utf-8")
            ov_null.write_bytes(len(hb).to_bytes(8, "little") + hb)
            with self.assertRaisesRegex(ValueError, "Malformed local DS4.1 Engram descriptor"):
                eng_res.scan_omlx_base_shards([ov_a, ov_null])

    def test_cli_engram_dir_extraction_and_vllm_rejection(self) -> None:
        ed, rest = eng_res.extract_omlx_engram_dir_arg(["--model-dir", "./m", "--engram-dir", "/tmp/eng", "--port", "8000"])
        self.assertEqual((ed, rest), ("/tmp/eng", ["--model-dir", "./m", "--port", "8000"]))
        ed2, rest2 = eng_res.extract_omlx_engram_dir_arg(["--engram-dir=/tmp/eng2", "--", "--engram-dir", "ignored"])
        self.assertEqual((ed2, rest2), ("/tmp/eng2", ["--", "--engram-dir", "ignored"]))
        for bad in (["--engram-dir"], ["--engram-dir", "--port", "8000"], ["--engram-dir", "--"], ["--engram-dir="]):
            with self.assertRaises(CliUsageError):
                eng_res.extract_omlx_engram_dir_arg(bad)

        parser = build_parser()
        ns_mlx = parser.parse_args(["serve", "./m", "--backend", "mlx", "--engram-dir", "/tmp/e", "--dry-run", "--json"])
        plan, _ = _build_serve_plan(ns_mlx)
        self.assertEqual(plan["env_overrides"].get("UTQ_ENGRAM_DIR"), "/tmp/e")

        ns_vllm = parser.parse_args(["serve", "./m", "--backend", "vllm", "--engram-dir", "/tmp/e", "--dry-run", "--json"])
        with self.assertRaises(CliUsageError):
            _build_serve_plan(ns_vllm)


if __name__ == "__main__":
    unittest.main()
