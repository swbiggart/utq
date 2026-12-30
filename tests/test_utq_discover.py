# SPDX-License-Identifier: Apache-2.0
"""Checkpoint inspection, approval boundaries and shared-expert scope."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from utq import cli  # noqa: E402
from utq._cli_util import CliUsageError, check_discovery_approval  # noqa: E402
from utq._core.discovery import discover_targets  # noqa: E402
from utq._core.env import temporary_env  # noqa: E402
from utq._core.overlay import POLICY_MLX  # noqa: E402
from utq.discover import (  # noqa: E402
    DiscoveryReportError, build_discovery_report, compute_checkpoint_fingerprint, discover_tensors,
    init_operator_key, sign_discovery_report,
)


class TestCheckpointDiscovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.model = self.root / "models--org--model" / "snapshots" / ("a" * 40)
        self.model.mkdir(parents=True)
        self.config = self.model / "config.json"
        self.config.write_bytes(b'{"model_type":"test"}')
        header = b'{"layers.0.fc1.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[0,512]}}'
        self.shard = self.model / "model.safetensors"
        self.shard.write_bytes(len(header).to_bytes(8, "little") + header + bytes(512))
        self.key = init_operator_key(self.root / "operator.key")
        self.report = self.root / "signed.json"

    def sign(self):
        args = cli.build_parser().parse_args([
            "discover", str(self.model), "--operator", "alex", "--sign-key-file", str(self.key),
            "--approve-remote-code", "-o", str(self.report),
        ])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(args.func(args), 0)
        return json.loads(self.report.read_text(encoding="utf-8"))

    def check(self):
        args = SimpleNamespace(trust_remote_code=True, discovery_report=self.report, discovery_key_file=self.key)
        with temporary_env({"UTQ_BASE_MODEL_DIR": ""}):
            check_discovery_approval(args, str(self.model), overlay_policy=POLICY_MLX)

    @unittest.skipUnless(os.name == "posix", "requires symlinks")
    def test_hub_snapshot_is_inspectable_but_requires_materialization_for_approval(self):
        blobs = self.model.parents[1] / "blobs"
        blobs.mkdir()
        source = self.model / "arch.py"
        source.write_bytes(b"raise AssertionError()")
        self.config.write_bytes(b'{"model_file":"arch.py"}')
        before = self.sign()
        self.check()
        for path in (self.shard, self.config, source):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            path.rename(blobs / digest)
            path.symlink_to("../../blobs/" + digest)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(cli.main(["discover", str(self.model), "--json"]), 0)
        plain = json.loads(output.getvalue())
        self.assertEqual(plain["errors"], [])
        self.assertEqual(plain["remote_code"], before["remote_code"])
        self.assertEqual(plain["checkpoint_fingerprint_sha256"], compute_checkpoint_fingerprint(self.model))
        self.assertEqual(plain["checkpoint_fingerprint_sha256"], before["checkpoint_fingerprint_sha256"])
        with self.assertRaisesRegex(DiscoveryReportError, "hf download --local-dir"):
            sign_discovery_report(plain, key_file=self.key, operator="alex")
        for path in (self.config, source):
            with self.subTest(link=path.name):
                for operation in (self.sign, self.check):
                    with self.assertRaisesRegex(CliUsageError, "hf download --local-dir"):
                        operation()
                data = path.read_bytes()
                path.unlink()
                path.write_bytes(data)

    @unittest.skipUnless(os.name == "posix", "requires symlinks")
    def test_invalid_snapshot_config(self):
        self.config.unlink()
        for target in (self.root / "missing", self.root, self.key):
            self.config.symlink_to(target)
            with self.subTest(target=target), self.assertRaises(DiscoveryReportError):
                build_discovery_report(self.model)
            self.config.unlink()

    def test_bundled_overlay_inventory(self):
        base = self.model / "base_weights"
        base.mkdir()
        (self.model / "utq_config.json").write_bytes(b'{"packaging_mode":"overlay"}')
        (base / self.shard.name).write_bytes(self.shard.read_bytes())
        source = base / "arch.py"
        source.write_bytes(b"class Model: pass")
        config = base / "config.json"
        config.write_bytes(b'{"model_file":"arch.py","auto_map":{"AutoModel":"arch.Model"}}')
        (self.model / "arch.py").write_bytes(b"# distinct root module")
        report = self.sign()
        self.assertEqual(report["remote_code"]["model_files"], ["base_weights/arch.py"])
        self.check()
        for path in (source, config, base / "extra.py", base / "adapter_config.json"):
            old = path.read_bytes() if path.exists() else None
            path.write_bytes(b"{}" if path.suffix == ".json" else b"# changed")
            with self.subTest(path=path), self.assertRaises(CliUsageError):
                self.check()
            if old is None:
                path.unlink()
            else:
                path.write_bytes(old)
        self.check()

    def test_vocabulary_tokens_and_bom(self):
        self.config.write_text('{"model_type":"test"}', encoding="utf-8-sig")
        for name in ("tokenizer", "vocab", "added_tokens", "special_tokens_map", "utq_plan", "utq_eval"):
            vocab = {"auto_map": 1, "model_file": 2, "custom_generate": 3}
            obj = {"model": {"vocab": vocab}} if name == "tokenizer" else vocab
            (self.model / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8-sig")
        report = self.sign()
        self.assertFalse(report["remote_code"]["required"])
        self.assertEqual(report["backbone"]["family"], "test")
        self.check()
        for name in ("video_preprocessor_config.json", "ADAPTER_CONFIG.JSON", "generation_config.json",
                     "base_weights/config.json", "nested/custom.JSON"):
            path = self.model / name
            path.parent.mkdir(exist_ok=True)
            path.write_text('{"items":[{"auto_map":{"AutoModel":"arch.Model"}}]}', encoding="utf-8-sig")
            with self.subTest(path=path), self.assertRaises(CliUsageError):
                self.check()
            path.unlink()
        self.check()

    def test_unsupported_shared_experts_are_never_routed(self):
        bank = {
            "model.layers.0.mlp.experts.gate_up_proj": ("BF16", [2, 512, 512], 1048576),
            "model.layers.0.mlp.experts.down_proj": ("BF16", [2, 512, 256], 524288),
        }
        for module in ("shared_expert", "shared_experts", "moe.shared_experts", "ffn.shared_experts"):
            shared = {
                f"model.layers.0.{module}.{proj}.weight": ("BF16", [512, 512], 524288)
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            headers = {**bank, **shared}
            for scope in ("auto", "experts", "dense", "all"):
                with self.subTest(module=module, scope=scope):
                    rows = discover_tensors(headers, scope=scope)["tensors"]
                    selected = {r["name"] for r in rows if r["decision"] == "quantize"}
                    self.assertFalse(shared.keys() & selected)
                    if scope in ("auto", "experts"):
                        self.assertEqual(selected, discover_targets(headers, scope=scope)[2])
                    else:
                        with self.assertRaisesRegex(ValueError, "projection coverage"):
                            discover_targets(headers, scope=scope)
