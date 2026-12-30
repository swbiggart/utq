# SPDX-License-Identifier: Apache-2.0
"""Local approval round trips, input integrity and CLI dispatch boundaries."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from utq import cli  # noqa: E402
from utq._cli_util import CliUsageError  # noqa: E402
from utq.discover import (  # noqa: E402
    DiscoveryReportError, build_discovery_report, init_operator_key, sign_discovery_report, verify_discovery_report,
    verify_remote_code_approval,
)


class PassedGate(Exception):
    """Stop immediately after successful verification, before running any ML workload."""


class TestDiscoverySigning(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = self.root / "checkpoint"
        self.model.mkdir()
        self.source = self.model / "module" / "custom.py"
        self.source.parent.mkdir()
        self.source.write_bytes(b"raise AssertionError(1)\n")
        self.config = self.model / "config.json"
        self.config.write_bytes(b'{"auto_map":{"AutoModel":"custom.Model"}}')
        self.params = self.model / "params.json"
        self.params.write_bytes(b'{"n_layers":1}')
        self.shard = self.model / "model.safetensors"
        header = b'{"model.layers.0.mlp.up_proj.weight":{"shape":[256,256],"dtype":"BF16","data_offsets":[0,131072]}}'
        self.shard.write_bytes(len(header).to_bytes(8, "little") + header)
        self.key = init_operator_key(self.root / "operator.key")
        self.report_path = self.root / "signed.json"
        self.report = build_discovery_report(self.model, scope="all")
        self.signed = self.sign()
        self.save(self.signed)

    def sign(self, allow=True, operator="alex"):
        return sign_discovery_report(self.report, key_file=self.key, operator=operator, allow_remote_code=allow,
                                     approved_at="2026-12-28T00:00:00Z")

    def save(self, report):
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

    def verify(self, require=True):
        return verify_discovery_report(self.report_path, model_dir=self.model, key_file=self.key,
                                       require_remote_code_approval=require)

    def gate(self, *secondary):
        return verify_remote_code_approval(primary_model_spec=self.model, report_path=self.report_path,
                                           key_file=self.key, secondary_model_specs=secondary)

    def test_key_init(self):
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(self.key.stat().st_mode), 0o600)
        original = self.key.read_bytes()
        self.assertRegex(original, b"^[a-f0-9]{64}\n$")
        with self.assertRaises(FileExistsError):
            init_operator_key(self.key)
        self.assertEqual(self.key.read_bytes(), original)
        for value in (b"", b"x" * 31, b"x" + b" " * 60 + b"z"):
            self.key.write_bytes(value)
            with self.assertRaises(DiscoveryReportError):
                self.sign()

    def test_round_trip_and_exact_signature(self):
        self.assertIsNone(self.report["approval"])
        self.assertEqual(self.verify(), self.signed)
        self.assertEqual(self.gate(), self.signed)
        self.assertEqual(self.report["remote_code"]["python_files"], [{
            "rel_path": "module/custom.py", "sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(),
            "size_bytes": self.source.stat().st_size,
        }])
        body = dict(self.report)
        del body["approval"]
        payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        digest = hashlib.sha256(payload).hexdigest()
        message = (f"utq.discovery.v1\n{digest}\n{body['checkpoint_fingerprint_sha256']}\n"
                   "alex\n2026-12-28T00:00:00Z\n1\n").encode()
        key = self.key.read_bytes().strip()
        self.assertEqual(self.signed["approval"]["signature"], hmac.new(key, message, hashlib.sha256).hexdigest())
        self.assertEqual(self.signed["approval"]["key_fingerprint"], hashlib.sha256(key).hexdigest()[:16])

    def test_changed_or_deleted_checkpoint_inputs(self):
        for path in (self.config, self.params, self.source, self.shard):
            old = path.read_bytes()
            with self.subTest(path=path.name):
                if path == self.shard:
                    edited = old.replace(b"256", b"512")
                elif path == self.source:
                    edited = old.replace(b"1", b"2")
                else:
                    edited = old + b" "
                path.write_bytes(edited)
                with self.assertRaises(DiscoveryReportError):
                    self.verify()
                path.unlink()
                with self.assertRaises(DiscoveryReportError):
                    self.verify()
                path.write_bytes(old)
        (self.model / "extra.py").write_bytes(b"")
        with self.assertRaises(DiscoveryReportError):
            self.verify()

    def test_live_report_cannot_be_replaced_by_signed_stale_decisions(self):
        self.signed["tensors"][0]["decision"] = "deny"
        self.save(self.signed)
        with self.assertRaisesRegex(DiscoveryReportError, "report digest"):
            self.verify()
        self.assertEqual(self.report["tensors"][0]["decision"], "quantize")
        self.report["tensors"][0]["decision"] = "deny"
        self.save(self.sign())
        with self.assertRaisesRegex(DiscoveryReportError, "live report"):
            self.verify()

    def test_approval_tampering(self):
        for field, value in (("operator", "sam"), ("approved_at", ""), ("allow_remote_code", 1),
                             ("scheme", "other"), ("signature", "0" * 64), ("key_fingerprint", None),
                             ("report_sha256", "bad"), ("extra", "value")):
            with self.subTest(field=field):
                doc = self.sign()
                doc["approval"][field] = value
                self.save(doc)
                with self.assertRaises(DiscoveryReportError):
                    self.verify()
        self.save(self.signed)
        self.key.write_bytes(b"x" * 32)
        with self.assertRaisesRegex(DiscoveryReportError, "key fingerprint"):
            self.verify()

    def test_unsigned_and_consent(self):
        self.save(self.report)
        with self.assertRaises(DiscoveryReportError):
            self.verify(require=False)
        self.save(self.sign(False))
        self.verify(require=False)
        with self.assertRaisesRegex(CliUsageError, "approve-remote-code"):
            self.gate()
        for operator in ("", "   ", "a\nb"):
            with self.assertRaises(DiscoveryReportError):
                self.sign(operator=operator)
        self.report["errors"].append("invalid")
        with self.assertRaises(DiscoveryReportError):
            self.sign()

    def test_duplicate_json_keys_and_bad_schema(self):
        self.save(dict(self.signed, schema_version="unknown"))
        with self.assertRaises(DiscoveryReportError):
            self.verify()
        self.report_path.write_text('{"scope":"auto",' + json.dumps(self.signed)[1:], encoding="utf-8")
        with self.assertRaisesRegex(DiscoveryReportError, "Duplicate JSON"):
            self.verify()
        self.config.write_text('{"a":1,"a":2}', encoding="utf-8")
        with self.assertRaisesRegex(DiscoveryReportError, "Duplicate JSON"):
            build_discovery_report(self.model)

    @unittest.skipIf(os.name == "nt", "symlink permissions vary on Windows")
    def test_escaping_python_sources_and_key_links(self):
        external = self.root / "external"
        external.mkdir()
        source = external / "other.py"
        source.write_bytes(b"")
        for target in (external, source):
            link = self.model / target.name
            link.symlink_to(target)
            with self.assertRaises(DiscoveryReportError):
                build_discovery_report(self.model)
            link.unlink()
        link = self.root / "secret"
        link.symlink_to(self.key)
        with self.assertRaises(DiscoveryReportError):
            verify_discovery_report(self.report_path, model_dir=self.model, key_file=link)

    def test_cross_repository_auto_map_is_not_local_approval(self):
        tokenizer = self.model / "tokenizer_config.json"
        tokenizer.write_bytes(b'{"auto_map":{"AutoTokenizer":[null,"org/repo--tokenizer.Custom"]}}')
        self.report = build_discovery_report(self.model)
        self.assertTrue(self.report["errors"])
        with self.assertRaises(DiscoveryReportError):
            self.sign()
        with self.assertRaises(CliUsageError):
            self.gate()

    def test_local_primary_and_secondary(self):
        with self.assertRaisesRegex(CliUsageError, "local directory"):
            verify_remote_code_approval(
                primary_model_spec="org/absent", report_path=self.report_path, key_file=self.key
            )
        with self.assertRaisesRegex(CliUsageError, "local directory"):
            self.gate("org/absent")
        second = self.root / "local-model"
        second.mkdir()
        self.gate(None, "", self.model, second)
        (second / "params.json").write_text('{"text_config":{"auto_map":{"AutoModel":"a.B"}}}', encoding="utf-8")
        with self.assertRaisesRegex(CliUsageError, "Secondary"):
            self.gate(second)

    def commands(self, secondary=None):
        model = str(self.model)
        other = str(secondary or self.model)
        return [
            ["convert", model, "-b", "4", "--dry-run", "-o", "out"],
            ["calibrate", "-m", model, "--corpus", "data", "--target", "4=out"],
            ["eval", other, "--teacher", model, "--wikitext", "wiki"],
            ["tune", "run", other, "--base-model", model, "-o", "out", "--corpus", "data"],
            ["trace-router", model, "--prompts", "data", "-o", "out"],
            ["mlx", "generate", model, "-p", "hello"],
            ["mlx", "serve", "-m", model],
        ]

    def dispatch(self, argv, flags, expected):
        def boundary(**kwargs):
            verify_remote_code_approval(**kwargs)
            raise PassedGate

        def guard(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "mlx", "transformers", "numpy", "safetensors", "mlx_lm"}:
                self.fail(f"Premature import: {name}")
            return original(name, *args, **kwargs)

        original = __import__
        args = cli.build_parser().parse_args([*argv, "--trust-remote-code", *flags])
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch("utq._cli_util.verify_remote_code_approval", side_effect=boundary))
            stack.enter_context(mock.patch("builtins.__import__", side_effect=guard))
            stack.enter_context(mock.patch("importlib.util.find_spec", side_effect=AssertionError("ML probe")))
            with self.assertRaises(expected):
                args.func(args)

    def test_all_seven_commands(self):
        flags = ["--discovery-report", str(self.report_path), "--discovery-key-file", str(self.key)]
        for argv in self.commands():
            with self.subTest(command=argv[:2]):
                self.dispatch(argv, [], CliUsageError)
                self.dispatch(argv, flags[:2], CliUsageError)
                self.dispatch(argv, flags[2:], CliUsageError)
                self.save(self.report)
                self.dispatch(argv, flags, CliUsageError)
                self.save(self.signed)
                self.dispatch(argv, flags, PassedGate)

    def test_secondary_tampering_eval_and_tune(self):
        flags = ["--discovery-report", str(self.report_path), "--discovery-key-file", str(self.key)]
        second = self.root / "second"
        shutil.copytree(self.model, second)
        (second / "model.safetensors").unlink()
        for argv in self.commands(second)[2:4]:
            source = second / "module" / "custom.py"
            source.write_bytes(self.source.read_bytes())
            self.dispatch(argv, flags, PassedGate)
            source.write_bytes(b"raise AssertionError(2)\n")
            self.dispatch(argv, flags, CliUsageError)

    def test_discover_cli_json(self):
        def run(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main(["discover", *map(str, argv), "--json"])
            self.assertEqual(rc, 0, out.getvalue())
            return json.loads(out.getvalue())

        key = self.root / "new.key"
        self.assertTrue(run("--init-key", key)["ok"])
        signed = run(self.model, "--operator", "alex", "--sign-key-file", key, "--approve-remote-code",
                     "--scope", "dense", "-o", self.report_path)
        self.assertEqual(signed["scope"], "dense")
        self.assertEqual(run(self.model, "--verify-report", self.report_path, "--verify-key-file", key), signed)

    def test_stdlib_only(self):
        source = """
import sys
sys.path.insert(0, 'python')
import utq.discover, utq.cli
utq.discover.verify_remote_code_approval(primary_model_spec=sys.argv[1], report_path=sys.argv[2], key_file=sys.argv[3])
assert not {'torch', 'numpy', 'transformers', 'safetensors', 'mlx', 'mlx_lm'}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, "-S", "-B", "-c", source, self.model, self.report_path, self.key],
                       cwd=ROOT, check=True)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_private_key_required_on_every_read(self):
        for mode in (0o644, 0o620, 0o601):
            with self.subTest(mode=mode):
                self.key.chmod(mode)
                for read in (self.verify, self.sign):
                    with self.assertRaisesRegex(DiscoveryReportError, "chmod 600"):
                        read()
                with self.assertRaisesRegex(CliUsageError, "chmod 600"):
                    self.gate()

    @unittest.skipUnless(os.name == "posix", "POSIX symlinks and FIFOs")
    def test_read_errors_and_non_regular_code(self):
        for path in (self.key, self.report_path):
            original = path.rename(path.with_suffix(".real"))
            path.symlink_to(original)
            with self.assertRaisesRegex(DiscoveryReportError, "Cannot read") as error:
                self.verify()
            self.assertNotIn("refusing to write", str(error.exception))
            path.unlink()
            original.rename(path)
        linked = self.model / "other.py"
        linked.symlink_to(self.source)
        with self.assertRaises(DiscoveryReportError):
            build_discovery_report(self.model)
        linked.unlink()
        os.mkfifo(linked)
        with self.assertRaises(DiscoveryReportError):
            build_discovery_report(self.model)
        linked.unlink()
        alias = self.model / "alias.bin"
        alias.symlink_to(self.source)
        for target in ("alias.bin", "../operator.key", "missing.bin", str(self.source)):
            self.config.write_text(json.dumps({"model_file": target}), encoding="utf-8")
            with self.subTest(target=target), self.assertRaises(DiscoveryReportError):
                build_discovery_report(self.model)

    def test_recursive_module_and_declared_file_digests(self):
        files = ["arch.pyc", "EVIL.PY", "w.pyw", "old.pyo", "module/ext.so", "n.PYD", "lib.dylib", "opaque"]
        for name in files:
            (self.model / name).write_bytes(b"original")
        self.config.write_text(json.dumps({
            "model_file": "arch.pyc", "text_config": {"model_file": ["w.pyw", "opaque"]},
            "vision_config": {"model_file": "lib.dylib"}, "audio_config": {"model_file": "n.PYD"},
        }), encoding="utf-8")
        self.report = build_discovery_report(self.model)
        self.save(self.sign())
        self.gate()
        remote = self.report["remote_code"]
        self.assertTrue(remote["required"])
        self.assertEqual(set(remote["model_files"]), {"arch.pyc", "w.pyw", "opaque", "lib.dylib", "n.PYD"})
        actual = {entry["rel_path"]: entry["sha256"] for entry in remote["python_files"]}
        for name in files:
            with self.subTest(name=name):
                self.assertEqual(actual[name], hashlib.sha256(b"original").hexdigest())
                path = self.model / name
                path.write_bytes(b"modified")
                self.assertNotEqual(build_discovery_report(self.model)["checkpoint_fingerprint_sha256"],
                                    self.report["checkpoint_fingerprint_sha256"])
                with self.assertRaises(CliUsageError):
                    self.gate()
                path.write_bytes(b"original")

    def test_code_selecting_configs_and_raw_bytes(self):
        (self.model / "base_weights").mkdir()
        for folder in (self.model, self.model / "base_weights"):
            for name in ("video_preprocessor_config", "tokenizer_config", "processor_config", "preprocessor_config",
                         "image_processor_config", "feature_extractor_config", "generation_config", "adapter_config",
                         "other", "config", "params"):
                path = folder / (name + ".json")
                if path.exists():
                    continue
                with self.subTest(path=path):
                    path.write_bytes(b'{"vision_config":{"auto_map":{"AutoProcessor":"custom.Processor"}}}')
                    with self.assertRaises(DiscoveryReportError):
                        self.verify()
                    fresh = build_discovery_report(self.model)
                    self.assertIn("custom.Processor", fresh["remote_code"]["auto_map"].values())
                    path.write_bytes(path.read_bytes() + b" ")
                    self.assertNotEqual(fresh["checkpoint_fingerprint_sha256"],
                                        build_discovery_report(self.model)["checkpoint_fingerprint_sha256"])
                    path.unlink()
        self.verify()

    def test_redirects_are_never_approved(self):
        bundled = self.model / "base_weights"
        bundled.mkdir()
        for path, field, value in (
            (self.model / "adapter_config.json", "base_model_name_or_path", "org/model"),
            (self.model / "generation_config.json", "custom_generate", "org/generator"),
            (bundled / "config.json", "auto_map", {"AutoModel": "org/model--arch.Model"}),
            (bundled / "extra.json", "custom_generate", "org/generator"),
            (self.model / "video_preprocessor_config.json", "auto_map", {"AutoProcessor": "org/p--m.Proc"}),
        ):
            with self.subTest(path=path):
                path.write_text(json.dumps({field: value}), encoding="utf-8")
                self.report = build_discovery_report(self.model)
                self.assertTrue(self.report["errors"])
                remote = self.report["remote_code"]
                self.assertTrue(remote["required"])
                self.assertIn("org/", json.dumps(remote))
                with self.assertRaises(DiscoveryReportError):
                    self.sign()
                with self.assertRaises(CliUsageError):
                    self.gate()
                path.unlink()

    def test_base_dir_and_environment_before_import(self):
        from utq._core.env import temporary_env

        flags = ["--discovery-report", str(self.report_path), "--discovery-key-file", str(self.key)]
        base = self.root / "base"
        base.mkdir()
        (base / "arch.py").write_bytes(b"unapproved")
        for argv in self.commands()[-2:]:
            for spec in (str(base), "org/not-downloaded"):
                self.dispatch([*argv, "--base-dir", spec], flags, CliUsageError)
        for spec in (str(base), "org/not-downloaded"):
            with temporary_env({"UTQ_BASE_MODEL_DIR": spec}):
                for argv in self.commands():
                    with self.subTest(command=argv[:2], spec=spec):
                        self.dispatch(argv, flags, CliUsageError)

    def test_only_code_free_overlay_can_use_base_approval(self):
        from utq._core.env import temporary_env

        flags = ["--discovery-report", str(self.report_path), "--discovery-key-file", str(self.key)]
        overlay = self.root / "overlay"
        overlay.mkdir()
        shutil.copy(self.shard, overlay)
        manifest = overlay / "utq_config.json"
        command = ["mlx", "generate", str(overlay), "-p", "hello", "--base-dir", str(self.model)]
        self.dispatch(command, flags, CliUsageError)
        manifest.write_bytes(b'{"packaging_mode":"overlay"}')
        self.dispatch(command, flags, PassedGate)
        with temporary_env({"UTQ_BASE_MODEL_DIR": str(self.model)}):
            self.dispatch(["eval", str(overlay), "--wikitext", "wiki"], flags, PassedGate)
        (overlay / "arch.py").write_bytes(b"unapproved")
        self.dispatch(command, flags, CliUsageError)
        (overlay / "arch.py").unlink()
        (overlay / "config.json").write_bytes(b'{"auto_map":{"AutoModel":"arch.Model"}}')
        self.dispatch(command, flags, CliUsageError)
        (overlay / "config.json").unlink()
        manifest.write_bytes(b'{"packaging_mode":"overlay","base_dir":"org/model"}')
        self.dispatch(command, flags, CliUsageError)

    def test_bundled_base_inventory_and_tampering(self):
        flags = ["--discovery-report", str(self.report_path), "--discovery-key-file", str(self.key)]
        base = self.model / "base_weights"
        base.mkdir()
        shutil.copy(self.shard, base)
        (self.model / "utq_config.json").write_bytes(b'{"packaging_mode":"overlay"}')
        (base / "config.json").write_bytes(b'{}')
        self.report = build_discovery_report(self.model)
        self.save(self.sign())
        self.gate()
        (base / "arch.py").write_bytes(b"unapproved")
        (base / "config.json").write_bytes(b'{"model_file":"arch.py"}')
        remote = build_discovery_report(self.model)["remote_code"]
        self.assertIn("base_weights/arch.py", remote["model_files"])
        self.assertIn("base_weights/arch.py", [item["rel_path"] for item in remote["python_files"]])
        for argv in self.commands():
            with self.subTest(command=argv[:2]):
                self.dispatch(argv, flags, CliUsageError)

    def test_mlx_server_startup_approval_pins_both_backends(self):
        from types import SimpleNamespace

        from utq.mlx import _vlm_server, server

        other = self.root / "other"
        other.mkdir()
        original_import = __import__
        original_load = mock.Mock()
        package = mock.Mock()
        package._require_mlx.return_value = (mock.Mock(), None)
        package.load.side_effect = PassedGate
        (self.model / "utq_config.json").write_bytes(b'{"packaging_mode":"complete"}')

        class Provider:
            def __init__(self, args):
                self.cli_args = args
                self.pipeline_group = self.tensor_group = None
                self._tokenizer_config = {}

            def reset(self):
                pass

            _load = original_load

        def exercise(load):
            for spec in (str(other), "org/unapproved"):
                with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "startup model"):
                    load(spec)
            with self.assertRaisesRegex(ValueError, "adapter"):
                load(str(self.model), adapter_path=str(other))
            original_load.assert_not_called()
            package.load.assert_not_called()
            for spec in (None, "default_model", str(self.model), str(self.model.resolve())):
                with self.assertRaises(PassedGate):
                    load(spec)
                self.assertEqual(package.load.call_args.args[0], self.model)
                self.assertIs(package.load.call_args.kwargs["trust_remote_code"], True)
            self.assertEqual(package.load.call_count, 4)
            package.load.reset_mock()

        def serve_lm(host, port, provider):
            with self.assertRaisesRegex(ValueError, "draft"):
                provider._load(str(self.model), draft_model_path=str(other))
            exercise(provider._load)

        lm = SimpleNamespace(ModelProvider=Provider, run=serve_lm)
        vision = SimpleNamespace(load=original_load, app=object())
        modules = {
            "mlx_lm": SimpleNamespace(server=lm),
            "mlx_lm.models.cache": SimpleNamespace(make_prompt_cache=mock.Mock()),
            "mlx_lm.processors": SimpleNamespace(load_processor=mock.Mock()),
            "mlx_lm.utils": SimpleNamespace(maybe_set_recommended_wired_limit=mock.Mock()),
            "mlx_vlm": SimpleNamespace(server=vision, utils=mock.Mock()),
            "uvicorn": SimpleNamespace(run=lambda *a, **kw: exercise(vision.load)),
        }

        def fake_import(name, *args, **kwargs):
            if name in modules:
                return modules[name]
            return original_import(name, *args, **kwargs)

        for backend in ("mlx_lm", "mlx_vlm"):
            args = cli.build_parser().parse_args([
                "mlx", "serve", str(self.model) + "/.", "--backend", backend, "--trust-remote-code",
                "--discovery-report", str(self.report_path), "--discovery-key-file", str(self.key),
            ])
            with self.subTest(backend=backend), contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(server, "_pkg", return_value=package))
                stack.enter_context(mock.patch.object(_vlm_server, "_pkg", return_value=package))
                stack.enter_context(mock.patch.object(_vlm_server, "_server_module", return_value=None))
                stack.enter_context(mock.patch("builtins.__import__", side_effect=fake_import))
                self.assertEqual(args.func(args), 0)
            self.assertIs(vision.load, original_load)

    def test_relative_model_cache_key(self):
        from types import SimpleNamespace

        from utq.mlx import server

        upstream = mock.Mock()

        class Provider:
            is_distributed = False
            pipeline_group = tensor_group = model_key = None
            _tokenizer_config = {}

            def __init__(self, args):
                self.cli_args = args

            def reset(self):
                self.model_key = None

            def _load(self, model, adapter, draft):
                self.model = upstream(model)
                self.model_key = (model, adapter, draft)

            def load(self, model):
                if self.model_key != (model, None, None):
                    self._load(model)
                return self.model

        package = mock.Mock()
        package._require_mlx.return_value = (mock.Mock(), None)
        package.load.return_value = object(), mock.Mock(), {}

        def serve(host, port, provider):
            for _ in range(4):
                self.assertIs(provider.load("./model"), expected)

        modules = {
            "mlx_lm": SimpleNamespace(server=SimpleNamespace(ModelProvider=Provider, run=serve)),
            "mlx_lm.models.cache": SimpleNamespace(make_prompt_cache=lambda model: []),
            "mlx_lm.processors": SimpleNamespace(load_processor=mock.Mock()),
            "mlx_lm.utils": SimpleNamespace(maybe_set_recommended_wired_limit=mock.Mock()),
        }
        self.model = self.model.rename(self.root / "model")
        (self.model / "utq_config.json").write_bytes(b'{"packaging_mode":"complete"}')
        self.report = build_discovery_report(self.model)
        self.save(self.sign())
        args = cli.build_parser().parse_args([
            "mlx", "serve", "./model", "--backend", "mlx_lm", "--trust-remote-code",
            "--discovery-report", str(self.report_path), "--discovery-key-file", str(self.key),
        ])
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        with mock.patch.dict(sys.modules, modules), mock.patch.object(server, "_pkg", return_value=package):
            expected = package.load.return_value[0]
            self.assertEqual(args.func(args), 0)
            (self.model / "utq_config.json").unlink()
            expected = upstream.return_value
            self.assertEqual(args.func(args), 0)
        package.load.assert_called_once()
        self.assertEqual(package.load.call_args.args[0], self.model)
        upstream.assert_called_once_with(str(self.model))

    def test_vlm_loader_policy_and_cleanup(self):
        from types import SimpleNamespace

        from utq.mlx.vlm import run_mlx_vlm_server

        calls = []

        def original_model(
            model_path, lazy=False, sharding_group=None, progress_callback=None, trust_remote_code=False
        ):
            calls.append((model_path, trust_remote_code))

        def original_load(path, adapter_path=None, **kwargs):
            calls.append((path, kwargs["trust_remote_code"]))

        def drafter(*args):
            self.fail("Unexpected drafter load")

        def module():
            return SimpleNamespace(load=original_load, load_local_drafter=drafter)

        server, generation, app, extra = module(), module(), module(), module()
        server.app = object()
        server.update_runtime_settings = mock.Mock()
        utils = SimpleNamespace(load=original_load, load_model=original_model)
        vlm = SimpleNamespace(server=server, utils=utils, load=original_load)
        args = SimpleNamespace(host="127.0.0.1", log_level="INFO", prefill_step_size=256, trust_remote_code=True)
        other = self.root / "other"
        other.mkdir()

        def run(*args_, **kw):
            self.assertEqual(os.environ["MLX_TRUST_REMOTE_CODE"], "false")
            server.update_runtime_settings.assert_called_once_with(trust_remote_code=False, prefill_step_size=256)
            if args.trust_remote_code:
                self.assertEqual(os.environ["MLX_VLM_DRAFT_MODEL"], "")
                for mod in (server, generation, app, extra):
                    with self.assertRaisesRegex(ValueError, "Speculative drafter loading is disabled"):
                        mod.load_local_drafter(None, str(other), None, None)
                for load in (vlm.load, server.load, generation.load, app.load, utils.load, utils.load_model):
                    for path in (str(other), "org/repo"):
                        with self.assertRaisesRegex(ValueError, "startup model"):
                            load(path, trust_remote_code=False)
                    with self.assertRaisesRegex(ValueError, "adapter"):
                        load(str(self.model), adapter_path=str(other))
                    load(str(self.model), trust_remote_code=False)
                    self.assertEqual(calls.pop(), (self.model if load is utils.load_model else str(self.model), True))
            else:
                self.assertIs(generation.load_local_drafter, drafter)
                for load in (utils.load, utils.load_model):
                    with self.assertRaisesRegex(ValueError, "startup approval"):
                        load(str(self.model), trust_remote_code=True)
                with self.assertRaisesRegex(ValueError, "startup approval"):
                    utils.load_model(self.model, False, None, None, True)
            self.assertEqual(calls, [])
            raise PassedGate

        modules = {
            "mlx_vlm": vlm, "mlx_vlm.utils": utils, "mlx_vlm.server": server,
            "mlx_vlm.server.generation": generation, "mlx_vlm.server.app": app, "mlx_vlm.server.extra": extra,
            "mlx_vlm.server.runtime": SimpleNamespace(), "mlx_vlm.server.runtime_config": SimpleNamespace(),
            "uvicorn": SimpleNamespace(run=run),
        }
        inherited = {"MLX_TRUST_REMOTE_CODE": "true", "MLX_VLM_DRAFT_MODEL": str(other)}
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, inherited):
            for trust in (True, False):
                args.trust_remote_code = trust
                server.update_runtime_settings.reset_mock()
                with self.assertRaises(PassedGate):
                    run_mlx_vlm_server(args, model_ref=str(self.model), port=8080)
                for key, value in inherited.items():
                    self.assertEqual(os.environ[key], value)
                for mod in (vlm, utils, server, generation, app):
                    self.assertIs(mod.load, original_load)
                self.assertIs(utils.load_model, original_model)
                for mod in (server, generation, app, extra):
                    self.assertIs(mod.load_local_drafter, drafter)

    def test_installed_vlm_decision_and_settings_routes(self):
        import importlib
        import importlib.util
        from types import SimpleNamespace

        if importlib.util.find_spec("mlx_vlm") is None:
            self.skipTest("mlx-vlm is optional")

        import uvicorn
        from fastapi import HTTPException
        from mlx_vlm import utils
        from mlx_vlm.server import generation
        from mlx_vlm.server.runtime import runtime

        from utq.mlx.vlm import run_mlx_vlm_server

        app = importlib.import_module("mlx_vlm.server.app")
        args = SimpleNamespace(host="127.0.0.1", log_level="INFO", prefill_step_size=256, trust_remote_code=True)
        other = self.root / "unapproved"
        other.mkdir()
        originals = (utils.load, utils.load_model, generation.load, generation.load_local_drafter,
                     app.load_local_drafter, app._draft_generator_options, runtime.config)

        def run(*args_, **kwargs):
            self.assertFalse(generation.get_trust_remote_code())
            self.assertEqual(os.environ["MLX_VLM_DRAFT_MODEL"], "")
            self.assertIsNone(runtime.config.draft_model)
            self.assertIsNone(app._draft_generator_options(None)["draft_loader"])
            for load in (utils.load, utils.load_model, generation.load):
                with self.assertRaisesRegex(ValueError, "startup model"):
                    load(str(other))
            with self.assertRaises(HTTPException) as error:
                app.get_cached_model(str(other), None, model_kind="decision")
            self.assertEqual(error.exception.status_code, 400)
            self.assertIn("startup model", error.exception.detail)
            runtime.config.apply_changes({"draft_model": str(other)}, op="set")
            options = app._draft_generator_options(None)
            self.assertEqual(options["draft_model_path"], str(other))
            for load in (generation.load_local_drafter, app.load_local_drafter, options["draft_loader"]):
                with self.assertRaisesRegex(ValueError, "Speculative drafter loading is disabled"):
                    load(None, str(other), None, None)

        with mock.patch.dict(os.environ, {"MLX_VLM_DRAFT_MODEL": str(other)}), mock.patch.object(
            uvicorn, "run", side_effect=run
        ) as serve:
            self.assertEqual(run_mlx_vlm_server(args, model_ref=str(self.model), port=8080), 0)
            serve.assert_called_once()
        self.assertEqual(originals, (utils.load, utils.load_model, generation.load, generation.load_local_drafter,
                                     app.load_local_drafter, app._draft_generator_options, runtime.config))
