# SPDX-License-Identifier: Apache-2.0
"""Offline TOML parser, configuration precedence and single-target plan integration."""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from test_utq_cli import (
    _make_base_checkpoint,
    _run_cli_inproc,
    _write_synthetic_shard,
    checkpoint_fingerprint,
    TensorWriteSpec,
    write_aligned_safetensors_streaming,
)
from utq.cli import build_parser
from utq.cli._toml import _parse_toml_stdlib, dumps_toml, loads_toml, write_toml_atomic
from utq.cli.plan_replay import build_resolved_convert_plan
from utq.cli.toml_config import (
    expand_toml_config_argv,
    load_plan_file,
    materialize_json_plan_path,
    write_plan_file,
)

if sys.version_info >= (3, 11):
    import tomllib


class TomlCodec(unittest.TestCase):
    def test_fallback(self):
        documents = [
            r'''# comment
"table" . 'with.dots' = "hash # \b\t\n\f\r\"\\ \u00e9\U0001f682" # comment
"quoted \"key\"" = 'C:\raw\text'
[layers.0.projections."self_attn.q_proj"]
bpw_x2 = 7
''',
            '''multi = """
line \\
  two # literal
next"""
other = \'\'\'
text with "quotes" and \\n
\'\'\'
''',
            '''a = [0, -1, +2, 1_000, 0xA_B, 0o7_7, 0b1_0, # comment
  -1.20e-4, +3E5, 1_000.2_3e1_0, true, false, "z",
  {a.b=1, a.c=2, inner={nested=[3, 4]}}, [1,2,], ]
''',
            '''[[fruits]]
name = "apple"
[fruits.physical]
color = "red"
[[fruits.varieties]]
name = "red delicious"
[[fruits.varieties]]
name = "granny smith"
[[fruits]]
name = "banana"
[fruits.physical]
color = "yellow"
''',
            "[a.b.c]\r\nn = 1\r\n[a]\r\nlabel = 'top'\r\n",
            '''a = 2026-12-26
b = 08:09:10.1234
c = 2026-12-26T23:59:59.123456789Z
d = 2026-12-26 10:01:02-08:00
''',
            'x = """a""""\ny = """b"""""\n',
        ]
        for src in documents:
            with self.subTest(src=src):
                result = _parse_toml_stdlib(src)
                if sys.version_info >= (3, 11):
                    self.assertEqual(result, tomllib.loads(src))
                self.assertEqual(result, loads_toml(src))
        numbers = _parse_toml_stdlib("a=[inf,+inf,-inf,nan,-nan,+nan]")["a"]
        self.assertEqual(numbers[:3], [math.inf, math.inf, -math.inf])
        self.assertTrue(all(map(math.isnan, numbers[3:])))

    def test_malformed(self):
        for src in (
            "a=1\na=2", 'a=1\n"a"=2', "a.b=1\n[a]", "a.b=1\na.b=2", "[a]\n[a]",
            "a=1\n[a.b]", "a={b=1}\na.c=2", "a=[]\n[[a]]", "[[a]]\n[a]", "[a]\n[[a]]",
            "a = { k=1, k=2 }", "a = { k=1, }", "a = { k=1,\n b=2 }", "[a..b]", "[a.]",
            "a=[1 2]", "a=[1,,2]", "a=[\n", "a='broken", 'a="bad\nline"', 'a="""broken',
            r'a="\x20"', r'a="\uD800"', r'a="\U00110000"', r'a="\uZZZZ"', r'a="\/"',
            "a=01", "a=1_", "a=0b2", "a=1._0", "a=1.", "a=.1", "a=+0xA", "a=1e",
            "a=truex", "a=TRUE", "a=null", "a=1 b=2", "a=2026-02-30", "# \x00", "a=1\rb=2",
        ):
            with self.subTest(src=src):
                with self.assertRaisesRegex(ValueError, r"line [0-9]+"):
                    _parse_toml_stdlib(src)
                if sys.version_info >= (3, 11):
                    with self.assertRaises(ValueError):
                        tomllib.loads(src)

    def test_stable_serialization(self):
        data = {"x.y": {"'": "é\n🚂\x7f", "omit": None}, "n": [1, False, {"a": 2}], "empty": {}}
        expected = {"x.y": {"'": "é\n🚂\x7f"}, "n": data["n"], "empty": {}}
        src = dumps_toml(data)
        self.assertEqual(src, dumps_toml(dict(reversed(list(data.items())))))
        self.assertEqual(loads_toml(src), expected)
        self.assertEqual(_parse_toml_stdlib(src), expected)
        for bad in (float("inf"), float("-inf"), float("nan"), [None], [[None]]):
            with self.assertRaises(ValueError):
                dumps_toml({"a": bad})

    def test_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            dest = pathlib.Path(td) / "job.toml"
            write_toml_atomic(dest, {"a": 1})
            with mock.patch("os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                write_toml_atomic(dest, {"a": 2})
            self.assertEqual(list(dest.parent.iterdir()), [dest])
            self.assertEqual(loads_toml(dest.read_text()), {"a": 1})


class ConfigCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.job = self.root / "job.toml"
        self.out = self.root / "out"
        self.plan = self.root / "plan.ToML"
        self.model = self.root / "demo_model"
        self.parser = build_parser()

    def parse(self, *argv):
        expanded = expand_toml_config_argv(list(map(str, argv)), self.parser)
        return self.parser.parse_args(expanded)

    def run_json(self, *args, rc=0):
        code, out, err = _run_cli_inproc([*map(str, args), "--json"])
        self.assertEqual((code, err), (rc, ""), (args, out, err))
        result = json.loads(out)
        if rc == 2:
            self.assertEqual(result["code"], "ERR_INVALID_ARGS")
        return result

    def make_model(self):
        _make_base_checkpoint(self.model)
        cfg = self.model / "config.json"
        settings = json.loads(cfg.read_text())
        settings.update(num_attention_heads=4, num_key_value_heads=4, head_dim=32, vocab_size=32)
        cfg.write_text(json.dumps(settings), encoding="utf-8")
        keys = [f"model.layers.0.self_attn.{q}_proj.weight" for q in "qkv"]
        keys.extend(["model.embed_tokens.weight", "lm_head.weight"])
        write_aligned_safetensors_streaming(self.model / "model.safetensors", [
            TensorWriteSpec(key, "BF16", [32, 128], bytes(32 * 128 * 2)) for key in keys
        ])


class ConfigLaunching(ConfigCase):
    def test_job_and_explicit_cli(self):
        self.make_model()
        write_toml_atomic(self.job, dict(command="convert", model=str(self.model), output="ignored",
                                         bpw=3, dataset="mix", max_docs=5, deterministic=True))
        out = self.run_json("--config", self.job, "-o", self.out, "--dry-run", "--max-docs=2", "-b4")
        self.assertTrue(out["dry_run"])
        self.assertTrue(out["deterministic"])
        self.assertEqual(out["max_docs"], 2)
        self.assertEqual(out["bpw_spec"], "4")
        self.assertEqual(out["out_dir"], str(self.out))
        self.assertFalse(self.out.exists())

    def test_shared_config(self):
        self.make_model()
        write_toml_atomic(self.job, {
            "plan": {"model": str(self.model), "target_bpw": 2.5, "output": str(self.plan)},
            "convert": {"model": str(self.model), "output": str(self.out), "plan": str(self.plan)},
            "quantize": {"model": "org/Model", "bpw": 3, "output": "./out", "gpus": [0, 1]},
            "index": {"tune": {"source": ["low", "high"], "base_dir": "base", "corpus": "test.jsonl",
                                "target_gib": 12, "hard_vram_cap_gib": 12}},
        })
        self.run_json("plan", "--config", self.job)
        self.assertTrue(self.run_json("convert", f"--config={self.job}", "--dry-run")["dry_run"])
        args = self.parse("quantize", "--config", self.job)
        self.assertEqual((args.model_pos, args.output, args.gpus), ("org/Model", "./out", "0,1"))
        args = self.parse("index", "tune", "--config", self.job, "--index", "i.json")
        self.assertIsNone(args.source)
        self.assertEqual(args.index, pathlib.Path("i.json"))

    def test_options_and_groups(self):
        write_toml_atomic(self.job, dict(command="convert", model="org/Model", output="./out",
                                         device_memory_gib=16, tensor_parallel_size=2, dataset="mix",
                                         mix_corpus=["a", "b"], gpus=[0, 1], quiet=True))
        args = self.parse("--config", self.job)
        self.assertEqual((args.mix_corpus, args.gpus), (["a", "b"], "0,1"))
        args = self.parse("--color", "never", "--config", self.job, "-m", "other", "-oout", "-tp", "4",
                          "--corpus", "c", "--mix-corpus", "d", "--gpus=2", "--target-bpw", "3.5")
        self.assertIsNone(args.model_pos)
        self.assertIsNone(args.device_memory_gib)
        self.assertIsNone(args.dataset)
        self.assertEqual((args.model_dir, args.output, args.tensor_parallel_size), ("other", "out", 4))
        self.assertEqual((args.mix_corpus, args.gpus, args.corpus), (["d"], "2", "c"))
        self.assertEqual((args.target_bpw, args.color, args.quiet), (3.5, "never", True))
        self.assertEqual(self.parse("--config", self.job, "alt").model_pos, "alt")
        self.job.write_text('model_dir="org/Model"\nbpw=3\n', encoding="utf-8")
        args = self.parse("convert", "--config", self.job, "--", "alt")
        self.assertEqual((args.model_dir, args.model_pos), (None, "alt"))

    def test_nested_commands(self):
        for command in ("index tune", ["index", "tune"]):
            write_toml_atomic(self.job, {"command": command, "index tune": {
                "source": ["one", "two"], "base-dir": "base", "xval": "dev.jsonl",
                "target_gib": 5, "hard_vram_cap_gib": 6, "dry_run": True,
            }})
            ns = self.parse("--config", self.job, "--source", "alt", "--source", "more")
            self.assertEqual(ns.source, [pathlib.Path("alt"), pathlib.Path("more")])
            self.assertTrue(ns.dry_run)
        write_toml_atomic(self.job, {"command": "tune run", "checkpoint": "old", "base_model": "b",
                                     "output": "dst", "layer_error_weighted": False, "compressed_resident": True})
        ns = self.parse("--config", self.job, "new", "--no-compressed-resident")
        self.assertEqual(ns.checkpoint, "new")
        self.assertFalse(ns.layer_error_weighted)
        self.assertFalse(ns.compressed_resident)
        self.assertTrue(self.parse("--config", self.job, "--layer-error-weighted").layer_error_weighted)

    def test_passthrough(self):
        for args in (["omlx", "serve", "--config", "other.toml", "--config=x"],
                     ["omlx", "--quiet", "serve", "--config=other.toml"],
                     ["verify", "--", "--config", "other.toml"]):
            self.assertEqual(expand_toml_config_argv(args, self.parser), args)
        with mock.patch("utq.mlx.omlx.serve", return_value=0) as run:
            self.assertEqual(_run_cli_inproc(["omlx", "serve", "--config", "other.toml"])[0], 0)
            self.assertEqual(run.call_args.args[0].arguments, ["--config", "other.toml"])

    def test_errors(self):
        self.assertEqual(_run_cli_inproc([])[0], 2)
        self.run_json("plan", "./no-source", rc=2)
        self.run_json("plan", "--index", "./no-index", rc=2)
        for args in (("--config",), ("--config=",), ("--config", self.job),
                     ("--config", self.job, f"--config={self.job}")):
            self.run_json(*args, rc=2)
        for bad in ('[convert]\nbpw=3', 'command="mistake"', 'command=["index"]', 'command=3',
                    'command="convert"\n[missing]', 'command="convert"\n[index.typo]',
                    'command="convert"\n[convert]\nbpw=3\ntyop=true', 'command="plan"\nconfig="x"',
                    '[plan]\nconfig="other"', 'command="plan"\n[convert]\nconfig="x"',
                    'schema_version="utq.plan.v1"\n[layers]', 'command="plan"\nmodel="x"',
                    'command="convert"\ndry_run=1', 'bpw=[', 'bpw=3\nbpw=4'):
            with self.subTest(bad=bad):
                self.job.write_text(bad, encoding="utf-8")
                self.run_json("--config", self.job, rc=2)
        self.job.write_text('[plan]\nunknown=true', encoding="utf-8")
        self.run_json("plan", "--config", self.job, rc=2)
        for bad in ('command="convert"\nmax-docs=4\nmax_docs=8',
                    'command="convert"\n[convert]\nmax-docs=4\nmax_docs=8'):
            with self.subTest(bad=bad):
                self.job.write_text(bad, encoding="utf-8")
                err = self.run_json("--config", self.job, rc=2)
                self.assertIn("duplicate normalized", err["error"])
        for bad in ('command="convert"\noutput=["a","b"]', 'command="convert"\ngpus=[]'):
            with self.subTest(bad=bad):
                self.job.write_text(bad, encoding="utf-8")
                self.run_json("--config", self.job, rc=2)

    def test_mixed_spelling_table_overrides_flat_defaults(self):
        self.job.write_text(
            'command="convert"\ndry-run=true\nallow-missing-license=true\n'
            '[convert]\nmodel="./m"\noutput="./o"\nbpw=3\ndry_run=false\nallow_missing_license=false\n',
            encoding="utf-8",
        )
        args = self.parse("--config", self.job)
        self.assertFalse(args.dry_run)
        self.assertFalse(args.allow_missing_license)

    def test_command_after_config_and_option_value_named_plan(self):
        self.job.write_text('command="convert"\nmodel="./m"\noutput="./o"\nbpw=3\ndry_run=true\n', encoding="utf-8")
        args = self.parse("--config", self.job, "convert", "--dry-run")
        self.assertEqual(args.cmd, "convert")
        self.assertEqual(args.model_pos, "./m")
        self.assertEqual(args.output, "./o")
        self.job.write_text('model="./m"\nbpw=3\ndry_run=true\n', encoding="utf-8")
        args = self.parse("--config", self.job, "convert", "--dry-run")
        self.assertEqual(args.cmd, "convert")
        args_opt = self.parse("--config", self.job, "convert", "-o", "plan")
        self.assertEqual(args_opt.cmd, "convert")
        self.assertEqual(args_opt.output, "plan")
        self.job.write_text(
            'index="./i.json"\nbase_dir="./b"\nxval="./x.jsonl"\ntarget_gib=1\nhard_vram_cap_gib=1\ndry_run=true\n',
            encoding="utf-8",
        )
        args_nested = self.parse("--config", self.job, "index", "tune", "--dry-run")
        self.assertEqual((args_nested.cmd, args_nested.index_cmd), ("index", "tune"))
        self.job.write_text('command="convert"\nmodel="./m"\nbpw=3\ndry_run=true\n', encoding="utf-8")
        args_val = self.parse("--config", self.job, "-o", "plan")
        self.assertEqual(args_val.cmd, "convert")
        self.assertEqual(args_val.output, "plan")


def _omit_none(value):
    if isinstance(value, dict):
        return {k: _omit_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return list(map(_omit_none, value))
    return value


class PlanFiles(ConfigCase):
    def setUp(self):
        super().setUp()
        self.make_model()

    def make_plan(self, *flags):
        result = self.run_json("plan", self.model, *flags, "-o", self.plan)
        expected = _omit_none(result)
        self.assertEqual(load_plan_file(self.plan), expected)
        self.assertEqual(_parse_toml_stdlib(self.plan.read_text(encoding="utf-8")), expected)
        self.assertEqual(loads_toml(dumps_toml(result)), expected)
        return expected

    def test_plan_round_trip(self):
        self.make_plan("--target-bpw", "2.5")
        data = self.make_plan("--target-bpw", "3", "--granularity", "projection")
        self.assertIn("model.layers.0.self_attn.q_proj", data["layers"]["0"]["projections"])
        data = self.make_plan("--target-gib", "1", "--embed-bpw", "4", "--lm-head-bpw", "4")
        self.assertEqual(set(data["aux_quant_adjustments"]), {"embed", "lm_head"})
        invalid = self.run_json("calibrate", self.model, "--dataset", "mix", "--target",
                                f"plan:{self.plan}={self.out}", rc=2)
        self.assertIn("auxiliary quantization", invalid["error"])
        data = self.make_plan("--device-memory-gib", "16")
        self.assertIn("memory_budget", data)
        self.assertEqual(self.run_json("--config", self.plan, self.model, "-o", self.out, "--dry-run")["memory_budget"],
                         data["memory_budget"])

    def test_replay(self):
        data = self.make_plan("--target-bpw", "2.5")
        direct = self.run_json("convert", self.model, "--plan", self.plan, "-o", self.out, "--dry-run")
        root = self.run_json("--config", self.plan, self.model, "-o", self.out, "--dry-run")
        self.assertTrue(direct["plan_summary"])
        self.assertEqual(direct["plan_summary"], root["plan_summary"])
        saved = build_resolved_convert_plan(
            base_plan=data, args={"max_docs": 7, "deterministic": True}, ctx={"model_dir": self.model},
            finalize_res=None, out_dir=self.out,
        )
        saved.update(model=str(self.model), output=str(self.out), dataset="mix", gpus=[0], convert={"dry_run": True})
        write_plan_file(self.plan, saved)
        self.assertEqual(load_plan_file(self.plan), _omit_none(saved))
        out = self.run_json("--config", self.plan)
        self.assertEqual(out["max_docs"], 7)
        self.assertTrue(out["deterministic"])
        self.assertIn("max_docs", out["replayed_from_plan"])
        self.assertEqual(self.run_json("convert", "--config", self.plan, "--max-docs", 9)["max_docs"], 9)
        self.assertFalse(self.out.exists())

    def test_explicit_budget_or_plan(self):
        self.make_plan("--target-bpw", "2.5")
        for cmd in ("convert", "quantize", "finalize"):
            args = self.parse(cmd, "--config", self.plan, "path")
            self.assertEqual(args.plan, str(self.plan))
            args = self.parse(cmd, "--config", self.plan, "path", "--plan=other.json")
            self.assertEqual(args.plan, "other.json")
        for args in (["-b3"], ["--bpw", "4"], ["--device-memory-gib=16"], ["--target-bpw", "3"],
                     ["--target-gib", "1"], ["--tiers", "1,2"]):
            ns = self.parse("--config", self.plan, *args)
            self.assertIsNone(ns.plan)
        self.assertIsNone(self.parse("quantize", "--config", self.plan, "-b", "3").plan)

    def test_json_and_none_pass_through(self):
        source = self.root / "plan.json"
        data = self.make_plan("--target-bpw", "2.5")
        write_plan_file(source, data)
        self.assertEqual(load_plan_file(source), data)
        with mock.patch("tempfile.TemporaryDirectory", side_effect=AssertionError):
            for path in (None, source):
                with materialize_json_plan_path(path) as result:
                    self.assertIs(result, path)
        with self.assertRaises(RuntimeError):
            with materialize_json_plan_path(self.plan) as path:
                self.assertEqual(load_plan_file(path), data)
                raise RuntimeError("backend failed")
        self.assertFalse(path.parent.exists())

    def test_quantize_and_calibrate(self):
        data = self.make_plan("--target-bpw", "2.5")
        mirrors = []

        def check(path):
            self.assertEqual(path.name, "utq_plan.json")
            self.assertEqual(json.loads(path.read_text()), data)
            mirrors.append(path)

        def quantize(cfg):
            check(cfg.plan_path)
            return {"encoded_layers": 1}

        def calibrate(cfg):
            key, = cfg.out_dirs
            check(pathlib.Path(key.removeprefix("plan:")))
            self.out.mkdir(exist_ok=True)
            for meta in ("utq_config.json", "utq_quant_summary.json"):
                (self.out / meta).write_text(json.dumps({"rate_spec": key}), encoding="utf-8")
            return {key: {"encoded_layers": 1, "rate_spec": key}}

        from utq.cli import cmd_publish

        with mock.patch("utq.pipeline.quantize_model", side_effect=quantize), \
                mock.patch("utq.calibrate.run_calibration", side_effect=calibrate), \
                mock.patch("importlib.util.find_spec", return_value=object()):
            self.run_json("quantize", self.model, "-o", self.out, "--plan", self.plan)
            self.assertFalse(mirrors[0].exists())
            key = f"plan:{self.plan.name}"
            prev = pathlib.Path.cwd()
            try:
                import os
                os.chdir(self.root)
                result = self.run_json("calibrate", self.model, "--target", f"{key}={self.out}", "--dataset", "mix")
            finally:
                os.chdir(prev)
            self.assertIn(key, result)
            self.assertEqual(result[key]["rate_spec"], key)
        for meta in ("utq_config.json", "utq_quant_summary.json"):
            doc = json.loads((self.out / meta).read_text(encoding="utf-8"))
            self.assertEqual(doc["rate_spec"], key)
            self.assertNotIn("utq-plan-", doc["rate_spec"])
            cmd_publish._scan(doc, meta)
        self.assertEqual(len(mirrors), 2)
        self.assertFalse(mirrors[1].exists())

    def test_calibrate_partial_failure_restores_first_target(self):
        self.make_plan("--target-bpw", "2.5")
        out2 = self.root / "out2"
        plan2 = self.root / "plan2.ToML"
        plan2.write_text(self.plan.read_text(encoding="utf-8"), encoding="utf-8")

        out2.mkdir()
        corrupt = out2 / "utq_config.json"
        corrupt.write_text("{", encoding="utf-8")

        def calibrate_fail_second(cfg):
            keys = list(cfg.out_dirs)
            first_key = keys[0]
            self.out.mkdir(exist_ok=True)
            for meta in ("utq_config.json", "utq_quant_summary.json"):
                (self.out / meta).write_text(json.dumps({"rate_spec": first_key}), encoding="utf-8")
            raise RuntimeError("second target failed")

        from utq.cli import cmd_publish

        key1 = f"plan:{self.plan.name}"
        key2 = f"plan:{plan2.name}"
        prev = pathlib.Path.cwd()
        try:
            import os
            os.chdir(self.root)
            with mock.patch("utq.calibrate.run_calibration", side_effect=calibrate_fail_second), \
                    mock.patch("importlib.util.find_spec", return_value=object()):
                err = self.run_json(
                    "calibrate", self.model,
                    "--target", f"{key1}={self.out}",
                    "--target", f"{key2}={out2}",
                    "--dataset", "mix",
                    rc=1,
                )
        finally:
            os.chdir(prev)
        self.assertEqual(err["error"], "second target failed")
        self.assertEqual(corrupt.read_text(encoding="utf-8"), "{")
        from utq.cli.toml_config import restore_calibrate_plan_dirs

        with self.assertRaises(ValueError):
            restore_calibrate_plan_dirs({"mirror": key2}, {key2: out2})
        for meta in ("utq_config.json", "utq_quant_summary.json"):
            doc = json.loads((self.out / meta).read_text(encoding="utf-8"))
            self.assertEqual(doc["rate_spec"], key1)
            self.assertNotIn("utq-plan-", doc["rate_spec"])
            cmd_publish._scan(doc, meta)

    def test_plan_config_rejected_without_plan_flag_and_extensionless(self):
        self.make_plan("--target-bpw", "2.5")
        err_cal = self.run_json("calibrate", "--config", self.plan, self.model, "--dataset", "mix", rc=2)
        self.assertIn("--target plan:", err_cal["error"])
        self.run_json("plan", "--config", self.plan, self.model, "--target-bpw", "2.5", rc=2)
        self.run_json("doctor", "--config", self.plan, rc=2)
        extless = self.root / "planfile"
        extless.write_text(self.plan.read_text(encoding="utf-8"), encoding="utf-8")
        out = self.run_json("--config", extless, self.model, "-o", self.out, "--dry-run")
        self.assertTrue(out["plan_summary"])

    def test_mirror_error_replaces_temp_path(self):
        import errno

        self.make_plan("--target-bpw", "2.5")

        def fail_with_path(cfg):
            raise ValueError(f"Plan {cfg.plan_path} was generated for model 'other'")

        with mock.patch("utq.pipeline.quantize_model", side_effect=fail_with_path), \
                mock.patch("importlib.util.find_spec", return_value=object()):
            err = self.run_json("quantize", self.model, "-o", self.out, "--plan", self.plan, rc=1)
        self.assertIn(str(self.plan), err["error"])
        self.assertNotIn("utq-plan-", err["error"])
        with self.assertRaises(KeyError) as key_ctx:
            with materialize_json_plan_path(self.plan) as mirror:
                raise KeyError(f"plan:{mirror}")
        self.assertEqual(key_ctx.exception.args, (f"plan:{self.plan}",))
        with self.assertRaises(FileNotFoundError) as os_ctx:
            with materialize_json_plan_path(self.plan) as mirror:
                raise FileNotFoundError(errno.ENOENT, "No such file", str(mirror))
        self.assertEqual(os_ctx.exception.filename, str(self.plan))
        self.assertNotIn("utq-plan-", str(os_ctx.exception))

    def test_convert_cleans_mirror_on_backend_error(self):
        data = self.make_plan("--target-bpw", "2.5")
        hessians = self.root / "hessians"
        hessians.mkdir()
        mirrors = []

        def stop(cfg):
            mirrors.append(cfg.plan_path)
            self.assertEqual(cfg.plan_path.name, "utq_plan.json")
            self.assertEqual(load_plan_file(cfg.plan_path), data)
            raise RuntimeError("mock backend stopped")

        with mock.patch("utq.pipeline.quantize_model", side_effect=stop), \
                mock.patch("importlib.util.find_spec", return_value=object()):
            error = self.run_json("convert", self.model, "--plan", self.plan, "--hessian-dir", hessians,
                                  "-o", self.out, rc=1)
        self.assertEqual(error["error"], "mock backend stopped")
        self.assertFalse(mirrors[0].parent.exists())
        self.assertTrue(self.plan.is_file())

    def test_finalize(self):
        data = self.make_plan("--target-bpw", "2.5")
        self.out.mkdir()
        _write_synthetic_shard(self.out / "model-utq-L000.safetensors", rates=(5, 5, 5),
                               model_fingerprint=checkpoint_fingerprint(self.model))
        self.run_json("finalize", self.out, "--base-dir", self.model, "--mode", "overlay", "--plan", self.plan)
        config = json.loads((self.out / "utq_config.json").read_text())
        self.assertEqual(config["plan"], data)

    def test_invalid_plans(self):
        for text in ('schema_version="wrong"', 'schema_version="utq.plan.v1"\nlayers=[]',
                     'schema_version="utq.plan.v1"\n[layers]', "broken = ["):
            self.plan.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_plan_file(self.plan)
            self.run_json("convert", self.model, "--plan", self.plan, "--dry-run", rc=2)
            self.run_json("quantize", self.model, "--plan", self.plan, "-o", self.out, rc=2)
