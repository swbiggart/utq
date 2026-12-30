# SPDX-License-Identifier: Apache-2.0
"""Offline coverage for the CPU planning Space."""
from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import shlex
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "spaces" / "utq-plan"
if not (SPACE / "planner.py").is_file():
    raise unittest.SkipTest("spaces/utq-plan is not present in this distribution")
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from utq.cli import build_parser  # noqa: E402
from utq.cli._convert_helpers import _resolve_plan_model_and_scope  # noqa: E402
from utq.cli.cmd_convert import _validate_and_plan  # noqa: E402
from utq.cli.toml_config import expand_toml_config_argv, load_plan_file  # noqa: E402


def _module(name):
    spec = importlib.util.spec_from_file_location(name, SPACE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Spawned workers must be able to import the entry point by module name.
sys.path.insert(0, str(SPACE))
import planner  # noqa: E402

KEY = "model.layers.0.self_attn.o_proj.weight"
SHARD = "a.safetensors"
CONFIG = {"hidden_size": 128, "num_attention_heads": 2, "num_hidden_layers": 1}
INDEX = {"weight_map": {KEY: SHARD}}
HEADER = {KEY: {"dtype": "BF16", "shape": [128, 128], "data_offsets": [0, 32768]}}


def _headers(**kwargs):
    values = dict(source="headers", config_json=json.dumps(CONFIG), index_json=json.dumps(INDEX),
                  headers_json=json.dumps(HEADER), target_bpw=3)
    return planner.plan(**{**values, **kwargs})


class PlanSpace(unittest.TestCase):
    def test_references_are_offline_and_have_no_payload(self):
        planner._preset_plan.cache_clear()
        real = planner._run_worker
        roots = []

        def check(directory, options, deadline):
            root = Path(directory)
            roots.append(root)
            shard = (root / "model.safetensors").read_bytes()
            self.assertEqual(len(shard), 8 + struct.unpack("<Q", shard[:8])[0])
            index = json.loads((root / "model.safetensors.index.json").read_text())
            self.assertEqual(set(index["weight_map"]), set(json.loads(shard[8:])))
            self.assertGreater(index["metadata"]["total_size"], 10**10)
            self.assertTrue((root / "config.json").is_file())
            return real(directory, options, deadline)

        self.assertGreaterEqual(len(planner.PRESETS), 4)
        with mock.patch.object(planner, "_hub_metadata") as hub, mock.patch.object(
            planner, "_run_worker", side_effect=check
        ):
            for name, (layers, *_, experts, active) in planner.PRESETS.items():
                with self.subTest(name=name):
                    output = planner.plan(preset=name, target_bpw=3)
                    data = json.loads(output["json"])
                    self.assertEqual(data["schema_version"], "utq.plan.v1")
                    self.assertEqual(data["model_dir_name"], name)
                    self.assertEqual(len(data["layers"]), layers)
                    self.assertEqual(data["target_bpw"], 3)
                    self.assertEqual(data["granularity"], "layer")
                    self.assertGreater(data["estimated_resident_gib"], 0)
                    self.assertGreater(data["active_bytes_per_token"], 0)
                    breakdown = data["active_bytes_breakdown"]
                    self.assertEqual(breakdown["routed_active_estimated"], bool(experts))
                    if experts:
                        self.assertAlmostEqual(breakdown["routed_moe_active_bytes"],
                                               breakdown["routed_moe_bytes"] * active / experts)
                    for text in ("Resident", "KV reserve", "Active bytes/token", "dense quant", "| Layer |"):
                        self.assertIn(text, output["summary"])
                    self.assertNotIn(str(roots[-1]), output["json"])
                    self.assertFalse(roots[-1].parent.exists())
        hub.assert_not_called()

    def test_sdist_without_space_skips_on_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            tests = Path(tmp) / "tests"
            tests.mkdir()
            (tests / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
            check = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                                   cwd=tmp, capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn("spaces/utq-plan is not present in this distribution", check.stderr)
            self.assertIn("OK (skipped=1)", check.stderr)

    def test_dense_profile_bounds_and_replay(self):
        planner._preset_plan.cache_clear()
        for profile in ("quality", "balanced"):
            for budget in (dict(target_gib=32), dict(device_memory_gib=48), dict(targets="24,32,40")):
                with self.subTest(profile=profile, budget=budget):
                    args = dict(preset="Dense 70B", plan_profile=profile, **budget)
                    start = time.perf_counter()
                    result = planner.plan(**args)
                    self.assertLess(time.perf_counter() - start, 2)
                    with tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp) / args["preset"]
                        root.mkdir()
                        cfg, owners = planner._preset(root.name)
                        planner._write_checkpoint(root, cfg, planner._infer(cfg, owners))
                        key, value = next(iter(budget.items()))
                        command = [sys.executable, "-m", "utq", "plan", str(root), "--plan-profile", profile,
                                   "--granularity", "layer", "--" + key.replace("_", "-"), str(value), "--json"]
                        explicit = json.loads(subprocess.check_output(command, cwd=ROOT / "python"))
                    for label, item in result.get("exports", {"Plan": result}).items():
                        data = json.loads(item["json"])
                        self.assertEqual(data["granularity"], "layer")
                        self.assertEqual(data["experimental_profile"], profile)
                        self.assertEqual(len(data["layers"]), 80)
                        self.assertIn("Switched granularity to layer for hosted CPU responsiveness", item["summary"])
                        self.assertIn("first 64 rows", item["summary"])
                        expected = explicit.get("plans", {"Plan": explicit})[label]
                        self.assertEqual(data, expected)
                        self.assertEqual(item["toml"], planner.dumps_toml(expected))

    def test_projection_limits(self):
        with self.assertRaisesRegex(ValueError, "256 projections"):
            planner.plan(preset="Dense 70B", granularity="projection", target_bpw=3)
        with mock.patch.object(planner, "_hub_metadata") as fetch:
            with self.assertRaisesRegex(ValueError, "4 targets"):
                planner.plan(source="hub", repo_id="owner/repo", granularity="projection", targets="5,6,7,8,9")
            fetch.assert_not_called()
        result = planner.plan(targets="5,6,7,8,9", plan_profile="balanced")
        self.assertEqual(json.loads(result["json"])["granularity"], "layer")
        self.assertIn("Switched granularity", result["summary"])

    def test_worker_timeout_reaps_child_and_removes_files(self):
        children = set(multiprocessing.active_children())
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tempfile, "tempdir", tmp):
            start = time.perf_counter()
            with self.assertRaisesRegex(ValueError, "timed out"):
                planner.plan(preset="Dense 70B", plan_profile="quality", target_gib=32, _timeout_s=0.001)
            self.assertLess(time.perf_counter() - start, 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertFalse(set(multiprocessing.active_children()) - children)

    def test_preset_cache_is_bounded_and_isolated(self):
        planner._preset_plan.cache_clear()
        result = planner.plan(targets="5,6")
        original = result["exports"]["5GiB"]["json"]
        result["exports"]["5GiB"]["json"] = "modified"
        with mock.patch.object(planner, "_run_worker") as run:
            again = planner.plan(targets="5,6")
            run.assert_not_called()
        self.assertEqual(again["exports"]["5GiB"]["json"], original)
        info = planner._preset_plan.cache_info()
        self.assertEqual((info.hits, info.misses, info.maxsize), (1, 1, 128))

    def test_resident_budget_and_auxiliary_controls(self):
        output = planner.plan(target_gib=6, kv_gib=1, fixed_overhead_gib=0.5, min_bpw=2.5, max_bpw=5,
                              embed_bpw=3, lm_head_bpw=4, scope="dense", granularity="layer")
        data = json.loads(output["json"])
        self.assertEqual(data["budget_mode"], "target_gib")
        self.assertLessEqual(data["estimated_resident_gib"], 6)
        self.assertEqual(data["kv_reserve_gib"], 1)
        self.assertEqual(data["fixed_overhead_gib"], 0.5)
        self.assertTrue(all(2.5 <= x["bpw"] <= 5 for x in data["layers"].values()))
        self.assertEqual(data["aux_quant_adjustments"]["embed"]["bpw"], 3)
        self.assertEqual(data["aux_quant_adjustments"]["lm_head"]["bpw"], 4)

    def test_device_budget(self):
        args = dict(max_model_len=4096, tensor_parallel_size=2, kv_cache_dtype="bf16",
                    gpu_memory_utilization=0.85, reserve_gib=1.5)
        data = json.loads(planner.plan(device_memory_gib=12, **args)["json"])
        self.assertEqual(data["budget_mode"], "device_memory_gib")
        for key, value in args.items():
            self.assertEqual(data["memory_budget"][key], value)
        self.assertEqual(data["kv_reserve_gib"], 0.5)
        self.assertEqual(data["memory_budget"]["device_memory_bytes"], 12 << 30)

    def test_multiple_budgets_have_independent_replay_files(self):
        for mode, targets, labels in (("gib", "5, 6", ["5GiB", "6GiB"]), ("bpw", "2, 3.5", ["2bpw", "3.5bpw"])):
            output = planner.plan(targets=targets, targets_mode=mode)
            self.assertEqual(list(output["exports"]), labels)
            self.assertEqual(output["json"], output["exports"][labels[0]]["json"])
            for label, item in output["exports"].items():
                self.assertIn(label, output["comparison"])
                self.assertIn(f"--plan plan-{label}.toml", item["command"])
                self.assertIn("--shard-pool ./shard-pool", item["command"])
                self.assertEqual(json.loads(item["json"])["schema_version"], "utq.plan.v1")
                self.assertEqual(json.loads(item["json"])["budget_mode"], f"target_{mode}")

    def test_experimental_profiles(self):
        for profile in ("quality", "balanced", "speed"):
            result = planner.plan(preset="Sparse 35B", scope="experts", plan_profile=profile, target_bpw=3)
            data = json.loads(result["json"])
            self.assertEqual(data["experimental_profile"], profile)
            self.assertEqual(data["granularity"], "projection")
            self.assertIn("projections", data["layers"]["0"])
            self.assertIn("mlp.experts.down_proj", result["summary"])
            self.assertIn("experimental", result["summary"])
            self.assertGreater(data["active_bytes_breakdown"]["routed_moe_active_bytes"], 0)
            if profile == "speed":
                self.assertEqual(data["avg_quant_bpw"], data["min_bpw"])
        data = json.loads(planner.plan(target_bpw=3, plan_profile="quality", granularity="layer")["json"])
        self.assertEqual(data["granularity"], "layer")

    def test_invalid_controls(self):
        for args in ({}, {"targets": "1,,2"}, {"targets": "nan"}, {"targets": "5,5"}, {"target_bpw": 0},
                     {"target_bpw": 3, "target_gib": 8}, {"target_gib": float("inf")}, {"target_bpw": True},
                     {"target_bpw": 3, "fixed_overhead_gib": -1}, {"target_bpw": 3, "scope": "custom"},
                     {"target_bpw": 3, "plan_profile": "custom"}, {"target_bpw": 3, "granularity": "custom"},
                     {"device_memory_gib": 16, "tensor_parallel_size": 1.2}, {"device_memory_gib": 8, "kv_gib": 1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                planner.plan(**args)

    def test_toml_json_and_command_replay(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            for output in (planner.plan(target_bpw=3), _headers(granularity="projection"),
                           planner.plan(preset="Sparse 35B", target_bpw=3, scope="experts", plan_profile="speed")):
                argv = shlex.split(output["command"])
                self.assertEqual(argv[:2], ["utq", "convert"])
                args = parser.parse_args(argv[1:])
                path = Path(tmp) / args.plan
                path.write_text(output["toml"])
                toml = load_plan_file(path)
                js_path = path.with_suffix(".json")
                js_path.write_text(output["json"])
                original = load_plan_file(js_path)
                self.assertEqual(toml, {k: v for k, v in original.items() if v is not None})
                self.assertEqual(toml["schema_version"], "utq.plan.v1")
                scope = _resolve_plan_model_and_scope(toml, model_dir=Path(args.model_pos), requested_scope=args.scope)
                self.assertEqual(scope, toml["scope"])
                expanded = expand_toml_config_argv(["convert", "--config", str(path)], parser)
                self.assertIn("--plan", expanded)
                self.assertIn(str(path), expanded)


class PastedHeaders(unittest.TestCase):
    def test_single_sharded_and_inferred(self):
        single = _headers()
        self.assertEqual(single, _headers(headers_json=json.dumps({SHARD: HEADER}).encode()))
        estimated = _headers(headers_json="")
        self.assertEqual(estimated["json"], single["json"])
        self.assertIn("Inferred", estimated["summary"])
        self.assertIn("No lm_head", single["summary"])
        key = "model.norm.weight"
        index = {"weight_map": {KEY: SHARD, key: "b.safetensors"}}
        headers = {SHARD: HEADER, "b.safetensors": {key: {"shape": [128], "dtype": "F32"}}}
        data = json.loads(_headers(index_json=json.dumps(index), headers_json=json.dumps(headers))["json"])
        self.assertEqual(data["budget_breakdown_bytes"]["fixed_resident_bytes"], 512)

    def test_command_passes_conversion_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _headers()
            (root / "plan.toml").write_text(result["toml"])
            source = root / "source-checkpoint"
            source.mkdir()
            planner._write_checkpoint(source, CONFIG, HEADER)
            argv = shlex.split(result["command"])[1:] + ["--dry-run"]
            paths = {"./source-checkpoint", "plan.toml", "./converted"}
            argv = [str(root / arg) if arg in paths else arg for arg in argv]
            args = build_parser().parse_args(argv)
            args._raw_argv = argv
            context = _validate_and_plan(args)
            self.assertEqual(context["target_weights"], 128 * 128)
            self.assertEqual(context["plan_obj"]["layers"], json.loads(result["json"])["layers"])
            self.assertFalse((root / "converted").exists())

    def test_fp8_fused_experts_require_hessians(self):
        cfg = dict(CONFIG, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=256)
        for dtype in ("F8_E4M3", "F8_E4M3FN"):
            tensors = {}
            for proj, shape in (("gate_up_proj", [4, 512, 128]), ("down_proj", [4, 128, 256])):
                key = "model.layers.0.mlp.experts." + proj
                tensors[key] = dict(dtype=dtype, shape=shape)
                tensors[key + "_scale_inv"] = dict(dtype="F32", shape=[4, 1, 1])
            index = dict(weight_map=dict.fromkeys(tensors, SHARD))
            result = _headers(config_json=json.dumps(cfg), index_json=json.dumps(index),
                              headers_json=json.dumps(tensors))
            self.assertIn("--hessian-dir ./hessians", result["command"])
            self.assertIn("calibration Hessians", result["summary"])

    def test_packed_integer_weights_require_hessians(self):
        for dtype in ("I8", "U8"):
            tensors = {KEY: dict(dtype=dtype, shape=[128, 64]),
                       KEY + "_scale": dict(dtype="U8", shape=[128, 4])}
            index = dict(weight_map=dict.fromkeys(tensors, SHARD))
            result = _headers(index_json=json.dumps(index), headers_json=json.dumps(tensors))
            self.assertIn("--hessian-dir ./hessians", result["command"])

    def test_large_paste_uses_layer_planning(self):
        tensors = {KEY.replace(".0.", f".{i}."): dict(dtype="BF16", shape=[128, 128]) for i in range(500)}
        index = dict(weight_map=dict.fromkeys(tensors, SHARD))
        args = dict(config_json=json.dumps(dict(CONFIG, num_hidden_layers=500)), index_json=json.dumps(index),
                    headers_json=json.dumps(tensors), plan_profile="quality", target_bpw=2)
        with self.assertRaisesRegex(ValueError, "256 projections"):
            _headers(**args, granularity="projection")
        result = _headers(**args)
        self.assertIn("Switched granularity", result["summary"])
        self.assertEqual(json.loads(result["json"])["granularity"], "layer")

    def test_input_limit_in_encoded_bytes(self):
        size = (8 << 20) - len(json.dumps(INDEX)) - len(json.dumps(HEADER))
        content = json.dumps(CONFIG).ljust(size)
        _headers(config_json=content)
        for oversized in (content + " ", content[:-1] + "é", b"x" * ((8 << 20) + 1)):
            with self.assertRaisesRegex(ValueError, "8 MiB"):
                _headers(config_json=oversized)

    def test_rejects_invalid_json_and_schema(self):
        for field in ("config_json", "index_json", "headers_json"):
            for invalid in ("[", "null", "[]", '{"a":1,"a":2}', '{"key":NaN}', b"\xff"):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    _headers(**{field: invalid})
        for invalid in ({"num_hidden_layers": 2**50}, {"hidden_size": True}, {"text_config": []}):
            with self.assertRaises(ValueError):
                _headers(config_json=json.dumps(invalid))
        for invalid in ({}, {"weight_map": {}}, {"weight_map": {KEY: []}}):
            with self.assertRaises(ValueError):
                _headers(index_json=json.dumps(invalid))
        with self.assertRaises(ValueError):
            _headers(config_json="{}", headers_json="")
        with self.assertRaises(ValueError):
            _headers(headers_json=json.dumps({"other.safetensors": HEADER}))

    def test_tensor_validation(self):
        for bad in ({"dtype": "UNKNOWN"}, {"shape": []}, {"shape": [0, 1]}, {"shape": [-1, 1]},
                    {"shape": [128.0, 128]}, {"shape": [True]}, {"shape": [1 << 30]},
                    {"data_offsets": [0, 1]}, {"data_offsets": [-1, 32767]}, {"data_offsets": "01"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _headers(headers_json=json.dumps({KEY: {**HEADER[KEY], **bad}}))

    def test_rejects_paths_and_symlinks(self):
        for name in ("..", "../a.safetensors", "a..b.safetensors", "./a.safetensors", "/a.safetensors",
                     "sub/a.safetensors", r"C:\a.safetensors", "a.safetensors\x00"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _headers(index_json=json.dumps({"weight_map": {KEY: name}}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "untouched"
            original.write_text("original")
            link = root / "model.safetensors"
            link.symlink_to(original)
            with self.assertRaises(ValueError):
                _headers(headers_json=link)
            with self.assertRaises(FileExistsError):
                planner._write_checkpoint(root, CONFIG, HEADER)
            self.assertEqual(original.read_text(), "original")

    def test_cleanup_after_success_and_planning_error(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tempfile, "tempdir", tmp):
            _headers()
            self.assertEqual(list(Path(tmp).iterdir()), [])
            with self.assertRaisesRegex(ValueError, "target"):
                _headers(target_bpw=0)
            self.assertEqual(list(Path(tmp).iterdir()), [])


def _fake_hub(files):
    hub = mock.MagicMock()
    meta = hub.HfApi.return_value.model_info.return_value
    meta.sha = "a" * 40
    meta.siblings = [mock.Mock(rfilename=name, size=len(data)) for name, data in files.items()]
    hub.hf_hub_url.side_effect = lambda repo, name, revision: name
    return hub


def _response(name, raw, byte_range):
    start, end = byte_range
    if name.endswith(".json"):
        response = mock.Mock(status=200, headers={})
    else:
        response = mock.Mock(status=206, headers={"Content-Range": f"bytes {start}-{end}/{1 << 30}"})
    response.read.return_value = raw
    return response, name, False


def _slow_hub_worker(repo_id, revision, deadline, output):
    # Install the offline transport in the spawned process, where parent mocks are absent.
    index = dict(weight_map={KEY: SHARD, "model.norm.weight": "b.safetensors"})
    files = {"config.json": json.dumps(CONFIG).encode(), "model.safetensors.index.json": json.dumps(index).encode()}
    body = json.dumps(HEADER).encode()

    def request(name, *, byte_range, **kwargs):
        if name == "b.safetensors":
            Path("second-shard").touch()
            time.sleep(10)
        return _response(name, files.get(name, body if byte_range[0] else struct.pack("<Q", len(body))), byte_range)

    with mock.patch.dict(sys.modules, {"huggingface_hub": _fake_hub(files)}), mock.patch.object(
        planner, "_open_with_safe_redirects", side_effect=request
    ):
        planner._hub_worker(repo_id, revision, deadline, output)


class HubHeaders(unittest.TestCase):
    def setUp(self):
        planner._HUB_CACHE.clear()
        self.addCleanup(planner._HUB_CACHE.clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        self.files = {"config.json": json.dumps(CONFIG).encode(),
                      "model.safetensors.index.json": json.dumps(INDEX).encode()}
        self.hub = _fake_hub(self.files)
        self.info = self.hub.HfApi.return_value.model_info
        self.meta = self.info.return_value
        self.sha = self.meta.sha
        self.read = mock.Mock()
        raw = json.dumps(HEADER).encode()
        self.read.side_effect = lambda start, size: raw if start else struct.pack("<Q", len(raw))

        def request(name, *, byte_range, **kwargs):
            start, end = byte_range
            data = self.files[name] if name in self.files else self.read(start, end - start + 1)
            return _response(name, data, byte_range)

        self.run_process = planner._run_process

        def run(target, args, output, deadline):
            if target is planner._hub_worker:  # Keep transport mocks visible to the worker.
                return target(*args, output)
            return self.run_process(target, args, output, deadline)

        for patch in (mock.patch.dict(sys.modules, {"huggingface_hub": self.hub}),
                      mock.patch.object(planner, "_run_process", side_effect=run)):
            patch.start()
            self.addCleanup(patch.stop)
        transport = mock.patch.object(planner, "_open_with_safe_redirects", side_effect=request)
        self.request = transport.start()
        self.addCleanup(transport.stop)

    def test_invalid_ids_never_resolve(self):
        Path("local-owner").mkdir()
        for repo in ("/etc/passwd", "./model", "../x", "..", "org/../name", "org/sub/repo", "org/re..po",
                     "https://example.org/model", "org/re po", "org/repo?x", "org/name;echo", "org/-repo",
                     "org/repo.git", "hf_example", "org/hf_example", "hf_example/repo", "local-owner/x"):
            with self.subTest(repo=repo), self.assertRaises(ValueError):
                planner.plan(source="hub", repo_id=repo, target_bpw=3)
        for rev in ("..", "a..b", "../x", "/tag", "https://example.org", "ta g", "tag?x", "hf_example", "-v",
                    "sk-proj-x", "sk-ant-x", "sk-live-x", "sk-test-x", "ghu_x", "ghr_x", "github_pat_x"):
            with self.subTest(rev=rev), self.assertRaises(ValueError):
                planner.plan(source="hub", repo_id="owner/repo", revision=rev, target_bpw=3)
        self.info.assert_not_called()

    def test_header_only_metadata_cache_revision_and_expiration(self):
        repo = "sk-org/repo"
        options = dict(source="hub", repo_id="  sk-org/repo  ", revision=" v1.0\n")
        with mock.patch.object(planner.time, "monotonic", return_value=1) as clock:
            first = planner.plan(**options, target_bpw=3)
            second = planner.plan(source="hub", repo_id=repo, revision="v1.0", target_bpw=4)
            self.assertNotEqual(first["json"], second["json"])
            self.assertIn("utq convert sk-org/repo", first["command"])
            data = json.loads(first["json"])
            self.assertEqual(data["source_repo_id"], repo)
            self.assertEqual(data["source_revision"], self.sha)
            self.assertEqual(data["model_dir_name"], "repo")
            self.hub.HfApi.assert_called_once_with(token=False)
            self.info.assert_called_once_with(repo, revision="v1.0", files_metadata=True, timeout=5.0)
            self.assertEqual(self.hub.hf_hub_url.call_args_list,
                             [mock.call(repo, name, revision=self.sha) for name in (*self.files, SHARD)])
            ranges = [(name, (0, len(raw) - 1)) for name, raw in self.files.items()]
            ranges.extend([(SHARD, (0, 7)), (SHARD, (8, 7 + len(json.dumps(HEADER))))])
            self.assertEqual(self.request.call_args_list, [
                mock.call(name, byte_range=span, auth_token=None, auth_origin=None, timeout=5.0)
                for name, span in ranges
            ])
            clock.return_value += planner.CACHE_SECONDS
            planner.plan(**options, target_bpw=3)
            self.assertEqual(self.info.call_count, 2)

    def test_single_shard_without_index(self):
        self.meta.siblings[1] = mock.Mock(rfilename="model.safetensors", size=1 << 30)
        planner.plan(source="hub", repo_id="owner/repo", target_bpw=3)
        self.info.assert_called_once_with("owner/repo", revision=None, files_metadata=True, timeout=5.0)
        self.assertEqual([call.args[0] for call in self.request.call_args_list],
                         ["config.json", "model.safetensors", "model.safetensors"])

    def test_missing_unknown_and_oversized_files_rejected_before_download(self):
        for i, limit in enumerate((8 << 20, 32 << 20)):
            sibling = self.meta.siblings[i]
            original = sibling.size
            for size in (None, -1, 0, limit + 1):
                sibling.size = size
                planner._HUB_CACHE.clear()
                with self.subTest(i=i, size=size), self.assertRaisesRegex(ValueError, "oversized"):
                    planner.plan(source="hub", repo_id="owner/repo", target_bpw=3)
            sibling.size = original
            self.meta.siblings.pop(i)
            planner._HUB_CACHE.clear()
            with self.assertRaises(ValueError):
                planner.plan(source="hub", repo_id="owner/repo", target_bpw=3)
            self.meta.siblings.insert(i, sibling)
        self.request.assert_not_called()
        self.read.assert_not_called()

    def test_rechecks_download_size_and_cleans_up_on_error(self):
        self.files["config.json"] += b" "
        with self.assertRaises(ValueError):
            planner.plan(source="hub", repo_id="owner/repo", target_bpw=3)
        self.assertEqual(self.request.call_count, 1)
        self.assertFalse(list(Path.cwd().iterdir()))
        self.read.assert_not_called()

    def test_header_limit_checked_before_range_body(self):
        read = self.read
        read.side_effect = [struct.pack("<Q", 64 << 20)]
        with self.assertRaises(ValueError):
            planner.plan(source="hub", repo_id="owner/repo", target_bpw=3)
        read.assert_called_once_with(0, 8)

    def test_header_limit_includes_previous_shards(self):
        index = dict(weight_map={KEY: SHARD, "model.norm.weight": "b.safetensors"})
        raw = json.dumps(index).encode()
        self.files["model.safetensors.index.json"] = raw
        self.meta.siblings[1].size = len(raw)
        read = self.read
        body = json.dumps(HEADER).encode()
        read.side_effect = [struct.pack("<Q", len(body)), body, struct.pack("<Q", (64 << 20) - 8)]
        with self.assertRaises(ValueError):
            planner.plan(source="hub", repo_id="owner/repo", target_bpw=3)
        self.assertEqual(read.call_args_list, [mock.call(0, 8), mock.call(8, len(body)), mock.call(0, 8)])

    def test_hung_second_shard_is_killed_at_plan_deadline(self):
        children = set(multiprocessing.active_children())
        with mock.patch.object(planner, "_run_process", self.run_process), mock.patch.object(
            planner, "_hub_worker", _slow_hub_worker
        ), mock.patch.object(tempfile, "tempdir", os.getcwd()), mock.patch.object(planner, "_run_worker") as run:
            start = time.perf_counter()
            with self.assertRaisesRegex(ValueError, "timed out"):
                planner.plan(source="hub", repo_id="owner/repo", target_bpw=3, _timeout_s=1)
            self.assertLess(time.perf_counter() - start, 2)
            run.assert_not_called()
        self.assertEqual(os.listdir(), ["second-shard"])
        self.assertFalse(set(multiprocessing.active_children()) - children)
        self.assertFalse(planner._HUB_CACHE)

    def test_deadline_bounds_each_request_and_prevents_late_reads(self):
        with mock.patch.object(planner.time, "monotonic", return_value=1) as clock:
            def advance(*args, **kwargs):
                clock.return_value += 0.25
                return request(*args, **kwargs)

            request = self.request.side_effect
            self.request.side_effect = advance
            with self.assertRaisesRegex(ValueError, "timed out"):
                planner.plan(source="hub", repo_id="owner/repo", target_bpw=3, _timeout_s=0.5625)
            self.assertFalse(planner._HUB_CACHE)
            self.assertEqual(self.info.call_args.kwargs["timeout"], 0.5625)
            self.assertEqual([call.kwargs["timeout"] for call in self.request.call_args_list], [0.5625, 0.3125, 0.1])
            self.read.assert_called_once_with(0, 8)

    def test_allocation_uses_original_deadline(self):
        with mock.patch.object(planner.time, "monotonic", return_value=1) as clock:
            def advance(*args, **kwargs):
                clock.return_value = 4
                return self.meta

            self.info.side_effect = advance
            with mock.patch.object(planner, "_run_worker", wraps=planner._run_worker) as run:
                planner.plan(source="hub", repo_id="owner/repo", target_bpw=3, _timeout_s=5)
            self.assertEqual(run.call_args.args[2], 6)

    def test_rejects_full_shards_mismatched_ranges_and_changed_headers(self):
        for status, headers in ((200, {}), (206, {"Content-Range": "bytes 1-8/1000"}),
                                (206, {"Content-Range": "bytes 0-7/1000"}),
                                (206, {"Content-Range": f"bytes 0-7/{1 << 30}", "ETag": "changed"})):
            def request(name, **kwargs):
                response, url, auth = original(name, **kwargs)
                if name == SHARD and kwargs["byte_range"][0] == 0:
                    response.status, response.headers = status, headers
                return response, url, auth

            original = self.request.side_effect
            with self.subTest(status=status, headers=headers), mock.patch.object(
                planner, "_open_with_safe_redirects", request
            ):
                with self.assertRaises(ValueError):
                    planner._fetch_hub("owner/repo", "", time.monotonic() + 20)

    def test_offline_errors_hide_details_and_expire_after_one_minute(self):
        self.info.side_effect = OSError("confidential")
        with mock.patch.object(planner.time, "monotonic", return_value=1) as clock:
            for elapsed, calls in ((0, 1), (59, 1), (60, 2)):
                clock.return_value = 1 + elapsed
                with self.assertRaisesRegex(ValueError, "missing.*gated.*offline") as caught:
                    planner.plan(source="hub", repo_id="owner/repo", target_bpw=3)
                self.assertNotIn("confidential", str(caught.exception))
                self.assertEqual(self.info.call_count, calls)
        for i in range(80):
            self.assertIsNone(planner._hub_metadata(f"owner/repo{i}", "", time.monotonic() + 20))
        self.assertEqual(len(planner._HUB_CACHE), 64)


class Interface(unittest.TestCase):
    def test_lazy_build_and_event_wiring(self):
        gr = mock.MagicMock()
        gr.Error = ValueError
        with mock.patch.dict(sys.modules, {"planner": planner, "gradio": gr}):
            app = _module("app")
            gr.Blocks.assert_not_called()
            built = app.build_app()
            self.assertIs(built, gr.Blocks.return_value.__enter__.return_value)
            built.launch.assert_not_called()
            gr.Blocks.return_value.launch.assert_not_called()
            calculate, inputs, outputs = gr.Button.return_value.click.call_args.args
            self.assertEqual(gr.Blocks.call_args.kwargs["delete_cache"], (3600, 3600))
            built.queue.assert_called_once_with(default_concurrency_limit=2, max_size=16)
            self.assertEqual(gr.Button.return_value.click.call_args.kwargs["concurrency_limit"], 2)
            app.launch()
            built.launch.assert_called_once_with(max_file_size="8mb")
            names = tuple(inspect_fields(calculate))
            self.assertEqual(len(inputs), len(names))
            self.assertEqual(len(outputs), 7)
            values = dict(source="headers", config_json_upload=json.dumps(CONFIG).encode(),
                          index_json=json.dumps(INDEX), headers_json=json.dumps(HEADER), budget="targets",
                          targets="2,3", targets_mode="bpw", scope="auto", granularity="auto", plan_profile="default",
                          min_bpw=2, max_bpw=6, kv_gib=0, fixed_overhead_gib=0)
            state, comparison, _, *display = calculate(*(values.get(name) for name in names))
            self.assertIn("2bpw", comparison)
            self.assertIsInstance(state["2bpw"], bytes)
            self.assertLess(len(state["2bpw"]), sum(map(len, display)))
            select = gr.Dropdown.return_value.input.call_args.args[0]
            self.assertEqual(select(state, "2bpw"), tuple(display))
            self.assertEqual(json.loads(select(state, "3bpw")[-1])["target_bpw"], 3)
            values["config_json"] = "{}"
            with self.assertRaisesRegex(ValueError, "paste text or upload"):
                calculate(*(values.get(name) for name in names))

    def test_space_metadata_and_cpu_requirements(self):
        prefix, frontmatter, body = (SPACE / "README.md").read_text().split("---\n", 2)
        self.assertEqual(prefix, "")
        fields = dict(line.split(": ", 1) for line in frontmatter.splitlines())
        for key, value in dict(title="UTQ Plan", sdk="gradio", app_file="app.py", sdk_version="5.49.1",
                               suggested_hardware="cpu-basic",
                               license="apache-2.0", pinned="false").items():
            self.assertEqual(fields[key], value)
        for word in ("experimental", "quality", "balanced", "speed", "remote code", "no weights"):
            self.assertIn(word, body)
        requirements = (SPACE / "requirements.txt").read_text().splitlines()
        self.assertIn("utq>=0.3.0,<0.5.0", requirements)
        self.assertNotIn("`bpw`", body)
        self.assertEqual({line.split(">")[0] for line in requirements}, {"utq", "gradio", "huggingface_hub"})


def inspect_fields(callback):
    import inspect

    return inspect.getclosurevars(callback).nonlocals["fields"]


if __name__ == "__main__":
    unittest.main()
