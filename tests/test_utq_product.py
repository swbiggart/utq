# SPDX-License-Identifier: Apache-2.0
"""Exercise conversion budgets, local receipts, and Hub boundaries without network or native dependencies."""
from __future__ import annotations

import hashlib
from importlib import import_module
import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_fused_dense_convert import SHAPES
from test_target_coverage import headers, source
from test_utq_cli_ux import LocalCase, command
from test_utq_eval_cli_packages import _make_complete_checkpoint
from utq.cli import cmd_convert, convert_preflight, doctor_model
from utq.cli.cmd_publish import write_recipe


def fake_hub():
    hub = Mock()
    siblings = []

    def operation(path_in_repo, path_or_fileobj):
        payload = Path(path_or_fileobj).read_bytes()
        sha = hashlib.sha256(payload).digest()
        siblings.append(SimpleNamespace(rfilename=path_in_repo, size=len(payload),
                                        lfs=SimpleNamespace(sha256=sha.hex())))
        return SimpleNamespace(path_in_repo=path_in_repo, upload_info=SimpleNamespace(sha256=sha))

    hub.CommitOperationAdd.side_effect = operation
    api = hub.HfApi.return_value
    api.repo_info.return_value = SimpleNamespace(private=True, sha="b" * 40, siblings=siblings)
    api.list_repo_files.return_value = [".gitattributes"]
    return hub


class PackagePins(unittest.TestCase):
    def test_vllm_image_uses_package_version(self):
        root = Path(__file__).resolve().parents[1]
        project = (root / "pyproject.toml").read_text()
        docker = (root / "docker/Dockerfile.vllm").read_text()
        version = re.search(r'^version = "([^"]+)"', project, re.M)[1]
        self.assertIn(f"ARG UTQ_VERSION={version}\n", docker)
        self.assertIn("utq==${UTQ_VERSION}", docker)


class ProductConversion(LocalCase):
    def setUp(self):
        super().setUp()
        self.save("config.json", {"model_type": "phi3", "num_hidden_layers": 1})
        source(self.model / "model.safetensors", headers(SHAPES))
        self.args = ["convert", self.model, "-o", self.out, "--json"]

    def test_tiers_preflight_and_reuse(self):
        argv = [*self.args, "--tiers", "12,16,24", "--shard-pool", self.root / "pool"]
        preview = command(*argv, "--dry-run")
        self.assertFalse(self.out.exists())
        tiers = preview["tiers"]
        self.assertEqual([t["route"] for t in tiers], ["two_step", "pre_captured", "pre_captured"])
        self.assertEqual([t["target_gib"] for t in tiers], [12, 16, 24])
        self.assertEqual([t["preflight"]["temp_hessian_gib"] > 0 for t in tiers], [True, False, False])
        self.assertTrue(all(preview["estimate"][k] > 0 for k in (
            "gpu_hours", "peak_ram_gib", "peak_disk_gib", "eta_seconds"
        )))
        faster = command(*argv, "--dry-run", "--encode-mweights-s", "40")
        self.assertLess(faster["estimate"]["eta_seconds"], preview["estimate"]["eta_seconds"])
        with (
            patch.object(cmd_convert.importlib.util, "find_spec", return_value=object()),
            patch.object(import_module("utq.calibrate"), "run_calibration") as capture,
            patch.object(import_module("utq.pipeline"), "quantize_model") as quantize,
            patch.object(cmd_convert, "finalize_utq_dir", return_value={"total_bytes": 1}),
            patch.object(cmd_convert, "verify_utq_dir", return_value={"ok": True}),
        ):
            result = command(*argv)
        self.assertEqual(len(result["tiers"]), 3)
        capture.assert_called_once()
        hessian = capture.call_args.args[0].save_hessians_dir
        self.assertEqual(hessian, self.out / "hessians")
        configs = [call.args[0] for call in quantize.call_args_list]
        self.assertEqual([cfg.out_dir.name for cfg in configs], ["12G", "16G", "24G"])
        self.assertEqual({cfg.hessian_dir for cfg in configs}, {hessian})
        self.assertEqual({cfg.shard_pool_dir for cfg in configs}, {self.root / "pool"})

    def test_reserve_shared_hessians_and_keep_completed_tiers(self):
        args = [*self.args, "--tiers", "12,16,24"]
        with (
            patch.object(convert_preflight, "_output_gib", side_effect=[(x, True) for x in (1, 6, 4)]),
            patch.object(convert_preflight, "_hessian_space_gib", side_effect=[(2, 2), (0, 0), (0, 0)]),
            patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=7 << 30)),
            patch.object(cmd_convert, "_run_conversion") as run,
        ):
            self.assertIn("16G with shared Hessians", command(*args, code=2)["error"])
            run.assert_not_called()
        first = {"ok": True, "out_dir": "12G"}
        with patch.object(cmd_convert, "_run_conversion", side_effect=[first, MemoryError("out of memory")]):
            result = command(*args, code=1)
        self.assertEqual(result["tiers"], [first])
        self.assertEqual(result["failed_tier"], "16G")
        self.assertIn("out of memory", result["error"])

    def test_tiers_rerun_reserves_only_hessian_growth_and_atomic_writes(self):
        args = [*self.args, "--tiers", "12,16", "--dry-run"]
        pack = self.out / "hessians"
        pack.mkdir(parents=True)
        first = command(*args)["tiers"][0]["preflight"]
        layer_bytes = int(first["temp_hessian_gib"] * (1 << 30))
        (pack / "layer_999.pt").write_bytes(bytes(layer_bytes))
        disk = SimpleNamespace(free=5 * layer_bytes // 2)
        with (
            patch.object(convert_preflight, "_output_gib", return_value=(2 * layer_bytes / (1 << 30), True)),
            patch.object(convert_preflight.shutil, "disk_usage", return_value=disk),
        ):
            def preview():
                return command(*args)["tiers"][0]["preflight"]

            self.assertIn("shared Hessians", preview()["disk_error"])
            layer = pack / "layer_000.pt"
            layer.write_bytes(bytes(layer_bytes // 2))
            self.assertEqual(preview()["temp_hessian_gib"], first["temp_hessian_gib"] / 2)
            layer.write_bytes(bytes(layer_bytes))
            rerun = preview()
            self.assertEqual(rerun["temp_hessian_gib"], 0)
            self.assertEqual(rerun["capture_peak_gib"], first["temp_hessian_gib"])
            self.assertIsNone(rerun["disk_error"])
            disk.free = layer_bytes // 2
            with patch.object(convert_preflight, "_output_gib", return_value=(0.0, True)):
                self.assertIn("shared Hessians", preview()["disk_error"])

    def test_unrelated_pool_does_not_reduce_required_space(self):
        pool = self.root / "pool"
        pool.mkdir()
        (pool / "L000_other.safetensors").write_bytes(bytes(1 << 20))
        (pool / "L000_other.safetensors.sha256").write_text("0" * 64)
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            result = command(*self.args, "--tiers", "12,16", "--shard-pool", pool, "--dry-run")
        for tier in result["tiers"]:
            info = tier["preflight"]
            self.assertTrue(info["hard_check_reliable"])
            self.assertEqual(info["pool_reusable_gib"], 0)
            self.assertIn("disk space", info["disk_error"])

    def test_validate_all_tiers_before_writing(self):
        for flags in (["--tiers", "12,12.0"], ["--tiers", "12,nan"], ["--tiers", "12,0"],
                      ["--tiers", "12,16", "--shard-pool", self.out / "16G"],
                      ["--tiers", "12,16", "--mode", "sequential"], ["-b", "4", "--encode-mweights-s", "inf"]):
            self.assertFalse(command(*self.args, *flags, code=2)["ok"])
            self.assertFalse(self.out.exists())

    def test_source_format_and_overlay(self):
        for fmt in ("fp8", "mxfp4"):
            args = [*self.args, "-b", "4", "--source-format", fmt, "--dry-run", "--low-disk"]
            self.assertIn("--hessian-dir", command(*args, code=2)["error"])
            args.append("--allow-rtn-fallback")
            records = headers(SHAPES)
            key = "model.layers.0.self_attn.o_proj.weight"
            if fmt == "fp8":
                records[key] = ("F8_E4M3", [128, 128])
                records[key + "_scale_inv"] = ("F32", [1, 1])
            else:
                records[key] = ("U8", [128, 64])
                records[key + "_scale"] = ("U8", [128, 4])
            source(self.model / "model.safetensors", records)
            result = command(*args)
            self.assertEqual(result["source_format"], fmt)
            self.assertEqual(result["packaging_mode"], "overlay")
            source(self.model / "model.safetensors", headers(SHAPES))
            self.assertIn("No selected", command(*args, code=2)["error"])

    def test_hub_cache_only_preview_and_local_paths(self):
        sha = "a" * 40
        snapshot = self.model.rename(self.root / sha)
        with patch("utq._checkpoint.resolve_repo_or_dir", return_value=snapshot) as hub:
            command("convert", "org/model/", "--tiers", "12,24", "-o", self.out, "--dry-run", "--json")
            hub.assert_called_once_with("org/model", revision=None, local_files_only=True)
            hub.reset_mock()
            for path in ("./absent/model", "org/local.json", "org/local.safetensors"):
                command("convert", path, "-o", self.out, "-b", "4", "--dry-run", "--json", code=2)
            hub.assert_not_called()

    def test_hub_plan_headers_and_pinned_replay(self):
        import math

        sha = "a" * 40
        snapshot = self.model.rename(self.root / sha)
        hub = fake_hub()
        tensors = {key: SimpleNamespace(dtype=dtype, shape=shape, data_offsets=(0, 2 * math.prod(shape)))
                   for key, (dtype, shape) in headers(SHAPES).items()}
        api = hub.HfApi.return_value
        api.get_safetensors_metadata.return_value = SimpleNamespace(
            weight_map={key: "shard" for key in tensors}, files_metadata={"shard": SimpleNamespace(tensors=tensors)},
        )
        saved = self.root / "saved.json"
        with (
            patch.dict(sys.modules, {"huggingface_hub": hub}),
            patch("utq._checkpoint.resolve_repo_or_dir", return_value=snapshot) as resolve,
        ):
            plan = command("plan", "org/model", "--target-gib", "12", "-o", saved, "--json")
            resolve.assert_called_once_with("org/model", revision=None, local_files_only=False,
                                            allow_patterns=["config.json", "model.safetensors.index.json"])
            api.get_safetensors_metadata.assert_called_once_with("org/model", revision=sha)
            self.assertEqual(plan["model_dir_name"], "model")
            self.assertEqual(plan["source_repo_id"], "org/model")
            self.assertEqual(plan["source_revision"], sha)
            args = ["--plan", saved, "-o", self.out, "--json"]
            command("convert", "org/model", *args, "--dry-run")
            resolve.assert_called_with("org/model", revision=sha, local_files_only=True)
            command("convert", "wrong/model", *args, "--dry-run", code=2)
            command("convert", "org/model", *args, "--base-revision", "other", "--dry-run", code=2)
            with (
                patch.object(cmd_convert.importlib.util, "find_spec", return_value=object()),
                patch.object(import_module("utq.pipeline"), "quantize_model") as quantize,
                patch.object(cmd_convert, "finalize_utq_dir", return_value={"total_bytes": 1}) as finalize,
                patch.object(cmd_convert, "verify_utq_dir", return_value={"ok": True}),
            ):
                seen = []
                quantize.side_effect = lambda cfg: seen.append(json.loads(cfg.plan_path.read_text())["model_dir_name"])
                command("convert", "org/model", *args, "--allow-rtn-fallback")
                self.assertEqual(seen, [sha])
                self.assertEqual(finalize.call_args.kwargs["plan"]["model_dir_name"], sha)
                resolved = json.loads((self.out / "utq_plan.json").read_text())
                self.assertEqual(resolved["model_dir_name"], "model")
                self.assertEqual(resolved["provenance"]["model_revision"], sha)
                self.assertEqual(resolved["source_repo_id"], "org/model")

    def test_exact_plan_even_with_excluded_projection(self):
        with patch.object(convert_preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            info = command(*self.args, "--target-gib", "12", "--exclude-proj", "self_attn.qkv_proj",
                           "--dry-run")["preflight"]
        self.assertTrue(info["hard_check_reliable"])
        self.assertIn("disk space", info["disk_error"])
        with patch.object(convert_preflight, "read_safetensors_header", return_value=([], 0, 0)):
            self.assertEqual(convert_preflight._source_dtype_and_ple(self.model), (16, False, False))

    def test_reused_teacher_fails_before_encode(self):
        cache = self.root / "teacher"
        cache.mkdir()
        manifest = {"schema": "utq.teacher_cache.v1", "track": "panel", "max_len": 4096,
                    "enable_thinking": None, "max_docs": None, "fp32_lm_head": True,
                    "teacher": str(self.model), "teacher_revision": None}
        for field in ("zero_swap_self_kl_floor", "logit_postproc"):
            if field == "logit_postproc":
                manifest.update(zero_swap_self_kl_floor={"mean_kl": 0}, lm_head={"logit_postproc": {"scale": -1}})
            (cache / "teacher_cache_manifest.json").write_text(json.dumps(manifest))
            result = command(*self.args, "-b", "4", "--eval", "--eval-teacher-cache", cache, "--dry-run", code=2)
            self.assertIn(field, result["error"])
        self.assertFalse(self.out.exists())

    def test_two_matrix_banks_are_grouped_and_remote_ids_normalized(self):
        keys = {"layers.0.experts.1." + leaf + ".weight": {} for leaf in ("up_proj", "down_proj")}
        keys["layers.1.experts.0.gate_proj.weight"] = {}
        self.save("utq_config.json", {"passthrough_tensors": keys})
        self.assertTrue(doctor_model.inspect_model_target(str(self.model))["is_2matrix_moe"])
        self.assertNotIn("utq serve", doctor_model.next_command(str(self.model), "complete"))
        keys["layers.0.experts.1.gate_proj.weight"] = {}
        self.save("utq_config.json", {"tensors": keys})
        self.assertFalse(doctor_model.inspect_model_target(str(self.model))["is_2matrix_moe"])
        err = command("serve", "org/NemoChonk/", "--dry-run", "--json", code=2)
        self.assertIn("TensorFold", err["error"])
        with patch.object(doctor_model, "_hub_metadata", return_value=({"config.json": {}}, {})) as hub:
            self.assertEqual(doctor_model.inspect_model_target("org/model/")["model"], "org/model")
            hub.assert_called_once_with("org/model")


class ArtifactChecks(LocalCase):
    def setUp(self):
        super().setUp()
        self.ckpt = _make_complete_checkpoint(self.root)
        (self.ckpt / "utq_plan.json").write_text(json.dumps({"provenance": {"model_revision": "abc"}}))
        self.ctx = dict(route="inline", dataset_eff="mix", max_docs=4, chat_template="auto", mix_weights=None)
        write_recipe(self.ckpt, self.ctx)
        self.pub = ["publish", self.ckpt, "--repo-id", "org/Model-UTQ", "--json"]
        self.card = ["card", self.ckpt, "--repo-id", "org/Model-UTQ"]
        self.readme = self.ckpt / "README.md"
        command(*self.card, "-o", self.readme)

    def test_card_and_hash_scope(self):
        md = command(*self.card, "--gpu", "NVIDIA GeForce RTX 4090", "--tok-s", "42", "--kv-context", "8192")
        for value in ("## Tier", "## Limitations", "42 tok/s", "8,192 tokens", "utq reproduce org/Model-UTQ"):
            self.assertIn(value, md)
        self.assertIn("--gpu", command(*self.card, "--tok-s", "1", "--json", code=1)["error"])
        self.readme.write_text("Edited public description")
        snapshot = self.ckpt.rename(self.root / ("c" * 40))
        self.ckpt = snapshot
        with patch("utq._checkpoint.resolve_repo_or_dir", return_value=snapshot):
            self.assertEqual(command("reproduce", "org/Model-UTQ", "--json")["shards_checked"], 2)
            self.assertTrue(command("verify", "org/Model-UTQ", "--json")["ok"])
        for name in ("utq_plan.json", "tokenizer.json", "utq_config.json", "model-utq-L000.safetensors"):
            path = self.ckpt / name
            original = path.read_bytes()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            error = command("reproduce", self.ckpt, "--json", code=1)["error"]
            self.assertIn("SHA-256", error)
            path.write_bytes(original)

    def test_publish_offline_by_default_and_explicit_only(self):
        hub = fake_hub()
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            preview = command(*self.pub)
            self.assertTrue(preview["dry_run"])
            self.assertEqual(preview["visibility"], "private")
            self.assertEqual(command(*self.pub, "--public")["visibility"], "public")
            self.assertIn("utq_recipe.json", preview["files"])
            self.assertTrue(command(*self.pub, "--dry-run")["dry_run"])
            hub.HfApi.assert_not_called()
            self.assertFalse(command(*self.pub, "--confirm")["dry_run"])
            api = hub.HfApi.return_value
            self.assertTrue(api.create_repo.call_args.kwargs["private"])
            self.assertEqual(api.create_commit.call_args.kwargs["parent_commit"], "b" * 40)
            api.create_commit.assert_called_once()
            self.assertEqual(api.create_commit.call_args.kwargs["repo_id"], "org/Model-UTQ")
            self.assertEqual([c.kwargs["path_in_repo"] for c in hub.CommitOperationAdd.call_args_list],
                             preview["files"])

    def test_hygiene_blocks_writes(self):
        hub = fake_hub()
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            path = self.ckpt / ".env"
            path.write_text("internal")
            self.assertIn("Unexpected", command(*self.pub, "--confirm", code=2)["error"])
            path.unlink()
            path.symlink_to(self.readme)
            self.assertIn("link", command(*self.pub, "--confirm", code=2)["error"])
            path.unlink()
            self.readme.write_text("hf_" + "x" * 25)
            self.assertIn("credential", command(*self.pub, "--confirm", code=2)["error"])
            hub.HfApi.assert_not_called()

    def test_protect_mix_recipe(self):
        (self.ckpt / "utq_recipe.json").write_text('{"schema":"utq.recipe.v1"}')
        self.assertIn("utq mix", command("reproduce", self.ckpt, "--json", code=1)["error"])
        self.assertIn("overwrite", command("convert", self.model, "-o", self.ckpt, "-b", "4",
                                           "--dry-run", "--json", code=2)["error"])

    def test_visibility_changes_stale_files_and_upload_mutation(self):
        hub = fake_hub()
        api = hub.HfApi.return_value
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            private = api.repo_info.return_value
            public = SimpleNamespace(private=False, sha="a" * 40)
            api.repo_info.side_effect = [public, private, public]
            self.assertIn("--public", command(*self.pub, "--confirm", code=1)["error"])
            api.create_repo.assert_not_called()
            self.assertIn("--public", command(*self.pub, "--confirm", code=1)["error"])
            api.create_commit.assert_not_called()
            api.repo_info.side_effect = None
            api.repo_info.return_value = public
            api.list_repo_files.return_value = ["old.safetensors", "pv_tuning_manifest.json"]
            err = command(*self.pub, "--public", "--confirm", code=2)["error"]
            self.assertIn("old.safetensors", err)
            self.assertIn("pv_tuning_manifest.json", err)
            self.assertFalse(api.create_repo.call_args.kwargs["private"])
            api.create_commit.assert_not_called()
            api.list_repo_files.return_value = []
            api.create_commit.side_effect = lambda **kwargs: self.readme.write_text("Changed")
            self.assertIn("during upload", command(*self.pub, "--public", "--confirm", code=1)["error"])

    def test_remote_digest_and_missing_hub_dependency(self):
        with patch.dict(sys.modules, {"huggingface_hub": None}):
            self.assertIn("utq[hub]", command(*self.pub, "--confirm", code=2)["error"])
        hub = fake_hub()
        api = hub.HfApi.return_value

        def mutate_digest(**kwargs):
            api.repo_info.return_value.siblings[0].lfs.sha256 = "0" * 64
            return SimpleNamespace(oid="d" * 40)

        api.create_commit.side_effect = mutate_digest
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            self.assertIn("Published file mismatch", command(*self.pub, "--confirm", code=1)["error"])
            api.repo_info.assert_called_with(repo_id="org/Model-UTQ", repo_type="model", revision="d" * 40,
                                             files_metadata=True)

    def test_recipe_digest_notices_and_pv_manifest(self):
        manifest = self.ckpt / "pv_tuning_manifest.json"
        manifest.write_text('{"promoted": true}')
        (self.ckpt / "NOTICE").write_text("Notices")
        write_recipe(self.ckpt, self.ctx)
        self.assertIn(manifest.name, command(*self.pub)["files"])
        recipe = self.ckpt / "utq_recipe.json"
        raw = recipe.read_text()
        for field in ("calibration", "source_format", "provenance"):
            recipe.write_text(json.dumps(dict(json.loads(raw), **{field: "changed"})))
            self.assertIn("SHA-256", command("reproduce", self.ckpt, "--json", code=1)["error"])
            recipe.write_text(raw)
        for name in ("NOTICE", "LICENSE", manifest.name):
            path = self.ckpt / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            self.assertIn(name, command("reproduce", self.ckpt, "--json", code=1)["error"])
            path.write_bytes(original)
        manifest.write_text(json.dumps({"nested": [{"secret_key": "/mnt" + "/private/model"}]}))
        self.assertIn(manifest.name, command(*self.pub, code=2)["error"])
        manifest.unlink()
        (self.ckpt / "NOTICE").write_bytes(b"\xff")
        self.assertIn("NOTICE", command(*self.pub, code=2)["error"])

    def test_tokenizer_slash_merges_and_private_paths(self):
        tokens = ["/", "~/. ", "~/.", "▁~/.", "$/../../", "/ s", "/>", "/*"]
        vocab = {token: i for i, token in enumerate(tokens)}
        model = {"type": "BPE", "vocab": vocab, "merges": [*tokens, ["/", "s"]]}
        tokenizer = self.ckpt / "tokenizer.json"
        tokenizer.write_text(json.dumps({"model": model}))
        (self.ckpt / "vocab.json").write_text(json.dumps(vocab))
        (self.ckpt / "tekken.json").write_text(json.dumps({"vocab": [{"token_str": t} for t in tokens]}))
        write_recipe(self.ckpt, self.ctx)
        files = command(*self.pub, "--dry-run")["files"]
        self.assertIn("tokenizer.json", files)
        self.assertIn("vocab.json", files)
        self.assertIn("tekken.json", files)

        prefixes = ("mnt", "root", "workspace", "data", "home", "Users", "srv")
        private = [f"/{prefix}/private/model" for prefix in prefixes]
        private.extend(["~/models", "~/.ssh/id_rsa", "host." + "local", "host." + "lan",
                        "10." + "1.2.3", "hf_" + "x" * 25])
        for name in ("tokenizer.json", "vocab.json", "tekken.json"):
            path = self.ckpt / name
            original = path.read_bytes()
            for text in private:
                with self.subTest(name=name, text=text):
                    payload = {"model": {"merges": [text]}} if name == "tokenizer.json" else {text: 0}
                    path.write_text(json.dumps(payload))
                    self.assertIn(f"Private path, host or credential in {name}", command(*self.pub, code=2)["error"])
            path.write_bytes(original)

    def test_remote_urls_and_local_file_references(self):
        config = self.ckpt / "config.json"
        urls = [f"{scheme}://example.org/org/repo/weights" for scheme in ("http", "https", "hf", "s3")]
        urls.extend(["https://huggingface.co/org/repo", "https://example.org/a/b?revision=main&tokenizer=bpe"])
        urls.extend(["https://example.org/a/b?files=a,b", "https://example.org/docs#install"])
        urls.extend(["https://example.com/a%40b", "https://example.com/@u/x"])
        config.write_text(json.dumps({"sources": urls}))
        write_recipe(self.ckpt, self.ctx)
        self.assertIn("config.json", command(*self.pub, "--dry-run")["files"])
        for text in (
            "file:///models/checkpoint", "file:///secret", f"{urls[0]} /scratch/private",
            "https://example.org/hf_" + "x" * 25,
            *(f"https://example.org/a/b{sep}/scratch/private/model" for sep in ",;|()[]{}"),
            "[url](/scratch/private/model)", "https:///scratch/private/model",
            "https://example.org/a/b?access_token=abcdef0123456789",
            "https://example.org/a/b?files=a,b&access_token=abcdef0123456789",
            "https://example.org/a/b?a=1;access_token=abcdef0123456789",
            "https://example.org/a/b;access_token=abcdef0123456789",
            "https://example.org/a/b&amp;token=abcdef0123456789",
            "https://example.org/a/b?f[x]=1&access_token=abcdef0123456789",
            "https://example.org/a/b?f=(x)&X-Amz-Signature=deadbeef",
            "https://user:pa,ss@host/org/repo",
            "https://example.org/a,https://user@host/org/repo",
            "https://example.org/a/b#access_token=abcdef0123456789",
            "https://example.org/a/b?a=1&amp;token=abcdef0123456789",
            "https://example.org/a/b?access_token[]=abcdef0123456789",
            "https://example.org/a/b?%20ACCESS_TOKEN%5B%5D%20=abcdef0123456789",
            "https://example.org/a/b?+token=abcdef0123456789",
            "https://example.org/a/b?%20%54oken%20=abcdef0123456789",
            "postgres://user:pa%2Fss@db.example.com/x",
            "redis://:p%23w@h.example/0",
            "ftp://u:p%3Fq@h/x",
            "git+ssh://tok%2Fen@h/x",
            "https://u:a%2Fb,c@example.com/x",
            "https://example.com/x?token[0]=abc",
            "https://example.com/x?auth[token]=abc",
            "https://example.com/x?token[][]=abc",
            "https://example.com/x?token[=abc",
            "https://example.com/x?token]=abc",
            "https://example.com/x?token[0][1]=abc",
            "ftp://user:pass@host/file", "ssh://user@host/file",
            "s3://bucket/a/b?X-Amz-Credential=abc&X-Amz-Signature=def",
            "https://user:pass@host/org/repo", "https://user@host",
        ):
            with self.subTest(text=text):
                config.write_text(json.dumps({"source": text}))
                self.assertIn("Private path", command(*self.pub, code=2)["error"])
        config.write_text(json.dumps({"sources": urls}))
        for key in (
            "access_token", "token", "sig", "signature", "x-amz-credential", "x-amz-signature",
            "x-amz-security-token", "api_key", "apikey", "key", "secret", "password", "passwd",
            "auth", "authorization", "sas", "sv", "se", "sp",
            "x-goog-signature", "x-goog-credential", "private_token", "client_secret",
            "auth_token", "api-key", "hf_token",
        ):
            with self.subTest(key=key):
                self.readme.write_text(f"[source](https://example.org?revision=main&{key.upper()}=private)")
                self.assertIn("credential in README.md", command(*self.pub, code=2)["error"])

    def test_private_json_and_safetensors_metadata_keys_and_values(self):
        config = self.ckpt / "config.json"
        original = config.read_bytes()
        for text in (
            "/" + "home/private/model", "hf_" + "x" * 25, r"C:\private\model", "~/models", "~/.ssh/id_rsa",
            "/etc/ssl/private/k.pem", "/Volumes/Data/model", "/private/tmp/run", "/scratch/jobs",
            "/lustre/run", "/models/checkpoint", "/nvme0n1/data",
        ):
            for entry in ({text: "value"}, {"source": text}):
                with self.subTest(entry=entry):
                    config.write_text(json.dumps({"entries": [entry]}))
                    self.assertIn("Private path", command(*self.pub, code=2)["error"])
                    config.write_bytes(original)
                    header = {"__metadata__": entry}
                    with patch("utq.cli.cmd_publish.read_safetensors_header", return_value=(header, 0, 0)):
                        self.assertIn("safetensors", command(*self.pub, code=2)["error"])

    def test_publish_allows_clean_utq_stats_and_rejects_private_paths(self):
        from utq.pack import encode_f16_b64, encode_u32_b64

        stats_path = self.ckpt / "utq_stats.json"
        stats_path.write_text(json.dumps({"metric_source": "encoder_measurement", "layers": {}}))
        self.assertIn("utq_stats.json", command(*self.pub, "--dry-run")["files"])
        hits4 = encode_u32_b64([1020, 50847, 7, 3])
        self.assertEqual(hits4, "/AMAAJ/GAAAHAAAAAwAAAA==")
        err4 = encode_f16_b64([0.001, 65504.0, 0.25, 0.5])
        hits256 = encode_u32_b64([(i * 1019 + 1020) for i in range(256)])
        err256 = encode_f16_b64([0.001 + 0.0003 * i for i in range(256)])
        stats_ok = {"metric_source": "encoder_measurement", "layers": {
            "0": {"projections": {
                "down_proj": {"num_experts": 4, "shape": [4, 32, 32], "h_err_f16_b64": err4, "expert_hits_u32_b64": hits4},
                "gate_proj": {"num_experts": 256, "shape": [256, 32, 32], "h_err_f16_b64": err256, "expert_hits_u32_b64": hits256},
            }},
        }}
        stats_path.write_text(json.dumps(stats_ok))
        self.assertIn("utq_stats.json", command(*self.pub, "--dry-run")["files"])
        sum_path = self.ckpt / "utq_quant_summary.json"
        sum_path.write_text(json.dumps({"layers": {"0": {"targets": [
            {"prefix": "m.l0.experts", "orig_shape": [4, 32, 32], "h_err_f16_b64": err4, "expert_hits_u32_b64": hits4},
            {"prefix": "m.l0.g", "orig_shape": [256, 32, 32], "h_err_f16_b64": err256, "expert_hits_u32_b64": hits256},
        ]}}}))
        hdr = {
            "m.l0.experts.trellis": {"shape": [4, 1, 4, 16]},
            "m.l0.g.trellis": {"shape": [256, 1, 4, 16]},
            "__metadata__": {"targets_json": json.dumps([
                {"prefix": "m.l0.experts", "orig_shape": [4, 32, 32], "h_err_f16_b64": err4, "expert_hits_u32_b64": hits4},
                {"prefix": "m.l0.g", "orig_shape": [256, 32, 32], "h_err_f16_b64": err256, "expert_hits_u32_b64": hits256},
            ])},
        }
        with patch("utq.cli.cmd_publish.read_safetensors_header", return_value=(hdr, 0, 0)):
            self.assertIn("utq_quant_summary.json", command(*self.pub, "--dry-run")["files"])
        # Adversarial rejections: bogus base64, private path in hits/sibling/config, dotted/new query keys.
        for bad_doc, needle in (
            ({"metric_source": "encoder_measurement", "source": "/scratch/private/model"}, "utq_stats.json"),
            ({"layers": {"0": {"projections": {"d": {"num_experts": 4, "h_err_f16_b64": "/usr/lib/abc"}}}}}, "utq_stats.json"),
            ({"layers": {"0": {"projections": {"d": {"num_experts": 4, "expert_hits_u32_b64": "/usr/lib/abc"}}}}}, "utq_stats.json"),
            ({"layers": {"0": {"projections": {"d": {"num_experts": 3, "expert_hits_u32_b64": "/" + "home/user/model"}}}}}, "utq_stats.json"),
        ):
            stats_path.write_text(json.dumps(bad_doc))
            self.assertIn(f"Private path, host or credential in {needle}", command(*self.pub, code=2)["error"])
        stats_path.unlink()
        sum_path.unlink()
        bad_hdr = {"m.l0.e.trellis": {"shape": [4, 1, 4, 16]}, "__metadata__": {
            "targets_json": json.dumps([{"prefix": "m.l0.e", "orig_shape": [4, 32, 32],
                                         "hessian_mode": "/scratch/private/model", "expert_hits_u32_b64": hits4}])}}
        with patch("utq.cli.cmd_publish.read_safetensors_header", return_value=(bad_hdr, 0, 0)):
            self.assertIn("safetensors", command(*self.pub, code=2)["error"])
        cfg_path = self.ckpt / "config.json"
        orig_cfg = cfg_path.read_bytes()
        cfg_path.write_text(json.dumps({"num_experts": 4, "h_err_f16_b64": hits4}))
        self.assertIn("config.json", command(*self.pub, code=2)["error"])
        cfg_path.write_bytes(orig_cfg)
        for q in ("user.password=secret", "refresh_token=abc"):
            self.readme.write_text(f"[source](https://example.org?revision=main&{q})")
            self.assertIn("credential in README.md", command(*self.pub, code=2)["error"])

    def test_nested_paths_in_json_header_and_card(self):
        config = self.ckpt / "config.json"
        original = config.read_bytes()
        for path in ("/mnt/nvme/private/model", "/root/work/secret", "/workspace/x", "/data/cust"):
            config.write_text(json.dumps({"entries": [{"_name_or_path": path}]}).replace("/", r"\/"))
            self.assertIn("config.json", command(*self.pub, code=2)["error"])
        config.write_bytes(original)
        for prefix in ("mnt", "root", "workspace", "data", "tmp", "var", "opt"):
            self.readme.write_text(f"Trained on `/{prefix}/private/model`.")
            self.assertIn("README.md", command(*self.pub, code=2)["error"])
        for path in ("~/models", "~/.ssh/id_rsa"):
            self.readme.write_text(f"Trained on `{path}`.")
            self.assertIn("README.md", command(*self.pub, code=2)["error"])
        self.readme.write_text("Model")
        with patch("utq.cli.cmd_publish.read_safetensors_header",
                   return_value=({"__metadata__": {"_name_or_path": "/data/cust"}}, 0, 0)):
            self.assertIn("safetensors", command(*self.pub, code=2)["error"])


if __name__ == "__main__":
    unittest.main()
