# SPDX-License-Identifier: Apache-2.0
"""Offline regression coverage for publishing, metadata and conversion boundaries."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_plan_replay_and_reuse import SourceCase
from test_target_coverage import headers, source
from test_utq_cli_ux import command
from test_utq_index_publish_security import _CaptureApi, _mk_base_ckpt, _mk_donor
from test_utq_packaging import _build_synthetic_complete_dir
from test_utq_product import fake_hub
from utq._cli_util import CliUsageError
from utq._core.overlay import base_manifest_sha256
from utq._core.shard import layer_weight_content_fingerprint
from utq.allocate import plan_source_mix
from utq.card import render_model_card, summarize_utq_dir
from utq.card.license import _BSD, _MIT, _classify_single_license_text as classify
from utq.cli import cmd_publish
from utq.cli.cmd_convert import _run_conversion, _validate_and_plan
from utq.cli.convert_pv import preflight_pv_staging_dirs
from utq.cli.plan_replay import apply_plan_replay_defaults, build_resolved_convert_plan, contains_private_text
from utq.index import build_utq_index, publish_recipe_to_hf

APACHE = (Path(__file__).resolve().parents[1] / "LICENSE").read_text(encoding="utf-8")
COPYRIGHT = "Copyright (c) 2026 Example Authors\n"


class Licenses(unittest.TestCase):
    def test_apache_terms_and_appendix(self):
        terms = APACHE.split("APPENDIX:")[0]
        placeholder = "Copyright [yyyy] [name of copyright owner]"
        for text in (terms, APACHE, COPYRIGHT + APACHE.replace("http:", "https:"),
                     APACHE.replace(placeholder, ""), APACHE.replace(placeholder, COPYRIGHT),
                     "====\n" + APACHE.upper().replace('"', "”") + "\n****"):
            self.assertEqual(classify(text), "apache-2.0")
        for text in ("Apache License\nVersion 2.0, January 2004", "Special license\n" + APACHE,
                     terms + "Commons Clause", APACHE + "No military use.", APACHE.replace("January", "February"),
                     APACHE.replace("patent license", "limited patent license"),
                     APACHE.replace(placeholder, "Copyright Example. No redistribution."),
                     "Copyright 2024 Acme - not for commercial use\n" + APACHE,
                     "Copyright 2024 Acme - restricted to academic research\n" + APACHE,
                     APACHE.replace(placeholder, "Copyright 2024 Acme - not for commercial use"),
                     APACHE.replace(placeholder, "Copyright 2024 Acme - cannot be sold"),
                     APACHE.replace("limitations under", "exceptions under"), APACHE[:9000]):
            self.assertEqual(classify(text), "other")

    def test_mit_and_bsd_require_complete_grants(self):
        mit = COPYRIGHT + _MIT
        bsd = COPYRIGHT + "All rights reserved.\n" + _BSD.format(holder="Example Foundation")
        for name, grant, title in (("mit", mit, "MIT License"), ("bsd-3-clause", bsd, "BSD 3-Clause License")):
            self.assertEqual(classify(grant), name)
            self.assertEqual(classify(title + "\n" + COPYRIGHT + grant), name)
            for text in (grant[:160], grant + "\nFor non-commercial use only.", grant + " Good, not Evil.",
                         grant.replace("AS IS", "WITH LIMITS"), grant.removeprefix(COPYRIGHT)):
                self.assertEqual(classify(text), "other")
        self.assertEqual(classify("MIT License\nCopyright (c) Microsoft Corporation.\n" + _MIT), "mit")
        placeholder = "Copyright [yyyy] [name of copyright owner]"
        for good_attr in (
            "Copyright 2024 DeepMind Technologies Limited",
            "Copyright 2024 Arm Limited",
            "Copyright 2024 Nous Research",
            "Copyright 2015 - present Microsoft Corporation",
            "Copyright 2020 - 2024 Acme",
        ):
            self.assertEqual(classify(f"{good_attr}\n{_MIT}"), "mit", good_attr)
            self.assertEqual(classify(APACHE.replace(placeholder, good_attr)), "apache-2.0", good_attr)
        for bad_attr in (
            "Copyright holders forbid commercial use",
            "Copyright 2024 Acme - hobbyists welcome",
            "Copyright 2024 Acme - restricted to academic research",
            "Copyright 2024 Acme prohibits resale",
            "Copyright 2024 Acme forbids resale",
            "Copyright 2024 Acme - licensed solely for research",
            "Copyright 2024 Acme - redistribution is disallowed",
            "Copyright 2024 Acme - uses limited to evaluation",
            "Copyright 2024 Acme - cannot be sold",
            "Copyright 2024 Acme - never for profit",
            "Copyright 2024 Acme - don't sell",
            "Copyright 2024 Acme - research purposes solely",
        ):
            self.assertEqual(classify(f"{COPYRIGHT}{bad_attr}\n{_MIT}"), "other", bad_attr)
        for text in (bsd.replace("THIS SOFTWARE", "4. No military use.\nTHIS SOFTWARE"),
                     bsd.replace("Example Foundation", "Example. Extra conditions"),
                     bsd.replace("Example Foundation", "Example must not redistribute"),
                     bsd.replace("Example Foundation", "Acme, whose software is not for military use,"),
                     bsd.replace("Example Foundation", "Acme, which prohibits resale,"),
                     bsd.replace("Example Foundation", "Acme, restricted to academic research,"),
                     bsd.replace("Example Foundation", "Acme nor this software"),
                     bsd.replace("Example Foundation", "Acme (x)"),
                     bsd.replace("Example Foundation", "Acme (research purposes solely)")):
            self.assertEqual(classify(text), "other")


class CardAndPublication(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_summary_and_direct_render_sanitize_untrusted_values(self):
        ckpt = _build_synthetic_complete_dir(self.root)
        path = ckpt / "utq_config.json"
        data = json.loads(path.read_text())
        data["encoder_metadata"] = dict(scope={"unexpected": "nested"}, damp=float("nan"),
                                        encoder_tag="bad`tag", cal_docs=[1], block_ldl=64, used_hessian=True)
        path.write_text(json.dumps(data))
        summary = summarize_utq_dir(ckpt)
        self.assertEqual(summary["encoder_metadata"], {"block_ldl": 64, "used_hessian": True})
        for text in ("unsafe`", "unsafe\r", "unsafe\n---", "<unsafe>", "[unsafe]", "/scratch/unsafe"):
            dirty = dict(summary, architectures=[text], model_type=text, base_revision=text,
                         required_features=["safe_feature", text], copied_notices=[text],
                         detected_license="other", primary_license_file=text, encoder_metadata={"scope": text})
            card = render_model_card(dirty, repo_id="org/demo", base_model=text)
            self.assertNotIn("unsafe", card)
            self.assertIn("safe_feature", card)
            self.assertNotIn("base_model:", card.split("---")[1])

    def test_private_values_and_public_model_metadata(self):
        token = "A" * 16
        cases = ["gho_" + token, "ghs_" + token, "AKIA" + token, "AIza" + "a" * 35,
                 "eyJ" + token + ".eyJ" + token + "." + token, "Bearer " + token,
                 "127.0.0.1", "100.64.1.2", "100.127.2.3", "fd12:abcd::1", "fc00::1",
                 "build.internal", "node.tail.ts.net", r"\\server\share\files"]
        cases += ["xox" + c + "-abc" for c in "baprs"]
        cases += ["/" + root + "/hidden" for root in ("private", "Volumes", "scratch", "media", "etc", "usr")]
        for value in cases:
            with self.subTest(value=value):
                self.assertTrue(contains_private_text(value))
                with self.assertRaises(CliUsageError):
                    cmd_publish._scan({"source": value}, "config.json")
        for value in ("https://localhost:a/data", "https://bare/path", "http://[::1]/x",
                      "https://[fd00::1]/x", "https://100.80.0.1", "/custom/model", "dev@example.org"):
            for name in ("config.json", "README.md", "weights.safetensors"):
                with self.subTest(value=value, name=name), self.assertRaises(CliUsageError):
                    cmd_publish._scan(value, name)
        for name in ("config.json", "tokenizer_config.json"):
            cmd_publish._scan({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>",
                               "unk_token": "<unk>", "token": "abc", "_name_or_path": "org/model",
                               "added_tokens_decoder": {"1": {"content": "<|endoftext|>", "special": True}},
                               "url": "https://huggingface.co/org/model/tree/main"}, name)
        for name in ("LICENSE", "NOTICE.md"):
            cmd_publish._scan("Copyright A. Author <dev@example.org>", name)
        for name in cmd_publish._TOKENIZER_FILES:
            cmd_publish._scan({"vocab": {"dev@example.org": 1, "/custom/model": 2, "password": 3}}, name)
        for key in cmd_publish._SECRET_KEYS:
            for value in ("value", ["value"], {"nested": "value"}):
                with self.subTest(key=key), self.assertRaises(CliUsageError):
                    cmd_publish._scan({key.upper(): value}, "tokenizer_config.json")
            for empty in ("", [], {}, None):
                cmd_publish._scan({key: empty}, "config.json")

    def test_bound_metadata_remediation_and_pre_create_verification(self):
        ckpt = _build_synthetic_complete_dir(self.root)
        (ckpt / "utq_plan.json").write_text("{}")
        (ckpt / "README.md").write_text("Public model")
        ctx = dict(route="inline", dataset_eff="mix", max_docs=4, chat_template="auto", mix_weights=None)
        cmd_publish.write_recipe(ckpt, ctx)
        files, state = cmd_publish._publication_files(ckpt)
        for name in ("config.json", "LICENSE"):
            path = ckpt / name
            original = path.read_bytes()
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(CliUsageError, "utq_recipe.json.*source metadata"):
                cmd_publish._publication_files(ckpt)
            path.write_bytes(original)
        hub = fake_hub()
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            with self.assertRaisesRegex(CliUsageError, "changed before upload"):
                cmd_publish._upload(ckpt, "org/demo", files, state, public=True)
            (ckpt / "config.json").write_text("{}")
            with self.assertRaisesRegex(CliUsageError, "SHA-256 mismatch"):
                cmd_publish._upload(ckpt, "org/demo", files, state, public=False)
            hub.HfApi.return_value.create_repo.assert_not_called()

    def test_streaming_checks_stale_files_license_and_parent(self):
        base, donor = self.root / "base", self.root / "donor"
        _mk_base_ckpt(base)
        (base / "LICENSE.txt").write_text(APACHE)
        _mk_donor(donor, model_fp=base_manifest_sha256(base)[:16], wfp=layer_weight_content_fingerprint(base, 0),
                  base_msha=None, packaging_mode="complete")
        bank = build_utq_index([donor], out_path=self.root / "bank.json", base_dir=base)
        recipe = plan_source_mix(bank, target_gib=1.0, granularity="layer")
        api = _CaptureApi()
        api.upload_file = Mock(return_value=SimpleNamespace(oid="2" * 40))
        api.create_commit = Mock(wraps=api.create_commit)
        for stale in ("old.safetensors", "config.json", "LICENSE.old"):
            api.list_repo_files = Mock(return_value=[stale])
            with self.assertRaisesRegex(CliUsageError, "stale"):
                publish_recipe_to_hf(recipe, "alice/Target", base_dir=base, _api=api)
            api.upload_file.assert_not_called()
        api.list_repo_files.return_value = [".gitattributes"]
        publish_recipe_to_hf(recipe, "alice/Target", base_dir=base, _api=api)
        self.assertEqual(api.upload_file.call_args.kwargs["parent_commit"], "1" * 40)
        self.assertEqual(api.create_commit.call_args.kwargs["parent_commit"], "2" * 40)
        self.assertIn(b"license: apache-2.0", api.files["README.md"])
        self.assertEqual(api.files["LICENSE.txt"], APACHE.encode())

    def test_local_header_rejected_before_repository_creation(self):
        donor = self.root / "donor"
        _mk_donor(donor)
        shard = next(donor.glob("*.safetensors"))
        shard.write_bytes(shard.read_bytes().replace(b"enc_v1", b"a@b.co"))
        bank = build_utq_index([donor], out_path=self.root / "bank.json", base_model="org/ModelX")
        recipe = plan_source_mix(bank, target_gib=1.0, granularity="layer")
        api = _CaptureApi()
        with self.assertRaisesRegex(CliUsageError, "safetensors"):
            publish_recipe_to_hf(recipe, "alice/Target", _api=api)
        self.assertFalse(api.created)


class Conversion(SourceCase):
    def test_convert_warns_without_refusing_local_use(self):
        (self.model / "LICENSE").write_bytes(b"\xff")
        (self.model / "tokenizer_config.json").write_text('{"auth_token": ["hidden"]}')
        config = self.model / "config.json"
        config.write_text(json.dumps(dict(json.loads(config.read_text()), _name_or_path="/scratch/hidden")))
        preview = command("convert", self.model, "-o", self.out, "-b", "4", "--dry-run", "--json")
        warnings = " ".join(preview["preflight"]["warnings"])
        for name in ("config.json", "tokenizer_config.json", "LICENSE"):
            self.assertIn(name, warnings)
        self.assertIn("utq publish", warnings)
        self.assertNotIn("hidden", warnings)
        self.assertFalse(self.out.exists())

    def preview(self, *extra, code=0):
        return command("convert", self.model, "-o", self.out, "-b", "4", "--dry-run", "--json", *extra, code=code)

    def test_auto_source_uses_only_selected_tensors_and_gates_teachers(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text("sample")
        self.assertEqual(self.preview()["source_format"], "auto")
        for dtype in ("F8_E4M3", "F8_E4M3FN", "I8", "U8"):
            with self.subTest(dtype=dtype):
                records = headers({"self_attn.o_proj": (128, 128), "mlp.down_proj": (128, 128)})
                key = "model.layers.0.self_attn.o_proj.weight"
                if dtype.startswith("F8"):
                    fmt = "fp8"
                    records[key] = (dtype, [128, 128])
                    records[key + "_scale_inv"] = ("F32", [1, 1])
                else:
                    fmt = "mxfp4"
                    records[key] = (dtype, [128, 64])
                    records[key + "_scale"] = ("U8", [128, 4])
                source(self.model / "model.safetensors", records)
                self.assertIn("--hessian-dir", self.preview(code=2)["error"])
                self.assertEqual(self.preview("--exclude-proj", "self_attn.o_proj")["source_format"], "auto")
                self.assertEqual(self.preview("--allow-rtn-fallback")["source_format"], fmt)
                self.assertEqual(self.preview("--hessian-dir", self.cache)["source_format"], fmt)
                for flag, data in (("--eval", "--eval-wikitext"), ("--pv-tune", "--pv-corpus")):
                    for requested in ("auto", fmt):
                        error = self.preview("--source-format", requested, "--allow-rtn-fallback",
                                             flag, data, corpus, code=2)["error"]
                        self.assertIn(flag + " requires an unquantized float teacher", error)
        self.assertFalse(self.out.exists())

    def test_promoted_output_guard_at_validation_and_execution(self):
        self.out.mkdir()
        argv = ["convert", str(self.model), "-o", str(self.out), "-b", "4"]
        args = self.parser.parse_args(argv)
        ctx = _validate_and_plan(args)
        for name in ("pv_manifest.json", "pv_tuning_manifest.json", "model-utq-L000.safetensors"):
            path = self.out / name
            if name.endswith(".json"):
                path.write_text("{}")
            else:
                header = json.dumps({"__metadata__": {"utq_heal_method": "test"}}).encode()
                path.write_bytes(len(header).to_bytes(8, "little") + header)
            original = path.read_bytes()
            self.assertIn("PV-tuned", self.preview(code=2)["error"])
            with self.assertRaisesRegex(CliUsageError, "PV-tuned"):
                _run_conversion(args, ctx, {})
            self.assertEqual(path.read_bytes(), original)
            path.unlink()
        (self.out / "model-utq-L000.safetensors").write_bytes(b"invalid")
        self.assertIn("Cannot verify", self.preview(code=2)["error"])

    def test_pv_validation_preserves_empty_staging_directories(self):
        source(self.model / "model.safetensors", headers({"self_attn.o_proj": (128, 128)}))
        corpus = self.root / "corpus.txt"
        corpus.write_text("sample")
        flags = ("--pv-tune", "--pv-corpus", corpus, "--keep-pre-pv")
        paths = [self.root / name for name in (".utq-pre-pv.out", ".utq-pv-cand.out", "out.pre-pv")]
        for path in paths:
            path.mkdir()
        self.preview(*flags)
        self.preview(*flags, "--eval", code=2)
        self.assertTrue(all(p.is_dir() for p in paths))
        marker = paths[1] / "old"
        marker.touch()
        self.assertIn("non-empty", self.preview(*flags, code=2)["error"])
        marker.unlink()
        paths[1].rmdir()
        paths[1].symlink_to(self.cache)
        self.assertIn("symlink", self.preview(*flags, code=2)["error"])
        paths[1].unlink()
        paths[1].mkdir()
        preflight_pv_staging_dirs(self.out, keep_pre_pv=True)
        self.assertTrue(all(not p.exists() for p in paths))

    def test_plan_replay_restores_calibration_without_overriding_explicit_inputs(self):
        args = dict(mix_weights="1,2,3", source_format="auto")
        ctx = dict(dataset_eff="mix", chat_template="on", source_format="fp8")
        plan = build_resolved_convert_plan(base_plan=None, args=args, ctx=ctx, finalize_res=None, out_dir=self.out)
        expected = dict(dataset="mix", chat_template="on", source_format="fp8", mix_weights="1,2,3")
        for name, value in expected.items():
            self.assertEqual(plan["convert_params"][name], value)
        for flag in ("", "--dataset", "--corpus", "--mix-corpus", "--hessian-dir", "--allow-rtn-fallback",
                     "--source-format", "--chat-template", "--mix-weights"):
            active = SimpleNamespace(dataset=None, mix_weights=None, chat_template=None, source_format="auto")
            restored = apply_plan_replay_defaults(active, plan, [flag])
            for key, value in expected.items():
                blocked = flag == "--" + key.replace("_", "-") or (
                    key != "source_format" and flag in {
                        "--dataset", "--corpus", "--mix-corpus", "--hessian-dir", "--allow-rtn-fallback"
                    }
                )
                self.assertEqual(key in restored, not blocked, (flag, key))
                if not blocked:
                    self.assertEqual(getattr(active, key), value)
        plan["convert_params"]["dataset"] = "diverse"
        active = SimpleNamespace()
        self.assertNotIn("mix_weights", apply_plan_replay_defaults(active, plan))
        self.assertEqual(active.dataset, "diverse")

    def test_plan_replay_omits_non_dataset_chat_template_and_mix_weights(self):
        for chat_template, mix_weights in (("off", "1,2,3"), ("on", "1,2,3"), ("off", None)):
            args = dict(mix_weights=mix_weights, source_format="auto")
            ctx = dict(dataset_eff=None, chat_template=chat_template, source_format="auto")
            plan = build_resolved_convert_plan(base_plan=None, args=args, ctx=ctx, finalize_res=None, out_dir=self.out)
            self.assertIsNone(plan["convert_params"]["dataset"])
            self.assertIsNone(plan["convert_params"]["chat_template"])
            self.assertIsNone(plan["convert_params"]["mix_weights"])
            active = SimpleNamespace(dataset=None, chat_template=None, mix_weights=None, source_format="auto")
            restored = apply_plan_replay_defaults(active, plan, [])
            self.assertNotIn("chat_template", restored)
            self.assertNotIn("mix_weights", restored)
