# SPDX-License-Identifier: Apache-2.0
"""Offline launcher checks for NemoChonk expert placement."""
from unittest.mock import patch

from test_utq_cli_ux import CUDA, LocalCase, command
from utq.cli import cmd_serve, doctor_model


class TestNemoChonkServing(LocalCase):
    def setUp(self):
        super().setUp()
        self.save("config.json", {"model_type": "nemochonk"})
        self.manifest = {
            "encoder_metadata": {"scope": "dense"},
            "tensors": {"layers.0.attention.wq": {"kind": "dense"}, "layers.0.shared_experts.w1": {"kind": "dense"}},
            "passthrough_tensors": {f"layers.0.experts.0.w{i}.weight_packed": {} for i in (1, 2)},
        }

    def test_dense_only_uses_source_experts(self):
        self.save("utq_config.json", self.manifest)
        doc = command("doctor", self.model, "--vram-gib", "16", "--ram-gib", "8", "--json")
        self.assertTrue(doc["model_profile"]["is_2matrix_moe"])
        self.assertTrue(doc["model_profile"]["is_dense_only"])
        rec = doc["recommendation"]
        self.assertIn("utq serve", rec["serve_command"])
        self.assertIn("source-format experts", rec["runtime_compatibility"]["vllm"])
        self.assertIn("utq serve", doctor_model.next_command(str(self.model), "complete"))
        with patch.object(cmd_serve, "detect_hardware", return_value=CUDA):
            for backend in ("auto", "mlx", "omlx", "vllm"):
                plan = command("serve", self.model, "--backend", backend, "--dry-run", "--json")
                self.assertTrue(plan["model_profile"]["is_dense_only"])
                self.assertIn("source-format experts", " ".join(plan["warnings"]))

    def test_remote_dense_advice_uses_local_inspection(self):
        files = {"config.json": {"model_type": "nemochonk"}, "utq_config.json": self.manifest}
        with patch.object(doctor_model, "_hub_metadata", return_value=(files, {})):
            profile = doctor_model.inspect_model_target("org/NemoChonk")
        rec = doctor_model.recommend_model(CUDA, profile, False, 1)
        self.assertIn("hf download org/NemoChonk", rec["download_command"])
        self.assertIn("utq serve ./model-utq", rec["serve_command"])

    def test_ambiguous_or_quantized_experts_stay_blocked(self):
        def check_blocked():
            self.save("utq_config.json", self.manifest)
            profile = doctor_model.inspect_model_target(str(self.model))
            self.assertFalse(profile["is_dense_only"])
            self.assertIsNone(doctor_model.recommend_model(CUDA, profile, False, 1)["serve_command"])
            error = command("serve", self.model, "--dry-run", "--json", code=2)
            self.assertIn("TensorFold", error["error"])

        for scope in ("experts", "all", None):
            self.manifest["encoder_metadata"]["scope"] = scope
            check_blocked()
        self.manifest["encoder_metadata"]["scope"] = "dense"
        with patch.dict(self.manifest, plan={"scope": "all"}):
            check_blocked()
        for name, kind in (("layers.0.experts.w1", "dense"), ("layers.0.router", "moe")):
            with patch.dict(self.manifest["tensors"], {name: {"kind": kind}}):
                check_blocked()
        for suffix in ("trellis", "trellis_flat"):
            self.save("model.safetensors.index.json", {
                "weight_map": {f"layers.0.experts.w2.{suffix}": "layer.safetensors"},
            })
            check_blocked()
