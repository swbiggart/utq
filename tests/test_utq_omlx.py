# SPDX-License-Identifier: Apache-2.0
"""Process-local wrapper, contract and routing tests. No MLX, network or device required."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from utq import cli
from utq.mlx import dual_rate, exact_verify, omlx


def _loader(model_name: str, *, is_vlm: bool):
    return ("original", model_name, is_vlm)


class TestOmlx(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "utq_config.json").write_text("{}")
        self.model = types.SimpleNamespace(config=types.SimpleNamespace(model_type="qwen4_moe"))
        self.load = self.patch("utq.mlx.load", return_value=(self.model, None))
        self.install = self.patch("utq.mlx.omlx._install")
        self.trust = self.patch("utq.mlx.omlx.env_str", return_value=None)
        self.toggle = self.patch("utq.mlx.omlx.env_bool", return_value=True)

    def patch(self, *args, **kw):
        patcher = mock.patch(*args, **kw)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_verifier_is_instance_scoped_and_restorable(self):
        class Verifier:
            def _feed_forward(self, feed_forward, x):
                return ("fallback", x)

        class Block(omlx._VerifyMoE):
            def __init__(self, plan=object()):
                self.switch_mlp = types.SimpleNamespace(plan=plan)

            def _small(self, x):
                return x if x <= 8 else None

        verifier = Verifier()
        restore = omlx._hook_verifier(verifier)
        self.assertIsNone(omlx._hook_verifier(verifier))
        for rows in range(1, 9):
            self.assertEqual(verifier._feed_forward(Block(), rows), rows)
        self.assertEqual(verifier._feed_forward(Block(plan=None), 1), ("fallback", 1))
        self.assertEqual(verifier._feed_forward(Block(), 9), ("fallback", 9))
        self.assertEqual(verifier._feed_forward(object(), 2), ("fallback", 2))
        self.assertEqual(Verifier()._feed_forward(Block(), 4), ("fallback", 4))
        restore()
        self.assertNotIn("_feed_forward", vars(verifier))
        verifier._feed_forward = mock.Mock()
        verifier._feed_forward._utq_verify = True
        with self.assertRaises(omlx.ContractError):
            omlx._hook_verifier(verifier)
        restore()
        self.assertIn("_feed_forward", vars(verifier))

    def test_valid_only_utq_and_explicit_trust(self):
        import os

        dispatch = omlx._adapter("0.8.7", _loader)
        self.assertEqual(dispatch(".", is_vlm=True), ("original", ".", True))
        self.load.assert_not_called()
        self.assertIs(dispatch(self.root, is_vlm=True)[0], self.model)
        self.load.assert_called_once_with(self.root, backend="mlx_vlm", trust_remote_code=False)
        self.install.assert_called_once_with(self.model)
        other = self.root.parent / (self.root.name + "_other")
        self.trust.return_value = f"{other}{os.pathsep}{self.root}"
        dispatch(self.root, is_vlm=False)
        self.load.assert_called_with(self.root, backend="mlx_lm", trust_remote_code=True)
        self.install.assert_called_once()
        self.trust.return_value = str(self.root.parent)
        dispatch(self.root, is_vlm=False)
        self.load.assert_called_with(self.root, backend="mlx_lm", trust_remote_code=False)

    def test_positional_loader_and_extra_arguments(self):
        def loader(model_name, is_vlm, *, policy=None, revision=None):
            return model_name, is_vlm, policy

        dispatch = omlx._adapter("1.0.0", loader)
        self.assertIs(dispatch(self.root, True)[0], self.model)
        self.install.assert_called_once_with(self.model)
        self.assertIs(dispatch(self.root, True, revision=None)[0], self.model)
        self.assertEqual(dispatch(self.root, True, policy="custom"), (self.root, True, "custom"))
        self.assertEqual(self.load.call_count, 2)

    def test_deepseek_failure_preserves_qwen4_fusion(self):
        self.patch("utq.mlx.omlx_ds41.is_ds41_checkpoint", side_effect=[True, True, False])
        loader = self.patch(
            "utq.mlx.omlx_ds41.load_omlx_deepseek_v41",
            side_effect=[omlx.ContractError("missing fused kernel"), ("ds", None), ("ds", None)],
        )
        dispatch = omlx._adapter("0.8.8", _loader)
        with self.assertLogs(omlx._LOG, "WARNING") as logs:
            for _ in range(2):
                self.assertEqual(dispatch(self.root, is_vlm=True), ("ds", None))
            self.assertIs(dispatch(self.root, is_vlm=True)[0], self.model)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual([call.kwargs["fused"] for call in loader.call_args_list], [True, False, False])
        self.install.assert_called_once_with(self.model)

    def test_disabled(self):
        self.toggle.return_value = False
        with mock.patch.object(omlx._LOG, "warning") as warn:
            dispatch = omlx._adapter("0.8.7", _loader)
            dispatch(self.root, is_vlm=True)
        warn.assert_not_called()
        self.install.assert_not_called()
        self.load.assert_called_once()

    def test_version_signature_and_runtime_fail_closed(self):
        def changed(model_name, *, is_vlm, extra):
            raise AssertionError("should use the stock UTQ loader")

        def rebound(model_name, *, is_vlm, extra=None):
            raise AssertionError("unexpected implementation")

        for version, fn in (("0.8.6", _loader), ("0.8.7rc1", _loader), ("0.8.7", changed), ("invalid", rebound)):
            with self.subTest(version=version, fn=fn), self.assertLogs(omlx._LOG, "WARNING") as logs:
                dispatch = omlx._adapter(version, fn)
                for _ in range(2):
                    self.assertIs(dispatch(self.root, is_vlm=True)[0], self.model)
            self.assertEqual(len(logs.output), 1)
        self.install.assert_not_called()

        for ok_ver in ("0.8.7", "0.8.8", "0.8.9", "0.10.1", "1.0.0+local", "0.8.7.post1"):
            d_ok = omlx._adapter(ok_ver, rebound)
            self.assertTrue(d_ok._utq_fused_enabled)

        # Per-model layout failure must NOT latch fusion off for subsequent models.
        self.install.side_effect = [ValueError("unsupported layout"), None]
        dispatch = omlx._adapter("0.8.7", _loader)
        with self.assertLogs(omlx._LOG, "WARNING") as logs:
            self.assertIs(dispatch(self.root, is_vlm=True)[0], self.model)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(self.root.name, logs.output[0])
        self.assertIs(dispatch(self.root, is_vlm=True)[0], self.model)
        self.assertEqual(self.install.call_count, 2)

        # Contract failures disable fusion on this adapter.
        self.install.reset_mock()
        self.install.side_effect = omlx.ContractError("missing verifier")
        dispatch = omlx._adapter("0.8.7", _loader)
        with self.assertLogs(omlx._LOG, "WARNING") as logs:
            for _ in range(2):
                self.assertIs(dispatch(self.root, is_vlm=True)[0], self.model)
        self.assertEqual(len(logs.output), 1)
        self.install.assert_called_once()

    def test_help_passthrough_skips_model_loading_import(self):
        before = sys.argv
        configure = self.patch("utq.mlx.kernels._configure_ultra_mlx_cmd_batch")
        seen = []

        def main():
            seen.append(list(sys.argv))
            return 0

        package = types.ModuleType("omlx")
        package.__version__ = "0.8.7"
        package.cli = types.SimpleNamespace(main=main)
        with mock.patch.dict(sys.modules, {"omlx": package, "omlx.utils": None}):
            rc = cli.main(["omlx", "serve", "--help"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [["omlx", "serve", "--help"]])
        configure.assert_not_called()
        self.assertIs(sys.argv, before)

    def test_missing_omlx_emits_omlx_specific_hint(self):
        import io
        from contextlib import redirect_stderr

        buf = io.StringIO()
        with mock.patch.dict(sys.modules, {"omlx": None}), redirect_stderr(buf):
            rc = cli.main(["omlx", "serve", "--help"])
        self.assertEqual(rc, 2)
        self.assertIn("oMLX 0.8.7", buf.getvalue())

    def test_runtime_default_drift_with_same_source(self):
        with mock.patch.object(_loader, "__kwdefaults__", {"is_vlm": True}), self.assertLogs(
            omlx._LOG, "WARNING"
        ) as logs:
            dispatch = omlx._adapter("0.8.7", _loader)
            self.assertIs(dispatch(self.root, is_vlm=True)[0], self.model)
        self.assertEqual(len(logs.output), 1)
        self.install.assert_not_called()

    def test_cli_forwards_verbatim_and_restores_on_exit(self):
        import io
        import os

        args = ["--", "--port=1234", "--model-dir", "a b", "--help", "--", "--json"]
        before = sys.argv
        loading = types.SimpleNamespace(maybe_load_custom_quantization=_loader)
        restore = self.install.return_value
        seen_env: dict[str, str | None] = {}

        def main():
            self.assertEqual(sys.argv, ["omlx", "serve", *args])
            self.assertIsNot(loading.maybe_load_custom_quantization, _loader)
            seen_env["ops"] = os.environ.get("MLX_MAX_OPS_PER_BUFFER")
            seen_env["mb"] = os.environ.get("MLX_MAX_MB_PER_BUFFER")
            loading.maybe_load_custom_quantization(self.root, is_vlm=True)
            restore.assert_not_called()
            raise SystemExit(19)

        package = types.ModuleType("omlx")
        package.__version__ = "0.8.7"
        package.cli = types.SimpleNamespace(main=main)
        utils = types.ModuleType("omlx.utils")
        utils.model_loading = loading
        clean_env = {
            k: v for k, v in os.environ.items() if k not in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
        }
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch("utq.mlx.kernels._detect_ultra_apple_cpu", return_value=True),
            mock.patch.dict(sys.modules, {"omlx": package, "omlx.utils": utils}),
        ):
            with self.assertRaises(SystemExit) as exc:
                cli.main(["omlx", "serve", *args])
            self.assertEqual(exc.exception.code, 19)
            self.assertEqual(seen_env, {"ops": "500", "mb": "512"})
            self.assertNotIn("MLX_MAX_OPS_PER_BUFFER", os.environ)
            self.assertNotIn("MLX_MAX_MB_PER_BUFFER", os.environ)
        restore.assert_called_once_with()
        self.assertIs(sys.argv, before)
        self.assertIs(loading.maybe_load_custom_quantization, _loader)

        # Rejected version, incompatible loader, and missing loader must never mutate Ultra buffer env.
        def _run_rejected(ver, fn):
            pkg = types.ModuleType("omlx")
            pkg.__version__ = ver
            def run_cli():
                if fn is not None:
                    u.model_loading.maybe_load_custom_quantization(self.root, is_vlm=True)
                return 0

            pkg.cli = types.SimpleNamespace(main=run_cli)
            u = types.ModuleType("omlx.utils")
            u.model_loading = types.SimpleNamespace(maybe_load_custom_quantization=fn)
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch("utq.mlx.kernels._detect_ultra_apple_cpu", return_value=True),
                mock.patch.dict(sys.modules, {"omlx": pkg, "omlx.utils": u}),
                self.assertLogs(omlx._LOG, "WARNING"),
            ):
                self.assertEqual(cli.main(["omlx", "serve", "--port", "1234"]), 0)
                self.assertNotIn("MLX_MAX_OPS_PER_BUFFER", os.environ)
                self.assertNotIn("MLX_MAX_MB_PER_BUFFER", os.environ)

        _run_rejected("0.8.6", _loader)
        _run_rejected("0.8.7", lambda model_name, *, is_vlm, required: (model_name, is_vlm))
        _run_rejected("0.8.7", None)

        # CLI import failure must unwind both Ultra buffer env and patched loader cleanly.
        broken_pkg = types.ModuleType("omlx")
        broken_pkg.__version__ = "0.8.7"
        broken_pkg.__path__ = []
        broken_utils = types.ModuleType("omlx.utils")
        broken_loading = types.SimpleNamespace(maybe_load_custom_quantization=_loader)
        broken_utils.model_loading = broken_loading
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch("utq.mlx.kernels._detect_ultra_apple_cpu", return_value=True),
            mock.patch.dict(
                sys.modules,
                {"omlx": broken_pkg, "omlx.utils": broken_utils, "omlx.cli": None},
            ),
            mock.patch("sys.stderr", io.StringIO()),
        ):
            self.assertEqual(cli.main(["omlx", "serve", "--port", "1234"]), 2)
            self.assertIs(broken_loading.maybe_load_custom_quantization, _loader)
            self.assertNotIn("MLX_MAX_OPS_PER_BUFFER", os.environ)
            self.assertNotIn("MLX_MAX_MB_PER_BUFFER", os.environ)

    def test_deferred_fast_paths_restore_on_load_failure(self):
        def fail(*args, **kwargs):
            self.assertFalse(omlx._STANDALONE_FAST_PATHS.get())
            raise ValueError("malformed checkpoint")

        self.load.side_effect = fail
        with self.assertRaisesRegex(ValueError, "malformed"):
            omlx._adapter("0.8.7", _loader)(self.root, is_vlm=True)
        self.assertTrue(omlx._STANDALONE_FAST_PATHS.get())
        self.install.assert_not_called()

    def test_switch_plan_preference_and_fallback(self):
        from utq.mlx import omlx_route

        switch = types.SimpleNamespace(buckets=[1, 2], _try_dual_rate=True)
        with (
            mock.patch.object(omlx_route, "DualRate") as dual,
            mock.patch.object(omlx_route, "MultiRate") as multi,
            mock.patch.object(omlx_route, "multi_rate_enabled", return_value=True) as enabled,
        ):
            self.assertIs(omlx_route.routed_plan(switch, 8), dual.return_value)
            dual.assert_called_once_with(switch, top_k=8)
            multi.assert_not_called()
            dual.side_effect = ValueError("incompatible pair")
            self.assertIs(omlx_route.routed_plan(switch, 8), multi.return_value)
            switch.buckets = list(range(6))
            switch._try_dual_rate = False
            self.assertIs(omlx_route.routed_plan(switch, 8), multi.return_value)
            self.assertEqual(dual.call_count, 2)
            enabled.return_value = False
            self.assertIsNone(omlx_route.routed_plan(switch, 8))
            self.assertEqual(multi.call_count, 2)

    def test_restore_standalone_prefill_after_rejected_install(self):
        self.install.side_effect = ValueError("unsupported layout")
        preserve = self.patch("utq.mlx.exact_verify._preserve_qwen4_prefill")
        with self.assertLogs(omlx._LOG, "WARNING"):
            result = omlx._adapter("0.8.8", _loader)(self.root, is_vlm=True)
        self.assertIs(result[0], self.model)
        preserve.assert_called_once_with(self.model)
        self.assertFalse(omlx.get_omlx_install_stats()["fused_enabled"])

    def test_lane_major_tiles_and_fallback(self):
        for gate in (False, True):
            source = dual_rate._prefill_source(gate)
            self.assertEqual(source.count("threadgroup UtqMoePreSm"), 1)
            self.assertNotIn("OutT(NAN)", source)
            self.assertIn("global_id < uint(NUM_E)", source)
        switch = mock.Mock(strict_bounds=False, _all_reduce_group=None, _dual_banks=None, buckets=[1, 2, 3])
        with self.assertRaisesRegex(ValueError, "two local"):
            dual_rate._route_table(switch)
        plan = object.__new__(dual_rate.DualRate)
        plan.mx = types.SimpleNamespace(bfloat16="bf16", uint32="uint32", int32="int32")
        plan.h, plan.top_k = 2048, 8
        x = types.SimpleNamespace(dtype="bf16", ndim=3, shape=(1, 1, 2048))
        ids = types.SimpleNamespace(dtype="uint32", shape=(1, 1, 4))
        self.assertIs(plan.run(switch, x, ids), switch._call_buckets.return_value)
        switch._call_buckets.assert_called_once_with(x, ids)

    def test_direct_verify_and_prefill_context_are_model_local(self):
        class Projection:
            pass

        class LanguageModel:
            __module__ = "mlx_vlm.models.qwen4_exp.language"

            def __init__(self):
                self.head = Projection()

            def named_modules(self):
                return [("lm_head", self.head)]

            def __call__(self, **kwargs):
                enabled = self.head._exact_rows.get()
                if kwargs.get("fail"):
                    self.test.assertFalse(enabled)
                    raise ValueError("broken prefill")
                return enabled

        lm, untouched = LanguageModel(), LanguageModel()
        lm.test = self
        self.patch("utq.mlx.qwen4.add_dflash_capture")
        fake_vlm = types.ModuleType("mlx_vlm")
        fake_vlm.__version__ = "0.8.5"
        with mock.patch.dict(sys.modules, {"mlx_vlm": fake_vlm}), mock.patch.object(
            exact_verify._mlx_linear_mod, "_UTQ_MLX_LINEAR_CLS", Projection
        ):
            exact_verify._preserve_qwen4_prefill(types.SimpleNamespace(language_model=lm))
            fake_vlm.__version__ = "0.8.6"
            exact_verify._preserve_qwen4_prefill(types.SimpleNamespace(language_model=untouched))
        self.assertIs(type(untouched), LanguageModel)
        self.assertTrue(lm())
        self.assertFalse(lm(n_to_process=15))
        with self.assertRaisesRegex(ValueError, "broken prefill"):
            lm(skip_logits=True, fail=True)
        self.assertTrue(lm())

    def test_standalone_drafter_rejects_other_layouts(self):
        from utq.mlx.qwen4 import _check_drafter

        cfg = dict(
            architectures=["DFlash2DraftModel"], is_causal=True, num_hidden_layers=5,
            layer_types=["sliding_attention"] * 5, hidden_size=2048, vocab_size=248320,
            sliding_window=2048, block_size=8, dflash_config={"target_layer_ids": [19, 23, 27, 31, 35]},
        )
        _check_drafter(cfg)
        for change in (dict(is_causal=False), dict(num_target_layers=32), dict(layer_types=["full_attention"] * 5)):
            with self.assertRaises(ValueError):
                _check_drafter({**cfg, **change})

    def test_partition(self):
        class Bucket(dict):
            _layout = "lane_major"
            _all_reduce_group = _custom_activation = prefill_threshold = None
            strict_bounds = exact_fp32 = False
            min_slots_per_expert = 2.0
            act_mode = 0
            swiglu_limit = 0.0
            linear_beta = 0.0
            gate_s_u = up_s_u = object()
            down_s_u = object()
            _geom_sig = ()

            def _current_geom_sig(self):
                return ()

        for pair in dual_rate._PAIRS:
            buckets = []
            for cb, rate in pair:
                b = Bucket()
                b.gate_codebook_id = b.up_codebook_id = b.down_codebook_id = cb
                b.gate_rate_x2 = b.up_rate_x2 = b.down_rate_x2 = rate
                gu = (16, rate, cb, 512, 2048, 0)
                b._validated_geom = (128, 2048, 512, 2048, *gu, *gu, 64, rate, cb, 2048, 512, 0, 0, 0, 0)
                buckets.append(b)
            switch = types.SimpleNamespace(
                buckets=buckets, strict_bounds=False, _all_reduce_group=None, _dual_banks=None,
                num_experts=256, input_dims=2048, hidden_dims=512, output_dims=2048,
                _bucket_experts=[list(range(0, 256, 2)), list(range(1, 256, 2))],
            )
            routes_gu, routes_dn, _, _ = dual_rate._route_table(switch)
            self.assertEqual(routes_gu, [(i % 2) << 16 | (i // 2) for i in range(256)])
            self.assertEqual(routes_dn, routes_gu)
            plan = object.__new__(dual_rate.DualRate)
            plan.geometry = ((), ())
            plan._banks_ref = None
            self.assertTrue(plan.matches(switch))
            b["down_bias"] = object()
            self.assertFalse(plan.matches(switch))
            del b["down_bias"]
            switch._bucket_experts[0][0] = 1
            with self.assertRaises(ValueError):
                dual_rate._route_table(switch)
            switch._bucket_experts[0][0] = 0
            b.up_s_u = object()
            with self.assertRaises(ValueError):
                dual_rate._route_table(switch)

    def test_loader_flushes_mlx_cache_per_shard(self):
        import json
        import pathlib
        import tempfile
        import test_utq_mlx_vlm as vlm_t
        from utq.mlx.loader import load_mlx_model

        events: list[str] = []
        evaluated: list[object] = []
        fake_mlx, fake_mx, fake_nn = vlm_t._build_fake_mlx_modules(evaluated)
        orig_load = fake_mx.load

        def _tracked_load(path_str: str):
            events.append(f"load:{pathlib.Path(path_str).name}")
            return orig_load(path_str)

        fake_mx.load = _tracked_load
        fake_mx.synchronize = lambda: events.append("sync")
        fake_mx.clear_cache = lambda: events.append("clear")

        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td)
            tensors_cfg: dict[str, dict[str, object]] = {}
            weight_map: dict[str, str] = {}
            for li in (0, 1):
                sname = f"model-0000{li + 1}-of-00002.safetensors"
                epfx = f"model.layers.{li}.mlp.experts"
                vlm_t._write_utq_moe_shard(out / sname, experts_prefix=epfx)
                for leaf in ("gate_proj", "up_proj", "down_proj"):
                    pfx = f"{epfx}.{leaf}"
                    tensors_cfg[pfx] = {
                        "kind": "moe", "shard": sname, "codebook_id": 0, "bpw_x2": 6,
                        "orig_shape": [2, 128, 128],
                        **({"signs_alias": f"{epfx}.gate_proj.signs"} if leaf == "up_proj" else {}),
                    }
                    weight_map[f"{pfx}.trellis"] = sname
                    weight_map[f"{pfx}.scales"] = sname
                    if leaf != "up_proj":
                        weight_map[f"{pfx}.signs"] = sname
            (out / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            (out / "utq_config.json").write_text(json.dumps({
                "schema_version": "utq.v1", "packaging_mode": "complete",
                "passthrough_shards": [], "tensors": tensors_cfg,
            }), encoding="utf-8")
            (out / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
            )

            class _FakeTwoLayer(vlm_t._FakeModule):
                def __init__(self, _args):
                    super().__init__()
                    self.model = vlm_t._FakeModule()
                    self.model.layers = []
                    for _ in range(2):
                        ly = vlm_t._FakeModule()
                        ly.mlp = vlm_t._FakeModule()
                        ly.mlp.switch_mlp = vlm_t._FakeSwitchGLU(2, 128, 128)
                        self.model.layers.append(ly)

            fake_lm_utils = types.ModuleType("mlx_lm.utils")
            fake_lm_utils._get_classes = lambda cfg: (_FakeTwoLayer, types.SimpleNamespace(from_dict=lambda d: d))
            fake_lm_utils.load_tokenizer = lambda *a, **kw: "TOK"
            fake_lm = types.ModuleType("mlx_lm")
            fake_lm.utils = fake_lm_utils

            with (
                mock.patch.dict(sys.modules, {
                    "mlx": fake_mlx, "mlx.core": fake_mx, "mlx.nn": fake_nn,
                    "mlx.utils": fake_mlx.utils, "mlx_lm": fake_lm, "mlx_lm.utils": fake_lm_utils,
                }),
                mock.patch("utq.mlx._require_mlx", return_value=(fake_mx, fake_nn)),
                mock.patch("utq.mlx.loader.verify_utq_dir", return_value={"packaging_mode": "complete"}),
                mock.patch("utq.mlx.loader._get_utq_mlx_linear_cls", return_value=object),
                mock.patch("utq.mlx.loader._get_utq_mlx_switch_glu_cls", return_value=vlm_t._FakeUTQSwitchGLU),
                mock.patch("utq.mlx.loader._get_default_mlx_layout", return_value="lane_major"),
                mock.patch("utq.mlx.loader.transcode_to_lane_major", side_effect=lambda tw: tw),
            ):
                load_mlx_model(out, backend="mlx_lm")

        self.assertEqual(
            events,
            [
                "load:model-00001-of-00002.safetensors", "sync", "clear",
                "load:model-00002-of-00002.safetensors", "sync", "clear",
                "sync", "clear",
            ],
        )

    def test_ultra_cmd_batch_skipped_inside_omlx_unless_explicit(self):
        import os
        from utq.mlx.kernels import _configure_ultra_mlx_cmd_batch

        omlx_stub = types.ModuleType("omlx")
        omlx_stub.__version__ = "0.8.8"
        clean_env = {
            k: v for k, v in os.environ.items() if k not in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
        }
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.dict(sys.modules, {"omlx": omlx_stub}),
            mock.patch("utq.mlx.kernels._detect_ultra_apple_cpu", return_value=True),
        ):
            self.assertFalse(_configure_ultra_mlx_cmd_batch())
            self.assertNotIn("MLX_MAX_OPS_PER_BUFFER", os.environ)
            self.assertNotIn("MLX_MAX_MB_PER_BUFFER", os.environ)
            self.assertTrue(_configure_ultra_mlx_cmd_batch(allow_in_omlx=True))
            self.assertEqual(os.environ.get("MLX_MAX_OPS_PER_BUFFER"), "500")
            self.assertEqual(os.environ.get("MLX_MAX_MB_PER_BUFFER"), "512")

    def test_dense_bf16_residual_guard(self):
        class _Linear(dict):
            def __init__(self, dtype, has_bias=False):
                super().__init__()
                self.weight = types.SimpleNamespace(dtype=dtype)
                if has_bias:
                    self["bias"] = True

        class _Quant(dict):
            def __init__(self, dtype):
                super().__init__()
                self.weight = types.SimpleNamespace(dtype=dtype)

        class _Res(dict):
            def __init__(self, hc_count, down, up, inject=None):
                super().__init__()
                self.hc_count = hc_count
                self.input_mix_weight_down = down
                self.input_mix_weight_up = up
                if inject is not None:
                    self["block_inject_weight"] = inject
                    self.block_inject_weight = inject

        nn = types.SimpleNamespace(Linear=_Linear)
        mx = types.SimpleNamespace(bfloat16="bf16", float16="f16")
        ok = _Res(4, _Linear("bf16"), _Linear("bf16"), _Linear("bf16"))
        self.assertTrue(omlx._is_dense_bf16_residual(ok, nn, mx))
        self.assertTrue(omlx._is_dense_bf16_residual(_Res(4, _Linear("bf16"), _Linear("bf16")), nn, mx))
        self.assertFalse(omlx._is_dense_bf16_residual(_Res(2, _Linear("bf16"), _Linear("bf16")), nn, mx))
        self.assertFalse(omlx._is_dense_bf16_residual(_Res(4, _Linear("f16"), _Linear("bf16")), nn, mx))
        self.assertFalse(omlx._is_dense_bf16_residual(_Res(4, _Linear("bf16", has_bias=True), _Linear("bf16")), nn, mx))
        self.assertFalse(omlx._is_dense_bf16_residual(_Res(4, _Quant("bf16"), _Linear("bf16")), nn, mx))

    def test_gdn_two_row_probe_pass_and_fail_closed(self):
        class _Arr:
            def __init__(self, vals):
                self.vals = list(vals)
                self.shape = (1, len(self.vals), 1)
                self.dtype = "bf16"

            def __mod__(self, n):
                return _Arr([v % n for v in self.vals])

            def __sub__(self, n):
                return _Arr([v - n for v in self.vals])

            def astype(self, _dt):
                return self

            def reshape(self, *shape):
                self.shape = shape
                return self

            def __getitem__(self, idx):
                if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[1], slice):
                    return _Arr(self.vals[idx[1]])
                return self

            def __matmul__(self, other):
                return _Arr([v + w for v in self.vals for w in other.vals])

            @property
            def T(self):
                return self

        class _FakeProj:
            def __init__(self, tag, in_f=1, out_f=1):
                self.tag = tag
                self.in_features = in_f
                self.out_features = out_f
                self.weight = _Arr([tag])

            def __call__(self, x):
                return _Arr([v + self.tag for v in x.vals])

        class _FakeUTQ(_FakeProj):
            pass

        class _FakeGDN:
            def __init__(self):
                self.in_proj_qkv = _FakeUTQ(1, 1, 1)
                self.in_proj_z = _FakeUTQ(2, 1, 1)
                self.in_proj_b = _FakeProj(3, 1, 1)
                self.in_proj_a = _FakeProj(4, 1, 1)
                self.out_proj = _FakeProj(5, 1, 1)
                self.conv1d = types.SimpleNamespace(weight=types.SimpleNamespace(dtype="bf16"))
                self.hidden_size = 1
                self.conv_dim = 1
                self.value_dim = 1
                self.key_dim = 1
                self.num_k_heads = 1
                self.num_v_heads = 1
                self.head_k_dim = 1
                self.head_v_dim = 1
                self.norm = types.SimpleNamespace(weight=object(), eps=1e-6)
                self.A_log = object()
                self.dt_bias = object()

        fake_mx = types.SimpleNamespace(
            bfloat16="bf16",
            float32="f32",
            array=lambda v, dtype=None: _Arr([v]),
            arange=lambda n: _Arr(list(range(n))),
            concatenate=lambda xs, axis=0: _Arr([v for x in xs for v in x.vals]),
            compile=lambda fn: fn,
            eval=lambda *_a: None,
            array_equal=lambda a, b: types.SimpleNamespace(item=lambda: a.vals == b.vals),
        )
        layer = types.SimpleNamespace(is_linear=True, linear_attn=_FakeGDN())
        lang = types.SimpleNamespace(hc_fused=object())
        live_rows = object()
        module_cache = object()
        gdn_mod = types.SimpleNamespace(
            _qwen4_gdn_geometry_ok=lambda _m: True,
            _canonical_dense_projection=lambda *_a: True,
        )
        gemv_ok = types.SimpleNamespace(linear=lambda _w, x: _Arr([v + 5 for v in x.vals]))
        gemv_bad = types.SimpleNamespace(linear=lambda _w, x: _Arr([v + 99 for v in x.vals]))
        def _run_with(gemv_mod, version="0.8.7"):
            omlx_pkg = types.ModuleType("omlx")
            omlx_pkg.__version__ = version
            patches_pkg = types.ModuleType("omlx.patches")
            patches_pkg.live_rows = live_rows
            patches_pkg.module_cache = module_cache
            patches_pkg.qwen35_gdn_prework = gdn_mod
            patches_pkg.row_exact_gemv = gemv_mod
            exact_mod = types.ModuleType("utq.mlx.exact_verify")
            exact_mod.utq_exact_verify_linears = lambda _mx, pair, x: (pair[0](x), pair[1](x))
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "omlx": omlx_pkg,
                        "omlx.patches": patches_pkg,
                        "utq.mlx.exact_verify": exact_mod,
                    },
                ),
            ):
                return omlx._gdn_plans(lang, [layer], fake_mx, _FakeUTQ)

        for version in ("0.8.7", "0.8.8"):
            self.assertEqual(len(_run_with(gemv_ok, version)), 1)
        for version in ("0.8.9", "0.8.8+local", "1.0.0", None):
            self.assertEqual(_run_with(gemv_ok, version), [])
        with self.assertLogs(omlx._LOG, "WARNING"):
            self.assertEqual(_run_with(gemv_bad), [])
