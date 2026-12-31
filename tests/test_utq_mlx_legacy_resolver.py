# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fail-closed legacy mlx-vlm 0.8.1 resolver compatibility."""
from __future__ import annotations

import pathlib
import types
import unittest

from utq.mlx.skeleton import _resolve_vlm_model_class


class TestLegacyVlmResolverFallback(unittest.TestCase):
    def test_modern_resolver_forwards_model_path_and_trust_remote_code(self) -> None:
        other_mod = types.ModuleType("mlx_vlm.models.other")
        seen: list[tuple[dict, pathlib.Path | None, bool]] = []

        def modern_resolve(config, model_path=None, trust_remote_code=False):
            seen.append((config, model_path, trust_remote_code))
            return other_mod, None

        ple_dir = pathlib.Path("/tmp/fake-ple")
        utils = types.SimpleNamespace(get_model_and_args=modern_resolve)
        self.assertIs(_resolve_vlm_model_class(utils, {"model_type": "other"}, ple_dir, True), other_mod)
        self.assertEqual(seen, [({"model_type": "other"}, ple_dir, True)])

    def test_legacy_resolver_allows_builtin_qwen4_without_model_path(self) -> None:
        qwen4_mod = types.ModuleType("mlx_vlm.models.qwen4_exp")
        seen: list[tuple[dict, pathlib.Path | None]] = []

        def legacy_resolve(config, model_path=None):
            seen.append((config, model_path))
            return qwen4_mod, None

        ple_dir = pathlib.Path("/tmp/fake-ple")
        utils = types.SimpleNamespace(get_model_and_args=legacy_resolve)
        for mtype in ("qwen4_moe", "qwen4_exp"):
            self.assertIs(_resolve_vlm_model_class(utils, {"model_type": mtype}, ple_dir, False), qwen4_mod)
        self.assertEqual([mp for _, mp in seen], [None, None])

    def test_omlx_wrapped_resolver_accepts_only_normalized_builtins(self) -> None:
        paths = []

        def checked_get_model_and_args(config, model_path=None):
            paths.append(model_path)
            return types.ModuleType(config["resolved"]), None

        utils = types.SimpleNamespace(
            get_model_and_args=checked_get_model_and_args, get_model_type=lambda c: c["model_type"].lower(),
        )
        root = pathlib.Path(".")
        for kind in ("qwen4_moe", "qwen4_exp"):
            cfg = {"model_type": kind.upper(), "resolved": f"mlx_vlm.models.{kind}"}
            self.assertEqual(_resolve_vlm_model_class(utils, cfg, root, False).__name__, cfg["resolved"])
        for resolved in ("outside.qwen4_moe", "mlx_vlm.models.other", "mlx_vlm.models.qwen4_moe.extra"):
            with self.assertRaises(ValueError):
                _resolve_vlm_model_class(utils, {"model_type": "qwen4_moe", "resolved": resolved}, root, False)
        self.assertEqual(paths, [None] * 5)
        paths.clear()
        for cfg in ({"model_type": "qwen4_moe", "model_file": "local.py"}, {"model_type": "other.qwen4_moe"}):
            for trust in (False, True):
                with self.assertRaises(ValueError):
                    _resolve_vlm_model_class(utils, cfg, root, trust)
        self.assertEqual(paths, [])

    def test_legacy_resolver_rejects_model_file_and_unregistered_models(self) -> None:
        qwen4_mod = types.ModuleType("mlx_vlm.models.qwen4_exp")
        other_mod = types.ModuleType("mlx_vlm.models.other")
        ple_dir = pathlib.Path("/tmp/fake-ple")
        legacy_utils = types.SimpleNamespace(get_model_and_args=lambda config, model_path=None: (qwen4_mod, None))

        with self.assertRaisesRegex(ValueError, "without model_file"):
            _resolve_vlm_model_class(
                legacy_utils, {"model_type": "qwen4_moe", "model_file": "evil.py"}, ple_dir, False
            )
        with self.assertRaisesRegex(ValueError, "mlx_vlm.models.deepseek_v41"):
            _resolve_vlm_model_class(legacy_utils, {"model_type": "deepseek_v41"}, ple_dir, False)

        wrong_utils = types.SimpleNamespace(get_model_and_args=lambda config, model_path=None: (other_mod, None))
        with self.assertRaisesRegex(ValueError, "mlx_vlm.models.qwen4_exp"):
            _resolve_vlm_model_class(wrong_utils, {"model_type": "qwen4_moe"}, ple_dir, False)


if __name__ == "__main__":
    unittest.main()
