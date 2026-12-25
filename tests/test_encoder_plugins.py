# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the minimal `utq.plugins` encoder plugin hook."""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import io
import pathlib
import sys
import types
import unittest
from typing import Any, Mapping
from unittest import mock

_UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
_UTQ_PY = _UTQ_ROOT / "python"
if str(_UTQ_PY) not in sys.path:
    sys.path.insert(0, str(_UTQ_PY))

import utq  # noqa: E402
from utq._cli_util import CliUsageError  # noqa: E402
from utq._core.env import temporary_env  # noqa: E402
from utq.cli.cmd_quant import _cmd_quantize  # noqa: E402
from utq.cli.parsers_quant import register_quantize_parser  # noqa: E402
from utq.pipeline import QuantizeConfig, quantize_model  # noqa: E402
from utq.plugins import (  # noqa: E402
    BUILTIN_ENCODER_NAME,
    UTQ_ENCODER_ENTRYPOINT_GROUP,
    UTQ_ENCODER_PLUGINS_ENV,
    EncoderPlugin,
    PluginConfigError,
    PluginNotFoundError,
    list_encoder_plugin_names,
    list_encoder_plugins,
    parse_encoder_opts,
    resolve_encoder_plugin,
    validate_encoder_opts_mapping,
)


class _MockPlugin:
    def __init__(self, name: str = "mock_enc", description: str = "mock encoder") -> None:
        self.name = name
        self.description = description
        self.calls: list[tuple[QuantizeConfig, dict[str, str]]] = []

    def quantize(self, cfg: QuantizeConfig, opts: Mapping[str, str]) -> dict[str, Any]:
        opts_copy = dict(opts)
        self.calls.append((cfg, opts_copy))
        return {"ok": True, "encoder": self.name, "opts": opts_copy, "out_dir": str(cfg.out_dir)}


class _NoOutDirPlugin:
    name = "no_out"
    description = "omits out_dir in summary"

    def quantize(self, cfg: QuantizeConfig, opts: Mapping[str, str]) -> dict[str, Any]:
        return {"ok": True, "encoded_layers": 1}


class _RequiresArgsPlugin:
    def __init__(self, required_arg: str) -> None:
        self.name = "needs_args"
        self.description = required_arg

    def quantize(self, cfg: QuantizeConfig, opts: Mapping[str, str]) -> dict[str, Any]:
        return {"ok": True}


class _BadQuantizePlugin:
    name = "bad_q"
    description = "quantize is not callable"
    quantize = 7


class _FakeEP:
    def __init__(self, name: str, value: str, obj: Any, *, on_load: Any = None) -> None:
        self.name = name
        self.value = value
        self._obj = obj
        self._on_load = on_load

    def load(self) -> Any:
        if self._on_load is not None:
            self._on_load()
        return self._obj


class _SelectableEPs:
    def __init__(self, mapping: dict[str, list[_FakeEP]]) -> None:
        self._mapping = mapping

    def select(self, *, group: str) -> list[_FakeEP]:
        return list(self._mapping.get(group, ()))


class TestEncoderPlugins(unittest.TestCase):
    def _mock_eps(self, eps: list[_FakeEP], *, py39_dict: bool = False) -> Any:
        mapping = {UTQ_ENCODER_ENTRYPOINT_GROUP: eps}
        payload: Any = mapping if py39_dict else _SelectableEPs(mapping)
        return mock.patch.object(importlib.metadata, "entry_points", return_value=payload)

    def test_public_utq_includes_first_party_sequential(self) -> None:
        self.assertIsNotNone(importlib.util.find_spec("utq.sequential"))
        self.assertTrue((_UTQ_PY / "utq" / "sequential" / "__init__.py").is_file())

    def test_builtin_resolution_and_opts_rejection(self) -> None:
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([]):
            plugin = resolve_encoder_plugin(BUILTIN_ENCODER_NAME)
            self.assertIsInstance(plugin, EncoderPlugin)
            self.assertEqual(plugin.name, BUILTIN_ENCODER_NAME)
            self.assertEqual(list_encoder_plugin_names(), [BUILTIN_ENCODER_NAME])

            cfg = QuantizeConfig(
                model_dir=pathlib.Path("m"),
                out_dir=pathlib.Path("o"),
                encoder="builtin",
                encoder_opts=(("a", "1"),),
            )
            with self.assertRaisesRegex(PluginConfigError, "does not accept"):
                quantize_model(cfg)

    def test_parse_and_programmatic_encoder_opts_validation(self) -> None:
        self.assertEqual(parse_encoder_opts(None), {})
        self.assertEqual(
            parse_encoder_opts(["mode=qep", "alpha=0.25", "tag=a=b"]),
            {"mode": "qep", "alpha": "0.25", "tag": "a=b"},
        )
        with self.assertRaisesRegex(PluginConfigError, "Malformed"):
            parse_encoder_opts(["missing_equals"])
        with self.assertRaisesRegex(PluginConfigError, "Invalid"):
            parse_encoder_opts(["=noname"])
        with self.assertRaisesRegex(PluginConfigError, "Duplicate"):
            parse_encoder_opts(["mode=a", "mode=b"])

        self.assertEqual(validate_encoder_opts_mapping([("k", "v")]), {"k": "v"})
        self.assertEqual(validate_encoder_opts_mapping({"k": "v"}), {"k": "v"})
        with self.assertRaisesRegex(PluginConfigError, "Duplicate"):
            validate_encoder_opts_mapping((("dup", "1"), ("dup", "2")))
        with self.assertRaisesRegex(PluginConfigError, "Invalid"):
            validate_encoder_opts_mapping((("=bad", "1"),))
        cfg_dup = QuantizeConfig(
            model_dir=pathlib.Path("m"),
            out_dir=pathlib.Path("o"),
            encoder="ep_enc",
            encoder_opts=(("dup", "1"), ("dup", "2")),
        )
        with self.assertRaisesRegex(PluginConfigError, "Duplicate"):
            quantize_model(cfg_dup)

    def test_py39_dict_entry_points_fallback(self) -> None:
        mock_p = _MockPlugin("ep_py39", "py39 dict fallback")
        ep = _FakeEP("ep_py39", "ext:get", lambda: mock_p)
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([ep], py39_dict=True):
            self.assertEqual(list_encoder_plugin_names(), ["builtin", "ep_py39"])
            self.assertIs(resolve_encoder_plugin("ep_py39"), mock_p)
            self.assertIs(list_encoder_plugins()["ep_py39"], mock_p)

    def test_shadowing_builtin_rejected(self) -> None:
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: "builtin=fake_mod:obj"}), self._mock_eps([]):
            with self.assertRaisesRegex(PluginConfigError, "may not override reserved"):
                list_encoder_plugin_names()

        bad_ep = _FakeEP("builtin", "pkg:obj", _MockPlugin("builtin"))
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([bad_ep]):
            with self.assertRaisesRegex(PluginConfigError, "may not shadow"):
                list_encoder_plugins()

    def test_metadata_first_conflict_detection_without_loading_factories(self) -> None:
        load_calls: list[str] = []
        ep1 = _FakeEP("dup_ep", "pkg:a", lambda: _MockPlugin("dup_ep"), on_load=lambda: load_calls.append("ep1"))
        ep2 = _FakeEP("dup_ep", "pkg:b", lambda: _MockPlugin("dup_ep"), on_load=lambda: load_calls.append("ep2"))
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([ep1, ep2]):
            for fn in (list_encoder_plugin_names, list_encoder_plugins, lambda: resolve_encoder_plugin("dup_ep")):
                with self.assertRaisesRegex(PluginConfigError, "Duplicate encoder plugin"):
                    fn()
        self.assertEqual(load_calls, [])

        ep_conflict = _FakeEP(
            "shared_enc", "pkg:a", lambda: _MockPlugin("shared_enc"), on_load=lambda: load_calls.append("ep")
        )
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: "shared_enc=missing_mod:obj"}), self._mock_eps([ep_conflict]):
            for fn in (list_encoder_plugin_names, list_encoder_plugins, lambda: resolve_encoder_plugin("shared_enc")):
                with self.assertRaisesRegex(PluginConfigError, "conflicts with"):
                    fn()
        self.assertEqual(load_calls, [])

    def test_lazy_loading_does_not_import_unrelated_plugins(self) -> None:
        load_calls: list[str] = []
        target_p = _MockPlugin("wanted", "wanted encoder")
        ep_wanted = _FakeEP("wanted", "pkg:w", lambda: target_p, on_load=lambda: load_calls.append("wanted"))
        ep_other = _FakeEP("other", "pkg:o", lambda: _MockPlugin("other"), on_load=lambda: load_calls.append("other"))
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([ep_wanted, ep_other]):
            self.assertIs(resolve_encoder_plugin("wanted"), target_p)
        self.assertEqual(load_calls, ["wanted"])

    def test_malformed_targets_and_implementations_raise_config_error(self) -> None:
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: "missing_mod_enc=utq_no_such_mod_xyz:get"}), self._mock_eps([]):
            with self.assertRaisesRegex(PluginConfigError, "Failed to import module"):
                resolve_encoder_plugin("missing_mod_enc")

        mod_name = "_utq_test_attr_missing_mod"
        fake_mod = types.ModuleType(mod_name)
        with (
            mock.patch.dict(sys.modules, {mod_name: fake_mod}),
            temporary_env({UTQ_ENCODER_PLUGINS_ENV: f"missing_attr={mod_name}:no_such_attr"}),
            self._mock_eps([]),
        ):
            with self.assertRaisesRegex(PluginConfigError, "Attribute 'no_such_attr' not found"):
                resolve_encoder_plugin("missing_attr")

        ep_cls = _FakeEP("needs_args", "pkg:Cls", _RequiresArgsPlugin)
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([ep_cls]):
            with self.assertRaisesRegex(PluginConfigError, "could not be instantiated"):
                resolve_encoder_plugin("needs_args")

        ep_bad_q = _FakeEP("bad_q", "pkg:obj", _BadQuantizePlugin())
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([ep_bad_q]):
            with self.assertRaisesRegex(PluginConfigError, "does not implement EncoderPlugin"):
                resolve_encoder_plugin("bad_q")

        with self._mock_eps([]):
            for bad in ("no_equals", "bad=no_colon", "bad=mod:123bad", "dup=a:b,dup=c:d"):
                with temporary_env({UTQ_ENCODER_PLUGINS_ENV: bad}):
                    with self.assertRaises(PluginConfigError):
                        list_encoder_plugin_names()

    def test_entrypoint_dispatch_and_unknown_plugin(self) -> None:
        mock_p = _MockPlugin("ep_enc", "entry-point mock")
        ep = _FakeEP("ep_enc", "ext_pkg:get_plugin", lambda: mock_p)
        with temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}), self._mock_eps([ep]):
            self.assertEqual(list_encoder_plugin_names(), ["builtin", "ep_enc"])
            self.assertIs(utq.resolve_encoder_plugin("ep_enc"), mock_p)
            cfg = QuantizeConfig(
                model_dir=pathlib.Path("src_model"),
                out_dir=pathlib.Path("out_model"),
                encoder="ep_enc",
                encoder_opts=(("k1", "v1"),),
            )
            res = quantize_model(cfg)
            self.assertEqual(res, {"ok": True, "encoder": "ep_enc", "opts": {"k1": "v1"}, "out_dir": "out_model"})
            self.assertEqual(len(mock_p.calls), 1)
            with self.assertRaisesRegex(PluginNotFoundError, "Available encoders: builtin, ep_enc"):
                resolve_encoder_plugin("missing_enc")

    def test_cli_single_factory_call_and_summary_without_out_dir(self) -> None:
        factory_calls = 0
        mock_p = _MockPlugin("cli_enc", "cli mock")

        def _factory() -> _MockPlugin:
            nonlocal factory_calls
            factory_calls += 1
            return mock_p

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd", required=True)
        register_quantize_parser(sub)

        with (
            temporary_env({UTQ_ENCODER_PLUGINS_ENV: ""}),
            self._mock_eps([_FakeEP("cli_enc", "ext:p", _factory), _FakeEP("no_out", "ext:n", _NoOutDirPlugin())]),
        ):
            args = parser.parse_args(
                ["quantize", "m_in", "-o", "m_out", "-b", "3.0", "--encoder", "cli_enc", "--encoder-opt", "mode=heal", "--json"]
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = _cmd_quantize(args)
            self.assertEqual(rc, 0)
            self.assertEqual(factory_calls, 1)
            self.assertIn('"encoder": "cli_enc"', buf.getvalue())
            self.assertIn('"mode": "heal"', buf.getvalue())

            args_no_out = parser.parse_args(["quantize", "m_in", "-o", "fallback_out", "-b", "3.0", "--encoder", "no_out"])
            buf_plain = io.StringIO()
            with contextlib.redirect_stdout(buf_plain):
                rc_plain = _cmd_quantize(args_no_out)
            self.assertEqual(rc_plain, 0)
            self.assertIn("fallback_out", buf_plain.getvalue())

            bad_args = parser.parse_args(["quantize", "m_in", "-o", "m_out", "-b", "3.0", "--encoder", "nope"])
            with self.assertRaisesRegex(CliUsageError, "Unknown encoder plugin"):
                _cmd_quantize(bad_args)

            bad_opt = parser.parse_args(["quantize", "m_in", "-o", "m_out", "-b", "3.0", "--encoder-opt", "x=1"])
            with self.assertRaisesRegex(CliUsageError, "does not accept"):
                _cmd_quantize(bad_opt)


if __name__ == "__main__":
    unittest.main()
