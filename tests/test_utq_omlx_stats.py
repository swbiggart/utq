# SPDX-License-Identifier: Apache-2.0
"""Tests for PR-0 oMLX install telemetry and shader loader compaction."""
from __future__ import annotations

import pathlib
import sys
import unittest

UTQ_PY = pathlib.Path(__file__).resolve().parents[1] / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _native_mlx  # noqa: E402
from utq.mlx import omlx  # noqa: E402


class TestUtqPr0Foundation(unittest.TestCase):
    def test_get_omlx_install_stats_returns_copy(self) -> None:
        saved = dict(omlx._LAST_INSTALL_STATS)
        try:
            omlx._LAST_INSTALL_STATS.clear()
            omlx._LAST_INSTALL_STATS.update({"fused_enabled": True, "layers": 40, "dual_layers": 40})
            snap = omlx.get_omlx_install_stats()
            self.assertEqual(snap, {"fused_enabled": True, "layers": 40, "dual_layers": 40})
            snap["layers"] = 0
            self.assertEqual(omlx._LAST_INSTALL_STATS["layers"], 40)
        finally:
            omlx._LAST_INSTALL_STATS.clear()
            omlx._LAST_INSTALL_STATS.update(saved)

    def test_native_mlx_loc_headroom(self) -> None:
        loc = len(pathlib.Path(_native_mlx.__file__).read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 200)
        self.assertGreaterEqual(len(_native_mlx.MLX_SHADER_FILES), 18)

    def test_adapter_resets_stale_telemetry_on_disable_and_non_vlm(self) -> None:
        import tempfile
        from unittest import mock
        from utq._core.env import temporary_env

        saved = dict(omlx._LAST_INSTALL_STATS)
        try:
            omlx._set_install_stats(fused_enabled=True, layers=40, dual_layers=40, shared_fused=True)

            def _fake_loader(model_name, *, is_vlm):
                return (model_name, is_vlm)

            with temporary_env({"UTQ_OMLX_FUSED": "0"}):
                wrapped = omlx._adapter("0.8.7", _fake_loader)
                self.assertFalse(omlx.get_omlx_install_stats().get("fused_enabled"))
                self.assertFalse(wrapped._utq_fused_enabled)

            omlx._set_install_stats(fused_enabled=True, layers=40, dual_layers=40, shared_fused=True)
            with mock.patch.object(omlx, "_matches", return_value=True):
                wrapped_en = omlx._adapter("0.8.7", _fake_loader)
            with tempfile.TemporaryDirectory() as td:
                (pathlib.Path(td) / "utq_config.json").write_text("{}", encoding="utf-8")
                with mock.patch("utq.mlx.load", return_value=("stub_model", "stub_tok")):
                    res = wrapped_en(td, is_vlm=False)
                self.assertEqual(res, ("stub_model", "stub_tok"))
                st = omlx.get_omlx_install_stats()
                self.assertFalse(st.get("fused_enabled"))
                self.assertEqual(st.get("skip_reason"), "non-VLM model")
        finally:
            omlx._LAST_INSTALL_STATS.clear()
            omlx._LAST_INSTALL_STATS.update(saved)


if __name__ == "__main__":
    unittest.main()
