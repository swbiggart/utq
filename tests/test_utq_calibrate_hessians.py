# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib tests for `utq calibrate` Hessian builder (`--hessians-only`, `--stream-layers`, `--gpus`)."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import pathlib
import pickle
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

from utq import _cli_util, cli  # noqa: E402
from utq.calibrate import (  # noqa: E402
    CalibrationConfig,
    LmHeadHessianAccumulator,
    _load_hf_model,
    run_calibration,
    discover_lm_head,
    stream_calibrate_layers,
)
from utq.embed_head.plan import resolve_lm_head_hessian_path  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _flatten(x: Any) -> list[float]:
    if isinstance(x, list):
        out: list[float] = []
        for item in x:
            out.extend(_flatten(item))
        return out
    return [float(x)]


def _shape_of(x: Any) -> tuple[int, ...]:
    if not isinstance(x, list):
        return ()
    return (0,) if not x else (len(x),) + _shape_of(x[0])


def _reshape(flat: list[float], shape: tuple[int, ...]) -> Any:
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = 1
    for d in shape[1:]:
        stride *= d
    return [_reshape(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


class _FakeDevice:
    def __init__(self, spec: str = "cpu") -> None:
        self.spec, self.type = str(spec), ("cuda" if str(spec).startswith("cuda") else "cpu")

    def __str__(self) -> str:
        return self.spec


class _FakeTensor:
    def __init__(self, data: Any, dtype: str = "float32", device: str = "cpu") -> None:
        self.data, self.dtype, self.device, self.shape = data, dtype, _FakeDevice(device), _shape_of(data)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def T(self) -> _FakeTensor:
        return self.transpose(-1, -2)

    def numel(self) -> int:
        return math.prod(self.shape)

    def detach(self) -> _FakeTensor:
        return self

    def contiguous(self) -> _FakeTensor:
        return self

    def clone(self) -> _FakeTensor:
        return _FakeTensor(_reshape(_flatten(self.data), self.shape), self.dtype, str(self.device))

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.data, "float32", str(self.device))

    def cpu(self) -> _FakeTensor:
        return _FakeTensor(self.data, self.dtype, "cpu")

    def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
        dt, dev = kwargs.get("dtype", self.dtype), kwargs.get("device", str(self.device))
        for arg in args:
            if isinstance(arg, _FakeDevice) or (isinstance(arg, str) and (arg == "cpu" or arg.startswith("cuda"))):
                dev = str(arg)
            else:
                dt = str(arg)
        return _FakeTensor(self.data, str(dt), str(dev))

    def reshape(self, *dims: int) -> _FakeTensor:
        flat = _flatten(self.data)
        tgt = list(dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims)
        if -1 in tgt:
            tgt[tgt.index(-1)] = len(flat) // math.prod(d for d in tgt if d != -1)
        return _FakeTensor(_reshape(flat, tuple(int(d) for d in tgt)), self.dtype, str(self.device))

    def transpose(self, _d0: int, _d1: int) -> _FakeTensor:
        r, c = self.shape
        return _FakeTensor([[self.data[i][j] for i in range(r)] for j in range(c)], self.dtype, str(self.device))

    def _ew(self, other: Any, op: Any) -> _FakeTensor:
        a = _flatten(self.data)
        b = _flatten(other.data) if isinstance(other, _FakeTensor) else [float(other)] * len(a)
        return _FakeTensor(_reshape([op(x, y) for x, y in zip(a, b)], self.shape), self.dtype, str(self.device))

    def add_(self, other: _FakeTensor) -> _FakeTensor:
        new_nested = self._ew(other, lambda x, y: x + y).data
        if isinstance(self.data, list):
            self.data[:] = new_nested
        else:
            self.data = new_nested
        return self

    def __add__(self, other: Any) -> _FakeTensor:
        return self._ew(other, lambda x, y: x + y)

    def __mul__(self, other: Any) -> _FakeTensor:
        return self._ew(other, lambda x, y: x * y)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> _FakeTensor:
        return self._ew(scalar, lambda x, y: x / y)

    def abs(self) -> _FakeTensor:
        return _FakeTensor(_reshape([abs(x) for x in _flatten(self.data)], self.shape), self.dtype, str(self.device))

    def sum(self) -> _FakeTensor:
        return _FakeTensor(sum(_flatten(self.data)), self.dtype, str(self.device))

    def all(self) -> _FakeTensor:
        return _FakeTensor(1.0 if all(bool(x) for x in _flatten(self.data)) else 0.0, "bool", str(self.device))

    def item(self) -> float:
        return float(self.data) if not isinstance(self.data, list) else float(_flatten(self.data)[0])

    def __getitem__(self, idx: int) -> Any:
        val = self.data[idx]
        return _FakeTensor(val, self.dtype, str(self.device)) if isinstance(val, list) else val

    def __setitem__(self, idx: int, val: Any) -> None:
        self.data[idx] = val.data if isinstance(val, _FakeTensor) else val


def _fake_matmul(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
    if a.ndim == 2 and b.ndim == 2:
        m, k = a.shape
        k2, n = b.shape
        assert k == k2
        return _FakeTensor(
            [[sum(a.data[i][p] * b.data[p][j] for p in range(k)) for j in range(n)] for i in range(m)],
            a.dtype,
            str(a.device),
        )
    if a.ndim == 3 and b.ndim == 2:
        return _FakeTensor(
            [_fake_matmul(_FakeTensor(a.data[bi], a.dtype, str(a.device)), b).data for bi in range(a.shape[0])],
            a.dtype,
            str(a.device),
        )
    raise NotImplementedError(f"Unsupported shapes {a.shape} @ {b.shape}")


def _build_fake_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.bfloat16, mod.float32, mod.float64, mod.long, mod.bool = "bfloat16", "float32", "float64", "long", "bool"
    mod.Tensor, mod.device, mod.matmul, mod.no_grad = _FakeTensor, _FakeDevice, _fake_matmul, contextlib.nullcontext
    mod.tensor = lambda v, dtype="float32", device="cpu": _FakeTensor(v, dtype, device)
    mod.arange = lambda n, dtype="long", device="cpu": _FakeTensor(list(range(int(n))), dtype, device)
    mod.zeros = lambda sh, dtype="float64", device="cpu": _FakeTensor(
        _reshape([0.0] * math.prod(sh), tuple(sh)), dtype, device
    )
    mod.isfinite = lambda t: _FakeTensor(
        _reshape([1.0 if math.isfinite(x) else 0.0 for x in _flatten(t.data)], t.shape), "bool", str(t.device)
    )
    mod.save = lambda obj, dst: (
        dst.write(pickle.dumps(obj)) if hasattr(dst, "write") else pathlib.Path(dst).write_bytes(pickle.dumps(obj))
    )
    mod.load = lambda path, **_kw: pickle.loads(pathlib.Path(path).read_bytes())
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        set_device=lambda _i: None,
        empty_cache=lambda: None,
        device_count=lambda: 0,
        memory_allocated=lambda _d=0: 0,
        mem_get_info=lambda _i=0: (24 * 1024**3, 24 * 1024**3),
    )
    return mod


class _HookHandle:
    def __init__(self, hooks: list[Any], fn: Any) -> None:
        self._hooks, self._fn = hooks, fn

    def remove(self) -> None:
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


class _FakeLinear:
    def __init__(self, w_rows: list[list[float]]) -> None:
        self.weight = _FakeTensor(w_rows, "float32", "cpu")
        self._hooks: list[Any] = []

    def register_forward_hook(self, fn: Any) -> _HookHandle:
        self._hooks.append(fn)
        return _HookHandle(self._hooks, fn)

    def __call__(self, x: _FakeTensor) -> _FakeTensor:
        out = _fake_matmul(x, self.weight.T)
        for fn in list(self._hooks):
            fn(self, (x,), out)
        return out


def _mk_mat(r: int, c: int, off: float, fn: Any, scale: float = 0.35) -> list[list[float]]:
    return [[fn(off + i * 0.5 + j * 0.3) * scale for j in range(c)] for i in range(r)]


class _FakeDenseLayer:
    def __init__(self, d: int, inter: int, seed_off: float) -> None:
        self.device_history: list[str] = []
        self.layer_tag = "dense_full"
        wq = _mk_mat(d, d, seed_off, math.sin)
        self.self_attn = types.SimpleNamespace(
            q_proj=_FakeLinear(wq),
            k_proj=_FakeLinear(wq),
            v_proj=_FakeLinear(wq),
            o_proj=_FakeLinear(_mk_mat(d, d, seed_off + 1.0, math.cos)),
        )
        self.mlp = types.SimpleNamespace(
            gate_proj=_FakeLinear(_mk_mat(inter, d, seed_off + 2.0, math.sin)),
            up_proj=_FakeLinear(_mk_mat(inter, d, seed_off + 3.0, math.cos)),
            down_proj=_FakeLinear(_mk_mat(d, inter, seed_off + 4.0, math.sin)),
        )

    def to(self, dev: Any) -> _FakeDenseLayer:
        self.device_history.append(str(dev))
        return self

    def forward(
        self,
        hidden_states: _FakeTensor,
        *,
        custom_scale: _FakeTensor | None = None,
        use_cache: bool = False,
    ) -> tuple[_FakeTensor]:
        _ = use_cache
        h_in = hidden_states * custom_scale if custom_scale is not None else hidden_states
        q = self.self_attn.q_proj(h_in)
        _ = self.self_attn.k_proj(h_in), self.self_attn.v_proj(h_in)
        h1 = h_in + self.self_attn.o_proj(q)
        return (h1 + self.mlp.down_proj(self.mlp.gate_proj(h1) * self.mlp.up_proj(h1)),)

    __call__ = forward


class _FakeMoeLayer:
    def __init__(self, d: int, inter: int, n_experts: int) -> None:
        self.device_history: list[str] = []
        self.layer_tag = "moe_sliding"
        self.mlp = types.SimpleNamespace(
            experts=[
                types.SimpleNamespace(
                    gate_proj=_FakeLinear(_mk_mat(inter, d, e + 1.1, math.sin, 0.3)),
                    up_proj=_FakeLinear(_mk_mat(inter, d, e + 2.2, math.cos, 0.3)),
                    down_proj=_FakeLinear(_mk_mat(d, inter, e + 3.3, math.sin, 0.3)),
                )
                for e in range(n_experts)
            ]
        )

    def to(self, dev: Any) -> _FakeMoeLayer:
        self.device_history.append(str(dev))
        return self

    def forward(
        self,
        hidden_states: _FakeTensor,
        *,
        custom_scale: _FakeTensor | None = None,
        use_cache: bool = False,
    ) -> tuple[_FakeTensor]:
        _ = use_cache
        h_in = hidden_states * custom_scale if custom_scale is not None else hidden_states
        bs, seq, d = h_in.shape
        n_exp = len(self.mlp.experts)
        out_rows: list[list[list[float]]] = []
        for bi in range(bs):
            seq_rows: list[list[float]] = []
            for si in range(seq):
                tok = _FakeTensor([h_in.data[bi][si]], "float32", str(h_in.device))
                em = self.mlp.experts[(bi + si) % n_exp]
                y = em.down_proj(em.gate_proj(tok) * em.up_proj(tok))
                seq_rows.append([h_in.data[bi][si][k] + y.data[0][k] for k in range(d)])
            out_rows.append(seq_rows)
        return (_FakeTensor(out_rows, "float32", str(h_in.device)),)

    __call__ = forward


class _FakeHybridModel:
    """Synthetic model testing custom embedding scaling + per-layer custom kwargs + attribute proxy."""

    def __init__(
        self,
        *,
        vocab: int = 32,
        d: int = 4,
        inter: int = 6,
        tied: bool = False,
        cfg_tie: bool | None = None,
        embed_mult: float = 2.5,
    ) -> None:
        tie_val = tied if cfg_tie is None else cfg_tie
        self.config = types.SimpleNamespace(tie_word_embeddings=tie_val, hidden_size=d, model_type="custom")
        self.embed_mult = embed_mult
        emb_w = _FakeTensor(
            [[math.sin(v * 0.9 + j * 0.4) + 0.15 * (j + 1) for j in range(d)] for v in range(vocab)],
            "float32",
            "cpu",
        )
        norm_sc = [1.0 + 0.05 * i for i in range(d)]

        class _Norm:
            def to(self, _dev: Any) -> _Norm:
                return self

            def __call__(self, x: _FakeTensor) -> _FakeTensor:
                return _FakeTensor(
                    [[[row[j] * norm_sc[j] for j in range(d)] for row in b] for b in x.data],
                    "float32",
                    str(x.device),
                )

        class _Emb:
            weight = emb_w

            def __call__(self, ids: _FakeTensor) -> _FakeTensor:
                return _FakeTensor(
                    [[list(emb_w.data[int(t) % vocab]) for t in row] for row in ids.data],
                    "float32",
                    str(ids.device),
                )

        self.model = types.SimpleNamespace(
            embed_tokens=_Emb(),
            layers=[_FakeDenseLayer(d, inter, 0.5), _FakeMoeLayer(d, inter, 2)],
            norm=_Norm(),
        )
        if tied:
            self.lm_head = _FakeLinear(emb_w.data)
            self.lm_head.weight = emb_w
        else:
            self.lm_head = _FakeLinear(
                [[math.cos(v * 0.3 + j * 0.7) * 0.25 for j in range(d)] for v in range(vocab)]
            )

    def get_input_embeddings(self) -> Any:
        return self.model.embed_tokens

    def eval(self) -> _FakeHybridModel:
        return self

    def to(self, _dev: Any) -> _FakeHybridModel:
        return self

    def __call__(self, input_ids: _FakeTensor, use_cache: bool = False) -> _FakeTensor:
        h = self.model.embed_tokens(input_ids) * self.embed_mult
        bs, seq, d = h.shape
        scale_map = {
            "dense_full": _FakeTensor([[[1.1 for _ in range(d)] for _ in range(seq)] for _ in range(bs)]),
            "moe_sliding": _FakeTensor([[[0.9 for _ in range(d)] for _ in range(seq)] for _ in range(bs)]),
        }
        for layer in self.model.layers:
            # Mirrors Gemma2/Qwen3.5 backbone reading layer attributes before calling layer(...)
            sc = scale_map[layer.layer_tag]
            h = layer(h, custom_scale=sc, use_cache=use_cache)[0]
        return self.lm_head(self.model.norm(h))


def _max_abs_diff(a: _FakeTensor, b: _FakeTensor) -> float:
    fa, fb = _flatten(a.data), _flatten(b.data)
    assert len(fa) == len(fb) and a.shape == b.shape
    return max((abs(x - y) for x, y in zip(fa, fb)), default=0.0)


class TestCalibrateHessianCliValidation(unittest.TestCase):
    """Strict CLI parsing, `--json` error boundary, and config wiring tests (pure stdlib)."""

    def test_new_calibrate_flags_defaults_and_alias(self) -> None:
        parser = cli.build_parser()
        ns = parser.parse_args(["calibrate", "./m", "--corpus", "c.jsonl", "--target", "2.5=./o"])
        self.assertEqual(
            (ns.hessians_only, ns.stream_layers, ns.trust_remote_code, ns.gpus, ns.device),
            (False, False, False, None, None),
        )
        ns_ho = parser.parse_args([
            "calibrate",
            "./m",
            "--corpus",
            "c.jsonl",
            "--hessians-only",
            "--save-hessians-dir",
            "./hdir",
            "--stream-layers",
            "--trust-remote-code",
        ])
        self.assertEqual(
            (ns_ho.hessians_only, ns_ho.stream_layers, ns_ho.trust_remote_code, ns_ho.save_hessians_dir),
            (True, True, True, "./hdir"),
        )

    def test_hessians_only_and_gpus_validation_inside_json_error_boundary(self) -> None:
        base = ["calibrate", "./m", "--corpus", "c.jsonl"]
        cases = (
            (["--hessians-only"], "--save-hessians-dir"),
            (["--hessians-only", "--save-hessians-dir", "  "], "--save-hessians-dir"),
            (["--hessians-only", "--save-hessians-dir", "./h", "--target", "2.5=./o"], "cannot be combined"),
            ([], "--target"),
            (["--target", "2.5=./o", "--gpus", ""], "--gpus"),
            (["--target", "2.5=./o", "--gpus", "0,bad"], "--gpus"),
            (["--target", "2.5=./o", "--gpus", "0,0"], "duplicate"),
            (["--target", "2.5=./o", "--gpus", "0,1", "--device", "cuda:0"], "cannot combine --device and --gpus"),
            (["--hessians-only", "--save-hessians-dir", "./h", "--stream-layers", "--gpus", "0,1"], "--stream-layers"),
        )
        for extra, expected_sub in cases:
            rc, out, err = _run_cli([*base, *extra, "--json"])
            self.assertEqual(rc, 2, f"Expected exit 2 for {extra}, got rc={rc} out={out!r} err={err!r}")
            self.assertEqual(err, "")
            self.assertNotIn("Traceback", out)
            payload = json.loads(out)
            self.assertFalse(payload["ok"])
            self.assertIn(expected_sub, payload["error"])

        with self.assertRaises(_cli_util.CliUsageError):
            cli.main([*base, "--hessians-only", "--debug"])

    def test_multi_gpu_requires_accelerate_and_wires_config(self) -> None:
        from utq import calibrate as utq_cal

        with mock.patch.object(
            importlib.util, "find_spec", side_effect=lambda n: None if n == "accelerate" else object()
        ):
            rc, out, err = _run_cli([
                "calibrate",
                "./m",
                "--corpus",
                "c.jsonl",
                "--hessians-only",
                "--save-hessians-dir",
                "./h",
                "--gpus",
                "0,1",
                "--json",
            ])
        self.assertEqual(rc, 2)
        self.assertEqual(err, "")
        self.assertIn("accelerate", json.loads(out)["error"])

        from utq.discover import build_discovery_report, init_operator_key, sign_discovery_report

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        model = root / "model"
        model.mkdir()
        header = b'{"layers.0.fc1.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[0,512]}}'
        (model / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
        key = init_operator_key(root / "operator.key")
        report = root / "signed.json"
        report.write_text(json.dumps(sign_discovery_report(
            build_discovery_report(model), key_file=key, operator="test", allow_remote_code=True
        )), encoding="utf-8")
        captured: list[CalibrationConfig] = []

        def _fake_run(cfg: CalibrationConfig) -> dict[str, Any]:
            captured.append(cfg)
            return {
                "mode": "hessians_only",
                "save_hessians_dir": str(cfg.save_hessians_dir),
                "layers": [0, 1],
                "lm_head_hessian": {"captured": True, "file": "hessian_lm_head.pt"},
                "total_elapsed_s": 0.4,
            }

        with (
            mock.patch.object(importlib.util, "find_spec", return_value=object()),
            mock.patch.object(utq_cal, "run_calibration", side_effect=_fake_run),
        ):
            rc_j, out_j, err_j = _run_cli([
                "calibrate",
                str(model),
                "--discovery-report", str(report),
                "--discovery-key-file", str(key),
                "--corpus",
                "c.jsonl",
                "--hessians-only",
                "--save-hessians-dir",
                "./hdir",
                "--stream-layers",
                "--trust-remote-code",
                "--json",
            ])
            rc_p, out_p, err_p = _run_cli([
                "calibrate",
                "./m",
                "--corpus",
                "c.jsonl",
                "--hessians-only",
                "--save-hessians-dir",
                "./hdir",
                "--gpus",
                "1,2",
            ])
        self.assertEqual((rc_j, err_j, json.loads(out_j)["mode"]), (0, "", "hessians_only"))
        self.assertEqual((rc_p, err_p), (0, ""))
        self.assertIn("Captured 2 layer Hessian(s)", out_p)
        self.assertIn("hessian_lm_head.pt", out_p)
        cfg0, cfg1 = captured
        self.assertEqual(
            (cfg0.hessians_only, cfg0.stream_layers, cfg0.trust_remote_code, cfg0.out_dirs),
            (True, True, True, {}),
        )
        self.assertEqual((cfg1.gpus, cfg1.device_id, cfg1.trust_remote_code), ([1, 2], 1, False))


class TestCalibrateLoaderAndTrustRemoteCode(unittest.TestCase):
    """Verify `--trust-remote-code` fail-closed default, CPU streaming load, and multi-GPU `max_memory`."""

    def test_trust_remote_code_default_false_opt_in_and_loader_modes(self) -> None:
        fake_torch = _build_fake_torch()
        fake_torch.cuda.is_available = lambda: True
        fake_torch.cuda.device_count = lambda: 4
        fake_torch.cuda.mem_get_info = lambda gid: ((16 + gid) * 1024**3, 24 * 1024**3)
        calls: dict[str, list[dict[str, Any]]] = {"tok": [], "cfg": [], "model": []}

        class _DummyModel:
            def __init__(self) -> None:
                self.to_calls: list[Any] = []

            def to(self, dev: Any) -> _DummyModel:
                self.to_calls.append(dev)
                return self

            def eval(self) -> _DummyModel:
                return self

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(
            from_pretrained=lambda p, **kw: calls["tok"].append({"path": p, **kw}) or object()
        )
        fake_tf.AutoConfig = types.SimpleNamespace(
            from_pretrained=lambda p, **kw: (
                calls["cfg"].append({"path": p, **kw}) or types.SimpleNamespace(architectures=["LlamaForCausalLM"])
            )
        )
        fake_tf.AutoModelForCausalLM = types.SimpleNamespace(
            from_pretrained=lambda p, **kw: (calls["model"].append({"path": p, **kw}) or _DummyModel())
        )

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf}),
            mock.patch.object(importlib.util, "find_spec", return_value=object()),
        ):
            _, m_def = _load_hf_model(pathlib.Path("/tmp/m"), 0)
            self.assertEqual(
                (
                    calls["tok"][-1]["trust_remote_code"],
                    calls["cfg"][-1]["trust_remote_code"],
                    calls["model"][-1]["trust_remote_code"],
                    calls["model"][-1]["device_map"],
                    m_def.to_calls,
                ),
                (False, False, False, {"": 0}, []),
            )
            _, m_stream = _load_hf_model(pathlib.Path("/tmp/m"), 0, trust_remote_code=True, stream_layers=True)
            self.assertEqual(
                (
                    calls["tok"][-1]["trust_remote_code"],
                    calls["cfg"][-1]["trust_remote_code"],
                    calls["model"][-1]["trust_remote_code"],
                    calls["model"][-1]["device_map"],
                    m_stream.to_calls,
                ),
                (True, True, True, {"": "cpu"}, []),
            )
            _, m_mgpu = _load_hf_model(pathlib.Path("/tmp/m"), 1, gpus=[1, 3])
            mm = calls["model"][-1]["max_memory"]
            self.assertEqual(calls["model"][-1]["device_map"], "auto")
            self.assertEqual(set(mm.keys()), {1, 3})
            self.assertNotIn(0, mm)
            self.assertNotIn(2, mm)
            self.assertEqual(m_mgpu.to_calls, [])


class TestCalibrateHessianBuilderAndStreamParityOffline(unittest.TestCase):
    """Pure-stdlib synthetic dense+MoE+`lm_head` Hessian capture, tied skip, stale-file, and Catcher parity tests."""

    def test_lm_head_accumulator_zero_tokens_tied_alias_and_composite_vlm_untied(self) -> None:
        fake_torch = _build_fake_torch()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(RuntimeError, "0 tokens"):
                LmHeadHessianAccumulator("lm_head").finalize()

            # Aliased weights -> tied_embeddings
            pfx, mod, reason = discover_lm_head(_FakeHybridModel(tied=True))
            self.assertEqual((pfx, mod, reason), ("lm_head", None, "tied_embeddings"))

            m_alias = _FakeHybridModel(tied=False)
            m_alias.lm_head.weight = m_alias.model.embed_tokens.weight
            self.assertEqual(discover_lm_head(m_alias)[1:], (None, "tied_embeddings"))

            # Composite VLM: outer config sets tie_word_embeddings=True, but live weights are distinct -> untied!
            m_vlm_untied = _FakeHybridModel(tied=False, cfg_tie=True)
            pfx_v, mod_v, reason_v = discover_lm_head(m_vlm_untied)
            self.assertEqual((pfx_v, reason_v), ("lm_head", "ok"))
            self.assertIs(mod_v, m_vlm_untied.lm_head)

            # Fallback to config when embedding module cannot be inspected
            m_no_emb = types.SimpleNamespace(
                config=types.SimpleNamespace(tie_word_embeddings=True),
                lm_head=_FakeLinear([[1.0, 0.0]]),
            )
            self.assertEqual(discover_lm_head(m_no_emb), ("lm_head", None, "tied_embeddings"))

    def test_catcher_fails_closed_when_layer0_unreached_and_restores_layers(self) -> None:
        fake_torch = _build_fake_torch()
        orig0 = _FakeDenseLayer(4, 6, 0.1)
        layers = [orig0]

        class _BypassModel:
            def __init__(self) -> None:
                self.model = types.SimpleNamespace(layers=layers, norm=lambda x: x)

            def __call__(self, input_ids: Any, use_cache: bool = False) -> Any:
                _ = (input_ids, use_cache)
                return _FakeTensor([[0.0]])

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(RuntimeError, "never reached model.layers.0"):
                stream_calibrate_layers(
                    model=_BypassModel(),
                    layers_mod=layers,
                    layer_pfx="model.layers",
                    capture_layer_ids=[0],
                    layers_per_wave=1,
                    use_moe_on_layer={0: False},
                    moe_specs={},
                    moe_act_mode=0,
                    moe_swiglu_limit=0.0,
                    moe_linear_beta=0.0,
                    cal_docs=[_FakeTensor([[1, 2, 3]])],
                    device=_FakeDevice("cpu"),
                    lm_head_acc=None,
                    on_wave_captured=lambda *_a: None,
                )
        # Original layer must always be restored even on error
        self.assertIs(layers[0], orig0)

    def test_hessians_only_catcher_parity_and_no_stale_files_blessed(self) -> None:
        fake_torch = _build_fake_torch()
        with tempfile.TemporaryDirectory(prefix="utq_cal_hbuilder_") as td:
            root = pathlib.Path(td)
            mdir = root / "tiny-hybrid-model"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps({"model_type": "custom", "hidden_size": 4}), encoding="utf-8")
            cal_p = root / "calib.jsonl"
            cal_p.write_text(
                "\n".join(json.dumps({"text": " ".join(f"w{d}_{i}" for i in range(72))}) for d in range(2)) + "\n",
                encoding="utf-8",
            )
            fake_tok = types.SimpleNamespace(
                encode=lambda txt, add_special_tokens=False: [sum(ord(ch) for ch in t) % 32 for t in txt.split()]
            )

            # Pre-seed stale files into h_tied to verify stale files are never blessed (and stale lm_head removed)
            h_tied_dir = root / "h_tied"
            h_tied_dir.mkdir()
            (h_tied_dir / "layer_999.pt").write_bytes(b"stale-layer")
            (h_tied_dir / "hessian_lm_head.pt").write_bytes(b"stale-lm-head")

            def _run_mode(name: str, *, stream: bool, tied: bool) -> tuple[dict[str, Any], _FakeHybridModel]:
                model = _FakeHybridModel(vocab=32, d=4, inter=6, tied=tied, embed_mult=3.25)
                cfg = CalibrationConfig(
                    model_dir=mdir,
                    cal_path=cal_p,
                    out_dirs={},
                    cal_docs=2,
                    cal_len=8,
                    layers_per_wave=1,
                    save_hessians_dir=root / name,
                    hessians_only=True,
                    stream_layers=stream,
                    trust_remote_code=False,
                )
                with (
                    mock.patch.dict(sys.modules, {"torch": fake_torch}),
                    mock.patch("utq.calibrate.runner._load_hf_model", return_value=(fake_tok, model)),
                ):
                    return run_calibration(cfg), model

            sum_eager, _ = _run_mode("h_eager", stream=False, tied=False)
            sum_stream, m_stream = _run_mode("h_stream", stream=True, tied=False)
            sum_tied, _ = _run_mode("h_tied", stream=False, tied=True)

            for layer in m_stream.model.layers:
                self.assertGreaterEqual(len(layer.device_history), 2)
                self.assertEqual(layer.device_history[-1], "cpu")

            h_eager_dir, h_stream_dir = root / "h_eager", root / "h_stream"
            self.assertEqual(resolve_lm_head_hessian_path(None, h_eager_dir), h_eager_dir / "hessian_lm_head.pt")
            self.assertEqual(resolve_lm_head_hessian_path(None, h_stream_dir), h_stream_dir / "hessian_lm_head.pt")

            # Stale hessian_lm_head.pt must be removed and stale layer_999.pt excluded from meta & MANIFEST
            self.assertIsNone(resolve_lm_head_hessian_path(None, h_tied_dir))
            self.assertFalse((h_tied_dir / "hessian_lm_head.pt").exists())
            self.assertEqual(sum_tied["lm_head_hessian"]["reason"], "tied_embeddings")
            tied_meta = json.loads((h_tied_dir / "hessian_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(tied_meta["layer_files"], ["layer_000.pt", "layer_001.pt"])
            tied_manifest_names = [
                ln.split("  ", 1)[1]
                for ln in (h_tied_dir / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(tied_manifest_names, ["hessian_meta.json", "layer_000.pt", "layer_001.pt"])

            for hdir, summ in ((h_eager_dir, sum_eager), (h_stream_dir, sum_stream)):
                self.assertEqual(summ["mode"], "hessians_only")
                self.assertTrue(summ["lm_head_hessian"]["captured"])
                self.assertEqual(summ["lm_head_hessian"]["n_tokens"], 16)
                meta = json.loads((hdir / "hessian_meta.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["format"], "utq.hessian_pack.v1")
                self.assertFalse(meta["trust_remote_code"])
                self.assertEqual(meta["layer_files"], ["layer_000.pt", "layer_001.pt"])
                listed = {}
                for ln in (hdir / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
                    dig, fname = ln.split("  ", 1)
                    listed[fname] = dig
                    self.assertEqual(dig, hashlib.sha256((hdir / fname).read_bytes()).hexdigest())
                self.assertEqual(
                    sorted(listed.keys()),
                    ["hessian_lm_head.pt", "hessian_meta.json", "layer_000.pt", "layer_001.pt"],
                )

            l0_e, l0_s = fake_torch.load(h_eager_dir / "layer_000.pt"), fake_torch.load(h_stream_dir / "layer_000.pt")
            self.assertEqual(sorted(l0_e.keys()), sorted(l0_s.keys()))
            for k in l0_e:
                self.assertLess(_max_abs_diff(l0_e[k], l0_s[k]), 1e-12)

            l1_e, l1_s = fake_torch.load(h_eager_dir / "layer_001.pt"), fake_torch.load(h_stream_dir / "layer_001.pt")
            for k in ("gate_up", "down", "hits"):
                self.assertLess(_max_abs_diff(l1_e[k], l1_s[k]), 1e-12)

            lm_e = fake_torch.load(h_eager_dir / "hessian_lm_head.pt")
            lm_s = fake_torch.load(h_stream_dir / "hessian_lm_head.pt")
            self.assertEqual((lm_e["n_tokens"], lm_e["hidden_size"]), (lm_s["n_tokens"], 4))
            self.assertLess(_max_abs_diff(lm_e["H"], lm_s["H"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
