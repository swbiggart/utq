# SPDX-License-Identifier: Apache-2.0
"""Real PyTorch & Hugging Face `transformers` eager-vs-`--stream-layers` FP64 Hessian parity tests."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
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

from utq.calibrate import CalibrationConfig, run_calibration  # noqa: E402
from utq.embed_head.plan import resolve_lm_head_hessian_path  # noqa: E402


def _build_real_torch_tiny_hybrid_model(dtype: Any) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Rotary(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.register_buffer("inv_freq", torch.linspace(0.1, 1.0, d))

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ang = position_ids.to(dtype=torch.float32).unsqueeze(-1) * self.inv_freq
            return torch.cos(ang).to(dtype=x.dtype), torch.sin(ang).to(dtype=x.dtype)

    class _DenseBlock(nn.Module):
        def __init__(self, d: int, inter: int) -> None:
            super().__init__()
            self.self_attn, self.mlp = nn.Module(), nn.Module()
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self.self_attn, nm, nn.Linear(d, d, bias=False, dtype=dtype))
            self.mlp.gate_proj = nn.Linear(d, inter, bias=False, dtype=dtype)
            self.mlp.up_proj = nn.Linear(d, inter, bias=False, dtype=dtype)
            self.mlp.down_proj = nn.Linear(inter, d, bias=False, dtype=dtype)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            position_embeddings: Any = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor]:
            _ = (position_ids, use_cache)
            q = self.self_attn.q_proj(hidden_states)
            k = self.self_attn.k_proj(hidden_states)
            v = self.self_attn.v_proj(hidden_states)
            if position_embeddings is not None:
                q, k = q * position_embeddings[0], k * position_embeddings[0]
            sc = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(q.shape[-1]))
            if attention_mask is not None:
                sc = sc + attention_mask.squeeze(1)
            h = hidden_states + self.self_attn.o_proj(torch.matmul(F.softmax(sc.float(), dim=-1).to(v.dtype), v))
            return (h + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)),)

    class _MoeBlock(nn.Module):
        def __init__(self, d: int, inter: int, n_exp: int = 2) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = nn.ModuleList()
            for _ in range(n_exp):
                em = nn.Module()
                em.gate_proj = nn.Linear(d, inter, bias=False, dtype=dtype)
                em.up_proj = nn.Linear(d, inter, bias=False, dtype=dtype)
                em.down_proj = nn.Linear(inter, d, bias=False, dtype=dtype)
                self.mlp.experts.append(em)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            position_embeddings: Any = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor]:
            _ = (attention_mask, position_ids, position_embeddings, use_cache)
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            out = torch.zeros_like(flat)
            for e_i, em in enumerate(self.mlp.experts):
                idx = torch.arange(e_i, flat.shape[0], len(self.mlp.experts), device=flat.device)
                xe = flat.index_select(0, idx)
                out.index_copy_(0, idx, em.down_proj(F.silu(em.gate_proj(xe)) * em.up_proj(xe)))
            return (hidden_states + out.reshape_as(hidden_states),)

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 16, inter: int = 24) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                tie_word_embeddings=False,
                hidden_size=d,
                model_type="llama",
                _attn_implementation="eager",
            )
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d, dtype=dtype)
            self.model.rotary_emb = _Rotary(d)
            self.model.layers = nn.ModuleList([_DenseBlock(d, inter), _MoeBlock(d, inter, 2)])
            self.model.norm = nn.LayerNorm(d, dtype=dtype)
            self.lm_head = nn.Linear(d, vocab, bias=False, dtype=dtype)

        def get_input_embeddings(self) -> Any:
            return self.model.embed_tokens

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            s = int(input_ids.shape[1])
            pos_ids = torch.arange(s, dtype=torch.long, device=h.device).unsqueeze(0)
            pos_emb = self.model.rotary_emb(h, pos_ids)
            min_v = float(torch.finfo(h.dtype).min)
            mask = torch.triu(torch.full((1, 1, s, s), min_v, dtype=h.dtype, device=h.device), diagonal=1)
            for layer in self.model.layers:
                h = layer(
                    h,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                    use_cache=use_cache,
                )[0]
            return self.lm_head(self.model.norm(h))

    torch.manual_seed(12345)
    return _TinyLM()


def _assert_hessian_dirs_match(
    tc: unittest.TestCase,
    h_eager: pathlib.Path,
    h_stream: pathlib.Path,
    *,
    n_layers: int,
    hidden_size: int,
    tol: float,
    tag: str,
) -> None:
    from utq.embed_head.plan import load_lm_head_hessian
    from utq.pipeline.config import _load_layer_hessians

    lm_e = load_lm_head_hessian(resolve_lm_head_hessian_path(None, h_eager), expected_dim=hidden_size)
    lm_s = load_lm_head_hessian(resolve_lm_head_hessian_path(None, h_stream), expected_dim=hidden_size)
    lm_rel = float((lm_e - lm_s).norm().item() / max(1e-12, lm_e.norm().item()))
    tc.assertLess(lm_rel, tol, f"[{tag}] lm_head streamed vs eager rel_err={lm_rel:.3e} >= {tol}")

    for lid in range(n_layers):
        de = _load_layer_hessians(h_eager, lid, shrink_alpha=200.0)
        ds = _load_layer_hessians(h_stream, lid, shrink_alpha=200.0)
        tc.assertEqual(sorted(de.keys()), sorted(ds.keys()), f"[{tag}] L{lid} keys mismatch")
        for k in de:
            rel = float((de[k] - ds[k]).norm().item() / max(1e-12, de[k].norm().item()))
            tc.assertLess(rel, tol, f"[{tag}] L{lid} {k} streamed vs eager rel_err={rel:.3e} >= {tol}")


class TestCalibrateStreamParityTorchAndGpu(unittest.TestCase):
    """Real-PyTorch CPU & opt-in live-CUDA (`UTQ_RUN_CALIBRATE_STREAM_GPU=1`) streaming parity tests."""

    def _run_real_torch_parity(self, *, use_cuda: bool) -> None:
        import torch

        dtype = torch.bfloat16 if use_cuda else torch.float32
        tol = 1e-5 if use_cuda else 1e-6

        with tempfile.TemporaryDirectory(prefix="utq_cal_real_parity_") as td:
            root = pathlib.Path(td)
            mdir = root / "tiny-lm"
            mdir.mkdir()
            (mdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "hidden_size": 16, "tie_word_embeddings": False}),
                encoding="utf-8",
            )
            cal_p = root / "calib.jsonl"
            cal_p.write_text(
                "\n".join(json.dumps({"text": " ".join(f"tok{i + d * 7}" for i in range(80))}) for d in range(3))
                + "\n",
                encoding="utf-8",
            )
            tok = types.SimpleNamespace(
                encode=lambda txt, add_special_tokens=False: [sum(ord(c) for c in w) % 64 for w in txt.split()]
            )

            m_eager = _build_real_torch_tiny_hybrid_model(dtype)
            m_stream = _build_real_torch_tiny_hybrid_model(dtype)
            m_stream.load_state_dict(m_eager.state_dict())
            if use_cuda:
                m_eager = m_eager.to("cuda:0")

            h_eager, h_stream = root / "h_eager", root / "h_stream"
            for stream_flag, mdl, out_d in ((False, m_eager, h_eager), (True, m_stream, h_stream)):
                cfg = CalibrationConfig(
                    model_dir=mdir,
                    cal_path=cal_p,
                    out_dirs={},
                    cal_docs=3,
                    cal_len=16,
                    layers_per_wave=1,
                    save_hessians_dir=out_d,
                    hessians_only=True,
                    stream_layers=stream_flag,
                    device="cuda:0" if use_cuda else "cpu",
                )
                with mock.patch("utq.calibrate.runner._load_hf_model", return_value=(tok, mdl)):
                    run_calibration(cfg)

            _assert_hessian_dirs_match(
                self,
                h_eager,
                h_stream,
                n_layers=2,
                hidden_size=16,
                tol=tol,
                tag="hybrid_cuda" if use_cuda else "hybrid_cpu",
            )

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_stream_vs_eager_real_torch_cpu_parity(self) -> None:
        self._run_real_torch_parity(use_cuda=False)

    @unittest.skipUnless(
        os.environ.get("UTQ_RUN_CALIBRATE_STREAM_GPU", "").strip() == "1",
        "Set UTQ_RUN_CALIBRATE_STREAM_GPU=1 on a CUDA host to run live GPU streaming parity",
    )
    def test_live_cuda_stream_vs_eager_parity(self) -> None:
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        self._run_real_torch_parity(use_cuda=True)


class TestRealTransformersStreamParity(unittest.TestCase):
    """Real HF `transformers` Llama, Granite (`embedding_multiplier`), Gemma2/Qwen2 (`sliding_window`) parity."""

    @unittest.skipIf(
        importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
        "torch and transformers required for real HF Catcher parity test",
    )
    def test_real_transformers_architectures_eager_vs_stream_layers(self) -> None:
        import copy
        import torch
        import transformers

        use_cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if use_cuda else torch.float32
        tol = 1e-5 if use_cuda else 1e-6

        specs: list[tuple[str, Any, Any]] = [
            (
                "llama",
                transformers.LlamaConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    tie_word_embeddings=False,
                    attn_implementation="eager",
                ),
                transformers.LlamaForCausalLM,
            ),
            (
                "granite_emb_mult",
                transformers.GraniteConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    embedding_multiplier=12.0,
                    residual_multiplier=0.22,
                    logits_scaling=16.0,
                    tie_word_embeddings=False,
                    attn_implementation="eager",
                ),
                transformers.GraniteForCausalLM,
            ),
            (
                "gemma2_sliding_window",
                transformers.Gemma2Config(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    sliding_window=8,
                    tie_word_embeddings=False,
                    attn_implementation="eager",
                ),
                transformers.Gemma2ForCausalLM,
            ),
            (
                "qwen2_sliding_window",
                transformers.Qwen2Config(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    use_sliding_window=True,
                    sliding_window=8,
                    max_window_layers=1,
                    tie_word_embeddings=False,
                    attn_implementation="eager",
                ),
                transformers.Qwen2ForCausalLM,
            ),
        ]

        with tempfile.TemporaryDirectory(prefix="utq_cal_hf_real_") as td:
            root = pathlib.Path(td)
            cal_p = root / "calib.jsonl"
            cal_p.write_text(
                "\n".join(json.dumps({"text": " ".join(f"t{i + d * 11}" for i in range(80))}) for d in range(3))
                + "\n",
                encoding="utf-8",
            )
            tok = types.SimpleNamespace(
                encode=lambda txt, add_special_tokens=False: [sum(ord(c) for c in w) % 64 for w in txt.split()]
            )

            for tag, hf_cfg, model_cls in specs:
                mdir = root / f"model_{tag}"
                mdir.mkdir()
                (mdir / "config.json").write_text(hf_cfg.to_json_string(), encoding="utf-8")

                torch.manual_seed(2026)
                m_stream = model_cls(hf_cfg).to(dtype=dtype).eval()
                m_eager = copy.deepcopy(m_stream)
                if use_cuda:
                    m_eager = m_eager.to("cuda:0")

                h_eager, h_stream = root / f"h_eager_{tag}", root / f"h_stream_{tag}"
                for stream_flag, mdl, out_d in ((False, m_eager, h_eager), (True, m_stream, h_stream)):
                    cfg = CalibrationConfig(
                        model_dir=mdir,
                        cal_path=cal_p,
                        out_dirs={},
                        cal_docs=3,
                        cal_len=24,
                        layers_per_wave=1,
                        save_hessians_dir=out_d,
                        hessians_only=True,
                        stream_layers=stream_flag,
                        device="cuda:0" if use_cuda else "cpu",
                    )
                    with mock.patch("utq.calibrate.runner._load_hf_model", return_value=(tok, mdl)):
                        run_calibration(cfg)

                _assert_hessian_dirs_match(
                    self,
                    h_eager,
                    h_stream,
                    n_layers=3,
                    hidden_size=32,
                    tol=tol,
                    tag=tag,
                )


class TestStreamCatcherAndResumeHessianPack(unittest.TestCase):
    """Pure-stdlib regressions for Catcher temporary-tensor pinning and resume Hessian manifests."""

    def test_catcher_pins_per_layer_temporary_tensors_against_id_reuse(self) -> None:
        import contextlib
        import gc
        import weakref

        from utq.calibrate.stream import _capture_backbone_inputs, _rehydrate_arg

        class _FakeTensor:
            def __init__(self, value: int, shape: tuple[int, ...] = (1, 4, 8)) -> None:
                self.value = value
                self.shape = shape

            def detach(self) -> _FakeTensor:
                return self

            def cpu(self) -> _FakeTensor:
                return _FakeTensor(self.value, self.shape)

            def to(self, _dev: Any) -> _FakeTensor:
                return self

        class _FakeLayer:
            def forward(self, hidden_states: Any, mask: Any = None, shared: Any = None) -> tuple[Any]:
                _ = (mask, shared)
                return (hidden_states,)

        temp_refs: list[Any] = []

        class _PerLayerTempBackbone:
            def __init__(self, n_layers: int) -> None:
                self.layers = [_FakeLayer() for _ in range(n_layers)]
                self.shared = _FakeTensor(999)

            def __call__(self, input_ids: Any, use_cache: bool = False) -> Any:
                _ = use_cache
                h = input_ids
                for lid, layer in enumerate(self.layers):
                    # Temporary tensor created and dropped on every iteration to force CPython id() reuse.
                    tmp = _FakeTensor(lid)
                    temp_refs.append(weakref.ref(tmp))
                    out = layer(h, mask=tmp, shared=self.shared)
                    del tmp
                    h = out[0] if isinstance(out, tuple) else out
                return h

        fake_torch = types.SimpleNamespace(
            device=lambda s: types.SimpleNamespace(type=s),
            no_grad=contextlib.nullcontext,
        )
        model = _PerLayerTempBackbone(n_layers=6)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            captured = _capture_backbone_inputs(
                model=model,
                layers_mod=model.layers,
                layer_pfx="layers",
                max_stream_lid=5,
                cal_docs=[_FakeTensor(42)],
            )

        self.assertEqual(len(captured), 1)
        doc_cap = captured[0]
        # 6 distinct per-layer masks + 1 shared persistent tensor = 7 pool entries.
        self.assertEqual(len(doc_cap.tensor_pool), 7)
        for lid in range(6):
            call = doc_cap.layer_calls[lid]
            re_kw = _rehydrate_arg(call.kwargs, doc_cap.tensor_pool, "cpu", {})
            self.assertEqual(re_kw["mask"].value, lid)
            self.assertEqual(re_kw["shared"].value, 999)

        # Keepalive list must be dropped once capture returns so no original tensors leak.
        gc.collect()
        self.assertTrue(all(ref() is None for ref in temp_refs))

    def test_quantize_save_hessians_resume_never_blesses_stale_or_unlinks_lm_head(self) -> None:
        from utq.calibrate.hessians import write_hessian_pack_metadata_and_manifest

        with tempfile.TemporaryDirectory(prefix="utq_resume_hpack_") as td:
            root = pathlib.Path(td)

            # Direct helper check: meta["layers"] must match actually present layer_files.
            sub_dir = root / "subset_pack"
            sub_dir.mkdir()
            (sub_dir / "layer_001.pt").write_bytes(b"l1-fresh")
            pack = write_hessian_pack_metadata_and_manifest(
                sub_dir,
                model_dir_name="m",
                model_fingerprint="fp",
                scope="dense",
                layer_ids=[0, 1],
                n_total_layers=2,
                cal_docs=1,
                cal_len=8,
                cal_file_name="cal.jsonl",
                cal_file_sha256="a" * 64,
                cal_shuffle_seed=None,
                trust_remote_code=False,
                stream_layers=False,
                gpus=None,
                lm_head_status={"captured": False, "reason": "no_lm_head", "prefix": None},
            )
            self.assertEqual(pack["meta"]["layers"], [1])
            self.assertEqual(pack["meta"]["layer_files"], ["layer_001.pt"])

            # End-to-end runner resume checks (partial resume and full all_layers_resumed).
            mdir = root / "model"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
            (mdir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            cal_p = root / "cal.jsonl"
            cal_p.write_text(json.dumps({"text": "a b c d e f g h"}) + "\n", encoding="utf-8")

            class _FakeWeight:
                shape = (4, 4)

            class _FakeLin:
                weight = _FakeWeight()

            class _FakeLayer:
                def __init__(self) -> None:
                    self.q_proj = _FakeLin()

                def named_modules(self) -> list[tuple[str, Any]]:
                    return [("", self), ("q_proj", self.q_proj)]

            class _FakeModel:
                def __init__(self) -> None:
                    self.layers = [_FakeLayer(), _FakeLayer()]

            fake_tok = types.SimpleNamespace(encode=lambda txt, add_special_tokens=False: list(range(len(txt.split()))))
            fake_torch = types.SimpleNamespace(
                float32="f32",
                long="i64",
                device=lambda s: types.SimpleNamespace(type="cpu"),
                tensor=lambda rows, dtype=None: types.SimpleNamespace(
                    numel=lambda: len(rows[0]) if rows and isinstance(rows[0], list) else len(rows)
                ),
                cuda=types.SimpleNamespace(
                    is_available=lambda: True,
                    device_count=lambda: 1,
                    set_device=lambda _i: None,
                    get_device_name=lambda _i: "FakeGPU",
                    empty_cache=lambda: None,
                ),
            )

            class _FakeEnc:
                def __init__(self, **_kw: Any) -> None:
                    pass

                def __enter__(self) -> _FakeEnc:
                    return self

                def __exit__(self, *_a: Any) -> None:
                    return None

            def _fake_quant_dense(**kw: Any) -> None:
                cfg_arg, lid = kw["cfg"], kw["lid"]
                if cfg_arg.save_hessians_dir is not None:
                    cfg_arg.save_hessians_dir.mkdir(parents=True, exist_ok=True)
                    (cfg_arg.save_hessians_dir / f"layer_{lid:03d}.pt").write_bytes(f"fresh-{lid}".encode())

            def _fake_waves(**kw: Any) -> None:
                wave = list(kw["target_layers"])
                kw["on_wave"](wave, {}, {}, {}, {}, {lid: [] for lid in wave})

            def _run_resume_case(hdir: pathlib.Path, resumed_lids: set[int]) -> None:
                odir = root / f"out_{hdir.name}"
                odir.mkdir(parents=True, exist_ok=True)
                cfg = CalibrationConfig(
                    model_dir=mdir,
                    cal_path=cal_p,
                    out_dirs={"3.0": odir},
                    cal_docs=1,
                    cal_len=4,
                    layers_per_wave=2,
                    save_hessians_dir=hdir,
                    resume=True,
                    finalize=False,
                )
                model = _FakeModel()
                with (
                    mock.patch.dict(sys.modules, {"torch": fake_torch}),
                    mock.patch("utq.calibrate.runner._load_hf_model", return_value=(fake_tok, model)),
                    mock.patch("utq.calibrate.runner._find_decoder_layers", return_value=("layers", model.layers)),
                    mock.patch("utq.calibrate.runner._discover_layer_moe_spec", return_value=None),
                    mock.patch("utq.calibrate.runner._validate_calibrate_layer_specs", return_value=None),
                    mock.patch("utq.calibrate.runner.ensure_libutq_enc", return_value=root / "libutq_enc.so"),
                    mock.patch("utq.calibrate.runner.get_encoder_source_tag", return_value="fake_enc"),
                    mock.patch("utq.calibrate.runner.make_hadamard_128", return_value=None),
                    mock.patch("utq.calibrate.runner.UtqCudaEncoder", _FakeEnc),
                    mock.patch(
                        "utq.calibrate.runner.try_resume_or_pool_shard",
                        side_effect=lambda *_a, **kw: "resume" if kw["layer_idx"] in resumed_lids else None,
                    ),
                    mock.patch("utq.calibrate.runner.quantize_dense_wave_layer", side_effect=_fake_quant_dense),
                    mock.patch("utq.calibrate.runner._run_calibration_waves", side_effect=_fake_waves),
                ):
                    run_calibration(cfg)

            # Sub-case 1: layer 0 resumed, layer 1 pending -> stale layer_000.pt must NOT be blessed.
            h_partial = root / "h_partial"
            h_partial.mkdir()
            (h_partial / "layer_000.pt").write_bytes(b"old-cal-set-layer-0")
            _run_resume_case(h_partial, resumed_lids={0})
            meta_p = json.loads((h_partial / "hessian_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_p["layers"], [1])
            self.assertEqual(meta_p["layer_files"], ["layer_001.pt"])
            man_names = [
                ln.split("  ", 1)[1]
                for ln in (h_partial / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(man_names, ["hessian_meta.json", "layer_001.pt"])

            # Sub-case 2: all layers resumed -> existing hessian_lm_head.pt & manifest stay untouched.
            h_full = root / "h_full"
            h_full.mkdir()
            (h_full / "layer_000.pt").write_bytes(b"orig-0")
            (h_full / "hessian_lm_head.pt").write_bytes(b"valid-lm-head")
            (h_full / "hessian_meta.json").write_text('{"sentinel": true}\n', encoding="utf-8")
            (h_full / "MANIFEST.sha256").write_text("orig-manifest\n", encoding="utf-8")
            _run_resume_case(h_full, resumed_lids={0, 1})
            self.assertTrue((h_full / "hessian_lm_head.pt").is_file())
            self.assertEqual((h_full / "hessian_lm_head.pt").read_bytes(), b"valid-lm-head")
            self.assertEqual((h_full / "hessian_meta.json").read_text(encoding="utf-8"), '{"sentinel": true}\n')
            self.assertEqual((h_full / "MANIFEST.sha256").read_text(encoding="utf-8"), "orig-manifest\n")

    def test_stacked_moe_hook_exact_gram_and_oob_handling(self) -> None:
        """Stacked MoE argsort/bincount hook must match naive per-expert FP64 Gram and ignore OOB expert IDs."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")

        from utq.calibrate.discovery import _MoeLayerSpec, _apply_moe_activation_torch
        from utq.calibrate.hooks import finalize_moe_wave_hessians, register_wave_hessian_hooks

        torch.manual_seed(123)
        n_exp, h_dim, i_dim, n_tok, top_k = 6, 8, 4, 15, 2

        class _StackedExperts(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj = torch.nn.Parameter(torch.randn(n_exp, 2 * i_dim, h_dim) * 0.25)

            def forward(self, hidden_states: Any, top_k_index: Any) -> Any:
                return hidden_states

        class _Layer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.experts = _StackedExperts()

        layer = _Layer()
        spec = _MoeLayerSpec(
            experts_pfx="model.layers.0.mlp.experts",
            parent_mod=layer,
            experts_mod=layer.experts,
            layout="stacked",
            proj_names=("gate_proj", "up_proj", "down_proj"),
            num_experts=n_exp,
            hidden_dim=h_dim,
            intermediate_dim=i_dim,
        )
        hooks, _hg, _hc, moe_H_gu, moe_H_dn, moe_hits, _wl = register_wave_hessian_hooks(
            layers_mod=[layer],
            layer_pfx="model.layers",
            wave=[0],
            use_moe_on_layer={0: True},
            moe_specs={0: spec},
            moe_act_mode=0,
            moe_swiglu_limit=0.0,
            moe_linear_beta=1.0,
        )
        try:
            x1 = torch.randn(n_tok, h_dim, dtype=torch.bfloat16)
            top1 = torch.randint(0, n_exp, (n_tok, top_k), dtype=torch.int64)
            # Inject negative and >= n_exp OOB entries + leave one expert unhit.
            top1[top1 == 4] = 1
            top1[0, 0] = -1
            top1[1, 1] = n_exp
            real_argsort = torch.argsort
            seen_stable: list[bool] = []

            def _spy_argsort(*a: object, **kw: object) -> object:
                seen_stable.append(bool(kw.get("stable", False)))
                return real_argsort(*a, **kw)

            with mock.patch("torch.argsort", side_effect=_spy_argsort), torch.no_grad():
                _ = layer.experts(x1, top_k_index=top1)
                # All-OOB call must be a clean no-op.
                _ = layer.experts(x1, top_k_index=torch.full((n_tok, top_k), -1, dtype=torch.int64))
        finally:
            for hk in hooks:
                hk.remove()
        self.assertEqual(seen_stable, [True, True])
        finalize_moe_wave_hessians(moe_H_gu, moe_H_dn, moe_hits)

        ref_gu = torch.zeros((n_exp, h_dim, h_dim), dtype=torch.float64)
        ref_dn = torch.zeros((n_exp, i_dim, i_dim), dtype=torch.float64)
        ref_hits = torch.zeros((n_exp,), dtype=torch.float64)
        gu_w = layer.experts.gate_up_proj.detach().float()
        x_f = x1.float()
        for e_i in range(n_exp):
            rows = torch.nonzero(top1 == e_i, as_tuple=False)[:, 0]
            if int(rows.numel()) == 0:
                continue
            xe = x_f.index_select(0, rows)
            ref_gu[e_i] += torch.matmul(xe.T, xe).to(torch.float64)
            ref_hits[e_i] += float(rows.numel())
            gu_ref = torch.matmul(xe, gu_w[e_i].T)
            act = _apply_moe_activation_torch(gu_ref[:, :i_dim], gu_ref[:, i_dim:], 0, 0.0, 1.0)
            ref_dn[e_i] += torch.matmul(act.T, act).to(torch.float64)

        self.assertTrue(torch.equal(moe_hits[0], ref_hits))
        self.assertEqual(float(moe_hits[0][4].item()), 0.0)
        self.assertTrue(torch.equal(moe_H_gu[0], ref_gu))
        self.assertTrue(torch.equal(moe_H_dn[0], ref_dn))


if __name__ == "__main__":
    unittest.main()
