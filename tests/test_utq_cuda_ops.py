# SPDX-License-Identifier: Apache-2.0
"""Unit and live-CUDA tests for `utq._core.cuda_ops` and promoted CUDA inference plugins."""
from __future__ import annotations

import array
import contextlib
import json
import os
import pathlib
import pickle
import re
import subprocess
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


def _write_minimal_complete_utq_dir(
    root: pathlib.Path,
    *,
    config_extra: dict | None = None,
    utq_cfg_extra: dict | None = None,
    with_lm_head: bool = True,
    with_moe: bool = True,
) -> pathlib.Path:
    """Build a tiny, strictly valid complete `utq.v1` checkpoint using stdlib only."""
    from utq.pack import (
        UTQ_BIT_ORDER,
        UTQ_MUL_CONST,
        TensorWriteSpec,
        finalize_utq_dir,
        write_aligned_safetensors_streaming,
    )

    base_dir = root / "base"
    utq_dir = root / "utq"
    base_dir.mkdir(parents=True, exist_ok=True)
    utq_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")

    cfg: dict = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_experts": 2,
        "vocab_size": 64,
        "tie_word_embeddings": False,
    }
    if config_extra:
        for k, v in config_extra.items():
            if v is None:
                cfg.pop(k, None)
            else:
                cfg[k] = v
    (base_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Minimal passthrough norm tensor in base dir
    norm_bytes = array.array("f", [1.0] * 256).tobytes()
    write_aligned_safetensors_streaming(
        base_dir / "model.safetensors",
        [TensorWriteSpec("model.norm.weight", "F32", [256], norm_bytes)],
    )

    su_256 = array.array("I", [0x11111111] * 8).tobytes()
    tw_d = array.array("I", [0x12345678] * (4 * 32 * 36)).tobytes()
    sr_d = array.array("f", [0.1] * 128).tobytes()
    write_aligned_safetensors_streaming(
        utq_dir / "model-utq-L000-dense.safetensors",
        [
            TensorWriteSpec("model.layers.0.self_attn.o_proj.trellis", "U32", [4, 32, 36], tw_d),
            TensorWriteSpec("model.layers.0.self_attn.o_proj.scales", "F32", [128], sr_d),
            TensorWriteSpec("model.layers.0.self_attn.o_proj.signs", "U32", [8], su_256),
        ],
        metadata={
            "format": "utq.v1",
            "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}",
            "bit_order": UTQ_BIT_ORDER,
            "layer_idx": "0",
            "codebook_id": "2",
            "bpw_x2": "9",
            "bpw_x2_map_json": json.dumps({"model.layers.0.self_attn.o_proj": 9}),
            "codebook_map_json": json.dumps({"model.layers.0.self_attn.o_proj": 2}),
            "orig_shapes_json": json.dumps({"model.layers.0.self_attn.o_proj": [128, 256]}),
        },
    )

    if with_moe:
        epfx = "model.layers.0.mlp.experts"
        tw_m = array.array("I", [0x22334455] * (2 * 8 * 32 * 20)).tobytes()
        sr_m = array.array("f", [0.1] * (2 * 256)).tobytes()
        write_aligned_safetensors_streaming(
            utq_dir / "model-utq-L000-moe.safetensors",
            [
                TensorWriteSpec(f"{epfx}.gate_proj.trellis", "U32", [2, 8, 32, 20], tw_m),
                TensorWriteSpec(f"{epfx}.gate_proj.scales", "F32", [2, 256], sr_m),
                TensorWriteSpec(f"{epfx}.gate_proj.signs", "U32", [8], su_256),
                TensorWriteSpec(f"{epfx}.up_proj.trellis", "U32", [2, 8, 32, 20], tw_m),
                TensorWriteSpec(f"{epfx}.up_proj.scales", "F32", [2, 256], sr_m),
                TensorWriteSpec(f"{epfx}.down_proj.trellis", "U32", [2, 8, 32, 20], tw_m),
                TensorWriteSpec(f"{epfx}.down_proj.scales", "F32", [2, 256], sr_m),
                TensorWriteSpec(f"{epfx}.down_proj.signs", "U32", [8], su_256),
            ],
            metadata={
                "format": "utq.v1", "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER,
                "layer_idx": "0", "codebook_id": "0", "bpw_x2": "5",
                "signs_alias_json": json.dumps({f"{epfx}.up_proj": f"{epfx}.gate_proj.signs"}),
                "bpw_x2_map_json": json.dumps({f"{epfx}.{p}": 5 for p in ("gate_proj", "up_proj", "down_proj")}),
                "codebook_map_json": json.dumps({f"{epfx}.{p}": 0 for p in ("gate_proj", "up_proj", "down_proj")}),
                "orig_shapes_json": json.dumps({f"{epfx}.{p}": [2, 256, 256] for p in ("gate_proj", "up_proj", "down_proj")}),
            },
        )

    tw_e = array.array("I", [0x33445566] * (2 * 32 * 32)).tobytes()
    sr_e = array.array("f", [0.1] * 64).tobytes()
    emb_specs = [
        TensorWriteSpec("model.embed_tokens.trellis", "U32", [2, 32, 32], tw_e),
        TensorWriteSpec("model.embed_tokens.scales", "F32", [64], sr_e),
        TensorWriteSpec("model.embed_tokens.signs", "U32", [8], su_256),
    ]
    kind_map = {"model.embed_tokens": "embedding"}
    orig_map = {"model.embed_tokens": [64, 256]}
    if with_lm_head:
        emb_specs.extend([
            TensorWriteSpec("lm_head.trellis", "U32", [2, 32, 32], tw_e),
            TensorWriteSpec("lm_head.scales", "F32", [64], sr_e),
            TensorWriteSpec("lm_head.signs", "U32", [8], su_256),
        ])
        kind_map["lm_head"], orig_map["lm_head"] = "dense", [64, 256]
    write_aligned_safetensors_streaming(
        utq_dir / "model-utq-embed.safetensors", emb_specs,
        metadata={
            "format": "utq.v1", "min_reader_version": "1",
            "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER,
            "codebook_id": "2", "bpw_x2": "8",
            "kind_map_json": json.dumps(kind_map), "orig_shapes_json": json.dumps(orig_map),
        },
    )

    finalize_utq_dir(utq_dir, complete_from=base_dir, require_license=True)
    if utq_cfg_extra:
        ucfg_p = utq_dir / "utq_config.json"
        ucfg = json.loads(ucfg_p.read_text(encoding="utf-8"))
        ucfg.update(utq_cfg_extra)
        ucfg_p.write_text(json.dumps(ucfg, indent=2), encoding="utf-8")
    return utq_dir


class TestCudaOpsCoreAndLazyIsolation(unittest.TestCase):
    def test_fresh_process_lazy_import_all_promoted_plugins_and_cuda_ops(self) -> None:
        blocked = [
            "torch", "transformers", "vllm", "numpy",
            "safetensors", "huggingface_hub", "accelerate",
        ]
        probe = (
            "import sys\n"
            f"BLOCKED = set({blocked!r})\n"
            "class _Blocker:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname.split('.', 1)[0] in BLOCKED:\n"
            "            raise ImportError(f'Blocked eager dep: {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "import utq._core.cuda_ops as cops\n"
            "import utq.hf as hfq\n"
            "import utq.vllm as vp\n"
            "assert callable(cops.UtqCudaRuntime) and callable(cops.ensure_libutq_cuda_runtime)\n"
            "assert callable(vp.register) and callable(hfq.register)\n"
            "loaded = sorted(BLOCKED & set(sys.modules))\n"
            "assert not loaded, f'Eagerly imported third-party modules: {loaded}'\n"
        )
        env = dict(os.environ, PYTHONPATH=str(UTQ_PY))
        proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"Lazy import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        try:
            import utq._core.cuda_ops as cops
            import utq.hf as hf

            self.assertIs(hf.UtqCudaRuntime, cops.UtqCudaRuntime)
            self.assertIs(hf.ensure_libutq_cuda_runtime, cops.ensure_libutq_cuda_runtime)
        except ImportError:
            pass

    def test_pyproject_vllm_entry_point_resolves_cleanly(self) -> None:
        pyproject = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'\[project\.entry-points\."vllm\.general_plugins"\][^\[]*?utq\s*=\s*"([^"]+)"', pyproject, re.DOTALL)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(m.group(1), "utq.vllm:register_plugin")
        import importlib

        mod_name, attr_name = m.group(1).split(":", 1)
        fn = getattr(importlib.import_module(mod_name), attr_name)
        self.assertTrue(callable(fn))

    def test_env_empty_as_unset_across_cuda_ops_and_plugins(self) -> None:
        from utq._core.cuda_ops import (
            default_moe_prefill_mode,
            default_moe_prefill_threshold,
            default_prefill_threshold,
            materialize_embedding_requested,
        )
        from utq.vllm import UTQConfig

        with mock.patch.dict(
            os.environ,
            {
                "UTQ_PREFILL_THRESHOLD": "",
                "UTQ_MOE_PREFILL_THRESHOLD": "",
                "UTQ_MOE_PREFILL_MODE": "",
                "UTQ_VLLM_MATERIALIZE_EMBEDDING": "",
            },
            clear=False,
        ):
            self.assertEqual(default_prefill_threshold(), 64)
            self.assertEqual(default_moe_prefill_threshold(), 8)
            self.assertEqual(default_moe_prefill_mode(), 2)
            self.assertFalse(materialize_embedding_requested())
            vcfg = UTQConfig()
            self.assertEqual((vcfg.prefill_threshold, vcfg.moe_prefill_threshold, vcfg.moe_prefill_mode), (64, 8, 2))

        with mock.patch.dict(
            os.environ,
            {"UTQ_PREFILL_THRESHOLD": "32", "UTQ_MOE_PREFILL_THRESHOLD": "16", "UTQ_MOE_PREFILL_MODE": "int8"},
            clear=False,
        ):
            vcfg = UTQConfig.from_config({"format": "utq.v1", "min_reader_version": 1, "packaging_mode": "complete"})
            self.assertEqual((vcfg.prefill_threshold, vcfg.moe_prefill_threshold, vcfg.moe_prefill_mode), (32, 16, 1))

        with mock.patch.dict(os.environ, {"UTQ_MOE_PREFILL_MODE": "bf16"}, clear=False):
            self.assertEqual(default_moe_prefill_mode(), 2)
        for bad_mode in ("9", "auto"):
            with mock.patch.dict(os.environ, {"UTQ_MOE_PREFILL_MODE": bad_mode}, clear=False):
                with self.assertRaises(ValueError):
                    default_moe_prefill_mode()

    def test_verify_shard_metadata_and_build_fused_dense_plan(self) -> None:
        from utq._core.cuda_ops import build_fused_dense_plan, verify_shard_metadata
        from utq.pack import verify_utq_safetensors

        with tempfile.TemporaryDirectory() as td:
            utq_dir = _write_minimal_complete_utq_dir(pathlib.Path(td))
            shard_p = utq_dir / "model-utq-L000-dense.safetensors"
            good_spec = [("model.layers.0.self_attn.o_proj", {"bpw_x2": 9, "codebook_id": 2})]
            meta = verify_shard_metadata(shard_p, good_spec, verify_shard_fn=verify_utq_safetensors, check_rates_cbs=True)
            self.assertEqual(meta["bpw_x2"], "9")

            bad_rate = [("model.layers.0.self_attn.o_proj", {"bpw_x2": 7, "codebook_id": 2})]
            with self.assertRaises(ValueError):
                verify_shard_metadata(shard_p, bad_rate, verify_shard_fn=verify_utq_safetensors, check_rates_cbs=True)

            bad_cb = [("model.layers.0.self_attn.o_proj", {"bpw_x2": 9, "codebook_id": 0})]
            with self.assertRaises(ValueError):
                verify_shard_metadata(shard_p, bad_cb, verify_shard_fn=verify_utq_safetensors, check_rates_cbs=True)

            bad_alias = [("model.layers.0.self_attn.o_proj", {"bpw_x2": 9, "codebook_id": 2, "signs_alias": "wrong.signs"})]
            with self.assertRaises(ValueError):
                verify_shard_metadata(shard_p, bad_alias, verify_shard_fn=verify_utq_safetensors, check_rates_cbs=True)

        class _FakeRt:
            has_roofline_dense_api = True

            def __init__(self) -> None:
                self.ws_elems = 0

            def dense_same_su(self, a: int, b: int) -> bool:
                return (a // 2) == (b // 2)

            def ensure_dequant_workspace(self, min_elems: int = 0) -> None:
                self.ws_elems = min_elems

        rt = _FakeRt()
        hids, offs, pouts, oouts, sgids, pin = build_fused_dense_plan(
            rt, [(0, 256, 128, 128), (1, 256, 64, 64), (2, 256, 64, 64)], label="qkv_proj"
        )
        self.assertEqual(hids, [0, 1, 2])
        self.assertEqual(offs, [0, 128, 192])
        self.assertEqual(pouts, [128, 64, 64])
        self.assertEqual(oouts, [128, 64, 64])
        self.assertEqual(sgids, [0, 0, 1])
        self.assertEqual(pin, 256)
        self.assertEqual(rt.ws_elems, 32 * 256)

        with self.assertRaises(ValueError):
            build_fused_dense_plan(rt, [(0, 256, 128, 128), (1, 512, 64, 64)], label="bad_fused")

    def test_cuda_c_abi_dense_embed_alignment_and_capture_query_fail_closed_cpu(self) -> None:
        """Host-stub check on `utq_cuda_runtime.cu`: dense/embed alignment & capture query error fail closed (-1)."""
        import shutil

        cxx = shutil.which("c++")
        if not cxx:
            self.skipTest("c++ compiler unavailable")
        src = (UTQ_ROOT / "kernels" / "cuda" / "utq_cuda_runtime.cu").read_text(encoding="utf-8")
        cuh = (UTQ_ROOT / "kernels" / "cuda" / "kernels_utq.cuh").read_text(encoding="utf-8")
        fn_tiles = "uint32_t utq_max_expert_tiles(" + cuh.split("utq_max_expert_tiles(", 1)[1].split("}", 1)[0] + "}\n"

        def _sec(a: str, b: str) -> str:
            i0 = src.index(a)
            return src[i0 : src.index(b, i0)]

        body = (
            "#include <algorithm>\n#include <cassert>\n#include <cstdint>\n#include <cstdlib>\n#include <mutex>\n#include <unordered_map>\n#include <vector>\n"
            "using __nv_bfloat16=uint16_t; struct UtqExpertTile{}; using cudaStream_t=void*; using cudaEvent_t=void*; using cudaError_t=int; using cudaStreamCaptureMode=int;\n"
            "using cudaStreamCaptureStatus=int; const int cudaSuccess=0,cudaStreamCaptureStatusNone=0,cudaStreamCaptureModeRelaxed=2;\n"
            "int qerr=0,cap_v=0,frees=0,allocs=0,n_prep=0,n_deq=0,n_emb=0,ev_rec=0,ev_wait=0,ev_rec_err=0;\n"
            "int cudaStreamIsCapturing(void*,int*o){*o=cap_v;return qerr;} int cudaGetLastError(){return 0;} int cudaEventQuery(void*){return 0;} int cudaThreadExchangeStreamCaptureMode(int*){return 0;}\n"
            "int cudaFree(void*){++frees;return 0;} int cudaMemset(void*,int,size_t){return 0;} int cudaStreamWaitEvent(void*,void*,unsigned){++ev_wait;return 0;}\n"
            "int cudaMemGetInfo(size_t*f,size_t*t){*f=0;*t=0;return 0;} int cudaEventRecord(void*,void*){++ev_rec;return ev_rec_err;}\n"
            "int cudaMalloc(void**p,size_t){*p=reinterpret_cast<void*>(uintptr_t(256*++allocs));return 0;}\n"
            "struct CudaDeviceGuard{explicit CudaDeviceGuard(int){} bool ok=true;};\n"
            "struct CudaProj{uint32_t K=128,N=32,orig_N=32,orig_K=128; uint32_t* d_su=nullptr;};\n"
            "template<class...A>void utq_prep_dense_bf16_kernel(A...){++n_prep;}\n"
            "template<class...A>bool dispatch_dequant_dense_bf16(A...){++n_deq;return true;}\n"
            "template<class...A>bool dispatch_embed_lookup_bf16(A...){++n_emb;return true;}\n"
            + _sec("static constexpr uint32_t MOE_DECODE_SK", "static void set_err")
            + _sec("struct DecScratch {", "struct HostIoScratch")
            + fn_tiles
            + "struct UtqCudaCtx{std::mutex mu;int device_id=0;int d_lut_i8=0;uint64_t vram_bytes=0,limit_bytes=0;std::vector<CudaProj> dense_projs{{}};\n"
            + "DecScratch dec;PreScratch pre;DenseScratch dense;\n"
            + "bool moe_graph_captured=false,pre_graph_captured=false,dense_graph_captured=false;};\n"
            + _sec("// Returns 0 (not capturing)", "static bool ensure_host_io_scratch")
            + _sec('extern "C" int utq_cuda_prep_dense_bf16(', 'extern "C" int utq_cuda_dequant_trellis_to_bf16(')
              .replace("<<<n_blocks, 128, 0, st>>>", "")
            + _sec('extern "C" int utq_cuda_embed_lookup_bf16(', '// External Runtime Helpers (residual add, scratch pre-warm, dense bundles)')
            + "int main(){UtqCudaCtx ctx; alignas(16) uint16_t x[128]={},out[32*128+8]={}; alignas(8) uint64_t ids[4]={};\n"
            + "assert(utq_cuda_prep_dense_bf16(&ctx,nullptr,0,x,128,1,out)==0);\n"
            + "assert(utq_cuda_prep_dense_bf16(&ctx,nullptr,0,x,128,1,out+1)==-1);\n"
            + "assert(utq_cuda_prep_dense_bf16(&ctx,nullptr,0,reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(x)+1),128,1,out)==-1);\n"
            + "assert(utq_cuda_dequant_dense_bf16(&ctx,nullptr,0,0,32,1,out)==0);\n"
            + "assert(utq_cuda_dequant_dense_bf16(&ctx,nullptr,0,0,32,1,out+1)==-1);\n"
            + "assert(utq_cuda_dequant_dense_bf16(&ctx,nullptr,0,0,32,1,out+2)==-1);\n"
            + "assert(utq_cuda_embed_lookup_bf16(&ctx,nullptr,0,ids,1,2,32,128,out)==0);\n"
            + "assert(utq_cuda_embed_lookup_bf16(&ctx,nullptr,0,ids,1,2,32,128,reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(out)+1))==-1);\n"
            + "assert(utq_cuda_embed_lookup_bf16(&ctx,nullptr,0,reinterpret_cast<const uint8_t*>(ids)+4,1,2,32,128,out)==-1);\n"
            + "assert(n_prep==1 && n_deq==1 && n_emb==1);\n"
            + "assert(ensure_dense_scratch(&ctx,128,32,false)==0); qerr=1; cap_v=0;\n"
            + "int cs=stream_is_capturing(&ctx); assert(cs==-1 && ensure_dense_scratch(&ctx,256,32,false,cs!=0)==-1 && frees==0);\n"
            + "ctx.dense.ev_sync=reinterpret_cast<void*>(1); {DenseScratchScope s{&ctx,reinterpret_cast<void*>(1),false}; assert(s.enter()==0);} assert(ev_rec==1 && ctx.dense.ev_recorded); {DenseScratchScope s{&ctx,reinterpret_cast<void*>(2),false}; assert(s.enter()==0 && ev_wait==1); ev_rec_err=1; assert(s.finish(0)==-4);} assert(ctx.dense.fence_poisoned); {DenseScratchScope s{&ctx,reinterpret_cast<void*>(2),false}; assert(s.enter()==-4);} return 0;}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "abi_chk"
            subprocess.run([cxx, "-std=c++17", "-x", "c++", "-", "-o", str(exe)], input=body, text=True, check=True)
            subprocess.run([str(exe)], check=True)


class TestPluginSemanticConvergence(unittest.TestCase):
    def test_pickle_roundtrip_and_module_binding_vllm_plugin(self) -> None:
        from utq.vllm import UTQConfig

        self.assertEqual(UTQConfig.__module__, "utq.vllm")

        vcfg = UTQConfig(packaging_mode="complete", moe_act_mode=2, moe_swiglu_limit=7.0)
        vcfg._state().expected_utq_layers = 5
        vcfg2 = pickle.loads(pickle.dumps(vcfg))
        self.assertEqual(vcfg2.moe_act_mode, 2)
        self.assertIsNone(vcfg2._load_state)

    def test_swap_hf_moe_modules_modulelist_and_hf_quantizer_integration(self) -> None:
        from utq._core.cuda_ops import swap_hf_moe_modules

        class _FakeModuleList(list):
            pass

        class _FakeMoE:
            def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_mode: int) -> None:
                self.num_experts = num_experts
                self.hidden_dim = hidden_dim
                self.intermediate_dim = intermediate_dim
                self.act_mode = act_mode

            @classmethod
            def from_cuda_shard(cls, cuda_rt: object, layer_idx: int, shard_path: pathlib.Path, **kw: object) -> "_FakeMoE":
                del cuda_rt, layer_idx, shard_path
                return cls(num_experts=2, hidden_dim=256, intermediate_dim=256, act_mode=int(kw["act_mode"]))

        parent_block = types.SimpleNamespace(experts=_FakeModuleList([object(), object()]), patched=False)
        model = types.SimpleNamespace(
            model=types.SimpleNamespace(layers=types.SimpleNamespace(**{"0": types.SimpleNamespace(mlp=parent_block)}))
        )

        def _get_sub(root: object, path: str) -> object | None:
            cur = root
            for part in path.split("."):
                cur = getattr(cur, part, None)
                if cur is None:
                    return None
            return cur

        def _set_sub(root: object, path: str, val: object) -> None:
            parts = path.split(".")
            parent = _get_sub(root, ".".join(parts[:-1]))
            setattr(parent, parts[-1], val)

        def _patch_ml(parent: object, moe_mod: object, hf_cfg: object) -> None:
            del hf_cfg
            parent.patched = True  # type: ignore[attr-defined]
            parent.patched_moe = moe_mod  # type: ignore[attr-defined]

        fake_nn = types.SimpleNamespace(ModuleList=_FakeModuleList)
        fake_torch = types.ModuleType("torch")
        fake_torch.nn = fake_nn  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_nn}):
            with tempfile.TemporaryDirectory() as td:
                mdir = pathlib.Path(td)
                (mdir / "L0.safetensors").write_bytes(b"")
                moe_groups = {
                    "model.layers.0.mlp.experts": {
                        "gate_proj": ("model.layers.0.mlp.experts.gate_proj", {"shard": "L0.safetensors", "orig_shape": [2, 256, 256]}),
                        "up_proj": ("model.layers.0.mlp.experts.up_proj", {"shard": "L0.safetensors", "orig_shape": [2, 256, 256]}),
                        "down_proj": ("model.layers.0.mlp.experts.down_proj", {"shard": "L0.safetensors", "orig_shape": [2, 256, 256]}),
                    }
                }
                replaced: list[str] = []
                swap_hf_moe_modules(
                    model,
                    mdir,
                    cuda_rt=object(),
                    moe_groups=moe_groups,
                    moe_layer_indices={"model.layers.0.mlp.experts": 0},
                    map_name=lambda s: s,
                    get_submodule=_get_sub,
                    set_submodule=_set_sub,
                    moe_cls=_FakeMoE,
                    resolve_activation_fn=lambda _p, _i: (2, 7.0, 0.0),
                    patch_modulelist_fn=_patch_ml,
                    on_replaced=lambda p, _m, _g: replaced.append(p),
                )
        self.assertIsInstance(parent_block.experts, _FakeMoE)
        self.assertTrue(parent_block.patched)
        self.assertEqual(parent_block.experts.act_mode, 2)
        self.assertEqual(replaced, ["model.layers.0.mlp.experts"])

    def test_materialize_embedding_chunked_matches_dequantize_utq_tensor(self) -> None:
        from utq import decode as utq_decode
        from utq.pack import UTQ_BIT_ORDER, UTQ_MUL_CONST, TensorWriteSpec, write_aligned_safetensors_streaming
        from utq.vllm.resolve import _materialize_embedding_chunked

        class _Buf:
            def __init__(self, rows: list[list[float]], dtype: str = "bf16") -> None:
                self._rows = [list(r) for r in rows]
                self.dtype = dtype
                self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)

            def __getitem__(self, key: Any) -> "_Buf":
                return _Buf(self._rows[key], self.dtype)

            def cpu(self) -> "_Buf":
                return self

        class _OutSlice:
            def __init__(self, parent: "_OutBuf", sl: slice) -> None:
                self._parent, self._sl = parent, sl

            def copy_(self, src: _Buf) -> None:
                self._parent._rows[self._sl] = [list(r) for r in src._rows]

        class _OutBuf(_Buf):
            def __getitem__(self, key: Any) -> Any:
                return _OutSlice(self, key) if isinstance(key, slice) else super().__getitem__(key)

        with tempfile.TemporaryDirectory() as td:
            shard_p = pathlib.Path(td) / "model-utq-embed.safetensors"
            pfx = "model.embed_tokens"
            meta = {
                "format": "utq.v1", "format_version": "1", "min_reader_version": "1",
                "mul_const": f"0x{UTQ_MUL_CONST:08X}", "bit_order": UTQ_BIT_ORDER,
                "bpw_x2": "8", "codebook_id": "2",
                "bpw_x2_map_json": json.dumps({pfx: 8}), "codebook_map_json": json.dumps({pfx: 2}),
                "orig_shapes_json": json.dumps({pfx: [70, 128]}),
            }
            write_aligned_safetensors_streaming(
                shard_p,
                [
                    TensorWriteSpec(f"{pfx}.trellis", "U32", [3, 16, 32], b"\x00" * (3 * 16 * 32 * 4)),
                    TensorWriteSpec(f"{pfx}.scales", "F32", [96], b"\x00" * (96 * 4)),
                    TensorWriteSpec(f"{pfx}.signs", "U32", [4], b"\x00" * 16),
                ],
                metadata=meta,
            )
            tw_full = _Buf([[float(t)] * 128 for t in range(3)])
            sr_full = _Buf([[float(r)] for r in range(96)])
            su_full = _Buf([[1.0, 2.0, 3.0, 4.0]])

            class _FakeSafeOpen:
                def __init__(self, *_a: Any, **_kw: Any) -> None:
                    self._t = {f"{pfx}.trellis": tw_full, f"{pfx}.scales": sr_full, f"{pfx}.signs": su_full}

                def __enter__(self) -> "_FakeSafeOpen":
                    return self

                def __exit__(self, *_a: Any) -> bool:
                    return False

                def keys(self) -> list[str]:
                    return list(self._t.keys())

                def get_tensor(self, k: str) -> _Buf:
                    return self._t[k]

            calls: list[tuple[int, int, list[int]]] = []

            def _fake_dequant(tw_c: _Buf, sr_c: _Buf, _su: _Buf, *, cb_id: int, orig_shape: list[int], device: Any, out_dtype: Any) -> _Buf:
                del cb_id, device
                calls.append((tw_c.shape[0], sr_c.shape[0], list(orig_shape)))
                return _Buf([[float(sr_c._rows[i][0]) + 0.5] * orig_shape[1] for i in range(orig_shape[0])], str(out_dtype))

            fake_torch = types.SimpleNamespace(
                device=lambda kind, idx=None: types.SimpleNamespace(type=kind, index=idx),
                cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
                empty=lambda shape, dtype=None, device=None: _OutBuf([[0.0] * shape[1] for _ in range(shape[0])], str(dtype)),
                no_grad=contextlib.nullcontext,
            )
            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch, "safetensors": types.SimpleNamespace(safe_open=_FakeSafeOpen)}),
                mock.patch.object(utq_decode, "dequantize_utq_tensor", side_effect=_fake_dequant),
            ):
                got = _materialize_embedding_chunked(
                    shard_p, pfx, {"codebook_id": 2, "orig_shape": [70, 128]}, out_dtype="bf16", chunk_tiles=2
                )
            self.assertEqual(got.shape, (70, 128))
            self.assertEqual(calls, [(2, 64, [64, 128]), (1, 32, [6, 128])])
            expected = _fake_dequant(tw_full, sr_full, su_full, cb_id=2, orig_shape=[70, 128], device="cpu", out_dtype="bf16")
            self.assertEqual(got._rows, expected._rows)


class TestCudaOpsLiveExecution(unittest.TestCase):
    def test_live_vllm_plugin_zero_sync_cuda_graph_capture(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        import utq.vllm as vp

        dev_id = torch.cuda.current_device()
        dev = torch.device("cuda", dev_id)
        v_rt = vp._get_cuda_runtime(dev_id)

        v_fused = vp.ensure_utq_fused_custom_op()
        v_moe = vp.ensure_utq_moe_custom_op()

        with tempfile.TemporaryDirectory() as td:
            utq_dir = _write_minimal_complete_utq_dir(pathlib.Path(td), with_moe=True)
            dense_shard = utq_dir / "model-utq-L000-dense.safetensors"
            moe_shard = utq_dir / "model-utq-L000-moe.safetensors"

            vh, (vpn, vpk, von, _) = v_rt.load_dense_proj(dense_shard, "model.layers.0.self_attn.o_proj", rate_x2=9, cb_id=2)
            v_rt.ensure_dequant_workspace(min_elems=32 * vpk)

            ve, vph, _ = v_rt.load_moe_shard(0, moe_shard, rate_x2=0, cb_id=0xFFFFFFFF)

            torch.manual_seed(17)
            x_dec = torch.randn((4, 256), dtype=torch.bfloat16, device=dev)
            topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32, device=dev)
            topk_wts = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=torch.float32, device=dev)

            y_v_lin = v_fused(x_dec, dev_id, [vh], [0], [vpn], [von], [0], vpk, von, 64, 4)
            y_v_moe = v_moe(x_dec, topk_ids, topk_wts, dev_id, 0, ve, vph, 256, 0, 0.0, 0.0, 8, 2)

            # Strict zero-sync CUDA Graph capture + replay under set_sync_debug_mode("error")
            prev_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.synchronize(dev)
            try:
                stream = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(stream):
                    _ = v_fused(x_dec, dev_id, [vh], [0], [vpn], [von], [0], vpk, von, 64, 4)
                    _ = v_moe(x_dec, topk_ids, topk_wts, dev_id, 0, ve, vph, 256, 0, 0.0, 0.0, 8, 2)
                torch.cuda.synchronize(dev)

                g = torch.cuda.CUDAGraph()
                torch.cuda.set_sync_debug_mode("error")
                with torch.cuda.graph(g, stream=stream):
                    g_v_lin = v_fused(x_dec, dev_id, [vh], [0], [vpn], [von], [0], vpk, von, 64, 4)
                    g_v_moe = v_moe(x_dec, topk_ids, topk_wts, dev_id, 0, ve, vph, 256, 0, 0.0, 0.0, 8, 2)
                g.replay()
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
                torch.cuda.synchronize(dev)

            self.assertEqual(float((g_v_lin - y_v_lin).abs().max().item()), 0.0)
            self.assertEqual(float((g_v_moe - y_v_moe).abs().max().item()), 0.0)

    def test_moe_forward_prefers_direct_bf16_io_when_available(self) -> None:
        """moe_forward_cuda must dispatch direct BF16 IO (zero PyTorch clamping/cast) when runtime exports it."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")

        from utq._core.cuda_ops import make_cuda_op_impls

        calls: list[tuple[str, int, int, int]] = []

        class _FakeRt:
            has_moe_bf16_io_api = True

            def moe_forward_dev_bf16_io(
                self, _st: int, lid: int, _x: int, _e: int, _w: int,
                m: int, _tk: int, _pre: int, _am: int, _sl: float, _lb: float, orig_h: int, _y: int,
            ) -> None:
                calls.append(("bf16_io", lid, m, orig_h))

            def moe_forward_dev_bf16(self, *_a: Any) -> None:
                calls.append(("f32_legacy", 0, 0, 0))

        rt = _FakeRt()
        impls = make_cuda_op_impls(lambda _d: rt, op_label="test")
        x = torch.zeros((2, 128), dtype=torch.bfloat16)
        eids = torch.tensor([[0, -1], [1, 99]], dtype=torch.int32)
        wts = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)

        class _FakeStream:
            cuda_stream = 12345

        with (
            mock.patch("utq._core.cuda_ops.assert_cuda_device_match", return_value=None),
            mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        ):
            out = impls["moe_forward_bf16"](x, eids, wts, 0, 3, 8, 128, 128, 0, 0.0, 0.0, 64, 2)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(tuple(out.shape), (2, 128))
        self.assertEqual(calls, [("bf16_io", 3, 2, 128)])

        # Older runtime without utq_cuda_moe_forward_dev_bf16_io falls back cleanly
        rt.has_moe_bf16_io_api = False
        calls.clear()
        with (
            mock.patch("utq._core.cuda_ops.assert_cuda_device_match", return_value=None),
            mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        ):
            out2 = impls["moe_forward_bf16"](x, eids, wts, 0, 3, 8, 128, 128, 0, 0.0, 0.0, 64, 2)
        self.assertEqual(out2.dtype, torch.bfloat16)
        self.assertEqual(calls, [("f32_legacy", 0, 0, 0)])

    def test_bf16_misaligned_slice_materializes_aligned_clone_before_c_abi(self) -> None:
        """Contiguous BF16 slices with nonzero storage offset (ptr % 8 != 0) must be cloned to 8B alignment."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")

        from utq._core.cuda_binders import _pad_bf16_2d
        from utq._core.cuda_ops import make_cuda_op_impls, run_dense_roofline_bf16

        base = torch.arange(385, dtype=torch.float32).to(torch.bfloat16)
        misaligned = base[1:].view(3, 128)
        self.assertTrue(misaligned.is_contiguous())
        self.assertEqual(int(misaligned.data_ptr()) & 7, 2)

        prepared = _pad_bf16_2d(misaligned, 128)
        self.assertEqual(int(prepared.data_ptr()) & 7, 0)
        self.assertNotEqual(int(prepared.data_ptr()), int(misaligned.data_ptr()))
        self.assertTrue(torch.equal(prepared, misaligned))

        aligned = torch.zeros((3, 128), dtype=torch.bfloat16)
        self.assertEqual(int(aligned.data_ptr()) & 7, 0)
        self.assertIs(_pad_bf16_2d(aligned, 128), aligned)

        seen_ptrs: list[tuple[str, int, int]] = []

        class _PtrRt:
            has_moe_bf16_io_api = True

            def moe_forward_dev_bf16_io(
                self, _st: int, _lid: int, x_ptr: int, _e: int, _w: int,
                _m: int, _tk: int, _pre: int, _am: int, _sl: float, _lb: float, _orig_h: int, y_ptr: int,
            ) -> None:
                seen_ptrs.append(("moe", x_ptr, y_ptr))

            def dense_multi_decode_dev_bf16(
                self, _st: int, _h: Any, _co: Any, _on: Any, x_ptr: int, _ok: int, _m: int, _os: int, y_ptr: int
            ) -> None:
                seen_ptrs.append(("dense", x_ptr, y_ptr))

        class _FakeStream:
            cuda_stream = 12345

        rt = _PtrRt()
        impls = make_cuda_op_impls(lambda _d: rt, op_label="test")
        eids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32)
        wts = torch.full((3, 2), 0.5, dtype=torch.float32)
        with (
            mock.patch("utq._core.cuda_ops.assert_cuda_device_match", return_value=None),
            mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        ):
            _ = impls["moe_forward_bf16"](misaligned, eids, wts, 0, 0, 2, 128, 128, 0, 0.0, 0.0, 64, 2)
            _ = run_dense_roofline_bf16(rt, 12345, misaligned, [0], [0], [64], [0], 128, 64, 64)
        self.assertEqual(len(seen_ptrs), 2)
        for tag, x_ptr, y_ptr in seen_ptrs:
            self.assertEqual(x_ptr & 7, 0, f"{tag}: x_ptr not 8-byte aligned: {x_ptr:#x}")
            self.assertEqual(y_ptr & 7, 0, f"{tag}: y_ptr not 8-byte aligned: {y_ptr:#x}")

    def test_live_moe_bf16_io_alignment_orig_hidden_and_graph_scratch_lifetime(self) -> None:
        """Live CUDA check for misaligned BF16 C ABI fallback, orig_hidden validation, and graph scratch lock."""
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from utq._core.cuda_ops import UtqCudaRuntime, make_cuda_op_impls

        dev_id = torch.cuda.current_device()
        dev = torch.device("cuda", dev_id)
        rt = UtqCudaRuntime(dev_id)
        try:
            with tempfile.TemporaryDirectory() as td:
                utq_dir = _write_minimal_complete_utq_dir(pathlib.Path(td), with_moe=True)
                moe_shard = utq_dir / "model-utq-L000-moe.safetensors"
                num_e, pad_h, _ = rt.load_moe_shard(0, moe_shard, rate_x2=0, cb_id=0xFFFFFFFF)
                self.assertEqual((num_e, pad_h), (2, 256))

                torch.manual_seed(23)
                x_aligned = torch.randn((3, 256), dtype=torch.bfloat16, device=dev)
                buf = torch.empty((3 * 256 + 1,), dtype=torch.bfloat16, device=dev)
                buf[1:].copy_(x_aligned.reshape(-1))
                x_misaligned = buf[1:].view(3, 256)
                self.assertEqual(int(x_misaligned.data_ptr()) & 7, 2)

                eids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32, device=dev)
                wts = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float32, device=dev)
                st_ptr = int(torch.cuda.current_stream(dev).cuda_stream)

                # 1. Aligned vs raw C ABI misaligned (2B scalar fallback) and Python op (clone) must match 0-ULP.
                y_ref = torch.empty((3, 256), dtype=torch.bfloat16, device=dev)
                y_raw_mis = torch.empty((3, 256), dtype=torch.bfloat16, device=dev)
                rt.moe_forward_dev_bf16_io(st_ptr, 0, int(x_aligned.data_ptr()), int(eids.data_ptr()), int(wts.data_ptr()), 3, 2, 0, 0, 0.0, 0.0, 256, int(y_ref.data_ptr()))
                rt.moe_forward_dev_bf16_io(st_ptr, 0, int(x_misaligned.data_ptr()), int(eids.data_ptr()), int(wts.data_ptr()), 3, 2, 0, 0, 0.0, 0.0, 256, int(y_raw_mis.data_ptr()))
                impls = make_cuda_op_impls(lambda _d: rt, op_label="test")
                y_py_mis = impls["moe_forward_bf16"](x_misaligned, eids, wts, dev_id, 0, num_e, 256, 256, 0, 0.0, 0.0, 64, 2)
                torch.cuda.synchronize(dev)
                self.assertEqual(float((y_raw_mis - y_ref).abs().max().item()), 0.0)
                self.assertEqual(float((y_py_mis - y_ref).abs().max().item()), 0.0)

                # 2. Invalid orig_hidden (0 or > H) and odd-byte / misaligned dense & embed pointers fail closed (-1).
                for bad_orig_h in (0, 257):
                    with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                        rt.moe_forward_dev_bf16_io(st_ptr, 0, int(x_aligned.data_ptr()), int(eids.data_ptr()), int(wts.data_ptr()), 3, 2, 0, 0, 0.0, 0.0, bad_orig_h, int(y_ref.data_ptr()))
                with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                    rt.moe_forward_dev_bf16_io(st_ptr, 0, int(x_aligned.data_ptr()) + 1, int(eids.data_ptr()), int(wts.data_ptr()), 3, 2, 0, 0, 0.0, 0.0, 256, int(y_ref.data_ptr()))
                dh, _ = rt.load_dense_proj(utq_dir / "model-utq-L000-dense.safetensors", "model.layers.0.self_attn.o_proj", rate_x2=9, cb_id=2)
                eh, _ = rt.load_dense_proj(utq_dir / "model-utq-embed.safetensors", "model.embed_tokens", rate_x2=8, cb_id=2)
                w_buf = torch.empty((128, 256), dtype=torch.bfloat16, device=dev)
                tids_i64 = torch.tensor([0, 1], dtype=torch.int64, device=dev)
                with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                    rt.prep_dense_bf16(st_ptr, dh, int(x_aligned.data_ptr()), 256, 1, int(y_ref.data_ptr()) + 2)
                with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                    rt.dequant_dense_bf16(st_ptr, dh, 0, 32, 1, int(w_buf.data_ptr()) + 2)
                with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                    rt.embed_lookup_bf16(st_ptr, eh, int(tids_i64.data_ptr()), 1, 2, 64, 256, int(y_ref.data_ptr()) + 1)

                # 3. CUDA Graph scratch lifetime: growing topk beyond captured scratch capacity fails closed (-1).
                y_cg = torch.empty((3, 256), dtype=torch.bfloat16, device=dev)
                stream = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(stream):
                    rt.moe_forward_dev_bf16_io(int(stream.cuda_stream), 0, int(x_aligned.data_ptr()), int(eids.data_ptr()), int(wts.data_ptr()), 3, 2, 0, 0, 0.0, 0.0, 256, int(y_cg.data_ptr()))
                torch.cuda.synchronize(dev)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    rt.moe_forward_dev_bf16_io(int(stream.cuda_stream), 0, int(x_aligned.data_ptr()), int(eids.data_ptr()), int(wts.data_ptr()), 3, 2, 0, 0, 0.0, 0.0, 256, int(y_cg.data_ptr()))
                g.replay()
                torch.cuda.synchronize(dev)
                self.assertEqual(float((y_cg - y_ref).abs().max().item()), 0.0)

                big_eids = torch.zeros((1, 600), dtype=torch.int32, device=dev)
                big_wts = torch.full((1, 600), 1.0 / 600.0, dtype=torch.float32, device=dev)
                y_big = torch.empty((1, 256), dtype=torch.bfloat16, device=dev)
                with self.assertRaisesRegex(RuntimeError, "rc=-1"):
                    rt.moe_forward_dev_bf16_io(st_ptr, 0, int(x_aligned[:1].data_ptr()), int(big_eids.data_ptr()), int(big_wts.data_ptr()), 1, 600, 0, 0, 0.0, 0.0, 256, int(y_big.data_ptr()))

                tk32_eids = torch.zeros((1, 32), dtype=torch.int32, device=dev)
                tk32_wts = torch.full((1, 32), 1.0 / 32.0, dtype=torch.float32, device=dev)
                rt.moe_forward_dev_bf16_io(st_ptr, 0, int(x_aligned[:1].data_ptr()), int(tk32_eids.data_ptr()), int(tk32_wts.data_ptr()), 1, 32, 0, 0, 0.0, 0.0, 256, int(y_big.data_ptr()))
                y_cg.zero_()
                g.replay()
                torch.cuda.synchronize(dev)
                self.assertEqual(float((y_cg - y_ref).abs().max().item()), 0.0)
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
