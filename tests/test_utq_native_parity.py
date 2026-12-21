# SPDX-License-Identifier: Apache-2.0
"""Golden parity harness: frozen native/wire SHA-256s, MLX MSL pins, API freeze & import sentinel."""
from __future__ import annotations

import ast
import hashlib
import importlib
import os
import pathlib
import subprocess
import sys
import unittest

UTQ_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTQ_PY = UTQ_ROOT / "python"
UTQ_PY_PKG = UTQ_PY / "utq"

if str(UTQ_PY) not in sys.path:
    sys.path.insert(0, str(UTQ_PY))

# Byte-frozen native/wire contract (ZERO unintended drift allowed across the 0.1.0 release).
FROZEN_NATIVE_AND_WIRE_SHA256: dict[str, str] = {
    "kernels/cuda/kernels_utq.cuh": "ab7eadc8fb7655ff7140d8e16f26ad5c3da4b3b5518e9fefb9253410df4f9a00",
    "kernels/cuda/utq_cuda_runtime.cu": "66c69ce02e7f92b384fa0addcf8033d41af336c1e26a5b84e5fb425336acede2",
    "kernels/cuda/utq_cuda_runtime.h": "dfb27ebb464371ce6929a11cc8fa07404022b553d1018eb0d6fadcf8aa22ea0c",
    "kernels/cuda/utq_cuda_verify.cu": "87d475eac4e737c826eaeee355bb8360e12602ebd7e585d58c52d0ed8c7c467a",
    "kernels/metal/utq_kernels.metal": "596e2bc77d70c79f8b0bec57166da12adca881bab71c5337c2a5819ebcc77995",
    "kernels/metal/utq_metal_runtime.h": "0fb4ca92ea6a95cef62abf38dc2389367bdaf6334a92bbd3097dacefc53f66b1",
    "kernels/metal/utq_metal_runtime.mm": "1648605a78318b72ec7352d92fa33f674c3c03067d7fa589d4cd33a4edb25001",
    "kernels/metal/utq_metal_verify.mm": "1e2cf9ef678da40577b9bf2e55d93de99bd083ed838a5b50296e43f12ed4b698",
    "quantizer/utq_metal_enc.mm": "077c55a5dac6f968bbf0cc0aa70c673c985423d72b7093d56893bee3f3f795ec",
    "quantizer/utq_trellis_enc.cu": "e7fb7e5e2d1d2a7a613bbc29a4e7e4f6cf9bff745319cb4d782aa83d112a6585",
    "quantizer/utq_trellis_enc.metal": "6197e95fdec3af71ef471326cbddd2cc3668300504d2f87f26b0d629719a1de1",
    "include/utq_v1.h": "f778d9b7e5b1976e0e3d2df9d331c1dd144f59f543253dd1a7912a2e944d9701",
    "spec/VERSIONING.md": "d854ccca809eb7b1ae154e1342b0fd9bafed80a415ea9665436d08c3f00efdc3",
    "spec/extensions.md": "0a988c37cb68df2a9f5f25a498d24175c904a8feb5a92d5d69c47c1eb0e1f314",
    "spec/implementation-notes.md": "e2392fad85178ad08741d2fd51918dae67babbf7793e92012b86c198d0444f9b",
    "spec/luts.bin": "b3250a49b3290b5904f3f77495dbe57601ca546e8bad47f712d7b704285efcbc",
    "spec/luts.sha256": "f27bfd4c58a3bb0b147c6fcdd589d8d56ff1b2ac4656da816b0a84ded8388313",
    "spec/utq_v1.md": "b4d0c1b4291323c190d73b694c15ea18914f12d59db34de71e9e8798f521a894",
    "SPEC.md": "15351d7d65d7444538031f1e005cae7d4a37f73b938ae0810fe81c16e1b9b775",
    "NOTICE": "559cfbf276668e615a480790832a7784e4a3a760e5ed6a5d561c40ffe35b7173",
    "THIRD_PARTY_NOTICES.md": "ef31ea56100807367b42a0509fc7d89459bd1254e3a329daa361f290098bd160",
    "conformance/vectors/v1/manifest.json": "9f0f11f5bc424fc81037364b8e4fcec534378b65e1d90940af0e7513404c69d1",
    "conformance/vectors/v1/negative/neg_bpw_x2_13.safetensors": "4702097dea5859437ce8ad834f9cc5f8763e69f2bdb99ce88ce5ab2ce8721d6e",
    "conformance/vectors/v1/negative/neg_bpw_x2_2.safetensors": "8da596a62acfd8ac9fe40afdd1777ae42575cb760104c6bfc04d3e79c0488f52",
    "conformance/vectors/v1/negative/neg_bpw_x2_mismatch.safetensors": "ca26a05bfd92cf2569f456a368454b6095aa8a6c96d7b892a8a76df120bf08e4",
    "conformance/vectors/v1/negative/neg_broken_signs_alias.safetensors": "eb322ea497fa21403746dec2c0b707494eab90f3a2c4ccb64517265a82238ca7",
    "conformance/vectors/v1/negative/neg_codebook_map_conflict.safetensors": "30036c751089c0ba9d9e0d3955a53273066a1082627a0b95c59de45fbc119397",
    "conformance/vectors/v1/negative/neg_invalid_abi_flags/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_invalid_abi_flags/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_invalid_abi_flags/utq_config.json": "59740cedcee4cb762fd624db9db31b1f5ea1f57d67d1fa3995c46e792b89da97",
    "conformance/vectors/v1/negative/neg_invalid_pair_r5_cb2.safetensors": "3bdde06a2f9877a60a3e27eb192ad2d8afa2fa86483f6fc34e2b0453058862bc",
    "conformance/vectors/v1/negative/neg_min_reader_version_99/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_min_reader_version_99/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_min_reader_version_99/utq_config.json": "2b99fd6b6f3c6d0f9492faeae5bd28cb74efdfc53cb33a1668c475ebe87c8404",
    "conformance/vectors/v1/negative/neg_orig_shape_oob.safetensors": "a0605ab214d2309d490f4724cadf27e588b2c4d06a0692acd6df36361304746b",
    "conformance/vectors/v1/negative/neg_path_traversal/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_path_traversal/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_path_traversal/utq_config.json": "8aaac34fd24cd768b724150a26535c4409609aba7ddec0985626e53d6c2ac3e1",
    "conformance/vectors/v1/negative/neg_shard_min_reader_version_99.safetensors": "90ce4a7d45ea683813711436f0b879e75f7152e930f9bfbe00cbaadbdba5c526",
    "conformance/vectors/v1/negative/neg_shard_unknown_required_feature.safetensors": "41e1169de0d575b9e0e059b5043c36481a9a5c7389496469d947304a1ae7c4cf",
    "conformance/vectors/v1/negative/neg_signs_alias_wrong_dtype.safetensors": "1f62cd637dc51b98eacbecbcf0452d1caa1856f421f1844bae25a51151436210",
    "conformance/vectors/v1/negative/neg_truncated_payload.safetensors": "237103d772984984a6c7c76eb6ebdd6793352c9b09769dbbf4a8604a0e5f6bb7",
    "conformance/vectors/v1/negative/neg_unknown_cb_id.safetensors": "18f789d291b06de5550ade1c1d3d2fcc514ae1fca35a44b6e40f46551bf3553c",
    "conformance/vectors/v1/negative/neg_unknown_required_feature/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_unknown_required_feature/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_unknown_required_feature/utq_config.json": "9bda3c6f8913a9a40959453776be1b581ffad09500cd00ac739c1492e85b550a",
    "conformance/vectors/v1/positive/edge_embedding_tied.json": "fcbd4d9ef01198b0a55cd2117f8527f898feaa33d4b5e10b3a3d0c27e59c2509",
    "conformance/vectors/v1/positive/edge_embedding_tied.safetensors": "9d743b46fb7cd630d654a09cf5da58657d9135794411482dba74cc7693c89222",
    "conformance/vectors/v1/positive/edge_moe_e4.json": "a8a3d5ce7c1da8ac2196cbd44a926d6b78941a7e4302ac1109acded1ed699c8f",
    "conformance/vectors/v1/positive/edge_moe_e4.safetensors": "04112fc445b933102d3dd295686716f5bb3ce4247f8734b61d393d0b7e2be03e",
    "conformance/vectors/v1/positive/edge_padded_orig_shape.json": "6bdfda4164b645db5614b01d49908f8a25179781d9d5be24836764b57b710988",
    "conformance/vectors/v1/positive/edge_padded_orig_shape.safetensors": "7b0b1c79395eefb021b16e31b146f0af4135245f880f4aa2084bdaeaca22fbd1",
    "conformance/vectors/v1/positive/edge_signs_alias_pair.json": "b78a47445622b2554da5eefe830868abbe7d7a86c58ba51f2144c65288ba6e70",
    "conformance/vectors/v1/positive/edge_signs_alias_pair.safetensors": "aaece8286f575c6e96fa984b6b47ae882f3e291bc9aef5600e769d4e4f3ecbc6",
    "conformance/vectors/v1/positive/edge_unaligned_reader.json": "957bf8c103bef4a98b25b8c25b1656090d33c5d1c6580851e26f7ae9fb7a2ff1",
    "conformance/vectors/v1/positive/edge_unaligned_reader.safetensors": "56c3f941d419d63d6c896ee313f1c72df740b491fae69f4ae5b303ac09758dc0",
    "conformance/vectors/v1/positive/pair_cb0_r03.json": "1e25fc5aa23107bf6fc44eba0c5b1237ecebbdc9936923482a5393c1f290e97c",
    "conformance/vectors/v1/positive/pair_cb0_r03.safetensors": "e08ba2bccafb38a5aa4441622796c4b8bef4d922de2ba434cc116cad03bdd5df",
    "conformance/vectors/v1/positive/pair_cb0_r04.json": "e97344305bf9f5692496f742c8cbcf31a9f6d1e3d757565fdd6f46c00874faca",
    "conformance/vectors/v1/positive/pair_cb0_r04.safetensors": "32b66723d74cc3429de7acdbc9a0d1b74cfd525b2faf3eba48be519c4d0eccd0",
    "conformance/vectors/v1/positive/pair_cb0_r05.json": "84b72848690d5e2e3a7db89a4d529c99b3750f48a3a7418d4071510a66975912",
    "conformance/vectors/v1/positive/pair_cb0_r05.safetensors": "ab97475e858bf5dd5d63021e9ad0fd9fea5ede1dcda61fe556f8f5a9fd42eca8",
    "conformance/vectors/v1/positive/pair_cb0_r06.json": "3bf534b398938b69e4caa9f21332c13be41c685c1dc5e43bcb1d9f327af1c905",
    "conformance/vectors/v1/positive/pair_cb0_r06.safetensors": "c198305bbbaf468b1101777888a5bea7392dd2e51a7fbeba21cbd720f02b3f54",
    "conformance/vectors/v1/positive/pair_cb0_r07.json": "0431986f33f069b5db710df08177985c5da7109e1b45dcf878286aaecc0a8701",
    "conformance/vectors/v1/positive/pair_cb0_r07.safetensors": "38fa846be72ba87906d85004fe20af1f06807e9c3ade53bb74e8075d292207e9",
    "conformance/vectors/v1/positive/pair_cb1_r08.json": "0dfb06ca038fa1903e8553472ddf12734326450b03318a3005df508ea1e39950",
    "conformance/vectors/v1/positive/pair_cb1_r08.safetensors": "7689ce50597a297daec91a03f95444902031fc4c03a6a2d11bc1a2bd74ff28e7",
    "conformance/vectors/v1/positive/pair_cb1_r09.json": "668616538d839bbe574d5af15baf6ab80f48eaf78946433787edd965c9e35278",
    "conformance/vectors/v1/positive/pair_cb1_r09.safetensors": "74dec26f65ae3bf196434d38a18b55e8999d655f5e10702cd90fc73dc7fac185",
    "conformance/vectors/v1/positive/pair_cb1_r10.json": "fac322be622ee17d3509cebbc8230f61ab0269ff5dcd387e8e00ec5cc02d987e",
    "conformance/vectors/v1/positive/pair_cb1_r10.safetensors": "c788b3e81bdcc2f6b7f2673f9b4fdaf5b3ae251aca469fbe062eca1224f1ef7f",
    "conformance/vectors/v1/positive/pair_cb1_r11.json": "57ea9cf7d5f8236dc191ff6010728beb06e1089337f512a61b0b70659b88e697",
    "conformance/vectors/v1/positive/pair_cb1_r11.safetensors": "a5c600b7335ce5365f1f3e5ef388d297f5304e3f2b2e7542ce9cae19ce302389",
    "conformance/vectors/v1/positive/pair_cb1_r12.json": "2f4948288976addc191477e1f19d5e7c24636536bf921128174326b4096eb93f",
    "conformance/vectors/v1/positive/pair_cb1_r12.safetensors": "eb11b7f49a983b2941946716e329d645eee38bdb9c298e9c853eea70dc807fd1",
    "conformance/vectors/v1/positive/pair_cb2_r08.json": "949367957013d73af5a8599e3cb148f8a8eeff3197b0aafb5dcb2af912752a6d",
    "conformance/vectors/v1/positive/pair_cb2_r08.safetensors": "6402abe7af643c8caa6fca8550c19bce1f20d2a6fde8895cb40342186a112cb5",
    "conformance/vectors/v1/positive/pair_cb2_r09.json": "2b95c42f868869f3c02e995ab2668602054070c88c81e5330466cee52e50a0ad",
    "conformance/vectors/v1/positive/pair_cb2_r09.safetensors": "a19875f80e5094cd4c5f61e995ab595a0724ee1ec8d4b9468fb6a4d9647f5a66",
    "conformance/vectors/v1/positive/pair_cb2_r10.json": "bdef501850637a80478ee14bfa8029f4b99d73287d838c5e511ce6acc3fb10de",
    "conformance/vectors/v1/positive/pair_cb2_r10.safetensors": "bb59ea7db591c1555c2ee61462b8e250bd09860bd713b86266d5534bf81c1682",
    "conformance/vectors/v1/positive/pair_cb2_r11.json": "b8654d7d14b6d7dc70602d05a33cec671230df30bcf0c980b82ab85f19531405",
    "conformance/vectors/v1/positive/pair_cb2_r11.safetensors": "89c90c52ebbc73ae27301a093f03e1787894528930bf505043512c4d4b64f5ad",
    "conformance/vectors/v1/positive/pair_cb2_r12.json": "08e1c48332432cdaedfc82b0b66be3dbc497e3b1d62dac9d6024e3fb51110e2b",
    "conformance/vectors/v1/positive/pair_cb2_r12.safetensors": "142cc7bbdebea79c916c222805cd675f587134a22d1d9308f4ac072ef3f50331",
}

FROZEN_DIRS = (
    "kernels/cuda",
    "kernels/metal",
    "quantizer",
    "include",
    "spec",
    "conformance/vectors/v1",
)

# Cryptographic SHA-256 pins of every packaged MSL shader string loaded by `utq.mlx`
# from `kernels/mlx/*.metal`.
PINNED_MLX_SHADER_SHA256: dict[str, str] = {
    "_UTQ_MLX_DEC_BATCH_SRC": "267be56a16c787a9b4557dbf260fe3514c829ac08253c15f86c792911aebb337",
    "_UTQ_MLX_DEC_C1_1_SRC": "f3576baed5e39dc0057e41f58d3eb1e2094c6a793a99d6770387c7cb738d6267",
    "_UTQ_MLX_DEC_C1_2_SRC": "379dca32ef4b3e900f8f6da7179403e89cb49e6d9a822f3efca8eece85f56f5c",
    "_UTQ_MLX_DEC_C1_3_SRC": "7f0bcdc70fd01b6194f4911f41844ca93547d937e02cae8502200c7a9f113178",
    "_UTQ_MLX_DEQUANT_Q_SRC": "170b6c4aa21b83238aa0e24e30f465d453cbba36d06c22f9f6cad322f3a15723",
    "_UTQ_MLX_DEQUANT_SRC": "e6e9c2bb1cc3eb74f75038b86d9e7c4c4cfda538ac07d382cbb618a5dea8735f",
    "_UTQ_MLX_EMBED_SRC": "a06501afa0ed33b941018134abef3c22da4bd9c4d6eaebe897abbbcc4ab93bae",
    "_UTQ_MLX_METAL_HEADER": "dae510cca0c4631a0625abf125f58556d33c37f0e41441c239b200df80d28b9a",
    "_UTQ_MLX_MOE_ACT_SRC": "709bd071260497882f7191d86031db3d7d89b4efa406cf16ad2fb4e7822eba27",
    "_UTQ_MLX_MOE_BUILD_TILES_SRC": "04bbd1a43d4a50aeecab77755a89eb040e2f8b97200b256ce50e25c57e788c77",
    "_UTQ_MLX_MOE_DEC_GU_ACT_SRC": "c704004eabb7c27059f3c14e414b2d7e1166e7d1b1b393f812c752945ec0cd3c",
    "_UTQ_MLX_MOE_DEC_PROJ_SRC": "3f77d67c87a415f1ed5d2e9d12db908a39f9b58aa458f6845daf7fdc4cab7c0c",
    "_UTQ_MLX_MOE_PREP_NORM_SRC": "3c59f63849b93abb184aad25b6cfbe482919bf2b4a2150a99ed60da30fa59eba",
    "_UTQ_MLX_MOE_PRE_GU_ACT_SRC": "06b0d5004410357d7cb186980e55ae67eaae545cf65b40c36525dc5ed343a0c2",
    "_UTQ_MLX_MOE_PRE_PROJ_SRC": "cce9273f74cc9c4791baa8e219e290a8de1f75e3eb72834ad9c2fb30e7fd62d3",
    "_UTQ_MLX_NAX_B128_GEMM_SRC": "9b639b9b20ae20b444a2c9fe3687125be9ff88f8f3557424fee94d115c8f3f6c",
    "_UTQ_MLX_NAX_DEQUANT_I8_SRC": "8da5448518d80b712b2250e0b3902ee3de96215771c433d51160ff51cca4c46f",
    "_UTQ_MLX_NAX_FUSED_I8_SRC": "f3ebb625768ef3e17d41ee6685eeeb7bb9cd19e2530d428a33fa610eddca1da1",
    "_UTQ_MLX_NAX_HEADER": "7224dd171b25bd3a014818809f74211e213d681180f61b5178013bc2789cfc0b",
    "_UTQ_MLX_NAX_PREP_I8_SRC": "7aee5ba5eec793330f2d31d6c62876d5bb8bae74b3ea4af68a7e4a97124f5715",
    "_UTQ_MLX_NAX_PROBE_HEADER": "15c27e4576c4bee93129bf58ba44cb24d56de870059fd116ba959e24dde059a5",
    "_UTQ_MLX_NAX_PROBE_SRC": "fafa9ba2f9d243c5d212891c6e998ef545aeee7097441bfc5dddaaec30c6ef52",
    "_UTQ_MLX_NAX_W8A16_SK_SRC": "17974c11cdd5285ab9cbca80dda4004197ed42c8008a8c4740000403c9f40657",
    "_UTQ_MLX_PREP_SRC": "afd4cb8956bf3ef4f5118a4a5118fb6edbe5463100d975815199e1e3b7520089",
    "_UTQ_MLX_RED_SRC": "b49e0a6b66425dc3b0f48a98476ef824944418c07c984d679cb07db1f9bd8fb0",
}

REQUIRED_PUBLIC_EXPORTS: dict[str, tuple[str, ...]] = {
    "utq": (
        "__version__",
        "CB_SPECS",
        "DEFAULT_CB_SCALE",
        "PINNED_LUT_SHA256",
        "UTQ_ALIGN",
        "UTQ_BIT_ORDER",
        "UTQ_FORMAT_VERSION",
        "UTQ_MIN_READER_VERSION",
        "UTQ_MUL_CONST",
        "UTQ_SCALE_FACTOR",
        "TensorWriteSpec",
        "base_manifest_sha256",
        "build_signed_i8_lut",
        "bundle_upstream_notices",
        "complete_base_manifest_sha256",
        "finalize_utq_dir",
        "get_include",
        "get_lib_dir",
        "get_luts_path",
        "get_spec_dir",
        "infer_tensor_kind",
        "inspect_utq_safetensors",
        "verify_lut_hashes",
        "verify_utq_dir",
        "verify_utq_safetensors",
        "write_aligned_safetensors_streaming",
    ),
    "utq.pack": (
        "CB_SPECS",
        "DEFAULT_CB_SCALE",
        "PINNED_LUT_SHA256",
        "UTQ_ALIGN",
        "UTQ_BIT_ORDER",
        "UTQ_FORMAT_VERSION",
        "UTQ_MIN_READER_VERSION",
        "UTQ_MUL_CONST",
        "UTQ_SCALE_FACTOR",
        "TensorWriteSpec",
        "base_manifest_sha256",
        "build_signed_i8_lut",
        "bundle_upstream_notices",
        "checkpoint_fingerprint",
        "complete_base_manifest_sha256",
        "default_codebook_for_bpw_x2",
        "detect_moe_activation",
        "finalize_utq_dir",
        "fold_row_scales_f32",
        "infer_tensor_kind",
        "inspect_utq_safetensors",
        "list_overlay_base_shards",
        "norm_ppf",
        "pack_signs_from_f16",
        "read_safetensors_header",
        "resolve_overlay_base_dir",
        "valid_bpw_codebook",
        "verify_lut_hashes",
        "verify_overlay_base_manifest",
        "verify_utq_dir",
        "verify_utq_safetensors",
        "write_aligned_safetensors_streaming",
    ),
    "utq.allocate": (
        "AllocUnit",
        "CheckpointGeometry",
        "GIB",
        "ProjectionSpec",
        "analyze_checkpoint_geometry",
        "bpw_to_bpw_x2",
        "extract_plan_assignments",
        "load_sensitivity",
        "load_utq_plan",
        "parse_pins",
        "plan_allocation",
        "plan_allocation_from_headers",
        "plan_multi_target",
        "plan_multi_target_from_headers",
        "read_checkpoint_tensor_headers",
        "shard_pool_key",
    ),
    "utq.cli": ("build_parser", "main"),
    "utq.eval": (
        "DEFAULT_BOOTSTRAP",
        "DEFAULT_CONFIDENT_THRESHOLD",
        "DEFAULT_MIN_DOCS",
        "DEFAULT_SEED",
        "POSITION_BUCKETS",
        "SCHEMA_COMPARE",
        "SCHEMA_REPORT",
        "SCHEMA_TEACHER_CACHE",
        "bootstrap_arm_ci",
        "compare_reports",
        "evaluate_utq_checkpoint",
        "exact_binomial_sign_test_p",
        "kl_metrics_fp64_numpy",
        "kl_metrics_fp64_py",
        "kl_metrics_fp64_torch",
        "log_softmax_fp64_py",
        "measure_disk_footprint",
        "paired_doc_bootstrap",
        "register_cli",
        "render_comparison_markdown",
        "render_eval_markdown",
        "sha256_file",
        "tokenize_panel_sequences",
        "tokenize_wikitext_sequences",
        "validate_teacher_cache_manifest",
        "verify_loaded_utq_modules",
    ),
    "utq.hf": (
        "MIN_TRANSFORMERS_MAJOR",
        "UTQEmbedding",
        "UTQHfQuantizer",
        "UTQLinear",
        "UTQMoE",
        "UTQQuantizationConfig",
        "UTQ_FORMAT_NAME",
        "UTQ_QUANT_METHOD",
        "UtqCudaRuntime",
        "ensure_libutq_cuda_runtime",
        "load",
        "register",
        "unregister",
        "validate_utq_checkpoint_dir",
    ),
    "utq.vllm": (
        "DEFAULT_FUSED_SUFFIX_MAP",
        "UTQConfig",
        "UTQEmbeddingMethod",
        "UTQLinearMethod",
        "UTQMoEMethod",
        "ensure_utq_custom_op",
        "ensure_utq_embed_custom_op",
        "ensure_utq_fused_custom_op",
        "ensure_utq_moe_custom_op",
        "register",
        "register_plugin",
        "resolve_checkpoint_dir",
        "resolve_utq_linear_specs",
        "resolve_utq_moe_triplet",
    ),
    "utq.mlx": (
        "UTQMLXEmbedding",
        "UTQMLXLinear",
        "UTQMLXSwitchGLU",
        "dequantize_utq_mlx",
        "load",
        "register_cli",
        "shard_utq_mlx_model",
        "transcode_to_lane_major",
        "utq_mlx_embedding",
        "utq_mlx_linear",
        "utq_mlx_switch_glu",
    ),
    "utq.calibrate": (
        "CalibrationConfig",
        "run_calibration",
        "load_calibration_tokens",
    ),
    "utq.pipeline": (
        "QuantizeConfig",
        "parse_bpw_map",
        "quantize_model",
    ),
    "utq.embed_head": (
        "DEFAULT_ROW_CHUNK",
        "EMBED_SHARD_NAME",
        "LM_HEAD_SHARD_NAME",
        "EmbedHeadPlan",
        "discover_embed_weight_key",
        "discover_lm_head_weight_key",
        "lm_head_hessian_fingerprint",
        "load_lm_head_hessian",
        "parse_embed_head_bpw",
        "prune_stale_aux_shards",
        "quantize_aux_matrix",
        "quantize_embed_and_lm_head",
        "read_tie_word_embeddings",
        "read_tie_word_embeddings_setting",
        "resolve_embed_head_codebook",
        "resolve_lm_head_hessian_path",
        "validate_embed_head_plan",
    ),
    "utq.card": (
        "DEFAULT_OTHER_LICENSE_NAME",
        "DEFAULT_SPEC_REPO_URL",
        "DEFAULT_X_HANDLE",
        "generate_model_card",
        "register_cli",
        "render_model_card",
        "summarize_utq_dir",
    ),
    "utq.encode.cuda": (
        "UtqCudaEncoder",
        "detect_cuda_arch",
        "ensure_libutq_enc",
        "find_nvcc",
        "get_encoder_source_tag",
        "resolve_n_slots",
    ),
    "utq.encode.metal": (
        "MetalToolchainError",
        "UtqMetalEncoder",
        "ensure_libutq_metal_enc",
        "get_metal_encoder_source_tag",
        "is_apple_silicon_macos",
        "is_metal_encoder_available",
    ),
}

REQUIRED_CLI_SUBCOMMANDS = frozenset({
    "build-encoder",
    "calibrate",
    "card",
    "compare",
    "eval",
    "finalize",
    "inspect",
    "codebooks",
    "mlx",
    "plan",
    "quantize",
    "verify",
})

_HEAVY_DEPS = (
    "torch",
    "mlx",
    "mlx_lm",
    "transformers",
    "numpy",
    "vllm",
    "safetensors",
    "huggingface_hub",
    "accelerate",
)


def _module_source_path(mod_name: str) -> pathlib.Path:
    if mod_name == "utq":
        return UTQ_PY_PKG / "__init__.py"
    sub = mod_name.split(".", 1)[1].replace(".", "/")
    pkg_init = UTQ_PY_PKG / sub / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    return UTQ_PY_PKG / f"{sub}.py"


def _ast_exported_names(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
                    if tgt.id == "__all__":
                        try:
                            val = ast.literal_eval(node.value)
                            if isinstance(val, (list, tuple)):
                                names.update(str(x) for x in val)
                        except (ValueError, SyntaxError):
                            pass
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


class TestUtqRefactorParity(unittest.TestCase):
    def test_version_pinned_to_0_1_0(self) -> None:
        import utq

        self.assertEqual(utq.__version__, "0.1.0")
        pyproject_text = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "0.1.0"', pyproject_text)

    def test_frozen_native_and_wire_files_sha256(self) -> None:
        # 1. Exact SHA-256 of every frozen native/wire/spec/notice file
        for rel, expected in sorted(FROZEN_NATIVE_AND_WIRE_SHA256.items()):
            p = UTQ_ROOT / rel
            self.assertTrue(p.is_file(), f"Frozen file missing: {rel}")
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"Frozen file modified: {rel}")

        # 2. No extra or missing files recursively inside frozen native/spec/conformance directories
        for drel in FROZEN_DIRS:
            dpath = UTQ_ROOT / drel
            actual_files = {
                p.relative_to(UTQ_ROOT).as_posix()
                for p in dpath.rglob("*")
                if p.is_file()
                and "__pycache__" not in p.relative_to(UTQ_ROOT).parts
                and not p.name.endswith((".so", ".dylib", ".metallib"))
            }
            expected_files = {k for k in FROZEN_NATIVE_AND_WIRE_SHA256 if k.startswith(drel + "/")}
            self.assertEqual(actual_files, expected_files, f"Frozen dir file set drifted: {drel}")

    def test_mlx_inline_shader_strings_sha256(self) -> None:
        import utq.mlx as mp

        for name, expected_sha in sorted(PINNED_MLX_SHADER_SHA256.items()):
            val = getattr(mp, name)
            self.assertIsInstance(val, str, f"utq.mlx.{name} must resolve to str")
            actual_sha = hashlib.sha256(val.encode("utf-8")).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"MLX MSL shader drifted: {name}")

    def test_public_module_exports_and_entry_points(self) -> None:
        for mod_name, required in sorted(REQUIRED_PUBLIC_EXPORTS.items()):
            if mod_name == "utq.hf":
                # utq.hf resolves torch.nn.Module at import time; verify live when torch present, AST always.
                ast_names = _ast_exported_names(_module_source_path(mod_name))
                missing_ast = [s for s in required if s not in ast_names]
                self.assertEqual(missing_ast, [], f"{mod_name} missing exports in source: {missing_ast}")
                try:
                    mod = importlib.import_module(mod_name)
                except ModuleNotFoundError:
                    continue
            else:
                mod = importlib.import_module(mod_name)
            missing: list[str] = []
            mod_all = set(getattr(mod, "__all__", ()))
            for s in required:
                if s in vars(mod):
                    continue
                try:
                    getattr(mod, s)
                except AttributeError:
                    missing.append(s)
                except ImportError:
                    # Lazy __getattr__ export gated on optional backend (e.g. mlx)
                    if s not in mod_all:
                        missing.append(s)
            self.assertEqual(missing, [], f"{mod_name} missing runtime exports: {missing}")

        # CLI subcommands and entry points
        import utq.cli as ucli

        parser = ucli.build_parser()
        subcmds: set[str] = set()
        for action in parser._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict):
                subcmds.update(action.choices.keys())
        self.assertTrue(
            REQUIRED_CLI_SUBCOMMANDS.issubset(subcmds),
            f"Missing CLI subcommands: {sorted(REQUIRED_CLI_SUBCOMMANDS - subcmds)}",
        )

        pyproject_text = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('utq = "utq.cli:main"', pyproject_text)
        self.assertIn('utq = "utq.vllm:register_plugin"', pyproject_text)

    def test_fresh_process_stdlib_import_sentinel(self) -> None:
        has_core = (UTQ_PY_PKG / "_core" / "__init__.py").is_file()
        core_stmt = "import utq._core\n" if has_core else ""
        sentinel_script = (
            "import sys, time\n"
            f"BLOCKED = set({list(_HEAVY_DEPS)!r})\n"
            "class _Blocker:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname.split('.', 1)[0] in BLOCKED:\n"
            "            raise ImportError(f'Sentinel blocked heavy dep: {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "t0 = time.perf_counter()\n"
            "import utq\n"
            "import utq.pack\n"
            "import utq.allocate\n"
            "import utq.cli\n"
            f"{core_stmt}"
            "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
            "loaded = sorted(BLOCKED & set(sys.modules))\n"
            "assert not loaded, f'Heavy deps loaded: {loaded}'\n"
            "print(f'{dt_ms:.2f}')\n"
        )
        env = dict(os.environ, PYTHONPATH=str(UTQ_PY))
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        # Untimed warm-up run so bytecode/FS caches are warm even on fresh checkouts or with caller -B.
        warmup = subprocess.run(
            [sys.executable, "-c", sentinel_script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(warmup.returncode, 0, f"Import sentinel warm-up failed:\n{warmup.stderr}\n{warmup.stdout}")
        timings: list[float] = []
        for _ in range(3):
            proc = subprocess.run(
                [sys.executable, "-c", sentinel_script],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Import sentinel failed:\n{proc.stderr}\n{proc.stdout}")
            timings.append(float(proc.stdout.strip()))
        best_ms = min(timings)
        budget_ms = 200.0 if os.environ.get("CI") else 100.0
        self.assertLess(best_ms, budget_ms, f"Warm stdlib import exceeded {budget_ms:.0f} ms budget: timings={timings}")


if __name__ == "__main__":
    unittest.main()
