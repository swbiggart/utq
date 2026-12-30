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
    "NOTICE": "559cfbf276668e615a480790832a7784e4a3a760e5ed6a5d561c40ffe35b7173",
    "SPEC.md": "39ed0a759e66a0f19330cec161da9b7cb4800442aeb9d94c67d36c0a03536844",
    "THIRD_PARTY_NOTICES.md": "2b61400a089e89923f867fd17405389bc34f40a826dc1bf91fbab923c5f6a9f2",
    "conformance/vectors/v1/manifest.json": "37f50d237358c26734ce22dd7545c4e85139298da974f4291f9162afa6233df3",
    "conformance/vectors/v1/negative/neg_bpw_x2_1.safetensors": "c658a968c4c14f85b1cd11e4e39dda18b3d8fa1811e22a23e523a4c5e9c2600d",
    "conformance/vectors/v1/negative/neg_bpw_x2_13.safetensors": "4702097dea5859437ce8ad834f9cc5f8763e69f2bdb99ce88ce5ab2ce8721d6e",
    "conformance/vectors/v1/negative/neg_bpw_x2_mismatch.safetensors": "ca26a05bfd92cf2569f456a368454b6095aa8a6c96d7b892a8a76df120bf08e4",
    "conformance/vectors/v1/negative/neg_broken_signs_alias.safetensors": "eb322ea497fa21403746dec2c0b707494eab90f3a2c4ccb64517265a82238ca7",
    "conformance/vectors/v1/negative/neg_codebook_map_conflict.safetensors": "30036c751089c0ba9d9e0d3955a53273066a1082627a0b95c59de45fbc119397",
    "conformance/vectors/v1/negative/neg_invalid_abi_flags/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_invalid_abi_flags/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_invalid_abi_flags/utq_config.json": "395574ee2d5818485c3144d56340de4fe30f749707b182f8c8424853573227bc",
    "conformance/vectors/v1/negative/neg_invalid_pair_r2_cb1.safetensors": "7c9f2290b542c08d9a276ce502ffa8788da9d8af31a02a76f917083f70152a48",
    "conformance/vectors/v1/negative/neg_invalid_pair_r2_cb2.safetensors": "f326aff747b8acda6dc933e0b1a9635ff6de3cb5f38cf7d81d15dc5b4f906c46",
    "conformance/vectors/v1/negative/neg_invalid_pair_r5_cb2.safetensors": "3bdde06a2f9877a60a3e27eb192ad2d8afa2fa86483f6fc34e2b0453058862bc",
    "conformance/vectors/v1/negative/neg_min_reader_version_99/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_min_reader_version_99/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_min_reader_version_99/utq_config.json": "d8018bd034cab6ecd54568bfe1514d562b7bf16905970874e85c8ab9332a6dbe",
    "conformance/vectors/v1/negative/neg_orig_shape_oob.safetensors": "a0605ab214d2309d490f4724cadf27e588b2c4d06a0692acd6df36361304746b",
    "conformance/vectors/v1/negative/neg_path_traversal/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_path_traversal/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_path_traversal/utq_config.json": "ef991adfa1b81f39d1b8d3a0e5d51da480da315e563aebbf287d62491e2bfc9c",
    "conformance/vectors/v1/negative/neg_shard_min_reader_version_99.safetensors": "90ce4a7d45ea683813711436f0b879e75f7152e930f9bfbe00cbaadbdba5c526",
    "conformance/vectors/v1/negative/neg_shard_unknown_required_feature.safetensors": "41e1169de0d575b9e0e059b5043c36481a9a5c7389496469d947304a1ae7c4cf",
    "conformance/vectors/v1/negative/neg_signs_alias_wrong_dtype.safetensors": "1f62cd637dc51b98eacbecbcf0452d1caa1856f421f1844bae25a51151436210",
    "conformance/vectors/v1/negative/neg_truncated_payload.safetensors": "237103d772984984a6c7c76eb6ebdd6793352c9b09769dbbf4a8604a0e5f6bb7",
    "conformance/vectors/v1/negative/neg_unknown_cb_id.safetensors": "18f789d291b06de5550ade1c1d3d2fcc514ae1fca35a44b6e40f46551bf3553c",
    "conformance/vectors/v1/negative/neg_unknown_required_feature/model-utq-L000.safetensors": "6a6685ce62969aeabbd7d103d1ba39614253bc8e2b8d7023c6df09b14441de02",
    "conformance/vectors/v1/negative/neg_unknown_required_feature/model.safetensors.index.json": "e205cc2522d3eed0d23efa5a300ed881c4f23a9031f6ea004c6685ab2a62ab77",
    "conformance/vectors/v1/negative/neg_unknown_required_feature/utq_config.json": "547efc9113c88d9f50a513c09fe62d460176490083190e628fc03a136f42dcbe",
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
    "conformance/vectors/v1/positive/pair_cb0_r02.json": "e528461fd56a2fffb0864934929261e9a12f628febf3fc476586f9b1cd87f148",
    "conformance/vectors/v1/positive/pair_cb0_r02.safetensors": "dcb5b1aec7d75abdfac02402c7e2ddcb9c3b0049dba8ed1703aa805f9b6e21c8",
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
    "include/utq_v1.h": "14655e483804e43dfafe46c1c99e36d4e8745b3ed6ffd0318afd70d46ab41ed3",
    "kernels/cuda/kernels_utq.cuh": "52d96ed93cb976c7676a522672d61b5b06029ea2fd7273e965502eca14ad38b8",
    "kernels/cuda/utq_cuda_runtime.cu": "9d0ce0c1183cf5c4f273b29defaa68b8404c37c9377bcfe1e576af6913a71039",
    "kernels/cuda/utq_cuda_runtime.h": "3f0fcc101eed622fff9cfa9273798fc8571c57f676e7f9b0ddfafcb5bd98b3e4",
    "kernels/cuda/utq_cuda_verify.cu": "ec209d70250cad4c29688c5f61e67901f38ae475790edf7b1781251c352b8f5a",
    "kernels/cuda/utq_fp8_prefill.cuh": "494bbc304ea574f8dce2d27e87079861641b923248be059955b8c9c63409646e",
    "kernels/metal/utq_kernels.metal": "a423974d14879ea33355e845ec087b9c0a7b37ebc36f8f316743870ef29949bf",
    "kernels/metal/utq_metal_runtime.h": "0fb4ca92ea6a95cef62abf38dc2389367bdaf6334a92bbd3097dacefc53f66b1",
    "kernels/metal/utq_metal_runtime.mm": "48ca3b755db3f95f1994fdf08bfc6171f0d18defa1ff110d4e6e2ece64369969",
    "kernels/metal/utq_metal_verify.mm": "cc675ad157b81bf63a7e37173121d777143b076b8495513ae25e64fa16f9bfea",
    "quantizer/utq_metal_enc.mm": "b3e0c75a258cb0810f7b4b301bd1f37d9fce273529367dbc887bb93c6a5c7c4b",
    "quantizer/utq_trellis_enc.cu": "a29561220b116c087c5181512a2bfbdd0eea86e083e02d7dae4fb09d55706267",
    "quantizer/utq_trellis_enc.metal": "5a34ee27e3d5e040542de676fec689e4773f67988992dd2b821975463baf38b2",
    "spec/VERSIONING.md": "82faa28f345f80a15e05365cc056fe01297acab499d674d41352a2bfc1a0b6ff",
    "spec/extensions.md": "9747f5a3cc25ee7aafda34192df67490722229b5d9a6f81f2df31fa6b5121f5c",
    "spec/implementation-notes.md": "c2685707b4cd9bc39d3875d8e100d92db7413810a62e9a09b7204910e6e64a98",
    "spec/luts.bin": "b3250a49b3290b5904f3f77495dbe57601ca546e8bad47f712d7b704285efcbc",
    "spec/luts.sha256": "f27bfd4c58a3bb0b147c6fcdd589d8d56ff1b2ac4656da816b0a84ded8388313",
    "spec/utq_v1.md": "20558316db55d26c50f2d8ea53dd3a789d25f2ccecf5cae867ca821ef075cfe7",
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
    "_UTQ_MLX_DEC_BATCH_SRC": "3caba8442940e63b570fc0a5c1faf636da7353994f189772cf18011dfda92cd5",
    "_UTQ_MLX_DEC_C1_1_SRC": "f3576baed5e39dc0057e41f58d3eb1e2094c6a793a99d6770387c7cb738d6267",
    "_UTQ_MLX_DEC_C1_2_SRC": "379dca32ef4b3e900f8f6da7179403e89cb49e6d9a822f3efca8eece85f56f5c",
    "_UTQ_MLX_DEC_C1_3_SRC": "7f0bcdc70fd01b6194f4911f41844ca93547d937e02cae8502200c7a9f113178",
    "_UTQ_MLX_DEQUANT_Q_SRC": "6148646ca1e1b3e1908c902f8479d143f6358e634caf77e9056bae5c7b71b5f6",
    "_UTQ_MLX_DEQUANT_SRC": "4e5abd817143a033051829bb0d570088a9e001db07e3737e5e7acee684b16f2d",
    "_UTQ_MLX_EMBED_SRC": "031c3ed8eb50371bdc9a23a64f268e5d7990f4a869758cfa0650f46292c4adf4",
    "_UTQ_MLX_METAL_HEADER": "c4c5b67157a57202888a5dcc6027684704cfc3dc85629f61e4060340b93dd6fd",
    "_UTQ_MLX_MOE_ACT_SRC": "709bd071260497882f7191d86031db3d7d89b4efa406cf16ad2fb4e7822eba27",
    "_UTQ_MLX_MOE_BUILD_TILES_SRC": "04bbd1a43d4a50aeecab77755a89eb040e2f8b97200b256ce50e25c57e788c77",
    "_UTQ_MLX_MOE_DEC_GU_ACT_SRC": "c704004eabb7c27059f3c14e414b2d7e1166e7d1b1b393f812c752945ec0cd3c",
    "_UTQ_MLX_MOE_DEC_PROJ_SRC": "3f77d67c87a415f1ed5d2e9d12db908a39f9b58aa458f6845daf7fdc4cab7c0c",
    "_UTQ_MLX_MOE_PREP_NORM_SRC": "3c59f63849b93abb184aad25b6cfbe482919bf2b4a2150a99ed60da30fa59eba",
    "_UTQ_MLX_MOE_PRE_GU_ACT_SRC": "f0a763d1f62a7c6ec2d18e3820bbe1d6fa8fbc4a9d3f4b254c751658dc165ead",
    "_UTQ_MLX_MOE_PRE_PROJ_SRC": "12bdb90dcecfbfea521d442b67aa81d6ace027e16f0e78870e4c5205dd9147d1",
    "_UTQ_MLX_NAX_B128_GEMM_SRC": "9b639b9b20ae20b444a2c9fe3687125be9ff88f8f3557424fee94d115c8f3f6c",
    "_UTQ_MLX_NAX_DEQUANT_I8_SRC": "f2d991b37518690cbc1eb595d12e3e6b5801daf9285658e5cdeafaf4c49a65f5",
    "_UTQ_MLX_NAX_FUSED_I8_SRC": "6c6720a493ccbd13f894f279575d22016717ec02ac985b7a4d6dec0b9888efd4",
    "_UTQ_MLX_NAX_HEADER": "d7c68c748375d8d4d308b584628cbd036fbb92543e47d956ebe1231b2b89d07f",
    "_UTQ_MLX_NAX_PREP_I8_SRC": "7aee5ba5eec793330f2d31d6c62876d5bb8bae74b3ea4af68a7e4a97124f5715",
    "_UTQ_MLX_NAX_PROBE_HEADER": "15c27e4576c4bee93129bf58ba44cb24d56de870059fd116ba959e24dde059a5",
    "_UTQ_MLX_NAX_PROBE_SRC": "fafa9ba2f9d243c5d212891c6e998ef545aeee7097441bfc5dddaaec30c6ef52",
    "_UTQ_MLX_NAX_W8A16_SK_SRC": "ddfe0f8c442b8111914a378e73f1b499eff453fbe79c23989fa7b4ef39cb939a",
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
    def test_version_pinned_to_0_3_0(self) -> None:
        import utq

        self.assertEqual(utq.__version__, "0.3.0")
        pyproject_text = (UTQ_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "0.3.0"', pyproject_text)
        self.assertIn('version: "0.3.0"', (UTQ_ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines())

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

    def test_cuda_cb0_cb2_dispatch(self) -> None:
        # The frozen header digest above protects the ABI. Check the runtime
        # definitions and every dispatch, including the reversed FP8 parameters.
        src = (UTQ_ROOT / "kernels/cuda/utq_cuda_runtime.cu").read_text(encoding="utf-8")
        self.assertEqual(src.count('extern "C" '), 45)
        mask = src.split("uint32_t utq_fused_cb_mask(", 1)[1].split("\n}", 1)[0]
        self.assertIn("m == 5u", mask)
        switches = src.split("switch (utq_fused_cb_mask(")[1:]
        self.assertEqual(len(switches), 7)
        for switch in switches:
            body = switch.split("default:", 1)[0]
            self.assertIn("case 5u:", body)
            mixed = body.split("case 5u:", 1)[1]
            self.assertRegex(mixed, r"<(?:5, 0(?:, 1)?|0, 5)>")
            self.assertRegex(mixed, r"nullptr, d_l\w+\[2\]")
            self.assertNotIn("[1]", mixed)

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
