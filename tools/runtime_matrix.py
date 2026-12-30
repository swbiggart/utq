# SPDX-License-Identifier: Apache-2.0
"""Generate the family guide from the same decisions as utq doctor."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from utq.cli.doctor_model import _compatibility, _features  # noqa: E402

PROFILES = (
    ("Split dense", {"model_type": "llama"}),
    ("Fused dense", {"model_type": "phi3"}),
    ("Three-matrix MoE", {"model_type": "mixtral"}),
    ("MLA MoE", {"model_type": "deepseek_v3"}),
    ("Hybrid GDN and PLE", {"model_type": "qwen4_moe", "ple_layer_ids": [0], "vision_config": {}}),
    ("Two-matrix MoE with quantized experts", {"model_type": "nemochonk"}),
)
OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "runtime-matrix.md"


def render() -> str:
    rows = [
        "# Family and runtime compatibility", "",
        "Run `PYTHONPATH=python python3 tools/runtime_matrix.py` to refresh this table from `utq doctor`.",
        "Each cell describes a loading path. The installed runtime must recognize the exact architecture",
        "and the checkpoint’s required features. See [verification](verification.md) for measured results.", "",
        "`utq.hf.load` requires Transformers 4.45 or later. `utq.hf.register` requires Transformers 5.0 or later.", "",
        "| Family | vLLM | MLX | oMLX | Transformers |",
        "|---|---|---|---|---|",
    ]
    for label, config in PROFILES:
        support = _compatibility(_features(config, {}, {}, set()))
        cells = [support[k] for k in ("vllm", "mlx", "omlx", "utq_hf")]
        line = " | ".join([label, *cells])
        for name in ("utq.hf.load", "mlx-lm", "mlx-vlm", "--scope dense"):
            line = line.replace(name, f"`{name}`")
        rows.append(f"| {line} |")
    rows.extend(["", "Full two-matrix checkpoints require TensorFold. For NemoChonk encoded with `--scope dense`,",
                 "run `utq doctor ./model-utq` locally before using `utq serve`. The selected runtime must support",
                 "the source-format experts.", "",
                 "The [runtime CI jobs](../.github/workflows/matrix-ci.yml) check package integration",
                 "without downloading weights. They do not measure inference speed or GPU memory.", ""])
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf-8") != render():
            raise SystemExit("Regenerate docs/runtime-matrix.md with tools/runtime_matrix.py")
    else:
        OUTPUT.write_text(render(), encoding="utf-8")
