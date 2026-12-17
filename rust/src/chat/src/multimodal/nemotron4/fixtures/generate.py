# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regenerate CPU image parity fixtures using vLLM's NT4 Python processor.

Run with .venv/bin/python from the vLLM checkout. No model weights are needed.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[7]
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "nt4_processor", ROOT / "vllm/transformers_utils/processors/nemotron4.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

cases = [
    ("shrink", 113, 79, 56, False),
    ("large_shrink", 1049, 1537, 56, False),
    ("enlarge", 31, 43, 1036, False),
    ("mixed", 29, 150, 56, False),
    ("aligned", 56, 28, 1036, False),
    ("alpha", 17, 23, 1036, True),
    ("half_even", 57, 112, 56, False),
    ("integer_shrink", 112, 56, 56, False),
]
manifest = []
for name, width, height, edge, alpha in cases:
    y, x, c = np.indices((height, width, 4 if alpha else 3))
    array = ((x * 17 + y * 31 + c * 53) % 256).astype(np.uint8)
    image = Image.fromarray(array)
    processor = module.Nemotron4ImageProcessor(size={"longest_edge": edge})
    result = processor(images=[image], return_tensors="pt")
    pixels = result["pixel_values"].numpy().astype("<f4")
    pixels.tofile(HERE / f"{name}.f32")
    manifest.append(
        dict(
            name=name,
            width=width,
            height=height,
            edge=edge,
            alpha=alpha,
            shape=list(pixels.shape),
        )
    )
(HERE / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n")
