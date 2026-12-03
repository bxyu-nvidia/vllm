# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic NT4 online NVFP4 latency; no model checkpoint is loaded.

Example: python benchmarks/kernels/benchmark_nt4_online_nvfp4.py --output nt4.json
"""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from flashinfer.testing import bench_gpu_time

from tests.kernels.moe.test_trtllm_nvfp4_moe import _make_nt4_online_case
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.v1.worker.workspace import init_workspace_manager


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 129])
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--intermediate", type=int, default=512)
    args = parser.parse_args()
    init_workspace_manager(torch.device("cuda"))
    rows = []
    with set_current_vllm_config(VllmConfig()):
        for backend in ("flashinfer_prims", "flashinfer_trtllm"):
            for tokens in args.tokens:
                torch.manual_seed(19)
                method, layer, x, ids, weights, _ = _make_nt4_online_case(
                    backend, tokens, args.intermediate, args.hidden, 0.25
                )
                run = partial(method.apply, layer, x, weights, ids, None, None)
                run()
                samples = bench_gpu_time(run, use_cuda_graph=True)
                rows.append(
                    dict(
                        backend=backend,
                        tokens=tokens,
                        median_ms=float(torch.tensor(samples).median()),
                    )
                )
    args.output.write_text(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                experts=4,
                top_k=2,
                hidden=args.hidden,
                intermediate=args.intermediate,
                clamp=0.25,
                mode="CUDA graph, default tactics, synthetic weights",
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
