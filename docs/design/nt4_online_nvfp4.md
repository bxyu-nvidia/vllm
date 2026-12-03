# NT4 online NVFP4 experts

This port adds the NT4 expert contract to the existing online NVFP4 loader and
FlashInfer Prims / TRTLLM modular experts. It does not register the NT4 model or
implement its attention/state-cache integration.

## Model integration

Construct `FusedMoEFactory` with `activation="relu2_clamp_no_mul"` and
`activation_clamp_value=<positive finite float or None>`. Use BF16 inputs,
non-gated, bias-free experts and the `nvfp4_per_token` online quantization scheme.
Select `flashinfer_prims` or `flashinfer_trtllm` with the normal MoE backend option.
The existing layerwise loader quantizes each layer before releasing its BF16
weights. Per-expert weight scales, DWDP resident shards, and reload hooks remain
part of that loader; the model must not accumulate a full BF16 expert checkpoint.

The donor semantics are from `azuker/oargov/nm4-plumbing` at
`b409b72f996dbf2c2080350541c20bf13f9b8957`, specifically `_expert_mm` in
`vllm/model_executor/layers/fused_moe/experts/nemotron4.py`. The donor's checkpoint
CuTe implementation is not the online loader: this port adapts the math to the
two requested backends and existing refit lifecycle.

## Numerical contract

1. Quantize input per token to NVFP4; run FC1 with per-expert weight scales.
2. Round dequantized FC1 output to BF16.
3. If configured, compute `clamp * tanh(float(x) / clamp)` and round to BF16.
4. Compute `relu(float(x)) ** 2` and round to BF16.
5. Multiply by the routing weight (retaining FP32 routing weights), round to BF16.
6. Quantize this result per token to NVFP4, run FC2, round each expert to BF16,
   and sum routed outputs without multiplying by the routing weight again.

Both FlashInfer backends share a native CUDA activation helper. Prims uses an
identity epilogue on its non-gated FC1 schedule; TRTLLM explicitly permutes the packed inputs and their scales, then uses
non-routed identity cubins for FC1 (the pinned cubins have no routed identity
FC1 variant). Both projections remain TRTLLM cubin GEMMs.
The operation between FC1 and FC2 is intentionally explicit: fusing across those
BF16 casts changes the NT4 result. An absent clamp is encoded as zero in the
per-expert FlashInfer clamp tensor. Deferred finalize returns unit weights.

## Build and validation

Requires the step-2 FlashInfer port plus this step's Python and native changes.
The FlashInfer JIT module has an `_nt4` suffix so an older precompiled wrapper
cannot silently satisfy the new ABI. Build a source FlashInfer wheel; vLLM changes
are Python-only and retain the frozen release native-wheel contract.

Focused tests:

```bash
.venv/bin/python -m pytest tests/kernels/moe/test_trtllm_nvfp4_moe.py -k nt4
.venv/bin/python -m pytest tests/model_executor/offloader/test_dwdp.py -k 'refit_matches and nt4'
.venv/bin/python benchmarks/kernels/benchmark_nt4_online_nvfp4.py --output nt4.json
```

FlashInfer's `tests/prims_ts/test_moe_nvfp4_support.py -k nt4` also tests the shared
activation helper and tactic selection. Its existing FP4 trace reference still
rejects activation 11 explicitly; the vLLM numerical test provides the independent
NT4 projection/activation/quantization reference. Full-checkpoint model accuracy,
expert-parallel multi-node execution and serving validation require later steps.
The optional split FlashInfer DA-body ABI and expert LoRA are rejected for NT4.
