# Nemotron4 model port

This port adds native `Nemotron4ForCausalLM`,
`Nemotron4ForConditionalGeneration`, and `Nemotron4MTPModel` registration to
vLLM 0.32.0. It builds on the local online NVFP4 implementation described in
[NT4 online NVFP4](nt4_online_nvfp4.md). The source donor is
`b409b72f996dbf2c2080350541c20bf13f9b8957`; this port starts at local vLLM
`56f678c0a66f68cffd64e50095779dc9be2bf0b5` and uses the step-3 FlashInfer tree.

## Model and checkpoint contract

`Nemotron4TextConfig.layer_types` defines the backbone: `linear_attention`
(GDP), `mlp`, `attn`, `shortcut_moe_attn`, or `shortcut_moe_gdp`. The backbone
retains learned wide residual reads, writes, and retention, NoPE attention,
GDP's headwise projection layout, and clamped squared-ReLU MLPs. The checkpoint
must supply the model dimensions and NT4-specific configuration fields.

The online NVFP4 configuration is:

```python
quantization="online"
quantization_config={"moe": "nvfp4_per_token"}
```

Select `flashinfer_prims` or `flashinfer_trtllm` as the MoE backend. Use BF16
activations and bias-free experts. Prims supports the local DWDP path;
TRTLLM uses replicated experts. Experts are allocated on the meta device and
quantized through the existing layerwise online loader, without allocating the
full checkpoint's BF16 expert weights on the GPU.

Shortcut blocks route the pre-mixer read through the latent projections and
routed experts; shared experts consume the post-mixer read. This implementation
uses the local MoE runner sequentially and preserves its reduction and refit
lifecycle. The donor's side-stream overlap is not enabled. Both score-space
and logit-space correction bias select experts with unbiased sigmoid mixing
weights, applying the routed scaling factor once.

Loaders accept the wrapped `model.language_model.*` and text-only `model.*`
backbone prefixes, split Q/K/V projections, fused `experts.up_proj` /
`experts.down_proj`, and per-expert `experts.<id>.<projection>.weight` tensors.
GDP projection weights and block scales use the same headwise sharding.
The initial checkpoint loader requires both indexer projections for every
sparse attention layer. Incremental refits may contain partial weights and do
not run that whole-checkpoint validation.

## MTP

Use `speculative_config={"method": "mtp", "num_speculative_tokens": K}`.
The draft model consumes `mtp.*`, shared embeddings, and the LM head; the target
skips MTP weights. Explicit online quantization settings propagate to the draft.
Each MTP block normalizes the embedding and target hidden state, concatenates
and projects them, and applies a single-stream NT4 attention/MoE block.

`mtp_use_repeated_layer=true` creates one physical block for every draft step.
Otherwise, independent blocks cycle with `spec_step_idx`, following the local
multi-module proposer contract. `moe_shortcut_disable_mtp` selects ordinary
attention-then-MoE instead of a shortcut block. The draft exposes the current
`embed_input_ids`, logits, and local-argmax interfaces.

## Conditional generation

The wrapper delegates language execution and hybrid state descriptions to the
text model and adds the Pixtral vision tower, spatial merger/projector, image
embedding insertion, and video tubelet projection. The native processor ports
the donor's resize, alpha compositing, patch geometry, frame sampling, timestamp
labels, and image/video prompt expansion. The `nemotron4_t2` video loader retains
fractional sampling rates and training-style frame labels.

## Validation and remaining integration

Focused tests cover GDP projection/scale sharding, fused wide residuals against
PyTorch references, both expert checkpoint layouts, both online NVFP4 backends,
MTP block selection and checkpoint loading, graph replay after refits with stable
parameter pointers, native image conditioning, and image/video processing.
The MTP model tests substitute a dense causal attention oracle for paged cache
execution. Hybrid construction verifies the full layer pattern and indexer
requirements; it does not execute the full hybrid model.

GDP mixer and SDSA layer/backend dependencies are included so the model can be
constructed. GDP now uses the local [ReplaySSM lifecycle](nt4_gdp_replayssm.md), including
accepted-token state and prefix materialization. Reconciling SDSA's 64-token
pages with the 128-token cache/prefix boundary remains subsequent integration work. End-to-end hybrid serving, prefix caching, MTP acceptance,
NIXL/Mooncake transfers, full-checkpoint accuracy, and multi-node NCCL/refit are
not certified by these tests. Rust frontend media processing is also not ported
in this step; conditional-generation coverage is for the Python frontend.

Optional tests against an external NeMo RL training checkout require the donor's
visual preprocessing helpers. The current local NeMo RL version lacks those
helpers, so pixel parity with that checkout is unverified. The self-contained
donor reference tests do not establish parity with a different trainer version.

No native vLLM sources are changed, so the frozen release native wheel remains
usable. Container build pins are unchanged. See the pipeline's
`results/nt4-build-contract/step4/` for the exact source archive, patches, and
validation logs.
