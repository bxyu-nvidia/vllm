# NT4 GDP ReplaySSM

GDP uses one canonical FP32 recurrent matrix per live cache slot and bounded
input history instead of a full matrix snapshot for each speculative token.
The implementation is in `layers/mamba/ops/gdp_replayssm.py`, with model wiring
in `models/nemotron4.py` and metadata in `v1/attention/backends/gdp_attn.py`.

## Configuration

Use the existing ReplaySSM lifecycle configuration:

```text
--use-replayssm --mamba-backend flashinfer --replayssm-buffer-len 16
--enable-prefix-caching --mamba-cache-mode align
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

The logical replay window must be at least `1 + num_speculative_tokens` and at
most 16. GDP requires FP32 SSM state and deterministic rounding. Align mode uses
BF16 model inputs. Internal prefill checkpoints must include at least
`gdp_conv_kernel - 1` query tokens; choose `--prefix-match-unit` at least that
large (the usual 128-token unit satisfies this). The existing restrictions on pipeline parallelism and
microbatching apply. `mamba_cache_mode=none` is also supported. The selector
`flashinfer` enables the shared lifecycle; GDP prefill uses FlashInfer, while
the new replay and materialization kernels use Triton.

## State contract

Canonical state contains convolution history (including the speculative tail)
and a `[heads, value_dim, key_dim]` FP32 matrix. Four auxiliary rings hold raw
keys and values in the model dtype, and decay and beta in FP32. Each ring has
`logical_window + 1 + num_speculative_tokens` entries, so tentative writes cannot
overwrite committed history. Rings are separately accounted for and allocated
through the existing block-major ReplaySSM cache pool.

For each verification window, the kernel reconstructs accepted history from the
canonical matrix and performs the candidate tokens' Householder updates. If
committed history plus the current query exceeds the logical window, only the
previously accepted history is flushed to the canonical matrix. Candidate
outputs and ring entries remain tentative until the model runner commits the
accepted count. A rejection therefore never selects a discarded matrix snapshot.

Tracker tensors are shared only within one physical cache-slot namespace. Layer
forwards read them; model-level postprocessing updates them once. GDP reuses the
same reset, migration, acceptance, prefix-publication and copy-on-write plans as
Mamba2. Both model runners forward the actual accepted-token counts to GDP so
convolution history follows the accepted sequence. Its materializer reconstructs exactly the requested accepted prefix.
The generic worker handles convolution checkpoint offsets alongside that matrix.
Null slots and zero-length requests are no-ops, and slot strides may include
padding or neighboring layers. Convolution writes to a separate output buffer,
so graph replay cannot consume an input overwritten by an earlier execution.

## Prefill and cache hits

The metadata builder uses the scheduler's checkpoint placement, including MTP's
block-drop rule. FlashInfer computes the full prefill and final state. When an
internal checkpoint is requested, a second, batched prefix-only call computes
that exact state; the shared exporter writes it with the corresponding raw
convolution history. This supports arbitrary checkpoint token boundaries without
changing the FlashInfer native ABI, at the cost of recomputing that prefix.

A resumed request imports the canonical checkpoint into its live slot and resets
stale ring cursors. A continuing request that changes slots migrates all canonical
state, rings and trackers, including after asynchronous rejection. The existing
warmup cleanup now includes GDP rings and cursors.

## Compilation and cache transfer

The default compilation split points include `vllm::nemotron4_gdp` and
`vllm::sdsa_indexer`. The GDP gate is contiguous at the opaque-op boundary so
Inductor's padded GEMM output stride cannot leak into the next compiled region.
The MoE output norm uses normal IR dispatch while tracing; its eager override
stays outside the traced graph.

SDSA indexer and attention caches may occupy separate hybrid cache groups, with
different manager block sizes and unrelated physical block IDs. Both expose
64-token kernel pages. Selection reads the indexer table, while prefill unions
and decode token slots use the core attention table. Ragged speculative rows
carry their original request indices when selecting the core table. NIXL uses
shared transfer granularity across the hybrid groups; a contiguous MQA kernel
row can contain multiple transfer pages. Registration splits that row into byte
slices so descriptor offsets remain within the owning cache allocation.

NIXL transfer requires `VLLM_SSM_CONV_STATE_LAYOUT=DS`. GDP's convolution layout
is `[V_0, ..., V_(N-1), K_0, ..., K_(N-1), Q]`. Each Householder projection is
sharded independently across heads; merging all V or K projections into one
transfer range would assign the wrong heads when P and D use different TP sizes.
The transfer contains canonical convolution history and the FP32 recurrent
matrix. Replay rings and cursors are local scratch and are reset on import.

Mooncake restart persistence requires an independent store owner
(`mode=standalone-store`); an embedded worker-owned pool disappears with that
worker. Keep the model/cache namespace, checkpoint weights, KV dtype, state
layout, and connector configuration consistent across the writer and reader.
A restarted engine must start with an empty local cache to establish an external
hit. Store-owner or master restart durability requires a separate offload/recovery
test; engine restart alone does not establish disk durability.

## Validation scope

Kernel tests compare every accepted state and output against an independent FP32
PyTorch recurrence across Householder counts, value widths, replay windows,
ragged batches, rejected drafts, ring flushes/wraparound, null slots, materialized
prefixes and CUDA graph replay. Model tests exercise the real convolution,
FlashInfer prefill, internal prefix import, mixed prefill/verification batches,
block migration and repeated acceptance/rejection against a full-sequence oracle.

Synthetic engine checks use a small NT4 model with dense NoPE attention to isolate
GDP. They compare uncached generation, prefix-cached ReplaySSM and MTP, including
real cache hits, shared prefix checkpoints and full decode CUDA graphs. An
n-gram draft check exercises accepted drafts as well as rejection; synthetic MTP
weights exercise the all-rejected path. This is integration validation with synthetic weights, not a
trained-checkpoint quality evaluation. Additional SDSA tests poison indexer pages
and compare the independent core page mapping against an FP32 attention oracle,
including ragged rows, BF16/FP8 caches, and graph replay. GDP transfer geometry
tests cover Householder sharding in both TP directions. Multi-node
NIXL/Mooncake/NCCL validation remains separate. No serving throughput claim
is made for this implementation.

The pipeline's `results/nt4-build-contract/step5/` contains exact test results,
engine scripts, logs, source hashes and the complete patch.
