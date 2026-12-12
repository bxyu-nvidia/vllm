# NT4 GDP ReplaySSM

GDP uses one canonical FP32 recurrent matrix per live cache slot and bounded
input history instead of a full matrix snapshot for each speculative token.
The implementation is in `layers/mamba/ops/gdp_replayssm.py`, with model wiring
in `models/nemotron4.py` and metadata in `v1/attention/backends/gdp_attn.py`.

## Configuration

For the NT4 K128/V64 BF16 model, use native FlashInfer projected-input replay:

```text
--use-replayssm --mamba-backend flashinfer --replayssm-buffer-len 0
--enable-prefix-caching --mamba-cache-mode align
--speculative-config '{"method":"mtp","num_speculative_tokens":7}'
```

Logical windows 0 through 16 are supported. Window 0 still retains the current
verification window for speculative rollback; it does not disable history.
For NIXL PD, enable ReplaySSM on both producer and consumer. The current
handshake hashes the backend identity: ordinary NT4 advertises `GDN_ATTN`,
while ReplaySSM advertises `GDP_ATTN`, so mixed endpoints fail the handshake.

GDP requires FP32 SSM state and deterministic rounding. Align mode uses BF16
model inputs. Existing restrictions on pipeline parallelism and microbatching apply.
`mamba_cache_mode=none` remains supported without the live-request history pool.

The native implementation follows FlashInfer Mamba2's organization: CUDA headers,
TVM-FFI launchers, a JIT generator, and Python APIs under `flashinfer.mamba`.
GDP uses its own delta-rule recurrence. The older Triton implementation remains
an unpooled fallback for other supported state shapes.

## State and ownership contract

Canonical state contains convolution history (including the speculative tail)
and a `[heads, value_dim, key_dim]` FP32 matrix. Four auxiliary rings hold
post-convolution raw K in BF16, V or correction history, and decay/beta in FP32.
Native W0 stores FP32 corrections `beta * (V - state @ normalized_K)` computed
at verification. Historical replay skips those state-key dot products, retaining
the exact decay and FP32 outer-product FMAs. Raw BF16 V remains supported by the
FlashInfer API and is used for larger windows. The value-history dtype selects
the representation; grouped publication requires the same dtype across layers.
The projected ring has
`logical_window + 1 + num_speculative_tokens` entries. Native replay reads the
accepted history before overwriting its ring positions with current candidates.

For each verification window, the kernel reconstructs accepted history from the
canonical matrix and performs the candidate tokens' Householder updates. If
accepted history plus the current query exceeds the logical window, only the
previously accepted history is flushed to the canonical matrix. Candidate
outputs and ring entries remain tentative until sampling commits the accepted
count. Rejection therefore never publishes a discarded matrix snapshot.

Native projected W0 additionally commits the first verification input, which
is the already accepted token preceding the draft inputs (or a prompt token).
This removes one repeated update from the following step. Its caller advances
the ring by `old_count + 1` and records `accepted - 1` pending tokens; prefix
publication subtracts the same committed token. The native public API exposes
this as opt-in `commit_first_token=True`, requiring at least one accepted input
per nonempty verification row. vLLM enables it only for native projected W0;
hidden replay, larger windows, and other state shapes retain their original
convention. Convolution continues to use the full accepted-token count.

In align mode, canonical state and convolution checkpoints retain physical cache
indices. Each GDP layer has a separate history pool of `max_num_seqs` entries.
A physical-to-history map connects live state to its request-owned ring. Cached
prefixes own no history. V1 preserves ownership by request ID across scheduling
pauses and reordering, releasing it on finish/preemption. V2 uses persistent
request indices. Resumed requests import canonical state and reset their cursors;
continuing requests preserve history when their physical state slot changes.

Trackers are shared only within one physical cache-slot namespace. Layer forwards
read them; model-level postprocessing updates them once. GDP reuses Mamba2's
reset, migration, acceptance, prefix-publication and copy-on-write plans. Both
model runners forward actual accepted-token counts so convolution history follows
the accepted sequence. GDP materialization consumes only the current request
rows, including an empty batch: stale tail rows must never publish old plans.
Native projected-state publication batches layers in one call per cache group,
using Mamba2's compacted active-request list. It shares the per-layer recurrence
arithmetic; pointer tables and dependency anchors preserve storage ownership.

Null slots and zero-length requests are no-ops. Slot strides may include padding
or neighboring layers. Convolution writes to a separate output buffer so graph
replay cannot consume an input overwritten by an earlier execution.

For TP1, 40 GDP layers, MTP7, W0 and 256 live requests, projected history reserves
4.736 GiB/GPU with FP32 corrections (485 KiB/layer/request), compared with
3.564 GiB/GPU for BF16 raw V. It does not grow with context length or cached-prefix
count. GDP's history representation participates in the config hash so compiled
graphs and persisted startup memory plans cannot reuse an incompatible layout.
Canonical state, convolution, attention KV and 12 bytes/group/physical-block of
map/cursor metadata are additional. Allocation accounting subtracts the fixed
history reservation before sizing the physical pool; graph profiling's explicit
block-count override is honored even with its synthetic zero-byte budget.

`VLLM_GDP_REPLAY_HIDDEN_INPUTS=1` selects hidden-input replay, which stores each
GDP layer's exact BF16 projection input and recomputes historical K/V and gates.
Its W0 history reserves 2.041 GiB/GPU for the same dimensions, plus three hidden
inputs per canonical checkpoint. Reprojection adds GEMMs and can change BF16
rounding. The projected path is the default. PD participants must agree on the
selected state layout.

## Prefill and cache hits

GDP keeps ordinary scheduler-aligned prefill chunks, including MTP's block-drop
rule. Each chunk runs convolution and one ordinary FlashInfer prefill call,
writing its final canonical state. The scheduler ends a chunk at the reusable
prefix boundary before continuing the suffix in a private live slot. GDP does
not reserve an extra internal-checkpoint block or gather/split every layer's
prefill tensors. No-ReplaySSM prefill is unchanged.

For BF16 K128/V64 with equal query/key and value head counts, ReplaySSM packs
V and normalizes K/Q directly from the strided convolution output in one
Triton call. This removes temporary contiguous K/Q copies while preserving the
existing normalizer's FP32 reduction, epsilon and BF16 rounding. Other supported
geometries and `USE_DEFAULT_FLA_NORM=1` retain the original split/normalize path.
The convolution and FlashInfer prefill recurrence themselves are unchanged.

A resumed request imports the canonical checkpoint into its live slot and resets
stale cursors. Prefix publication reconstructs exactly the requested accepted
prefix, with convolution offsets handled by the worker. Hidden-input replay also
publishes the preceding three layer inputs in canonical storage. Warmup cleanup
includes GDP histories, ownership maps and cursors.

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
FlashInfer prefill, aligned prefix import, mixed prefill/verification batches,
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
