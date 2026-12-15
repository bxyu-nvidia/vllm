# NT4 managed capture and refits

NT4 uses the existing routed-expert capture and NeMo RL managed P/D refit
protocols. Capture binds to the target model's `MoERunner` instances. Dense
layers are omitted from the training columns, and the MTP drafter must not
overwrite the target's route buffer.

Managed P/D enables `aux_output_config.use_capture_handoff`. The engine adapter
joins prefill and decode routes at the acknowledged NIXL transfer boundary and
stages native token IDs, raw log-probabilities, sampler top-k, and routes through
TransferQueue. A child call resolves the exact parent tokens from its staging
chain and recomputes the parent's final unsampled routing position. Its last
route row remains the `-1` sentinel.

The refit source is BF16/FP16 checkpoint weights. Online NVFP4 packing runs on
the receiver for both FlashInfer Prims and TRT-LLM. The managed worker includes
co-trained MTP in the same layerwise reload lifecycle. Its single reusable
collective receive buffer must not remain aliased by deferred loader tensors.
Reloading refreshes packed expert scales and kernel references while preserving
parameter and capture-buffer addresses and checkpoint FP8 KV calibration, so
existing CUDA graphs remain valid.

For `keep`, close capture admission, pause the scheduler and transfer leases,
and suspend capture I/O before receiving weights. Publish the new version only
after every receiver has finalized, then resume transfers, capture, and
scheduling. Active calls retain their original admission version and cache;
an identical-weight refit must preserve their tokens and routes, with probabilities
within the declared numerical tolerance.
A drained changed-weight refit can invalidate caches and must match an engine
freshly loaded from the new checkpoint.

`tests/model_executor/test_nemotron4_model.py` exercises capture through repeated
graph-safe refits for both router bias conventions, both expert checkpoint
layouts, and both NVFP4 backends. It changes selection biases between refits,
checks routes against independent top-k selection, and poisons unused rows to
detect stale output or padding writes. The NT4 case in
`tests/model_executor/offloader/test_dwdp.py` checks two-GPU peer shards and
scales against replicated weights across repeated updates.

The step-7 integration harness and evidence live in the pipeline artifact
directory `results/nt4-build-contract/step7`. It uses a small deterministic
on-disk hybrid NT4 checkpoint, real Ray/TransferQueue, NIXL P/D, and the
production `PDRefitWorkerExtension` collective receiver. Capture-on comparisons
use capture-off P/D references with matching backends and cache conditions;
single-engine prefill has slightly different low-precision arithmetic.
The harness also retains a long capture-only control: it requires identical token
IDs and an absolute log-probability error below `0.01`. Capture-only cross-engine
variation reached about `0.0081`; this integration does not claim bitwise
probability equality. The focused MoE graph/eager comparisons remain exact.

Use NeMo RL's declared Gym dependency for managed capture. The separate
standalone benchmark Gym checkout has a different staging API and is not a
drop-in replacement for the managed capture adapter. These checks do not
certify the production container, full trained-model quality, multi-node
collectives, or a rollout that changes weights while retaining old KV states.
