# V100 evaluation: alesha-pro non-kernel ideas

## Scope and compatibility boundary

This is a source-level comparison of the non-kernel ideas in alesha-pro/Strata with the current Strata fork. The inspected external snapshot is main at a325d86520a8b5ea5f3861cd6490a9301c77fc9b. The fork baseline is main at 42ead96c338ba41565c5e4e6aca5a086f3aa94d7. The reference project's public README identifies its primary optimization target as Ampere SM 8.6 consumer GPUs. Its SM 8.6 CUDA kernels and launch policies are not transferred. This report evaluates architecture, serving policy and numerical guardrails only.

No performance result from the RTX 3090 / SM 8.6 setup is treated as a V100 result. No production dispatch, default or kernel was changed. The existing V100 INT8 KV investigation is compared in place and is not duplicated.

## Executive assessment

| Topic | What the reference argues | Existing fork coverage | Decision |
|---|---|---|---|
| INT8 KV | INT8 KV supports long context with an optimized read path | Dedicated V100 read-path microbenchmark and direct INT8 decode exist | Do not duplicate; preserve benchmark scope and use it as baseline |
| GDN FP32 guardrail | Do not store recurrent state below FP32 without a quality suite | ordinary q4_lite path uses FP32; Halo fast mode has a BF16-state sub-switch enabled by default within that hardware-specific mode | Record the V100 guardrail and document the existing Halo-only exception; do not change defaults here |
| Multi-GPU DFlash2 layer split | Defer DFlash2 tap forwarding across layer-split stages | The fork already has a tap planner and async stage-to-head forwarding plan | No new implementation; verify hardware/pack applicability separately |
| Slot-aware routing | Pick the replica by cache reuse and in-flight load | Replica router and per-engine slot chooser already use content overlap and current slot state | Preserve the current policy and the tests rejecting client cache-key routing |

## 1. INT8 KV: compare, do not repeat

### Reference conclusion

The reference README advertises long-context INT8 KV together with DFlash2 on its SM 8.6 setup. Its measured throughput claims are tied to that hardware, model, build, and serving setup. They are not a transferable V100 speedup.

### Existing V100 evidence

The fork already has the document **docs/bench-results/2026-10-03-v100-kv-int8-read**. It is a kernel microbenchmark on Tesla V100-SXM2-16GB / SM 7.0, with CUDA 12.8; it is explicitly not a full-engine run.

Its audit distinguishes two paths:

- The fast fused decode path reads INT8 K/V directly from the pools, without a gather. K loads eight INT8 values through a uint2 load and one FP16 scale; the conversions and multiplies are scalar. V reads INT8 values and scales directly with coalesced access.
- The non-fast path gathers INT8 values into an FP16 scratch buffer before attention. This is where the experimental 8-wide gather was evaluated.

The existing gather comparison reports 15.85 µs / 401 GB/s for the 4-wide path and 14.05 µs / 452 GB/s for the 8-wide path in the documented microbenchmark configuration. The parity helper reports a worst INT8-vs-FP16 error of 0.590 steps. The report also says the normal fast decode path already uses the 8-value direct load and does not gather; it identifies that path as arithmetic-bound under the measured setup.

### Comparison and decision

The two projects are not measuring the same thing: the reference README makes end-to-end/serving claims on SM 8.6, while the fork's V100 report measures a specific gather kernel and audits the direct-read decode path. Do not compare their tokens/s numbers as if they were the same test.

Decision: no new INT8 KV benchmark and no duplicate implementation. Retain the existing V100 report as the baseline. A future study should only add an end-to-end engine run or a new format/path, and must keep the direct decode and gather fallback results separate.

## 2. GDN FP32 recurrent-state guardrail

### Reference policy

The reference README explicitly says that FP16/BF16 recurrent-state storage was tested and rejected because perplexity worsened. Its stated rule is to preserve FP32 recurrent state rather than accept silent quality loss. This is useful as a policy statement, but the reference's measured quality values remain reference-project results, not a V100 validation.

The accompanying GDN contract also makes an important distinction: FP16 operands with FP32 accumulation are a mixed-precision compute path; they are not the same as storing the recurrent state in FP16/BF16 between prompt chunks. The recurrent state is carried across chunks, so storage rounding can accumulate across the sequence.

### What the fork does

In q4_lite, GdnState exposes FP32 recurrent storage through float* S. The separate uint16_t* S_bf16 form is documented as the STRATA_HALO_Q4 fast form. The implementation enables it only when the Halo-specific GDN BF16 switch is active and the Halo fast path is available.

When BF16 state is used, the implementation converts it to an FP32 scratch state for recurrence work and converts the updated state back to BF16. The arithmetic scratch therefore does not remove the recurrent-storage quantization at the chunk boundary. This exception is not the ordinary q4_lite CUDA/Volta path.

### Policy recommendation

Adopt the following guardrail as documentation and review policy:

1. q4_lite / V100 recurrent state remains FP32 by default. Do not change the default state storage type in this task.
2. Do not introduce FP16 or BF16 recurrent-state storage for V100 or another backend without a quality suite covering long contexts and multiple consecutive prefill chunks.
3. Keep mixed-precision compute (for example, lower-precision operands with FP32 accumulation) conceptually separate from lower-precision recurrent-state storage.
4. Keep the existing BF16-state path fenced to Halo fast mode. Its sub-switch is currently enabled by default when Halo fast mode is active; record this as an existing Halo-specific exception. Do not generalize it to Volta or another backend without separate quality evidence.
5. Quality evidence must include an FP32 control, repeat/noise controls, perplexity on a representative corpus, token/answer checks, and recurrent-state comparisons at chunk boundaries. Reuse the repository's existing GDN numerical tolerances where applicable; do not invent a looser threshold for a new path.

Decision: record the guardrail in this research report only. No GDN code or defaults are changed. This protects the ordinary q4_lite/V100 path while explicitly retaining the existing Halo-only BF16 exception. Whether the Halo BF16-state path itself has sufficient current quality evidence remains an open question; this task does not remove or re-default it.

## 3. Multi-GPU DFlash2 layer split

### Reference idea

The reference README describes a fix for DFlash2 with multi-GPU layer splitting: draft taps produced on earlier stages must reach the stage that owns the DFlash2 drafter. The stated architecture is deferred/asynchronous tap gathering rather than moving the drafter's model or kernels onto every stage.

### What the fork already has

The fork has a dedicated split-DFlash2 tap planner in **engine/src/comm/split_dflash2.hpp**. It builds a per-stage plan from the split boundaries, target-layer count, embedding width, requested tap layers and tap style. The final stage is the DFlash2/head stage. Earlier stages with requested taps are marked to forward those activations to the head.

The same header exposes an eligibility rule for eager forwarding: forwarding is considered when the split-DFlash2 switch is on, the stage has taps, the producing and landing devices differ, and the request is not a batch-record case. Its comments describe enqueueing the copy at the boundary handoff so it overlaps later-stage compute.

The generation path also has explicit DFlash2 pack/tap semantics. The tap may be the completed target-layer output or the next layer's block input; the correct choice is tied to the pack's contract. The split path carries per-stage cache/plan state, rather than treating a multi-GPU run as one undifferentiated device.

### Applicability and decision

The reference and the fork are aligned architecturally: keep the drafter on the final stage and move only the tap activations required by the drafter, with asynchronous boundary forwarding where safe. The local planner and generation integration already cover the core idea.

Decision: no second forwarding implementation. Preserve the current switch-off default and pack-driven tap semantics. A future V100-specific validation should verify the selected pack's tap contract, stage-boundary ownership, copy/event ordering, and greedy output against the single-GPU control. Availability of a supported DFlash2 pack and the full layer-split path on a 4×V100 system was not established by this source review.

## 4. Slot-aware routing

### Reference idea

The reference Router stores prompt-prefix block hashes and routes each request to the living replica with the lowest estimated cost: tokens that must be read again plus a load charge for in-flight requests. It uses 64-token blocks as an index, not as proof that a conversation's full prefix is present. The engine verifies the actual prefix. This creates affinity for a replica that already holds a useful prefix, without keeping a busy replica at all costs.

### What the fork already has

The fork's terminal/serve/replicas.py already has a similar routing model. It indexes prompt/answer history in 64-token blocks and calculates replica cost using the unmatched prompt tokens and active-request load. The local policy also accounts for available slots, prefill-rate skew and decode-rate tie-breaking when measurements are available.

Inside an engine, slot selection is separate from replica selection. The test **terminal/serve/test_cache_key_slot.py** explicitly protects against using a client-supplied prompt_cache_key to select a slot. The engine chooses from the prompt's actual held prefix and current slot state. The tests cover the no-key rule, empty-overlap ties, longest held prefix, avoiding a slot another conversation has overwritten, the Inkling slot-zero preference, and filling a pipelined group hole.

This distinction matters: a cache key supplied by a client is not authoritative evidence that a specific engine slot still contains that conversation.

### Applicability and decision

The architectural idea is already covered at both levels: replica routing uses prefix affinity plus load, while slot selection uses actual prompt overlap and live slot state. The current policy deliberately avoids routing from client cache keys.

Decision: no prototype and no routing-policy change. Preserve the current tests and content-based decision. Revisit only if a measured serving workload demonstrates that the replica cost model or its prefix index is causing avoidable cache misses or imbalance.

## Decisions and non-goals

- No SM 8.6 CUDA kernel or launch policy was copied.
- No INT8 KV benchmark was duplicated; the existing V100 microbenchmark remains the evidence base for its specific read-path scope.
- The GDN FP32 guardrail is accepted as a review policy for ordinary q4_lite/V100 state storage. No default, code path or Halo-specific opt-in was changed.
- Multi-GPU DFlash2 tap forwarding and slot-aware routing are already represented in the fork; no duplicate implementation was added.
- No benchmark or full-engine test was run as part of this source review.
- No PPL/quality result was generated on V100. The report does not claim that reference-project results establish V100 numerical behavior.

## Sources inspected

### External reference
- Snapshot: [alesha-pro/Strata at a325d865](https://github.com/alesha-pro/Strata/tree/a325d86520a8b5ea5f3861cd6490a9301c77fc9b)
- [README and stated SM 8.6 scope / GDN quality conclusion](https://github.com/alesha-pro/Strata/blob/a325d86520a8b5ea5f3861cd6490a9301c77fc9b/README.md)
- [GDN prompt-path contract](https://github.com/alesha-pro/Strata/blob/a325d86520a8b5ea5f3861cd6490a9301c77fc9b/docs/GDN_CONTRACT.md)
- [Replica routing implementation](https://github.com/alesha-pro/Strata/blob/a325d86520a8b5ea5f3861cd6490a9301c77fc9b/terminal/serve/replicas.py)
- [Slot-routing tests](https://github.com/alesha-pro/Strata/blob/a325d86520a8b5ea5f3861cd6490a9301c77fc9b/terminal/serve/test_inkling_slot_routing.py)

### Fork mechanisms reviewed
- docs/bench-results/2026-10-03-v100-kv-int8-read
- engine/src/q4lite/q4_gdn.hpp and q4_gdn.cu
- engine/src/q4lite/q4_kv_elastic.hpp and q4_kv_elastic.cu
- engine/src/q4lite/q4_radix_arena.hpp
- engine/src/comm/split_dflash2.hpp
- engine/src/program/generate.cpp
- terminal/serve/replicas.py
- terminal/serve/server_parts/core.py
- terminal/serve/test_cache_key_slot.py

