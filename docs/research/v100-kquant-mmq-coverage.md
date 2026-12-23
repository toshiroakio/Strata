# V100 Q4 Lite K-quant / dp4a coverage on main

Date: 2026-12-23  
Base: `main@b18c971857dacc79c87f8d8e3f4d636c8735754e` (main was still at this SHA when the batch started; 0.2.40 merge had not landed).  
Scope: source coverage only; no V100 benchmark or model-quality run.

## Result

**The q4_lite K-quant execution intent is already substantially covered by the fork's own fused kernels. No second kernel family or extracted MMQ implementation is added in this batch.** The current code supports Q2_K/Q3_K/Q4_K/Q5_K/Q6_K packed K-quant blocks and has a V100-compatible dp4a route. This is not a claim that the current implementation is the same algorithm as an upstream MMQ kernel or that its performance matches it.

## Coverage in the new main

- `engine/src/prefill/moe_fused_iq.cu:167-221` declares the Q2_K through Q6_K formats, block sizes and sub-block geometry in the fork's own type/layout layer.
- `engine/src/prefill/moe_fused_iq.cu:617-703` and `:792-900` implement format-specific K-quant decode / packed conversion. The code handles Q2_K and Q3_K scale/min layouts and Q4_K/Q5_K/Q6_K unpacking without importing an external MMQ implementation.
- `engine/src/prefill/moe_fused_iq.cu:1792-1795` and `:2585` identify the 256-value K-quant down superblock geometry. The q4_lite Qwen4 shape uses `n_ff=512`, so it is two complete 256-value superblocks per row.
- `engine/src/prefill/moe_fused_iq.cu:1902-1910` uses `__dp4a` for packed integer dot/sum work. The surrounding K-quant tile path stages decoded weights and accumulates the products in its own fused expert kernel.
- `engine/src/prefill/moe_fused_iq.cu:2962-2976` tracks K-quant capability and independent occupancy for KQ/KQD variants. `:3333-3356` sets up Q4_K/Q5_K gate/up and Q5_K/Q6_K down variants behind `STRATA_PF_FUSED_KQ` / `STRATA_PF_FUSED_KQD`; the q4_lite shape is explicitly called out in the KQD comment.
- `engine/src/q4lite/q4_dp4a_compat.cuh:1-15` provides the compatibility shim for architectures below sm_61. Native `__dp4a` is available from sm_61, therefore V100 sm_70 supports the instruction.
- `engine/src/prefill/mmq_resident_sort.hpp:40-101` is scheduling/readiness-tier ordering for MMQ expert work. It is not a K-quant MMQ device kernel and is not counted as kernel coverage.
- `engine/src/prefill/gemm.cu:2076-2134` contains a separate dense MMQ bridge under `STRATA_PREFILL_MMQ && __HIPCC__`; that HIP-only bridge is not evidence of a CUDA sm_70 MMQ implementation.

## What is and is not covered

| Requirement | Finding |
|---|---|
| K-quant block formats and decode | Present in the fork's fused kernel |
| K-quant expert products on V100 | Existing dp4a-compatible path is available |
| q4_lite KQD down geometry | Explicit 256-value superblock support; Qwen4 n_ff=512 |
| Isolated standalone MMQ algorithm | Not present as a separately selectable CUDA kernel |
| Proof of parity/performance against jmnargi's proposed extraction | Not established by source inspection |

The distinction matters: an isolated MMQ kernel could still be a different tiling/traffic optimization, but it would duplicate the current format decode and dot-product capability. Without a precise algorithmic delta and V100 measurements, adding a new kernel would be speculative rather than a clean extraction with a demonstrated gap.

## Decision

1. Do not add a second K-quant kernel or microbenchmark target in this batch: current q4_lite K-quant and dp4a execution is already represented in `moe_fused_iq.cu`.
2. Keep all defaults and production dispatch unchanged.
3. Treat a future MMQ extraction as a new optimization experiment only if its distinct memory/tiling strategy is specified and can be compared against the existing K-quant fused path.

## Hardware methodology (not run)

On the 4×V100 production-load stand, use the same binary, model/tokenizer hashes, CUDA/driver, prompt corpus, chunk sizes, routed-expert top-k, batch and context. Pin clocks/power policy and record temperature, clocks, CPU quota and free VRAM.

- Baseline A: current q4_lite K-quant route with all relevant opt-in flags at their production values.
- Candidate B: only the future isolated algorithm switch changes; all model, scheduler, chunk and cache settings remain fixed.
- Run A/B/B/A in separate fresh server processes, repeat at least three complete cycles, randomize the first arm on the next cycle, and retain raw logs.
- Before timing, run synthetic format-level tests for Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, including min/scale extremes, sub-block boundaries, odd row counts, tail tiles and n_ff=512 KQD rows. Compare each output against a high-precision CPU reference generated from the same packed inputs.
- Model quality: fixed prompts and continuation positions; first require lossless-greedy parity under the repository's CONTRIBUTING rules. Then compare identical logits for KLD (mean and max), top-1 agreement and greedy token mismatch rate. Report sample count and per-prompt distributions; do not infer quality from tok/s.
- Performance: prompt tok/s, per-layer expert gate/up and down time, GPU kernel time, host submission time, CPU utilization, VRAM and p50/p95/p99 latency. Reject wins within the measured run-to-run noise.
- No hardware, A/B, KLD or top-1 runs were performed by this branch.

## Not checked

- No CUDA build or ptxas resource report was run.
- No V100 launch/occupancy check was run.
- No parity or model-quality run was run.
- No comparison with a particular jmnargi commit was made; this report assesses the coverage in the specified fork main, not source equivalence.
