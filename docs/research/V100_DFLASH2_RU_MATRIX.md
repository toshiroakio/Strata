# V100 DFlash2: Russian acceptance, latency and quality matrix

Date: 2026-12-20  
Branch: `strata-v100-lab`  
Status: source/methodology reconstructed and matrix documented; no V100 inference run.

## Community source and limits

The closest reproducible community reference found is [aktalascloud/strata-legacy-gpu, branch `desktop`](https://github.com/aktalascloud/strata-legacy-gpu/tree/desktop):

- [Benchmark runner](https://github.com/aktalascloud/strata-legacy-gpu/blob/desktop/legacy-p40/research/swift-qwen4-bench.mjs) (blob `663f050e96161ca1e652e57027cff83de07a0c89`).
- [HybridSpec / raw results and method notes](https://github.com/aktalascloud/strata-legacy-gpu/blob/desktop/legacy-p40/research/swift-0235-hybridspec.json) (blob `03b8174c1aafd50c95c8883b4e3c1357846f4cef`).
- [Project README and pinned artifacts](https://github.com/aktalascloud/strata-legacy-gpu/blob/desktop/README.md).

The reported setup is a Tesla P40 (sm_61), CUDA 12.9, Swift Qwen4 Heretic 35B, Loop T2, DFlash2 Q4_0 and 262,144-token context. The method uses Russian prompts, temperature 0, seed 42, high reasoning and checkpointing disabled. The benchmark runner checks cold prefill (`cache_n == 0`), successful completion, Cyrillic output and the expected numeric answers; it records engine timings, first-answer latency, reasoning token count and SHA-256 hashes of prompt, answer and reasoning.

This is a useful test design, not V100 evidence. P40 is Pascal sm_61, not Volta sm_70. The companion JSON explicitly warns that hashes check output equality, not semantic quality; it also notes one wide pass and unlocked GPU clocks. The README reports changed answers on some journal prompts while the extracted numeric facts stayed correct. A V100 acceptance suite must therefore score semantics separately from exact text equality.

The community artifacts also include prose and Python-code prompts in the HybridSpec JSON. Preserve their original prompt text and hashes when reproducing that suite; do not silently substitute paraphrases.

## Freeze the target before measuring

The current fork tree inspected for this lab identifies itself as engine 0.1.85 in `engine/CMakeLists.txt`, while the originally requested production binary was reported as 0.1.84. A result from the current branch must not be labelled an engine 0.1.84 result. First record the exact engine source commit, executable hash, CUDA build flags and DFlash2 pack hash. Run the matrix against the exact 0.1.84 source/build for the requested comparison, then optionally repeat against 0.1.85 as a separate version cell.

Pin and record:
- Four V100 cards, compute capability sm_70, device UUIDs, PCIe/SXM type, power limit and clocks.
- Driver, CUDA toolkit/runtime, compiler, build commit and complete CMake/CUDA architecture flags.
- Exact base GGUF shard hashes, PLE shard hash, Loop T2 file hash and DFlash2 Q4_0 pack hash.
- Context/KV type, maximum context, batch/parallel settings, layer split, expert residency and host RAM/cgroup limits.
- Full engine argument list, environment and DFlash2 settings. Never rely on a preset name without storing its resolved arguments.

The community README pins DFlash2 source at Hugging Face revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, Loop T2 at `7075570aadec5c33168c9295521d032bc2b83c48`, and the Packer at `terminal/tools/dflash2_pack.py`. Preserve these revisions or record the different revisions actually tested.

## Matrix

Use the identical prompt bytes, base model, quantization, PLE, KV format, context, seed and sampling for both control and treatment. Restart the engine between profile changes so that DFlash2 state, GPU allocations and caches cannot leak between arms.

| Cell | Draft mode | Profile | Purpose |
|---|---|---|---|
| C0 | no speculative draft | existing non-DFlash2 control profile | Quality and latency baseline |
| D1 | DFlash2 Q4_0 | Loop T2, fixed confidence 0.50 | Direct reproduction of the community's fixed-confidence setup |
| D2 | DFlash2 Q4_0 | HybridSpec/adaptive profile as supported by the pinned engine | Compare fixed and adaptive acceptance |
| D3 | DFlash2 Q4_0 | community's shipped DFlash2 ×4 profile, with its exact resolved settings | Verify the packaged profile, separately from the benchmark runner's `loop_passes: 2` request |
| D4 | DFlash2 Q4_0 | same as D1, but cold and warm PLE/KV state reported separately | Detect cache- and I/O-dependent effects |

Do not infer that the runner's `loop_passes: 2` is the same thing as the README's DFlash2 ×4 profile. Record the actual runtime settings. If a requested profile is not supported by the selected engine build, mark that cell unsupported instead of approximating it.

Run at least five repetitions per cell. Alternate or randomize C0/D1/D2/D3 order to reduce thermal and clock bias. Do not run two full engine instances concurrently on the same V100 set. Separate cold-prefill trials (restart and verify `cache_n=0`) from warm/reuse trials. Capture a run manifest before each request.

## Prompt suite

The original community benchmark runner provides four deterministic Russian numeric-extraction cases:

| Case | Shape | Expected invariant |
|---|---|---|
| short1 | short journal / single out-of-range measurement | exact measurement index, pressure, limit and exceedance |
| long1 | longer journal | same four numeric facts |
| short2 | short journal, second city/data seed | same four numeric facts |
| long2 | longer journal, second city/data seed | same four numeric facts |

It also supports:
- `STRATA_BENCH_WIDE=1`: a wider prompt fixture.
- `STRATA_BENCH_WIDE=near`: near-context-cap run, requiring at least 250,000 prompt tokens in the reference runner.
- Two additional HybridSpec fixtures: a 400–450-word Russian prose response and a Python CSV aggregation implementation with five `unittest` tests.

Use the original generated prompts as-is and store their exact SHA-256 values. The P40 runner's near-cap path uses a smaller completion budget (512 tokens); retain that budget or record a change.

## Required measurements

For every request, save one JSONL record with:
- `cell`, `repeat`, `case_id`, source/build/model/pack hashes, full profile and seed.
- Prompt token count, prefill ms and tok/s, cache token count, first visible-answer ms, completion token count, reasoning token count, decode ms and tok/s, total wall ms and finish reason.
- Draft tokens proposed (`draft_n`), accepted (`draft_n_accepted`) and acceptance ratio `draft_n_accepted / draft_n` (null when no draft tokens were proposed).
- Prompt, answer and reasoning hashes; store raw answers separately.
- Per-GPU VRAM, utilization, clocks, power and temperature; process RSS, host MemAvailable, swap and disk I/O if PLE is active.

The reference runner already streams the OpenAI-compatible endpoint, captures answer/reasoning text, asserts a complete stop, enforces cold prefill and Cyrillic output, checks numeric regexes, and stores timing/hash data. Extend its output to include explicit draft acceptance fields and quality scores; do not treat a matching hash as a semantic pass.

## Quality gates

Score each case independently of latency:

1. **Numeric extraction:** exact expected index, value, limit and arithmetic difference; any wrong number is a fail.
2. **Russian response:** answer is in Russian, follows requested format/length, does not invent measurements and provides a coherent explanation.
3. **Prose:** manual blind rubric for coherence, continuity, grammar, word-count requirement and whether the ending resolves the story.
4. **Code:** parse/execute the Python implementation and run all five supplied tests; verify integer arithmetic and malformed-row handling.
5. **Stability:** no truncated outputs, engine errors, OOM, watchdog trips or corrupted KV/draft state.

Draft acceptance is a performance diagnostic, not a quality score by itself. A high acceptance ratio cannot compensate for incorrect answers. Exact answer hashes can be useful for identifying deterministic drift, but different correct answers must not be classified as failures solely because their hashes differ.

## Analysis and decision

For each cell report median and p95 prefill, first-answer latency, decode tok/s and end-to-end time; mean and spread of draft acceptance; semantic pass rate by prompt class; GPU/host memory peaks; and failures. Compare D1–D4 to C0 on the same prompts. Use paired per-case differences rather than comparing suite totals alone.

Do not change production sampling, temperature, confidence, draft count or loop defaults based on the P40 results. A candidate setting is eligible only after it passes the Russian quality gates on the target V100 build and shows a repeatable latency improvement across at least five runs without increased OOM, watchdog or stability failures.

## Completion status

Completed: the exact community runner and pinned setup were identified; their methodology and limitations are documented; the V100 matrix and acceptance criteria are specified.  
Not completed: no local engine/API endpoint, exact 0.1.84 build, model files or four V100 cards were available here. No DFlash2 run or quality score is claimed, and no production DFlash2/sampling default was changed.
