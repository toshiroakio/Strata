# QSA V100 scorer dispatch characterization (sm_70)

Status: **measurement method only; no V100 lab results are claimed here.** The branch changes benchmark tooling and compile-time checks only. It does not change `STRATA_QSA_LIVE_BLOCKS`, production dispatch, or serving behavior.

## Baseline and provenance

The thread-per-head scorer is not a new idea from `jmnargi/Strata-V100`. It is already the production Volta default in this engine through upstream PR #1825:

- `engine/src/kernels/cuda/qsa_select.cu` defines `sm70_default_on()` (the Volta default is enabled for compute capability 7.0 unless `STRATA_SM70_PERF=0` or `STRATA_DEFAULTS=026` disables it).
- The prompt dispatch uses `if (active_blocks > 0 && scores_thread_on())` to select `block_scores_thread_kernel` plus `block_scores_tail_kernel`. The alternative is the existing warp scorer.
- `jmnargi/Strata-V100` is a fork of the same engine lineage: the relevant kernel, constants and PR #1825 comments are shared. It is not treated as an independent source of the algorithm or as an external clean-room idea.

Therefore, the comparison must not use an unset override as a "stock warp" baseline: on a normal Volta build that selects the same thread-per-head path as the proposed arm, making the comparison tautological.

## Experiment

There are exactly two arms, both using the **real production dispatcher** (`qsa_block_scores()`) with a positive `active_blocks` value:

| Arm | Environment | Meaning |
|---|---|---|
| A | `STRATA_SCORES_THREAD=0` | Force the existing warp scorer. |
| B | `STRATA_SCORES_THREAD` unset | Measure the build's actual sm_70 default. Normally this is thread-per-head; `STRATA_SM70_PERF=0` or `STRATA_DEFAULTS=026` intentionally makes the default use warp. |

The old benchmark-only CUDA scorer has been removed. There is no candidate scoring kernel. The `qsa_live_blocks.hpp` header is only a constexpr reference for the existing thread-per-head lane layout; the host test checks its invariants exclusively through `static_assert`, so Release/`-DNDEBUG` builds still enforce them.

The benchmark measures:
- scoring latency;
- top-k latency;
- prompt-attention latency;
- combined scoring + top-k + prompt-attention latency;
- every per-iteration timing sample plus p50, median and p95;
- deterministic fingerprints over every valid score (all blocks through each row's `n_bid`), selected IDs and attention output. Matching score fingerprints across A and B characterize bitwise score identity; the helper compares all four runs.

`STRATA_QSA_LIVE_BLOCKS=1` remains a benchmark-only opt-in gate. It only permits this benchmark executable to run; the serving engine does not read it and no production dispatch code was changed.

## Build and run

Build the target on the lab host with a CUDA toolkit that supports Volta:

    cmake -S engine -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON
    cmake --build build-sm70 --target qsa_live_blocks_sm70_bench qsa_live_blocks_host_test -j
    ctest --test-dir build-sm70 -R qsa_live_blocks_host_test --output-on-failure
    python3 engine/bench/run_qsa_live_blocks_sm70.py \
      --binary build-sm70/qsa_live_blocks_sm70_bench \
      --context 524288 --queries 256 --repetitions 30

The Python driver starts four isolated benchmark processes in the required A/B/B/A order. Separate processes are necessary because ` scores_thread_on()` reads and caches `STRATA_SCORES_THREAD` on first use. Each process regenerates the same deterministic synthetic fixture (seed `0x51A7`) and records per-stage timing samples. The helper requires the visible sm_70 device set to remain stable and compares the score, top-k and attention fingerprints for each card across all four runs. `CUDA_VISIBLE_DEVICES` may be used to select the lab devices; the executable handles visible V100s serially.

For a reproducible measurement, retain the complete console output and record the full branch/HEAD, dirty-tree state, UTC time, host, per-card PCI ID and UUID, V100 model/VRAM, OS/kernel, NVIDIA driver, CUDA toolkit/runtime, compiler, CMake options, `CUDA_VISIBLE_DEVICES`, `STRATA_SM70_PERF`, `STRATA_DEFAULTS`, power/clock policy and competing GPU workloads. Run the same matrix at short, medium and long contexts, including 524,288 cells, and query batches of 64, 256 and the largest prompt chunk intended for the lab.

## Interpretation and gates

This is a characterization, not an optimization promotion gate:

1. Report how much the build-default path differs from the forced warp path on sm_70 for each stage and for the combined path. Use the per-iteration samples and distributions; do not reduce the report to an average.
2. Report whether the build default selected thread-per-head or warp. The benchmark reports the environment inputs and expected selected dispatch. Arm B is deliberately override-unset, so the build configuration—not an explicit opt-in—decides.
3. Require identical score fingerprints across A/B/B/A before describing the score outputs as bitwise identical. A mismatch is a correctness finding to investigate, not an acceptable speed/performance trade-off.
4. Treat IDs and attention fingerprints as corroborating end-to-end checks; do not infer model-level quality or serving impact from this synthetic fixture.

No V100 hardware runs are performed by this change: the lab host is under a production-load restriction. This method is intended to be run as written when the lab owner authorizes it. No q4lite serving default or production dispatcher is changed by this experiment.

## References

- Existing production path and its `#1825` provenance: `engine/src/kernels/cuda/qsa_select.cu`.
- The public `jmnargi/Strata-V100` fork is related lineage, not an independent origin for this kernel.
