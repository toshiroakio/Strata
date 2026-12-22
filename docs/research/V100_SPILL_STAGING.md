# V100 layer-split SSD spill: staging verification status

Date: 2026-12-22  
Branch: `test/v100-spill-staging`  
Base: `main@c6a0e724795f8bc37121f2e3914b80ffeeb13fa8`  
Scope: feature 1 only — SPM3 layer-split conversation spill and persistent shutdown.

## Version and source provenance

The staging branch is based on the fork's current `main`, not on the old 0.1.84 source tree. At this base, `engine/CMakeLists.txt` reports engine **0.1.88.1**. Therefore the build job below tests the current q4_lite source under CUDA 12.9 with sm_70 code generation; it does **not** prove binary/source compatibility with engine 0.1.84. The installed 0.1.84 production binary hash and its exact source commit have not been supplied/pinned.

The layer-split SPM3 implementation was already present in `main` when this staging branch was created. The earlier fork commits that introduced it are part of main history (the six original SPM3 implementation commits noted in the feature request); this branch does not replay or cherry-pick them. The present feature work closes a static-audit gap in the QUIT path and adds an explicit four-stage pinned-entry regression case.

## Static source audit and fix

### Gap found

In `engine/src/program/generate.cpp`, the persistent QUIT block previously:
1. parked the active conversation;
2. drained `conversations.evict_oldest()` through the background writer;
3. waited for the writer and reclaimed completed images.

But ordinary `ConversationCache::evict_oldest()` intentionally skips entries with pinned shared-prefix checkpoints (and a currently guarded donor). Also, the normal `spill_ready()` admission path asks `SpillCost::worth()`; a small conversation can be cheaper to re-read than to write and read back. That is a sound choice for routine eviction, but not for a clean persistent shutdown: the process is exiting, so leaving the final copy in RAM guarantees its loss.

### Implemented change

- Added `SpillCost::worth_or_force(tokens, bytes, force)`; the existing cost heuristic is unchanged when `force == false`.
- Added a shutdown-only `spill_force_on_shutdown` flag in `generate.cpp`. It is set immediately before `park_current(0)` in the persistent QUIT block. The ordinary eviction and RAM-admission path therefore keeps its old cost behavior during normal serving.
- After normal evictions finish and the background writer is drained/reclaimed, the QUIT path explicitly takes every entry still resident in the RAM conversation cache and sends it through `spill_write`. This includes pinned shared-prefix entries and their `stage_images`.
- No sampling, PLE residency, cache budget, slot-count, CUDA kernel, or default flag changed. The feature remains gated by the pre-existing explicit `--conversation-spill-persist` option.

### Regression coverage

The C++ host test now adds a four-stage persistent-shutdown case with a pinned checkpoint:
- ordinary LRU eviction is confirmed to retain the pinned entry;
- ordinary `SpillCost::worth()` declines a deliberately short example, while the shutdown force path accepts it;
- the staged image is written with an SPM3 index and one base plus three stage files;
- a restart adopts the entry and restores all three stage images byte-for-byte.

This extends, rather than replaces, the pre-existing tests for stage round trips, partial publish failure cleanup, missing-stage recovery, SPM1/SPM2/SPM3 handling, restart adoption and a synthetic background-writer drain.

**Limit of the QUIT test:** it tests the cache/spill primitives and the intended forced-shutdown policy in host code. It does not launch the full CUDA engine, issue a real stdin QUIT through `serve.server`, or exercise real four-GPU session capture/restore.

## Related upstream work checked

- [Issue #8360](https://github.com/Niko1221/Strata/issues/8360) remains the broad request for SSD persistence of parked conversations. Its December 6 comment narrows the reported bug to the layer-split path: the existing single-stage tier had been skipped when `stages.empty()` was false.
- [PR #9992](https://github.com/Niko1221/Strata/pull/9992) was closed on December 21 **without merging**. Its two changes address first-use CUDA copy-stream prewarming and flushing ordinary RAM-parked conversations at QUIT. The PR body says it skips layer-split sessions and cites #5387 as context. However, the actual [PR #5387](https://github.com/Niko1221/Strata/pull/5387) is a Metal BF16 PLE tensor-read fix, not a layer-split spill issue, so that cross-reference appears unrelated. PR #9992 is relevant to general shutdown/restore semantics but does not duplicate this SPM3 stage-file path. Its RTX 3070 measurements are not evidence for V100 or multi-GPU layer-split behavior.
- The current service shutdown path sends `STOP\nQUIT\n`, closes engine stdin, and waits using the pre-existing `conversation_spill_quit_wait()` helper: 300 seconds when the exact `--conversation-spill-persist` argument is present, otherwise the ordinary engine timeout. On timeout it falls back to terminate/kill; because persistent engine mode ignores SIGINT/SIGTERM/SIGHUP to finish its save, an overlong flush can still be killed after the timeout.

## Branch and commits

Branch: [test/v100-spill-staging](https://github.com/toshiroakio/Strata/tree/test/v100-spill-staging)

- `c89cec7a9506c5c1ea3bc5507f03653066d4b084` — `SpillCost::worth_or_force` helper.
- `8f30726a135f7f7d0f4a8af5bd162e5be1cdb8f2` — force spill on persistent QUIT and drain remaining RAM entries, including pinned entries.
- `1f1dc039828df2fb417c704a066cf6427cd7cb97` — four-stage pinned SPM3 shutdown/restart regression test.
- `4a342ddacadd5849d782eaa094bb37ccec9d087a` — stage branch host CI trigger and source cleanroom job.
- `ed26984b686c68b4530b7641ced0408e46efbe4a` — backend compile workflow adds CUDA 12.9 q4_lite sm_70 configuration.
- `adf00d298e0f2bb8394b387a59555e92a04dddbe` — initial q4_lite HIP experiment; superseded by the CI correction below, which restores the default HIP geometry.

CI correction requested after review:
- `94941e8dc65bd9b6b3dde47cffae187a1e4d598f` — restored the original CUDA 12.9 `60-real;61-real;70-real;86-real` row, retained q4_lite sm_70 as a separate additive row, restored default HIP geometry, and changed both CUDA binary cleanroom commands to `python3`.
- `24b95b99a06eb6d9f32e74f25d02b4a388b48e42` — changed host source cleanroom to `python3`; run #10's log was checked and confirms the prior `python` command succeeded on the Ubuntu runner with `74 files ... 0 problem(s)`.
- `eec8d876b047b1f57488329225094cf0bfee7ec6` — preserved the original CUDA matrix row while passing `flash_next` when the additive q4_lite row's optional geometry field is absent.

Changed files:
- `engine/include/strata/core/conversation_spill.hpp`
- `engine/src/program/generate.cpp`
- `engine/src/core/conversation_spill_test.cpp`
- `.github/workflows/strata-v100-host.yml`
- `.github/workflows/backends.yml`

## Validation

### Passed

GitHub Actions host run [#10](https://github.com/toshiroakio/Strata/actions/runs/51006299669) on the feature branch completed all six independent jobs successfully. Its cleanroom job log confirms the exact command `python tools/check_no_ggml.py --sources` ran and reported `74 files carry provenance wording, 0 problem(s)`:
- standard spill host test: **187 checks, 0 failed**;
- Loop-format spill host test (`STRATA_WITH_LOOP`): **190 checks, 0 failed**;
- CMake CPU-only `conversation_spill_test`: **CTest 1/1 passed**;
- server shutdown policy: **3 Python tests passed**;
- unrelated PLE capacity regression job: **5 tests passed** (kept in the shared lab workflow; not part of this feature's source changes).

### Backend builds

The staging backend workflow preserves the repository's original CUDA 12.9 matrix (`60-real;61-real;70-real;86-real`) and adds a separate CUDA 12.9 / q4_lite / `70-real` build. The default HIP geometry is preserved. The previous [run #6](https://github.com/toshiroakio/Strata/actions/runs/51007381452) shows both CUDA builds completed, but both binary cleanroom steps failed with `python: not found` (exit 127); HIP and SYCL succeeded, while Metal was cancelled by GitHub runner capacity. These are CI-layer outcomes, not compile failures. The follow-up commits below switch the CUDA checks to `python3`, restore the default CUDA/HIP matrix, and make the host cleanroom command `python3`.

### Not run / requires target hardware

- **не проверено на железе — требует прогонов на 4×V100**: no access to the four Tesla V100-SXM2-32GB staging server is available in this environment.
- No real CUDA runtime execution, four-GPU layer-split session save/restore, eviction-under-RAM-pressure, clean QUIT/EOF/TERM, or crash/restart scenario has been run.
- No SSD write/restore time, cold-prefill comparison, memory pressure or long-soak number is claimed.
- No exact engine 0.1.84 source/build hash was supplied; the current branch source version is 0.1.88.1.
- The full `python tools/check` suite has not been run on this branch. CUDA/HIP/SYCL/Metal compile results are separate from hardware correctness. Any failed backend job keeps this branch Draft until fixed or explicitly scoped out. The corrected workflows must complete a fresh run, including a Metal job that actually starts, before backend CI can be called green. The first rerun (#7) exposed a separate regression in the new optional geometry interpolation: the restored main CUDA row had no `matrix.geometry`, so CMake received an empty `STRATA_GEOMETRY=` and stopped during configure. Commit `eec8d876b047b1f57488329225094cf0bfee7ec6` now supplies the documented `flash_next` default when that optional matrix value is absent; rerun #8 is the validation for this correction.

## Required staging sequence before production consideration

1. Pin the exact engine executable SHA-256, source commit, model/PLE/Loop/DFlash2 hashes, CUDA toolkit/driver, OS, V100 UUIDs, SXM2/NVLink topology and all engine args.
2. Build the exact target source with CUDA 12.9 and `STRATA_GEOMETRY=q4_lite`, `STRATA_EXPERIMENTAL_SM60=ON`, `CMAKE_CUDA_ARCHITECTURES=70-real`. Keep this distinct from any 0.1.84 result until that source is pinned.
3. On the four-card staging host, test both 1-stage and 4-stage control cases: normal RAM park/restore, RAM admission refusal, slot eviction, short and long conversations, pinned shared prefix, multiple model/config fingerprints, missing/corrupt base and stage files, failed partial publish, clean QUIT, stdin EOF and service SIGTERM shutdown.
4. Verify logs show the expected SPM3 persistence/adoption and that the server receives QUIT and waits for completion. Force a controlled timeout only on staging to verify the terminate/kill fallback; never do this against production.
5. Collect at least three repeats of write duration and restore duration per conversation size, alongside equivalent cold prefill, RSS/MemAvailable, SSD latency/throughput and full per-GPU telemetry. Report failed and outlier runs; do not infer savings from host tests.
6. Keep `--conversation-spill-persist` opt-in. Do not propose production enablement until the complete matrix is green and a human has reviewed every changed line.

## Risks still open

- The engine shutdown flush is best-effort per conversation: a failed `spill_write` logs the error but the engine continues exit; a failed write cannot be recovered from RAM after `take(0)`. A future change should consider an explicit failed-write count and a policy for preserving/reporting unsaved images, without allowing shutdown to hang indefinitely.
- The service wait is capped at 300 seconds. A very large four-stage snapshot set can exceed it; after timeout the server's fallback may terminate the engine before all files are durable.
- This branch does not implement SPM3 spill in the separate SYCL program path; SYCL's `generate.cpp` still gates its spill path on `stages.empty()` and rejects stage images. The present feature is scoped to the main q4_lite CUDA/HIP engine; the SYCL path needs a separate design if layer-split spill there is required.
- The first-use restore-copy-stream issue described by unmerged PR #9992 was not ported. Its PR explicitly discusses the single-stage path; verify on the real four-stage V100 setup whether stage restores can be refused for the same VRAM/stream reason before adding a separate change.
- This does not claim exact 0.1.84 compatibility or V100 correctness. Keep the work as a staging draft.
