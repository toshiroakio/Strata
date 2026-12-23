# Q4 Lite PLE multi-root and fixed expert placement

Date: 2026-12-23  
Feature branch: feat/v100-ple-multiroot-experts, PR #10.  
Post-merge audit base: main@6e9cbbf2e0949eb7315e7991f06fa7536e19f79f (product 0.2.40, fork engine 0.1.92.1).  
Reference feature base: b18c971857dacc79c87f8d8e3f4d636c8735754e.

## Step 0 — post-merge coverage audit

The upstream merge is present on main. Its first parent is the pre-merge b18c97185…; the second parent is upstream 0.2.40. The product and engine version markers were checked at the merge SHA.

A recursive tree comparison from the first parent to the merge SHA was made for:

- engine/include/strata/ngram/
- engine/src/ngram/
- engine/src/q4lite/
- engine/include/strata/q4lite/
- engine/include/strata/core/

There are no upstream changes to the existing PLE reader, PLE residency policy, Q4 PLE helper, Q4 manifest, or the branch's existing placement/run-manifest prototypes. New or changed files under engine/include/strata/core/ are unrelated helpers (CPU pool, RDNA, UMA, verification, VMM and device scratch); no PLE multi-root or expert storage-placement path was found.

Relevant post-merge contracts, unchanged by the upstream series:

- engine/include/strata/ngram/ple_reader.hpp: one-path reader API, ticket issue/collect and bounded row cache.
- engine/src/ngram/ple_reader.cpp: one DirectFile, one submission/completion queue and 4 KiB page grouping.
- engine/src/platform/direct_file.cpp: platform direct-I/O implementation; Linux uses O_DIRECT.
- engine/include/strata/core/ple_residency.hpp: whole-table RAM admission/headroom policy, not disk-root placement.
- engine/src/kernels/ngram.cpp: PleTable metadata parsing and its single-file reader integration.
- engine/include/strata/core/expert_cache.hpp and engine/include/strata/core/expert_source.hpp: VRAM cache/source abstractions; neither defines a multi-root expert backing store.

Coverage result: direct reads and bounded row caching already existed; upstream 0.2.39/0.2.40 did not add PLE multi-root I/O, a PLE shard manifest, or fixed expert-to-root storage. The existing q4_manifest.hpp is a Q4 model/config manifest, not a PLE storage manifest. The existing q4_ple.cpp creates PLE hashes; it is not the storage reader.

The SSH-form git ls-remote command could not be run from this environment because outbound DNS/network access to GitHub was unavailable; the live GitHub API refs/heads/main endpoint was used for the same ref check. No local checkout or merge/rebase was performed.

Additional integration-point comparison outside the five requested grep roots:

- engine/src/kernels/ngram.cpp changed in upstream 0.2.40 only to add mapped-page prefetch for raw Q8_0/BF16 gathers (prefetch_raw_rows and its two call sites). It does not change PleReader, the Direct ticket path, row-cache ownership, or a root/shard concept. The multi-root PR also changes these raw-gather methods to route Direct reads through the mux. At PR merge, preserve upstream's mapped-path prefetch calls while retaining the new Direct branch; this is a same-file integration point, not an upstream multi-root implementation.
- engine/src/core/expert_source.cpp changed only its Windows WDDM pinned-host-memory budget/default and cudaHostAllocPortable flags. No disk-backed expert source, per-root lookup, placement, eviction, or spill API was added; the fixed expert placement planner remains independent.
- Upstream also changed engine/CMakeLists.txt and engine/metal/CMakeLists.txt for DSV41 build/test sources. The new reader source and its test additions touch the Metal CMake file too, so merge-time CMake reconciliation must preserve both sets of sources/tests.



## Step 1 — manifest and multi-root PLE reader

### Manifest v1

Implemented in engine/include/strata/ngram/ple_multiroot_manifest.hpp:

- model hash, fixed PLE tensor identity, row width and total row count;
- root entries with a caller-supplied canonical identity, its stable 64-bit ID, absolute mount path and capacity budget;
- shard entries with root ID, safe relative file path, contiguous global first_row/row_count, file byte offset/length and an expected SHA-256 field;
- optional (layer, expert) -> root_id records for the fixed expert placement plan;
- canonical field ordering before serialization and a control hash over the serialized payload.

Validation rejects unknown/duplicate root IDs, duplicate expert entries, unsafe relative paths, gaps/overlaps in row coverage, invalid byte extents, unsupported versions and mismatched row geometry. Version 1 intentionally supports one table shard per root; multiple files on one physical root need a later manifest version and a root-scoped multi-file scheduler.

The manifest control hash is FNV-1a-64 for deterministic accidental-corruption detection; it is not a cryptographic signature. Per-shard SHA-256 values are stored and included in that control hash, but this prototype checks their syntax rather than streaming and re-hashing every shard at startup. The packer/operator must verify physical shard contents before making a manifest live. Model SHA matching and filesystem UUID verification are likewise not yet wired to model/root discovery.

### Reader and ticket behaviour

Implemented in engine/include/strata/ngram/ple_multiroot_reader.hpp and engine/src/ngram/ple_multiroot_reader.cpp.

Each manifest root gets its own existing PleReader, and therefore its own DirectFile, O_DIRECT file handle, worker/submission queue and bounded row cache. The existing direct reader remains responsible for aligned reads, page grouping and row-cache hits; the new adapter only partitions a parent request by owning shard and scatters bytes back into caller row order.

Coalescing rule: rows are coalesced only when their aligned 4 KiB page is the same page in the same shard file. Consecutive global row numbers that lie on different roots are always separate reads. No I/O is merged across file boundaries. Per-root cache capacities and in-flight depths are divided from the caller's original totals, so their sums do not exceed the single-reader settings. Parent tickets are bounded by max_inflight; a saturated adapter returns an invalid ticket and collect reports back-pressure rather than retaining unbounded scratch state. Shard byte offsets must be 4096-byte aligned, and each physical shard file must be padded through the end of the last 4 KiB page (logical byte_length remains row_count * row_bytes).

A manifest/root-set change is refused while parent tickets are outstanding. Failed parent collection drains every submitted child ticket before returning an error and does not publish partially copied output. Closing drains child reads before releasing scratch buffers. The reader has a root-specific error-injection seam used by its host test.

### PleTable integration and opt-in contract

The existing PleTable path in engine/src/kernels/ngram.cpp now multiplexes the single-file and multi-root readers. The multi-root option is considered only for PleIo::Direct:

    STRATA_PLE_MULTIROOT=1
    STRATA_PLE_MULTIROOT_MANIFEST=/absolute/path/to/ple-manifest.json

Both variables are required to activate the new path. When STRATA_PLE_MULTIROOT is unset or zero, the original single-GGUF path is used. Mmap and Anon modes ignore the multi-root environment variables. Production GPU dispatch and all default values are unchanged.

The GGUF file is still parsed for tensor name, format and row geometry. In multi-root mode the source tensor bytes are read from the manifest shards, so the original GGUF tensor-extent check is skipped; manifest geometry must match the parsed model geometry. This is intentionally opt-in and should only be used with a matching shard set.

Host tests are registered in engine/cmake/strata_gpu_engine.cmake (CUDA/HIP), engine/metal/CMakeLists.txt (Metal), and engine/sycl/CMakeLists.txt (when STRATA_SYCL_PARITY is enabled). The reader source is linked into CUDA/HIP, Metal, SYCL and the standalone q4lite_core. The test uses synthetic padded files and covers manifest round trip/deterministic serialization, manifest tampering, overlap and unaligned-offset rejection, placement remapping, same-page coalescing, a shard boundary, root-change refusal while a ticket is live, error draining and successful reads after an injected error.

Run the test explicitly on each configured backend build tree:

    cmake --build build --target ple_multiroot_test
    ctest --test-dir build --output-on-failure -R '^ple_multiroot_test

Validation snapshot (2026-12-23): CI run 51278194000 built the SYCL oneAPI 2026.1 strata target successfully at intermediate head 5abfac2a; CUDA 12.9/13.0 and HIP were still in progress, and Metal was queued when last checked. Run 51278193965 completed Cleanroom check_no_ggml --sources successfully (73 files, zero findings) at that same intermediate head. No CI job has yet reported compilation or execution of ple_multiroot_test itself, and the final raw-gather and Step 0 documentation commits are newer than that CI head. tools/check_no_mmq.py was not run because it requires a built binary/library path and no suitable binary artifact was available.

## Step 2 — fixed expert placement, conflict analysis and measurement method

### Fixed placement and migration plan

engine/include/strata/core/fixed_root_placement.hpp provides host-only rendezvous placement with separate page and expert key domains. A root ID is a stable hash of a canonical identity string, rather than a transient device index or enumeration order. plan_expert_migrations returns the exact (layer, expert, from_root, to_root) delta between two root sets.

The minimal-movement rule is:

- adding a root moves only experts for which the new root becomes the rendezvous winner; experts remaining owned by an old root do not move;
- removing a root moves only experts previously owned by the removed root;
- storage migration is a copy/verify/publish/reclaim transaction. The old copy must remain authoritative until the new bytes are verified and the new placement manifest is committed.

Important boundary: this is a placement and migration planner, not a production expert file loader. The current FileExpertSource / Q4sExpertSource load from their existing single backing file/section, and ExpertCache admits and replaces VRAM slots but does not manage disk-root placement. No production expert load, eviction or spill code was changed. Thus the default spill path is unchanged, but production expert movement across roots is not implemented by this batch.

### Residency and row-cache conflict table

| Existing subsystem | Existing responsibility | Multi-root interaction / invariant |
|---|---|---|
| ple_residency.hpp | Whole-table RAM admission and headroom decision | The new reader does not change the aggregate table byte count or call a second residency admission. Each root's row cache is a slice of the existing configured total. |
| PleReader row cache | Bounded LRU cache for rows of one file | Each global row belongs to exactly one validated shard; a row is looked up only in its owning root's cache. Child cache capacities sum to the configured parent capacity. Closing a root releases only its own cache. |
| ExpertCache::admit/replace | VRAM slot selection and explicit replacement | Disk placement is not a VRAM eviction. The planner emits a storage move only; it does not call admit, replace or source release. There is no second eviction path in this prototype. |
| FileExpertSource / Q4sExpertSource | Read blobs from the current single backing file/section; optional RAM/PCIe tiers | Not multi-root aware yet. Do not publish a new expert root map to production until a multi-root source can open, verify, load and recover each expert by that map. |
| Spill / recovery | Existing source-specific fallback and current spill defaults | Unchanged. A future implementation must keep the old root copy until destination copy + checksum + manifest publication all succeed, then reclaim old storage. |

For a root-set change, the future loader must: stop new submissions to affected roots; drain outstanding reads/tickets; calculate migration deltas; copy affected expert blobs; verify destination bytes; atomically publish the new manifest; then reclaim the old copy. On failure it keeps the old manifest and old source bytes. This ordering avoids residency/placement disagreement and double eviction.

### 4×V100 ABBA run method — not run

The executable harness is docs/research/v100-ple-multiroot-run.sh. Supply the exact production command after --; it executes three separate-process ABBA cycles (A=existing default, B=multi-root). It records per-process RSS/high-water RSS, minor/major faults, CPU and context switches, GPU nvidia-smi dmon samples, stdout/stderr and the PLE I/O report (including per-root counts when available). Preserve identical model files, prompt corpus, context, batch, top-k, PLE format, executable, CPU affinity/quota, GPU clocks and warm/cold device state across arms.

For each arm, retain:
- RSS and peak RSS during load, prefill and decode; major/minor faults and context switches;
- per-root reads/bytes/cache statistics, plus read latency p50/p95/p99 from the engine's PLE I/O report;
- prefill tokens/s and phase timing; decode tokens/s and p50/p95/p99 inter-token latency;
- CPU utilization, I/O wait, GPU utilization, VRAM and thermal/power state;
- quality checks on the identical evaluation set: KLD and top-1 agreement between A and B.

Use at least three ABBA cycles, report all individual runs and median/dispersion, and predeclare the accepted noise/regression band before looking at results. Reject any correctness difference, missing/duplicate row, O_DIRECT alignment failure, ticket leak, root-map drift, unexplained RSS/fault growth or p95 regression outside that band. Hardware runs are the owner's responsibility and were not performed here.

## Known limitations and open questions

1. Per-shard SHA-256 is present in the format but not physically re-computed by the runtime. Who owns the trusted packer/verification step, and should runtime verification be optional or mandatory?
2. The model SHA and the root's real filesystem/device identity are not checked against the manifest at PleTable::open; discovery must supply and verify those identities before production.
3. Manifest v1 permits one shard per root. Decide whether future layouts need multiple shard files per root and a root-scoped multi-file reader.
4. Production FileExpertSource / Q4sExpertSource integration for expert load/evict/spill remains open. The current migration planner is not the loader.
5. The host test target is registered in CUDA/HIP, Metal and SYCL CMake branches (the SYCL registration is gated by STRATA_SYCL_PARITY). It is not a standalone CPU-only library yet; splitting that build graph can be considered later.
6. No 4×V100, ABBA, KLD/top-1, RSS/fault/p95 or production-load runs were performed.

## Decisions

- Keep multi-root I/O strictly opt-in; unset flags preserve current single-root behaviour.
- Keep existing PleReader as the per-root direct I/O implementation; do not duplicate O_DIRECT, cache or ticket machinery.
- Do not change production GPU dispatch, ple_residency, ExpertCache, or spill defaults in this batch.
- Keep clean-room implementation independent of kinoyu code; no source was copied.
- Leave hardware verification and the eventual production expert-source migration to the owner/stage window.


Use the corresponding build directory for Metal or SYCL (for SYCL configure with STRATA_SYCL_PARITY=ON). The test returns 77, which CTest reports as skipped, when the filesystem does not support the required direct-I/O mode.

Not yet verified in this environment: the host target has been added but no compiler/test process has yet reported success. CI is the authoritative compile/test check. tools/check_no_ggml.py --sources and tools/check_no_mmq.py must be checked on the current head; their results are reported separately from the source audit.

## Step 2 — fixed expert placement, conflict analysis and measurement method

### Fixed placement and migration plan

engine/include/strata/core/fixed_root_placement.hpp provides host-only rendezvous placement with separate page and expert key domains. A root ID is a stable hash of a canonical identity string, rather than a transient device index or enumeration order. plan_expert_migrations returns the exact (layer, expert, from_root, to_root) delta between two root sets.

The minimal-movement rule is:

- adding a root moves only experts for which the new root becomes the rendezvous winner; experts remaining owned by an old root do not move;
- removing a root moves only experts previously owned by the removed root;
- storage migration is a copy/verify/publish/reclaim transaction. The old copy must remain authoritative until the new bytes are verified and the new placement manifest is committed.

Important boundary: this is a placement and migration planner, not a production expert file loader. The current FileExpertSource / Q4sExpertSource load from their existing single backing file/section, and ExpertCache admits and replaces VRAM slots but does not manage disk-root placement. No production expert load, eviction or spill code was changed. Thus the default spill path is unchanged, but production expert movement across roots is not implemented by this batch.

### Residency and row-cache conflict table

| Existing subsystem | Existing responsibility | Multi-root interaction / invariant |
|---|---|---|
| ple_residency.hpp | Whole-table RAM admission and headroom decision | The new reader does not change the aggregate table byte count or call a second residency admission. Each root's row cache is a slice of the existing configured total. |
| PleReader row cache | Bounded LRU cache for rows of one file | Each global row belongs to exactly one validated shard; a row is looked up only in its owning root's cache. Child cache capacities sum to the configured parent capacity. Closing a root releases only its own cache. |
| ExpertCache::admit/replace | VRAM slot selection and explicit replacement | Disk placement is not a VRAM eviction. The planner emits a storage move only; it does not call admit, replace or source release. There is no second eviction path in this prototype. |
| FileExpertSource / Q4sExpertSource | Read blobs from the current single backing file/section; optional RAM/PCIe tiers | Not multi-root aware yet. Do not publish a new expert root map to production until a multi-root source can open, verify, load and recover each expert by that map. |
| Spill / recovery | Existing source-specific fallback and current spill defaults | Unchanged. A future implementation must keep the old root copy until destination copy + checksum + manifest publication all succeed, then reclaim old storage. |

For a root-set change, the future loader must: stop new submissions to affected roots; drain outstanding reads/tickets; calculate migration deltas; copy affected expert blobs; verify destination bytes; atomically publish the new manifest; then reclaim the old copy. On failure it keeps the old manifest and old source bytes. This ordering avoids residency/placement disagreement and double eviction.

### 4×V100 ABBA run method — not run

The executable harness is docs/research/v100-ple-multiroot-run.sh. Supply the exact production command after --; it executes three separate-process ABBA cycles (A=existing default, B=multi-root). It records per-process RSS/high-water RSS, minor/major faults, CPU and context switches, GPU nvidia-smi dmon samples, stdout/stderr and the PLE I/O report (including per-root counts when available). Preserve identical model files, prompt corpus, context, batch, top-k, PLE format, executable, CPU affinity/quota, GPU clocks and warm/cold device state across arms.

For each arm, retain:
- RSS and peak RSS during load, prefill and decode; major/minor faults and context switches;
- per-root reads/bytes/cache statistics, plus read latency p50/p95/p99 from the engine's PLE I/O report;
- prefill tokens/s and phase timing; decode tokens/s and p50/p95/p99 inter-token latency;
- CPU utilization, I/O wait, GPU utilization, VRAM and thermal/power state;
- quality checks on the identical evaluation set: KLD and top-1 agreement between A and B.

Use at least three ABBA cycles, report all individual runs and median/dispersion, and predeclare the accepted noise/regression band before looking at results. Reject any correctness difference, missing/duplicate row, O_DIRECT alignment failure, ticket leak, root-map drift, unexplained RSS/fault growth or p95 regression outside that band. Hardware runs are the owner's responsibility and were not performed here.

## Known limitations and open questions

1. Per-shard SHA-256 is present in the format but not physically re-computed by the runtime. Who owns the trusted packer/verification step, and should runtime verification be optional or mandatory?
2. The model SHA and the root's real filesystem/device identity are not checked against the manifest at PleTable::open; discovery must supply and verify those identities before production.
3. Manifest v1 permits one shard per root. Decide whether future layouts need multiple shard files per root and a root-scoped multi-file reader.
4. Production FileExpertSource / Q4sExpertSource integration for expert load/evict/spill remains open. The current migration planner is not the loader.
5. The host test target is registered in the CUDA/HIP GPU-engine CMake branch because that is where the existing PLE reader and PleTable are built. A standalone CPU-only library split may be useful later, but was avoided to prevent build-graph churn.
6. No 4×V100, ABBA, KLD/top-1, RSS/fault/p95 or production-load runs were performed.

## Decisions

- Keep multi-root I/O strictly opt-in; unset flags preserve current single-root behaviour.
- Keep existing PleReader as the per-root direct I/O implementation; do not duplicate O_DIRECT, cache or ticket machinery.
- Do not change production GPU dispatch, ple_residency, ExpertCache, or spill defaults in this batch.
- Keep clean-room implementation independent of kinoyu code; no source was copied.
- Leave hardware verification and the eventual production expert-source migration to the owner/stage window.


## Batch 10 — Stage A: independent expert-storage manifest (production deferred)

### Scope boundary

This batch adds only a host-side format, parser, validation and tests. It does **not** connect the format to FileExpertSource, Q4sExpertSource, ExpertCache, VRAM admission/replacement, RAM complement, prefetch, Direct I/O expert reads, eviction or spill. The existing single-file/section source path and production GPU dispatch remain untouched.

The expert-storage format is independent of strata/ngram/ple_multiroot_manifest.hpp. The PLE manifest continues to describe PLE row shards only; it is not extended with expert records.

### Expert manifest v1

Header/API: engine/include/strata/core/expert_multiroot_manifest.hpp.

Environment contract reserved for Stage B:

- STRATA_EXPERT_MULTIROOT=1 enables the option; unset, 0, or any value other than the exact string 1 is off.
- STRATA_EXPERT_MULTIROOT_MANIFEST=/absolute/path/to/expert-manifest.json names the expert manifest.
- The Stage A accessor reads these variables for host-side tests and future wiring only. No production source calls it in this batch.

The JSON document contains:

- manifest_version, model_sha256, n_layers, and experts_per_layer;
- roots: stable root_id, canonical identity, absolute host path, and aggregate capacity_bytes;
- expert_blobs: one entry per (layer, expert) containing root_id, root-relative relative_path, byte_offset, logical byte_length, and SHA-256 of exactly those logical bytes;
- control_hash: FNV-1a-64 over the canonical JSON payload, for deterministic accidental-corruption detection only. It is not a MAC or a signature.

Validation requires exactly one blob for every key in the declared expert geometry; rejects duplicate/unknown roots and duplicate expert keys; checks each root ID against the stable hash of its identity; requires absolute root paths and safe relative blob paths; requires a 4096-byte-aligned offset and a valid 64-hex SHA-256 for each blob; checks integer overflow and aggregate padded bytes against root capacity.

For every (root_id, relative_path) file, blob extents must start at offset zero and be contiguous in physical page layout: the next blob starts at align_up(previous.byte_offset + previous.byte_length, 4096). This rejects both overlap and gaps. byte_length and SHA-256 cover the logical blob only; the aligned padding is not hashed. A root may own more than one file, each of which starts at offset zero. Version 1 limits the root set to 64 and the manifest to one million blobs / 32 MiB.

This describes placement and verified storage metadata only. It does not open expert files, validate their physical bytes at load time, or move any expert.

### Atomic migration protocol — specification only

A future root-set migration is a copy/verify/publish/reclaim transaction:

1. Freeze new expert reads and writes for the affected keys and drain all operations that could retain pointers or staging buffers.
2. Keep the current manifest and old source bytes authoritative. Calculate the exact (layer, expert, from_root, to_root) delta with plan_expert_migrations().
3. Copy each affected logical blob to a temporary file on the destination root. Write the required page padding, durably flush the file (fsync / FlushFileBuffers or the platform equivalent), and compute SHA-256 over the logical bytes.
4. Verify destination length, alignment and SHA-256 against the intended manifest entry. A failed copy or verification leaves the old manifest and old bytes untouched.
5. Write the new manifest to a temporary sibling file, durably flush it, and atomically rename it into place on the same filesystem. Then durably flush the containing directory where the platform supports it. The manifest publication is the commit point.
6. Only after publication succeeds, make the new manifest authoritative in memory and reclaim old extents no longer referenced by it. Reclaim failure is a storage leak to report, not a reason to roll back to a half-deleted old placement.

Crash recovery must select either the previous complete manifest or the new complete manifest; it must never accept a partially written manifest. The old bytes remain until the new manifest is durably published. Cross-filesystem rename is not assumed: the temporary manifest must be created beside the target manifest. This protocol is documentation only in Stage A.

### PLE shard content verification — opt-in

STRATA_PLE_MULTIROOT_VERIFY_HASHES=1 makes PleMultiRootReader::open() stream SHA-256 over each shard's logical [byte_offset, byte_offset + byte_length) extent before opening/publishing the new root set. Padding is excluded. On a mismatch or short read, open fails and the fresh root set is discarded. The option is off by default; the unset/zero path does not hash shard contents.

The shared host-only implementation is engine/include/strata/core/sha256.hpp. It reads in bounded 1 MiB chunks and does not allocate a shard-sized buffer. Hashing still reads the full logical shard extent and therefore remains an explicit operator/debug choice, not a startup default.

### Host tests and validation

- expert_multiroot_manifest_test: SHA-256 known vector, environment opt-in accessor, canonical serialization/parse/load, root and key uniqueness, full key coverage, safe paths, aligned and contiguous extents, capacity limits, and malformed SHA rejection. It is registered in the CPU-only CMake test block and needs no GPU.
- ple_multiroot_test: additionally tampers with a synthetic PLE shard, enables STRATA_PLE_MULTIROOT_VERIFY_HASHES=1, and checks that open() rejects the content mismatch before attempting Direct I/O. The existing Direct I/O reader tests still depend on the host filesystem's Direct I/O support.

Expected host commands (not executed in this environment):

    cmake --build build --target expert_multiroot_manifest_test ple_multiroot_test
    ctest --test-dir build --output-on-failure -R '^(expert_multiroot_manifest_test|ple_multiroot_test)$'

### Stage B — intentionally deferred

Production routing of expert loads, prefetch, Direct I/O, mapped pointers, RAM complement, VRAM cache replacement, eviction and spill is deferred until the live engine-hang investigation has identified and closed its root cause. No changes were made to the in-scope production source files for those paths. When Stage B starts, every new path must remain behind STRATA_EXPERT_MULTIROOT=1, with the existing default source and spill behavior unchanged.
