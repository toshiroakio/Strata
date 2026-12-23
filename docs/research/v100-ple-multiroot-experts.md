# Q4 Lite PLE multi-root and fixed expert placement: source study and host prototype

Date: 2026-12-23  
Base: `main@b18c971857dacc79c87f8d8e3f4d636c8735754e`.  
Target: 4×V100 32 GB / Qwen4-35B-A3B. The external split-v100 branch is used only as a design reference; no code was copied.

## Coverage check on the new main

- `engine/include/strata/ngram/ple_reader.hpp:1-20, 52-84` documents the current single-table direct reader and bounded 8-way row cache. Its `open(path, table_offset, n_rows, ...)` accepts one path.
- `engine/src/ngram/ple_reader.cpp:390-405` owns one `DirectFile file`; `:430-460` opens one file and validates one table extent. It has no root list, shard map or fixed placement.
- `engine/src/kernels/ngram.cpp:369-405` stores one `PleReader`, one GGUF path and one table offset. `:457-588` validates one `per_layer_token_embd.weight` tensor and passes that single path to the direct reader.
- `engine/src/kernels/ngram.cpp:572-589` already drops the mapping and uses `PleReader` for direct reads. On Linux, `engine/src/platform/direct_file.cpp` uses `O_DIRECT` preads; the existing direct-I/O path is therefore present, but it is single-source.
- `engine/include/strata/core/ple_residency.hpp:13-35, 144-196` contains RAM admission/headroom policy for the whole PLE table. It is not multi-root storage or expert placement.
- `engine/src/prefill/mmq_resident_sort.hpp:40-101` sorts experts by readiness tier / row count for scheduling. It does not pin an expert's backing storage to a stable disk root.
- `engine/src/q4lite/q4_ple.cpp` is the PLE hash generator; it does not own file I/O. Q4 Lite's engine consumes `strata::kernels::PleTable` (see `engine/src/q4lite/q4_engine.cu:262,407`), so the actual I/O integration point is the shared `PleTable/PleReader` path, not the hash helper.

**Coverage result:** direct O_DIRECT reads and a bounded row cache exist; multi-root disk placement and stable expert-to-root placement do not. Existing row-cache A–G work overlaps only with the bounded RAM row cache, not with the missing root assignment.

## Prototype added

`engine/src/q4lite/q4_ple_root_placement.hpp` is a clean-room, header-only host planner:

- stable root identities are supplied by the caller (hash of canonicalized root path);
- pages and (layer, expert) pairs use separate placement domains;
- rendezvous hashing selects one root deterministically;
- adding/removing a root minimizes remapping: keys whose winning root remains in the old set keep their old owner;
- no I/O, allocation, environment parsing, GPU dispatch or default changes are hidden in the helper.

The host test `engine/tests/q4lite/q4_ple_root_placement_test.cpp` covers deterministic page/expert placement, valid root sets and the rendezvous remapping property. It is deliberately an isolated planning prototype, not yet wired to `PleReader` or model loading.

## Why the I/O path is not wired in this prototype

The existing table format is one GGUF tensor with one validated byte extent. A real multi-root implementation needs an explicit immutable shard manifest (root ID, shard path, global first row, row count, row width, content hash), validation that shards form a gap-free/non-overlapping partition, and a reader that routes each requested row to the correct `DirectFile` while preserving page coalescing, in-flight tickets, error draining and cache semantics. Treating multiple roots as interchangeable copies would silently change storage semantics and is not done here.

Fixed expert placement likewise needs to be connected to the expert backing/cache allocator, not only to prefill scheduling. A stable assignment must be computed before cache admission and then respected by load, eviction, spill and recovery; the existing `mmq_resident_sort` order must remain a scheduling concern. No expert-cache allocator changes are made in this planning-only prototype.

## Proposed opt-in manifest and runtime contract

A future integration should use an explicit manifest adjacent to the model, not infer shards from directory contents:

- versioned manifest, model UUID/hash, table tensor name/type/row bytes/total rows;
- one or more roots with stable IDs, canonical paths, capacity budgets and expected filesystem/device identity;
- per-shard `first_row`, `row_count`, file path, byte offset, byte length and content hash;
- fixed expert entries `(layer, expert) -> root_id`, or a versioned deterministic rendezvous rule pinned to the manifest's root IDs;
- reject missing roots, duplicate IDs, overlaps, gaps, hash mismatch, stale model UUID and insufficient aggregate capacity before opening the serving session;
- keep the existing O_DIRECT source reader and bounded row cache; multi-root dispatch happens below the ticket API, with per-root queues and page coalescing that never merge I/O across file boundaries;
- opt-in only, e.g. explicit manifest path. Unset means current single-file behavior. No automatic migration or fallback that silently changes placement.

## 4×V100 measurement method (not run)

Use the same Qwen4-35B-A3B model files, prompt corpus, binary, context, batch, top-k, PLE format, GPU clocks and CPU quota for baseline and candidate. Keep the current single-root direct reader as A; candidate uses the explicit multi-root manifest as B. Run A/B/B/A in separate processes, at least three cycles, with root devices warmed/cold states recorded separately.

Collect:

- process RSS and peak RSS (MiB), PLE row-cache capacity/hits, and any pinned/locked bytes;
- major and minor page faults from `/proc/<pid>/stat` / `getrusage`, sampled during load, prefill and decode separately;
- per-root bytes/read count/queue depth, device utilization and read latency p50/p95/p99;
- prefill tokens/s and phase timing; decode tokens/s and p50/p95/p99 inter-token latency;
- CPU utilization, context switches, I/O wait, worker count, GPU utilization, VRAM and thermal/power state;
- fixed-placement stability across process restarts and after adding/removing a root: compare the generated (layer, expert)->root map to the manifest and count remapped entries.

Acceptance requires identical gathered PLE row bytes and model outputs, no missing/duplicate row coverage, no O_DIRECT alignment violations, no unbounded metadata/RAM growth, and no regression beyond the predeclared noise band. Report each root's contribution separately; do not infer scaling from aggregate throughput.

No V100 hardware runs, RSS/fault/p95 measurements, production-load runs or quality checks were performed in this batch.

## Decisions and open questions

1. Keep the new planner opt-in and disconnected from production until the manifest, shard reader and expert-cache integration exist.
2. Do not copy the kinoyu branch's PLE disk-cache or residency code. Its 2×V100 / Qwen3.8-Flash-Next / MTP-only target differs from this 4×V100 / Qwen4 target.
3. Existing row-cache A–G remains orthogonal; do not rebase or modify that branch.
4. Open question for the owner: should roots hold disjoint table shards (requires a sharded GGUF/manifest contract) or a bounded second-level page cache of the existing single GGUF (different semantics and write amplification)? The prototype intentionally does not choose silently.
