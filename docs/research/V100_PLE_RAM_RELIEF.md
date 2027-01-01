# V100 PLE: bounded RAM / direct-I/O experiment

Date: 2026-12-20  
Branch: `strata-v100-lab`  
Status: host-side capacity helper committed; GPU/SSD measurements not run.

## Finding: most of the mechanism already exists

The current engine source already contains the direct-I/O path that this experiment needs. This is not a request to add a second PLE reader:

- `PleReader` uses aligned 4 KiB page reads through `platform::DirectFile`; its worker thread can queue and reap multiple reads while the caller works on the previous chunk.
- A bounded, 8-way set-associative row cache is already present. A capacity of zero disables it.
- `generate.cpp` currently defaults to `--ple-io direct`, `--ple-row-cache 1,048,576`, and `--ple-inflight 256`. The PLE table itself is not copied into RAM in direct mode.
- PLE residency policy can instead select a mapped/locked table when host RAM, the expert arena, and headroom fit. An explicit `--ple-io direct` wins over that policy; `STRATA_PLE_AUTO_RAM=0` is an additional explicit off switch. Automatic mapped fallback is separately opt-in through `STRATA_PLE_AUTO_MMAP=1`.

Sources in this branch:
- `engine/include/strata/ngram/ple_reader.hpp` — public contract, `ReaderStats`, row-cache and I/O controls.
- `engine/src/ngram/ple_reader.cpp` — 8-way cache, page deduplication, async read worker and latency counters.
- `engine/include/strata/platform/direct_file.hpp` and `engine/src/platform/direct_file.cpp` — direct/unbuffered file I/O and alignment.
- `engine/include/strata/core/ple_residency.hpp` and `engine/src/program/generate.cpp` — full-table residency admission, headroom and explicit-mode rules.

The table contains 320,001,536 rows: IQ4_NL is 90 bytes per row (about 26.8 GiB); FP8 E4M3 is 160 bytes per row (about 51.2 GB decimal). One million cached rows therefore occupy approximately 94.125 MiB for IQ4_NL or 164.125 MiB for FP8 E4M3, before allocator overhead. The 4-GPU count does not multiply this per-process row-cache allocation in the inspected generate path: it owns one PLE table/reader.

## Small helper prototype

Added `bench/v100/ple_cache_rows.py`. It converts a RAM budget into the existing `--ple-row-cache` row count, using the current cache layout:

`payload bytes + 4-byte row key per slot + one replacement byte per 8-way set`.

Examples for IQ4_NL:

| Budget | `--ple-row-cache` rows | Estimated cache |
|---:|---:|---:|
| 64 MiB | 712,968 | 63.999 MiB |
| 128 MiB | 1,425,944 | 127.999 MiB |
| 256 MiB | 2,851,896 | 255.999 MiB |
| 512 MiB | 5,703,800 | 511.999 MiB |

For FP8, use `--row-bytes 160`; for the same budgets the rounded row counts are 408,888 / 817,776 / 1,635,552 / 3,271,104. The calculator uses exact integer arithmetic per complete 8-way cache set: each set allocates 8 payloads, 8 uint32 keys and one replacement byte. This avoids floating-point rounding that could overrun or under-fill a configured budget. The helper is an experiment-planning utility, not a production policy and does not change any engine defaults.

Run it with:

```bash
python3 bench/v100/ple_cache_rows.py --row-bytes 90 --budget-mib 64 128 256 512
python3 -m unittest discover -s bench/v100 -p 'test_ple_cache_rows.py' -v
```

## V100 measurement plan

Use a staging machine with four V100 (sm_70), the same model/PLE files, the same engine build, and the same prompt/token IDs for every arm. Pin the source/version, CUDA toolkit, driver, GPU topology and model/PLE hashes in every result. The currently inspected fork source reports engine version 0.1.85; do not label a result from this tree as an engine 0.1.84 result. For the originally requested 0.1.84 comparison, repeat against the exact 0.1.84 source snapshot and its matching build.

Use an explicit direct-mode invocation so the full-table RAM residency policy cannot silently change the I/O mode:

```bash
STRATA_PLE_AUTO_RAM=0 STRATA_PLE_AUTO_MMAP=0 \
  ./strata generate ... --ple-io direct --ple-row-cache 1048576 --ple-inflight 256
```

Keep all other arguments and the four-GPU split identical. Run these arms:

| Arm | I/O | Row cache | Purpose |
|---|---|---:|---|
| A | direct | 0 | no-cache lower-memory / SSD-I/O control |
| B | direct | 1,048,576 | current default control |
| C | direct | 712,968 | 64 MiB IQ4_NL cap |
| D | direct | 1,425,944 | 128 MiB IQ4_NL cap |
| E | direct | 2,851,896 | 256 MiB IQ4_NL cap |
| F | direct | 5,703,800 | 512 MiB IQ4_NL cap |
| G | mmap | n/a | diagnostic only; run only when host memory headroom is sufficient |

Do not use `--ple-io ram` as a default candidate: it requests the whole table in host RAM. The mmap arm is a separate OS-page-cache control and must be stopped if host memory pressure becomes unsafe.

For each arm, run at least 3 cold and 3 warm repetitions; randomize arm order. Clear only the staging test's page cache between cold trials, never on a shared/production host. Include one short prompt, one long prompt and one realistic multi-turn replay that reuses PLE rows. Reboot or restart between process-level residency arms.

Collect:
- `ReaderStats`: row requests, row-cache hits, deduplicated rows, physical reads, bytes, `wait_us`, `submit_us`, read-latency p50/p95/p99 and maximum. The reader keeps the last 65,536 read latencies for percentile calculation.
- Engine timings: prefill tokens/s and wall time, first-token latency, decode tokens/s, end-to-end request time.
- Host memory: process RSS, locked/pinned bytes where available, `MemAvailable`, cgroup memory.current/memory.max, swap-in/out and major page faults.
- Storage: device read IOPS/throughput, average and p95/p99 latency, queue depth, temperature and throttling.
- GPU: per-card VRAM, utilization, clocks, power and PCIe topology. Confirm the V100 cards remain in the same topology and no competing workload is active.

The current reader exposes `ReaderStats::snapshot()`, but the inspected API does not guarantee that all counters are printed in the normal serve log. If telemetry is absent, add a temporary benchmark-only log/export hook on the staging branch; do not add hot-loop logging or alter defaults just to make the experiment visible.

## Decision gates

1. Correctness is invariant: exact prompt/token IDs, same model and PLE file hashes, no read errors, no incorrect output, and no new watchdog trips.
2. Report memory saving relative to B, not just row-cache size. Direct mode already avoids the full-table copy; reducing 1M cached rows saves only about 94 MiB for IQ4_NL.
3. Compare p50 and p95 prefill, first-token and decode latency. A possible lab gate is no more than 5% p95 prefill regression against B at the chosen memory cap, but treat that as a proposed acceptance threshold to be agreed before measurements, not an observed result.
4. Keep production defaults and residency policy unchanged until the same result is reproduced on the exact target build and V100 host.

## What is and is not complete

Completed: source-level inspection, explicit direct-mode rules, memory accounting, a small capacity-calculation helper and its unit tests.  
Not completed: actual 4×V100 run, storage telemetry, cold/warm numbers, RSS comparison, and selection of a recommended cache cap. No CUDA, serving or production configuration was changed for this PLE task.
