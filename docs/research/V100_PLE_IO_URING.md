# PLE io_uring experiment (Linux, opt-in)

Date: 2026-12-22  
Branch: `exp/v100-ple-io-uring`  
Status: source prototype and host-only test are prepared; no V100/NVMe measurements are claimed.

## Contract

`--ple-io direct` remains the default and reference implementation. The new `--ple-io uring` mode is an explicit experimental alternative for the same PLE row-reader contract:

- Linux only; uses the kernel `io_uring` UAPI directly, without liburing or copied third-party code.
- Opens the PLE file with `O_DIRECT`; request offsets, lengths and buffers remain 4096-byte aligned.
- Submits the same page-read jobs and completion tags consumed by `PleReader`; row-cache, deduplication, ticket ordering and output bytes are shared with the Direct path.
- If the kernel lacks io_uring or a container seccomp policy denies `io_uring_setup`, startup fails with an explicit error. It never silently falls back to buffered I/O or Direct.
- Windows and macOS compile a small unsupported-platform stub; they do not activate the backend.

The implementation does not change model arithmetic, token sampling, PLE residency policy, row-cache capacity or the default I/O path.

## Enable / disable

Enable for a single engine process:

```bash
strata generate ... --ple-io uring
```

Or set `"--ple-io", "uring"` in a copied benchmark serve config. The flag is the opt-in boundary; no environment variable is needed.

Disable / restore production behavior by omitting the flag or passing:

```bash
--ple-io direct
```

Do not use `uring` on non-Linux systems. An unsupported kernel/container is a hard startup error, not an automatic fallback.

## Host-only test

The CTest target `ple_io_uring_file_test` creates a 4 KiB aligned synthetic file, submits one direct-I/O read through the ring, waits for its completion and compares the returned bytes. Return code 77 means the OS/container does not permit io_uring; CTest records that as skipped, not passed. The test needs no model or GPU.

The regular PLE reader selftest continues to exercise the Direct baseline. Backend CI compiles the new platform source in CUDA/HIP, SYCL and Metal host builds; the Metal and non-Linux builds compile only the unsupported stub.

## Microbenchmark

Build the bench-only target from a CUDA/HIP engine build:

```bash
cmake --build build --target ple_io_uring_bench
```

Run it against the exact PLE GGUF. Supply the validated tensor data offset (file byte offset, including GGUF data-section start), row count and row size from the GGUF metadata; do not estimate these values from a shard filename.

```bash
./build/ple_io_uring_bench \
  --path /data/ple.gguf \
  --table-offset <validated-file-byte-offset> \
  --n-rows <validated-row-count> \
  --row-bytes 90 \
  --requests 20000 --batch 16 --inflight 256 \
  --mode both --seed 20261222
```

`--mode both` shuffles Direct/uring order from the supplied seed. Repeat at least five times with different recorded seeds, alternating the run order across rounds. Keep the same file, validated offsets, row size, request count, batch size, queue depth, host power policy and NVMe state. Do not run both backends concurrently against the same device.

Each JSONL-style output line reports:

- per-read p50/p95/p99 latency from `ReaderStats::read_us`;
- wall time, process CPU time and CPU-core percentage (CPU seconds / wall seconds × 100);
- completed bytes, MiB/s and rows/s;
- number of read requests and latency samples.

The bench disables the PLE row cache (capacity 0) so repeated row-cache hits cannot mask storage I/O. It uses the same deterministic random row list for both modes in a run. `O_DIRECT` bypasses the OS page cache; do not run `drop_caches` merely for this test. Capture `iostat`/block-device telemetry and per-card telemetry separately if correlating with full inference runs.

The microbenchmark measures the host PLE reader only. It is not a full model-quality or decode benchmark. Before any adoption, compare the same exact PLE file on the dedicated 4×V100 host and run the complete PLE correctness and inference matrix.

## Acceptance checklist

1. Host unit test passes (or is explicitly skipped because io_uring is unavailable).
2. CUDA, HIP, SYCL and Metal compile jobs pass.
3. Direct and io_uring return byte-identical rows across all supported PLE row widths, straddling pages, deduplication, cache hits, delayed completions and shutdown.
4. At least five randomized Direct/uring rounds report p50/p95/p99, CPU load and throughput on the target NVMe.
5. Full inference output remains correct and the PLE p95 / request latency tradeoff is acceptable on 4×V100.
6. Production default remains Direct unless a separately reviewed change is made after those results.

**Hardware status:** не проверено на железе — требует прогонов на 4×V100.
