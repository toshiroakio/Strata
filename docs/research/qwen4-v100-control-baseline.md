# Qwen4-35B-A3B: 4×V100-SXM2 control baseline

Status: **profile and measurement sheet only**. No model was loaded, no V100 benchmark was run, and no throughput, latency, quality, or memory result is asserted by this document.

## Purpose

This is the pinned control profile for subsequent PLE, DFlash2 and conversation-spill comparisons on the lab's **4× Tesla V100-SXM2-32GB** host. The profile is taken from the recorded live production server argv, not from stale saved launch metadata. It describes the control as it is currently served: PLE enabled, expert profile enabled, KV int8, MTP drafting enabled with --spec 4, DFlash2 not active, conversation cache enabled, and 16 GiB conversation spill.

## Provenance and reference boundaries

- Production provenance source: provenance-data-for-chatgpt-f2.md, collected from the active service on 2026-12-22. Its live argv is authoritative; its older args_written / derived launch fields are not used to reconstruct the profile.
- Hardware recorded by provenance: 4× Tesla V100-SXM2-32GB; GPU 0–2 are helper cards and GPU 3 is the main card. Record UUIDs and PCI bus IDs again for each benchmark session.
- Engine recorded by provenance: production/control engine 0.1.88.1. Record the full source HEAD and actual build metadata for every new run.
- External recipe anchor: [QWEN4_35B.md](https://github.com/Niko1221/Strata/blob/1503ce9/docs/QWEN4_35B.md), the 3× V100-PCIE-16GB / CUDA 12.6 / engine 0.1.73 recipe at commit 1503ce9. It is a recipe and provenance reference only. Its model setup, layer split, speed or memory figures are **not** predictions or acceptance thresholds for the 4×V100-SXM2-32GB host.
- In-repository context reports: [2026-10-03 V100 prompt-attention](../bench-results/2026-10-03-v100-prompt-attn/README.md), [2026-10-05 V100-SXM2](../bench-results/2026-10-05-community-v100-sxm2/README.md), [2026-10-07 V100 decode kernels](../bench-results/2026-10-07-v100-decode-kernels/README.md), and [2026-10-08 V100 sm_70 table](../bench-results/2026-10-08-community-v100-sm70-table/README.md). These are historical, different revisions/workloads and are not imported as baseline values.

## Fixed control profile

Use the same model/pack artifacts and exact command for all control repetitions. Replace each angle-bracket placeholder with the host's actual path, but do not change the flags or values. Do not commit machine-specific paths.

    STRATA_PIPED_CONCURRENT=1 \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    <strata-executable> \
      --serve \
      --pack <qwen4-35b-a3b-ud-q4-k-xl-pack> \
      --native <qwen4-trunk40.gguf> \
      --native-dense-gguf <qwen4-trunk40.gguf> \
      --ple-gguf <qwen4-35b-a3b-ud-q4-k-xl-ple-shard> \
      --expert-profile <expert-profile-40x256.bin> \
      --expert-cache auto \
      --prefill 1024 \
      --kv int8 \
      --vision \
      --max-context 524288 \
      --suffix-draft 0 \
      --conversation-spill-dir <conversation-spill-directory> \
      --conversation-spill-mib 16384 \
      --vram-reserve-mib 1600 \
      --native-head-gguf <qwen4-native-headfix.gguf> \
      --stream-token \
      --conversation-cache-mib 4096 \
      --conversation-cache-slots 8 \
      --ram-keep-gib 4 \
      --batch-groups 4 \
      --layer-split auto \
      --batch 8 \
      --conversation-cache-min-tokens 1024 \
      --mtp <qwen4-mtp-runtime> \
      --spec 4 \
      --spec-min-p 0.5

Control invariants from the live service snapshot:

| Area | Pinned value |
|---|---|
| Model identity | qwen4-35b-a3b-ud-q4_k_xl, Qwen4-35B-A3B / qwen4exp_q4_lite |
| GPUs | visible device IDs 0, 1, 2, 3; re-record UUID and PCI bus ID |
| GPU roles | 0–2 helper; 3 main |
| Context | 524,288 cells |
| Request batching | --batch 8 --batch-groups 4 |
| Layer placement | --layer-split auto |
| KV | --kv int8 |
| PLE | enabled via --ple-gguf |
| Experts | --expert-profile and --expert-cache auto |
| Prefill | --prefill 1024 |
| Drafting | MTP runtime with --spec 4 --spec-min-p 0.5; suffix drafting disabled |
| DFlash2 | not active in the production control |
| Conversation cache | 4096 MiB, 8 slots, minimum 1024 tokens |
| Spill | 16,384 MiB |
| Host retention / VRAM reserve | 4 GiB / 1,600 MiB |
| Concurrent pipeline | STRATA_PIPED_CONCURRENT=1 |
| Vision | --vision enabled; record the vision model and mmproj hashes used |

The production argv includes placeholders for paths above, not copied host paths. Capture SHA-256 for the pack, trunk GGUF, PLE shard, expert profile, head-fix GGUF, MTP runtime, vision model and mmproj before each series. Also record nvidia-smi -q, driver, CUDA toolkit/runtime versions, OS/kernel, CPU/RAM, engine version, full git SHA, CMake cache/options and compiler.

## Cold/warm measurement protocol

- **Cold prefill:** start a fresh server process with an empty conversation cache / fresh conversation ID and no reusable prefix. Record the exact prompt token count and server-reported reused vs newly read tokens.
- **Warm prefill:** reuse the same server and conversation state with the same prefix; do not assume the whole prefix is reused. Record the actual reused and newly read token counts and cache hit information.
- **Cold decode:** immediately decode after the cold prefill. Record first-token latency separately from steady-state decode throughput.
- **Warm decode:** decode after the warm-prefill path. Keep output token count, sampling settings and prompt identical to the cold arm.
- Run at least three measured repetitions after one unreported warm-up, alternate comparison arms (A/B/B/A), and report each sample plus median and p95. Use the same fixed prompt corpus and generated-token budget. Record whether the cache was reset, the spill directory was fresh/reused, and whether a previous process could have populated it.

### Result table (blank until the lab runs it)

| Run ID | Arm | Cold/warm | Prompt tokens | Reused / newly read | Prefill ms | Prefill tok/s | TTFT ms | Decode tokens | Decode ms | Decode tok/s | Cache hit / spill I/O | Output / needle check |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|  | control | cold |  |  |  |  |  |  |  |  |  |  |
|  | control | warm |  |  |  |  |  |  |  |  |  |  |
|  | control | cold |  |  |  |  |  |  |  |  |  |  |
|  | control | warm |  |  |  |  |  |  |  |  |  |  |

### Provenance row (one for every result row)

| Run ID | UTC time | Branch / HEAD | Engine version + build ID | Host / OS | GPU UUIDs / PCI IDs / roles | Driver / CUDA | Model + pack hashes | PLE / profile hashes | MTP or DFlash2 hash + flags | Context / batch / layer split | Cache / spill state | Prompt corpus hash | Environment overrides |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |

For decode and prefill summaries, also retain raw server logs and per-GPU memory/utilisation samples; do not replace them with only aggregate throughput.

## A/B use of this control

Keep the control profile fixed and change one variable at a time:
- **PLE:** compare this enabled control with a separately labelled PLE-off arm; keep the model revision and all other artifacts/settings fixed.
- **DFlash2:** the recorded control uses MTP, not DFlash2. Only add a DFlash2 arm after the exact runtime/build is verified to support the lab's sm_70 setup; record it as a drafter substitution, never label the current control as DFlash2.
- **Spill:** compare the pinned 16,384 MiB spill configuration with the intended alternate spill setting; keep conversation-cache size/slots and context unchanged.
- For any variant, record the single deliberate delta, exact argv/env, all artifact hashes and output-quality checks.

This control is the reference point for those experiments, not a claim that the current settings are optimal. No performance numbers are filled in because no lab run has been performed for this baseline.
