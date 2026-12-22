# V100 evaluation: bahooo22 policy and memory-management ideas

## Scope and compatibility boundary

This is an architecture and policy review of the public branch of bahooo22/Strata-3060Ti against the current Strata fork. The reference project documents its CUDA work on an RTX 3060 Ti 8 GB / Windows setup. That does not establish support or numerical parity on Volta (SM 7.0), much less on a four-V100 deployment.

No external CUDA kernel, launch geometry, architecture-specific dispatch, or measured speedup is transferred or treated as a V100 result. The review below separates portable host-side policy ideas from GPU implementation details.

The external repository uses names such as KV type selection and a per-layer q36 pinned arena. The names BlockPool/GlobalPolicy and ScorerIndexer are not present as exact public symbols in the inspected branch; those two items are evaluated as architectural descriptions, with the interpretation stated explicitly.

## Executive assessment

| Idea | Relevance to q4_lite / 4×V100 | What the fork already has | Recommendation |
|---|---|---|---|
| KV type policy | Useful as a policy layer; format quality and V100 path must be measured | Capacity elasticity is present; automatic type step-down is limited to the Halo-specific radix path | Keep explicit format selection; do not introduce automatic per-layer type changes in this task |
| BlockPool / GlobalPolicy | Conceptually useful, but high overlap | A shared chunk source already coordinates expert residency and KV growth | Do not add a second allocator until a measured resource conflict remains |
| Disk-backed expert LRU | Highly relevant as a memory tier, but substantially covered | q4_elastic already has an SSD tier, an expert staging ring and adaptive placement | No prototype; document differences and test the existing tier on the target workload |
| ScorerIndexer | Potentially useful only if index scoring is a measured bottleneck | Radix prefix cache and KV arena are not a scorer/indexer | Do not port the SYCL/XMX implementation; defer a generic design until a workload justifies it |
| q36 per-layer arena | Conditional fallback for pinned-memory allocation limits | q4_elastic already uses a pinned host arena, segmented pinned complements and a pinned SSD ring | Keep as a fallback idea only if whole-arena pinning demonstrably fails on the target host |

## 1. KV type policy

### What the reference does

The reference exposes a KV-format choice including FP32, Q8_0, Q5_1, Q5_0 and Q4_0. Its local documentation also describes a budget-oriented choice in the Strix Halo radix arena: in the Halo fast path, the requested format may be stepped down from FP16 to INT8 and then Q4_0 when the context/slot estimate exceeds the available memory budget. Exact mode and the switch-off path retain the requested format.

These are two related but distinct policies:
- a user-visible format choice;
- an automatic capacity response that trades KV precision for memory.

### What the fork already has

The fork has elastic KV capacity, not a general, device-independent automatic format policy. KvElastic reserves stable virtual address ranges and maps physical chunks as context grows. With an expert ChunkPool source attached, KV first uses available device chunks and then borrows chunks from the expert tier. Shrinking a context returns excess chunks to that source.

The StrixRadixPagedArena contains a format-budget decision, but it is explicitly tied to STRATA_HALO_Q4 fast mode and its UMA/paged-KV implementation. It must not be interpreted as a general q4_lite V100 policy. In the regular q4_lite path, the QSA KV storage and kernel support are format-specific, while the elastic allocator controls how much physical memory is mapped.

The fork also has a dedicated V100 INT8 KV read investigation. It shows a direct INT8 decode path and a separate gather fallback; it does not establish that automatic selection among the reference's entire set of KV formats is quality-safe.

### Applicability and decision

A policy layer that makes the requested K and V formats explicit is portable in principle. Automatic per-layer or per-head downshifting is a different feature: it changes quantization error and potentially cache layout, and it needs model/task-specific quality evidence. For 4×V100, the current INT8 read work is a better starting point than a copied policy or kernel.

Decision: no code prototype. Keep format selection explicit and defaults unchanged. Any future automatic policy must report its chosen format, use a reproducible memory budget, and pass an agreed perplexity/quality suite for each selected format and representative context lengths. Do not infer a V100 quality result from the Halo policy.

## 2. BlockPool / GlobalPolicy

### Interpretation of the idea

The exact names BlockPool and GlobalPolicy were not found as public symbols in the inspected external branch. I interpret the proposal as a common block allocator plus a global policy that decides which consumer should own scarce physical memory (for example, KV, expert weights, scratch and staging).

### What the fork already has

The q4_lite elastic path already contains a meaningful shared resource contract:

- ElasticExperts is a ChunkPool, ExpertStager and ExpertTracker.
- KvElastic has one virtual range per KV pool and obtains physical chunks through the ChunkPool interface.
- When the context grows, KV can consume free device chunks and then take chunks from the expert tier. The expert tier first moves the affected expert data to its pinned host home before yielding the device chunks.
- When KV shrinks, its chunks are handed back to the expert tier, which can restore hot experts.
- The VMM ranges keep their virtual addresses stable, which is important for captured graph pointers.

This is already global coordination between the two most significant q4_lite memory consumers. It is not a universal scheduler for every scratch buffer, every GPU in a layer split, and every request.

The separate StrixRadixPagedArena is a Halo-specific physical KV page pool with a freelist and prefix sharing. It is not a replacement for the q4_lite ChunkPool contract on V100.

### Applicability and decision

A higher-level policy could eventually arbitrate across multiple GPUs or additional resource classes, but introducing a second global allocator now would duplicate ownership rules and increase the risk of unstable residency, graph pointer invalidation, and cross-stage resource contention.

Decision: no prototype. Treat ChunkPool + ElasticExperts + KvElastic as the existing baseline. Revisit only when measurements identify a concrete case where the current expert/KV exchange cannot satisfy a request or causes avoidable churn.

## 3. Disk-backed expert LRU

### What the reference does

The reference contains a DiskExpertPool abstraction: expert blobs remain in GGUF-backed storage and are read into a bounded host cache on demand. The pool uses an LRU slot table, records hits/misses/bytes read, and keeps enough slots for at least one complete layer so pointers supplied to a layer dispatch remain valid for that dispatch. The implementation is a host-side file/cache mechanism; its existence is not proof of a Volta-compatible GPU kernel.

### What the fork already has

The q4_lite ElasticExperts implementation already has a tiered expert placement model:

1. hot experts in a VMM-backed device prefix;
2. a pinned host arena for experts outside that prefix, subject to the configured RAM budget;
3. a cold SSD tier for experts beyond the pinned-RAM budget;
4. a pinned staging ring that receives the experts selected for the current layer from the model file.

It also tracks routing usage and can update the hot placement over time. The q4_engine has an additional BwMoeLru staging cache, but that path is gated by the Blackwell-specific device policy and must not be counted as a V100 feature.

The external DiskExpertPool and the local SSD tier therefore solve a similar storage problem through different cache boundaries. The local design is integrated with expert slab pointers, the pinned ring, and the layer's ExpertStager call; it is not simply missing a disk tier.

### Applicability and decision

The broad idea is directly relevant to low-VRAM systems, but the main architecture is already present in the fork. Replacing it with a second global host LRU would create two eviction/residency owners and risks invalidating a pointer while an asynchronous GPU consumer still uses its staging slot.

Decision: no prototype. For 4×V100, validate the existing SSD tier and pinned-ring lifecycle with realistic expert routing before changing policy. Any future enhancement should focus on a measured gap (read batching, asynchronous prefetch, or cache sizing), while preserving layer-dispatch pointer lifetime and explicit stream/event ownership.

## 4. ScorerIndexer

### What the reference does

The exact ScorerIndexer name was not found in the inspected public branch. The closest concrete implementation is an IndexPool in the SYCL tree. It separates score computation from candidate selection and contains Intel XMX-specific score paths plus a multi-pass radix top-K selection path. Its optimized scoring variants depend on Intel subgroup/XMX facilities, not CUDA SM 7.0.

### What the fork already has

The q4_radix_arena header is not a ScorerIndexer analogue. It implements a Halo-specific paged KV arena, a constant-time freelist for physical pages, reference counts and a radix prefix cache for shared 64-token KV pages. That is a page-allocation and prefix-deduplication mechanism, not a learned scorer or generic top-K indexer.

The q4_lite attention and routing code already contains its own selection and dispatch logic. No evidence from the inspected adjacent mechanisms shows that the Intel IndexPool implementation can be dropped into the V100 path.

### Applicability and decision

The abstract separation of score production from top-K/index selection is portable. The actual SYCL/XMX code is not. A CUDA rewrite would need a separate algorithm, Volta-compatible launch design, parity tests and a demonstrated bottleneck in the relevant q4_lite request path.

Decision: no prototype. Do not port XMX code or claim that the KV radix page cache covers this workload. Re-open only with a profiler trace showing scoring/selection is a material bottleneck on V100.

## 5. q36 per-layer arena

### What the reference does

The reference history describes a q36 pinned expert arena allocated per layer after a single large pinned allocation failed in its Windows / RTX 3060 Ti environment. Its local report describes allocating pinned storage in smaller layer-sized pieces and exposing a layer-count control. This is a response to a specific host pinning limit, not a faster CUDA kernel.

### What the fork already has

The q4_lite elastic path has a pinned host arena for the non-device expert range, plus incremental pinned complement segments and a separate pinned ring for experts that remain on disk. Pinning can fail softly: the effective RAM budget is reduced and the coldest experts move to the SSD tier rather than turning a failed pin into a process crash.

The file moe_fused_iq_q36.cu is a separate shape-specialized copy of the fused prompt-expert implementation for Qwen3.6 dimensions. It is not the q4_lite host allocator and should not be treated as evidence that q4_lite has or needs a q36 per-layer arena.

### Applicability and decision

Per-layer pinning is a reasonable fallback if a target V100 host/driver repeatedly rejects the total pinned allocation while smaller allocations succeed. It can also reduce the size of an individual pin request. But the current q4_lite path already has a failure-tolerant pinned-RAM/SSD tier and segmented pinned allocations; the external Windows result alone does not justify a new allocator.

Decision: no prototype. First capture the existing pin allocation outcomes on the actual 4×V100 host. If pinning still fails, compare per-layer or bounded-segment pinning against the existing incremental-segment path without changing expert ordering or staging semantics.

## Decisions and non-goals

- No external CUDA kernels or architecture-gated code was copied.
- No new runtime switch, default, or production dispatch was added.
- No benchmark was run; this is a source review only.
- No prototype was justified: the two most attractive ideas (disk-backed expert LRU and a common block pool) substantially overlap with the existing q4_lite expert/host/SSD and KV chunk machinery. KV type policy remains a possible documentation-level policy improvement, but no quality evidence supports changing automatic behavior.
- For the 4×V100 follow-up, first measure the existing q4_elastic SSD/pinned path and the existing INT8 KV path. Only fill a demonstrated gap.

## Sources inspected

### External reference
- bahooo22/Strata-3060Ti: [local notes and feature history](https://github.com/bahooo22/Strata-3060Ti/blob/main/LOCAL.en.md)
- [Disk-backed expert pool](https://github.com/bahooo22/Strata-3060Ti/blob/main/engine/src/nemochonk/engine/disk_experts.hpp)
- [SYCL IndexPool scoring and radix selection](https://github.com/bahooo22/Strata-3060Ti/blob/main/engine/src/hy4flash/sycl/sy_indexer.h)
- [q36 profiling and pinned-arena discussion](https://github.com/bahooo22/Strata-3060Ti/blob/main/docs/profile-q36.md)
- [KV format and memory notes](https://github.com/bahooo22/Strata-3060Ti/blob/main/docs/KVA.md)

### Fork mechanisms reviewed
- engine/src/q4lite/q4_elastic.hpp and q4_elastic.cu
- engine/src/q4lite/q4_kv_elastic.hpp and q4_kv_elastic.cu
- engine/src/q4lite/q4_lru_bw.hpp and q4_lru_bw.cu
- engine/src/q4lite/q4_radix_arena.hpp
- engine/src/q4lite/q4_engine.cu
- engine/src/prefill/moe_fused_iq_q36.cu

