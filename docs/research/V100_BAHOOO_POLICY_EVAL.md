# V100 evaluation: bahooo22 policy and memory-management ideas

## Scope and compatibility boundary

This is an architecture and policy review of the public branch of bahooo22/Strata-3060Ti against the current Strata fork. The reference project documents its CUDA work on an RTX 3060 Ti 8 GB / Windows setup. That does not establish support or numerical parity on Volta (SM 7.0), much less on a four-V100 deployment. The fork-side source snapshot reviewed for this report is main at 42ead96c338ba41565c5e4e6aca5a086f3aa94d7.

No external CUDA kernel, launch geometry, architecture-specific dispatch, or measured speedup is transferred or treated as a V100 result. The review below separates portable host-side policy ideas from GPU implementation details.

The inspected public branch contains exact implementations of BlockPool, GlobalPolicy and ScorerIndexer (in addition to a separate SYCL IndexPool). They are distinct pieces: BlockPool owns generic block residency and eviction, GlobalPolicy tracks per-(layer, expert) heat, and ScorerIndexer uses a trained logistic model to rank candidate blocks. They are assessed below by their actual source contracts, not inferred from their names.

## Executive assessment

| Idea | Relevance to q4_lite / 4×V100 | What the fork already has | Recommendation |
|---|---|---|---|
| KV type policy | Useful as a policy layer; format quality and V100 path must be measured | Capacity elasticity is present; automatic type step-down is limited to the Halo-specific radix path | Keep explicit format selection; do not introduce automatic per-layer type changes in this task |
| BlockPool / GlobalPolicy | Partially applicable as an expert-level policy; not a drop-in allocator | q4_lite has an expert/KV ChunkPool contract, static expert ranking and a separate LRU path, but no generic BlockPool/heat policy | Do not add another allocator; consider a low-overhead heat policy only after measuring a 4×V100 eviction gap |
| Disk-backed expert LRU | Highly relevant as a memory tier, but substantially covered | q4_elastic already has an SSD tier, an expert staging ring and adaptive placement | No prototype; document differences and test the existing tier on the target workload |
| ScorerIndexer | Host-side learned prefetch/eviction ranker; potentially useful if cache misses are policy-limited | q4_tier provides static profile/rank placement and BwMoeLru provides recency-based LRU; no learned request-conditioned scorer was found | Do not add a scorer without V100 traffic labels and a demonstrated win over existing ranking |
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

### What the reference does

The reference has both named components, plus a third, separate scoring component:

- BlockPool is a server-level residency table for canonical block keys. A slot records its key, engine slot index, last-use tick, hit/miss/heat counters and pinned status. With no scorer it evicts the coldest unpinned resident by last_used; with an attached scorer it asks for an ascending predicted-hit eviction order. BlockPoolProvider is the adapter contract through which an engine supplies load/unload operations.
- GlobalPolicy is a separate vector-backed policy over the global (layer, expert) key space. Prefill increments per-key prompt counters; decode accumulates heat and periodically decays it. Its victim ranks a new candidate against resident experts by heat and last-use position, while choose identifies a sufficiently hot miss that may be preloaded asynchronously in a later stage.
- BlockPool and GlobalPolicy should not be collapsed into one component: the former owns residency metadata and supports an optional scorer; the latter is a lightweight heuristic for expert popularity over the global key space.

### What the fork already has

The q4_lite elastic path already contains a meaningful shared resource contract:

- ElasticExperts implements ChunkPool, ExpertStager and ExpertTracker.
- KvElastic has one virtual range per KV pool and obtains physical chunks through the expert ChunkPool interface.
- When context grows, KV can consume free device chunks and then take chunks from the expert tier. The expert tier provides a pinned host home for affected expert data before yielding device chunks.
- When KV shrinks, its chunks are handed back to the expert tier, which can restore experts.
- The VMM ranges keep their virtual addresses stable, which is important for captured graph pointers.

This covers **cross-resource ownership between expert VRAM and KV capacity**, but it is not a general block allocator or a global scheduler across scratch, staging, every GPU in a layer split and every request.

For expert placement, q4_tier already orders (layer, expert) entries from the model's activation profile/rank map (falling back to expert order). This is a static start-time placement signal. Separately, BwMoeLru is an in-graph, recency-based LRU staging path for its Blackwell-targeted configuration; it is not the V100 runtime's general global policy.

The separate StrixRadixPagedArena is a Halo-specific physical KV page pool with a freelist and prefix sharing. It is not a replacement for the q4_lite ChunkPool contract on V100.

### Applicability and decision

A heat-based expert policy could complement the current static placement and recency LRU if the target workload demonstrates that they evict the wrong experts. But an additional BlockPool would duplicate residency ownership. It would also need to preserve the existing chunk hand-off rules, graph-stable VMM addresses, pinning lifetime and layer-dispatch slot ownership.

Decision: no prototype. Keep ChunkPool + ElasticExperts + KvElastic as the resource-ownership baseline, and keep q4_tier / existing LRU behavior unchanged. Revisit a GlobalPolicy-style heat score only after collecting per-(layer, expert) hit/miss/last-use data on the intended 4×V100 workload and comparing candidate eviction choices against the current profile/recency policy.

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

The external branch contains the exact ScorerIndexer class. It is a host-side adapter around a trained LogisticScorer:

- It consumes StatsProvider data (hit/miss counts, heat and last-use information) over a canonical global key layer * n_expert + expert.
- Its five normalized features are layer, expert ID, heat, request type (decode/prefill/verify) and position in the context.
- rank_next orders candidate keys by descending predicted P(hit) for sparse reads; evict_order orders resident keys by ascending P(hit) so low-probability blocks are evicted first.
- It loads a versioned weights file produced by a training flow. With no weights, all scores are 0.5 and stable input order is retained as a fallback.

This ScorerIndexer is separate from the external SYCL IndexPool in sy_indexer.h, which scores sparse attention keys and uses Intel XMX/radix selection. The latter is not the expert-cache ScorerIndexer and its XMX implementation is not a V100 candidate.

### What the fork already has

The fork does not have a learned, request-conditioned expert hit predictor in the reviewed q4_lite path. It does have two simpler signals:

- q4_tier ranks all (layer, expert) pairs from the model's activation profile/rank map when constructing the initial VRAM prefix.
- BwMoeLru maintains dynamic recency stamps and chooses cold LRU victims for its separate Blackwell-oriented in-graph staging path.

The q4_radix_arena.hpp header is not a ScorerIndexer analogue. It implements a Halo-specific paged KV arena, a constant-time freelist for physical pages, reference counts and a radix prefix cache for shared 64-token KV pages. That is page allocation and prefix deduplication, not learned expert prefetch scoring.

### Applicability and decision

The scoring abstraction is portable because the logistic model and indexer are host-side C++ with no CUDA dependency. However, the reference's usefulness depends on reliable traffic labels and a ranking objective that predicts the next request's expert reuse. Its weights are trained on the reference server's own traffic; they are not validated for q4_lite or a 4×V100 workload.

Decision: no prototype. The idea is worth a later controlled experiment only if q4_lite's static profile plus LRU demonstrably leave avoidable misses. Such a study needs per-(layer, expert) hit/miss/heat records, a time-separated training/validation split, and a comparison against the current placement/LRU policy. Do not port the separate SYCL/XMX IndexPool or put a learned scorer inside a captured CUDA graph.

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
- External source snapshot: [bahooo22/Strata-3060Ti at f249f581](https://github.com/bahooo22/Strata-3060Ti/tree/f249f581c2675efae02914ed41314472be10e6fc)
- [KV policy](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/terminal/strata_control/kv_policy.py)
- [BlockPool](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/engine/include/strata/core/block_pool.hpp)
- [GlobalPolicy](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/engine/include/strata/core/live_policy.hpp)
- [ScorerIndexer](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/engine/include/strata/core/scorer_indexer.hpp) and [LogisticScorer](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/engine/include/strata/core/block_scorer.hpp)
- [Disk-backed expert pool](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/engine/src/nemochonk/engine/disk_experts.hpp)
- [Separate SYCL sparse-attention IndexPool](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/engine/src/hy4flash/sycl/sy_indexer.h)
- [q36 profiling and pinned-arena notes](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/docs/profile-q36.md)
- [KV format and memory notes](https://github.com/bahooo22/Strata-3060Ti/blob/f249f581c2675efae02914ed41314472be10e6fc/docs/KVA.md)

### Fork mechanisms reviewed
- engine/src/q4lite/q4_elastic.hpp and q4_elastic.cu
- engine/src/q4lite/q4_kv_elastic.hpp and q4_kv_elastic.cu
- engine/src/q4lite/q4_lru_bw.hpp and q4_lru_bw.cu
- engine/src/q4lite/q4_radix_arena.hpp
- engine/src/q4lite/q4_engine.cu
- engine/src/prefill/moe_fused_iq_q36.cu

