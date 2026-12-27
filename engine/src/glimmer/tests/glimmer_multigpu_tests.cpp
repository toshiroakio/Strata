// engine/src/glimmer/tests/glimmer_multigpu_tests.cpp
// Pure host unit tests for the contiguous multi-GPU layer placement solver in
// glimmer_multigpu.hpp (step 1 of the 4-GPU work). No CUDA, no model, no engine:
// only the header's dynamic program. Correctness is checked three ways:
//   1. structural invariants of the returned partition (contiguous cover),
//   2. an independent brute-force minimax oracle on small cases,
//   3. hand-computed expectations for targeted scenarios (fixed-byte overhead,
//      one huge layer, a starved card, refusals, validation, overflow).

#include "glimmer_planner.hpp"
#include "glimmer_kv_snapshot.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace strata::glimmer;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_fails;
    }
}

#define CHECK(c, m) check((c), (m), __LINE__)

using UArr = std::array<uint64_t, kGlimmerMaxMultiGpu>;

// Build a per-device array from up to 4 values; unused slots stay 0.
UArr mk_u(uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
    return UArr{{a, b, c, d}};
}

bool has_substring(const std::string& hay, const char* needle) {
    return hay.find(needle) != std::string::npos;
}

std::vector<uint64_t> prefix_sums(const std::vector<uint64_t>& v) {
    std::vector<uint64_t> p(v.size() + 1, 0ull);
    for (size_t i = 0; i < v.size(); ++i) p[i + 1] = p[i] + v[i];
    return p;
}

// Deterministic xorshift64 so the sweep is reproducible (no RNG dependency).
struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint64_t operator()(uint64_t lo, uint64_t hi) {
        return lo + next() % (hi - lo + 1);
    }
};

// Recursive worker for brute_force_minimax. A free function (not a self-capturing
// lambda) keeps the enumeration obviously correct. Enumerates every contiguous
// partition of the layers into n_gpus non-empty ranges, tracking the smallest
// achievable maximum per-device utilization.
void brute_force_rec(int dev, int pos, int n_layers, int n_gpus,
                     const std::vector<uint64_t>& pre, const UArr& usable,
                     const UArr& fixed, double cur_max, double& best_util,
                     bool& found) {
    if (dev == n_gpus) {
        if (pos == n_layers && (!found || cur_max < best_util)) {
            best_util = cur_max;
            found = true;
        }
        return;
    }
    // Leave at least one layer for each remaining device.
    const int max_end = n_layers - (n_gpus - 1 - dev);
    for (int end = pos + 1; end <= max_end; ++end) {
        const uint64_t sum = pre[static_cast<size_t>(end)] - pre[static_cast<size_t>(pos)];
        const uint64_t total = fixed[static_cast<size_t>(dev)] + sum;
        if (total > usable[static_cast<size_t>(dev)]) continue;  // device cannot hold this range
        const double util =
            static_cast<double>(total) / static_cast<double>(usable[static_cast<size_t>(dev)]);
        const double next_max = cur_max > util ? cur_max : util;
        brute_force_rec(dev + 1, end, n_layers, n_gpus, pre, usable, fixed,
                        next_max, best_util, found);
    }
}

// Independent oracle: enumerate every contiguous partition of `layers` into
// `n_gpus` non-empty ranges and return the minimum achievable maximum
// per-device utilization ((fixed + layer_sum) / usable). Returns false when no
// partition fits, mirroring the solver's refusal. Callers pass inputs whose
// per-device pre-check already holds (usable > 0, fixed < usable), so this
// exercises the same feasibility decision as the solver's DP.
bool brute_force_minimax(int n_layers, const std::vector<uint64_t>& layers,
                         const UArr& usable, const UArr& fixed, int n_gpus,
                         double& best_util) {
    const std::vector<uint64_t> pre = prefix_sums(layers);
    best_util = -1.0;
    bool found = false;
    brute_force_rec(0, 0, n_layers, n_gpus, pre, usable, fixed, 0.0, best_util, found);
    return found;
}

// Verify a successful result is a valid contiguous cover that fits every device,
// and that the reported layer_bytes / utilization / max_utilization are exactly
// what the boundaries imply. This is the "boundaries restored correctly" check.
void check_partition_consistency(int n_layers, const std::vector<uint64_t>& layers,
                                 const UArr& usable, const UArr& fixed,
                                 const GlimmerMultiGpuPartition& out, double tol) {
    const std::vector<uint64_t> pre = prefix_sums(layers);
    const int G = out.n_gpus;
    CHECK(G >= 1 && G <= kGlimmerMaxMultiGpu, "n_gpus within 1..4");
    CHECK(out.boundaries[0] == 0, "boundaries[0] == 0");
    CHECK(out.boundaries[static_cast<size_t>(G)] == n_layers, "boundaries[n_gpus] == n_layers");
    uint64_t covered = 0;
    double max_util = 0.0;
    for (int d = 0; d < G; ++d) {
        const int lo = out.boundaries[static_cast<size_t>(d)];
        const int hi = out.boundaries[static_cast<size_t>(d) + 1];
        CHECK(hi > lo, "each device range is non-empty");
        CHECK(lo >= 0 && hi <= n_layers, "range within [0, n_layers]");
        const uint64_t bytes = pre[static_cast<size_t>(hi)] - pre[static_cast<size_t>(lo)];
        CHECK(out.layer_bytes[static_cast<size_t>(d)] == bytes, "layer_bytes[d] matches boundaries");
        covered += bytes;
        const uint64_t total = fixed[static_cast<size_t>(d)] + bytes;
        CHECK(total <= usable[static_cast<size_t>(d)], "device fits within usable VRAM");
        const double util =
            static_cast<double>(total) / static_cast<double>(usable[static_cast<size_t>(d)]);
        CHECK(std::fabs(out.utilization[static_cast<size_t>(d)] - util) <= tol, "utilization[d] correct");
        if (util > max_util) max_util = util;
    }
    CHECK(covered == pre[static_cast<size_t>(n_layers)], "layers covered exactly once");
    CHECK(std::fabs(out.max_utilization - max_util) <= tol, "max_utilization == max device util");
}

void test_validation_n_layers() {
    const UArr usable = mk_u(1000, 1000, 1000, 1000);
    const UArr fixed = mk_u(0, 0, 0, 0);
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> empty;
    const std::vector<uint64_t> two = {100, 200};
    const std::vector<uint64_t> three = {100, 200, 300};

    CHECK(!plan_glimmer_multi_gpu_partition(0, empty, usable, fixed, 1, out, err),
          "n_layers=0 must be refused");
    CHECK(has_substring(err, "invalid layer byte vector"), "n_layers=0 error message");
    CHECK(!plan_glimmer_multi_gpu_partition(-3, empty, usable, fixed, 1, out, err),
          "negative n_layers must be refused");
    CHECK(!plan_glimmer_multi_gpu_partition(3, two, usable, fixed, 1, out, err),
          "size mismatch (3 layers, 2 values) must be refused");
    CHECK(has_substring(err, "invalid layer byte vector"), "size mismatch error message");
    CHECK(!plan_glimmer_multi_gpu_partition(2, three, usable, fixed, 1, out, err),
          "size mismatch (2 layers, 3 values) must be refused");

}

void test_validation_n_gpus() {
    const UArr usable = mk_u(10000, 10000, 10000, 10000);
    const UArr fixed = mk_u(0, 0, 0, 0);
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> four = {100, 100, 100, 100};
    const std::vector<uint64_t> two = {100, 100};

    CHECK(!plan_glimmer_multi_gpu_partition(4, four, usable, fixed, 0, out, err),
          "n_gpus=0 must be refused");
    CHECK(has_substring(err, "requested GPU count"), "n_gpus=0 error message");
    CHECK(!plan_glimmer_multi_gpu_partition(4, four, usable, fixed, -1, out, err),
          "negative n_gpus must be refused");
    CHECK(!plan_glimmer_multi_gpu_partition(4, four, usable, fixed, 5, out, err),
          "n_gpus=5 (>4) must be refused");
    CHECK(!plan_glimmer_multi_gpu_partition(2, two, usable, fixed, 3, out, err),
          "n_gpus > n_layers must be refused");
    CHECK(has_substring(err, "requested GPU count"), "n_gpus>n_layers error message");

}

void test_refusal_no_vram() {
    const UArr fixed = mk_u(0, 0, 0, 0);
    GlimmerMultiGpuPartition out;
    std::string err;

    // Each layer is bigger than any card's usable VRAM -> no partition fits.
    {
        const std::vector<uint64_t> layers = {1000, 1000};
        const UArr usable = mk_u(500, 500, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(2, layers, usable, fixed, 2, out, err),
              "insufficient VRAM across two cards must be refused");
        CHECK(has_substring(err, "no contiguous layer partition fits"), "insufficient VRAM error");
    }
    // Single card, total layers exceed usable.
    {
        const std::vector<uint64_t> layers = {1000, 1000};
        const UArr usable = mk_u(1500, 0, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(2, layers, usable, fixed, 1, out, err),
              "total layers > single-card usable must be refused");
        CHECK(has_substring(err, "no contiguous layer partition fits"), "single-card overflow error");
    }

}

void test_refusal_fixed_ge_usable() {
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> layers = {100, 100};

    // fixed == usable
    {
        const UArr usable = mk_u(1000, 0, 0, 0);
        const UArr fixed = mk_u(1000, 0, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(2, layers, usable, fixed, 1, out, err),
              "fixed == usable must be refused");
        CHECK(has_substring(err, "no usable VRAM"), "fixed==usable error");
    }
    // fixed > usable
    {
        const UArr usable = mk_u(1000, 0, 0, 0);
        const UArr fixed = mk_u(1500, 0, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(2, layers, usable, fixed, 1, out, err),
              "fixed > usable must be refused");
        CHECK(has_substring(err, "no usable VRAM"), "fixed>usable error");
    }
    // usable == 0
    {
        const UArr usable = mk_u(0, 0, 0, 0);
        const UArr fixed = mk_u(0, 0, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(2, layers, usable, fixed, 1, out, err),
              "usable == 0 must be refused");
        CHECK(has_substring(err, "no usable VRAM"), "usable==0 error");
    }

}

void test_overflow_guard() {
    GlimmerMultiGpuPartition out;
    std::string err;
    const uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const std::vector<uint64_t> layers = {kMax, 1};  // prefix sum overflows uint64
    const UArr usable = mk_u(kMax, kMax, kMax, kMax);
    const UArr fixed = mk_u(0, 0, 0, 0);
    CHECK(!plan_glimmer_multi_gpu_partition(2, layers, usable, fixed, 1, out, err),
          "layer byte total overflow must be refused");
    CHECK(has_substring(err, "layer byte total overflow"), "overflow error message");

}

void test_single_gpu() {
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> layers = {100, 200, 300};

    // All layers on one card, no fixed cost: util = 600/1000 = 0.6.
    {
        const UArr usable = mk_u(1000, 0, 0, 0);
        const UArr fixed = mk_u(0, 0, 0, 0);
        CHECK(plan_glimmer_multi_gpu_partition(3, layers, usable, fixed, 1, out, err),
              "single GPU with enough VRAM must succeed");
        CHECK(out.n_gpus == 1, "single GPU n_gpus==1");
        CHECK(out.boundaries[0] == 0 && out.boundaries[1] == 3, "boundaries [0,3]");
        CHECK(out.layer_bytes[0] == 600, "single device holds all 600 bytes");
        CHECK(std::fabs(out.utilization[0] - 0.6) <= 1e-9, "utilization 600/1000=0.6");
        CHECK(std::fabs(out.max_utilization - 0.6) <= 1e-9, "max_utilization 0.6");
        check_partition_consistency(3, layers, usable, fixed, out, 1e-9);
    }
    // With fixed overhead: util = (100+600)/1000 = 0.7, assignment unchanged.
    {
        const UArr usable = mk_u(1000, 0, 0, 0);
        const UArr fixed = mk_u(100, 0, 0, 0);
        CHECK(plan_glimmer_multi_gpu_partition(3, layers, usable, fixed, 1, out, err),
              "single GPU with fixed overhead must succeed");
        CHECK(out.layer_bytes[0] == 600, "fixed does not change layer assignment");
        CHECK(std::fabs(out.utilization[0] - 0.7) <= 1e-9, "utilization (100+600)/1000=0.7");
        check_partition_consistency(3, layers, usable, fixed, out, 1e-9);
    }
    // Single card, insufficient VRAM -> refuse.
    {
        const UArr usable = mk_u(500, 0, 0, 0);
        const UArr fixed = mk_u(0, 0, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(3, layers, usable, fixed, 1, out, err),
              "single GPU insufficient VRAM must be refused");
    }

}

void test_uniform_layers_balanced() {
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> layers(8, 100);  // 8 uniform layers of 100 bytes
    const UArr usable = mk_u(1000, 1000, 1000, 1000);
    const UArr fixed = mk_u(0, 0, 0, 0);
    CHECK(plan_glimmer_multi_gpu_partition(8, layers, usable, fixed, 4, out, err),
          "uniform 8 layers over 4 GPUs must succeed");
    // Only a 2-2-2-2 split keeps every card at or below 200 bytes (util 0.2).
    CHECK(std::fabs(out.max_utilization - 0.2) <= 1e-9, "balanced max util 0.2");
    for (int d = 0; d < 4; ++d) {
        CHECK(out.layer_bytes[static_cast<size_t>(d)] == 200, "each device gets 2 layers (200 bytes)");
        CHECK(out.boundaries[static_cast<size_t>(d)] == 2 * d, "boundaries evenly spaced 0,2,4,6");
    }
    CHECK(out.boundaries[4] == 8, "final boundary == n_layers");
    check_partition_consistency(8, layers, usable, fixed, out, 1e-9);

    double bf = 0.0;
    CHECK(brute_force_minimax(8, layers, usable, fixed, 4, bf), "brute force feasible (uniform)");
    CHECK(std::fabs(bf - out.max_utilization) <= 1e-9, "brute force matches solver (uniform)");

}

void test_one_huge_layer() {
    GlimmerMultiGpuPartition out;
    std::string err;
    // One huge layer that only one card can hold; the rest are tiny. A layer is
    // indivisible, so device 0 must take the 5000-byte layer alone.
    const std::vector<uint64_t> layers = {5000, 100, 100};
    const UArr usable = mk_u(6000, 6000, 0, 0);
    const UArr fixed = mk_u(0, 0, 0, 0);
    CHECK(plan_glimmer_multi_gpu_partition(3, layers, usable, fixed, 2, out, err),
          "huge-layer case must succeed");
    const double expected = 5000.0 / 6000.0;  // dev0=5000/6000, dev1=200/6000
    CHECK(std::fabs(out.max_utilization - expected) <= 1e-9, "max util == huge/card");
    CHECK(out.boundaries[0] == 0 && out.boundaries[1] == 1 && out.boundaries[2] == 3,
          "huge layer isolated on device 0 ([0,1,3])");
    CHECK(out.layer_bytes[0] == 5000 && out.layer_bytes[1] == 200, "layer byte split 5000/200");
    check_partition_consistency(3, layers, usable, fixed, out, 1e-9);

    double bf = 0.0;
    CHECK(brute_force_minimax(3, layers, usable, fixed, 2, bf), "brute force feasible (huge)");
    CHECK(std::fabs(bf - expected) <= 1e-9, "brute force matches huge-layer optimum");

    // If the huge layer exceeds every card, refuse.
    {
        const UArr small = mk_u(4000, 4000, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(3, layers, small, fixed, 2, out, err),
              "huge layer bigger than every card must be refused");
        CHECK(has_substring(err, "no contiguous layer partition fits"), "huge-layer refusal error");
    }

}

void test_small_card_tight_and_refusal() {
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> layers = {100, 100, 100, 100};

    // Tight but feasible: one card has little VRAM yet still holds its single
    // layer (n_gpus == n_layers forces exactly one layer per card).
    {
        const UArr usable = mk_u(1000, 150, 1000, 1000);
        const UArr fixed = mk_u(0, 0, 0, 0);
        CHECK(plan_glimmer_multi_gpu_partition(4, layers, usable, fixed, 4, out, err),
              "tight small card (n_gpus==n_layers) must succeed");
        CHECK(std::fabs(out.utilization[1] - 100.0 / 150.0) <= 1e-9, "small card utilization 100/150");
        double bf = 0.0;
        CHECK(brute_force_minimax(4, layers, usable, fixed, 4, bf), "brute force feasible (tight)");
        CHECK(std::fabs(bf - out.max_utilization) <= 1e-9, "brute force matches tight case");
        check_partition_consistency(4, layers, usable, fixed, out, 1e-9);
    }
    // Refusal: the small card cannot even hold one layer.
    {
        const UArr usable = mk_u(1000, 50, 1000, 1000);
        const UArr fixed = mk_u(0, 0, 0, 0);
        CHECK(!plan_glimmer_multi_gpu_partition(4, layers, usable, fixed, 4, out, err),
              "small card below one layer must be refused");
        CHECK(has_substring(err, "no contiguous layer partition fits"), "small-card refusal error");
    }

}

void test_n_gpus_equals_n_layers() {
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> layers = {300, 100, 200};
    const UArr usable = mk_u(1000, 1000, 1000, 0);  // slot 3 unused (n_gpus==3)
    const UArr fixed = mk_u(0, 0, 0, 0);
    CHECK(plan_glimmer_multi_gpu_partition(3, layers, usable, fixed, 3, out, err),
          "n_gpus==n_layers must succeed");
    // The only possible partition gives each card exactly one layer.
    CHECK(out.boundaries[0] == 0 && out.boundaries[1] == 1 &&
          out.boundaries[2] == 2 && out.boundaries[3] == 3, "one layer per device");
    CHECK(out.layer_bytes[0] == 300 && out.layer_bytes[1] == 100 && out.layer_bytes[2] == 200,
          "each device holds its own layer");
    CHECK(std::fabs(out.max_utilization - 0.3) <= 1e-9, "max util == largest layer / usable");
    check_partition_consistency(3, layers, usable, fixed, out, 1e-9);

}

void test_fixed_bytes_tail_overhead() {
    GlimmerMultiGpuPartition out;
    std::string err;
    const std::vector<uint64_t> layers = {100, 100, 100, 100};
    const UArr usable = mk_u(1000, 1000, 0, 0);

    // Without fixed cost the balanced 2-2 split wins (max util 0.2).
    {
        const UArr fixed = mk_u(0, 0, 0, 0);
        CHECK(plan_glimmer_multi_gpu_partition(4, layers, usable, fixed, 2, out, err),
              "no-fixed-cost case must succeed");
        CHECK(std::fabs(out.max_utilization - 0.2) <= 1e-9, "no-fixed max util 0.2");
        CHECK(out.boundaries[1] == 2, "no-fixed balanced split [0,2,4]");
    }
    // With 500 bytes of tail overhead on device 1, the solver shifts layers to
    // device 0: optimal becomes [0,3,4] with dev1=(500+100)/1000=0.6.
    {
        const UArr fixed = mk_u(0, 500, 0, 0);
        CHECK(plan_glimmer_multi_gpu_partition(4, layers, usable, fixed, 2, out, err),
              "tail-overhead case must succeed");
        CHECK(std::fabs(out.max_utilization - 0.6) <= 1e-9, "tail-overhead max util 0.6");
        CHECK(out.boundaries[1] == 3, "tail overhead shifts split to [0,3,4]");
        CHECK(std::fabs(out.utilization[1] - 0.6) <= 1e-9, "device1 util reflects fixed overhead");
        double bf = 0.0;
        CHECK(brute_force_minimax(4, layers, usable, fixed, 2, bf), "brute force feasible (tail)");
        CHECK(std::fabs(bf - 0.6) <= 1e-9, "brute force confirms tail-overhead optimum 0.6");
        check_partition_consistency(4, layers, usable, fixed, out, 1e-9);
    }

}

// Systematic sweep: many small deterministic cases, comparing the solver's
// feasibility and minimax value against the brute-force oracle, plus full
// partition-consistency checks on every successful solve.

void test_distributed_paged_kv_layout() {
    GlimmerPagedKvLayout layout;
    std::string err;
    const std::vector<int> owners = {0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 3};
    const std::vector<uint8_t> global = {1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1};
    CHECK(build_glimmer_paged_kv_layout(owners, global, 4, layout, err),
          "4-GPU contiguous ownership produces a distributed paged-KV layout");
    CHECK(layout.n_gpus == 4 && layout.n_layers == 12 && layout.n_global_layers == 7,
          "layout retains GPU/layer/global-layer counts");
    CHECK(layout.global_layer_idx == std::vector<int>({0, -1, 1, 2, -1, 3, -1, 4, -1, 5, -1, 6}),
          "global layer indices skip SWA layers without gaps");
    CHECK(layout.global_owner == std::vector<int>({0, 0, 1, 2, 3, 3, 3}),
          "global physical page rows are assigned to their layer owner");
    const std::array<int, 4> expected_counts{{2, 1, 1, 3}};
    CHECK(layout.local_global_count == expected_counts,
          "per-device global layer counts match owner mapping");
    CHECK(layout.max_local_global_count == 3,
          "max per-device global layer count is computed");

    const std::vector<int> unordered = {0, 1, 0, 2};
    const std::vector<uint8_t> all_global = {1, 1, 1, 1};
    CHECK(!build_glimmer_paged_kv_layout(unordered, all_global, 3, layout, err),
          "non-contiguous/reordered layer ownership must be refused");
    CHECK(has_substring(err, "monotonically ordered"),
          "reordered owner refusal reports the violated invariant");
    CHECK(layout.n_gpus == 0 && layout.global_owner.empty(),
          "refused layout does not leak a partial owner map");

    const std::vector<int> missing_gpu = {0, 0, 2, 2};
    CHECK(!build_glimmer_paged_kv_layout(missing_gpu, all_global, 3, layout, err),
          "a requested GPU with no owned layers must be refused");
    CHECK(has_substring(err, "every active GPU"),
          "empty GPU refusal reports the violated invariant");

    const std::vector<int> bad_owner = {0, 4};
    const std::vector<uint8_t> two_global = {1, 1};
    CHECK(!build_glimmer_paged_kv_layout(bad_owner, two_global, 4, layout, err),
          "out-of-range layer owner must be refused");
}

void test_shared_kv_page_core_snapshot_roundtrip() {
    SharedKvPageCore core;
    core.init(12, 3, 8);
    auto a = core.prepare_write(0, 0, 128);
    auto b = core.prepare_write(2, 0, 64);
    CHECK(a.ok && b.ok, "snapshot fixture allocates two slot ranges");
    int64_t shared_pages = 0;
    std::string err;
    CHECK(core.share_prefix(0, 1, 128, shared_pages, err), "snapshot fixture shares a two-page prefix");
    CHECK(shared_pages == 2, "snapshot fixture shares exactly two pages");
    std::vector<int32_t> tokens(128);
    for (int i = 0; i < static_cast<int>(tokens.size()); ++i) tokens[static_cast<size_t>(i)] = i + 17;
    CHECK(core.publish_radix_prefix(0, tokens.data(), static_cast<int64_t>(tokens.size())) == 2,
          "snapshot fixture pins two full Radix pages");
    core.release_from(2, 0, 99);
    CHECK(core.pending_release_pages == 1, "snapshot fixture retains one page behind a pending GPU fence");

    std::vector<uint8_t> encoded;
    CHECK(kv_snapshot::encode_shared_kv_page_core(core, encoded, err),
          "valid allocator metadata encodes to a versioned snapshot");
    SharedKvPageCore restored;
    CHECK(kv_snapshot::decode_shared_kv_page_core(encoded.data(), encoded.size(), restored, err),
          "valid allocator metadata decodes");
    CHECK(restored.total_pages == core.total_pages &&
          restored.page_size == core.page_size &&
          restored.max_slots == core.max_slots &&
          restored.max_pages_per_slot == core.max_pages_per_slot,
          "snapshot restores allocator geometry");
    CHECK(restored.refcount == core.refcount &&
          restored.free_list == core.free_list &&
          restored.page_tables == core.page_tables &&
          restored.active_pages == core.active_pages,
          "snapshot restores page ownership and slot tables");
    CHECK(restored.pending_release_pages == 1 &&
          restored.pending_releases.size() == 1 &&
          restored.pending_releases[0].fence == 99 &&
          restored.pending_releases[0].pages.size() == 1,
          "snapshot preserves deferred release fence state");
    CHECK(restored.radix_map.size() == 2 && restored.phys_cached == core.phys_cached,
          "snapshot reconstructs Radix page keys and cache pins");
    CHECK(restored.complete_release(98) == 0 && restored.pending_release_pages == 1,
          "restored pending page cannot retire before its completion fence");
    CHECK(restored.complete_release(99) == 1 && restored.pending_release_pages == 0,
          "restored pending page retires at the matching completion fence");

    std::vector<uint8_t> corrupted = encoded;
    if (corrupted.size() > 24) corrupted[24] ^= 0x40u;
    SharedKvPageCore unchanged;
    unchanged.init(2, 1, 2);
    const int64_t old_pages = unchanged.total_pages;
    CHECK(!kv_snapshot::decode_shared_kv_page_core(corrupted.data(), corrupted.size(), unchanged, err),
          "checksum mismatch refuses corrupted allocator metadata");
    CHECK(unchanged.total_pages == old_pages,
          "failed decode leaves the destination allocator unchanged");

    SharedKvPageCore invalid = core;
    if (!invalid.free_list.empty()) invalid.free_list.push_back(invalid.free_list.back());
    std::vector<uint8_t> ignored;
    CHECK(!kv_snapshot::encode_shared_kv_page_core(invalid, ignored, err),
          "encoder rejects inconsistent free-list/refcount metadata");

    const std::string path = "glimmer_kv_page_core_snapshot_test.bin";
    std::remove(path.c_str());
    CHECK(kv_snapshot::save_shared_kv_page_core_atomic(core, path, err),
          "allocator metadata snapshot is published through a temporary file and rename");
    SharedKvPageCore from_file;
    CHECK(kv_snapshot::load_shared_kv_page_core(path, from_file, err),
          "allocator metadata snapshot reloads from disk");
    CHECK(from_file.page_tables == core.page_tables &&
          from_file.refcount == core.refcount &&
          from_file.pending_release_pages == core.pending_release_pages,
          "disk roundtrip preserves slot ownership, references, and pending frees");
    std::remove(path.c_str());
    std::remove((path + ".tmp").c_str());
}

void test_shared_kv_payload_archive_roundtrip() {
    using namespace kv_snapshot;
    KvPayloadArchive archive;
    archive.model_fingerprint = 0x9f4d2a1c77b30011ull;
    archive.layout_fingerprint = 0x4d1f6b8720aa55c3ull;

    KvPayloadRecord global;
    global.device = 0;
    global.layer = 3;
    global.pool = PayloadPoolKind::GlobalPhysicalPage;
    global.slot = kNoSlot;
    global.item_index = 11;
    global.format = PayloadKvFormat::Q8_0;
    global.bytes = {0x10, 0x20, 0x30, 0x40, 0x50};

    KvPayloadRecord swa;
    swa.device = 2;
    swa.layer = 17;
    swa.pool = PayloadPoolKind::SwaSlotRingSegment;
    swa.slot = 5;
    swa.item_index = 0;
    swa.format = PayloadKvFormat::Fp16;
    swa.bytes = {0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};

    archive.records = {global, swa};
    std::vector<uint8_t> encoded;
    std::string err;
    CHECK(encode_kv_payload_archive(archive, encoded, err),
          "global page and SWA payload records encode");
    KvPayloadArchive restored;
    CHECK(decode_kv_payload_archive(encoded.data(), encoded.size(), restored, err),
          "payload archive decodes and verifies both checksums");
    CHECK(restored.model_fingerprint == archive.model_fingerprint &&
          restored.layout_fingerprint == archive.layout_fingerprint,
          "payload archive retains model and layout fingerprints");
    CHECK(restored.records.size() == 2 &&
          restored.records[0].device == 0 && restored.records[0].layer == 3 &&
          restored.records[0].pool == PayloadPoolKind::GlobalPhysicalPage &&
          restored.records[0].slot == kNoSlot && restored.records[0].item_index == 11 &&
          restored.records[0].format == PayloadKvFormat::Q8_0 &&
          restored.records[0].bytes == global.bytes,
          "global physical-page payload identity and bytes round-trip");
    CHECK(restored.records.size() == 2 &&
          restored.records[1].device == 2 && restored.records[1].layer == 17 &&
          restored.records[1].pool == PayloadPoolKind::SwaSlotRingSegment &&
          restored.records[1].slot == 5 && restored.records[1].format == PayloadKvFormat::Fp16 &&
          restored.records[1].bytes == swa.bytes,
          "per-slot SWA ring payload identity and bytes round-trip");

    std::vector<uint8_t> bad_archive_checksum = encoded;
    if (!bad_archive_checksum.empty()) bad_archive_checksum.back() ^= 0x01u;
    KvPayloadArchive unchanged;
    unchanged.model_fingerprint = 7;
    CHECK(!decode_kv_payload_archive(
              bad_archive_checksum.data(), bad_archive_checksum.size(), unchanged, err),
          "outer archive checksum corruption is rejected");

    // Flip the first payload byte, then recompute the archive checksum. The
    // envelope is now valid, so rejection specifically exercises the record checksum.
    std::vector<uint8_t> bad_record_checksum = encoded;
    constexpr size_t kFirstPayloadOffset = 8 + 4 + 8 + 8 + 8 + 24 + 8 + 8;
    CHECK(bad_record_checksum.size() > kFirstPayloadOffset,
          "encoded archive contains a first payload byte");
    if (bad_record_checksum.size() > kFirstPayloadOffset + 8) {
        bad_record_checksum[kFirstPayloadOffset] ^= 0x01u;
        const size_t checksum_offset = bad_record_checksum.size() - 8;
        const uint64_t repaired_archive_checksum =
            detail::fnv1a64(bad_record_checksum.data(), checksum_offset);
        for (int i = 0; i < 8; ++i) {
            bad_record_checksum[checksum_offset + static_cast<size_t>(i)] =
                static_cast<uint8_t>((repaired_archive_checksum >> (8 * i)) & 0xffu);
        }
        CHECK(!decode_kv_payload_archive(
                  bad_record_checksum.data(), bad_record_checksum.size(), unchanged, err),
              "per-record payload checksum corruption is rejected after outer checksum repair");
    }
    CHECK(unchanged.model_fingerprint == 7 && unchanged.records.empty(),
          "failed payload decode leaves the destination archive unchanged");

    KvPayloadArchive duplicate = archive;
    duplicate.records.push_back(global);
    std::vector<uint8_t> ignored;
    CHECK(!encode_kv_payload_archive(duplicate, ignored, err),
          "duplicate device/layer/pool/slot/item records are rejected");

    KvPayloadArchive invalid = archive;
    invalid.records[0].slot = 0;
    CHECK(!encode_kv_payload_archive(invalid, ignored, err),
          "global page record cannot carry a conversation slot id");

    const std::string path = "glimmer_kv_payload_archive_test.bin";
    std::remove(path.c_str());
    CHECK(save_kv_payload_archive_atomic(archive, path, err),
          "payload archive saves via temporary file and atomic rename");
    KvPayloadArchive from_file;
    CHECK(load_kv_payload_archive(path, from_file, err),
          "payload archive reloads from disk");
    CHECK(from_file.records.size() == 2 &&
          from_file.records[0].bytes == global.bytes &&
          from_file.records[1].bytes == swa.bytes,
          "payload archive file round-trip retains record data");
    std::remove(path.c_str());
    std::remove((path + ".tmp").c_str());
}

void test_four_v100_8x1m_real_gguf_budget() {
    // Official Meta Muse-Glimmer-1.5-30B INT4-Q4_K GGUF:
    // 15,686,273,440-byte target + 1,883,980,192-byte DFlash-2 file.
    // Tensor shapes from the model GGUF card: H=6656, FFN=19968, V=202048,
    // 52 layers, 32 Q heads / 2 KV heads, D=128; Q4_K blocks are 256 values / 144 bytes.
    constexpr uint64_t q4k_block_bytes = 144;
    constexpr uint64_t q4k_block_elems = 256;
    constexpr uint64_t target_file_bytes = 15686273440ull;
    constexpr uint64_t draft_file_bytes = 1883980192ull;
    constexpr uint64_t vocab = 202048ull;
    constexpr uint64_t hidden = 6656ull;
    constexpr uint64_t ffn_dim = 19968ull;
    constexpr uint64_t q_dim = 32ull * 128ull;
    constexpr uint64_t kv_dim = 2ull * 128ull;
    constexpr auto q4k_matrix_bytes = [](uint64_t rows, uint64_t cols) constexpr {
        return (rows * cols / q4k_block_elems) * q4k_block_bytes;
    };

    const uint64_t ffn_per_layer =
        3ull * q4k_matrix_bytes(hidden, ffn_dim);
    const uint64_t attn_per_layer =
        q4k_matrix_bytes(hidden, q_dim) +
        2ull * q4k_matrix_bytes(hidden, kv_dim) +
        q4k_matrix_bytes(hidden, q_dim) +
        q4k_matrix_bytes(q_dim, hidden);
    const uint64_t norm_per_layer = 6ull * hidden * sizeof(float);
    const uint64_t non_ffn_per_layer = attn_per_layer + norm_per_layer;
    const uint64_t output_weight_bytes = q4k_matrix_bytes(hidden, vocab);
    const uint64_t embedding_host_bytes = q4k_matrix_bytes(hidden, vocab);
    const uint64_t output_and_norm_bytes = output_weight_bytes + hidden * sizeof(float);
    const uint64_t selector_raw_bytes = 2ull * q4k_matrix_bytes(vocab, 256ull);
    const uint64_t selector_bf16_bytes = 2ull * vocab * 256ull * sizeof(uint16_t);

    // Check that the GGUF's published file size accounts for the computed tensor payloads.
    const uint64_t tensor_payload_upper_bound =
        52ull * (ffn_per_layer + non_ffn_per_layer) +
        output_and_norm_bytes + embedding_host_bytes;
    CHECK(tensor_payload_upper_bound <= target_file_bytes,
          "calculated target tensor payload must fit within the real GGUF file");
    CHECK(target_file_bytes - tensor_payload_upper_bound < 16ull * kMiB,
          "target GGUF tensor estimate must reconcile to file size within metadata/alignment");

    CHECK(glimmer_batch_prefill_chunk(8) == 256, "8-slot batch prefill chunk is 256");
    CHECK(glimmer_batch_prefill_chunk(16) == 64, "16-slot batch prefill chunk is 64");

    GlimmerPlacementRequest req{};
    req.n_gpus = 4;
    req.requested_ctx = 1000000;
    req.requested_parallel = 8;
    req.host_ram_available_bytes = 128ull * kGiB;
    req.host_pin_ceiling_bytes = 64ull * kGiB;
    req.draft_policy = GlimmerDraftPolicy::On;
    req.draft_bytes = draft_file_bytes - selector_raw_bytes;
    req.selector_bytes = selector_bf16_bytes;
    req.head_and_norms_bytes = output_and_norm_bytes;
    req.output_weight_qtype = 12; // GGML_TYPE_Q4_K
    req.arch_override = GlimmerArchClass::Volta;
    for (int l = 0; l < kGlimmerLayers; ++l) {
        req.layer_ffn_bytes[static_cast<size_t>(l)] = ffn_per_layer;
        req.layer_non_ffn_bytes[static_cast<size_t>(l)] = non_ffn_per_layer;
    }
    for (int d = 0; d < 4; ++d) req.vram_bytes[d] = 32ull * kGiB;

    const GlimmerPlacementPlan plan = plan_glimmer_placement(req);
    std::fprintf(stderr,
                 "[DIAG] 4-GPU placement: draft_device=%d n_gpus=%d valid=%d "
                 "max_util=%.9Lf note=%s\n",
                 plan.draft_device, plan.n_gpus, plan.multi_gpu_partition_valid ? 1 : 0,
                 static_cast<long double>(plan.multi_gpu_partition.max_utilization),
                 plan.note.c_str());
    for (int d = 0; d < req.n_gpus; ++d) {
        std::fprintf(stderr,
                     "[DIAG] GPU%d usable=%llu boundary=[%d,%d) layer_bytes=%llu "
                     "util=%.9f\n",
                     d,
                     static_cast<unsigned long long>(plan.usable_vram_bytes[d]),
                     plan.multi_gpu_partition.boundaries[static_cast<size_t>(d)],
                     plan.multi_gpu_partition.boundaries[static_cast<size_t>(d + 1)],
                     static_cast<unsigned long long>(plan.multi_gpu_partition.layer_bytes[static_cast<size_t>(d)]),
                     plan.multi_gpu_partition.utilization[static_cast<size_t>(d)]);
    }
    CHECK(plan.n_gpus == 4, "real-GGUF plan retains four V100 devices");
    CHECK(plan.ctx == 1000000 && plan.parallel == 8, "real-GGUF plan retains 8x1m");
    CHECK(plan.global_kv_format == GlimmerKvFormat::Q8_0,
          "quality-first auto policy keeps global KV at Q8_0 for 8x1m");
    CHECK(plan.global_kv_total_bytes == 56576000000ull,
          "Q8_0 global KV matches estimate_global_kv_bytes");
    CHECK(plan.swa_kv_format == GlimmerKvFormat::Fp16,
          "C8 SWA remains FP16 on the available aggregate VRAM");
    CHECK(plan.swa_ring_tokens == 2304, "8-slot batch uses a 2304-token SWA ring");
    CHECK(plan.swa_kv_bytes == 736100352ull,
          "SWA KV matches estimate_swa_kv_bytes for 2304-token ring");
    CHECK(plan.kv_resident_layers == 13,
          "all 13 global layers remain VRAM-resident");
    CHECK(plan.global_kv_vram_bytes == plan.global_kv_total_bytes,
          "all global KV bytes are budgeted in VRAM");
    CHECK(plan.global_kv_ram_tier1_bytes == 0 && plan.global_kv_ssd_tier2_bytes == 0,
          "8x1m does not require RAM or SSD KV tiers on 4x32-GiB V100");
    CHECK(plan.multi_gpu_partition_valid, "real-GGUF four-GPU minimax placement fits");
    CHECK(plan.draft_device == 3,
          "equal V100s place DFlash-2 on the tail GPU to avoid duplicating the LM head");
    CHECK(plan.draft_device >= 0 && plan.draft_device < 4,
          "DFlash-2 is assigned to a concrete device with reserved headroom");
    CHECK(plan.multi_gpu_partition.boundaries[0] == 0 &&
          plan.multi_gpu_partition.boundaries[4] == kGlimmerLayers,
          "real-GGUF minimax partition covers the complete layer range");
    for (int d = 0; d < 4; ++d) {
        CHECK(plan.multi_gpu_partition.boundaries[static_cast<size_t>(d)] <
              plan.multi_gpu_partition.boundaries[static_cast<size_t>(d + 1)],
              "each real-GGUF GPU receives a non-empty contiguous layer range");
    }
    for (int d = 0; d < 4; ++d) {
        CHECK(plan.multi_gpu_partition.utilization[static_cast<size_t>(d)] <= 1.0,
              "every real-GGUF stage fits within post-reserve V100 VRAM");
    }

    req.kv_override = GlimmerKvFormat::Q4_1;
    const GlimmerPlacementPlan q4_plan = plan_glimmer_placement(req);
    CHECK(q4_plan.global_kv_format == GlimmerKvFormat::Q4_1,
          "aggressive Q4_1 remains available only through explicit override");
    CHECK(q4_plan.multi_gpu_partition_valid,
          "explicit Q4_1 override fits the four-card placement");

    req.kv_override = GlimmerKvFormat::Fp16;
    const GlimmerPlacementPlan fp16_plan = plan_glimmer_placement(req);
    CHECK(fp16_plan.global_kv_total_bytes == 106496000000ull,
          "FP16 override matches estimate_global_kv_bytes");
    CHECK(!fp16_plan.multi_gpu_partition_valid,
          "FP16 8x1m is refused because no four-card contiguous partition fits");

}



void test_minimax_vs_bruteforce_sweep() {
    Rng rng{0x243F6A8885A308D3ull};  // fixed seed -> reproducible
    const double tol = 1e-9;
    int solved = 0;
    int refused = 0;
    for (int iter = 0; iter < 400; ++iter) {
        const int n_layers = static_cast<int>(rng(1, 7));
        const int max_gpus = n_layers < kGlimmerMaxMultiGpu ? n_layers : kGlimmerMaxMultiGpu;
        const int n_gpus = static_cast<int>(rng(1, static_cast<uint64_t>(max_gpus)));
        std::vector<uint64_t> layers(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) layers[static_cast<size_t>(i)] = rng(1, 1000);
        UArr usable{};
        UArr fixed{};
        for (int d = 0; d < n_gpus; ++d) {
            usable[static_cast<size_t>(d)] = rng(100, 3000);
            // fixed < usable keeps the per-device pre-check satisfied so the
            // comparison exercises DP feasibility, not the pre-check refusal.
            fixed[static_cast<size_t>(d)] = rng(0, usable[static_cast<size_t>(d)] - 1);
        }
        GlimmerMultiGpuPartition out;
        std::string err;
        const bool ok = plan_glimmer_multi_gpu_partition(n_layers, layers, usable, fixed, n_gpus, out, err);
        double bf = 0.0;
        const bool bf_ok = brute_force_minimax(n_layers, layers, usable, fixed, n_gpus, bf);
        CHECK(ok == bf_ok, "solver feasibility must match brute force");
        if (ok) {
            ++solved;
            CHECK(std::fabs(out.max_utilization - bf) <= tol, "solver min-max matches brute force");
            check_partition_consistency(n_layers, layers, usable, fixed, out, tol);
        } else {
            ++refused;
            CHECK(!err.empty(), "refusal must set an error message");
        }
    }
    CHECK(solved > 0, "sweep must exercise some feasible cases");
    CHECK(refused > 0, "sweep must exercise some refused cases");

}

} // namespace

void run_test(const char* name, void (*test_fn)()) {
    const int failures_before = g_fails;
    test_fn();
    if (g_fails == failures_before) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s (%d failure(s))\n", name, g_fails - failures_before);
    }
}

int main() {
    run_test("test_validation_n_layers", test_validation_n_layers);
    run_test("test_validation_n_gpus", test_validation_n_gpus);
    run_test("test_refusal_no_vram", test_refusal_no_vram);
    run_test("test_refusal_fixed_ge_usable", test_refusal_fixed_ge_usable);
    run_test("test_overflow_guard", test_overflow_guard);
    run_test("test_single_gpu", test_single_gpu);
    run_test("test_uniform_layers_balanced", test_uniform_layers_balanced);
    run_test("test_one_huge_layer", test_one_huge_layer);
    run_test("test_small_card_tight_and_refusal", test_small_card_tight_and_refusal);
    run_test("test_n_gpus_equals_n_layers", test_n_gpus_equals_n_layers);
    run_test("test_fixed_bytes_tail_overhead", test_fixed_bytes_tail_overhead);
    run_test("test_minimax_vs_bruteforce_sweep", test_minimax_vs_bruteforce_sweep);
    run_test("test_distributed_paged_kv_layout", test_distributed_paged_kv_layout);
    run_test("test_shared_kv_page_core_snapshot_roundtrip", test_shared_kv_page_core_snapshot_roundtrip);
    run_test("test_shared_kv_payload_archive_roundtrip", test_shared_kv_payload_archive_roundtrip);
    run_test("test_four_v100_8x1m_real_gguf_budget", test_four_v100_8x1m_real_gguf_budget);
    if (g_fails > 0) {
        std::fprintf(stderr, "glimmer_multigpu_tests FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL glimmer_multigpu_tests PASSED\n");
    return 0;
}
