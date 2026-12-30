#pragma once
// engine/src/glimmer/glimmer_multigpu.hpp
//
// Host-only helpers for contiguous Glimmer layer placement across 1..4 CUDA
// devices. This is the first, deliberately isolated step of the 4-GPU work:
// it does not change model loading or execution until those call sites are
// migrated to the returned boundaries.
//
// The caller must pass post-reserve usable VRAM per device and fixed per-device
// costs (head/drafter/scratch/etc.). layer_bytes must describe the actual
// target-layer residency cost, not just raw GGUF payload bytes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace strata::glimmer {

inline constexpr int kGlimmerMaxMultiGpu = 4;

struct GlimmerMultiGpuPartition {
    int n_gpus = 1;

    // boundaries[d] is the first layer on device d.
    // boundaries[0] is always 0; boundaries[n_gpus] is n_layers.
    // Every active device receives a non-empty contiguous range.
    std::array<int, kGlimmerMaxMultiGpu + 1> boundaries{};

    // Estimated layer-residency bytes assigned to each active device.
    std::array<uint64_t, kGlimmerMaxMultiGpu> layer_bytes{};

    // (fixed_bytes[d] + layer_bytes[d]) / usable_vram_bytes[d].
    std::array<double, kGlimmerMaxMultiGpu> utilization{};
    double max_utilization = 0.0;
};

// Finds a contiguous partition minimizing the maximum per-device VRAM
// utilization. The dynamic program is O(n_gpus * n_layers^2), trivial for
// Glimmer's 52 layers.
//
// Returns false instead of silently reducing the requested GPU count when no
// placement fits. The caller should report `err` and stop model loading.
//
// `fixed_bytes[d]` must include all non-layer allocations on device d,
// including the output head/drafter on the tail device. `usable_vram_bytes[d]`
// must already exclude the caller's safety reserve.
inline bool plan_glimmer_multi_gpu_partition(
    int n_layers,
    const std::vector<uint64_t>& layer_bytes,
    const std::array<uint64_t, kGlimmerMaxMultiGpu>& usable_vram_bytes,
    const std::array<uint64_t, kGlimmerMaxMultiGpu>& fixed_bytes,
    int n_gpus,
    GlimmerMultiGpuPartition& out,
    std::string& err) {

    out = GlimmerMultiGpuPartition{};
    err.clear();

    if (n_layers <= 0 || static_cast<int>(layer_bytes.size()) != n_layers) {
        err = "glimmer multi-GPU placement: invalid layer byte vector";
        return false;
    }
    if (n_gpus < 1 || n_gpus > kGlimmerMaxMultiGpu || n_gpus > n_layers) {
        err = "glimmer multi-GPU placement: requested GPU count must be in 1..4 and no greater than layer count";
        return false;
    }

    std::vector<uint64_t> prefix(static_cast<size_t>(n_layers + 1), 0ull);
    for (int i = 0; i < n_layers; ++i) {
        const uint64_t b = layer_bytes[static_cast<size_t>(i)];
        if (b > std::numeric_limits<uint64_t>::max() - prefix[static_cast<size_t>(i)]) {
            err = "glimmer multi-GPU placement: layer byte total overflow";
            return false;
        }
        prefix[static_cast<size_t>(i + 1)] = prefix[static_cast<size_t>(i)] + b;
    }

    for (int d = 0; d < n_gpus; ++d) {
        if (usable_vram_bytes[static_cast<size_t>(d)] == 0 ||
            fixed_bytes[static_cast<size_t>(d)] >= usable_vram_bytes[static_cast<size_t>(d)]) {
            err = "glimmer multi-GPU placement: device " + std::to_string(d) +
                  " has no usable VRAM after fixed allocations";
            return false;
        }
    }

    const long double inf = std::numeric_limits<long double>::infinity();
    std::vector<std::vector<long double>> dp(
        static_cast<size_t>(n_gpus + 1),
        std::vector<long double>(static_cast<size_t>(n_layers + 1), inf));
    std::vector<std::vector<int>> prev(
        static_cast<size_t>(n_gpus + 1),
        std::vector<int>(static_cast<size_t>(n_layers + 1), -1));
    dp[0][0] = 0.0L;

    for (int d = 0; d < n_gpus; ++d) {
        const int min_end = d + 1;
        const int max_end = n_layers - (n_gpus - d - 1);
        const uint64_t cap = usable_vram_bytes[static_cast<size_t>(d)];
        const uint64_t fixed = fixed_bytes[static_cast<size_t>(d)];

        for (int end = min_end; end <= max_end; ++end) {
            const int min_start = d;
            const int max_start = end - 1;
            for (int start = min_start; start <= max_start; ++start) {
                const long double prior = dp[static_cast<size_t>(d)][static_cast<size_t>(start)];
                if (!std::isfinite(prior)) continue;

                const uint64_t layer_sum =
                    prefix[static_cast<size_t>(end)] - prefix[static_cast<size_t>(start)];
                if (layer_sum > std::numeric_limits<uint64_t>::max() - fixed) continue;
                const uint64_t total = fixed + layer_sum;
                if (total > cap) continue;

                const long double ratio =
                    static_cast<long double>(total) / static_cast<long double>(cap);
                const long double candidate = std::max(prior, ratio);
                if (candidate < dp[static_cast<size_t>(d + 1)][static_cast<size_t>(end)]) {
                    dp[static_cast<size_t>(d + 1)][static_cast<size_t>(end)] = candidate;
                    prev[static_cast<size_t>(d + 1)][static_cast<size_t>(end)] = start;
                }
            }
        }
    }

    const long double best = dp[static_cast<size_t>(n_gpus)][static_cast<size_t>(n_layers)];
    if (!std::isfinite(best)) {
        err = "glimmer multi-GPU placement: no contiguous layer partition fits the per-device VRAM budgets";
        for (int d = 0; d < n_gpus; ++d) {
            err += " [GPU " + std::to_string(d) +
                   " usable=" + std::to_string(usable_vram_bytes[static_cast<size_t>(d)] / (1024ull * 1024ull)) +
                   " MiB fixed=" + std::to_string(fixed_bytes[static_cast<size_t>(d)] / (1024ull * 1024ull)) +
                   " MiB]";
        }
        return false;
    }

    out.n_gpus = n_gpus;
    out.max_utilization = static_cast<double>(best);
    out.boundaries[0] = 0;
    out.boundaries[static_cast<size_t>(n_gpus)] = n_layers;

    int end = n_layers;
    for (int d = n_gpus; d > 0; --d) {
        const int start = prev[static_cast<size_t>(d)][static_cast<size_t>(end)];
        if (start < 0) {
            out = GlimmerMultiGpuPartition{};
            err = "glimmer multi-GPU placement: internal partition reconstruction failure";
            return false;
        }
        out.boundaries[static_cast<size_t>(d - 1)] = start;
        end = start;
    }

    for (int d = 0; d < n_gpus; ++d) {
        const int lo = out.boundaries[static_cast<size_t>(d)];
        const int hi = out.boundaries[static_cast<size_t>(d + 1)];
        const uint64_t bytes = prefix[static_cast<size_t>(hi)] - prefix[static_cast<size_t>(lo)];
        out.layer_bytes[static_cast<size_t>(d)] = bytes;
        const uint64_t total = fixed_bytes[static_cast<size_t>(d)] + bytes;
        out.utilization[static_cast<size_t>(d)] =
            static_cast<double>(total) /
            static_cast<double>(usable_vram_bytes[static_cast<size_t>(d)]);
    }
    return true;
}

// Validated ownership map for distributed paged global-KV storage. Global page
// IDs are shared across devices, but each global layer's K/V bytes live only on
// the device that owns that layer. The same mapping is consumed by allocator
// sizing, per-device materialization, and host-side tests.
struct GlimmerPagedKvLayout {
    int n_gpus = 0;
    int n_layers = 0;
    int n_global_layers = 0;
    std::vector<int> global_layer_idx; // [n_layers] -> global index or -1 for SWA
    std::vector<int> global_owner;     // [n_global_layers] -> owning device
    std::array<int, kGlimmerMaxMultiGpu> local_global_count{};
    int max_local_global_count = 0;
};

inline bool build_glimmer_paged_kv_layout(
    const std::vector<int>& layer_devices,
    const std::vector<uint8_t>& is_global_layer,
    int n_gpus,
    GlimmerPagedKvLayout& out,
    std::string& err) {
    out = GlimmerPagedKvLayout{};
    err.clear();
    if (n_gpus < 1 || n_gpus > kGlimmerMaxMultiGpu ||
        layer_devices.empty() || layer_devices.size() != is_global_layer.size() ||
        layer_devices.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = "glimmer paged KV layout: invalid GPU count or layer vectors";
        return false;
    }

    out.n_gpus = n_gpus;
    out.n_layers = static_cast<int>(layer_devices.size());
    out.global_layer_idx.assign(layer_devices.size(), -1);
    std::array<bool, kGlimmerMaxMultiGpu> seen_device{};
    int previous_device = -1;
    for (int l = 0; l < out.n_layers; ++l) {
        const int dev = layer_devices[static_cast<size_t>(l)];
        if (dev < 0 || dev >= n_gpus || dev < previous_device) {
            err = "glimmer paged KV layout: layer owners must be valid and monotonically ordered";
            out = GlimmerPagedKvLayout{};
            return false;
        }
        previous_device = dev;
        seen_device[static_cast<size_t>(dev)] = true;
        if (is_global_layer[static_cast<size_t>(l)] != 0) {
            out.global_layer_idx[static_cast<size_t>(l)] = out.n_global_layers++;
            out.global_owner.push_back(dev);
            ++out.local_global_count[static_cast<size_t>(dev)];
        }
    }
    for (int dev = 0; dev < n_gpus; ++dev) {
        if (!seen_device[static_cast<size_t>(dev)]) {
            err = "glimmer paged KV layout: every active GPU must own at least one layer";
            out = GlimmerPagedKvLayout{};
            return false;
        }
        out.max_local_global_count = std::max(
            out.max_local_global_count, out.local_global_count[static_cast<size_t>(dev)]);
    }
    return true;
}

} // namespace strata::glimmer
