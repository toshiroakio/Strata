// SPDX-License-Identifier: MIT
// Compile-time reference for the existing #1825 Volta thread-per-head scorer layout.
// This is not a scorer kernel and is not included in production dispatch.
#pragma once

#include <algorithm>
#include <cstddef>
#include <array>
#include <cstdint>

namespace strata::kernels::qsa_live_blocks {

inline constexpr int kThreads = 256;
inline constexpr int kWarpWidth = 32;
inline constexpr int kQueriesPerWarp = 8;
inline constexpr int kQueriesPerCta = 64;
inline constexpr int kKeyFragmentsPerBlock = 32;
inline constexpr int kBlocksPerCta = 512;
inline constexpr int kQuarterLanes = 4;
inline constexpr std::array<int, 8> kReductionGroups = {0, 16, 8, 24, 4, 20, 12, 28};

constexpr int query_in_cta(int thread) {
    return (thread / kWarpWidth) * kQueriesPerWarp + (thread % kWarpWidth) / kQuarterLanes;
}

constexpr int query_quarter(int thread) {
    return thread % kQuarterLanes;
}

constexpr int key_fragment(int quarter, int reduction_group) {
    return kReductionGroups[static_cast<std::size_t>(reduction_group)] + quarter;
}

constexpr int64_t tile_begin(int tile) {
    return static_cast<int64_t>(tile) * kBlocksPerCta;
}

constexpr int64_t tile_end(int tile, int64_t live_blocks) {
    return std::min(tile_begin(tile) + kBlocksPerCta, live_blocks);
}

constexpr bool valid_prompt_shape(int64_t queries, int64_t live_blocks, int64_t capacity) {
    return queries >= kQueriesPerCta && live_blocks > 1 && live_blocks <= capacity;
}

constexpr bool query_mapping_is_valid() {
    std::array<int, kQueriesPerCta> counts{};
    for (int thread = 0; thread < kThreads; ++thread) {
        const int query = query_in_cta(thread);
        if (query < 0 || query >= kQueriesPerCta) return false;
        ++counts[static_cast<std::size_t>(query)];
    }
    for (int count : counts) if (count != kQuarterLanes) return false;
    return true;
}

constexpr bool fragment_mapping_is_valid() {
    std::array<int, kKeyFragmentsPerBlock> counts{};
    for (int thread = 0; thread < kThreads; ++thread) {
        const int quarter = query_quarter(thread);
        for (int group = 0; group < 8; ++group) {
            const int fragment = key_fragment(quarter, group);
            if (fragment < 0 || fragment >= kKeyFragmentsPerBlock) return false;
            ++counts[static_cast<std::size_t>(fragment)];
        }
    }
    for (int count : counts) if (count != kQueriesPerCta) return false;

    for (int group = 0; group < 8; ++group) {
        std::array<bool, kKeyFragmentsPerBlock> seen{};
        for (int quarter = 0; quarter < kQuarterLanes; ++quarter) {
            const int fragment = key_fragment(quarter, group);
            if (seen[static_cast<size_t>(fragment)]) return false;
            seen[static_cast<size_t>(fragment)] = true;
        }
    }
    return true;
}

constexpr bool reduction_groups_are_permutation() {
    std::array<bool, 32> seen{};
    for (int group : kReductionGroups) {
        if (group < 0 || group + kQuarterLanes > 32 || (group % kQuarterLanes) != 0)
            return false;
        for (int lane = 0; lane < kQuarterLanes; ++lane) {
            const size_t index = static_cast<size_t>(group + lane);
            if (seen[index]) return false;
            seen[index] = true;
        }
    }
    for (bool used : seen) if (!used) return false;
    return true;
}

}  // namespace strata::kernels::qsa_live_blocks
