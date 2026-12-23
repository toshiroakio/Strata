// Deterministic host-side storage placement. This selects a storage owner;
// it deliberately does not admit, evict, copy, or spill an expert.
#pragma once

#include "strata/core/stable_identity.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace strata::core::fixed_root {

inline constexpr uint64_t kPageDomain = 0x504C455F50414745ull;
inline constexpr uint64_t kExpertDomain = 0x504C455F45585054ull;

constexpr uint64_t root_id_from_identity(std::string_view identity) noexcept {
    return stable_identity_hash(identity);
}

constexpr uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

template <size_t N>
constexpr bool valid_roots(const std::array<uint64_t, N>& roots) noexcept {
    if constexpr (N == 0) return false;
    for (size_t i = 0; i < N; ++i) {
        if (roots[i] == 0) return false;
        for (size_t j = i + 1; j < N; ++j)
            if (roots[i] == roots[j]) return false;
    }
    return true;
}

template <size_t N>
constexpr size_t choose_root(uint64_t key, const std::array<uint64_t, N>& roots,
                             uint64_t domain) noexcept {
    static_assert(N > 0, "a placement plan needs at least one root");
    size_t best = 0;
    uint64_t best_score = 0;
    for (size_t i = 0; i < N; ++i) {
        const uint64_t score = mix64(key ^ mix64(roots[i]) ^ domain);
        if (i == 0 || score > best_score) {
            best = i;
            best_score = score;
        }
    }
    return best;
}

template <size_t N>
constexpr size_t root_for_page(uint64_t global_page,
                               const std::array<uint64_t, N>& roots) noexcept {
    return choose_root(global_page, roots, kPageDomain);
}

template <size_t N>
constexpr size_t root_for_expert(uint32_t layer, uint32_t expert,
                                 const std::array<uint64_t, N>& roots) noexcept {
    const uint64_t key = (static_cast<uint64_t>(layer) << 32) | expert;
    return choose_root(key, roots, kExpertDomain);
}

struct ExpertMove {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint64_t from_root = 0;
    uint64_t to_root = 0;
};

// Build the exact set of expert blobs whose owner changes between two root
// sets. On addition, only blobs won by the new root move; on removal, only
// blobs that belonged to a removed root move. The caller performs and verifies
// the byte copies before publishing a new manifest.
template <size_t OldN, size_t NewN>
bool plan_expert_migrations(uint32_t n_layers, uint32_t n_experts,
                            const std::array<uint64_t, OldN>& old_roots,
                            const std::array<uint64_t, NewN>& new_roots,
                            std::vector<ExpertMove>& moves, std::string& err) {
    if (!valid_roots(old_roots) || !valid_roots(new_roots)) {
        err = "expert placement: root IDs must be nonzero and unique";
        return false;
    }
    if (n_layers == 0 || n_experts == 0 ||
        static_cast<uint64_t>(n_layers) * n_experts >
            static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        err = "expert placement: invalid or overflowing geometry";
        return false;
    }
    std::vector<ExpertMove> planned;
    planned.reserve(static_cast<size_t>(n_layers) * n_experts);
    for (uint32_t layer = 0; layer < n_layers; ++layer) {
        for (uint32_t expert = 0; expert < n_experts; ++expert) {
            const uint64_t key = (static_cast<uint64_t>(layer) << 32) | expert;
            const uint64_t old_owner =
                old_roots[choose_root(key, old_roots, kExpertDomain)];
            const uint64_t new_owner =
                new_roots[choose_root(key, new_roots, kExpertDomain)];
            if (old_owner != new_owner)
                planned.push_back(ExpertMove{layer, expert, old_owner, new_owner});
        }
    }
    moves.swap(planned);
    err.clear();
    return true;
}

}  // namespace strata::core::fixed_root
