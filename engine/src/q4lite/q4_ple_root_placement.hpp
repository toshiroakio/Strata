// q4_ple_root_placement.hpp - deterministic host-side placement primitives for an opt-in PLE multi-root plan.
// No filesystem or GPU dependencies: callers provide stable root IDs (hashes of canonical root identities).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::q4lite::ple_storage {

inline constexpr uint64_t kPageDomain = 0x504C455F50414745ull;
inline constexpr uint64_t kExpertDomain = 0x504C455F45585054ull;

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

// Rendezvous hashing: the same key and root identities always choose the same root.
// Adding/removing a root moves only keys for which the new root wins/was the old winner.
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
constexpr size_t root_for_page(uint64_t global_page, const std::array<uint64_t, N>& roots) noexcept {
    return choose_root(global_page, roots, kPageDomain);
}

template <size_t N>
constexpr size_t root_for_expert(uint32_t layer, uint32_t expert,
                                 const std::array<uint64_t, N>& roots) noexcept {
    const uint64_t key = (static_cast<uint64_t>(layer) << 32) | expert;
    return choose_root(key, roots, kExpertDomain);
}

}  // namespace strata::q4lite::ple_storage
