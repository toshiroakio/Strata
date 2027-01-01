// Stable identifiers for storage roots. The input is an already-canonical identity
// (for example a filesystem UUID plus a stable operator-assigned label), not a path
// canonicalized differently by each host.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::core {

constexpr uint64_t stable_identity_hash(std::string_view value) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : value) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace strata::core
