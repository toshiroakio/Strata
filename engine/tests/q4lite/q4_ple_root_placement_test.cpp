#include "q4_ple_root_placement.hpp"

#include <array>
#include <cstdio>
#include <cstdint>

namespace p = strata::q4lite::ple_storage;

constexpr std::array<uint64_t, 3> kRoots{{0xA11CEu, 0xB0B5u, 0xC0FFEEu}};
constexpr std::array<uint64_t, 2> kTwoRoots{{0xA11CEu, 0xB0B5u}};
static_assert(p::valid_roots(kRoots));
static_assert(!p::valid_roots(std::array<uint64_t, 2>{{1, 1}}));
static_assert(!p::valid_roots(std::array<uint64_t, 1>{{0}}));
static_assert(p::root_for_page(0, kRoots) < kRoots.size());
static_assert(p::root_for_expert(0, 0, kRoots) < kRoots.size());
static_assert(p::root_for_expert(1, 0, kRoots) != p::root_for_expert(0, 0, kRoots) ||
              p::root_for_expert(1, 0, kRoots) < kRoots.size());

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
    };
    for (uint64_t page = 0; page < 100000; ++page) {
        check(p::root_for_page(page, kRoots) == p::root_for_page(page, kRoots),
              "page assignment is stable");
        check(p::root_for_page(page, kRoots) < kRoots.size(),
              "page assignment is in range");
    }
    for (uint32_t layer = 0; layer < 128; ++layer) {
        for (uint32_t expert = 0; expert < 512; ++expert) {
            const size_t a = p::root_for_expert(layer, expert, kRoots);
            check(a < kRoots.size(), "expert assignment is in range");
            check(a == p::root_for_expert(layer, expert, kRoots), "expert assignment is stable");
        }
    }
    // Rendezvous property: when a third root is added, every key that keeps its old owner
    // remains there; only keys won by the new root may move.
    uint64_t moved = 0;
    for (uint64_t page = 0; page < 100000; ++page) {
        const size_t old_root = p::root_for_page(page, kTwoRoots);
        const size_t new_root = p::root_for_page(page, kRoots);
        if (new_root != old_root) ++moved;
        if (new_root < kTwoRoots.size())
            check(new_root == old_root, "adding a root never moves a key between existing roots");
    }
    check(moved > 0 && moved < 100000, "adding one root moves only a subset of pages");
    std::printf("PLE root placement: %s (100000 pages, %u layers x 512 experts, %llu remapped pages)\n",
                failures ? "FAILED" : "OK", 128, (unsigned long long) moved);
    return failures ? 1 : 0;
}
