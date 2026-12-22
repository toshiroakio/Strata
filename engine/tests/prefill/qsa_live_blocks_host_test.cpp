#include "strata/kernels/qsa_live_blocks.hpp"

namespace q = strata::kernels::qsa_live_blocks;

// Compile-time invariants: these checks remain active in Release builds with -DNDEBUG.
static_assert(q::kThreads == 256);
static_assert(q::kQueriesPerCta == 64);
static_assert(q::kBlocksPerCta == 512);
static_assert(q::valid_prompt_shape(64, 2, 8193));
static_assert(q::valid_prompt_shape(2048, 131073, 131073));
static_assert(!q::valid_prompt_shape(63, 2, 8193));
static_assert(!q::valid_prompt_shape(64, 1, 8193));
static_assert(!q::valid_prompt_shape(64, 8194, 8193));
static_assert(q::query_mapping_is_valid());
static_assert(q::fragment_mapping_is_valid());
static_assert(q::reduction_groups_are_permutation());
static_assert(q::tile_begin(0) == 0);
static_assert(q::tile_begin(1) == 512);
static_assert(q::tile_end(0, 1000) == 512);
static_assert(q::tile_end(1, 1000) == 1000);
static_assert(q::tile_end(3, 1000) == 1000);

int main() {
    return 0;
}
