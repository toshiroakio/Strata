// Q4 Lite compatibility name for the shared host-side fixed-root placement
// primitives. Keep this wrapper so the existing planner/test API stays stable.
#pragma once

#include "strata/core/fixed_root_placement.hpp"

namespace strata::q4lite::ple_storage {

using ::strata::core::fixed_root::kPageDomain;
using ::strata::core::fixed_root::kExpertDomain;
using ::strata::core::fixed_root::mix64;
using ::strata::core::fixed_root::valid_roots;
using ::strata::core::fixed_root::choose_root;
using ::strata::core::fixed_root::root_for_page;
using ::strata::core::fixed_root::root_for_expert;
using ::strata::core::fixed_root::ExpertMove;
using ::strata::core::fixed_root::plan_expert_migrations;

constexpr uint64_t root_id_from_identity(std::string_view identity) noexcept {
    return ::strata::core::fixed_root::root_id_from_identity(identity);
}

}  // namespace strata::q4lite::ple_storage
