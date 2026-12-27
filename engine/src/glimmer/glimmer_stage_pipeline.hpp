#pragma once

// Pure-host eligibility/partition helper for the opt-in four-stage P2P pipeline.
// The pipeline deliberately requires four GPUs, peer access, and at least two
// complete four-row microbatches; all other shapes keep the eager path.
namespace strata::glimmer {

struct StagePipelinePlan {
    bool enabled = false;
    int microbatch_rows = 0;
    int microbatch_count = 0;
};

constexpr StagePipelinePlan make_stage_pipeline_plan(
    bool opt_in, bool p2p_available, int num_gpus,
    bool ordered_stage_layout, int padded_rows) noexcept {
    constexpr int kStageCount = 4;
    constexpr int kMicrobatchRows = 4;
    if (!opt_in || !p2p_available || num_gpus != kStageCount || !ordered_stage_layout ||
        padded_rows < 2 * kMicrobatchRows || padded_rows > 64 ||
        (padded_rows % kMicrobatchRows) != 0) {
        return {};
    }
    return {true, kMicrobatchRows, padded_rows / kMicrobatchRows};
}

} // namespace strata::glimmer
