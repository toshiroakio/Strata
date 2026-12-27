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

// Two pinned host-input banks let the CPU prepare the next batch while the
// previous batch's asynchronous H2D copies still read the other bank. Reusing
// a bank is permitted only after its H2D completion event has been observed.
struct StagePipelineHostBankLease {
    int bank = -1;
    int wait_bank = -1;
    int overlap_bank = -1;
};

class StagePipelineHostBankState {
public:
    static constexpr int kBankCount = 2;

    constexpr StagePipelineHostBankLease acquire() const noexcept {
        const int bank = next_bank_;
        const int other = 1 - bank;
        return {bank,
                in_flight_[bank] ? bank : -1,
                in_flight_[other] ? other : -1};
    }

    constexpr bool mark_completed(int bank) noexcept {
        if (bank < 0 || bank >= kBankCount || !in_flight_[bank]) return false;
        in_flight_[bank] = false;
        return true;
    }

    constexpr bool mark_submitted(int bank) noexcept {
        if (bank < 0 || bank >= kBankCount || in_flight_[bank]) return false;
        in_flight_[bank] = true;
        next_bank_ = 1 - bank;
        return true;
    }

    constexpr bool in_flight(int bank) const noexcept {
        return bank >= 0 && bank < kBankCount && in_flight_[bank];
    }

    constexpr int next_bank() const noexcept { return next_bank_; }

    constexpr void reset() noexcept {
        in_flight_[0] = false;
        in_flight_[1] = false;
        next_bank_ = 0;
    }

private:
    bool in_flight_[kBankCount] = {};
    int next_bank_ = 0;
};

} // namespace strata::glimmer
