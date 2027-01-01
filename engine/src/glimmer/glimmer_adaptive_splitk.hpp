#pragma once
// glimmer_adaptive_splitk.hpp - host-side policy for the opt-in
// GLIMMER_EXPERIMENTAL_ADAPTIVE_SMEM_SPLITK decode path (sm_70).
// Pure functions over plain integers so the host test binary can exercise the
// mode choice and its boundaries without CUDA. No CUDA includes.

#include <algorithm>
#include <cstdint>

namespace strata::glimmer {

// Split count chosen for one SMEM-tiled split-K decode launch.
//
// Inputs:
//   B                batch rows in this launch (<= 0 means an invalid launch)
//   n_kv             KV heads of the model (the kernel is only used for GQA-16)
//   is_swa           true for sliding-window layers (bounded window)
//   sw_win           sliding-window width in tokens (<= 0 when unknown)
//   max_q_pos        highest query position among the rows of this launch, or
//                    -1 when the host does not know the context length yet.
//                    SWA layers use their window instead: their context is
//                    bounded by sw_win regardless of max_q_pos.
//
// Policy:
//   - SWA layers: the context is bounded by sw_win, so the length-based split
//     target uses sw_win, never max_q_pos.
//   - Global layers with a known position: splits grow with the context length
//     (one split per kAdaptiveSmemSplitkTargetTokensPerSplit tokens).
//   - Global layers without a known position: fall back to the CTAs-per-SM
//     budget only, so short-context prefill-shaped launches still parallelize.
//   - The result is capped so that the whole grid (n_kv * B * splits) stays
//     within the SM count budget, and within kMaxKvSplits (64) scratch slots.
//   - Invalid inputs (B <= 0, n_kv <= 0, head geometry handled by the caller)
//     return 1, which the launcher treats as a rejection.
struct AdaptiveSmemSplitkPolicy {
    // One split per this many context tokens (global layers, known position).
    static constexpr int kTargetTokensPerSplit = 2048;
    // Hard ceiling: the SMEM split-K kernel's scratch layout (kMaxKvSplits).
    static constexpr int kMaxSplits = 64;
    // Grid budget: at most this many CTAs over the whole launch.
    static constexpr int kCtaBudget = 128;
    // Minimum tokens per split before a new split is worth launching.
    static constexpr int kMinTokensPerSplit = 128;
};

inline int adaptive_smem_splitk_splits(int B, int n_kv, bool is_swa, int sw_win,
                                       int max_q_pos) {
    if (B <= 0 || n_kv <= 0) return 1;
    // Effective context length for the length-based term.
    int ctx = 0;
    if (is_swa) {
        ctx = (sw_win > 0) ? sw_win : 0;
    } else if (max_q_pos >= 0) {
        ctx = max_q_pos + 1;
    }
    int length_splits = 1;
    if (ctx > 0) {
        length_splits =
            (ctx + AdaptiveSmemSplitkPolicy::kTargetTokensPerSplit - 1) /
            AdaptiveSmemSplitkPolicy::kTargetTokensPerSplit;
    } else {
        // Unknown context: parallelize as much as the CTA budget allows.
        length_splits = AdaptiveSmemSplitkPolicy::kMaxSplits;
    }
    // CTAs budget: grid is (n_kv, B, splits).
    const int cta_budget =
        AdaptiveSmemSplitkPolicy::kCtaBudget / (n_kv * B);
    int splits = std::min(length_splits, cta_budget);
    // Never launch splits with less than kMinTokensPerSplit of work when the
    // context length is known (empty/near-empty splits only add scratch traffic).
    if (ctx > 0 && splits > 1) {
        const int max_useful = (ctx + AdaptiveSmemSplitkPolicy::kMinTokensPerSplit - 1) /
                               AdaptiveSmemSplitkPolicy::kMinTokensPerSplit;
        splits = std::min(splits, max_useful);
    }
    splits = std::min(splits, AdaptiveSmemSplitkPolicy::kMaxSplits);
    return std::max(1, splits);
}

} // namespace strata::glimmer