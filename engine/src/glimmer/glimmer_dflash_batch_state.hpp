#pragma once

// Host-side per-slot metadata and memory layout for batched DFlash-2.
// GPU proposal/verify must use the slot's K/V ring slice and this state table;
// this header intentionally contains no CUDA calls.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::glimmer {

inline constexpr int kDFlashBatchMaxDraft = 16;

struct DFlashBatchRingLayout {
    uint64_t slots = 0;
    uint64_t layers = 0;
    uint64_t ring_tokens = 0;
    uint64_t n_kv = 0;
    uint64_t head_dim = 0;
    uint64_t elems_per_kv_buffer = 0;
    uint64_t elems_per_layer = 0;
    uint64_t elems_per_slot = 0;
    uint64_t total_elements = 0;
    uint64_t total_bytes = 0;

    bool init(uint64_t slot_count, uint64_t layer_count, uint64_t ring_capacity,
              uint64_t kv_heads, uint64_t head_width, std::string& err) noexcept {
        *this = {};
        if (slot_count == 0 || slot_count > 64 || layer_count == 0 || layer_count > 64 ||
            ring_capacity == 0 || ring_capacity > (1ull << 24) ||
            kv_heads == 0 || kv_heads > 64 || head_width == 0 || head_width > 1024) {
            err = "DFlash batch ring: invalid dimensions";
            return false;
        }
        const auto mul = [](uint64_t a, uint64_t b, uint64_t& out) noexcept {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
            out = a * b;
            return true;
        };
        uint64_t row = 0, per_kv_buffer = 0, per_layer = 0, per_slot = 0;
        uint64_t total = 0, bytes = 0;
        if (!mul(kv_heads, head_width, row) ||
            !mul(ring_capacity, row, per_kv_buffer) ||
            !mul(per_kv_buffer, 2, per_layer) ||
            !mul(per_layer, layer_count, per_slot) ||
            !mul(per_slot, slot_count, total) ||
            !mul(total, sizeof(uint16_t), bytes) || bytes > (1ull << 40)) {
            err = "DFlash batch ring: allocation size overflow or exceeds 1 TiB bound";
            return false;
        }
        slots = slot_count;
        layers = layer_count;
        ring_tokens = ring_capacity;
        n_kv = kv_heads;
        head_dim = head_width;
        elems_per_kv_buffer = per_kv_buffer;
        elems_per_layer = per_layer;
        elems_per_slot = per_slot;
        total_elements = total;
        total_bytes = bytes;
        err.clear();
        return true;
    }

    // One contiguous __half slab laid out as [slot][layer][K ring][V ring].
    bool element_offset(uint64_t slot, uint64_t layer, uint64_t token,
                        bool value_buffer, uint64_t& out) const noexcept {
        if (slot >= slots || layer >= layers || ring_tokens == 0 ||
            elems_per_kv_buffer == 0) return false;
        const uint64_t layer_base = slot * elems_per_slot + layer * elems_per_layer;
        const uint64_t kv_base = layer_base + (value_buffer ? elems_per_kv_buffer : 0);
        out = kv_base + (token % ring_tokens) * (n_kv * head_dim);
        return out < total_elements;
    }

    // Returns a single contiguous transfer segment; split again at ring wrap.
    bool byte_range(uint64_t slot, uint64_t layer, uint64_t token,
                    uint64_t token_count, bool value_buffer,
                    uint64_t& offset_bytes, uint64_t& bytes) const noexcept {
        if (token_count == 0 || token_count > ring_tokens) return false;
        uint64_t first = 0;
        if (!element_offset(slot, layer, token, value_buffer, first)) return false;
        const uint64_t row_elems = n_kv * head_dim;
        const uint64_t ring_offset = token % ring_tokens;
        if (token_count > ring_tokens - ring_offset) return false;
        offset_bytes = first * sizeof(uint16_t);
        bytes = token_count * row_elems * sizeof(uint16_t);
        return offset_bytes <= total_bytes && bytes <= total_bytes - offset_bytes;
    }
};

struct DFlashPrefixCopyPlan {
    int source_slot = -1;
    int destination_slot = -1;
    uint64_t source_generation = 0;
    uint64_t destination_generation = 0;
    int64_t absolute_start = 0;
    int64_t token_count = 0;
    int64_t ring_offset = 0;
    int64_t first_segment_tokens = 0;
    int64_t second_segment_tokens = 0;
};

struct DFlashBatchSlotState {
    bool active = false;
    bool draft_kv_valid = false;
    bool prefix_copy_pending = false;
    bool proposal_pending = false;
    uint64_t generation = 0;
    int64_t draft_kv_len = 0;
    int64_t draft_min_valid_pos = 0;
    int64_t proposal_anchor_pos = -1;
    int32_t proposal_anchor_token = -1;
    int offered_count = 0;
    int accepted_count = 0;
    std::array<int32_t, kDFlashBatchMaxDraft> offered_ids{};
    std::array<uint8_t, kDFlashBatchMaxDraft> accepted_mask{};
    DFlashPrefixCopyPlan pending_copy{};
};

class DFlashBatchSlotTable {
public:
    bool init(int slots, int ring_capacity, int draft_swa_window, std::string& err) {
        states_.clear();
        ring_capacity_ = 0;
        swa_window_ = 0;
        if (slots < 1 || slots > 64 || ring_capacity < 1 ||
            draft_swa_window < 1 || draft_swa_window > ring_capacity) {
            err = "DFlash batch slots: invalid slot/ring/window dimensions";
            return false;
        }
        states_.resize(static_cast<size_t>(slots));
        ring_capacity_ = ring_capacity;
        swa_window_ = draft_swa_window;
        err.clear();
        return true;
    }

    int size() const noexcept { return static_cast<int>(states_.size()); }
    int ring_capacity() const noexcept { return ring_capacity_; }
    int swa_window() const noexcept { return swa_window_; }

    const DFlashBatchSlotState* get(int slot) const noexcept {
        return valid_slot(slot) ? &states_[static_cast<size_t>(slot)] : nullptr;
    }
    DFlashBatchSlotState* get(int slot) noexcept {
        return valid_slot(slot) ? &states_[static_cast<size_t>(slot)] : nullptr;
    }

    bool begin_slot(int slot, std::string& err) noexcept {
        if (!valid_slot(slot)) return fail(err, "DFlash batch slots: slot out of range");
        auto& state = states_[static_cast<size_t>(slot)];
        const uint64_t next_generation = state.generation + 1;
        state = {};
        state.generation = next_generation ? next_generation : 1;
        state.active = true;
        state.proposal_anchor_pos = -1;
        state.proposal_anchor_token = -1;
        err.clear();
        return true;
    }

    bool cancel_slot(int slot, std::string& err) noexcept {
        if (!valid_slot(slot)) return fail(err, "DFlash batch slots: slot out of range");
        auto& state = states_[static_cast<size_t>(slot)];
        const uint64_t next_generation = state.generation + 1;
        state = {};
        state.generation = next_generation ? next_generation : 1;
        state.proposal_anchor_pos = -1;
        state.proposal_anchor_token = -1;
        err.clear();
        return true;
    }

    bool mark_taps_ingested(int slot, int64_t start_pos, int count,
                            std::string& err) noexcept {
        if (!valid_slot(slot) || count <= 0) return fail(err, "DFlash batch slots: invalid tap range");
        auto& state = states_[static_cast<size_t>(slot)];
        if (!state.active || state.prefix_copy_pending || state.proposal_pending ||
            start_pos < 0 || start_pos != state.draft_kv_len ||
            start_pos > std::numeric_limits<int64_t>::max() - count) {
            return fail(err, "DFlash batch slots: tap range is not contiguous or slot is busy");
        }
        state.draft_kv_len = start_pos + count;
        state.draft_min_valid_pos = std::max<int64_t>(
            0, state.draft_kv_len - static_cast<int64_t>(ring_capacity_));
        state.draft_kv_valid = true;
        err.clear();
        return true;
    }

    bool can_propose(int slot, int64_t target_pos, std::string& err) const noexcept {
        if (!valid_slot(slot)) return fail(err, "DFlash batch slots: slot out of range");
        const auto& state = states_[static_cast<size_t>(slot)];
        if (!state.active || !state.draft_kv_valid || state.prefix_copy_pending ||
            state.proposal_pending || target_pos < 0 || target_pos != state.draft_kv_len) {
            return fail(err, "DFlash batch slots: draft KV does not match target position");
        }
        const int64_t required_start = std::max<int64_t>(
            0, target_pos - static_cast<int64_t>(swa_window_));
        if (required_start < state.draft_min_valid_pos ||
            target_pos - state.draft_min_valid_pos > ring_capacity_) {
            return fail(err, "DFlash batch slots: required draft KV window has been evicted");
        }
        err.clear();
        return true;
    }

    bool begin_proposal(int slot, int64_t target_pos, int32_t anchor_token,
                        std::string& err) noexcept {
        if (!can_propose(slot, target_pos, err)) return false;
        if (anchor_token < 0) return fail(err, "DFlash batch slots: invalid anchor token");
        auto& state = states_[static_cast<size_t>(slot)];
        state.proposal_pending = true;
        state.proposal_anchor_pos = target_pos;
        state.proposal_anchor_token = anchor_token;
        state.offered_count = 0;
        state.accepted_count = 0;
        state.offered_ids.fill(-1);
        state.accepted_mask.fill(0);
        err.clear();
        return true;
    }

    bool set_offered_tokens(int slot, const int32_t* ids, int count,
                            std::string& err) noexcept {
        if (!valid_slot(slot) || ids == nullptr || count < 1 ||
            count > kDFlashBatchMaxDraft) {
            return fail(err, "DFlash batch slots: invalid offered-token list");
        }
        auto& state = states_[static_cast<size_t>(slot)];
        if (!state.active || !state.proposal_pending || state.offered_count != 0) {
            return fail(err, "DFlash batch slots: no open proposal or tokens already published");
        }
        for (int i = 0; i < count; ++i) {
            if (ids[i] < 0) return fail(err, "DFlash batch slots: negative draft token id");
            state.offered_ids[static_cast<size_t>(i)] = ids[i];
        }
        state.offered_count = count;
        err.clear();
        return true;
    }

    bool record_acceptance(int slot, const uint8_t* accepted, int accepted_count,
                           std::string& err) noexcept {
        if (!valid_slot(slot) || accepted_count < 0 ||
            accepted_count > kDFlashBatchMaxDraft) {
            return fail(err, "DFlash batch slots: invalid acceptance count");
        }
        auto& state = states_[static_cast<size_t>(slot)];
        if (!state.active || !state.proposal_pending ||
            accepted_count > state.offered_count || (accepted_count > 0 && accepted == nullptr)) {
            return fail(err, "DFlash batch slots: acceptance does not match an offered proposal");
        }
        for (int i = 0; i < accepted_count; ++i) {
            if (accepted[i] > 1u) return fail(err, "DFlash batch slots: acceptance mask is not boolean");
            state.accepted_mask[static_cast<size_t>(i)] = accepted[i];
            if (i > 0 && accepted[i] != 0u && accepted[i - 1] == 0u) {
                return fail(err, "DFlash batch slots: accepted tokens must form a prefix");
            }
        }
        state.accepted_count = accepted_count;
        state.proposal_pending = false;
        err.clear();
        return true;
    }

    bool begin_prefix_copy(int source_slot, int destination_slot, int64_t prefix_len,
                           DFlashPrefixCopyPlan& plan, std::string& err) noexcept {
        if (!valid_slot(source_slot) || !valid_slot(destination_slot) ||
            source_slot == destination_slot || prefix_len < 0) {
            return fail(err, "DFlash batch slots: invalid prefix-copy slots/length");
        }
        const auto& src = states_[static_cast<size_t>(source_slot)];
        auto& dst = states_[static_cast<size_t>(destination_slot)];
        if (!src.active || !src.draft_kv_valid || src.proposal_pending ||
            src.prefix_copy_pending || prefix_len > src.draft_kv_len ||
            !dst.active || dst.draft_kv_valid || dst.proposal_pending ||
            dst.prefix_copy_pending) {
            return fail(err, "DFlash batch slots: prefix source/destination state is not reusable");
        }
        const int64_t copy_start = std::max<int64_t>(
            src.draft_min_valid_pos,
            prefix_len - static_cast<int64_t>(ring_capacity_));
        const int64_t copy_count = prefix_len - copy_start;
        if (copy_count < 0 || copy_count > ring_capacity_) {
            return fail(err, "DFlash batch slots: prefix copy exceeds ring capacity");
        }
        const int64_t ring_offset = copy_start % ring_capacity_;
        const int64_t first = std::min<int64_t>(copy_count, ring_capacity_ - ring_offset);
        plan = {source_slot, destination_slot, src.generation, dst.generation,
                copy_start, copy_count, ring_offset, first, copy_count - first};
        dst.prefix_copy_pending = true;
        dst.pending_copy = plan;
        err.clear();
        return true;
    }

    bool complete_prefix_copy(const DFlashPrefixCopyPlan& plan, std::string& err) noexcept {
        if (!valid_slot(plan.source_slot) || !valid_slot(plan.destination_slot)) {
            return fail(err, "DFlash batch slots: prefix copy completion has invalid slots");
        }
        const auto& src = states_[static_cast<size_t>(plan.source_slot)];
        auto& dst = states_[static_cast<size_t>(plan.destination_slot)];
        if (!src.active || !src.draft_kv_valid ||
            !dst.active || !dst.prefix_copy_pending ||
            src.generation != plan.source_generation ||
            dst.generation != plan.destination_generation ||
            dst.pending_copy.source_slot != plan.source_slot ||
            dst.pending_copy.absolute_start != plan.absolute_start ||
            dst.pending_copy.token_count != plan.token_count) {
            return fail(err, "DFlash batch slots: stale or mismatched prefix copy completion");
        }
        dst.draft_kv_len = plan.absolute_start + plan.token_count;
        dst.draft_min_valid_pos = plan.absolute_start;
        dst.draft_kv_valid = true;
        dst.prefix_copy_pending = false;
        dst.pending_copy = {};
        err.clear();
        return true;
    }

private:
    bool valid_slot(int slot) const noexcept {
        return slot >= 0 && static_cast<size_t>(slot) < states_.size() &&
               ring_capacity_ > 0 && swa_window_ > 0;
    }

    static bool fail(std::string& err, const char* message) noexcept {
        err = message;
        return false;
    }

    int ring_capacity_ = 0;
    int swa_window_ = 0;
    std::vector<DFlashBatchSlotState> states_;
};

} // namespace strata::glimmer
