#pragma once

// Slot-fairness policy for continuous-batch admission (pure host logic, no CUDA).
//
// Problem (27-28.12 windows, journalctl attempt9/10): the serve line protocol runs a
// single-threaded loop. While batch slots are active the loop alternates between
// batch_step (decode) and newly arrived BGEN lines, but batch_admit runs the ENTIRE
// prompt prefill synchronously in kMaxChunk-token chunks before returning. One worker
// prompt of 83k-168k tokens therefore blocks every decode step for the whole prefill
// (hundreds of chunks, minutes of wall time): the other active slots emit 0.0 tok/s,
// their clients time out (HTTP 000), and the serve liveness gate fails.
//
// Design (opt-in; the defaults keep the historical synchronous path bit-identical):
//
//  - max_prompt_tokens: reject a prompt longer than this at admission time with a
//    clear error, instead of letting one pathological request pressure the KV pool
//    and host RAM. 0 = unlimited (default).
//
//  - interleave_chunks: after every this-many prefill chunks, admission invokes a
//    caller-provided yield hook so the engine can run decode steps for the OTHER
//    active slots. Chunks stay contiguous within a slice, so the prefill itself is
//    unchanged; only the scheduling between chunks changes. 0 = never yield
//    (default). A sensible value bounds decode latency: chunks_per_slice * kMaxChunk
//    tokens of prefill per yield (e.g. 8 chunks * 256 = 2048 tokens).
//
// No explicit admission queue is needed: the line protocol serializes admissions on
// one thread and pending input lines accumulate in the pipe buffer, which already
// acts as a FIFO queue. Round-robin accounting across concurrent admissions would
// therefore be dead code; the fairness win comes from the yield hook.
//
// The policy core below is pure host logic and is unit-tested in
// engine/tests/glimmer_runtime_flags_test.cpp.

#include <cstddef>
#include <functional>

namespace strata {
namespace glimmer {

struct AdmissionPolicy {
    // Reject prompts longer than this many tokens (0 = unlimited, default).
    std::size_t max_prompt_tokens = 0;
    // Yield to the hook after every this-many prefill chunks (0 = never, default).
    std::size_t interleave_chunks = 0;

    bool length_cap_enabled() const { return max_prompt_tokens > 0; }
    bool interleaving_enabled() const { return interleave_chunks > 0; }

    // True when a prompt of n_prompt_tokens must be rejected at admission time.
    bool rejects(std::size_t n_prompt_tokens) const {
        return max_prompt_tokens > 0 && n_prompt_tokens > max_prompt_tokens;
    }

    // True when the chunk counter (1-based count of chunks run so far in the
    // current admission) has reached a yield point. Pure arithmetic so the
    // scheduling decision is unit-testable without an engine.
    bool should_yield(std::size_t chunks_run) const {
        return interleave_chunks > 0 && chunks_run > 0 &&
               (chunks_run % interleave_chunks) == 0;
    }
};

// Yield hook invoked between prefill chunks. The argument is the slot being
// admitted; the hook typically runs decode steps for the other active slots.
// Default (empty) means no yielding, matching the historical behavior.
using AdmitYieldHook = std::function<void(int)>;

} // namespace glimmer
} // namespace strata