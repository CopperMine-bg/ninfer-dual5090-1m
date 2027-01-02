#pragma once

#include "ninfer/observability/snapshot.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime {

// Count only work done by this request. A retained anchor can save part
// of that work without preserving the live endpoint.
inline void record_cancelled_prefill(RuntimeStats& stats, std::uint64_t computed, bool salvaged) {
    ++stats.cancelled_prefills;
    stats.cancelled_prefill_computed_tokens += computed;
    if (salvaged) { ++stats.cancelled_prefills_salvaged; }
}

struct PrefillPriority {
    std::size_t remaining;
    std::uint64_t tie; // admission ID or lane, as specified by the scheduler
    std::uint32_t skips = 0;
    bool owns_media = false;

    [[nodiscard]] static constexpr PrefillPriority prompt(
        std::size_t count, std::size_t processed, std::uint64_t id,
        std::uint32_t age = 0, bool media = false) noexcept {
        return {count - std::min(count, processed), id, age, media};
    }

    [[nodiscard]] constexpr bool operator<(const PrefillPriority& other) const noexcept {
        if (owns_media != other.owns_media) { return owns_media; }
        if (skips >= kPrefillMaxSkip || other.skips >= kPrefillMaxSkip) {
            if (skips != other.skips) { return skips > other.skips; }
        } else if (remaining != other.remaining) {
            return remaining < other.remaining;
        }
        return tie < other.tie;
    }
};

// A prompt with more chunks than this to compute is a long one (waits_for_turn).
inline constexpr std::uint32_t kLongPromptChunks = 4;

// What a queued request could start from, as of the slots' and the store's state `epoch`: the
// longest prefix they keep of its prompt, and the longest one a running prompt shares with it.
struct WaitingPrefix {
    std::uint64_t epoch  = UINT64_MAX;
    std::uint32_t kept   = 0;
    std::uint32_t shared = 0;
};

// Whether a queued prompt of `tokens` leaves a free slot to the requests behind it: a long one
// whose turn to compute has not come. Prompt steps go to the shortest remaining prompt, so in the
// slot it would start no sooner, and it would keep short requests out. `running` holds the tokens
// each running prompt has left. One with at most `step` tokens, its last step, holds nothing back,
// since other prompts may share that pass. A prompt that shares more than a chunk of tokens with a
// running one, which nothing keeps yet, takes the slot too: the two then plan the state
// they part from. `prefix()` returns the request's WaitingPrefix, asked for only where it decides.
template <class Prefix>
[[nodiscard]] bool waits_for_turn(std::span<const std::size_t> running, std::size_t tokens,
                                  std::uint32_t chunk, std::uint32_t step, Prefix&& prefix) {
    chunk = std::max(chunk, 1U);
    step  = std::max(step, chunk);
    const auto waits = [&](std::size_t left) {
        return left > std::uint64_t{kLongPromptChunks} * chunk &&
               std::any_of(running.begin(), running.end(),
                           [&](std::size_t other) { return other > step && other <= left; });
    };
    if (!waits(tokens)) { return false; }
    const WaitingPrefix start = prefix();
    return waits(tokens - std::min<std::size_t>(start.kept, tokens)) &&
           start.shared <= std::uint64_t{start.kept} + chunk;
}

// A queued request stops waiting for its turn when it is cancelled, and once half its time in the
// queue has passed, so that it does not expire there beside a free slot.
template <class Request, class TimePoint>
[[nodiscard]] bool may_wait_for_turn(const Request& r, TimePoint now) noexcept {
    return !r.cancelled.load(std::memory_order_acquire) &&
           now - r.submitted < (r.deadline - r.submitted) / 2;
}

// The tokens each running prompt of `slots` has left.
template <class Slots>
[[nodiscard]] std::vector<std::size_t> running_prompts(const Slots& slots) {
    std::vector<std::size_t> left;
    for (const auto& slot : slots) {
        if (const auto& r = slot.request; r && !r->decoding) {
            left.push_back(r->prompt_tokens.size() -
                           std::min<std::size_t>(r->prefilled, r->prompt_tokens.size()));
        }
    }
    return left;
}

// The chunks of a prompt step over pipeline stages while other requests generate, whose next token
// waits for the step's end. Two stages take three stage times for two chunks, where one chunk a
// step would take four.
inline constexpr std::uint32_t kSharedStepChunks = 2;

// Charge the actual work of a step. Only the single-chunk scheduler caps its unit.
[[nodiscard]] constexpr std::uint32_t prefill_delay(std::uint32_t rounds,
                                                    std::uint32_t chunk_tokens,
                                                    std::uint32_t unit_tokens) noexcept {
    const std::uint64_t chunk = std::max(chunk_tokens, 1U);
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(
        1, (std::uint64_t(rounds) * unit_tokens + chunk - 1) / chunk));
}

} // namespace ninfer::runtime
