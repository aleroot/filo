#include "LoopBreaker.hpp"

#include <optional>
#include <utility>

namespace core::agent {

void LoopBreaker::set_on_break(std::function<void(int rounds)> on_break) {
    state_.with_lock([&](State& state) { state.on_break = std::move(on_break); });
}

void LoopBreaker::reset() {
    state_.with_lock([](State& state) { state.failed_rounds = 0; });
}

bool LoopBreaker::trips(const ToolBatchTally& tally) {
    struct Tripped {
        int rounds;
        std::function<void(int)> on_break;
    };
    const auto tripped = state_.with_lock([&](State& state) -> std::optional<Tripped> {
        if (tally.all_failed()) {
            ++state.failed_rounds;
        } else if (tally.counted > 0) {
            state.failed_rounds = 0;
        }
        if (state.failed_rounds < kThreshold) return std::nullopt;
        return Tripped{std::exchange(state.failed_rounds, 0), state.on_break};
    });
    if (!tripped) return false;
    // Told outside the lock: the host may reset the breaker in reply.
    if (tripped->on_break) tripped->on_break(tripped->rounds);
    return true;
}

} // namespace core::agent
