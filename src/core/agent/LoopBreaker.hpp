#pragma once

/**
 * @file LoopBreaker.hpp
 * @brief Stops a turn whose tool batches keep failing.
 */

#include "ToolBatch.hpp"
#include "../utils/Synchronized.hpp"

#include <functional>

namespace core::agent {

/// Counts tool batches whose every call failed, in a row. Once kThreshold
/// such batches ran, the turn is stuck: the host is told and the count starts
/// over. Any batch with a call that worked, and any new prompt, resets it.
class LoopBreaker {
public:
    static constexpr int kThreshold = 3;

    /// Told how many failed batches in a row tripped the breaker.
    void set_on_break(std::function<void(int rounds)> on_break);
    void reset();

    /// Counts @p tally. True, once the host has been told, when it tripped.
    [[nodiscard]] bool trips(const ToolBatchTally& tally);

private:
    struct State {
        int failed_rounds = 0;
        std::function<void(int)> on_break;
    };
    core::utils::Synchronized<State> state_;
};

} // namespace core::agent
