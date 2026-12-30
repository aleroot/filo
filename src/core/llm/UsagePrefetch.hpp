#pragma once
#include "protocols/RateLimitInfo.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

namespace core::llm {

/// An account quota reading taken while the model generates.
///
/// The quota is shown after the reply, and an expired reading costs a round
/// trip; started with the request, it never delays the turn. Every attempt
/// starts its own, so it describes the reply it accompanies. The worker is
/// detached and reports through a promise: dropping a reading never blocks, so
/// a cancelled or failed request does not wait for the usage endpoint.
class UsagePrefetch {
public:
    using Reading = std::optional<protocols::RateLimitInfo>;

    /// Drops any earlier reading and runs @p read in the background. @p read
    /// must own everything it uses.
    template <class Read>
    void start(Read read) {
        reading_ = {};
        try {
            auto promise = std::make_shared<std::promise<Reading>>();
            auto future = promise->get_future();
            std::thread(core::utils::DetachedWorkTracker::track(
                [promise, read = std::move(read)]() mutable {
                try {
                    promise->set_value(read());
                } catch (...) {
                    promise->set_exception(std::current_exception());
                }
            })).detach();
            reading_ = std::move(future);
        } catch (...) { /* take() reads it instead. */ }
    }

    void drop() { reading_ = {}; }

    /// The reading in progress, or @p read's when none was started. Unknown
    /// when reading throws: usage is best-effort and must not fail generation.
    template <class Read>
    [[nodiscard]] Reading take(Read&& read) noexcept {
        try {
            return reading_.valid() ? reading_.get() : read();
        } catch (...) {
            return std::nullopt;
        }
    }

private:
    std::future<Reading> reading_;
};

} // namespace core::llm
