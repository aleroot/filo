#pragma once

#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

namespace tui {

/// Bounded, thread-safe error history owned by one runtime (or by the app for
/// genuinely global errors). Logging threads never need the UI mutex.
class ErrorInbox {
public:
    void push(std::string line) {
        std::lock_guard lock(mutex_);
        if (lines_.size() == kMaxLines) lines_.erase(lines_.begin());
        lines_.push_back(std::move(line));
    }

    [[nodiscard]] std::vector<std::string> snapshot() const {
        std::lock_guard lock(mutex_);
        return lines_;
    }

    [[nodiscard]] bool empty() const {
        std::lock_guard lock(mutex_);
        return lines_.empty();
    }

    void clear() noexcept {
        std::lock_guard lock(mutex_);
        lines_.clear();
    }

private:
    static constexpr std::size_t kMaxLines = 20;
    mutable std::mutex mutex_;
    std::vector<std::string> lines_;
};

} // namespace tui
