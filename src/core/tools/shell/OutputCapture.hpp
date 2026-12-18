#pragma once

#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <string_view>

namespace core::tools::detail {

/**
 * The output of one shell command, bounded: all of it up to `max_bytes`, past
 * that its first `max_bytes - tail_bytes` bytes and its last `tail_bytes`,
 * because the error that explains a failure is printed last. Also finds the
 * session's sentinel line in the newest output.
 */
class OutputCapture {
public:
    /// A complete sentinel line in active(): where it starts, and its newline.
    struct Sentinel {
        std::size_t start = 0;
        std::size_t end = 0;
    };

    /// @param runaway_bytes Output past `max_bytes` after which the command
    ///                      counts as runaway (see runaway()).
    OutputCapture(std::size_t max_bytes, std::size_t tail_bytes, std::size_t runaway_bytes)
        : max_bytes_(max_bytes), tail_bytes_(tail_bytes), runaway_bytes_(runaway_bytes) {
        head_.reserve(max_bytes_);
    }

    void append(std::string_view chunk) {
        received_ += chunk.size();
        if (!overflow_) {
            if (head_.size() + chunk.size() <= max_bytes_) {
                head_.append(chunk);
                return;
            }
            overflow_ = true;
            // The head ends where the cap leaves room for the tail, or earlier
            // where text not yet searched for the sentinel starts: a sentinel
            // beginning there must be found whole in the tail. The session
            // searches after every read, so that is a prefix's length at most.
            const std::size_t split = std::min(max_bytes_ - tail_bytes_, scan_from_);
            tail_.reserve(2 * tail_bytes_ + chunk.size());
            tail_.assign(head_, split);
            head_.resize(split);
            scan_from_ = 0;
        }
        tail_.append(chunk);
        // Trimmed in batches: dropping the front at every read would move
        // the whole tail each time.
        if (tail_.size() > 2 * tail_bytes_) drop_tail_front(tail_.size() - tail_bytes_);
    }

    /// The sentinel line once it is complete. A partial one is searched
    /// again after the next read; text before it never is.
    [[nodiscard]] std::optional<Sentinel> find(std::string_view prefix) {
        const std::string& text = active();
        const auto start = text.find(prefix, scan_from_);
        if (start == std::string::npos) {
            if (text.size() >= prefix.size()) scan_from_ = text.size() - prefix.size() + 1;
            return std::nullopt;
        }
        const auto end = text.find('\n', start + prefix.size());
        if (end == std::string::npos) {
            scan_from_ = start;
            return std::nullopt;
        }
        return Sentinel{start, end};
    }

    /// The buffer the newest output is in.
    [[nodiscard]] std::string& active() noexcept { return overflow_ ? tail_ : head_; }

    /// True once the command wrote more than `runaway_bytes` past the cap.
    [[nodiscard]] bool runaway() const noexcept {
        return received_ > max_bytes_ + runaway_bytes_;
    }

    /// The kept output, with the omission marked where it happened. The
    /// marker starts with "[OUTPUT TRUNCATED AT", which the TUI looks for.
    [[nodiscard]] std::string take() {
        if (!overflow_) return std::move(head_);
        if (tail_.size() > tail_bytes_) drop_tail_front(tail_.size() - tail_bytes_);
        // Start the tail on a whole line when one begins close by.
        const auto newline = tail_.find('\n');
        if (newline != std::string::npos && newline < kLineSearchBytes) drop_tail_front(newline + 1);
        std::string out = std::move(head_);
        out += std::format(
            "\n... [OUTPUT TRUNCATED AT {}: {} bytes omitted; the last {} bytes follow] ...\n",
            cap_label(), omitted_, tail_.size());
        out += tail_;
        return out;
    }

private:
    static constexpr std::size_t kLineSearchBytes = 4096;
    static constexpr std::size_t kMiB = 1024 * 1024;

    [[nodiscard]] std::string cap_label() const {
        return max_bytes_ % kMiB == 0 ? std::format("{}MB", max_bytes_ / kMiB)
                                      : std::format("{} bytes", max_bytes_);
    }

    void drop_tail_front(std::size_t bytes) {
        tail_.erase(0, bytes);
        omitted_ += bytes;
        scan_from_ = scan_from_ > bytes ? scan_from_ - bytes : 0;
    }

    std::size_t max_bytes_;
    std::size_t tail_bytes_;
    std::size_t runaway_bytes_;
    std::string head_;
    std::string tail_;
    std::size_t received_ = 0;
    std::size_t omitted_ = 0;
    std::size_t scan_from_ = 0;
    bool overflow_ = false;
};

} // namespace core::tools::detail
