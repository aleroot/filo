#pragma once

/**
 * @file MediaWindow.hpp
 * @brief Which media of a growing conversation still fit one request.
 *
 * Providers bound the media of a request, so the oldest give way. Taking one
 * out rewrites its message, and the provider's prompt cache is lost from there
 * on. Making room for one image at a time would lose it with every new image,
 * so a full window is emptied down to half: the next ones then only append.
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace core::llm {

/// Media that stay or go together: one part, or all of one message.
struct MediaItem {
    /// Assistant messages before it. The model has yet to see the media of the
    /// last step, so they go only when they alone exceed the limits.
    std::size_t step = 0;
    std::size_t count = 1;
    std::uintmax_t bytes = 0;
    /// It takes room but cannot be left out: the others give way to it. Listed
    /// in its place rather than taken off the limits, which would judge every
    /// earlier item anew.
    bool fixed = false;
};

struct MediaLimits {
    std::size_t count = std::numeric_limits<std::size_t>::max();
    std::uintmax_t bytes = std::numeric_limits<std::uintmax_t>::max();
};

/// Index of the oldest of @p items, in conversation order, that a request
/// keeps, along with every fixed one; items.size() when even the newest does
/// not fit. What an item decides
/// depends only on those before it, so a conversation that grows without
/// overflowing keeps the same ones.
[[nodiscard]] constexpr std::size_t first_media_kept(std::span<const MediaItem> items,
                                                     const MediaLimits limits) noexcept {
    std::size_t first = 0;
    std::size_t count = 0;
    std::uintmax_t bytes = 0;
    const auto exceeds = [&](const MediaLimits& bound) {
        return count > bound.count || bytes > bound.bytes;
    };
    const MediaLimits half{.count = limits.count / 2, .bytes = limits.bytes / 2};
    for (std::size_t newest = 0; newest < items.size(); ++newest) {
        count += items[newest].count;
        bytes += items[newest].bytes;
        if (!exceeds(limits)) continue;
        while (first <= newest
               && exceeds(items[first].step == items[newest].step ? limits : half)) {
            if (!items[first].fixed) {
                count -= items[first].count;
                bytes -= items[first].bytes;
            }
            ++first;
        }
    }
    return first;
}

} // namespace core::llm
