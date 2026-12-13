#pragma once

#include "Models.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

/// Digests of the conversation a request carries, so state anchored at one
/// request (a server-side response chain, a measured prompt size) can tell
/// whether a later request still extends the same conversation. Any provider
/// may have served the turns in between, and the history may have been
/// compacted or rewound while another provider was active: only the bytes
/// decide, never a reset someone had to remember.
///
/// System messages are skipped: Filo rewrites the system prompt every step
/// (task and session state), and every request resends it whole.
namespace core::llm::conversation {

/// Digest of one message as a request carries it.
[[nodiscard]] std::uint64_t message_digest(const Message& message) noexcept;

/// Digest of a reply: the text and tool calls of the assistant messages in
/// @p messages. Whitespace at the ends of the text is ignored, so streamed
/// text and the message the agent stored from it agree.
[[nodiscard]] std::uint64_t reply_digest(std::span<const Message> messages) noexcept;

/// Number of non-system messages in @p messages.
[[nodiscard]] std::size_t turn_count(std::span<const Message> messages) noexcept;

/// The last non-system message of @p messages, or nullptr when there is none:
/// the message an anchor of @p messages sits on.
[[nodiscard]] Message* last_message(std::span<Message> messages) noexcept;

/// Digest of the first @p count non-system messages; nullopt when there are
/// fewer than @p count.
[[nodiscard]] std::optional<std::uint64_t> prefix_digest(
    std::span<const Message> messages, std::size_t count) noexcept;

/// Where a conversation stood when a request was sent.
struct Anchor {
    std::size_t turns = 0;      ///< Non-system messages the request carried.
    std::uint64_t digest = 0;   ///< prefix_digest of those messages.

    [[nodiscard]] static Anchor of(std::span<const Message> messages) noexcept;

    /// True when @p messages begin with exactly the anchored messages.
    [[nodiscard]] bool extended_by(std::span<const Message> messages) const noexcept;

    friend bool operator==(const Anchor&, const Anchor&) = default;
};

} // namespace core::llm::conversation
