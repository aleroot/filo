#include "ConversationDigest.hpp"

#include <string_view>

namespace core::llm::conversation {
namespace {

constexpr std::uint64_t kOffset = 14695981039346656037ULL;
constexpr std::uint64_t kPrime = 1099511628211ULL;

void mix(std::uint64_t& hash, std::string_view bytes) noexcept {
    for (const unsigned char byte : bytes) {
        hash ^= byte;
        hash *= kPrime;
    }
    // Length-terminated, so ("ab","c") and ("a","bc") differ.
    for (std::size_t length = bytes.size(), i = 0; i < sizeof(length); ++i) {
        hash ^= static_cast<unsigned char>(length >> (i * 8));
        hash *= kPrime;
    }
}

/// Counts delimit collections, so items cannot move between them unseen.
void mix_count(std::uint64_t& hash, std::size_t count) noexcept {
    mix(hash, std::string_view(reinterpret_cast<const char*>(&count), sizeof(count)));
}

[[nodiscard]] std::string_view trimmed(std::string_view text) noexcept {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

} // namespace

std::uint64_t message_digest(const Message& message) noexcept {
    std::uint64_t hash = kOffset;
    mix(hash, message.role);
    mix(hash, message.content);
    mix(hash, message.name);
    mix(hash, message.tool_call_id);
    mix(hash, message.reasoning_content);
    mix(hash, message.reasoning_protocol);
    mix_count(hash, message.tool_calls.size());
    for (const auto& call : message.tool_calls) {
        mix(hash, call.id);
        mix(hash, call.type);
        mix(hash, call.function.name);
        mix(hash, call.function.arguments);
    }
    mix_count(hash, message.continuation_items.size());
    for (const auto& item : message.continuation_items) {
        mix(hash, item.provider);
        mix(hash, item.kind);
        mix(hash, item.payload);
    }
    mix_count(hash, message.content_parts.size());
    for (const auto& part : message.content_parts) {
        mix(hash, std::string_view(reinterpret_cast<const char*>(&part.type), sizeof(part.type)));
        mix(hash, part.text);
        mix(hash, part.url);
        mix(hash, part.media_id);
        mix(hash, part.media_file());
    }
    return hash;
}

std::uint64_t reply_digest(std::span<const Message> messages) noexcept {
    std::uint64_t hash = kOffset;
    for (const auto& message : messages) {
        if (message.role != "assistant") continue;
        mix(hash, trimmed(message.content));
        for (const auto& call : message.tool_calls) {
            mix(hash, call.id);
            mix(hash, call.function.name);
            mix(hash, call.function.arguments);
        }
    }
    return hash;
}

std::size_t turn_count(std::span<const Message> messages) noexcept {
    std::size_t count = 0;
    for (const auto& message : messages) {
        if (message.role != "system") ++count;
    }
    return count;
}

Message* last_message(std::span<Message> messages) noexcept {
    for (auto index = messages.size(); index > 0; --index) {
        if (messages[index - 1].role != "system") return &messages[index - 1];
    }
    return nullptr;
}

std::optional<std::uint64_t> prefix_digest(
    std::span<const Message> messages, std::size_t count) noexcept {
    std::uint64_t hash = kOffset;
    std::size_t seen = 0;
    for (const auto& message : messages) {
        if (seen == count) break;
        if (message.role == "system") continue;
        const std::uint64_t digest = message_digest(message);
        mix(hash, std::string_view(reinterpret_cast<const char*>(&digest), sizeof(digest)));
        ++seen;
    }
    if (seen < count) return std::nullopt;
    return hash;
}

Anchor Anchor::of(std::span<const Message> messages) noexcept {
    const std::size_t turns = turn_count(messages);
    return Anchor{.turns = turns, .digest = prefix_digest(messages, turns).value_or(0)};
}

bool Anchor::extended_by(std::span<const Message> messages) const noexcept {
    const auto digest = prefix_digest(messages, turns);
    return digest.has_value() && *digest == this->digest;
}

} // namespace core::llm::conversation
