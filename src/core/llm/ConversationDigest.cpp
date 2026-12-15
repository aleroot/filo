#include "ConversationDigest.hpp"

#include "../utils/Xxh64.hpp"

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

/// One field of a message. The whole history, images included, is digested
/// several times a step, so a field's bytes are read by XXH64 (its length
/// is part of that hash) and only the 8-byte result is folded in.
void mix_field(std::uint64_t& hash, std::string_view bytes) noexcept {
    const std::uint64_t field = core::utils::xxh64(bytes);
    mix(hash, std::string_view(reinterpret_cast<const char*>(&field), sizeof(field)));
}

[[nodiscard]] std::string_view trimmed(std::string_view text) noexcept {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

} // namespace

std::uint64_t message_digest(const Message& message) noexcept {
    std::uint64_t hash = kOffset;
    mix_field(hash, message.role);
    mix_field(hash, message.content);
    mix_field(hash, message.name);
    mix_field(hash, message.tool_call_id);
    mix_field(hash, message.reasoning_content);
    mix_field(hash, message.reasoning_protocol);
    mix_count(hash, message.tool_calls.size());
    for (const auto& call : message.tool_calls) {
        mix_field(hash, call.id);
        mix_field(hash, call.type);
        mix_field(hash, call.function.name);
        mix_field(hash, call.function.arguments);
    }
    mix_count(hash, message.continuation_items.size());
    for (const auto& item : message.continuation_items) {
        mix_field(hash, item.provider);
        mix_field(hash, item.kind);
        mix_field(hash, item.payload);
    }
    mix_count(hash, message.content_parts.size());
    for (const auto& part : message.content_parts) {
        mix(hash, std::string_view(reinterpret_cast<const char*>(&part.type), sizeof(part.type)));
        mix_field(hash, part.text);
        mix_field(hash, part.url);
        mix_field(hash, part.media_id);
        mix_field(hash, part.media_file());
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
