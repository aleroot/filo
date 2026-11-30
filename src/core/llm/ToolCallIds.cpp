#include "ToolCallIds.hpp"

#include <cstdint>

namespace core::llm {
namespace {

[[nodiscard]] std::uint64_t fnv1a64(std::string_view text, std::uint64_t seed) noexcept {
    std::uint64_t hash = seed;
    for (const unsigned char byte : text) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] bool is_alnum(char ch) noexcept {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
}

} // namespace

bool ToolIdFormat::accepts(std::string_view id) const noexcept {
    if (exact_length != 0 && id.size() != exact_length) return false;
    if (max_length != 0 && id.size() > max_length) return false;
    for (const char ch : id) {
        if (alphanumeric && !is_alnum(ch)) return false;
        if (identifier && !is_alnum(ch) && ch != '_' && ch != '-') return false;
    }
    return true;
}

std::string conform_tool_id(std::string_view id, const ToolIdFormat& format) {
    if (id.empty() || format.accepts(id)) return std::string(id);

    const std::uint64_t high = fnv1a64(id, 14695981039346656037ULL);
    const std::uint64_t low = fnv1a64(id, high ^ 0x9e3779b97f4a7c15ULL);
    if (format.exact_length != 0) {
        // One base62 digit per round: alphanumeric whatever length a
        // provider asks for (Mistral: 9).
        static constexpr std::string_view kAlphabet =
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        std::string out;
        std::uint64_t state = high;
        while (out.size() < format.exact_length) {
            state = fnv1a64(id, state ^ low ^ out.size());
            out.push_back(kAlphabet[state % kAlphabet.size()]);
        }
        return out;
    }
    std::string out = format.alphanumeric ? "call" : "call_";
    static constexpr std::string_view kHex = "0123456789abcdef";
    for (const std::uint64_t word : {high, low}) {
        for (int shift = 60; shift >= 0; shift -= 4) out.push_back(kHex[(word >> shift) & 0xF]);
    }
    if (format.max_length != 0 && out.size() > format.max_length) out.resize(format.max_length);
    return out;
}

std::size_t conform_tool_ids(std::vector<Message>& messages, const ToolIdFormat& format) {
    if (format.unrestricted()) return 0;
    std::size_t rewritten = 0;
    const auto conform = [&](std::string& id) {
        if (id.empty() || format.accepts(id)) return;
        id = conform_tool_id(id, format);
        ++rewritten;
    };
    for (auto& message : messages) {
        for (auto& call : message.tool_calls) conform(call.id);
        conform(message.tool_call_id);
    }
    return rewritten;
}

} // namespace core::llm
