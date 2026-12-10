#include "ResponseItemIds.hpp"

#include "core/utils/Crypto.hpp"

#include <simdjson.h>

#include <array>
#include <format>
#include <functional>
#include <unordered_map>
#include <utility>

namespace core::llm::protocols {
namespace {

constexpr std::array<std::pair<std::string_view, std::string_view>, 12> kPrefixes{{
    {"additional_tools", "at"},
    {"message", "msg"},
    {"reasoning", "rs"},
    {"function_call", "fc"},
    {"function_call_output", "fco"},
    {"custom_tool_call", "ctc"},
    {"custom_tool_call_output", "ctco"},
    {"local_shell_call", "lsh"},
    {"web_search_call", "ws"},
    {"image_generation_call", "ig"},
    {"compaction", "cmp"},
    {"compaction_summary", "cmp"},
}};

/// An RFC 9562 version 8 uuid over the first 16 bytes of SHA-256(@p name).
[[nodiscard]] std::string name_uuid(std::string_view name) {
    auto digest = core::utils::crypto::sha256(name);
    digest[6] = static_cast<std::uint8_t>((digest[6] & 0x0F) | 0x80);
    digest[8] = static_cast<std::uint8_t>((digest[8] & 0x3F) | 0x80);
    std::string out;
    out.reserve(36);
    for (std::size_t i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) out += '-';
        out += std::format("{:02x}", digest[i]);
    }
    return out;
}

} // namespace

std::string without_assigned_id(std::string_view item) {
    // assign_missing_item_ids writes the id as the object's first member.
    constexpr std::string_view kOpen = R"({"id":")";
    if (!item.starts_with(kOpen)) return std::string(item);
    const auto close = item.find('"', kOpen.size());
    if (close == std::string_view::npos) return std::string(item);
    const auto id = item.substr(kOpen.size(), close - kOpen.size());
    const auto underscore = id.find('_');
    // Only an id of the generated shape: `<prefix>_<uuid>`.
    if (underscore == std::string_view::npos || id.size() - underscore - 1 != 36) return std::string(item);
    std::size_t rest = close + 1;
    if (rest < item.size() && item[rest] == ',') ++rest;
    return "{" + std::string(item.substr(rest));
}

std::string_view response_item_id_prefix(std::string_view type) noexcept {
    for (const auto& [item_type, prefix] : kPrefixes) {
        if (item_type == type) return prefix;
    }
    return {};
}

void assign_missing_item_ids(std::vector<std::string>& items, std::string_view scope) {
    simdjson::dom::parser parser;
    // Keyed by hash: two different items that collide only share a count.
    std::unordered_map<std::size_t, std::size_t> seen;
    for (auto& item : items) {
        simdjson::dom::object object;
        const simdjson::padded_string padded(item);
        if (parser.parse(padded).get(object) != simdjson::SUCCESS) continue;
        if (std::string_view id; object["id"].get(id) == simdjson::SUCCESS && !id.empty()) continue;
        std::string_view type;
        if (object["type"].get(type) != simdjson::SUCCESS) continue;
        const auto prefix = response_item_id_prefix(type);
        if (prefix.empty() || !item.starts_with('{')) continue;
        const std::size_t occurrence = seen[std::hash<std::string>{}(item)]++;
        const std::string id = std::string(prefix) + '_'
            + name_uuid(std::format("{}\x1f{}\x1f{}", scope, item, occurrence));
        item.insert(1, std::format(R"("id":"{}"{})", id, item.size() > 2 ? "," : ""));
    }
}

} // namespace core::llm::protocols
