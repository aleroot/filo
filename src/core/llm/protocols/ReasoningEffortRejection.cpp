#include "ReasoningEffortRejection.hpp"

#include "../../utils/StringUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <regex>
#include <tuple>
#include <utility>
#include <vector>

namespace core::llm::protocols {

namespace {

/// Every effort an OpenAI-style endpoint names, weakest first.
constexpr std::array<std::string_view, 7> kEffortLadder{
    "none", "minimal", "low", "medium", "high", "xhigh", "max"};

[[nodiscard]] std::optional<std::size_t> rank_of(std::string_view effort) {
    const auto it = std::ranges::find(kEffortLadder, effort);
    if (it == kEffortLadder.end()) return std::nullopt;
    return static_cast<std::size_t>(it - kEffortLadder.begin());
}

[[nodiscard]] bool names_effort_field(std::string_view text) {
    static const std::regex field(R"(reasoning[._ ]?effort)", std::regex::icase);
    return std::regex_search(text.begin(), text.end(), field);
}

/// Where the message's last "supported values" (or "valid levels",
/// "one of", ...) list starts and its marker ends; npos for both without one.
[[nodiscard]] std::pair<std::size_t, std::size_t> supported_list(const std::string& message) {
    static const std::regex marker(
        R"((?:supported|valid|allowed|accepted) (?:values|levels|efforts)|one of)", std::regex::icase);
    std::pair<std::size_t, std::size_t> found{std::string::npos, std::string::npos};
    for (auto it = std::sregex_iterator(message.begin(), message.end(), marker); it != std::sregex_iterator(); ++it) {
        found = {static_cast<std::size_t>(it->position()), static_cast<std::size_t>(it->position() + it->length())};
    }
    return found;
}

/// Whether the error refuses the field's value, not its use: a code the
/// OpenAI API gives a bad value, or a message that says so.
[[nodiscard]] bool refuses_value(std::string_view code, const std::string& message) {
    if (code == "unsupported_value" || code == "invalid_value") return true;
    static const std::regex verdict(R"(not supported|unsupported|invalid value|not a valid|must be one of)");
    return std::regex_search(message, verdict);
}

/// @p text up to its first sentence or clause end.
[[nodiscard]] std::string first_clause(const std::string& text) {
    return text.substr(0, text.find_first_of(".;\n"));
}

/// The first quoted ladder value in @p text.
[[nodiscard]] std::string quoted_effort(const std::string& text) {
    static const std::regex quoted(R"(['"`]([a-z]+)['"`])");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), quoted); it != std::sregex_iterator(); ++it) {
        if (rank_of((*it)[1].str())) return (*it)[1].str();
    }
    return {};
}

/// The ladder values in @p list, weakest first.
[[nodiscard]] std::vector<std::size_t> listed_efforts(const std::string& list) {
    static const std::regex word(R"([a-z]+)");
    std::vector<std::size_t> ranks;
    for (auto it = std::sregex_iterator(list.begin(), list.end(), word); it != std::sregex_iterator(); ++it) {
        if (const auto rank = rank_of(it->str()); rank && std::ranges::find(ranks, *rank) == ranks.end()) {
            ranks.push_back(*rank);
        }
    }
    std::ranges::sort(ranks);
    return ranks;
}

} // namespace

std::optional<ReasoningEffortRejection> parse_reasoning_effort_rejection(
    int status_code, std::string_view body, std::string_view sent) {
    if (status_code != 400 && status_code != 422) return std::nullopt;
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    const simdjson::padded_string padded(body);
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) return std::nullopt;
    simdjson::dom::element error = doc;
    std::ignore = doc["error"].get(error);
    std::string_view param;
    std::string_view message_view;
    std::ignore = error["param"].get(param);
    std::ignore = error["message"].get(message_view);
    // A named parameter is authoritative; the message only speaks for an
    // error that names none.
    if (!param.empty() ? !names_effort_field(param) : !names_effort_field(message_view)) return std::nullopt;
    std::string_view code;
    std::ignore = error["code"].get(code);
    const std::string message = core::utils::str::to_lower_ascii_copy(message_view);
    if (!refuses_value(code, message)) return std::nullopt;

    const auto [list_start, list_end] = supported_list(message);
    const std::string before_list = message.substr(0, list_start);
    // The value sent is the refused one; a caller that does not know it
    // takes the one the message quotes before its supported list.
    ReasoningEffortRejection rejection{
        .rejected = sent.empty() ? quoted_effort(before_list) : std::string(sent)};
    if (rejection.rejected.empty()) return std::nullopt;

    const auto listed = list_end == std::string::npos
        ? std::vector<std::size_t>{} : listed_efforts(first_clause(message.substr(list_end)));
    const auto rejected_rank = rank_of(rejection.rejected);
    std::optional<std::size_t> pick;
    for (const auto rank : listed) {
        if (rejected_rank && rank >= *rejected_rank) break;
        pick = rank;
    }
    if (!pick && !listed.empty() && listed.front() != rejected_rank) pick = listed.front();
    if (pick) rejection.replacement = std::string(kEffortLadder[*pick]);
    return rejection;
}

} // namespace core::llm::protocols
