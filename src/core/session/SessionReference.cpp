#include "SessionReference.hpp"

#include "SessionId.hpp"
#include "../utils/AsciiUtils.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <charconv>

namespace core::session {

namespace {

namespace ascii = core::utils::ascii;

[[nodiscard]] constexpr bool is_digit(char ch) noexcept {
    return ascii::is_digit(static_cast<unsigned char>(ch));
}

[[nodiscard]] bool names_a_session_id(std::string_view name) {
    return is_session_id(name);
}

/// Ids are matched lowercased; a quoted name is matched as written.
void normalize(core::context::PromptReferenceToken& token) {
    if (!token.quoted) token.target = core::utils::str::to_lower_ascii_copy(token.target);
}

} // namespace

std::optional<ActiveSessionReference> find_active_session_reference(std::string_view input,
                                                                    std::size_t cursor) {
    return core::context::find_active_prompt_reference(input, cursor, kSessionReferenceSigil);
}

SessionReferenceCompletion apply_session_reference_completion(
    std::string_view input,
    const ActiveSessionReference& active,
    std::string_view session_id) {
    return core::context::apply_prompt_reference_completion(input, active, kSessionReferenceSigil,
                                                            session_id);
}

std::optional<int> parse_session_ordinal(std::string_view query) noexcept {
    constexpr std::size_t kMaxDigits = 4;
    const bool from_oldest = query.starts_with('-');
    const std::string_view digits = from_oldest ? query.substr(1) : query;
    if (digits.empty() || digits.size() > kMaxDigits || digits.front() == '0'
        || !std::ranges::all_of(digits, is_digit)) {
        return std::nullopt;
    }
    int value = 0;  // at most 4 plain digits: from_chars cannot fail or overflow
    std::from_chars(digits.data(), digits.data() + digits.size(), value);
    return from_oldest ? -value : value;
}

std::vector<std::string> session_reference_terms(std::string_view query) {
    if (parse_session_ordinal(query).has_value()) return {};
    return core::context::prompt_reference_terms(query);
}

bool session_reference_accepts_on_enter(std::string_view query,
                                        std::string_view selected_session_id) noexcept {
    if (const auto ordinal = parse_session_ordinal(query)) return *ordinal < 0;
    return query != selected_session_id;
}

std::optional<SessionReferenceToken> parse_session_reference_token(std::string_view input,
                                                                   std::size_t pos) {
    auto token = core::context::parse_prompt_reference_token(input, pos, kSessionReferenceSigil,
                                                             names_a_session_id);
    if (token.has_value()) normalize(*token);
    return token;
}

std::vector<SessionReferenceSpan> scan_session_references(std::string_view input) {
    auto spans = core::context::scan_prompt_references(input, kSessionReferenceSigil,
                                                       names_a_session_id);
    for (auto& span : spans) normalize(span.token);
    return spans;
}

std::optional<SessionData> resolve_session_reference(const SessionStore& store,
                                                     const SessionReferenceToken& token,
                                                     std::string_view current_session_id) {
    std::optional<SessionData> session;
    if (is_session_id(token.target)) {
        session = store.read_by_id(core::utils::str::to_lower_ascii_copy(token.target));
    }
    if (!session.has_value() && token.quoted) session = store.read_by_name(token.target);
    if (!session.has_value() || session->session_id == current_session_id) return std::nullopt;
    return session;
}

} // namespace core::session
