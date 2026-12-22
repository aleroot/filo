#include "RecurringPrompts.hpp"

#include "../utils/StringUtils.hpp"
#include "../utils/TextRelevance.hpp"

#include <algorithm>
#include <cctype>
#include <format>

namespace core::session {
namespace {

// Count independent decisions, not surface forms. Each rule has a narrow
// trigger, an applicability condition in the wording and optional counterevidence.
// Never interpolate a path, argument, quotation or action from a past request.
struct Preference {
    std::string_view id;
    std::string_view guidance;
    std::string_view phrases;
    std::string_view contrary = {};
};

constexpr Preference kPreferences[] = {
    {"design", "When designing code, apply SOLID and DRY where they simplify the design.",
     "solid and dry|dry and solid|solid dry"},
    {"simplicity", "Before finishing a change, check for unnecessary complexity and duplication.",
     "can be simplified|can simplify the code|simplify the implementation|keep the implementation simple|avoid overengineering|keep it simple|clean and elegant"},
    {"regressions", "For changes, check existing behavior for regressions and report any verification gaps.",
     "no regressions|avoid regressions|prevent regressions|check for regressions|regression tests|regression test",
     "skip regression tests"},
    {"readiness", "For production code, check failure cases and edge conditions before reporting readiness.",
     "production ready|production quality|production grade|ready for production"},
    {"tests", "When changing behavior, cover it with focused automated tests.",
     "add tests|add unit tests|write tests|write unit tests|include tests|add a test|add a unit test",
     "skip tests|skip the tests|without tests|no tests|avoid adding tests"},
    {"compatibility", "When changing interfaces, preserve backward compatibility where possible.",
     "keep backward compatibility|maintain backward compatibility|preserve backward compatibility|keep backwards compatibility|remain backward compatible",
     "drop backward compatibility|break backward compatibility"},
    {"dependencies", "When implementing, prefer existing dependencies and standard library facilities.",
     "avoid new dependencies|avoid adding dependencies|without new dependencies|without adding dependencies|no new dependencies"},
    {"benchmark", "For performance claims, compare measured results against a baseline.",
     "before and after benchmarks|benchmark before and after|measure the improvement|measure the impact|compare against the baseline"},
    {"commit-style", "Git commit messages should fit on ONE line with no body. "
                     "Combine what changed and why in that line.",
     "single line commit|one line commit|commit message on one line|commit in one line",
     "multi line commit|multiline commit|detailed commit body"},
    {"pr-style", "For a requested PR description, match the user's style when examples are available.",
     "pr description in my style|pull request description in my style|pr in my style"},
    {"brevity", "For explanations, lead with the answer and keep supporting detail concise.",
     "keep it concise|keep the answer short|be concise|brief answer|short answer please",
     "explain in great detail|long detailed answer"},
    {"evidence", "For research, cite primary sources for material claims.",
     "cite your sources|include sources|link to the sources|cite primary sources|use primary sources"},
};

bool contains_phrase(std::string_view words, std::string_view alternatives) {
    while (!alternatives.empty()) {
        auto split = alternatives.find('|');
        const auto phrase = alternatives.substr(0, split);
        for (auto pos = words.find(phrase); pos != words.npos; pos = words.find(phrase, pos + 1)) {
            if (pos && words[pos - 1] == ' ' && pos + phrase.size() < words.size()
                && words[pos + phrase.size()] == ' ') return true;
        }
        if (split == std::string_view::npos) break;
        alternatives.remove_prefix(split + 1);
    }
    return false;
}

void observe_clause(ConversationSignals& conversation, std::string_view words,
                    std::size_t message) {
    const bool negated = contains_phrase(words,
        "not|never|don't|dont|stop|no longer|no need|isn't|shouldn't|cannot|can't|unnecessary");
    for (const auto& rule : kPreferences) {
        const bool opposed = contains_phrase(words, rule.contrary);
        // "Don't skip tests" neither rejects tests nor asks to add new ones.
        // Abstain when a negation could reverse the contrary phrase.
        if (opposed && negated) continue;
        if (!opposed && !contains_phrase(words, rule.phrases)) continue;
        auto found = std::ranges::find(conversation.signals, rule.id, &PreferenceSignal::id);
        PreferenceSignal signal{std::string(rule.id), message, opposed || negated};
        // Later messages replace earlier ones. Within a single message,
        // conflicting statements count as an objection.
        if (found == conversation.signals.end()) conversation.signals.push_back(signal);
        else if (message > found->message || signal.opposed) *found = signal;
    }
}

void observe_sentence(ConversationSignals& conversation, std::string_view sentence,
                      std::size_t message) {
    if (sentence.empty() || sentence.size() > 320 || sentence.find_first_of("@/\\`<>") != sentence.npos
        || !std::isalpha(static_cast<unsigned char>(sentence.front()))) return;
    auto words = std::format(" {} ", core::utils::Bm25Query::terms_of(sentence));
    for (auto pos = words.find("’"); pos != words.npos; pos = words.find("’", pos + 1))
        words.replace(pos, std::string_view("’").size(), "'");
    for (auto reminder : {" do not forget to ", " don't forget to ", " never forget to "}) {
        if (words.starts_with(reminder)) words.erase(0, std::string_view(reminder).size() - 1);
    }
    // A small number of negative constructions express positive safeguards.
    for (auto phrase : {" not regress ", " don't regress ", " dont regress ",
                        " didn't regress ", " not introducing regressions "}) {
        if (auto pos = words.find(phrase); pos != words.npos)
            words.replace(pos, std::string_view(phrase).size(), " avoid regressions ");
    }
    // A prohibition about another action must not negate "add tests and
    // don't commit". Keep the leading and trailing spaces for phrase matches.
    std::string_view rest = words;
    while (!rest.empty()) {
        auto split = rest.npos;
        for (auto boundary : {" and do not ", " and don't ", " but ", " then ", " and never "})
            split = std::min(split, rest.find(boundary));
        if (split == rest.npos) {
            observe_clause(conversation, rest, message);
            break;
        }
        observe_clause(conversation, rest.substr(0, split + 1), message);
        rest.remove_prefix(rest.find(' ', split + 1));
    }
}

} // namespace

bool known_preference(std::string_view id) {
    return std::ranges::find(kPreferences, id, &Preference::id) != std::end(kPreferences);
}

void observe_preferences(ConversationSignals& conversation, std::string_view prompt,
                         std::size_t message) {
    prompt = core::utils::str::trim_ascii_view(prompt);
    if (prompt.size() > 1500 || prompt.starts_with('[') || prompt.contains("```")) return;
    while (!prompt.empty()) {
        const auto end = prompt.find_first_of(".!?,;\n");
        observe_sentence(conversation, core::utils::str::trim_ascii_view(prompt.substr(0, end)), message);
        if (end == prompt.npos) break;
        prompt.remove_prefix(end + 1);
    }
}

std::vector<RecurringPrompt> recurring_preferences(std::span<const ConversationSignals> conversations) {
    std::vector<RecurringPrompt> out;
    for (const auto& rule : kPreferences) {
        RecurringPrompt request{.id = std::string(rule.id), .text = rule.guidance, .session_id = {}};
        for (const auto& conversation : conversations) {
            const auto found = std::ranges::find(conversation.signals, rule.id, &PreferenceSignal::id);
            if (found == conversation.signals.end()) continue;
            if (found->opposed) break;
            if (request.conversations++ == 0) {
                request.session_id = conversation.session_id;
                request.message = found->message;
            }
        }
        if (request.conversations >= 3) out.push_back(std::move(request));
    }
    std::ranges::stable_sort(out, std::greater{}, &RecurringPrompt::conversations);
    return out;
}

} // namespace core::session
