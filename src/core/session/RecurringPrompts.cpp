#include "RecurringPrompts.hpp"

#include "../utils/StringUtils.hpp"
#include "../utils/TextRelevance.hpp"

#include <algorithm>
#include <cctype>
#include <format>
#include <utility>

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

// Learn a relationship only when the user explicitly orders the two steps.
// The cache stores the pair's id. Both halves of the guidance come from here.
struct Milestone {
    std::string_view id;
    std::string_view label;
    std::string_view triggers;
    std::string_view then;
    std::string_view before;
    std::string_view before_you;
    std::string_view exclusions;
};

constexpr Milestone kMilestones[] = {
    {"commit", "a requested commit", "commit|committing",
     " then commit ", " before committing ", " before you commit ",
     "commit message|commit hash|commit history|not commit|don't commit|never commit|no commit"},
    {"push", "a requested push", "push|pushing",
     " then push ", " before pushing ", " before you push ",
     "push notifications|push notification|not push|don't push|never push|no push|not commit or push|don't commit or push"},
    {"pr", "opening a requested PR", "open a pr|open a pull request|create a pr|create a pull request|opening a pr|opening a pull request",
     " then open a pr ", " before opening a pr ", " before you open a pr ",
     "not open|don't open|never open|not create|don't create|never create"},
    {"finish", "reporting completion", "finish|finishing|wrap up|report completion",
     " then finish ", " before finishing ", " before you finish ",
     "not finish|don't finish|never finish|not wrap up|don't wrap up|not report completion"},
};

struct Check {
    std::string_view id;
    std::string_view label;
    std::string_view phrases;
};

constexpr Check kChecks[] = {
    {"review", "the diff for defects",
     "review the changes|review the code|review the diff|review my changes|review uncommitted changes|review the uncommitted changes"},
    {"simplicity", "simplicity",
     "can be simplified|simplify the code|simplify the implementation|check for duplication|remove duplication"},
    {"design", "design",
     "solid and dry|dry and solid|well designed|check the design"},
    {"regressions", "regressions",
     "avoid regressions|no regressions|check for regressions|check for regression|prevent regressions"},
    {"test-run", "test results",
     "run tests|run the tests|run the test suite|run unit tests|run the unit tests|skip tests|skip the tests"},
    {"build", "the build", "build the project|check the build|verify the build|make sure it builds|skip the build"},
    {"benchmark", "performance against baseline",
     "run benchmarks|run the benchmarks|benchmark the changes|compare against the baseline"},
    {"compatibility", "backward compatibility",
     "check compatibility|verify compatibility|check backward compatibility|check backwards compatibility"},
};

struct Workflow {
    std::string id;
    std::string guidance;
    const Milestone& milestone;
    const Check& check;
};

const auto& workflows() {
    static const auto pairs = [] {
        std::vector<Workflow> result;
        for (const auto& milestone : kMilestones)
            for (const auto& check : kChecks)
                result.push_back({std::format("before-{}-{}", milestone.id, check.id),
                                  std::format("Before {}, favor checking {}.", milestone.label, check.label),
                                  milestone, check});
        return result;
    }();
    return pairs;
}

void record(ConversationSignals& conversation, std::string_view id, std::size_t message, bool opposed) {
    auto found = std::ranges::find(conversation.signals, id, &PreferenceSignal::id);
    PreferenceSignal signal{std::string(id), message, opposed};
    // Later messages replace earlier ones. Within a single message,
    // conflicting statements count as an objection.
    if (found == conversation.signals.end()) conversation.signals.push_back(signal);
    else if (message > found->message || (message == found->message && opposed)) *found = signal;
}

bool negated(std::string_view words) {
    return contains_phrase(words,
        "not|never|don't|dont|stop|no longer|no need|isn't|shouldn't|cannot|can't|unnecessary");
}

// A comma can separate the two steps ("run tests, then commit"). Require
// an explicit order, and don't carry a check across a second "then".
std::string_view ordered_checks(std::string_view words, const Milestone& milestone) {
    for (auto marker : {milestone.then, milestone.before, milestone.before_you}) {
        const auto at = words.find(marker);
        if (at == words.npos) continue;
        const auto after = words.substr(at + marker.size() - 1);
        if (after.starts_with(" message ") || after.starts_with(" style ")) return {};
        auto checks = words.substr(0, at + 1);
        if (checks == " " || checks == " please ") {
            if (marker == milestone.then) return {};
            checks = after;
            if (const auto end = checks.find(" then "); end != checks.npos)
                checks = checks.substr(0, end + 1);
        } else if (checks.contains(" then ")) {
            return {};
        }
        if (contains_phrase(checks, "unless|after|example|instead|or|would|could|said|wrote")) return {};
        if (contains_phrase(checks, "if") && !contains_phrase(checks, "check if|verify if")) return {};
        return checks;
    }
    return {};
}

void observe_workflow(ConversationSignals& conversation, std::string_view words, std::size_t message) {
    if (!words.contains(" before ") && !words.contains(" then ")) return;
    for (const auto& milestone : kMilestones) {
        const auto checks = ordered_checks(words, milestone);
        if (checks.empty()) continue;
        const bool negative = negated(checks);
        const bool skip = contains_phrase(checks, "skip|without|omit");
        if (negative && skip) continue;
        // Don't interpret "review the diff and skip tests" as a rejection
        // of both checks. A mixed instruction is too ambiguous to learn.
        if ((negative || skip) && contains_phrase(checks, "and|but")) continue;
        for (const auto& pair : workflows()) {
            if (pair.milestone.id == milestone.id && contains_phrase(checks, pair.check.phrases))
                record(conversation, pair.id, message, negative || skip);
        }
    }
}

void observe_clause(ConversationSignals& conversation, std::string_view words,
                    std::size_t message) {
    const bool negative = negated(words);
    for (const auto& rule : kPreferences) {
        const bool opposed = contains_phrase(words, rule.contrary);
        // "Don't skip tests" neither rejects tests nor asks to add new ones.
        // Abstain when a negation could reverse the contrary phrase.
        if (opposed && negative) continue;
        if (!opposed && !contains_phrase(words, rule.phrases)) continue;
        record(conversation, rule.id, message, opposed || negative);
    }
}

std::string normalized(std::string_view sentence) {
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
    return words;
}

void observe_clauses(ConversationSignals& conversation, std::string_view rest, std::size_t message) {
    // A prohibition about another action must not negate "add tests and
    // don't commit". Keep the leading and trailing spaces for phrase matches.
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

bool eligible(std::string_view sentence) {
    return !sentence.empty() && sentence.size() <= 320
        && sentence.find_first_of("@/\\`<>\"") == sentence.npos
        && !sentence.contains("“") && !sentence.contains("‘")
        && std::isalpha(static_cast<unsigned char>(sentence.front()));
}

void observe_sentence(ConversationSignals& conversation, std::string_view sentence,
                      std::size_t message) {
    // Commas delimit ordinary preferences but may join ordered steps.
    if (eligible(sentence)) {
        const auto words = normalized(sentence);
        observe_workflow(conversation, words, message);
        if (!sentence.contains(',')) {
            observe_clauses(conversation, words, message);
            return;
        }
    }
    while (!sentence.empty()) {
        const auto comma = sentence.find(',');
        const auto part = core::utils::str::trim_ascii_view(sentence.substr(0, comma));
        if (eligible(part)) observe_clauses(conversation, normalized(part), message);
        if (comma == sentence.npos) break;
        sentence.remove_prefix(comma + 1);
    }
}

} // namespace

WorkflowHints WorkflowHints::build(std::span<const RecurringPrompt> items,
                                    std::string_view header, std::size_t budget) {
    constexpr std::string_view ending = ".\n";
    WorkflowHints hints;
    if (header.size() >= budget) return hints;
    budget -= header.size();
    // Spend in evidence order. Use the same wording as the audit, sharing
    // the lead-in when several checks apply to one milestone.
    for (const auto& item : items) {
        if (item.milestone.empty()) continue;
        auto line = std::ranges::find(hints.lines_, item.milestone, &Line::milestone);
        if (line == hints.lines_.end()) {
            auto text = std::format("- {}", item.text);
            if (text.ends_with('.')) text.pop_back();
            if (text.size() + ending.size() > budget) continue;
            budget -= text.size() + ending.size();
            hints.lines_.push_back({item.milestone, std::move(text)});
        } else {
            const auto extra = std::format(", {}", item.check);
            if (extra.size() > budget) continue;
            budget -= extra.size();
            line->text += extra;
        }
    }
    for (auto& line : hints.lines_) line.text += ending;
    if (!hints.empty()) hints.header_ = header;
    return hints;
}

std::size_t WorkflowHints::bytes() const noexcept {
    auto total = header_.size();
    for (const auto& line : lines_) total += line.text.size();
    return total;
}

std::string WorkflowHints::for_turn(std::string_view prompt) const {
    if (empty() || prompt.empty()) return {};
    const auto words = normalized(prompt.substr(0, 2048));
    std::string result;
    for (const auto& line : lines_) {
        const auto milestone = std::ranges::find(kMilestones, line.milestone, &Milestone::id);
        if (milestone == std::end(kMilestones) || !contains_phrase(words, milestone->triggers)
            || contains_phrase(words, milestone->exclusions)) continue;
        if (result.empty()) result = header_;
        result += line.text;
    }
    return result;
}

bool known_preference(std::string_view id) {
    return std::ranges::find(kPreferences, id, &Preference::id) != std::end(kPreferences)
        || std::ranges::contains(workflows(), id, &Workflow::id);
}

void observe_preferences(ConversationSignals& conversation, std::string_view prompt,
                         std::size_t message) {
    prompt = core::utils::str::trim_ascii_view(prompt);
    if (prompt.size() > 1500 || prompt.starts_with('[') || prompt.contains("```")) return;
    while (!prompt.empty()) {
        const auto end = prompt.find_first_of(".!?;\n");
        observe_sentence(conversation, core::utils::str::trim_ascii_view(prompt.substr(0, end)), message);
        if (end == prompt.npos) break;
        prompt.remove_prefix(end + 1);
    }
}

std::vector<RecurringPrompt> recurring_preferences(std::span<const ConversationSignals> conversations) {
    std::vector<RecurringPrompt> out;
    const auto collect = [&](RecurringPrompt request) {
        for (const auto& conversation : conversations) {
            const auto found = std::ranges::find(conversation.signals, request.id, &PreferenceSignal::id);
            if (!request.parent.empty()) {
                // A later rejection of a general preference also retires its specific timing.
                const auto general = std::ranges::find(conversation.signals, request.parent,
                                                       &PreferenceSignal::id);
                if (general != conversation.signals.end() && general->opposed
                    && (found == conversation.signals.end() || general->message >= found->message)) break;
            }
            if (found == conversation.signals.end()) continue;
            if (found->opposed) break;
            if (request.conversations++ == 0) {
                request.session_id = conversation.session_id;
                request.message = found->message;
            }
        }
        if (request.conversations >= 3) out.push_back(std::move(request));
    };
    for (const auto& rule : kPreferences)
        collect({.id = std::string(rule.id), .text = rule.guidance, .session_id = {}});
    for (const auto& pair : workflows())
        collect({.id = pair.id, .text = pair.guidance, .session_id = {},
                 .milestone = pair.milestone.id, .check = pair.check.label, .parent = pair.check.id});
    std::ranges::stable_sort(out, std::greater{}, &RecurringPrompt::conversations);
    return out;
}

} // namespace core::session
