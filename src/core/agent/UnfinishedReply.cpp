#include "UnfinishedReply.hpp"

#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <string>

namespace core::agent {
namespace {

using core::utils::str::trim_ascii_view;

/// Lowercase ASCII, with typographic apostrophes made plain.
[[nodiscard]] std::string fold(std::string_view s) {
    std::string out = core::utils::str::to_lower_ascii_copy(s);
    for (auto at = out.find("\xE2\x80\x99"); at != std::string::npos; at = out.find("\xE2\x80\x99", at)) {
        out.replace(at, 3, "'");  // ’
    }
    return out;
}

/// Drops @p prefix from the front of @p s; whether it was there.
bool consume(std::string_view& s, std::string_view prefix) noexcept {
    if (!s.starts_with(prefix)) return false;
    s.remove_prefix(prefix.size());
    return true;
}

/// Skips the adverbs between a subject and its verb ("let me now check").
[[nodiscard]] std::string_view skip_adverbs(std::string_view s) noexcept {
    s = trim_ascii_view(s);
    for (const std::string_view adverb : {"now ", "first ", "also ", "go ahead and "}) consume(s, adverb);
    return s;
}

/// The word @p s starts with.
[[nodiscard]] std::string_view first_word(std::string_view s) noexcept {
    std::size_t end = 0;
    while (end < s.size() && ((s[end] >= 'a' && s[end] <= 'z') || s[end] == '-')) ++end;
    return s.substr(0, end);
}

/// What a model does next with a tool.
constexpr std::array kActionVerbs = {
    "add", "analyze", "apply", "build", "call", "change", "check", "compare", "compile", "configure",
    "continue", "create", "debug", "delete", "dig", "edit", "examine", "execute", "explore", "fetch",
    "find", "fix", "grep", "implement", "inspect", "install", "investigate", "launch", "list",
    "locate", "look", "make", "modify", "open", "patch", "proceed", "read", "refactor", "remove",
    "rename", "rerun", "re-run", "review", "run", "scan", "search", "set", "start", "test", "trace",
    "try", "update", "use", "verify", "write",
};

[[nodiscard]] bool is_action_verb(std::string_view word) noexcept {
    return std::ranges::find(kActionVerbs, word) != kActionVerbs.end();
}

/// Words that turn an announcement into an offer, or a plan for later or for
/// after something the user does ("I'll delete the demo once you're happy").
constexpr std::array kOffers = {
    "if you", "if needed", "if necessary", "if that", "if this", "would you", "want me", "shall i",
    "should i", "later", "next time", "follow-up", "follow up", "separately", " once ", " before ",
    " after ", " when ", " unless ", " until ",
};

/// Words that hand the turn to the user: whatever is announced waits for them.
constexpr std::array kHandOffs = {"?", "please", "tell me", "let me know"};

/// @p sentence (folded) says what the model is about to do.
[[nodiscard]] bool is_announcement(std::string_view sentence) {
    for (const std::string_view offer : kOffers) {
        if (sentence.find(offer) != std::string_view::npos) return false;
    }
    // Leading discourse words: "Now, let me…", "OK. Next I'll…".
    for (bool more = true; more;) {
        more = false;
        // Not "then": "Then I'll fix it" follows a step the user takes first.
        for (const std::string_view lead : {"now", "next", "ok", "okay", "alright", "all right", "great",
                                            "good", "first", "so", "finally"}) {
            std::string_view rest = sentence;
            if (!consume(rest, lead) || rest.empty() || (rest.front() != ' ' && rest.front() != ',')) continue;
            if (lead == "now") {
                // "Now checking the logs."
                const auto word = first_word(trim_ascii_view(rest.substr(rest.front() == ',' ? 1 : 0)));
                if (word.size() > 4 && word.ends_with("ing")) return true;
            }
            rest.remove_prefix(rest.front() == ',' ? 1 : 0);
            sentence = trim_ascii_view(rest);
            more = true;
            break;
        }
    }
    std::string_view rest = sentence;
    if (consume(rest, "let me ") || consume(rest, "let's ") || consume(rest, "let us ")) {
        const auto verb = first_word(skip_adverbs(rest));
        return !verb.empty() && verb != "know" && verb != "be";
    }
    for (const std::string_view subject : {"i'll ", "i will ", "i'm going to ", "i am going to ",
                                           "i need to "}) {
        rest = sentence;
        if (consume(rest, subject) && is_action_verb(first_word(skip_adverbs(rest)))) return true;
    }
    return false;
}

} // namespace

bool announces_next_action(std::string_view reply) {
    const std::string folded = fold(trim_ascii_view(reply));
    if (folded.empty()) return false;
    // An open code block: the reply was cut, not announcing.
    std::size_t fences = 0;
    for (std::size_t at = folded.find("```"); at != std::string::npos; at = folded.find("```", at + 3)) ++fences;
    if (fences % 2 != 0) return false;

    std::string_view text = folded;
    // The last paragraph asks or waits for the user: the turn is theirs.
    const auto paragraph_start = text.rfind("\n\n");
    const auto paragraph = paragraph_start == std::string_view::npos ? text : text.substr(paragraph_start + 2);
    for (const std::string_view hand_off : kHandOffs) {
        if (paragraph.find(hand_off) != std::string_view::npos) return false;
    }
    const auto line_start = text.find_last_of('\n');
    std::string_view line = trim_ascii_view(line_start == std::string_view::npos ? text : text.substr(line_start + 1));
    // A list item or a quote: part of a document or a draft, not the model's own words.
    if (line.starts_with("- ") || line.starts_with("* ") || line.starts_with(">")) return false;
    while (!line.empty() && (line.front() == '*' || line.front() == '#' || line.front() == ' ')) {
        line.remove_prefix(1);
    }
    while (!line.empty() && (line.back() == '*' || line.back() == '_')) line.remove_suffix(1);
    if (line.empty() || line.back() == ')' || line.back() == ']') return false;
    // "Here are the results:" with nothing after it.
    if (line.back() == ':' && line.find(' ') != std::string_view::npos) return true;

    // The last sentence of the line.
    std::string_view sentence = line;
    while (!sentence.empty() && (sentence.back() == '.' || sentence.back() == '!' || sentence.back() == ':')) {
        sentence.remove_suffix(1);
    }
    if (sentence.ends_with("\xE2\x80\xA6")) sentence.remove_suffix(3);  // …
    for (std::size_t i = sentence.size(); i > 1; --i) {
        const char c = sentence[i - 2];
        if ((c == '.' || c == '!' || c == '?') && sentence[i - 1] == ' ') {
            sentence = sentence.substr(i);
            break;
        }
    }
    return is_announcement(trim_ascii_view(sentence));
}

} // namespace core::agent
