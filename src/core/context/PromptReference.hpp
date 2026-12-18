#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// ---------------------------------------------------------------------------
// The grammar shared by the prompt's picker sigils: `#` conversations and `$`
// notes. A reference is the sigil at a token boundary followed by an
// unquoted name (one word, sentence punctuation after it excluded) or a
// quoted `"name"` on one line. Whether a token names anything is for its
// store to say; nothing is recognised inside fenced blocks or inline code.
// ---------------------------------------------------------------------------

namespace core::context {

/// The `<sigil>query` the cursor is in, for a reference picker. The query may
/// contain spaces (multi-word title search) but never a newline; it must start
/// right after the sigil (so `# Heading` and `##` never open the picker) and
/// must not end in whitespace (so the picker closes after an accepted
/// reference).
struct ActivePromptReference {
    std::size_t replace_begin = 0; ///< index of the sigil
    std::size_t replace_end = 0;   ///< end of the reference, excluding punctuation
    std::string query;             ///< text between the sigil and the cursor
};

[[nodiscard]] std::optional<ActivePromptReference> find_active_prompt_reference(
    std::string_view input,
    std::size_t cursor,
    char sigil);

struct PromptReferenceCompletion {
    std::string text;
    std::size_t cursor = 0;
};

/// The token that names @p name: `<sigil>name`, or `<sigil>"name"` when the
/// name would not read back as one unquoted word.
[[nodiscard]] std::string prompt_reference_text(char sigil, std::string_view name);

/// Replaces the active reference with prompt_reference_text(@p sigil, @p name)
/// and a space, and puts the cursor after the space.
[[nodiscard]] PromptReferenceCompletion apply_prompt_reference_completion(
    std::string_view input,
    const ActivePromptReference& active,
    char sigil,
    std::string_view name);

/// A reference token at @p pos (which must hold @p sigil at a token
/// boundary). Unquoted: the word after the sigil, trailing punctuation
/// excluded, when @p is_name accepts it. Quoted: `<sigil>"name"` on one line.
struct PromptReferenceToken {
    std::string target;
    bool quoted = false;
    std::size_t end = 0;           ///< one past the token in the input
    std::string trailing_suffix;   ///< punctuation that followed an unquoted name
};

using PromptReferenceNamePredicate = bool (*)(std::string_view);

[[nodiscard]] std::optional<PromptReferenceToken> parse_prompt_reference_token(
    std::string_view input,
    std::size_t pos,
    char sigil,
    PromptReferenceNamePredicate is_name);

/// A reference-shaped token found in a prompt.
struct PromptReferenceSpan {
    std::size_t begin = 0;  ///< the sigil
    std::size_t end = 0;    ///< one past the name or the closing quote
    PromptReferenceToken token;
};

/// Every reference-shaped token outside code, in order.
[[nodiscard]] std::vector<PromptReferenceSpan> scan_prompt_references(
    std::string_view input,
    char sigil,
    PromptReferenceNamePredicate is_name);

/// Lowercased terms of a title query, split on whitespace and quotes.
[[nodiscard]] std::vector<std::string> prompt_reference_terms(std::string_view query);

} // namespace core::context
