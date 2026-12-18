#include "NoteReference.hpp"

#include "../utils/AsciiUtils.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <utility>

namespace core::notes {

namespace {

namespace ascii = core::utils::ascii;
namespace str = core::utils::str;

// Any word may be an id; whether a note has it is for the store to say.
[[nodiscard]] bool may_be_note_id(std::string_view name) {
    return !name.empty();
}

// `5`, `1.50` or `1,000`: an amount or a shell argument, not a note search.
[[nodiscard]] bool is_numeric_term(std::string_view term) noexcept {
    return !term.empty() && ascii::is_digit(static_cast<unsigned char>(term.front()))
        && std::ranges::all_of(term, [](char ch) {
               return ascii::is_digit(static_cast<unsigned char>(ch)) || ch == '.' || ch == ',';
           });
}

[[nodiscard]] bool occurs_at_word_start(std::string_view haystack, std::string_view term) noexcept {
    for (std::size_t at = haystack.find(term); at != std::string_view::npos;
         at = haystack.find(term, at + 1)) {
        if (at == 0 || !ascii::is_alnum(static_cast<unsigned char>(haystack[at - 1]))) return true;
    }
    return false;
}

// Case and runs of whitespace aside, as the picker shows titles.
[[nodiscard]] bool same_title(std::string_view title, std::string_view wanted) {
    const auto normal = [](std::string_view text) {
        return str::to_lower_ascii_copy(str::collapse_ascii_whitespace_copy(str::trim_ascii_copy(text)));
    };
    return normal(title) == normal(wanted);
}

enum class MatchTier : std::size_t { IdPrefix, TitlePrefix, WordStarts, Anywhere, Count };

[[nodiscard]] std::optional<MatchTier> match_tier(const NoteReferenceSuggestion& row,
                                                  const std::vector<std::string>& terms,
                                                  std::string_view phrase) {
    const std::string title = str::to_lower_ascii_copy(row.title);
    const std::string id = str::to_lower_ascii_copy(row.id);
    std::string haystack = std::format("{}\n{}", title, id);
    for (const auto& tag : row.tags) {
        haystack += '\n';
        haystack += str::to_lower_ascii_copy(tag);
    }
    const auto everywhere = [&](auto&& matches) { return std::ranges::all_of(terms, matches); };

    if (!everywhere([&](const std::string& term) { return haystack.contains(term); })) {
        return std::nullopt;
    }
    if (terms.size() == 1 && id.starts_with(terms.front())) return MatchTier::IdPrefix;
    if (title.starts_with(phrase)) return MatchTier::TitlePrefix;
    if (everywhere([&](const std::string& term) { return occurs_at_word_start(title, term); })) {
        return MatchTier::WordStarts;
    }
    return MatchTier::Anywhere;
}

} // namespace

std::optional<ActiveNoteReference> find_active_note_reference(std::string_view input,
                                                              std::size_t cursor) {
    return core::context::find_active_prompt_reference(input, cursor, kNoteReferenceSigil);
}

std::string note_reference_text(std::string_view id) {
    return core::context::prompt_reference_text(kNoteReferenceSigil, id);
}

core::context::PromptReferenceCompletion apply_note_reference_completion(
    std::string_view input,
    const ActiveNoteReference& active,
    std::string_view id) {
    return core::context::apply_prompt_reference_completion(input, active, kNoteReferenceSigil, id);
}

bool note_reference_accepts_on_enter(std::string_view query, std::string_view selected_id) noexcept {
    return query != selected_id;
}

NoteReferenceCatalogue::NoteReferenceCatalogue(const std::vector<Note>& notes) {
    rows_.reserve(notes.size());
    for (const auto& note : notes) {
        rows_.push_back({
            .id = note.id,
            .title = str::collapse_ascii_whitespace_copy(note.title.empty() ? note.id : note.title),
            .status = note.status,
            .updated = note.updated,
            .tags = note.tags,
        });
    }
}

std::vector<NoteReferenceSuggestion> NoteReferenceCatalogue::search(std::string_view query,
                                                                    std::size_t max_results) const {
    if (max_results == 0) return {};
    const auto terms = core::context::prompt_reference_terms(query);
    if (terms.size() == 1 && is_numeric_term(terms.front())) return {};
    if (terms.size() > 1) {
        const auto& first = terms.front();
        const bool accepted = std::ranges::any_of(rows_, [&](const NoteReferenceSuggestion& row) {
            return str::to_lower_ascii_copy(row.id) == first;
        });
        if (accepted) return {};  // Prose typed after an accepted `$<id>`.
    }

    std::string phrase;
    for (const auto& term : terms) {
        if (!phrase.empty()) phrase.push_back(' ');
        phrase += term;
    }

    std::array<std::vector<NoteReferenceSuggestion>, std::to_underlying(MatchTier::Count)> tiers;
    for (const auto& row : rows_) {
        if (row.status == NoteStatus::Archived) continue;
        const auto tier = terms.empty() ? std::optional{MatchTier::IdPrefix}
                                        : match_tier(row, terms, phrase);
        if (tier.has_value()) tiers[std::to_underlying(*tier)].push_back(row);
    }

    std::vector<NoteReferenceSuggestion> out;
    out.reserve(max_results);
    for (auto& tier : tiers) {
        for (auto& suggestion : tier) {
            if (out.size() == max_results) return out;
            out.push_back(std::move(suggestion));
        }
    }
    return out;
}

std::optional<NoteReferenceSuggestion> NoteReferenceCatalogue::resolve(const NoteReferenceToken& token) const {
    auto found = std::ranges::find(rows_, token.target, &NoteReferenceSuggestion::id);
    if (found == rows_.end() && token.quoted) {
        found = std::ranges::find_if(rows_, [&](const NoteReferenceSuggestion& row) {
            return same_title(row.title, token.target);
        });
    }
    if (found == rows_.end()) return std::nullopt;
    return *found;
}

std::optional<NoteReferenceToken> parse_note_reference_token(std::string_view input, std::size_t pos) {
    return core::context::parse_prompt_reference_token(input, pos, kNoteReferenceSigil, may_be_note_id);
}

std::vector<NoteReferenceSpan> scan_note_references(std::string_view input) {
    return core::context::scan_prompt_references(input, kNoteReferenceSigil, may_be_note_id);
}

std::optional<Note> resolve_note_reference(const NoteStore& store, const NoteReferenceToken& token) {
    if (auto note = store.read(token.target)) return std::move(*note);
    if (!token.quoted) return std::nullopt;
    auto notes = store.list();
    if (!notes) return std::nullopt;
    const auto found = std::ranges::find_if(*notes, [&](const Note& note) {
        return same_title(note.title, token.target);
    });
    if (found == notes->end()) return std::nullopt;
    return std::move(*found);
}

} // namespace core::notes
