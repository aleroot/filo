#include "ModelCatalogStatus.hpp"

#include "Text.hpp"

#include <cstddef>
#include <string>
#include <string_view>

namespace tui {

namespace {

/// One line, at most 32 cells: the chip shares the purpose line with the
/// page's instructions and must not push them off a narrow terminal. The
/// error is server-derived, so it is sanitized like every other external
/// text before it is drawn.
std::string short_note(std::string_view error) {
    std::string safe = sanitize_terminal_text(error);
    const auto line_end = safe.find('\n');
    if (line_end != std::string::npos) {
        safe.resize(line_end);
    }
    const std::string flattened = flatten_whitespace(safe);
    std::string_view line = trim_ascii(flattened);
    constexpr std::size_t kMaxNoteChars = 32;
    if (line.size() <= kMaxNoteChars) {
        return std::string(line);
    }
    // Back off to a codepoint boundary so the ellipsis never follows half
    // a character.
    std::size_t cut = kMaxNoteChars - 1;
    while (cut > 0
           && (static_cast<unsigned char>(line[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    return std::string(line.substr(0, cut)) + "…";
}

} // namespace

ModelCatalogStatus summarize_model_catalogs(
    std::span<const core::llm::ProviderModelCatalogSnapshot> snapshots) {
    ModelCatalogStatus status;
    bool any_fetching_source = false;
    bool any_models = false;
    for (const auto& snapshot : snapshots) {
        switch (snapshot.state) {
            case core::llm::ModelCatalogDiscoveryState::Refreshing:
            case core::llm::ModelCatalogDiscoveryState::Succeeded:
                any_fetching_source = true;
                break;
            case core::llm::ModelCatalogDiscoveryState::TransientFailure:
                any_fetching_source = true;
                status.failed = true;
                if (status.note.empty() && !snapshot.error.empty()) {
                    status.note = short_note(snapshot.error);
                }
                break;
            case core::llm::ModelCatalogDiscoveryState::NeverAttempted:
            case core::llm::ModelCatalogDiscoveryState::PermanentSkip:
                break;
        }
        if (snapshot.state == core::llm::ModelCatalogDiscoveryState::Succeeded) {
            status.live = true;
        }
        if (snapshot.refresh_in_progress) {
            status.refreshing = true;
        }
        if (!snapshot.models.empty()) {
            any_models = true;
        }
    }
    status.stale = status.failed && any_models;
    status.registry_only = !snapshots.empty() && !any_fetching_source;
    return status;
}

} // namespace tui