#pragma once

#include "CommandExecutor.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::commands {

/// What `/note …` asks for.
struct NoteRequest {
    enum class Kind { Panel, Help, List, Write, Answer, Import, Work };
    Kind kind = Kind::Panel;
    /// Write: the note's text.
    std::string text = {};
    /// Answer: an index into the conversation's answers from either end,
    /// without 0: 1 the first, 2 the second; -1 the latest, -2 the one before.
    long long answer = -1;
    /// Import: the documents or folders (several when files are dragged in),
    /// and whether to keep only open items.
    std::vector<std::filesystem::path> paths = {};
    bool open_items = false;
    /// Work: on, off, or the other way round, and until when.
    WorkModeRequest work = {};
};

/// Reads the arguments of `/note`. A first word names an action only when
/// what follows fits it (`/note answer 2`, `/note import <path>`), so
/// `/note answer the vendor by Friday` is a note, not an error.
[[nodiscard]] NoteRequest parse_note_request(std::string_view arguments);

/// `/note`: the project's notebook (.filo/notes). Without arguments it opens
/// the notes panel.
[[nodiscard]] std::unique_ptr<Command> make_note_command();

} // namespace core::commands
