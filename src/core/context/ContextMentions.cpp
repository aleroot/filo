#include "ContextMentions.hpp"
#include "MentionPathUtils.hpp"
#include "MentionSyntax.hpp"
#include "PromptCode.hpp"
#include "../config/ConfigManager.hpp"
#include "../llm/MediaSnapshots.hpp"
#include "../session/SessionDigest.hpp"
#include "../session/SessionHistory.hpp"
#include "../notes/NoteReference.hpp"
#include "../session/SessionReference.hpp"
#include "../utils/MimeUtils.hpp"
#include "../workspace/PathVisibility.hpp"
#include "../workspace/SessionWorkspace.hpp"

#include <algorithm>
#include <format>
#include <fstream>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace core::context {

namespace {

// Appends the punctuation that followed a mention. A `[Context ...]` block
// ends in a newline; the punctuation goes before it so the sentence reads on.
void append_trailing_suffix(std::string& expansion, std::string_view suffix) {
    if (!suffix.empty() && expansion.ends_with('\n')) {
        expansion.insert(expansion.size() - 1, suffix);
    } else {
        expansion += suffix;
    }
}

struct ParsedUnquotedMention {
    std::string raw_path;
    std::string trailing_suffix;
    std::vector<std::size_t> source_ends;
    std::vector<bool> escaped;
    std::size_t token_end = 0;
};

ParsedUnquotedMention parse_unquoted_mention(std::string_view input, std::size_t start) {
    ParsedUnquotedMention parsed;
    parsed.raw_path.reserve(input.size() - start);
    parsed.source_ends.reserve(input.size() - start);
    parsed.escaped.reserve(input.size() - start);

    std::size_t cursor = start;
    while (cursor < input.size()) {
        const unsigned char ch = static_cast<unsigned char>(input[cursor]);
        if (ch == '\\'
            && cursor + 1 < input.size()
            && should_escape_unquoted_mention_path_char(input[cursor + 1])) {
            parsed.raw_path.push_back(input[cursor + 1]);
            parsed.source_ends.push_back(cursor + 2);
            parsed.escaped.push_back(true);
            cursor += 2;
            continue;
        }
        if (std::isspace(ch)) {
            break;
        }
        parsed.raw_path.push_back(static_cast<char>(ch));
        parsed.source_ends.push_back(cursor + 1);
        parsed.escaped.push_back(false);
        ++cursor;
    }

    parsed.token_end = cursor;

    while (!parsed.raw_path.empty()
           && !parsed.escaped.empty()
           && !parsed.escaped.back()
           && is_trailing_mention_punctuation(parsed.raw_path.back())) {
        parsed.trailing_suffix.insert(parsed.trailing_suffix.begin(), parsed.raw_path.back());
        parsed.raw_path.pop_back();
        parsed.source_ends.pop_back();
        parsed.escaped.pop_back();
    }

    return parsed;
}

std::string normalize_subagent_tag(std::string_view tag) {
    std::string normalized;
    normalized.reserve(tag.size());

    std::size_t start = 0;
    while (start < tag.size() && std::isspace(static_cast<unsigned char>(tag[start]))) {
        ++start;
    }
    if (start < tag.size() && tag[start] == '@') {
        ++start;
    }

    for (std::size_t i = start; i < tag.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(tag[i]);
        if (std::isspace(ch)) break;
        normalized.push_back(static_cast<char>(std::tolower(ch)));
    }
    return normalized;
}

bool is_reserved_subagent_mention(std::string_view raw_path) {
    const std::string normalized = normalize_subagent_tag(raw_path);
    if (normalized == "general" || normalized == "explore") {
        return true;
    }

    const auto& config = core::config::ConfigManager::get_instance().get_config();
    return config.subagents.contains(normalized);
}

std::string render_file_contents(const std::filesystem::path& path,
                                 std::string_view display_path,
                                 std::size_t max_file_bytes) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return std::format("\n[Context for {}]\nError: file is not readable.\n[/Context]\n",
                           display_path);
    }

    std::string content;
    content.resize(max_file_bytes);
    input.read(content.data(), static_cast<std::streamsize>(max_file_bytes));
    content.resize(static_cast<std::size_t>(input.gcount()));
    const bool truncated = input.peek() != std::char_traits<char>::eof();

    std::ostringstream rendered;
    rendered << "\n[Context for " << display_path << "]\n";

    std::istringstream lines(content);
    std::string line;
    std::size_t line_no = 1;
    while (std::getline(lines, line)) {
        rendered << std::format("{:>4} | {}\n", line_no++, line);
    }
    if (!content.empty() && content.back() == '\n' && lines.fail()) {
        // No extra line needed when the file ends with a newline.
    }

    if (truncated) {
        rendered << std::format("[truncated after {} bytes]\n", max_file_bytes);
    }
    rendered << "[/Context]\n";
    return rendered.str();
}

std::string render_directory_listing(const std::filesystem::path& path,
                                     std::string_view display_path,
                                     std::size_t max_directory_entries,
                                     const core::workspace::PathVisibility& visibility) {
    std::vector<std::filesystem::path> entries;
    for (const auto& entry : core::workspace::collect_visible_directory_entries(
             path,
             visibility)) {
        entries.push_back(entry.path().filename());
    }
    std::sort(entries.begin(), entries.end());

    std::ostringstream rendered;
    rendered << "\n[Context for " << display_path << "]\n";
    rendered << "Directory listing:\n";
    const auto count = std::min(entries.size(), max_directory_entries);
    for (std::size_t i = 0; i < count; ++i) {
        rendered << " - " << entries[i].string() << '\n';
    }
    if (entries.size() > max_directory_entries) {
        rendered << std::format("[truncated after {} entries]\n", max_directory_entries);
    }
    rendered << "[/Context]\n";
    return rendered.str();
}

std::string render_missing_path(std::string_view display_path) {
    return std::format("\n[Context for {}]\nError: path not found.\n[/Context]\n", display_path);
}

std::string render_ignored_path(std::string_view display_path) {
    return std::format(
        "\n[Context for {}]\nError: path is excluded by .agentignore.\n[/Context]\n",
        display_path);
}

std::filesystem::path resolve_mention_path(std::string_view raw_path,
                                           const std::filesystem::path& base_dir) {
    std::filesystem::path resolved = raw_path;
    if (!resolved.is_absolute()) {
        resolved = base_dir / resolved;
    }
    return resolved.lexically_normal();
}

bool is_under_mention_root(const std::filesystem::path& base_dir,
                           const std::filesystem::path& path) {
    const auto root = core::workspace::SessionWorkspace::normalize_path(base_dir);
    const auto target = core::workspace::SessionWorkspace::normalize_path(path);

    auto root_it = root.begin();
    auto target_it = target.begin();
    for (; root_it != root.end(); ++root_it, ++target_it) {
        if (target_it == target.end() || *root_it != *target_it) {
            return false;
        }
    }
    return true;
}

std::string render_out_of_scope_path(std::string_view display_path) {
    return std::format(
        "\n[Context for {}]\nError: path is outside the workspace.\n[/Context]\n",
        display_path);
}

std::string render_mention(std::string_view raw_path,
                           const std::filesystem::path& base_dir,
                           const MentionExpansionOptions& options,
                           const core::workspace::PathVisibility& visibility) {
    if (raw_path.empty()) return "@";

    const std::filesystem::path resolved = resolve_mention_path(raw_path, base_dir);

    if (!std::filesystem::path(raw_path).is_absolute()
        && !is_under_mention_root(base_dir, resolved)) {
        return render_out_of_scope_path(raw_path);
    }
    if (!visibility.is_visible(resolved)) {
        return render_ignored_path(raw_path);
    }
    std::error_code ec;
    ec.clear();
    if (std::filesystem::is_regular_file(resolved, ec)) {
        return render_file_contents(resolved, raw_path, options.max_file_bytes);
    }
    if (std::filesystem::is_directory(resolved, ec)) {
        return render_directory_listing(
            resolved,
            raw_path,
            options.max_directory_entries,
            visibility);
    }
    return render_missing_path(raw_path);
}

bool is_image_file(const std::filesystem::path& resolved) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved, ec)) {
        return false;
    }
    return core::utils::mime::guess_type(resolved, false).starts_with("image/");
}

bool is_video_file(const std::filesystem::path& resolved) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved, ec)) {
        return false;
    }
    return core::llm::is_video_mime(core::utils::mime::guess_type(resolved, false));
}

bool is_audio_file(const std::filesystem::path& resolved) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved, ec)) {
        return false;
    }
    return !core::llm::audio_mime_for_path(resolved).empty();
}

void append_text_part(std::vector<core::llm::ContentPart>& parts, std::string_view text) {
    if (text.empty()) return;

    if (!parts.empty() && parts.back().type == core::llm::ContentPartType::Text) {
        parts.back().text += text;
        return;
    }

    parts.push_back(core::llm::ContentPart::make_text(std::string(text)));
}

// Pins the image bytes at mention time so replaying the conversation (resume,
// later turns) never depends on the file still existing: into the session's
// media snapshots when it has them, else inline as a data URL. A snapshot is
// a path in the history; a data URL is the whole image, in memory and in
// every save of the session.
[[nodiscard]] core::llm::ContentPart make_pinned_image_attachment(
    const std::filesystem::path& path, const core::llm::MediaSnapshots* snapshots) {
    auto attachment = core::llm::ContentPart::make_image(
        path.string(), core::utils::mime::guess_type(path, false));
    if (snapshots != nullptr) {
        snapshots->pin(attachment);
        if (!attachment.snapshot.empty()) return attachment;
    }
    if (const auto encoded = core::llm::encode_image_part(attachment);
        encoded.has_value()) {
        attachment.url = encoded->data_url();
    }
    return attachment;
}

/// The mention whose '@' is at @p at (already known to be a token boundary),
/// or nullopt when that '@' is plain text: an unclosed quote or no path.
[[nodiscard]] std::optional<MentionToken> parse_mention_at(std::string_view input,
                                                           std::size_t at) {
    std::size_t cursor = at + 1;
    if (cursor >= input.size()) return std::nullopt;

    if (input[cursor] == '"' || input[cursor] == '\'') {
        const char quote = input[cursor++];
        const std::size_t close = input.find(quote, cursor);
        if (close == std::string_view::npos || close == cursor) return std::nullopt;
        return MentionToken{
            .begin = at,
            .end = close + 1,
            .token_end = close + 1,
            .raw_path = std::string(input.substr(cursor, close - cursor)),
            .quoted = true,
        };
    }

    auto parsed = parse_unquoted_mention(input, cursor);
    if (parsed.raw_path.empty()) return std::nullopt;
    return MentionToken{
        .begin = at,
        .end = parsed.token_end - parsed.trailing_suffix.size(),
        .token_end = parsed.token_end,
        .raw_path = std::move(parsed.raw_path),
        .quoted = false,
    };
}

} // namespace

std::vector<MentionToken> scan_mentions(std::string_view input) {
    std::vector<MentionToken> mentions;
    PromptCodeCursor code(input);
    for (std::size_t at = input.find('@'); at != std::string_view::npos;
         at = input.find('@', at + 1)) {
        if (code.contains(at)) {
            at = code.end_at(at) - 1;
            continue;
        }
        if (!is_mention_boundary(input, at)) continue;
        if (auto mention = parse_mention_at(input, at)) {
            at = mention->token_end - 1;
            mentions.push_back(std::move(*mention));
        }
    }
    return mentions;
}

MentionTarget classify_mention(const MentionToken& mention,
                               const std::filesystem::path& base_dir,
                               const core::workspace::PathVisibility* visibility) {
    const std::filesystem::path resolved = resolve_mention_path(mention.raw_path, base_dir);
    std::error_code ec;
    if (!mention.quoted) {
        // A bare `@word` is prose, not a file request, when it is a subagent
        // tag or names nothing on disk (a GitHub handle, a decorator, `@here`).
        if (is_reserved_subagent_mention(mention.raw_path)) return MentionTarget::Subagent;
        if (!std::filesystem::exists(resolved, ec)) return MentionTarget::Prose;
    }
    if (visibility != nullptr && !visibility->is_visible(resolved)) return MentionTarget::Ignored;
    if (is_image_file(resolved)) return MentionTarget::Image;
    if (is_video_file(resolved)) return MentionTarget::Video;
    if (is_audio_file(resolved)) return MentionTarget::Audio;
    if (!std::filesystem::path(mention.raw_path).is_absolute()
        && !is_under_mention_root(base_dir, resolved)) {
        return MentionTarget::OutOfScope;
    }
    if (std::filesystem::is_regular_file(resolved, ec)) return MentionTarget::File;
    if (std::filesystem::is_directory(resolved, ec)) return MentionTarget::Directory;
    return MentionTarget::Missing;
}

std::optional<ActiveMention> find_active_mention(std::string_view input,
                                                 std::size_t cursor) {
    cursor = std::min(cursor, input.size());

    for (std::size_t i = 0; i <= input.size(); ++i) {
        if (i == input.size() || input[i] != '@') continue;

        const bool at_boundary = is_mention_boundary(input, i);
        if (!at_boundary) continue;

        std::size_t path_start = i + 1;
        if (path_start > input.size()) continue;

        if (path_start < input.size() && (input[path_start] == '"' || input[path_start] == '\'')) {
            const char quote = input[path_start++];
            std::size_t path_end = path_start;
            while (path_end < input.size() && input[path_end] != quote) {
                ++path_end;
            }

            const bool has_closing_quote = path_end < input.size() && input[path_end] == quote;
            const std::size_t replace_end = has_closing_quote ? path_end + 1 : input.size();
            if (cursor < path_start || cursor > replace_end) {
                i = replace_end;
                continue;
            }
            if (has_closing_quote && cursor > path_end) {
                i = replace_end;
                continue;
            }

            return ActiveMention{
                .replace_begin = i,
                .replace_end = replace_end,
                .raw_path = std::string(input.substr(path_start, path_end - path_start)),
                .quoted = true,
            };
        }

        const auto parsed = parse_unquoted_mention(input, path_start);
        const std::size_t path_end = parsed.token_end;
        const std::size_t replace_end = parsed.source_ends.empty()
            ? path_start
            : parsed.source_ends.back();

        if (parsed.raw_path.empty()) {
            i = path_end;
            continue;
        }

        if (cursor < path_start || cursor > replace_end) {
            i = path_end;
            continue;
        }

        return ActiveMention{
            .replace_begin = i,
            .replace_end = replace_end,
            .raw_path = parsed.raw_path,
            .quoted = false,
        };
    }

    return std::nullopt;
}

MentionCompletion apply_mention_completion(std::string_view input,
                                           const ActiveMention& mention,
                                           std::string_view replacement) {
    const bool keep_open_quote = !replacement.empty() && replacement.back() == '/';
    const bool needs_quotes = mention.quoted
        || replacement.find_first_of(" \t") != std::string_view::npos;

    std::string mention_text = "@";
    if (needs_quotes) {
        mention_text += '"';
        mention_text += replacement;
        if (!keep_open_quote) {
            mention_text += '"';
        }
    } else {
        mention_text += replacement;
    }

    MentionCompletion out;
    out.text.reserve(input.size() + mention_text.size() + 8);
    out.text.append(input.substr(0, mention.replace_begin));
    out.text.append(mention_text);
    out.text.append(input.substr(std::min(mention.replace_end, input.size())));
    out.cursor = mention.replace_begin + mention_text.size();

    // For unquoted non-directory completions the cursor lands exactly at
    // replace_end.  find_active_mention uses `cursor > replace_end` (strict),
    // so the cursor is still considered inside the mention and the picker
    // re-opens showing the just-completed file.  Insert a trailing space so
    // the cursor is unambiguously outside the token.
    //
    // Quoted paths: find_active_mention already closes via the
    //   `has_closing_quote && cursor > path_end` branch — no space needed.
    // Directories: intentionally keep the picker open so the user can
    //   continue navigating inside the selected directory.
    const bool is_directory = !replacement.empty() && replacement.back() == '/';
    if (!is_directory && !needs_quotes) {
        if (out.cursor >= out.text.size() || out.text[out.cursor] != ' ') {
            out.text.insert(out.cursor, 1, ' ');
        }
        ++out.cursor;  // place cursor after the space, not on it
    }

    return out;
}

ExpandedPrompt expand_prompt(std::string_view input,
                             const std::filesystem::path& base_dir,
                             const MentionExpansionOptions& options) {
    ExpandedPrompt output;
    output.display_text.reserve(input.size() + 256);
    const core::workspace::AgentIgnorePathVisibilityFactory visibility_factory;
    const auto visibility = visibility_factory.for_root(base_dir);
    const auto code_ranges = prompt_code_ranges(input);
    std::size_t code_range_index = 0;
    std::unordered_set<std::string> referenced_sessions;
    std::size_t session_bytes = 0;
    std::unordered_set<std::string> referenced_notes;
    std::size_t note_bytes = 0;

    const auto append_plain_text = [&](std::string_view text) {
        output.display_text += text;
        append_text_part(output.content_parts, text);
    };

    // `#<session-id>` inlines another saved conversation. Tokens that name no
    // session (`#123`, `#include`, headings) stay plain text.
    const auto try_expand_session_reference = [&](std::size_t pos) -> std::optional<std::size_t> {
        if (options.session_store == nullptr) return std::nullopt;
        const auto token = core::session::parse_session_reference_token(input, pos);
        if (!token.has_value()) {
            return std::nullopt;
        }
        const auto session = core::session::resolve_session_reference(
            *options.session_store, *token, options.current_session_id);
        if (!session.has_value()) return std::nullopt;

        if (referenced_sessions.contains(session->session_id)) {
            append_plain_text(std::format("#{} (conversation context included above){}",
                                          session->session_id, token->trailing_suffix));
            return token->end;
        }
        const auto budget = std::min(options.max_session_bytes,
            options.max_total_session_bytes - session_bytes);
        if (referenced_sessions.size() >= options.max_session_references || budget == 0) {
            append_plain_text(std::format(
                "#{} [Digest limit reached; use conversation with action=read for this session.]{}",
                session->session_id, token->trailing_suffix));
            return token->end;
        }

        // The complete conversation, as the `conversation` reader numbers it,
        // so a message number the digest cites opens the same message there.
        std::string expansion = core::session::render_session_digest(
            core::session::with_recorded_history(
                *session, core::session::ExecutionJournal{core::session::ExecutionJournal::root_in(
                              options.session_store->sessions_dir())}),
            std::format("{}{}", core::session::kSessionReferenceSigil, session->session_id),
            {.max_bytes = budget});
        if (expansion.empty()) {
            append_plain_text(std::format(
                "#{} [Digest budget too small; use conversation with action=read for this session.]{}",
                session->session_id, token->trailing_suffix));
            return token->end;
        }
        referenced_sessions.insert(session->session_id);
        session_bytes += expansion.size();
        append_trailing_suffix(expansion, token->trailing_suffix);
        output.display_text += expansion;
        append_text_part(output.content_parts, expansion);
        return token->end;
    };

    // `$<note-id>` inlines one of the project's notes. Tokens that name no
    // note (`$5`, `$HOME`) stay plain text.
    const auto try_expand_note_reference = [&](std::size_t pos) -> std::optional<std::size_t> {
        if (options.note_store == nullptr) return std::nullopt;
        const auto token = core::notes::parse_note_reference_token(input, pos);
        if (!token.has_value()) return std::nullopt;
        const auto note = core::notes::resolve_note_reference(*options.note_store, *token);
        if (!note.has_value()) return std::nullopt;

        const std::string reference = core::notes::note_reference_text(note->id);
        if (!referenced_notes.insert(note->id).second) {
            append_plain_text(std::format("{} (note included above){}", reference, token->trailing_suffix));
            return token->end;
        }
        // The note's file, so the agent can read past the bound or edit it.
        output.explicit_path_mentions.push_back(note->path);
        const auto budget = std::min(options.max_note_bytes,
                                     options.max_total_note_bytes - std::min(note_bytes, options.max_total_note_bytes));
        if (referenced_notes.size() > options.max_note_references || budget == 0) {
            append_plain_text(std::format("{} [Note limit reached; read {} for this note.]{}",
                                          reference, note->path.string(), token->trailing_suffix));
            return token->end;
        }
        std::string expansion = render_file_contents(
            note->path,
            std::format("note {} \"{}\" ({})", reference, note->title, note->path.string()),
            budget);
        note_bytes += expansion.size();
        append_trailing_suffix(expansion, token->trailing_suffix);
        output.display_text += expansion;
        append_text_part(output.content_parts, expansion);
        return token->end;
    };

    std::size_t i = 0;
    while (i < input.size()) {
        while (code_range_index < code_ranges.size() && code_ranges[code_range_index].end <= i) {
            ++code_range_index;
        }
        if (code_range_index < code_ranges.size() && code_ranges[code_range_index].begin <= i) {
            const auto end = code_ranges[code_range_index].end;
            append_plain_text(input.substr(i, end - i));
            i = end;
            continue;
        }
        if (input[i] == core::session::kSessionReferenceSigil) {
            if (const auto next = try_expand_session_reference(i)) {
                i = *next;
                continue;
            }
        }
        if (input[i] == core::notes::kNoteReferenceSigil) {
            if (const auto next = try_expand_note_reference(i)) {
                i = *next;
                continue;
            }
        }
        if (input[i] != '@') {
            append_plain_text(input.substr(i, 1));
            ++i;
            continue;
        }

        const auto mention = is_mention_boundary(input, i)
            ? parse_mention_at(input, i)
            : std::nullopt;
        if (!mention.has_value()) {
            append_plain_text(input.substr(i, 1));
            ++i;
            continue;
        }

        const std::size_t cursor = mention->token_end;
        const std::string_view raw_path = mention->raw_path;
        const std::string trailing_suffix(input.substr(mention->end, cursor - mention->end));
        const auto target = classify_mention(*mention, base_dir, &visibility);
        if (target == MentionTarget::Prose || target == MentionTarget::Subagent) {
            append_plain_text(input.substr(i, cursor - i));
            i = cursor;
            continue;
        }
        if (target == MentionTarget::Ignored) {
            std::string expansion = render_ignored_path(raw_path);
            append_trailing_suffix(expansion, trailing_suffix);
            output.display_text += expansion;
            append_text_part(output.content_parts, expansion);
            i = cursor;
            continue;
        }

        const std::filesystem::path resolved = resolve_mention_path(raw_path, base_dir);
        if (std::filesystem::path(raw_path).is_absolute()) {
            output.explicit_path_mentions.push_back(resolved);
        }

        if (target == MentionTarget::Image) {
            output.display_text += core::llm::describe_image_attachment(raw_path);
            output.display_text += trailing_suffix;
            output.content_parts.push_back(
                make_pinned_image_attachment(resolved, options.media_snapshots));
            append_text_part(output.content_parts, trailing_suffix);
            i = cursor;
            continue;
        }

        if (target == MentionTarget::Video) {
            output.display_text += core::llm::describe_video_attachment(raw_path);
            output.display_text += trailing_suffix;
            auto video = core::llm::ContentPart::make_video(
                resolved.string(),
                core::utils::mime::guess_type(resolved, false));
            if (options.media_snapshots != nullptr) options.media_snapshots->pin(video);
            output.content_parts.push_back(std::move(video));
            append_text_part(output.content_parts, trailing_suffix);
            i = cursor;
            continue;
        }

        if (target == MentionTarget::Audio) {
            output.display_text += core::llm::describe_audio_attachment(raw_path);
            output.display_text += trailing_suffix;
            auto audio = core::llm::ContentPart::make_audio(
                resolved.string(),
                std::string(core::llm::audio_mime_for_path(resolved)));
            if (options.media_snapshots != nullptr) options.media_snapshots->pin(audio);
            output.content_parts.push_back(std::move(audio));
            append_text_part(output.content_parts, trailing_suffix);
            i = cursor;
            continue;
        }

        std::string expansion = render_mention(raw_path, base_dir, options, visibility);
        append_trailing_suffix(expansion, trailing_suffix);
        output.display_text += expansion;
        append_text_part(output.content_parts, expansion);
        i = cursor;
    }

    return output;
}

std::string expand_mentions(std::string_view input,
                            const std::filesystem::path& base_dir,
                            const MentionExpansionOptions& options) {
    const auto expanded = expand_prompt(input, base_dir, options);
    return core::llm::collapse_text_parts(expanded.content_parts);
}

} // namespace core::context
