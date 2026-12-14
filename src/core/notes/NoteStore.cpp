#include "NoteStore.hpp"

#include "OpenItems.hpp"
#include "core/scm/MainCheckout.hpp"
#include "core/tools/Frontmatter.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/utils/StringUtils.hpp"
#include "core/utils/TimeUtils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <format>
#include <mutex>
#include <system_error>
#include <utility>

namespace core::notes {
namespace fs = std::filesystem;

namespace {

using core::utils::str::one_line;
using core::utils::str::trim_ascii_view;

/// Every change to a note is a read and a write: the notebook's lock keeps
/// the panel, commands, work mode and other Filo processes from interleaving
/// them and losing one another's change.
[[nodiscard]] std::expected<core::utils::InterprocessFileLock, std::string> lock_notebook(
    const fs::path& directory) {
    std::error_code ec;
    fs::create_directories(directory, ec);
    std::string error;
    auto lock = core::utils::InterprocessFileLock::acquire(directory / ".lock", &error);
    if (!lock) return std::unexpected(std::format("Cannot lock the notebook: {}", error));
    return std::move(*lock);
}

[[nodiscard]] constexpr bool is_blank(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r';
}

[[nodiscard]] bool blank_line(std::string_view line) noexcept {
    return std::ranges::all_of(line, is_blank);
}

[[nodiscard]] bool delimiter(std::string_view line, std::string_view marker) noexcept {
    return line.starts_with(marker) && blank_line(line.substr(marker.size()));
}

/// Where a note's front matter lies, as byte offsets into its text.
struct FrontMatterSpan {
    /// The opening `---` line was found.
    bool opened = false;
    /// The closing line was found too.
    bool closed = false;
    /// First byte after the opening line.
    std::size_t fields_begin = 0;
    /// First byte of the closing line.
    std::size_t fields_end = 0;
    /// First byte after the closing line.
    std::size_t after = 0;
};

/// The same rule as core::tools::frontmatter::parse: after an optional BOM
/// and blank lines, a `---` line, then fields up to a `---` or `...` line.
[[nodiscard]] FrontMatterSpan front_matter_span(std::string_view text) noexcept {
    FrontMatterSpan span;
    std::size_t at = text.starts_with("\xEF\xBB\xBF") ? 3 : 0;
    const auto next_line = [&](std::size_t from) {
        const auto end = text.find('\n', from);
        return end == std::string_view::npos ? text.size() : end + 1;
    };
    const auto line_at = [&](std::size_t from) {
        auto end = text.find('\n', from);
        if (end == std::string_view::npos) end = text.size();
        auto line = text.substr(from, end - from);
        if (line.ends_with('\r')) line.remove_suffix(1);
        return line;
    };
    while (at < text.size() && blank_line(line_at(at))) at = next_line(at);
    if (at >= text.size() || !delimiter(line_at(at), "---")) return span;
    span.opened = true;
    span.fields_begin = next_line(at);
    for (std::size_t line = span.fields_begin; line < text.size(); line = next_line(line)) {
        const auto content = line_at(line);
        if (delimiter(content, "---") || delimiter(content, "...")) {
            span.closed = true;
            span.fields_end = line;
            span.after = next_line(line);
            return span;
        }
    }
    return span;
}

/// Where the trimmed body of the text from @p from starts.
[[nodiscard]] std::size_t body_offset(std::string_view text, std::size_t from) noexcept {
    while (from < text.size() && (is_blank(text[from]) || text[from] == '\n')) ++from;
    return from;
}

/// One-based line of byte @p offset.
[[nodiscard]] std::size_t line_of(std::string_view text, std::size_t offset) noexcept {
    const auto before = text.substr(0, std::min(offset, text.size()));
    return 1 + static_cast<std::size_t>(std::ranges::count(before, '\n'));
}

[[nodiscard]] std::string format_utc(std::chrono::system_clock::time_point when) {
    return std::format("{:%Y-%m-%dT%H:%M:%SZ}", std::chrono::floor<std::chrono::seconds>(when));
}

[[nodiscard]] std::string modified_iso(const fs::path& path) {
    std::error_code error;
    const auto written = fs::last_write_time(path, error);
    if (error) return {};
    return format_utc(std::chrono::time_point_cast<std::chrono::system_clock::duration>(
        std::chrono::file_clock::to_sys(written)));
}

/// `.md` or `.markdown`, as path_of() resolves an id.
[[nodiscard]] bool is_note_file(const fs::path& path) {
    const auto extension = path.extension();
    return extension == ".md" || extension == ".markdown";
}

[[nodiscard]] bool is_text_import(const fs::path& path) {
    auto extension = path.extension().string();
    std::ranges::transform(extension, extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension == ".md" || extension == ".markdown" || extension == ".txt"
        || extension == ".text";
}

/// A title from a body: its first heading, else its first line.
[[nodiscard]] std::string title_from_body(std::string_view body) {
    std::string_view first_line;
    std::size_t at = 0;
    while (at < body.size()) {
        auto end = body.find('\n', at);
        if (end == std::string_view::npos) end = body.size();
        const auto line = trim_ascii_view(body.substr(at, end - at));
        at = end + 1;
        if (line.empty() || line == "---") continue;
        if (line.starts_with('#')) {
            auto heading = line;
            while (heading.starts_with('#')) heading.remove_prefix(1);
            if (heading.empty() || heading.front() == ' ' || heading.front() == '\t') {
                const auto text = trim_ascii_view(heading);
                if (!text.empty()) return one_line(text, 80);
            }
        }
        if (first_line.empty()) first_line = line;
    }
    return first_line.empty() ? std::string{} : one_line(first_line, 80);
}

[[nodiscard]] std::string yaml_list(const std::vector<std::string>& items) {
    std::string out = "[";
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += ", ";
        out += yaml_quote(items[i]);
    }
    out += "]";
    return out;
}

/// Reads @p path whole, refusing a file larger than a note may be.
[[nodiscard]] std::expected<std::string, std::string> read_text(const fs::path& path,
                                                                std::size_t max_bytes) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    if (!error && size > max_bytes) {
        return std::unexpected(std::format("'{}' is larger than {} MiB.", path.string(),
                                           max_bytes / (1024 * 1024)));
    }
    auto contents = core::utils::read_regular_file(path, max_bytes);
    if (!contents) return std::unexpected(std::format("Cannot read '{}': {}", path.string(), contents.error()));
    if (contents->stamp.kind == core::utils::FileStamp::Kind::Missing) {
        return std::unexpected(std::format("'{}' does not exist.", path.string()));
    }
    return std::move(contents->bytes);
}

[[nodiscard]] std::expected<void, std::string> fits_a_note(std::string_view text) {
    if (text.size() <= kMaxNoteBytes) return {};
    return std::unexpected(std::format("A note holds at most {} MiB; this one would be {:.1f} MiB.",
                                       kMaxNoteBytes / (1024 * 1024),
                                       static_cast<double>(text.size()) / (1024.0 * 1024.0)));
}

/// Creates @p path only if nothing is there, so two writers never take the
/// same name. False when the name is taken.
[[nodiscard]] std::expected<bool, std::string> create_exclusive(const fs::path& path,
                                                                std::string_view text) {
    std::FILE* file = std::fopen(path.c_str(), "wx");
    if (file == nullptr) {
        if (errno == EEXIST) return false;
        return std::unexpected(std::format("Cannot create '{}': {}", path.string(),
                                           std::generic_category().message(errno)));
    }
    const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    const bool closed = std::fclose(file) == 0;
    if (!written || !closed) {
        std::error_code ignored;
        fs::remove(path, ignored);
        return std::unexpected(std::format("Cannot write '{}'.", path.string()));
    }
    return true;
}

/// Claims `<directory>/<stem>.md`, or `<stem>-2.md` and so on when taken.
[[nodiscard]] std::expected<fs::path, std::string> claim_new_file(const fs::path& directory,
                                                                  std::string_view stem,
                                                                  std::string_view text) {
    std::error_code error;
    fs::create_directories(directory, error);
    if (error) {
        return std::unexpected(std::format("Cannot create '{}': {}", directory.string(), error.message()));
    }
    for (int attempt = 1; attempt < 1000; ++attempt) {
        const auto name = attempt == 1 ? std::format("{}.md", stem)
                                       : std::format("{}-{}.md", stem, attempt);
        const auto path = directory / name;
        // `<stem>.markdown` holds the same id: that name is taken too.
        auto twin = path;
        twin.replace_extension(".markdown");
        if (fs::exists(fs::symlink_status(twin, error))) continue;
        auto created = create_exclusive(path, text);
        if (!created) return std::unexpected(created.error());
        if (*created) return path;
    }
    return std::unexpected(std::format("No free name for '{}' in '{}'.", stem, directory.string()));
}

[[nodiscard]] std::string line_ending_of(std::string_view text) {
    const auto end = text.find('\n');
    return end != std::string_view::npos && end > 0 && text[end - 1] == '\r' ? "\r\n" : "\n";
}

/// A link to @p path at @p line that the document pane opens.
[[nodiscard]] std::string line_link(const fs::path& path, std::size_t line) {
    const auto target = std::format("{}:{}", path.string(), line);
    const bool needs_brackets = target.find_first_of(" ()<>") != std::string::npos;
    return std::format("[{}:{}]({}{}{})", path.filename().string(), line, needs_brackets ? "<" : "",
                       target, needs_brackets ? ">" : "");
}

/// @p text without a leading list marker (`- `, `* `, `+ `, `1. `, `1) `):
/// an item listed as a line keeps its marker, a task box replaces it.
[[nodiscard]] std::string_view without_list_marker(std::string_view text) noexcept {
    std::size_t digits = 0;
    while (digits < text.size() && text[digits] >= '0' && text[digits] <= '9') ++digits;
    std::size_t marker = 0;
    if (digits == 0 && !text.empty() && (text[0] == '-' || text[0] == '*' || text[0] == '+')) {
        marker = 1;
    } else if (digits > 0 && digits < text.size() && (text[digits] == '.' || text[digits] == ')')) {
        marker = digits + 1;
    }
    if (marker == 0 || marker >= text.size() || text[marker] != ' ') return text;
    return trim_ascii_view(text.substr(marker));
}

/// Lower-case ASCII for the Latin letters with diacritics notes commonly
/// hold (two-byte UTF-8, U+00C0..U+00FF). Zero for anything else.
[[nodiscard]] char fold_latin1(unsigned char lead, unsigned char trail) noexcept {
    if (lead != 0xC3) return 0;
    // U+00C0 .. U+00DF, then U+00E0 .. U+00FF; zero for × and ÷.
    static constexpr char kFolded[] =
        "aaaaaaaceeeeiiiidnooooo\0ouuuuyts"
        "aaaaaaaceeeeiiiidnooooo\0ouuuuyty";
    static_assert(sizeof kFolded == 0x40 + 1);
    if (trail < 0x80 || trail > 0xBF) return 0;
    return kFolded[trail - 0x80U];
}

} // namespace

std::string_view to_string(NoteStatus status) noexcept {
    switch (status) {
    case NoteStatus::Open: return "open";
    case NoteStatus::Done: return "done";
    case NoteStatus::Archived: return "archived";
    }
    return "open";
}

std::optional<NoteStatus> parse_note_status(std::string_view text) noexcept {
    if (text == "open") return NoteStatus::Open;
    if (text == "done") return NoteStatus::Done;
    if (text == "archived") return NoteStatus::Archived;
    return std::nullopt;
}

std::string now_iso8601() { return format_utc(std::chrono::system_clock::now()); }

std::string yaml_quote(std::string_view value) {
    std::string out = "\"";
    for (const char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) {
                out += std::format("\\x{:02X}", static_cast<unsigned char>(c));
            } else {
                out += c;
            }
        }
    }
    out += '"';
    return out;
}

std::string note_slug(std::string_view title) {
    constexpr std::size_t kMaxSlug = 48;
    std::string slug;
    bool dash = false;
    for (std::size_t i = 0; i < title.size() && slug.size() < kMaxSlug; ++i) {
        const auto c = static_cast<unsigned char>(title[i]);
        char folded = 0;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            folded = static_cast<char>(c);
        } else if (c >= 'A' && c <= 'Z') {
            folded = static_cast<char>(c - 'A' + 'a');
        } else if (c >= 0x80 && i + 1 < title.size()) {
            folded = fold_latin1(c, static_cast<unsigned char>(title[i + 1]));
            if (folded != 0) ++i;
        }
        if (folded == 0) {
            dash = !slug.empty();
            continue;
        }
        if (dash) slug += '-';
        dash = false;
        slug += folded;
    }
    while (slug.ends_with('-')) slug.pop_back();
    return slug;
}

std::string set_front_matter_fields(
    std::string_view text,
    const std::vector<std::pair<std::string, std::optional<std::string>>>& fields) {
    const auto newline = line_ending_of(text);
    const auto span = front_matter_span(text);
    if (!span.closed) {
        std::string block = "---" + newline;
        for (const auto& [key, value] : fields) {
            if (value) block += key + ": " + *value + newline;
        }
        block += "---" + newline;
        if (!text.empty()) block += newline;
        return block + std::string(text);
    }

    // The fields as lines, each with its terminator.
    std::vector<std::string> lines;
    for (std::size_t at = span.fields_begin; at < span.fields_end;) {
        auto end = text.find('\n', at);
        end = end == std::string_view::npos || end >= span.fields_end ? span.fields_end : end + 1;
        lines.emplace_back(text.substr(at, end - at));
        at = end;
    }
    const auto is_key_line = [](std::string_view line, std::string_view key) {
        return line.starts_with(key) && line.size() > key.size() && line[key.size()] == ':'
            && (line.size() == key.size() + 1 || line[key.size() + 1] == ' '
                || line[key.size() + 1] == '\t' || line[key.size() + 1] == '\r'
                || line[key.size() + 1] == '\n');
    };
    // A key's value continues on lines that are indented, or that list it
    // as a compact sequence (`- item` at the key's column).
    const auto continues = [](std::string_view line) {
        return !line.empty() && (line.front() == ' ' || line.front() == '\t' || line.starts_with("- ")
                                 || line == "-\n" || line == "-\r\n");
    };
    for (const auto& [key, value] : fields) {
        const auto found = std::ranges::find_if(lines, [&](const std::string& line) {
            return is_key_line(line, key);
        });
        if (found == lines.end()) {
            if (value) lines.push_back(key + ": " + *value + newline);
            continue;
        }
        auto last = found + 1;
        while (last != lines.end() && continues(*last)) ++last;
        const auto index = found - lines.begin();
        lines.erase(found, last);
        if (value) lines.insert(lines.begin() + index, key + ": " + *value + newline);
    }
    // A last field without a terminator would run into the closing line.
    if (!lines.empty() && !lines.back().ends_with('\n')) lines.back() += newline;

    std::string out(text.substr(0, span.fields_begin));
    for (const auto& line : lines) out += line;
    out += text.substr(span.fields_end);
    return out;
}

Note parse_note(std::string_view text, std::string_view fallback_title) {
    Note note;
    note.content_hash = core::utils::str::fnv1a64(text);
    const auto span = front_matter_span(text);
    if (span.opened && !span.closed) {
        note.problem = "The front matter has no closing '---' line.";
        note.body = std::string(text);
    } else if (span.closed) {
        note.body = std::string(trim_ascii_view(text.substr(span.after)));
        note.body_line = line_of(text, note.body.empty() ? text.size() : body_offset(text, span.after));
        auto document = core::tools::frontmatter::parse(text);
        if (!document) {
            note.problem = std::format("Front matter, line {}: {}", document.error().line,
                                       document.error().message);
        } else {
            const auto text_field = [&](std::string_view key) {
                return document->get(key).value_or(std::string{});
            };
            note.title = std::string(trim_ascii_view(text_field("title")));
            note.created = text_field("created");
            note.updated = text_field("updated");
            note.source = text_field("source");
            note.origin = text_field("origin");
            note.asked = text_field("asked");
            note.fork = text_field("fork");
            note.picked = text_field("picked");
            note.work = text_field("work");
            note.tags = document->list("tags").value_or(std::vector<std::string>{});
            if (const auto status = text_field("status"); !status.empty()) {
                if (const auto parsed = parse_note_status(status)) {
                    note.status = *parsed;
                } else {
                    note.problem = std::format("Unknown status '{}' (use open, done or archived).", status);
                }
            }
            if (const auto queued = text_field("queued"); !queued.empty()) {
                note.queued = core::tools::frontmatter::parse_bool(queued).value_or(false);
            }
        }
    } else {
        note.body = std::string(trim_ascii_view(text));
        note.body_line = line_of(text, note.body.empty() ? text.size() : body_offset(text, 0));
    }
    if (note.title.empty()) note.title = title_from_body(note.body);
    if (note.title.empty()) note.title = std::string(fallback_title);
    return note;
}

NoteStore::NoteStore(fs::path directory) : directory_(std::move(directory)) {}

NoteStore NoteStore::for_workspace(const fs::path& workspace_primary) {
    return NoteStore(core::scm::in_main_checkout(workspace_primary) / kNotebookDirectory);
}

std::string NoteStore::render(const NoteDraft& draft, std::string_view created_at) {
    std::string text = "---\n";
    text += "title: " + yaml_quote(draft.title) + "\n";
    text += std::format("created: {}\nupdated: {}\nstatus: open\n", created_at, created_at);
    if (!draft.source.empty()) text += "source: " + std::string(draft.source) + "\n";
    if (!draft.origin.empty()) text += "origin: " + yaml_quote(draft.origin) + "\n";
    if (!draft.asked.empty()) text += "asked: " + yaml_quote(one_line(draft.asked, 300)) + "\n";
    if (!draft.tags.empty()) text += "tags: " + yaml_list(draft.tags) + "\n";
    if (draft.queued) text += "queued: true\n";
    text += "---\n\n";
    text += trim_ascii_view(draft.body);
    text += "\n";
    return text;
}

std::expected<fs::path, std::string> NoteStore::path_of(std::string_view id) const {
    if (id.empty() || id.find('\0') != std::string_view::npos || id.find('\\') != std::string_view::npos) {
        return std::unexpected(std::format("'{}' is not a note id.", id));
    }
    const fs::path relative(id);
    if (relative.is_absolute()) return std::unexpected(std::format("'{}' is not a note id.", id));
    auto inside = directory_;
    for (auto part = relative.begin(); part != relative.end(); ++part) {
        const auto name = part->string();
        if (name.empty() || name.starts_with('.')) {
            return std::unexpected(std::format("'{}' is not a note id.", id));
        }
        // A folder that is a link could lead out of the notebook.
        if (std::next(part) != relative.end()) {
            inside /= *part;
            std::error_code error;
            if (fs::is_symlink(fs::symlink_status(inside, error))) {
                return std::unexpected(std::format("'{}' is not a note id.", id));
            }
        }
    }
    for (const char* extension : {".md", ".markdown"}) {
        auto path = directory_ / (std::string(id) + extension);
        std::error_code error;
        if (fs::is_regular_file(fs::symlink_status(path, error))) return path;
    }
    return std::unexpected(std::format("No note '{}' in {}.", id, directory_.string()));
}

std::expected<Note, std::string> NoteStore::load(const fs::path& path) const {
    auto relative = path.lexically_relative(directory_);
    relative.replace_extension();
    const auto id = relative.generic_string();
    auto text = read_text(path, kMaxNoteBytes);
    Note note;
    if (!text) {
        note.title = path.stem().string();
        note.problem = text.error();
    } else {
        note = parse_note(*text, path.stem().string());
    }
    note.path = path;
    note.id = id;
    if (note.updated.empty() || note.created.empty()) {
        const auto modified = modified_iso(path);
        if (note.updated.empty()) note.updated = modified;
        if (note.created.empty()) note.created = modified;
    }
    return note;
}

std::expected<std::vector<Note>, std::string> NoteStore::list() const {
    std::error_code error;
    if (!fs::is_directory(directory_, error)) return std::vector<Note>{};
    std::vector<fs::path> paths;
    fs::recursive_directory_iterator it(directory_, fs::directory_options::skip_permission_denied, error);
    if (error) return std::unexpected(std::format("Cannot read '{}': {}", directory_.string(), error.message()));
    for (const fs::recursive_directory_iterator end; it != end; it.increment(error)) {
        if (error) break;
        const auto& entry = *it;
        const auto name = entry.path().filename().string();
        if (name.starts_with('.')) {
            if (entry.is_directory(error)) it.disable_recursion_pending();
            continue;
        }
        if (entry.is_directory(error) && !entry.is_symlink(error)) {
            if (it.depth() + 1 >= kMaxNotebookDepth) it.disable_recursion_pending();
            continue;
        }
        if (!entry.is_symlink(error) && entry.is_regular_file(error) && is_note_file(entry.path())) {
            paths.push_back(entry.path());
            if (paths.size() >= kMaxListedNotes * 4) break;
        }
    }
    // `plan.md` and `plan.markdown` would share the id `plan`, which names
    // the `.md` one: the other is left out rather than shadowed.
    std::erase_if(paths, [&](const fs::path& path) {
        if (path.extension() != ".markdown") return false;
        auto twin = path;
        twin.replace_extension(".md");
        return std::ranges::find(paths, twin) != paths.end();
    });
    std::vector<Note> notes;
    notes.reserve(paths.size());
    for (const auto& path : paths) {
        if (auto note = load(path)) notes.push_back(std::move(*note));
    }
    std::ranges::sort(notes, [](const Note& lhs, const Note& rhs) {
        if (lhs.updated != rhs.updated) return lhs.updated > rhs.updated;
        return lhs.id < rhs.id;
    });
    if (notes.size() > kMaxListedNotes) notes.resize(kMaxListedNotes);
    return notes;
}

std::expected<Note, std::string> NoteStore::read(std::string_view id) const {
    const auto path = path_of(id);
    if (!path) return std::unexpected(path.error());
    return load(*path);
}

std::expected<Note, std::string> NoteStore::create(const NoteDraft& draft) const {
    NoteDraft clean = draft;
    clean.title = one_line(trim_ascii_view(draft.title), 120);
    if (clean.title.empty()) clean.title = title_from_body(draft.body);
    if (clean.title.empty()) return std::unexpected("A note needs a title or some text.");
    std::erase_if(clean.tags, [](const std::string& tag) { return trim_ascii_view(tag).empty(); });

    const auto lock = lock_notebook(directory_);
    if (!lock) return std::unexpected(lock.error());
    auto slug = note_slug(clean.title);
    if (slug.empty()) slug = "note";
    const auto stem = core::utils::time::local_text(std::chrono::system_clock::now(), "%Y-%m-%d") + "-" + slug;
    const auto text = render(clean, now_iso8601());
    if (auto fits = fits_a_note(text); !fits) return std::unexpected(fits.error());
    const auto path = claim_new_file(directory_, stem, text);
    if (!path) return std::unexpected(path.error());
    return load(*path);
}

std::expected<Note, std::string> NoteStore::write_existing(const Note& current,
                                                           std::string_view text) const {
    if (auto fits = fits_a_note(text); !fits) return std::unexpected(fits.error());
    std::string error;
    if (!core::utils::atomic_write_file(current.path, text, &error)) {
        return std::unexpected(std::format("Cannot write '{}': {}", current.path.string(), error));
    }
    return load(current.path);
}

std::expected<Note, std::string> NoteStore::update(std::string_view id, const NoteChange& change) const {
    const auto path = path_of(id);
    if (!path) return std::unexpected(path.error());
    const auto lock = lock_notebook(directory_);
    if (!lock) return std::unexpected(lock.error());
    const auto text = read_text(*path, kMaxNoteBytes);
    if (!text) return std::unexpected(text.error());
    const auto current = parse_note(*text, path->stem().string());
    if (current.problem.starts_with("Front matter") || current.problem.starts_with("The front matter")) {
        return std::unexpected(std::format("Fix the note's front matter first: {}", current.problem));
    }
    std::vector<std::pair<std::string, std::optional<std::string>>> fields;
    if (change.title) fields.emplace_back("title", yaml_quote(one_line(trim_ascii_view(*change.title), 120)));
    if (change.status) fields.emplace_back("status", std::string(to_string(*change.status)));
    if (change.queued) {
        fields.emplace_back("queued", *change.queued ? std::optional<std::string>("true") : std::nullopt);
    }
    if (change.fork) {
        fields.emplace_back("fork", change.fork->empty() ? std::nullopt : std::optional(yaml_quote(*change.fork)));
    }
    if (change.picked) {
        fields.emplace_back("picked", change.picked->empty() ? std::nullopt
                                                             : std::optional(yaml_quote(one_line(*change.picked, 300))));
    }
    if (change.tags) {
        fields.emplace_back("tags", change.tags->empty() ? std::nullopt
                                                         : std::optional(yaml_list(*change.tags)));
    }
    fields.emplace_back("updated", now_iso8601());
    Note located = current;
    located.path = *path;
    return write_existing(located, set_front_matter_fields(*text, fields));
}

std::expected<Note, std::string> NoteStore::replace_text(std::string_view id, std::string_view text,
                                                         std::uint64_t read_hash) const {
    const auto path = path_of(id);
    if (!path) return std::unexpected(path.error());
    const auto lock = lock_notebook(directory_);
    if (!lock) return std::unexpected(lock.error());
    const auto current = read_text(*path, kMaxNoteBytes);
    if (!current) return std::unexpected(current.error());
    if (core::utils::str::fnv1a64(*current) != read_hash) {
        if (auto fits = fits_a_note(text); !fits) return std::unexpected(fits.error());
        const auto stem = path->stem().string() + ".conflict-" + core::utils::time::local_text(std::chrono::system_clock::now(), "%Y%m%d-%H%M%S");
        const auto saved = claim_new_file(path->parent_path(), stem, text);
        if (!saved) return std::unexpected(saved.error());
        return std::unexpected(std::format(
            "The note changed while you were editing it, so it was left as it is. Your edit is "
            "saved in {}.", saved->string()));
    }
    std::string next(text);
    if (front_matter_span(next).closed) next = set_front_matter_fields(next, {{"updated", now_iso8601()}});
    Note located;
    located.path = *path;
    return write_existing(located, next);
}

std::expected<Note, std::string> NoteStore::complete_item(std::string_view id, std::size_t line,
                                                         std::string_view item_text) const {
    const auto path = path_of(id);
    if (!path) return std::unexpected(path.error());
    const auto lock = lock_notebook(directory_);
    if (!lock) return std::unexpected(lock.error());
    const auto text = read_text(*path, kMaxNoteBytes);
    if (!text) return std::unexpected(text.error());
    const auto items = open_items(*text);
    const bool open_task = std::ranges::any_of(items, [&](const OpenItem& item) {
        return item.line == line && (item_text.empty() || item.text == item_text)
            && (item.kind == OpenItemKind::Checkbox || item.kind == OpenItemKind::LogseqTask);
    });
    auto marked = open_task ? mark_item_done(*text, line) : std::nullopt;
    if (!marked) {
        return std::unexpected(std::format(
            "Line {} of '{}' holds no open task box any more; the note may have changed.", line, id));
    }
    if (front_matter_span(*marked).closed) {
        marked = set_front_matter_fields(*marked, {{"updated", now_iso8601()}});
    }
    Note located;
    located.path = *path;
    return write_existing(located, *marked);
}

namespace {

constexpr std::string_view kMarkerOpen = "<!-- filo:fork=";
constexpr std::string_view kMarkerClose = "-->";

/// The [begin, end) of one-based @p line in @p text, without its newline.
std::optional<std::pair<std::size_t, std::size_t>> line_span(std::string_view text, std::size_t line) {
    if (line == 0) return std::nullopt;
    std::size_t begin = 0;
    for (std::size_t current = 1; current < line; ++current) {
        const auto end = text.find('\n', begin);
        if (end == std::string_view::npos) return std::nullopt;
        begin = end + 1;
    }
    if (begin > text.size()) return std::nullopt;
    auto end = std::min(text.find('\n', begin), text.size());
    if (end > begin && text[end - 1] == '\r') --end;
    return std::pair{begin, end};
}

/// The one-based line of @p text that carries fork @p fork_id's marker.
std::optional<std::size_t> marked_line(std::string_view text, std::string_view fork_id) {
    std::size_t line = 1;
    for (std::size_t begin = 0; begin <= text.size(); ++line) {
        const auto end = std::min(text.find('\n', begin), text.size());
        if (item_fork_marker(text.substr(begin, end - begin)) == fork_id) return line;
        if (end == text.size()) break;
        begin = end + 1;
    }
    return std::nullopt;
}

} // namespace

std::optional<std::string> item_fork_marker(std::string_view line) {
    const auto open = line.find(kMarkerOpen);
    if (open == std::string_view::npos) return std::nullopt;
    const auto start = open + kMarkerOpen.size();
    const auto close = line.find(kMarkerClose, start);
    if (close == std::string_view::npos) return std::nullopt;
    auto id = trim_ascii_view(line.substr(start, close - start));
    if (id.empty()) return std::nullopt;
    return std::string(id);
}

std::string with_item_fork_marker(std::string_view line, std::string_view fork_id) {
    std::string out(line);
    if (const auto open = out.find(kMarkerOpen); open != std::string::npos) {
        const auto close = out.find(kMarkerClose, open + kMarkerOpen.size());
        auto from = open;
        while (from > 0 && out[from - 1] == ' ') --from;
        out.erase(from, close == std::string::npos ? std::string::npos
                                                   : close + kMarkerClose.size() - from);
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    if (!fork_id.empty()) out += std::format(" {}{} {}", kMarkerOpen, fork_id, kMarkerClose);
    return out;
}

std::expected<Note, std::string> NoteStore::mark_item(std::string_view id, std::size_t line,
                                                      std::string_view item_text,
                                                      std::string_view fork_id) const {
    const auto path = path_of(id);
    if (!path) return std::unexpected(path.error());
    const auto lock = lock_notebook(directory_);
    if (!lock) return std::unexpected(lock.error());
    const auto text = read_text(*path, kMaxNoteBytes);
    if (!text) return std::unexpected(text.error());
    const auto items = open_items(*text, OpenItemOptions{.min_task_chars = 1});
    const bool same = std::ranges::any_of(items, [&](const OpenItem& item) {
        return item.line == line && item.text == item_text
            && (item.kind == OpenItemKind::Checkbox || item.kind == OpenItemKind::LogseqTask);
    });
    const auto span = same ? line_span(*text, line) : std::nullopt;
    if (!span) {
        return std::unexpected(std::format(
            "Line {} of '{}' no longer holds the open item \"{}\"; the note changed.", line, id, item_text));
    }
    const auto current_line = std::string_view(*text).substr(span->first, span->second - span->first);
    if (const auto taken = item_fork_marker(current_line)) {
        return std::unexpected(std::format("The item \"{}\" is already taken by fork {}.", item_text, *taken));
    }
    std::string next(*text);
    next.replace(span->first, span->second - span->first,
                 with_item_fork_marker(std::string_view(*text).substr(span->first, span->second - span->first),
                                       fork_id));
    if (front_matter_span(next).closed) next = set_front_matter_fields(next, {{"updated", now_iso8601()}});
    Note located;
    located.path = *path;
    return write_existing(located, next);
}

std::expected<Note, std::string> NoteStore::complete_marked_item(std::string_view id,
                                                                 std::string_view fork_id) const {
    const auto path = path_of(id);
    if (!path) return std::unexpected(path.error());
    const auto lock = lock_notebook(directory_);
    if (!lock) return std::unexpected(lock.error());
    const auto text = read_text(*path, kMaxNoteBytes);
    if (!text) return std::unexpected(text.error());
    const auto line = marked_line(*text, fork_id);
    auto marked = line ? mark_item_done(*text, *line) : std::nullopt;
    if (!marked) {
        return std::unexpected(std::format("No open item of '{}' names fork {} any more.", id, fork_id));
    }
    if (front_matter_span(*marked).closed) {
        marked = set_front_matter_fields(*marked, {{"updated", now_iso8601()}});
    }
    Note located;
    located.path = *path;
    return write_existing(located, *marked);
}

std::expected<void, std::string> NoteStore::remove(std::string_view id) const {
    const auto path = path_of(id);
    if (!path) return std::unexpected(path.error());
    const auto lock = lock_notebook(directory_);
    if (!lock) return std::unexpected(lock.error());
    auto target = directory_ / ".trash" / path->lexically_relative(directory_);
    std::error_code error;
    fs::create_directories(target.parent_path(), error);
    if (error) return std::unexpected(std::format("Cannot create '{}': {}", target.parent_path().string(), error.message()));
    const auto stem = target.stem().string();
    const auto extension = target.extension().string();
    for (int attempt = 1; fs::exists(fs::symlink_status(target, error)); ++attempt) {
        target.replace_filename(std::format("{}-{}-{}{}", stem, core::utils::time::local_text(std::chrono::system_clock::now(), "%Y%m%d-%H%M%S"), attempt, extension));
    }
    fs::rename(*path, target, error);
    if (error) return std::unexpected(std::format("Cannot move '{}' to the trash: {}", path->string(), error.message()));
    return {};
}

std::expected<Note, std::string> NoteStore::import_document(const fs::path& source,
                                                            ImportMode mode) const {
    std::error_code error;
    const auto absolute = fs::weakly_canonical(fs::absolute(source, error), error);
    const auto origin = absolute.empty() ? source : absolute;
    const bool folder = fs::is_directory(origin, error);
    if (folder && mode == ImportMode::Whole) {
        return std::unexpected("A folder is imported as its open items: use the open items mode.");
    }

    if (mode == ImportMode::Whole) {
        if (!is_text_import(origin)) {
            return std::unexpected(std::format(
                "'{}' is not a Markdown or text file. Filo imports .md, .markdown and .txt.",
                origin.string()));
        }
        const auto text = read_text(origin, kMaxNoteBytes);
        if (!text) return std::unexpected(text.error());
        if (text->find('\0') != std::string::npos) {
            return std::unexpected(std::format("'{}' looks binary.", origin.string()));
        }
        const auto parsed = parse_note(*text, origin.stem().string());
        if (trim_ascii_view(parsed.body).empty()) {
            return std::unexpected(std::format("'{}' holds no text to import.", origin.string()));
        }
        return create(NoteDraft{
            .title = parsed.title,
            .body = parsed.body,
            .source = "import",
            .origin = origin.string(),
            .tags = parsed.tags,
        });
    }

    // Open items, from one document or every document in a folder.
    constexpr std::size_t kMaxFiles = 2000;
    constexpr std::size_t kMaxTotalBytes = 32 * 1024 * 1024;
    constexpr int kMaxFolderDepth = 6;
    std::vector<fs::path> files;
    if (folder) {
        fs::recursive_directory_iterator it(origin, fs::directory_options::skip_permission_denied, error);
        if (error) return std::unexpected(std::format("Cannot read '{}': {}", origin.string(), error.message()));
        for (const fs::recursive_directory_iterator end; it != end && files.size() < kMaxFiles;
             it.increment(error)) {
            if (error) break;
            const auto name = it->path().filename().string();
            if (it->is_directory(error)) {
                if (name.starts_with('.') || name == "node_modules" || it.depth() + 1 >= kMaxFolderDepth) {
                    it.disable_recursion_pending();
                }
                continue;
            }
            if (!name.starts_with('.') && !it->is_symlink(error) && it->is_regular_file(error)
                && is_text_import(it->path())) {
                files.push_back(it->path());
            }
        }
        std::ranges::sort(files);
    } else {
        files.push_back(origin);
    }

    std::string body;
    std::size_t total = 0;
    std::size_t count = 0;
    std::size_t sources = 0;
    for (const auto& file : files) {
        auto text = read_text(file, kMaxNoteBytes);
        if (!text) {
            if (!folder) return std::unexpected(text.error());
            continue;
        }
        if (text->find('\0') != std::string::npos) continue;
        total += text->size();
        if (total > kMaxTotalBytes) break;
        auto extension = file.extension().string();
        std::ranges::transform(extension, extension.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const bool markdown = extension == ".md" || extension == ".markdown";
        const auto items = open_items(*text, {.markdown_comments = markdown});
        if (items.empty()) continue;
        ++sources;
        if (folder) body += std::format("{}## {}\n\n", body.empty() ? "" : "\n",
                                        file.lexically_relative(origin).generic_string());
        std::string heading;
        for (const auto& item : items) {
            if (item.heading != heading && !item.heading.empty()) {
                if (!body.empty() && !body.ends_with("\n\n")) body += '\n';
                body += std::format("*{}*\n", item.heading);
            }
            heading = item.heading;
            body += std::format("- [ ] {} ({})\n", without_list_marker(item.text),
                                line_link(file, item.line));
            ++count;
        }
    }
    if (count == 0) {
        return std::unexpected(std::format("No open items found in '{}'.", origin.string()));
    }
    const auto title = folder
        ? std::format("Open items from {} ({} in {} files)", origin.filename().string(), count, sources)
        : std::format("Open items from {}", origin.filename().string());
    return create(NoteDraft{
        .title = title,
        .body = body,
        .source = "import",
        .origin = origin.string(),
    });
}

Imported import_documents(const NoteStore& store, const std::vector<fs::path>& paths, ImportMode file_mode,
                          bool queue) {
    Imported imported;
    for (const auto& path : paths) {
        std::error_code ec;
        auto note = store.import_document(path, fs::is_directory(path, ec) ? ImportMode::OpenItems : file_mode);
        if (note && queue) note = store.update(note->id, {.queued = true});
        if (note) imported.notes.push_back(std::move(*note));
        else imported.errors.push_back(note.error());
    }
    return imported;
}

} // namespace core::notes
