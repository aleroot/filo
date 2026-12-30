#include "NoteCommand.hpp"
#include "../agent/Agent.hpp"

#include "ModelInUseNotice.hpp"
#include "core/context/ContextMentions.hpp"
#include "core/context/MentionPathUtils.hpp"
#include "core/notes/Answers.hpp"
#include "core/notes/NoteStore.hpp"
#include "core/notes/OpenItems.hpp"
#include "core/utils/PathUtils.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <charconv>
#include <format>

namespace core::commands {
namespace {

using core::utils::str::trim_ascii_view;

using core::notes::NoteStore;

/// A path as typed: quotes around it removed, `~` expanded.
[[nodiscard]] std::filesystem::path typed_path(std::string_view text) {
    text = trim_ascii_view(text);
    if (text.size() >= 2 && (text.front() == '"' || text.front() == '\'') && text.back() == text.front()) {
        text = text.substr(1, text.size() - 2);
    }
    return core::utils::path::expand_user_path(text);
}

/// The documents an import names: files dragged into the prompt (which
/// become `@` mentions), several paths pasted as a shell would quote them, or
/// one path as typed, spaces and all.
[[nodiscard]] std::vector<std::filesystem::path> typed_paths(std::string_view text) {
    text = trim_ascii_view(text);
    std::vector<std::filesystem::path> out;
    if (text.starts_with('@')) {
        std::size_t covered = 0;
        for (const auto& mention : core::context::scan_mentions(text)) {
            if (!trim_ascii_view(text.substr(covered, mention.begin - covered)).empty()) break;
            out.push_back(core::utils::path::expand_user_path(mention.raw_path));
            covered = mention.end;
        }
        if (!out.empty() && trim_ascii_view(text.substr(covered)).empty()) return out;
        out.clear();
    }
    if (const auto pasted = core::context::pasted_paths(text)) {
        for (const auto& path : *pasted) out.emplace_back(path);
        return out;
    }
    return {typed_path(text)};
}

constexpr std::string_view kUsage =
    "\nℹ  Usage:\n"
    "  /note                       Open the notes panel (Ctrl+Q)\n"
    "  /note <text>                Save a note; its first line is the title\n"
    "  /note answer [i]            Save an answer: -1 the latest (default), -2 the one before,\n"
    "                              1 the first, 2 the second\n"
    "  /note import <path>         Copy a Markdown or text document into a note (or drag files in)\n"
    "  /note import --items <path> Collect the open items of a document or folder\n"
    "  /note list                  List this project's notes\n"
    "  /note work [on|off]         Work mode: start each queued note as a fork (q queues one)\n"
    "  /note work until 07:30      Work unattended until then: pick notes when the queue is\n"
    "                              empty, spend expiring quota first, write a report at the end\n"
    "  /note work for 6h           The same, for a while; /note work until uses the end time setting\n"
    "  Notes are Markdown files in .filo/notes.\n";

[[nodiscard]] std::string describe(const core::notes::Note& note) {
    std::string line = std::format("  {}  {}", note.id, note.title);
    if (note.status != core::notes::NoteStatus::Open) {
        line += std::format("  · {}", core::notes::to_string(note.status));
    }
    const auto open = core::notes::open_items(note.body).size();
    if (open > 0) line += std::format("  · {} open item{}", open, open == 1 ? "" : "s");
    if (note.queued) line += "  · queued";
    else if (!note.fork.empty()) line += "  · fork " + note.fork;
    if (!note.problem.empty()) line += "  · ⚠ " + note.problem;
    return line;
}

class NoteCommand final : public Command {
public:
    std::string get_name() const override { return "/note"; }
    std::vector<std::string> get_aliases() const override { return {"/notes"}; }
    std::string get_description() const override {
        return "Open the project's notes, or save text, an answer or a document as a note";
    }
    bool accepts_arguments() const override { return true; }

    void execute(const CommandContext& ctx) override {
        ctx.clear_input_fn();
        const auto first_space = trim_ascii_view(ctx.text).find_first_of(" \t\r\n");
        const auto request = parse_note_request(
            first_space == std::string_view::npos ? std::string_view{} : trim_ascii_view(ctx.text).substr(first_space));

        if (request.kind == NoteRequest::Kind::Help) {
            ctx.append_history_fn(std::string(kUsage));
            return;
        }
        if (request.kind == NoteRequest::Kind::Work) {
            if (!ctx.set_work_mode_fn) {
                ctx.append_history_fn("\n✗  Work mode needs the interactive app: it runs notes as forks.\n");
                return;
            }
            const auto result = ctx.set_work_mode_fn(request.work);
            ctx.append_history_fn(std::format("\n{}{}\n", result_mark(result.ok, result.message), result.message));
            return;
        }
        if (request.kind == NoteRequest::Kind::Panel && ctx.open_notes_panel_fn
            && ctx.open_notes_panel_fn()) {
            return;
        }
        if (!ctx.agent) {
            ctx.append_history_fn("\n✗  Notes need a project: no session is active.\n");
            return;
        }
        const auto store = NoteStore::for_workspace(
            ctx.agent->session_context_snapshot().workspace_view().primary());

        switch (request.kind) {
        case NoteRequest::Kind::Panel:
        case NoteRequest::Kind::List: list(ctx, store); return;
        case NoteRequest::Kind::Help:
        case NoteRequest::Kind::Work: return;
        case NoteRequest::Kind::Write:
            report(ctx, store.create({.title = {}, .body = request.text, .source = "typed"}), "Saved");
            return;
        case NoteRequest::Kind::Answer: {
            const auto history = ctx.agent->get_history();
            const auto answers = core::notes::conversation_answers(history);
            if (answers.empty()) {
                ctx.append_history_fn("\nℹ  There is no answer to save yet.\n");
                return;
            }
            // Indexed from either end, without 0: 1 the first, -1 the latest.
            // answers is newest first, so -1 is its front.
            const auto count = static_cast<long long>(answers.size());
            if (request.answer == 0 || request.answer > count || request.answer < -count) {
                ctx.append_history_fn(std::format(
                    "\n✗  This conversation has {} answer{}; /note answer {} names none "
                    "(1 to {} from the first, -1 to -{} from the latest).\n",
                    count, count == 1 ? "" : "s", request.answer, count, count));
                return;
            }
            const auto newest_first = request.answer < 0 ? -request.answer - 1 : count - request.answer;
            report(ctx,
                   store.create(core::notes::answer_note(answers[static_cast<std::size_t>(newest_first)],
                                                         ctx.agent->session_id())),
                   "Saved the answer as");
            return;
        }
        case NoteRequest::Kind::Import: {
            const auto imported = core::notes::import_documents(
                store, request.paths,
                request.open_items ? core::notes::ImportMode::OpenItems : core::notes::ImportMode::Whole, false);
            for (const auto& note : imported.notes) report(ctx, note, "Imported");
            for (const auto& error : imported.errors) report(ctx, std::unexpected(error), "Imported");
            return;
        }
        }
    }

private:
    static void report(const CommandContext& ctx,
                       const std::expected<core::notes::Note, std::string>& result,
                       std::string_view verb) {
        if (!result) {
            ctx.append_history_fn(std::format("\n{}{}\n", result_mark(false, result.error()), result.error()));
            return;
        }
        ctx.append_history_fn(std::format("\n✓  {} note “{}” ({}). Ctrl+Q or /note opens your notes.\n",
                                          verb, result->title, result->path.string()));
    }

    static void list(const CommandContext& ctx, const NoteStore& store) {
        const auto notes = store.list();
        if (!notes) {
            ctx.append_history_fn(std::format("\n✗  {}\n", notes.error()));
            return;
        }
        if (notes->empty()) {
            ctx.append_history_fn(std::format(
                "\nℹ  No notes yet in {}. Save one with /note <text> or /note answer.\n",
                store.directory().string()));
            return;
        }
        constexpr std::size_t kListed = 40;
        std::string out = std::format("\n[Notes · {}]\n", store.directory().string());
        std::size_t shown = 0;
        for (const auto& note : *notes) {
            if (note.status == core::notes::NoteStatus::Archived) continue;
            if (shown++ == kListed) break;
            out += describe(note) + "\n";
        }
        const auto archived = static_cast<std::size_t>(std::ranges::count_if(*notes, [](const auto& note) {
            return note.status == core::notes::NoteStatus::Archived;
        }));
        if (notes->size() - archived > kListed) {
            out += std::format("  … {} more\n", notes->size() - archived - kListed);
        }
        if (archived > 0) out += std::format("  ({} archived)\n", archived);
        ctx.append_history_fn(out);
    }
};

} // namespace

NoteRequest parse_note_request(std::string_view arguments) {
    arguments = trim_ascii_view(arguments);
    if (arguments.empty()) return {};
    const auto space = arguments.find_first_of(" \t\r\n");
    const auto verb = arguments.substr(0, space);
    const auto rest = space == std::string_view::npos ? std::string_view{} : trim_ascii_view(arguments.substr(space));

    if ((verb == "help" || verb == "--help" || verb == "-h") && rest.empty()) {
        return {.kind = NoteRequest::Kind::Help};
    }
    if ((verb == "list" || verb == "ls") && rest.empty()) return {.kind = NoteRequest::Kind::List};
    if (verb == "work" && (rest.empty() || rest == "on" || rest == "off")) {
        return {.kind = NoteRequest::Kind::Work,
                .work = {.on = rest.empty() ? std::nullopt : std::optional<bool>(rest == "on")}};
    }
    // An end time: `work until 07:30`, `work for 6h`, `work until` (the
    // end time setting).
    if (verb == "work" && (rest == "until" || rest.starts_with("until ") || rest.starts_with("for "))) {
        const auto when = rest == "until" ? std::string_view{} : trim_ascii_view(rest.substr(rest.find(' ')));
        if (when.find_first_of(" \t\r\n") == std::string_view::npos && (!when.empty() || rest == "until")) {
            return {.kind = NoteRequest::Kind::Work,
                    .work = {.on = true,
                             .until = when.empty() ? std::string(kWorkUntilEndTime) : std::string(when)}};
        }
    }
    if (verb == "answer" || verb == "response") {
        long long index = -1;
        if (rest.empty()) return {.kind = NoteRequest::Kind::Answer, .answer = -1};
        const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), index);
        if (error == std::errc{} && end == rest.data() + rest.size()) {
            return {.kind = NoteRequest::Kind::Answer, .answer = index};
        }
    }
    if (verb == "import" && !rest.empty()) {
        std::string_view path = rest;
        bool items = false;
        for (const std::string_view flag : {"--items", "--open-items"}) {
            if (path.starts_with(flag) && (path.size() == flag.size() || path[flag.size()] == ' ')) {
                items = true;
                path = trim_ascii_view(path.substr(flag.size()));
            } else if (path.ends_with(flag) && path.size() > flag.size()
                       && path[path.size() - flag.size() - 1] == ' ') {
                items = true;
                path = trim_ascii_view(path.substr(0, path.size() - flag.size()));
            }
        }
        if (!path.empty()) {
            return {.kind = NoteRequest::Kind::Import, .paths = typed_paths(path), .open_items = items};
        }
    }
    return {.kind = NoteRequest::Kind::Write, .text = std::string(arguments)};
}

std::unique_ptr<Command> make_note_command() { return std::make_unique<NoteCommand>(); }

} // namespace core::commands
