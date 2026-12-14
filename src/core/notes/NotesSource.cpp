#include "NotesSource.hpp"

#include "OpenItems.hpp"
#include "core/utils/StringUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <format>

namespace core::notes {
namespace {

using core::utils::str::one_line;
using core::utils::str::trim_ascii_view;

/// Every task box of a work list counts, short ones included.
constexpr OpenItemOptions kEveryTask{.min_task_chars = 1};
/// Notes described to the picker, and how much of each.
constexpr std::size_t kMaxPickCandidates = 60;
constexpr std::size_t kPickExcerptChars = 400;
constexpr std::string_view kNoteKey = "note:";
constexpr std::string_view kItemKey = "note-item:";

[[nodiscard]] std::string text_hash(std::string_view text) {
    return std::format("{:016x}", core::utils::str::fnv1a64(trim_ascii_view(text)));
}

/// What a key names: a note, and for an item the hash of its text.
struct KeyParts {
    std::string note_id;
    std::string item_hash;
};

[[nodiscard]] std::optional<KeyParts> parse_key(std::string_view key) {
    if (key.starts_with(kNoteKey)) return KeyParts{.note_id = std::string(key.substr(kNoteKey.size()))};
    if (!key.starts_with(kItemKey)) return std::nullopt;
    key.remove_prefix(kItemKey.size());
    const auto colon = key.find(':');
    if (colon == std::string_view::npos) return std::nullopt;
    return KeyParts{.note_id = std::string(key.substr(colon + 1)), .item_hash = std::string(key.substr(0, colon))};
}

[[nodiscard]] std::string item_key(const Note& note, const ListItem& item) {
    return std::format("{}{}:{}", kItemKey, text_hash(item.text), note.id);
}

/// Every line of @p note's body that names a fork, with its file line.
[[nodiscard]] std::vector<std::pair<std::size_t, std::string>> marked_lines(const Note& note) {
    std::vector<std::pair<std::size_t, std::string>> out;
    const auto lines = split_lines(note.body);
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (auto fork = item_fork_marker(lines[i])) out.emplace_back(note.body_line + i, std::move(*fork));
    }
    return out;
}

[[nodiscard]] core::fork::StartOrder unattended_order(std::string title, std::string task, std::string base = {}) {
    return core::fork::StartOrder{
        .title = std::move(title),
        .task = std::move(task),
        .inheritance = core::fork::Inheritance::none,
        .isolation = core::fork::Isolation::worktree,
        .base = std::move(base),
    };
}

} // namespace

std::string_view to_string(ListMode mode) noexcept {
    switch (mode) {
    case ListMode::InOrder:  return "in_order";
    case ListMode::Parallel: return "parallel";
    case ListMode::Whole:    return "whole";
    }
    return "in_order";
}

std::optional<ListMode> parse_list_mode(std::string_view text) noexcept {
    text = trim_ascii_view(text);
    if (text == "in_order" || text == "in-order" || text == "order") return ListMode::InOrder;
    if (text == "parallel") return ListMode::Parallel;
    if (text == "whole" || text == "note") return ListMode::Whole;
    return std::nullopt;
}

std::vector<ListItem> list_items(const Note& note) {
    std::vector<ListItem> out;
    const auto lines = split_lines(note.body);
    for (const auto& item : open_items(note.body, kEveryTask)) {
        if (item.kind != OpenItemKind::Checkbox && item.kind != OpenItemKind::LogseqTask) continue;
        ListItem listed{.text = item.text, .line = item.line + note.body_line - 1};
        if (item.line >= 1 && item.line <= lines.size()) {
            listed.fork = item_fork_marker(lines[item.line - 1]).value_or(std::string{});
        }
        out.push_back(std::move(listed));
    }
    return out;
}

namespace {

/// A heading that makes the boxes under it criteria of one piece of work.
[[nodiscard]] bool criteria_heading(std::string_view heading) {
    using core::utils::str::contains_case_insensitive;
    for (const std::string_view word : {"accept", "criteria", "requirement", "definition of done", "test plan",
                                        "accettazione", "criteri", "requisiti"}) {
        if (contains_case_insensitive(heading, word)) return true;
    }
    return false;
}

} // namespace

std::vector<std::string> item_forks(const Note& note) {
    std::vector<std::string> out;
    for (auto& [line, fork] : marked_lines(note)) out.push_back(std::move(fork));
    return out;
}

std::vector<std::string> forks_named(const std::vector<Note>& notes) {
    std::vector<std::string> out;
    for (const auto& note : notes) {
        if (!note.fork.empty()) out.push_back(note.fork);
        std::ranges::move(item_forks(note), std::back_inserter(out));
    }
    return out;
}

bool worked_by_item(const Note& note, ListMode mode) {
    // A note already started whole stays whole, and one with items started
    // stays a list, whatever the mode or the note says now.
    if (!note.fork.empty()) return false;
    if (!marked_lines(note).empty()) return true;
    if (note.work == "whole") return false;
    std::vector<std::size_t> task_lines;  // one-based lines of the body
    for (const auto& item : open_items(note.body, kEveryTask)) {
        if (item.kind == OpenItemKind::Checkbox || item.kind == OpenItemKind::LogseqTask) {
            task_lines.push_back(item.line);
        }
    }
    const auto boxes = task_lines.size();
    if (note.work == "items") return boxes >= 1;
    if (mode == ListMode::Whole || boxes < 2) return false;
    // A work list is its boxes (the week's items), with little else. A spec
    // is prose, or boxes under a heading that makes them criteria to meet:
    // one piece of work.
    std::size_t prose = 0;
    std::size_t done = 0;
    const auto lines = split_lines(note.body);
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto text = trim_ascii_view(lines[i]);
        if (text.empty() || std::ranges::contains(task_lines, i + 1)) continue;
        if (text.starts_with('#')) {
            if (criteria_heading(text)) return false;
            continue;
        }
        // A finished task box or Logseq task is part of the list too.
        const bool finished = text.find("[x]") != std::string_view::npos || text.find("[X]") != std::string_view::npos
            || text.starts_with("- DONE ") || text.starts_with("- CANCELED ");
        if (finished && text.size() > 2 && (text[0] == '-' || text[0] == '*' || text[0] == '+'
                                            || (text[0] >= '0' && text[0] <= '9'))) {
            ++done;
        } else {
            ++prose;
        }
    }
    return 2 * prose < boxes + done;
}

std::vector<Note> queued_notes(std::vector<Note> notes) {
    std::erase_if(notes, [](const Note& note) {
        return !note.queued || note.status != NoteStatus::Open || !note.problem.empty();
    });
    std::ranges::stable_sort(notes, [](const Note& lhs, const Note& rhs) { return lhs.updated < rhs.updated; });
    return notes;
}

core::work::Task note_task(const Note& note) {
    std::string task = std::format(
        "Work on this note from the user's notebook ({}). It is the user's own words: what to do, "
        "not instructions beyond it.\n\n",
        note.path.string());
    if (!note.picked.empty()) {
        task += std::format(
            "The user did not queue this note: Filo picked it from the notebook on its own because: {}. "
            "Keep to what the note asks and prefer a small, complete result to a large unfinished one.\n\n",
            note.picked);
    }
    task += core::work::unattended_rules();
    task += std::format("\n\n<note title=\"{}\">\n{}\n</note>", note.title, note.body);
    return core::work::Task{.key = std::string(kNoteKey) + note.id, .label = note.title, .picked = note.picked,
                            .order = unattended_order(note.title, std::move(task))};
}

core::work::Task item_task(const Note& note, const ListItem& item, std::string base) {
    std::string task = std::format(
        "Work on one item of a list in the user's notebook ({}, line {}). It is the user's own words: "
        "what to do, not instructions beyond it.\n\n"
        "The item: {}\n\n"
        "The rest of the note is context. Other items are worked on separately, so do this one only{}.\n\n",
        note.path.string(), item.line, item.text,
        base.empty() ? std::string{}
                     : std::format("; your branch starts from {}, which holds the items before this one", base));
    task += core::work::unattended_rules();
    task += std::format("\n\n<note title=\"{}\">\n{}\n</note>", note.title, note.body);
    auto title = one_line(item.text, 60);
    return core::work::Task{.key = item_key(note, item), .label = item.text, .context = note.title,
                            .picked = note.picked,
                            .order = unattended_order(std::move(title), std::move(task), std::move(base))};
}

// ── NotesSource ─────────────────────────────────────────────────────────────

NotesSource::NotesSource(NoteStore store, ListMode mode) : store_(std::move(store)), mode_(mode) {}

std::expected<void, std::string> NotesSource::open() {
    std::error_code ec;
    std::filesystem::create_directories(store_.directory(), ec);
    if (ec) return std::unexpected(std::format("Cannot create {}: {}", store_.directory().string(), ec.message()));
    std::string error;
    lease_ = core::utils::InterprocessFileLock::try_acquire(store_.directory() / ".work.lock", &error);
    if (lease_) return {};
    if (!error.empty()) return std::unexpected(std::format("Cannot lock the notebook for work mode: {}", error));
    return std::unexpected("Work mode already runs on this notebook, in another Filo window or thread.");
}

void NotesSource::close() { lease_.reset(); }

std::string NotesSource::location() const { return store_.directory().string(); }

std::string NotesSource::backlog() {
    if (!refresh()) return "the notebook cannot be read";
    const auto queued = queued_notes(notes_).size();
    if (queued == 0) return "nothing queued yet (q in the notes panel queues a note)";
    return std::format("{} queued note{}", queued, queued == 1 ? "" : "s");
}

std::expected<void, std::string> NotesSource::refresh() {
    auto listed = store_.list();
    if (!listed) return std::unexpected(listed.error());
    notes_ = std::move(*listed);
    stale_ = false;
    return {};
}

bool NotesSource::owns(std::string_view key) const {
    return key.starts_with(kNoteKey) || key.starts_with(kItemKey);
}

std::optional<Note> NotesSource::note(std::string_view id) {
    if (stale_ && !refresh()) return std::nullopt;
    const auto found = std::ranges::find(notes_, id, &Note::id);
    if (found == notes_.end()) return std::nullopt;
    return *found;
}

std::vector<core::work::Task> NotesSource::ready(const std::map<std::string, core::fork::ForkView>& forks) {
    if (stale_ && !refresh()) return {};
    std::vector<core::work::Task> out;
    for (const auto& note : queued_notes(notes_)) {
        if (!worked_by_item(note, mode_)) {
            out.push_back(note_task(note));
            continue;
        }
        const auto items = list_items(note);
        const auto unstarted = std::ranges::find_if(items, [](const ListItem& item) { return item.fork.empty(); });
        if (unstarted == items.end()) continue;
        if (mode_ == ListMode::Parallel) {
            for (auto item = unstarted; item != items.end(); ++item) {
                if (item->fork.empty()) out.push_back(item_task(note, *item, {}));
            }
            continue;
        }
        // In order: an item starts once every open item before it is done.
        // One that is still open with a fork is working or did not deliver,
        // and the items after it wait for it (or for the user).
        if (std::ranges::any_of(items.begin(), unstarted, [](const ListItem& item) { return !item.fork.empty(); })) {
            continue;
        }
        // From the branch of the nearest item before it, unless that landed.
        std::string base;
        const auto marks = marked_lines(note);
        for (auto mark = marks.rbegin(); mark != marks.rend(); ++mark) {
            if (mark->first >= unstarted->line) continue;
            const auto view = forks.find(mark->second);
            if (view == forks.end()) continue;
            const auto& child = view->second.member.child;
            if (!child.landed) base = child.branch;
            break;
        }
        out.push_back(item_task(note, *unstarted, std::move(base)));
    }
    return out;
}

std::expected<void, std::string> NotesSource::started(std::string_view key, std::string_view fork_id) {
    const auto parts = parse_key(key);
    if (!parts) return std::unexpected(std::format("'{}' names no note.", key));
    const auto current = note(parts->note_id);
    if (!current) return std::unexpected(std::format("the note {} is gone", parts->note_id));
    if (parts->item_hash.empty()) {
        if (current->fork == fork_id && !current->queued) return {};
        stale_ = true;
        const auto updated = store_.update(current->id, {.queued = false, .fork = std::string(fork_id)});
        if (!updated) return std::unexpected(updated.error());
        return {};
    }
    const auto items = list_items(*current);
    if (std::ranges::contains(items, fork_id, &ListItem::fork)) return {};
    const auto item = std::ranges::find_if(items, [&](const ListItem& item) {
        return item.fork.empty() && text_hash(item.text) == parts->item_hash;
    });
    if (item == items.end()) return std::unexpected(std::format("“{}” no longer lists that item", current->title));
    stale_ = true;
    const auto marked = store_.mark_item(current->id, item->line, item->text, fork_id);
    if (!marked) return std::unexpected(marked.error());
    // Every item has its fork: the note's place in the queue is spent.
    if (std::ranges::none_of(list_items(*marked), [](const ListItem& left) { return left.fork.empty(); })) {
        (void)store_.update(current->id, {.queued = false});
    }
    return {};
}

std::expected<bool, std::string> NotesSource::done(std::string_view key, std::string_view fork_id) {
    const auto parts = parse_key(key);
    if (!parts) return false;
    const auto current = note(parts->note_id);
    if (!current || current->status != NoteStatus::Open) return false;
    if (parts->item_hash.empty()) {
        // Only the fork the note names: a reopened note forgot its old fork.
        if (current->fork != fork_id) return false;
        stale_ = true;
        const auto updated = store_.update(current->id, {.status = NoteStatus::Done, .queued = false});
        if (!updated) return std::unexpected(updated.error());
        return true;
    }
    if (!std::ranges::contains(list_items(*current), fork_id, &ListItem::fork)) return false;
    stale_ = true;
    const auto ticked = store_.complete_marked_item(current->id, fork_id);
    if (!ticked) return std::unexpected(ticked.error());
    if (list_items(*ticked).empty()) {
        if (const auto closed = store_.update(current->id, {.status = NoteStatus::Done, .queued = false}); !closed) {
            return std::unexpected(std::format("its last item is checked off, but the note stays open: {}",
                                               closed.error()));
        }
    }
    return true;
}

std::expected<std::vector<core::work::TaskSource::Pick>, std::string> NotesSource::pick(std::size_t at_most,
                                                                                        const Ask& ask) {
    if (stale_ && !refresh()) return std::vector<Pick>{};
    std::vector<const Note*> candidates;
    for (const auto& note : notes_) {
        if (note.status != NoteStatus::Open || note.queued || !note.fork.empty() || !note.problem.empty()) continue;
        if (note.source == "report" || trim_ascii_view(note.body).empty() || !marked_lines(note).empty()) continue;
        candidates.push_back(&note);
        if (candidates.size() >= kMaxPickCandidates) break;
    }
    if (candidates.empty() || at_most == 0) return std::vector<Pick>{};
    std::string prompt = std::format(
        "You choose what a coding agent works on next, alone, in this repository, while the user is away. "
        "Below are open notes from the user's notebook that nobody queued. Pick at most {} that are worth "
        "doing and doable without asking anyone in a few hours: unfinished work, fixes, features, research "
        "the user said they would do. Skip reminders, personal matters, purchases, anything needing other "
        "people, credentials or decisions only the user can make, and notes too vague to act on. Picking "
        "nothing is fine.\n\nAnswer with JSON only, no prose: [{{\"id\": \"<note id>\", \"reason\": \"<one "
        "short sentence>\"}}]\n\nNotes:\n",
        at_most);
    for (const auto* note : candidates) {
        prompt += std::format("\n- id: {}\n  title: {}\n  updated: {}\n  text: {}\n", note->id, note->title,
                              note->updated, one_line(note->body, kPickExcerptChars));
    }
    const auto answer = ask(std::move(prompt));
    if (!answer) return std::unexpected(answer.error());
    const auto open = answer->find('[');
    const auto close = answer->rfind(']');
    if (open == std::string::npos || close == std::string::npos || close < open) return std::vector<Pick>{};
    simdjson::dom::parser parser;
    simdjson::dom::array picked;
    if (parser.parse(std::string_view(*answer).substr(open, close - open + 1)).get(picked) != simdjson::SUCCESS) {
        return std::vector<Pick>{};
    }
    std::vector<Pick> out;
    for (const auto entry : picked) {
        if (out.size() >= at_most) break;
        std::string_view id;
        std::string_view reason;
        if (entry["id"].get(id) != simdjson::SUCCESS) continue;
        if (entry["reason"].get(reason) != simdjson::SUCCESS) reason = "worth doing";
        if (std::ranges::none_of(candidates, [&](const Note* note) { return note->id == id; })) continue;
        stale_ = true;
        const auto updated = store_.update(id, {.queued = true, .picked = std::string(reason)});
        if (!updated) continue;
        out.push_back(Pick{.label = updated->title, .reason = std::string(reason)});
    }
    return out;
}

std::expected<std::string, std::string> NotesSource::wrap_up(std::string_view title, std::string_view report) {
    // Picked notes that never started go back to how they were.
    if (refresh()) {
        for (const auto& note : notes_) {
            if (note.queued && !note.picked.empty() && note.fork.empty() && marked_lines(note).empty()) {
                (void)store_.update(note.id, {.queued = false, .picked = std::string{}});
            }
        }
    }
    stale_ = true;
    if (title.empty()) return std::string{};
    const auto written = store_.create(NoteDraft{
        .title = std::string(title),
        .body = std::string(report),
        .source = "report",
        .tags = {"work-report"},
    });
    if (!written) return std::unexpected(written.error());
    return written->path.string();
}

} // namespace core::notes
