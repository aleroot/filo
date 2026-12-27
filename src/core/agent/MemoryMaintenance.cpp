#include "MemoryMaintenance.hpp"

#include "AgentMode.hpp"
#include "DelegatedAgentRunner.hpp"
#include "WorkerChain.hpp"
#include "../llm/ProviderFactory.hpp"
#include "../llm/ProviderManager.hpp"
#include "../llm/routing/ModelChainHealth.hpp"
#include "../llm/routing/ModelChainWalk.hpp"
#include "../memory/MemorySystem.hpp"
#include "../session/SessionStore.hpp"
#include "../tools/ToolManager.hpp"
#include "../tools/ToolNames.hpp"
#include "../tools/shell/ShellSessions.hpp"
#include "../utils/ShellCommand.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/TextRelevance.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <filesystem>
#include <format>
#include <regex>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace core::agent {
namespace {

namespace names = core::tools::names;

/// Read-only evidence: code, history, past conversations. The shell runs
/// gated (SessionContext::read_only_shell), enough for git log/show/status.
constexpr std::array kMaintainerTools{
    names::kRead,
    names::kConversation,
    names::kFileSearch,
    names::kGrepSearch,
    names::kListDirectory,
    names::kGetCurrentTime,
    names::kRunTerminalCommand,
    names::kReadToolResult,
};

constexpr int kMaintainerSteps = 30;
/// The source of memories maintenance rewrites: still automatic notes.
constexpr std::string_view kSource = "maintenance";
/// Similar memories shown beside each one, as merge candidates.
constexpr std::size_t kRelatedPerMemory = 2;
constexpr std::size_t kMaxRelatedBytes = 1500;

[[nodiscard]] bool automatic(const core::memory::MemoryEntry& entry) {
    return entry.source == "agent" || entry.source == "background_review"
        || entry.source == "maintenance";
}

[[nodiscard]] std::string iso(std::chrono::system_clock::time_point when) {
    return std::format("{:%Y-%m-%dT%H:%M:%SZ}", std::chrono::floor<std::chrono::seconds>(when));
}

[[nodiscard]] std::string day(std::string_view timestamp) {
    return std::string(timestamp.substr(0, std::min<std::size_t>(10, timestamp.size())));
}

[[nodiscard]] std::string clipped(std::string_view text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) return std::string(text);
    std::size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0U) == 0x80U) --cut;
    return std::string(text.substr(0, cut)) + " […]";
}

/// The ids of the memories most similar to @p entry, best first.
[[nodiscard]] std::vector<std::size_t> related_to(const core::memory::MemoryEntry& entry,
                                                  std::span<const core::memory::MemoryEntry> pool) {
    const core::utils::Bm25Query query(clipped(entry.content, 2000));
    std::vector<std::string_view> documents;
    documents.reserve(pool.size());
    for (const auto& other : pool) documents.emplace_back(other.content);
    const auto scores = query.score(documents);
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < pool.size(); ++i) {
        if (pool[i].id != entry.id && scores[i] > 0.0) order.push_back(i);
    }
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
    if (order.size() > kRelatedPerMemory) order.resize(kRelatedPerMemory);
    return order;
}

[[nodiscard]] std::string describe(const core::memory::MemoryEntry& entry) {
    std::string line = std::format("[{}] updated {}", entry.id,
                                   day(entry.updated_at.empty() ? entry.created_at : entry.updated_at));
    if (!entry.origin_session_id.empty()) {
        line += " · from conversation " + entry.origin_session_id;
        if (entry.origin_message) line += std::format(" message {}", entry.origin_message);
    }
    return line;
}

[[nodiscard]] std::optional<MaintenanceVerdict::Action> action_named(std::string_view name) {
    if (name == "keep") return MaintenanceVerdict::Action::Keep;
    if (name == "edit") return MaintenanceVerdict::Action::Edit;
    if (name == "obsolete" || name == "archive") return MaintenanceVerdict::Action::Obsolete;
    return std::nullopt;
}

[[nodiscard]] std::shared_ptr<core::llm::LLMProvider> acquire_provider(
    const core::config::AppConfig& config,
    const MaintainerSelection& selection,
    const MaintenanceRequest& request) {
    // Maintenance runs beside the conversation, so it needs its own instance:
    // sharing a provider that serializes requests would queue the user's turn.
    if (selection.provider == request.conversation_provider_name && request.conversation_provider) {
        if (auto forked = request.conversation_provider->fork_for_parallel_request()) return forked;
    }
    try {
        if (auto shared = core::llm::ProviderManager::get_instance().get_provider(selection.provider)) {
            if (auto forked = shared->fork_for_parallel_request()) return forked;
        }
    } catch (const std::exception&) {
    }
    if (const auto it = config.providers.find(selection.provider); it != config.providers.end()) {
        return core::llm::ProviderFactory::create_provider(selection.provider, it->second);
    }
    return {};
}


// ── Evidence Filo gathers itself ───────────────────────────────────────────
//
// Measured on the first runs: given only tools, the model kept 25 of 28 filo
// memories that still claimed work was "uncommitted", though every one checked
// had been committed. What a memory says about files is cheap to check
// mechanically, so Filo checks it and puts the result next to the memory.

constexpr std::size_t kMaxPathsPerMemory = 6;

[[nodiscard]] std::string shell_quote(std::string_view value) {
    std::string out = "'";
    for (const char ch : value) {
        if (ch == '\'') out += "'\\''";
        else out += ch;
    }
    return out + "'";
}

/// Output of a read-only git plumbing command; repository helpers (fsmonitor,
/// external diff, textconv) are disabled so checking runs no repository code.
[[nodiscard]] std::optional<std::string> git(const std::filesystem::path& root, std::string_view args) {
    std::string output;
    const auto run = core::utils::process::run_shell_command(
        "git -c core.fsmonitor=false -C " + shell_quote(root.string()) + " " + std::string(args),
        {.working_directory = root},
        [&](std::string_view chunk) { if (output.size() < 64 * 1024) output.append(chunk); });
    if (!run.started || run.exit_code != 0) return std::nullopt;
    while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) output.pop_back();
    return output;
}

[[nodiscard]] std::vector<std::string> mentioned_paths(std::string_view content) {
    // `src/a/Name.cpp`, `Name.hpp`, and the brace form `src/a/Name.{hpp,cpp}`.
    static const std::regex kPath(
        R"((/?(?:[A-Za-z0-9_.@-]+/)*[A-Za-z0-9_@-][A-Za-z0-9_.@-]*)\.(?:\{([A-Za-z0-9,]+)\}|(cpp|hpp|cc|hh|mm|swift|py|tsx|ts|js|rs|go|java|kt|cmake|json|md|yml|yaml|toml|sh|c|h|m))(?![A-Za-z0-9]))");
    std::vector<std::string> paths;
    const auto add = [&](std::string path) {
        if (paths.size() < kMaxPathsPerMemory && std::ranges::find(paths, path) == paths.end()) {
            paths.push_back(std::move(path));
        }
    };
    const std::string text(content);
    for (auto it = std::sregex_iterator(text.begin(), text.end(), kPath); it != std::sregex_iterator(); ++it) {
        const auto& match = *it;
        if (match[2].matched) {
            std::string_view extensions = std::string_view(text).substr(
                static_cast<std::size_t>(match.position(2)), static_cast<std::size_t>(match.length(2)));
            while (!extensions.empty()) {
                const auto comma = extensions.find(',');
                add(match[1].str() + "." + std::string(extensions.substr(0, comma)));
                extensions = comma == std::string_view::npos ? std::string_view{} : extensions.substr(comma + 1);
            }
        } else {
            add(match[1].str() + "." + match[3].str());
        }
    }
    return paths;
}

/// One line about @p mentioned in the repository at @p root.
[[nodiscard]] std::string path_evidence(const std::filesystem::path& root, std::string mentioned) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::path(mentioned).is_absolute()) {
        const auto relative = fs::path(mentioned).lexically_relative(root);
        if (relative.empty() || relative.string().starts_with("..")) {
            return std::format("{}: outside the project", mentioned);
        }
        mentioned = relative.string();
    }
    std::string path = mentioned;
    if (!fs::exists(root / path, ec) && path.find('/') == std::string::npos) {
        // A bare file name: find it in the index.
        if (const auto found = git(root, "ls-files -- " + shell_quote(":(glob)**/" + path)); found && !found->empty()) {
            path = found->substr(0, found->find('\n'));
        }
    }
    const auto last = git(root, "log -1 --format='%h %cs' -- " + shell_quote(path));
    if (!fs::exists(root / path, ec)) {
        return last && !last->empty()
            ? std::format("{}: does not exist now (last commit touching it: {})", mentioned, *last)
            : std::format("{}: not found in this project (it may belong to another repository)", mentioned);
    }
    const bool tracked = git(root, "ls-files --error-unmatch -- " + shell_quote(path)).has_value();
    if (!tracked) return std::format("{}: exists, not committed (untracked)", path);
    const bool changed = !git(root, "diff --no-ext-diff --no-textconv --quiet HEAD -- " + shell_quote(path)).has_value();
    return std::format("{}: exists, last committed {}{}", path, last ? *last : "?",
                       changed ? ", with uncommitted changes now" : ", no uncommitted changes");
}

[[nodiscard]] std::vector<std::string> gather_evidence(const std::filesystem::path& root,
                                                       const core::memory::MemoryEntry& entry) {
    std::vector<std::string> lines;
    if (root.empty() || !git(root, "rev-parse --is-inside-work-tree")) return lines;
    for (auto& path : mentioned_paths(entry.content)) lines.push_back(path_evidence(root, std::move(path)));
    return lines;
}

std::atomic<bool> g_running{false};

/// Admission and shutdown share one lock, so a run cannot slip in between a
/// shutdown's decision and its wait.
struct Admission {
    std::mutex mutex;
    std::condition_variable idle;
    bool stopped = false;
    std::size_t leases = 0;
};
Admission& admission() {
    static Admission instance;
    return instance;
}
[[nodiscard]] bool stopped() {
    std::lock_guard lock(admission().mutex);
    return admission().stopped;
}

} // namespace

std::string MaintenanceOutcome::summary() const {
    if (!ran) return skipped.empty() ? std::string("Memory maintenance did not run.")
                                     : "Memory maintenance skipped: " + skipped;
    std::string text = std::format(
        "Memory maintenance checked {} memories: {} still hold, {} corrected",
        kept + edited + obsolete.size() + unresolved, kept, edited);
    if (unresolved > 0) text += std::format(", {} left for the next run", unresolved);
    if (!model.empty()) text += std::format(" ({})", model);
    text += ".";
    if (!obsolete.empty()) {
        std::string ids;
        for (const auto& id : obsolete) ids += (ids.empty() ? "" : ", ") + id;
        text += std::format(" It judged {} obsolete; nothing was removed, check with /memory and "
                            "forget what you agree with: {}.",
                            obsolete.size() == 1 ? "one memory" : std::format("{} memories", obsolete.size()),
                            ids);
    }
    return text;
}

std::vector<core::memory::MemoryEntry> select_maintenance_batch(
    std::span<const core::memory::MemoryEntry> visible_active,
    std::chrono::system_clock::time_point now,
    std::size_t batch_size,
    bool force) {
    std::vector<core::memory::MemoryEntry> candidates;
    for (const auto& entry : visible_active) {
        if (!entry.archived && entry.scope == "project" && automatic(entry)) {
            candidates.push_back(entry);
        }
    }
    if (!force) {
        const auto cutoff = iso(now - kMaintenanceInterval);
        if (std::ranges::any_of(candidates, [&](const auto& entry) { return entry.checked_at > cutoff; })) {
            return {};
        }
    }
    // Never checked first, then the longest unchecked; among equals the oldest
    // content, the likeliest to have gone stale.
    std::ranges::sort(candidates, [](const auto& lhs, const auto& rhs) {
        if (lhs.checked_at != rhs.checked_at) return lhs.checked_at < rhs.checked_at;
        const auto& lhs_changed = lhs.updated_at.empty() ? lhs.created_at : lhs.updated_at;
        const auto& rhs_changed = rhs.updated_at.empty() ? rhs.created_at : rhs.updated_at;
        if (lhs_changed != rhs_changed) return lhs_changed < rhs_changed;
        return lhs.id < rhs.id;
    });
    if (candidates.size() > batch_size) candidates.resize(batch_size);
    return candidates;
}

std::string build_maintenance_prompt(std::span<const core::memory::MemoryEntry> batch,
                                     std::span<const core::memory::MemoryEntry> visible_active,
                                     std::string_view project_root) {
    std::string prompt = std::format(
        "You maintain the long-term memories an AI coding agent keeps about the project at {}. "
        "Each memory below is injected into future conversations as a fact, so a stale one "
        "misleads every later conversation. Check each against the project as it is NOW and "
        "decide what to do with it.\n\n"
        "How to check: verify concrete claims with your tools before deciding. File paths and "
        "symbols: file_search, grep_search, read. Status claims (\"uncommitted\", \"in "
        "progress\", a branch, a PR): run_terminal_command with git log/show/status (the shell "
        "is read-only). What was decided and why: conversation search/read, using the "
        "conversation id a memory names. Check the claims that matter; do not read the whole "
        "project. Never invent a commit id: name one only if you saw it in git output.\n\n"
        "Actions:\n"
        "- keep: still true and still useful.\n"
        "- edit: partly stale. Correct it with exact replacements, {{\"find\": text copied "
        "exactly from the memory, \"replace\": what is true now}}; replace with \"\" to delete "
        "a phrase that no longer holds. Each find must occur exactly once in the memory. Change "
        "only what is stale (a status word, a path, a value, a name); never shorten, summarize "
        "or reword the rest: every measurement, number and detail you do not name stays.\n"
        "- obsolete: wrong or useless as a whole (the code or feature is gone, a later "
        "decision replaced it), or fully stated by a similar memory (give its id as "
        "duplicate_of). Filo asks the user before removing anything, so say why in reason. A "
        "finished task or merged PR is NOT obsolete while its memory still records an API, a "
        "measurement, a decision or a rule that holds: edit away only the stale status.\n"
        "Where Filo checked the files a memory names, trust that check: a memory that calls "
        "work uncommitted, in progress or on a branch is stale when its files are committed "
        "later than the memory and have no uncommitted changes, and a memory about a file that "
        "does not exist now is obsolete unless the file moved (search for it). "
        "Missing evidence is not evidence of falsehood: if you cannot check a claim, keep it. "
        "Never weaken a user preference unless a later explicit statement of the user "
        "contradicts it. Do not add new topics.\n\n"
        "Memories to check:\n\n",
        project_root);

    std::unordered_set<std::string> in_batch;
    for (const auto& entry : batch) in_batch.insert(entry.id);
    for (const auto& entry : batch) {
        prompt += describe(entry) + "\n" + entry.content + "\n";
        if (const auto evidence = gather_evidence(std::filesystem::path(project_root), entry);
            !evidence.empty()) {
            prompt += "  Filo checked the files it names:\n";
            for (const auto& line : evidence) prompt += "  - " + line + "\n";
        }
        const auto related = related_to(entry, visible_active);
        for (const auto index : related) {
            const auto& other = visible_active[index];
            prompt += std::format("  similar {}{}:\n  {}\n", describe(other),
                                  in_batch.contains(other.id) ? " (also in this batch)" : "",
                                  clipped(other.content, kMaxRelatedBytes));
        }
        prompt += "\n";
    }
    prompt +=
        "Final answer: only a JSON array with one object per memory listed above (not for the "
        "similar ones), for example\n"
        "[{\"id\":\"m12\",\"action\":\"keep\",\"reason\":\"path and behaviour confirmed\"},\n"
        " {\"id\":\"m13\",\"action\":\"edit\",\"edits\":[{\"find\":\"(2026-10-02, uncommitted)\","
        "\"replace\":\"(2026-10-02, committed in 3f3a94f)\"}],\"reason\":\"...\"},\n"
        " {\"id\":\"m14\",\"action\":\"obsolete\",\"duplicate_of\":\"m40\",\"reason\":\"...\"},\n"
        " {\"id\":\"m15\",\"action\":\"obsolete\",\"reason\":\"...\"}]\n";
    return prompt;
}

std::vector<MaintenanceVerdict> parse_maintenance_verdicts(std::string_view text) {
    std::vector<MaintenanceVerdict> verdicts;
    const auto open = text.find('[');
    if (open == std::string_view::npos) return verdicts;
    // Each top-level object of the array is parsed on its own, so one
    // malformed or truncated verdict costs only itself.
    simdjson::dom::parser parser;
    std::size_t depth = 0;
    std::size_t object_start = 0;
    bool in_string = false;
    bool escaped = false;
    for (std::size_t i = open + 1; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_string) {
            if (escaped) escaped = false;
            else if (ch == '\\') escaped = true;
            else if (ch == '"') in_string = false;
            continue;
        }
        if (ch == '"') {
            in_string = true;
        } else if (ch == '{') {
            if (depth++ == 0) object_start = i;
        } else if (ch == '}' && depth > 0) {
            if (--depth != 0) continue;
            simdjson::dom::object object;
            const simdjson::padded_string json(text.substr(object_start, i - object_start + 1));
            std::string_view id;
            std::string_view action_name;
            if (parser.parse(json).get(object) != simdjson::SUCCESS
                || object["id"].get(id) != simdjson::SUCCESS
                || object["action"].get(action_name) != simdjson::SUCCESS) {
                continue;
            }
            const auto action = action_named(action_name);
            if (!action) continue;
            MaintenanceVerdict verdict{.id = std::string(id), .action = *action};
            std::string_view value;
            if (object["reason"].get(value) == simdjson::SUCCESS) verdict.reason = std::string(value);
            if (object["duplicate_of"].get(value) == simdjson::SUCCESS) verdict.duplicate_of = std::string(value);
            simdjson::dom::array edits;
            if (object["edits"].get(edits) == simdjson::SUCCESS) {
                for (const auto edit : edits) {
                    std::string_view find;
                    std::string_view replace;
                    if (edit["find"].get(find) == simdjson::SUCCESS
                        && edit["replace"].get(replace) == simdjson::SUCCESS) {
                        verdict.edits.push_back({std::string(find), std::string(replace)});
                    }
                }
            }
            verdicts.push_back(std::move(verdict));
        } else if (ch == ']' && depth == 0) {
            break;
        }
    }
    return verdicts;
}

namespace {

std::optional<std::string> apply_edits(std::string text,
                                       std::span<const MaintenanceVerdict::Replacement> edits) {
    if (edits.empty()) return std::nullopt;
    const std::size_t original_size = text.size();
    std::size_t removed = 0;
    for (const auto& edit : edits) {
        // Each replacement must name one place: text that occurs nowhere or
        // more than once is a guess, and a guess is not applied.
        const auto at = edit.find.empty() ? std::string::npos : text.find(edit.find);
        if (at == std::string::npos || text.find(edit.find, at + 1) != std::string::npos) {
            return std::nullopt;
        }
        if (edit.find.size() > edit.replace.size()) removed += edit.find.size() - edit.replace.size();
        text.replace(at, edit.find.size(), edit.replace);
        // Deleting a phrase leaves the spaces around it side by side.
        if (edit.replace.empty() && at > 0 && at < text.size() && text[at - 1] == ' ' && text[at] == ' ') {
            text.erase(at, 1);
        }
    }
    // A correction fixes stale words; one that deletes a large part of the
    // memory is dropping details, the failure measured with full rewrites.
    if (removed > std::max<std::size_t>(80, original_size / 5)) return std::nullopt;
    return core::utils::str::trim_ascii_copy(text);
}

/// Commit ids an edit adds that the original memory did not mention.
[[nodiscard]] std::vector<std::string> introduced_commits(std::string_view before, std::string_view after) {
    static const std::regex kCommit(R"(\b[0-9a-f]{7,40}\b)");
    std::vector<std::string> commits;
    const std::string text(after);
    for (auto it = std::sregex_iterator(text.begin(), text.end(), kCommit); it != std::sregex_iterator(); ++it) {
        const auto id = it->str();
        // A pure number is a measurement, not a commit.
        if (std::ranges::none_of(id, [](char c) { return c >= 'a' && c <= 'f'; })) continue;
        if (before.find(id) == std::string_view::npos) commits.push_back(id);
    }
    return commits;
}

} // namespace

MaintenanceOutcome apply_maintenance_verdicts(
    const core::memory::MemoryStore& store,
    std::span<const core::memory::MemoryEntry> batch,
    std::span<const core::memory::MemoryEntry> visible_active,
    std::span<const MaintenanceVerdict> verdicts,
    const CommitExists& commit_exists) {
    MaintenanceOutcome outcome{.ran = true};
    std::unordered_map<std::string, const core::memory::MemoryEntry*> shown;
    for (const auto& entry : visible_active) shown.emplace(entry.id, &entry);
    std::unordered_set<std::string> pending;
    for (const auto& entry : batch) pending.insert(entry.id);

    std::vector<std::string> checked;
    for (const auto& verdict : verdicts) {
        // One verdict per memory of the batch; the first one counts.
        if (!pending.erase(verdict.id)) continue;
        const auto& original = *shown.at(verdict.id);
        switch (verdict.action) {
            case MaintenanceVerdict::Action::Keep:
                checked.push_back(original.id);
                ++outcome.kept;
                break;
            case MaintenanceVerdict::Action::Edit: {
                auto edited = apply_edits(original.content, verdict.edits);
                if (edited && *edited == original.content) {
                    checked.push_back(original.id);
                    ++outcome.kept;
                    break;
                }
                if (edited && commit_exists) {
                    for (const auto& commit : introduced_commits(original.content, *edited)) {
                        if (!commit_exists(commit)) {
                            edited.reset();
                            break;
                        }
                    }
                }
                core::memory::MemoryMutationResult revised;
                if (edited && !edited->empty()) {
                    // A named vector, not a braced list in a conditional:
                    // GCC flags the latter's backing array as dangling.
                    std::vector<core::memory::MemoryRevisionTarget> targets;
                    targets.push_back({.id = original.id, .expected_content = original.content});
                    revised = store.revise(targets, *edited, kSource);
                }
                if (revised.ok && revised.entry) {
                    checked.push_back(revised.entry->id);
                    ++outcome.edited;
                } else {
                    ++outcome.unresolved;
                }
                break;
            }
            case MaintenanceVerdict::Action::Obsolete:
                // Reported, not removed (see MaintenanceOutcome::obsolete); checked,
                // so the next run does not ask again.
                outcome.obsolete.push_back(original.id);
                checked.push_back(original.id);
                break;
        }
    }
    outcome.unresolved += pending.size();
    std::string error;
    (void)store.mark_checked(checked, &error);
    return outcome;
}

core::config::ModelChain memory_maintainer_chain(const core::config::AppConfig& config,
                                                 std::string_view conversation_provider,
                                                 std::string_view conversation_model,
                                                 const core::config::CandidateCheck& unavailable) {
    return core::config::resolve_model_chain(
        config, kMemoryMaintainerProfile, core::config::model_preference(config, kMemoryMaintainerProfile),
        {.provider = conversation_provider, .model = conversation_model}, unavailable);
}

MaintainerSelection maintainer_selection(const core::config::ModelCandidate& candidate) {
    return {candidate.provider, candidate.model, candidate.reasoning_effort.value_or("")};
}

std::optional<MaintenanceLease> MaintenanceLease::acquire() {
    std::lock_guard lock(admission().mutex);
    if (admission().stopped) return std::nullopt;
    ++admission().leases;
    return MaintenanceLease{};
}

MaintenanceLease::MaintenanceLease(MaintenanceLease&& other) noexcept
    : held_(std::exchange(other.held_, false)) {}

MaintenanceLease::~MaintenanceLease() {
    if (!held_) return;
    std::lock_guard lock(admission().mutex);
    if (--admission().leases == 0) admission().idle.notify_all();
}

bool stop_memory_maintenance(std::chrono::milliseconds timeout) {
    std::unique_lock lock(admission().mutex);
    admission().stopped = true;
    return admission().idle.wait_for(lock, timeout, [] { return admission().leases == 0; });
}

MaintenanceOutcome run_memory_maintenance(MaintenanceRequest request) {
    if (stopped()) return {.skipped = "Filo is shutting down"};
    if (g_running.exchange(true)) return {.skipped = "another maintenance run is in progress"};
    struct Release {
        ~Release() { g_running.store(false); }
    } release;

    // A host shutting down cancels the run (stop_memory_maintenance).
    request.cancellation_requested = [check = std::move(request.cancellation_requested)] {
        return stopped() || (check && check());
    };
    try {
        if (!request.memory_system) return {.skipped = "no memory store"};
        // Applied outside any conversation: a rewrite keeps pointing at the
        // conversation its fact came from, not at the one that happened to
        // trigger maintenance.
        auto store_context = request.session_context;
        store_context.session_id.clear();
        const auto store = request.memory_system->semantic(store_context);
        std::string error;
        const auto settings = store.settings(&error);
        if (!error.empty()) return {.skipped = error};
        if (!settings.enabled) return {.skipped = "memory is off"};
        if (!request.force && !settings.maintenance) return {.skipped = "maintenance is off"};

        auto visible = store.list(false, &error);
        if (!error.empty()) return {.skipped = error};
        // The worker checks memories against the project it is told about;
        // the other projects open in the session wait for their own run.
        std::erase_if(visible, [&](const auto& entry) {
            return entry.project_root != store.project_root();
        });
        const auto batch = select_maintenance_batch(visible, std::chrono::system_clock::now(),
                                                    kMaintenanceBatchSize, request.force);
        if (batch.empty()) {
            const bool any = !select_maintenance_batch(visible, std::chrono::system_clock::now(), 1, true)
                                  .empty();
            return {.skipped = any ? "checked recently" : "no automatic project memories to check"};
        }

        const auto& config = core::config::ConfigManager::get_instance().get_config();
        const auto project = request.session_context.workspace_view().primary().string();
        const auto task_id = "memory_" + core::session::SessionStore::generate_id();
        auto worker_context = request.session_context;
        worker_context.read_only_shell = true;
        worker_context.shell_session_id =
            core::context::worker_shell_session_id(request.session_context.shell_session(), task_id);
        std::vector<std::string> allowed(kMaintainerTools.begin(), kMaintainerTools.end());

        const auto prompt = build_maintenance_prompt(batch, visible, project);
        std::vector<MaintenanceVerdict> verdicts;
        std::string failure;
        std::size_t tool_calls = 0;
        MaintainerSelection selection;
        // Each model of the chain checks the batch until one answers; a model
        // whose provider fails it (signed out, out of quota) hands the batch
        // to the next, as a task worker would.
        const auto check_on = [&](const core::llm::routing::ChainTurn& turn) {
            using core::llm::routing::ChainAttempt;
            selection = maintainer_selection(turn.candidate);
            ChainAttempt ending = ChainAttempt::unavailable("its provider is unavailable");
            // A model sometimes answers with an empty or malformed array
            // straight away; one more attempt usually gets a real answer.
            for (int attempt = 0; attempt < 2 && verdicts.empty(); ++attempt) {
                auto provider = acquire_provider(config, selection, request);
                if (!provider) break;
                if (request.cancellation_requested && request.cancellation_requested()) break;
                const auto result = DelegatedAgentRunner::run({
                    .provider = std::move(provider),
                    .provider_name = selection.provider,
                    .tool_manager = request.tool_manager,
                    .session_context = worker_context,
                    .mode = std::string(to_string(AgentMode::Research)),
                    .model = selection.model,
                    .allowed_tools = allowed,
                    .max_steps = kMaintainerSteps,
                    .prompt = prompt,
                    .worker_name = std::string(kMemoryMaintainerProfile),
                    .worker_description = "Keeps the project's memories true.",
                    .task_id = task_id,
                    .task_description = "Memory maintenance",
                    .memory_system = request.memory_system,
                    .timeout = std::chrono::minutes(15),
                    .cancellation_requested = request.cancellation_requested,
                    // Every tool it holds is read-only; the shell is gated.
                    .permission_check = [](std::string_view, std::string_view) { return true; },
                    .effort = selection.effort,
                    .isolated_context = true,
                });
                tool_calls += static_cast<std::size_t>(result.tool_calls_total);
                // A worker cut short still answers in its final step; a
                // cancelled or failed one may not have.
                const auto& answer = result.final_text.empty() ? result.streamed_text : result.final_text;
                verdicts = parse_maintenance_verdicts(answer);
                if (verdicts.empty()) failure = std::format("{}: {}", result.reason(), clipped(answer, 300));
                ending = verdicts.empty() ? worker_hand_off::attempt(result, kMaintainerSteps)
                                          : ChainAttempt::done(result.rate_limit);
                // A run that failed, or heard its provider's limit, is not
                // repeated into the same provider.
                if (result.stop_reason == DelegatedAgentRunner::Result::StopReason::Failed
                    || !core::llm::routing::model_chain_run_limit(selection.provider, result.rate_limit).empty()) {
                    break;
                }
            }
            return ending;
        };
        const auto walk = core::llm::routing::walk_model_chain(
            memory_maintainer_chain(config, request.conversation_provider_name, request.conversation_model,
                                    core::llm::routing::model_chain_cooldowns()),
            check_on, request.cancellation_requested);
        if (walk.worker() == nullptr && !walk.interrupted) {
            return {.skipped = walk.passed_over().empty() ? std::string("no model can run maintenance")
                                                          : walk.passed_over()};
        }

        request.tool_manager.shell_sessions()->clear(worker_context.shell_session_id);
        // A run cancelled meanwhile (Filo closing) changes nothing.
        if (request.cancellation_requested()) return {.skipped = "cancelled"};
        if (verdicts.empty()) {
            return {.skipped = "the maintenance model returned no verdicts (" + failure + ")"};
        }
        const std::filesystem::path root(project);
        auto outcome = apply_maintenance_verdicts(store, batch, visible, verdicts,
            [&root](std::string_view commit) {
                return git(root, "cat-file -e " + shell_quote(std::string(commit) + "^{commit}")).has_value();
            });
        outcome.model = selection.provider + "/" + selection.model;
        outcome.verdicts = verdicts;
        outcome.tool_calls = tool_calls;
        return outcome;
    } catch (const std::exception& error) {
        return {.skipped = error.what()};
    }
}

} // namespace core::agent
