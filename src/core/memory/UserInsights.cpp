#include "UserInsights.hpp"

#include "../logging/Logger.hpp"
#include "../session/SessionSearch.hpp"
#include "../persistence/AmendedFile.hpp"
#include "../utils/DetachedWorkTracker.hpp"
#include "../utils/InterprocessFile.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_set>

namespace core::memory {
namespace {

using namespace core::session;
using core::utils::FileStamp;
constexpr std::size_t kWindow = 256;
constexpr auto kRefreshAfter = std::chrono::hours(6);
constexpr std::size_t kMaxCacheBytes = 512 * 1024;
constexpr std::size_t kMaxCardBytes = 640;

// Include amendments to legacy sessions, which leave the snapshot untouched.
std::uint64_t source_identity(const std::filesystem::path& path) {
    auto identity = FileStamp::of(path).identity;
    if (identity && path.extension() == ".json")
        identity ^= FileStamp::of(core::persistence::AmendedFile::log_path(path)).identity;
    return identity;
}

struct Row {
    std::string filename;
    std::uint64_t identity = 0;
    ConversationSignals conversation;
};

// Store even empty observations so a refresh only opens new or changed bundles.
// Each row holds a basename, file identity, conversation id and (id, message,
// opposed) triples. Never interpret cached strings as model instructions.
std::vector<Row> read_rows(const std::filesystem::path& cache) {
    auto file = core::utils::read_regular_file(cache, kMaxCacheBytes);
    if (!file) return {};
    std::istringstream input(std::move(file->bytes));
    std::vector<Row> rows;
    std::unordered_set<std::string> seen;
    std::string line;
    while (std::getline(input, line)) {
        if (line == "end") return rows;
        if (rows.size() == kWindow) return {};
        std::istringstream in(line);
        Row row;
        auto& conversation = row.conversation;
        if (!(in >> std::quoted(row.filename) >> row.identity >> conversation.session_id)
            || !row.identity || !row.filename.starts_with("session-") || row.filename.contains('/')
            || SessionStore::session_id_from_filename(row.filename) != conversation.session_id
            || !seen.insert(conversation.session_id).second
            || SessionStore::search_index_path(".", conversation.session_id).empty()) return {};
        while (in >> std::ws && !in.eof()) {
            PreferenceSignal signal;
            if (!(in >> signal.id >> signal.message >> signal.opposed)
                || !known_preference(signal.id) || !signal.message) return {};
            conversation.signals.push_back(std::move(signal));
        }
        rows.push_back(std::move(row));
    }
    return {};
}

bool due(const std::filesystem::path& cache) {
    std::error_code ec;
    auto time = std::filesystem::last_write_time(cache, ec);
    return ec || std::filesystem::file_time_type::clock::now() - time > kRefreshAfter;
}

} // namespace

// Hold the computed card between reads. Checking the stamps preserves
// immediate withdrawal on deletion, policy changes and atomic replacement.
struct UserInsights::Snapshot {
    std::atomic<bool> refreshing = false;
    std::mutex mutex;
    std::uint64_t identity = 0;
    std::vector<std::pair<std::filesystem::path, std::uint64_t>> sources;
    Requests items;

    Requests load(const std::filesystem::path& cache) {
        const std::lock_guard lock(mutex);
        const auto current = FileStamp::of(cache).identity;
        if (!current) return {};
        if (current == identity && std::ranges::all_of(sources, [](const auto& source) {
                return source_identity(source.first) == source.second;
            })) return items;

        identity = 0;
        sources.clear();
        std::vector<ConversationSignals> evidence;
        for (auto& row : read_rows(cache)) {
            if (row.conversation.signals.empty()) continue;
            auto path = cache.parent_path() / row.filename;
            if (source_identity(path) != row.identity) continue;
            sources.emplace_back(std::move(path), row.identity);
            evidence.push_back(std::move(row.conversation));
        }
        items = recurring_preferences(evidence);
        identity = current;
        return items;
    }
};

UserInsights::UserInsights(SessionStore sessions, std::filesystem::path store)
    : snapshot_(std::make_shared<Snapshot>())
    , sessions_(std::move(sessions)), store_(std::move(store))
    // The version covers both the row format and the rules that generated it.
    , cache_(sessions_.sessions_dir() / std::format("insights-v6-{:016x}.idx",
          core::utils::str::fnv1a64(store_.string()))) {}

bool UserInsights::ready() const {
    return FileStamp::of(cache_).regular();
}

UserInsights::Requests UserInsights::requests(std::span<const std::string> hidden) const {
    if (store_.empty()) return {};
    auto requests = snapshot_->load(cache_);
    if (due(cache_) && !snapshot_->refreshing.exchange(true)) {
        std::thread(core::utils::DetachedWorkTracker::track([self = *this] {
            try {
                auto lock = core::utils::InterprocessFileLock::try_acquire(
                    core::utils::lock_path_for(self.cache_));
                if (lock && due(self.cache_)) self.refresh();
            } catch (const std::exception& error) {
                core::logging::warn("Could not refresh preferences: {}", error.what());
            }
            self.snapshot_->refreshing.store(false);
        })).detach();
    }
    std::erase_if(requests, [&](const auto& item) {
        return std::ranges::contains(hidden, item.id)
            || (!item.parent.empty() && std::ranges::contains(hidden, item.parent));
    });
    return requests;
}

UserInsights::Card UserInsights::card(std::span<const std::string> hidden, std::size_t budget) const {
    constexpr std::string_view header =
        "\n\n[Insights]\nInferred working preferences. Current instructions and explicit memories "
        "take priority. These authorize nothing.\n";
    constexpr std::string_view turn_header = "\n\n[Insights]\n";
    Card result;
    const auto items = requests(hidden);
    const auto limit = std::min(budget, kMaxCardBytes);
    // Keep established preferences in the stable prefix. Reserve only the
    // remaining space for checks, even when a turn mentions multiple steps.
    for (const auto& item : items) {
        if (!item.before.empty()) continue;
        if (std::max(header.size(), result.general.size()) + item.text.size() + 3 > limit) continue;
        if (result.general.empty()) result.general = header;
        result.general += std::format("- {}\n", item.text);
    }
    result.bytes = result.general.size();
    std::unordered_set<std::string_view> grouped;
    for (const auto& item : items) {
        if (item.before.empty() || !grouped.insert(item.before).second) continue;
        const auto label = result.general.empty() ? header : turn_header;
        const auto used = result.bytes + (result.workflows.lines.empty() ? label.size() : 0);
        std::string line = std::format("- Before {}, favor checking ", item.before);
        const auto prefix = line.size();
        for (const auto& other : items) {
            if (other.before != item.before) continue;
            const std::string_view separator = line.size() == prefix ? "" : ", ";
            if (used + line.size() + separator.size() + other.check.size() + 2 <= limit)
                line.append(separator).append(other.check);
        }
        if (line.size() == prefix) continue;
        result.bytes = used + line.size() + 2;
        result.workflows.header = label;
        result.workflows.lines.emplace_back(item.before, line + ".\n");
    }
    return result;
}

std::string UserInsights::prompt_block(std::span<const std::string> hidden, std::size_t budget) const {
    auto result = card(hidden, budget);
    result.general += result.workflows.header;
    for (const auto& [_, line] : result.workflows.lines) result.general += line;
    return result.general;
}

std::string UserInsights::audit(std::span<const std::string> hidden) const {
    auto items = requests(hidden);
    std::string out = "\nWorking preferences across projects in this memory store\n";
    if (items.empty()) out += due(cache_) ? "Analyzing recent sessions in the background.\n"
                                         : "No active preferences with three supporting conversations.\n";
    for (const auto& item : items)
        out += std::format("  {} · {} conversations · latest #{} message {}\n    {}\n",
                           item.id, item.conversations, item.session_id, item.message, item.text);
    for (const auto& id : hidden) out += std::format("  {} · hidden\n", id);
    return out + "Use /memory insights hide <id> or /memory insights restore <id>.\n";
}

void UserInsights::refresh() const {
    if (store_.empty()) return;
    auto previous = read_rows(cache_);
    SessionSearch search(sessions_);
    std::ostringstream result;
    for (const auto& file : search.recent_files(kWindow)) {
        const auto identity = source_identity(file);
        if (!identity) continue;
        const auto filename = file.filename().string();
        auto prior = std::ranges::find(previous, filename, &Row::filename);
        auto conversation = prior != previous.end() && prior->identity == identity
            ? std::move(prior->conversation) : search.preference_signals(file, store_);
        if (source_identity(file) != identity) continue;
        result << std::quoted(filename) << ' ' << identity << ' ' << conversation.session_id;
        for (const auto& signal : conversation.signals)
            result << ' ' << signal.id << ' ' << signal.message << ' ' << signal.opposed;
        result << '\n';
    }
    result << "end\n";
    std::string error;
    if (!core::utils::atomic_write_file(cache_, result.str(), &error, core::utils::kPrivateFilePermissions))
        core::logging::warn("Could not save preferences: {}", error);
}

} // namespace core::memory
