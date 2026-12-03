#include "CompactionFiles.hpp"

#include "ToolCallPlanner.hpp"
#include "../changes/MutationScope.hpp"
#include "../tools/Tool.hpp"
#include "../tools/ToolArgumentUtils.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/InterprocessFile.hpp"

#include <algorithm>
#include <format>
#include <string_view>
#include <system_error>
#include <unordered_set>

namespace core::agent {
namespace {

/// Conservative: source code tokenizes denser than the four bytes per token
/// of prose, and a file that overshoots its share is sent whole.
constexpr std::size_t kBytesPerToken = 3;

/// A code fence longer than any run of backticks in @p text.
[[nodiscard]] std::string fence_for(std::string_view text) {
    std::size_t longest = 0;
    std::size_t run = 0;
    for (const char c : text) {
        run = c == '`' ? run + 1 : 0;
        longest = std::max(longest, run);
    }
    return std::string(std::max<std::size_t>(3, longest + 1), '`');
}

[[nodiscard]] std::string display_path(const std::filesystem::path& file,
                                       const std::filesystem::path& root) {
    if (!root.empty()) {
        const auto relative = file.lexically_relative(root);
        if (!relative.empty() && *relative.begin() != "..") return relative.generic_string();
    }
    return file.generic_string();
}

/// The files @p call reads or writes, resolved as the call resolves them:
/// the planner's file accesses (reads are marked recursive because a
/// listing overlaps writes below it; directories drop out when ranked), and
/// the mutation rules for what a patch changes. Searches are not files the
/// work was on.
[[nodiscard]] std::vector<std::filesystem::path> files_used_by(
    const core::llm::ToolCall& call, const core::context::SessionContext& context) {
    std::vector<std::filesystem::path> files;
    for (const auto& access : plan_tool_call(call, context).accesses) {
        if (access.kind == ToolAccess::Kind::File
            && access.file.operation != ToolFileOperation::Search) {
            files.emplace_back(access.file.path);
        }
    }
    const auto changed = core::changes::mutation_scope(
        call.function.name, call.function.arguments, context, core::tools::ToolAnnotations{});
    for (const auto& path : changed.paths) {
        if (std::ranges::find(files, path) == files.end()) files.push_back(path);
    }
    return files;
}

} // namespace

void RecentFiles::note(const core::llm::ToolCall& call,
                       const core::context::SessionContext& context) {
    auto files = files_used_by(call, context);
    if (files.empty()) return;
    std::lock_guard lock(mutex_);
    for (auto& file : files) touch_unlocked(std::move(file));
}

void RecentFiles::reset(const std::vector<core::llm::Message>& history,
                        const core::context::SessionContext& context) {
    std::unordered_set<std::string_view> succeeded;
    for (const auto& message : history) {
        if (message.role == "tool" && !core::tools::is_tool_error(message.content)) {
            succeeded.insert(message.tool_call_id);
        }
    }
    std::lock_guard lock(mutex_);
    used_.clear();
    for (const auto& message : history) {
        for (const auto& call : message.tool_calls) {
            if (!succeeded.contains(call.id)) continue;
            for (auto& file : files_used_by(call, context)) touch_unlocked(std::move(file));
        }
    }
}

void RecentFiles::clear() {
    std::lock_guard lock(mutex_);
    used_.clear();
}

std::vector<std::filesystem::path> RecentFiles::by_modification(
    const core::context::SessionContext& context) const {
    struct Candidate {
        std::filesystem::path path;
        std::filesystem::file_time_type modified;
        std::size_t last_use = 0;
    };
    std::vector<Candidate> candidates;
    {
        std::lock_guard lock(mutex_);
        candidates.reserve(used_.size());
        for (std::size_t i = 0; i < used_.size(); ++i) {
            candidates.push_back({.path = used_[i], .last_use = i});
        }
    }
    std::erase_if(candidates, [&](Candidate& candidate) {
        std::filesystem::path resolved;
        if (core::tools::detail::check_workspace_access(
                candidate.path, candidate.path.string(), context, &resolved,
                core::tools::names::kRead)) {
            return true;
        }
        candidate.path = std::move(resolved);
        std::error_code error;
        if (!std::filesystem::is_regular_file(candidate.path, error)) return true;
        candidate.modified = std::filesystem::last_write_time(candidate.path, error);
        return static_cast<bool>(error);
    });
    std::ranges::sort(candidates, [](const Candidate& a, const Candidate& b) {
        return a.modified != b.modified ? a.modified > b.modified : a.last_use > b.last_use;
    });
    std::vector<std::filesystem::path> files;
    files.reserve(candidates.size());
    for (auto& candidate : candidates) files.push_back(std::move(candidate.path));
    return files;
}

void RecentFiles::touch_unlocked(std::filesystem::path path) {
    std::erase(used_, path);
    used_.push_back(std::move(path));
    if (used_.size() > kCapacity) used_.erase(used_.begin());
}

std::string current_files_section(const std::vector<std::filesystem::path>& files,
                                  std::size_t max_files,
                                  std::size_t max_file_tokens,
                                  const std::filesystem::path& root) {
    std::string section;
    std::size_t listed = 0;
    for (const auto& file : files) {
        if (listed == max_files) break;
        const auto contents = core::utils::read_regular_file(file, max_file_tokens * kBytesPerToken);
        if (contents && !contents->permissions) continue;  // gone since it was ranked
        ++listed;
        const auto name = display_path(file, root);
        if (!contents || contents->bytes.find('\0') != std::string::npos) {
            section += std::format("`{}`: not included (over {} tokens, unreadable or not text); "
                                   "read it if it is needed.\n\n",
                                   name, max_file_tokens);
            continue;
        }
        const auto& text = contents->bytes;
        const auto fence = fence_for(text);
        section += std::format("`{}`:\n{}\n{}{}{}\n\n", name, fence, text,
                               text.ends_with('\n') || text.empty() ? "" : "\n", fence);
    }
    return section;
}

} // namespace core::agent
