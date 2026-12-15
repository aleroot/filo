#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>
#include <initializer_list>

namespace core::context {
struct SessionContext;
}

namespace core::workspace {

enum class AgentIgnorePathKind {
    File,
    Directory,
};

namespace detail {

struct AgentIgnoreRule {
    std::string pattern;
    bool negated = false;
    bool directory_only = false;
    enum class Match { Literal, Suffix, BasenameGlob, Path, RecursivePath };
    Match match = Match::Path;
    std::vector<std::string> segments;
};

struct AgentIgnoreRootPolicy {
    std::filesystem::path root;
    std::vector<AgentIgnoreRule> rules;
};

} // namespace detail

class AgentIgnoreMatcher {
public:
    [[nodiscard]] static AgentIgnoreMatcher load_for_root(
        const std::filesystem::path& root);

    [[nodiscard]] static AgentIgnoreMatcher load_for_roots(
        const std::vector<std::filesystem::path>& roots);
    [[nodiscard]] static AgentIgnoreMatcher load_for_roots(
        const std::vector<std::filesystem::path>& roots,
        std::initializer_list<std::string_view> ignore_files);

    [[nodiscard]] static AgentIgnoreMatcher load_for_context(
        const core::context::SessionContext& context);

    [[nodiscard]] bool empty() const noexcept;

    [[nodiscard]] bool is_ignored(
        const std::filesystem::path& path,
        AgentIgnorePathKind kind) const;

    /// @p normalized is already symlink-free. Directory listings use this so
    /// each child does not pay weakly_canonical again.
    [[nodiscard]] bool is_ignored_normalized(
        const std::filesystem::path& normalized,
        AgentIgnorePathKind kind) const;

    [[nodiscard]] bool can_prune_directory(
        const std::filesystem::path& path) const;
    /// @p normalized is already symlink-free, as in is_ignored_normalized.
    [[nodiscard]] bool can_prune_normalized_directory(
        const std::filesystem::path& normalized) const;

private:
    explicit AgentIgnoreMatcher(std::vector<detail::AgentIgnoreRootPolicy> policies);

    std::vector<detail::AgentIgnoreRootPolicy> policies_;
};

[[nodiscard]] std::string format_agent_ignore_error(
    std::string_view path,
    std::string_view source = ".agentignore");

} // namespace core::workspace
