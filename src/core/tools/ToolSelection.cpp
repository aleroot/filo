#include "ToolSelection.hpp"

#include "ToolNames.hpp"
#include "../utils/AsciiUtils.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <ranges>

namespace core::tools {

namespace {

namespace n = names;

constexpr std::array<BuiltinToolInfo, 24> kCatalog{{
    // Minimal
    {n::kRunTerminalCommand, "Shell", "Runs commands, so it can also search, read, edit and test."},
    // Basic: what a shell does badly.
    {n::kRead, "Read", "Reads files by line range, and shows images and PDFs to the model."},
    {n::kApplyPatch, "Apply Patch", "Edits, adds and deletes several files in one exact patch."},
    {n::kWebSearch, "Web Search", "Searches the web."},
    {n::kFetchUrl, "Fetch URL", "Fetches a web page as readable text, under the network policy."},
    {n::kAskUserQuestion, "Ask User", "Asks you a question with options to choose from."},
    // Advanced: a coding agent's toolbox.
    {n::kGrepSearch, "Grep", "Searches file contents."},
    {n::kFileSearch, "File Search", "Finds files by glob."},
    {n::kListDirectory, "List Directory", "Lists a directory."},
    {n::kWriteFile, "Write File", "Writes a whole file."},
    {n::kReplace, "Replace", "Replaces one exact text in a file."},
    {n::kRunVerification, "Verification", "Runs a build or test and returns a typed receipt."},
    {n::kWriteTodos, "Plan", "Keeps the task plan the footer shows."},
    {n::kTask, "Subagents", "Delegates subtasks to subagents."},
    {n::kMemory, "Memory", "Saves memories for later sessions."},
    {n::kConversation, "Conversations", "Searches and reads earlier conversations."},
    // Full: the rest.
    {n::kSearchReplace, "Search & Replace", "Applies ordered exact-text edits to one file."},
    {n::kCreateDirectory, "Create Directory", "Creates a directory."},
    {n::kMoveFile, "Move File", "Moves or renames a file."},
    {n::kDeleteFile, "Delete File", "Deletes a file or directory."},
    {n::kPython, "Python", "Runs code in a persistent Python interpreter."},
    {n::kReview, "Review", "Has an independent reviewer check the changes."},
    {n::kFork, "Fork", "Forks the conversation into a thread that works in parallel."},
    {n::kOpenDocument, "Open Document", "Shows a file in the document pane."},
}};

// Where each preset ends in kCatalog: a preset is a prefix of the catalog.
constexpr std::size_t kMinimalCount = 1;
constexpr std::size_t kBasicCount = 6;
constexpr std::size_t kAdvancedCount = 16;
// A preset is a prefix of the catalog; a shrinking or misordered catalog must
// fail here, not read past the array in catalog_prefix().
static_assert(kMinimalCount <= kBasicCount && kBasicCount <= kAdvancedCount
              && kAdvancedCount <= kCatalog.size());

/// The tool @p name is, as the catalog spells it.
[[nodiscard]] const BuiltinToolInfo* find_tool(std::string_view name) noexcept {
    // Names compare case-insensitively, as the permission gate compares them.
    const auto lowered = core::utils::str::to_lower_ascii_copy(name);
    const auto canonical = n::canonical_alias(lowered);
    const auto it = std::ranges::find_if(kCatalog, [&](const BuiltinToolInfo& tool) {
        return core::utils::ascii::iequals(tool.name, canonical);
    });
    return it == kCatalog.end() ? nullptr : &*it;
}

[[nodiscard]] std::set<std::string> catalog_prefix(std::size_t count) {
    std::set<std::string> names;
    for (const auto& tool : std::span(kCatalog).first(count)) names.emplace(tool.name);
    return names;
}

} // namespace

std::span<const BuiltinToolInfo> builtin_tool_catalog() noexcept {
    return kCatalog;
}

bool is_selectable_builtin_tool(std::string_view name) noexcept {
    return find_tool(name) != nullptr;
}

std::string_view tool_preset_token(ToolPreset preset) noexcept {
    switch (preset) {
        case ToolPreset::Minimal: return "minimal";
        case ToolPreset::Basic: return "basic";
        case ToolPreset::Advanced: return "advanced";
        case ToolPreset::Full: return "full";
    }
    return "full";
}

std::string_view tool_preset_label(ToolPreset preset) noexcept {
    switch (preset) {
        case ToolPreset::Minimal: return "Minimal";
        case ToolPreset::Basic: return "Basic";
        case ToolPreset::Advanced: return "Advanced";
        case ToolPreset::Full: return "Full";
    }
    return "Full";
}

std::string_view tool_preset_help(ToolPreset preset) noexcept {
    switch (preset) {
        case ToolPreset::Minimal:
            return "Only the shell. A capable model chains searches and edits into one "
                   "command or script: fewer turns and tokens.";
        case ToolPreset::Basic:
            return "Adds what a shell does badly: images and PDFs, multi-file patches, the "
                   "web, and asking you.";
        case ToolPreset::Advanced:
            return "Adds dedicated search and edit tools, verification, plans, subagents, "
                   "memory and earlier conversations.";
        case ToolPreset::Full:
            return "Every built-in tool, including Python, review, forks and file management.";
    }
    return {};
}

std::string_view tool_selection_label(const ToolSelection& selection) {
    if (const auto preset = selection.preset()) return tool_preset_label(*preset);
    return selection == ToolSelection::only({}) ? "None" : "Custom";
}

ToolSelection ToolSelection::only(std::set<std::string> names) {
    std::set<std::string> known;
    for (const auto& name : names) {
        if (const auto* tool = find_tool(name)) known.emplace(tool->name);
    }
    ToolSelection selection;
    // Every catalog tool on is "all": a tool added to Filo later is offered too.
    if (known.size() < kCatalog.size()) selection.only_ = std::move(known);
    return selection;
}

ToolSelection ToolSelection::of(ToolPreset preset) {
    switch (preset) {
        case ToolPreset::Minimal: return only(catalog_prefix(kMinimalCount));
        case ToolPreset::Basic: return only(catalog_prefix(kBasicCount));
        case ToolPreset::Advanced: return only(catalog_prefix(kAdvancedCount));
        case ToolPreset::Full: return all();
    }
    return all();
}

std::optional<ToolSelection> ToolSelection::parse(std::string_view value) {
    const auto token = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_view(value));
    for (const auto preset : kToolPresets) {
        if (token == tool_preset_token(preset)) return of(preset);
    }
    if (token == "none") return only({});
    std::set<std::string> names;
    for (auto part : std::views::split(std::string_view(value), ',')) {
        const auto name = core::utils::str::trim_ascii_view(std::string_view(part.begin(), part.end()));
        if (const auto* tool = find_tool(name)) names.emplace(tool->name);
    }
    if (names.empty()) return std::nullopt;
    return only(std::move(names));
}

ToolSelection ToolSelection::from_setting(std::string_view value) {
    return parse(value).value_or(all());
}

std::string ToolSelection::to_setting() const {
    if (const auto named = preset()) return std::string(tool_preset_token(*named));
    if (only_->empty()) return "none";
    std::string value;
    // Catalog order, so a saved list reads like the panel.
    for (const auto& tool : kCatalog) {
        if (!only_->contains(std::string(tool.name))) continue;
        if (!value.empty()) value += ',';
        value += tool.name;
    }
    return value;
}

bool ToolSelection::offers(std::string_view tool_name) const {
    if (!only_) return true;
    const auto* tool = find_tool(tool_name);
    return tool == nullptr || only_->contains(std::string(tool->name));
}

std::vector<std::string> ToolSelection::withheld() const {
    std::vector<std::string> names;
    if (!only_) return names;
    for (const auto& tool : kCatalog) {
        if (!only_->contains(std::string(tool.name))) names.emplace_back(tool.name);
    }
    return names;
}

std::optional<ToolPreset> ToolSelection::preset() const {
    const auto found = std::ranges::find_if(kToolPresets, [&](ToolPreset preset) {
        return of(preset) == *this;
    });
    return found == kToolPresets.end() ? std::nullopt : std::optional(*found);
}

ToolSelection ToolSelection::setting(std::string_view tool_name, bool offered) const {
    const auto* tool = find_tool(tool_name);
    if (tool == nullptr) return *this;
    std::set<std::string> names = only_.value_or(catalog_prefix(kCatalog.size()));
    if (offered) {
        names.emplace(tool->name);
    } else {
        names.erase(std::string(tool->name));
    }
    return only(std::move(names));
}

} // namespace core::tools
