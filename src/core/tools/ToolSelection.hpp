#pragma once

/**
 * @file
 * @brief Which of Filo's built-in tools the conversation offers the model.
 *
 * The user picks a preset or switches tools one by one (/settings → Tools).
 * Only the tools of builtin_tool_catalog() can be withheld. The rest are
 * always offered when they exist: tools from MCP servers and skills (the
 * user chose those already), the harness tools a prompt framing needs, and
 * the plumbing other tools depend on (`read_tool_result` pages the output
 * every tool may save, `select_tools` loads deferred MCP tools).
 *
 * A capable model does about as well with a shell alone as with a toolbox,
 * for fewer turns and tokens: it chains searches and edits into one command
 * or script instead of one tool call per step. Each preset therefore adds
 * tools in the order a shell does their job worse, not by how useful they
 * are in general.
 */

#include <array>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::tools {

/// One built-in tool a user can switch off, as /settings lists it.
struct BuiltinToolInfo {
    std::string_view name;
    std::string_view title;
    std::string_view summary;
};

/// Every built-in tool a selection can withhold, in the order presets add
/// them.
[[nodiscard]] std::span<const BuiltinToolInfo> builtin_tool_catalog() noexcept;

/// Whether builtin_tool_catalog() lists @p name (aliases included).
[[nodiscard]] bool is_selectable_builtin_tool(std::string_view name) noexcept;

/// The named sets of built-in tools, smallest first.
enum class ToolPreset {
    Minimal,   ///< The shell alone.
    Basic,     ///< Adds what a shell does badly.
    Advanced,  ///< Adds dedicated search and edit tools, plans, subagents, memory.
    Full,      ///< Every built-in tool, including ones added later.
};

inline constexpr std::array<ToolPreset, 4> kToolPresets{
    ToolPreset::Minimal, ToolPreset::Basic, ToolPreset::Advanced, ToolPreset::Full,
};

/// "minimal", "basic", "advanced", "full": the stored value.
[[nodiscard]] std::string_view tool_preset_token(ToolPreset preset) noexcept;
/// "Minimal", "Basic", ...
[[nodiscard]] std::string_view tool_preset_label(ToolPreset preset) noexcept;
/// One sentence on what the preset adds to the one before it.
[[nodiscard]] std::string_view tool_preset_help(ToolPreset preset) noexcept;

class ToolSelection;
/// The preset's label, else "None" for no tool and "Custom" for the rest.
[[nodiscard]] std::string_view tool_selection_label(const ToolSelection& selection);

/// The built-in tools a conversation offers. Value type; cheap to copy.
class ToolSelection {
public:
    /// Every built-in tool (the default).
    ToolSelection() = default;

    [[nodiscard]] static ToolSelection all() { return {}; }
    /// Only @p names among the catalog; names it does not list are ignored.
    [[nodiscard]] static ToolSelection only(std::set<std::string> names);
    [[nodiscard]] static ToolSelection of(ToolPreset preset);

    /// The stored `builtin_tools` value: a preset token, "none", or a
    /// comma-separated list of tool names. Nullopt when it names neither a
    /// preset nor any catalog tool.
    [[nodiscard]] static std::optional<ToolSelection> parse(std::string_view value);
    /// What a conversation offers for the configured `builtin_tools`: every
    /// tool when it is empty or names nothing parse() understands.
    [[nodiscard]] static ToolSelection from_setting(std::string_view value);
    /// The value parse() reads back: a preset's token when the selection is
    /// exactly that preset, else the list ("none" when empty).
    [[nodiscard]] std::string to_setting() const;

    /// Whether the conversation offers @p tool_name. Always true for a tool
    /// the catalog does not list.
    [[nodiscard]] bool offers(std::string_view tool_name) const;
    /// The catalog tools this selection withholds, in catalog order.
    [[nodiscard]] std::vector<std::string> withheld() const;
    [[nodiscard]] bool offers_all() const noexcept { return !only_.has_value(); }

    /// The preset this selection is exactly, if any.
    [[nodiscard]] std::optional<ToolPreset> preset() const;

    /// This selection with @p tool_name switched on or off. Switching a
    /// tool off in "all" keeps every other catalog tool on.
    [[nodiscard]] ToolSelection setting(std::string_view tool_name, bool offered) const;

    friend bool operator==(const ToolSelection&, const ToolSelection&) = default;

private:
    /// Nullopt offers every built-in tool.
    std::optional<std::set<std::string>> only_;
};

} // namespace core::tools
