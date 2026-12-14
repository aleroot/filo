#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace core::agent::tool_output_history {

struct Context {
    std::string_view tool_arguments;
    std::string_view session_id;
    std::string_view task;
};

struct Limits {
    std::size_t max_chars = 8 * 1024;
    std::size_t head_chars = 5 * 1024;
    std::size_t tail_chars = 3 * 1024;
};

struct HistoryOutput {
    std::string content;
    // All current transforms that change the output discard information.
    bool needs_recovery = false;
    // The content is plain text rather than a JSON envelope, so a recovery
    // reference is appended as text.
    bool plain_text = false;
};

[[nodiscard]] HistoryOutput prepare_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits,
    std::string_view compression_mode,
    Context context);

/// Forgets which files @p session_id has read, so the next full read of an
/// unchanged file returns its content instead of the "[cached read] ...
/// unchanged" stub. For when the history no longer holds those reads.
void forget_cached_reads(std::string_view session_id);

[[nodiscard]] Limits limits_for_tool(std::string_view tool_name);

[[nodiscard]] Limits limits_for_tool(
    std::string_view tool_name,
    std::size_t token_limit);

[[nodiscard]] std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output);

[[nodiscard]] std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    std::string_view compression_mode);

[[nodiscard]] std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    std::string_view compression_mode,
    Context context);

[[nodiscard]] std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits);

[[nodiscard]] std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits,
    std::string_view compression_mode);

[[nodiscard]] std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits,
    std::string_view compression_mode,
    Context context);

} // namespace core::agent::tool_output_history
