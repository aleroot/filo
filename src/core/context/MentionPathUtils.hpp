#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::context {

[[nodiscard]] bool should_escape_unquoted_mention_path_char(char ch);

[[nodiscard]] std::string escape_unquoted_mention_path(std::string_view path);

[[nodiscard]] std::string format_unquoted_mention(std::string_view path);

/// The files and folders a paste names, as a terminal pastes a drag and
/// drop (quoted or backslash-escaped, `file://` URIs), each existing and
/// absolute or `./`-relative; nullopt when any word of the paste is not one.
[[nodiscard]] std::optional<std::vector<std::string>> pasted_paths(std::string_view pasted);

[[nodiscard]] std::optional<std::string> pasted_paths_to_mentions(std::string_view pasted);

} // namespace core::context
