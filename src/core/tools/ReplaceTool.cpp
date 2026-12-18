#include "ReplaceTool.hpp"
#include "shell/FsUtils.hpp"
#include "ToolArgumentUtils.hpp"
#include "ToolDiffUtils.hpp"
#include "ToolNames.hpp"
#include "NearMatch.hpp"
#include "../utils/JsonUtils.hpp"
#include <simdjson.h>
#include <algorithm>
#include <fstream>
#include <format>
#include <filesystem>

namespace core::tools {

ToolDefinition ReplaceTool::get_definition() const {
    return {
        .name  = std::string(names::kReplace),
        .title = "Replace",
        .description =
            "Replace one unique exact-text occurrence in a file and return a bounded diff. "
            "Prefer this tool for a single edit; use search_replace for ordered batches.",
        .parameters = {
            {"file_path",  "string", "File path.", true},
            {"old_string", "string", "Unique verbatim text to replace.", true},
            {"new_string", "string", "Replacement text.", true}
        },
        .output_schema =
            R"({"type":"object","properties":{"success":{"type":"boolean","description":"Whether the replacement completed successfully."},"file_path":{"type":"string","description":"The modified file path."},"replaced_at_line":{"type":"integer","description":"1-based line number where the replacement began."},"diff":{"type":"string","description":"Minimal contextual unified diff. Omitted for oversized, binary-like, or computationally expensive changes."},"diff_omitted":{"type":"string","description":"Why a change was applied without a diff."}},"required":["success","file_path","replaced_at_line"],"additionalProperties":false})",
        .annotations = {
            .destructive_hint = true,  // modifies file content on disk
        },
    };
}

std::string ReplaceTool::execute(const std::string& json_args, const core::context::SessionContext& context) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(json_args).get(doc) != simdjson::SUCCESS) {
        return R"({"error":"Invalid JSON arguments provided to replace."})";
    }

    std::string_view file_path, old_string, new_string;
    if (doc["file_path"].get(file_path)   != simdjson::SUCCESS)
        return R"({"error":"Missing 'file_path' argument."})";
    if (doc["old_string"].get(old_string) != simdjson::SUCCESS)
        return R"({"error":"Missing 'old_string' argument."})";
    if (doc["new_string"].get(new_string) != simdjson::SUCCESS)
        return R"({"error":"Missing 'new_string' argument."})";

    const std::string path_str(file_path);
    std::filesystem::path resolved_path;
    if (const auto access_error =
            detail::check_workspace_access(
                path_str,
                path_str,
                context,
                &resolved_path,
                names::kReplace)) {
        return *access_error;
    }
    std::error_code ec;
    if (!std::filesystem::exists(resolved_path, ec)
        || !std::filesystem::is_regular_file(resolved_path, ec)) {
        return std::format(R"({{"error":"File not found: '{}'."}})",
                           core::utils::escape_json_string(path_str));
    }

    // Read entire file.
    auto file = detail::read_whole_file(resolved_path);
    if (!file) {
        return std::format(R"({{"error":"Failed to open file for reading: '{}'."}})",
                           core::utils::escape_json_string(path_str));
    }
    std::string content = std::move(*file);

    const std::string old_str(old_string);
    if (old_str.empty()) {
        return R"({"error":"old_string is empty. Copy the exact text to replace from the file."})";
    }
    const std::size_t pos = content.find(old_str);
    if (pos == std::string::npos) {
        std::string message = "old_string not found in file.";
        if (const auto match = detail::find_fuzzy_match(content, old_str)) {
            message += '\n' + detail::describe_closest_match(*match)
                + "Copy old_string verbatim from it, indentation and line endings included.";
            // The match is shown with LF line ends; the file's must be copied.
            if (content.find("\r\n") != std::string::npos) message += " The file uses CRLF line endings.";
        } else {
            message += " Read the file again before editing; it may have changed since you last saw it.";
        }
        return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(message));
    }

    // Compute 1-based line number of the replacement start for the UI.
    const auto line_at = [&content](std::size_t offset) {
        return 1 + std::count(content.begin(), content.begin() + static_cast<std::ptrdiff_t>(offset), '\n');
    };
    const int64_t replaced_at_line = line_at(pos);

    // Reject ambiguous replacements — require the caller to add more context.
    if (content.find(old_str, pos + old_str.size()) != std::string::npos) {
        constexpr std::size_t kListedMatches = 10;
        std::string lines = std::to_string(replaced_at_line);
        std::size_t matches = 1;
        for (std::size_t at = content.find(old_str, pos + old_str.size());
             at != std::string::npos;
             at = content.find(old_str, at + old_str.size())) {
            if (++matches <= kListedMatches) lines += std::format(", {}", line_at(at));
        }
        if (matches > kListedMatches) lines += ", …";
        return std::format(
            R"({{"error":"old_string matches {} locations, starting at lines {}. Provide more surrounding context to make it unique."}})",
            matches, lines);
    }

    const std::string previous_content = content;
    content.replace(pos, old_str.size(), new_string);

    // Write back.
    std::ofstream ofs(resolved_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return std::format(R"({{"error":"Failed to open file for writing: '{}'."}})",
                           core::utils::escape_json_string(path_str));
    }
    ofs << content;
    ofs.close();

    std::string response = std::format(
        R"({{"success":true,"file_path":"{}","replaced_at_line":{})",
        core::utils::escape_json_string(resolved_path.string()),
        replaced_at_line);
    if (const auto diff = detail::build_unified_diff(
            resolved_path.string(),
            previous_content,
            content)) {
        response += detail::json_diff_field(*diff);
    } else if (previous_content != content) {
        response += detail::kJsonDiffOmittedField;
    }
    response += '}';
    return response;
}

} // namespace core::tools
