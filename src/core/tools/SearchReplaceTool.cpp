#include "SearchReplaceTool.hpp"
#include "shell/FsUtils.hpp"
#include "ToolArgumentUtils.hpp"
#include "ToolDiffUtils.hpp"
#include "ToolNames.hpp"
#include "NearMatch.hpp"
#include "../utils/JsonUtils.hpp"
#include <simdjson.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>
#include <optional>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <format>

namespace core::tools {

// ---------------------------------------------------------------------------
// Edit pair
// ---------------------------------------------------------------------------

struct SRBlock {
    std::string search;
    std::string replace;
};

// ---------------------------------------------------------------------------
// Block application
// ---------------------------------------------------------------------------

struct ApplyResult {
    std::string content;
    int applied{0};
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

static ApplyResult apply_blocks(
    const std::string& original,
    const std::vector<SRBlock>& blocks,
    std::string_view filepath)
{
    ApplyResult r;
    r.content = original;

    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& [search, replace] = blocks[i];
        const size_t idx = i + 1;

        if (search.empty()) {
            r.errors.push_back(std::format("Edit {}: old_string is empty.", idx));
            continue;
        }

        const size_t pos = r.content.find(search);
        if (pos == std::string::npos) {
            std::string msg = std::format(
                "Edit {}: old_string not found in {}.\n"
                "Search text was:\n{}\n",
                idx, filepath, search);

            auto match = detail::find_fuzzy_match(r.content, search);
            if (match) {
                msg += detail::describe_closest_match(*match);
            } else {
                msg += "The text is not in the file. Read it again before editing; "
                       "it may have changed since you last saw it.\n";
            }
            msg += "Tips: ensure old_string is copied verbatim from the file, "
                   "preserving all indentation (spaces/tabs), punctuation, and "
                   "line endings. Check that previous edits haven't already modified the text.";
            r.errors.push_back(std::move(msg));
            continue;
        }

        // Warn if the search text appears more than once; replace only the first.
        const size_t next = r.content.find(search, pos + search.size());
        if (next != std::string::npos) {
            r.warnings.push_back(std::format(
                "Edit {}: old_string appears more than once — only the first occurrence was replaced. "
                "Include more surrounding context to make it unique.", idx));
        }

        r.content.replace(pos, search.size(), replace);
        ++r.applied;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Tool definition & execute
// ---------------------------------------------------------------------------

// JSON Schema for each element of the "edits" array.
// Emitted verbatim as the "items" value in the serialized tool schema.
static constexpr std::string_view kEditsItemsSchema =
    R"({"type":"object","properties":{"old_string":{"type":"string","description":"Unique verbatim text to replace."},"new_string":{"type":"string","description":"Replacement text."}},"required":["old_string","new_string"],"additionalProperties":false})";

ToolDefinition SearchReplaceTool::get_definition() const {
    return {
        .name  = std::string(names::kSearchReplace),
        .title = "Edit",
        .description =
            "Apply ordered exact-text edits to one file. Copy old_string verbatim with enough "
            "context to be unique; later edits see earlier edits. Prefer replace for a single "
            "edit. Returns a bounded diff.",
        .parameters = {
            {
                .name = "file_path",
                .type = "string",
                .description = "File path.",
                .required = true,
            },
            {
                .name = "edits",
                .type = "array",
                .description =
                    R"(Ordered edits, e.g. [{"old_string":"before","new_string":"after"}]. )"
                    "Keep both fields inside each item. Send a JSON array, never a string "
                    "containing JSON; split large edits across smaller calls.",
                .required = true,
                .items_schema = std::string{kEditsItemsSchema},
            },
        },
        .output_schema =
            R"({"type":"object","properties":{"success":{"type":"boolean","description":"Whether all edits were applied successfully."},"file_path":{"type":"string","description":"The modified file path."},"blocks_applied":{"type":"integer","description":"Number of search-and-replace blocks applied."},"lines_changed":{"type":"integer","description":"Net line-count change after applying the edits."},"diff":{"type":"string","description":"Minimal contextual unified diff. Omitted for oversized, binary-like, or computationally expensive changes."},"diff_omitted":{"type":"string","description":"Why a change was applied without a diff."},"warnings":{"type":"array","items":{"type":"string"},"description":"Optional non-fatal warnings about ambiguous or repeated matches."}},"required":["success","file_path","blocks_applied","lines_changed"],"additionalProperties":false})",
        .annotations = {
            .destructive_hint = true,  // modifies file content on disk
        },
    };
}

std::string SearchReplaceTool::execute(const std::string& json_args, const core::context::SessionContext& context) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(json_args).get(doc) != simdjson::SUCCESS)
        return R"({"error":"Invalid JSON arguments provided to search_replace."})";

    std::string_view file_path_v;
    if (doc["file_path"].get(file_path_v) != simdjson::SUCCESS)
        return R"({"error":"Missing 'file_path' argument."})";

    simdjson::dom::array edits_arr;
    if (doc["edits"].get(edits_arr) != simdjson::SUCCESS)
        return R"({"error":"Missing or invalid 'edits' argument. Expected an array of {\"old_string\", \"new_string\"} objects."})";

    // Parse edits array into SRBlock vector.
    std::vector<SRBlock> blocks;
    {
        size_t idx = 0;
        for (simdjson::dom::element edit : edits_arr) {
            ++idx;
            std::string_view old_sv, new_sv;
            if (edit["old_string"].get(old_sv) != simdjson::SUCCESS)
                return std::format(R"({{"error":"Edit {} is missing 'old_string'."}})", idx);
            if (edit["new_string"].get(new_sv) != simdjson::SUCCESS)
                return std::format(R"({{"error":"Edit {} is missing 'new_string'."}})", idx);
            blocks.push_back({std::string(old_sv), std::string(new_sv)});
        }
    }

    if (blocks.empty())
        return R"({"error":"'edits' array is empty. Provide at least one {\"old_string\", \"new_string\"} edit."})";

    const std::string path_str(file_path_v);
    std::filesystem::path resolved_path;
    if (const auto access_error =
            detail::check_workspace_access(
                path_str,
                path_str,
                context,
                &resolved_path,
                names::kSearchReplace)) {
        return *access_error;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved_path, ec))
        return std::format(R"({{"error":"File not found: {}"}})",
                           core::utils::escape_json_string(path_str));

    // Read file.
    auto file = detail::read_whole_file(resolved_path);
    if (!file)
        return std::format(R"({{"error":"Cannot open file for reading: {}"}})",
                           core::utils::escape_json_string(path_str));
    const std::string file_content = std::move(*file);

    const int original_lines = static_cast<int>(
        std::count(file_content.begin(), file_content.end(), '\n'));

    const auto result = apply_blocks(file_content, blocks, file_path_v);

    if (!result.errors.empty()) {
        std::string combined;
        for (size_t i = 0; i < result.errors.size(); ++i) {
            if (i) combined += "\n\n";
            combined += result.errors[i];
        }
        return std::format(R"({{"error":"{}"}})",
                           core::utils::escape_json_string(combined));
    }

    // Write back only if content changed.
    if (result.content != file_content) {
        std::ofstream ofs(resolved_path, std::ios::binary | std::ios::trunc);
        if (!ofs)
            return std::format(R"({{"error":"Cannot open file for writing: {}"}})",
                               core::utils::escape_json_string(path_str));
        ofs << result.content;
    }

    const int new_lines = static_cast<int>(
        std::count(result.content.begin(), result.content.end(), '\n'));

    // Build success response, optionally with warnings.
    std::string resp;
    resp.reserve(128);
    resp += std::format(
        R"({{"success":true,"file_path":"{}","blocks_applied":{},"lines_changed":{})",
        core::utils::escape_json_string(resolved_path.string()),
        result.applied,
        new_lines - original_lines);
    if (const auto diff = detail::build_unified_diff(
            resolved_path.string(),
            file_content,
            result.content)) {
        resp += detail::json_diff_field(*diff);
    } else if (file_content != result.content) {
        resp += detail::kJsonDiffOmittedField;
    }
    if (!result.warnings.empty()) {
        resp += R"(,"warnings":[)";
        for (size_t i = 0; i < result.warnings.size(); ++i) {
            if (i) resp += ',';
            resp += '"';
            resp += core::utils::escape_json_string(result.warnings[i]);
            resp += '"';
        }
        resp += ']';
    }
    resp += '}';
    return resp;
}

} // namespace core::tools
