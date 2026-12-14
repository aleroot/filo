#include "ToolOutputHistory.hpp"
#include "TruncatedToolOutput.hpp"

#include "../context/SteeringLoader.hpp"
#include "../session/SessionTranscriptReader.hpp"
#include "../tools/ExecTool.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace core::agent::tool_output_history {

namespace {

[[nodiscard]] bool looks_like_error_payload(std::string_view payload) {
    return payload.contains("\"error\"");
}

[[nodiscard]] uint64_t fnv1a64(std::string_view text) noexcept {
    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char ch : text) {
        hash ^= ch;
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] std::string digest_hex(std::string_view text) {
    return std::format("{:016x}", fnv1a64(text));
}

constexpr auto kCodeSignalPrefixes = std::to_array<std::string_view>({
    "#include", "#define", "import ", "from ", "use ", "mod ",
    "pub ", "class ", "struct ", "enum ", "interface ", "type ",
    "trait ", "impl ", "def ", "async def ", "fn ", "async fn ",
    "function ", "export ", "const ", "let ", "var ",
});

constexpr auto kCodeSignalNeedles = std::to_array<std::string_view>({
    " class ", " struct ", " enum ", " interface ", " function ",
    " operator", ") const", ") noexcept", ") override", ") ->",
    "=>", "throws ", "extends ", "implements ",
});

constexpr auto kShellSignalNeedles = std::to_array<std::string_view>({
    "error", "failed", "failure", "fatal", "panic", "exception",
    "warning", "warn", "passed", "success", "succeeded", "test",
    "undefined", "not found", "denied", "timeout", "traceback",
});

constexpr auto kGitDiffSummaryFlags = std::to_array<std::string_view>({
    "--stat", "--shortstat", "--numstat", "--name-only", "--name-status", "--summary",
});

constexpr auto kBuildTestCommandPrefixes = std::to_array<std::string_view>({
    "cargo ", "npm ", "pnpm ", "yarn ", "bun ", "pytest",
    "go test", "cmake ", "make", "ninja", "./gradlew",
    "gradle ", "mvn ", "pip ",
});

constexpr auto kBuildDiagnosticNeedles = std::to_array<std::string_view>({
    "error[", "error:", " error ", "warning[", "warning:", " failed",
    "failed ", "failure", "panic", "panicked at", "exception", "traceback",
    "cannot find", "not found", "undefined", "unresolved", "expected ",
    "mismatched types", "aborting due to", "could not compile",
});

constexpr auto kGitStatusSignalPrefixes = std::to_array<std::string_view>({
    "on branch ", "your branch ", "changes ", "modified:", "new file:",
    "deleted:", "renamed:", "untracked files:", "nothing to commit",
    "no changes added", "all conflicts fixed",
});

constexpr auto kDiffSignalPrefixes = std::to_array<std::string_view>({
    "diff --git ", "+++ ", "--- ", "@@ ", "rename from ", "rename to ",
    "new file mode ", "deleted file mode ", "index ",
    "similarity index ", "dissimilarity index ", "old mode ", "new mode ",
    "copy from ", "copy to ", "Binary files ", "GIT binary patch",
    "commit ", "Author:", "Date:",
});

enum class CompressionMode {
    Off,
    Light,
    Full,
    Ultra,
};

enum class ShellSummaryDetail {
    WithGenericPreview,
    SignalsOnly,
};

struct CompressionProfile {
    CompressionMode mode = CompressionMode::Off;
    Limits limits{};
    std::string_view label = "off";
    std::size_t max_shell_signals = 160;
    ShellSummaryDetail shell_summary_detail = ShellSummaryDetail::WithGenericPreview;
};

[[nodiscard]] CompressionMode parse_compression_mode(std::string_view mode) {
    const std::string normalized = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(mode));
    if (normalized == "light"
        || normalized == "on"
        || normalized == "true"
        || normalized == "1") {
        return CompressionMode::Light;
    }
    if (normalized == "full") {
        return CompressionMode::Full;
    }
    if (normalized == "ultra") {
        return CompressionMode::Ultra;
    }
    return CompressionMode::Off;
}

[[nodiscard]] bool uses_full_compression(CompressionMode mode) {
    return mode == CompressionMode::Full || mode == CompressionMode::Ultra;
}

[[nodiscard]] std::string_view compression_label(CompressionMode mode) {
    switch (mode) {
        case CompressionMode::Light:
            return "light";
        case CompressionMode::Full:
            return "full";
        case CompressionMode::Ultra:
            return "ultra";
        case CompressionMode::Off:
            return "off";
    }
    return "off";
}

[[nodiscard]] Limits sanitize(Limits limits) {
    if (limits.max_chars == 0) {
        limits.max_chars = 1;
    }
    if (limits.head_chars + limits.tail_chars == 0) {
        limits.head_chars = limits.max_chars;
        limits.tail_chars = 0;
        return limits;
    }

    if (limits.head_chars + limits.tail_chars > limits.max_chars) {
        const auto total = limits.head_chars + limits.tail_chars;
        const auto maxc = limits.max_chars;
        limits.head_chars = (limits.head_chars * maxc) / total;
        limits.tail_chars = maxc - limits.head_chars;
    }
    return limits;
}

[[nodiscard]] CompressionProfile compression_profile(std::string_view tool_name,
                                                     Limits limits,
                                                     CompressionMode mode) {
    CompressionProfile profile{
        .mode = mode,
        .limits = sanitize(limits),
        .label = compression_label(mode),
    };
    if (mode != CompressionMode::Ultra) {
        return profile;
    }

    if (core::tools::names::is_read_tool(tool_name)) {
        profile.limits = sanitize(Limits{
            .max_chars = std::min<std::size_t>(profile.limits.max_chars, 4 * 1024),
            .head_chars = std::min<std::size_t>(profile.limits.head_chars, 2200),
            .tail_chars = std::min<std::size_t>(profile.limits.tail_chars, 1200),
        });
        return profile;
    }

    if (tool_name == core::tools::names::kRunTerminalCommand) {
        profile.limits = sanitize(Limits{
            .max_chars = std::min<std::size_t>(profile.limits.max_chars, 5 * 1024),
            .head_chars = std::min<std::size_t>(profile.limits.head_chars, 2600),
            .tail_chars = std::min<std::size_t>(profile.limits.tail_chars, 1400),
        });
        profile.max_shell_signals = 48;
        profile.shell_summary_detail = ShellSummaryDetail::SignalsOnly;
        return profile;
    }

    return profile;
}

[[nodiscard]] std::pair<std::string_view, std::string_view>
split_preview(std::string_view text, Limits limits) {
    limits = sanitize(limits);
    if (text.size() <= limits.max_chars) {
        return {text, {}};
    }

    // Limits are byte budgets. Do not split a multi-byte UTF-8 code point:
    // these fragments are JSON-escaped and replayed to providers later.
    const auto utf8_prefix_boundary = [&](std::size_t offset) {
        offset = std::min(offset, text.size());
        while (offset > 0 && offset < text.size()
               && (static_cast<unsigned char>(text[offset]) & 0xC0U) == 0x80U) {
            --offset;
        }
        return offset;
    };
    const auto utf8_suffix_boundary = [&](std::size_t offset) {
        while (offset < text.size()
               && (static_cast<unsigned char>(text[offset]) & 0xC0U) == 0x80U) {
            ++offset;
        }
        return offset;
    };

    const std::size_t head = utf8_prefix_boundary(
        std::min(limits.head_chars, text.size()));
    const std::size_t remaining = text.size() - head;
    const std::size_t tail = std::min(limits.tail_chars, remaining);

    std::string_view head_view = text.substr(0, head);
    const std::size_t tail_start = tail > 0
        ? utf8_suffix_boundary(text.size() - tail)
        : text.size();
    std::string_view tail_view = text.substr(tail_start);
    return {head_view, tail_view};
}

[[nodiscard]] std::size_t count_lines(std::string_view text) noexcept {
    if (text.empty()) return 0;
    std::size_t count = 1;
    for (const char ch : text) {
        if (ch == '\n') ++count;
    }
    return count;
}

[[nodiscard]] std::string clipped(std::string_view text, std::size_t max_chars) {
    if (text.size() <= max_chars) {
        return std::string(text);
    }
    std::string out(text.substr(0, max_chars));
    out += "...";
    return out;
}

[[nodiscard]] std::string summary_label(CompressionMode mode, std::string_view kind) {
    return std::format("[{} {} summary]", compression_label(mode), kind);
}

[[nodiscard]] std::string first_path_segment(std::string_view path) {
    if (path.empty()) return ".";
    const std::size_t start = path.starts_with('/') ? 1 : 0;
    const std::size_t slash = path.find('/', start);
    if (slash == std::string_view::npos) {
        return std::string(path.substr(start));
    }
    return std::string(path.substr(start, slash - start));
}

void note_bucket(std::vector<std::pair<std::string, std::size_t>>& buckets,
                 std::string key) {
    auto it = std::ranges::find_if(
        buckets,
        [&key](const auto& bucket) { return bucket.first == key; });
    if (it != buckets.end()) {
        ++it->second;
        return;
    }
    buckets.emplace_back(std::move(key), 1);
}

[[nodiscard]] std::streampos soft_summary_budget(const CompressionProfile& profile) noexcept {
    return static_cast<std::streampos>(
        profile.limits.max_chars > 256 ? profile.limits.max_chars - 256
                                       : profile.limits.max_chars);
}

[[nodiscard]] std::string grep_search_summary(simdjson::dom::array matches,
                                              const CompressionProfile& profile) {
    constexpr std::size_t kMaxFiles = 40;
    constexpr std::size_t kMaxMatchesPerFile = 6;
    constexpr std::size_t kMaxLineChars = 180;

    std::ostringstream body;
    std::string current_path;
    bool has_current_path = false;
    std::size_t files_seen = 0;
    std::size_t match_count = 0;
    std::size_t kept_for_file = 0;
    bool omitted_for_file = false;
    bool body_done = false;
    for (simdjson::dom::element item : matches) {
        simdjson::dom::object object;
        std::string_view path;
        std::string_view text;
        int64_t line = 0;
        if (item.get(object) != simdjson::SUCCESS
            || object["path"].get(path) != simdjson::SUCCESS
            || object["line"].get(line) != simdjson::SUCCESS
            || object["text"].get(text) != simdjson::SUCCESS) {
            continue;
        }

        ++match_count;
        if (body_done) {
            continue;
        }
        if (!has_current_path || path != current_path) {
            if (omitted_for_file) {
                body << "  [...more matches in this file]\n";
            }
            current_path = std::string(path);
            has_current_path = true;
            kept_for_file = 0;
            omitted_for_file = false;
            ++files_seen;
            if (files_seen > kMaxFiles) {
                body << "[remaining files omitted]\n";
                body_done = true;
                continue;
            }
            body << clipped(current_path, 180) << '\n';
        }

        if (kept_for_file >= kMaxMatchesPerFile) {
            omitted_for_file = true;
            continue;
        }

        body << std::format("  {:>5} | {}\n", line, clipped(text, kMaxLineChars));
        ++kept_for_file;
        if (body.tellp() > soft_summary_budget(profile)) {
            body << "[grep summary truncated]\n";
            body_done = true;
        }
    }
    if (!body_done && omitted_for_file) {
        body << "  [...more matches in this file]\n";
    }

    std::ostringstream out;
    out << summary_label(profile.mode, "grep_search") << '\n';
    out << "Matches: " << match_count << '\n';
    out << "Use grep_search again for exact matching lines.\n\n";
    out << "Grouped matches:\n" << body.str();

    std::string result = out.str();
    if (result.size() > profile.limits.max_chars) {
        result.resize(profile.limits.max_chars);
        result += "\n[grep summary truncated]\n";
    }
    return result;
}

[[nodiscard]] std::string file_search_summary(simdjson::dom::array files,
                                              const CompressionProfile& profile) {
    constexpr std::size_t kMaxBuckets = 24;
    constexpr std::size_t kMaxPaths = 120;

    std::vector<std::pair<std::string, std::size_t>> buckets;
    std::vector<std::string> kept_paths;
    kept_paths.reserve(kMaxPaths);
    std::size_t file_count = 0;
    for (simdjson::dom::element item : files) {
        std::string_view path;
        if (item.get(path) != simdjson::SUCCESS) continue;
        ++file_count;
        note_bucket(buckets, first_path_segment(path));
        if (kept_paths.size() < kMaxPaths) {
            kept_paths.emplace_back(path);
        }
    }
    std::ranges::sort(buckets, [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    std::ostringstream out;
    out << summary_label(profile.mode, "file_search") << '\n';
    out << "Files: " << file_count << '\n';
    out << "Use file_search again for the exact complete path list.\n\n";
    if (!buckets.empty()) {
        out << "Top path groups:\n";
        for (std::size_t i = 0; i < std::min(kMaxBuckets, buckets.size()); ++i) {
            out << "- " << clipped(buckets[i].first, 120) << ": " << buckets[i].second << '\n';
        }
        out << '\n';
    }

    out << "Paths:\n";
    for (const auto& path : kept_paths) {
        out << "- " << clipped(path, 220) << '\n';
        if (out.tellp() > soft_summary_budget(profile)) {
            out << "[file_search summary truncated]\n";
            break;
        }
    }
    if (file_count > kMaxPaths) {
        out << "[remaining paths omitted]\n";
    }

    std::string result = out.str();
    if (result.size() > profile.limits.max_chars) {
        result.resize(profile.limits.max_chars);
        result += "\n[file_search summary truncated]\n";
    }
    return result;
}

[[nodiscard]] std::string list_directory_summary(simdjson::dom::array entries,
                                                 const CompressionProfile& profile) {
    constexpr std::size_t kMaxNamesPerKind = 120;

    std::vector<std::string> dir_names;
    std::vector<std::string> file_names;
    dir_names.reserve(kMaxNamesPerKind);
    file_names.reserve(kMaxNamesPerKind);
    std::size_t dirs = 0;
    std::size_t files = 0;
    for (simdjson::dom::element item : entries) {
        simdjson::dom::object object;
        std::string_view type;
        std::string_view name;
        if (item.get(object) != simdjson::SUCCESS
            || object["type"].get(type) != simdjson::SUCCESS
            || object["name"].get(name) != simdjson::SUCCESS) {
            continue;
        }
        if (type == "dir") {
            ++dirs;
            if (dir_names.size() < kMaxNamesPerKind) {
                dir_names.emplace_back(name);
            }
        } else if (type == "file") {
            ++files;
            if (file_names.size() < kMaxNamesPerKind) {
                file_names.emplace_back(name);
            }
        }
    }

    std::ostringstream out;
    out << summary_label(profile.mode, "list_directory") << '\n';
    out << "Entries: " << (dirs + files) << " (" << dirs << " dirs, " << files << " files)\n";
    out << "Use list_directory again for the exact complete listing.\n\n";

    const auto append_kind = [&](const std::vector<std::string>& names,
                                 std::size_t total,
                                 std::string_view heading) {
        out << heading << ":\n";
        for (const auto& name : names) {
            out << "- " << clipped(name, 180) << '\n';
            if (out.tellp() > soft_summary_budget(profile)) {
                out << "[list_directory summary truncated]\n";
                return;
            }
        }
        if (total > names.size()) {
            out << "[remaining " << heading << " omitted]\n";
        }
        if (total == 0) {
            out << "- <none>\n";
        }
    };

    append_kind(dir_names, dirs, "Directories");
    out << '\n';
    append_kind(file_names, files, "Files");

    std::string result = out.str();
    if (result.size() > profile.limits.max_chars) {
        result.resize(profile.limits.max_chars);
        result += "\n[list_directory summary truncated]\n";
    }
    return result;
}

[[nodiscard]] std::optional<std::string> structured_search_summary(
    std::string_view tool_name,
    std::string_view raw_output,
    const CompressionProfile& profile) {
    if (raw_output.size() <= profile.limits.max_chars) {
        return std::nullopt;
    }

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse_unpadded(raw_output).get(doc) != simdjson::SUCCESS) {
        return std::nullopt;
    }

    simdjson::dom::array items;
    if (tool_name == core::tools::names::kGrepSearch) {
        if (doc["matches"].get(items) != simdjson::SUCCESS) return std::nullopt;
        return grep_search_summary(items, profile);
    }
    if (tool_name == core::tools::names::kFileSearch) {
        if (doc["files"].get(items) != simdjson::SUCCESS) return std::nullopt;
        return file_search_summary(items, profile);
    }
    if (tool_name == core::tools::names::kListDirectory) {
        if (doc["entries"].get(items) != simdjson::SUCCESS) return std::nullopt;
        return list_directory_summary(items, profile);
    }
    return std::nullopt;
}

[[nodiscard]] bool is_code_signal_line(std::string_view trimmed) {
    if (trimmed.empty()) return false;
    const std::string lower = core::utils::str::to_lower_ascii_copy(trimmed);

    return std::ranges::any_of(
               kCodeSignalPrefixes,
               [&lower](std::string_view prefix) { return lower.starts_with(prefix); })
        || std::ranges::any_of(
               kCodeSignalNeedles,
               [&lower](std::string_view needle) { return lower.contains(needle); });
}

[[nodiscard]] bool is_instruction_file(std::string_view path) {
    // What counts as steering is the steering tables' decision, not this file's:
    // a locally retyped list is how CURSOR.md and AGENTS.override.md ended up
    // summarized as ordinary output while the prompt treated them as steering.
    // The *file* predicate: the tool argument may name the steering directory
    // itself (a listing), which is not instruction text.
    if (core::context::is_steering_file_candidate(std::filesystem::path(path))) {
        return true;
    }
    // Instruction conventions belonging to other tools, which Filo never loads
    // as steering but which are still worth summarizing structurally.
    const std::string lower = core::utils::str::to_lower_ascii_copy(path);
    return lower.ends_with("skill.md")
        || lower.ends_with("rules.md")
        || lower.ends_with(".cursorrules")
        || lower.contains("/skills/");
}

[[nodiscard]] std::string structural_file_summary(std::string_view content,
                                                  std::size_t max_chars) {
    constexpr std::size_t kMaxSignals = 160;
    constexpr std::size_t kMaxLineChars = 180;
    std::vector<std::pair<std::size_t, std::string>> signals;
    signals.reserve(64);

    std::istringstream lines{std::string(content)};
    std::string line;
    std::size_t line_no = 1;
    while (std::getline(lines, line)) {
        const std::string trimmed = core::utils::str::trim_ascii_copy(line);
        if (is_code_signal_line(trimmed)) {
            std::string kept = trimmed;
            if (kept.size() > kMaxLineChars) {
                kept.resize(kMaxLineChars);
                kept += "...";
            }
            signals.emplace_back(line_no, std::move(kept));
            if (signals.size() >= kMaxSignals) break;
        }
        ++line_no;
    }

    const std::size_t head_chars = std::min<std::size_t>(max_chars / 5, 2400);
    const std::size_t tail_chars = std::min<std::size_t>(max_chars / 5, 1800);
    const auto [head, tail] = split_preview(content, Limits{
        .max_chars = head_chars + tail_chars,
        .head_chars = head_chars,
        .tail_chars = tail_chars,
    });

    std::ostringstream out;
    out << "[light read summary]\n";
    out << "Original chars: " << content.size() << "\n";
    out << "Original lines: " << count_lines(content) << "\n";
    out << "Use read with offset_line/limit_lines for exact source slices.\n";
    if (!signals.empty()) {
        out << "\nStructural lines:\n";
        const std::size_t signal_budget = max_chars > tail_chars + 512
            ? max_chars - tail_chars - 512
            : max_chars;
        for (const auto& [line_number, text] : signals) {
            out << std::format("{:>5} | {}\n", line_number, text);
            if (out.tellp() > static_cast<std::streampos>(signal_budget)) {
                out << "[structural lines truncated]\n";
                break;
            }
        }
    }
    out << "\nHead:\n" << head;
    if (!tail.empty()) {
        out << "\n\nTail:\n" << tail;
    }

    std::string result = out.str();
    if (result.size() > max_chars) {
        result.resize(max_chars);
        result += "\n[light summary truncated]\n";
    }
    return result;
}

[[nodiscard]] bool is_shell_signal_line(std::string_view trimmed) {
    const std::string lower = core::utils::str::to_lower_ascii_copy(trimmed);
    return std::ranges::any_of(
        kShellSignalNeedles,
        [&lower](std::string_view needle) { return lower.contains(needle); });
}

[[nodiscard]] std::string shell_output_summary(std::string_view output,
                                               int64_t exit_code,
                                               std::size_t max_chars) {
    constexpr std::size_t kMaxSignals = 120;
    constexpr std::size_t kMaxLineChars = 220;
    std::vector<std::string> signals;
    signals.reserve(48);

    std::istringstream lines{std::string(output)};
    std::string line;
    while (std::getline(lines, line)) {
        std::string trimmed = core::utils::str::trim_ascii_copy(line);
        if (!is_shell_signal_line(trimmed)) continue;
        if (trimmed.size() > kMaxLineChars) {
            trimmed.resize(kMaxLineChars);
            trimmed += "...";
        }
        if (std::ranges::find(signals, trimmed) == signals.end()) {
            signals.push_back(std::move(trimmed));
        }
        if (signals.size() >= kMaxSignals) break;
    }

    const std::size_t head_chars = std::min<std::size_t>(max_chars / 4, 3000);
    const std::size_t tail_chars = std::min<std::size_t>(max_chars / 4, 3000);
    const auto [head, tail] = split_preview(output, Limits{
        .max_chars = head_chars + tail_chars,
        .head_chars = head_chars,
        .tail_chars = tail_chars,
    });

    std::ostringstream out;
    out << "[light shell summary]\n";
    out << "Exit code: " << exit_code << "\n";
    out << "Original chars: " << output.size() << "\n";
    out << "Original lines: " << count_lines(output) << "\n";
    if (!signals.empty()) {
        out << "\nSignal lines:\n";
        const std::size_t signal_budget = max_chars > tail_chars + 512
            ? max_chars - tail_chars - 512
            : max_chars;
        for (const auto& signal : signals) {
            out << "- " << signal << "\n";
            if (out.tellp() > static_cast<std::streampos>(signal_budget)) {
                out << "[signal lines truncated]\n";
                break;
            }
        }
    }
    out << "\nHead:\n" << head;
    if (!tail.empty()) {
        out << "\n\nTail:\n" << tail;
    }

    std::string result = out.str();
    if (result.size() > max_chars) {
        result.resize(max_chars);
        result += "\n[light summary truncated]\n";
    }
    return result;
}

[[nodiscard]] std::string oversized_full_file_summary(std::string_view content,
                                                      std::size_t max_chars) {
    std::string summary = structural_file_summary(content, max_chars);
    constexpr std::string_view kLightHeader = "[light read summary]";
    if (summary.starts_with(kLightHeader)) {
        summary.replace(0, kLightHeader.size(), "[full read summary]");
    }
    return summary;
}

[[nodiscard]] std::string wrapped_light_payload(std::string_view tool_name,
                                                std::string_view field_name,
                                                std::string_view original_payload,
                                                std::string_view compressed_payload,
                                                std::string_view path_or_command = {},
                                                std::optional<std::size_t> original_lines = std::nullopt) {
    core::utils::JsonWriter writer(512 + compressed_payload.size());
    {
        auto object = writer.object();
        writer.kv_bool("compressed", true).comma()
              .kv_str("compression", "light").comma()
              .kv_str("tool", tool_name).comma()
              .kv_num("original_chars", static_cast<int64_t>(original_payload.size()));
        if (original_lines.has_value()) {
            writer.comma().kv_num("original_lines", static_cast<int64_t>(*original_lines));
        }
        writer.comma().kv_num("kept_chars", static_cast<int64_t>(compressed_payload.size()));
        if (!path_or_command.empty()) {
            writer.comma().kv_str(
                tool_name == core::tools::names::kRunTerminalCommand ? "command" : "path",
                path_or_command);
        }
        writer.comma()
              .kv_str("digest_fnv1a64", digest_hex(original_payload)).comma()
              .kv_str(field_name, compressed_payload);
    }
    return std::move(writer).take();
}

struct FileCacheEntry {
    std::string digest;
    std::size_t line_count = 0;
    std::size_t original_chars = 0;
    std::size_t read_count = 0;
};

class FullCompressionCache {
public:
    struct TouchResult {
        std::size_t read_count = 0;
        bool unchanged = false;
    };

    TouchResult touch(std::string_view session_id,
                      std::string_view path,
                      std::string_view digest,
                      std::size_t line_count,
                      std::size_t original_chars) {
        const std::string session = session_id.empty() ? "default" : std::string(session_id);
        const std::string path_key = path.empty()
            ? std::string("content:") + std::string(digest)
            : std::string(path);
        const std::string key = session + '\n' + path_key;

        std::lock_guard lock(mutex_);
        auto it = files_.find(key);
        if (it != files_.end()) {
            FileCacheEntry& entry = it->second;
            const bool unchanged = entry.digest == digest;
            ++entry.read_count;
            entry.digest = std::string(digest);
            entry.line_count = line_count;
            entry.original_chars = original_chars;
            return TouchResult{
                .read_count = entry.read_count,
                .unchanged = unchanged,
            };
        }

        if (files_.size() >= kMaxEntries) {
            files_.erase(files_.begin());
        }

        FileCacheEntry entry;
        entry.digest = std::string(digest);
        entry.line_count = line_count;
        entry.original_chars = original_chars;
        entry.read_count = 1;

        TouchResult result{
            .read_count = entry.read_count,
            .unchanged = false,
        };
        files_[key] = std::move(entry);
        return result;
    }

    void forget_session(std::string_view session_id) {
        std::string prefix = session_id.empty() ? "default" : std::string(session_id);
        prefix += '\n';
        std::lock_guard lock(mutex_);
        std::erase_if(files_, [&](const auto& item) { return item.first.starts_with(prefix); });
    }

private:
    static constexpr std::size_t kMaxEntries = 512;
    std::mutex mutex_;
    std::unordered_map<std::string, FileCacheEntry> files_;
};

FullCompressionCache& full_cache() {
    static FullCompressionCache cache;
    return cache;
}

[[nodiscard]] bool is_line_range_request(std::string_view tool_arguments) {
    const auto offset_line = core::utils::json::first_int64_field(tool_arguments, {"offset_line"});
    const auto limit_lines = core::utils::json::first_int64_field(tool_arguments, {"limit_lines"});
    return (offset_line.has_value() && *offset_line > 1)
        || (limit_lines.has_value() && *limit_lines > 0);
}

[[nodiscard]] std::string compact_path_label(std::string_view path) {
    if (path.empty()) return "<content>";
    constexpr std::size_t kMaxPathChars = 120;
    if (path.size() <= kMaxPathChars) return std::string(path);
    return "..." + std::string(path.substr(path.size() - kMaxPathChars + 3));
}

[[nodiscard]] std::string wrapped_full_payload(std::string_view tool_name,
                                               std::string_view field_name,
                                               std::string_view path_or_command,
                                               std::string_view original_payload,
                                               std::string_view compressed_payload,
                                               std::string_view compression) {
    core::utils::JsonWriter writer(768 + compressed_payload.size());
    {
        auto object = writer.object();
        writer.kv_bool("compressed", true).comma()
              .kv_str("compression", compression).comma()
              .kv_str("tool", tool_name).comma()
              .kv_num("original_chars", static_cast<int64_t>(original_payload.size())).comma()
              .kv_num("kept_chars", static_cast<int64_t>(compressed_payload.size())).comma()
              .kv_str("digest_fnv1a64", digest_hex(original_payload));
        if (!path_or_command.empty()) {
            writer.comma().kv_str(
                tool_name == core::tools::names::kRunTerminalCommand ? "command" : "path",
                path_or_command);
        }
        writer.comma().kv_str(field_name, compressed_payload);
    }
    return std::move(writer).take();
}

[[nodiscard]] std::string cached_file_stub(std::string_view path,
                                           std::size_t line_count,
                                           std::size_t original_chars,
                                           std::size_t read_count,
                                           std::string_view digest) {
    return std::format(
        "[cached read] {} unchanged ({} lines, {} chars, read {}x, digest {}). "
        "Use read with offset_line/limit_lines for exact source slices.",
        compact_path_label(path),
        line_count,
        original_chars,
        read_count,
        digest);
}

[[nodiscard]] std::optional<std::string> full_compress_read(
    std::string_view tool_name,
    std::string_view raw_output,
    Context context,
    const CompressionProfile& profile) {
    const auto content = core::utils::json::first_string_field(raw_output, {"content"});
    if (!content.has_value()) {
        return std::nullopt;
    }

    const auto path = core::utils::json::first_string_field(context.tool_arguments, {"path"}).value_or("");
    if (is_instruction_file(path)) {
        return std::nullopt;
    }

    const std::string digest = digest_hex(*content);
    const std::size_t line_count = count_lines(*content);
    const auto touch = full_cache().touch(
        context.session_id,
        path,
        digest,
        line_count,
        content->size());

    const bool line_range = is_line_range_request(context.tool_arguments);
    if (touch.unchanged && !line_range) {
        const std::string stub = cached_file_stub(
            path,
            line_count,
            content->size(),
            touch.read_count,
            digest);
        return wrapped_full_payload(
            tool_name,
            "content",
            path,
            *content,
            stub,
            profile.label);
    }

    // Exact offset/limit slices are the recovery path the summary itself
    // recommends. Replacing them with a structural digest would hide the
    // lines the model just asked for.
    if (line_range) {
        return std::nullopt;
    }

    if (raw_output.size() > profile.limits.max_chars) {
        const std::string summary =
            oversized_full_file_summary(*content, profile.limits.max_chars);
        if (summary.size() < raw_output.size()) {
            return wrapped_full_payload(
                tool_name,
                "content",
                path,
                *content,
                summary,
                profile.label);
        }
    }

    return std::nullopt;
}

[[nodiscard]] std::string command_family(std::string_view command) {
    const std::string lower = core::utils::str::to_lower_ascii_copy(
        core::utils::str::trim_ascii_view(command));
    if (lower.starts_with("git status")) return "git-status";
    if (lower.starts_with("git diff") || lower.starts_with("git show")) {
        if (std::ranges::any_of(
                kGitDiffSummaryFlags,
                [&lower](std::string_view flag) { return lower.contains(flag); })) {
            return "git-diff-summary";
        }
        return "git-diff";
    }
    if (lower.starts_with("git log")) return "git-log";
    if (std::ranges::any_of(
            kBuildTestCommandPrefixes,
            [&lower](std::string_view prefix) { return lower.starts_with(prefix); })) {
        return "build-test";
    }
    return "generic";
}

[[nodiscard]] bool is_build_test_diagnostic_output(std::string_view output,
                                                   int64_t exit_code) {
    if (exit_code != 0) return true;

    const std::string lower = core::utils::str::to_lower_ascii_copy(output);
    return std::ranges::any_of(
        kBuildDiagnosticNeedles,
        [&lower](std::string_view needle) { return lower.contains(needle); });
}

[[nodiscard]] bool is_porcelain_status_line(std::string_view line) {
    if (line.size() < 2) return false;
    if (line.starts_with("##")) return true;
    if (line.starts_with("??") || line.starts_with("!!")) return true;
    constexpr std::string_view kStatusChars = " MADRCU?!";
    const bool has_status =
        kStatusChars.find(line[0]) != std::string_view::npos
        && kStatusChars.find(line[1]) != std::string_view::npos
        && (line[0] != ' ' || line[1] != ' ');
    if (!has_status) return false;
    return line.size() == 2
        || line[2] == ' '
        || line[2] == '\t'
        || line[2] == '"';
}

[[nodiscard]] bool is_git_status_signal(std::string_view line) {
    if (is_porcelain_status_line(line)) return true;
    const std::string trimmed = core::utils::str::trim_ascii_copy(line);
    const std::string lower = core::utils::str::to_lower_ascii_copy(trimmed);
    return std::ranges::any_of(
               kGitStatusSignalPrefixes,
               [&lower](std::string_view prefix) { return lower.starts_with(prefix); })
        || is_porcelain_status_line(trimmed);
}

[[nodiscard]] bool is_diff_signal(std::string_view line) {
    return std::ranges::any_of(
               kDiffSignalPrefixes,
               [line](std::string_view prefix) { return line.starts_with(prefix); })
        || line.starts_with('+')
        || line.starts_with('-');
}

[[nodiscard]] std::string diff_shell_summary(std::string_view output,
                                             std::string_view command,
                                             int64_t exit_code,
                                             std::size_t max_chars) {
    std::ostringstream out;
    out << "[full shell context pack]\n";
    out << "Command family: git-diff\n";
    out << "Exit code: " << exit_code << "\n";
    out << "Original chars: " << output.size() << "\n\n";
    out << "Structural diff lines:\n";

    bool truncated = false;
    const std::size_t budget = max_chars > 128 ? max_chars - 128 : max_chars;
    std::istringstream lines{std::string(output)};
    std::string line;
    while (std::getline(lines, line)) {
        if (!is_diff_signal(line)) continue;
        const std::streamoff next_size =
            static_cast<std::streamoff>(out.tellp())
            + static_cast<std::streamoff>(line.size())
            + 1;
        if (next_size > static_cast<std::streamoff>(budget)) {
            truncated = true;
            break;
        }
        out << line << '\n';
    }

    if (truncated) {
        out << "[structural diff lines truncated; rerun "
            << (command.empty() ? std::string("the diff command") : std::string(command))
            << " for exact output]\n";
    }

    std::string result = out.str();
    if (result.size() > max_chars) {
        result.resize(max_chars);
        result += "\n[full shell context pack truncated]\n";
    }
    return result;
}

[[nodiscard]] std::string pattern_shell_summary(std::string_view output,
                                                std::string_view command,
                                                int64_t exit_code,
                                                const CompressionProfile& profile) {
    const std::string family = command_family(command);
    if (family == "git-diff") {
        return diff_shell_summary(
            output,
            command,
            exit_code,
            profile.limits.max_chars);
    }

    std::vector<std::string> signals;
    signals.reserve(96);

    std::istringstream lines{std::string(output)};
    std::string line;
    while (std::getline(lines, line)) {
        const std::string trimmed = core::utils::str::trim_ascii_copy(line);
        if (trimmed.empty()) continue;

        bool keep = false;
        if (family == "git-status") {
            keep = is_git_status_signal(line);
        } else if (family == "git-diff-summary") {
            keep = true;
        } else if (family == "git-log") {
            keep = !trimmed.empty();
        } else {
            keep = is_shell_signal_line(trimmed);
        }

        if (!keep) continue;
        constexpr std::size_t kMaxLineChars = 240;
        const bool keep_verbatim =
            family == "git-status" || family == "git-diff-summary";
        const bool preserve_duplicates = family == "git-diff-summary";
        std::string kept = keep_verbatim ? line : trimmed;
        if (kept.size() > kMaxLineChars) {
            kept.resize(kMaxLineChars);
            kept += "...";
        }
        if (preserve_duplicates || std::ranges::find(signals, kept) == signals.end()) {
            signals.push_back(std::move(kept));
        }
        if (signals.size() >= profile.max_shell_signals) break;
    }

    if (signals.empty()) {
        return shell_output_summary(output, exit_code, profile.limits.max_chars);
    }

    const auto [head, tail] = split_preview(output, Limits{
        .max_chars = std::min<std::size_t>(profile.limits.max_chars / 2, 4800),
        .head_chars = std::min<std::size_t>(profile.limits.max_chars / 4, 2400),
        .tail_chars = std::min<std::size_t>(profile.limits.max_chars / 4, 2400),
    });

    std::ostringstream out;
    out << "[full shell context pack]\n";
    out << "Command family: " << family << "\n";
    out << "Exit code: " << exit_code << "\n";
    out << "Original chars: " << output.size() << "\n\n";
    out << "Signal lines:\n";
    const std::size_t signal_budget = profile.limits.max_chars > 1024
        ? profile.limits.max_chars - 1024
        : profile.limits.max_chars;
    for (const auto& signal : signals) {
        out << "- " << signal << "\n";
        if (out.tellp() > static_cast<std::streampos>(signal_budget)) {
            out << "[signal lines truncated]\n";
            break;
        }
    }
    if (family == "generic"
        && profile.shell_summary_detail == ShellSummaryDetail::WithGenericPreview) {
        out << "\nHead:\n" << head;
        if (!tail.empty()) out << "\n\nTail:\n" << tail;
    }

    std::string result = out.str();
    if (result.size() > profile.limits.max_chars) {
        result.resize(profile.limits.max_chars);
        result += "\n[full shell context pack truncated]\n";
    }
    return result;
}

// A pasted unified diff is not the git-diff summary below. Three structural
// markers is enough to refuse a lossy rewrite and keep a verbatim head/tail.
[[nodiscard]] bool is_unified_diff(std::string_view text) {
    int markers = 0;
    int lines = 0;
    std::size_t i = 0;
    while (i < text.size() && lines < 200) {
        const std::size_t end = text.find('\n', i);
        const std::size_t stop = end == std::string_view::npos ? text.size() : end;
        std::string_view line = text.substr(i, stop - i);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.starts_with("diff --git ") || line.starts_with("@@ ")
            || line.starts_with("+++ ") || line.starts_with("--- ")) {
            ++markers;
        }
        ++lines;
        if (end == std::string_view::npos) break;
        i = end + 1;
    }
    return markers >= 3;
}

[[nodiscard]] std::optional<std::string> full_compress_shell_output(
    std::string_view raw_output,
    Context context,
    const CompressionProfile& profile) {
    const auto output = core::utils::json::first_string_field(raw_output, {"output"});
    if (!output.has_value()) {
        return std::nullopt;
    }
    const auto command = core::utils::json::first_string_field(context.tool_arguments, {"command"}).value_or("");
    const int64_t exit_code = core::utils::json::first_int64_field_or_zero(raw_output, {"exit_code"});
    const std::string family = command_family(command);

    if (family == "build-test" && is_build_test_diagnostic_output(*output, exit_code)) {
        return std::nullopt;
    }
    if (family != "git-diff" && family != "git-diff-summary" && is_unified_diff(*output)) {
        return std::nullopt;
    }

    const bool known_family = family != "generic";
    if (!known_family && output->size() <= profile.limits.max_chars) {
        return std::nullopt;
    }

    const std::string summary =
        pattern_shell_summary(*output, command, exit_code, profile);
    if (summary.size() >= raw_output.size()) {
        return std::nullopt;
    }
    return wrapped_full_payload(
        core::tools::names::kRunTerminalCommand,
        "output",
        command,
        *output,
        summary,
        profile.label);
}

[[nodiscard]] std::optional<std::string> light_compress_tool_output(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits,
    Context context) {
    const CompressionProfile profile = compression_profile(
        tool_name,
        limits,
        CompressionMode::Light);

    if (core::tools::names::is_read_tool(tool_name)) {
        const auto content = core::utils::json::first_string_field(raw_output, {"content"});
        if (!content.has_value() || content->size() <= profile.limits.max_chars) {
            return std::nullopt;
        }
        const std::string compressed =
            structural_file_summary(*content, profile.limits.max_chars);
        if (compressed.size() >= raw_output.size()) {
            return std::nullopt;
        }
        const auto path = core::utils::json::first_string_field(context.tool_arguments, {"path"}).value_or("");
        return wrapped_light_payload(
            tool_name,
            "content",
            *content,
            compressed,
            path,
            count_lines(*content));
    }

    if (tool_name == core::tools::names::kRunTerminalCommand) {
        const auto output = core::utils::json::first_string_field(raw_output, {"output"});
        if (!output.has_value() || output->size() <= profile.limits.max_chars) {
            return std::nullopt;
        }
        const int64_t exit_code = core::utils::json::first_int64_field_or_zero(raw_output, {"exit_code"});
        const std::string compressed =
            shell_output_summary(*output, exit_code, profile.limits.max_chars);
        if (compressed.size() >= raw_output.size()) {
            return std::nullopt;
        }
        const auto command = core::utils::json::first_string_field(context.tool_arguments, {"command"}).value_or("");
        return wrapped_light_payload(
            tool_name,
            "output",
            *output,
            compressed,
            command,
            count_lines(*output));
    }

    if (auto compressed = structured_search_summary(tool_name, raw_output, profile);
        compressed.has_value() && compressed->size() < raw_output.size()) {
        return wrapped_light_payload(tool_name, "summary", raw_output, *compressed);
    }

    return std::nullopt;
}

[[nodiscard]] std::optional<std::string> full_compress_tool_output(
    std::string_view tool_name,
    std::string_view raw_output,
    Context context,
    const CompressionProfile& profile) {
    if (core::tools::names::is_read_tool(tool_name)) {
        return full_compress_read(tool_name, raw_output, context, profile);
    }
    if (tool_name == core::tools::names::kRunTerminalCommand) {
        return full_compress_shell_output(raw_output, context, profile);
    }
    if (auto compressed = structured_search_summary(tool_name, raw_output, profile);
        compressed.has_value() && compressed->size() < raw_output.size()) {
        return wrapped_full_payload(
            tool_name,
            "summary",
            {},
            raw_output,
            *compressed,
            profile.label);
    }
    return std::nullopt;
}

// --- extractive pack -------------------------------------------------------
// One forward pass keeps verbatim lines (citations, headings, query
// hits) and drops the rest. Abstractive compression, a second model call,
// is slower and can invent paths. This pack never paraphrases.

constexpr std::string_view kExtractiveNotice =
    "Verbatim excerpts from the whole output, not a paraphrase. "
    "Dropped text stays on disk; read it with read_tool_result.\n";

constexpr std::size_t kMaxScanLines = 200000;
constexpr std::size_t kMaxHits = 3000;
constexpr std::size_t kAnchorWindow = 8;
constexpr std::size_t kExcerptChars = 220;

[[nodiscard]] bool is_word_char(unsigned char c) noexcept {
    return std::isalnum(c) != 0 || c == '_';
}

[[nodiscard]] std::string_view trim_view(std::string_view text) noexcept {
    while (!text.empty()
           && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
        text.remove_prefix(1);
    }
    while (!text.empty()
           && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
        text.remove_suffix(1);
    }
    return text;
}

[[nodiscard]] std::size_t utf8_start(std::string_view text, std::size_t pos) noexcept {
    while (pos > 0 && pos < text.size()
           && (static_cast<unsigned char>(text[pos]) & 0xC0U) == 0x80U) {
        --pos;
    }
    return pos;
}

[[nodiscard]] std::size_t utf8_end(std::string_view text, std::size_t pos) noexcept {
    while (pos > 0 && pos < text.size()
           && (static_cast<unsigned char>(text[pos]) & 0xC0U) == 0x80U) {
        --pos;
    }
    return pos;
}

[[nodiscard]] std::string clip_copy(std::string_view text, std::size_t max_chars) {
    if (text.size() <= max_chars) return std::string(text);
    const std::size_t end = utf8_end(text, max_chars);
    std::string out(text.substr(0, end));
    out += "...";
    return out;
}

[[nodiscard]] bool is_heading_line(std::string_view trimmed) {
    if (trimmed.starts_with('#')) return true;
    return trimmed.size() >= 4 && trimmed.size() <= 80 && trimmed.ends_with(':')
        && !trimmed.contains("http");
}

[[nodiscard]] bool contains_word(std::string_view lower, std::string_view term) {
    std::size_t pos = 0;
    while ((pos = lower.find(term, pos)) != std::string_view::npos) {
        const bool left = pos == 0 || !is_word_char(static_cast<unsigned char>(lower[pos - 1]));
        const std::size_t after = pos + term.size();
        const bool right = after >= lower.size()
            || !is_word_char(static_cast<unsigned char>(lower[after]));
        if (left && right) return true;
        pos = after;
    }
    return false;
}

[[nodiscard]] bool is_stopword(std::string_view word) {
    constexpr auto kStop = std::to_array<std::string_view>({
        "the", "and", "for", "with", "from", "that", "this", "are", "was",
        "were", "you", "your", "not", "but", "into", "about", "have", "has",
        "http", "https", "www", "com",
    });
    return std::ranges::find(kStop, word) != kStop.end();
}

struct TermSet {
    std::vector<std::string> terms;

    void consider(std::string word) {
        if (word.size() < 3 || word.size() > 64 || terms.size() >= 24) return;
        if (std::ranges::all_of(word, [](unsigned char c) { return std::isdigit(c) != 0; })) {
            return;
        }
        if (is_stopword(word)) return;
        if (std::ranges::find(terms, word) != terms.end()) return;
        terms.push_back(std::move(word));
    }

    void add_text(std::string_view text) {
        std::string word;
        auto flush = [&] {
            if (word.empty()) return;
            for (char& c : word) {
                const auto uc = static_cast<unsigned char>(c);
                if (uc >= 'A' && uc <= 'Z') c = static_cast<char>(uc - 'A' + 'a');
            }
            consider(std::move(word));
            word.clear();
        };
        for (const unsigned char c : text) {
            if (is_word_char(c)) word.push_back(static_cast<char>(c));
            else flush();
        }
        flush();
    }

    explicit TermSet(std::string_view tool_arguments) {
        if (tool_arguments.empty()) return;
        simdjson::dom::parser parser;
        simdjson::padded_string padded(tool_arguments);
        simdjson::dom::element doc;
        if (parser.parse(padded).get(doc) != simdjson::SUCCESS) {
            add_text(tool_arguments);
            return;
        }
        simdjson::dom::object object;
        if (doc.get(object) != simdjson::SUCCESS) {
            add_text(tool_arguments);
            return;
        }
        constexpr auto kPreferred = std::to_array<std::string_view>({
            "query", "pattern", "command", "path", "url", "code", "prompt",
        });
        for (const auto key : kPreferred) {
            if (const auto value = core::utils::json::optional_string_field(object, key)) {
                add_text(*value);
            }
        }
        for (const auto field : object) {
            std::string_view value;
            if (field.value.get(value) == simdjson::SUCCESS) add_text(value);
        }
    }

    explicit TermSet(const Context& context) : TermSet(context.tool_arguments) {
        add_text(context.task);
    }

    [[nodiscard]] int score(std::string_view lower) const {
        int total = 0;
        for (const auto& term : terms) {
            if (term.size() >= 8) {
                if (lower.contains(term)) total += 40;
            } else if (contains_word(lower, term)) {
                total += 24;
            }
        }
        return total;
    }

    [[nodiscard]] std::size_t earliest_match(std::string_view lower) const {
        std::size_t match = std::string_view::npos;
        for (const auto& term : terms) {
            const auto found = lower.find(term);
            if (found != std::string_view::npos
                && (match == std::string_view::npos || found < match)) {
                match = found;
            }
        }
        return match;
    }

    [[nodiscard]] std::string label() const {
        std::string out;
        for (const auto& term : terms) {
            if (!out.empty()) out += ", ";
            if (out.size() + term.size() > 180) break;
            out += term;
        }
        return out;
    }
};

[[nodiscard]] std::string fold_ascii(std::string_view text) {
    std::string lower(text.size(), '\0');
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto uc = static_cast<unsigned char>(text[i]);
        lower[i] = (uc >= 'A' && uc <= 'Z') ? static_cast<char>(uc - 'A' + 'a')
                                            : static_cast<char>(uc);
    }
    return lower;
}

[[nodiscard]] std::string excerpt_text(std::string_view text, const TermSet& terms) {
    if (text.size() <= kExcerptChars) return std::string(text);
    const std::string lower = fold_ascii(text);
    const std::size_t match = terms.earliest_match(lower);
    std::size_t begin = 0;
    if (match != std::string_view::npos && match > 40) begin = utf8_start(text, match - 40);
    std::size_t end = std::min(text.size(), begin + kExcerptChars);
    if (end < text.size()) end = utf8_end(text, end);
    if (end <= begin) end = std::min(text.size(), begin + 1);
    std::string out;
    if (begin > 0) out += "...";
    out.append(text.substr(begin, end - begin));
    if (end < text.size()) out += "...";
    return out;
}

struct Span {
    std::size_t number = 0;
    std::size_t part = 0;
    std::string_view text;
    int score = 0;
    bool anchor = false;
};

struct Collected {
    std::vector<Span> spans;
    std::size_t lines = 0;
    bool stopped = false;
};

[[nodiscard]] Collected collect_spans(std::string_view text,
                                      const TermSet& terms,
                                      bool prose) {
    Collected out;
    std::vector<Span> head;
    std::vector<Span> hits;
    std::array<Span, kAnchorWindow> tail{};
    std::size_t tail_count = 0;
    std::size_t tail_next = 0;
    std::unordered_set<std::uint64_t> seen_hits;
    std::string folded;
    head.reserve(kAnchorWindow);
    hits.reserve(64);
    folded.reserve(256);

    auto push_span = [&](std::size_t number, std::size_t part, std::string_view piece) {
        piece = trim_view(piece);
        if (piece.empty()) return;
        folded.assign(piece.begin(), piece.end());
        for (char& c : folded) {
            const auto uc = static_cast<unsigned char>(c);
            if (uc >= 'A' && uc <= 'Z') c = static_cast<char>(uc - 'A' + 'a');
        }
        const std::string_view lower(folded);
        const int score = terms.score(lower) + (is_heading_line(piece) ? 20 : 0);
        Span span{
            .number = number,
            .part = part,
            .text = piece,
            .score = score,
            .anchor = false,
        };
        if (head.size() < kAnchorWindow) {
            span.anchor = true;
            head.push_back(span);
            return;
        }
        span.anchor = true;
        tail[tail_next] = span;
        tail_next = (tail_next + 1) % kAnchorWindow;
        if (tail_count < kAnchorWindow) ++tail_count;
        if (score <= 0 || hits.size() >= kMaxHits) return;
        if (!seen_hits.insert(fnv1a64(piece)).second) return;
        span.anchor = false;
        hits.push_back(span);
    };

    std::size_t cursor = 0;
    std::size_t number = 1;
    while (cursor < text.size()) {
        if (number > kMaxScanLines) {
            out.stopped = true;
            break;
        }
        const std::size_t end = text.find('\n', cursor);
        const std::size_t stop = end == std::string_view::npos ? text.size() : end;
        std::string_view line = text.substr(cursor, stop - cursor);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (prose && line.size() > 320) {
            std::size_t start = 0;
            std::size_t part = 0;
            while (start < line.size() && part < 80) {
                const auto dot = line.find(". ", start);
                const std::size_t sentence_end =
                    dot == std::string_view::npos ? line.size() : dot + 1;
                push_span(number, part, line.substr(start, sentence_end - start));
                ++part;
                if (dot == std::string_view::npos) {
                    start = line.size();
                    break;
                }
                start = dot + 2;
            }
            if (start < line.size()) push_span(number, part, line.substr(start));
        } else {
            push_span(number, 0, line);
        }
        ++out.lines;
        ++number;
        if (end == std::string_view::npos) break;
        cursor = end + 1;
    }

    std::vector<Span> all = head;
    all.insert(all.end(), hits.begin(), hits.end());
    const std::size_t tail_begin = tail_count < kAnchorWindow ? 0 : tail_next;
    for (std::size_t n = 0; n < tail_count; ++n) {
        all.push_back(tail[(tail_begin + n) % kAnchorWindow]);
    }
    std::ranges::sort(all, [](const Span& a, const Span& b) {
        if (a.number != b.number) return a.number < b.number;
        return a.part < b.part;
    });
    for (const Span& span : all) {
        if (!out.spans.empty()
            && out.spans.back().number == span.number
            && out.spans.back().part == span.part) {
            Span& prev = out.spans.back();
            prev.anchor = prev.anchor || span.anchor;
            prev.score = std::max(prev.score, span.score);
            continue;
        }
        out.spans.push_back(span);
    }
    return out;
}

[[nodiscard]] std::string span_label(const Span& span) {
    std::string label = "L";
    label += std::to_string(span.number);
    if (span.part > 0) {
        label += '.';
        label += std::to_string(span.part);
    }
    return label;
}

[[nodiscard]] std::string render_section(std::string_view label,
                                         std::string_view text,
                                         const TermSet& terms,
                                         bool prose,
                                         std::size_t budget) {
    if (budget < 80 || text.empty()) return {};
    const Collected collected = collect_spans(text, terms, prose);
    const std::vector<Span>& spans = collected.spans;
    if (spans.empty()) return {};
    const bool any_hit = std::ranges::any_of(spans, [](const Span& span) {
        return span.score > 0;
    });
    // Few ordinary lines are already a head and a tail. Packing them would
    // drop the tail the byte preview keeps.
    if (!any_hit && spans.size() < kAnchorWindow) return {};

    std::size_t used = label.size() + 64;
    if (collected.stopped) used += 48;
    if (used >= budget) return {};

    std::vector<char> chosen(spans.size(), 0);
    std::vector<std::string> excerpts(spans.size());
    auto cost_of = [&](std::size_t index) {
        if (excerpts[index].empty()) excerpts[index] = excerpt_text(spans[index].text, terms);
        return excerpts[index].size() + span_label(spans[index]).size() + 4;
    };
    auto take = [&](std::size_t index, std::size_t limit) {
        if (chosen[index] != 0) return;
        const std::size_t cost = cost_of(index);
        if (used + cost > limit) return;
        chosen[index] = 1;
        used += cost;
    };

    std::vector<std::size_t> ranked;
    ranked.reserve(spans.size());
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].score > 0) ranked.push_back(i);
    }
    std::ranges::sort(ranked, [&](std::size_t a, std::size_t b) {
        if (spans[a].score != spans[b].score) return spans[a].score > spans[b].score;
        if (spans[a].number != spans[b].number) return spans[a].number < spans[b].number;
        return spans[a].part < spans[b].part;
    });
    // Keep both boundaries even when keyword matches could fill the section.
    const std::size_t anchor_cap = used + (budget - used) / 4;
    take(0, anchor_cap);
    take(spans.size() - 1, anchor_cap);
    for (const std::size_t index : ranked) take(index, budget);
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].anchor) take(i, budget);
    }

    std::string body;
    std::size_t kept = 0;
    std::unordered_set<std::uint64_t> emitted;
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (chosen[i] == 0) continue;
        if (!emitted.insert(fnv1a64(spans[i].text)).second) continue;
        body += span_label(spans[i]);
        body += " | ";
        body += excerpts[i];
        body += '\n';
        ++kept;
    }
    if (kept == 0) return {};

    std::string header(label);
    header += " (";
    header += std::to_string(kept);
    header += " excerpts from ";
    header += std::to_string(collected.lines);
    header += " lines):\n";
    if (collected.stopped) header += "[stopped scanning after 200000 lines]\n";
    return header + body;
}

[[nodiscard]] std::string wrap_extractive(std::string_view tool_name,
                                          std::string_view raw_output,
                                          std::string_view extract,
                                          std::string_view error) {
    core::utils::JsonWriter writer(768 + extract.size() + error.size());
    {
        auto object = writer.object();
        writer.kv_bool("compressed", true).comma()
              .kv_str("compression", "extractive").comma()
              .kv_str("tool", tool_name).comma()
              .kv_num("original_chars", static_cast<int64_t>(raw_output.size())).comma()
              .kv_num("kept_chars", static_cast<int64_t>(extract.size())).comma()
              .kv_str("digest_fnv1a64", digest_hex(raw_output));
        if (!error.empty()) {
            writer.comma().kv_str("error", error);
        }
        writer.comma().kv_str("extract", extract);
    }
    return std::move(writer).take();
}

[[nodiscard]] std::optional<std::string> finish_extract(std::string_view tool_name,
                                                        std::string_view raw_output,
                                                        std::string extract,
                                                        std::string_view error) {
    if (extract.empty()) return std::nullopt;
    std::string wrapped = wrap_extractive(tool_name, raw_output, extract, error);
    if (wrapped.size() >= raw_output.size()) return std::nullopt;
    return wrapped;
}

struct WebHit {
    std::string title;
    std::string url;
    std::string snippet;
    std::string content;
};

[[nodiscard]] std::optional<std::string> pack_web_search(std::string_view raw_output,
                                                         const Context& context,
                                                         const CompressionProfile& profile) {
    std::string backend;
    std::string answer;
    std::vector<WebHit> hits;
    {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(raw_output);
        simdjson::dom::element doc;
        if (parser.parse(padded).get(doc) != simdjson::SUCCESS) return std::nullopt;
        simdjson::dom::object object;
        if (doc.get(object) != simdjson::SUCCESS) return std::nullopt;
        simdjson::dom::array results;
        if (object["results"].get(results) != simdjson::SUCCESS) return std::nullopt;
        if (const auto value = core::utils::json::optional_string_field(object, "backend")) {
            backend = *value;
        }
        if (const auto value = core::utils::json::optional_string_field(object, "answer")) {
            answer = *value;
        }
        for (simdjson::dom::element item : results) {
            simdjson::dom::object hit;
            std::string_view url;
            if (item.get(hit) != simdjson::SUCCESS || hit["url"].get(url) != simdjson::SUCCESS
                || url.empty()) {
                continue;
            }
            WebHit row;
            row.url = std::string(url);
            if (const auto title = core::utils::json::optional_string_field(hit, "title")) {
                row.title = *title;
            }
            if (const auto snippet = core::utils::json::optional_string_field(hit, "snippet")) {
                row.snippet = *snippet;
            }
            if (const auto content = core::utils::json::optional_string_field(hit, "content")) {
                row.content = *content;
            }
            hits.push_back(std::move(row));
        }
    }
    if (hits.empty() && answer.empty()) return std::nullopt;

    const TermSet terms(context.tool_arguments);
    const std::size_t budget = std::max<std::size_t>(profile.limits.max_chars, 512);
    std::string prefix = "[extractive web_search]\n";
    prefix += kExtractiveNotice;
    if (!backend.empty()) {
        prefix += "Backend: ";
        prefix += backend;
        prefix += '\n';
    }
    const std::string matched = terms.label();
    if (!matched.empty()) {
        prefix += "Matched terms: ";
        prefix += matched;
        prefix += '\n';
    }
    prefix += "Results: ";
    prefix += std::to_string(hits.size());
    prefix += "\n\nCitations:\n";

    const std::size_t citation_budget = std::max<std::size_t>(budget / 2, 240);
    std::size_t shown = 0;
    for (std::size_t i = 0; i < hits.size(); ++i) {
        std::string block = std::to_string(i + 1);
        block += ". ";
        block += clip_copy(hits[i].title, 140);
        block += "\n   ";
        block += hits[i].url;
        block += '\n';
        if (!hits[i].snippet.empty()) {
            block += "   ";
            block += clip_copy(hits[i].snippet, 160);
            block += '\n';
        }
        if (prefix.size() + block.size() > citation_budget) continue;
        prefix += block;
        ++shown;
    }
    if (shown < hits.size()) {
        prefix += "[";
        prefix += std::to_string(hits.size() - shown);
        prefix += " more results omitted]\n";
    }
    prefix += '\n';
    if (prefix.size() >= budget) prefix.resize(utf8_end(prefix, budget));

    std::size_t pages = 0;
    for (const auto& hit : hits) {
        if (!hit.content.empty()) ++pages;
    }
    std::string body;
    if (prefix.size() + 80 < budget) {
        const std::size_t remain = budget - prefix.size();
        if (!answer.empty()) {
            body += render_section(
                "Answer", answer, terms, true, pages == 0 ? remain : remain * 3 / 5);
        }
        if (pages > 0) {
            const std::size_t each = std::max<std::size_t>(
                160, body.size() < remain ? (remain - body.size()) / pages : 160);
            for (const auto& hit : hits) {
                if (hit.content.empty()) continue;
                if (body.size() >= remain) break;
                const std::string page_label = "Page " + hit.url;
                body += render_section(
                    page_label, hit.content, terms, true,
                    std::min(each, remain - body.size()));
            }
        }
    }
    if (body.empty() && shown == 0) return std::nullopt;
    return finish_extract(
        core::tools::names::kWebSearch, raw_output, prefix + body, {});
}

[[nodiscard]] std::optional<std::string> pack_fetch(std::string_view raw_output,
                                                    const Context& context,
                                                    const CompressionProfile& profile) {
    std::string url;
    std::string content_type;
    std::string title;
    std::string content;
    int64_t status = 0;
    bool have_status = false;
    bool source_truncated = false;
    {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(raw_output);
        simdjson::dom::element doc;
        if (parser.parse(padded).get(doc) != simdjson::SUCCESS) return std::nullopt;
        simdjson::dom::object object;
        if (doc.get(object) != simdjson::SUCCESS) return std::nullopt;
        if (object["error"].error() == simdjson::SUCCESS) return std::nullopt;
        if (const auto value = core::utils::json::optional_string_field(object, "url")) url = *value;
        if (const auto value = core::utils::json::optional_string_field(object, "content_type")) {
            content_type = *value;
        }
        if (const auto value = core::utils::json::optional_string_field(object, "title")) title = *value;
        if (const auto value = core::utils::json::optional_string_field(object, "content")) {
            content = *value;
        }
        have_status = object["status_code"].get(status) == simdjson::SUCCESS;
        core::utils::json::ignore_error(object["truncated"].get(source_truncated));
    }
    if (url.empty() && content.empty()) return std::nullopt;

    TermSet terms(context);
    terms.add_text(url);
    terms.add_text(title);
    const std::size_t budget = std::max<std::size_t>(profile.limits.max_chars, 512);
    std::string prefix = "[extractive fetch_url]\n";
    prefix += kExtractiveNotice;
    if (!url.empty()) {
        prefix += "URL: ";
        prefix += url;
        prefix += '\n';
    }
    if (have_status) {
        prefix += "Status: ";
        prefix += std::to_string(status);
        prefix += '\n';
    }
    if (!content_type.empty()) {
        prefix += "Content-Type: ";
        prefix += content_type;
        prefix += '\n';
    }
    if (!title.empty()) {
        prefix += "Title: ";
        prefix += title;
        prefix += '\n';
    }
    if (source_truncated) prefix += "Source page was truncated before this pack.\n";
    const std::string matched = terms.label();
    if (!matched.empty()) {
        prefix += "Matched terms: ";
        prefix += matched;
        prefix += '\n';
    }
    prefix += '\n';
    if (prefix.size() >= budget) return std::nullopt;
    std::string body = render_section(
        "Page", content, terms, true, budget - prefix.size());
    if (body.empty()) return std::nullopt;
    return finish_extract(core::tools::names::kFetchUrl, raw_output, prefix + body, {});
}

} // namespace

Limits limits_for_tool(std::string_view tool_name) {
    if (core::tools::names::is_read_tool(tool_name)) {
        return Limits{.max_chars = 12 * 1024, .head_chars = 8 * 1024, .tail_chars = 4 * 1024};
    }
    if (tool_name == core::tools::names::kReadToolResult) {
        return Limits{.max_chars = 32 * 1024, .head_chars = 24 * 1024, .tail_chars = 8 * 1024};
    }
    if (tool_name == core::tools::names::kConversation) {
        // The reader already bounds a page: kMaxTranscriptPageBytes of messages
        // plus a short header. Cutting its middle would hide messages behind a
        // next_cursor that resumes after them, so the ceiling admits a full page
        // with every byte JSON-escaped to two (quotes, backslashes, newlines).
        // Only control-character-dense text can exceed it, and is then offloaded.
        constexpr std::size_t kPage = 2 * (core::session::kMaxTranscriptPageBytes + 4 * 1024);
        return Limits{.max_chars = kPage, .head_chars = kPage - 1024, .tail_chars = 1024};
    }
    if (tool_name == core::tools::names::kFork) {
        // A wait or status carries what forks delivered, and the conversation
        // hears each delivery only there: cutting it would leave the parent to
        // dig the rest out of the offloaded file. At most 4 forks work at once,
        // so this admits four long deliveries.
        constexpr std::size_t kDeliveries = 64 * 1024;
        return Limits{.max_chars = kDeliveries, .head_chars = kDeliveries - 4096, .tail_chars = 4096};
    }
    if (tool_name == core::tools::names::kRunTerminalCommand
        || tool_name == core::tools::names::kGrepSearch
        || tool_name == core::tools::names::kFileSearch
        || tool_name == core::tools::names::kListDirectory) {
        return Limits{.max_chars = 10 * 1024, .head_chars = 7 * 1024, .tail_chars = 3 * 1024};
    }
    if (tool_name == core::tools::names::kActivateSkill) {
        return Limits{
            .max_chars = 2 * 1024 * 1024,
            .head_chars = 2 * 1024 * 1024,
            .tail_chars = 0,
        };
    }
    if (core::tools::is_tool_script_result(tool_name)) {
        const std::size_t bytes = core::tools::tool_script_history_bytes();
        return Limits{.max_chars = bytes, .head_chars = bytes / 2, .tail_chars = bytes - bytes / 2};
    }
    return Limits{};
}

Limits limits_for_tool(std::string_view tool_name, std::size_t token_limit) {
    Limits limits = limits_for_tool(tool_name);
    if (token_limit == 0
        || token_limit == 3072
        || tool_name == core::tools::names::kActivateSkill
        || tool_name == core::tools::names::kReadToolResult
        || tool_name == core::tools::names::kConversation
        || tool_name == core::tools::names::kFork
        // The script tool sets this budget, not Filo's setting.
        || core::tools::is_tool_script_result(tool_name)) {
        return limits;
    }

    constexpr std::size_t kDefaultTokenLimit = 3072;
    const auto scaled = [token_limit](std::size_t chars) {
        return std::max<std::size_t>(
            1,
            chars * token_limit / kDefaultTokenLimit);
    };
    limits.max_chars = scaled(limits.max_chars);
    limits.head_chars = scaled(limits.head_chars);
    limits.tail_chars = scaled(limits.tail_chars);
    return limits;
}

std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output) {
    return clamp_for_history(tool_name, raw_output, limits_for_tool(tool_name));
}

std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    std::string_view compression_mode) {
    return clamp_for_history(
        tool_name,
        raw_output,
        limits_for_tool(tool_name),
        compression_mode);
}

std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    std::string_view compression_mode,
    Context context) {
    return clamp_for_history(
        tool_name,
        raw_output,
        limits_for_tool(tool_name),
        compression_mode,
        context);
}

std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits) {
    return clamp_for_history(tool_name, raw_output, limits, "off");
}

std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits,
    std::string_view compression_mode) {
    return clamp_for_history(tool_name, raw_output, limits, compression_mode, {});
}

std::string clamp_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits,
    std::string_view compression_mode,
    Context context) {
    return prepare_for_history(tool_name, raw_output, limits, compression_mode, context).content;
}

HistoryOutput prepare_for_history(
    std::string_view tool_name,
    std::string_view raw_output,
    Limits limits,
    std::string_view compression_mode,
    Context context) {
    if (core::tools::is_tool_script_result(tool_name)) {
        // Script output mixes whatever the script printed; shell or source
        // compression would misread it, so the tool's own cut bounds it.
        const std::size_t budget = sanitize(limits).max_chars;
        if (raw_output.size() <= budget) return {std::string(raw_output), false};
        return {core::tools::truncate_tool_script_result(raw_output, budget), true, true};
    }
    const CompressionProfile profile =
        compression_profile(tool_name, limits, parse_compression_mode(compression_mode));
    if (core::tools::names::is_read_tool(tool_name)) {
        const auto path = core::utils::json::first_string_field(context.tool_arguments, {"path"}).value_or("");
        // The reader already bounded this envelope and validated its citations.
        // Re-compressing it would destroy the relationship to source locations.
        if (raw_output.size() <= 128 * 1024
            && core::utils::json::first_string_field(raw_output, {"read_view"}).has_value())
            return {std::string(raw_output), false};
        if (is_instruction_file(path)) {
            return {std::string(raw_output), false};
        }
        // Keep explicit line slices intact so the transcript metric and the
        // model both see the requested source, not a 12 KiB structural digest.
        if (raw_output.size() <= 128 * 1024
            && is_line_range_request(context.tool_arguments)) {
            return {std::string(raw_output), false};
        }
    }

    if (raw_output.size() <= profile.limits.max_chars) {
        if (uses_full_compression(profile.mode)) {
            if (auto compressed = full_compress_tool_output(
                    tool_name,
                    raw_output,
                    context,
                    profile);
                compressed.has_value() && compressed->size() < raw_output.size()) {
                return {std::move(*compressed), true};
            }
        }
        return {std::string(raw_output), false};
    }

    if (uses_full_compression(profile.mode)) {
        if (auto compressed = full_compress_tool_output(
                tool_name,
                raw_output,
                context,
                profile);
            compressed.has_value() && compressed->size() < raw_output.size()) {
            return {std::move(*compressed), true};
        }
    }

    if (profile.mode == CompressionMode::Light) {
        if (auto compressed = light_compress_tool_output(
                tool_name,
                raw_output,
                profile.limits,
                context);
            compressed.has_value() && compressed->size() < raw_output.size()) {
            return {std::move(*compressed), true};
        }
    }

    const bool is_error = looks_like_error_payload(raw_output);
    const auto [head, tail] = split_preview(raw_output, profile.limits);

    core::utils::JsonWriter writer(256 + head.size() + tail.size());
    {
        auto object = writer.object();
        if (is_error) {
            writer.kv_str(envelope::kError,
                          "Tool output truncated for history (oversized error payload).");
        } else {
            writer.kv_bool(envelope::kTruncated, true);
        }
        writer.comma();
        writer.kv_str(envelope::kTool, tool_name);
        writer.comma();
        writer.kv_num(envelope::kOriginalChars, static_cast<int64_t>(raw_output.size()));
        writer.comma();
        writer.kv_num(envelope::kKeptChars, static_cast<int64_t>(head.size() + tail.size()));
        writer.comma();
        writer.kv_str(envelope::kDigest, digest_hex(raw_output));
        writer.comma();
        writer.kv_str(envelope::kHead, head);
        if (!tail.empty()) {
            writer.comma();
            writer.kv_str(envelope::kTail, tail);
        }
    }
    std::string preview = std::move(writer).take();
    if (profile.mode != CompressionMode::Off) {
        std::optional<std::string> packed;
        if (tool_name == core::tools::names::kWebSearch) {
            packed = pack_web_search(raw_output, context, profile);
        } else if (tool_name == core::tools::names::kFetchUrl) {
            packed = pack_fetch(raw_output, context, profile);
        }
        // Both representations get the same recovery reference downstream.
        if (packed && packed->size() <= preview.size() && packed->size() < raw_output.size()) {
            return {std::move(*packed), true};
        }
    }
    return {std::move(preview), true};
}

void forget_cached_reads(std::string_view session_id) {
    full_cache().forget_session(session_id);
}

} // namespace core::agent::tool_output_history
